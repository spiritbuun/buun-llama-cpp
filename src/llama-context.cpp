#include "llama-context.h"
#include "llama-mtp-vocab.h"
#include "llama-vbr-codec.h"

// minimum number of output rows reserved at context creation (covers MTP verification widths);
// growing the pinned output buffer mid-decode costs a cudaFreeHost/cudaMallocHost pair (~60 ms)
#define LLAMA_OUTPUT_RESERVE_MIN 8

#include "ggml.h"
#include "llama-arch.h"
#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-batch.h"
#include "llama-io.h"
#include "llama-memory.h"
#include "llama-memory-recurrent.h"
#include "llama-vram-demand.h"
#include "llama-vram-ledger.h"
#include "llama-memory-hybrid.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-hybrid-iswa.h"
#include "llama-memory-tree.h"
#include "llama-mmap.h"
#include "llama-model.h"
#include "llama-ext.h"
#include "llama-sampler.h"
#include "llama.h"

#include "ggml-alloc.h"

#include "../ggml/src/ggml-backend-moe-cache.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <typeinfo>
#include <unordered_map>

//
// llama_context
//

// thrown for the expected (non-fatal) "ctx_other not yet set" case during memory fitting;
// caught in llama_init_from_model and logged as a warning rather than an error (upstream PR #24590)
class llama_exception : public std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Verify that every Hadamard-folded weight consumed by the graph receives its
// activation-side transform, and every latent lookup table gets the inverse.
// An architecture whose matmul path bypasses the transform helpers would
// otherwise load cleanly and silently compute wrong results.
static void llama_verify_hadamard_graph(
        ggml_cgraph * gf,
        const llama_hadamard_rotations & rotations,
        const llama_hadamard_rotations & inverses) {
    auto unwrap = [](const ggml_tensor * t) {
        while (t && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW)) {
            t = t->src[0];
        }
        return t;
    };

    std::map<const ggml_tensor *, bool> lookups; // get_rows results of latent tables

    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        const ggml_tensor * node = ggml_graph_node(gf, i);

        if (node->op == GGML_OP_GET_ROWS && inverses.count(node->src[0])) {
            lookups.emplace(node, false);
            continue;
        }

        if (node->op != GGML_OP_MUL_MAT && node->op != GGML_OP_MUL_MAT_ID) {
            continue;
        }

        if (node->op == GGML_OP_MUL_MAT && ((const int32_t *) node->op_params)[1] == GGML_HINT_SRC0_IS_HADAMARD) {
            const auto lk = lookups.find(unwrap(node->src[1]));
            if (lk != lookups.end()) {
                lk->second = true;
            }
            continue;
        }

        const auto it = rotations.find(node->src[0]);
        if (it == rotations.end()) {
            continue;
        }
        const ggml_tensor * src = unwrap(node->src[1]);
        bool transformed = src && src->op == GGML_OP_MUL_MAT &&
            ((const int32_t *) src->op_params)[1] == GGML_HINT_SRC0_IS_HADAMARD &&
            src->src[0] == it->second.rot;
        if (!it->second.segments.empty()) {
            // Match every segment, in order, to this weight's exact matrix
            // and sign tensor, not merely any Hadamard somewhere upstream.
            const auto & segments = it->second.segments;
            const auto matches_segment = [&](const ggml_tensor * part, size_t index) {
                part = unwrap(part);
                return part && part->op == GGML_OP_MUL_MAT &&
                    ((const int32_t *) part->op_params)[1] == GGML_HINT_SRC0_IS_HADAMARD &&
                    part->src[0] == segments[index].rot && part->src[1]->op == GGML_OP_MUL &&
                    part->src[1]->src[1] == segments[index].signs;
            };
            transformed = true;
            for (size_t n = segments.size(); n > 1; --n) {
                if (!src || src->op != GGML_OP_CONCAT || !matches_segment(src->src[1], n - 1)) {
                    transformed = false;
                    break;
                }
                src = unwrap(src->src[0]);
            }
            transformed = transformed && matches_segment(src, 0);
        }
        if (!transformed) {
            throw std::runtime_error(format(
                "Hadamard-folded weight '%s' is consumed without its activation transform; "
                "this graph's matmul path does not support prism.hadamard folding",
                node->src[0]->name));
        }
    }

    for (const auto & [node, ok] : lookups) {
        if (!ok) {
            throw std::runtime_error(format(
                "Hadamard-latent table '%s' is read without the inverse transform",
                node->src[0]->name));
        }
    }
}

static llm_graph_type ctx_type_to_graph_type(llama_context_type ctx_type) {
    switch (ctx_type) {
        case LLAMA_CONTEXT_TYPE_DEFAULT: return LLM_GRAPH_TYPE_DEFAULT;
        case LLAMA_CONTEXT_TYPE_MTP    : return LLM_GRAPH_TYPE_DECODER_MTP;
    }
    throw std::runtime_error("Unsupported ctx type");
}

// The device running a layer (>= min_layer) with routed experts. An expert cache kept on one device must
// sit there: the scheduler asks only the device running a layer's activations to route its experts.
static ggml_backend_dev_t llama_moe_layer_device(const llama_model & model, int64_t min_layer) {
    std::vector<llama_moe_tensor_info> info(llama_model_get_moe_tensor_info(&model, nullptr, 0));
    llama_model_get_moe_tensor_info(&model, info.data(), info.size());
    for (const auto & t : info) {
        if (t.layer >= min_layer && t.layer < (int64_t) model.hparams.n_layer_all) {
            return model.dev_layer(t.layer);
        }
    }
    return nullptr;
}

static bool turbo_vbr_layer_schedule_enabled() {
    const char * e = getenv("VBR_LAYER_SCHEDULE");
    return e && e[0];
}

// The on-disk marker identity is one (busid,pid) row, so independent controller
// trees in one process cannot publish or service demands correctly. iSWA is one
// tree (its composite memory reports only the base owner); shared-KV drafters are
// disarmed before memory construction and do not acquire this slot.
static std::atomic<bool> g_vbr_ledger_tree_owned { false };

llama_context::vbr_shared_scratch_detach_guard::~vbr_shared_scratch_detach_guard() {
    if (memory != nullptr) {
        memory->vbr_shared_scratch_detach();
    }
}

struct llm_fused_op_probe {
    llm_fused_op op;
    const char * name;
    uint32_t n_tokens_per_seq;
};

static const llm_fused_op_probe llm_fused_op_flash_attn_probe = {
    /*.op               =*/ LLM_FUSED_OP_FLASH_ATTN,
    /*.name             =*/ "Flash Attention",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_gdn_ar_probe = {
    /*.op               =*/ LLM_FUSED_OP_GDN_AR,
    /*.name             =*/ "fused Gated Delta Net (autoregressive)",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_gdn_ch_probe = {
    /*.op               =*/ LLM_FUSED_OP_GDN_CH,
    /*.name             =*/ "fused Gated Delta Net (chunked)",
    /*.n_tokens_per_seq =*/ 16,
};

static const llm_fused_op_probe llm_fused_op_lid_probe = {
    /*.op               =*/ LLM_FUSED_OP_LIGHTNING_INDEXER,
    /*.name             =*/ "Lightning Indexer",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_pre_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_PRE,
    /*.name             =*/ "fused DeepSeek V4 HC pre",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_comb_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_COMB,
    /*.name             =*/ "fused DeepSeek V4 HC comb",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_post_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_POST,
    /*.name             =*/ "fused DeepSeek V4 HC post",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_mix_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_MIX,
    /*.name             =*/ "fused DeepSeek V4 HC mix",
    /*.n_tokens_per_seq =*/ 1,
};

static bool llama_model_has_cacheable_moe_weights(
        const llama_model & model, llama_moe_cache_mode mode, size_t budget_mib,
        const std::vector<ggml_backend_t> & backends);

llama_context::llama_context(
        const llama_model & model,
              llama_context_params params) :
    model(model),
    cvec(std::make_unique<llama_adapter_cvec>()),
    loras(std::make_unique<llama_adapter_loras>()),
    loras_ordered(std::make_unique<llama_adapter_loras_ordered>()),
    // MTP uses its embedding input for target hidden states, not media rows.
    balloc(std::make_unique<llama_batch_allocr>(model.hparams.n_pos_per_embd(),
                llm_arch_supports_mixed_batch(model.arch) && params.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT)),
    dflash_lifetime(std::make_shared<dflash_lifetime_state>(this)) {
    // TODO warning when creating llama_context with awkward ctx size that is not a power of 2,
    //     may need to be backend-dependent
    LLAMA_LOG_INFO("%s: constructing llama_context\n", __func__);

    t_start_us = model.t_start_us;
    t_load_us  = model.t_load_us;

    const auto & hparams = model.hparams;

    cparams.n_seq_max = std::max(1u, params.n_seq_max);
    if (cparams.n_seq_max > LLAMA_MAX_SEQ) {
        throw std::runtime_error("n_seq_max must be <= " + std::to_string(LLAMA_MAX_SEQ));
    }

    cparams.n_rs_seq = params.n_rs_seq;
    if (cparams.n_rs_seq > 0 && !llm_arch_supports_rs_rollback(model.arch)) {
        LLAMA_LOG_DEBUG("%s: n_rs_seq=%u requested but model does not support recurrent partial rollback; clamping to 0\n",
                        __func__, cparams.n_rs_seq);
        cparams.n_rs_seq = 0;
    }

    cparams.n_threads               = params.n_threads;
    cparams.n_threads_batch         = params.n_threads_batch;
    cparams.moe_cache_mode          = params.moe_cache_mode;
    cparams.moe_cache_budget_mib    = params.moe_cache_budget_mib;
    cparams.moe_cache_max_devices   = 0;
    cparams.moe_cache_device        = nullptr;
    cparams.moe_cache_expert_parallel = params.moe_cache_expert_parallel;
    cparams.moe_cache_cpu_overlap = params.moe_cache_cpu_overlap;
    cparams.moe_cache_profile_path = params.moe_cache_profile_path
        ? params.moe_cache_profile_path : "";
    cparams.yarn_ext_factor         = params.yarn_ext_factor  >= 0.0f ? params.yarn_ext_factor  : hparams.yarn_ext_factor;
    cparams.yarn_attn_factor        = params.yarn_attn_factor >= 0.0f ? params.yarn_attn_factor : hparams.yarn_attn_factor;
    cparams.yarn_beta_fast          = params.yarn_beta_fast   >= 0.0f ? params.yarn_beta_fast   : hparams.yarn_beta_fast;
    cparams.yarn_beta_slow          = params.yarn_beta_slow   >= 0.0f ? params.yarn_beta_slow   : hparams.yarn_beta_slow;
    cparams.embeddings              = params.embeddings;
    cparams.embeddings_nextn        = false;
    cparams.embeddings_nextn_masked = false;
    cparams.offload_kqv             = params.offload_kqv;
    cparams.no_perf                 = params.no_perf;
    cparams.warmup                  = false;

    // +1: id n_layer() taps the output of the last layer ("input" of the head)
    cparams.embeddings_layer_inp.resize(hparams.n_layer() + 1, false);
    embd_layer_inp.resize(hparams.n_layer() + 1);

    cparams.ctx_type          = params.ctx_type;
    // An MTP context only routes the NextN layers' experts. Capping its expert cache at their
    // size, plus scratch, on one device leaves the rest of the memory to the target context's
    // cache instead of an even split between the two. A provider budget (environment) still
    // wins, and the cap never drops below the automatic slab floor, which would leave the
    // cache dormant.
    ggml_moe_cache_config moe_cache_provider = {};
    if (cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP && cparams.moe_cache_budget_mib == 0 &&
        cparams.moe_cache_mode != LLAMA_MOE_CACHE_MODE_OFF && ggml_moe_cache.query_config &&
        ggml_moe_cache.query_config(cparams.moe_cache_mode == LLAMA_MOE_CACHE_MODE_UNSPECIFIED
                ? -1 : cparams.moe_cache_mode == LLAMA_MOE_CACHE_MODE_AUTO,
            0, &moe_cache_provider) &&
        moe_cache_provider.budget_bytes == 0) {
        std::vector<llama_moe_tensor_info> moe_info(llama_model_get_moe_tensor_info(&model, nullptr, 0));
        llama_model_get_moe_tensor_info(&model, moe_info.data(), moe_info.size());

        size_t nextn_expert_bytes = 0;
        for (const auto & t : moe_info) {
            if (t.layer >= (int64_t) hparams.n_layer()) {
                nextn_expert_bytes += t.expert_size * (size_t) t.n_expert;
            }
        }
        if (nextn_expert_bytes > 0) {
            // headroom for the cache's own per-device scratch
            constexpr size_t mtp_moe_cache_scratch_mib = 256;
            cparams.moe_cache_budget_mib = (std::max(nextn_expert_bytes, moe_cache_provider.minimum_slab_bytes) >> 20) +
                mtp_moe_cache_scratch_mib;
            cparams.moe_cache_max_devices = 1;
            cparams.moe_cache_device      = llama_moe_layer_device(model, hparams.n_layer());
        }
    }
    cparams.rope_scaling_type = params.rope_scaling_type;
    cparams.pooling_type      = params.pooling_type;

    cparams.n_ctx            = params.n_ctx           == 0    ? hparams.n_ctx_train           : params.n_ctx;
    cparams.rope_freq_base   = params.rope_freq_base  == 0.0f ? hparams.rope_freq_base_train  : params.rope_freq_base;
    cparams.rope_freq_scale  = params.rope_freq_scale == 0.0f ? hparams.rope_freq_scale_train : params.rope_freq_scale;

    cparams.n_ctx_orig_yarn  = params.yarn_orig_ctx    != 0 ? params.yarn_orig_ctx    :
                               hparams.n_ctx_orig_yarn != 0 ? hparams.n_ctx_orig_yarn :
                                                              hparams.n_ctx_train;

    cparams.cb_eval           = params.cb_eval;
    cparams.cb_eval_user_data = params.cb_eval_user_data;

    cparams.ctx_other = nullptr;
    threadpool_owner  = params.ctx_other;

    // Every MTP context may use ctx_other to identify its target, regardless of
    // whether its memory physically shares target cells. Storage sharing is a
    // separate memory capability (llama_memory_has_shared_cells()).
    if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
        cparams.ctx_other = params.ctx_other;
    }

    // TODO: more generic
    if (model.arch == LLM_ARCH_GEMMA4_ASSISTANT) {
        if (params.ctx_other == nullptr) {
            throw llama_exception("Gemma4Assistant requires ctx_other to be set (this warning is normal during memory fitting)");
        }

        cparams.ctx_other = params.ctx_other;
    }

    if (model.arch == LLM_ARCH_EAGLE3 || model.arch == LLM_ARCH_DFLASH) {
        if (model.tok_embd == nullptr || model.output == nullptr) {
            if (params.ctx_other == nullptr) {
                throw llama_exception(model.arch_name() + " requires ctx_other to be set (this warning is normal during memory fitting)");
            }
            cparams.ctx_other = params.ctx_other;
        }
    }

    cparams.dflash_n_slots = std::clamp(params.dflash_n_slots <= 0 ? 1 : params.dflash_n_slots,
                                        1, (int) LLAMA_DFLASH_MAX_SLOTS);
    if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED) {
        cparams.rope_scaling_type = hparams.rope_scaling_type_train;
    }

    if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_NONE) {
        cparams.rope_freq_scale = 1.0f; // never scale if scaling type is none
    }

    if (cparams.yarn_ext_factor < 0.0f) { // negative indicates 'not set'
        cparams.yarn_ext_factor = cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_YARN ? 1.0f : 0.0f;
    }

    if (cparams.yarn_ext_factor != 0) {
        static auto get_mscale = [](float scale, float mscale) {
            return scale <= 1.0f ? 1.0f : (0.1f * mscale * logf(scale) + 1.0f);
        };

        const float factor = 1.0f / cparams.rope_freq_scale;

        // ref: https://github.com/huggingface/transformers/blob/6d00f6b0a5679c36510f203e4226e36f517c3032/src/transformers/modeling_rope_utils.py#L336-L348
        if (hparams.rope_yarn_log_mul != 0.0f) {
            // note: here we assume `mscale == 1.0f`
            // TODO: start reading the actual value of mscale and handle the case where it is not 1.0f
                  float mscale          = 1.0f;
            const float mscale_all_dims = hparams.rope_yarn_log_mul;

            // [TAG_DEEPSEEK2_YARN_LOG_MUL_FIX]
            // special-case DEEPSEEK v2:
            // https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite-Chat/blob/main/config.json#L42-L43
            if (model.arch == LLM_ARCH_DEEPSEEK2 && mscale_all_dims != 1.0f) {
                mscale = mscale_all_dims;
            }

            cparams.yarn_attn_factor = get_mscale(factor, mscale) / get_mscale(factor, mscale_all_dims);

            LLAMA_LOG_WARN("%s: setting new yarn_attn_factor = %.4f (mscale == %.1f, mscale_all_dim = %.1f)\n",
                    __func__, cparams.yarn_attn_factor, mscale, mscale_all_dims);
        } else {
            cparams.yarn_attn_factor = get_mscale(factor, 1.0f);
        }

        // when YARN is applied with yarn_ext_factor != 0.0f, we need to cancel this factor:
        // https://github.com/ggml-org/llama.cpp/blob/a81a569577cc38b32558958b048228150be63eae/ggml/src/ggml-cpu/ops.cpp#L5541-L5544
        //
        // ref: https://github.com/ggml-org/llama.cpp/discussions/7416
        //      https://github.com/ggml-org/llama.cpp/pull/17945
        cparams.yarn_attn_factor *= 1.0f / (1.0f + 0.1f * logf(factor));
    }

    cparams.yarn_attn_factor *= hparams.rope_attn_factor;

    if (cparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) {
        if (hparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) {
            cparams.pooling_type = LLAMA_POOLING_TYPE_NONE;
        } else {
            cparams.pooling_type = hparams.pooling_type;
        }
    }

    if (params.attention_type == LLAMA_ATTENTION_TYPE_UNSPECIFIED) {
        cparams.causal_attn = hparams.causal_attn;
    } else {
        cparams.causal_attn = params.attention_type == LLAMA_ATTENTION_TYPE_CAUSAL;
    }

    cparams.flash_attn = params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cparams.auto_fa    = params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO;

    cparams.fused_gdn_ar = !params.no_fused_gdn;
    cparams.fused_gdn_ch = !params.no_fused_gdn;
    cparams.auto_fgdn    = !params.no_fused_gdn;

    cparams.fused_lid = true;
    cparams.auto_flid = false;

    cparams.fused_dsv4_hc_pre  = true;
    cparams.fused_dsv4_hc_comb = true;
    cparams.fused_dsv4_hc_post = true;
    cparams.fused_dsv4_hc_mix  = false; // enabled by its probe, after the ops it replaces
    cparams.auto_fhc           = true;

    // with causal attention, the batch size is limited by the context size
    cparams.n_batch = cparams.causal_attn ? std::min(cparams.n_ctx, params.n_batch) : params.n_batch;

    cparams.n_ubatch = std::min(cparams.n_batch, params.n_ubatch == 0 ? params.n_batch : params.n_ubatch);

    // encoders process a batch in one shot (no micro-batching), so any n_ubatch below
    // n_batch would hit encode()'s "encoder requires n_ubatch >= n_tokens" assert on a
    // full batch — clamp up, mirroring the n_outputs_max encoder special-case below.
    // The fork drafters are included: their contexts are memoryless, and decode() on a
    // memoryless context routes to encode() (first seen: dflash-draft standalone in
    // test-llama-archs). has_encoder itself stays false for them — flipping it would
    // change the harness's encode-first handling.
    // The upstream DFlash/DSpark drafter (LLM_ARCH_DFLASH) is exempt: it has real KV
    // memory, so decode() micro-batches normally, and its only encode() caller
    // (common_speculative_impl_draft_dflash::process) already chunks by n_ubatch.
    // Clamping it up ties the drafter's compute buffers to n_batch — the server sets
    // draft n_batch = target n_ctx, which cost GiBs of pp buffers at large -c and
    // aborted context creation outright at -c 131072 (graph_max_nodes ~ n_ubatch).
    if ((llama_model_has_encoder(&model) && model.arch != LLM_ARCH_DFLASH) ||
        model.arch == LLM_ARCH_DFLASH_DRAFT || model.arch == LLM_ARCH_GEMMA4_DFLASH_DRAFT) {
        cparams.n_ubatch = cparams.n_batch;
    }

    cparams.layer_begin = params.layer_begin;
    cparams.layer_end   = params.layer_end == 0 ? (int32_t) hparams.n_layer() : params.layer_end;
    if (cparams.layer_begin != 0 || cparams.layer_end != (int32_t) hparams.n_layer()) {
        if (model.arch != LLM_ARCH_GLM5_NEXT || cparams.ctx_type != LLAMA_CONTEXT_TYPE_DEFAULT) {
            throw std::runtime_error("layer-split contexts are only supported for the GLM5-Next trunk");
        }
        if (cparams.layer_end < (int32_t) hparams.n_layer() && params.embeddings) {
            throw std::runtime_error("a layer-split head has no outputs, embeddings are not supported");
        }
        // one hop per context: a head [0, s) or a tail [s, n_layer)
        if (cparams.layer_begin < 0 || cparams.layer_begin >= cparams.layer_end || cparams.layer_end > (int32_t) hparams.n_layer() ||
                (cparams.layer_begin > 0 && cparams.layer_end < (int32_t) hparams.n_layer())) {
            throw std::runtime_error("invalid layer range");
        }
        // shared-indexer layers reuse the selection of the previous full one, which must be ours
        for (int il = cparams.layer_begin; il < cparams.layer_end; ++il) {
            if (!hparams.is_recr(il)) {
                if (!hparams.is_indexer_full(il)) {
                    throw std::runtime_error(format("layer split at %d: first attention layer %d has a shared indexer", cparams.layer_begin, il));
                }
                break;
            }
        }
        // the hop is indexed by position modulo its rows: the head may run a whole batch plus one
        // ubatch ahead of the tail
        const int il_hop = cparams.layer_begin > 0 ? cparams.layer_begin : cparams.layer_end;
        cparams.layer_hop = model.get_layer_hop(il_hop, (int64_t) cparams.n_batch + cparams.n_ubatch);
    }

    cparams.n_outputs_max = params.n_outputs_max == 0 || llama_model_has_encoder(&model) ? cparams.n_batch : params.n_outputs_max;
    cparams.n_outputs_max_per_seq = params.n_outputs_max_per_seq == 0 ?
            cparams.n_outputs_max : std::min(params.n_outputs_max_per_seq, cparams.n_outputs_max);

    // Initialize backend samplers here so they are part of the sampling graph
    // before the reserve passes run later in this function. This avoids a later
    // re-reserve when graph nodes change.
    if (params.samplers != nullptr && params.n_samplers > 0) {
        for (size_t i = 0; i < params.n_samplers; ++i) {
            const auto & config = params.samplers[i];

            if (llama_sampler_chain_get(config.sampler, -1) == nullptr) {
                throw std::runtime_error("the backend samplers must be of type llama_sampler_chain");
            }

            if (set_sampler(config.seq_id, config.sampler)) {
                const int n_samplers = llama_sampler_chain_n(config.sampler);

                LLAMA_LOG_INFO("%s: setting backend sampler for seq_id %d (n = %d)\n", __func__, config.seq_id, n_samplers);
            }
        }
    }

    cparams.op_offload = params.op_offload;
    cparams.kv_unified = params.kv_unified;
    cparams.logits_all = params.logits_all;
    cparams.vbr_dynamic = params.vbr_dynamic;
    cparams.vbr_codec = params.vbr_codec;
    cparams.vbr_min_bits = params.vbr_min_bits;
    cparams.vbr_vram_budget_bytes = params.vbr_vram_budget_bytes;
    cparams.vbr_growth_headroom_bytes = params.vbr_growth_headroom_bytes;
    cparams.vbr_budget_explicit = params.vbr_budget_explicit;
    cparams.vbr_min_bits_explicit = params.vbr_min_bits_explicit;
    cparams.vbr_pin_k = params.vbr_pin_k;
    cparams.vbr_pin_v = params.vbr_pin_v;

    // A shared-KV drafter (gemma4 assistant / weightless DFlash/Eagle3) views the target's
    // KV tensors — the target's VBR controller owns those, and the drafter's graphs follow
    // the owner's tier flips via the delegated tier epoch (llama_kv_cache::vbr_tier_epoch).
    // Running a second controller in the drafter would double-manage the same pool (and the
    // kv-cache ctor rejects an armed VBR on a share-linked cache), so disarm it here.
    // An MTP self-draft carries its own extra (nextn) KV layer but shares the target's
    // backbone KV; running a second VBR controller on that 1-layer cache is pointless and
    // warns "no measured order". Disarm it (its layer stays static) WITHOUT wiring ctx_other
    // memory sharing here — that rewires the draft's KV view and hurts acceptance.
    if ((cparams.ctx_other != nullptr || cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP) &&
            (cparams.vbr_dynamic || cparams.vbr_vram_budget_bytes > 0 || cparams.vbr_min_bits > 0.0)) {
        LLAMA_LOG_INFO("%s: shared-KV drafter: VBR is managed by the target context — "
                "disarming the drafter's own VBR controller (shared layers follow the "
                "target's tier flips; the drafter's own layers stay at their static types)\n", __func__);
        cparams.vbr_dynamic              = false;
        cparams.vbr_codec                = LLAMA_VBR_CODEC_TURBO;
        cparams.vbr_min_bits             = 0.0;
        cparams.vbr_vram_budget_bytes    = 0;
        cparams.vbr_growth_headroom_bytes = 0;
        cparams.vbr_budget_explicit      = false;
        cparams.vbr_min_bits_explicit    = false;
        cparams.vbr_pin_k                = false;
        cparams.vbr_pin_v                = false;
    }

    // Dynamic VBR requires single-stream KV (the VMM pool + degrade controller are gated on
    // n_stream == 1). Force unified KV here — at context init, AFTER tools have applied their
    // post-parse n_parallel/n_seq_max mutations (perplexity, imatrix, batched-bench) — so the
    // controller cannot silently disarm while the logs advertise dynamic VBR.
    if (cparams.vbr_dynamic && cparams.n_seq_max > 1 && !cparams.kv_unified) {
        LLAMA_LOG_WARN("%s: dynamic VBR with n_seq_max = %u would split the KV per sequence and "
                "disarm the degrade controller — forcing unified KV\n", __func__, cparams.n_seq_max);
        cparams.kv_unified = true;
    }

    // initialized later
    cparams.pipeline_parallel = false;
    cparams.training = false;

    {
        const char * LLAMA_GRAPH_REUSE_DISABLE = getenv("LLAMA_GRAPH_REUSE_DISABLE");
        graph_reuse_disable = LLAMA_GRAPH_REUSE_DISABLE ? (atoi(LLAMA_GRAPH_REUSE_DISABLE) != 0) : graph_reuse_disable;

        if (graph_reuse_disable) {
            LLAMA_LOG_WARN("%s: graph reuse disabled\n", __func__);
        }

        const char * LLAMA_DECODE_TRACE = getenv("LLAMA_DECODE_TRACE");
        dtr_every = LLAMA_DECODE_TRACE ? std::max(0, atoi(LLAMA_DECODE_TRACE)) : 0;
    }

    // ref: https://github.com/ggml-org/llama.cpp/pull/17046#discussion_r2503085732
    cparams.n_ctx = GGML_PAD(cparams.n_ctx, 256);

    if (cparams.kv_unified) {
        cparams.n_ctx_seq = cparams.n_ctx;
    } else {
        cparams.n_ctx_seq = cparams.n_ctx / cparams.n_seq_max;
        cparams.n_ctx_seq = GGML_PAD(cparams.n_ctx_seq, 256);

        if (cparams.n_ctx_seq == 0) {
            throw std::runtime_error("n_ctx_seq == 0");
        }

        if (cparams.n_ctx != cparams.n_ctx_seq * cparams.n_seq_max) {
            cparams.n_ctx =  cparams.n_ctx_seq * cparams.n_seq_max;
            LLAMA_LOG_WARN("%s: n_ctx is not divisible by n_seq_max - rounding down to %u\n", __func__, cparams.n_ctx);
        }
    }

    LLAMA_LOG_INFO("%s: n_seq_max             = %u\n",   __func__, cparams.n_seq_max);
    LLAMA_LOG_INFO("%s: n_ctx                 = %u\n",   __func__, cparams.n_ctx);
    LLAMA_LOG_INFO("%s: n_ctx_seq             = %u\n",   __func__, cparams.n_ctx_seq);
    LLAMA_LOG_INFO("%s: n_batch               = %u\n",   __func__, cparams.n_batch);
    LLAMA_LOG_INFO("%s: n_ubatch              = %u\n",   __func__, cparams.n_ubatch);
    LLAMA_LOG_INFO("%s: causal_attn           = %d\n",   __func__, cparams.causal_attn);
    LLAMA_LOG_INFO("%s: flash_attn            = %s\n",   __func__, llama_flash_attn_type_name(params.flash_attn_type));
    LLAMA_LOG_INFO("%s: kv_unified            = %s\n",   __func__, cparams.kv_unified ? "true" : "false");
    if (cparams.vbr_dynamic || cparams.vbr_vram_budget_bytes > 0 || cparams.vbr_min_bits > 0.0) {
        LLAMA_LOG_INFO("%s: vbr                    = %s/%s, min_bits=%g, vram_budget=%" PRIu64 "\n",
                __func__,
                cparams.vbr_dynamic ? "dynamic" : "static",
                llama_vbr_ladder(cparams.vbr_codec).name,
                cparams.vbr_min_bits,
                cparams.vbr_vram_budget_bytes);
    }
    LLAMA_LOG_INFO("%s: freq_base             = %.1f\n", __func__, cparams.rope_freq_base);
    LLAMA_LOG_INFO("%s: freq_scale            = %g\n",   __func__, cparams.rope_freq_scale);
    LLAMA_LOG_INFO("%s: n_rs_seq              = %u\n",   __func__, cparams.n_rs_seq);
    LLAMA_LOG_INFO("%s: n_outputs_max         = %u\n",   __func__, cparams.n_outputs_max);
    LLAMA_LOG_INFO("%s: n_outputs_max_per_seq = %u\n",   __func__, cparams.n_outputs_max_per_seq);

    if (cparams.n_ctx_seq < hparams.n_ctx_train) {
        LLAMA_LOG_INFO("%s: n_ctx_seq (%u) < n_ctx_train (%u) -- the full capacity of the model will not be utilized\n",
                __func__, cparams.n_ctx_seq, hparams.n_ctx_train);
    }

    if (cparams.n_ctx_seq > hparams.n_ctx_train) {
        LLAMA_LOG_WARN("%s: n_ctx_seq (%u) > n_ctx_train (%u) -- possible training context overflow\n",
                __func__, cparams.n_ctx_seq, hparams.n_ctx_train);
    }

    if (!hparams.vocab_only) {
        // GPU backends
        for (const auto & dev : model.devices) {
            ggml_backend_t backend = ggml_backend_dev_init(dev.dev, nullptr);
            if (backend == nullptr) {
                throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev.dev)));
            }
            backends.emplace_back(backend);
        }

        // add ACCEL backends (such as BLAS)
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_ACCEL) {
                ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
                if (backend == nullptr) {
                    throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev)));
                }
                backends.emplace_back(backend);
            }
        }

        // add CPU backend
        backend_cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        if (backend_cpu == nullptr) {
            throw std::runtime_error("failed to initialize CPU backend");
        }
        backends.emplace_back(backend_cpu);

        // create a list of the set_n_threads functions in the backends
        for (auto & backend : backends) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
            ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
            if (reg) {
                auto ggml_backend_set_n_threads_fn = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
                if (ggml_backend_set_n_threads_fn) {
                    set_n_threads_fns.emplace_back(backend.get(), ggml_backend_set_n_threads_fn);
                }
            }
        }

        llama_set_abort_callback(this, params.abort_callback, params.abort_callback_data);

        // graph outputs buffer
        {
            // reserve room for speculative verification batches up front: growing the pinned output
            // buffer later costs a cudaFreeHost/cudaMallocHost pair (~60 ms) in the middle of decoding
            const int32_t n_outputs_init = std::min<int32_t>(std::max<int32_t>(params.n_seq_max, LLAMA_OUTPUT_RESERVE_MIN), cparams.n_outputs_max);
            if (output_reserve(n_outputs_init) < (uint32_t) n_outputs_init) {
                throw std::runtime_error("failed to reserve initial output buffer");
            }

            LLAMA_LOG_INFO("%s: %10s  output buffer size = %8.2f MiB\n", __func__,
                    ggml_backend_buffer_name    (buf_output.get()),
                    ggml_backend_buffer_get_size(buf_output.get()) / 1024.0 / 1024.0);
        }
    }

    // init the memory module
    if (!hparams.vocab_only) {
        // Resolve the effective MTP n_ubatch cap before memory creation so persistent
        // SWA/ISWA KV caches (e.g. DeepSeek4 MTP with swa_full=false) size against the
        // actual effective ubatch cap rather than the caller's uncapped n_ubatch.
        if (cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
            std::vector<ggml_backend_t> cur_backends;
            cur_backends.reserve(backends.size());
            for (const auto & backend : backends) {
                cur_backends.push_back(backend.get());
            }
            const bool moe_cache_eligible = llama_model_has_cacheable_moe_weights(
                    model, (llama_moe_cache_mode) cparams.moe_cache_mode,
                    cparams.moe_cache_budget_mib, cur_backends);
            const bool target_moe_cache_eligible = cparams.ctx_other != nullptr &&
                llama_model_has_cacheable_moe_weights(
                    cparams.ctx_other->model,
                    (llama_moe_cache_mode) cparams.ctx_other->cparams.moe_cache_mode,
                    cparams.ctx_other->cparams.moe_cache_budget_mib,
                    cparams.ctx_other->backend_ptrs);
            const bool mtp_moe_cache_active = moe_cache_eligible || target_moe_cache_eligible;
            const uint32_t mtp_ubatch_cap = mtp_moe_cache_active ? 256u : 1024u;
            if (cparams.n_ubatch > mtp_ubatch_cap) {
                cparams.n_ubatch = mtp_ubatch_cap;
                LLAMA_LOG_INFO("%s: MTP n_ubatch capped to %u before memory init (moe_cache=%s)\n",
                        __func__, cparams.n_ubatch, mtp_moe_cache_active ? "on" : "off");
            }
        }

        llama_memory_params params_mem = {
            /*.type_k    =*/ params.type_k,
            /*.type_v    =*/ params.type_v,
            /*.type_idx  =*/ params.type_idx,
            /*.swa_full  =*/ params.swa_full,
            /*.ctx_type  =*/ cparams.ctx_type,
            /*.mem_other =*/ llama_get_memory(cparams.ctx_other),
            /*.compute_backend_for_buft =*/ [this](ggml_backend_buffer_type_t buft) -> ggml_backend_t {
                ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
                if (dev == nullptr) {
                    return nullptr;
                }

                // Under tensor split the context owns one meta backend; the KV allocator hands
                // us each simple child buft. Descend the meta backend to return the child backend
                // whose context actually owns that device's fattn scratch.
                std::function<ggml_backend_t(ggml_backend_t)> find_backend =
                        [&](ggml_backend_t backend) -> ggml_backend_t {
                    if (ggml_backend_is_meta(backend)) {
                        const size_t n = ggml_backend_meta_n_backends(backend);
                        for (size_t i = 0; i < n; ++i) {
                            if (ggml_backend_t found = find_backend(
                                        ggml_backend_meta_simple_backend(backend, i))) {
                                return found;
                            }
                        }
                        return nullptr;
                    }
                    return ggml_backend_get_device(backend) == dev ? backend : nullptr;
                };
                for (const auto & backend : backends) {
                    if (ggml_backend_t found = find_backend(backend.get())) {
                        return found;
                    }
                }
                return nullptr;
            },
        };

        memory.reset(model.create_memory(params_mem, cparams));
        // Arm immediately after create_memory returns: if any later constructor step throws,
        // this member is destroyed before `backends` and unregisters their raw handles safely.
        vbr_shared_scratch_detach_guard_.memory = memory.get();
    }

    // init backends
    if (!hparams.vocab_only) {
        LLAMA_LOG_DEBUG("%s: enumerating backends\n", __func__);

        backend_buft.clear();
        backend_ptrs.clear();
        backend_buf_exp_size.clear();

        for (auto & backend : backends) {
            auto * buft = ggml_backend_get_default_buffer_type(backend.get());
            auto backend_type = ggml_backend_dev_type(ggml_backend_get_device(backend.get()));

            if (backend_type == GGML_BACKEND_DEVICE_TYPE_CPU && !model.devices.empty()) {
                // use the host buffer of the first device CPU for faster transfer of the intermediate state
                const auto & dev = model.devices[0];
                auto * host_buft = ggml_backend_dev_host_buffer_type(dev.dev);
                if (host_buft) {
                    buft = host_buft;
                }
            }

            backend_buft.push_back(buft);
            backend_ptrs.push_back(backend.get());
            backend_buf_exp_size.push_back(0);
        }

        LLAMA_LOG_DEBUG("%s: backend_ptrs.size() = %zu\n", __func__, backend_ptrs.size());

        // TODO: move these checks to ggml_backend_sched
        // enabling pipeline parallelism in the scheduler increases memory usage, so it is only done when necessary
        // MTP drafters decode at most 1+n_draft tokens and alternate graph shapes; every rebuild would
        // rotate the input copies, so their CUDA graphs would never replay
        bool pipeline_parallel =
            cparams.ctx_type != LLAMA_CONTEXT_TYPE_MTP &&
            model.n_devices() > 1 &&
            model.n_gpu_layers() > model.hparams.n_layer_all &&
            model.split_mode() == LLAMA_SPLIT_MODE_LAYER &&
            cparams.offload_kqv &&
            !model.has_tensor_overrides();

        // pipeline parallelism requires support for async compute and events in all devices
        if (pipeline_parallel) {
            for (auto & backend : backends) {
                auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backend.get()));
                if (dev_type == GGML_BACKEND_DEVICE_TYPE_CPU) {
                    // ignore CPU backend
                    // TODO: should we ignore ACCEL types too?
                    continue;
                }
                auto * dev = ggml_backend_get_device(backend.get());
                ggml_backend_dev_props props;
                ggml_backend_dev_get_props(dev, &props);
                if (!props.caps.async || !props.caps.events) {
                    // device does not support async compute or events
                    pipeline_parallel = false;
                    break;
                }
            }
        }

        cparams.pipeline_parallel = pipeline_parallel;

        if (cparams.pipeline_parallel) {
            LLAMA_LOG_INFO("%s: pipeline parallelism enabled\n", __func__);
        }

        // turbo3/turbo4 KV cache stores data in FWHT-rotated space.
        // Q pre-rotation and V inverse rotation are only implemented in the Flash Attention path.
        // Without FA, attention computes dot(Q_unrotated, K_rotated) = garbage.
        // Must enable FA BEFORE sched_reserve() so the scheduler knows FA is required
        // and builds the graph plan with FA ops on GPU from the start.
        {
            const bool turbo_k = ggml_is_turbo_kv_type(params.type_k);
            const bool turbo_v = ggml_is_turbo_kv_type(params.type_v);
            const bool vbr_layer_schedule = turbo_vbr_layer_schedule_enabled();
            // Dynamic VBR may enter at F16 (so no turbo types exist yet) and later flip tensors
            // to turbo. All dynamic entries require the same FA-only decode/VMM contract.
            const bool needs_device_fa = cparams.offload_kqv &&
                (turbo_k || turbo_v || vbr_layer_schedule || params.vbr_dynamic);
            if (needs_device_fa) {
                if (!cparams.flash_attn) {
                    LLAMA_LOG_WARN("%s: turbo/VBR KV cache requires Flash Attention — enabling automatically\n", __func__);
                    cparams.flash_attn = true;
                }
                cparams.auto_fa = false;  // turbo/VBR requires FA — don't let sched_reserve override
            }
        }

        sched_reserve();

        if (!cparams.flash_attn) {
            if (ggml_is_quantized(params.type_v)) {
                throw std::runtime_error("quantized V cache was requested, but this requires Flash Attention");
            }
        }
    }

    // Initialize the full vocabulary token ids for backend samplers.
    {
        const int n_vocab = model.vocab.n_tokens();

        sampling.token_ids_full_vocab.resize(n_vocab);
        for (int i = 0; i < n_vocab; ++i) {
            sampling.token_ids_full_vocab[i] = i;
        }
    }

    // Co-tenancy presence: every fork process holding device memory publishes a
    // marker - vbr:0 here for the general case (peers scale their headroom by the census:
    // this process's lazy CUDA pools are real pressure too). A VBR cache in this process
    // REPUBLISHES vbr:1 with offers from its scan path; publish-if-absent keeps a later
    // non-VBR context (draft model) from downgrading it. Beats ride the decode path.
    for (const auto & d : model.devices) {
        if (d.is_meta || d.dev == nullptr) {
            continue;
        }
        ggml_backend_dev_props props;
        ggml_backend_dev_get_props(d.dev, &props);
        if (props.device_id != nullptr) {
            vram_marker_busids_.push_back(props.device_id);
            if (!llama_vram_marker_present(props.device_id)) {
                llama_vram_marker_fields f = {};
                f.vbr      = 0;
                f.serviced = llama_vram_marker_serviced_flag() ? 1u : 0u;
                llama_vram_marker_publish(props.device_id, f);
            }
        }
    }

    if (memory != nullptr && memory->vbr_ledger_tree_active() && llama_vram_ledger_armed()) {
        bool expected = false;
        if (!g_vbr_ledger_tree_owned.compare_exchange_strong(expected, true)) {
            throw std::runtime_error(
                    "multiple independent dynamic-VBR contexts in one process are unsupported: "
                    "the co-tenancy ledger has one marker identity per process");
        }
        vram_ledger_tree_owned_ = true;
    }
}

// Aux projection graph state for the DFlash projected cross-KV cache: one lazily
// built fixed-width graph per chunk-width bucket, reused across draft calls on a
// private gallocr so the main drafter graph's scheduler reuse is never disturbed.
struct dflash_crosskv_proj {
    ggml_backend_t backend = nullptr;

    struct graph_slot {
        ggml_context * ctx = nullptr;
        ggml_cgraph  * gf  = nullptr;
        ggml_gallocr_t galloc = nullptr;
        ggml_tensor * in_x = nullptr;
        std::vector<ggml_tensor *> out_k;
        std::vector<ggml_tensor *> out_v;
    };
    std::map<int, graph_slot> graphs; // chunk width -> graph

    ~dflash_crosskv_proj() {
        for (auto & it : graphs) {
            if (it.second.galloc) ggml_gallocr_free(it.second.galloc);
            if (it.second.ctx)    ggml_free(it.second.ctx);
        }
    }
};

llama_context::~llama_context() {
    // Disarm any target context borrowing this drafter and wait for any in-flight deferred
    // carry to finish before draining or freeing this context's backends and events.
    if (dflash_lifetime) {
        std::unique_lock<std::mutex> lock(dflash_lifetime->mtx);
        dflash_lifetime->ctx = nullptr;
        dflash_lifetime->cv.wait(lock, [&]() { return dflash_lifetime->active_users == 0; });
    }

    // Context teardown is a terminal lifecycle boundary. Drain pending decode work while both the
    // scheduler and memory tree are still alive, so deferred VBR work reaches its normal fence and
    // pending asynchronous copies into the output buffers finish before those buffers are freed.
    synchronize();

    if (dflash_carry_event != nullptr) {
        ggml_backend_event_free(dflash_carry_event);
        dflash_carry_event = nullptr;
    }
    for (auto & ev : dflash_carry_events_meta) {
        if (ev != nullptr) {
            ggml_backend_event_free(ev);
        }
    }
    dflash_carry_events_meta.clear();

    if (mtp_h_feed_done_event != nullptr) {
        ggml_backend_event_free(mtp_h_feed_done_event);
        mtp_h_feed_done_event = nullptr;
    }
    if (mtp_h_stage_ready_event != nullptr) {
        ggml_backend_event_free(mtp_h_stage_ready_event);
        mtp_h_stage_ready_event = nullptr;
    }
    if (mtp_h_stage_read_done_event != nullptr) {
        if (mtp_h_stage_read_done_armed) {
            ggml_backend_event_synchronize(mtp_h_stage_read_done_event);
            mtp_h_stage_read_done_armed = false;
        }
        ggml_backend_event_free(mtp_h_stage_read_done_event);
        mtp_h_stage_read_done_event = nullptr;
    }

    delete crosskv_proj;

    // Training allocates additional graphs through the scheduler.
    if (!model.hparams.no_alloc && !opt_ctx) {
        for (size_t i = 0; i < backend_ptrs.size(); ++i) {
            ggml_backend_t             backend = backend_ptrs[i];
            ggml_backend_buffer_type_t buft    = backend_buft[i];

            const size_t size_exp = backend_buf_exp_size[i];
            const size_t size_act = ggml_backend_sched_get_buffer_size(sched.get(), backend);
            if (size_exp == size_act) {
                LLAMA_LOG_DEBUG("%s: %10s compute buffer size is %8.4f MiB, matches expectation of %8.4f MiB\n",
                    __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
            } else {
                LLAMA_LOG_WARN("%s: %10s compute buffer size of %8.4f MiB, does not match expectation of %8.4f MiB\n",
                    __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
            }
        }
    }
    ggml_opt_free(opt_ctx);
    if (vram_ledger_tree_owned_) {
        g_vbr_ledger_tree_owned.store(false);
    }
}

void llama_context::resolve_fused_ops(const llama_memory_context_i * mctx, uint32_t n_seqs) {
    const char * func = __func__;
    auto resolve = [&](const llm_fused_op_probe & probe, bool & enabled) {
        if (!enabled) {
            return;
        }

        const uint32_t n_tokens_probe = probe.n_tokens_per_seq*n_seqs;

        auto * gf = graph_reserve(n_tokens_probe, n_seqs, n_tokens_probe, mctx, true);
        if (!gf) {
            throw std::runtime_error(std::string("failed to reserve graph for ") + probe.name + " check");
        }

        bool device_mismatch = false;
        for (const auto & node : get_gf_res_reserve()->get_fused_nodes()) {
            if (node.op != probe.op) {
                continue;
            }

            GGML_ASSERT(node.il >= 0);

            ggml_backend_t backend_fused = ggml_backend_sched_get_tensor_backend(sched.get(), node.tensor);
            ggml_backend_dev_t device_fused = backend_fused ? ggml_backend_get_device(backend_fused) : nullptr;

            // TODO: make this descriptor-specific; model.dev_layer() preserves the current behavior,
            // but is still wrong for cases like --no-kv-offload.
            ggml_backend_dev_t device_layer = model.dev_layer(node.il);

            // the scheduler only places a node where it is supported, so missing support shows as a
            // fall back to the CPU; a CPU layer's node offloaded to a GPU (large batches) is supported
            if (device_fused != device_layer &&
                    (!device_fused || ggml_backend_dev_type(device_fused) == GGML_BACKEND_DEVICE_TYPE_CPU)) {
                LLAMA_LOG_WARN("%s: layer %d is assigned to device %s but %s "
                        "is assigned to device %s (usually due to missing support)\n",
                        func, node.il,
                        device_layer ? ggml_backend_dev_name(device_layer) : "none",
                        probe.name,
                        device_fused ? ggml_backend_dev_name(device_fused) : "none");
                device_mismatch = true;
                break;
            }
        }

        if (device_mismatch) {
            enabled = false;
            LLAMA_LOG_WARN("%s: %s not supported, set to disabled\n", func, probe.name);
        } else {
            enabled = true;
            LLAMA_LOG_INFO("%s: %s enabled\n", func, probe.name);
        }
    };

    if (cparams.auto_fa) {
        resolve(llm_fused_op_flash_attn_probe, cparams.flash_attn);
        cparams.auto_fa = false;
    }

    if (cparams.auto_fgdn) {
        LLAMA_LOG_INFO("%s: resolving fused Gated Delta Net support:\n", func);
        resolve(llm_fused_op_gdn_ar_probe, cparams.fused_gdn_ar);
        resolve(llm_fused_op_gdn_ch_probe, cparams.fused_gdn_ch);
        cparams.auto_fgdn = false;
    }

    if (cparams.auto_flid) {
        LLAMA_LOG_INFO("%s: resolving fused Lightning Indexer support:\n", func);
        resolve(llm_fused_op_lid_probe, cparams.fused_lid);
        cparams.auto_flid = false;
    }

    if (cparams.auto_fhc) {
        LLAMA_LOG_INFO("%s: resolving fused DeepSeek V4 HC support:\n", func);
        resolve(llm_fused_op_dsv4_hc_pre_probe,  cparams.fused_dsv4_hc_pre);
        resolve(llm_fused_op_dsv4_hc_comb_probe, cparams.fused_dsv4_hc_comb);
        resolve(llm_fused_op_dsv4_hc_post_probe, cparams.fused_dsv4_hc_post);
        // probed last: while it is on, the probe graphs above would not contain the HC pre ops
        cparams.fused_dsv4_hc_mix = true;
        resolve(llm_fused_op_dsv4_hc_mix_probe,  cparams.fused_dsv4_hc_mix);
        cparams.auto_fhc = false;
    }
}

static bool llama_model_has_cacheable_moe_weights(
        const llama_model & model, llama_moe_cache_mode mode, size_t budget_mib,
        const std::vector<ggml_backend_t> & backends) {
    if (mode == LLAMA_MOE_CACHE_MODE_OFF ||
        !ggml_moe_cache.query_config || !ggml_moe_cache.query_device ||
        !ggml_moe_cache.query_shape) {
        return false;
    }

    ggml_moe_cache_config config = {};
    const int automatic = mode == LLAMA_MOE_CACHE_MODE_UNSPECIFIED
        ? -1 : mode == LLAMA_MOE_CACHE_MODE_AUTO;
    if (!ggml_moe_cache.query_config(automatic, budget_mib, &config)) {
        return false;
    }

    std::vector<int32_t> physical_devices;
    size_t min_expert_bytes = 0;
    const auto add_device = [&](ggml_backend_dev_t device) {
        if (!device) {
            return;
        }
        ggml_moe_cache_device_caps caps = {};
        if (!ggml_moe_cache.query_device(device, &config, &caps) ||
            std::find(physical_devices.begin(), physical_devices.end(),
                    caps.physical_device) != physical_devices.end()) {
            return;
        }
        physical_devices.push_back(caps.physical_device);
        min_expert_bytes = std::max(min_expert_bytes, caps.min_expert_bytes);
    };
    for (ggml_backend_t backend : backends) {
        if (!backend) {
            continue;
        }
        ggml_backend_dev_t device = ggml_backend_get_device(backend);
        if (ggml_backend_dev_is_meta(device)) {
            const size_t n_devices = ggml_backend_meta_dev_n_devs(device);
            for (size_t i = 0; i < n_devices; ++i) {
                add_device(ggml_backend_meta_dev_simple_dev(device, i));
            }
        } else {
            add_device(device);
        }
    }
    if ((int) physical_devices.size() < config.min_devices) {
        return false;
    }

    for (const auto & entry : model.tensors_by_name) {
        const std::string & name = entry.first;
        const ggml_tensor * tensor = entry.second;
        if (!tensor || (name.find("_exps") == std::string::npos &&
                        name.find("_chexps") == std::string::npos) ||
            ggml_n_dims(tensor) != 3 || tensor->ne[0] <= 0 ||
            tensor->ne[1] <= 0 || tensor->ne[2] <= 0 ||
            tensor->nb[2] < ggml_moe_cache_effective_min_expert_bytes(tensor->type,
                config.min_expert_explicit, min_expert_bytes)) {
            continue;
        }

        ggml_backend_buffer_t buffer = tensor->view_src
            ? tensor->view_src->buffer : tensor->buffer;
        if (!buffer || !ggml_backend_buffer_is_host(buffer) ||
            ggml_backend_buffer_get_usage(buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
            continue;
        }

        ggml_moe_cache_shape_caps shape = {};
        if (ggml_moe_cache.query_shape(
                    tensor->type, tensor->ne[0], tensor->ne[1], tensor->ne[2],
                    tensor->nb[2], &shape)) {
            const size_t slab_bytes = std::max(
                    shape.pool_bytes, config.minimum_slab_bytes);
            if (config.budget_bytes > 0 &&
                (shape.scratch_bytes > config.budget_bytes ||
                 slab_bytes > config.budget_bytes - shape.scratch_bytes)) {
                continue;
            }
            return true;
        }
    }
    return false;
}

static bool llama_host_weight(const ggml_tensor * tensor) {
    if (!tensor) return false;
    const ggml_backend_buffer_t buffer = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    return buffer && ggml_backend_buffer_is_host(buffer);
}

static bool llama_model_has_host_exl3_experts(const llama_model & model) {
    for (const auto & layer : model.layers) {
        for (const ggml_tensor * tensor : {
                layer.ffn_up_exps, layer.ffn_gate_exps, layer.ffn_down_exps, layer.ffn_gate_up_exps,
                layer.ffn_up_chexps, layer.ffn_gate_chexps, layer.ffn_down_chexps}) {
            if (llama_host_weight(tensor) && ggml_type_is_exl3(tensor->type)) {
                return true;
            }
        }
    }
    return false;
}

static int llama_moe_cache_expert_parallel(const llama_model & model, int requested) {
    if (requested == 0) {
        return 0;
    }
    if (!model.expert_banks.empty()) {
        // Group-local expert IDs cannot form the canonical up/gate/down bundle
        // required by fanout. Keep ordinary multi-device cache admission alive.
        LLAMA_LOG_WARN("MoE cache: mixed-precision expert banks use ordinary multi-device cache routing; fused expert fanout disabled\n");
        return 0;
    }
    if (llama_model_has_host_exl3_experts(model)) {
        // The fused bundle path has no EXL3 kernel, and fanout suppresses
        // the per-node path that does: every expert would stay on the CPU.
        LLAMA_LOG_WARN("MoE cache: EXL3 experts use ordinary multi-device cache routing; fused expert fanout disabled\n");
        return 0;
    }
    for (const auto & layer : model.layers) {
        for (const auto & pair : {
                std::make_pair(layer.ffn_up_exps, layer.ffn_gate_exps),
                std::make_pair(layer.ffn_up_chexps, layer.ffn_gate_chexps)}) {
            if (llama_host_weight(pair.first) && llama_host_weight(pair.second) &&
                    pair.first->type != pair.second->type) {
                // Expert fanout currently requires a fused up/gate/down bundle
                // and suppresses ordinary cache admission. Mixed up/gate quants
                // cannot form that bundle; retain ordinary multi-device routing
                // instead of silently leaving every expert on the CPU (#141).
                LLAMA_LOG_WARN("MoE cache: asymmetric up/gate types (%s/%s) use ordinary multi-device cache routing; fused expert fanout disabled\n",
                        ggml_type_name(pair.first->type), ggml_type_name(pair.second->type));
                return 0;
            }
        }
    }
    return requested;
}

static int llama_graph_n_input_tensors(ggml_cgraph * gf) {
    std::unordered_map<const ggml_tensor *, std::vector<ggml_tensor *>> users;
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        ggml_tensor * node = ggml_graph_node(gf, i);
        if (node->flags & GGML_TENSOR_FLAG_INPUT) {
            users[node].push_back(node);
        }
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            ggml_tensor * src = node->src[j];
            if (src && (src->flags & GGML_TENSOR_FLAG_INPUT)) {
                users[src].push_back(node);
            }
        }
    }
    for (const auto & [tensor, nodes] : users) {
        GGML_ASSERT(tensor->op == GGML_OP_NONE);
        for (const ggml_tensor * node : nodes) {
            LLAMA_LOG_DEBUG("%s: input tensor '%32s' [%s, ne = { %5" PRId64 ", %5" PRId64 ", %5" PRId64 ", %5" PRId64 " }] is used by node '%s' (%s)\n",
                    __func__, tensor->name, ggml_type_name(tensor->type),
                    tensor->ne[0], tensor->ne[1], tensor->ne[2], tensor->ne[3],
                    node->name, ggml_op_name(node->op));
        }
    }
    return (int) users.size();
}

uint32_t llama_context::effective_reserve_n_seqs(const llama_memory_context_i * mctx) const {
    const uint32_t capacity = mctx
        ? mctx->get_max_graph_seqs()
        : std::numeric_limits<uint32_t>::max();
    const uint32_t n_seqs = std::min(cparams.n_seq_max, capacity);

    if (n_seqs == 0) {
        LLAMA_LOG_ERROR("%s: memory context has zero graph-sequence capacity\n", __func__);
        return 0;
    }
    if (n_seqs > (uint32_t) LLAMA_MAX_SEQ) {
        LLAMA_LOG_ERROR("%s: synthetic graph reserve requires %u sequences, exceeding LLAMA_MAX_SEQ=%u\n",
                __func__, n_seqs, (uint32_t) LLAMA_MAX_SEQ);
        return 0;
    }
    if (n_seqs < cparams.n_seq_max) {
        LLAMA_LOG_DEBUG("%s: reducing synthetic reserve sequences from %u to %u for current memory capacity\n",
                __func__, cparams.n_seq_max, n_seqs);
    }

    return n_seqs;
}

void llama_context::sched_reserve() {
    if (!sched_need_reserve && !sched_need_sampler_reserve) {
        return;
    }

    // Capacity discovery is a side-effect-free preflight. A refusal or exception
    // leaves the current scheduler, graph results, buffers, and retry latch intact.
    llama_memory_context_ptr mctx;
    if (memory) {
        mctx = memory->init_full();
        if (!mctx || mctx->get_status() != LLAMA_MEMORY_STATUS_SUCCESS) {
            throw std::runtime_error("failed to initialize full memory context for graph reserve");
        }
    }

    const uint32_t n_seqs = effective_reserve_n_seqs(mctx.get());
    if (n_seqs == 0) {
        throw std::runtime_error("memory context is unavailable for graph reserve");
    }

    LLAMA_LOG_INFO("%s: reserving ...\n", __func__);

    synchronize();

    const int64_t t_start_us = ggml_time_us();

    const bool moe_cache_eligible = llama_model_has_cacheable_moe_weights(
            model, (llama_moe_cache_mode)cparams.moe_cache_mode,
            cparams.moe_cache_budget_mib, backend_ptrs);

    // An MTP context runs one block over the target's hidden rows: a target-sized ubatch only grows
    // its compute buffer, crowding out the target's expert cache. Keep the tight 256 cap when an
    // MoE cache is actually eligible on either the MTP or target context (whether via explicit or
    // provider-supplied budget); otherwise allow up to 1024 so prompt prefill runs in fewer micro-batches.
    if (cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
        const bool target_moe_cache_eligible = cparams.ctx_other != nullptr &&
            llama_model_has_cacheable_moe_weights(
                cparams.ctx_other->model,
                (llama_moe_cache_mode) cparams.ctx_other->cparams.moe_cache_mode,
                cparams.ctx_other->cparams.moe_cache_budget_mib,
                cparams.ctx_other->backend_ptrs);
        const bool mtp_moe_cache_active = moe_cache_eligible || target_moe_cache_eligible;
        const uint32_t mtp_ubatch_cap = mtp_moe_cache_active ? 256u : 1024u;
        if (cparams.n_ubatch > mtp_ubatch_cap) {
            cparams.n_ubatch = mtp_ubatch_cap;
            LLAMA_LOG_INFO("%s: MTP n_ubatch capped to %u (moe_cache=%s)\n",
                    __func__, cparams.n_ubatch, mtp_moe_cache_active ? "on" : "off");
        }
    }

    const uint32_t n_tokens = std::min(cparams.n_ctx, cparams.n_ubatch);

    const size_t max_nodes = this->graph_max_nodes(n_tokens);

    LLAMA_LOG_DEBUG("%s: max_nodes = %zu\n", __func__, max_nodes);
    const ggml_moe_cache_mode moe_cache_mode = moe_cache_eligible
        ? (ggml_moe_cache_mode)cparams.moe_cache_mode : GGML_MOE_CACHE_MODE_OFF;
    const int moe_cache_expert_parallel = moe_cache_eligible
        ? llama_moe_cache_expert_parallel(model, cparams.moe_cache_expert_parallel) : 0;
    moe_cache_prompt_ubatch = 0;
    if (moe_cache_eligible && llama_model_has_host_exl3_experts(model)) {
        ggml_moe_cache_config config = {};
        const int automatic = cparams.moe_cache_mode == LLAMA_MOE_CACHE_MODE_UNSPECIFIED
            ? -1 : cparams.moe_cache_mode == LLAMA_MOE_CACHE_MODE_AUTO;
        if (ggml_moe_cache.query_config(automatic, cparams.moe_cache_budget_mib, &config) && config.max_batch > 0) {
            // The split pays while cache hits outweigh the extra passes, and the
            // hit rate follows the VRAM available for experts: measured break-even
            // is about 40 / 110 / 340 prompt tokens on 1 / 2 / 4 24 GB devices.
            constexpr uint32_t prompt_tokens_per_device = 48;
            uint32_t n_gpu = 0;
            for (ggml_backend_t backend : backend_ptrs) {
                const auto type = ggml_backend_dev_type(ggml_backend_get_device(backend));
                n_gpu += type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU;
            }
            moe_cache_prompt_ubatch = config.max_batch;
            moe_cache_prompt_tokens = prompt_tokens_per_device * n_gpu;
        }
    }
    const char * moe_cache_requested = "provider";
    switch (cparams.moe_cache_mode) {
        case LLAMA_MOE_CACHE_MODE_OFF:  moe_cache_requested = "off";  break;
        case LLAMA_MOE_CACHE_MODE_AUTO: moe_cache_requested = "auto"; break;
        case LLAMA_MOE_CACHE_MODE_ON:   moe_cache_requested = "budget"; break;
        case LLAMA_MOE_CACHE_MODE_UNSPECIFIED: break;
    }
    LLAMA_LOG_INFO("%s: MoE cache requested=%s resolved=%s\n",
            __func__, moe_cache_requested,
            moe_cache_eligible ? moe_cache_requested : "off");

    // A sampler-only change rebuilds the graph, but can keep sufficient allocation
    // capacity. Other reservation reasons retain their original allocation lifecycle.
    const bool reuse_sched = !sched_need_reserve && sched &&
        !moe_cache_eligible && !cparams.pipeline_parallel &&
        ggml_backend_sched_get_n_copies(sched.get()) == 1 && sched_max_nodes >= max_nodes;
    if (reuse_sched && gf_res_reserve &&
        std::all_of(gf_res_prev.begin(), gf_res_prev.end(), [&](const auto & res) {
            return !res || res->get_max_nodes() == (int64_t) max_nodes;
        }) &&
        gf_res_reserve->get_max_nodes() == (int64_t) max_nodes) {
        invalidate_graph_results();
        gf_res_reserve->reset();
    } else {
        for (auto & res : gf_res_prev) { res.reset(); }
        gf_res_prev_alloc.fill(false);
        gf_res_reserve.reset(new llm_graph_result(max_nodes));
    }
    if (reuse_sched) {
        ggml_backend_sched_reset(sched.get());
    } else {
        sched.reset(ggml_backend_sched_new(backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), max_nodes, cparams.pipeline_parallel, cparams.op_offload));
        sched_max_nodes = max_nodes;
    }
    ggml_backend_sched_set_moe_cache(
            sched.get(), moe_cache_mode,
            cparams.moe_cache_budget_mib,
            cparams.moe_cache_max_devices,
            cparams.moe_cache_device,
            moe_cache_expert_parallel,
            cparams.moe_cache_cpu_overlap,
            cparams.moe_cache_profile_path.empty() ? nullptr :
                cparams.moe_cache_profile_path.c_str());
    ggml_backend_sched_set_moe_cache_warmup(sched.get(), cparams.warmup);

    // avoid reserving graphs with zero outputs - assume one output per sequence
    const int n_outputs = n_seqs;

    LLAMA_LOG_DEBUG("%s: worst-case: n_tokens = %d, n_seqs = %d, n_outputs = %d\n", __func__, n_tokens, n_seqs, n_outputs);

    if (cparams.auto_fgdn) {
        // Fused GDN kernels are only tested on NVIDIA CUDA. Disable on ROCm/MUSA/other.
        bool have_cuda_gpu = false;
        ggml_backend_dev_t gpu_dev = nullptr;
        if (ggml_backend_t gpu_backend = find_gpu_backend()) {
            gpu_dev = ggml_backend_get_device(gpu_backend);
        } else if (ggml_backend_t meta_backend = find_meta_backend()) {
            // --split-mode tensor: the compute device is the meta device, which
            // find_gpu_backend rejects by type — judge by its first simple device
            // (the meta backend has a dedicated GDN split handler, head-parallel)
            gpu_dev = ggml_backend_meta_dev_simple_dev(ggml_backend_get_device(meta_backend), 0);
        }
        if (gpu_dev) {
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(gpu_dev);
            const char * reg_name = ggml_backend_reg_name(reg);
            if (reg_name && (strncmp(reg_name, "CUDA", 4) == 0 || strncmp(reg_name, "ROCm", 4) == 0)) {
                // HIP builds register as "ROCm": the fused-GDN path compiles and runs there
                // (validated on RDNA3, buun-llama-cpp#69) — the CUDA-only name check was
                // silently dropping AMD to the decomposed ops (~9% generation speed)
                have_cuda_gpu = true;
            }
        }

        if (!have_cuda_gpu) {
            cparams.fused_gdn_ar = false;
            cparams.fused_gdn_ch = false;
            cparams.auto_fgdn    = false;
            LLAMA_LOG_INFO("%s: fused Gated Delta Net disabled (non-CUDA backend)\n", __func__);
        }
    }

    resolve_fused_ops(mctx.get(), n_seqs);

    // reserve worst-case graph
    // when logits_all is false, reserve for n_seqs outputs only to save VRAM on big-vocab models
    // DFlash drafters only run large ubatches in embedding-injection mode (which returns before
    // lm_head and selector); token drafting runs at most one block per sequence (+ fused inject
    // rows). Reserving a full n_ubatch=512 token graph would waste ~800 MiB of compute VRAM.
    const bool     reserve_all_outputs = cparams.logits_all || cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP || cparams.embeddings || cparams.pooling_type != LLAMA_POOLING_TYPE_NONE;
    const uint32_t n_tokens_pp = (model.arch == LLM_ARCH_DFLASH)
        ? std::min<uint32_t>(n_tokens, std::max<uint32_t>(64u, (n_seqs + 1u) * (uint32_t) std::max<int64_t>(16,
              cparams.dflash_block_size > 0 ? cparams.dflash_block_size : model.hparams.dflash_block_size)))
        : n_tokens;
    const uint32_t n_outputs_pp = std::min(reserve_all_outputs ? n_tokens_pp : n_seqs, cparams.n_outputs_max);

    int n_splits_pp        = -1;
    int n_nodes_pp         = -1;
    int n_inputs_pp        = -1;
    int n_input_tensors_pp = -1;

    int n_splits_tg        = -1;
    int n_nodes_tg         = -1;
    int n_inputs_tg        = -1;
    int n_input_tensors_tg = -1;

    // Inkling-2 DSpark: allocate persistent per-sequence f_rnn state [n_embd, n_seq_max] F32
    // on the drafter's primary backend before graph_reserve() builds the first draft graph.
    if (model.dspark_markov_dflare_norm != nullptr && cparams.dspark_f_rnn == nullptr && !backend_buft.empty()) {
        ggml_init_params fip = { 2 * ggml_tensor_overhead(), nullptr, true };
        ggml_context * fctx = ggml_init(fip);
        const uint32_t f_rnn_cols = std::max<uint32_t>(1, cparams.kv_unified ? LLAMA_MAX_SEQ : cparams.n_seq_max);
        ggml_tensor * f_rnn = ggml_new_tensor_2d(fctx, GGML_TYPE_F32, model.hparams.n_embd, f_rnn_cols);
        ggml_format_name(f_rnn, "dspark_f_rnn");
        ggml_backend_buffer_t fbuf = model.hparams.no_alloc
            ? ggml_backend_buft_alloc_buffer(backend_buft[0], 0)
            : ggml_backend_alloc_ctx_tensors_from_buft(fctx, backend_buft[0]);
        if (fbuf) {
            if (model.hparams.no_alloc) {
                f_rnn->buffer = fbuf;
            } else {
                ggml_backend_buffer_clear(fbuf, 0);
            }
            dspark_f_rnn_ctx.reset(fctx);
            dspark_f_rnn_buf.reset(fbuf);
            cparams.dspark_f_rnn = f_rnn;
        } else {
            ggml_free(fctx);
            throw std::runtime_error("failed to allocate DSpark f_rnn state buffer");
        }
    }

    // reserve pp (prompt processing) graph first so that buffers are only allocated once
    {
        auto * gf = graph_reserve(n_tokens_pp, n_seqs, n_outputs_pp, mctx.get(),
                model.hparams.no_alloc, model.hparams.no_alloc ? backend_buf_exp_size.data() : nullptr);
        if (!gf) {
            if (cparams.pipeline_parallel) {
                LLAMA_LOG_WARN("%s: compute buffer allocation failed, retrying without pipeline parallelism\n", __func__);
                cparams.pipeline_parallel = false;
                sched.reset(ggml_backend_sched_new(backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), max_nodes, false, cparams.op_offload));
                sched_max_nodes = max_nodes;
                ggml_backend_sched_set_moe_cache(
                        sched.get(), moe_cache_mode,
                        cparams.moe_cache_budget_mib,
                        cparams.moe_cache_max_devices,
                        cparams.moe_cache_device,
                        moe_cache_expert_parallel,
                        cparams.moe_cache_cpu_overlap,
                        cparams.moe_cache_profile_path.empty() ? nullptr :
                            cparams.moe_cache_profile_path.c_str());
                ggml_backend_sched_set_moe_cache_warmup(sched.get(), cparams.warmup);
                gf = graph_reserve(n_tokens_pp, n_seqs, n_outputs_pp, mctx.get());
            }
            if (!gf) {
                throw std::runtime_error("failed to allocate compute pp buffers");
            }
        }

        n_splits_pp        = ggml_backend_sched_get_n_splits(sched.get());
        n_nodes_pp         = ggml_graph_n_nodes(gf);
        n_inputs_pp        = get_gf_res_reserve()->inputs.size();
        n_input_tensors_pp = this->n_input_tensors;
    }

    // reserve with tg (token generation) graph to get the number of splits and nodes
    if (cparams.training) {
        // no tg graph for training
        n_splits_tg = n_splits_pp;
        n_nodes_tg  = n_nodes_pp;
    } else {
        auto * gf = graph_reserve(n_seqs, n_seqs, n_seqs, mctx.get(), model.hparams.no_alloc);
        if (!gf) {
            throw std::runtime_error("failed to allocate compute tg buffers");
        }

        n_splits_tg        = ggml_backend_sched_get_n_splits(sched.get());
        n_nodes_tg         = ggml_graph_n_nodes(gf);
        n_inputs_tg        = get_gf_res_reserve()->inputs.size();
        n_input_tensors_tg = this->n_input_tensors;
    }

    // reserve again with pp graph to avoid ggml-alloc reallocations during inference
    {
        // TODO: the worst case graph is not always reached for `n_seqs > 1`
        //       need to implement a more robust mechanism that tries a few different inputs and analyzes the results
        ggml_cgraph * gf = nullptr;
        switch (model.arch) {
            case LLM_ARCH_KIMI_LINEAR:
            case LLM_ARCH_MINIMAX_01:
                // [TAG_RESERVE_DIAG_DECAY]
                // the `inp_diag_decay` tensor size scales with `n_seq_tokens^2` which
                // makes `n_seqs == 1` use more memory for the compute graph compared to `n_seqs > 1`
                gf = graph_reserve(n_tokens, 1,      n_outputs_pp, mctx.get(), model.hparams.no_alloc);
                break;
            default:
                gf = graph_reserve(n_tokens_pp, n_seqs, n_outputs_pp, mctx.get(), model.hparams.no_alloc);
        };
        if (!gf) {
            throw std::runtime_error("failed to allocate compute pp buffers");
        }
    }

    for (size_t i = 0; i < backend_ptrs.size(); ++i) {
        ggml_backend_t             backend = backend_ptrs[i];
        ggml_backend_buffer_type_t buft    = backend_buft[i];
        if (!model.hparams.no_alloc) {
            backend_buf_exp_size[i] = ggml_backend_sched_get_buffer_size(sched.get(), backend);
        }
        if (backend_buf_exp_size[i] > 1) {
            LLAMA_LOG_INFO("%s: %10s compute buffer size = %8.2f MiB\n", __func__,
                    ggml_backend_buft_name(buft),
                    backend_buf_exp_size[i] / 1024.0 / 1024.0);
        }
    }

    {
        const bool diff = n_nodes_pp != n_nodes_tg || n_splits_pp != n_splits_tg ||
                          n_inputs_pp != n_inputs_tg || n_input_tensors_pp != n_input_tensors_tg;

        const auto val = [diff](int v_pp, int v_tg) -> std::string {
            return diff ? format("%d / %d", v_pp, v_tg) : format("%d", v_pp);
        };

        LLAMA_LOG_INFO("%s: graph%s: nodes = %s, splits = %s, input objects = %s, input tensors = %s\n",
                __func__,
                diff ? format(" (pp bs=%d, tg bs=%d)", n_tokens, n_seqs).c_str() : "",
                val(n_nodes_pp, n_nodes_tg).c_str(),
                val(n_splits_pp, n_splits_tg).c_str(),
                val(n_inputs_pp, n_inputs_tg).c_str(),
                val(n_input_tensors_pp, n_input_tensors_tg).c_str());
    }

    const int64_t t_end_us = ggml_time_us();

    LLAMA_LOG_INFO("%s: reserve took %.2f ms, sched copies = %d\n",
            __func__, (t_end_us - t_start_us)/1000.0, ggml_backend_sched_get_n_copies(sched.get()));
    dflash_cross_reserved_bucket = cross.n_enc;
    sched_need_reserve = false;
    sched_need_sampler_reserve = false;
}

// EXP: LLAMA_DECODE_TRACE. The caller's time since the last decode on this thread
// returned, and the part of it spent waiting in synchronize().
static thread_local int64_t g_dtr_last_return_us = 0;
static thread_local int64_t g_dtr_sync_us = 0;

void llama_context::dtr_mark(int phase) {
    if (dtr_every <= 0) {
        return;
    }
    const int64_t t = ggml_time_us();
    dtr_cur[phase] += t - dtr_t;
    dtr_t = t;
}

void llama_context::dtr_begin() {
    if (dtr_every <= 0) {
        return;
    }
    dtr_t = ggml_time_us();
    std::fill(std::begin(dtr_cur), std::end(dtr_cur), 0);
    dtr_inputs_cur.clear();
    dtr_ubatches = 0;
    if (g_dtr_last_return_us > 0) {
        dtr_cur[DTR_SYNC] = g_dtr_sync_us;
        dtr_cur[DTR_GAP]  = dtr_t - g_dtr_last_return_us - g_dtr_sync_us;
    }
    g_dtr_sync_us = 0;
}

void llama_context::dtr_end(uint32_t n_tokens) {
    if (dtr_every <= 0) {
        return;
    }
    dtr_mark(DTR_TAIL);
    g_dtr_last_return_us = dtr_t;
    g_dtr_sync_us = 0;
    // prompt chunks and the first decode after an idle wait are not steady decode
    if (dtr_ubatches != 1 || dtr_cur[DTR_GAP] + dtr_cur[DTR_SYNC] > 200000) {
        return;
    }
    for (int i = 0; i < DTR_COUNT; ++i) {
        dtr_win[i] += dtr_cur[i];
    }
    for (const auto & in : dtr_inputs_cur) {
        auto it = std::find_if(dtr_inputs_win.begin(), dtr_inputs_win.end(),
                [&](const auto & w) { return w.first == in.first; });
        if (it == dtr_inputs_win.end()) {
            dtr_inputs_win.push_back(in);
        } else {
            it->second += in.second;
        }
    }
    dtr_tokens += n_tokens;
    if (++dtr_n < dtr_every) {
        return;
    }
    std::sort(dtr_inputs_win.begin(), dtr_inputs_win.end(),
            [](const auto & a, const auto & b) { return a.second > b.second; });
    std::string inputs;
    for (const auto & in : dtr_inputs_win) {
        if (in.second < 10*dtr_n) {
            break;
        }
        const char * name = in.first;
        while (*name >= '0' && *name <= '9') {
            name++;
        }
        inputs += format(" %s %.0f", name, (double) in.second/dtr_n);
    }
    const double n = dtr_n;
    LLAMA_LOG_INFO("decode-trace %s/%u n=%d tok=%.1f builds=%d us: gap %.0f sync %.0f prep %.0f mem %.0f init %.0f "
            "apply %.0f reuse %.0f build %.0f input %.0f (prefetch %.0f rows %.1f cold %.1f seen %.1f) compute %.0f out %.0f tail %.0f |%s\n",
            llm_arch_name(model.arch), model.hparams.n_layer(), dtr_n, dtr_tokens/n, dtr_builds,
            dtr_win[DTR_GAP]/n, dtr_win[DTR_SYNC]/n, dtr_win[DTR_PREP]/n, dtr_win[DTR_MEM]/n, dtr_win[DTR_INIT]/n,
            dtr_win[DTR_APPLY]/n, dtr_win[DTR_REUSE]/n, dtr_win[DTR_BUILD]/n, dtr_win[DTR_INPUT]/n,
            dtr_win[DTR_PREFETCH]/n, dtr_win[DTR_ROWS]/n, dtr_win[DTR_COLD]/n, dtr_win[DTR_SEEN]/n, dtr_win[DTR_COMPUTE]/n, dtr_win[DTR_OUT]/n, dtr_win[DTR_TAIL]/n, inputs.c_str());
    std::fill(std::begin(dtr_win), std::end(dtr_win), 0);
    dtr_inputs_win.clear();
    dtr_n = 0;
    dtr_builds = 0;
    dtr_tokens = 0;
}

void llama_context::flush_logits_argmax_pinned() {
    if (!logits_argmax_pinned_pending) {
        return;
    }
    if (logits_argmax_pinned != nullptr && logits_argmax_pinned_count > 0) {
        logits_argmax_buf.resize(logits_argmax_pinned_count);
        std::memcpy(logits_argmax_buf.data(), logits_argmax_pinned, logits_argmax_pinned_count * sizeof(int32_t));
    }
    logits_argmax_pinned_pending = false;
}

void llama_context::synchronize() {
    if (!sched) {
        return;
    }

    if (!is_synchronized) {
        const int64_t t_sync_us = dtr_every > 0 ? ggml_time_us() : 0;
        ggml_backend_sched_synchronize(sched.get());
        is_synchronized = true;
        if (dtr_every > 0) {
            g_dtr_sync_us += ggml_time_us() - t_sync_us;
        }
    }

    flush_logits_argmax_pinned();

    // The scheduler fence above is the per-family success boundary for the
    // deferred append/reuse extents — promote submitted -> committed here. No new fences.
    if (memory) {
        memory->vbr_commit_submitted();
    }

    // FIXME: if multiple single tokens are evaluated without a synchronization,
    // the stats will be added to the prompt evaluation stats
    // this should only happen when using batch size 1 to evaluate a batch

    // add the evaluation to the stats
    if (n_queued_tokens == 1) {
        if (!cparams.no_perf) {
            t_eval_us += ggml_time_us() - t_compute_start_us;
        }
        n_eval++;
    } else if (n_queued_tokens > 1) {
        if (!cparams.no_perf) {
            t_p_eval_us += ggml_time_us() - t_compute_start_us;
        }
        n_p_eval += n_queued_tokens;
    }

    // get a more accurate load time, upon first eval
    if (n_queued_tokens > 0 && !has_evaluated_once) {
        t_load_us = ggml_time_us() - t_start_us;
        has_evaluated_once = true;
    }

    n_queued_tokens = 0;
    t_compute_start_us = 0;
}

const llama_model & llama_context::get_model() const {
    return model;
}

const llama_cparams & llama_context::get_cparams() const {
    return cparams;
}

ggml_backend_sched_t llama_context::get_sched() const {
    return sched.get();
}

ggml_backend_t llama_context::backend_for_device(
        ggml_backend_dev_t device) const {
    const auto backend = std::find_if(
        backends.begin(), backends.end(),
        [&](const auto & candidate) {
            return candidate &&
                   ggml_backend_get_device(candidate.get()) == device;
        });
    return backend == backends.end() ? nullptr : backend->get();
}

uint32_t llama_context::n_ctx() const {
    return cparams.n_ctx;
}

uint32_t llama_context::n_ctx_seq() const {
    return cparams.n_ctx_seq;
}

uint32_t llama_context::n_batch() const {
    return cparams.n_batch;
}

uint32_t llama_context::n_ubatch() const {
    return cparams.n_ubatch;
}

uint32_t llama_context::n_seq_max() const {
    return cparams.n_seq_max;
}

uint32_t llama_context::n_threads() const {
    return cparams.n_threads;
}

uint32_t llama_context::n_threads_batch() const {
    return cparams.n_threads_batch;
}

llama_memory_t llama_context::get_memory() const {
    return memory.get();
}

bool llama_context::memory_update(bool optimize) {
    if (!memory) {
        return false;
    }

    {
        const auto mctx = memory->init_update(this, optimize);
        switch (mctx->get_status()) {
            case LLAMA_MEMORY_STATUS_SUCCESS:
                {
                    // noop
                } break;
            case LLAMA_MEMORY_STATUS_NO_UPDATE:
                {
                    // no updates need to be performed
                    return false;
                }
            case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
            case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
                {
                    LLAMA_LOG_ERROR("%s: failed to prepare memory update\n", __func__);
                    return false;
                }
        }

        // Recovery still runs. Reused graphs must pass the usual representation
        // epoch, shape and input checks in process_ubatch().
        const bool keep_graphs = mctx->update_preserves_graphs();
        if (!keep_graphs) {
            invalidate_graph_results();
        }

        if (!mctx->apply()) {
            LLAMA_LOG_ERROR("%s: failed to apply memory update\n", __func__);
            if (keep_graphs) {
                invalidate_graph_results();
            }
        } else if (keep_graphs) {
            return true;
        }
    }

    // if the memory module did any computation, we have to reserve a new worst-case graph
    {
        const auto mctx = memory->init_full();
        if (!mctx || mctx->get_status() != LLAMA_MEMORY_STATUS_SUCCESS) {
            throw std::runtime_error("failed to initialize memory context");
        }

        const uint32_t n_seqs = effective_reserve_n_seqs(mctx.get());
        if (n_seqs == 0) {
            LLAMA_LOG_ERROR("%s: cannot reserve graph after memory update at zero sequence capacity\n", __func__);
            // A later recurrent expansion can make the synthetic shape available
            // again. Preserve an explicit retry owner instead of relying on an
            // unrelated topology setter to request another scheduler reserve.
            sched_need_reserve = true;
            return true;
        }
        const uint32_t n_tokens = std::min(cparams.n_ctx, cparams.n_ubatch);

        const bool     reserve_all_outputs = cparams.logits_all || cparams.embeddings || cparams.pooling_type != LLAMA_POOLING_TYPE_NONE || cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP;
        const uint32_t n_outputs           = std::min(reserve_all_outputs ? n_tokens : n_seqs, cparams.n_outputs_max);

        auto * gf = graph_reserve(n_tokens, n_seqs, n_outputs, mctx.get());
        if (!gf) {
            LLAMA_LOG_ERROR("%s: failed to reserve graph after the memory update\n", __func__);
            // graph_reserve() resets the scheduler before attempting the physical
            // reserve. Retain an explicit retry owner if allocation fails so the next
            // decode cannot silently continue with an under-reserved scheduler.
            sched_need_reserve = true;
        }
    }

    return true;
}

enum llama_pooling_type llama_context::pooling_type() const {
    return cparams.pooling_type;
}

float * llama_context::get_logits() {
    output_reorder();

    return logits.data;
}

int64_t llama_context::output_resolve_row(int32_t i) const {
    int64_t j = -1;

    // support negative indices (last output row)
    if (i < 0) {
        j = n_outputs + i;
        if (j < 0) {
            throw std::runtime_error(format("negative index out of range [0, %d)", n_outputs));
        }
    } else if ((size_t) i >= output_ids.size()) {
        throw std::runtime_error(format("out of range [0, %zu)", output_ids.size()));
    } else {
        // use output_ids to translate the batch token index into a row number
        // that holds this token's data.
        j = output_ids[i];
    }

    if (j < 0) {
        // the batch token was not configured to output anything
        throw std::runtime_error(format("batch.logits[%d] != true", i));
    }

    if (j >= n_outputs) {
        throw std::runtime_error(format("corrupt output buffer (j=%" PRId64 ", n_outputs=%d)", j, n_outputs));
    }

    return j;
}

float * llama_context::get_logits_ith(int32_t i) {
    output_reorder();

    try {
        if (logits.data == nullptr) {
            throw std::runtime_error("no logits");
        }

        const int64_t j = output_resolve_row(i);
        return logits.data + j*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid logits id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

bool llama_context::copy_raw_logits_ith(int32_t i, float * dst) {
    if (dst == nullptr) {
        return false;
    }

    synchronize();
    output_reorder();

    const int64_t n_vocab = model.vocab.n_tokens();
    if (n_vocab <= 0) {
        return false;
    }

    int64_t row = -1;
    try {
        row = output_resolve_row(i);
    } catch (const std::exception &) {
        return false;
    }

    if (row < 0) {
        return false;
    }

    if (row < (int64_t) raw_logits_host_row_valid.size() &&
            raw_logits_host_row_valid[row] != 0 &&
            logits.data != nullptr &&
            (row + 1) * n_vocab <= (int64_t) logits.size) {
        std::memcpy(dst, logits.data + row * n_vocab, (size_t) n_vocab * sizeof(float));
        return true;
    }

    if (raw_logits_tensor != nullptr &&
            raw_logits_tensor->buffer != nullptr &&
            raw_logits_tensor->type == GGML_TYPE_F32 &&
            raw_logits_tensor->ne[0] == n_vocab &&
            ggml_is_contiguous(raw_logits_tensor)) {
        const int64_t dev_row = (row < (int64_t) raw_logits_dev_row.size()) ? raw_logits_dev_row[row] : row;
        if (dev_row >= raw_logits_row_base && dev_row < raw_logits_row_base + raw_logits_n_outputs) {
            const int64_t local_row = dev_row - raw_logits_row_base;
            ggml_backend_tensor_get(raw_logits_tensor, dst,
                    (size_t) local_row * (size_t) n_vocab * sizeof(float),
                    (size_t) n_vocab * sizeof(float));
            return true;
        }
    }

    return false;
}

int32_t * llama_context::get_logits_argmax() {
    synchronize();
    output_reorder();
    if (logits_argmax_buf.empty()) {
        return nullptr;
    }
    return logits_argmax_buf.data();
}

const int32_t * llama_context::get_logits_argmax_ith(int32_t i) {
    if (logits_argmax_pinned_pending) {
        synchronize();
    }
    output_reorder();
    try {
        const int64_t row = output_resolve_row(i);
        const size_t offset = (size_t) row * logits_argmax_k;
        if (logits_argmax_k <= 0 || offset >= logits_argmax_buf.size()) {
            throw std::runtime_error("no GPU argmax result for output row");
        }
        return logits_argmax_buf.data() + offset;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid logits id %d, reason: %s\n", __func__, i, err.what());
        return nullptr;
    }
}

int32_t llama_context::get_logits_argmax_n() {
    return logits_argmax_count;
}

int32_t llama_context::get_logits_argmax_k() {
    return logits_argmax_k;
}

float * llama_context::get_logits_argmax_probs() {
    synchronize();
    output_reorder();
    if (logits_argmax_prob_buf.empty()) {
        return nullptr;
    }
    return logits_argmax_prob_buf.data();
}

bool llama_context::get_logits_argmax_gpu() {
    return logits_argmax_gpu;
}

void llama_context::clear_dflash_proposal() {
    dflash_candidate_ids_buf.clear();
    dflash_q_rows_buf.clear();
    dflash_proposal_top_k = 0;
    dflash_proposal_n_steps = 0;
    dflash_proposal_n_blocks = 0;
}

void llama_context::extract_dflash_proposal(const llm_graph_result * res) {
    auto * ids = res ? res->t_dflash_candidate_ids : nullptr;
    auto * q   = res ? res->t_dflash_q_rows : nullptr;
    if (!ids && !q) {
        return;
    }

    GGML_ASSERT(ids && q);
    GGML_ASSERT(ids->type == GGML_TYPE_I32 && q->type == GGML_TYPE_F32);
    GGML_ASSERT(ids->ne[0] == q->ne[0] && ids->ne[1] == q->ne[1] &&
                ids->ne[2] == q->ne[2] && ids->ne[3] == q->ne[3]);

    dflash_proposal_top_k    = (int32_t) ids->ne[0];
    dflash_proposal_n_steps  = (int32_t) ids->ne[1];
    dflash_proposal_n_blocks = (int32_t) (ids->ne[2] * ids->ne[3]);
    const size_t n = (size_t) ggml_nelements(ids);
    dflash_candidate_ids_buf.resize(n);
    dflash_q_rows_buf.resize(n);

    ggml_backend_t ids_backend = ggml_backend_sched_get_tensor_backend(sched.get(), ids);
    ggml_backend_t q_backend   = ggml_backend_sched_get_tensor_backend(sched.get(), q);
    GGML_ASSERT(ids_backend && q_backend);
    ggml_backend_tensor_get_async(ids_backend, ids,
            dflash_candidate_ids_buf.data(), 0, n * sizeof(int32_t));
    ggml_backend_tensor_get_async(q_backend, q,
            dflash_q_rows_buf.data(), 0, n * sizeof(float));
}

bool llama_context::get_dflash_proposal(
        const int32_t ** candidate_ids,
        const float   ** q_rows,
        int32_t * top_k,
        int32_t * n_steps,
        int32_t * n_blocks) {
    if (dflash_candidate_ids_buf.empty() || dflash_q_rows_buf.empty()) {
        return false;
    }
    *candidate_ids = dflash_candidate_ids_buf.data();
    *q_rows = dflash_q_rows_buf.data();
    *top_k = dflash_proposal_top_k;
    *n_steps = dflash_proposal_n_steps;
    *n_blocks = dflash_proposal_n_blocks;
    return true;
}

void llama_context::set_dflash_proposal_uniforms(
        llama_seq_id seq_id,
        const float * values,
        int32_t n) {
    cross.dflash_proposal_uniforms[seq_id].assign(values, values + n);
}

float * llama_context::get_embeddings() {
    output_reorder();

    return embd.data;
}

llama_token * llama_context::get_sampled_tokens()  const{
    return sampling.sampled.data;
}

float * llama_context::get_embeddings_ith(int32_t i) {
    output_reorder();

    try {
        if (embd.data == nullptr) {
            throw std::runtime_error("no embeddings");
        }

        const int64_t j = output_resolve_row(i);
        const uint32_t n_embd_out = model.hparams.n_embd_out();
        return embd.data + j*n_embd_out;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid embeddings id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings_seq(llama_seq_id seq_id) {
    auto it = embd_seq.find(seq_id);
    if (it == embd_seq.end()) {
        return nullptr;
    }

    return it->second.data();
}

void llama_context::ensure_embd_nextn_host(int32_t n_rows_override) {
    if (mtp_h_stage_host_synced || !mtp_h_stage || !mtp_h_stage_backend || !embd_nextn.data) {
        return;
    }
    const int32_t n_rows = n_rows_override >= 0 ? n_rows_override : mtp_h_stage_valid_rows;
    if (n_rows > 0) {
        const uint32_t n_embd_out = model.hparams.n_embd_out();
        const size_t n_floats = (size_t) n_rows * (size_t) n_embd_out;
        GGML_ASSERT(n_floats <= embd_nextn.size);
        ggml_backend_tensor_get_async(mtp_h_stage_backend, mtp_h_stage, embd_nextn.data, 0, n_floats * sizeof(float));
        ggml_backend_synchronize(mtp_h_stage_backend);
    }
    mtp_h_stage_host_synced = true;
}

float * llama_context::get_embeddings_nextn() {
    ensure_embd_nextn_host();
    output_reorder();

    return embd_nextn.data;
}

float * llama_context::get_embeddings_nextn_ith(int32_t i) {
    if (!cparams.embeddings_nextn_masked && !mtp_h_stage_host_synced &&
            mtp_h_stage && mtp_h_stage_backend && embd_nextn.data &&
            i >= 0 && i < mtp_h_stage_valid_rows) {
        output_reorder();
        const uint32_t n_embd = model.hparams.n_embd_out();
        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        if ((size_t) (i + 1) * n_embd <= embd_nextn.size) {
            float * dst_row = embd_nextn.data + (size_t) i * n_embd;
            ggml_backend_tensor_get_async(mtp_h_stage_backend, mtp_h_stage, dst_row, (size_t) i * row_bytes, row_bytes);
            ggml_backend_synchronize(mtp_h_stage_backend);
            return dst_row;
        }
    }
    ensure_embd_nextn_host();
    output_reorder();

    try {
        if (embd_nextn.data == nullptr) {
            throw std::runtime_error("no nextn embeddings");
        }

        const uint32_t n_embd = model.hparams.n_embd_out();

        if (!cparams.embeddings_nextn_masked) {
            // unmasked: nextn rows are stored densely, indexed by raw token position.
            if (i < 0 || (size_t)(i + 1) * n_embd > embd_nextn.size) {
                throw std::runtime_error(format("out of range [0, %zu)", embd_nextn.size / n_embd));
            }
            return embd_nextn.data + (size_t) i * n_embd;
        }

        const int64_t j = output_resolve_row(i);
        return embd_nextn.data + j*n_embd;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid nextn embeddings id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

// Readers return data from the active DFlash slot; multi-slot callers must
// call llama_dflash_set_active_slot() before reading.
float * llama_context::get_layer_hidden(int layer_idx) {
    auto * sh = dflash_capture ? dflash_capture->active_slot_hiddens() : nullptr;
    if (!sh || layer_idx < 0 || layer_idx >= (int) sh->size()) {
        return nullptr;
    }
    return (*sh)[layer_idx].data.data();
}

int64_t llama_context::get_layer_hidden_n_tokens(int layer_idx) const {
    auto * sh = dflash_capture ? dflash_capture->active_slot_hiddens() : nullptr;
    if (!sh || layer_idx < 0 || layer_idx >= (int) sh->size()) {
        return 0;
    }
    return (*sh)[layer_idx].n_tokens;
}

int64_t llama_context::get_layer_hidden_n_embd(int layer_idx) const {
    auto * sh = dflash_capture ? dflash_capture->active_slot_hiddens() : nullptr;
    if (!sh || layer_idx < 0 || layer_idx >= (int) sh->size()) {
        return 0;
    }
    return (*sh)[layer_idx].n_embd;
}

int32_t llama_context::get_n_layer_hiddens() const {
    auto * sh = dflash_capture ? dflash_capture->active_slot_hiddens() : nullptr;
    return sh ? (int32_t) sh->size() : 0;
}

// helper: read tensor data into a raw float pointer, handling non-contiguous views
static void dflash_read_tensor_to(struct ggml_tensor * t, float * dst, size_t n_floats) {
    if (ggml_is_contiguous(t)) {
        const size_t n_bytes = n_floats * sizeof(float);
        if (ggml_backend_buffer_is_host(t->buffer)) {
            memcpy(dst, t->data, n_bytes);
        } else {
            ggml_backend_tensor_get(t, dst, 0, n_bytes);
        }
        return;
    }

    // non-contiguous view: read each innermost-contiguous slice separately
    // for 4D [ne0, ne1, ne2, ne3], ne0*ne1 is contiguous if nb[1]==ne[0]*elem_size
    const int64_t ne0 = t->ne[0];
    const int64_t ne1 = t->ne[1];
    const int64_t ne2 = t->ne[2];
    const size_t esz = ggml_element_size(t);

    // find the largest contiguous inner chunk
    size_t contig_elems = ne0;
    if (t->nb[1] == ne0 * esz) {
        contig_elems = ne0 * ne1;
        if (t->nb[2] == ne0 * ne1 * esz) {
            contig_elems = ne0 * ne1 * ne2;
        }
    }

    size_t dst_off = 0;
    size_t n_chunks = n_floats / contig_elems;
    const size_t chunk_bytes = contig_elems * sizeof(float);

    for (size_t i = 0; i < n_chunks; ++i) {
        // compute source offset by iterating through outer dimensions
        size_t src_off = 0;
        size_t idx = i;
        if (contig_elems == (size_t)(ne0)) {
            int64_t i1 = idx % ne1; idx /= ne1;
            int64_t i2 = idx % ne2; idx /= ne2;
            int64_t i3 = idx;
            src_off = i1 * t->nb[1] + i2 * t->nb[2] + i3 * t->nb[3];
        } else if (contig_elems == (size_t)(ne0 * ne1)) {
            int64_t i2 = idx % ne2; idx /= ne2;
            int64_t i3 = idx;
            src_off = i2 * t->nb[2] + i3 * t->nb[3];
        } else {
            int64_t i3 = idx;
            src_off = i3 * t->nb[3];
        }

        if (ggml_backend_buffer_is_host(t->buffer)) {
            memcpy(dst + dst_off, (const char *)t->data + src_off, chunk_bytes);
        } else {
            ggml_backend_tensor_get(t, dst + dst_off, src_off, chunk_bytes);
        }
        dst_off += contig_elems;
    }
}

// helper: read tensor data to a float vector, handling non-contiguous views
static void dflash_read_tensor(struct ggml_tensor * t, std::vector<float> & dst, size_t n_floats) {
    dst.resize(n_floats);
    dflash_read_tensor_to(t, dst.data(), n_floats);
}

// DFlash eval callback: captures hidden state tensors + tape data during graph execution
// without modifying the compute graph (zero FP impact on model computation)
static bool dflash_eval_callback(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * cap = (dflash_capture_data *) user_data;
    const llama_ubatch * ub = cap->ubatch;
    const uint32_t n_seqs_unq = ub ? ub->n_seqs_unq : 0;

    auto h_it = cap->hidden_name_idx.find(t->name);

    if (ask) {
        if (h_it != cap->hidden_name_idx.end()) {
            // graph-embedded staging copies capture this ubatch — skipping here avoids
            // the per-layer graph chop + full-device sync the callback would force
            return !cap->stage_active;
        }
        if (cap->tape_enabled && cap->tape_name_map.count(t->name)) {
            if (cap->active_tape()) {
                // GPU tape: k/v/gate/beta captured by graph-embedded per-seq copies.
                // QKV also uses a graph-staged tensor when available; callback
                // capture remains only for a legacy tape without that tensor.
                auto it = cap->tape_name_map.find(t->name);
                if (it == cap->tape_name_map.end() || it->second.second != DFLASH_TAPE_QKV) {
                    return false;
                }
                // QKV is graph-staged into every participating sequence's
                // tape. Under tensor split this also avoids a misordered
                // inferred-meta gather; on one GPU it avoids a host round trip.
                // Use the callback only if an owner lacks staging.
                bool all_qkv_staged = ub && n_seqs_unq > 0;
                for (uint32_t s = 0; all_qkv_staged && s < n_seqs_unq; ++s) {
                    const llama_seq_id seq_id = ub->seq_id_unq[s];
                    all_qkv_staged =
                        seq_id >= 0 &&
                        seq_id < (llama_seq_id) cap->tapes.size() &&
                        cap->tapes[seq_id] &&
                        cap->tapes[seq_id]->qkv_staged();
                }
                return !all_qkv_staged;
            }
            // CPU tape fallback: no multi-seq support
            if (n_seqs_unq > 1) {
                return false;
            }
            return true;
        }
        return false;
    }

    // ask=false: tensor data is ready, read it back. dflash_reset_hidden_capture()
    // (called at the top of decode()) zeroes buf.n_tokens for every slot before
    // the ubatch loop, so each slot's buffer accumulates only that slot's tokens
    // (in their ubatch order) across all ubatches in this llama_decode() call.
    if (h_it != cap->hidden_name_idx.end()) {
        const int64_t new_embd = t->ne[0];
        const int64_t new_n    = t->ne[1];
        const size_t  h_idx    = h_it->second;

        if (n_seqs_unq <= 1) {
            // single-seq fast path: route the whole tensor to one slot
            const int slot = ub ? ub->seq_id_unq[0] : -1;
            auto * sh = cap->slot_hiddens(slot);
            if (!sh) {
                return true; // no DFlash slot for this seq; skip capture
            }
            GGML_ASSERT(h_idx < sh->size());
            auto & buf = (*sh)[h_idx];
            buf.n_embd = new_embd;
            const size_t old_elems = (size_t) buf.n_tokens * (size_t) new_embd;
            const size_t add_elems = (size_t) new_n * (size_t) new_embd;
            buf.data.resize(old_elems + add_elems);
            dflash_read_tensor_to(t, buf.data.data() + old_elems, add_elems);
            buf.n_tokens += new_n;
            return true;
        }

        // multi-seq scatter: read full tensor once, count tokens per slot to
        // pre-reserve destination buffers, then append each token's hidden
        // vector to its owning slot's buffer in one pass.
        GGML_ASSERT(ub && (int64_t) ub->n_tokens == new_n);
        cap->scatter_buf.resize((size_t) new_embd * (size_t) new_n);
        dflash_read_tensor_to(t, cap->scatter_buf.data(), cap->scatter_buf.size());

        const int n_slots = cap->hiddens ? (int) cap->hiddens->size() : 0;
        for (uint32_t s = 0; s < n_seqs_unq; ++s) {
            const llama_seq_id seq = ub->seq_id_unq[s];
            if (seq < 0 || seq >= n_slots) continue;
            auto & slot_bufs = (*cap->hiddens)[seq];
            if (h_idx >= slot_bufs.size()) continue;
            auto & buf = slot_bufs[h_idx];
            buf.n_embd = new_embd;
            // Worst-case: all remaining tokens belong to this seq. Reserving
            // up to that bound costs at most one realloc per slot per ubatch
            // (vs one per token without reserve).
            buf.data.reserve((size_t) (buf.n_tokens + new_n) * (size_t) new_embd);
        }

        for (int64_t i = 0; i < new_n; ++i) {
            const llama_seq_id seq = ub->seq_id[i][0];
            if (seq < 0 || seq >= n_slots) continue;
            auto & slot_bufs = (*cap->hiddens)[seq];
            if (h_idx >= slot_bufs.size()) continue;
            auto & buf = slot_bufs[h_idx];
            const size_t old_elems = (size_t) buf.n_tokens * (size_t) new_embd;
            buf.data.resize(old_elems + (size_t) new_embd);
            std::memcpy(buf.data.data() + old_elems,
                        cap->scatter_buf.data() + (size_t) i * (size_t) new_embd,
                        (size_t) new_embd * sizeof(float));
            buf.n_tokens += 1;
        }
        return true;
    }

    // tape recording
    if (cap->tape_enabled) {
        auto it = cap->tape_name_map.find(t->name);
        if (it != cap->tape_name_map.end()) {
            int layer_idx = it->second.first;
            int type      = it->second.second;
            auto & tape   = cap->tape_layers[layer_idx];

            // GPU tape inputs, including QKV when its staging tensor exists,
            // are captured by graph-embedded copies.
            if (cap->active_tape() && type != DFLASH_TAPE_QKV) {
                return true; // skip — already on GPU
            }

            size_t n_elem = ggml_nelements(t);

            switch (type) {
                case DFLASH_TAPE_K:
                    tape.S_k = t->ne[0];
                    tape.H_k = t->ne[1];
                    tape.n_tokens = (int) t->ne[2];
                    dflash_read_tensor(t, tape.k, n_elem);
                    break;
                case DFLASH_TAPE_V:
                    tape.S_v = t->ne[0];
                    tape.H_v = t->ne[1];
                    dflash_read_tensor(t, tape.v, n_elem);
                    break;
                case DFLASH_TAPE_GATE:
                    dflash_read_tensor(t, tape.gate, n_elem);
                    break;
                case DFLASH_TAPE_BETA:
                    dflash_read_tensor(t, tape.beta, n_elem);
                    break;
                case DFLASH_TAPE_QKV:
                    tape.conv_channels = t->ne[0];
                    tape.n_tokens = (int) t->ne[1]; // tokens per seq (ne[1] of 3D [ch, n_seq_tokens, n_seqs])
                    if (ub && n_seqs_unq > 1) {
                        tape.n_seqs = std::min((int) n_seqs_unq, (int) LLAMA_DFLASH_MAX_SLOTS);
                        for (int s = 0; s < tape.n_seqs; ++s) {
                            tape.seq_ids[s] = ub->seq_id_unq[s];
                        }
                    } else {
                        tape.n_seqs = 1;
                        tape.seq_ids[0] = ub ? ub->seq_id_unq[0] : 0;
                    }
                    dflash_read_tensor(t, tape.qkv_mixed, n_elem);
                    break;
            }
            return true;
        }
    }

    return true;
}

void llama_context::set_dflash_sample_temp(float temp) {
    cparams.dflash_sample_temp = temp;
}

void llama_context::set_dflash_argmax(bool enable) {
    if (cparams.dflash_argmax == enable) {
        return;
    }
    cparams.dflash_argmax = enable;
    // llm_graph_params::allow_reuse() compares cparams.dflash_argmax per slot,
    // so toggling it never needs to wipe unrelated graph slots.
    if (!enable) {
        // drop stale tail results: subsequent decodes will not refill these, and
        // consumers key the GPU-vs-host sampling path on get_logits_argmax()
        // returning non-null
        logits_argmax_buf.clear();
        logits_argmax_prob_buf.clear();
        logits_argmax_count = 0;
        logits_argmax_pinned_pending = false;
        logits_argmax_pinned_count = 0;
    }
}

void llama_context::set_dflash_target_argmax(int32_t k, bool ids_only) {
    cparams.dflash_target_argmax_k = k;
    cparams.dflash_target_ids_only = ids_only && k == 1 && !preserve_raw_logits;
}

void llama_context::set_dflash_target_mmq_batch(int32_t n_tokens) {
    GGML_ASSERT(n_tokens >= 0);
    cparams.dflash_target_mmq_batch = n_tokens;
}

void llama_context::set_dflash_fused_inject(bool enable) {
    cparams.dflash_fused_inject = enable;
}

ggml_tensor * llama_context::dflash_draft_stage_init(llama_context * ctx_dft, const int32_t * layer_ids, int32_t n_layers, int64_t n_embd_enc, int32_t n_carry_rows) {
    if (cparams.dflash_draft_stage) {
        return dflash_stage_dft; // idempotent
    }
    if (!layer_ids || n_layers <= 0 || n_embd_enc <= 0) {
        return nullptr;
    }

    // both scheds touch the stage: this context's graph writes it (D2D capture copies)
    // and the drafter's graph reads it (get_rows) — a pre-allocated tensor on a device
    // absent from either sched aborts at graph split. Pick the first GPU present in
    // both backend sets; the target's primary GPU stays preferred when the drafter is
    // unpinned (its devices then cover the target's).
    auto dft_has_dev = [ctx_dft](ggml_backend_dev_t dev) {
        if (!ctx_dft) {
            return true;
        }
        for (auto & b : ctx_dft->backends) {
            if (ggml_backend_get_device(b.get()) == dev) {
                return true;
            }
        }
        return false;
    };
    ggml_backend_dev_t dft_primary = (ctx_dft && !ctx_dft->model.devices.empty())
        ? ctx_dft->model.devices[0].dev : nullptr;
    ggml_backend_t gpu_backend = nullptr;
    ggml_backend_dev_t stage_dev = nullptr;
    int meta_idx = -1;
    bool meta_shared_dft = false;
    if (ggml_backend_t meta_backend = find_meta_backend()) {
        // When the drafter also runs tensor-parallel across the exact same devices,
        // keep stage/carry as mirrored META tensors so both target and drafter access
        // their own local replica on every GPU with zero cross-GPU copies.
        ggml_backend_t dft_meta = ctx_dft ? ctx_dft->find_meta_backend() : nullptr;
        if (dft_meta != nullptr &&
                ggml_backend_meta_n_backends(meta_backend) == ggml_backend_meta_n_backends(dft_meta)) {
            bool same_devs = true;
            for (size_t j = 0; j < ggml_backend_meta_n_backends(meta_backend); ++j) {
                if (ggml_backend_get_device(ggml_backend_meta_simple_backend(meta_backend, j)) !=
                    ggml_backend_get_device(ggml_backend_meta_simple_backend(dft_meta, j))) {
                    same_devs = false;
                    break;
                }
            }
            if (same_devs) {
                gpu_backend     = meta_backend;
                stage_dev       = ggml_backend_get_device(meta_backend);
                meta_shared_dft = true;
            }
        }
        if (!meta_shared_dft) {
            // Single-GPU drafter: each target device copies into its own replica, and the
            // drafter reads the one on its primary weight device.
            for (size_t j = 0; j < ggml_backend_meta_n_backends(meta_backend); ++j) {
                ggml_backend_dev_t dev = ggml_backend_get_device(ggml_backend_meta_simple_backend(meta_backend, j));
                if (dft_has_dev(dev)) {
                    if (meta_idx < 0 || dev == dft_primary) {
                        gpu_backend = meta_backend;
                        stage_dev   = dev;
                        meta_idx    = (int) j;
                    }
                    if (dev == dft_primary) {
                        break;
                    }
                }
            }
        }
    } else {
        for (auto & backend : backends) {
            auto * dev = ggml_backend_get_device(backend.get());
            if (dev && (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU ||
                        ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_IGPU) && dft_has_dev(dev)) {
                if (!gpu_backend || dev == dft_primary) {
                    gpu_backend = backend.get();
                    stage_dev   = dev;
                }
                if (dev == dft_primary) {
                    break;
                }
            }
        }
    }
    if (!gpu_backend) {
        if (find_gpu_backend()) {
            // e.g. --spec-draft-device pinned the drafter off every target GPU, or a CPU drafter
            LLAMA_LOG_INFO("%s: no target GPU is schedulable by the drafter - keeping host capture path\n", __func__);
        }
        return nullptr; // CPU-only: host capture is already sync-free
    }
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(gpu_backend);

    const int64_t max_rows = cparams.n_ubatch;

    ggml_init_params ctx_params = { 3 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * stage_ctx = ggml_init(ctx_params);

    ggml_tensor * stage = ggml_new_tensor_2d(stage_ctx, GGML_TYPE_F32, n_embd_enc, max_rows);
    ggml_format_name(stage, "dflash_draft_stage");

    ggml_tensor * carry = nullptr;
    if (n_carry_rows > 0) {
        carry = ggml_new_tensor_2d(stage_ctx, GGML_TYPE_F32, n_embd_enc, n_carry_rows);
        ggml_format_name(carry, "dflash_draft_carry");
    }

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(stage_ctx, buft);
    if (!buf) {
        LLAMA_LOG_WARN("%s: failed to allocate draft capture staging (%.1f MB) - host capture stays\n",
                __func__, n_embd_enc * max_rows * sizeof(float) / (1024.0 * 1024.0));
        ggml_free(stage_ctx);
        return nullptr;
    }

    dflash_stage_ctx.reset(stage_ctx);
    dflash_stage_buf.reset(buf);
    dflash_stage_dft    = meta_idx >= 0 ? ggml_backend_meta_buffer_simple_tensor(stage, meta_idx) : stage;
    dflash_stage_carry  = meta_idx >= 0 && carry ? ggml_backend_meta_buffer_simple_tensor(carry, meta_idx) : carry;
    dflash_stage_writer = meta_idx >= 0 ? ggml_backend_meta_simple_backend(gpu_backend, meta_idx) : gpu_backend;

    cparams.dflash_draft_stage = stage;
    cparams.dflash_draft_stage_layers.assign(layer_ids, layer_ids + n_layers);

    LLAMA_LOG_INFO("%s: draft capture staging: %d layers x %" PRId64 " embd x %" PRId64 " rows (%.1f MB, device-resident on %s%s)\n",
            __func__, n_layers, n_embd_enc / n_layers, max_rows,
            ggml_backend_buffer_get_size(buf) / (1024.0 * 1024.0),
            ggml_backend_dev_name(stage_dev), (meta_idx >= 0 || meta_shared_dft) ? ", mirrored across the tensor split" : "");

    return dflash_stage_dft;
}

static bool is_cuda_backend_dev(ggml_backend_dev_t dev) {
    if (!dev) {
        return false;
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    const char * reg_name = reg ? ggml_backend_reg_name(reg) : nullptr;
    return reg_name != nullptr && std::strcmp(reg_name, "CUDA") == 0;
}

bool llama_context::ensure_mtp_h_feed_buf(ggml_backend_dev_t dev) {
    if (!is_cuda_backend_dev(dev) || find_meta_backend() != nullptr) {
        return false;
    }
    const uint32_t n_embd_out = model.hparams.n_embd_out();
    const uint64_t seq_align  = std::max<uint64_t>(1, cparams.n_seq_max);
    const uint64_t max_rows64 = ((uint64_t(cparams.n_ubatch) + seq_align - 1) / seq_align) * seq_align;
    if (n_embd_out == 0 || max_rows64 == 0 || max_rows64 > UINT32_MAX) {
        return false;
    }
    const uint32_t max_rows = (uint32_t) max_rows64;

    ggml_backend_t gpu_backend = nullptr;
    for (auto & backend : backends) {
        if (ggml_backend_get_device(backend.get()) == dev) {
            gpu_backend = backend.get();
            break;
        }
    }
    if (!gpu_backend) {
        return false;
    }

    const uint32_t max_seqs = std::max<uint32_t>(1, cparams.kv_unified ? (uint32_t) LLAMA_MAX_SEQ : cparams.n_seq_max);
    if (mtp_h_feed_buf != nullptr) {
        return mtp_h_feed_backend == gpu_backend &&
               mtp_h_feed_buf->ne[0] == (int64_t) n_embd_out &&
               mtp_h_feed_buf->ne[1] >= (int64_t) max_rows &&
               mtp_carry_buf != nullptr &&
               mtp_carry_buf->ne[1] >= (int64_t) max_seqs;
    }

    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(gpu_backend);
    ggml_init_params ctx_params = { 4 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * feed_ctx = ggml_init(ctx_params);
    ggml_tensor * feed_buf  = ggml_new_tensor_2d(feed_ctx, GGML_TYPE_F32, n_embd_out, max_rows);
    ggml_tensor * carry_buf = ggml_new_tensor_2d(feed_ctx, GGML_TYPE_F32, n_embd_out, max_seqs);
    ggml_format_name(feed_buf,  "mtp_h_feed_buf");
    ggml_format_name(carry_buf, "mtp_carry_buf");

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(feed_ctx, buft);
    if (!buf) {
        LLAMA_LOG_WARN("%s: failed to allocate MTP draft hidden feed buffer (%.1f MiB) - keeping host path\n",
                __func__, (double) n_embd_out * (max_rows + max_seqs) * sizeof(float) / (1024.0 * 1024.0));
        ggml_free(feed_ctx);
        return false;
    }

    ggml_backend_dev_props props = {};
    ggml_backend_dev_get_props(dev, &props);
    if (props.caps.events && mtp_h_feed_done_event == nullptr) {
        mtp_h_feed_done_event = ggml_backend_event_new(dev);
    }

    mtp_h_feed_ctx.reset(feed_ctx);
    mtp_h_feed_buf_owner.reset(buf);
    mtp_h_feed_buf     = feed_buf;
    mtp_carry_buf      = carry_buf;
    mtp_h_feed_backend = gpu_backend;

    LLAMA_LOG_INFO("%s: MTP draft hidden feed buffer: %u embd x %u rows (%.1f MiB on %s)\n",
            __func__, n_embd_out, max_rows,
            (double) ggml_backend_buffer_get_size(buf) / (1024.0 * 1024.0),
            ggml_backend_dev_name(dev));
    return true;
}

bool llama_context::mtp_h_stage_init(llama_context * ctx_dft) {
    if (!ctx_dft || ctx_dft == this || find_meta_backend() != nullptr || ctx_dft->find_meta_backend() != nullptr) {
        return false;
    }
    if (ctx_dft->cparams.ctx_type != LLAMA_CONTEXT_TYPE_MTP ||
            (ctx_dft->model.arch != LLM_ARCH_QWEN4EXP && ctx_dft->model.arch != LLM_ARCH_NEMOCHONK)) {
        return false;
    }
    const uint32_t n_embd_out = model.hparams.n_embd_out();
    const uint32_t max_rows   = cparams.n_batch;
    if (n_embd_out == 0 || max_rows == 0 || ctx_dft->model.hparams.n_embd_out() != n_embd_out) {
        return false;
    }

    if (mtp_h_stage != nullptr) {
        if (!mtp_h_stage_backend || mtp_h_stage->ne[0] != (int64_t) n_embd_out) {
            return false;
        }
        ggml_backend_dev_t stage_dev = ggml_backend_get_device(mtp_h_stage_backend);
        return ctx_dft->ensure_mtp_h_feed_buf(stage_dev);
    }

    auto dft_has_dev = [ctx_dft](ggml_backend_dev_t dev) {
        for (auto & b : ctx_dft->backends) {
            if (ggml_backend_get_device(b.get()) == dev) {
                return true;
            }
        }
        return false;
    };

    // Restrict device staging to CUDA backends where pointer-offset tensor slices and
    // async device-to-device copies (ggml_backend_cuda_cpy_tensor_async) are exact.
    ggml_backend_t gpu_backend = nullptr;
    ggml_backend_dev_t stage_dev = nullptr;
    for (auto & backend : backends) {
        auto * dev = ggml_backend_get_device(backend.get());
        if (is_cuda_backend_dev(dev) && dft_has_dev(dev)) {
            gpu_backend = backend.get();
            stage_dev   = dev;
            break;
        }
    }
    if (!gpu_backend) {
        return false;
    }

    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(gpu_backend);
    ggml_init_params ctx_params = { 2 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * stage_ctx = ggml_init(ctx_params);
    ggml_tensor * stage = ggml_new_tensor_2d(stage_ctx, GGML_TYPE_F32, n_embd_out, max_rows);
    ggml_format_name(stage, "mtp_h_stage");

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(stage_ctx, buft);
    if (!buf) {
        LLAMA_LOG_WARN("%s: failed to allocate MTP hidden staging (%.1f MiB) - keeping host path\n",
                __func__, (double) n_embd_out * max_rows * sizeof(float) / (1024.0 * 1024.0));
        ggml_free(stage_ctx);
        return false;
    }

    // Allocate the larger target staging buffer first so a failed target allocation
    // never leaves an unused draft feed buffer resident in VRAM. If the draft feed
    // allocation fails, unwind the uncommitted target stage cleanly.
    if (!ctx_dft->ensure_mtp_h_feed_buf(stage_dev)) {
        ggml_backend_buffer_free(buf);
        ggml_free(stage_ctx);
        return false;
    }

    mtp_h_stage_ctx.reset(stage_ctx);
    mtp_h_stage_buf.reset(buf);
    mtp_h_stage             = stage;
    mtp_h_stage_backend     = gpu_backend;
    mtp_h_stage_valid_rows  = 0;
    mtp_h_stage_host_synced = true;
    {
        ggml_backend_dev_props props = {};
        ggml_backend_dev_get_props(stage_dev, &props);
        if (props.caps.events) {
            if (mtp_h_stage_ready_event == nullptr) {
                mtp_h_stage_ready_event = ggml_backend_event_new(stage_dev);
            }
            if (mtp_h_stage_read_done_event == nullptr) {
                mtp_h_stage_read_done_event = ggml_backend_event_new(stage_dev);
            }
        }
    }

    LLAMA_LOG_INFO("%s: MTP hidden staging: %u embd x %u rows (%.1f MiB on %s)\n",
            __func__, n_embd_out, max_rows,
            (double) ggml_backend_buffer_get_size(buf) / (1024.0 * 1024.0),
            ggml_backend_dev_name(stage_dev));
    return true;
}

bool llama_context::set_mtp_h_feed(llama_context * src_ctx, const llama_mtp_h_override * overrides, int32_t n_overrides) {
    if (src_ctx == nullptr) {
        mtp_h_feed.src_ctx   = nullptr;
        mtp_h_feed.preloaded = false;
        mtp_h_feed.overrides.clear();
        cparams.mtp_h_dev_input = nullptr;
        return true;
    }

    const uint32_t n_embd_out = model.hparams.n_embd_out();
    if (cparams.ctx_type != LLAMA_CONTEXT_TYPE_MTP ||
            (model.arch != LLM_ARCH_QWEN4EXP && model.arch != LLM_ARCH_NEMOCHONK) ||
            src_ctx == this ||
            n_embd_out == 0 ||
            src_ctx->model.hparams.n_embd_out() != n_embd_out ||
            src_ctx->mtp_h_stage == nullptr ||
            src_ctx->mtp_h_stage_backend == nullptr ||
            src_ctx->mtp_h_stage->type != GGML_TYPE_F32 ||
            src_ctx->mtp_h_stage->ne[0] != (int64_t) n_embd_out) {
        LLAMA_LOG_WARN("%s: rejecting incompatible MTP hidden feed pairing (ctx_type=%d, arch=%d, dft_embd=%u, tgt_embd=%u)\n",
                __func__, (int) cparams.ctx_type, (int) model.arch, n_embd_out, src_ctx->model.hparams.n_embd_out());
        mtp_h_feed.src_ctx   = nullptr;
        mtp_h_feed.preloaded = false;
        mtp_h_feed.overrides.clear();
        cparams.mtp_h_dev_input = nullptr;
        return false;
    }

    ggml_backend_dev_t stage_dev = ggml_backend_get_device(src_ctx->mtp_h_stage_backend);
    if (!ensure_mtp_h_feed_buf(stage_dev)) {
        LLAMA_LOG_WARN("%s: failed to bind CUDA MTP draft hidden feed buffer\n", __func__);
        mtp_h_feed.src_ctx   = nullptr;
        mtp_h_feed.preloaded = false;
        mtp_h_feed.overrides.clear();
        cparams.mtp_h_dev_input = nullptr;
        return false;
    }

    mtp_h_feed.src_ctx   = src_ctx;
    mtp_h_feed.preloaded = false;
    if (overrides != nullptr && n_overrides > 0) {
        mtp_h_feed.overrides.assign(overrides, overrides + n_overrides);
    } else {
        mtp_h_feed.overrides.clear();
    }
    cparams.mtp_h_dev_input = mtp_h_feed_buf;
    return true;
}

bool llama_context::mtp_preload_h_feed(
        llama_context * src_ctx,
        llama_seq_id    seq_id,
        const float *   host_row0,
        int32_t         stage_row0,
        int32_t         n_stage_rows) {
    if (!src_ctx || src_ctx == this || seq_id < 0 || stage_row0 < 0 || n_stage_rows <= 0) {
        return false;
    }
    const int64_t n_embd_out = (int64_t) model.hparams.n_embd_out();
    if (cparams.ctx_type != LLAMA_CONTEXT_TYPE_MTP ||
            (model.arch != LLM_ARCH_QWEN4EXP && model.arch != LLM_ARCH_NEMOCHONK) ||
            mtp_h_feed_buf == nullptr || mtp_carry_buf == nullptr || mtp_h_feed_backend == nullptr ||
            src_ctx->mtp_h_stage == nullptr || src_ctx->mtp_h_stage_backend == nullptr ||
            n_embd_out <= 0 ||
            mtp_h_feed_buf->ne[0] != n_embd_out ||
            src_ctx->mtp_h_stage->ne[0] != n_embd_out ||
            seq_id >= mtp_carry_buf->ne[1] ||
            (int64_t) stage_row0 + (int64_t) n_stage_rows > (int64_t) src_ctx->mtp_h_stage_valid_rows ||
            (int64_t) stage_row0 + (int64_t) n_stage_rows > src_ctx->mtp_h_stage->ne[1] ||
            (int64_t) 1 + (int64_t) n_stage_rows > mtp_h_feed_buf->ne[1] ||
            (int64_t) 1 + (int64_t) n_stage_rows > (int64_t) cparams.n_ubatch ||
            (int64_t) 1 + (int64_t) n_stage_rows > (int64_t) cparams.n_batch) {
        return false;
    }
    ggml_backend_t backend_src = src_ctx->mtp_h_stage_backend;
    ggml_backend_t backend_dst = mtp_h_feed_backend;
    if (ggml_backend_get_device(backend_src) != ggml_backend_get_device(backend_dst)) {
        return false;
    }

    const size_t row_bytes = (size_t) n_embd_out * sizeof(float);

    // 1) Populate row 0 of mtp_h_feed_buf from host_row0 (if given) or mtp_carry_buf[seq_id] (GPU D2D).
    if (host_row0 != nullptr) {
        ggml_backend_tensor_set_async(backend_dst, mtp_h_feed_buf, host_row0, 0, row_bytes);
    } else {
        ggml_tensor src0 = *mtp_carry_buf;
        src0.ne[0] = n_embd_out; src0.ne[1] = 1; src0.ne[2] = 1; src0.ne[3] = 1;
        src0.nb[0] = sizeof(float); src0.nb[1] = row_bytes; src0.nb[2] = row_bytes; src0.nb[3] = row_bytes;
        src0.data  = (char *) mtp_carry_buf->data + (size_t) seq_id * row_bytes;

        ggml_tensor dst0 = *mtp_h_feed_buf;
        dst0.ne[0] = n_embd_out; dst0.ne[1] = 1; dst0.ne[2] = 1; dst0.ne[3] = 1;
        dst0.nb[0] = sizeof(float); dst0.nb[1] = row_bytes; dst0.nb[2] = row_bytes; dst0.nb[3] = row_bytes;
        dst0.data  = mtp_h_feed_buf->data;

        ggml_backend_tensor_copy_async(backend_dst, backend_dst, &src0, &dst0);
    }

    // 2) Copy rows 1..n_stage_rows from ctx_tgt->mtp_h_stage[stage_row0..] on backend_dst's stream.
    ggml_tensor src_s = *src_ctx->mtp_h_stage;
    src_s.ne[0] = n_embd_out; src_s.ne[1] = n_stage_rows; src_s.ne[2] = 1; src_s.ne[3] = 1;
    src_s.nb[0] = sizeof(float); src_s.nb[1] = row_bytes;
    src_s.nb[2] = row_bytes * (size_t) n_stage_rows; src_s.nb[3] = src_s.nb[2];
    src_s.data  = (char *) src_ctx->mtp_h_stage->data + (size_t) stage_row0 * row_bytes;

    ggml_tensor dst_s = *mtp_h_feed_buf;
    dst_s.ne[0] = n_embd_out; dst_s.ne[1] = n_stage_rows; dst_s.ne[2] = 1; dst_s.ne[3] = 1;
    dst_s.nb[0] = sizeof(float); dst_s.nb[1] = row_bytes;
    dst_s.nb[2] = row_bytes * (size_t) n_stage_rows; dst_s.nb[3] = dst_s.nb[2];
    dst_s.data  = (char *) mtp_h_feed_buf->data + row_bytes;

    if (backend_src != backend_dst &&
            src_ctx->mtp_h_stage_ready_event != nullptr &&
            src_ctx->mtp_h_stage_read_done_event != nullptr) {
        ggml_backend_event_wait(backend_dst, src_ctx->mtp_h_stage_ready_event);
        ggml_backend_tensor_copy_async(backend_dst, backend_dst, &src_s, &dst_s);
        ggml_backend_event_record(src_ctx->mtp_h_stage_read_done_event, backend_dst);
        src_ctx->mtp_h_stage_read_done_armed = true;
    } else {
        if (backend_src != backend_dst) {
            if (mtp_h_feed_done_event != nullptr) {
                ggml_backend_event_record(mtp_h_feed_done_event, backend_dst);
                ggml_backend_event_wait(backend_src, mtp_h_feed_done_event);
            } else {
                ggml_backend_synchronize(backend_dst);
            }
        }
        ggml_backend_tensor_copy_async(backend_src, backend_dst, &src_s, &dst_s);
    }
    is_synchronized = false;
    return true;
}

void llama_context::set_mtp_h_feed_preloaded(bool enable) {
    mtp_h_feed.src_ctx = nullptr;
    mtp_h_feed.overrides.clear();
    if (enable && mtp_h_feed_buf != nullptr) {
        mtp_h_feed.preloaded    = true;
        cparams.mtp_h_dev_input = mtp_h_feed_buf;
    } else {
        mtp_h_feed.preloaded    = false;
        cparams.mtp_h_dev_input = nullptr;
    }
}

bool llama_context::mtp_carry_from_feed(llama_seq_id seq_id, int32_t feed_row) {
    if (seq_id < 0 || feed_row < 0 || mtp_h_feed_buf == nullptr || mtp_carry_buf == nullptr ||
            mtp_h_feed_backend == nullptr || seq_id >= mtp_carry_buf->ne[1] ||
            feed_row >= mtp_h_feed_buf->ne[1]) {
        return false;
    }
    const int64_t n_embd_out = mtp_h_feed_buf->ne[0];
    const size_t  row_bytes  = (size_t) n_embd_out * sizeof(float);

    ggml_tensor src_v = *mtp_h_feed_buf;
    src_v.ne[0] = n_embd_out; src_v.ne[1] = 1; src_v.ne[2] = 1; src_v.ne[3] = 1;
    src_v.nb[0] = sizeof(float); src_v.nb[1] = row_bytes; src_v.nb[2] = row_bytes; src_v.nb[3] = row_bytes;
    src_v.data  = (char *) mtp_h_feed_buf->data + (size_t) feed_row * row_bytes;

    ggml_tensor dst_v = *mtp_carry_buf;
    dst_v.ne[0] = n_embd_out; dst_v.ne[1] = 1; dst_v.ne[2] = 1; dst_v.ne[3] = 1;
    dst_v.nb[0] = sizeof(float); dst_v.nb[1] = row_bytes; dst_v.nb[2] = row_bytes; dst_v.nb[3] = row_bytes;
    dst_v.data  = (char *) mtp_carry_buf->data + (size_t) seq_id * row_bytes;

    ggml_backend_tensor_copy_async(mtp_h_feed_backend, mtp_h_feed_backend, &src_v, &dst_v);
    is_synchronized = false;
    return true;
}

bool llama_context::mtp_feed_row_to_host(int32_t feed_row, float * dst) {
    if (!dst || feed_row < 0 || mtp_h_feed_buf == nullptr || mtp_h_feed_backend == nullptr ||
            feed_row >= mtp_h_feed_buf->ne[1]) {
        return false;
    }
    const size_t row_bytes = (size_t) mtp_h_feed_buf->ne[0] * sizeof(float);
    ggml_backend_tensor_get_async(mtp_h_feed_backend, mtp_h_feed_buf, dst, (size_t) feed_row * row_bytes, row_bytes);
    ggml_backend_synchronize(mtp_h_feed_backend);
    return true;
}

bool llama_context::mtp_carry_from_stage(llama_context * src_ctx, llama_seq_id seq_id, int32_t stage_row) {
    if (!src_ctx || src_ctx == this || seq_id < 0 || stage_row < 0) {
        return false;
    }
    const int64_t n_embd_out = (int64_t) model.hparams.n_embd_out();
    if (mtp_carry_buf == nullptr || mtp_h_feed_backend == nullptr ||
            src_ctx->mtp_h_stage == nullptr || src_ctx->mtp_h_stage_backend == nullptr ||
            stage_row >= src_ctx->mtp_h_stage_valid_rows ||
            stage_row >= src_ctx->mtp_h_stage->ne[1] ||
            seq_id >= mtp_carry_buf->ne[1] ||
            mtp_carry_buf->ne[0] != n_embd_out ||
            src_ctx->mtp_h_stage->ne[0] != n_embd_out) {
        return false;
    }
    ggml_backend_t backend_src = src_ctx->mtp_h_stage_backend;
    ggml_backend_t backend_dst = mtp_h_feed_backend;
    if (ggml_backend_get_device(backend_src) != ggml_backend_get_device(backend_dst)) {
        return false;
    }

    const size_t row_bytes = (size_t) n_embd_out * sizeof(float);
    ggml_tensor src_view = *src_ctx->mtp_h_stage;
    src_view.ne[0] = n_embd_out;
    src_view.ne[1] = 1;
    src_view.ne[2] = 1;
    src_view.ne[3] = 1;
    src_view.nb[0] = sizeof(float);
    src_view.nb[1] = row_bytes;
    src_view.nb[2] = row_bytes;
    src_view.nb[3] = row_bytes;
    src_view.data  = (char *) src_ctx->mtp_h_stage->data + (size_t) stage_row * row_bytes;

    ggml_tensor dst_view = *mtp_carry_buf;
    dst_view.ne[0] = n_embd_out;
    dst_view.ne[1] = 1;
    dst_view.ne[2] = 1;
    dst_view.ne[3] = 1;
    dst_view.nb[0] = sizeof(float);
    dst_view.nb[1] = row_bytes;
    dst_view.nb[2] = row_bytes;
    dst_view.nb[3] = row_bytes;
    dst_view.data  = (char *) mtp_carry_buf->data + (size_t) seq_id * row_bytes;

    if (backend_src != backend_dst &&
            src_ctx->mtp_h_stage_ready_event != nullptr &&
            src_ctx->mtp_h_stage_read_done_event != nullptr) {
        // Order on backend_dst's stream so we never stall backend_src (target ctx).
        ggml_backend_event_wait(backend_dst, src_ctx->mtp_h_stage_ready_event);
        ggml_backend_tensor_copy_async(backend_dst, backend_dst, &src_view, &dst_view);
        ggml_backend_event_record(src_ctx->mtp_h_stage_read_done_event, backend_dst);
        src_ctx->mtp_h_stage_read_done_armed = true;
    } else {
        if (backend_src != backend_dst) {
            if (mtp_h_feed_done_event != nullptr) {
                ggml_backend_event_record(mtp_h_feed_done_event, backend_dst);
                ggml_backend_event_wait(backend_src, mtp_h_feed_done_event);
            } else {
                ggml_backend_synchronize(backend_dst);
            }
        }
        ggml_backend_tensor_copy_async(backend_src, backend_dst, &src_view, &dst_view);
    }
    is_synchronized = false;
    return true;
}

bool llama_context::mtp_carry_to_host(llama_seq_id seq_id, float * dst) {
    if (!dst || seq_id < 0 || mtp_carry_buf == nullptr || mtp_h_feed_backend == nullptr ||
            seq_id >= mtp_carry_buf->ne[1]) {
        return false;
    }
    const size_t row_bytes = (size_t) mtp_carry_buf->ne[0] * sizeof(float);
    ggml_backend_tensor_get_async(mtp_h_feed_backend, mtp_carry_buf, dst, (size_t) seq_id * row_bytes, row_bytes);
    ggml_backend_synchronize(mtp_h_feed_backend);
    return true;
}

void llama_context::set_dflash_inject_stage(ggml_tensor * stage) {
    cparams.dflash_inject_stage = stage;
}

void llama_context::set_dflash_inject_rows(const int32_t * rows, int32_t n) {
    cparams.dflash_inject_rows.assign(rows, rows + n);
}

// caller must have fenced this context's in-flight compute after the capture decode
// (common_speculative's process() synchronizes before its per-seq loop)
void llama_context::dflash_draft_stage_defer_carry(llama_context * ctx_dft, int32_t src_row0, int32_t n_rows, int32_t dst_row0) {
    dflash_deferred_carry.armed    = true;
    dflash_deferred_carry.has_dft  = (ctx_dft != nullptr);
    dflash_deferred_carry.dft_life = ctx_dft ? ctx_dft->dflash_lifetime : std::weak_ptr<dflash_lifetime_state>{};
    dflash_deferred_carry.src_row0 = src_row0;
    dflash_deferred_carry.n_rows   = n_rows;
    dflash_deferred_carry.dst_row0 = dst_row0;
}

bool llama_context::dflash_draft_stage_consume_deferred() {
    if (!dflash_deferred_carry.armed) {
        return false;
    }
    dflash_deferred_carry.armed = false;
    if (!dflash_deferred_carry.has_dft) {
        return true;
    }
    auto dft_life = dflash_deferred_carry.dft_life.lock();
    if (!dft_life) {
        return false;
    }
    std::lock_guard<std::mutex> lock(dft_life->mtx);
    return dft_life->ctx != nullptr;
}

bool llama_context::dflash_draft_stage_carry(int32_t src_row0, int32_t n_rows, int32_t dst_row0, llama_context * ctx_dft) {
    ggml_tensor * stage = dflash_stage_dft;
    ggml_tensor * carry = dflash_stage_carry;
    if (!stage || !carry || n_rows <= 0) {
        return false;
    }
    if (src_row0 < 0 || src_row0 + n_rows > stage->ne[1] ||
        dst_row0 < 0 || dst_row0 + n_rows > carry->ne[1]) {
        return false;
    }

    if (stage->buffer && carry->buffer &&
            ggml_backend_buffer_is_meta(stage->buffer) && ggml_backend_buffer_is_meta(carry->buffer)) {
        ggml_backend_t tgt_meta = find_meta_backend();
        ggml_backend_t dft_meta = ctx_dft ? ctx_dft->find_meta_backend() : nullptr;
        const size_t n_bufs = ggml_backend_meta_buffer_n_bufs(stage->buffer);
        if (tgt_meta != nullptr && dft_meta != nullptr &&
                ggml_backend_meta_n_backends(tgt_meta) == n_bufs &&
                ggml_backend_meta_n_backends(dft_meta) == n_bufs) {
            if (dflash_carry_events_meta.size() < n_bufs) {
                dflash_carry_events_meta.resize(n_bufs, nullptr);
            }
            for (size_t j = 0; j < n_bufs; ++j) {
                ggml_tensor * st_src = ggml_backend_meta_buffer_simple_tensor(stage, j);
                ggml_tensor * st_dst = ggml_backend_meta_buffer_simple_tensor(carry, j);
                ggml_backend_t b_tgt = ggml_backend_meta_simple_backend(tgt_meta, j);
                ggml_backend_t b_dft = ggml_backend_meta_simple_backend(dft_meta, j);
                const int64_t ne0 = st_src->ne[0] * n_rows;
                ggml_tensor cp_src = {};
                ggml_tensor cp_dst = {};
                for (ggml_tensor * t : { &cp_src, &cp_dst }) {
                    t->type  = GGML_TYPE_F32;
                    t->ne[0] = ne0;
                    t->ne[1] = t->ne[2] = t->ne[3] = 1;
                    t->nb[0] = ggml_type_size(GGML_TYPE_F32);
                    t->nb[1] = t->nb[2] = t->nb[3] = t->nb[0] * ne0;
                }
                cp_src.data   = (char *) st_src->data + (size_t) src_row0 * st_src->nb[1];
                cp_src.buffer = st_src->buffer;
                cp_dst.data   = (char *) st_dst->data + (size_t) dst_row0 * st_dst->nb[1];
                cp_dst.buffer = st_dst->buffer;

                ggml_backend_tensor_copy_async(b_dft, b_dft, &cp_src, &cp_dst);
                if (b_tgt != b_dft) {
                    if (dflash_carry_events_meta[j] == nullptr) {
                        dflash_carry_events_meta[j] = ggml_backend_event_new(ggml_backend_get_device(b_dft));
                    }
                    if (dflash_carry_events_meta[j] != nullptr) {
                        ggml_backend_event_record(dflash_carry_events_meta[j], b_dft);
                        ggml_backend_event_wait(b_tgt, dflash_carry_events_meta[j]);
                    } else {
                        ggml_backend_synchronize(b_dft);
                    }
                }
            }
            ctx_dft->is_synchronized = false;
            return true;
        }
    }

    // both row ranges are contiguous — one flat D2D copy through stack-local aliases
    // borrowing the stage/carry buffers (same idiom as llama-vbr-artifact-adopt)
    const int64_t ne0 = stage->ne[0] * n_rows;
    ggml_tensor cp_src = {};
    ggml_tensor cp_dst = {};
    for (ggml_tensor * t : { &cp_src, &cp_dst }) {
        t->type  = GGML_TYPE_F32;
        t->ne[0] = ne0;
        t->ne[1] = t->ne[2] = t->ne[3] = 1;
        t->nb[0] = ggml_type_size(GGML_TYPE_F32);
        t->nb[1] = t->nb[2] = t->nb[3] = t->nb[0] * ne0;
    }
    cp_src.data   = (char *) stage->data + (size_t) src_row0 * stage->nb[1];
    cp_src.buffer = stage->buffer;
    cp_dst.data   = (char *) carry->data + (size_t) dst_row0 * carry->nb[1];
    cp_dst.buffer = carry->buffer;

    // Prefer an async D2D copy on the DRAFTER's own GPU backend stream (not target's!) when both
    // stage and carry live on the same device: the target context has already synchronized, and
    // enqueuing on ctx_dft's stream guarantees stream-ordered visibility for the subsequent draft
    // graph with zero host cudaStreamSynchronize stall.
    bool copied_async = false;
    if (ctx_dft != nullptr) {
        ggml_backend_dev_t dev_src = stage->buffer ? ggml_backend_buft_get_device(ggml_backend_buffer_get_type(stage->buffer)) : nullptr;
        ggml_backend_dev_t dev_dst = carry->buffer ? ggml_backend_buft_get_device(ggml_backend_buffer_get_type(carry->buffer)) : nullptr;
        if (dev_src != nullptr && dev_src == dev_dst) {
            for (const auto & b : ctx_dft->backends) {
                if (ggml_backend_get_device(b.get()) == dev_dst) {
                    ggml_backend_tensor_copy_async(b.get(), b.get(), &cp_src, &cp_dst);
                    ctx_dft->is_synchronized = false;
                    // Order subsequent target-stream writes to `stage` behind this drafter-stream copy
                    // via a GPU-side event so spooling/reuse cannot overwrite the source before copy completes.
                    // Use the actual simple writing backend retained at stage init (handles meta/tensor-split targets).
                    ggml_backend_t b_tgt = dflash_stage_writer;
                    if (b_tgt == nullptr) {
                        for (const auto & bt : backends) {
                            if (ggml_backend_get_device(bt.get()) == dev_src) {
                                b_tgt = bt.get();
                                break;
                            }
                        }
                    }
                    if (b_tgt != nullptr && b_tgt != b.get()) {
                        if (dflash_carry_event == nullptr) {
                            dflash_carry_event = ggml_backend_event_new(dev_dst);
                        }
                        if (dflash_carry_event != nullptr) {
                            ggml_backend_event_record(dflash_carry_event, b.get());
                            ggml_backend_event_wait(b_tgt, dflash_carry_event);
                        } else {
                            ggml_backend_synchronize(b.get());
                        }
                    } else if (b_tgt == nullptr) {
                        // Cannot resolve the target writer stream (e.g. opaque backend): fence synchronously.
                        ggml_backend_synchronize(b.get());
                    }
                    copied_async = true;
                    break;
                }
            }
        }
    }
    if (!copied_async) {
        ggml_backend_tensor_copy(&cp_src, &cp_dst);
    }

    return true;
}

void llama_context::set_dflash_oneg_inject(ggml_tensor * carry, int32_t n_inject) {
    cparams.dflash_oneg_stage    = carry;
    cparams.dflash_oneg_n_inject = n_inject;
}

void llama_context::dspark_f_rnn_seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst) {
    ggml_tensor * f_rnn = cparams.dspark_f_rnn;
    if (f_rnn == nullptr || seq_id_src == seq_id_dst ||
            seq_id_src < 0 || seq_id_src >= f_rnn->ne[1] ||
            seq_id_dst < 0 || seq_id_dst >= f_rnn->ne[1]) {
        return;
    }
    synchronize();
    const size_t col_bytes = f_rnn->nb[1];
    std::vector<uint8_t> tmp(col_bytes);
    ggml_backend_tensor_get(f_rnn, tmp.data(), (size_t) seq_id_src * col_bytes, col_bytes);
    ggml_backend_tensor_set(f_rnn, tmp.data(), (size_t) seq_id_dst * col_bytes, col_bytes);
}

void llama_context::set_dflash_topk(int k) {
    cparams.dflash_topk = (k >= 1) ? k : 1;
}

void llama_context::set_dflash_block_size(int n) {
    GGML_ASSERT(n == 0 || (n >= 3 && n <= model.hparams.dflash_block_size));
    if (cparams.dflash_block_size != n) {
        cparams.dflash_block_size = n;
        invalidate_graph_results();
    }
}

void llama_context::set_dflash_n_emit(int n) {
    cparams.dflash_n_emit = std::max(0, n);
}

void llama_context::set_dflash_n_slots(int n) {
    const int clamped = std::max(1, std::min(n, (int) LLAMA_DFLASH_MAX_SLOTS));
    if (cparams.dflash_n_slots == clamped) {
        return;
    }
    cparams.dflash_n_slots = clamped;
    // drafter graph ctx_len depends on n_slots → force a fresh reserve on next decode
    sched_need_reserve = true;
    invalidate_graph_results();
}

void llama_context::set_dflash_capture(const int32_t * layer_ids, int32_t n_layers) {
    // store layer IDs for the graph builder (still needed so qwen35.cpp knows which layers)
    cparams.dflash_capture_layers.clear();
    for (int32_t i = 0; i < n_layers; ++i) {
        cparams.dflash_capture_layers.push_back(layer_ids[i]);
    }

    // set up eval callback for zero-graph-modification capture
    dflash_capture = std::make_unique<dflash_capture_data>();
    dflash_capture->hiddens = &layer_hiddens;
    layer_hiddens.assign(1, std::vector<dflash_layer_hidden_buf>(n_layers));

    for (int32_t i = 0; i < n_layers; ++i) {
        dflash_capture->layer_ids.push_back(layer_ids[i]);
        std::string name = "l_out-" + std::to_string(layer_ids[i]);
        dflash_capture->hidden_name_idx[name] = i;
        dflash_capture->tensor_names.push_back(std::move(name));
    }

    // install our eval callback (replaces any existing one)
    cparams.cb_eval = dflash_eval_callback;
    cparams.cb_eval_user_data = dflash_capture.get();

    // GPU tape, eval callback hidden scatter, and QKV per-seq metadata
    // all support multi-seq ubatches. However, the server's
    // batch can mix prompt + TG tokens from different slots; split_equal
    // on such mixed batches produces incorrect ubatches. Expose the flag
    // so callers can toggle it off for verify-only decodes.
    if (memory) {
        memory->set_force_split_seq(true);
    }

    allocate_capture_stage_gpu();
}

// GPU capture staging: one [n_embd, LLAMA_DFLASH_MAX_VERIFY_TOKENS] tensor per captured
// layer, allocated on the GPU (or in a meta buffer under --split-mode tensor, where the
// split-state callback defaults unknown names to MIRRORED — the post-allreduce l_out is
// mirrored too, so the graph-embedded copy is a device-local write on every GPU and the
// consumer reads shard 0). Failure to allocate just leaves the eval-callback path active.
void llama_context::allocate_capture_stage_gpu() {
    if (!dflash_capture || dflash_capture->layer_ids.empty() || !dflash_capture->stage_tensors.empty()) {
        return;
    }

    ggml_backend_buffer_type_t buft = nullptr;
    if (ggml_backend_t gpu_backend = find_gpu_backend()) {
        buft = ggml_backend_get_default_buffer_type(gpu_backend);
    } else if (ggml_backend_t meta_backend = find_meta_backend()) {
        buft = ggml_backend_get_default_buffer_type(meta_backend);
    }
    if (!buft) {
        return; // CPU-only context: host capture is already free of device syncs
    }

    const int n_layers   = (int) dflash_capture->layer_ids.size();
    const int max_tokens = (int) LLAMA_DFLASH_MAX_VERIFY_TOKENS;
    const int64_t n_embd = model.hparams.n_embd;

    size_t ctx_mem = ggml_tensor_overhead() * (n_layers + 2);
    struct ggml_init_params ctx_params = { ctx_mem, nullptr, true };
    ggml_context * stage_ctx = ggml_init(ctx_params);

    dflash_capture->stage_tensors.reserve(n_layers);
    for (int i = 0; i < n_layers; ++i) {
        ggml_tensor * t = ggml_new_tensor_2d(stage_ctx, GGML_TYPE_F32, n_embd, max_tokens);
        ggml_format_name(t, "dflash_stage-%d", i);
        dflash_capture->stage_tensors.push_back(t);
    }

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(stage_ctx, buft);
    if (!buf) {
        LLAMA_LOG_WARN("%s: failed to allocate GPU capture staging — falling back to eval-callback capture\n", __func__);
        dflash_capture->stage_tensors.clear();
        ggml_free(stage_ctx);
        return;
    }

    dflash_capture->stage_ctx = stage_ctx;
    dflash_capture->stage_buf = buf;
    dflash_capture->stage_max_tokens = max_tokens;

    // cparams.capture_stage stays null until the decode loop marks a covered ubatch

    LLAMA_LOG_INFO("%s: allocated GPU capture staging: %d layers x %d tokens x %" PRId64 " embd (%.1f MB)\n",
        __func__, n_layers, max_tokens, n_embd, ggml_backend_buffer_get_size(buf) / (1024.0 * 1024.0));
}

void llama_context::set_capture_stage_enabled(bool enabled) {
    if (!dflash_capture) {
        return;
    }
    dflash_capture->stage_enabled = enabled;
}

int32_t llama_context::dflash_capture_stage_get(int32_t layer_idx, const void ** data) {
    if (!dflash_capture || dflash_capture->stage_n_tokens <= 0 ||
        layer_idx < 0 || layer_idx >= (int32_t) dflash_capture->stage_tensors.size()) {
        return 0;
    }
    ggml_tensor * t = dflash_capture->stage_tensors[layer_idx];
    if (t->buffer && ggml_backend_buffer_is_meta(t->buffer)) {
        ggml_tensor * shard = ggml_backend_meta_buffer_simple_tensor(t, 0);
        if (!shard || !shard->data) {
            return 0;
        }
        *data = shard->data;
    } else {
        *data = t->data;
    }
    return dflash_capture->stage_n_tokens;
}

void llama_context::dflash_reset_hidden_capture() {
    if (!dflash_capture) {
        return;
    }
    // reset every slot because a single decode() may hold ubatches for multiple slots
    for (auto & slot_bufs : layer_hiddens) {
        for (auto & buf : slot_bufs) {
            buf.n_tokens = 0;
        }
    }
    // The decode loop sets ubatch per iteration; null it here so a callback
    // that fires outside the loop can't read a stale pointer.
    dflash_capture->ubatch = nullptr;
    // Staging validity is per-decode: the decode loop re-arms it for staged ubatches.
    dflash_capture->stage_active = false;
    dflash_capture->stage_n_tokens = 0;
    dflash_capture->tape_stage_n_tokens = 0;
}

// idempotent: populates recurrent-layer ids + tape name map the first time it's called.
// Both set_tape_recording(true) and allocate_tape_gpu() fall through here so the setup
// order between them is flexible.
void llama_context::dflash_ensure_recurrent_setup() {
    if (!dflash_capture || !dflash_capture->recurrent_layer_ids.empty()) {
        return;
    }
    const auto & hparams = model.hparams;
    for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
        if (hparams.is_recr(il)) {
            int idx = (int) dflash_capture->recurrent_layer_ids.size();
            dflash_capture->recurrent_layer_ids.push_back(il);

            std::string il_str = std::to_string(il);
            dflash_capture->tape_name_map["k_conv_predelta-" + il_str]        = {idx, DFLASH_TAPE_K};
            dflash_capture->tape_name_map["v_conv_predelta-" + il_str]        = {idx, DFLASH_TAPE_V};
            dflash_capture->tape_name_map["gate-" + il_str]                   = {idx, DFLASH_TAPE_GATE};
            dflash_capture->tape_name_map["beta-" + il_str]                   = {idx, DFLASH_TAPE_BETA};
            dflash_capture->tape_name_map["linear_attn_qkv_mixed-" + il_str] = {idx, DFLASH_TAPE_QKV};
        }
    }
    dflash_capture->tape_layers.resize(dflash_capture->recurrent_layer_ids.size());
}

void llama_context::set_tape_recording(bool enable) {
    if (!dflash_capture) {
        return;
    }

    const bool graph_changed = dflash_capture->tape_enabled != enable;
    dflash_capture->tape_enabled = enable;

    if (enable) {
        dflash_ensure_recurrent_setup();
        if (dflash_capture->tapes.empty()) {
            allocate_tape_gpu(1, LLAMA_DFLASH_MAX_VERIFY_TOKENS);
        }
    }

    // expose to graph builder via cparams — populate all tape pointers so graph
    // reservation accounts for worst-case per-seq copy ops.
    if (enable && !dflash_capture->tapes.empty()) {
        const int n_tapes = (int) dflash_capture->tapes.size();
        cparams.tape_gpu = dflash_capture->tapes[0].get();
        cparams.tape_gpu_n_seqs = n_tapes;
        for (int s = 0; s < n_tapes && s < (int) LLAMA_DFLASH_MAX_SLOTS; ++s) {
            cparams.tape_gpu_seqs[s] = dflash_capture->tapes[s].get();
        }
        for (int s = n_tapes; s < (int) LLAMA_DFLASH_MAX_SLOTS; ++s) {
            cparams.tape_gpu_seqs[s] = nullptr;
        }
    } else {
        cparams.tape_gpu = nullptr;
        cparams.tape_gpu_n_seqs = 0;
        for (int s = 0; s < (int) LLAMA_DFLASH_MAX_SLOTS; ++s) {
            cparams.tape_gpu_seqs[s] = nullptr;
        }
    }

    // Tape copies are graph topology, not runtime parameters. A cached graph
    // built for the previous recording state must not survive the toggle.
    if (graph_changed) {
        invalidate_graph_results();
    }
}

static llama_memory_recurrent * get_recurrent_mem(llama_memory_t mem);
static bool dflash_states_on_one_device(const llama_hparams & hparams, llama_memory_recurrent * mem_recurrent);

void llama_context::allocate_tape_gpu(int n_slots, int max_tokens) {
    if (!dflash_capture) {
        return;
    }

    if (n_slots < 1) {
        n_slots = 1;
    }

    // Keep layer_hiddens outer dim in sync with the slot count regardless of
    // whether GPU tape gets allocated. Hidden-state capture is needed by every
    // DFlash-enabled context (target side); tape allocation only fires for
    // models with DeltaNet-style recurrent layers (drafter side).
    if (!layer_hiddens.empty() && (int) layer_hiddens.size() != n_slots) {
        const size_t n_capture_layers = layer_hiddens.front().size();
        layer_hiddens.resize(n_slots);
        for (auto & slot_bufs : layer_hiddens) {
            if (slot_bufs.size() != n_capture_layers) {
                slot_bufs.resize(n_capture_layers);
            }
        }
    }

    dflash_ensure_recurrent_setup();

    if (dflash_capture->recurrent_layer_ids.empty()) {
        return;
    }

    ggml_backend_t gpu_backend  = find_gpu_backend();
    ggml_backend_t meta_backend = gpu_backend ? nullptr : find_meta_backend();
    if (!gpu_backend && !meta_backend) {
        return; // no GPU, fall back to CPU tape via eval callback
    }

    // The meta tape split rules assume the fused-GDN k layout (H_k = n_group, not
    // repeated). With decomposed GDN under tensor split, skip the tape — the server
    // then rolls back via exact re-decode.
    if (meta_backend && !(cparams.fused_gdn_ar && cparams.fused_gdn_ch)) {
        if (dflash_capture) {
            dflash_capture->tape_meta_failed = true;
        }
        return;
    }

    // Once a GPU tape exists, the eval callback stops capturing k/v/gate/beta on the CPU —
    // so only allocate it when replay can actually use it (states on one non-host device,
    // or head-sharded behind one meta buffer where replay runs per simple device — see
    // llama_dflash_tape_replay_available). Otherwise fall back to the CPU tape, which
    // captures everything the CPU replay needs.
    {
        auto * mem_recurrent = get_recurrent_mem(memory.get());
        if (!mem_recurrent || (!meta_backend && !dflash_states_on_one_device(model.hparams, mem_recurrent))) {
            return;
        }
    }

    const auto & hparams = model.hparams;
    const auto & rec_ids = dflash_capture->recurrent_layer_ids;
    const int n_rec = (int) rec_ids.size();

    // DeltaNet dimensions
    // k shape at capture: [ssm_d_state, H_k, n_tokens] where H_k depends on fused GDN
    // v/gate/beta shape: [S, H_v, n_tokens] or [1, H_v, n_tokens]
    const int64_t S = hparams.ssm_d_state;     // 256 for Qwen3.5-27B
    const int64_t H_v = hparams.ssm_dt_rank;   // 8 (num_v_heads)
    // when fused GDN is active, k is NOT repeated (kernel handles GQA internally)
    const int64_t H_k = (cparams.fused_gdn_ar && cparams.fused_gdn_ch)
                       ? (int64_t) hparams.ssm_n_group   // 1 (not repeated)
                       : H_v;                             // 8 (repeated)
    const int64_t conv_ch =
        (int64_t) hparams.n_embd_r() / (hparams.ssm_d_conv - 1);
    dflash_capture->tapes.clear();
    dflash_capture->tapes.reserve(n_slots);

    size_t total_size = 0;

    for (int slot = 0; slot < n_slots; ++slot) {
        // allocate ggml context for this slot's tensor descriptors
        // (k/v/gate/beta + qkv staging)
        size_t ctx_mem = ggml_tensor_overhead() * (n_rec * 5 + 2);
        struct ggml_init_params ctx_params = { ctx_mem, nullptr, true };
        struct ggml_context * tape_ctx = ggml_init(ctx_params);

        auto tape = std::make_unique<dflash_tape_gpu>();
        tape->layers.resize(n_rec);
        tape->layer_ids = dflash_capture->recurrent_layer_ids;
        tape->max_tokens = max_tokens;
        tape->ctx = tape_ctx;
        for (int li = 0; li < n_rec; ++li) {
            auto & tl = tape->layers[li];
            const int il = rec_ids[li];
            tl.k    = ggml_new_tensor_3d(tape_ctx, GGML_TYPE_F32, S, H_k, (int64_t)max_tokens);
            tl.v    = ggml_new_tensor_3d(tape_ctx, GGML_TYPE_F32, S, H_v, (int64_t)max_tokens);
            tl.gate = ggml_new_tensor_3d(tape_ctx, GGML_TYPE_F32, (int64_t)1, H_v, (int64_t)max_tokens);
            tl.beta = ggml_new_tensor_3d(tape_ctx, GGML_TYPE_F32, (int64_t)1, H_v, (int64_t)max_tokens);
            // names drive the meta split-state rules (llama_meta_device_get_split_state):
            // shards must line up with the GDN input tensors the graph copies slice from
            ggml_format_name(tl.k,    "dflash_tape_k_l%d",   il);
            ggml_format_name(tl.v,    "dflash_tape_v_l%d",   il);
            ggml_format_name(tl.gate, "dflash_tape_g_l%d",   il);
            ggml_format_name(tl.beta, "dflash_tape_b_l%d",   il);
            if (gpu_backend || meta_backend) {
                // Stage QKV in the graph on every GPU path. Tensor split needs the
                // authoritative name-rule layout to avoid a misordered inferred
                // gather. Fixed-tape rollback gathers this tensor only when the
                // host conv rebuild actually consumes it.
                tl.qkv = ggml_new_tensor_2d(tape_ctx, GGML_TYPE_F32, conv_ch, (int64_t)max_tokens);
                ggml_format_name(tl.qkv, "dflash_tape_qkv_l%d", il);
            }
        }

        tape->buf = ggml_backend_alloc_ctx_tensors(tape_ctx, gpu_backend ? gpu_backend : meta_backend);

        if (!tape->buf) {
            LLAMA_LOG_WARN("%s: failed to allocate GPU tape buffer for slot %d, falling back to CPU tape\n",
                __func__, slot);
            ggml_free(tape_ctx);
            dflash_capture->tapes.clear();
            return;
        }

        total_size += ggml_backend_buffer_get_size(tape->buf);
        dflash_capture->tapes.push_back(std::move(tape));
    }

    // Under tensor split, replay runs one graph per simple device over shard views. That
    // is only sound when the tape's per-device head shards line up with the state cache's:
    // device j's tape v/gate/beta heads must be exactly the heads whose S x S state blocks
    // live in device j's s_l shard. Verify once here; on mismatch (unusual --tensor-split
    // ratios can round shard boundaries differently) drop the tape — the server then uses
    // the exact re-decode rollback.
    if (meta_backend) {
        auto * mem_recurrent = get_recurrent_mem(memory.get());
        const size_t n_devs = ggml_backend_meta_n_backends(meta_backend);
        bool consistent = mem_recurrent != nullptr;
        for (size_t j = 0; consistent && j < n_devs; ++j) {
            for (int li = 0; consistent && li < n_rec; ++li) {
                const int il = rec_ids[li];
                ggml_tensor * v_shard = ggml_backend_meta_buffer_simple_tensor(dflash_capture->tapes[0]->layers[li].v, j);
                ggml_tensor * g_shard = ggml_backend_meta_buffer_simple_tensor(dflash_capture->tapes[0]->layers[li].gate, j);
                ggml_tensor * s_shard = ggml_backend_meta_buffer_simple_tensor(mem_recurrent->s_l[il], j);
                if (!v_shard || !g_shard || !s_shard ||
                    v_shard->ne[1] != g_shard->ne[1] ||
                    s_shard->ne[0] != S * S * v_shard->ne[1]) {
                    LLAMA_LOG_WARN("%s: tape/state shard mismatch (dev %zu, layer %d: tape H_v=%" PRId64 ", state n_embd=%" PRId64 ") — dropping GPU tape, rollback falls back to re-decode\n",
                        __func__, j, il, v_shard ? v_shard->ne[1] : -1, s_shard ? s_shard->ne[0] : -1);
                    consistent = false;
                }
            }
        }
        if (!consistent) {
            dflash_capture->tapes.clear();
            dflash_capture->tape_meta_failed = true;
            return;
        }
    }

    dflash_capture->active_tape_idx = 0;

    LLAMA_LOG_INFO("%s: allocated GPU tape buffers: %.1f MB total (%d slot%s, %d layers, %d max tokens)\n",
        __func__, total_size / (1024.0 * 1024.0), n_slots, n_slots == 1 ? "" : "s", n_rec, max_tokens);
}

void llama_context::set_active_dflash_slot(int slot_idx) {
    if (!dflash_capture || dflash_capture->tapes.empty()) {
        return;
    }
    if (slot_idx < 0 || slot_idx >= (int) dflash_capture->tapes.size()) {
        LLAMA_LOG_WARN("%s: slot %d out of range [0, %d) — ignoring\n",
            __func__, slot_idx, (int) dflash_capture->tapes.size());
        return;
    }
    if (slot_idx == dflash_capture->active_tape_idx) {
        return;
    }
    dflash_capture->active_tape_idx = slot_idx;
    cparams.tape_gpu = dflash_capture->active_tape();
    // sync per-seq array (single-seq mode for external callers)
    cparams.tape_gpu_seqs[0] = cparams.tape_gpu;
    cparams.tape_gpu_n_seqs = 1;
    // graph nodes hold references to the previous slot's tape tensors; invalidate
    // so the next decode rebuilds with the new slot's tensors.
    invalidate_graph_results();
}

ggml_backend_t llama_context::find_gpu_backend() {
    for (auto & backend : backends) {
        auto * dev = ggml_backend_get_device(backend.get());
        if (dev && (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_IGPU)) { // accept APU/IGPU (gfx1151 Strix Halo)
            return backend.get();
        }
    }
    return nullptr;
}

// --split-mode tensor: the compute backend is the meta backend (device type META,
// invisible to find_gpu_backend). Tape/replay code paths that can operate per-device
// use this to detect it.
ggml_backend_t llama_context::find_meta_backend() {
    for (auto & backend : backends) {
        if (ggml_backend_is_meta(backend.get())) {
            return backend.get();
        }
    }
    return nullptr;
}

// true iff every recurrent state buffer is resident on one non-host device — the
// precondition for the GPU tape-replay graph (views into s_l, one compute backend)
static bool dflash_states_on_one_device(const llama_hparams & hparams, llama_memory_recurrent * mem_recurrent) {
    ggml_backend_dev_t first_dev = nullptr;
    for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
        if (!hparams.is_recr(il)) {
            continue;
        }
        ggml_tensor * s_tensor = mem_recurrent->s_l[il];
        if (!s_tensor || !s_tensor->buffer) {
            continue;
        }
        if (ggml_backend_buffer_is_host(s_tensor->buffer)) {
            return false;
        }
        auto * buft = ggml_backend_buffer_get_type(s_tensor->buffer);
        auto * dev  = buft ? ggml_backend_buft_get_device(buft) : nullptr;
        if (dev) {
            if (!first_dev) {
                first_dev = dev;
            } else if (dev != first_dev) {
                return false;
            }
        }
    }
    return true;
}

bool llama_context::tape_replay_available() {
    auto * mem_recurrent = get_recurrent_mem(memory.get());
    if (!mem_recurrent) {
        return false;
    }

    if (find_gpu_backend()) {
        return dflash_states_on_one_device(model.hparams, mem_recurrent);
    }

    if (find_meta_backend()) {
        // tensor split: replay runs per simple device over shard views. Before capture
        // setup exists this is a predictive answer; once it does, the tape allocation
        // (with its shard-consistency check) is the authority — callers should re-probe
        // after speculative init.
        if (!dflash_capture) {
            return true;
        }
        if (dflash_capture->tape_meta_failed) {
            return false;
        }
        if (dflash_capture->tapes.empty()) {
            allocate_tape_gpu(1, LLAMA_DFLASH_MAX_VERIFY_TOKENS);
        }
        return !dflash_capture->tapes.empty();
    }

    return false;
}

// Tensor-split GDN rollback: one small graph per simple device, entirely over that
// device's shards — tape k/v/gate/beta shards (written by the graph-embedded copies,
// sharded by the dflash_tape_* split rules) and the s_l state shard. GDN heads are
// independent, so no cross-device communication is needed; correctness of the
// tape-shard/state-shard head alignment is verified once in allocate_tape_gpu.
// Shared tail of a tape-replay layer graph: sigmoid(beta) → 4D state view at the cell →
// gated_delta_net (K=1; caller supplies Q with zero semantics — the attention output is
// discarded, only the state update matters) → extract the new state from the result
// (layout: [attn_output | new_state]) and copy it back over the cell. The state-view
// stride math must match the forward pass's ggml_reshape_4d layout (see qwen3next.cpp);
// a flat [S*S*H_v,1,1,1] view is rejected by the synced op's state-shape asserts.
// Used by both the single-backend and the per-device meta replay paths — keep the
// subtle offset/layout math in one place.
static void dflash_build_gdn_state_update(
        ggml_context * ctx, ggml_cgraph * graph,
        ggml_tensor * q_in, ggml_tensor * k_in, ggml_tensor * v_in,
        ggml_tensor * g_in, ggml_tensor * b_in,
        ggml_tensor * s_tensor, size_t s_byte_offset,
        int64_t S, int64_t H_v, int n_accepted) {
    const int64_t n_embd_s = S * S * H_v;
    const size_t  s_esz    = ggml_element_size(s_tensor);

    // GDN accepts pitched rows for Q/K/V but requires gate to be fully
    // contiguous; CUDA sigmoid likewise requires its beta input contiguous.
    // One-token views already satisfy both contracts. Batched replay
    // materializes only these tiny [1,H_v,T] fields, leaving QKV transport
    // packed and publication at one D2D copy.
    if (!ggml_is_contiguous(g_in)) {
        g_in = ggml_cont(ctx, g_in);
    }
    if (!ggml_is_contiguous(b_in)) {
        b_in = ggml_cont(ctx, b_in);
    }
    GGML_ASSERT(ggml_is_contiguous(g_in));
    GGML_ASSERT(ggml_is_contiguous(b_in));
    ggml_tensor * b_sigmoid = ggml_sigmoid(ctx, b_in);
    ggml_tensor * s_view = ggml_view_4d(ctx, s_tensor, S, S, H_v, (int64_t) 1,
        S * s_esz, S * S * s_esz, n_embd_s * s_esz, s_byte_offset);

    ggml_tensor * result = ggml_gated_delta_net(ctx, q_in, k_in, v_in, g_in, b_sigmoid, s_view, /*K=*/1);

    const size_t attn_bytes = (size_t) (S * H_v * n_accepted) * ggml_element_size(result);
    ggml_tensor * result_state = ggml_view_1d(ctx, result, n_embd_s, attn_bytes);
    ggml_tensor * s_write = ggml_view_1d(ctx, s_tensor, n_embd_s, s_byte_offset);

    ggml_build_forward_expand(graph, ggml_cpy(ctx, result_state, s_write));
}

static bool dflash_prepare_staged_qkv_replay(
        dflash_capture_data & cap,
        dflash_tape_gpu *     tape_gpu,
        llama_seq_id          seq_id,
        int                   n_accepted) {
    cap.replay_tape_n_tokens = 0;
    if (!tape_gpu || !tape_gpu->qkv_staged()) {
        return true;
    }

    const int n_recorded = cap.tape_stage_n_tokens;
    if (n_recorded <= 0 || n_accepted > n_recorded ||
        tape_gpu->layers.size() != cap.tape_layers.size()) {
        LLAMA_LOG_ERROR(
            "%s: invalid staged QKV replay metadata for seq %d "
            "(recorded=%d, accepted=%d, device_layers=%zu, host_layers=%zu)\n",
            __func__, seq_id, n_recorded, n_accepted,
            tape_gpu->layers.size(), cap.tape_layers.size());
        return false;
    }

    // Allocate and validate every host destination before the GDN graph can
    // mutate live S-state. Sync then performs only non-allocating device reads
    // before the shipped host conv-state rebuild.
    try {
        for (size_t li = 0; li < tape_gpu->layers.size(); ++li) {
            const auto & layer = tape_gpu->layers[li];
            const ggml_tensor * qkv = layer.qkv;
            const size_t expected_stride =
                qkv ? (size_t) qkv->ne[0] * sizeof(float) : 0;
            if (!qkv || qkv->type != GGML_TYPE_F32 ||
                qkv->ne[0] <= 0 || qkv->ne[1] < n_recorded ||
                qkv->nb[1] != expected_stride) {
                LLAMA_LOG_ERROR(
                    "%s: seq %d layer %zu has invalid staged QKV tensor\n",
                    __func__, seq_id, li);
                return false;
            }
            auto & host = cap.tape_layers[li];
            host.qkv_mixed.resize((size_t) qkv->ne[0] * n_recorded);
            host.conv_channels = qkv->ne[0];
            host.n_tokens = n_recorded;
            host.n_seqs = 1;
            host.seq_ids[0] = seq_id;
        }
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR(
            "%s: could not allocate staged QKV gather for seq %d: %s\n",
            __func__, seq_id, err.what());
        return false;
    }

    cap.replay_tape_n_tokens = n_recorded;
    return true;
}

bool llama_context::tape_replay_meta(ggml_backend_t meta_backend, llama_memory_recurrent * mem_recurrent,
                                     int32_t cell_idx, int n_accepted, llama_seq_id seq_id) {
    const auto & hparams = model.hparams;
    const auto & rec_ids = dflash_capture->recurrent_layer_ids;
    auto & tape_layers   = dflash_capture->tape_layers;

    dflash_tape_gpu * tgpu = nullptr;
    if (seq_id >= 0 && seq_id < (int) dflash_capture->tapes.size()) {
        tgpu = dflash_capture->tapes[seq_id].get();
    }
    if (!tgpu) {
        LLAMA_LOG_ERROR("%s: no exact GPU tape for seq %d\n", __func__, seq_id);
        return false;
    }

    const int64_t S = hparams.ssm_d_state;
    const size_t n_devs = ggml_backend_meta_n_backends(meta_backend);
    const int n_rec = (int) rec_ids.size();

    GGML_ASSERT(dflash_capture->replay_meta_ctxs.empty()); // tape_replay_sync ran (tape_replay entry syncs)
    dflash_capture->replay_meta_bufs.resize(n_devs, nullptr);
    dflash_capture->replay_meta_buf_sizes.resize(n_devs, 0);

    // tape index for each recurrent layer (device-invariant)
    std::vector<int> li_to_gpu(n_rec, -1);
    for (int li = 0; li < n_rec; ++li) {
        for (int i = 0; i < (int) tgpu->layer_ids.size(); ++i) {
            if (tgpu->layer_ids[i] == rec_ids[li]) { li_to_gpu[li] = i; break; }
        }
    }

    bool launched = false;
    for (size_t j = 0; j < n_devs; ++j) {
        ggml_backend_t simple_backend = ggml_backend_meta_simple_backend(meta_backend, j);

        // per layer: 4 tape views + q scale + b sigmoid + s view + GDN + result view +
        // s write + cpy = 11 graph nodes (views are ops); size with headroom
        size_t ctx_mem = ggml_tensor_overhead() * ((size_t) n_rec * 16 + 4) + ggml_graph_overhead_custom(n_rec * 14, false);
        struct ggml_init_params ctx_params = { ctx_mem, nullptr, true };
        struct ggml_context * ctx = ggml_init(ctx_params);
        struct ggml_cgraph * graph = ggml_new_graph_custom(ctx, n_rec * 14, false);

        int n_nodes = 0;
        for (int li = 0; li < n_rec; ++li) {
            const int il = rec_ids[li];
            auto & tape = tape_layers[li];
            // n_tokens comes from the qkv_mixed capture (or qkv staging) for this decode
            if (tape.n_tokens <= 0 || n_accepted > tape.n_tokens) continue;

            const int gpu_li = li_to_gpu[li];
            if (gpu_li < 0) continue;
            auto & tl = tgpu->layers[gpu_li];

            ggml_tensor * k_shard = ggml_backend_meta_buffer_simple_tensor(tl.k, j);
            ggml_tensor * v_shard = ggml_backend_meta_buffer_simple_tensor(tl.v, j);
            ggml_tensor * g_shard = ggml_backend_meta_buffer_simple_tensor(tl.gate, j);
            ggml_tensor * b_shard = ggml_backend_meta_buffer_simple_tensor(tl.beta, j);
            ggml_tensor * s_shard = ggml_backend_meta_buffer_simple_tensor(mem_recurrent->s_l[il], j);
            if (!k_shard || !v_shard || !g_shard || !b_shard || !s_shard) continue;

            const int64_t H_k_j = k_shard->ne[1];
            const int64_t H_v_j = v_shard->ne[1];
            if (H_k_j <= 0 || H_v_j <= 0) continue; // this device holds no heads of this layer

            const int64_t n_embd_s_j = S * S * H_v_j;
            GGML_ASSERT(s_shard->ne[0] == n_embd_s_j); // verified at allocate_tape_gpu

            ggml_tensor * k_in = ggml_view_3d(ctx, k_shard, S, H_k_j, (int64_t) n_accepted,
                                              k_shard->nb[1], k_shard->nb[2], 0);
            ggml_tensor * v_in = ggml_view_3d(ctx, v_shard, S, H_v_j, (int64_t) n_accepted,
                                              v_shard->nb[1], v_shard->nb[2], 0);
            ggml_tensor * g_in = ggml_view_3d(ctx, g_shard, (int64_t) 1, H_v_j, (int64_t) n_accepted,
                                              g_shard->nb[1], g_shard->nb[2], 0);
            ggml_tensor * b_in = ggml_view_3d(ctx, b_shard, (int64_t) 1, H_v_j, (int64_t) n_accepted,
                                              b_shard->nb[1], b_shard->nb[2], 0);

            // Q: zeros of k's shape — produced in-graph, no host upload
            ggml_tensor * q_in = ggml_scale(ctx, k_in, 0.0f);

            dflash_build_gdn_state_update(ctx, graph, q_in, k_in, v_in, g_in, b_in,
                s_shard, (size_t) cell_idx * s_shard->nb[1], S, H_v_j, n_accepted);
            n_nodes++;
        }

        if (n_nodes == 0) {
            ggml_free(ctx);
            continue;
        }

        // allocate intermediates (scale/sigmoid/GDN results) in this device's persistent
        // grow-only scratch (same scheme as the single-backend path's replay_buf)
        ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(simple_backend);
        const size_t needed = ggml_backend_alloc_ctx_tensors_from_buft_size(ctx, buft);
        bool allocation_failed = false;
        if (needed > dflash_capture->replay_meta_buf_sizes[j]) {
            ggml_backend_buffer_t replacement =
                dflash_capture->replay_force_alloc_failure_once
                    ? nullptr
                    : ggml_backend_buft_alloc_buffer(buft, needed);
            dflash_capture->replay_force_alloc_failure_once = false;
            if (replacement) {
                if (dflash_capture->replay_meta_bufs[j]) {
                    ggml_backend_buffer_free(dflash_capture->replay_meta_bufs[j]);
                }
                dflash_capture->replay_meta_bufs[j] = replacement;
                dflash_capture->replay_meta_buf_sizes[j] =
                    ggml_backend_buffer_get_size(replacement);
            } else {
                allocation_failed = true;
            }
        }
        if (allocation_failed || !dflash_capture->replay_meta_bufs[j]) {
            LLAMA_LOG_ERROR(
                "%s: failed to allocate exact replay buffer on device %zu\n",
                __func__, j);
            ggml_free(ctx);
            ggml_backend_synchronize(meta_backend);
            for (auto * launched_ctx : dflash_capture->replay_meta_ctxs) {
                ggml_free(launched_ctx);
            }
            dflash_capture->replay_meta_ctxs.clear();
            return false;
        }
        {
            struct ggml_tallocr talloc = ggml_tallocr_new(dflash_capture->replay_meta_bufs[j]);
            for (ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
                if (t->data == nullptr && t->view_src == nullptr) {
                    ggml_tallocr_alloc(&talloc, t);
                } else if (t->view_src != nullptr && t->buffer == nullptr) {
                    ggml_backend_view_init(t);
                }
            }
        }

        const ggml_status status =
            ggml_backend_graph_compute_async(simple_backend, graph);
        if (status != GGML_STATUS_SUCCESS) {
            LLAMA_LOG_ERROR(
                "%s: exact replay launch failed on device %zu: %s\n",
                __func__, j, ggml_status_to_string(status));
            ggml_backend_synchronize(meta_backend);
            ggml_free(ctx);
            for (auto * launched_ctx : dflash_capture->replay_meta_ctxs) {
                ggml_free(launched_ctx);
            }
            dflash_capture->replay_meta_ctxs.clear();
            return false;
        }

        dflash_capture->replay_meta_ctxs.push_back(ctx);
        launched = true;
    }

    if (!launched) {
        LLAMA_LOG_ERROR(
            "%s: no tensor-split replay graph launched for seq %d; "
            "conv state left at the restored boundary\n",
            __func__, seq_id);
        return false;
    }

    // conv rebuild + pos advance deferred to tape_replay_sync()
    dflash_capture->replay_pending = true;
    dflash_capture->replay_gpu_backend = meta_backend; // synchronize() fans out to all simple backends
    dflash_capture->replay_n_accepted = n_accepted;
    dflash_capture->replay_cell_idx = cell_idx;
    dflash_capture->replay_seq_id = seq_id;
    dflash_capture->replay_mem_recurrent = mem_recurrent;
    return true;
}

bool llama_context::tape_replay(llama_seq_id seq_id, int n_accepted) {
    if (n_accepted <= 0) {
        return true;
    }
    if (!dflash_capture) {
        return false;
    }

    // ensure any previous async replay is complete before launching a new one
    if (!tape_replay_sync()) {
        return false;
    }

    if (dflash_capture->tape_layers.empty()) {
        return false;
    }

    auto * mem_recurrent = get_recurrent_mem(memory.get());
    if (!mem_recurrent) {
        LLAMA_LOG_WARN("%s: tape replay requires recurrent memory\n", __func__);
        return false;
    }

    const auto & hparams = model.hparams;
    const auto & rec_ids = dflash_capture->recurrent_layer_ids;
    auto & tape_layers   = dflash_capture->tape_layers;

    // find the tail cell for this seq_id
    int32_t cell_idx = -1;
    if (seq_id >= 0 && (uint32_t) seq_id < mem_recurrent->size) {
        int32_t tail = mem_recurrent->cells[seq_id].tail;
        if (tail >= 0) {
            cell_idx = tail;
        }
    }
    if (cell_idx < 0) {
        LLAMA_LOG_WARN("%s: no active cell for seq %d\n", __func__, seq_id);
        return false;
    }

    dflash_tape_gpu * replay_tape = nullptr;
    if (seq_id >= 0 && seq_id < (llama_seq_id) dflash_capture->tapes.size()) {
        replay_tape = dflash_capture->tapes[seq_id].get();
    }
    if (!dflash_prepare_staged_qkv_replay(
            *dflash_capture, replay_tape, seq_id, n_accepted)) {
        LLAMA_LOG_ERROR(
            "%s: staged QKV for seq %d is not replayable; "
            "state left at the restored boundary\n",
            __func__, seq_id);
        return false;
    }

    const uint32_t n_embd_s = hparams.n_embd_s();

    // find a GPU backend for graph computation
    ggml_backend_t gpu_backend = find_gpu_backend();

    if (!gpu_backend) {
        // tensor split: replay per simple device over shard views (host reads of the
        // head-sharded meta tensors would be the #22 corruption class — never CPU here)
        if (ggml_backend_t meta_backend = find_meta_backend()) {
            if (dflash_capture->active_tape()) {
                return tape_replay_meta(
                    meta_backend, mem_recurrent, cell_idx, n_accepted, seq_id);
            }
            LLAMA_LOG_ERROR(
                "%s: tensor-split rollback has no exact GPU tape\n", __func__);
            return false;
        }
        // CPU-only contexts retain their legacy approximate replay behavior.
        // Exact callers gate this API with tape_replay_available(), which is
        // false without a GPU/meta backend.
        tape_replay_cpu(mem_recurrent, cell_idx, n_accepted);
        tape_replay_conv(mem_recurrent, cell_idx, n_accepted, seq_id);
        return true;
    }

    // Partial offload: the direct GPU graph cannot use a host/multi-device state
    // row. A legacy host tape can still use approximate CPU replay; an active GPU
    // tape is an exact-only operation and must fail closed.
    if (!dflash_states_on_one_device(hparams, mem_recurrent)) {
        if (dflash_capture->active_tape()) {
            // unreachable by construction: allocate_tape_gpu only creates the GPU tape when
            // this same predicate holds, and states do not migrate afterwards. If it ever
            // fires, k/v/gate/beta live only in the GPU tape — there is nothing for
            // tape_replay_cpu to replay (see llama_dflash_tape_replay_available).
            LLAMA_LOG_ERROR(
                "%s: GPU tape active but recurrent states are not on one device\n",
                __func__);
            return false;
        } else {
            tape_replay_cpu(mem_recurrent, cell_idx, n_accepted);
        }
        tape_replay_conv(mem_recurrent, cell_idx, n_accepted, seq_id);
        return true;
    }

    // GPU tape replay: build a ggml graph with GDN ops for all recurrent layers
    const int n_rec = (int) rec_ids.size();
    if (n_rec == 0) goto conv_rebuild;

    {
        const size_t tensors_per_layer = 14;
        const size_t nodes_per_layer   = 12;
        size_t ctx_mem = ggml_tensor_overhead() * ((size_t)n_rec * tensors_per_layer + 8) +
                         ggml_graph_overhead_custom(n_rec * nodes_per_layer, false);
        struct ggml_init_params ctx_params = { ctx_mem, nullptr, true };
        struct ggml_context * ctx = ggml_init(ctx_params);

        struct ggml_cgraph * graph = ggml_new_graph_custom(ctx, n_rec * nodes_per_layer, false);

        struct replay_input {
            ggml_tensor * q;
            ggml_tensor * k;
            ggml_tensor * v;
            ggml_tensor * g;
            ggml_tensor * b;
            size_t tape_li;
            bool gpu_tape; // k/v/g/b are views into GPU tape (skip CPU upload)
        };
        std::vector<replay_input> inputs;
        inputs.reserve(n_rec);

        // look up GPU tape for this seq_id (graph-embedded copies wrote k/v/g/b here)
        dflash_tape_gpu * tgpu = replay_tape;


        for (int li = 0; li < n_rec; ++li) {
            int il = rec_ids[li];

            auto & tape = tape_layers[li];
            if (tape.n_tokens <= 0 || n_accepted > tape.n_tokens) continue;

            // find this layer in GPU tape (if available)
            int gpu_li = -1;
            if (tgpu) {
                for (int i = 0; i < (int) tgpu->layer_ids.size(); ++i) {
                    if (tgpu->layer_ids[i] == il) { gpu_li = i; break; }
                }
            }

            int64_t S, H_k, H_v;
            ggml_tensor * k_in, * v_in, * g_in, * b_in;
            bool use_gpu_tape = (gpu_li >= 0);

            if (use_gpu_tape) {
                auto & tl = tgpu->layers[gpu_li];
                S   = tl.k->ne[0];
                H_k = tl.k->ne[1];
                H_v = tl.v->ne[1];
                // views into GPU tape buffers — already populated by graph-embedded copies
                k_in = ggml_view_3d(ctx, tl.k, S, H_k, (int64_t)n_accepted,
                                    tl.k->nb[1], tl.k->nb[2], 0);
                v_in = ggml_view_3d(ctx, tl.v, S, H_v, (int64_t)n_accepted,
                                    tl.v->nb[1], tl.v->nb[2], 0);
                g_in = ggml_view_3d(
                    ctx, tl.gate, (int64_t) 1, H_v, (int64_t) n_accepted,
                    tl.gate->nb[1], tl.gate->nb[2], 0);
                b_in = ggml_view_3d(
                    ctx, tl.beta, (int64_t) 1, H_v, (int64_t) n_accepted,
                    tl.beta->nb[1], tl.beta->nb[2], 0);
            } else {
                S   = tape.S_k;
                H_k = tape.H_k;
                H_v = tape.H_v;
                k_in = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H_k, (int64_t)n_accepted, (int64_t)1);
                v_in = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H_v, (int64_t)n_accepted, (int64_t)1);
                g_in = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, (int64_t)1, H_v, (int64_t)n_accepted, (int64_t)1);
                b_in = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, (int64_t)1, H_v, (int64_t)n_accepted, (int64_t)1);
                ggml_set_input(k_in); ggml_set_input(v_in);
                ggml_set_input(g_in); ggml_set_input(b_in);
            }

            // Q: zeros (attention output discarded, only state update matters)
            ggml_tensor * q_in = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H_k, (int64_t)n_accepted, (int64_t)1);
            ggml_set_input(q_in);

            // one recurrent cell (n_embd_s) must be exactly the 4D state the shared
            // builder views — its read-back views rely on the same equality
            GGML_ASSERT((int64_t) n_embd_s == S * S * H_v);
            ggml_tensor * s_tensor = mem_recurrent->s_l[il];
            const size_t s_byte_offset = (size_t) cell_idx * n_embd_s * ggml_element_size(s_tensor);

            dflash_build_gdn_state_update(ctx, graph, q_in, k_in, v_in, g_in, b_in,
                s_tensor, s_byte_offset, S, H_v, n_accepted);

            inputs.push_back({
                q_in, k_in, v_in, g_in, b_in,
                (size_t) li, use_gpu_tape,
            });
        }

        if (inputs.empty()) {
            ggml_free(ctx);
            LLAMA_LOG_ERROR(
                "%s: exact replay graph has no recurrent-layer inputs\n", __func__);
            return false;
        }

        // allocate non-view tensors on GPU (reuse persistent buffer)
        ggml_backend_buffer_type_t gpu_buft = ggml_backend_get_default_buffer_type(gpu_backend);
        size_t needed = ggml_backend_alloc_ctx_tensors_from_buft_size(ctx, gpu_buft);

        const bool force_alloc_failure =
            dflash_capture->replay_force_alloc_failure_once;
        dflash_capture->replay_force_alloc_failure_once = false;
        bool allocation_failed = force_alloc_failure;
        if (needed > dflash_capture->replay_buf_size && !force_alloc_failure) {
            // Allocation failure must not consume a previously-good scratch
            // buffer. Publish the replacement only after allocation succeeds.
            ggml_backend_buffer_t replacement =
                ggml_backend_buft_alloc_buffer(gpu_buft, needed);
            if (replacement) {
                if (dflash_capture->replay_buf) {
                    ggml_backend_buffer_free(dflash_capture->replay_buf);
                }
                dflash_capture->replay_buf = replacement;
                dflash_capture->replay_buf_size =
                    ggml_backend_buffer_get_size(replacement);
            } else {
                allocation_failed = true;
            }
        }

        if (!dflash_capture->replay_buf || allocation_failed) {
            // The hand-written CPU recurrence uses a different reduction order
            // and is not an exact substitute for the CUDA graph. Fail closed
            // for redundant records.
            LLAMA_LOG_ERROR(
                "%s: failed to allocate exact GPU replay scratch; "
                "state left at the restored boundary\n",
                __func__);
            ggml_free(ctx);
            return false;
        }

        // assign tensors within the persistent buffer
        {
            struct ggml_tallocr talloc = ggml_tallocr_new(dflash_capture->replay_buf);
            struct ggml_tensor * t = ggml_get_first_tensor(ctx);
            while (t) {
                if (t->data == nullptr && t->view_src == nullptr) {
                    ggml_tallocr_alloc(&talloc, t);
                } else if (t->view_src != nullptr && t->buffer == nullptr) {
                    ggml_backend_view_init(t);
                }
                t = ggml_get_next_tensor(ctx, t);
            }
        }

        // upload data for tensors that need it
        for (auto & inp : inputs) {
            // Q: always needs zeros
            {
                const int64_t S = inp.q->ne[0];
                const int64_t H = inp.q->ne[1];
                size_t q_size = (size_t)(S * H * n_accepted);
                if (dflash_capture->replay_zeros.size() < q_size) {
                    dflash_capture->replay_zeros.resize(q_size, 0.0f);
                }
                ggml_backend_tensor_set(inp.q, dflash_capture->replay_zeros.data(), 0, ggml_nbytes(inp.q));
            }

            if (!inp.gpu_tape) {
                auto & tape = tape_layers[inp.tape_li];
                const int64_t S   = tape.S_k;
                const int64_t H_k = tape.H_k;
                const int64_t H_v = tape.H_v;

                ggml_backend_tensor_set(inp.k, tape.k.data(), 0, S * H_k * n_accepted * sizeof(float));
                ggml_backend_tensor_set(inp.v, tape.v.data(), 0, S * H_v * n_accepted * sizeof(float));
                ggml_backend_tensor_set(inp.g, tape.gate.data(), 0, H_v * n_accepted * sizeof(float));
                ggml_backend_tensor_set(inp.b, tape.beta.data(), 0, H_v * n_accepted * sizeof(float));
            }
        }

        // compute: launch GDN ops + state copies on GPU (async — overlap with next draft)
        const ggml_status status =
            ggml_backend_graph_compute_async(gpu_backend, graph);
        if (status != GGML_STATUS_SUCCESS) {
            LLAMA_LOG_ERROR(
                "%s: exact replay launch failed: %s\n",
                __func__, ggml_status_to_string(status));
            ggml_backend_synchronize(gpu_backend);
            ggml_free(ctx);
            return false;
        }

        // save deferred state for async completion
        dflash_capture->replay_pending = true;
        dflash_capture->replay_gpu_backend = gpu_backend;
        dflash_capture->replay_graph_ctx = ctx; // freed in tape_replay_sync
        dflash_capture->replay_n_accepted = n_accepted;
        dflash_capture->replay_cell_idx = cell_idx;
        dflash_capture->replay_seq_id = seq_id;
        dflash_capture->replay_mem_recurrent = mem_recurrent;
        return true; // conv rebuild deferred to tape_replay_sync()
    }

conv_rebuild:
    tape_replay_conv(mem_recurrent, cell_idx, n_accepted, seq_id);
    return true;
}

void llama_context::tape_replay_conv(llama_memory_recurrent * mem_recurrent, int32_t cell_idx, int n_accepted, llama_seq_id seq_id) {
    const auto & hparams = model.hparams;
    const auto & rec_ids = dflash_capture->recurrent_layer_ids;
    auto & tape_layers   = dflash_capture->tape_layers;
    const uint32_t n_embd_r = hparams.n_embd_r();

    // rebuild conv state from qkv_mixed tape (small, CPU is fine)
    for (size_t li = 0; li < rec_ids.size(); ++li) {
        int il = rec_ids[li];
        auto & tape = tape_layers[li];

        if (tape.n_tokens <= 0 || n_accepted > tape.n_tokens) continue;
        if (tape.qkv_mixed.empty() || !mem_recurrent->r_l[il]) continue;

        // for multi-seq verify, QKV mixed has per-seq data packed
        // contiguously as [channels, n_seq_tokens, n_seqs]. Find offset.
        size_t qkv_seq_offset = 0;
        if (tape.n_seqs > 1) {
            bool found = false;
            for (int s = 0; s < tape.n_seqs; ++s) {
                if (tape.seq_ids[s] == seq_id) { found = true; break; }
                qkv_seq_offset += (size_t) tape.n_tokens * (size_t) tape.conv_channels;
            }
            GGML_ASSERT(found && "tape_replay_conv: seq_id not found in tape");
        }

        ggml_tensor * r_tensor = mem_recurrent->r_l[il];
        const size_t r_offset = (size_t)cell_idx * n_embd_r * ggml_element_size(r_tensor);

        const int64_t conv_ch = tape.conv_channels;
        const int64_t conv_window = (int64_t)(n_embd_r / conv_ch); // kernel_size - 1

        std::vector<float> old_window(n_embd_r);
        ggml_backend_tensor_get(r_tensor, old_window.data(), r_offset, n_embd_r * sizeof(float));

        std::vector<float> new_conv(n_embd_r);
        for (int64_t w = 0; w < conv_window; ++w) {
            int src_pos = n_accepted + (int)w;
            for (int64_t ch = 0; ch < conv_ch; ++ch) {
                float val;
                if (src_pos < (int)conv_window) {
                    val = old_window[ch * conv_window + src_pos];
                } else {
                    val = tape.qkv_mixed[qkv_seq_offset + (src_pos - conv_window) * conv_ch + ch];
                }
                new_conv[ch * conv_window + w] = val;
            }
        }

        ggml_backend_tensor_set(r_tensor, new_conv.data(), r_offset, n_embd_r * sizeof(float));
    }

    mem_recurrent->cells[cell_idx].pos += n_accepted;
}

bool llama_context::tape_replay_sync() {
    if (!dflash_capture || !dflash_capture->replay_pending) {
        return true;
    }

    // wait for async GDN graph(s) to complete (a meta backend fans out to every device)
    ggml_backend_synchronize(dflash_capture->replay_gpu_backend);

    // free the graph context(s) — the meta scratch buffers are persistent (freed in dtor)
    ggml_free(dflash_capture->replay_graph_ctx);
    dflash_capture->replay_graph_ctx = nullptr;
    for (auto * ctx : dflash_capture->replay_meta_ctxs) {
        ggml_free(ctx);
    }
    dflash_capture->replay_meta_ctxs.clear();

    // QKV staged on GPU: gather it only now for the legacy host conv-state
    // rebuild. Under tensor split, the tape tensor's name-rule split state also
    // makes this gather channel-order-correct.
    {
        dflash_tape_gpu * tg = nullptr;
        const llama_seq_id rsid = dflash_capture->replay_seq_id;
        if (rsid >= 0 && rsid < (llama_seq_id) dflash_capture->tapes.size()) {
            tg = dflash_capture->tapes[rsid].get();
        }
        if (tg && tg->qkv_staged()) {
            const int n_tok = dflash_capture->replay_tape_n_tokens;
            bool gather_valid =
                n_tok > 0 &&
                tg->layers.size() == dflash_capture->tape_layers.size();
            for (size_t li = 0; gather_valid && li < tg->layers.size(); ++li) {
                const ggml_tensor * qkv = tg->layers[li].qkv;
                const auto & host = dflash_capture->tape_layers[li];
                gather_valid =
                    qkv && qkv->type == GGML_TYPE_F32 &&
                    qkv->ne[0] == host.conv_channels &&
                    qkv->ne[1] >= n_tok &&
                    host.n_tokens == n_tok &&
                    host.n_seqs == 1 &&
                    host.seq_ids[0] == rsid &&
                    host.qkv_mixed.size() ==
                        (size_t) qkv->ne[0] * n_tok;
            }
            if (!gather_valid) {
                LLAMA_LOG_ERROR(
                    "%s: staged QKV gather contract failed for seq %d "
                    "(snapshot_tokens=%d); replay is incomplete and must not be published\n",
                    __func__, rsid, n_tok);
                dflash_capture->replay_pending = false;
                dflash_capture->replay_tape_n_tokens = 0;
                dflash_capture->replay_mem_recurrent = nullptr;
                return false;
            }
            for (size_t li = 0; li < tg->layers.size(); ++li) {
                const ggml_tensor * qkv = tg->layers[li].qkv;
                auto & host = dflash_capture->tape_layers[li];
                ggml_backend_tensor_get(
                    qkv, host.qkv_mixed.data(), 0,
                    host.qkv_mixed.size() * sizeof(float));
            }
        } else if (dflash_capture->replay_tape_n_tokens != 0) {
            LLAMA_LOG_ERROR(
                "%s: replay has staged-QKV token snapshot but no staged tape "
                "for seq %d; replay is incomplete and must not be published\n",
                __func__, rsid);
            dflash_capture->replay_pending = false;
            dflash_capture->replay_tape_n_tokens = 0;
            dflash_capture->replay_mem_recurrent = nullptr;
            return false;
        }
    }

    // finish conv rebuild + position advance
    tape_replay_conv(dflash_capture->replay_mem_recurrent,
                     dflash_capture->replay_cell_idx,
                     dflash_capture->replay_n_accepted,
                     dflash_capture->replay_seq_id);

    dflash_capture->replay_pending = false;
    dflash_capture->replay_tape_n_tokens = 0;
    dflash_capture->replay_mem_recurrent = nullptr;
    return true;
}

// CPU fallback for tape replay (used when no GPU backend available)
void llama_context::tape_replay_cpu(llama_memory_recurrent * mem_recurrent, int32_t cell_idx, int n_accepted) {
    const auto & hparams = model.hparams;
    const auto & rec_ids = dflash_capture->recurrent_layer_ids;
    auto & tape_layers   = dflash_capture->tape_layers;
    const uint32_t n_embd_s = hparams.n_embd_s();

    for (size_t li = 0; li < rec_ids.size(); ++li) {
        int il = rec_ids[li];
        auto & tape = tape_layers[li];

        if (tape.n_tokens <= 0 || n_accepted > tape.n_tokens) continue;

        const int64_t S = tape.S_k;
        const int64_t H_k = tape.H_k;
        const int64_t H_v = tape.H_v;
        const int64_t head_ratio = H_v / H_k;

        ggml_tensor * s_tensor = mem_recurrent->s_l[il];
        const size_t s_offset = (size_t)cell_idx * n_embd_s * ggml_element_size(s_tensor);
        std::vector<float> state(n_embd_s);
        ggml_backend_tensor_get(s_tensor, state.data(), s_offset, n_embd_s * sizeof(float));

        for (int tok = 0; tok < n_accepted; ++tok) {
            for (int64_t hv = 0; hv < H_v; ++hv) {
                int64_t hk = hv / head_ratio;
                float g_val = expf(tape.gate[tok * H_v + hv]);
                float b_val = 1.0f / (1.0f + expf(-tape.beta[tok * H_v + hv]));

                float * S_h = state.data() + hv * S * S;
                const float * k_t = tape.k.data() + tok * (S * H_k) + hk * S;
                const float * v_t = tape.v.data() + tok * (S * H_v) + hv * S;

                // kv = S^T @ k, delta = (v - g*kv) * beta, S = g*S + k⊗delta (fused)
                for (int64_t col = 0; col < S; ++col) {
                    float kv = 0.0f;
                    for (int64_t row = 0; row < S; ++row) {
                        kv += S_h[col * S + row] * k_t[row];
                    }
                    float delta_col = (v_t[col] - g_val * kv) * b_val;
                    for (int64_t row = 0; row < S; ++row) {
                        S_h[col * S + row] = g_val * S_h[col * S + row] + k_t[row] * delta_col;
                    }
                }
            }
        }

        ggml_backend_tensor_set(s_tensor, state.data(), s_offset, n_embd_s * sizeof(float));
    }
}

bool llama_context::dflash_rollback(llama_seq_id seq_id, llama_seq_id seq_backup, int n_past_before, int n_accepted) {
    auto * mem_hybrid = dynamic_cast<llama_memory_hybrid *>(memory.get());
    if (!mem_hybrid) {
        LLAMA_LOG_WARN("%s: dflash_rollback requires hybrid memory\n", __func__);
        return false;
    }

    auto * mem_attn = mem_hybrid->get_mem_attn();
    auto * mem_recr = mem_hybrid->get_mem_recr();

    if (tree_bufs.n_tokens > 0) {
        // Tree mode: branch tokens may have polluted KV at accepted positions.
        // Remove ALL entries from n_past_before onwards and restore from backup.
        mem_attn->seq_rm_transient(seq_id, n_past_before, -1);
        mem_attn->try_seq_cp_transient(seq_backup, seq_id, n_past_before, -1);
    } else {
        // Flat mode: no duplicate entries at same position, safe to keep accepted KV
        int kv_keep_pos = n_past_before + n_accepted;
        mem_attn->seq_rm_transient(seq_id, kv_keep_pos, -1);
    }

    // Recurrent state: restore from backup, then tape replay. Keep the backup
    // live until the exact GPU launch succeeds so the caller can fall back to
    // restore + re-decode on any synchronous replay failure.
    mem_recr->seq_rm(seq_id, -1, -1);
    if (!mem_recr->try_seq_cp(seq_backup, seq_id, -1, -1)) {
        LLAMA_LOG_ERROR(
            "%s: failed to restore recurrent backup for seq %d\n",
            __func__, seq_id);
        return false;
    }

    // Replay DeltaNet state updates for accepted tokens
    if (!tape_replay(seq_id, n_accepted)) {
        return false;
    }

    mem_attn->seq_rm_transient(seq_backup, -1, -1);
    mem_recr->seq_rm(seq_backup, -1, -1);
    return true;
}

bool llama_context::dflash_prepare_branch(llama_seq_id seq_id, llama_seq_id seq_backup, int depth) {
    auto * mem_hybrid = dynamic_cast<llama_memory_hybrid *>(memory.get());
    if (!mem_hybrid) {
        LLAMA_LOG_WARN("%s: dflash_prepare_branch requires hybrid memory\n", __func__);
        return false;
    }

    auto * mem_recr = mem_hybrid->get_mem_recr();

    // restore recurrent state from backup (keep backup intact for subsequent branches)
    mem_recr->seq_rm(seq_id, -1, -1);
    if (!mem_recr->try_seq_cp(seq_backup, seq_id, -1, -1)) {
        return false;
    }

    // tape replay to get DeltaNet state after processing 'depth' tokens (root + main_path[1..depth-1])
    return tape_replay(seq_id, depth);
}

// round up to next bucket: 16, 32, 64, 128, 256, 512, 1024, 2048, ...
static int64_t cross_bucket(int64_t n) {
    if (n <= 16) return 16;
    int64_t b = 1;
    while (b < n) b <<= 1;
    return b;
}

static bool is_dflash_drafter_arch(llm_arch arch) {
    return arch == LLM_ARCH_DFLASH_DRAFT ||
           arch == LLM_ARCH_GEMMA4_DFLASH_DRAFT;
}

static int64_t dflash_max_cross_ctx() {
    static const int64_t max_ctx = [] {
        const char * e = getenv("GGML_DFLASH_MAX_CTX");
        return e ? (int64_t) atoi(e) : (int64_t) 4096;
    }();
    return max_ctx;
}

void llama_context::set_cross_data(const float * data, int64_t n_embd, int64_t n_tokens) {
    const int64_t max_ctx = dflash_max_cross_ctx();
    const int64_t capped = (max_ctx > 0 && n_tokens > max_ctx) ? max_ctx : n_tokens;
    const int64_t bucket = cross_bucket(capped);

    if (cross.n_enc != bucket &&
        (!is_dflash_drafter_arch(model.arch) ||
         bucket > dflash_cross_reserved_bucket)) {
        sched_need_reserve = true;
    }
    cross.n_embd    = n_embd;
    cross.n_enc     = bucket;
    cross.n_enc_real = n_tokens;  // actual full data length (for windowing in set_input)
    cross.ckv.active = false;     // legacy path owns the cross state now
    cross.v_embd.resize(n_embd * n_tokens);
    if (data) {
        memcpy(cross.v_embd.data(), data, n_embd * n_tokens * sizeof(float));
    }
}

// Per-seq cross data stash for multi-slot DFlash
void llama_context::set_cross_data_seq(llama_seq_id seq_id, const float * data, int64_t n_embd, int64_t n_tokens) {
    if (seq_id < 0) {
        set_cross_data(data, n_embd, n_tokens);
        return;
    }

    // Also update the single-slot v_embd — sequential (non-batched) draft() calls
    // read from v_embd directly, and the graph's set_input single-slot path uses it.
    set_cross_data(data, n_embd, n_tokens);

    auto & entry = cross.v_embd_per_seq[seq_id];
    entry.n_enc      = cross.n_enc;
    entry.n_enc_real = n_tokens;
    entry.v_embd.resize(n_embd * n_tokens);
    if (data) {
        memcpy(entry.v_embd.data(), data, n_embd * n_tokens * sizeof(float));
    }
}

void llama_context::set_cross_data_gpu(
        llama_seq_id seq_id, const void * d_staging, int cross_len,
        int n_layers, int n_embd_layer, set_tensor_d2d_fn_t fn_d2d) {
    int64_t n_target_features = (int64_t)n_layers * n_embd_layer;

    const int64_t max_ctx = dflash_max_cross_ctx();
    const int64_t capped = (max_ctx > 0 && cross_len > max_ctx) ? max_ctx : cross_len;
    const int64_t bucket = cross_bucket(capped);

    if (cross.n_enc != bucket &&
        (!is_dflash_drafter_arch(model.arch) ||
         bucket > dflash_cross_reserved_bucket)) {
        sched_need_reserve = true;
    }
    cross.n_embd     = n_target_features;
    cross.n_enc      = bucket;
    cross.n_enc_real = cross_len;
    cross.ckv.active = false;     // legacy GPU path owns the cross state now
    cross.v_embd_gpu = d_staging;
    cross.v_embd_gpu_n_enc_real = cross_len;
    cross.fn_set_tensor_d2d = fn_d2d;

    // ensure v_embd is non-empty so graph builders (llama-graph.cpp) use cross.n_enc
    // for sizing instead of falling back to hparams defaults
    if (cross.v_embd.size() != (size_t)(n_target_features * cross_len)) {
        cross.v_embd.resize(n_target_features * cross_len);
    }

    if (seq_id >= 0) {
        auto & entry = cross.v_embd_per_seq[seq_id];
        entry.n_enc      = bucket;
        entry.n_enc_real = cross_len;
        entry.v_embd_gpu = d_staging;
        entry.v_embd_gpu_n_enc_real = cross_len;
        if (entry.v_embd.size() != (size_t)(n_target_features * cross_len)) {
            entry.v_embd.resize(n_target_features * cross_len);
        }
    }
}

void llama_context::set_tree_mask(const uint8_t * visibility, int n_tree_tokens) {
    tree_mask.active = true;
    tree_mask.n_tree_tokens = n_tree_tokens;
    int n2 = n_tree_tokens * n_tree_tokens;
    tree_mask.visibility.assign(visibility, visibility + n2);
}

void llama_context::clear_tree_mask() {
    tree_mask.active = false;
    tree_mask.n_tree_tokens = 0;
    tree_mask.visibility.clear();
}

void llama_context::set_tree_parent_ids(const int32_t * parents, int n_tokens) {
    if (tree_bufs.disabled) {
        return; // multi-GPU: silently use flat chain verify
    }
    if (tree_bufs.max_tree_tokens < n_tokens) {
        // Allocate or reallocate — use exact size + small margin
        int alloc_size = n_tokens + 4;
        allocate_tree_buffers(alloc_size);
    }
    if (tree_bufs.disabled) {
        return; // allocate_tree_buffers detected multi-GPU
    }
    if (n_tokens > tree_bufs.max_tree_tokens) {
        LLAMA_LOG_WARN("%s: tree buffers too small (%d > %d), falling back to flat verify\n",
            __func__, n_tokens, tree_bufs.max_tree_tokens);
        tree_bufs.active = false;
        return;
    }
    tree_bufs.n_tokens = n_tokens;
    tree_bufs.active = true;

    // Copy to CPU buffer
    tree_bufs.parent_ids_cpu.assign(parents, parents + n_tokens);

    // Upload to GPU
    ggml_backend_tensor_set(tree_bufs.parent_ids_gpu, parents, 0, n_tokens * sizeof(int32_t));
}

void llama_context::clear_tree_parent_ids() {
    tree_bufs.active = false;
    tree_bufs.n_tokens = 0;
}

void llama_context::allocate_tree_buffers(int max_tree_tokens) {
    if (tree_bufs.disabled) {
        return;
    }
    if (tree_bufs.max_tree_tokens >= max_tree_tokens) {
        return; // already allocated enough
    }

    // Tree verify buffers live on GPU 0. When the model is split across multiple
    // GPUs, recurrent layers on other devices can't read parent_ids from GPU 0,
    // so the scheduler aborts. Disable tree mode and use the regular SSM_CONV +
    // GATED_DELTA_NET kernels instead. The verify batch is still processed in a
    // single llama_decode call — only the recurrent kernel changes, and for
    // linear chains the sequential kernel produces identical results.
    if (model.n_devices() > 1) {
        LLAMA_LOG_INFO("%s: multi-GPU detected (%zu devices) — disabling tree verify, using flat chain\n",
                       __func__, model.n_devices());
        tree_bufs.disabled = true;
        return;
    }

    if (getenv("GGML_NO_TREE_VERIFY")) {
        LLAMA_LOG_INFO("%s: GGML_NO_TREE_VERIFY set — disabling tree verify, using flat chain\n", __func__);
        tree_bufs.disabled = true;
        return;
    }

    // Free existing
    if (tree_bufs.buffer) {
        ggml_backend_buffer_free(tree_bufs.buffer);
        tree_bufs.buffer = nullptr;
    }
    if (tree_bufs.ggml_ctx) {
        ggml_free(tree_bufs.ggml_ctx);
        tree_bufs.ggml_ctx = nullptr;
    }

    tree_bufs.max_tree_tokens = max_tree_tokens;
    tree_bufs.ssm_intermediates.clear();

    const auto & hparams = model.hparams;
    const int64_t d_inner = hparams.ssm_d_inner;
    const int64_t num_v_heads = hparams.ssm_dt_rank;
    const int64_t head_v_dim = (num_v_heads > 0) ? d_inner / num_v_heads : 0;

    if (head_v_dim == 0 || num_v_heads == 0) {
        return; // not a hybrid model
    }

    // Count recurrent layers
    int n_recurrent = 0;
    for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
        if (hparams.is_recr(i)) {
            n_recurrent++;
        }
    }
    if (n_recurrent == 0) return;

    // Calculate total buffer size
    // Per layer: [head_v_dim, head_v_dim, num_v_heads, max_tree_tokens] in f16
    const int64_t inter_elems_per_layer = head_v_dim * head_v_dim * num_v_heads * max_tree_tokens;
    const size_t inter_bytes_per_layer = inter_elems_per_layer * sizeof(ggml_fp16_t);
    const size_t parent_ids_bytes = max_tree_tokens * sizeof(int32_t);
    const size_t total_bytes = n_recurrent * inter_bytes_per_layer + parent_ids_bytes;

    // Create ggml context for tensor metadata
    struct ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead() * (n_recurrent + 1) + ggml_graph_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    tree_bufs.ggml_ctx = ggml_init(params);

    // Create tensors
    tree_bufs.parent_ids_gpu = ggml_new_tensor_1d(tree_bufs.ggml_ctx, GGML_TYPE_I32, max_tree_tokens);
    ggml_set_name(tree_bufs.parent_ids_gpu, "tree_parent_ids");

    tree_bufs.ssm_intermediates.resize(n_recurrent);
    for (int i = 0; i < n_recurrent; i++) {
        // Flat 1D tensor for simplicity, reshape in graph building
        tree_bufs.ssm_intermediates[i] = ggml_new_tensor_1d(tree_bufs.ggml_ctx, GGML_TYPE_F16, inter_elems_per_layer);
        char name[64];
        snprintf(name, sizeof(name), "tree_ssm_inter_%d", i);
        ggml_set_name(tree_bufs.ssm_intermediates[i], name);
    }

    // Allocate GPU buffer
    auto * buft = ggml_backend_get_default_buffer_type(ggml_backend_sched_get_backend(sched.get(), 0));
    tree_bufs.buffer = ggml_backend_alloc_ctx_tensors_from_buft(tree_bufs.ggml_ctx, buft);

    if (!tree_bufs.buffer) {
        LLAMA_LOG_WARN("%s: failed to allocate tree verify buffers (%.1f MB) — using flat chain verify\n", __func__,
                        total_bytes / (1024.0 * 1024.0));
        tree_bufs.max_tree_tokens = 0;
        tree_bufs.disabled = true;
        ggml_free(tree_bufs.ggml_ctx);
        tree_bufs.ggml_ctx = nullptr;
        return;
    }

    LLAMA_LOG_INFO("%s: allocated tree verify buffers: %d layers × %d tokens = %.1f MB\n", __func__,
                   n_recurrent, max_tree_tokens, total_bytes / (1024.0 * 1024.0));

    tree_bufs.parent_ids_cpu.resize(max_tree_tokens);
}

void llama_context::tree_rollback(int commit_n, const int32_t * parents) {
    if (!tree_bufs.active || commit_n < 0) return;

    const auto & hparams = model.hparams;

    auto * mem_hybrid = dynamic_cast<llama_memory_hybrid *>(get_memory());
    llama_memory_recurrent * mem_recr = nullptr;
    if (mem_hybrid) {
        mem_recr = mem_hybrid->get_mem_recr();
    } else {
        mem_recr = dynamic_cast<llama_memory_recurrent *>(get_memory());
    }
    if (!mem_recr) return;

    int32_t cell_idx = -1;
    for (uint32_t i = 0; i < mem_recr->size; ++i) {
        if (mem_recr->cells[i].has_seq_id(0)) {
            cell_idx = (int32_t)i;
            break;
        }
    }
    if (cell_idx < 0) return;

    const uint32_t n_embd_s = hparams.n_embd_s();
    const uint32_t n_embd_r = hparams.n_embd_r();

    (void)parents; // unused for now (linear parents in flat mode)

    // Count recurrent layers
    int n_rec = 0;
    for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
        if (hparams.is_recr(il)) n_rec++;
    }

    // Restore SSM state from f16 intermediates via GPU graph
    if (n_rec > 0) {
        ggml_backend_t gpu_backend = find_gpu_backend();

        size_t ctx_mem = ggml_tensor_overhead() * ((size_t)n_rec * 4 + 2) +
                         ggml_graph_overhead_custom(n_rec * 4, false);
        struct ggml_init_params ctx_params = { ctx_mem, nullptr, true };
        struct ggml_context * ctx = ggml_init(ctx_params);

        struct ggml_cgraph * graph = ggml_new_graph_custom(ctx, n_rec * 4, false);

        int recurrent_idx = 0;
        for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
            if (!hparams.is_recr(il)) continue;

            ggml_tensor * inter = tree_bufs.ssm_intermediates[recurrent_idx];
            size_t src_offset = (size_t)commit_n * n_embd_s * sizeof(ggml_fp16_t);

            // Source: f16 view into intermediate buffer at commit_n
            ggml_tensor * src_view = ggml_view_1d(ctx, inter, n_embd_s, src_offset);

            // Destination: f32 view into recurrent state
            ggml_tensor * s_tensor = mem_recr->s_l[il];
            size_t s_offset = (size_t)cell_idx * n_embd_s * ggml_element_size(s_tensor);
            ggml_tensor * dst_view = ggml_view_1d(ctx, s_tensor, n_embd_s, s_offset);

            // Copy f16 → f32 (ggml_cpy handles type conversion)
            ggml_tensor * cpy = ggml_cpy(ctx, src_view, dst_view);
            ggml_build_forward_expand(graph, cpy);

            recurrent_idx++;
        }

        // Initialize view buffers (required for direct backend compute)
        struct ggml_tensor * t = ggml_get_first_tensor(ctx);
        while (t) {
            if (t->view_src != nullptr && t->buffer == nullptr) {
                ggml_backend_view_init(t);
            }
            t = ggml_get_next_tensor(ctx, t);
        }

        if (gpu_backend) {
            ggml_backend_graph_compute(gpu_backend, graph);
        } else {
            ggml_backend_sched_graph_compute(sched.get(), graph);
        }
        ggml_free(ctx);
    }

    // Reconstruct conv state: restore backup conv first, then shift by n_accepted
    // (Same approach as tape_replay_conv in dflash_rollback)
    if (dflash_capture && !dflash_capture->tape_layers.empty()) {
        const auto & rec_ids = dflash_capture->recurrent_layer_ids;
        auto & tape_layers = dflash_capture->tape_layers;
        const int n_accepted = commit_n + 1;

        // Find backup cell to restore conv state from
        int32_t backup_cell = -1;
        for (uint32_t i = 0; i < mem_recr->size; ++i) {
            if (mem_recr->cells[i].has_seq_id(1)) { // seq_backup = 1
                backup_cell = (int32_t)i;
                break;
            }
        }

        for (size_t li = 0; li < rec_ids.size(); ++li) {
            int il = rec_ids[li];
            auto & tape = tape_layers[li];

            if (tape.n_tokens <= 0 || n_accepted > tape.n_tokens) continue;
            if (tape.qkv_mixed.empty() || !mem_recr->r_l[il]) continue;

            ggml_tensor * r_tensor = mem_recr->r_l[il];
            const size_t r_offset = (size_t)cell_idx * n_embd_r * ggml_element_size(r_tensor);

            const int64_t conv_ch = tape.conv_channels;
            const int64_t conv_window = (int64_t)(n_embd_r / conv_ch);

            // Read pre-verify conv state from backup cell
            std::vector<float> old_window(n_embd_r);
            if (backup_cell >= 0) {
                const size_t backup_offset = (size_t)backup_cell * n_embd_r * ggml_element_size(r_tensor);
                ggml_backend_tensor_get(r_tensor, old_window.data(), backup_offset, n_embd_r * sizeof(float));
            } else {
                // No backup available — read from current (will be slightly wrong for commit_n < 2)
                ggml_backend_tensor_get(r_tensor, old_window.data(), r_offset, n_embd_r * sizeof(float));
            }

            // Shift window forward by n_accepted (same as tape_replay conv rebuild)
            std::vector<float> new_conv(n_embd_r);
            for (int64_t w = 0; w < conv_window; ++w) {
                int src_pos = n_accepted + (int)w;
                for (int64_t ch = 0; ch < conv_ch; ++ch) {
                    float val;
                    if (src_pos < (int)conv_window) {
                        val = old_window[ch * conv_window + src_pos];
                    } else {
                        val = tape.qkv_mixed[(src_pos - conv_window) * conv_ch + ch];
                    }
                    new_conv[ch * conv_window + w] = val;
                }
            }

            ggml_backend_tensor_set(r_tensor, new_conv.data(), r_offset, n_embd_r * sizeof(float));
        }
    }

    // Set cell.pos to the target position (absolute, set by caller via set_tree_seq0_count).
    // In tree mode, prepare() sets cell.pos to last ubatch position which is unpredictable
    // (branches may be last). So we use the absolute target: n_past_before + commit_n.
    const int target_pos = tree_bufs.n_seq0_tokens; // repurposed: caller passes absolute target pos
    if (target_pos >= 0) {
        mem_recr->cells[cell_idx].pos = target_pos;
    }

    clear_tree_parent_ids();
}

float * llama_context::get_embeddings_layer_inp(uint32_t lid) {
    output_reorder();

    GGML_ASSERT(lid < embd_layer_inp.size() && embd_layer_inp[lid].has_data());

    return embd_layer_inp[lid].data;
}

llama_token llama_context::get_sampled_token_ith(int32_t idx) {
    output_reorder();

    if (!sampling.sampled.has_data()) {
        return LLAMA_TOKEN_NULL;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        GGML_ASSERT(row < (int64_t) sampling.sampled.size);
        return sampling.sampled.data[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled token id %d, reason: %s\n", __func__, idx, err.what());
        return LLAMA_TOKEN_NULL;
    }
}

float * llama_context::get_sampled_probs_ith(int32_t idx) {
    output_reorder();

    if (!sampling.probs.has_data()) {
        return nullptr;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.probs_count.size() || sampling.probs_count[row] == 0) {
            return nullptr;
        }
        return sampling.probs.data + row*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled probs id %d, reason: %s\n", __func__, idx, err.what());
        return nullptr;
    }
}

float * llama_context::get_sampled_logits_ith(int32_t idx) {
    output_reorder();

    if (!sampling.logits.has_data()) {
        return nullptr;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.logits_count.size() || sampling.logits_count[row] == 0) {
            return nullptr;
        }
        return sampling.logits.data + row*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled logits id %d, reason: %s\n", __func__, idx, err.what());
        return nullptr;
    }
}

const llama_token * llama_context::get_sampled_candidates_ith(int32_t idx) {
    output_reorder();

    try {
        const int64_t row = output_resolve_row(idx);
        if (sampling.candidates.has_data() &&
            (size_t) row < sampling.candidates_count.size() &&
            sampling.candidates_count[row] > 0) {
            return sampling.candidates.data + row*model.vocab.n_tokens();
        }
    } catch (const std::exception & err) {
        // fallback to full vocab list
        GGML_UNUSED(err);
    }

    return sampling.token_ids_full_vocab.data();
}

size_t llama_context::get_sampled_candidates_count(int32_t idx) {
    output_reorder();

    if (!sampling.candidates.has_data()) {
        return 0;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.candidates_count.size()) {
            return 0;
        }
        return sampling.candidates_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled candidates count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}

size_t llama_context::get_sampled_logits_count(int32_t idx) {
    output_reorder();

    if (!sampling.logits.has_data()) {
        return model.vocab.n_tokens();
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.logits_count.size()) {
            return 0;
        }
        return sampling.logits_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled logits count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}

size_t llama_context::get_sampled_probs_count(int32_t idx) {
    output_reorder();

    if (!sampling.probs.has_data()) {
        return 0;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.probs_count.size()) {
            return 0;
        }
        return sampling.probs_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled probs count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}


void llama_context::attach_threadpool(
           ggml_threadpool_t threadpool,
           ggml_threadpool_t threadpool_batch) {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->threadpool       = threadpool;
    this->threadpool_batch = threadpool_batch ? threadpool_batch : threadpool;
}

void llama_context::detach_threadpool() {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->threadpool       = nullptr;
    this->threadpool_batch = nullptr;
}

void llama_context::set_n_threads(int32_t n_threads, int32_t n_threads_batch) {
    LLAMA_LOG_DEBUG("%s: n_threads = %d, n_threads_batch = %d\n", __func__, n_threads, n_threads_batch);

    cparams.n_threads       = n_threads;
    cparams.n_threads_batch = n_threads_batch;
}

void llama_context::set_abort_callback(bool (*abort_callback)(void * data), void * abort_callback_data) {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->abort_callback      = abort_callback;
    this->abort_callback_data = abort_callback_data;

    for (auto & backend : backends) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend.get()));
        if (reg) {
            auto * set_abort_callback_fn = (ggml_backend_set_abort_callback_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_abort_callback");
            if (set_abort_callback_fn) {
                set_abort_callback_fn(backend.get(), this->abort_callback, this->abort_callback_data);
            }
        }
    }
}

void llama_context::set_embeddings(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    cparams.embeddings = value;

    // TODO: not sure yet if we want to reserve here
    //sched_need_reserve = true;
}

void llama_context::set_embeddings_nextn(bool value, bool masked) {
    LLAMA_LOG_DEBUG("%s: value = %d, masked = %d\n", __func__, value, masked);

    if (cparams.embeddings_nextn != value || cparams.embeddings_nextn_masked != masked) {
        // these flags change the graph shape
        sched_need_reserve = true;
        mtp_h_stage_valid_rows  = 0;
        mtp_h_stage_host_synced = true;
    }

    cparams.embeddings_nextn        = value;
    cparams.embeddings_nextn_masked = masked;
}

void llama_context::set_embeddings_layer_inp(uint32_t lid, bool enable) {
    LLAMA_LOG_DEBUG("%s: lid = %d, enable = %d\n", __func__, lid, enable);

    GGML_ASSERT(lid <= model.hparams.n_layer());

    cparams.embeddings_layer_inp[lid] = enable;

    // note: without this reserve, the draft acceptance drops to zero. not sure why - this is unexpected
    sched_need_reserve = true;
}

void llama_context::set_nextn_layer_offset(int32_t offset) {
    cparams.nextn_layer_offset = offset;
}

bool llama_context::set_mtp_draft_chain(bool enable) {
    if (enable == (cparams.mtp_chain_tok != nullptr)) {
        return true;
    }
    if (enable && !mtp_chain_tok) {
        const auto & hparams = model.hparams;
        if (!model.supports_mtp_draft_chain()) {
            return false;
        }
        // the stages live with the MTP block so its graph reads and writes them in place
        ggml_backend_dev_t dev = model.dev_layer(hparams.n_layer());
        mtp_chain_backend = backend_for_device(dev);
        if (!mtp_chain_backend) {
            return false;
        }

        ggml_init_params ip = { 5 * ggml_tensor_overhead(), nullptr, true };
        ggml_context_ptr chain_ctx { ggml_init(ip) };
        ggml_tensor * tok = ggml_new_tensor_1d(chain_ctx.get(), GGML_TYPE_I32, 1);
        ggml_tensor * h   = ggml_new_tensor_1d(chain_ctx.get(), GGML_TYPE_F32, hparams.n_embd_out());
        ggml_tensor * p   = ggml_new_tensor_1d(chain_ctx.get(), GGML_TYPE_F32, 1);
        ggml_set_name(tok, "mtp_chain_tok");
        ggml_set_name(h,   "mtp_chain_h");
        ggml_set_name(p,   "mtp_chain_p");

        // a host token embedding would put each draft's gather on the CPU behind a readback of
        // the previous draft's token; a trimmed head only ever proposes its own vocabulary, so
        // keep just those rows on the device
        const auto & layer = model.layers[hparams.n_layer()];
        ggml_tensor * embd_w = layer.nextn.embed_tokens ? layer.nextn.embed_tokens : model.tok_embd;
        ggml_tensor * head_w = layer.nextn.shared_head_head ? layer.nextn.shared_head_head : model.output;
        ggml_tensor * e    = nullptr;
        ggml_tensor * embd = nullptr;
        ggml_tensor * d2t_eff = model.d2t ? model.d2t : (cparams.embeddings_nextn_masked ? model.mtp_draft_vocab.ids : nullptr);
        const bool dynamic_vocab = model.d2t == nullptr && cparams.embeddings_nextn_masked && model.mtp_draft_vocab.supp_cap > 0;
        if (!dynamic_vocab && embd_w && embd_w->buffer && ggml_backend_buffer_is_host(embd_w->buffer) && ggml_is_contiguous(embd_w) &&
                ggml_get_type_traits(embd_w->type)->to_float &&
                d2t_eff && d2t_eff->type == GGML_TYPE_I32 && head_w == model.output) {
            e    = ggml_new_tensor_1d(chain_ctx.get(), GGML_TYPE_F32, embd_w->ne[0]);
            embd = ggml_new_tensor_2d(chain_ctx.get(), embd_w->type, embd_w->ne[0], d2t_eff->ne[0]);
            ggml_set_name(e,    "mtp_chain_e");
            ggml_set_name(embd, "mtp_chain_embd");
        }

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(chain_ctx.get(), ggml_backend_dev_buffer_type(dev));
        if (!buf) {
            return false;
        }
        mtp_chain_buf.reset(buf);

        if (embd) {
            std::vector<int32_t> ids(embd->ne[1]);
            ggml_backend_tensor_get(d2t_eff, ids.data(), 0, ggml_nbytes(d2t_eff));
            const size_t row = embd_w->nb[1];
            std::vector<uint8_t> rows(ggml_nbytes(embd));
            // the ids ascend, so read each run of consecutive rows at once
            for (size_t i = 0, j; i < ids.size(); i = j) {
                for (j = i + 1; j < ids.size() && ids[j] == ids[j - 1] + 1; ++j) {}
                ggml_backend_tensor_get(embd_w, rows.data() + i * row, (size_t) ids[i] * row, (j - i) * row);
            }
            ggml_backend_tensor_set(embd, rows.data(), 0, rows.size());
        }

        // pinned so the per-draft readback and seed upload stay asynchronous
        ggml_backend_buffer_type_t hist_buft = ggml_backend_dev_host_buffer_type(dev);
        mtp_chain_hist_buf.reset(ggml_backend_buft_alloc_buffer(hist_buft ? hist_buft : ggml_backend_cpu_buffer_type(),
                mtp_chain_hist_max * (sizeof(llama_token) + sizeof(float)) + mtp_chain_seed_ring * sizeof(llama_token)));
        if (!mtp_chain_hist_buf) {
            mtp_chain_buf.reset();
            return false;
        }

        mtp_chain_ctx = std::move(chain_ctx);
        mtp_chain_tok = tok;
        mtp_chain_h   = h;
        mtp_chain_p   = p;
        mtp_chain_e    = e;
        mtp_chain_embd = embd;
    }
    cparams.mtp_chain_tok  = enable ? mtp_chain_tok  : nullptr;
    cparams.mtp_chain_h    = enable ? mtp_chain_h    : nullptr;
    cparams.mtp_chain_p    = (enable && mtp_chain_need_prob) ? mtp_chain_p : nullptr;
    cparams.mtp_chain_e    = enable ? mtp_chain_e    : nullptr;
    cparams.mtp_chain_embd = enable ? mtp_chain_embd : nullptr;
    return true;
}

void llama_context::set_mtp_draft_chain_prob(bool need_prob) {
    mtp_chain_need_prob = need_prob;
    if (cparams.mtp_chain_tok) {
        cparams.mtp_chain_p = need_prob ? mtp_chain_p : nullptr;
    }
}

void llama_context::mtp_draft_chain_seed(llama_token token, const float * h) {
    GGML_ASSERT(cparams.mtp_chain_tok);
    ggml_backend_tensor_set(mtp_chain_tok, &token, 0, sizeof(token));
    ggml_backend_tensor_set(mtp_chain_h, h, 0, ggml_nbytes(mtp_chain_h));
    if (mtp_chain_e) {
        // the seed is a target token, possibly outside the head vocabulary: dequantize its row here
        const auto & layer = model.layers[model.hparams.n_layer()];
        const ggml_tensor * src = layer.nextn.embed_tokens ? layer.nextn.embed_tokens : model.tok_embd;
        std::vector<uint8_t> row(src->nb[1]);
        std::vector<float> e(src->ne[0]);
        ggml_backend_tensor_get(src, row.data(), (size_t) token * src->nb[1], src->nb[1]);
        ggml_get_type_traits(src->type)->to_float(row.data(), e.data(), src->ne[0]);
        ggml_backend_tensor_set(mtp_chain_e, e.data(), 0, ggml_nbytes(mtp_chain_e));
    }
}

bool llama_context::mtp_draft_chain_seed_from_carry(llama_seq_id seq_id, llama_token token) {
    if (!cparams.mtp_chain_tok || !mtp_chain_h || !mtp_chain_backend || mtp_chain_e != nullptr ||
            !mtp_carry_buf || !mtp_h_feed_backend || mtp_h_feed_backend != mtp_chain_backend ||
            !mtp_chain_hist_buf ||
            seq_id < 0 || seq_id >= mtp_carry_buf->ne[1]) {
        return false;
    }
    const int64_t n_embd_out = mtp_carry_buf->ne[0];
    if (mtp_chain_h->ne[0] != n_embd_out) {
        return false;
    }
    // Async 4-byte token upload from pinned ring slot + GPU D2D carry copy on the same stream.
    auto * base = (uint8_t *) ggml_backend_buffer_get_base(mtp_chain_hist_buf.get());
    auto * tok_ring = (llama_token *) (base + mtp_chain_hist_max * (sizeof(llama_token) + sizeof(float)));
    auto * tok_slot = tok_ring + (mtp_chain_seed_slot++ % mtp_chain_seed_ring);
    *tok_slot = token;
    ggml_backend_tensor_set_async(mtp_chain_backend, mtp_chain_tok, tok_slot, 0, sizeof(llama_token));

    const size_t row_bytes = (size_t) n_embd_out * sizeof(float);
    ggml_tensor src_view = *mtp_carry_buf;
    src_view.ne[0] = n_embd_out;
    src_view.ne[1] = 1;
    src_view.ne[2] = 1;
    src_view.ne[3] = 1;
    src_view.nb[0] = sizeof(float);
    src_view.nb[1] = row_bytes;
    src_view.nb[2] = row_bytes;
    src_view.nb[3] = row_bytes;
    src_view.data  = (char *) mtp_carry_buf->data + (size_t) seq_id * row_bytes;

    ggml_backend_tensor_copy_async(mtp_h_feed_backend, mtp_chain_backend, &src_view, mtp_chain_h);
    is_synchronized = false;
    return true;
}

void llama_context::mtp_draft_chain_record(int32_t i) {
    GGML_ASSERT(cparams.mtp_chain_tok && i >= 0 && i < mtp_chain_hist_max);
    auto * toks  = (llama_token *) ggml_backend_buffer_get_base(mtp_chain_hist_buf.get());
    auto * probs = (float *) (toks + mtp_chain_hist_max);
    ggml_backend_tensor_get_async(mtp_chain_backend, mtp_chain_tok, toks  + i, 0, sizeof(llama_token));
    if (cparams.mtp_chain_p) {
        ggml_backend_tensor_get_async(mtp_chain_backend, mtp_chain_p, probs + i, 0, sizeof(float));
    } else {
        probs[i] = 1.0f;
    }
    is_synchronized = false;
}

const llama_token * llama_context::mtp_draft_chain_tokens(const float ** probs) {
    synchronize();
    auto * toks = (const llama_token *) ggml_backend_buffer_get_base(mtp_chain_hist_buf.get());
    *probs = (const float *) (toks + mtp_chain_hist_max);
    return toks;
}

void llama_context::set_causal_attn(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    if (cparams.causal_attn == value) {
        return;
    }

    cparams.causal_attn = value;

    // QSA masks now have a causal-independent shape. DeepSeek's sparse-attention
    // bound still changes the backend workspace, so retain its reserve on a flip.
    if (model.arch == LLM_ARCH_DEEPSEEK4) {
        sched_need_reserve = true;
    }
}

bool llama_context::get_causal_attn() const {
    return cparams.causal_attn;
}

void llama_context::set_warmup(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    if (cparams.warmup == value) {
        return;
    }

    cparams.warmup = value;
    if (sched) {
        ggml_backend_sched_set_moe_cache_warmup(sched.get(), value);
    }

    // warmups are usually with small batches, so no need to reserve
    //sched_need_reserve = true;
}

bool llama_context::set_sampler(llama_seq_id seq_id, llama_sampler * sampler) {
    if (!sampler && sampling.samplers.count(seq_id) == 0) {
        return true;
    }

    LLAMA_LOG_DEBUG("%s: seq_id = %d, sampler = %p\n", __func__, (int) seq_id, (void *) sampler);

    if (sampler && model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        static bool warned = false;
        if (!warned) {
            LLAMA_LOG_WARN("%s: backend sampling not supported with SPLIT_MODE_TENSOR; using CPU\n", __func__);
            warned = true;
        }
        if (sampling.samplers.count(seq_id) > 0) {
            sched_need_sampler_reserve = true;
        }
        sampling.samplers.erase(seq_id);
        return false;
    }

    const bool can_offload =
        sampler &&
        sampler->iface->backend_init &&
        sampler->iface->backend_apply &&
        llama_sampler_chain_n(sampler) > 0;

    if (sampler && can_offload) {
        auto * buft = ggml_backend_dev_buffer_type(model.dev_output());

        sampler->iface->backend_init(sampler, buft, cparams.n_outputs_max_per_seq);

        // A partially supported chain is useful when it has a backend prefix
        // (for example GPU top-k followed by CPU sampling). If its first stage
        // is unsupported, however, backend_apply() emits nothing; registering
        // it would also incorrectly suppress the raw-logits fallback.
        if (!llama_sampler_chain_has_backend_prefix(sampler)) {
            LLAMA_LOG_WARN("%s: sampler '%s' for seq_id = %d has no supported backend prefix\n",
                    __func__, llama_sampler_name(sampler), seq_id);
            if (sampling.samplers.count(seq_id) > 0) {
                sched_need_sampler_reserve = true;
            }
            sampling.samplers.erase(seq_id);
            return false;
        }

        sampling.samplers[seq_id] = sampler;

        sched_need_sampler_reserve = true;

        return true;
    }

    if (sampler && !can_offload) {
        LLAMA_LOG_WARN("%s: sampler '%s' for seq_id = %d, cannot be offloaded to the backend\n", __func__, llama_sampler_name(sampler), seq_id);

        if (sampling.samplers.count(seq_id) > 0) {
            sched_need_sampler_reserve = true;
        }

        sampling.samplers.erase(seq_id);

        return false;
    }

    sampling.samplers.erase(seq_id);

    sched_need_sampler_reserve = true;

    return true;
}

bool llama_context::set_adapters_lora(llama_adapter_lora ** adapters, size_t n_adapters, float * scales) {
    LLAMA_LOG_DEBUG("%s: adapters = %p\n", __func__, (void *) adapters);

    for (size_t i = 0; i < n_adapters; ++i) {
        if (!std::isfinite(scales[i])) {
            LLAMA_LOG_ERROR("%s: adapter scale at index %zu must be finite\n", __func__, i);
            return false;
        }
    }

    if (adapters_lora_are_same(adapters, n_adapters, scales)) {
        return true;
    }

    auto new_loras = std::make_unique<llama_adapter_loras>();

    for (size_t i = 0; i < n_adapters; i ++) {
        if (scales[i] != 0.0f) {
            new_loras->insert({adapters[i], scales[i]});
        }
    }

    auto new_loras_ordered = std::make_unique<llama_adapter_loras_ordered>(
            new_loras->begin(), new_loras->end());

    auto scale_bits = [](float scale) {
        // The sort key is the raw request-level scale, not the rank/alpha-adjusted graph scale.
        // Both zero signs are inactive above; normalize defensively before serializing the bits.
        static_assert(sizeof(float) == sizeof(uint32_t) && std::numeric_limits<float>::is_iec559,
                "LoRA scale ordering requires IEEE-754 binary32");
        if (scale == 0.0f) {
            scale = 0.0f;
        }
        uint32_t bits;
        memcpy(&bits, &scale, sizeof(bits));
        return bits;
    };
    std::sort(new_loras_ordered->begin(), new_loras_ordered->end(),
            [&](const auto & lhs, const auto & rhs) {
        if (lhs.first->digest != rhs.first->digest) {
            return lhs.first->digest < rhs.first->digest;
        }
        return scale_bits(lhs.second) < scale_bits(rhs.second);
    });

    // Keep the pointer map for active-set equality checks. The graph consumes only this sorted
    // vector; equal digest/scale entries are deliberately retained as separate FP additions.
    loras = std::move(new_loras);
    loras_ordered = std::move(new_loras_ordered);
    sched_need_reserve = true;
    return true;
}

bool llama_context::adapters_lora_are_same(llama_adapter_lora ** adapters, size_t n_adapters, float * scales) {
    LLAMA_LOG_DEBUG("%s: adapters = %p\n", __func__, (void *) adapters);

    // Adapters with a zero scale are never added to `loras`, so also ignore them for the comparison.
    size_t n_non_zero = 0;

    for (size_t i = 0; i < n_adapters; i ++) {
        if (scales[i] == 0.0f) {
            continue;
        }
        n_non_zero++;

        auto it = loras->find(adapters[i]);

        if (it == loras->end() || it->second != scales[i]) {
            return false;
        }
    }

    if (n_non_zero != loras->size()) {
        return false;
    }

    return true;
}

bool llama_context::set_adapter_cvec(
            const float * data,
                 size_t   len,
                int32_t   n_embd,
                int32_t   il_start,
                int32_t   il_end) {
    return set_adapter_cvec_ex(data, len, n_embd, 1, il_start, il_end, LLAMA_CVEC_MODE_ADD, 1.0f);
}

bool llama_context::set_adapter_cvec_ex(
        const float * data,
        size_t len,
        int32_t n_embd,
        int32_t n_dir,
        int32_t il_start,
        int32_t il_end,
        enum llama_cvec_mode mode,
        float scale) {
    LLAMA_LOG_DEBUG("%s: il_start = %d, il_end = %d, n_dir = %d, mode = %d, scale = %.3f\n",
            __func__, il_start, il_end, n_dir, (int) mode, scale);

    bool res = cvec->apply_ex(model, data, len, n_embd, n_dir, il_start, il_end, mode, scale);

    sched_need_reserve = true;

    return res;
}

void llama_context::set_eval_callback(ggml_backend_sched_eval_callback cb_eval, void * user_data) {
    synchronize();
    cparams.cb_eval           = cb_eval;
    cparams.cb_eval_user_data = user_data;
    if (sched) {
        ggml_backend_sched_set_eval_callback(sched.get(), cb_eval, user_data);
    }
    sched_need_reserve        = true;
}

llm_graph_result * llama_context::process_ubatch(const llama_ubatch & ubatch, llm_graph_type gtype, llama_memory_context_i * mctx, ggml_status & ret) {
    if (mctx && !mctx->apply()) {
        LLAMA_LOG_ERROR("%s: failed to apply memory context\n", __func__);
        ret = GGML_STATUS_FAILED;
        return nullptr;
    }
    dtr_mark(DTR_APPLY);

    const int slot = graph_slot(ubatch);
    auto * res = get_gf_res_prev(slot);
    auto * gf  = res->get_gf();
    // the sched also checks the slot still holds this graph: other graphs (e.g. KV shifts) may have used it
    const bool slot_alloc = ggml_backend_sched_set_graph_slot(sched.get(), slot, gf) && gf_res_prev_alloc[slot];

    // the new graph parameters
    // in order to correctly reuse a graph, it's full topology has to be uniquely determined by these parameters
    const auto gparams = graph_params(res, ubatch, mctx, gtype);

    // EXP: LLAMA_REUSE_TRACE=1 logs graph slots lost to other graphs
    static const bool reuse_trace = getenv("LLAMA_REUSE_TRACE") && atoi(getenv("LLAMA_REUSE_TRACE")) > 0;
    if (reuse_trace && !slot_alloc) {
        LLAMA_LOG_WARN("reuse-trace slot %d not allocated n_tokens=%u n_outputs=%d\n", slot, ubatch.n_tokens, (int) n_outputs);
    }

    // Any graph reuse, reset, or compute can overwrite or invalidate the prior
    // ubatch's device logits tensor; never keep a stale device borrow across ubatches.
    raw_logits_tensor    = nullptr;
    raw_logits_backend   = nullptr;
    raw_logits_row_base  = 0;
    raw_logits_n_outputs = 0;

    if (!graph_reuse_disable && slot_alloc && res->can_reuse(gparams)) {
        //LLAMA_LOG_DEBUG("%s: reusing previous graph\n", __func__);

        // no sync needed with pipeline parallelism: the scheduler copies user inputs synchronously
        // when it queues each split, so a still-running previous graph no longer reads them
        n_reused++;
        dtr_mark(DTR_REUSE);
    } else {
        dtr_mark(DTR_REUSE);
        dtr_builds++;
        n_graph_builds++;
        gf_res_prev_alloc[slot] = false;
        res->reset();

        ggml_backend_sched_reset(sched.get());
        ggml_backend_sched_set_eval_callback(sched.get(), cparams.cb_eval, cparams.cb_eval_user_data);

        gf = model.build_graph(gparams);

        if (!gf) {
            LLAMA_LOG_ERROR("%s: failed to initialize graph\n", __func__);
            ret = GGML_STATUS_FAILED;
            return nullptr;
        }

        if (!ggml_backend_sched_alloc_graph(sched.get(), gf)) {
            LLAMA_LOG_ERROR("%s: failed to allocate graph\n", __func__);
            ret = GGML_STATUS_ALLOC_FAILED;
            return nullptr;
        }

        gf_res_prev_alloc[slot] = true;
        dtr_mark(DTR_BUILD);
    }

    // Staged DFlash decodes answer every eval-callback ask with "no" (hiddens are
    // graph-staged, GPU tape k/v/g/b are graph-copied, qkv is graph-staged). A set
    // sched callback still forces chunked execution with a full backend synchronize
    // per chunk (ggml-backend.cpp compute_splits), so install a null callback for
    // fully-covered decodes and restore it otherwise. Set on both reuse and rebuild
    // paths — the sched retains the previous value across calls.
    if (cparams.cb_eval == dflash_eval_callback && dflash_capture) {
        const bool cb_dormant = dflash_capture->eval_callback_dormant();
        ggml_backend_sched_set_eval_callback(sched.get(),
                cb_dormant ? nullptr : cparams.cb_eval,
                cb_dormant ? nullptr : cparams.cb_eval_user_data);
    }

    // set the input data for the input tensors
    if (dtr_every > 0) {
        dtr_mark(DTR_INPUT);
        for (auto & input : res->inputs) {
            const int64_t t = ggml_time_us();
            input->set_input(&ubatch);
            dtr_inputs_cur.emplace_back(typeid(*input).name(), ggml_time_us() - t);
        }
        dtr_mark(DTR_INPUT);
    } else {
        // FIXME this call causes a crash if any model inputs were not used in the graph and were therefore not allocated
        res->set_inputs(&ubatch);
    }

    // MTP device-staged hidden feed: populate the draft graph's device-resident
    // mtp_h_feed_buf directly via GPU D2D from the target context's mtp_h_stage
    // (shifted right by 1), then overwrite only the sequence-start rows with
    // pending_h (32 KiB per seq).
    if (mtp_h_feed.src_ctx != nullptr && ubatch.embd == nullptr) {
        llama_context * src_ctx = mtp_h_feed.src_ctx;
        const int64_t n_embd_out = (int64_t) model.hparams.n_embd_out();
        const int64_t u_len      = (int64_t) ubatch.n_tokens;
        ggml_tensor * dst_h      = cparams.mtp_h_dev_input;
        ggml_backend_t backend_src = src_ctx->mtp_h_stage_backend;
        ggml_backend_t backend_dst = mtp_h_feed_backend;
        if (src_ctx->mtp_h_stage == nullptr || backend_src == nullptr ||
                dst_h == nullptr || dst_h != mtp_h_feed_buf || backend_dst == nullptr ||
                !is_cuda_backend_dev(ggml_backend_get_device(backend_src)) ||
                !is_cuda_backend_dev(ggml_backend_get_device(backend_dst)) ||
                src_ctx->model.hparams.n_embd_out() != (uint32_t) n_embd_out ||
                src_ctx->mtp_h_stage->type != GGML_TYPE_F32 || !ggml_is_contiguous(src_ctx->mtp_h_stage) ||
                src_ctx->mtp_h_stage->ne[0] != n_embd_out ||
                dst_h->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst_h) ||
                dst_h->ne[0] != n_embd_out || u_len > (int64_t) cparams.n_ubatch || u_len > dst_h->ne[1] ||
                ubatch.data == nullptr || ubatch.data->batch_idxs.size() != (size_t) u_len) {
            LLAMA_LOG_ERROR("%s: invalid MTP device-staged hidden feed state\n", __func__);
            ret = GGML_STATUS_FAILED;
            return nullptr;
        }

        const size_t row_bytes = (size_t) n_embd_out * sizeof(float);
        const bool copy_on_dst = (backend_src != backend_dst) &&
                (src_ctx->mtp_h_stage_ready_event != nullptr) &&
                (src_ctx->mtp_h_stage_read_done_event != nullptr) &&
                (ggml_backend_get_device(backend_src) == ggml_backend_get_device(backend_dst));
        bool waited_stage_ready = false;
        bool synced_dst_to_src  = false;
        struct read_done_guard_t {
            llama_context * src;
            ggml_backend_t  dst_be;
            bool          * waited;
            ~read_done_guard_t() {
                if (*waited && src->mtp_h_stage_read_done_event != nullptr) {
                    ggml_backend_event_record(src->mtp_h_stage_read_done_event, dst_be);
                    src->mtp_h_stage_read_done_armed = true;
                    *waited = false;
                }
            }
        } read_done_guard { src_ctx, backend_dst, &waited_stage_ready };
        auto copy_d2d_run = [&](int64_t src_r0, int64_t dst_r0, int64_t n_run) -> bool {
            if (n_run <= 0) {
                return true;
            }
            if (src_r0 < 0 || src_r0 + n_run > src_ctx->mtp_h_stage_valid_rows ||
                    src_r0 + n_run > src_ctx->mtp_h_stage->ne[1] ||
                    dst_r0 < 0 || dst_r0 + n_run > dst_h->ne[1]) {
                return false;
            }
            ggml_tensor src_view = *src_ctx->mtp_h_stage;
            src_view.ne[0] = n_embd_out;
            src_view.ne[1] = n_run;
            src_view.ne[2] = 1;
            src_view.ne[3] = 1;
            src_view.nb[0] = sizeof(float);
            src_view.nb[1] = row_bytes;
            src_view.nb[2] = row_bytes * (size_t) n_run;
            src_view.nb[3] = src_view.nb[2];
            src_view.data  = (char *) src_ctx->mtp_h_stage->data + (size_t) src_r0 * row_bytes;

            ggml_tensor dst_view = *dst_h;
            dst_view.ne[0] = n_embd_out;
            dst_view.ne[1] = n_run;
            dst_view.ne[2] = 1;
            dst_view.ne[3] = 1;
            dst_view.nb[0] = sizeof(float);
            dst_view.nb[1] = row_bytes;
            dst_view.nb[2] = row_bytes * (size_t) n_run;
            dst_view.nb[3] = dst_view.nb[2];
            dst_view.data  = (char *) dst_h->data + (size_t) dst_r0 * row_bytes;

            if (copy_on_dst) {
                if (!waited_stage_ready) {
                    ggml_backend_event_wait(backend_dst, src_ctx->mtp_h_stage_ready_event);
                    waited_stage_ready = true;
                }
                ggml_backend_tensor_copy_async(backend_dst, backend_dst, &src_view, &dst_view);
            } else {
                // Order backend_src's D2D write into mtp_h_feed_buf strictly after any
                // previous ubatch compute on backend_dst finished reading mtp_h_feed_buf.
                if (!synced_dst_to_src && backend_src != backend_dst) {
                    if (mtp_h_feed_done_event != nullptr) {
                        ggml_backend_event_record(mtp_h_feed_done_event, backend_dst);
                        ggml_backend_event_wait(backend_src, mtp_h_feed_done_event);
                    } else {
                        ggml_backend_synchronize(backend_dst);
                    }
                    synced_dst_to_src = true;
                }
                ggml_backend_tensor_copy_async(backend_src, backend_dst, &src_view, &dst_view);
            }
            return true;
        };

        auto find_override = [&](int32_t bidx) -> const llama_mtp_h_override * {
            for (const auto & ov : mtp_h_feed.overrides) {
                if (ov.row_idx == bidx && (ov.data != nullptr || ov.carry_seq_id >= 0)) {
                    return &ov;
                }
            }
            return nullptr;
        };

        const auto & bidxs = ubatch.data->batch_idxs;
        int64_t run_dst0 = -1;
        int64_t run_src0 = -1;
        int64_t run_len  = 0;
        for (int64_t k = 0; k < u_len; ++k) {
            const int32_t bidx = bidxs[k];
            if (find_override(bidx) != nullptr) {
                if (run_len > 0) {
                    if (!copy_d2d_run(run_src0, run_dst0, run_len)) {
                        ret = GGML_STATUS_FAILED;
                        return nullptr;
                    }
                    run_len = 0;
                }
                continue;
            }
            if (bidx <= 0) {
                ret = GGML_STATUS_FAILED;
                return nullptr;
            }
            const int64_t sidx = (int64_t) bidx - 1;
            if (run_len == 0) {
                run_dst0 = k;
                run_src0 = sidx;
                run_len  = 1;
            } else if (sidx == run_src0 + run_len && k == run_dst0 + run_len) {
                ++run_len;
            } else {
                if (!copy_d2d_run(run_src0, run_dst0, run_len)) {
                    ret = GGML_STATUS_FAILED;
                    return nullptr;
                }
                run_dst0 = k;
                run_src0 = sidx;
                run_len  = 1;
            }
        }
        if (run_len > 0 && !copy_d2d_run(run_src0, run_dst0, run_len)) {
            ret = GGML_STATUS_FAILED;
            return nullptr;
        }
        if (waited_stage_ready && src_ctx->mtp_h_stage_read_done_event != nullptr) {
            ggml_backend_event_record(src_ctx->mtp_h_stage_read_done_event, backend_dst);
            src_ctx->mtp_h_stage_read_done_armed = true;
            waited_stage_ready = false;
        }
        // Enqueue tiny sequence-start overrides after D2D so dst_stream waits on copy_event first.
        for (int64_t k = 0; k < u_len; ++k) {
            if (const llama_mtp_h_override * ov = find_override(bidxs[k])) {
                if (ov->data != nullptr) {
                    ggml_backend_tensor_set_async(backend_dst, dst_h, ov->data, (size_t) k * row_bytes, row_bytes);
                } else if (mtp_carry_buf != nullptr && ov->carry_seq_id >= 0 && ov->carry_seq_id < mtp_carry_buf->ne[1]) {
                    ggml_tensor src_view = *mtp_carry_buf;
                    src_view.ne[0] = n_embd_out;
                    src_view.ne[1] = 1;
                    src_view.ne[2] = 1;
                    src_view.ne[3] = 1;
                    src_view.nb[0] = sizeof(float);
                    src_view.nb[1] = row_bytes;
                    src_view.nb[2] = row_bytes;
                    src_view.nb[3] = row_bytes;
                    src_view.data  = (char *) mtp_carry_buf->data + (size_t) ov->carry_seq_id * row_bytes;

                    ggml_tensor dst_view = *dst_h;
                    dst_view.ne[0] = n_embd_out;
                    dst_view.ne[1] = 1;
                    dst_view.ne[2] = 1;
                    dst_view.ne[3] = 1;
                    dst_view.nb[0] = sizeof(float);
                    dst_view.nb[1] = row_bytes;
                    dst_view.nb[2] = row_bytes;
                    dst_view.nb[3] = row_bytes;
                    dst_view.data  = (char *) dst_h->data + (size_t) k * row_bytes;

                    ggml_backend_tensor_copy_async(backend_dst, backend_dst, &src_view, &dst_view);
                } else {
                    ret = GGML_STATUS_FAILED;
                    return nullptr;
                }
            }
        }
    }

    const auto status = graph_compute(res->get_gf(), ubatch.n_tokens > 1);
    dtr_mark(DTR_COMPUTE);
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: failed to compute graph, compute status: %d\n", __func__, status);
        ret = status;
        return nullptr;
    }

    ret = GGML_STATUS_SUCCESS;

    return res;
}

int llama_context::encode(const llama_batch & batch_inp, const llama_batch_ext * extended) {
    // MTP hook batches carry both token (next-token id) and embd (h_nextn row),
    // so accept either present rather than requiring exactly one.
    GGML_ASSERT(batch_inp.token || batch_inp.embd);

    logits_argmax_buf.clear();
    logits_argmax_prob_buf.clear();
    logits_argmax_pinned_pending = false;
    logits_argmax_pinned_count   = 0;
    logits_argmax_count = 0;
    logits_argmax_k = 1;
    raw_logits_host_row_valid.clear();
    raw_logits_tensor     = nullptr;
    raw_logits_backend    = nullptr;
    raw_logits_row_base   = 0;
    raw_logits_n_outputs  = 0;
    mtp_h_stage_valid_rows  = 0;
    mtp_h_stage_host_synced = true;
    raw_logits_dev_row.clear();
    clear_dflash_proposal();

    if (batch_inp.n_tokens == 0) {
        LLAMA_LOG_ERROR("%s: n_tokens == 0\n", __func__);
        return -1;
    }

    const auto & hparams = model.hparams;

    // eagle3/DFlash: features as encoder input, and non-draft paths fall back to model's input dim
    const int64_t n_embd = hparams.n_embd_inp_enc();
    const int64_t n_vocab = model.vocab.n_tokens();

    // note: during encode, we always pass the full sequence starting from pos = 0
    if (!balloc->init(batch_inp, model.vocab, nullptr, n_embd,
            cparams.kv_unified ? LLAMA_MAX_SEQ : cparams.n_seq_max, true, extended != nullptr, extended)) {
        LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
        return -1;
    }

    const uint32_t n_tokens = balloc->get_n_tokens();

    // [TAG_NO_CACHE_PAD]
    // TODO: add new split mode where we pad the input sequences so that ubatch.equal_seqs == true
    const llama_ubatch ubatch = balloc->split_simple(n_tokens);

    // micro-batching is not possible for non-causal encoding, so we process the batch in a single shot
    GGML_ASSERT(cparams.n_ubatch >= n_tokens && "encoder requires n_ubatch >= n_tokens");

    // TODO: this clear of the buffer can easily be forgotten - need something better
    // sync first so any in-flight async copies into embd_seq complete before it is freed
    if (!embd_seq.empty()) {
        synchronize();
    }
    embd_seq.clear();

    if (t_compute_start_us == 0) {
        t_compute_start_us = ggml_time_us();
    }

    sched_reserve();

    n_queued_tokens += n_tokens;

    // reserve output buffer
    if (output_reserve(n_tokens) < n_tokens) {
        LLAMA_LOG_ERROR("%s: could not reserve space for batch with %u outputs\n", __func__, n_tokens);
        return -2;
    };

    for (uint32_t i = 0; i < n_tokens; ++i) {
        output_ids[i] = i;
    }

    n_outputs = n_tokens;

    const auto causal_attn_org = cparams.causal_attn;

    // always use non-causal attention for encoder graphs
    // TODO: this is a tmp solution until we have a proper way to support enc-dec models
    //       ref: https://github.com/ggml-org/llama.cpp/pull/12181#issuecomment-2730451223
    cparams.causal_attn = false;

    ggml_status status;
    const auto * res = process_ubatch(ubatch, LLM_GRAPH_TYPE_ENCODER, nullptr, status);

    cparams.causal_attn = causal_attn_org;

    if (!res) {
        switch (status) {
            case GGML_STATUS_ABORTED:      return  2;
            case GGML_STATUS_ALLOC_FAILED: return -2;
            case GGML_STATUS_FAILED:       return -3;
            case GGML_STATUS_SUCCESS:      GGML_ABORT("should not happen");
        }
    }

    auto * t_logits  = res->get_logits();
    auto * t_embd    = res->get_embd_pooled() ? res->get_embd_pooled() : res->get_embd();
    auto * t_h_nextn = cparams.embeddings_nextn ? res->get_h_nextn() : nullptr;

    // extract logits argmax/topk (GPU-side, tiny transfer)
    auto * t_argmax_enc = res->t_logits_argmax;
    if (t_argmax_enc && n_tokens > 0) {
        ggml_backend_t backend_argmax = ggml_backend_sched_get_tensor_backend(sched.get(), t_argmax_enc);
        GGML_ASSERT(backend_argmax != nullptr);
        {
            auto * dev = ggml_backend_get_device(backend_argmax);
            logits_argmax_gpu = dev && (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_IGPU);
        }
        const int64_t total_elems = ggml_nelements(t_argmax_enc);
        const bool ids_only = total_elems == n_tokens;
        const int K = ids_only ? 1 : (int)(total_elems / (2 * n_tokens));
        const int n_ids = K * n_tokens;
        GGML_ASSERT(K > 0);
        logits_argmax_buf.resize(n_ids);
        ggml_backend_tensor_get_async(backend_argmax, t_argmax_enc, logits_argmax_buf.data(), 0, n_ids * sizeof(int32_t));
        logits_argmax_prob_buf.clear();
        if (!ids_only) {
            logits_argmax_prob_buf.resize(n_ids);
            ggml_backend_tensor_get_async(backend_argmax, t_argmax_enc, logits_argmax_prob_buf.data(), n_ids * sizeof(int32_t), n_ids * sizeof(float));
        }
        logits_argmax_count = n_tokens;
        logits_argmax_k = K;
    }
    extract_dflash_proposal(res);

    // extract logits (skip if GPU argmax available)
    if (logits.data && t_logits && !t_argmax_enc) {
        ggml_backend_t backend_res = ggml_backend_sched_get_tensor_backend(sched.get(), t_logits);
        GGML_ASSERT(backend_res != nullptr);
        GGML_ASSERT(logits.data != nullptr);

        ggml_backend_tensor_get_async(backend_res, t_logits, logits.data, 0, n_tokens*n_vocab*sizeof(float));
        raw_logits_host_row_valid.assign(n_tokens, 1);
    } else if (t_logits && n_tokens > 0) {
        raw_logits_host_row_valid.assign(n_tokens, 0);
        raw_logits_tensor    = t_logits;
        raw_logits_backend   = ggml_backend_sched_get_tensor_backend(sched.get(), t_logits);
        raw_logits_row_base  = 0;
        raw_logits_n_outputs = n_tokens;
    }

    // extract embeddings
    if (embd.data && t_embd) {
        ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(sched.get(), t_embd);
        GGML_ASSERT(backend_embd != nullptr);

        switch (cparams.pooling_type) {
            case LLAMA_POOLING_TYPE_NONE:
                {
                    // extract token embeddings
                    GGML_ASSERT(embd.data != nullptr);
                    const uint32_t n_embd_out = hparams.n_embd_out();

                    GGML_ASSERT(n_tokens*n_embd_out <= (int64_t) embd.size);
                    ggml_backend_tensor_get_async(backend_embd, t_embd, embd.data, 0, n_tokens*n_embd_out*sizeof(float));
                } break;
            case LLAMA_POOLING_TYPE_MEAN:
            case LLAMA_POOLING_TYPE_CLS:
            case LLAMA_POOLING_TYPE_LAST:
                {
                    // extract sequence embeddings
                    auto & embd_seq_out = embd_seq;

                    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                        const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                        const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                        // use n_embd_out (not n_embd_inp) - the pooled embedding has the model's
                        // output dimension, which differs from input dimension for deepstack models (e.g. qwen3vl)
                        const uint32_t n_embd_out = hparams.n_embd_out();
                        embd_seq_out[seq_id].resize(n_embd_out);
                        ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_embd_out*seq_idx)*sizeof(float), n_embd_out*sizeof(float));
                    }
                } break;
            case LLAMA_POOLING_TYPE_RANK:
                {
                    // extract the rerank score - n_cls_out floats per sequence
                    auto & embd_seq_out = embd_seq;

                    const uint32_t n_cls_out = hparams.n_cls_out;

                    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                        const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                        const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                        embd_seq_out[seq_id].resize(n_cls_out);
                        ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_cls_out*seq_idx)*sizeof(float), n_cls_out*sizeof(float));
                    }
                } break;
            case LLAMA_POOLING_TYPE_UNSPECIFIED:
                {
                    GGML_ABORT("unknown pooling type");
                }
        }
    }

    // extract nextn embeddings (hidden state before the final output norm)
    if (embd_nextn.data && t_h_nextn && cparams.pooling_type == LLAMA_POOLING_TYPE_NONE) {
        ggml_backend_t backend_h = ggml_backend_sched_get_tensor_backend(sched.get(), t_h_nextn);
        GGML_ASSERT(backend_h != nullptr);

        const uint32_t n_embd = hparams.n_embd_out();
        GGML_ASSERT(n_tokens*n_embd <= (int64_t) embd_nextn.size);
        ggml_backend_tensor_get_async(backend_h, t_h_nextn, embd_nextn.data, 0, n_tokens*n_embd*sizeof(float));
    }

    // TODO: hacky solution
    if (model.arch == LLM_ARCH_T5 && t_embd) {
        //cross.t_embd = t_embd;

        synchronize();

        cross.n_embd = t_embd->ne[0];
        cross.n_enc  = t_embd->ne[1];
        cross.v_embd.resize(cross.n_embd*cross.n_enc);
        memcpy(cross.v_embd.data(), embd.data, ggml_nbytes(t_embd));

        const auto & batch = balloc->get_batch();

        // remember the sequence ids used during the encoding - needed for cross attention later
        cross.seq_ids_enc.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; i++) {
            cross.seq_ids_enc[i].clear();

            for (int s = 0; s < batch.n_seq_id[i]; s++) {
                const llama_seq_id seq_id = batch.seq_id[i][s];

                cross.seq_ids_enc[i].insert(seq_id);
            }
        }
    }

    return 0;
}

template<typename T>
static void copy_tensor_async_rows(
    const std::vector<ggml_tensor *> & tensors,
    const buffer_view<T> & dst,
    size_t stride,
    uint32_t row_offset,
    ggml_backend_sched_t sched,
    std::vector<uint32_t> * counts = nullptr) {
    if (!dst.has_data()) {
        return;
    }

    for (size_t i = 0; i < tensors.size(); ++i) {
        auto * tensor = tensors[i];
        if (tensor == nullptr) {
            continue;
        }

        const uint32_t row = row_offset + i;
        const size_t n_elements = ggml_nelements(tensor);
        GGML_ASSERT(ggml_is_contiguous(tensor) && "sampling tensor must be contiguous for async copy");
        GGML_ASSERT(n_elements <= stride);
        GGML_ASSERT((size_t) row * stride + n_elements <= dst.size);

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched, tensor);
        T * row_ptr = dst.data + (size_t) row * stride;
        ggml_backend_tensor_get_async(backend, tensor, row_ptr, 0, ggml_nbytes(tensor));

        if (counts) {
            GGML_ASSERT(row < counts->size());
            (*counts)[row] = n_elements;
        }
    }
}

static bool needs_raw_logits(const llama_ubatch & ubatch, const std::map<llama_seq_id, llama_sampler *> & samplers) {
    return !llm_graph_all_outputs_have_samplers(ubatch, samplers);
}

namespace {
// C1 (v3 design, Sol CONCUR): decode-scope outcome owner. Constructed before any memory
// apply; every early return/exception finishes THIS decode's pending operations FAILED by
// construction. succeed() is called exactly once, at the successful tail. Awaiting-commit
// records from prior submitted decodes are untouched — their terminal result belongs to the
// scheduler fence alone.
struct vbr_decode_txn {
    llama_memory_i * mem = nullptr;
    bool             ok  = false;

    explicit vbr_decode_txn(llama_memory_i * memory) : mem(memory) {
        // No promotion here: submitted evidence commits only at the real
        // scheduler fence (synchronize). Awaiting records simply keep waiting.
    }
    void succeed() { ok = true; }
    ~vbr_decode_txn() {
        if (mem != nullptr) {
            mem->vbr_decode_ops_finish(ok);
        }
    }
};
}  // namespace

int llama_context::decode(const llama_batch & batch_inp, const llama_batch_ext * extended) {
    // MTP hook batches carry both token (next-token id) and embd (h_nextn row),
    // so accept either present rather than requiring exactly one.
    GGML_ASSERT(batch_inp.token || batch_inp.embd);

    dtr_begin();

    // Flush any deferred DFlash zero-copy carry before this decode overwrites dflash_stage_dft.
    if (dflash_deferred_carry.armed) {
        const bool    has_dft  = dflash_deferred_carry.has_dft;
        auto          dft_life = dflash_deferred_carry.dft_life.lock();
        const int32_t src_row0 = dflash_deferred_carry.src_row0;
        const int32_t n_rows   = dflash_deferred_carry.n_rows;
        const int32_t dst_row0 = dflash_deferred_carry.dst_row0;
        dflash_deferred_carry.armed = false;
        if (!has_dft) {
            (void) dflash_draft_stage_carry(src_row0, n_rows, dst_row0, nullptr);
        } else if (dft_life) {
            llama_context * dft_ptr = nullptr;
            {
                std::lock_guard<std::mutex> lock(dft_life->mtx);
                if (dft_life->ctx != nullptr) {
                    dft_life->active_users++;
                    dft_ptr = dft_life->ctx;
                }
            }
            if (dft_ptr != nullptr) {
                struct dflash_borrow_pin_guard {
                    std::shared_ptr<dflash_lifetime_state> life;
                    ~dflash_borrow_pin_guard() {
                        std::lock_guard<std::mutex> lock(life->mtx);
                        if (--life->active_users == 0) {
                            life->cv.notify_all();
                        }
                    }
                } pin_guard { dft_life };
                (void) dflash_draft_stage_carry(src_row0, n_rows, dst_row0, dft_ptr);
            }
        }
    }

    // Results belong to exactly one decode. Retain vector capacity, but never
    // let a graph without an argmax tail expose ids from the previous batch.
    logits_argmax_buf.clear();
    logits_argmax_prob_buf.clear();
    logits_argmax_pinned_pending = false;
    logits_argmax_pinned_count   = 0;
    logits_argmax_count = 0;
    logits_argmax_k = 1;
    raw_logits_host_row_valid.clear();
    raw_logits_tensor     = nullptr;
    raw_logits_backend    = nullptr;
    raw_logits_row_base   = 0;
    raw_logits_n_outputs  = 0;
    mtp_h_stage_valid_rows  = 0;
    mtp_h_stage_host_synced = true;
    raw_logits_dev_row.clear();
    clear_dflash_proposal();

     if (!memory) {
        LLAMA_LOG_DEBUG("%s: cannot decode batches with this context (calling encode() instead)\n", __func__);
        return encode(batch_inp, extended);
    }

    if (batch_inp.n_tokens == 0) {
        LLAMA_LOG_ERROR("%s: n_tokens == 0\n", __func__);
        return -1;
    }

    const auto & vocab   = model.vocab;
    const auto & hparams = model.hparams;

    const int64_t n_vocab = vocab.n_tokens();
    const bool    mtp_embd = cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP &&
                             (batch_inp.embd != nullptr || mtp_h_feed.src_ctx != nullptr || mtp_h_feed.preloaded);
    // DFlash fused injection: embd batches carry raw concatenated target features
    // (encoder input width); the decode graph applies fc + enc-norm itself
    const bool    dflash_fused = cparams.dflash_fused_inject && batch_inp.embd;
    const int64_t n_embd  = mtp_embd     ? hparams.n_embd_out()     :
                            dflash_fused ? hparams.n_embd_inp_enc() : hparams.n_embd_inp();

    // when computing embeddings, all tokens are output
    const bool output_all   = cparams.embeddings;
    const bool has_samplers = !sampling.samplers.empty();

    const uint32_t n_seq_max = cparams.kv_unified ? LLAMA_MAX_SEQ : cparams.n_seq_max;

    // embedding contexts output every token even when batch.logits is not set
    if (has_samplers && (output_all || batch_inp.logits)) {
        std::vector<int32_t> seq_output_count(n_seq_max, 0);

        for (int32_t i = 0; i < batch_inp.n_tokens; ++i) {
            if (!output_all && batch_inp.logits[i] == 0) {
                continue;
            }

            const int ns = batch_inp.n_seq_id ? batch_inp.n_seq_id[i] : 1;

            for (int32_t s = 0; s < ns; ++s) {
                const llama_seq_id seq_id = batch_inp.seq_id ? batch_inp.seq_id[i][s] : 0;

                if (seq_id < 0 || (uint32_t) seq_id >= n_seq_max) {
                    continue;
                }

                seq_output_count[seq_id]++;
                auto sampler = sampling.samplers.find(seq_id);
                if (sampler != sampling.samplers.end() &&
                        seq_output_count[seq_id] > (int32_t) cparams.n_outputs_max_per_seq) {
                    LLAMA_LOG_ERROR("%s: backend sampling supports at most %u outputs per sequence "
                            "(seq_id %d had %d)\n", __func__, cparams.n_outputs_max_per_seq,
                            seq_id, seq_output_count[seq_id]);
                    return -1;
                }
            }
        }
    }

    if (!balloc->init(batch_inp, vocab, memory.get(), n_embd, n_seq_max,
            output_all, extended != nullptr, extended)) {
        LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
        return -1;
    }

    // C1: decode-scope outcome owner — constructed before ANY memory apply; failure is the
    // default outcome on every early return below (v3.1 amendment 4).
    vbr_decode_txn decode_txn(memory.get());

    const uint32_t n_tokens_all  = balloc->get_n_tokens();
    const uint32_t n_outputs_all = balloc->get_n_outputs();

    if (mtp_h_feed.preloaded && n_tokens_all > cparams.n_ubatch) {
        LLAMA_LOG_ERROR("%s: preloaded MTP hidden feed batch exceeds n_ubatch (%u > %u)\n",
                __func__, n_tokens_all, cparams.n_ubatch);
        return -1;
    }

    if (output_all) {
        // require that all tokens are output
        if (n_outputs_all != n_tokens_all) {
            LLAMA_LOG_ERROR("%s: pooled embedding requires that all tokens are output (n_outputs_all = %d, n_tokens_all = %d)\n",
                    __func__, n_outputs_all, n_tokens_all);
            return -1;
        }
    }

    GGML_ASSERT(n_tokens_all <= cparams.n_batch);

    GGML_ASSERT((cparams.causal_attn || cparams.n_ubatch >= n_tokens_all) && "non-causal attention requires n_ubatch >= n_tokens");

    // TODO: this clear of the buffer can easily be forgotten - need something better
    // sync first so any in-flight async copies into embd_seq complete before it is freed
    if (!embd_seq.empty()) {
        synchronize();
    }
    embd_seq.clear();

    if (t_compute_start_us == 0) {
        t_compute_start_us = ggml_time_us();
    }
    n_queued_tokens += n_tokens_all;

    output_swaps.clear();
    embd_batch_idxs.clear();

    dtr_mark(DTR_PREP);

    sched_reserve();

    bool did_optimize = false;

    // handle any pending shifts/copies
    memory_update(false);

    dtr_mark(DTR_MEM);

    llama_memory_context_ptr mctx;

    // Host EXL3 experts reach the expert cache only in cache-sized ubatches. Below
    // this prompt length that beats copying each ubatch's selected experts to the GPU.
    // Pooled embeddings need the whole sequence in one ubatch, and recurrent rollback
    // keeps the trailing 1 + n_rs_seq tokens of a sequence together.
    const bool pooled = cparams.embeddings && cparams.pooling_type != LLAMA_POOLING_TYPE_NONE;
    const uint32_t n_ubatch = moe_cache_prompt_ubatch > cparams.n_rs_seq + 1 && cparams.causal_attn &&
            !pooled && n_tokens_all <= moe_cache_prompt_tokens
        ? std::min(cparams.n_ubatch, moe_cache_prompt_ubatch) : cparams.n_ubatch;

    while (true) {
        mctx = memory->init_batch(*balloc, n_ubatch, output_all);
        if (!mctx) {
            return -2;
        }

        switch (mctx->get_status()) {
            case LLAMA_MEMORY_STATUS_SUCCESS:
                {
                } break;
            case LLAMA_MEMORY_STATUS_NO_UPDATE:
                {
                    LLAMA_LOG_ERROR("%s: unexpected memory context status: %d\n", __func__, mctx->get_status());

                    return -2;
                }
            case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
                {
                    if (!did_optimize) {
                        did_optimize = true;

                        if (memory_update(true)) {
                            LLAMA_LOG_DEBUG("%s: retrying batch size %d after cache optimization\n", __func__, balloc->get_n_tokens());

                            continue;
                        }
                    }

                    LLAMA_LOG_WARN("%s: failed to find a memory slot for batch of size %d\n", __func__, balloc->get_n_tokens());

                    return 1;
                }
            case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
                {
                    LLAMA_LOG_ERROR("%s: compute failed while preparing batch of size %d\n", __func__, balloc->get_n_tokens());

                    return -2;
                }
        }

        break;
    }

    // reserve output buffer
    if (output_reserve(n_outputs_all) < n_outputs_all) {
        LLAMA_LOG_ERROR("%s: could not reserve space for batch with %d outputs\n", __func__, n_outputs_all);
        return -2;
    }
    raw_logits_host_row_valid.assign(n_outputs_all, 0);

    // start a new sampling transaction for this logical batch
    for (const auto & entry : sampling.samplers) {
        llama_sampler_backend_begin(entry.second);
    }

    int64_t n_outputs_prev = 0;
    int64_t n_tokens_prev  = 0;

    // device-staged draft capture is valid only when the whole batch lands in one
    // ubatch (stage rows then mirror batch rows); reset per decode
    dflash_stage_valid_n = 0;
    const bool dflash_stage_covered = cparams.dflash_draft_stage &&
            n_tokens_all <= (uint32_t) cparams.dflash_draft_stage->ne[1] &&
            n_tokens_all <= cparams.n_ubatch;

    // MTP device-resident t_h_nextn staging: keep unmasked target hidden rows on GPU
    // in mtp_h_stage so both prefill and speculative verify/decode avoid GPU->Host->GPU round-trips.
    bool mtp_h_stage_active = mtp_h_stage != nullptr &&
            mtp_h_stage_backend != nullptr &&
            cparams.embeddings_nextn && !cparams.embeddings_nextn_masked &&
            cparams.pooling_type == LLAMA_POOLING_TYPE_NONE &&
            n_tokens_all > 0 &&
            (int64_t) n_tokens_all <= mtp_h_stage->ne[1];
    int64_t mtp_h_stage_staged_rows = 0;

    // DFlash: reset hidden-state capture so this decode()'s eval callback
    // accumulates across ubatches (prefill with n_tokens > n_ubatch would
    // otherwise leave only the last ubatch's hiddens in layer_hiddens).
    dflash_reset_hidden_capture();

    dtr_mark(DTR_INIT);

    do {
        const auto & ubatch = mctx->get_ubatch();
        dtr_ubatches++;

        // Before tape invalidation or the next ubatch can reuse or reset the
        // compute graph, either enqueue a backend-ordered async D2H copy of the
        // previous ubatch's device-only raw logits (when explicitly requested)
        // or drop the borrow without transferring. Never call public
        // synchronize() here: that would finalize logical-batch eval timing and
        // token counters before the remaining ubatches run.
        if (raw_logits_tensor != nullptr && raw_logits_n_outputs > 0) {
            if (preserve_raw_logits &&
                    raw_logits_backend != nullptr &&
                    logits.data != nullptr &&
                    raw_logits_tensor->buffer != nullptr &&
                    raw_logits_tensor->type == GGML_TYPE_F32 &&
                    raw_logits_tensor->ne[0] == n_vocab &&
                    ggml_is_contiguous(raw_logits_tensor) &&
                    raw_logits_row_base >= 0 &&
                    raw_logits_row_base + raw_logits_n_outputs <= (int64_t) raw_logits_host_row_valid.size() &&
                    (raw_logits_row_base + raw_logits_n_outputs) * n_vocab <= (int64_t) logits.size) {
                ggml_backend_tensor_get_async(raw_logits_backend, raw_logits_tensor,
                        logits.data + raw_logits_row_base * n_vocab,
                        0, (size_t) raw_logits_n_outputs * (size_t) n_vocab * sizeof(float));
                for (int64_t r = 0; r < raw_logits_n_outputs; ++r) {
                    raw_logits_host_row_valid[raw_logits_row_base + r] = 1;
                }
            }
            raw_logits_tensor    = nullptr;
            raw_logits_backend   = nullptr;
            raw_logits_row_base  = 0;
            raw_logits_n_outputs = 0;
        }

        // DFlash: hand the eval callback this ubatch so it can route hidden-state
        // captures per-token (multi-seq) or whole-tensor (single-seq) to the
        // correct layer_hiddens slot. Populate per-seq tape pointers for the
        // graph builder so GPU tape copies target the correct per-slot buffers.
        if (dflash_capture) {
            dflash_capture->ubatch = &ubatch;

            // Populate per-seq tape pointers only while transient rollback
            // recording is armed. Allocated tape buffers outlive a verify cycle,
            // but their mere existence must not add copy nodes to ordinary
            // prompt or target-only decodes.
            if (dflash_capture->tape_enabled && !dflash_capture->tapes.empty()) {
                const int ns = std::min((int) ubatch.n_seqs_unq, (int) LLAMA_DFLASH_MAX_SLOTS);
                bool seqs_changed = (ns != cparams.tape_gpu_n_seqs);
                cparams.tape_gpu_n_seqs = ns;

                for (int s = 0; s < ns; ++s) {
                    const llama_seq_id seq = ubatch.seq_id_unq[s];
                    dflash_tape_gpu * tp = nullptr;
                    if (seq >= 0 && seq < (int) dflash_capture->tapes.size()) {
                        tp = dflash_capture->tapes[seq].get();
                    }
                    if (tp != cparams.tape_gpu_seqs[s]) {
                        seqs_changed = true;
                    }
                    cparams.tape_gpu_seqs[s] = tp;
                }
                for (int s = ns; s < (int) LLAMA_DFLASH_MAX_SLOTS; ++s) {
                    cparams.tape_gpu_seqs[s] = nullptr;
                }

                // sentinel for "GPU tape is enabled"
                cparams.tape_gpu = cparams.tape_gpu_seqs[0];

                // Fixed-tape coverage records the staged token count for both
                // single-device and tensor-split QKV tensors.
                bool all_tapes_covered = ns > 0;
                for (int s = 0; all_tapes_covered && s < ns; ++s) {
                    all_tapes_covered =
                        cparams.tape_gpu_seqs[s] &&
                        (int) ubatch.n_seq_tokens <=
                            cparams.tape_gpu_seqs[s]->max_tokens;
                }
                if (all_tapes_covered) {
                    dflash_capture->tape_stage_n_tokens =
                        (int) ubatch.n_seq_tokens;
                }

                // graph nodes hold references to tape tensors — invalidate if set changed
                if (seqs_changed) {
                    invalidate_graph_results();
                }
            } else if (!dflash_capture->tape_enabled &&
                       (cparams.tape_gpu != nullptr ||
                        cparams.tape_gpu_n_seqs != 0)) {
                // Defensive repair for callers that toggle capture around an
                // in-flight ubatch boundary. The public setter normally clears
                // this state before decode reaches here.
                cparams.tape_gpu = nullptr;
                cparams.tape_gpu_n_seqs = 0;
                for (int s = 0; s < (int) LLAMA_DFLASH_MAX_SLOTS; ++s) {
                    cparams.tape_gpu_seqs[s] = nullptr;
                }
                invalidate_graph_results();
            }

            // track active slot for single-seq (used by active_tape() in eval callback)
            if (ubatch.n_seqs_unq == 1) {
                const llama_seq_id seq = ubatch.seq_id_unq[0];
                if (seq >= 0 && seq < (int) dflash_capture->tapes.size()) {
                    dflash_capture->active_tape_idx = seq;
                }
            }

            // GPU capture staging covers this ubatch iff it is the whole batch (single
            // ubatch), single-slot single-seq, and fits the staging capacity.
            {
                const bool stage_ok = dflash_capture->stage_enabled
                    && !dflash_capture->stage_tensors.empty()
                    && ubatch.n_seqs_unq == 1
                    && ubatch.seq_id_unq[0] == 0
                    && dflash_capture->hiddens && dflash_capture->hiddens->size() == 1
                    && (int64_t) ubatch.n_tokens == n_tokens_all
                    && (int) ubatch.n_tokens <= dflash_capture->stage_max_tokens;
                dflash_capture->stage_active = stage_ok;
                cparams.capture_stage = stage_ok ? dflash_capture->stage_tensors.data() : nullptr;
                if (stage_ok) {
                    dflash_capture->stage_n_tokens = (int) ubatch.n_tokens;
                }
            }
        }

        // count the outputs in this ubatch
        {
            int32_t n_outputs_new = 0;

            if (n_outputs_all == n_tokens_all) {
                n_outputs_new = ubatch.n_tokens;
            } else {
                for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
                    n_outputs_new += (int32_t) (ubatch.output[i] != 0);
                }
            }

            // needs to happen before the graph is built
            n_outputs = n_outputs_new;

            if (!cparams.logits_all && !warned_logits_all && n_outputs > (int32_t)cparams.n_seq_max) {
                warned_logits_all = true;
                LLAMA_LOG_WARN("%s: --no-logits-all is set but batch requested %d outputs (> n_seq_max = %d); "
                               "consider removing --no-logits-all for this workload\n",
                               __func__, n_outputs, cparams.n_seq_max);
            }
        }

        ggml_status status;

        const auto * res = process_ubatch(ubatch, ctx_type_to_graph_type(cparams.ctx_type), mctx.get(), status);

        if (!res) {
            // the last ubatch failed or was aborted -> remove all positions of that ubatch from the memory module
            llama_pos pos_min[LLAMA_MAX_SEQ];
            for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                pos_min[s] = std::numeric_limits<llama_pos>::max();
            }

            for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
                const auto & seq_id = ubatch.seq_id[i][0];

                pos_min[seq_id] = std::min(pos_min[seq_id], ubatch.pos[i]);
            }

            for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                if (pos_min[s] == std::numeric_limits<llama_pos>::max()) {
                    continue;
                }

                LLAMA_LOG_WARN("%s: removing memory module entries for seq_id = %d, pos = [%d, +inf)\n", __func__, s, pos_min[s]);

                memory->seq_rm(s, pos_min[s], -1);
            }

            switch (status) {
                case GGML_STATUS_ABORTED:      return  2;
                case GGML_STATUS_ALLOC_FAILED: return -2;
                case GGML_STATUS_FAILED:       return -3;
                case GGML_STATUS_SUCCESS:      GGML_ABORT("should not happen");
            }
        }

        // plot the computation graph in dot format (for debugging purposes)
        //if (n_past%100 == 0) {
        //    ggml_graph_dump_dot(gf, NULL, "llama.dot");
        //}

        auto * t_logits  = res->get_logits();
        auto * t_embd    = cparams.embeddings       ? res->get_embd()     : nullptr;
        auto * t_h_nextn = cparams.embeddings_nextn ? res->get_h_nextn()  : nullptr;

        if (t_embd && res->get_embd_pooled()) {
            t_embd = res->get_embd_pooled();
        }

        // extract logits argmax/topk (GPU-side, tiny transfer)
        auto * t_argmax = res->t_logits_argmax;
        ggml_backend_t synced_argmax_backend = nullptr;
        if (t_argmax && n_outputs > 0) {
            ggml_backend_t backend_argmax = ggml_backend_sched_get_tensor_backend(sched.get(), t_argmax);
            GGML_ASSERT(backend_argmax != nullptr);
            {
                auto * dev = ggml_backend_get_device(backend_argmax);
                logits_argmax_gpu = dev && (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_IGPU);
            }
            // tensor size = 2*K*nrows (or nrows when the target tail emits ids only); derive K
            const int64_t total_elems = ggml_nelements(t_argmax);
            const bool ids_only = total_elems == n_outputs;
            const int K = ids_only ? 1 : (int)(total_elems / (2 * n_outputs));
            const int n_ids = K * n_outputs;
            GGML_ASSERT(K > 0);
            if (n_outputs_prev > 0) {
                GGML_ASSERT(logits_argmax_k == K);
                GGML_ASSERT(logits_argmax_buf.size() == (size_t) n_outputs_all * K);
                GGML_ASSERT(logits_argmax_prob_buf.empty() == ids_only);
                GGML_ASSERT(ids_only || logits_argmax_prob_buf.size() == (size_t) n_outputs_all * K);
            } else {
                // Allocate the final destinations before the first async copy.
                // Growing either vector between ubatches could invalidate a
                // host pointer while a backend transfer is still in flight.
                logits_argmax_buf.resize((size_t) n_outputs_all * K);
                if (ids_only) {
                    logits_argmax_prob_buf.clear();
                } else {
                    logits_argmax_prob_buf.resize((size_t) n_outputs_all * K);
                }
            }
            const size_t dst_offset = (size_t) n_outputs_prev * K;
            bool disjoint_meta_argmax = false;
            if (ggml_backend_is_meta(backend_argmax) &&
                    t_argmax->op == GGML_OP_ARGMAX &&
                    t_argmax->op_params[3] < 0 &&
                    t_argmax->src[0] != nullptr &&
                    t_argmax->src[0]->buffer != nullptr &&
                    ggml_backend_buffer_is_meta(t_argmax->src[0]->buffer)) {
                // Only vocab-sharded (axis-0) logits produce GGML_BACKEND_SPLIT_AXIS_DISJOINT
                // synchronous readbacks; replicated (MIRRORED) logits run async rank-0 copies.
                const ggml_tensor * src0 = t_argmax->src[0];
                const size_t n_bufs = ggml_backend_meta_buffer_n_bufs(src0->buffer);
                int64_t ne0_sum = 0;
                bool any_sharded = false;
                for (size_t r = 0; r < n_bufs; ++r) {
                    const int64_t r_ne0 = ggml_backend_meta_buffer_simple_tensor(src0, r)->ne[0];
                    ne0_sum += r_ne0;
                    if (r_ne0 < src0->ne[0]) {
                        any_sharded = true;
                    }
                }
                disjoint_meta_argmax = (n_bufs > 1 && any_sharded && ne0_sum == src0->ne[0]);
            }
            if (ids_only) {
                // Use pinned host staging for small async D2H so cudaMemcpyAsync does not
                // synchronously block the CPU while the target verify graph is still running.
                const size_t total_ids = (size_t) n_outputs_all * K;
                if (!disjoint_meta_argmax && total_ids <= 1024) {
                    if (logits_argmax_pinned == nullptr) {
                        auto * out_dev = model.dev_output();
                        auto * host_buft = out_dev ? ggml_backend_dev_host_buffer_type(out_dev) : nullptr;
                        if (host_buft != nullptr) {
                            logits_argmax_pinned_buf.reset(ggml_backend_buft_alloc_buffer(host_buft, 1024 * sizeof(int32_t)));
                            if (logits_argmax_pinned_buf) {
                                logits_argmax_pinned     = (int32_t *) ggml_backend_buffer_get_base(logits_argmax_pinned_buf.get());
                                logits_argmax_pinned_cap = 1024;
                            }
                        }
                    }
                }
                if (!disjoint_meta_argmax && logits_argmax_pinned != nullptr && total_ids <= logits_argmax_pinned_cap) {
                    ggml_backend_tensor_get_async(backend_argmax, t_argmax,
                            logits_argmax_pinned + dst_offset,
                            0, n_ids * sizeof(int32_t));
                    logits_argmax_pinned_pending = true;
                    logits_argmax_pinned_count   = total_ids;
                } else {
                    ggml_backend_tensor_get_async(backend_argmax, t_argmax,
                            logits_argmax_buf.data() + dst_offset,
                            0, n_ids * sizeof(int32_t));
                    if (disjoint_meta_argmax) {
                        synced_argmax_backend = backend_argmax;
                    }
                }
            } else {
                // Single readback of [ids | probs] avoids 2x D2H transfers + 2x multi-GPU syncs
                // on DISJOINT meta argmax tensors.
                int32_t argmax_stack[256];
                std::vector<int32_t> argmax_heap;
                int32_t * argmax_pair = argmax_stack;
                if (2 * (size_t) n_ids > 256) {
                    argmax_heap.resize(2 * (size_t) n_ids);
                    argmax_pair = argmax_heap.data();
                }
                ggml_backend_tensor_get_async(backend_argmax, t_argmax,
                        argmax_pair, 0, 2 * (size_t) n_ids * sizeof(int32_t));
                if (!disjoint_meta_argmax) {
                    ggml_backend_synchronize(backend_argmax);
                }
                synced_argmax_backend = backend_argmax;
                memcpy(logits_argmax_buf.data() + dst_offset, argmax_pair, n_ids * sizeof(int32_t));
                memcpy(logits_argmax_prob_buf.data() + dst_offset, argmax_pair + n_ids, n_ids * sizeof(float));
            }
            logits_argmax_count = n_outputs_prev + n_outputs;
            logits_argmax_k = K;
        }
        if (res->t_dflash_candidate_ids != nullptr || res->t_dflash_q_rows != nullptr) {
            synced_argmax_backend = nullptr;
        }
        extract_dflash_proposal(res);

        // extract logits (skip if argmax is available and no one needs raw logits)
        if (logits.data && t_logits && n_outputs > 0 && !t_argmax && needs_raw_logits(ubatch, sampling.samplers)) {
            synced_argmax_backend = nullptr;
            ggml_backend_t backend_res = ggml_backend_sched_get_tensor_backend(sched.get(), t_logits);
            GGML_ASSERT(backend_res != nullptr);
            GGML_ASSERT(logits.data != nullptr);

            float * logits_out = logits.data + n_outputs_prev*n_vocab;

            if (n_outputs) {
                GGML_ASSERT( n_outputs_prev + n_outputs <= n_outputs_all);
                GGML_ASSERT((n_outputs_prev + n_outputs)*n_vocab <= (int64_t) logits.size);
                ggml_backend_tensor_get_async(backend_res, t_logits, logits_out, 0, n_outputs*n_vocab*sizeof(float));
                for (int32_t r = 0; r < n_outputs; ++r) {
                    raw_logits_host_row_valid[n_outputs_prev + r] = 1;
                }
            }
        } else if (t_logits && n_outputs > 0) {
            raw_logits_tensor     = t_logits;
            raw_logits_backend    = ggml_backend_sched_get_tensor_backend(sched.get(), t_logits);
            raw_logits_row_base   = n_outputs_prev;
            raw_logits_n_outputs  = n_outputs;
        }

        // extract embeddings
        if (embd.data && t_embd && n_outputs > 0) {
            synced_argmax_backend = nullptr;
            ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(sched.get(), t_embd);
            GGML_ASSERT(backend_embd != nullptr);

            switch (cparams.pooling_type) {
                case LLAMA_POOLING_TYPE_NONE:
                    {
                        // extract token embeddings
                        GGML_ASSERT(embd.data != nullptr);
                        const uint32_t n_embd_out = hparams.n_embd_out();
                        float * embd_out = embd.data + n_outputs_prev*n_embd_out;

                        if (n_outputs) {
                            GGML_ASSERT( n_outputs_prev + n_outputs <= n_outputs_all);
                            GGML_ASSERT((n_outputs_prev + n_outputs)*n_embd_out <= (int64_t) embd.size);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_out, 0, n_outputs*n_embd_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_MEAN:
                case LLAMA_POOLING_TYPE_CLS:
                case LLAMA_POOLING_TYPE_LAST:
                    {
                        // extract sequence embeddings (cleared before processing each batch)
                        auto & embd_seq_out = embd_seq;

                        // use n_embd_out (not n_embd_inp) - the pooled embedding has the model's
                        // output dimension, which differs from input dimension for deepstack models (e.g. qwen3vl)
                        const uint32_t n_embd_out = hparams.n_embd_out();

                        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                            const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                            const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                            embd_seq_out[seq_id].resize(n_embd_out);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_embd_out*seq_idx)*sizeof(float), n_embd_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_RANK:
                    {
                        // extract the rerank score - n_cls_out floats per sequence
                        auto & embd_seq_out = embd_seq;

                        const uint32_t n_cls_out = hparams.n_cls_out;

                        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                            const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                            const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                            embd_seq_out[seq_id].resize(n_cls_out);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_cls_out*seq_idx)*sizeof(float), n_cls_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_UNSPECIFIED:
                    {
                        GGML_ABORT("unknown pooling type");
                    }
            }
        }

        if (dflash_stage_covered && n_tokens_prev == 0 && ubatch.n_tokens == n_tokens_all) {
            // the graph copied the captured layers into the device stage (interleaved);
            // skip the host D2H for those layers and mark the stage rows valid
            // A single equal-sequence ubatch may still reorder the batch.
            // In that case use the normal host extraction and row permutation.
            const auto & indices = ubatch.data->batch_idxs;
            GGML_ASSERT(indices.size() == n_tokens_all);
            dflash_stage_valid_n = (int32_t) n_tokens_all;
            for (uint32_t r = 0; r < n_tokens_all; ++r) {
                if (indices[r] != (int32_t) r) {
                    dflash_stage_valid_n = 0;
                    break;
                }
            }
        }
        bool extract_all_idxs = extract_layer_inputs(res, n_tokens_prev, ubatch.n_tokens);

        // extract nextn embeddings before
        // only meaningful in LLAMA_POOLING_TYPE_NONE (per-token); other pooling modes are ignored.
        {
            const bool masked    = cparams.embeddings_nextn_masked;
            const int64_t n_rows = masked ? n_outputs       : (int64_t) ubatch.n_tokens;
            const int64_t offset = masked ? n_outputs_prev  : n_tokens_prev;

            if (embd_nextn.data && t_h_nextn && n_rows > 0 && cparams.pooling_type == LLAMA_POOLING_TYPE_NONE) {
                ggml_backend_t backend_h = ggml_backend_sched_get_tensor_backend(sched.get(), t_h_nextn);
                GGML_ASSERT(backend_h != nullptr);

                const uint32_t n_embd = hparams.n_embd_out();
                GGML_ASSERT((offset + n_rows)*n_embd <= (int64_t) embd_nextn.size);

                bool staged_this_ubatch = false;
                if (mtp_h_stage_active &&
                        backend_h == mtp_h_stage_backend &&
                        is_cuda_backend_dev(ggml_backend_get_device(backend_h)) &&
                        t_h_nextn->type == GGML_TYPE_F32 &&
                        ggml_is_contiguous(t_h_nextn) &&
                        ggml_nelements(t_h_nextn) == n_rows * (int64_t) n_embd &&
                        offset + n_rows <= mtp_h_stage->ne[1] &&
                        ubatch.data != nullptr && ubatch.data->batch_idxs.size() == (size_t) n_rows) {
                    bool identity_idxs = true;
                    for (int64_t r = 0; r < n_rows; ++r) {
                        if (ubatch.data->batch_idxs[r] != (int32_t) (offset + r)) {
                            identity_idxs = false;
                            break;
                        }
                    }
                    if (identity_idxs) {
                        const size_t row_bytes = (size_t) n_embd * sizeof(float);
                        ggml_tensor src_view = *t_h_nextn;
                        src_view.ne[0] = n_embd;
                        src_view.ne[1] = n_rows;
                        src_view.ne[2] = 1;
                        src_view.ne[3] = 1;
                        src_view.nb[0] = sizeof(float);
                        src_view.nb[1] = row_bytes;
                        src_view.nb[2] = row_bytes * (size_t) n_rows;
                        src_view.nb[3] = src_view.nb[2];

                        ggml_tensor dst_view = *mtp_h_stage;
                        dst_view.ne[0] = n_embd;
                        dst_view.ne[1] = n_rows;
                        dst_view.ne[2] = 1;
                        dst_view.ne[3] = 1;
                        dst_view.nb[0] = sizeof(float);
                        dst_view.nb[1] = row_bytes;
                        dst_view.nb[2] = row_bytes * (size_t) n_rows;
                        dst_view.nb[3] = dst_view.nb[2];
                        dst_view.data  = (char *) mtp_h_stage->data + (size_t) offset * row_bytes;

                        if (mtp_h_stage_read_done_armed && mtp_h_stage_read_done_event != nullptr) {
                            ggml_backend_event_wait(backend_h, mtp_h_stage_read_done_event);
                            mtp_h_stage_read_done_armed = false;
                        }
                        ggml_backend_tensor_copy_async(backend_h, mtp_h_stage_backend, &src_view, &dst_view);
                        mtp_h_stage_host_synced  = false;
                        mtp_h_stage_staged_rows  = offset + n_rows;
                        staged_this_ubatch       = true;
                    }
                }
                if (!staged_this_ubatch) {
                    if (mtp_h_stage_active) {
                        if (mtp_h_stage_staged_rows > 0) {
                            ensure_embd_nextn_host((int32_t) mtp_h_stage_staged_rows);
                        }
                        mtp_h_stage_active      = false;
                        mtp_h_stage_staged_rows = 0;
                    }
                    float * embd_nextn_out = embd_nextn.data + offset*n_embd;
                    ggml_backend_tensor_get_async(backend_h, t_h_nextn, embd_nextn_out, 0, n_rows*n_embd*sizeof(float));
                }
                extract_all_idxs = extract_all_idxs || !masked;
            }
        }

        if (extract_all_idxs) {
            GGML_ASSERT(ubatch.data && ubatch.data->batch_idxs.size() == ubatch.n_tokens);
            GGML_ASSERT(embd_batch_idxs.size() == (size_t) n_tokens_prev);
            const auto & batch_idxs = ubatch.data->batch_idxs;
            embd_batch_idxs.insert(embd_batch_idxs.end(), batch_idxs.begin(), batch_idxs.end());
        }

        if (has_samplers) {
            synced_argmax_backend = nullptr;
            const auto stride = n_vocab;

            // async copy the sampling data from the backend to the host
            copy_tensor_async_rows(res->t_sampled,        sampling.sampled,    1,      n_outputs_prev, sched.get());
            copy_tensor_async_rows(res->t_sampled_logits, sampling.logits,     stride, n_outputs_prev, sched.get(), &sampling.logits_count);
            copy_tensor_async_rows(res->t_sampled_probs,  sampling.probs,      stride, n_outputs_prev, sched.get(), &sampling.probs_count);
            copy_tensor_async_rows(res->t_candidates,     sampling.candidates, stride, n_outputs_prev, sched.get(), &sampling.candidates_count);
        }

        // DFlash hidden state capture is handled by the eval callback
        // (dflash_eval_callback) — no post-graph readback needed here

        n_outputs_prev += n_outputs;
        n_tokens_prev  += ubatch.n_tokens;
        if (synced_argmax_backend != nullptr && !t_h_nextn &&
                ggml_backend_sched_get_n_splits(sched.get()) == 1) {
            is_synchronized = true;
        }
        dtr_mark(DTR_OUT);
    } while (mctx->next());

    if (mtp_h_stage_active && mtp_h_stage_staged_rows == (int64_t) n_tokens_all) {
        mtp_h_stage_valid_rows = (int32_t) n_tokens_all;
        if (mtp_h_stage_ready_event != nullptr) {
            ggml_backend_event_record(mtp_h_stage_ready_event, mtp_h_stage_backend);
        }
    } else if (!mtp_h_stage_host_synced) {
        ensure_embd_nextn_host((int32_t) mtp_h_stage_staged_rows);
    }

    // set to total number of outputs in the batch, for use in llama_get_logits_ith
    n_outputs = n_outputs_all;

    // set output mappings
    if (n_outputs > 0) {
        bool sorted_output = true;

        auto & out_ids = balloc->get_out_ids();

        GGML_ASSERT(out_ids.size() == (size_t) n_outputs);

        for (int64_t i = 0; i < n_outputs; ++i) {
            int64_t out_id = out_ids[i];
            output_ids[out_id] = i;
            if (i > 0 && out_id < out_ids[i - 1]) {
                sorted_output = false;
            }
        }

        // make the outputs have the same order they had in the user-provided batch
        // note: this is mostly relevant for recurrent models atm
        if (!sorted_output && n_outputs > 1) {
            GGML_ASSERT((size_t) n_outputs == out_ids.size());

            raw_logits_dev_row.resize(n_outputs);
            std::vector<uint32_t> order(n_outputs);
            std::vector<uint32_t> cur_at(n_outputs);
            std::vector<uint32_t> loc(n_outputs);
            for (uint32_t i = 0; i < (uint32_t) n_outputs; ++i) {
                raw_logits_dev_row[i] = (int32_t) i;
                order[i]  = i;
                cur_at[i] = i;
                loc[i]    = i;
            }

            // O(N log N) exact minimum-swap sequence equivalent to selection sort
            std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
                return out_ids[a] < out_ids[b];
            });
            for (uint32_t i = 0; i < (uint32_t) n_outputs - 1; ++i) {
                const uint32_t target = order[i];
                const uint32_t j_min  = loc[target];
                if (j_min == i) {
                    continue;
                }
                const uint32_t prev_at_i = cur_at[i];
                std::swap(out_ids[i], out_ids[j_min]);
                std::swap(raw_logits_dev_row[i], raw_logits_dev_row[j_min]);
                cur_at[i]       = target;
                cur_at[j_min]   = prev_at_i;
                loc[target]     = i;
                loc[prev_at_i]  = j_min;

                // remember the swaps and apply them lazily upon logits/embeddings access
                output_swaps.push_back({ i, j_min });
            }

            std::fill(output_ids.begin(), output_ids.end(), -1);

            for (uint32_t i = 0; i < (uint32_t) n_outputs; ++i) {
                output_ids[out_ids[i]] = i;
            }
        }
    }

    // co-tenancy claim-complete: first successful REAL decode that produced outputs —
    // intermediate prefill chunks run n_outputs == 0 and warmup decodes are not requests
    // (warmup's tiny batch does not grow the compute pools, so the memory claim is NOT
    // complete after it). Unlinking the satisfied claim is the donors' lift signal.
    if (n_outputs > 0 && !cparams.warmup && llama_vram_demand_auto_complete_pending()) {
        llama_vram_demand_complete();
    }

    // co-tenancy presence beat (rate-limited to one per BEAT inside): marker freshness
    // measures responsiveness, and a decoding process is responsive by definition
    for (const auto & busid : vram_marker_busids_) {
        llama_vram_marker_beat(busid);
    }

    // wait for the computation to finish (automatically done when obtaining the model output)
    //synchronize();

    // C1: the decode transaction succeeds exactly here; its destructor delivers
    // finish(true) -> extents submitted, owners awaiting the synchronize fence.
    decode_txn.succeed();

    dtr_end(n_tokens_all);

    return 0;
}

//
// output
//

uint32_t llama_context::output_reserve(int32_t n_outputs) {
    const auto & hparams = model.hparams;
    const auto & vocab   = model.vocab;

    const int64_t n_outputs_max = std::max<int64_t>(n_outputs, n_seq_max());

    const auto n_batch    = cparams.n_batch;
    const auto n_vocab    = vocab.n_tokens();
    const auto n_embd     = hparams.n_embd;
    const auto n_embd_out = hparams.n_embd_out();

    bool has_logits     = true;
    bool has_embd       = cparams.embeddings;
    bool has_embd_nextn = cparams.embeddings_nextn;

    // TODO: hacky enc-dec support
    if (model.arch == LLM_ARCH_T5) {
        has_logits = true;
        has_embd   = true;
    }

    size_t backend_float_count = 0;
    size_t backend_token_count = 0;
    size_t embd_layer_inp_float_count = 0;

    logits.size     = has_logits     ? n_vocab*n_outputs_max     : 0;
    embd.size       = has_embd       ? n_embd_out*n_outputs_max  : 0;
    embd_nextn.size = has_embd_nextn ? n_embd_out*n_outputs_max  : 0;

    if (has_embd_nextn && !cparams.embeddings_nextn_masked) {
        // unmasked: nextn row exists for every token in the batch, not just
        // those flagged via batch.logits[i] -> size by token count instead.
        embd_nextn.size = (size_t) n_embd_out * n_batch;
    }

    for (bool enabled : cparams.embeddings_layer_inp) {
        if (enabled) {
            embd_layer_inp_float_count += (size_t) n_embd * n_batch;
        }
    }

    // Allocate backend sampling output buffers if there are backend samplers configured.
    const bool has_sampling = !sampling.samplers.empty();
    if (has_sampling) {
        backend_float_count = 2 * n_vocab * n_outputs_max;      // logits + probs
        backend_token_count = (1 + n_vocab) * n_outputs_max;    // sampled + candidates
    }

    if (output_ids.empty()) {
        // init, never resized afterwards
        output_ids.resize(n_batch);
    }

    const size_t prev_size = buf_output ? ggml_backend_buffer_get_size(buf_output.get()) : 0;
    const size_t new_size  =
        (logits.size + embd.size + embd_nextn.size + embd_layer_inp_float_count + backend_float_count) * sizeof(float) +
        (                                                                         backend_token_count) * sizeof(llama_token);

    // alloc only when more than the current capacity is required
    // TODO: also consider shrinking the buffer
    if (!buf_output || prev_size < new_size) {
        if (buf_output) {
#ifndef NDEBUG
            // This doesn't happen often, but may be annoying in some cases (like the HellaSwag benchmark)
            LLAMA_LOG_DEBUG("%s: reallocating output buffer from size %.02f MiB to %.02f MiB\n", __func__, prev_size / 1024.0 / 1024.0, new_size / 1024.0 / 1024.0);
#endif
            synchronize();

            // TODO: not needed?
            buf_output = nullptr;
            logits.data = nullptr;
            embd.data = nullptr;
            embd_nextn.data = nullptr;
            for (auto & layer_inp : embd_layer_inp) {
                layer_inp = {nullptr, 0};
            }
        }

        auto * buft = ggml_backend_cpu_buffer_type();
        // try to use the host buffer of the device where the output tensor is allocated for faster transfer to system memory
        auto * output_dev = model.dev_output();
        auto * output_dev_host_buft = output_dev ? ggml_backend_dev_host_buffer_type(output_dev) : nullptr;
        if (output_dev_host_buft) {
            buft = output_dev_host_buft;
        }
        buf_output.reset(ggml_backend_buft_alloc_buffer(buft, new_size));
        if (buf_output == nullptr) {
            LLAMA_LOG_ERROR("%s: failed to allocate output buffer of size %.2f MiB\n", __func__, new_size / (1024.0 * 1024.0));
            return 0;
        }
        ggml_backend_buffer_clear(buf_output.get(), 0);
    }

    float * output_base = (float *) ggml_backend_buffer_get_base(buf_output.get());

    size_t offset = 0;
    uint8_t * base = (uint8_t *) output_base;

    logits = has_logits ? buffer_view<float>{output_base, logits.size} : buffer_view<float>{nullptr, 0};
    offset += logits.size * sizeof(float);

    embd = has_embd ? buffer_view<float>{(float *) (base + offset), embd.size} : buffer_view<float>{nullptr, 0};
    offset += embd.size * sizeof(float);

    embd_nextn = has_embd_nextn ? buffer_view<float>{(float *) (base + offset), embd_nextn.size} : buffer_view<float>{nullptr, 0};
    offset += embd_nextn.size * sizeof(float);

    for (uint32_t il = 0; il < embd_layer_inp.size(); ++il) {
        if (cparams.embeddings_layer_inp[il]) {
            embd_layer_inp[il] = buffer_view<float>{(float *) (base + offset), (size_t) n_embd * n_batch};
            offset += embd_layer_inp[il].size * sizeof(float);
        } else {
            embd_layer_inp[il] = buffer_view<float>{nullptr, 0};
        }
    }

    if (has_sampling) {
        sampling.logits = {(float *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.logits.size * sizeof(float);

        sampling.probs = {(float *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.probs.size * sizeof(float);

        sampling.sampled = {(llama_token *) (base + offset), (size_t)n_outputs_max};
        offset += sampling.sampled.size * sizeof(llama_token);

        sampling.candidates = {(llama_token *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.candidates.size * sizeof(llama_token);

        // The count vectors keep track of the actual number of logits/probs/candidates
        // copied from the backend for each output row.

        sampling.logits_count.resize(n_outputs_max);
        sampling.probs_count.resize(n_outputs_max);
        sampling.candidates_count.resize(n_outputs_max);

        std::fill(sampling.logits_count.begin(),     sampling.logits_count.end(),     0);
        std::fill(sampling.probs_count.begin(),      sampling.probs_count.end(),      0);
        std::fill(sampling.candidates_count.begin(), sampling.candidates_count.end(), 0);

        std::fill_n(sampling.sampled.data, sampling.sampled.size, LLAMA_TOKEN_NULL);
    } else {
        sampling.logits     = {nullptr, 0};
        sampling.probs      = {nullptr, 0};
        sampling.sampled    = {nullptr, 0};
        sampling.candidates = {nullptr, 0};

        sampling.logits_count.clear();
        sampling.probs_count.clear();
        sampling.candidates_count.clear();
    }

    // set all ids as invalid (negative)
    std::fill(output_ids.begin(), output_ids.end(), -1);

    this->n_outputs = 0;

    GGML_ASSERT(n_outputs_max <= cparams.n_outputs_max);

    return n_outputs_max;
}

bool llama_context::extract_layer_inputs(const llm_graph_result * res, size_t token_offset, size_t n_tokens) {
    bool extracted = false;
    for (uint32_t il = 0; il < cparams.embeddings_layer_inp.size(); ++il) {
        if (!cparams.embeddings_layer_inp[il]) {
            continue;
        }
        if (dflash_stage_valid_n > 0) {
            // covered by the device stage this decode - no host D2H for staged layers
            const auto & sl = cparams.dflash_draft_stage_layers;
            if (std::find(sl.begin(), sl.end(), (int32_t) il) != sl.end()) {
                continue;
            }
        }
        if (!embd_layer_inp[il].has_data()) {
            GGML_ABORT("output layer input buffer not allocated");
        }
        ggml_tensor * t = res->get_layer_inp((int) il);
        if (!t) {
            GGML_ABORT("layer input tensor not found");
        }

        const size_t nbytes = ggml_nbytes(t);
        const size_t nfloats = nbytes / sizeof(float);
        GGML_ASSERT(n_tokens > 0);
        GGML_ASSERT(nfloats % n_tokens == 0);

        const size_t row_floats = nfloats / n_tokens;
        GGML_ASSERT(row_floats == model.hparams.n_embd);
        const size_t dst_offset = token_offset * row_floats;
        GGML_ASSERT(dst_offset + nfloats <= embd_layer_inp[il].size);

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched.get(), t);
        GGML_ASSERT(backend != nullptr);
        // Tensor-split backends require a zero source offset.
        ggml_backend_tensor_get_async(backend, t, embd_layer_inp[il].data + dst_offset, 0, nbytes);
        extracted = true;
    }
    return extracted;
}

void llama_context::output_reorder() {
    if (!output_swaps.empty() && logits_argmax_pinned_pending) {
        synchronize();
    }
    const uint64_t n_vocab     = model.vocab.n_tokens();
    const uint64_t n_embd      = model.hparams.n_embd;
    const uint64_t n_embd_out  = model.hparams.n_embd_out();

    for (size_t s = 0; s < output_swaps.size(); ++s) {
        const uint64_t i0 = output_swaps[s].i0;
        const uint64_t i1 = output_swaps[s].i1;

        if (logits.size > 0) {
            for (uint64_t k = 0; k < n_vocab; k++) {
                std::swap(logits.data[i0*n_vocab + k], logits.data[i1*n_vocab + k]);
            }
        }
        if (i0 < raw_logits_host_row_valid.size() && i1 < raw_logits_host_row_valid.size()) {
            std::swap(raw_logits_host_row_valid[i0], raw_logits_host_row_valid[i1]);
        }

        if (embd.size > 0) {
            for (uint64_t k = 0; k < n_embd_out; k++) {
                std::swap(embd.data[i0*n_embd_out + k], embd.data[i1*n_embd_out + k]);
            }
        }

        if (embd_nextn.size > 0 && cparams.embeddings_nextn_masked) {
            for (uint64_t k = 0; k < n_embd_out; k++) {
                std::swap(embd_nextn.data[i0*n_embd_out + k], embd_nextn.data[i1*n_embd_out + k]);
            }
        }

        if (!logits_argmax_buf.empty()) {
            GGML_ASSERT(logits_argmax_k > 0);
            GGML_ASSERT(i0 < (uint64_t) logits_argmax_count);
            GGML_ASSERT(i1 < (uint64_t) logits_argmax_count);
            for (int k = 0; k < logits_argmax_k; ++k) {
                std::swap(
                    logits_argmax_buf[i0*logits_argmax_k + k],
                    logits_argmax_buf[i1*logits_argmax_k + k]);
            }
        }

        if (!logits_argmax_prob_buf.empty()) {
            GGML_ASSERT(logits_argmax_k > 0);
            GGML_ASSERT(i0 < (uint64_t) logits_argmax_count);
            GGML_ASSERT(i1 < (uint64_t) logits_argmax_count);
            for (int k = 0; k < logits_argmax_k; ++k) {
                std::swap(
                    logits_argmax_prob_buf[i0*logits_argmax_k + k],
                    logits_argmax_prob_buf[i1*logits_argmax_k + k]);
            }
        }

        if (!sampling.samplers.empty()) {
            assert(sampling.logits.size > 0);
            assert(sampling.probs.size > 0);
            assert(sampling.candidates.size > 0);
            assert(sampling.sampled.size > 0);
            assert(sampling.logits_count.size() > 0);
            assert(sampling.probs_count.size() > 0);
            assert(sampling.candidates_count.size() > 0);

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.logits.data[i0*n_vocab + k], sampling.logits.data[i1*n_vocab + k]);
            }

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.probs.data[i0*n_vocab + k], sampling.probs.data[i1*n_vocab + k]);
            }

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.candidates.data[i0*n_vocab + k], sampling.candidates.data[i1*n_vocab + k]);
            }

            std::swap(sampling.sampled.data[i0],     sampling.sampled.data[i1]);
            std::swap(sampling.logits_count[i0],     sampling.logits_count[i1]);
            std::swap(sampling.probs_count[i0],      sampling.probs_count[i1]);
            std::swap(sampling.candidates_count[i0], sampling.candidates_count[i1]);
        }
    }

    output_swaps.clear();

    // [TAG_EXTRACT_TARGET_EMBEDDINGS]
    // Layer inputs and unmasked NextN embeddings contain all token rows, independent of logits selection.
    for (size_t i = 0; i < embd_batch_idxs.size(); ++i) {
        while (embd_batch_idxs[i] != (int32_t) i) {
            const int32_t j = embd_batch_idxs[i];
            GGML_ASSERT(j >= 0 && (size_t) j < embd_batch_idxs.size());
            if (embd_nextn.has_data() && !cparams.embeddings_nextn_masked) {
                for (size_t k = 0; k < n_embd_out; ++k) {
                    std::swap(embd_nextn.data[i*n_embd_out + k], embd_nextn.data[j*n_embd_out + k]);
                }
            }
            for (auto & layer : embd_layer_inp) {
                if (layer.has_data()) {
                    for (size_t k = 0; k < n_embd; ++k) {
                        std::swap(layer.data[i*n_embd + k], layer.data[j*n_embd + k]);
                    }
                }
            }
            std::swap(embd_batch_idxs[i], embd_batch_idxs[j]);
        }
    }
    embd_batch_idxs.clear();
}

//
// graph
//

uint32_t llama_context::graph_max_nodes(uint32_t n_tokens) const {
    uint32_t res;
    const bool has_dflash2_selector = model.arch == LLM_ARCH_DFLASH && model.hparams.dflash2_selector_rank > 0;
    const bool has_dflash_compat_selector = model.arch == LLM_ARCH_DFLASH && model.hparams.dflash_selector_rank > 0;
    GGML_ASSERT(!(has_dflash2_selector && has_dflash_compat_selector));

    if (has_dflash2_selector) {
        // The DFlash2 selector builds a conditional K-way lattice for every block.
        res = std::max<uint32_t>(1024u + 64u * n_tokens, 8u * model.n_tensors());
    } else if (model.arch == LLM_ARCH_KIMI_K3 || model.arch == LLM_ARCH_GLM5_NEXT) {
        // the n_tokens*40 budget below is exhausted at ubatch 3840
        res = std::max<uint32_t>(n_tokens * 160, 64u * model.n_tensors());
    } else if (model.arch == LLM_ARCH_HRM_TEXT) {
        // the 128-slot looped graph needs roughly one stack per token budget
        res = std::max<uint32_t>(n_tokens * 80, 64u * model.n_tensors());
    } else if (model.arch == LLM_ARCH_QWEN4EXP && cparams.fused_gdn_ar && cparams.fused_gdn_ch) {
        // Fused GDN keeps node count O(n_layer), independent of n_tokens
        // (~5.8K nodes for 40L Qwen4 at ubatch=4096 vs 172K with the legacy n_tokens*40 bound).
        res = std::max<uint32_t>(16384u, 12u * model.n_tensors());
    } else if (model.arch == LLM_ARCH_QWEN3NEXT ||
        model.arch == LLM_ARCH_KIMI_LINEAR ||
        model.arch == LLM_ARCH_BAILINGMOE3 ||
        model.arch == LLM_ARCH_QWEN35 ||
        model.arch == LLM_ARCH_QWEN35MOE ||
        model.arch == LLM_ARCH_CLEF ||
        model.arch == LLM_ARCH_QWEN4EXP ||
        model.arch == LLM_ARCH_DEEPSEEK4 ||
        model.arch == LLM_ARCH_DEEPSEEK41 ||
        (model.arch == LLM_ARCH_DFLASH && model.hparams.dsv4_hc_mult > 0) ||
        model.arch == LLM_ARCH_NANBEIGE ||
        model.arch == LLM_ARCH_MINIMAX_01 ||
        model.arch == LLM_ARCH_MINIMAX_M3 ||
        model.arch == LLM_ARCH_HY_V4 ||
        model.arch == LLM_ARCH_INKLING2 ||
        model.arch == LLM_ARCH_INKLING2_LOOP ||
        model.arch == LLM_ARCH_NEMOCHONK) {
        res = std::max<uint32_t>(n_tokens * 40, 32u * model.n_tensors());
    } else if (has_dflash_compat_selector) {
        // The upstream compatibility DFlash convolutions and selector are shape work rather
        // than matmuls, so they cost ~8.6 nodes per tensor against ~5.9 for a plain draft.
        res = std::max<uint32_t>(1024u, 12u*model.n_tensors());
    } else {
        res = std::max<uint32_t>(1024u, 8u*model.n_tensors());
        for (const auto & lora : model.loras) {
            res += lora->get_n_nodes();
        }
    }

    if (cvec) {
        res += cvec->get_n_nodes();
    }

    uint32_t n_sampling_nodes = 0;
    uint32_t n_sampling_nodes_max = 0;
    for (const auto & [seq_id, sampler] : sampling.samplers) {
        const uint32_t n_nodes = llama_sampler_backend_n_nodes(sampler);
        n_sampling_nodes += n_nodes;
        if (cparams.n_outputs_max_per_seq > 1) {
            n_sampling_nodes_max = std::max(n_sampling_nodes_max, n_nodes);
        }
    }

    const uint32_t n_sampling_outputs_max = std::min<uint64_t>(
            std::min(n_tokens, cparams.n_outputs_max),
            (uint64_t) cparams.n_seq_max * cparams.n_outputs_max_per_seq);

    res += n_sampling_nodes;
    if (n_sampling_outputs_max > 1) {
        res += (n_sampling_outputs_max - 1) * n_sampling_nodes_max;
    }

    if (cparams.training) {
        res *= 4;
    }

    return res;
}

llm_graph_result * llama_context::get_gf_res_reserve() const {
    return static_cast<llm_graph_result *>(gf_res_reserve.get());
}

// Small batches (decode, speculative verify, draft catch-up) get a slot per token count and larger
// ones share one, separately for batches with and without outputs.
int llama_context::graph_slot(const llama_ubatch & ubatch) const {
    if constexpr (GGML_SCHED_MAX_GRAPH_SLOTS == 16) {
        if (cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP || model.hparams.n_layer() <= 2) {
            // Shallow draft models (e.g. 1-layer MTP) run variable-width n_outputs == 0
            // catch-up batches (T=1..7) alongside T=1 chained decodes: keep 8+8 split.
            if (n_outputs == 0) {
                if (ubatch.n_tokens <= 6)                { return (int) ubatch.n_tokens - 1; }
                if (ubatch.n_tokens == cparams.n_ubatch) { return 7; }
                return 6;
            }
            return 8 + (int) std::min<uint32_t>(ubatch.n_tokens - 1, 7);
        }
        // Target models and DFlash drafters run prefill on n_outputs == 0 and
        // variable speculative verify widths on n_outputs > 0:
        //   0..2  (3 slots): n_outputs == 0 (prefill / tail chunks)
        //   3..15 (13 slots): dedicated slots for T=1..12 and T>=13 so adaptive MTP
        //                     (T=2..9) and DFlash2 (T=2..13) never evict each other.
        if (n_outputs == 0) {
            if (ubatch.n_tokens <= 8)                { return 0; }
            if (ubatch.n_tokens <= 64)               { return 1; }
            return 2;
        }
        return 3 + (int) std::min<uint32_t>(ubatch.n_tokens - 1, 12);
    }
    const int half = GGML_SCHED_MAX_GRAPH_SLOTS / 2;
    const int sub = (int) std::min<uint32_t>(ubatch.n_tokens - 1, half - 1);
    return (n_outputs > 0 ? half : 0) + sub;
}

llm_graph_result * llama_context::get_gf_res_prev(int slot) {
    auto & res = gf_res_prev[slot];
    if (!res) {
        res.reset(new llm_graph_result(gf_res_reserve->get_max_nodes()));
    }
    return res.get();
}

void llama_context::invalidate_graph_results() {
    for (auto & res : gf_res_prev) {
        if (res) { res->reset(); }
    }
    gf_res_prev_alloc.fill(false);
    raw_logits_tensor    = nullptr;
    raw_logits_backend   = nullptr;
    raw_logits_row_base  = 0;
    raw_logits_n_outputs = 0;
}

// pack sampler outputs into as few sequences as possible before using sequences without samplers
static void ubatch_prepare_reserve(
              llama_ubatch                            & ubatch,
              uint32_t                                  n_outputs,
        const std::map<llama_seq_id, llama_sampler *> & samplers,
              uint32_t                                  n_outputs_max_per_seq) {
    const uint32_t n_seqs       = ubatch.n_seqs;
    const uint32_t n_seq_tokens = ubatch.n_seq_tokens;

    for (uint32_t s = 0; s < n_seqs; ++s) {
        for (uint32_t t = 0; t < n_seq_tokens; ++t) {
            const uint32_t i = s * n_seq_tokens + t;
            ubatch.n_seq_id[i] = 1;
            ubatch.seq_id[i] = &ubatch.seq_id_unq[s];
        }
    }

    // sequences with a sampler that fit in this ubatch
    std::vector<uint32_t> sampler_seqs;
    std::vector<bool> has_sampler(n_seqs, false);
    for (const auto & entry : samplers) {
        const llama_seq_id seq_id = entry.first;
        if (seq_id < 0 || (uint32_t) seq_id >= n_seqs) {
            continue;
        }

        sampler_seqs.push_back(seq_id);
        has_sampler[seq_id] = true;
    }

    uint32_t n_outputs_set = 0;

    const uint32_t n_outputs_per_seq = std::min(n_seq_tokens, n_outputs_max_per_seq);
    for (uint32_t s : sampler_seqs) {
        if (n_outputs_set >= n_outputs) {
            break;
        }

        for (uint32_t t = 0; t < n_outputs_per_seq && n_outputs_set < n_outputs; ++t) {
            ubatch.output[s * n_seq_tokens + t] = true;
            ++n_outputs_set;
        }
    }

    // use sequences without samplers for any remaining outputs
    for (uint32_t t = 0; t < n_seq_tokens && n_outputs_set < n_outputs; ++t) {
        for (uint32_t s = 0; s < n_seqs && n_outputs_set < n_outputs; ++s) {
            if (has_sampler[s]) {
                continue;
            }

            ubatch.output[s * n_seq_tokens + t] = true;
            ++n_outputs_set;
        }
    }
}

ggml_cgraph * llama_context::graph_reserve(
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx, bool split_only, size_t * sizes) {
    auto reject_shape = [&](const char * reason) -> ggml_cgraph * {
        LLAMA_LOG_ERROR("%s: invalid graph reserve shape: %s (n_tokens = %u, n_seqs = %u, n_outputs = %u)\n",
                __func__, reason, n_tokens, n_seqs, n_outputs);
        return nullptr;
    };

    if (n_tokens == 0) {
        return reject_shape("n_tokens must be positive");
    }
    if (n_seqs == 0) {
        return reject_shape("n_seqs must be positive");
    }
    if (n_outputs == 0) {
        return reject_shape("n_outputs must be positive");
    }
    if (n_seqs > cparams.n_seq_max) {
        return reject_shape("n_seqs exceeds the configured context maximum");
    }
    if (n_seqs > (uint32_t) LLAMA_MAX_SEQ) {
        return reject_shape("n_seqs exceeds LLAMA_MAX_SEQ");
    }
    if (mctx && mctx->get_status() != LLAMA_MEMORY_STATUS_SUCCESS) {
        return reject_shape("memory context is not valid for graph construction");
    }
    if (mctx && n_seqs > mctx->get_max_graph_seqs()) {
        return reject_shape("n_seqs exceeds current memory-context capacity");
    }

    const uint64_t rounded_n_tokens =
        ((uint64_t) n_tokens + n_seqs - 1)/n_seqs*n_seqs;
    if (rounded_n_tokens > std::numeric_limits<uint32_t>::max()) {
        return reject_shape("rounding n_tokens to n_seqs would overflow");
    }
    if (n_outputs > rounded_n_tokens) {
        return reject_shape("n_outputs exceeds the rounded token count");
    }

    LLAMA_LOG_DEBUG("%s: reserving a graph for ubatch with n_tokens = %4u, n_seqs = %2u, n_outputs = %4u\n", __func__, n_tokens, n_seqs, n_outputs);

    if (rounded_n_tokens != n_tokens) {
        n_tokens = (uint32_t) rounded_n_tokens;
        LLAMA_LOG_DEBUG("%s: making n_tokens a multiple of n_seqs - n_tokens = %u, n_seqs = %u, n_outputs = %u\n", __func__, n_tokens, n_seqs, n_outputs);
    }

    ggml_backend_sched_reset(sched.get());

    // when the scheduler is reset, we cannot reuse old graphs, so we reset the previous graph results
    invalidate_graph_results();

    // store the n_outputs as it is, and restore it afterwards
    // TODO: not sure if needed, might simplify in the future by removing this
    const auto save_n_outputs = this->n_outputs;

    this->n_outputs = n_outputs;

    llama_batch_allocr balloc(model.hparams.n_pos_per_embd());
    llama_ubatch ubatch = balloc.ubatch_reserve(n_tokens/n_seqs, n_seqs);

    ubatch_prepare_reserve(ubatch, n_outputs, sampling.samplers, cparams.n_outputs_max_per_seq);

    auto * res = gf_res_reserve.get();

    // Reserve with a synthetic host-input graph (superset of the device-feed graph)
    // so rounding n_tokens up to a multiple of n_seqs never trips device-feed row checks.
    ggml_tensor * saved_mtp_h_dev_input = cparams.mtp_h_dev_input;
    cparams.mtp_h_dev_input = nullptr;
    struct mtp_h_dev_input_restore {
        ggml_tensor *& slot;
        ggml_tensor *  saved;
        ~mtp_h_dev_input_restore() { slot = saved; }
    } restore_mtp_h_dev_input { cparams.mtp_h_dev_input, saved_mtp_h_dev_input };

    const auto gparams = graph_params(res, ubatch, mctx, ctx_type_to_graph_type(cparams.ctx_type));

    res->reset();

    auto * gf = model.build_graph(gparams);

    this->n_input_tensors = llama_graph_n_input_tensors(gf);

    // verify transform coverage on the pristine graph: after scheduling,
    // cross-backend copies break the producer chain the check follows
    if (!hadamard_verified && gf && (!model.hadamard_rotations.empty() || !model.hadamard_inverses.empty())) {
        llama_verify_hadamard_graph(gf, model.hadamard_rotations, model.hadamard_inverses);
        hadamard_verified = true;
    }

    this->n_outputs = save_n_outputs;

    // initialize scheduler with the specified graph
    if (split_only) {
        if (sizes) {
            ggml_backend_sched_reserve_size(sched.get(), gf, sizes);
        } else {
            ggml_backend_sched_split_graph(sched.get(), gf);
        }
    } else {
        // A multi-backend reserve can allocate buffers on earlier devices and
        // then fail on a later one. Report each physical increase even when
        // the aggregate reserve fails, otherwise a plan-hinted demand counts
        // those already-resident buffers as part of its remaining ask.
        auto reserve_with_landed = [&](ggml_cgraph * graph) {
            std::vector<size_t> before(backend_ptrs.size());
            for (size_t i = 0; i < backend_ptrs.size(); ++i) {
                before[i] = ggml_backend_sched_get_buffer_size(sched.get(), backend_ptrs[i]);
            }

            const bool ok = ggml_backend_sched_reserve(sched.get(), graph);

            for (size_t i = 0; i < backend_ptrs.size(); ++i) {
                ggml_backend_t backend = backend_ptrs[i];
                const size_t after = ggml_backend_sched_get_buffer_size(sched.get(), backend);
                if (after > before[i]) {
                    llama_vram_demand_alloc_landed(
                            ggml_backend_get_device(backend), after - before[i]);
                }
            }
            // reserve() resets the scheduler only on success. Its failed path
            // leaves the split/hash state live, so calling it again without a
            // reset builds a different, ever-growing allocation graph.
            if (!ok) {
                ggml_backend_sched_reset(sched.get());
            }
            return ok;
        };

        if (reserve_with_landed(gf)) {
            return gf;
        }
        GGML_ASSERT(!sizes);
        // co-tenancy: before the FIRST real decode (i.e. any init-time reserve — several
        // run during context setup), a resident donor may free room within the ledger's
        // bounded patience. A plan-hinted load already knows every device's remaining
        // allocation; without a hint, retain the nominal single-device fallback.
        // Post-first-decode re-reserves keep the fast-fail wall.
        bool held = false;
        if (!has_evaluated_once && !model.devices.empty() && !model.devices[0].is_meta) {
            constexpr size_t NOMINAL_COMPUTE_ASK = (size_t) LLAMA_VRAM_LEDGER_NOMINAL_ASK;
            while (!held && llama_vram_demand_hold_plan_or(model.devices[0].dev, NOMINAL_COMPUTE_ASK)) {
                // split_graph() mutates its input graph by inserting backend
                // copies. A failed reserve cannot safely reuse that graph;
                // rebuild the same measurement graph for every allocation
                // retry after donors have had a chance to make progress.
                res->reset();
                gf = model.build_graph(gparams);
                held = reserve_with_landed(gf);
            }
        }
        if (!held) {
            LLAMA_LOG_ERROR("%s: failed to allocate compute buffers\n", __func__);
            return nullptr;
        }
    }

    return gf;
}

llm_graph_params llama_context::graph_params(
                        llm_graph_result * res,
                      const llama_ubatch & ubatch,
            const llama_memory_context_i * mctx,
                          llm_graph_type   gtype) const {
    return {
        /*.arch        =*/ model.arch,
        /*.hparams     =*/ model.hparams,
        /*.cparams     =*/ cparams,
        /*.ubatch      =*/ ubatch,
        /*.gtype       =*/ gtype,
        /*.sched       =*/ sched.get(),
        /*.backend_cpu =*/ backend_cpu,
        /*.cvec        =*/ cvec.get(),
        /*.loras       =*/ loras_ordered.get(),
        /*.mctx        =*/ mctx,
        /*.cross       =*/ &cross,
        /*.hadamard_rotations =*/ &model.hadamard_rotations,
        /*.hadamard_inverses  =*/ &model.hadamard_inverses,
        /*.tree_mask   =*/ tree_mask.active ? &tree_mask : nullptr,
        /*.tree_parent_ids         =*/ tree_bufs.active ? tree_bufs.parent_ids_gpu : nullptr,
        /*.tree_ssm_intermediates  =*/ tree_bufs.active ? &tree_bufs.ssm_intermediates : nullptr,
        /*.tree_n_recurrent_layers =*/ (int)tree_bufs.ssm_intermediates.size(),
        /*.prec_policy =*/ &model.prec_policy,
        /*.samplers    =*/ sampling.samplers,
        /*.n_outputs   =*/ n_outputs,
        /*.cb          =*/ graph_get_cb(),
        /*.res         =*/ res,
        /*.cvec_version =*/ cvec ? cvec->get_version() : 0,
        /*.has_cb_eval  =*/ cparams.cb_eval != nullptr,
    };
}

ggml_status llama_context::graph_compute(
            ggml_cgraph * gf,
                   bool   batched) {
    int n_threads        = batched ? cparams.n_threads_batch : cparams.n_threads;
    ggml_threadpool_t tp = batched ? threadpool_batch        : threadpool;
    if (tp == nullptr && threadpool_owner != nullptr) {
        // a drafter runs serially with its target: reuse the target's pool instead of
        // spawning a disposable one per compute (CPU-resident drafter experts)
        tp = batched ? threadpool_owner->threadpool_batch : threadpool_owner->threadpool;
    }

    if (backend_cpu != nullptr) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_cpu));
        auto * set_threadpool_fn = (decltype(ggml_backend_cpu_set_threadpool) *) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_set_threadpool");
        if (set_threadpool_fn) {
            set_threadpool_fn(backend_cpu, tp);
        }
    }

    // set the number of threads for all the backends
    for (const auto & set_n_threads_fn : set_n_threads_fns) {
        set_n_threads_fn.second(set_n_threads_fn.first, n_threads);
    }


    is_synchronized = false;
    auto status = ggml_backend_sched_graph_compute_async(sched.get(), gf);
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: ggml_backend_sched_graph_compute_async failed with error %d\n", __func__, status);
    }

    // fprintf(stderr, "splits: %d\n", ggml_backend_sched_get_n_splits(sched));

    return status;
}

llm_graph_cb llama_context::graph_get_cb() const {
    return [&](const llama_ubatch & ubatch, ggml_tensor * cur, const char * name, int il) {
        if (il >= 0) {
            ggml_format_name(cur, "%s-%d", name, il);
        } else {
            ggml_set_name(cur, name);
        }

        // - norm may be automatically assigned to the backend of the previous layer, increasing data transfer between backends
        // - force the last op of the layer on the specified backend to avoid running it on the backend of the next layer due to scheduling
        // FIXME: fix in ggml_backend_sched
        const bool full_offload = model.n_gpu_layers() > model.hparams.n_layer_all;
        if (ubatch.n_tokens < 32 || full_offload) {
            if (il != -1 && (strcmp(name, "norm") == 0 || strcmp(name, "l_last") == 0)) {
                const auto & dev_layer = model.dev_layer(il);
                for (const auto & backend : backends) {
                    if (ggml_backend_get_device(backend.get()) == dev_layer) {
                        if (ggml_backend_supports_op(backend.get(), cur)) {
                            ggml_backend_sched_set_tensor_backend(sched.get(), cur, backend.get());
                        }
                    }
                }
            }
        }
    };
}

//
// state save/load
//

class llama_io_write_dummy : public llama_io_write_i {
public:
    llama_io_write_dummy(bool skip_tensors) : skip_tensors(skip_tensors) {}

    void write(const void * /* src */, size_t size) override {
        size_written += size;
    }

    void write_tensor(ggml_tensor * /* tensor */, size_t /* offset */, size_t size) override {
        if (skip_tensors) {
            return;
        }

        size_written += size;
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    const bool skip_tensors;

    size_t size_written = 0;
};

struct llama_io_stage_ctx {
    const std::vector<ggml_backend_ptr> * backends   = nullptr;
    ggml_backend_buffer_ptr             * stage_buf  = nullptr;
    ggml_backend_buffer_type_t          * stage_buft = nullptr;

    ggml_backend_t find_backend(ggml_backend_dev_t dev) const {
        if (!backends || !dev) {
            return nullptr;
        }
        for (const auto & be : *backends) {
            if (be && ggml_backend_get_device(be.get()) == dev) {
                return be.get();
            }
        }
        return nullptr;
    }

    uint8_t * ensure_stage(ggml_backend_buffer_type_t host_buft, size_t need_bytes, size_t & out_cap) const {
        if (!stage_buf || !stage_buft || !host_buft || need_bytes == 0) {
            out_cap = 0;
            return nullptr;
        }
        static constexpr size_t MAX_STAGE_BYTES = 128ull * 1024 * 1024;
        const size_t target = std::min(need_bytes, MAX_STAGE_BYTES);
        if (!(*stage_buf) || *stage_buft != host_buft || ggml_backend_buffer_get_size(stage_buf->get()) < target) {
            stage_buf->reset(ggml_backend_buft_alloc_buffer(host_buft, target));
            *stage_buft = (*stage_buf) ? host_buft : nullptr;
        }
        if (!(*stage_buf)) {
            out_cap = 0;
            return nullptr;
        }
        out_cap = ggml_backend_buffer_get_size(stage_buf->get());
        return static_cast<uint8_t *>(ggml_backend_buffer_get_base(stage_buf->get()));
    }
};

// Lightweight 4-thread parallel memcpy pool for large (>= 8 MiB) pinned checkpoint staging.
struct llama_io_copy_item {
    uint8_t       * dst;
    const uint8_t * src;
    size_t          size;
};

class llama_io_copy_pool {
public:
    static constexpr int N_WORKERS = 3; // + caller thread = 4 parallel host memcpy streams

    static llama_io_copy_pool & instance() {
        static llama_io_copy_pool pool;
        return pool;
    }

    void run(const llama_io_copy_item * items, size_t n_items) {
        if (n_items == 0) {
            return;
        }
        std::lock_guard<std::mutex> call_lk(call_mtx_);
        std::unique_lock<std::mutex> lk(mtx_);
        cur_items_ = items;
        cur_count_ = n_items;
        next_idx_.store(0, std::memory_order_relaxed);
        done_workers_ = 0;
        ++gen_;
        lk.unlock();
        cv_work_.notify_all();

        worker_loop_once();

        lk.lock();
        cv_done_.wait(lk, [&]() { return done_workers_ == N_WORKERS; });
    }

private:
    llama_io_copy_pool() {
        for (int i = 0; i < N_WORKERS; ++i) {
            workers_[i] = std::thread([this]() {
                uint64_t seen = 0;
                for (;;) {
                    std::unique_lock<std::mutex> lk(mtx_);
                    cv_work_.wait(lk, [&]() { return stop_ || gen_ != seen; });
                    if (stop_) {
                        return;
                    }
                    seen = gen_;
                    lk.unlock();
                    worker_loop_once();
                    lk.lock();
                    if (++done_workers_ == N_WORKERS) {
                        cv_done_.notify_one();
                    }
                }
            });
        }
    }

    ~llama_io_copy_pool() {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            stop_ = true;
        }
        cv_work_.notify_all();
        for (int i = 0; i < N_WORKERS; ++i) {
            if (workers_[i].joinable()) {
                workers_[i].join();
            }
        }
    }

    void worker_loop_once() {
        const llama_io_copy_item * items = cur_items_;
        const size_t n = cur_count_;
        for (;;) {
            const size_t idx = next_idx_.fetch_add(1, std::memory_order_relaxed);
            if (idx >= n) {
                break;
            }
            memcpy(items[idx].dst, items[idx].src, items[idx].size);
        }
    }

    std::mutex              call_mtx_;
    std::mutex              mtx_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    std::thread             workers_[N_WORKERS];
    const llama_io_copy_item * cur_items_ = nullptr;
    size_t                  cur_count_    = 0;
    std::atomic<size_t>     next_idx_{0};
    uint64_t                gen_          = 0;
    int                     done_workers_ = 0;
    bool                    stop_         = false;
};

static void llama_io_memcpy_batch(const std::vector<llama_io_copy_item> & items, size_t total_bytes) {
    if (items.size() >= 4 && total_bytes >= 8ull * 1024 * 1024) {
        llama_io_copy_pool::instance().run(items.data(), items.size());
    } else {
        for (const auto & it : items) {
            memcpy(it.dst, it.src, it.size);
        }
    }
}

class llama_io_write_host : public llama_io_write_i {
public:
    llama_io_write_host(
            uint8_t * p, size_t len, llama_io_stage_ctx stage = {}) : ptr(p), buf_size(len), stage(stage) {}

    ~llama_io_write_host() {
        if (winfos.empty()) {
            return;
        }
        if (stage.backends != nullptr && stage.stage_buf != nullptr && winfos.size() >= 4) {
            // Find primary non-host device and total bytes to stage through pinned host memory
            ggml_backend_dev_t primary_dev = nullptr;
            size_t total_dev_bytes = 0;
            for (const auto & w : winfos) {
                if (w.size == 0 || !w.tensor || !w.tensor->buffer || ggml_backend_buffer_is_host(w.tensor->buffer)) {
                    continue;
                }
                ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(w.tensor->buffer));
                if (dev != nullptr) {
                    if (primary_dev == nullptr) {
                        primary_dev = dev;
                    }
                    if (dev == primary_dev) {
                        total_dev_bytes += (w.size + 63u) & ~size_t(63u);
                    }
                }
            }
            ggml_backend_t be = stage.find_backend(primary_dev);
            ggml_backend_buffer_type_t host_buft = primary_dev ? ggml_backend_dev_host_buffer_type(primary_dev) : nullptr;
            size_t stage_cap = 0;
            uint8_t * stage_base = (be && host_buft && total_dev_bytes > 0)
                ? stage.ensure_stage(host_buft, total_dev_bytes, stage_cap)
                : nullptr;
            if (stage_base != nullptr && stage_cap > 0) {
                struct pending_copy {
                    uint8_t * dst;
                    size_t    stage_off;
                    size_t    size;
                };
                std::vector<pending_copy> pending;
                pending.reserve(winfos.size());
                size_t stage_pos = 0;
                auto flush = [&]() {
                    if (pending.empty()) {
                        return;
                    }
                    ggml_backend_synchronize(be);
                    std::vector<llama_io_copy_item> copies;
                    copies.reserve(pending.size());
                    size_t bytes = 0;
                    for (const auto & p : pending) {
                        copies.push_back({ p.dst, stage_base + p.stage_off, p.size });
                        bytes += p.size;
                    }
                    llama_io_memcpy_batch(copies, bytes);
                    pending.clear();
                    stage_pos = 0;
                };
                for (const auto & winfo : winfos) {
                    if (winfo.size == 0) {
                        continue;
                    }
                    const bool is_primary_dev = winfo.tensor && winfo.tensor->buffer &&
                        !ggml_backend_buffer_is_host(winfo.tensor->buffer) &&
                        ggml_backend_buft_get_device(ggml_backend_buffer_get_type(winfo.tensor->buffer)) == primary_dev;
                    if (!is_primary_dev || winfo.size > stage_cap) {
                        flush();
                        ggml_backend_tensor_get(winfo.tensor, winfo.ptr, winfo.offset, winfo.size);
                        continue;
                    }
                    const size_t aligned = (winfo.size + 63u) & ~size_t(63u);
                    if (stage_pos + aligned > stage_cap) {
                        flush();
                    }
                    ggml_backend_tensor_get_async(be, winfo.tensor, stage_base + stage_pos, winfo.offset, winfo.size);
                    pending.push_back({ winfo.ptr, stage_pos, winfo.size });
                    stage_pos += aligned;
                }
                flush();
                return;
            }
        }
        for (const auto & winfo : winfos) {
            ggml_backend_tensor_get(winfo.tensor, winfo.ptr, winfo.offset, winfo.size);
        }
    }

    void write(const void * src, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(ptr, src, size);
        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }

        // save the write for later during destruction
        winfos.push_back({tensor, ptr, size, offset});

        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_written = 0;
    llama_io_stage_ctx stage;

    struct write_info {
        ggml_tensor * tensor;
        uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<write_info> winfos;
};

class llama_io_read_host : public llama_io_read_i {
public:
    llama_io_read_host(const uint8_t * p, size_t len, llama_io_stage_ctx stage = {})
        : ptr(p), buf_size(len), bounded(len != SIZE_MAX), stage(stage) {}

    ~llama_io_read_host() {
        if (rinfos.empty()) {
            return;
        }
        if (stage.backends != nullptr && stage.stage_buf != nullptr && rinfos.size() >= 4) {
            ggml_backend_dev_t primary_dev = nullptr;
            size_t total_dev_bytes = 0;
            for (const auto & r : rinfos) {
                if (r.size == 0 || !r.tensor || !r.tensor->buffer || ggml_backend_buffer_is_host(r.tensor->buffer)) {
                    continue;
                }
                ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(r.tensor->buffer));
                if (dev != nullptr) {
                    if (primary_dev == nullptr) {
                        primary_dev = dev;
                    }
                    if (dev == primary_dev) {
                        total_dev_bytes += (r.size + 63u) & ~size_t(63u);
                    }
                }
            }
            ggml_backend_t be = stage.find_backend(primary_dev);
            ggml_backend_buffer_type_t host_buft = primary_dev ? ggml_backend_dev_host_buffer_type(primary_dev) : nullptr;
            size_t stage_cap = 0;
            uint8_t * stage_base = (be && host_buft && total_dev_bytes > 0)
                ? stage.ensure_stage(host_buft, total_dev_bytes, stage_cap)
                : nullptr;
            if (stage_base != nullptr && stage_cap > 0) {
                // Pipeline 4-thread parallel memcpy into pinned staging with async PCIe H2D
                // in ~16 MiB waves so PCIe DMA overlaps host memcpy instead of serializing on 1 CPU core.
                static constexpr size_t WAVE_BYTES = 16ull * 1024 * 1024;
                size_t stage_pos = 0;
                bool has_pending = false;
                struct staged_h2d {
                    ggml_tensor * tensor;
                    size_t        stage_off;
                    size_t        offset;
                    size_t        size;
                    const uint8_t * src;
                };
                std::vector<staged_h2d> wave;
                wave.reserve(rinfos.size());
                size_t wave_bytes = 0;
                auto submit_wave = [&]() {
                    if (wave.empty()) {
                        return;
                    }
                    std::vector<llama_io_copy_item> copies;
                    copies.reserve(wave.size());
                    for (const auto & w : wave) {
                        copies.push_back({ stage_base + w.stage_off, w.src, w.size });
                    }
                    llama_io_memcpy_batch(copies, wave_bytes);
                    for (const auto & w : wave) {
                        ggml_backend_tensor_set_async(be, w.tensor, stage_base + w.stage_off, w.offset, w.size);
                    }
                    has_pending = true;
                    wave.clear();
                    wave_bytes = 0;
                };
                auto flush = [&]() {
                    submit_wave();
                    if (!has_pending) {
                        return;
                    }
                    ggml_backend_synchronize(be);
                    has_pending = false;
                    stage_pos = 0;
                };
                for (const auto & rinfo : rinfos) {
                    if (rinfo.size == 0) {
                        continue;
                    }
                    const bool is_primary_dev = rinfo.tensor && rinfo.tensor->buffer &&
                        !ggml_backend_buffer_is_host(rinfo.tensor->buffer) &&
                        ggml_backend_buft_get_device(ggml_backend_buffer_get_type(rinfo.tensor->buffer)) == primary_dev;
                    if (!is_primary_dev || rinfo.size > stage_cap) {
                        flush();
                        ggml_backend_tensor_set(rinfo.tensor, rinfo.ptr, rinfo.offset, rinfo.size);
                        continue;
                    }
                    const size_t aligned = (rinfo.size + 63u) & ~size_t(63u);
                    if (stage_pos + aligned > stage_cap) {
                        flush();
                    }
                    wave.push_back({ rinfo.tensor, stage_pos, rinfo.offset, rinfo.size, rinfo.ptr });
                    wave_bytes += rinfo.size;
                    stage_pos  += aligned;
                    if (wave_bytes >= WAVE_BYTES) {
                        submit_wave();
                    }
                }
                flush();
                return;
            }
        }
        // flush the reads
        for (const auto & rinfo : rinfos) {
            ggml_backend_tensor_set(rinfo.tensor, rinfo.ptr, rinfo.offset, rinfo.size);
        }
    }

    void read(void * dst, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(dst, ptr, size);
        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }

        // save for later during destruction
        rinfos.push_back({tensor, ptr, size, offset});

        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void discard() override {
        rinfos.clear();
    }

    size_t n_bytes() override {
        return size_read;
    }

    size_t remaining_bytes() const override {
        return bounded ? buf_size : SIZE_MAX;
    }

    bool peek(void * dst, size_t size) const override {
        // Never look ahead past an unsized legacy buffer (e.g. memoryless models via llama_set_state_data).
        if (!bounded || size > buf_size) {
            return false;
        }
        memcpy(dst, ptr, size);
        return true;
    }

    bool peek_unbounded(void * dst, size_t size) const override {
        if (bounded && size > buf_size) {
            return false;
        }
        memcpy(dst, ptr, size);
        return true;
    }

private:
    const uint8_t * ptr;
    size_t buf_size = 0;
    bool   bounded  = true;
    size_t size_read = 0;
    llama_io_stage_ctx stage;

    struct read_info {
        ggml_tensor * tensor;
        const uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<read_info> rinfos;
};

class llama_io_write_file : public llama_io_write_i {
public:
    llama_io_write_file(llama_file * f) : file(f) {}

    void write(const void * src, size_t size) override {
        file->write_raw(src, size);
        size_written += size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        temp_buffer.resize(size);
        ggml_backend_tensor_get(tensor, temp_buffer.data(), offset, size);
        write(temp_buffer.data(), temp_buffer.size());
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    llama_file * file;
    size_t size_written = 0;
    std::vector<uint8_t> temp_buffer;
};

class llama_io_read_file : public llama_io_read_i {
public:
    llama_io_read_file(llama_file * f) : file(f) {}

    void read(void * dst, size_t size) override {
        file->read_raw(dst, size);
        size_read += size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        temp_buffer.resize(size);
        read(temp_buffer.data(), size);
        ggml_backend_tensor_set(tensor, temp_buffer.data(), offset, size);
    }

    size_t n_bytes() override {
        return size_read;
    }

    size_t remaining_bytes() const override {
        const size_t pos = file->tell();
        const size_t sz  = file->size();
        return sz > pos ? (sz - pos) : 0;
    }

    bool peek(void * dst, size_t size) const override {
        const size_t pos = file->tell();
        const size_t sz  = file->size();
        if (sz < pos || size > sz - pos) {
            return false;
        }
        file->read_raw(dst, size);
        file->seek(pos, SEEK_SET);
        return true;
    }

private:
    llama_file * file;
    size_t size_read = 0;
    std::vector<uint8_t> temp_buffer;
};

// element count of a byte span of a (possibly block-quantized) tensor type
static int64_t llama_io_span_nelements(ggml_type type, size_t nbytes) {
    GGML_ASSERT(nbytes % ggml_type_size(type) == 0);
    return (int64_t) (nbytes / ggml_type_size(type)) * ggml_blck_size(type);
}

class llama_io_write_device : public llama_io_write_i {
public:
    llama_io_write_device(uint8_t * p, size_t len, llama_memory_buffers & mbufs) : ptr(p), buf_size(len), mbufs(mbufs)  {
    }

    ~llama_io_write_device() {
        llama_memory_buffers mbufs_new;

        for (const auto & winfo : winfos) {
            auto * buft = ggml_backend_buffer_get_type(winfo.tensor->buffer);

            mbufs_new[buft].n_tensors++;
            mbufs_new[buft].total_size += winfo.size;
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            ggml_init_params params = {
                /*.mem_size   =*/ 2*mbuf.n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            mbuf.ctx.reset(ggml_init(params));

            mbuf.org.reserve(mbuf.n_tensors);
            mbuf.cpy.reserve(mbuf.n_tensors);
        }

        for (const auto & winfo : winfos) {
            auto * buft = ggml_backend_buffer_get_type(winfo.tensor->buffer);

            const int64_t n = llama_io_span_nelements(winfo.tensor->type, winfo.size);

            auto & mbuf = mbufs_new[buft];

            mbuf.org.push_back(ggml_view_1d      (mbuf.ctx.get(), winfo.tensor, n, winfo.offset));
            mbuf.cpy.push_back(ggml_new_tensor_1d(mbuf.ctx.get(), winfo.tensor->type, n));
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            auto & mbuf_cur = mbufs[buft];

            bool need_alloc = false;

            need_alloc = need_alloc || (!mbuf_cur.buf);
            need_alloc = need_alloc || (mbuf_cur.org.size() != mbuf.org.size());
            need_alloc = need_alloc || (mbuf_cur.total_size != mbuf.total_size);

            if (!need_alloc) {
                for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                    auto * org0 = mbuf_cur.org[i];
                    auto * org1 = mbuf.org[i];

                    if (!ggml_are_same_shape(org0, org1)) {
                        need_alloc = true;
                        break;
                    }

                    if (org0->view_src != org1->view_src || org0->view_offs != org1->view_offs) {
                        need_alloc = true;
                        break;
                    }
                }
            }

            if (need_alloc) {
                if (!mbuf_cur.buf || mbuf_cur.total_size != mbuf.total_size) {
                    mbuf_cur = std::move(mbuf);

                    mbuf_cur.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(mbuf_cur.ctx.get(), buft));

                    LLAMA_LOG_INFO("%s: allocated '%s' buffer %.3f MiB\n", __func__, ggml_backend_buft_name(buft), mbuf.total_size/1024.0/1024.0);
                } else {
                    //LLAMA_LOG_INFO("%s: reallocating tensors in '%s' buffer %.3f MiB\n", __func__, ggml_backend_buft_name(buft), mbuf.total_size/1024.0/1024.0);

                    // save the old buffer and allocate the new tensors in it
                    auto buf = std::move(mbuf_cur.buf);

                    mbuf_cur = std::move(mbuf);

                    ggml_tallocr talloc = ggml_tallocr_new(buf.get());

                    for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                        ggml_backend_view_init(mbuf_cur.org[i]);
                        ggml_tallocr_alloc(&talloc, mbuf_cur.cpy[i]);
                    }

                    mbuf_cur.buf = std::move(buf);
                }
            }

            for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                ggml_backend_tensor_copy(mbuf_cur.org[i], mbuf_cur.cpy[i]);
            }
        }
    }

    void write(const void * src, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(ptr, src, size);
        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        // save the write for later during destruction
        winfos.push_back({tensor, ptr, size, offset});
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_written = 0;
    llama_io_stage_ctx stage;

    struct write_info {
        ggml_tensor * tensor;
        uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<write_info> winfos;

    llama_memory_buffers & mbufs;
};

class llama_io_read_device : public llama_io_read_i {
public:
    llama_io_read_device(const uint8_t * p, size_t len, const llama_memory_buffers & mbufs) : ptr(p), buf_size(len), mbufs(mbufs) {
    }

    ~llama_io_read_device() {
        llama_memory_buffers mbufs_new;

        for (const auto & rinfo : rinfos) {
            auto * buft = ggml_backend_buffer_get_type(rinfo.tensor->buffer);

            mbufs_new[buft].n_tensors++;
            mbufs_new[buft].total_size += rinfo.size;
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            ggml_init_params params = {
                /*.mem_size   =*/ mbuf.n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            mbuf.ctx.reset(ggml_init(params));

            mbuf.org.reserve(mbuf.n_tensors);
        }

        for (const auto & rinfo : rinfos) {
            auto * buft = ggml_backend_buffer_get_type(rinfo.tensor->buffer);

            const int64_t n = llama_io_span_nelements(rinfo.tensor->type, rinfo.size);

            auto & mbuf = mbufs_new[buft];

            mbuf.org.push_back(ggml_view_1d(mbuf.ctx.get(), rinfo.tensor, n, rinfo.offset));

            ggml_backend_view_init(mbuf.org.back());
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            const auto & mbuf_cur = mbufs.at(buft);

            if (!mbuf_cur.buf || mbuf_cur.total_size != mbuf.total_size) {
                GGML_ABORT("%s: memory buffer mismatch\n", __func__);
            }

            if (mbuf_cur.n_tensors == mbuf.n_tensors) {
                // an equal tensor count does not imply the same chunking, e.g. save ranges [2,1] vs restore runs [1,2]
                bool same_chunking = true;
                for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                    if (ggml_nbytes(mbuf_cur.cpy[i]) != ggml_nbytes(mbuf.org[i])) {
                        same_chunking = false;
                        break;
                    }
                }

                if (same_chunking) {
                    // same chunking: copy 1:1 by index
                    for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                        ggml_backend_tensor_copy(mbuf_cur.cpy[i], mbuf.org[i]);
                    }
                    continue;
                }
            }

            // different chunking: copy the write-side data (mbuf_cur.cpy) into the read-side targets (mbuf.org)
            // with a byte cursor. Write and read enumerate the same logical data in the same order but may chunk
            // it differently (even with an equal number of tensors), so copy across tensor boundaries rather than
            // 1:1 by index.
            const size_t total = mbuf_cur.total_size;

            ggml_init_params params_scratch = {
                /*.mem_size   =*/ 2*(mbuf_cur.cpy.size() + mbuf.org.size())*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };
            ggml_context * ctx_scratch = ggml_init(params_scratch);

            size_t src_pos  = 0;
            size_t dst_pos  = 0;
            size_t src_j    = 0;
            size_t dst_i    = 0;
            size_t src_base = 0;
            size_t dst_base = 0;

            while (src_pos < total) {
                const auto & src_t = mbuf_cur.cpy[src_j];
                const auto & dst_t = mbuf.org[dst_i];

                const size_t src_size = ggml_nbytes(src_t);
                const size_t dst_size = ggml_nbytes(dst_t);

                const size_t src_off  = src_pos - src_base;
                const size_t dst_off  = dst_pos - dst_base;

                const size_t n_copy = std::min(src_size - src_off, dst_size - dst_off);

                const int64_t n_el = llama_io_span_nelements(src_t->type, n_copy);

                auto * src_v = ggml_view_1d(ctx_scratch, src_t, n_el, src_off);
                ggml_backend_view_init(src_v);
                auto * dst_v = ggml_view_1d(ctx_scratch, dst_t, n_el, dst_off);
                ggml_backend_view_init(dst_v);

                ggml_backend_tensor_copy(src_v, dst_v);

                src_pos += n_copy;
                dst_pos += n_copy;

                if (src_pos - src_base == src_size) {
                    src_base = src_pos;
                    ++src_j;
                }
                if (dst_pos - dst_base == dst_size) {
                    dst_base = dst_pos;
                    ++dst_i;
                }
            }

            GGML_ASSERT(src_pos == total && dst_pos == total);
            // any tensors left unvisited hold no data
            for (size_t i = src_j; i < mbuf_cur.cpy.size(); ++i) {
                GGML_ASSERT(ggml_nbytes(mbuf_cur.cpy[i]) == 0);
            }
            for (size_t i = dst_i; i < mbuf.org.size(); ++i) {
                GGML_ASSERT(ggml_nbytes(mbuf.org[i]) == 0);
            }

            ggml_free(ctx_scratch);
        }

        GGML_ASSERT(buf_size == 0);
    }

    void read(void * dst, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(dst, ptr, size);
        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        // save for later during destruction
        rinfos.push_back({tensor, ptr, size, offset});
    }

    void discard() override {
        rinfos.clear();
        buf_size = 0;
    }

    size_t n_bytes() override {
        return size_read;
    }

    size_t remaining_bytes() const override {
        return buf_size;
    }

    bool tensors_in_stream() const override {
        return false;
    }

    bool peek(void * dst, size_t size) const override {
        if (size > buf_size) {
            return false;
        }
        memcpy(dst, ptr, size);
        return true;
    }

private:
    const uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_read = 0;

    struct read_info {
        ggml_tensor * tensor;
        const uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<read_info> rinfos;

    const llama_memory_buffers & mbufs;
};

size_t llama_context::state_get_size() {
    llama_io_write_dummy io(false);
    try {
        return state_write_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting state size: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_get_data(uint8_t * dst, size_t size) {
    llama_io_write_host io(dst, size, { &backends, &state_io_stage_buf, &state_io_stage_buft });
    try {
        return state_write_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_set_data(const uint8_t * src, size_t size) {
    if (size == (size_t) -1 && cparams.dspark_f_rnn != nullptr) {
        LLAMA_LOG_ERROR("%s: unsized state restore is not supported for DSpark contexts; use llama_state_set_data with an explicit byte size\n", __func__);
        return 0;
    }
    llama_io_read_host io(src, size, { &backends, &state_io_stage_buf, &state_io_stage_buft });
    try {
        return state_read_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading state: %s\n", __func__, err.what());
        io.discard();
        return 0;
    }
}

static constexpr uint32_t io_magic = 0xaf143cd8;

size_t llama_context::state_seq_get_size(llama_seq_id seq_id, llama_state_seq_flags flags) {
    llama_io_write_dummy io(flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE);
    try {
        io.write(&io_magic, sizeof(io_magic));
        io.write(&seq_id, sizeof(seq_id));

        return state_seq_write_data(io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting state size: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_get_data(llama_seq_id seq_id, uint8_t * dst, size_t size, llama_state_seq_flags flags) {
    std::unique_ptr<llama_io_write_i> io;
    if (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) {
        io = std::make_unique<llama_io_write_device>(dst, size, mem_storage[seq_id]);
    } else {
        io = std::make_unique<llama_io_write_host>(dst, size, llama_io_stage_ctx{ &backends, &state_io_stage_buf, &state_io_stage_buft });
    }

    try {
        io->write(&io_magic, sizeof(io_magic));
        io->write(&seq_id, sizeof(seq_id));

        return state_seq_write_data(*io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_write_data_stream(
        llama_io_write_i & io,
        llama_seq_id seq_id,
        llama_state_seq_flags flags) {
    io.write(&io_magic, sizeof(io_magic));
    io.write(&seq_id, sizeof(seq_id));
    return state_seq_write_data(io, seq_id, flags);
}

size_t llama_context::state_seq_read_data_stream(
        llama_io_read_i & io,
        llama_seq_id seq_id,
        llama_state_seq_flags flags) {
    try {
        uint32_t magic_read = 0;
        io.read(&magic_read, sizeof(magic_read));
        if (io_magic != magic_read) {
            throw std::runtime_error("wrong sequence state magic");
        }
        llama_seq_id source_sequence = -1;
        io.read(&source_sequence, sizeof(source_sequence));
        if (source_sequence < 0) {
            throw std::runtime_error("invalid source sequence id");
        }
        return state_seq_read_data(io, seq_id, flags);
    } catch (const std::exception & err) {
        io.discard();
        LLAMA_LOG_ERROR("%s: error loading state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_set_data(llama_seq_id seq_id, const uint8_t * src, size_t size, llama_state_seq_flags flags) {
    std::unique_ptr<llama_io_read_i> io;
    if (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) {
        // create a temporary io to read the magic and the src seq_id
        io = std::make_unique<llama_io_read_host>(src, size);

        uint32_t magic_read;
        io->read(&magic_read, sizeof(magic_read));
        if (io_magic != magic_read) {
            throw std::runtime_error("wrong sequence state magic");
        }

        llama_seq_id seq_id_read;
        io->read(&seq_id_read, sizeof(seq_id_read));

        GGML_ASSERT(mem_storage.find(seq_id_read) != mem_storage.end());

        io = std::make_unique<llama_io_read_device>(src, size, mem_storage[seq_id_read]);
    } else {
        io = std::make_unique<llama_io_read_host>(src, size, llama_io_stage_ctx{ &backends, &state_io_stage_buf, &state_io_stage_buft });
    }

    try {
        uint32_t magic_read;
        io->read(&magic_read, sizeof(magic_read));
        if (io_magic != magic_read) {
            throw std::runtime_error("wrong sequence state magic");
        }

        llama_seq_id seq_id_read;
        io->read(&seq_id_read, sizeof(seq_id_read));

        return state_seq_read_data(*io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading state: %s\n", __func__, err.what());
        io->discard();
        return 0;
    }
}

// range blob: io_magic_range, LLAMA_STATE_SEQ_RANGE_VERSION, p0, p1, then what the memory writes for the range
static constexpr uint32_t io_magic_range = 0x72737167; // "gqsr"

size_t llama_context::state_seq_get_data_range(llama_seq_id seq_id, uint8_t * dst, size_t size, llama_pos p0, llama_pos p1) {
    std::unique_ptr<llama_io_write_i> io;
    if (dst == nullptr) {
        io = std::make_unique<llama_io_write_dummy>(false);
    } else {
        io = std::make_unique<llama_io_write_host>(dst, size, llama_io_stage_ctx{ &backends, &state_io_stage_buf, &state_io_stage_buft });
    }

    try {
        if (!memory) {
            throw std::runtime_error("the context has no memory");
        }
        const uint32_t n_seq_domain = memory->seq_id_limit();
        if (seq_id < 0 || (uint32_t) seq_id >= n_seq_domain) {
            throw std::runtime_error(format("sequence id %d out of range [0, %u)", (int) seq_id, n_seq_domain));
        }

        const uint32_t version = LLAMA_STATE_SEQ_RANGE_VERSION;

        io->write(&io_magic_range, sizeof(io_magic_range));
        io->write(&version, sizeof(version));
        io->write(&p0, sizeof(p0));
        io->write(&p1, sizeof(p1));

        memory->state_write_range(*io, seq_id, p0, p1);

        return io->n_bytes();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state range [%d, %d): %s\n", __func__, p0, p1, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_append_data(llama_seq_id seq_id, const uint8_t * src, size_t size, llama_pos p0, llama_pos p1, llama_pos p_limit) {
    llama_io_read_host io(src, size, { &backends, &state_io_stage_buf, &state_io_stage_buft });

    try {
        if (!memory) {
            throw std::runtime_error("the context has no memory");
        }
        const uint32_t n_seq_domain = memory->seq_id_limit();
        if (seq_id < 0 || (uint32_t) seq_id >= n_seq_domain) {
            throw std::runtime_error(format("sequence id %d out of range [0, %u)", (int) seq_id, n_seq_domain));
        }

        uint32_t  magic;
        uint32_t  version;
        llama_pos p0_read;
        llama_pos p1_read;

        io.read(&magic, sizeof(magic));
        io.read(&version, sizeof(version));
        io.read(&p0_read, sizeof(p0_read));
        io.read(&p1_read, sizeof(p1_read));

        if (magic != io_magic_range) {
            throw std::runtime_error("wrong state range magic");
        }
        if (version != LLAMA_STATE_SEQ_RANGE_VERSION) {
            throw std::runtime_error("unsupported state range version");
        }
        if (p0_read != p0 || p1_read != p1) {
            throw std::runtime_error("the blob was written for another range");
        }

        memory->state_append_range(io, seq_id, p0, p1, p_limit);

        return io.n_bytes();
    } catch (const std::exception & err) {
        io.discard();
        LLAMA_LOG_ERROR("%s: error appending state range [%d, %d): %s\n", __func__, p0, p1, err.what());
        return 0;
    }
}

bool llama_context::state_load_file(const char * filepath, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    llama_file file(filepath, "rb");

    // sanity checks
    {
        const uint32_t magic   = file.read_u32();
        const uint32_t version = file.read_u32();

        if (magic != LLAMA_SESSION_MAGIC || version != LLAMA_SESSION_VERSION) {
            LLAMA_LOG_ERROR("%s: unknown (magic, version) for session file: %08x, %08x\n", __func__, magic, version);
            return false;
        }
    }

    // load the prompt
    {
        const uint32_t n_token_count = file.read_u32();

        if (n_token_count > n_token_capacity) {
            LLAMA_LOG_ERROR("%s: token count in session file exceeded capacity! %u > %zu\n", __func__, n_token_count, n_token_capacity);
            return false;
        }

        file.read_raw(tokens_out, sizeof(llama_token) * n_token_count);
        *n_token_count_out = n_token_count;
    }

    // restore the context state
    {
        const size_t n_state_size_cur = file.size() - file.tell();

        llama_io_read_file io( &file);
        const size_t n_read = state_read_data(io);

        if (n_read != n_state_size_cur) {
            io.discard();
            if (memory) {
                memory->clear(true);
            }
            if (dspark_f_rnn_buf) {
                ggml_backend_buffer_clear(dspark_f_rnn_buf.get(), 0);
            }
            LLAMA_LOG_ERROR("%s: did not read all of the session file data! size %zu, got %zu\n", __func__, n_state_size_cur, n_read);
            return false;
        }
    }

    return true;
}

bool llama_context::state_save_file(const char * filepath, const llama_token * tokens, size_t n_token_count) {
    llama_file file(filepath, "wb");

    file.write_u32(LLAMA_SESSION_MAGIC);
    file.write_u32(LLAMA_SESSION_VERSION);

    // save the prompt
    file.write_u32((uint32_t) n_token_count);
    file.write_raw(tokens, sizeof(llama_token) * n_token_count);

    // save the context state using stream saving
    llama_io_write_file io(&file);
    state_write_data(io);

    return true;
}

// Sequence state file v3 (all scalar fields use the host byte order, as does the
// raw state payload):
//
//   offset  size  field
//        0     4  LLAMA_STATE_SEQ_MAGIC (uint32_t)
//        4     4  LLAMA_STATE_SEQ_VERSION (uint32_t)
//        8     8  total file size, including this 24-byte header (uint64_t)
//       16     8  FNV-1a-64 of every payload byte at offsets [24, total size)
//       24     4  token count (uint32_t)
//       28   4*n  tokens (raw llama_token values)
//     28+4*n  ... sequence state payload written by state_seq_write_data()
//
// Versions before v3 are deliberately rejected: they have neither a declared
// length nor a checksum, so accepting them would reintroduce silent corruption.
static constexpr size_t LLAMA_STATE_SEQ_FILE_HEADER_SIZE = 24;

static uint64_t llama_state_seq_file_checksum(const uint8_t * data, size_t size) {
    static constexpr uint64_t FNV1A64_OFFSET_BASIS = UINT64_C(14695981039346656037);
    static constexpr uint64_t FNV1A64_PRIME        = UINT64_C(1099511628211);

    uint64_t hash = FNV1A64_OFFSET_BASIS;
    for (size_t i = 0; i < size; ++i) {
        hash ^= data[i];
        hash *= FNV1A64_PRIME;
    }
    return hash;
}

static FILE * llama_state_seq_open_temp_file(const char * filepath, std::string & temp_path) {
    static std::atomic<uint64_t> counter{0};

    // "x" makes each candidate an exclusive create. The suffix combines time
    // and a process-local counter; collisions with other writers are retried.
    const uint64_t epoch = (uint64_t) std::chrono::steady_clock::now().time_since_epoch().count();
    for (uint64_t attempt = 0; attempt < 100; ++attempt) {
        const uint64_t suffix = epoch ^ counter.fetch_add(1, std::memory_order_relaxed) ^ attempt;
        temp_path = std::string(filepath) + ".tmp." + std::to_string(suffix);

        errno = 0;
        FILE * file = ggml_fopen(temp_path.c_str(), "wbx");
        if (file != nullptr) {
            return file;
        }
        if (errno != EEXIST) {
            throw std::runtime_error(format("failed to open temporary sequence state file %s: %s",
                                            temp_path.c_str(), strerror(errno)));
        }
    }

    throw std::runtime_error(format("failed to create a unique temporary sequence state file for %s", filepath));
}

bool llama_state_seq_file_snapshot::copy_packed_token_bytes(
        std::vector<uint8_t> & output) const noexcept {
    output.clear();
    if (!valid()) {
        return false;
    }
    try {
        const size_t size = size_t(token_count_)*sizeof(llama_token);
        output.assign(payload_.begin() + sizeof(uint32_t),
                      payload_.begin() + sizeof(uint32_t) + size);
        return true;
    } catch (...) {
        output.clear();
        return false;
    }
}

size_t llama_state_seq_file_snapshot::packed_token_size() const noexcept {
    return valid() ? size_t(token_count_)*sizeof(llama_token) : 0;
}

uint32_t llama_state_seq_file_snapshot::token_count() const noexcept {
    return valid() ? token_count_ : 0;
}

bool llama_state_seq_file_snapshot::valid() const noexcept {
    return total_size_ >= LLAMA_STATE_SEQ_FILE_HEADER_SIZE &&
        payload_.size() == total_size_ - LLAMA_STATE_SEQ_FILE_HEADER_SIZE &&
        payload_.size() >= sizeof(uint32_t) &&
        uint64_t(token_count_)*sizeof(llama_token) <=
            payload_.size() - sizeof(uint32_t);
}

void llama_state_seq_file_snapshot::clear() noexcept {
    total_size_ = 0;
    token_count_ = 0;
    payload_.clear();
}

bool llama_state_seq_file_snapshot_prepare(
        const char * filepath,
        llama_state_seq_file_snapshot & output) noexcept {
    output.clear();
    try {
        llama_file file(filepath, "rb");

        if (file.size() < 2*sizeof(uint32_t)) {
            LLAMA_LOG_ERROR("%s: sequence state file is too small for magic and version: %zu bytes\n",
                            __func__, file.size());
            return false;
        }

        const uint32_t magic   = file.read_u32();
        const uint32_t version = file.read_u32();
        if (magic != LLAMA_STATE_SEQ_MAGIC || version != LLAMA_STATE_SEQ_VERSION) {
            LLAMA_LOG_ERROR("%s: unknown (magic, version) for sequence state file: %08x, %08x\n", __func__, magic, version);
            return false;
        }

        if (file.size() < LLAMA_STATE_SEQ_FILE_HEADER_SIZE) {
            LLAMA_LOG_ERROR("%s: truncated sequence state file header: %zu < %zu bytes\n",
                            __func__, file.size(), LLAMA_STATE_SEQ_FILE_HEADER_SIZE);
            return false;
        }

        file.read_raw(&output.total_size_, sizeof(output.total_size_));
        uint64_t payload_checksum = 0;
        file.read_raw(&payload_checksum, sizeof(payload_checksum));

        if (output.total_size_ != file.size()) {
            LLAMA_LOG_ERROR("%s: sequence state file length mismatch: declared %" PRIu64 ", actual %zu\n",
                            __func__, output.total_size_, file.size());
            output.clear();
            return false;
        }

        output.payload_.resize(file.size() - LLAMA_STATE_SEQ_FILE_HEADER_SIZE);
        file.read_raw(output.payload_.data(), output.payload_.size());

        const uint64_t checksum_actual = llama_state_seq_file_checksum(
            output.payload_.data(), output.payload_.size());
        if (payload_checksum != checksum_actual) {
            LLAMA_LOG_ERROR("%s: sequence state file checksum mismatch: declared %016" PRIx64 ", actual %016" PRIx64 "\n",
                            __func__, payload_checksum, checksum_actual);
            output.clear();
            return false;
        }

        if (output.payload_.size() < sizeof(uint32_t)) {
            LLAMA_LOG_ERROR("%s: sequence state payload is too small for token count: %zu bytes\n",
                            __func__, output.payload_.size());
            output.clear();
            return false;
        }

        memcpy(&output.token_count_, output.payload_.data(), sizeof(output.token_count_));
        if (!output.valid()) {
            LLAMA_LOG_ERROR("%s: token data exceeds sequence state payload: %u\n",
                            __func__, output.token_count_);
            output.clear();
            return false;
        }
        return true;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error preparing sequence state file: %s\n", __func__, err.what());
        output.clear();
        return false;
    }
}

namespace {
struct llama_dspark_state_incompatible_error : public std::runtime_error {
    using std::runtime_error::runtime_error;
};
} // namespace

size_t llama_context::state_seq_apply_file_snapshot(
        llama_seq_id seq_id,
        const llama_state_seq_file_snapshot & snapshot,
        llama_token * tokens_out,
        size_t n_token_capacity,
        size_t * n_token_count_out) {
    if (!snapshot.valid()) {
        LLAMA_LOG_ERROR("%s: invalid prepared sequence state snapshot\n", __func__);
        return 0;
    }
    if (n_token_count_out == nullptr) {
        LLAMA_LOG_ERROR("%s: token count output pointer is null\n", __func__);
        return 0;
    }

    if (tokens_out == nullptr) {
        *n_token_count_out = snapshot.token_count_;
        return size_t(snapshot.total_size_);
    }
    if (snapshot.token_count_ > n_token_capacity) {
        LLAMA_LOG_ERROR("%s: token count in sequence state file exceeded capacity! %u > %zu\n",
                        __func__, snapshot.token_count_, n_token_capacity);
        return 0;
    }

    const size_t tokens_size  = size_t(snapshot.token_count_)*sizeof(llama_token);
    const size_t state_offset = sizeof(uint32_t) + tokens_size;
    const size_t state_size   = snapshot.payload_.size() - state_offset;

    // The complete file has now passed length, checksum, and token bounds
    // validation. state_seq_read_data() has no non-mutating parser, so a
    // checksum-valid semantic/structural failure is made coherent by clearing
    // the destination sequence after the read attempt.
    try {
        llama_io_read_host io(snapshot.payload_.data() + state_offset, state_size, { &backends, &state_io_stage_buf, &state_io_stage_buft });
        const size_t nread = state_seq_read_data(io, seq_id, 0);
        // Architectures without sequence memory legitimately serialize an
        // empty state after the token envelope. A zero-byte read is valid
        // only for that exact zero-byte payload; all partial/nonempty reads
        // still fail the equality check.
        if (nread != state_size) {
            io.discard();
            throw std::runtime_error(format("sequence state payload length mismatch: expected %zu, read %zu",
                                            state_size, nread));
        }
    } catch (const llama_dspark_state_incompatible_error & err) {
        // Rejected before memory->state_read() mutated destination state; keep destination intact.
        LLAMA_LOG_ERROR("%s: incompatible DSpark sequence state (destination left unchanged): %s\n",
                        __func__, err.what());
        return 0;
    } catch (const std::exception & err) {
        bool cleared_all = false;
        if (memory != nullptr && !memory->seq_rm(seq_id, -1, -1)) {
            // Full-sequence removal succeeds for valid sequence IDs in the
            // built-in memory implementations. Keep a coherent fallback for
            // other implementations or an invalid destination ID.
            memory->clear(true);
            cleared_all = true;
        }
        if (cparams.dspark_f_rnn != nullptr) {
            if (cleared_all && dspark_f_rnn_buf) {
                ggml_backend_buffer_clear(dspark_f_rnn_buf.get(), 0);
            } else if (seq_id >= 0 && seq_id < cparams.dspark_f_rnn->ne[1]) {
                const size_t col_bytes = cparams.dspark_f_rnn->nb[1];
                std::vector<uint8_t> zeros(col_bytes, 0);
                ggml_backend_tensor_set(cparams.dspark_f_rnn, zeros.data(), (size_t) seq_id * col_bytes, col_bytes);
            }
        }
        LLAMA_LOG_ERROR("%s: failed to restore sequence state; %s cleared: %s\n",
                        __func__, cleared_all ? "all sequence memory" : "destination sequence", err.what());
        return 0;
    }

    if (tokens_size > 0) {
        memcpy(tokens_out, snapshot.payload_.data() + sizeof(uint32_t),
               tokens_size);
    }
    // Publish caller-visible outputs only after the semantic state restore has
    // succeeded. A checksum-valid but structurally invalid state must leave
    // both the token buffer and count untouched.
    *n_token_count_out = snapshot.token_count_;
    return size_t(snapshot.total_size_);
}

size_t llama_context::state_seq_load_file(llama_seq_id seq_id, const char * filepath, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    llama_state_seq_file_snapshot snapshot;
    if (!llama_state_seq_file_snapshot_prepare(filepath, snapshot)) {
        return 0;
    }
    return state_seq_apply_file_snapshot(
        seq_id, snapshot, tokens_out, n_token_capacity, n_token_count_out);
}

size_t llama_context::state_seq_save_file(llama_seq_id seq_id, const char * filepath, const llama_token * tokens, size_t n_token_count) {
    if (n_token_count > UINT32_MAX) {
        throw std::runtime_error(format("too many tokens for sequence state file: %zu", n_token_count));
    }
    if (n_token_count > 0 && tokens == nullptr) {
        throw std::runtime_error("token input buffer is null");
    }
    if (n_token_count > (std::numeric_limits<size_t>::max() - sizeof(uint32_t))/sizeof(llama_token)) {
        throw std::runtime_error("sequence state token data size overflow");
    }

    llama_io_write_dummy size_io(false);
    const size_t state_size = state_seq_write_data(size_io, seq_id, 0);
    const size_t tokens_size = sizeof(llama_token)*n_token_count;
    if (state_size > std::numeric_limits<size_t>::max() - sizeof(uint32_t) - tokens_size) {
        throw std::runtime_error("sequence state payload size overflow");
    }

    const size_t payload_size = sizeof(uint32_t) + tokens_size + state_size;
    if (payload_size > std::numeric_limits<size_t>::max() - LLAMA_STATE_SEQ_FILE_HEADER_SIZE) {
        throw std::runtime_error("sequence state file size overflow");
    }

    std::vector<uint8_t> payload(payload_size);
    const uint32_t n_token_count_u32 = (uint32_t) n_token_count;
    memcpy(payload.data(), &n_token_count_u32, sizeof(n_token_count_u32));
    if (tokens_size > 0) {
        memcpy(payload.data() + sizeof(n_token_count_u32), tokens, tokens_size);
    }

    {
        llama_io_write_host io(payload.data() + sizeof(uint32_t) + tokens_size, state_size, { &backends, &state_io_stage_buf, &state_io_stage_buft });
        const size_t nwritten = state_seq_write_data(io, seq_id, 0);
        if (nwritten != state_size) {
            throw std::runtime_error(format("sequence state payload size changed while saving: expected %zu, wrote %zu",
                                            state_size, nwritten));
        }
    }

    const uint64_t total_size = (uint64_t) (LLAMA_STATE_SEQ_FILE_HEADER_SIZE + payload.size());
    const uint64_t checksum   = llama_state_seq_file_checksum(payload.data(), payload.size());

    std::string temp_path;
    FILE * temp_fp = llama_state_seq_open_temp_file(filepath, temp_path);
    try {
        {
            llama_file file(temp_fp);
            file.write_u32(LLAMA_STATE_SEQ_MAGIC);
            file.write_u32(LLAMA_STATE_SEQ_VERSION);
            file.write_raw(&total_size, sizeof(total_size));
            file.write_raw(&checksum, sizeof(checksum));
            file.write_raw(payload.data(), payload.size());
        }

        if (fflush(temp_fp) != 0) {
            throw std::runtime_error(format("failed to flush temporary sequence state file %s: %s",
                                            temp_path.c_str(), strerror(errno)));
        }
        if (fclose(temp_fp) != 0) {
            temp_fp = nullptr;
            throw std::runtime_error(format("failed to close temporary sequence state file %s: %s",
                                            temp_path.c_str(), strerror(errno)));
        }
        temp_fp = nullptr;

        std::error_code rename_error;
        std::filesystem::rename(std::filesystem::u8path(temp_path), std::filesystem::u8path(filepath), rename_error);
        if (rename_error) {
            throw std::runtime_error(format("failed to publish sequence state file %s: %s",
                                            filepath, rename_error.message().c_str()));
        }
    } catch (...) {
        if (temp_fp != nullptr) {
            fclose(temp_fp);
        }
        std::error_code remove_error;
        std::filesystem::remove(std::filesystem::u8path(temp_path), remove_error);
        throw;
    }

    // The destination is only replaced after the complete temporary file has
    // been flushed and closed. No fsync is issued, so this is atomic publication
    // but does not promise persistence across sudden power loss.
    return (size_t) total_size;
}

size_t llama_context::state_write_data(llama_io_write_i & io) {
    LLAMA_LOG_DEBUG("%s: writing state\n", __func__);

    // write model info
    {
        LLAMA_LOG_DEBUG("%s: - writing model info\n", __func__);

        const std::string arch_str = llm_arch_name(model.arch);
        io.write_string(arch_str);
        // TODO: add more model-specific info which should prevent loading the session file if not identical
    }

    if (cparams.dspark_f_rnn != nullptr) {
        static constexpr uint32_t DSPARK_FRNN_MAGIC = 0x4E525344u; // "DSRN"
        const uint32_t magic  = DSPARK_FRNN_MAGIC;
        const uint32_t nbytes = (uint32_t) ggml_nbytes(cparams.dspark_f_rnn);
        io.write(&magic,  sizeof(magic));
        io.write(&nbytes, sizeof(nbytes));
    }

    if (memory != nullptr) {
        LLAMA_LOG_DEBUG("%s: - writing memory module\n", __func__);
        memory->state_write(io);
    }
    if (cparams.dspark_f_rnn != nullptr) {
        io.write_tensor(cparams.dspark_f_rnn, 0, ggml_nbytes(cparams.dspark_f_rnn));
    }

    return io.n_bytes();
}

size_t llama_context::state_read_data(llama_io_read_i & io) {
    LLAMA_LOG_DEBUG("%s: reading state\n", __func__);

    // read model info
    {
        LLAMA_LOG_DEBUG("%s: - reading model info\n", __func__);

        const std::string cur_arch_str = llm_arch_name(model.arch);

        std::string arch_str;
        io.read_string(arch_str);
        if (cur_arch_str != arch_str) {
            throw std::runtime_error(format("wrong model arch: '%s' instead of '%s'", arch_str.c_str(), cur_arch_str.c_str()));
        }
        // TODO: add more info which needs to be identical but which is not verified otherwise
    }

    // Validate the DSpark state header BEFORE mutating memory or dspark_f_rnn.
    static constexpr uint32_t DSPARK_FRNN_MAGIC = 0x4E525344u; // "DSRN"
    size_t dspark_expected = 0;
    size_t dspark_stream_bytes = 0;
    if (cparams.dspark_f_rnn != nullptr) {
        dspark_expected     = ggml_nbytes(cparams.dspark_f_rnn);
        dspark_stream_bytes = io.tensors_in_stream() ? dspark_expected : 0;
        const size_t rem    = io.remaining_bytes();
        const size_t needed = sizeof(uint32_t) * 2 + dspark_stream_bytes;
        if (rem == SIZE_MAX || rem < needed) {
            throw llama_dspark_state_incompatible_error(format(
                "missing or incompatible DSpark f_rnn state header (remaining=%zu, needed=%zu)", rem, needed));
        }
        uint32_t magic  = 0;
        uint32_t nbytes = 0;
        io.read(&magic,  sizeof(magic));
        io.read(&nbytes, sizeof(nbytes));
        if (magic != DSPARK_FRNN_MAGIC || (size_t) nbytes != dspark_expected) {
            throw llama_dspark_state_incompatible_error(format(
                "invalid DSpark f_rnn state header (magic=0x%08x, size=%u, expected=%zu)",
                magic, nbytes, dspark_expected));
        }
    } else if (model.arch == LLM_ARCH_DFLASH) {
        // DSpark f_rnn payloads only exist on LLM_ARCH_DFLASH; non-DFlash architectures already
        // failed arch validation above, and DFlash's KV memory always starts with a 4-byte stream count.
        uint32_t peek_magic = 0;
        const bool peeked = (io.remaining_bytes() == SIZE_MAX && memory != nullptr)
            ? io.peek_unbounded(&peek_magic, sizeof(peek_magic))
            : io.peek(&peek_magic, sizeof(peek_magic));
        if (peeked && peek_magic == DSPARK_FRNN_MAGIC) {
            throw llama_dspark_state_incompatible_error(
                "DSpark state payload cannot be loaded into a context without DSpark f_rnn");
        }
    }

    if (cparams.dspark_f_rnn != nullptr) {
        try {
            if (memory) {
                LLAMA_LOG_DEBUG("%s: - reading memory module\n", __func__);
                memory->state_read(io);
            }
            const size_t rem = io.remaining_bytes();
            if (rem == SIZE_MAX || rem < dspark_stream_bytes) {
                throw std::runtime_error(format("truncated DSpark f_rnn tensor payload (remaining=%zu, needed=%zu)",
                                                rem, dspark_stream_bytes));
            }
            io.read_tensor(cparams.dspark_f_rnn, 0, dspark_expected);
        } catch (...) {
            io.discard();
            if (memory) {
                memory->clear(true);
            }
            if (dspark_f_rnn_buf) {
                ggml_backend_buffer_clear(dspark_f_rnn_buf.get(), 0);
            }
            throw;
        }
    } else if (memory) {
        LLAMA_LOG_DEBUG("%s: - reading memory module\n", __func__);

        memory->state_read(io);
    }

    return io.n_bytes();
}

size_t llama_context::state_seq_write_data(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    const uint32_t n_seq_domain = memory ? memory->seq_id_limit() : (cparams.kv_unified ? LLAMA_MAX_SEQ : cparams.n_seq_max);
    if (seq_id < 0 || (uint32_t) seq_id >= n_seq_domain) {
        throw llama_dspark_state_incompatible_error(format(
            "sequence id %d out of range [0, %u)", (int) seq_id, n_seq_domain));
    }
    if (cparams.dspark_f_rnn != nullptr) {
        if (seq_id < 0 || seq_id >= cparams.dspark_f_rnn->ne[1]) {
            throw llama_dspark_state_incompatible_error(format(
                "DSpark sequence id %d out of range [0, %lld)", (int) seq_id, (long long) cparams.dspark_f_rnn->ne[1]));
        }
        static constexpr uint32_t DSPARK_FRNN_MAGIC = 0x4E525344u; // "DSRN"
        const size_t col_bytes = cparams.dspark_f_rnn->nb[1];
        const uint32_t magic   = DSPARK_FRNN_MAGIC;
        const uint32_t nbytes  = (uint32_t) col_bytes;
        io.write(&magic,  sizeof(magic));
        io.write(&nbytes, sizeof(nbytes));
    }
    if (memory) {
        memory->state_write(io, seq_id, flags);
    }
    if (cparams.dspark_f_rnn != nullptr) {
        const size_t col_bytes = cparams.dspark_f_rnn->nb[1];
        io.write_tensor(cparams.dspark_f_rnn, (size_t) seq_id * col_bytes, col_bytes);
    }

    return io.n_bytes();
}

size_t llama_context::state_seq_read_data(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    const uint32_t n_seq_domain = memory ? memory->seq_id_limit() : (cparams.kv_unified ? LLAMA_MAX_SEQ : cparams.n_seq_max);
    if (seq_id < 0 || (uint32_t) seq_id >= n_seq_domain) {
        throw llama_dspark_state_incompatible_error(format(
            "sequence id %d out of range [0, %u)", (int) seq_id, n_seq_domain));
    }
    static constexpr uint32_t DSPARK_FRNN_MAGIC = 0x4E525344u; // "DSRN"
    size_t col_bytes = 0;
    size_t tensor_stream_bytes = 0;
    if (cparams.dspark_f_rnn != nullptr) {
        if (seq_id < 0 || seq_id >= cparams.dspark_f_rnn->ne[1]) {
            throw llama_dspark_state_incompatible_error(format(
                "DSpark sequence id %d out of range [0, %lld)", (int) seq_id, (long long) cparams.dspark_f_rnn->ne[1]));
        }
        // Validate the tagged DSpark header BEFORE calling memory->state_read() so an
        // incompatible/legacy checkpoint is rejected atomically without mutating destination state.
        col_bytes           = cparams.dspark_f_rnn->nb[1];
        tensor_stream_bytes = io.tensors_in_stream() ? col_bytes : 0;
        const size_t rem    = io.remaining_bytes();
        const size_t needed = sizeof(uint32_t) * 2 + tensor_stream_bytes;
        if (rem == SIZE_MAX || rem < needed) {
            throw llama_dspark_state_incompatible_error(format(
                "missing or incompatible DSpark seq f_rnn state header (remaining=%zu, needed=%zu)", rem, needed));
        }
        uint32_t magic  = 0;
        uint32_t nbytes = 0;
        io.read(&magic,  sizeof(magic));
        io.read(&nbytes, sizeof(nbytes));
        if (magic != DSPARK_FRNN_MAGIC || (size_t) nbytes != col_bytes) {
            throw llama_dspark_state_incompatible_error(format(
                "invalid DSpark seq f_rnn state header (magic=0x%08x, size=%u, expected=%zu)",
                magic, nbytes, col_bytes));
        }
    } else {
        uint32_t peek_magic = 0;
        if (io.peek(&peek_magic, sizeof(peek_magic)) && peek_magic == DSPARK_FRNN_MAGIC) {
            throw llama_dspark_state_incompatible_error(
                "DSpark sequence state payload cannot be loaded into a context without DSpark f_rnn");
        }
    }
    if (cparams.dspark_f_rnn != nullptr) {
        try {
            if (memory) {
                memory->state_read(io, seq_id, flags);
            }
            const size_t rem = io.remaining_bytes();
            if (rem == SIZE_MAX || rem < tensor_stream_bytes) {
                throw std::runtime_error(format("truncated DSpark seq f_rnn tensor payload (remaining=%zu, needed=%zu)",
                                                rem, tensor_stream_bytes));
            }
            io.read_tensor(cparams.dspark_f_rnn, (size_t) seq_id * col_bytes, col_bytes);
        } catch (...) {
            io.discard();
            bool cleared_all = false;
            if (memory != nullptr && !memory->seq_rm(seq_id, -1, -1)) {
                memory->clear(true);
                cleared_all = true;
            }
            if (cleared_all && dspark_f_rnn_buf) {
                ggml_backend_buffer_clear(dspark_f_rnn_buf.get(), 0);
            } else {
                std::vector<uint8_t> zeros(col_bytes, 0);
                ggml_backend_tensor_set(cparams.dspark_f_rnn, zeros.data(), (size_t) seq_id * col_bytes, col_bytes);
            }
            throw;
        }
    } else if (memory) {
        memory->state_read(io, seq_id, flags);
    }

    return io.n_bytes();
}

//
// perf
//

llama_perf_context_data llama_context::perf_get_data() const {
    llama_perf_context_data data = {};

    data.t_start_ms  = 1e-3 * t_start_us;
    data.t_load_ms   = 1e-3 * t_load_us;
    data.t_p_eval_ms = 1e-3 * t_p_eval_us;
    data.t_eval_ms   = 1e-3 * t_eval_us;
    data.n_p_eval    = std::max(1, n_p_eval);
    data.n_eval      = std::max(1, n_eval);
    data.n_reused    = std::max(0, n_reused);

    return data;
}

void llama_context::perf_reset() {
    t_start_us  = ggml_time_us();
    t_eval_us   = n_eval = 0;
    t_p_eval_us = n_p_eval = 0;
    n_reused    = 0;
}

llama_memory_breakdown llama_context::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, llama_memory_breakdown_data> ret;
    for (const auto & [buft, size] : model.memory_breakdown()) {
        ret[buft].model += size;
    }
    if (cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
        // Fixed draft-only bytes: the fit pass strips duplicate model weights
        // from shared-model probes, so these must not be charged as model bytes.
        const size_t size = llama_mtp_exl3_draft_vocab_bytes(model);
        if (size) {
            auto & mb = ret[ggml_backend_buffer_get_type(model.output->buffer)];
            mb.context += size;
            mb.context_fixed += size;
        }
    }
    if (memory) {
        for (const auto & [buft, size] : memory->memory_breakdown()) {
            ret[buft].context += size;
        }
        for (const auto & [buft, size] : memory->memory_breakdown_fixed()) {
            ret[buft].context_fixed += size;
        }
        for (const auto & [buft, size] : memory->memory_breakdown_vbr_managed()) {
            ret[buft].context_vbr_managed += size;
        }
        for (const auto & [buft, mb] : ret) {
            GGML_UNUSED(buft);
            GGML_ASSERT(mb.context_fixed <= mb.context);
            GGML_ASSERT(mb.context_vbr_managed <= mb.context);
        }
    }
    const auto add_compute = [&ret](
            ggml_backend_buffer_type_t buft, size_t size) {
        if (!ggml_backend_buft_is_meta(buft)) {
            ret[buft].compute += size;
            return;
        }
        // A Meta scheduler buffer mirrors its workspace allocation on every
        // child backend. The outer size is therefore a per-device value.
        const size_t n = ggml_backend_meta_buft_n_bufts(buft);
        for (size_t i = 0; i < n; ++i) {
            ret[ggml_backend_meta_buft_simple_buft(buft, i)].compute += size;
        }
    };
    if (model.hparams.no_alloc) {
        for (size_t i = 0; i < backends.size(); ++i) {
            ggml_backend_t             backend = backends[i].get();
            ggml_backend_buffer_type_t buft    = ggml_backend_sched_get_buffer_type(sched.get(), backend);
            // The reservation estimate is also per child: Meta allocates this
            // workspace size on every GPU, even though no buffers exist yet.
            add_compute(buft, backend_buf_exp_size[i]);
        }
    } else {
        for (const auto & backend_ptr : backends) {
            ggml_backend_t             backend = backend_ptr.get();
            ggml_backend_buffer_type_t buft    = ggml_backend_sched_get_buffer_type(sched.get(), backend);
            add_compute(buft, ggml_backend_sched_get_buffer_size(sched.get(), backend));
        }
    }
    return ret;
}

llama_live_memory_breakdown llama_context::live_memory_breakdown() const {
    llama_live_memory_breakdown ret;

    if (memory) {
        const uint64_t n_planes = uint64_t(cparams.n_rs_seq) + 1;

        const auto add_attention = [&ret](
                const std::map<ggml_backend_buffer_type_t, size_t> & breakdown) {
            for (const auto & [buft, size] : breakdown) {
                ret[buft].attention += size;
            }
        };

        const auto add_recurrent = [&ret, n_planes](
                const std::map<ggml_backend_buffer_type_t, size_t> & breakdown) {
            for (const auto & [buft, recurrent_total] : breakdown) {
                auto & row = ret[buft];
                // The recurrent tensors allocate one equal-width row plane for live state
                // plus n_rs_seq rollback planes. Assign any backend alignment remainder to
                // rollback so the two leaves sum to the measured resident allocation.
                const size_t live = recurrent_total / n_planes;
                row.recurrent          += live;
                row.recurrent_rollback += recurrent_total - live;
            }
        };

        // Walk each physical allocation once. Hybrid memory's aggregate breakdown is the sum
        // of these same two children, while its fixed breakdown walks the recurrent child a
        // second time. Reading the children directly preserves that exact partition without
        // the duplicate walk or subtraction-based classification.
        if (auto * hybrid_idx = dynamic_cast<llama_memory_hybrid_idx *>(memory.get())) {
            add_attention(hybrid_idx->get_mem_attn()->memory_breakdown());
            if (hybrid_idx->get_mem_idx() != nullptr) {
                add_attention(hybrid_idx->get_mem_idx()->memory_breakdown());
            }
            add_recurrent(hybrid_idx->get_mem_recr()->memory_breakdown());
        } else if (auto * hybrid = dynamic_cast<llama_memory_hybrid *>(memory.get())) {
            add_attention(hybrid->get_mem_attn()->memory_breakdown());
            add_recurrent(hybrid->get_mem_recr()->memory_breakdown());
        } else if (auto * hybrid_iswa =
                       dynamic_cast<llama_memory_hybrid_iswa *>(memory.get())) {
            add_attention(hybrid_iswa->get_mem_attn()->memory_breakdown());
            add_recurrent(hybrid_iswa->get_mem_recr()->memory_breakdown());
        } else if (auto * recurrent =
                       dynamic_cast<llama_memory_recurrent *>(memory.get())) {
            add_recurrent(recurrent->memory_breakdown());
        } else {
            add_attention(memory->memory_breakdown());
            if (!memory->memory_breakdown_fixed().empty()) {
                throw std::runtime_error(
                    "unclassified fixed context allocation in live memory breakdown");
            }
        }
    }

    return ret;
}

void llama_context::vbr_import_accounting_observed() noexcept {
    if (!memory) {
        return;
    }
    std::vector<llama_memory_tree_child> tree;
    if (!llama_memory_tree_collect(memory.get(), tree)) {
        return;
    }
    for (const auto & child : tree) {
        if (child.attention != nullptr) {
            child.attention->vbr_import_accounting_observed();
        }
    }
}

//
// training
//

static void llama_set_param(struct ggml_tensor * tensor, llama_opt_param_filter param_filter, void * userdata) {
    if (!tensor || tensor->type != GGML_TYPE_F32) {
        return;
    }
    if (!param_filter(tensor, userdata)) {
        return;
    }
    if (strcmp(tensor->name, "token_embd.weight") == 0) {
        return; // FIXME
    }
    if (strcmp(tensor->name, "rope_freqs.weight") == 0) {
        return; // FIXME
    }
    ggml_set_param(tensor);
}

void llama_context::opt_init(struct llama_model * model, struct llama_opt_params lopt_params) {
    GGML_ASSERT(!opt_ctx);
    model->hparams.n_ctx_train = lopt_params.n_ctx_train > 0 ? lopt_params.n_ctx_train : n_ctx();
    const uint32_t n_batch     = std::min(this->n_batch(),  model->hparams.n_ctx_train);
    const uint32_t n_ubatch    = std::min(this->n_ubatch(), n_batch);
    GGML_ASSERT(model->hparams.n_ctx_train % n_batch  == 0);
    GGML_ASSERT(n_batch                    % n_ubatch == 0);

    if (cparams.flash_attn) {
        LLAMA_LOG_INFO("%s: disabling flash attention, FLASH_ATTN_EXT has no backward pass\n", __func__);
        cparams.flash_attn = false;
        // Rebuild the scheduler before ggml_opt retains its pointer.
        sched_need_reserve = true;
        sched_reserve();
    }

    // gradients cannot flow through the KV cache, so the attention reads the K and V of the current ubatch directly
    if (n_ubatch == cparams.n_ctx) {
        cparams.training = true;
    } else {
        LLAMA_LOG_WARN("%s: n_ubatch (%u) != n_ctx (%u), the K and V projections will not receive gradients\n", __func__, n_ubatch, cparams.n_ctx);
    }

    // the training graph is different, need to reserve again
    sched_need_reserve = true;
    sched_reserve();

    ggml_opt_params opt_params = ggml_opt_default_params(sched.get(), GGML_OPT_LOSS_TYPE_CROSS_ENTROPY);
    opt_params.opt_period      = n_batch / n_ubatch;
    opt_params.get_opt_pars    = lopt_params.get_opt_pars;
    opt_params.get_opt_pars_ud = lopt_params.get_opt_pars_ud;
    opt_params.optimizer       = lopt_params.optimizer_type;
    opt_ctx = ggml_opt_init(opt_params);

    llama_opt_param_filter param_filter = lopt_params.param_filter;
    void * param_filter_ud              = lopt_params.param_filter_ud;

  //llama_set_param(model->tok_embd,        param_filter, param_filter_ud); // FIXME
    llama_set_param(model->type_embd,       param_filter, param_filter_ud);
    llama_set_param(model->pos_embd,        param_filter, param_filter_ud);
    llama_set_param(model->tok_norm,        param_filter, param_filter_ud);
    llama_set_param(model->tok_norm_b,      param_filter, param_filter_ud);
    llama_set_param(model->output_norm,     param_filter, param_filter_ud);
    llama_set_param(model->output_norm_b,   param_filter, param_filter_ud);
    llama_set_param(model->output,          param_filter, param_filter_ud);
    llama_set_param(model->output_b,        param_filter, param_filter_ud);
    llama_set_param(model->output_norm_enc, param_filter, param_filter_ud);
    llama_set_param(model->cls,             param_filter, param_filter_ud);
    llama_set_param(model->cls_b,           param_filter, param_filter_ud);
    llama_set_param(model->cls_out,         param_filter, param_filter_ud);
    llama_set_param(model->cls_out_b,       param_filter, param_filter_ud);
    llama_set_param(model->cls_norm,        param_filter, param_filter_ud);

    for (struct llama_layer & layer : model->layers) {
        for (size_t i = 0; i < sizeof(layer)/sizeof(struct ggml_tensor *); ++i) {
            llama_set_param(reinterpret_cast<struct ggml_tensor **>(&layer)[i], param_filter, param_filter_ud);
        }
    }
}

void llama_context::opt_epoch_iter(
        ggml_opt_dataset_t               dataset,
        ggml_opt_result_t                result,
        const std::vector<llama_token> & tokens,
        const std::vector<llama_token> & labels_sparse,
        llama_batch                    & batch,
        ggml_opt_epoch_callback          callback,
        bool                             train,
        int64_t                          idata_in_loop,
        int64_t                          ndata_in_loop,
        int64_t                          t_loop_start) {
    GGML_ASSERT(opt_ctx);
    const uint32_t n_ctx    = llama_model_n_ctx_train(&model);
    const uint32_t n_batch  = std::min(this->n_batch(),  n_ctx);
    const uint32_t n_ubatch = std::min(this->n_ubatch(), n_batch);

    memory->clear(true);

    for (uint32_t pos_ctx = 0; pos_ctx < n_ctx; pos_ctx += n_batch) {
        batch.n_tokens = n_batch;
        for (uint32_t pos_batch = 0; pos_batch < n_batch; ++pos_batch) {
            batch.token   [pos_batch]    = tokens[pos_ctx + pos_batch];
            batch.pos     [pos_batch]    = pos_ctx + pos_batch;
            batch.n_seq_id[pos_batch]    = 1;
            batch.seq_id  [pos_batch][0] = 0;
            batch.logits  [pos_batch]    = true;
        }

        // TODO: use llama_batch_ext here
        {
            llama_batch_compat compat(this, batch);
            if (!balloc->init(*compat.batch_ext, model.vocab, true)) {
                LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
                return;
            }
        }

        const uint32_t n_tokens_all = balloc->get_n_tokens();

        n_queued_tokens += n_tokens_all;

        embd_seq.clear();

        uint32_t n_outputs_all = n_tokens_all;

        auto mctx = memory->init_batch(*balloc, cparams.n_ubatch, true);
        if (!mctx || mctx->get_status() != LLAMA_MEMORY_STATUS_SUCCESS) {
            LLAMA_LOG_ERROR("%s: could not initialize batch\n", __func__);
            break;
        }

        // reserve output buffer
        if (output_reserve(n_outputs_all) < n_outputs_all) {
            LLAMA_LOG_ERROR("%s: could not reserve space for batch with %d outputs\n", __func__, n_outputs_all);
            GGML_ABORT("TODO: handle this error");
        };

        uint32_t pos_batch = 0;
        do {
            const auto & ubatch = mctx->get_ubatch();

            n_outputs = ubatch.n_tokens;

            if (!mctx->apply()) {
                LLAMA_LOG_ERROR("%s: failed to update the memory context\n", __func__);
                break;
            }

            const int slot = graph_slot(ubatch);
            auto * res = get_gf_res_prev(slot);

            const auto gparams = graph_params(res, ubatch, mctx.get(), ctx_type_to_graph_type(cparams.ctx_type));

            // the optimizer graph is allocated outside sched, so the next decode must rebuild
            gf_res_prev_alloc[slot] = false;
            res->reset();

            auto * gf = model.build_graph(gparams);

            struct ggml_context * ctx_compute_opt;
            {
                const size_t size_gf = ggml_graph_size(gf);
                const size_t size_meta = 4*size_gf*ggml_tensor_overhead() + 2*ggml_graph_overhead_custom(size_gf, /*grads = */ true);
                struct ggml_init_params params = {
                    /*.mem_size   =*/ size_meta,
                    /*.mem_buffer =*/ nullptr,
                    /*.no_alloc   =*/ true,
                };
                ctx_compute_opt = ggml_init(params);
            }
            ggml_opt_prepare_alloc(opt_ctx, ctx_compute_opt, gf, res->get_inp_tokens(), res->get_logits());
            ggml_opt_alloc(opt_ctx, train);

            res->set_inputs(&ubatch);
            {
                struct ggml_tensor * labels = ggml_opt_labels(opt_ctx);
                GGML_ASSERT(labels->ne[1] == n_ubatch);
                ggml_set_zero(labels);
                const float onef = 1.0f;
                for (uint32_t pos_ubatch = 0; pos_ubatch < n_ubatch; ++pos_ubatch) {
                    const uint32_t ilabel = pos_ctx + pos_batch + pos_ubatch;
                    GGML_ASSERT(labels_sparse[ilabel] < labels->ne[0]);
                    ggml_backend_tensor_set(labels, &onef, (pos_ubatch*labels->ne[0] + labels_sparse[ilabel])*sizeof(float), sizeof(float));
                }
            }
            ggml_opt_eval(opt_ctx, result);
            if (callback) {
                callback(train, opt_ctx, dataset, result, idata_in_loop + (pos_ctx + pos_batch)/n_ubatch + 1, ndata_in_loop, t_loop_start);
            }
            ggml_free(ctx_compute_opt);

            pos_batch += ubatch.n_tokens;
        } while (mctx->next());
    }
}

void llama_context::opt_epoch(
        ggml_opt_dataset_t        dataset,
        ggml_opt_result_t         result_train,
        ggml_opt_result_t         result_eval,
        int64_t                   idata_split,
        ggml_opt_epoch_callback   callback_train,
        ggml_opt_epoch_callback   callback_eval) {
    const uint32_t n_ctx    = this->n_ctx();
    const uint32_t n_batch  = std::min(cparams.n_batch,  n_ctx);
    const uint32_t n_ubatch = std::min(cparams.n_ubatch, n_batch);
    const  int64_t ndata    = ggml_opt_dataset_ndata(dataset);

    GGML_ASSERT(idata_split >= 0);
    GGML_ASSERT(idata_split <= ndata);

    const uint32_t ubatch_per_ctx = n_ctx / n_ubatch;

    struct llama_batch batch = llama_batch_init(n_batch, 0, 1);
    std::vector<llama_token>        tokens(n_ctx);
    std::vector<llama_token> labels_sparse(n_ctx);

    int64_t idata = 0;

    int64_t t_loop_start = ggml_time_us();
    int64_t ndata_in_loop = idata_split*ubatch_per_ctx;
    for (; idata < idata_split; ++idata) {
        constexpr bool train = true;
        const int64_t idata_in_loop = idata*ubatch_per_ctx;

        ggml_opt_dataset_get_batch_host(dataset, tokens.data(), n_ctx*sizeof(llama_token), labels_sparse.data(), idata);
        opt_epoch_iter(dataset, result_train, tokens, labels_sparse, batch,
            callback_train, train, idata_in_loop, ndata_in_loop, t_loop_start);
    }

    t_loop_start = ggml_time_us();
    ndata_in_loop = (ndata - idata_split)*ubatch_per_ctx;
    for (; idata < ndata; ++idata) {
        constexpr bool train = false;
        const int64_t idata_in_loop = (idata - idata_split)*ubatch_per_ctx;

        ggml_opt_dataset_get_batch_host(dataset, tokens.data(), n_ctx*sizeof(llama_token), labels_sparse.data(), idata);
        opt_epoch_iter(dataset, result_eval, tokens, labels_sparse, batch,
            callback_eval, train, idata_in_loop, ndata_in_loop, t_loop_start);
    }

    llama_batch_free(batch);
}

//
// interface implementation
//

llama_context_params llama_context_default_params() {
    llama_context_params result = {
        /*.n_ctx                       =*/ 512,
        /*.n_batch                     =*/ 2048,
        /*.n_ubatch                    =*/ 512,
        /*.n_seq_max                   =*/ 1,
        /*.n_rs_seq                    =*/ 0,
        /*.layer_begin                 =*/ 0,
        /*.layer_end                   =*/ 0,
        /*.n_outputs_max               =*/ 0,
        /*.n_outputs_max_per_seq       =*/ 1,
        /*.n_threads                   =*/ GGML_DEFAULT_N_THREADS, // TODO: better default
        /*.n_threads_batch             =*/ GGML_DEFAULT_N_THREADS,
        /*.ctx_type                    =*/ LLAMA_CONTEXT_TYPE_DEFAULT,
        /*.rope_scaling_type           =*/ LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED,
        /*.pooling_type                =*/ LLAMA_POOLING_TYPE_UNSPECIFIED,
        /*.attention_type              =*/ LLAMA_ATTENTION_TYPE_UNSPECIFIED,
        /*.flash_attn_type             =*/ LLAMA_FLASH_ATTN_TYPE_AUTO,
        /*.rope_freq_base              =*/ 0.0f,
        /*.rope_freq_scale             =*/ 0.0f,
        /*.yarn_ext_factor             =*/ -1.0f,
        /*.yarn_attn_factor            =*/ -1.0f,
        /*.yarn_beta_fast              =*/ -1.0f,
        /*.yarn_beta_slow              =*/ -1.0f,
        /*.yarn_orig_ctx               =*/ 0,
        /*.defrag_thold                =*/ -1.0f,
        /*.cb_eval                     =*/ nullptr,
        /*.cb_eval_user_data           =*/ nullptr,
        /*.type_k                      =*/ GGML_TYPE_F16,
        /*.type_v                      =*/ GGML_TYPE_F16,
        /*.type_idx                    =*/ GGML_TYPE_F16,
        /*.vbr_codec                   =*/ LLAMA_VBR_CODEC_TURBO,
        /*.vbr_min_bits                =*/ 0.0,
        /*.vbr_vram_budget_bytes       =*/ 0,
        /*.vbr_growth_headroom_bytes   =*/ 0,
        /*.moe_cache_mode              =*/ LLAMA_MOE_CACHE_MODE_UNSPECIFIED,
        /*.moe_cache_budget_mib        =*/ 0,
        /*.moe_cache_expert_parallel   =*/ -1,
        /*.moe_cache_cpu_overlap       =*/ -2,
        /*.moe_cache_profile_path      =*/ nullptr,
        /*.abort_callback              =*/ nullptr,
        /*.abort_callback_data         =*/ nullptr,
        /*.embeddings                  =*/ false,
        /*.offload_kqv                 =*/ true,
        /*.no_perf                     =*/ true,
        /*.op_offload                  =*/ true,
        /*.swa_full                    =*/ true,
        /*.kv_unified                  =*/ false,
        /*.no_fused_gdn               =*/ false,
        /*.logits_all                  =*/ true,
        /*.vbr_dynamic                 =*/ false,
        /*.vbr_min_bits_explicit       =*/ false,
        /*.vbr_budget_explicit         =*/ false,
        /*.vbr_pin_k                   =*/ false,
        /*.vbr_pin_v                   =*/ false,
        /*.sampler                     =*/ nullptr,
        /*.n_sampler                   =*/ 0,
        /*.dflash_n_slots              =*/ 1,
        /*.ctx_other                   =*/ nullptr,
    };

    return result;
}

llama_context * llama_init_from_model(
                 llama_model * model,
        llama_context_params   params) {
    if (!model) {
        LLAMA_LOG_ERROR("%s: model cannot be NULL\n", __func__);
        return nullptr;
    }

    if (params.n_batch == 0 && params.n_ubatch == 0) {
        LLAMA_LOG_ERROR("%s: n_batch and n_ubatch cannot both be zero\n", __func__);
        return nullptr;
    }

    if (params.n_ctx == 0 && model->hparams.n_ctx_train == 0) {
        LLAMA_LOG_ERROR("%s: n_ctx and model->hparams.n_ctx_train cannot both be zero\n", __func__);
        return nullptr;
    }

    // Auto-enable flash attention for turbo KV cache types. Must run BEFORE the arch
    // vetoes and the quantized-V resolution below: turbo/VBR only decode inside fattn,
    // so an explicit -fa off is overridden to AUTO here and the checks below then either
    // promote it to ENABLED or reject the arch (e.g. Grok) with the honest hard error.
    {
        const bool turbo_k = ggml_is_turbo_kv_type(params.type_k);
        const bool turbo_v = ggml_is_turbo_kv_type(params.type_v);
        const bool vbr_layer_schedule = turbo_vbr_layer_schedule_enabled();
        const bool needs_device_fa = params.offload_kqv &&
            (turbo_k || turbo_v || vbr_layer_schedule || params.vbr_dynamic);
        if (needs_device_fa && params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_DISABLED) {
            LLAMA_LOG_WARN("%s: turbo/VBR KV cache requires flash attention — enabling automatically\n", __func__);
            params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
        }
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && model->arch == LLM_ARCH_GROK) {
        LLAMA_LOG_WARN("%s: flash_attn is not compatible with Grok - forcing off\n", __func__);
        params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    }

    if (model->split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO) {
            LLAMA_LOG_INFO("%s: enabling flash_attn since it is required for SPLIT_MODE_TENSOR\n", __func__);
            params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        }
        if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_ENABLED) {
            LLAMA_LOG_ERROR("%s: SPLIT_MODE_TENSOR requires flash_attn to be enabled\n", __func__);
            return nullptr;
        }
        if (ggml_is_quantized(params.type_k) || ggml_is_quantized(params.type_v)) {
            LLAMA_LOG_INFO("%s: SPLIT_MODE_TENSOR with quantized KV cache (K=%s, V=%s)\n",
                __func__, ggml_type_name(params.type_k), ggml_type_name(params.type_v));
        }
        if (model->get_split_state_ud.n_devices == 1) {
            LLAMA_LOG_WARN("%s: SPLIT_MODE_TENSOR being used for a single device is not recommended\n", __func__);
        }
    }

    const bool vbr_active = params.vbr_dynamic ||
        params.vbr_vram_budget_bytes > 0 || params.vbr_min_bits > 0.0;
    if (vbr_active &&
        params.vbr_codec != LLAMA_VBR_CODEC_TURBO &&
        params.vbr_codec != LLAMA_VBR_CODEC_CLASSIC) {
        LLAMA_LOG_ERROR("%s: invalid VBR codec %d\n", __func__, int(params.vbr_codec));
        return nullptr;
    }

    if (params.vbr_dynamic && params.vbr_codec == LLAMA_VBR_CODEC_CLASSIC) {
        // Classic live retiering is currently implemented and validated for the
        // BailingMoE3/Ling coupled cache. DSV4 retains its separate q8_0-capped
        // policy; ordinary DSA does not thread VBR into its child caches yet.
        if (!model->supports_classic_vbr()) {
            LLAMA_LOG_ERROR("%s: classic VBR currently supports BailingMoE3/Ling models only\n", __func__);
            return nullptr;
        }
        if (!llama_vbr_codec_contains(params.vbr_codec, params.type_k) ||
            !llama_vbr_codec_contains(params.vbr_codec, params.type_v)) {
            LLAMA_LOG_ERROR("%s: classic VBR entry must be f16, q8_0 or q4_0\n", __func__);
            return nullptr;
        }
    }

    if (params.vbr_dynamic && params.vbr_codec == LLAMA_VBR_CODEC_TURBO &&
            !model->supports_turbo_vbr()) {
        LLAMA_LOG_ERROR("%s: model KV geometry does not support the complete Turbo VBR ladder\n", __func__);
        return nullptr;
    }

    if (llama_model_kv_cache_types_coupled(model) && params.type_k != params.type_v) {
        LLAMA_LOG_ERROR("%s: model does not support different K (%s) and V (%s) cache types\n", __func__, ggml_type_name(params.type_k), ggml_type_name(params.type_v));
        return nullptr;
    }

    switch (params.type_idx) {
        case GGML_TYPE_F32:
        case GGML_TYPE_BF16:
        case GGML_TYPE_F16:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q4_0:
            break;
        default:
            LLAMA_LOG_ERROR("%s: unsupported indexer cache type %s (allowed: f32, f16, bf16, q8_0, q5_1, q5_0, q4_1, q4_0)\n",
                    __func__, ggml_type_name(params.type_idx));
            return nullptr;
    }

    if (ggml_is_quantized(params.type_v) && params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_ENABLED) {
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO) {
            LLAMA_LOG_INFO("%s: enabling flash_attn since it is required for quantized V cache\n", __func__);
            params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        }
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_DISABLED) {
            LLAMA_LOG_ERROR("%s: quantized V cache requires flash_attn to be enabled\n", __func__);
            return nullptr;
        }
    }

    // a turbo side zero-pads the heads of both sides to one common width, so the block must divide that width
    const bool turbo_pad = ggml_is_turbo_kv_type(params.type_k) || ggml_is_turbo_kv_type(params.type_v);
    const auto kv_head_width = [&](uint32_t il, uint32_t head) {
        return turbo_pad ? model->hparams.turbo_head_pad(il) : head;
    };

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && ggml_is_quantized(params.type_k)) {
        const uint32_t blck_size = ggml_blck_size(params.type_k);
        for (uint32_t il = 0; il < model->hparams.n_layer(); ++il) {
            if (kv_head_width(il, model->hparams.n_embd_head_k(il)) % blck_size != 0) {
                LLAMA_LOG_ERROR("%s: K cache type %s with block size %u does not divide n_embd_head_k=%u\n",
                    __func__, ggml_type_name(params.type_k), blck_size, model->hparams.n_embd_head_k(il));
                return nullptr;
            }
        }
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && ggml_is_quantized(params.type_v)) {
        const uint32_t blck_size = ggml_blck_size(params.type_v);
        for (uint32_t il = 0; il < model->hparams.n_layer(); ++il) {
            if (kv_head_width(il, model->hparams.n_embd_head_v(il)) % blck_size != 0) {
                LLAMA_LOG_ERROR("%s: V cache type %s with block size %u does not divide n_embd_head_v=%u\n",
                    __func__, ggml_type_name(params.type_v), blck_size, model->hparams.n_embd_head_v(il));
                return nullptr;
            }
        }
    }

    if (params.pooling_type != LLAMA_POOLING_TYPE_UNSPECIFIED &&
        params.pooling_type != model->hparams.pooling_type) {
        //user-specified pooling-type is different from the model default
        LLAMA_LOG_WARN("%s: model default pooling_type is [%d], but [%d] was specified\n", __func__,
                       model->hparams.pooling_type, params.pooling_type);
    }

    if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP && !llama_model_has_mtp(model)) {
        LLAMA_LOG_WARN("%s: context type MTP requested but model doesn't contain MTP layers\n", __func__);
        return nullptr;
    }

    try {
        auto * ctx = new llama_context(*model, params);
        const auto & cparams = ctx->get_cparams();

        if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_YARN && cparams.rope_freq_scale != model->hparams.rope_freq_scale_train) {
            LLAMA_LOG_INFO("%s: custom YaRN scaling detected, re-adjusting n_ctx_train(%u)...\n", __func__, model->hparams.n_ctx_train);
            model->hparams.n_ctx_train = cparams.n_ctx_orig_yarn / cparams.rope_freq_scale;
            LLAMA_LOG_INFO("%s: n_ctx_train adjusted to %u\n", __func__, model->hparams.n_ctx_train);
        }

        // co-tenancy: every planned alloc landed — a held demand (if any) flips to
        // phase=satisfied; the claim lives until the first real decode (claim-complete)
        llama_vram_demand_satisfied();
        return ctx;
    } catch (const llama_exception & err) {
        // expected during memory fitting (e.g. Gemma4Assistant/EAGLE3 ctx_other not yet set) — warn, don't error
        LLAMA_LOG_WARN("%s: failed to initialize the context: %s\n", __func__, err.what());
        llama_vram_demand_abandon();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: failed to initialize the context: %s\n", __func__, err.what());
        llama_vram_demand_abandon();
    }

    return nullptr;
}

// deprecated
llama_context * llama_new_context_with_model(
                 llama_model * model,
        llama_context_params   params) {
    return llama_init_from_model(model, params);
}

void llama_free(llama_context * ctx) {
    delete ctx;
}

uint32_t llama_n_ctx(const llama_context * ctx) {
    return ctx->n_ctx();
}

uint32_t llama_n_ctx_seq(const llama_context * ctx) {
    return ctx->n_ctx_seq();
}

uint32_t llama_n_batch(const llama_context * ctx) {
    return ctx->n_batch();
}

uint32_t llama_n_ubatch(const llama_context * ctx) {
    return ctx->n_ubatch();
}

uint32_t llama_n_seq_max(const llama_context * ctx) {
    return ctx->n_seq_max();
}

uint32_t llama_n_rs_seq(const llama_context * ctx) {
    return ctx->get_cparams().n_rs_seq;
}

const llama_model * llama_get_model(const llama_context * ctx) {
    return &ctx->get_model();
}

enum llama_pooling_type llama_pooling_type(const llama_context * ctx) {
    return ctx->pooling_type();
}

void llama_attach_threadpool(
            llama_context * ctx,
        ggml_threadpool_t   threadpool,
        ggml_threadpool_t   threadpool_batch) {
    ctx->attach_threadpool(threadpool, threadpool_batch);
}

void llama_detach_threadpool(llama_context * ctx) {
    ctx->detach_threadpool();
}

void llama_set_n_threads(llama_context * ctx, int32_t n_threads, int32_t n_threads_batch) {
    ctx->set_n_threads(n_threads, n_threads_batch);
}

int32_t llama_n_threads(llama_context * ctx) {
    return ctx->n_threads();
}

int32_t llama_n_threads_batch(llama_context * ctx) {
    return ctx->n_threads_batch();
}

void llama_set_abort_callback(llama_context * ctx, bool (*abort_callback)(void * data), void * abort_callback_data) {
    ctx->set_abort_callback(abort_callback, abort_callback_data);
}

void llama_set_embeddings(llama_context * ctx, bool embeddings) {
    ctx->set_embeddings(embeddings);
}

void llama_set_causal_attn(llama_context * ctx, bool causal_attn) {
    ctx->set_causal_attn(causal_attn);
}

bool llama_get_causal_attn(const llama_context * ctx) {
    return ctx->get_causal_attn();
}

void llama_set_warmup(llama_context * ctx, bool warmup) {
    ctx->set_warmup(warmup);
}

void llama_synchronize(llama_context * ctx) {
    ctx->synchronize();
}

float * llama_get_logits(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_logits();
}

float * llama_get_logits_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    float * res = nullptr;

    res = ctx->get_sampled_logits_ith(i);

    if (!res) {
        res = ctx->get_logits_ith(i);
    }

    return res;
}

int32_t * llama_get_logits_argmax(llama_context * ctx) {
    ctx->synchronize();
    return ctx->get_logits_argmax();
}

int32_t llama_get_logits_argmax_n(llama_context * ctx) {
    return ctx->get_logits_argmax_n();
}

int32_t llama_get_logits_argmax_k(llama_context * ctx) {
    return ctx->get_logits_argmax_k();
}

float * llama_get_logits_argmax_probs(llama_context * ctx) {
    ctx->synchronize();
    return ctx->get_logits_argmax_probs();
}

bool llama_get_logits_argmax_gpu(llama_context * ctx) {
    return ctx->get_logits_argmax_gpu();
}

bool llama_get_dflash_proposal(
        llama_context * ctx,
        llama_dflash_proposal_view * view) {
    if (!ctx || !view) {
        return false;
    }
    ctx->synchronize();
    return ctx->get_dflash_proposal(
            &view->candidate_ids, &view->q_rows,
            &view->top_k, &view->n_steps, &view->n_blocks);
}

void llama_set_dflash_proposal_uniforms(
        llama_context * ctx,
        llama_seq_id seq_id,
        const float * values,
        int32_t n) {
    if (!ctx || seq_id < 0 || !values || n <= 0) {
        return;
    }
    ctx->set_dflash_proposal_uniforms(seq_id, values, n);
}

void llama_prefetch_tokens(
        llama_context * ctx,
        llama_seq_id seq_id,
        llama_pos pos,
        const llama_token * tokens,
        int32_t n_tokens) {
    static const bool enabled = !getenv("LLAMA_PREFETCH_HINT") || atoi(getenv("LLAMA_PREFETCH_HINT")) != 0;
    if (!enabled || !ctx || seq_id < 0 || seq_id >= LLAMA_MAX_SEQ || pos < 0 || !tokens || n_tokens <= 0) {
        return;
    }
    std::vector<llama_token>    token(tokens, tokens + n_tokens);
    std::vector<llama_pos>      positions(n_tokens);
    std::vector<int32_t>        n_seq_id(n_tokens, 1);
    std::vector<llama_seq_id *> seq_ids(n_tokens, &seq_id);
    for (int32_t i = 0; i < n_tokens; ++i) {
        positions[i] = pos + i;
    }
    llama_ubatch ub = {};
    ub.b_equal_seqs = 1;
    ub.n_tokens     = n_tokens;
    ub.n_seq_tokens = n_tokens;
    ub.n_seqs       = 1;
    ub.n_seqs_unq   = 1;
    ub.n_pos        = 1;
    ub.token        = token.data();
    ub.pos          = positions.data();
    ub.n_seq_id     = n_seq_id.data();
    ub.seq_id       = seq_ids.data();
    ub.seq_id_unq   = &seq_id;
    ctx->get_model().prefetch_tokens(ub, ctx->get_memory());
}

float * llama_get_embeddings(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_embeddings();
}

float * llama_get_embeddings_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_embeddings_ith(i);
}

float * llama_get_embeddings_seq(llama_context * ctx, llama_seq_id seq_id) {
    ctx->synchronize();

    return ctx->get_embeddings_seq(seq_id);
}

void llama_set_embeddings_nextn(llama_context * ctx, bool value, bool masked) {
    ctx->set_embeddings_nextn(value, masked);
}

void llama_set_embeddings_layer_inp(llama_context * ctx, uint32_t lid, bool value) {
    ctx->set_embeddings_layer_inp(lid, value);
}

void llama_set_nextn_layer_offset(llama_context * ctx, int32_t offset) {
    ctx->set_nextn_layer_offset(offset);
}

bool llama_set_mtp_draft_chain(llama_context * ctx, bool enable) {
    return ctx->set_mtp_draft_chain(enable);
}

void llama_set_mtp_draft_chain_prob(llama_context * ctx, bool need_prob) {
    ctx->set_mtp_draft_chain_prob(need_prob);
}

void llama_mtp_draft_chain_seed(llama_context * ctx, llama_token token, const float * h) {
    ctx->mtp_draft_chain_seed(token, h);
}

bool llama_mtp_draft_chain_seed_from_carry(llama_context * ctx, llama_seq_id seq_id, llama_token token) {
    return ctx ? ctx->mtp_draft_chain_seed_from_carry(seq_id, token) : false;
}

bool llama_mtp_preload_h_feed(llama_context * ctx_dft, llama_context * ctx_tgt,
        llama_seq_id seq_id, const float * host_row0, int32_t stage_row0, int32_t n_stage_rows) {
    return ctx_dft ? ctx_dft->mtp_preload_h_feed(ctx_tgt, seq_id, host_row0, stage_row0, n_stage_rows) : false;
}

void llama_mtp_set_h_feed_preloaded(llama_context * ctx_dft, bool enable) {
    if (ctx_dft) {
        ctx_dft->set_mtp_h_feed_preloaded(enable);
    }
}

bool llama_mtp_carry_from_feed(llama_context * ctx_dft, llama_seq_id seq_id, int32_t feed_row) {
    return ctx_dft ? ctx_dft->mtp_carry_from_feed(seq_id, feed_row) : false;
}

bool llama_mtp_feed_row_to_host(llama_context * ctx_dft, int32_t feed_row, float * dst) {
    return ctx_dft ? ctx_dft->mtp_feed_row_to_host(feed_row, dst) : false;
}

void llama_mtp_draft_chain_record(llama_context * ctx, int32_t i) {
    ctx->mtp_draft_chain_record(i);
}

const llama_token * llama_mtp_draft_chain_tokens(llama_context * ctx, const float ** probs) {
    return ctx->mtp_draft_chain_tokens(probs);
}

llama_memory_t llama_get_memory(const struct llama_context * ctx) {
    if (!ctx) {
        return nullptr;
    }

    return ctx->get_memory();
}

bool llama_memory_has_shared_cells(llama_memory_t mem) {
    return mem != nullptr && mem->get_has_shared_cells();
}

float * llama_get_embeddings_nextn(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_embeddings_nextn();
}

float * llama_get_embeddings_nextn_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_embeddings_nextn_ith(i);
}

float * llama_get_embeddings_layer_inp(llama_context * ctx, uint32_t lid) {
    ctx->synchronize();

    return ctx->get_embeddings_layer_inp(lid);
}

float * llama_get_layer_hidden(llama_context * ctx, int slot) {
    ctx->synchronize();
    return ctx->get_layer_hidden(slot);
}

int64_t llama_get_layer_hidden_n_tokens(llama_context * ctx, int slot) {
    return ctx->get_layer_hidden_n_tokens(slot);
}

int64_t llama_get_layer_hidden_n_embd(llama_context * ctx, int slot) {
    return ctx->get_layer_hidden_n_embd(slot);
}

int32_t llama_get_n_layer_hiddens(llama_context * ctx) {
    return ctx->get_n_layer_hiddens();
}

void llama_set_dflash_capture(llama_context * ctx, const int32_t * layer_ids, int32_t n_layers) {
    ctx->set_dflash_capture(layer_ids, n_layers);
}

void llama_set_dflash_sample_temp(llama_context * ctx, float temp) {
    ctx->set_dflash_sample_temp(temp);
}

void llama_set_dflash_topk(llama_context * ctx, int k) {
    ctx->set_dflash_topk(k);
}

void llama_set_dflash_argmax(llama_context * ctx, bool enable) {
    ctx->set_dflash_argmax(enable);
}

void llama_set_dflash_fused_inject(llama_context * ctx, bool enable) {
    ctx->set_dflash_fused_inject(enable);
}

void * llama_dflash_draft_stage_init(llama_context * ctx, llama_context * ctx_dft, const int32_t * layer_ids, int32_t n_layers, int64_t n_embd_enc, int32_t n_carry_rows) {
    return (void *) ctx->dflash_draft_stage_init(ctx_dft, layer_ids, n_layers, n_embd_enc, n_carry_rows);
}

int32_t llama_dflash_draft_stage_valid_n(llama_context * ctx) {
    return ctx->dflash_draft_stage_valid_n();
}

bool llama_mtp_h_stage_init(llama_context * ctx_tgt, llama_context * ctx_dft) {
    return ctx_tgt ? ctx_tgt->mtp_h_stage_init(ctx_dft) : false;
}

int32_t llama_mtp_h_stage_valid_n(const llama_context * ctx_tgt) {
    return ctx_tgt ? ctx_tgt->mtp_h_stage_valid_n() : 0;
}

bool llama_mtp_set_h_feed(llama_context * ctx_dft, llama_context * ctx_tgt,
        const llama_mtp_h_override * overrides, int32_t n_overrides) {
    return ctx_dft ? ctx_dft->set_mtp_h_feed(ctx_tgt, overrides, n_overrides) : false;
}

bool llama_mtp_carry_from_stage(llama_context * ctx_dft, llama_context * ctx_tgt,
        llama_seq_id seq_id, int32_t stage_row) {
    return ctx_dft ? ctx_dft->mtp_carry_from_stage(ctx_tgt, seq_id, stage_row) : false;
}

bool llama_mtp_carry_to_host(llama_context * ctx_dft, llama_seq_id seq_id, float * dst) {
    return ctx_dft ? ctx_dft->mtp_carry_to_host(seq_id, dst) : false;
}

void llama_set_dflash_inject_stage(llama_context * ctx, void * stage) {
    ctx->set_dflash_inject_stage((ggml_tensor *) stage);
}

void llama_set_dflash_inject_rows(llama_context * ctx, const int32_t * rows, int32_t n) {
    ctx->set_dflash_inject_rows(rows, n);
}

void * llama_dflash_draft_stage_carry_tensor(llama_context * ctx) {
    return (void *) ctx->dflash_draft_stage_carry_tensor();
}

bool llama_dflash_draft_stage_carry(llama_context * ctx, int32_t src_row0, int32_t n_rows, int32_t dst_row0) {
    return ctx->dflash_draft_stage_carry(src_row0, n_rows, dst_row0);
}

bool llama_dflash_draft_stage_carry_on(llama_context * ctx, llama_context * ctx_dft, int32_t src_row0, int32_t n_rows, int32_t dst_row0) {
    return ctx->dflash_draft_stage_carry(src_row0, n_rows, dst_row0, ctx_dft);
}

void llama_dflash_draft_stage_defer_carry(llama_context * ctx, llama_context * ctx_dft, int32_t src_row0, int32_t n_rows, int32_t dst_row0) {
    ctx->dflash_draft_stage_defer_carry(ctx_dft, src_row0, n_rows, dst_row0);
}

bool llama_dflash_draft_stage_consume_deferred(llama_context * ctx) {
    return ctx->dflash_draft_stage_consume_deferred();
}

void llama_set_dflash_oneg_inject(llama_context * ctx, void * carry, int32_t n_inject) {
    ctx->set_dflash_oneg_inject((ggml_tensor *) carry, n_inject);
}

void llama_dspark_f_rnn_seq_cp(llama_context * ctx, llama_seq_id seq_id_src, llama_seq_id seq_id_dst) {
    ctx->dspark_f_rnn_seq_cp(seq_id_src, seq_id_dst);
}

void llama_set_dflash_n_slots(llama_context * ctx, int n) {
    ctx->set_dflash_n_slots(n);
}

void llama_set_dflash_block_size(llama_context * ctx, int n) {
    ctx->set_dflash_block_size(n);
}

void llama_set_dflash_n_emit(llama_context * ctx, int n) {
    ctx->set_dflash_n_emit(n);
}

void llama_set_tape_recording(llama_context * ctx, bool enable) {
    ctx->set_tape_recording(enable);
}


void llama_set_force_split_seq(llama_context * ctx, bool force) {
    auto * mem = llama_get_memory(ctx);
    if (mem) {
        mem->set_force_split_seq(force);
    }
}

void llama_dflash_allocate_slots(llama_context * ctx, int n_slots) {
    ctx->allocate_tape_gpu(n_slots, LLAMA_DFLASH_MAX_VERIFY_TOKENS);
}

void llama_dflash_set_active_slot(llama_context * ctx, int slot_idx) {
    ctx->set_active_dflash_slot(slot_idx);
}

bool llama_dflash_tape_replay_available(llama_context * ctx) {
    return ctx->tape_replay_available();
}


bool llama_tape_replay(llama_context * ctx, llama_seq_id seq_id, int n_accepted) {
    return ctx->tape_replay(seq_id, n_accepted);
}

bool llama_tape_replay_sync(llama_context * ctx) {
    return ctx->tape_replay_sync();
}

bool llama_dflash_rollback(llama_context * ctx, llama_seq_id seq_id, llama_seq_id seq_backup, int n_past_before, int n_accepted) {
    return ctx->dflash_rollback(seq_id, seq_backup, n_past_before, n_accepted);
}

bool llama_dflash_prepare_branch(llama_context * ctx, llama_seq_id seq_id, llama_seq_id seq_backup, int depth) {
    return ctx->dflash_prepare_branch(seq_id, seq_backup, depth);
}

void llama_set_cross_data(llama_context * ctx, const float * data, int64_t n_embd, int64_t n_tokens) {
    ctx->set_cross_data(data, n_embd, n_tokens);
}

void llama_set_cross_data_seq(llama_context * ctx, llama_seq_id seq_id, const float * data, int64_t n_embd, int64_t n_tokens) {
    ctx->set_cross_data_seq(seq_id, data, n_embd, n_tokens);
}

// --- DFlash GPU cross-attention ring ---

struct dflash_cross_ring_handle {
    void * gpu_ring;
    void   (*fn_free)(void *);
    void   (*fn_write)(void *, int, int, const float *, int, int);
    const float * (*fn_interleave)(void *, int, int, int);
    void   (*fn_set_tensor)(void *, const void *, size_t, size_t);
    void   (*fn_write_d2d)(void *, int, int, const void *, int, int);
    void   (*fn_read)(void *, int, int, float *, int, int);
};

void * llama_context::init_cross_ring_gpu(int n_layers, int n_embd, int ring_size) {
    // find CUDA backend registry
    ggml_backend_reg_t cuda_reg = nullptr;
    if (ggml_backend_t gpu_backend = find_gpu_backend()) {
        cuda_reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(gpu_backend));
    }
    if (!cuda_reg) return nullptr;

    // resolve all function pointers
    using alloc_fn_t      = void * (*)(int, int, int);
    using free_fn_t       = void   (*)(void *);
    using write_fn_t      = void   (*)(void *, int, int, const float *, int, int);
    using interleave_fn_t = const float * (*)(void *, int, int, int);
    using set_tensor_fn_t = void   (*)(void *, const void *, size_t, size_t);

    auto fn_alloc      = (alloc_fn_t)      ggml_backend_reg_get_proc_address(cuda_reg, "dflash_cross_ring_gpu_alloc");
    auto fn_free       = (free_fn_t)       ggml_backend_reg_get_proc_address(cuda_reg, "dflash_cross_ring_gpu_free");
    auto fn_write      = (write_fn_t)      ggml_backend_reg_get_proc_address(cuda_reg, "dflash_cross_ring_gpu_write");
    auto fn_interleave = (interleave_fn_t) ggml_backend_reg_get_proc_address(cuda_reg, "dflash_cross_ring_gpu_interleave");
    auto fn_set_tensor = (set_tensor_fn_t) ggml_backend_reg_get_proc_address(cuda_reg, "dflash_cross_ring_gpu_set_tensor");

    using write_d2d_fn_t = void (*)(void *, int, int, const void *, int, int);
    using read_fn_t      = void (*)(void *, int, int, float *, int, int);
    auto fn_write_d2d = (write_d2d_fn_t) ggml_backend_reg_get_proc_address(cuda_reg, "dflash_cross_ring_gpu_write_d2d");
    auto fn_read      = (read_fn_t)      ggml_backend_reg_get_proc_address(cuda_reg, "dflash_cross_ring_gpu_read");

    if (!fn_alloc || !fn_free || !fn_write || !fn_interleave || !fn_set_tensor) {
        return nullptr;
    }

    void * gpu_ring = fn_alloc(n_layers, n_embd, ring_size);
    if (!gpu_ring) return nullptr;

    auto * handle = new dflash_cross_ring_handle();
    handle->gpu_ring      = gpu_ring;
    handle->fn_free       = fn_free;
    handle->fn_write      = fn_write;
    handle->fn_interleave = fn_interleave;
    handle->fn_set_tensor = fn_set_tensor;
    handle->fn_write_d2d  = fn_write_d2d;  // optional: null on backends without the proc
    handle->fn_read       = fn_read;
    return handle;
}

void * llama_dflash_cross_ring_gpu_init(llama_context * ctx, int n_layers, int n_embd, int ring_size) {
    return ctx->init_cross_ring_gpu(n_layers, n_embd, ring_size);
}

void llama_dflash_set_capture_stage_enabled(llama_context * ctx, bool enabled) {
    ctx->set_capture_stage_enabled(enabled);
}

int32_t llama_dflash_capture_stage_get(llama_context * ctx, int32_t layer_idx, const void ** data) {
    return ctx->dflash_capture_stage_get(layer_idx, data);
}

void llama_dflash_cross_ring_gpu_free(void * handle) {
    if (!handle) return;
    auto * h = (dflash_cross_ring_handle *)handle;
    h->fn_free(h->gpu_ring);
    delete h;
}

void llama_dflash_cross_ring_gpu_write(void * handle, int layer, int ring_pos, const float * data, int n_tokens, int n_embd) {
    if (!handle) return;
    auto * h = (dflash_cross_ring_handle *)handle;
    h->fn_write(h->gpu_ring, layer, ring_pos, data, n_tokens, n_embd);
}

bool llama_dflash_cross_ring_gpu_write_d2d(void * handle, int layer, int ring_pos, const void * dev_src, int n_tokens, int n_embd) {
    if (!handle) return false;
    auto * h = (dflash_cross_ring_handle *)handle;
    if (!h->fn_write_d2d) return false;
    h->fn_write_d2d(h->gpu_ring, layer, ring_pos, dev_src, n_tokens, n_embd);
    return true;
}

bool llama_dflash_cross_ring_gpu_read(void * handle, int layer, int ring_pos, float * host_dst, int n_tokens, int n_embd) {
    if (!handle) return false;
    auto * h = (dflash_cross_ring_handle *)handle;
    if (!h->fn_read) return false;
    h->fn_read(h->gpu_ring, layer, ring_pos, host_dst, n_tokens, n_embd);
    return true;
}

void llama_dflash_cross_ring_gpu_set_cross(
        llama_context * ctx, void * handle, llama_seq_id seq_id,
        int ring_write_pos, int ring_filled,
        int n_layers, int n_embd, int ctx_window) {
    if (!handle || !ctx) return;
    auto * h = (dflash_cross_ring_handle *)handle;

    const float * d_staging = h->fn_interleave(h->gpu_ring, ring_write_pos, ring_filled, ctx_window);
    if (!d_staging) return;

    int cross_len = ring_filled < ctx_window ? ring_filled : ctx_window;
    ctx->set_cross_data_gpu(seq_id, d_staging, cross_len, n_layers, n_embd, h->fn_set_tensor);
}

// --- DFlash projected cross-KV cache ---

struct llama_dflash_crosskv_handle {
    void * cache = nullptr;
    void (*fn_free)(void *) = nullptr;
    void (*fn_write)(void *, int, int, int, const void *, int) = nullptr;
    void (*fn_read)(void *, int, int, int, int, void *, size_t) = nullptr;
    void (*fn_sync)(void) = nullptr;
    int     ring_size = 0;
    int     n_layer = 0;
    int64_t k_row = 0;
    int64_t v_row = 0;
};

void * llama_context::crosskv_init(void * ring_handle, int ring_size) {
    if (!ring_handle || ring_size <= 0) {
        return nullptr;
    }
    // the aux projection graph replicates the qwen dflash-draft compute chain —
    // other drafter archs (gemma4 grafts) keep the legacy full-recompute path
    if (model.arch != LLM_ARCH_DFLASH_DRAFT) {
        return nullptr;
    }

    ggml_backend_t backend = find_gpu_backend();
    if (!backend) {
        return nullptr;
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
    if (!reg) {
        return nullptr;
    }

    using alloc_fn_t = void * (*)(int, int64_t, int64_t, int, int);
    using free_fn_t  = void   (*)(void *);
    using write_fn_t = void   (*)(void *, int, int, int, const void *, int);
    using read_fn_t  = void   (*)(void *, int, int, int, int, void *, size_t);
    using sync_fn_t  = void   (*)(void);

    auto fn_alloc = (alloc_fn_t) ggml_backend_reg_get_proc_address(reg, "dflash_crosskv_alloc");
    auto fn_free  = (free_fn_t)  ggml_backend_reg_get_proc_address(reg, "dflash_crosskv_free");
    auto fn_write = (write_fn_t) ggml_backend_reg_get_proc_address(reg, "dflash_crosskv_write");
    auto fn_read  = (read_fn_t)  ggml_backend_reg_get_proc_address(reg, "dflash_crosskv_read_window");
    auto fn_sync  = (sync_fn_t)  ggml_backend_reg_get_proc_address(reg, "dflash_crosskv_sync");
    if (!fn_alloc || !fn_free || !fn_write || !fn_read || !fn_sync) {
        return nullptr;
    }

    // the aux graph computes on `backend` directly — every weight it reads must be
    // resident on a buffer that backend can consume (rules out host/other-GPU splits)
    const auto & hparams = model.hparams;
    const int n_layer = hparams.n_layer();
    std::vector<ggml_tensor *> weights = { model.dflash_fc, model.dflash_hidden_norm };
    for (int il = 0; il < n_layer; ++il) {
        weights.push_back(model.layers[il].wk);
        weights.push_back(model.layers[il].wv);
        weights.push_back(model.layers[il].attn_k_norm);
    }
    for (ggml_tensor * w : weights) {
        if (!w || !w->buffer || !ggml_backend_supports_buft(backend, ggml_backend_buffer_get_type(w->buffer))) {
            return nullptr;
        }
    }

    const int64_t k_row = hparams.n_embd_k_gqa();
    const int64_t v_row = hparams.n_embd_v_gqa();

    // lossy storage experiment (back-port 2): GGML_DFLASH_CROSSKV_QUANT=q8_0|1
    // stores the cached projections as q8_0 blocks. OFF by default — it changes
    // drafter inputs, so acceptance must be re-measured whenever it is enabled.
    int quant = 0;
    if (const char * eq = getenv("GGML_DFLASH_CROSSKV_QUANT")) {
        if (strcmp(eq, "q8_0") == 0 || atoi(eq) == 1) {
            quant = 1;
        }
    }

    void * cache = fn_alloc(n_layer, k_row, v_row, ring_size, quant);
    if (!cache) {
        return nullptr;
    }

    auto * h = new llama_dflash_crosskv_handle();
    h->cache     = cache;
    h->fn_free   = fn_free;
    h->fn_write  = fn_write;
    h->fn_read   = fn_read;
    h->fn_sync   = fn_sync;
    h->ring_size = ring_size;
    h->n_layer   = n_layer;
    h->k_row     = k_row;
    h->v_row     = v_row;

    if (!crosskv_proj) {
        crosskv_proj = new dflash_crosskv_proj();
        crosskv_proj->backend = backend;
    }
    return h;
}

// Build (or fetch) the fixed-width aux projection graph. Ops replicate the main
// drafter graph's cross chain exactly (build_lora_mm == plain mul_mat with no
// adapters loaded, build_norm == rms_norm+mul) so cached projections match the
// full-recompute values up to matmul batch-width numerics.
static dflash_crosskv_proj::graph_slot * crosskv_get_graph(
        dflash_crosskv_proj * proj, const llama_model & model, int width) {
    auto it = proj->graphs.find(width);
    if (it != proj->graphs.end()) {
        return it->second.gf ? &it->second : nullptr;
    }

    auto & g = proj->graphs[width]; // default slot doubles as a failure marker

    const auto & hparams = model.hparams;
    const int     n_layer = hparams.n_layer();
    const int64_t n_feat  = hparams.dflash_n_target_features;
    const float   eps     = hparams.f_norm_rms_eps;

    const size_t mem = ggml_tensor_overhead()*(size_t)(16 + 8*n_layer) + ggml_graph_overhead();
    ggml_init_params ip = { mem, nullptr, true };
    g.ctx = ggml_init(ip);
    if (!g.ctx) {
        return nullptr;
    }

    ggml_tensor * in_x = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, n_feat, width);
    ggml_set_input(in_x);

    ggml_tensor * fused = ggml_mul_mat(g.ctx, model.dflash_fc, in_x);
    fused = ggml_rms_norm(g.ctx, fused, eps);
    fused = ggml_mul(g.ctx, fused, model.dflash_hidden_norm);

    g.gf = ggml_new_graph_custom(g.ctx, GGML_DEFAULT_GRAPH_SIZE, false);

    for (int il = 0; il < n_layer; ++il) {
        const int64_t head_dim  = hparams.n_embd_head_k(il);
        const int64_t n_head_kv = hparams.n_head_kv(il);

        ggml_tensor * k = ggml_mul_mat(g.ctx, model.layers[il].wk, fused);
        k = ggml_reshape_3d(g.ctx, k, head_dim, n_head_kv, width);
        k = ggml_rms_norm(g.ctx, k, eps);
        k = ggml_mul(g.ctx, k, model.layers[il].attn_k_norm);
        ggml_set_output(k);

        ggml_tensor * v = ggml_mul_mat(g.ctx, model.layers[il].wv, fused);
        ggml_set_output(v);

        ggml_build_forward_expand(g.gf, k);
        ggml_build_forward_expand(g.gf, v);
        g.out_k.push_back(k);
        g.out_v.push_back(v);
    }

    g.in_x   = in_x;
    g.galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(proj->backend));
    if (!g.galloc || !ggml_gallocr_alloc_graph(g.galloc, g.gf)) {
        g.gf = nullptr;
        return nullptr;
    }
    return &g;
}

bool llama_context::crosskv_project(void * handle, void * ring_handle, int end_slot, int n_new) {
    auto * h  = (llama_dflash_crosskv_handle *) handle;
    auto * rh = (dflash_cross_ring_handle *) ring_handle;
    if (!h || !rh || !crosskv_proj || n_new <= 0 || n_new > h->ring_size) {
        return false;
    }

    const int64_t n_feat = model.hparams.dflash_n_target_features;
    const int rs = h->ring_size;

    int remaining = n_new;
    int pos = ((end_slot - n_new) % rs + rs) % rs;

    while (remaining > 0) {
        const int chunk = std::min(remaining, 512);
        // width bucket: min 32 keeps the matmuls on the same batched kernel family
        // (MMQ / cuBLAS) the full-recompute path uses, never the small-batch mmvq/mmf
        int width = 32;
        while (width < chunk) width <<= 1;

        auto * g = crosskv_get_graph(crosskv_proj, model, width);
        if (!g) {
            return false;
        }

        // interleave exactly the [pos, pos+chunk) ring span into the staging buffer
        const float * d_x = rh->fn_interleave(rh->gpu_ring, (pos + chunk) % rs, chunk, rs);
        if (!d_x) {
            return false;
        }
        rh->fn_set_tensor(g->in_x->data, d_x, 0, (size_t) chunk * n_feat * sizeof(float));
        // ring copies run on a different stream than backend compute — fence them
        // (also fences the previous iteration's cache scatters before out_* reuse)
        h->fn_sync();

        if (ggml_backend_graph_compute(crosskv_proj->backend, g->gf) != GGML_STATUS_SUCCESS) {
            return false;
        }

        // compute is host-synchronous: scatters below see finished outputs
        for (int il = 0; il < h->n_layer; ++il) {
            h->fn_write(h->cache, il, 0, pos, g->out_k[il]->data, chunk);
            h->fn_write(h->cache, il, 1, pos, g->out_v[il]->data, chunk);
        }

        pos = (pos + chunk) % rs;
        remaining -= chunk;
    }
    return true;
}

void llama_context::crosskv_set_cross(void * handle, llama_seq_id seq_id, int end_slot, int n_real) {
    auto * h = (llama_dflash_crosskv_handle *) handle;
    if (!h) {
        return;
    }

    const int64_t max_ctx = dflash_max_cross_ctx();
    const int64_t capped  = (max_ctx > 0 && n_real > max_ctx) ? max_ctx : n_real;
    const int64_t bucket  = cross_bucket(capped);

    if (cross.n_enc != bucket &&
        (!is_dflash_drafter_arch(model.arch) ||
         bucket > dflash_cross_reserved_bucket)) {
        sched_need_reserve = true;
    }
    cross.n_embd     = model.hparams.dflash_n_target_features;
    cross.n_enc      = bucket;
    cross.n_enc_real = n_real;
    cross.v_embd_gpu = nullptr;

    const int rs = h->ring_size;
    cross.ckv.active         = true;
    cross.ckv.n_layer        = h->n_layer;
    cross.ckv.k_row          = h->k_row;
    cross.ckv.v_row          = h->v_row;
    cross.ckv.ring_size      = rs;
    cross.ckv.read_start     = ((end_slot - n_real) % rs + rs) % rs;
    cross.ckv.n_real         = n_real;
    cross.ckv.cache          = h->cache;
    cross.ckv.fn_read_window = h->fn_read;

    GGML_UNUSED(seq_id); // single-slot only; the per-call set fully owns the state
}

void * llama_dflash_crosskv_init(llama_context * ctx, void * ring_handle, int ring_size) {
    return ctx->crosskv_init(ring_handle, ring_size);
}

void llama_dflash_crosskv_free(void * handle) {
    if (!handle) return;
    auto * h = (llama_dflash_crosskv_handle *) handle;
    h->fn_free(h->cache);
    delete h;
}

bool llama_dflash_crosskv_project(llama_context * ctx, void * handle, void * ring_handle, int end_slot, int n_new) {
    return ctx->crosskv_project(handle, ring_handle, end_slot, n_new);
}

void llama_dflash_crosskv_set_cross(llama_context * ctx, void * handle, llama_seq_id seq_id, int end_slot, int n_real) {
    ctx->crosskv_set_cross(handle, seq_id, end_slot, n_real);
}

void llama_set_tree_mask(llama_context * ctx, const uint8_t * visibility, int n_tree_tokens) {
    ctx->set_tree_mask(visibility, n_tree_tokens);
}

void llama_clear_tree_mask(llama_context * ctx) {
    ctx->clear_tree_mask();
}

void llama_set_tree_parent_ids(llama_context * ctx, const int32_t * parents, int n_tokens) {
    ctx->set_tree_parent_ids(parents, n_tokens);
}

void llama_clear_tree_parent_ids(llama_context * ctx) {
    ctx->clear_tree_parent_ids();
}

void llama_allocate_tree_buffers(llama_context * ctx, int max_tree_tokens) {
    ctx->allocate_tree_buffers(max_tree_tokens);
}

void llama_tree_rollback(llama_context * ctx, int commit_n, const int32_t * parents, int n_seq0) {
    ctx->set_tree_seq0_count(n_seq0);
    ctx->tree_rollback(commit_n, parents);
}

bool llama_set_sampler(llama_context * ctx, llama_seq_id seq_id, llama_sampler * smpl) {
    return ctx->set_sampler(seq_id, smpl);
}

llama_token llama_get_sampled_token_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_token_ith(i);
}

float * llama_get_sampled_probs_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_probs_ith(i);
}

float * llama_get_sampled_logits_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_logits_ith(i);
}

llama_token * llama_get_sampled_candidates_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return const_cast<llama_token *>(ctx->get_sampled_candidates_ith(i));
}

uint32_t llama_get_sampled_candidates_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_candidates_count(i));
}

uint32_t llama_get_sampled_logits_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_logits_count(i));
}

uint32_t llama_get_sampled_probs_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_probs_count(i));
}

struct ggml_cgraph * llama_graph_reserve(
        struct llama_context * ctx,
        uint32_t n_tokens,
        uint32_t n_seqs,
        uint32_t n_outputs) {
    if (!ctx) {
        LLAMA_LOG_ERROR("%s: context is null\n", __func__);
        return nullptr;
    }
    auto memory = ctx->get_memory();
    llama_memory_context_ptr mctx;
    if (memory) {
        mctx = memory->init_full();
        if (!mctx || mctx->get_status() != LLAMA_MEMORY_STATUS_SUCCESS) {
            LLAMA_LOG_ERROR("%s: failed to initialize full memory context\n", __func__);
            return nullptr;
        }
    }
    return ctx->graph_reserve(n_tokens, n_seqs, n_outputs, mctx.get());
}

// llama adapter API

int32_t llama_set_adapters_lora(
            llama_context * ctx,
            llama_adapter_lora ** adapters,
            size_t n_adapters,
            float * scales) {
    if (adapters == nullptr || scales == nullptr) {
        GGML_ASSERT(n_adapters == 0 && "invalid llama_set_adapters_lora call");
    }

    return ctx->set_adapters_lora(adapters, n_adapters, scales) ? 0 : -1;
}

int32_t llama_set_adapter_cvec(
        llama_context * ctx,
          const float * data,
               size_t   len,
              int32_t   n_embd,
              int32_t   il_start,
              int32_t   il_end) {
    bool res = ctx->set_adapter_cvec(data, len, n_embd, il_start, il_end);

    return res ? 0 : -1;
}

int32_t llama_set_adapter_cvec_ex(
        llama_context * ctx,
          const float * data,
               size_t   len,
              int32_t   n_embd,
              int32_t   n_dir,
              int32_t   il_start,
              int32_t   il_end,
   enum llama_cvec_mode mode,
                  float scale) {
    bool res = ctx->set_adapter_cvec_ex(data, len, n_embd, n_dir, il_start, il_end, mode, scale);

    return res ? 0 : -1;
}

ggml_backend_sched_eval_callback llama_get_eval_callback(const llama_context * ctx, void ** user_data) {
    if (user_data) {
        *user_data = ctx ? ctx->get_cparams().cb_eval_user_data : nullptr;
    }
    return ctx ? ctx->get_cparams().cb_eval : nullptr;
}

void llama_set_eval_callback(
        llama_context * ctx,
        ggml_backend_sched_eval_callback cb_eval,
        void * user_data) {
    if (ctx) {
        ctx->set_eval_callback(cb_eval, user_data);
    }
}

//
// memory
//

void llama_memory_clear(llama_memory_t mem, bool data) {
    if (!mem) {
        return;
    }

    mem->clear(data);
}

void llama_memory_breathe(llama_memory_t mem) {
    if (!mem) {
        return;
    }

    mem->breathe();
}

bool llama_memory_can_seq_rm_partial(llama_memory_t mem) {
    return mem && mem->can_seq_rm_partial();
}

void llama_vram_plan_hint(const char * device_id, uint64_t bytes) {
    llama_vram_plan_hint_set(device_id, bytes);
}

void llama_vram_load_begin(bool application_owned_completion) {
    llama_vram_load_begin_internal(application_owned_completion);
}

void llama_vram_load_end(bool success) {
    llama_vram_load_end_internal(success);
}

void llama_vram_plan_aux(const char * device_id, uint64_t bytes) {
    llama_vram_plan_aux_add_internal(device_id, bytes);
}

void llama_vram_load_complete(void) {
    llama_vram_demand_complete();
}

void llama_vram_mark_serviced(void) {
    llama_vram_marker_set_serviced(true);
}

llama_vram_cotenancy_state llama_vram_cotenancy(const llama_context * ctx) {
    llama_vram_cotenancy_state st = {};
    if (ctx != nullptr) {
        llama_memory_t mem = const_cast<llama_context *>(ctx)->get_memory();
        if (mem != nullptr) {
            mem->vbr_cotenancy_accum(st.grant_decrement, st.grants_active,
                                     st.shed_offer, st.grant_pending);
        }
    }
    return st;
}

bool llama_memory_seq_rm(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1) {
    if (!mem) {
        return true;
    }

    return mem->seq_rm(seq_id, p0, p1);
}

bool llama_memory_seq_rm_attn(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1) {
    if (!mem) {
        return true;
    }

    return mem->seq_rm_attn(seq_id, p0, p1);
}

bool llama_memory_seq_rm_transient(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1) {
    return mem == nullptr || mem->seq_rm_transient(seq_id, p0, p1);
}

bool llama_memory_seq_rm_attn_transient(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1) {
    return mem == nullptr || mem->seq_rm_attn_transient(seq_id, p0, p1);
}

void llama_memory_seq_cp(
        llama_memory_t mem,
          llama_seq_id seq_id_src,
          llama_seq_id seq_id_dst,
             llama_pos p0,
             llama_pos p1) {
    if (!mem) {
        return;
    }

    mem->seq_cp(seq_id_src, seq_id_dst, p0, p1);
}

bool llama_memory_try_seq_cp(
        llama_memory_t mem,
          llama_seq_id seq_id_src,
          llama_seq_id seq_id_dst,
             llama_pos p0,
             llama_pos p1) {
    if (!mem) {
        return false;
    }

    return mem->try_seq_cp(seq_id_src, seq_id_dst, p0, p1);
}

bool llama_memory_try_seq_cp_transient(
        llama_memory_t mem,
          llama_seq_id seq_id_src,
          llama_seq_id seq_id_dst,
             llama_pos p0,
             llama_pos p1) {
    return mem != nullptr && mem->try_seq_cp_transient(seq_id_src, seq_id_dst, p0, p1);
}

bool llama_memory_try_share_attn_prefix(
        llama_memory_t mem,
          llama_seq_id seq_id_src,
          llama_seq_id seq_id_dst,
             llama_pos n_tokens) {
    return mem != nullptr && mem->try_share_attn_prefix(seq_id_src, seq_id_dst, n_tokens);
}

bool llama_memory_can_share_attn_prefix(
        llama_memory_t mem,
          llama_seq_id seq_id_src,
          llama_seq_id seq_id_dst,
             llama_pos n_tokens) {
    return mem != nullptr && mem->can_share_attn_prefix(seq_id_src, seq_id_dst, n_tokens);
}

void llama_memory_seq_keep(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return;
    }

    mem->seq_keep(seq_id);
}

void llama_memory_seq_add(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1,
             llama_pos delta) {
    if (!mem) {
        return;
    }

    mem->seq_add(seq_id, p0, p1, delta);
}

void llama_memory_seq_div(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1,
                   int d) {
    if (!mem) {
        return;
    }

    mem->seq_div(seq_id, p0, p1, d);
}

llama_pos llama_memory_seq_pos_min(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return -1;
    }

    return mem->seq_pos_min(seq_id);
}

llama_pos llama_memory_seq_pos_max(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return -1;
    }

    return mem->seq_pos_max(seq_id);
}

bool llama_memory_can_shift(llama_memory_t mem) {
    if (!mem) {
        return false;
    }

    return mem->get_can_shift();
}

double llama_memory_kv_bpv(llama_memory_t mem) {
    if (!mem) {
        return -1.0;
    }

    return mem->kv_bpv();
}

struct llama_memory_vbr_state_data llama_memory_vbr_state(llama_memory_t mem, llama_seq_id seq_id, uint32_t n_tokens_extra) {
    if (!mem) {
        return {};
    }

    return mem->memory_vbr_state_v2(seq_id, n_tokens_extra).state;
}

struct llama_memory_vbr_state_data_v2 llama_memory_vbr_state_v2(
        llama_memory_t mem, llama_seq_id seq_id, uint32_t n_tokens_extra) {
    if (!mem) {
        return {};
    }

    return mem->memory_vbr_state_v2(seq_id, n_tokens_extra);
}

uint64_t llama_memory_vbr_retier_freeze_begin(
        llama_memory_t mem, const char * owner) {
    if (!mem || !mem->vbr_operation_armed()) {
        return 0;
    }

    vbr_operation_binding binding = {};
    binding.kind        = vbr_operation_kind::retier_freeze;
    binding.child_phase = vbr_operation_phase::root;
    const vbr_operation_id operation_id =
        vbr_operation_registry_begin(binding);
    if (!operation_id) {
        LLAMA_LOG_ERROR("VBR_OPERATION event=reject reason=allocator_or_registry_exhausted owner=%s\n",
                owner != nullptr ? owner : "-");
        return 0;
    }
    if (!mem->vbr_retier_freeze_begin(owner, operation_id)) {
        const bool ended = vbr_operation_registry_end(operation_id);
        GGML_ASSERT(ended);
        LLAMA_LOG_ERROR("VBR_OPERATION event=reject reason=child_bind_failed owner=%s "
                "operation_id=%llu\n",
                owner != nullptr ? owner : "-",
                (unsigned long long) operation_id.value);
        return 0;
    }
    return operation_id.value;
}

void llama_memory_vbr_retier_freeze_end(
        llama_memory_t mem, const char * owner, uint64_t operation_id_value) {
    if (!mem || operation_id_value == 0) {
        return;
    }
    const vbr_operation_id operation_id = { operation_id_value };
    GGML_ASSERT(vbr_operation_registry_is_live(operation_id));
    mem->vbr_retier_freeze_end(owner, operation_id);
    GGML_ASSERT(vbr_operation_registry_end(operation_id));
}

struct llama_memory_vbr_preflight_data llama_memory_vbr_retier_preflight(
        llama_memory_t mem, uint32_t n_tokens_extra) {
    if (!mem) {
        llama_memory_vbr_preflight_data r = {};
        r.fits = true;
        return r;
    }
    return mem->vbr_retier_preflight(n_tokens_extra);
}

double llama_vbr_floor_bits_per_token(struct llama_context * ctx, enum ggml_type entry_k, enum ggml_type entry_v, double floor_bpv) {
    llama_memory_t mem = ctx ? llama_get_memory(ctx) : nullptr;
    if (!mem) {
        return 0.0;
    }

    return mem->memory_vbr_floor_bits_per_token(entry_k, entry_v, floor_bpv);
}

double llama_vbr_entry_bits_per_token(struct llama_context * ctx, enum ggml_type entry_k, enum ggml_type entry_v) {
    llama_memory_t mem = ctx ? llama_get_memory(ctx) : nullptr;
    if (!mem) {
        return 0.0;
    }

    return mem->memory_vbr_entry_bits_per_token(entry_k, entry_v);
}

double llama_vbr_scratch_bytes_per_token(struct llama_context * ctx, enum ggml_type entry_k, enum ggml_type entry_v, double floor_bpv) {
    llama_memory_t mem = ctx ? llama_get_memory(ctx) : nullptr;
    if (!mem) {
        return 0.0;
    }

    return mem->memory_vbr_scratch_bytes_per_token(entry_k, entry_v, floor_bpv);
}

static llama_memory_recurrent * get_recurrent_mem(llama_memory_t mem) {
    if (auto * h = dynamic_cast<llama_memory_hybrid *>(mem))      return h->get_mem_recr();
    if (auto * h = dynamic_cast<llama_memory_hybrid_iswa *>(mem)) return h->get_mem_recr();
    return dynamic_cast<llama_memory_recurrent *>(mem);
}

bool llama_memory_recurrent_expand(llama_memory_t mem, uint32_t new_n_seq_max) {
    if (!mem) return false;
    auto * recr = get_recurrent_mem(mem);
    return recr ? recr->expand(new_n_seq_max) : true;
}

bool llama_memory_recurrent_shrink(llama_memory_t mem, uint32_t new_n_seq_max) {
    if (!mem) return false;
    auto * recr = get_recurrent_mem(mem);
    return recr ? recr->shrink(new_n_seq_max) : true;
}

// llama state API

// deprecated
size_t llama_get_state_size(llama_context * ctx) {
    return llama_state_get_size(ctx);
}

// deprecated
size_t llama_copy_state_data(llama_context * ctx, uint8_t * dst) {
    return llama_state_get_data(ctx, dst, -1);
}

// deprecated
size_t llama_set_state_data(llama_context * ctx, const uint8_t * src) {
    return llama_state_set_data(ctx, src, -1);
}

// deprecated
bool llama_load_session_file(llama_context * ctx, const char * path_session, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    return llama_state_load_file(ctx, path_session, tokens_out, n_token_capacity, n_token_count_out);
}

// deprecated
bool llama_save_session_file(llama_context * ctx, const char * path_session, const llama_token * tokens, size_t n_token_count) {
    return llama_state_save_file(ctx, path_session, tokens, n_token_count);
}

// Returns the *actual* size of the state.
// Intended to be used when saving to state to a buffer.
size_t llama_state_get_size(llama_context * ctx) {
    return ctx->state_get_size();
}

size_t llama_state_get_data(llama_context * ctx, uint8_t * dst, size_t size) {
    ctx->synchronize();

    return ctx->state_get_data(dst, size);
}

// Sets the state reading from the specified source address
size_t llama_state_set_data(llama_context * ctx, const uint8_t * src, size_t size) {
    ctx->synchronize();

    return ctx->state_set_data(src, size);
}

bool llama_state_load_file(llama_context * ctx, const char * path_session, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    ctx->synchronize();

    try {
        return ctx->state_load_file(path_session, tokens_out, n_token_capacity, n_token_count_out);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading session file: %s\n", __func__, err.what());
        return false;
    }
}

bool llama_state_save_file(llama_context * ctx, const char * path_session, const llama_token * tokens, size_t n_token_count) {
    ctx->synchronize();

    try {
        return ctx->state_save_file(path_session, tokens, n_token_count);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving session file: %s\n", __func__, err.what());
        return false;
    }
}

size_t llama_state_seq_get_size(llama_context * ctx, llama_seq_id seq_id) {
    return llama_state_seq_get_size_ext(ctx, seq_id, 0);
}

size_t llama_state_seq_get_data(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id) {
    return llama_state_seq_get_data_ext(ctx, dst, size, seq_id, 0);
}

size_t llama_state_seq_set_data(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id) {
    return llama_state_seq_set_data_ext(ctx, src, size, seq_id, 0);
}

size_t llama_state_seq_get_size_ext(llama_context * ctx, llama_seq_id seq_id, llama_state_seq_flags flags) {
    return ctx->state_seq_get_size(seq_id, flags);
}

size_t llama_state_seq_get_data_ext(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags) {
    ctx->synchronize();

    return ctx->state_seq_get_data(seq_id, dst, size, flags);
}
size_t llama_state_seq_set_data_ext(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags) {
    ctx->synchronize();

    return ctx->state_seq_set_data(seq_id, src, size, flags);
}

size_t llama_state_seq_get_size_range(llama_context * ctx, llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    return ctx->state_seq_get_data_range(seq_id, nullptr, 0, p0, p1);
}

size_t llama_state_seq_get_data_range(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    if (dst == nullptr) {
        return 0;
    }

    ctx->synchronize();

    return ctx->state_seq_get_data_range(seq_id, dst, size, p0, p1);
}

size_t llama_state_seq_append_data(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos p_limit) {
    ctx->synchronize();

    return ctx->state_seq_append_data(seq_id, src, size, p0, p1, p_limit);
}

size_t llama_state_seq_save_file(llama_context * ctx, const char * filepath, llama_seq_id seq_id, const llama_token * tokens, size_t n_token_count) {
    ctx->synchronize();

    try {
        return ctx->state_seq_save_file(seq_id, filepath, tokens, n_token_count);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving sequence state file: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_state_seq_load_file(llama_context * ctx, const char * filepath, llama_seq_id dest_seq_id, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    ctx->synchronize();

    try {
        return ctx->state_seq_load_file(dest_seq_id, filepath, tokens_out, n_token_capacity, n_token_count_out);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading sequence state file: %s\n", __func__, err.what());
        return 0;
    }
}

// Both public APIs enter the same decode/state owner. Legacy callers keep
// borrowing their original arrays; extended batches materialize metadata once.
int llama_context::encode(const llama_batch_ext & batch_inp) {
    if ((batch_inp.n_embd > 0 && batch_inp.n_embd != model.hparams.n_embd_inp_enc()) ||
            batch_inp.n_vocab != (llama_token) model.vocab.n_tokens() ||
            batch_inp.n_pos_per_embd != model.hparams.n_pos_per_embd() ||
            batch_inp.tokens.size() > cparams.n_batch) {
        LLAMA_LOG_ERROR("%s: incompatible extended batch\n", __func__);
        return -1;
    }
    llama_batch batch = {};
    return batch_inp.get_batch(batch, true) ? encode(batch, &batch_inp) : -1;
}

int llama_context::decode(const llama_batch_ext & batch_inp) {
    if (!memory) {
        return encode(batch_inp);
    }
    const size_t n_embd = cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP ? model.hparams.n_embd_out() :
        cparams.dflash_fused_inject ? model.hparams.n_embd_inp_enc() : model.hparams.n_embd_inp();
    if ((batch_inp.n_embd > 0 && batch_inp.n_embd != n_embd) ||
            batch_inp.n_vocab != (llama_token) model.vocab.n_tokens() ||
            batch_inp.n_pos_per_embd != model.hparams.n_pos_per_embd() ||
            batch_inp.tokens.size() > cparams.n_batch) {
        LLAMA_LOG_ERROR("%s: incompatible extended batch\n", __func__);
        return -1;
    }
    llama_batch batch = {};
    return batch_inp.get_batch(batch, true) ? decode(batch, &batch_inp) : -1;
}

///

int32_t llama_encode(
        llama_context * ctx,
          llama_batch   batch) {
    const int ret = ctx->encode(batch);
    if (ret != 0) {
        LLAMA_LOG_ERROR("%s: failed to encode, ret = %d\n", __func__, ret);
    }

    return ret;
}

int32_t llama_decode(
        llama_context * ctx,
          llama_batch   batch) {
    const int ret = ctx->decode(batch);
    if (ret != 0 && ret != 1) {
        LLAMA_LOG_ERROR("%s: failed to decode, ret = %d\n", __func__, ret);
    }

    return ret;
}

//
// perf
//

llama_perf_context_data llama_perf_context(const llama_context * ctx) {
    llama_perf_context_data data = {};

    if (ctx == nullptr) {
        return data;
    }

    data = ctx->perf_get_data();

    return data;
}

int64_t llama_perf_context_graph_builds(const llama_context * ctx) {
    return ctx ? ctx->perf_get_graph_builds() : 0;
}

void llama_perf_context_print(const llama_context * ctx) {
    const auto data = llama_perf_context(ctx);

    const double t_end_ms = 1e-3 * ggml_time_us();

    LLAMA_LOG_INFO("%s:        load time = %10.2f ms\n", __func__, data.t_load_ms);
    LLAMA_LOG_INFO("%s: prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
            __func__, data.t_p_eval_ms, data.n_p_eval, data.t_p_eval_ms / data.n_p_eval, 1e3 / data.t_p_eval_ms * data.n_p_eval);
    LLAMA_LOG_INFO("%s:        eval time = %10.2f ms / %5d runs   (%8.2f ms per token, %8.2f tokens per second)\n",
            __func__, data.t_eval_ms, data.n_eval, data.t_eval_ms / data.n_eval, 1e3 / data.t_eval_ms * data.n_eval);
    LLAMA_LOG_INFO("%s:       total time = %10.2f ms / %5d tokens\n", __func__, (t_end_ms - data.t_start_ms), (data.n_p_eval + data.n_eval));
    LLAMA_LOG_INFO("%s:    graphs reused = %10d\n", __func__, data.n_reused);
}

void llama_perf_context_reset(llama_context * ctx) {
    ctx->perf_reset();
}

//
// training
//

bool llama_opt_param_filter_all(const struct ggml_tensor * tensor, void * userdata) {
    GGML_UNUSED(tensor);
    GGML_UNUSED(userdata);
    return true;
}

void llama_opt_init(struct llama_context * ctx, struct llama_model * model, struct llama_opt_params lopt_params) {
    ctx->opt_init(model, lopt_params);
}

void llama_opt_epoch(
        struct llama_context    * ctx,
        ggml_opt_dataset_t        dataset,
        ggml_opt_result_t         result_train,
        ggml_opt_result_t         result_eval,
        int64_t                   idata_split,
        ggml_opt_epoch_callback   callback_train,
        ggml_opt_epoch_callback   callback_eval) {
    ctx->opt_epoch(
        dataset,
        result_train,
        result_eval,
        idata_split,
        callback_train,
        callback_eval);
}

int32_t llama_process(llama_context * ctx, llama_process_type type, llama_batch_ext * batch) {
    switch (type) {
        case LLAMA_PROCESS_TYPE_ENCODE: return ctx->encode(*batch);
        case LLAMA_PROCESS_TYPE_DECODE: return ctx->decode(*batch);
    }
    return -1;
}

//
// ext
//

llama_memory_breakdown llama_get_memory_breakdown(const struct llama_context * ctx) {
    return ctx->memory_breakdown();
}

llama_live_memory_breakdown llama_get_live_memory_breakdown(
        const struct llama_context * ctx) {
    return ctx ? ctx->live_memory_breakdown() : llama_live_memory_breakdown{};
}

llama_context * llama_get_ctx_other(struct llama_context * ctx) {
    return ctx->get_cparams().ctx_other;
}
