#include "models.h"
#include "llama-impl.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-recurrent.h"
#include "llama-mmap.h"

#include <algorithm>
#include <atomic>
#include <cinttypes>
#include <condition_variable>
#include <cstring>
#include <functional>
#include <mutex>
#include <system_error>
#include <thread>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#ifdef __linux__
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

// Malformed model metadata must fail as a recoverable load error, not abort the process.
static void qwen4exp_require_nonzero(const llama_model_loader & ml, llm_kv kid, uint32_t value) {
    if (value == 0) {
        throw std::runtime_error(format("%s must be greater than zero, got %u", ml.llm_kv(kid).c_str(), value));
    }
}

// get_arr() copies a short array as-is, leaving a zero tail the n-gram hash silently drops
static void qwen4exp_require_arr_len(llama_model_loader & ml, llm_kv kid, uint32_t n_min) {
    uint32_t n_arr = 0;
    ml.get_arr_n(kid, n_arr, true);
    if (n_arr < n_min) {
        throw std::runtime_error(format("%s has %u entries, but at least %u are required",
                                        ml.llm_kv(kid).c_str(), n_arr, n_min));
    }
}

void llama_model_qwen4exp::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all, false);
    ml.get_key(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, hparams.n_ff_shexp, false);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,       hparams.f_norm_rms_eps);

    ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS,    hparams.rope_sections, 4, true);

    ml.get_key(LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);

    // HC; low_rank is qwen4exp-specific, DeepSeek-V4 leaves it absent (full rank)
    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT,    hparams.dsv4_hc_mult);
    ml.get_key(LLM_KV_HYPER_CONNECTION_LOW_RANK, hparams.hc_low_rank);
    // a count of 1 has nothing to mix: transformers configuration_qwen4_exp.py:196, vLLM
    // config.py:49 and SGLang configs/qwen4_exp.py:38 all raise on hc_count <= 1
    if (hparams.dsv4_hc_mult <= 1) {
        throw std::runtime_error(format("%s must be greater than one, got %u",
                                        ml.llm_kv(LLM_KV_HYPER_CONNECTION_COUNT).c_str(), hparams.dsv4_hc_mult));
    }
    qwen4exp_require_nonzero(ml, LLM_KV_HYPER_CONNECTION_LOW_RANK, hparams.hc_low_rank);
    hparams.n_embd_out_impl = hparams.dsv4_hc_mult * hparams.n_embd;

    ml.get_key(LLM_KV_NEXTN_PREDICT_LAYERS, hparams.n_layer_nextn, false);
    if (hparams.n_layer_nextn > 1) {
        throw std::runtime_error(format(
                "qwen4exp supports at most one MTP draft block, model declares %u",
                hparams.n_layer_nextn));
    }
    ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    ml.get_key_or_arr(LLM_KV_ATTENTION_COMPRESS_RATIOS, hparams.dsv4_compress_ratios, hparams.n_layer_all, false);

    // PLE n-gram hash embeddings; if the key group is absent every field stays zero
    hparams.is_ple_impl.reset();
    hparams.ple_n_heads = 0;

    uint32_t n_ple = 0;
    ml.get_arr_n(LLM_KV_PLE_LAYERS, n_ple, false);
    if (n_ple > 0) {
        std::vector<uint32_t> ple_layers;
        ml.get_arr(LLM_KV_PLE_LAYERS, ple_layers);
        if (n_ple != 1) {
            // hparams holds one set of hash constants, so several PLE modules cannot be represented
            throw std::runtime_error(format("%s lists %u layers, but only one PLE layer is supported",
                                            ml.llm_kv(LLM_KV_PLE_LAYERS).c_str(), n_ple));
        }
        for (uint32_t il : ple_layers) {
            if (il >= hparams.n_layer_all) {
                throw std::runtime_error(format("PLE layer %u is out of range", il));
            }
            hparams.is_ple_impl.set(il);
        }

        ml.get_key(LLM_KV_PLE_NGRAM_SIZE,      hparams.ple_ngram_size);
        ml.get_key(LLM_KV_PLE_HEADS_PER_NGRAM, hparams.ple_heads_per_ngram);
        ml.get_key(LLM_KV_PLE_CONV_KERNEL,     hparams.ple_conv_kernel);
        ml.get_key(LLM_KV_PLE_EOS_TOKEN_ID,    hparams.ple_eos_token_id);
        // optional: files written before this key fall back to the EOS token
        ml.get_key(LLM_KV_PLE_IMAGE_TOKEN_ID,  hparams.ple_image_token_id, false);
        ml.get_key(LLM_KV_EMBEDDING_LENGTH_PER_LAYER, hparams.n_embd_per_layer);
        qwen4exp_require_nonzero(ml, LLM_KV_PLE_CONV_KERNEL,            hparams.ple_conv_kernel);
        qwen4exp_require_nonzero(ml, LLM_KV_EMBEDDING_LENGTH_PER_LAYER, hparams.n_embd_per_layer);

        hparams.ple_n_heads  = (hparams.ple_ngram_size - 1) * hparams.ple_heads_per_ngram;
        hparams.ple_head_dim = hparams.n_embd_per_layer;
        hparams.ple_embd_token = hparams.ple_image_token_id != 0
            ? (llama_token) hparams.ple_image_token_id
            : (llama_token) hparams.ple_eos_token_id;
        if (hparams.ple_ngram_size < 2 || hparams.ple_ngram_size > LLAMA_MAX_PLE_NGRAM) {
            throw std::runtime_error(format("PLE n-gram size %u is out of range", hparams.ple_ngram_size));
        }
        if (hparams.ple_n_heads == 0 || hparams.ple_n_heads > LLAMA_MAX_PLE_HEADS) {
            throw std::runtime_error(format("PLE head count %u is out of range", hparams.ple_n_heads));
        }

        qwen4exp_require_arr_len(ml, LLM_KV_PLE_LAYER_MULTIPLIERS, hparams.ple_ngram_size);
        qwen4exp_require_arr_len(ml, LLM_KV_PLE_HEAD_OFFSETS,      hparams.ple_n_heads);
        qwen4exp_require_arr_len(ml, LLM_KV_PLE_HEAD_VOCAB_SIZES, hparams.ple_n_heads);

        ml.get_arr(LLM_KV_PLE_LAYER_MULTIPLIERS, hparams.ple_layer_multipliers);

        // the file stores the head ranges as uint64, so read at that width and narrow to the int32 the gather uses
        std::array<uint64_t, LLAMA_MAX_PLE_HEADS> head_offsets     = {};
        std::array<uint64_t, LLAMA_MAX_PLE_HEADS> head_vocab_sizes = {};
        ml.get_arr(LLM_KV_PLE_HEAD_OFFSETS,     head_offsets);
        ml.get_arr(LLM_KV_PLE_HEAD_VOCAB_SIZES, head_vocab_sizes);
        for (uint32_t h = 0; h < hparams.ple_n_heads; ++h) {
            if (head_vocab_sizes[h] == 0 ||
                head_offsets[h]     > INT32_MAX ||
                head_vocab_sizes[h] > INT32_MAX ||
                head_offsets[h] + head_vocab_sizes[h] > INT32_MAX) {
                throw std::runtime_error(format("PLE head %u range does not fit the int32 row index", h));
            }
            hparams.ple_head_offsets[h]     = (uint32_t) head_offsets[h];
            hparams.ple_head_vocab_sizes[h] = (uint32_t) head_vocab_sizes[h];
        }
    }

    // linear attention everywhere except every full_attention_interval-th layer
    if (!ml.get_key_or_arr(LLM_KV_ATTENTION_RECURRENT_LAYERS, hparams.is_recr_impl, hparams.n_layer_all, false)) {
        uint32_t full_attn_interval = 4;
        ml.get_key(LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval, false);
        qwen4exp_require_nonzero(ml, LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval);
        for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
            hparams.is_recr_impl[i] = (i < hparams.n_layer()) && ((i + 1) % full_attn_interval != 0);
        }
    }
    // QSA pools the indexer keys of blocks of compress_ratio cells, one block size for the whole model
    hparams.indexer_kpool = 0;
    for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
        if (hparams.is_recr(il)) {
            continue; // recurrent layers do not pool index keys
        }
        const uint32_t r = hparams.dsv4_compress_ratios[il];
        if (r == 0) {
            continue;
        }
        if (hparams.indexer_kpool != 0 && r != hparams.indexer_kpool) {
            throw std::runtime_error(format("QSA layers must share one compress ratio, got %u and %u", hparams.indexer_kpool, r));
        }
        hparams.indexer_kpool = r;
    }
    if (hparams.indexer_kpool > 0 && hparams.indexer_top_k % hparams.indexer_kpool != 0) {
        throw std::runtime_error(format("QSA needs a compress ratio that divides the budget, got %u and %u",
                                        hparams.indexer_kpool, hparams.indexer_top_k));
    }
    // the reference groups the visible tokens in cache order and always keeps the tail
    hparams.indexer_kpool_row         = 2; // raw key | pooled key
    hparams.indexer_kpool_by_order    = true;
    hparams.indexer_kpool_select_tail = true;

    for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
        const uint32_t ratio = hparams.dsv4_compress_ratios[il];
        if (!hparams.is_recr(il) && (ratio == 0 || ratio > 64)) {
            throw std::runtime_error(format(
                    "%s[%u] must be in [1, 64] for attention layers, got %u",
                    ml.llm_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS).c_str(), il, ratio));
        }
    }

    // the PLE conv history is a row of the recurrent cache, which linear layers alone have
    for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
        if (hparams.is_ple(i) && !hparams.is_recr(i)) {
            throw std::runtime_error(format("PLE layer %u is not a linear attention layer", i));
        }
    }

    switch (hparams.n_layer()) {
        case 40: type = LLM_TYPE_35B_A3B; break;
        case 48: type = LLM_TYPE_A3B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_qwen4exp::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    const int64_t hc_lr  = hparams.hc_low_rank;

    // A PR-compatible standalone MTP artifact contains the trailing draft
    // block and shared embedding/head, but no target trunk or target HC head.
    const bool mtp_only = ml.load_mtp && hparams.n_layer_nextn > 0 &&
        !ml.has_tensor("blk.0.hc_attn_norm.weight");
    const int trunk_flags = mtp_only ? TENSOR_NOT_REQUIRED : 0;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, 0);

    // there is no output_norm: the final hyper-connection mixer carries it
    hc_head_norm = create_tensor(tn(LLM_TENSOR_HC_HEAD_NORM, "weight"), { n_embd, hc }, trunk_flags | TENSOR_ALLOW_RESHAPE);
    hc_head_down = create_tensor(tn(LLM_TENSOR_HC_HEAD_DOWN, "weight"), { hc_dim, hc_lr }, trunk_flags);
    hc_head_up   = create_tensor(tn(LLM_TENSOR_HC_HEAD_UP,   "weight"), { hc_lr, hc_dim }, trunk_flags);

    output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), { n_embd, n_vocab }, TENSOR_NOT_REQUIRED);
    if (output == NULL) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, TENSOR_DUPLICATED);
    }

    // flat [ple_head_dim, n_rows] gather target
    if (hparams.ple_n_heads > 0) {
        // the head ranges are what the gather indexes, so they set the minimum row count
        int64_t ple_rows = 0;
        for (uint32_t h = 0; h < hparams.ple_n_heads; ++h) {
            ple_rows = std::max(ple_rows, (int64_t) hparams.ple_head_offsets[h] + hparams.ple_head_vocab_sizes[h]);
        }

        // the converter pads the table; a model synthesised from metadata has no tensor to ask
        const std::string ple_name = tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight").str();
        ggml_type ple_type = GGML_TYPE_COUNT;
        std::array<int64_t, GGML_MAX_DIMS> ple_shape = {};
        if (ml.get_tensor_info(ple_name.c_str(), ple_type, ple_shape)) {
            if (ple_shape[1] < ple_rows) {
                throw std::runtime_error(format("%s has %" PRId64 " rows, too few for the PLE head ranges (%" PRId64 ")",
                                                ple_name.c_str(), ple_shape[1], ple_rows));
            }
            ple_rows = ple_shape[1];
        }

        per_layer_tok_embd = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight"),
                                           { hparams.ple_head_dim, ple_rows }, TENSOR_READ_LAZY);
        const int scale_flags = per_layer_tok_embd->type == GGML_TYPE_F8_E4M3 ? 0 : TENSOR_NOT_REQUIRED;
        per_layer_tok_embd_scale = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "scale"),
                                                 { 1 }, scale_flags);
        per_layer_tok_embd_bias = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "bias"),
                                                { hparams.ple_head_dim, hparams.ple_n_heads }, TENSOR_NOT_REQUIRED);

#ifdef __linux__
        // a fresh open file description, so its random-access hint does not reach the loader's
        const auto * w = ml.get_weight(ple_name.c_str());
        const char * io = getenv("LLAMA_PLE_IO");
        if (w && ml.lazy.has(per_layer_tok_embd) && ggml_get_type_traits(per_layer_tok_embd->type)->to_float &&
                !(io && strcmp(io, "mmap") == 0)) {
            const std::string path = "/proc/self/fd/" + std::to_string(ml.files.at(w->idx)->file_id());
            ple_fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
            if (ple_fd >= 0) {
                posix_fadvise(ple_fd, 0, 0, POSIX_FADV_RANDOM);
                ple_offs = w->offs;
                LLAMA_LOG_INFO("%s: %s rows are read from the file\n", __func__, ple_name.c_str());
            }
        }
#endif
    }

    // matmuls that read the same input: try the merged [a | b] weight the converter writes, else the separate ones
    auto create_merged = [&](int il, int flags, llm_tensor t_merged, llm_tensor t_a, llm_tensor t_b,
            int64_t n_in, int64_t n_a, int64_t n_b,
            ggml_tensor *& merged, ggml_tensor *& a, ggml_tensor *& b) {
        if (flags & TENSOR_SKIP) {
            const int skip = TENSOR_NOT_REQUIRED | TENSOR_SKIP;
            create_tensor(tn(t_merged, "weight", il), { n_in, n_a + n_b }, skip | TENSOR_SKIP_IF_VIRTUAL);
            create_tensor(tn(t_a,      "weight", il), { n_in, n_a },       skip);
            create_tensor(tn(t_b,      "weight", il), { n_in, n_b },       skip);
            return;
        }
        merged = create_tensor(tn(t_merged, "weight", il), { n_in, n_a + n_b }, flags | TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);
        if (!merged) {
            a = create_tensor(tn(t_a, "weight", il), { n_in, n_a }, flags);
            b = create_tensor(tn(t_b, "weight", il), { n_in, n_b }, flags);
        }
    };

    // A standalone MTP artifact contains the draft block and shared input/output
    // tensors, but none of the target trunk. Preserve layer bookkeeping while
    // allowing those trunk tensors to be absent.
    for (int il = 0; il < n_layer; ++il) {
        auto & layer = layers[il];

        const int64_t n_ff_exp   = hparams.n_ff_exp(il) ? hparams.n_ff_exp(il) : hparams.n_ff(il) / std::max<int64_t>(hparams.n_expert_used(il), 1);
        const int64_t n_ff_shexp = hparams.n_ff_shexp ? hparams.n_ff_shexp : n_ff;

        const int64_t head_k_dim = hparams.ssm_d_state;
        const int64_t head_v_dim = hparams.ssm_d_state;
        const int64_t n_k_heads  = hparams.ssm_n_group;
        const int64_t n_v_heads  = hparams.ssm_dt_rank;
        const int64_t key_dim    = head_k_dim * n_k_heads;
        const int64_t value_dim  = head_v_dim * n_v_heads;
        const int64_t conv_dim   = key_dim * 2 + value_dim;

        // two HC modules per layer: before the token mixer, before the MoE
        layer.hc_attn_norm   = create_tensor(tn(LLM_TENSOR_HC_ATTN_NORM,   "weight", il), { n_embd, hc }, trunk_flags | TENSOR_ALLOW_RESHAPE);
        layer.hc_attn_up     = create_tensor(tn(LLM_TENSOR_HC_ATTN_UP,     "weight", il), { hc_lr, hc_dim }, trunk_flags);
        create_merged(il, trunk_flags, LLM_TENSOR_HC_ATTN_DOWN_INJECT, LLM_TENSOR_HC_ATTN_DOWN, LLM_TENSOR_HC_ATTN_INJECT,
                hc_dim, hc_lr, hc, layer.hc_attn_down_inject, layer.hc_attn_down, layer.hc_attn_inject);
        layer.hc_ffn_norm    = create_tensor(tn(LLM_TENSOR_HC_FFN_NORM,    "weight", il), { n_embd, hc }, trunk_flags | TENSOR_ALLOW_RESHAPE);
        layer.hc_ffn_up      = create_tensor(tn(LLM_TENSOR_HC_FFN_UP,      "weight", il), { hc_lr, hc_dim }, trunk_flags);
        create_merged(il, trunk_flags, LLM_TENSOR_HC_FFN_DOWN_INJECT, LLM_TENSOR_HC_FFN_DOWN, LLM_TENSOR_HC_FFN_INJECT,
                hc_dim, hc_lr, hc, layer.hc_ffn_down_inject, layer.hc_ffn_down, layer.hc_ffn_inject);

        if (!hparams.is_recr(il)) {
            // full attention: wq holds [q|gate] interleaved per head
            create_tensor_qkv(layer, il, n_embd, n_embd_head_k * n_head * 2, n_embd_k_gqa, n_embd_v_gqa, trunk_flags);
            layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", il), { n_embd_head_k * n_head, n_embd }, trunk_flags);

            layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", il), { n_embd_head_k }, trunk_flags);
            layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", il), { n_embd_head_k }, trunk_flags);

            const int64_t idx_dim = hparams.indexer_head_size;
            layer.index_q_proj = create_tensor(tn(LLM_TENSOR_INDEXER_Q_PROJ, "weight", il), { n_embd, hparams.indexer_n_head * idx_dim }, trunk_flags);
            layer.index_k_proj = create_tensor(tn(LLM_TENSOR_INDEXER_K_PROJ, "weight", il), { n_embd, idx_dim }, trunk_flags);
            layer.index_q_norm = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM, "weight", il), { idx_dim }, trunk_flags);
            layer.index_k_norm = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM, "weight", il), { idx_dim }, trunk_flags);
        } else {
            create_merged(il, trunk_flags, LLM_TENSOR_ATTN_QKV_GATE, LLM_TENSOR_ATTN_QKV, LLM_TENSOR_ATTN_GATE,
                    n_embd, key_dim * 2 + value_dim, value_dim, layer.wqkv_z, layer.wqkv, layer.wqkv_gate);
            layer.ssm_conv1d = create_tensor(tn(LLM_TENSOR_SSM_CONV1D, "weight", il), { hparams.ssm_d_conv, conv_dim }, trunk_flags);
            layer.ssm_dt     = create_tensor(tn(LLM_TENSOR_SSM_DT,     "bias",   il), { hparams.ssm_dt_rank }, trunk_flags);
            layer.ssm_a      = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN,         il), { hparams.ssm_dt_rank }, trunk_flags);
            create_merged(il, trunk_flags, LLM_TENSOR_SSM_BETA_ALPHA_CAT, LLM_TENSOR_SSM_BETA, LLM_TENSOR_SSM_ALPHA,
                    n_embd, n_v_heads, n_v_heads, layer.ssm_beta_alpha_cat, layer.ssm_beta, layer.ssm_alpha);
            layer.ssm_norm   = create_tensor(tn(LLM_TENSOR_SSM_NORM,   "weight", il), { head_v_dim }, trunk_flags);
            layer.ssm_out    = create_tensor(tn(LLM_TENSOR_SSM_OUT,    "weight", il), { value_dim, n_embd }, trunk_flags);
        }

        if (hparams.is_ple(il)) {
            const int64_t ple_dim = hparams.ple_head_dim * hparams.ple_n_heads;
            layer.ple_key        = create_tensor(tn(LLM_TENSOR_PLE_KEY,        "weight", il), { ple_dim, hc_dim }, trunk_flags);
            layer.ple_value      = create_tensor(tn(LLM_TENSOR_PLE_VALUE,      "weight", il), { ple_dim, n_embd }, trunk_flags);
            layer.ple_norm_key   = create_tensor(tn(LLM_TENSOR_PLE_NORM_KEY,   "weight", il), { n_embd, hc }, trunk_flags | TENSOR_ALLOW_RESHAPE);
            layer.ple_norm_query = create_tensor(tn(LLM_TENSOR_PLE_NORM_QUERY, "weight", il), { n_embd, hc }, trunk_flags | TENSOR_ALLOW_RESHAPE);
            layer.ple_norm_conv  = create_tensor(tn(LLM_TENSOR_PLE_NORM_CONV,  "weight", il), { n_embd, hc }, trunk_flags | TENSOR_ALLOW_RESHAPE);
            layer.ple_conv1d     = create_tensor(tn(LLM_TENSOR_PLE_CONV1D,     "weight", il), { hparams.ple_conv_kernel, 1, hc_dim }, trunk_flags | TENSOR_ALLOW_RESHAPE);
        }

        if (n_expert == 0) {
            layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", il), { n_embd, hparams.n_ff(il) }, trunk_flags);
            layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", il), { n_embd, hparams.n_ff(il) }, trunk_flags);
            layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", il), { hparams.n_ff(il), n_embd }, trunk_flags);
            continue;
        }

        layer.ffn_gate_inp  = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,  "weight", il), { n_embd, n_expert }, trunk_flags);
        layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", il), { n_ff_exp, n_embd, n_expert }, trunk_flags);
        create_tensor_gate_up_exps(layer, il, n_embd, n_ff_exp, n_expert, trunk_flags);

        layer.ffn_gate_inp_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP_SHEXP, "weight", il), { n_embd }, trunk_flags);
        layer.ffn_gate_shexp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP,     "weight", il), { n_embd, n_ff_shexp }, trunk_flags);
        layer.ffn_up_shexp       = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,       "weight", il), { n_embd, n_ff_shexp }, trunk_flags);
        layer.ffn_down_shexp     = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,     "weight", il), { n_ff_shexp, n_embd }, trunk_flags);
    }

    // The single MTP block follows the trunk. It is a full dense-attention
    // qwen4exp layer plus the three NextN input tensors. Target-only model loads
    // skip these tensors; draft-model loads require them.
    for (int il = n_layer; il < n_layer + (int) hparams.n_layer_nextn; ++il) {
        auto & layer = layers[il];
        const int flags = ml.load_mtp ? 0 : TENSOR_SKIP;

        const int64_t n_ff_exp   = hparams.n_ff_exp(il) ? hparams.n_ff_exp(il) : hparams.n_ff(il) / std::max<int64_t>(hparams.n_expert_used(il), 1);
        const int64_t n_ff_shexp = hparams.n_ff_shexp ? hparams.n_ff_shexp : n_ff;
        const int64_t idx_dim    = hparams.indexer_head_size;

        layer.hc_attn_norm   = create_tensor(tn(LLM_TENSOR_HC_ATTN_NORM,   "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
        layer.hc_attn_up     = create_tensor(tn(LLM_TENSOR_HC_ATTN_UP,     "weight", il), { hc_lr, hc_dim }, flags);
        create_merged(il, flags, LLM_TENSOR_HC_ATTN_DOWN_INJECT, LLM_TENSOR_HC_ATTN_DOWN, LLM_TENSOR_HC_ATTN_INJECT,
                hc_dim, hc_lr, hc, layer.hc_attn_down_inject, layer.hc_attn_down, layer.hc_attn_inject);
        layer.hc_ffn_norm    = create_tensor(tn(LLM_TENSOR_HC_FFN_NORM,    "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
        layer.hc_ffn_up      = create_tensor(tn(LLM_TENSOR_HC_FFN_UP,      "weight", il), { hc_lr, hc_dim }, flags);
        create_merged(il, flags, LLM_TENSOR_HC_FFN_DOWN_INJECT, LLM_TENSOR_HC_FFN_DOWN, LLM_TENSOR_HC_FFN_INJECT,
                hc_dim, hc_lr, hc, layer.hc_ffn_down_inject, layer.hc_ffn_down, layer.hc_ffn_inject);

        create_tensor_qkv(layer, il, n_embd, n_embd_head_k * n_head * 2, n_embd_k_gqa, n_embd_v_gqa, flags);
        layer.wo          = create_tensor(tn(LLM_TENSOR_ATTN_OUT,    "weight", il), { n_embd_head_k * n_head, n_embd }, flags);
        layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", il), { n_embd_head_k }, flags);
        layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", il), { n_embd_head_k }, flags);

        // New exports carry a QSA indexer in the draft block. Older native and
        // standalone heads can omit it and retain their dense-attention path.
        const int idx_flags = flags | TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL;
        layer.index_q_proj = create_tensor(tn(LLM_TENSOR_INDEXER_Q_PROJ, "weight", il), { n_embd, hparams.indexer_n_head * idx_dim }, idx_flags);
        layer.index_k_proj = create_tensor(tn(LLM_TENSOR_INDEXER_K_PROJ, "weight", il), { n_embd, idx_dim }, idx_flags);
        layer.index_q_norm = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM, "weight", il), { idx_dim }, idx_flags);
        layer.index_k_norm = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM, "weight", il), { idx_dim }, idx_flags);
        const int n_index = !!layer.index_q_proj + !!layer.index_k_proj + !!layer.index_q_norm + !!layer.index_k_norm;
        if (ml.load_mtp && n_index != 0 && n_index != 4) {
            throw std::runtime_error("qwen4exp MTP indexer requires all four projection/norm tensors");
        }

        if (n_expert == 0) {
            layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", il), { n_embd, hparams.n_ff(il) }, flags);
            layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", il), { n_embd, hparams.n_ff(il) }, flags);
            layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", il), { hparams.n_ff(il), n_embd }, flags);
        } else {
            layer.ffn_gate_inp  = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,  "weight", il), { n_embd, n_expert }, flags);
            layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", il), { n_ff_exp, n_embd, n_expert }, flags);
            create_tensor_gate_up_exps(layer, il, n_embd, n_ff_exp, n_expert, flags);

            layer.ffn_gate_inp_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP_SHEXP, "weight", il), { n_embd }, flags);
            layer.ffn_gate_shexp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP,     "weight", il), { n_embd, n_ff_shexp }, flags);
            layer.ffn_up_shexp       = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,       "weight", il), { n_embd, n_ff_shexp }, flags);
            layer.ffn_down_shexp     = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,     "weight", il), { n_ff_shexp, n_embd }, flags);
        }

        layer.nextn.enorm   = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,   "weight", il), { n_embd }, flags);
        layer.nextn.hnorm   = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,   "weight", il), { hc_dim }, flags);
        // one fused eh_proj over [e_norm | h_norm], or (EXL3) the fc split per input
        layer.nextn.eh_proj        = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ,        "weight", il), { 2 * n_embd, n_embd }, flags | TENSOR_NOT_REQUIRED);
        layer.nextn.eh_proj_embd   = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ_EMBD,   "weight", il), { n_embd, n_embd },     flags | TENSOR_NOT_REQUIRED);
        layer.nextn.eh_proj_hidden = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ_HIDDEN, "weight", il), { n_embd, n_embd },     flags | TENSOR_NOT_REQUIRED);
        if (ml.load_mtp && !layer.nextn.eh_proj && !(layer.nextn.eh_proj_embd && layer.nextn.eh_proj_hidden)) {
            throw std::runtime_error("qwen4exp MTP block needs nextn.eh_proj or the nextn.eh_proj_embd + nextn.eh_proj_hidden pair");
        }
        layer.nextn.hc_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_NORM, "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
        layer.nextn.hc_head_down = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_DOWN, "weight", il), { hc_dim, hc_lr }, flags);
        layer.nextn.hc_head_up   = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_UP,   "weight", il), { hc_lr, hc_dim }, flags);

        // Current Qwen4exp shares the trunk token embedding and LM head. Keep
        // the standard optional names loadable for future compatible exports.
        layer.nextn.embed_tokens = create_tensor(
                tn(LLM_TENSOR_NEXTN_EMBED_TOKENS, "weight", il),
                { n_embd, n_vocab }, flags | TENSOR_NOT_REQUIRED);
        layer.nextn.shared_head_head = create_tensor(
                tn(LLM_TENSOR_NEXTN_SHARED_HEAD_HEAD, "weight", il),
                { n_embd, n_vocab }, flags | TENSOR_NOT_REQUIRED);

        // The generic quantization-scale pass only probes tensors that were
        // loaded. In target-only mode the sibling head is intentionally null,
        // so explicitly consume every supported optional scale name to keep
        // strict GGUF tensor accounting without allocating the draft weights.
        if (flags & TENSOR_SKIP) {
            const int skip = flags | TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL;
            // EXL3 keeps per-channel F16 vectors in the scale slots (svh/suh) and F8 keeps
            // block grids; every other format stores a scalar per tensor/expert. A skipped
            // tensor is never read, so consume it under the source's own shape.
            const auto skip_scale = [&](llm_tensor tensor, const char * suffix, int64_t count = 1) {
                const LLM_TN_IMPL name = tn(tensor, suffix, il);
                ggml_type type = GGML_TYPE_COUNT;
                std::array<int64_t, GGML_MAX_DIMS> ne{};
                if (ml.get_tensor_info(name.str().c_str(), type, ne)) {
                    create_tensor(name, { ne[0], ne[1], ne[2], ne[3] }, skip);
                } else {
                    create_tensor(name, { count }, skip);
                }
            };

            for (llm_tensor tensor : { LLM_TENSOR_ATTN_QKV, LLM_TENSOR_ATTN_Q,
                    LLM_TENSOR_ATTN_K, LLM_TENSOR_ATTN_V, LLM_TENSOR_ATTN_OUT,
                    LLM_TENSOR_FFN_GATE_SHEXP, LLM_TENSOR_FFN_DOWN_SHEXP,
                    LLM_TENSOR_FFN_UP_SHEXP, LLM_TENSOR_NEXTN_EH_PROJ,
                    LLM_TENSOR_NEXTN_EH_PROJ_EMBD, LLM_TENSOR_NEXTN_EH_PROJ_HIDDEN }) {
                skip_scale(tensor, "scale");
                skip_scale(tensor, "input_scale");
            }
            for (llm_tensor tensor : { LLM_TENSOR_NEXTN_HC_HEAD_DOWN,
                    LLM_TENSOR_NEXTN_HC_HEAD_UP, LLM_TENSOR_NEXTN_SHARED_HEAD_HEAD,
                    LLM_TENSOR_HC_ATTN_DOWN_INJECT, LLM_TENSOR_HC_FFN_DOWN_INJECT }) {
                skip_scale(tensor, "scale");
                skip_scale(tensor, "input_scale");
            }
            for (llm_tensor tensor : { LLM_TENSOR_FFN_GATE_EXPS,
                    LLM_TENSOR_FFN_DOWN_EXPS, LLM_TENSOR_FFN_UP_EXPS }) {
                skip_scale(tensor, "scale", n_expert);
                skip_scale(tensor, "input_scale", n_expert);
            }
        }
    }
}

llama_model_qwen4exp::~llama_model_qwen4exp() {
#ifdef __linux__
    if (ple_fd >= 0) {
        close(ple_fd);
    }
#endif
}

void llama_model_qwen4exp::prefetch_tokens(const llama_ubatch & ubatch, const llama_memory_i * mem) const {
    if (hparams.ple_n_heads == 0 || per_layer_tok_embd == nullptr ||
            ubatch.token == nullptr || ubatch.pos == nullptr ||
            ubatch.n_seq_id == nullptr || ubatch.seq_id == nullptr ||
            ubatch.n_tokens == 0 || mem == nullptr) {
        return;
    }

    const llama_kv_cache * kv = nullptr;
    if (const auto * hyb = dynamic_cast<const llama_memory_hybrid *>(mem)) {
        kv = hyb->get_mem_attn();
    } else {
        kv = dynamic_cast<const llama_kv_cache *>(mem);
    }
    if (kv == nullptr || !kv->has_cell_ext()) {
        return;
    }

    const int64_t n_tokens = ubatch.n_tokens;
    const int64_t n_gram   = hparams.ple_ngram_size;
    const int64_t n_heads  = hparams.ple_n_heads;
    const int64_t per_gram = hparams.ple_heads_per_ngram;
    const int64_t eos      = hparams.ple_eos_token_id;
    const int64_t n_prev   = n_gram - 1;
    if (n_gram < 2 || n_gram > LLAMA_MAX_PLE_NGRAM || per_gram <= 0) {
        return;
    }

    std::vector<llama_token> prev;
    kv->get_prev_tokens(ubatch, (uint32_t) n_prev, prev);
    // Hinted tokens are not yet in the KV cache: fill predecessors that fall inside the hint itself.
    for (int64_t i = 0; i < n_tokens; ++i) {
        for (int64_t j = 0; j < n_prev; ++j) {
            const int64_t d = n_prev - j;
            if (d <= i) {
                prev[(size_t) (i * n_prev + j)] = ubatch.token[i - d];
            }
        }
    }

    std::vector<int32_t> idx((size_t) (n_tokens * n_heads));
    for (int64_t i = 0; i < n_tokens; ++i) {
        int64_t ctx[LLAMA_MAX_PLE_NGRAM];
        ctx[0] = ubatch.token[i];
        bool cut = false;
        for (int64_t s = 1; s < n_gram; ++s) {
            const llama_token t = cut ? LLAMA_TOKEN_NULL : prev[(size_t) (i * n_prev + (n_prev - s))];
            cut = cut || t < 0 || t == eos;
            ctx[s] = cut ? eos : t;
        }
        for (int64_t n = 2; n <= n_gram; ++n) {
            uint64_t mixed = (uint64_t) ctx[0] * hparams.ple_layer_multipliers[0];
            for (int64_t j = 1; j < n; ++j) {
                mixed ^= (uint64_t) ctx[j] * hparams.ple_layer_multipliers[j];
            }
            const int64_t base = (n - 2) * per_gram;
            for (int64_t g = 0; g < per_gram; ++g) {
                const int64_t h_i = base + g;
                idx[(size_t) (i * n_heads + h_i)] =
                    (int32_t) (mixed % hparams.ple_head_vocab_sizes[h_i] + hparams.ple_head_offsets[h_i]);
            }
        }
    }

#ifdef __linux__
    if (ple_fd >= 0) {
        const size_t  row_size = per_layer_tok_embd->nb[1];
        const int64_t n_rows   = per_layer_tok_embd->ne[1];
        for (int32_t r : idx) {
            if (r >= 0 && r < n_rows) {
                const off_t offs = (off_t) (ple_offs + (size_t) r * row_size);
                (void) posix_fadvise(ple_fd, offs, (off_t) row_size, POSIX_FADV_WILLNEED);
            }
        }
        return;
    }
#endif
    if (can_prefetch.count(const_cast<ggml_tensor *>(per_layer_tok_embd))) {
        llama_prefetch_rows(per_layer_tok_embd, idx.data(), idx.size(), /*async=*/true);
    }
}

std::unique_ptr<llm_graph_context> llama_model_qwen4exp::build_arch_graph(const llm_graph_params & params) const {
    if (params.gtype == LLM_GRAPH_TYPE_DECODER_MTP) {
        return std::make_unique<graph_mtp>(*this, params);
    }
    return std::make_unique<graph>(*this, params);
}

// One-layer MTP draft graph for Qwen3.8 Flash Next. The target hands over all
// hyper-connection streams; the draft combines them with the proposed-token
// embedding, runs its dense-attention/MoE block, and emits both next hidden
// state and logits for chained speculation.
llama_model_qwen4exp::graph_mtp::graph_mtp(const llama_model & model, const llm_graph_params & params)
    : graph(model, params, helpers_only_t{}) {
    GGML_ASSERT(hparams.n_layer_nextn == 1 && "qwen4exp MTP requires exactly one draft block");
    GGML_ASSERT(ubatch.token && "qwen4exp MTP requires token input");

    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t n_embd = hparams.n_embd;
    const int il = hparams.n_layer();
    const auto & layer = model.layers[il];

    GGML_ASSERT((layer.nextn.eh_proj || (layer.nextn.eh_proj_embd && layer.nextn.eh_proj_hidden)) &&
                "qwen4exp MTP is missing nextn.eh_proj (or the EXL3 eh_proj_embd/eh_proj_hidden pair)");
    GGML_ASSERT(layer.nextn.enorm   && "qwen4exp MTP is missing nextn.enorm");
    GGML_ASSERT(layer.nextn.hnorm   && "qwen4exp MTP is missing nextn.hnorm");
    GGML_ASSERT(layer.nextn.hc_head_norm && "qwen4exp MTP is missing nextn.hc_head_norm");

    int sections[4];
    std::copy(std::begin(hparams.rope_sections), std::begin(hparams.rope_sections) + 4, sections);

    // Greedy draft chain:
    // - chain_out (n_outputs == 1): writes argmax token, prob, and next hidden row to device stages.
    // - chain_in  (n_tokens == 1 && chain_out): reads token and hidden row from device stages.
    // - fused catch-up + draft 0 (n_tokens > 1 && chain_out): populates KV for all n_tokens rows
    //   from mtp_h_dev_input, slices to the single output row before FFN/LM-head, and writes stages.
    const bool chain_out = cparams.mtp_chain_tok != nullptr && n_outputs == 1;
    const bool chain_in  = chain_out && n_tokens == 1;

    ggml_tensor * tokens = chain_in ? cparams.mtp_chain_tok : nullptr;
    ggml_tensor * h      = chain_in ? ggml_reshape_2d(ctx0, cparams.mtp_chain_h, hparams.n_embd_out(), 1) : nullptr;
    if (!chain_in) {
        auto inp = std::make_unique<llm_graph_input_embd_h>(hparams.n_embd_out());

        inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
        ggml_set_input(inp->tokens);

        inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd_out(), n_tokens);
        ggml_set_input(inp->embd);

        if (cparams.mtp_h_dev_input != nullptr && ubatch.embd == nullptr) {
            GGML_ASSERT(cparams.mtp_h_dev_input->type == GGML_TYPE_F32);
            GGML_ASSERT(cparams.mtp_h_dev_input->ne[0] == hparams.n_embd_out());
            GGML_ASSERT(cparams.mtp_h_dev_input->ne[1] >= n_tokens);
            h = ggml_view_2d(ctx0, cparams.mtp_h_dev_input,
                    hparams.n_embd_out(), n_tokens, cparams.mtp_h_dev_input->nb[1], 0);
            inp->dev_h_input = cparams.mtp_h_dev_input;
        } else {
            inp->h = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd_out(), n_tokens);
            ggml_set_input(inp->h);
            ggml_set_name(inp->h, "mtp_h_input");
            h = inp->h;
        }

        tokens = inp->tokens;
        res->add_input(std::move(inp));
    }

    ggml_tensor * tok_embd_w = layer.nextn.embed_tokens ? layer.nextn.embed_tokens : model.tok_embd;
    ggml_tensor * tok_embd = chain_in && cparams.mtp_chain_e
            ? ggml_reshape_2d(ctx0, cparams.mtp_chain_e, n_embd, 1)
            : build_get_rows_embd(tok_embd_w, tokens);
    cb(tok_embd, "mtp_tok_embd", il);

    ggml_tensor * inp_pos = build_inp_pos();
    const llama_memory_hybrid_idx_context * mctx_hyb = nullptr;
    llm_graph_input_kpool * inp_kpool = nullptr;
    llm_graph_input_attn_kv * inp_attn = nullptr;
    if (layer.index_k_proj && hparams.dsv4_compress_ratios[il] > 0) {
        auto * inp_hyb = build_inp_mem_hybrid();
        mctx_hyb = static_cast<const llama_memory_hybrid_idx_context *>(inp_hyb->mctx);
        inp_attn = inp_hyb->get_attn();
        ggml_build_forward_expand(gf, inp_hyb->get_recr()->s_copy);
        inp_kpool = build_inp_kpool(mctx_hyb);
    } else {
        inp_attn = build_attn_inp_kv();
    }

    // The checkpoint normalizes each HC stream independently, while applying
    // one concatenated [hc*n_embd] gamma. This is the same grouped RMSNorm
    // contract used by the target's HC mixers.
    ggml_tensor * h_norm = ggml_reshape_3d(ctx0, h, n_embd, hc, n_tokens);
    h_norm = ggml_rms_norm(ctx0, h_norm, hparams.f_norm_rms_eps);
    h_norm = ggml_reshape_2d(ctx0, h_norm, hc*n_embd, n_tokens);
    h_norm = ggml_mul(ctx0, h_norm, layer.nextn.hnorm);
    h_norm = ggml_reshape_3d(ctx0, h_norm, n_embd, hc, n_tokens);
    cb(h_norm, "mtp_hnorm", il);

    ggml_tensor * e_norm = build_norm(tok_embd, layer.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    e_norm = ggml_repeat_4d(ctx0,
            ggml_reshape_3d(ctx0, e_norm, n_embd, 1, n_tokens),
            n_embd, hc, n_tokens, 1);
    cb(e_norm, "mtp_enorm", il);

    ggml_tensor * inpL = nullptr;
    if (layer.nextn.eh_proj) {
        ggml_tensor * eh_input = ggml_concat(ctx0, e_norm, h_norm, 0);
        eh_input = ggml_reshape_2d(ctx0, eh_input, 2*n_embd, hc*n_tokens);
        inpL = build_lora_mm(
                layer.nextn.eh_proj,
                eh_input,
                layer.nextn.eh_proj_s,
                layer.nextn.eh_proj_in_s);
    } else {
        // EXL3: fc([e|h]) == fc_embedding(e) + fc_hidden(h), each with its own output scale
        ggml_tensor * e2 = ggml_reshape_2d(ctx0, ggml_cont(ctx0, e_norm), n_embd, hc*n_tokens);
        ggml_tensor * h2 = ggml_reshape_2d(ctx0, ggml_cont(ctx0, h_norm), n_embd, hc*n_tokens);
        inpL = ggml_add(ctx0,
                build_lora_mm(layer.nextn.eh_proj_embd,   e2, layer.nextn.eh_proj_embd_s,   layer.nextn.eh_proj_embd_in_s),
                build_lora_mm(layer.nextn.eh_proj_hidden, h2, layer.nextn.eh_proj_hidden_s, layer.nextn.eh_proj_hidden_in_s));
    }
    inpL = ggml_reshape_3d(ctx0, inpL, n_embd, hc, n_tokens);
    cb(inpL, "mtp_eh_proj", il);

    ggml_tensor * inject = nullptr;
    ggml_tensor * cur = build_hc_mix(inpL,
            layer.hc_attn_norm, layer.hc_attn_down, layer.hc_attn_up,
            layer.hc_attn_inject, layer.hc_attn_down_inject, &inject, il);
    cb(cur, "mtp_hc_attn_pre", il);

    cur = build_layer_attn(inp_attn, mctx_hyb, inp_kpool, cur, inp_pos, sections, il);
    if (!cur) {
        // With no requested output, the single draft block only populates KV.
        // Its attention/FFN outputs do not feed a later layer or recurrent state.
        return;
    }

    // Fused catch-up + draft-0: KV/kpool for all n_tokens rows is now populated.
    // Slice to the single output row before HC combine, MoE FFN, HC head, and LM head
    // so everything below runs at T=1 speed.
    ggml_tensor * inp_out_ids = build_inp_out_ids();
    bool sliced_early = false;
    if (inp_out_ids != nullptr && chain_out && !chain_in) {
        cur    = ggml_get_rows(ctx0, cur, inp_out_ids);
        inpL   = ggml_reshape_3d(ctx0,
                    ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, inpL, hc*n_embd, n_tokens), inp_out_ids),
                    n_embd, hc, n_outputs);
        inject = ggml_get_rows(ctx0, inject, inp_out_ids);
        sliced_early = true;
    }

    inpL = build_hc_combine(inpL, cur, inject, il);
    cb(inpL, "mtp_hc_attn_post", il);

    cur = build_hc_mix(inpL,
            layer.hc_ffn_norm, layer.hc_ffn_down, layer.hc_ffn_up,
            layer.hc_ffn_inject, layer.hc_ffn_down_inject, &inject, il);
    cb(cur, "mtp_hc_ffn_pre", il);

    cur = build_layer_ffn(cur, il);
    cb(cur, "mtp_ffn_out", il);

    inpL = build_hc_combine(inpL, cur, inject, il);
    cb(inpL, "mtp_l_out", il);

    ggml_tensor * flat     = ggml_reshape_2d(ctx0, inpL, hc*n_embd, sliced_early ? n_outputs : n_tokens);
    ggml_tensor * flat_out = (!sliced_early && inp_out_ids) ? ggml_get_rows(ctx0, flat, inp_out_ids) : flat;

    if (cparams.embeddings) {
        res->t_embd = flat_out;
    }

    if (cparams.embeddings_nextn && !chain_out) {
        ggml_tensor * h_nextn = cparams.embeddings_nextn_masked ? flat_out : flat;
        cb(h_nextn, "h_nextn", -1);
        res->t_h_nextn = h_nextn;
    }

    if (!sliced_early && inp_out_ids) {
        inpL = ggml_reshape_3d(ctx0, flat_out, n_embd, hc, n_outputs);
    }

    cur = build_hc_mix(inpL,
            layer.nextn.hc_head_norm, layer.nextn.hc_head_down, layer.nextn.hc_head_up,
            nullptr, nullptr, nullptr, -1);
    cb(cur, "mtp_hc_head", -1);
    if (!cparams.embeddings) {
        res->t_embd = cur;
    }
    ggml_tensor * head_w = layer.nextn.shared_head_head ? layer.nextn.shared_head_head : model.output;
    ggml_tensor * head_s = layer.nextn.shared_head_head ? layer.nextn.shared_head_head_s : model.output_s;
    GGML_ASSERT(head_w && "qwen4exp MTP is missing its shared LM head");
    ggml_tensor * head_in_s = layer.nextn.shared_head_head ? layer.nextn.shared_head_head_in_s : model.output_in_s;
    ggml_tensor * d2t_eff   = (model.d2t && head_w == model.output) ? model.d2t : nullptr;
    if (d2t_eff == nullptr && cparams.embeddings_nextn_masked &&
            head_w == model.output &&
            model.mtp_draft_vocab.compact != nullptr &&
            model.mtp_draft_vocab.ids != nullptr) {
        head_w    = model.mtp_draft_vocab.compact;
        head_s    = nullptr;
        head_in_s = nullptr;
        d2t_eff   = model.mtp_draft_vocab.ids;
    }
    cur = build_lora_mm(head_w, cur, head_s, head_in_s);
    cb(cur, "result_output", -1);
    // a trimmed target head maps its rows back to target token ids
    const bool d2t_head = d2t_eff != nullptr;
    if (chain_out) {
        ggml_tensor * head_tok = ggml_argmax(ctx0, cur);
        ggml_tensor * tok = head_tok;
        if (d2t_head) {
            tok = ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, d2t_eff, 1, cur->ne[0]), tok);
        }
        if (cparams.mtp_chain_e) {
            // the embedding rows are in head order
            ggml_build_forward_expand(gf, ggml_cpy(ctx0, ggml_get_rows(ctx0, cparams.mtp_chain_embd, head_tok), cparams.mtp_chain_e));
        }
        build_mtp_chain_out(gf, cur, tok, flat_out);
        return;
    }
    if (d2t_head) {
        cur = build_d2t_logits(cur, d2t_eff, (int64_t) model.vocab.n_tokens());
    }
    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);
}

// Hyper-connections keep hc parallel residual streams [n_embd, hc, T] in place of layer norms.
// Returns the mixed [n_embd, T] stream; `inject` gets the [hc, T] scatter weights.
ggml_tensor * llama_model_qwen4exp::graph::build_hc_mix(
        ggml_tensor *  x,
        ggml_tensor *  w_norm,
        ggml_tensor *  w_down,
        ggml_tensor *  w_up,
        ggml_tensor *  w_inject,
        ggml_tensor *  w_down_inject,
        ggml_tensor ** inject,
        int            il,
        ggml_tensor *  w_down_s,
        ggml_tensor *  w_up_s,
        ggml_tensor *  w_inject_s) {
    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    const int64_t nt     = x->ne[2];
    if (x->type != GGML_TYPE_F32) {
        // BF16 residual (GGML_QWEN4_HC_R16): CUDA folds this cast into the HC post + norm fusion
        x = ggml_cast(ctx0, x, GGML_TYPE_F32);
    }

    // the fused op has no LoRA hook, so adapters keep the unfused matmuls;
    // supports uniform BF16/Q8_0/FP8 projections as well as mixed Q8_0 down + Q6_K up
    const ggml_type down_type = w_down_inject ? w_down_inject->type : w_down->type;
    const bool inject_same_type = !inject || w_down_inject != nullptr || w_inject->type == down_type;
    const bool same_type = w_up->type == down_type && inject_same_type;
    const bool q8_q6k_mix = down_type == GGML_TYPE_Q8_0 && w_up->type == GGML_TYPE_Q6_K && inject_same_type;
    const bool fp8_scales_ok = down_type == GGML_TYPE_F8_E4M3 && !w_down_inject &&
        w_down_s != nullptr && w_up_s != nullptr && (!inject || w_inject_s != nullptr);
    const bool mix_type_ok = q8_q6k_mix || (same_type && (down_type == GGML_TYPE_BF16 || down_type == GGML_TYPE_Q8_0 || down_type == GGML_TYPE_Q5_K || fp8_scales_ok));
    const int64_t max_fused_nt = (down_type == GGML_TYPE_BF16 || fp8_scales_ok) ? 16 : (down_type == GGML_TYPE_Q5_K ? 1 : 8);
    if (cparams.fused_dsv4_hc_mix && nt <= max_fused_nt && loras->empty() && mix_type_ok) {
        ggml_tensor * w_d = w_down;
        ggml_tensor * w_i = w_inject;
        if (w_down_inject) {
            const int64_t n_lo = w_down_inject->ne[1] - hc;
            w_d = ggml_view_2d(ctx0, w_down_inject, hc_dim, n_lo, w_down_inject->nb[1], 0);
            if (inject) {
                w_i = ggml_view_2d(ctx0, w_down_inject, hc_dim, hc, w_down_inject->nb[1], w_down_inject->nb[1] * n_lo);
            }
        }
        // decode and short verify batches: norm, down, up, gate, mean and inject in one op
        ggml_tensor * out = ggml_dsv4_hc_mix(ctx0, x, w_norm, w_d, w_up, inject ? w_i : nullptr,
                hparams.f_norm_rms_eps, 1.0f / (float) hc);
        if (fp8_scales_ok) {
            out->src[5] = w_down_s;
            out->src[6] = w_up_s;
            out->src[7] = inject ? w_inject_s : nullptr;
        }
        if (il >= 0) {
            res->add_fused_node({LLM_FUSED_OP_DSV4_HC_MIX, out, il});
        }

        ggml_tensor * mixed = ggml_view_2d(ctx0, out, n_embd, nt, ggml_row_size(out->type, n_embd), 0);
        cb(mixed, "hc_mixed", il);
        if (inject) {
            *inject = ggml_view_2d(ctx0, out, hc, nt, ggml_row_size(out->type, hc),
                    ggml_row_size(out->type, n_embd*nt));
            cb(*inject, "hc_inject", il);
            ggml_build_forward_expand(gf, *inject);
        }
        return mixed;
    }

    // grouped RMSNorm: reduce over one stream, then apply the [n_embd, hc] gamma
    // the converter folded each gamma to (1 + w)
    ggml_tensor * xn = ggml_mul(ctx0, ggml_rms_norm(ctx0, x, hparams.f_norm_rms_eps), w_norm);
    xn = ggml_reshape_2d(ctx0, xn, hc_dim, nt);
    cb(xn, "hc_norm", il);

    // When w_inject is separate from w_down (e.g. HF safetensors), evaluate it right
    // after xn so CUDA can fuse it into DSV4_HC_POST + RMS_NORM + MUL while xn is
    // still in registers (and release xn's buffer immediately after hc_pre).
    if (inject && !w_down_inject) {
        *inject = build_lora_mm(w_inject, xn, w_inject_s);
        cb(*inject, "hc_inject", il);
        ggml_build_forward_expand(gf, *inject);
    }

    ggml_tensor * lo = nullptr;
    if (inject && w_down_inject) {
        // one matmul for both: the hc_down rows, then the unscaled hc_inject rows
        // (build_hc_combine scales inject by 1/hc in both fused and unfused paths)
        const int64_t n_lo = w_down_inject->ne[1] - hc;
        ggml_tensor * lo_inject = build_lora_mm(w_down_inject, xn);
        lo      = ggml_view_2d(ctx0, lo_inject, n_lo, nt, lo_inject->nb[1], 0);
        *inject = ggml_view_2d(ctx0, lo_inject, hc,   nt, lo_inject->nb[1], ggml_row_size(lo_inject->type, n_lo));
        cb(*inject, "hc_inject", il);
    } else {
        if (!w_down && w_down_inject) {
            const int64_t n_lo = w_down_inject->ne[1] - hc;
            w_down = ggml_view_2d(ctx0, w_down_inject, hc_dim, n_lo, w_down_inject->nb[1], 0);
        }
        lo = build_lora_mm(w_down, xn, w_down_s);
    }
    lo = ggml_silu(ctx0, ggml_scale(ctx0, lo, 1.0f / (float) hc));
    ggml_tensor * gate = build_lora_mm(w_up, lo, w_up_s);
    cb(gate, "hc_gate", il);

    ggml_tensor * mixed = nullptr;
    if (cparams.fused_dsv4_hc_pre && il >= 0) {
        // sigmoid gate and mean over the streams in one op
        mixed = ggml_dsv4_hc_pre_gated(ctx0,
                ggml_reshape_3d(ctx0, xn,   n_embd, hc, nt),
                ggml_reshape_3d(ctx0, gate, n_embd, hc, nt), 1.0f / (float) hc);
        res->add_fused_node({LLM_FUSED_OP_DSV4_HC_PRE, mixed, il});
    } else {
        ggml_tensor * gated = ggml_mul(ctx0, xn, ggml_sigmoid(ctx0, gate));
        gated = ggml_reshape_3d(ctx0, gated, n_embd, hc, nt);

        // collapse the streams by their mean
        mixed = ggml_view_2d(ctx0, gated, n_embd, nt,
                ggml_row_size(gated->type, n_embd) * hc, 0);
        mixed = ggml_cont(ctx0, mixed);
        for (int64_t c = 1; c < hc; ++c) {
            ggml_tensor * s = ggml_view_2d(ctx0, gated, n_embd, nt,
                    ggml_row_size(gated->type, n_embd) * hc,
                    ggml_row_size(gated->type, n_embd) * c);
            mixed = ggml_add(ctx0, mixed, s);
        }
        mixed = ggml_scale(ctx0, mixed, 1.0f / (float) hc);
    }
    cb(mixed, "hc_mixed", il);

    return mixed;
}

ggml_tensor * llama_model_qwen4exp::graph::build_hc_combine(
        ggml_tensor * residual,
        ggml_tensor * block_out,
        ggml_tensor * inject,
        int           il) {
    const int64_t hc = hparams.dsv4_hc_mult;
    const int64_t nt = residual->ne[2];

    // 2*sigmoid centres the scatter weights on 1, so a zero injection is a plain residual add
    ggml_tensor * cur = nullptr;
    if (cparams.fused_dsv4_hc_post && il >= 0) {
        // identity comb: every stream adds the same block output, scaled by its own weight
        cur = ggml_dsv4_hc_post_inject(ctx0, block_out, residual, inject, 1.0f / (float) hc);
        res->add_fused_node({LLM_FUSED_OP_DSV4_HC_POST, cur, il});
    } else {
        ggml_tensor * w = ggml_sigmoid(ctx0, ggml_scale(ctx0, inject, 1.0f / (float) hc));
        w = ggml_scale(ctx0, w, 2.0f);

        w = ggml_reshape_3d(ctx0, w, 1, hc, nt);

        ggml_tensor * b = ggml_reshape_3d(ctx0, block_out, n_embd, 1, nt);
        b = ggml_repeat_4d(ctx0, b, n_embd, hc, nt, 1);

        cur = ggml_add(ctx0, residual, ggml_mul(ctx0, b, w));
    }
    cb(cur, "hc_combine", il);

    return cur;
}

llama_model_qwen4exp::graph::graph(const llama_model & model, const llm_graph_params & params, helpers_only_t) :
    llm_build_delta_net_base(params), model(model) {
}

llama_model_qwen4exp::graph::graph(const llama_model & model, const llm_graph_params & params) :
    llm_build_delta_net_base(params), model(model) {
    const int64_t hc = hparams.dsv4_hc_mult;
    const bool keep_full_nextn = cparams.embeddings_nextn && !cparams.embeddings_nextn_masked;

    GGML_ASSERT(hparams.n_embd_head_v() == hparams.n_embd_head_k());

    int sections[4];
    std::copy(std::begin(hparams.rope_sections), std::begin(hparams.rope_sections) + 4, sections);

    ggml_tensor * inpL = build_inp_embd(model.tok_embd);
    cb(inpL, "model.input_embed", -1);
    ggml_build_forward_expand(gf, inpL);

    auto * inp = build_inp_mem_hybrid();

    // qwen4exp always builds llama_memory_hybrid_idx, so this downcast is safe
    // the indexer cache inside it is absent when the GGUF has no indexer tensors
    const auto * mctx_hyb = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx);

    const llama_kv_cache_context * mctx_idx = mctx_hyb->get_idx();
    if (mctx_idx) {
        GGML_ASSERT(mctx_idx->get_n_kv() == inp->mctx->get_attn()->get_n_kv() &&
                "the indexer cache must track the attention cache cell for cell");
    }

    // the QSA layers share one set of k-pool inputs
    // the CUDA lightning indexer takes 32 or 64 heads, QSA has a few, so it scores with plain ops
    llm_graph_input_kpool * inp_kpool = nullptr;
    bool has_qsa_layer = false;
    for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
        has_qsa_layer |= !hparams.is_recr(il) && hparams.dsv4_compress_ratios[il] > 0;
    }
    if (mctx_idx && hparams.indexer_kpool > 0 && has_qsa_layer) {
        inp_kpool = build_inp_kpool(mctx_hyb);
    }

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    ggml_tensor * ple_emb = nullptr;
    if (hparams.ple_n_heads > 0) {
        ple_emb = build_inp_ple(mctx_hyb);
        // make sure ple_emb and build_inp_embd are in the same graph split
        ggml_build_forward_expand(gf, ple_emb);
    }

    // the wide residual starts as hc identical copies of the embedding
    ggml_tensor * res_hc = ggml_repeat_4d(ctx0,
            ggml_reshape_3d(ctx0, inpL, n_embd, 1, n_tokens),
            n_embd, hc, n_tokens, 1);
    // GGML_QWEN4_HC_R16 (opt-in =1 for >= 1024 tokens on GPU; default off because EXL3 fused HC_POST stays F32): keep 4-stream HC residual in BF16
    {
        static const bool r16_env = [] { const char * e = std::getenv("GGML_QWEN4_HC_R16"); return e != nullptr && std::atoi(e) != 0; }();
        static const int64_t r16_min = [] { const char * e = std::getenv("GGML_QWEN4_HC_R16_MIN"); return (int64_t) (e ? std::atoll(e) : 1024); }();
        const bool gpu_resident = n_layer > 0 && model.layers[0].hc_attn_norm != nullptr &&
            model.layers[0].hc_attn_norm->buffer != nullptr &&
            !ggml_backend_buffer_is_host(model.layers[0].hc_attn_norm->buffer);
        if (r16_env && gpu_resident && n_tokens >= r16_min && n_embd == 2048 && hc == 4) {
            res_hc = ggml_cast(ctx0, res_hc, GGML_TYPE_BF16);
        }
    }
    cb(res_hc, "hc_init", -1);
    // make sure hc_init is in the same graph split as the first layer (-sm tensor)
    ggml_build_forward_expand(gf, res_hc);

    for (int il = 0; il < n_layer; ++il) {
        if (hparams.is_ple(il)) {
            res_hc = build_ple(inp->get_recr(), ple_emb, res_hc, il);
        }

        ggml_tensor * inject = nullptr;
        ggml_tensor * cur = build_hc_mix(res_hc,
                model.layers[il].hc_attn_norm,
                model.layers[il].hc_attn_down,
                model.layers[il].hc_attn_up,
                model.layers[il].hc_attn_inject,
                model.layers[il].hc_attn_down_inject,
                &inject, il,
                model.layers[il].hc_attn_down_s,
                model.layers[il].hc_attn_up_s,
                model.layers[il].hc_attn_inject_s);

        ggml_build_forward_expand(gf, cur);
        res->t_layer_inp[il] = cur;

        if (hparams.is_recr(il)) {
            cur = build_layer_attn_linear(inp->get_recr(), cur, il);
        } else {
            cur = build_layer_attn(inp->get_attn(), mctx_hyb, inp_kpool, cur, inp_pos, sections, il);
        }

        if (il == n_layer - 1 && inp_out_ids && !keep_full_nextn) {
            // everything below is per token, so drop the rows that produce no output
            cur    = ggml_get_rows(ctx0, cur,    inp_out_ids);
            inject = ggml_get_rows(ctx0, inject, inp_out_ids);

            res_hc = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
            res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
            res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);
        }

        res_hc = build_hc_combine(res_hc, cur, inject, il);

        cur = build_hc_mix(res_hc,
                model.layers[il].hc_ffn_norm,
                model.layers[il].hc_ffn_down,
                model.layers[il].hc_ffn_up,
                model.layers[il].hc_ffn_inject,
                model.layers[il].hc_ffn_down_inject,
                &inject, il,
                model.layers[il].hc_ffn_down_s,
                model.layers[il].hc_ffn_up_s,
                model.layers[il].hc_ffn_inject_s);

        cur = build_layer_ffn(cur, il);
        cb(cur, "ffn_out", il);

        res_hc = build_hc_combine(res_hc, cur, inject, il);

        res_hc = build_cvec(res_hc, il);

        // "l_last" is the layer output name that build_cvec and imatrix look for
        cb(res_hc, "l_last", il);
    }

    if (res_hc->type != GGML_TYPE_F32) {
        res_hc = ggml_cast(ctx0, res_hc, GGML_TYPE_F32);
    }

    // MTP consumes the wide HC residual before the final output mixer collapses
    // it. Keep every token for the target handoff when requested unmasked, but
    // retain the ordinary output-row crop for logits and masked draft chaining.
    if (cparams.embeddings_nextn) {
        cb(res_hc, "h_nextn", -1);
        res->t_h_nextn = res_hc;
    }

    if (inp_out_ids && keep_full_nextn) {
        ggml_tensor * flat = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, n_tokens);
        flat = ggml_get_rows(ctx0, flat, inp_out_ids);
        res_hc = ggml_reshape_3d(ctx0, flat, n_embd, hc, n_outputs);
    }

    if (cparams.embeddings) {
        res->t_embd = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
    }

    // the final mixer is the output norm: there is no separate one
    ggml_tensor * cur = build_hc_mix(res_hc,
            model.hc_head_norm, model.hc_head_down, model.hc_head_up,
            nullptr, nullptr, nullptr, -1,
            model.hc_head_down_s, model.hc_head_up_s, nullptr);

    cb(cur, "result_norm", -1);
    if (!cparams.embeddings) {
        res->t_embd = cur;
    }

    cur = build_lora_mm(model.output, cur, model.output_s, model.output_in_s);
    cb(cur, "result_output", -1);
    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);
}


std::pair<ggml_tensor *, ggml_tensor *> llama_model_qwen4exp::graph::build_qkvz(
                ggml_tensor * input,
                        int   il) {
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    if (model.layers[il].wqkv_z) {
        // qkv and z read the same input: one matmul, then the qkv rows and the z rows
        ggml_tensor * qkvz = build_lora_mm(model.layers[il].wqkv_z, input);
        cb(qkvz, "linear_attn_qkvz", il);

        const int64_t n_z   = hparams.ssm_d_state * hparams.ssm_dt_rank;
        const int64_t n_qkv = qkvz->ne[0] - n_z;

        ggml_tensor * qkv_mixed = ggml_view_3d(ctx0, qkvz, n_qkv, n_seq_tokens, n_seqs, qkvz->nb[1], qkvz->nb[1] * n_seq_tokens, 0);
        cb(qkv_mixed, "linear_attn_qkv_mixed", il);

        ggml_tensor * z = ggml_view_2d(ctx0, qkvz, n_z, n_seq_tokens * n_seqs, qkvz->nb[1], ggml_row_size(qkvz->type, n_qkv));
        cb(z, "z", il);

        return { qkv_mixed, z };
    }

    ggml_tensor * qkv_mixed = build_lora_mm(model.layers[il].wqkv, input, model.layers[il].wqkv_s, model.layers[il].wqkv_in_s);
    qkv_mixed = ggml_reshape_3d(ctx0, qkv_mixed, qkv_mixed->ne[0], n_seq_tokens, n_seqs);
    cb(qkv_mixed, "linear_attn_qkv_mixed", il);

    ggml_tensor * z = build_lora_mm(model.layers[il].wqkv_gate, input, model.layers[il].wqkv_gate_s, model.layers[il].wqkv_gate_in_s);
    cb(z, "z", il);

    return { qkv_mixed, z };
}

ggml_tensor * llama_model_qwen4exp::graph::build_norm_gated(
        ggml_tensor * input,
        ggml_tensor * weights,
        ggml_tensor * gate,
        int           layer) {
    // the one numerical difference from Qwen3.5's GDN: sigmoid output gate, not silu
    ggml_tensor * normalized = build_norm(input, weights, nullptr, LLM_NORM_RMS, layer);
    ggml_tensor * gated = ggml_sigmoid(ctx0, gate);

    return ggml_mul(ctx0, normalized, gated);
}

class llama_model_qwen4exp::llm_graph_input_kpool : public llm_graph_input_i {
public:
    llm_graph_input_kpool(const llama_memory_hybrid_idx_context * mctx, uint32_t kpool, uint32_t indexer_top_k) :
        mctx(mctx), kpool(kpool), indexer_top_k(indexer_top_k) {}
    virtual ~llm_graph_input_kpool() = default;

    void set_input(const llama_ubatch * ubatch) override {
        mctx->get_idx()->set_input_k_idxs(k_idxs, ubatch);
        mctx->set_input_kpool(pool_cells, pool_idxs, pool_mask, tail_idxs, nullptr, new_pool_idxs, new_pool_rep,
                              ubatch, new_pool_pos);
    }

    bool can_reuse(const llm_graph_params & params) override {
        mctx = static_cast<const llama_memory_hybrid_idx_context *>(params.mctx);

        const auto * idx = mctx->get_idx();
        if (idx == nullptr) {
            return false;
        }

        const uint32_t cur_n_kv = idx->get_n_kv();
        const bool cur_need_sel = (uint64_t) indexer_top_k + kpool - 1 < cur_n_kv;

        bool res = true;

        res &= need_sel          == cur_need_sel;
        res &= k_idxs->ne[0]     == params.ubatch.n_tokens;
        if (need_sel) {
            res &= pool_cells->ne[0] == mctx->get_n_kpool();
            res &= pool_mask->ne[1]  == params.ubatch.n_tokens;
            res &= !tail_idxs || tail_idxs->ne[1] == params.ubatch.n_tokens;
        }
        // the scatter mask shape follows n_kv
        res &= n_kv              == cur_n_kv;
        res &= n_new             == mctx->get_n_kpool_new();

        return res;
    }

    ggml_tensor * k_idxs        = nullptr; // I64 [n_tokens]
    ggml_tensor * pool_cells    = nullptr; // I32 [n_pool]         cell caching each block's pooled key
    ggml_tensor * pool_idxs     = nullptr; // I32 [kpool, n_pool]  member cells per block, n_kv sentinel for the padded blocks
    ggml_tensor * pool_mask     = nullptr; // F16 [n_pool, n_tokens]
    ggml_tensor * tail_idxs     = nullptr; // I32 [kpool - 1, n_tokens]
    ggml_tensor * new_pool_idxs = nullptr; // I32 [kpool, n_new]   members of the blocks to re-pool this ubatch
    ggml_tensor * new_pool_rep  = nullptr; // I64 [n_new]          cell to write each new pooled key into
    ggml_tensor * new_pool_pos  = nullptr; // I32 [4*n_new]        M-RoPE position of each new block's first member

    const llama_memory_hybrid_idx_context * mctx;
    const uint32_t kpool;
    const uint32_t indexer_top_k;
    bool     need_sel = false;
    uint32_t n_new    = 0; // padded to a stable bound, never below 1
    uint32_t n_sel    = 0;
    uint32_t n_kv     = 0;
};

llama_model_qwen4exp::llm_graph_input_kpool * llama_model_qwen4exp::graph::build_inp_kpool(const llama_memory_hybrid_idx_context * mctx_hyb) {
    const auto * mctx_idx = mctx_hyb->get_idx();
    GGML_ASSERT(mctx_idx != nullptr);

    const uint32_t kpool  = hparams.indexer_kpool;
    const uint32_t n_pool = mctx_hyb->get_n_kpool();
    const uint32_t n_kv   = mctx_idx->get_n_kv();
    const bool need_sel   = (uint64_t) hparams.indexer_top_k + kpool - 1 < n_kv;

    auto inp = std::make_unique<llm_graph_input_kpool>(mctx_hyb, kpool, hparams.indexer_top_k);
    inp->need_sel = need_sel;

    inp->k_idxs = mctx_idx->build_input_k_idxs(ctx0, ubatch);
    if (need_sel) {
        inp->pool_cells = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_pool);
        inp->pool_idxs  = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool, n_pool);
        inp->pool_mask  = ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, n_pool, n_tokens);
        // Singleton pools preserve the fork's ratio-1 checkpoints: each pooled key
        // is its normalized/rotated raw key and there is no incomplete tail.
        if (kpool > 1) {
            inp->tail_idxs = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool - 1, n_tokens);
            ggml_set_input(inp->tail_idxs);
            ggml_build_forward_expand(gf, inp->tail_idxs);
        }
        ggml_set_input(inp->pool_cells);
        ggml_set_input(inp->pool_idxs);
        ggml_set_input(inp->pool_mask);

        // set_input fills them all, so keep them allocated even when no op reads them
        ggml_build_forward_expand(gf, inp->pool_cells);
        ggml_build_forward_expand(gf, inp->pool_idxs);
        ggml_build_forward_expand(gf, inp->pool_mask);
    }

    inp->n_kv  = n_kv;
    inp->n_new = mctx_hyb->get_n_kpool_new();
    // the top blocks plus the tail
    inp->n_sel = kpool*std::min<uint32_t>(n_pool, hparams.indexer_top_k / kpool) + kpool - 1;

    inp->new_pool_idxs = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool, inp->n_new);
    ggml_set_input(inp->new_pool_idxs);
    // one scatter row per new pool, each a distinct rep row (see kpool_build_state)
    inp->new_pool_rep = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, inp->n_new);
    ggml_set_input(inp->new_pool_rep);
    inp->new_pool_pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 4*inp->n_new);
    ggml_set_input(inp->new_pool_pos);

    return (llm_graph_input_kpool *) res->add_input(std::move(inp));
}

// QSA attends to the top blocks of compress_ratio cells plus the incomplete tail, like the glm5-next k-pool indexer
// a block is scored by one pooled key: the mean of its raw indexer keys, normed and rotated to its first member
ggml_tensor * llama_model_qwen4exp::graph::build_qsa_sel(
        const llama_memory_hybrid_idx_context * mctx_hyb,
        llm_graph_input_kpool *                 inp_kpool,
        ggml_tensor *                           cur,
        ggml_tensor *                           inp_pos,
        ggml_tensor *                           kq_mask,
        int *                                   sections,
        int                                     il,
        ggml_tensor *                           k_raw_in,
        ggml_tensor *                           q_idx_in) {
    const llama_kv_cache_context * mctx_idx = mctx_hyb->get_idx();

    const int64_t idx_dim = hparams.indexer_head_size;
    const int64_t n_idx_h = hparams.indexer_n_head;
    const int64_t kpool   = inp_kpool->kpool;
    const int64_t n_new   = inp_kpool->n_new;

    GGML_ASSERT(hparams.dsv4_compress_ratios[il] == kpool);

    // cache rows store raw key | pooled key: pooling precedes norm and rotation, so the raw key gets neither
    ggml_tensor * k_raw = k_raw_in ? k_raw_in : build_lora_mm(model.layers[il].index_k_proj, cur,
            model.layers[il].index_k_proj_s, model.layers[il].index_k_proj_in_s);
    cb(k_raw, "indexer_k_raw", il);

    ggml_tensor * pzero  = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, idx_dim, n_tokens), 0.0f);
    ggml_tensor * packed = ggml_reshape_3d(ctx0, ggml_concat(ctx0, k_raw, pzero, 0), 2*idx_dim, 1, n_tokens);
    ggml_build_forward_expand(gf, mctx_idx->cpy_k(ctx0, packed, inp_kpool->k_idxs, il));

    // the raw keys and the persistent pooled slots, see llama_memory_hybrid_idx::mem_idx_stale
    auto kpool_cache = mctx_hyb->get_kpool_access(ctx0, il, idx_dim);

    // pool only the blocks this ubatch completes or regroups
    ggml_tensor * rows = kpool_cache.gather_key_gate(ggml_reshape_1d(ctx0, inp_kpool->new_pool_idxs, kpool*n_new));
    rows = ggml_reshape_3d(ctx0, rows, idx_dim, kpool, n_new);

    // mean over the members; kpool is small, so summing slices beats a transpose plus sum_rows
    ggml_tensor * pooled_new = nullptr;
    for (int64_t i = 0; i < kpool; ++i) {
        ggml_tensor * slice = ggml_view_2d(ctx0, rows, idx_dim, n_new, rows->nb[2], i*rows->nb[1]);
        pooled_new = pooled_new ? ggml_add(ctx0, pooled_new, slice) : ggml_cont(ctx0, slice);
    }
    pooled_new = ggml_scale(ctx0, pooled_new, 1.0f/(float) kpool);
    pooled_new = build_norm(pooled_new, model.layers[il].index_k_norm, nullptr, LLM_NORM_RMS, il);

    pooled_new = ggml_reshape_3d(ctx0, pooled_new, idx_dim, 1, n_new);
    pooled_new = ggml_rope_multi(ctx0, pooled_new, inp_kpool->new_pool_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow);
    pooled_new = ggml_reshape_2d(ctx0, pooled_new, idx_dim, n_new);
    cb(pooled_new, "indexer_pool_k_new", il);

    // scatter the fresh pooled keys into their rep rows, then gather all n_pool of them by cell:
    // the older pools come from the rows earlier ubatches wrote
    ggml_build_forward_expand(gf, kpool_cache.scatter_pooled(pooled_new, inp_kpool->new_pool_rep));
    // Preserve the fork's all-cell shortcut, but keep both raw and pooled
    // index writes live so a later sparse graph can reuse this history.
    // The budget, not the currently padded pool count, decides whether every
    // cache cell fits. Early singleton-pool chunks can have fewer pools than
    // the padded KV watermark even though the budget already covers it all.
    if ((uint64_t) hparams.indexer_top_k + kpool - 1 >= inp_kpool->n_kv) {
        return nullptr;
    }
    const int64_t n_pool = inp_kpool->pool_cells->ne[0];
    ggml_tensor * pooled = kpool_cache.gather_pooled(inp_kpool->pool_cells);
    pooled = ggml_reshape_3d(ctx0, pooled, idx_dim, 1, n_pool);
    cb(pooled, "indexer_k", il);

    ggml_tensor * q = q_idx_in ? q_idx_in : build_lora_mm(model.layers[il].index_q_proj, cur,
            model.layers[il].index_q_proj_s, model.layers[il].index_q_proj_in_s);
    q = ggml_reshape_3d(ctx0, q, idx_dim, n_idx_h, n_tokens);
    q = build_norm(q, model.layers[il].index_q_norm, nullptr, LLM_NORM_RMS, il);
    q = ggml_rope_multi(ctx0, q, inp_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow);
    cb(q, "indexer_q", il);

    // the reference sums the rectified head scores unweighted, scaled by 1/sqrt(head_dim),
    // which is the lightning indexer with every head weight set to that scale
    ggml_tensor * weights = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_idx_h, n_tokens), 1.0f/sqrtf((float) idx_dim));
    ggml_tensor * score = ggml_lightning_indexer(ctx0, q, pooled, weights, inp_kpool->pool_mask); // [n_pool, n_tokens]
    res->add_fused_node({LLM_FUSED_OP_LIGHTNING_INDEXER, score, il});
    cb(score, "indexer_score", il);

    const int64_t n_top_pool = std::min<int64_t>(n_pool, hparams.indexer_top_k / kpool);
    ggml_tensor * top_k = ggml_top_k(ctx0, score, n_top_pool); // [n_top_pool, n_tokens], unordered
    cb(top_k, "indexer_top_k", il);
    // Expand top_k and kq_mask before sel_idx/live so the entire post-top_k
    // selection+live+scatter+add(kq_mask) subgraph is contiguous across all QSA layers
    // (including the first QSA layer, so kq_mask is not inserted between v4 and ADD(v4, kq_mask)).
    ggml_build_forward_expand(gf, top_k);
    ggml_build_forward_expand(gf, kq_mask);

    // the top blocks, then the incomplete tail with n_kv for missing cells
    ggml_tensor * sel_idx = ggml_get_rows(ctx0, inp_kpool->pool_idxs,
            ggml_reshape_1d(ctx0, top_k, n_top_pool*n_tokens)); // [kpool, n_top_pool*n_tokens]
    sel_idx = ggml_reshape_2d(ctx0, sel_idx, kpool*n_top_pool, n_tokens);
    if (inp_kpool->tail_idxs) {
        sel_idx = ggml_concat(ctx0, sel_idx, inp_kpool->tail_idxs, 0);
    }
    const int64_t n_sel = sel_idx->ne[0];
    GGML_ASSERT(n_sel == inp_kpool->n_sel);

    // scatter zeros for the selected cells into an all -inf row, each dead slot into its own dump row n_kv + slot
    // seeding from sel_idx ties the scatter storage lifetime to this layer
    const int64_t n_kv = inp_kpool->n_kv;

    // live slots address disjoint cells, but padded pools and missing tail cells share the n_kv sentinel, and
    // top_k fills a short selection with invisible pools that can overlap the tail, so the scatter would write
    // some cells from several threads: map every dead slot to its own dump row, idx = dump + live*(idx - dump)
    // a picked pool is live when visible: a visible score is a rectified sum >= 0, an invisible one is -inf
    ggml_tensor * top_score = ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, score, 1, n_pool, n_tokens), top_k); // [1, n_top_pool, n_tokens]
    ggml_tensor * live_pool = ggml_clamp(ctx0, ggml_scale_bias(ctx0, top_score, 1.0f, 1.0f), 0.0f, 1.0f);
    live_pool = ggml_reshape_2d(ctx0, ggml_repeat_4d(ctx0, live_pool, kpool, n_top_pool, n_tokens, 1), kpool*n_top_pool, n_tokens);
    // a tail cell is live unless it is the n_kv sentinel; hoist live_tail once across all QSA layers
    // and expand immediately so the post-top_k subgraph stays closed for sel_mask_topk fusion.
    ggml_tensor * live = live_pool;
    if (inp_kpool->tail_idxs) {
        if (!qsa_live_tail || qsa_live_tail_src != inp_kpool->tail_idxs || qsa_live_tail_n_kv != n_kv) {
            ggml_tensor * live_tail = ggml_cast(ctx0, inp_kpool->tail_idxs, GGML_TYPE_F32);
            live_tail = ggml_clamp(ctx0, ggml_scale_bias(ctx0, live_tail, -1.0f, (float) n_kv), 0.0f, 1.0f);
            qsa_live_tail      = live_tail;
            qsa_live_tail_src  = inp_kpool->tail_idxs;
            qsa_live_tail_n_kv = n_kv;
            ggml_build_forward_expand(gf, qsa_live_tail);
        }
        live = ggml_concat(ctx0, live_pool, qsa_live_tail, 0); // [n_sel, n_tokens]
    }

    // Gather uses legal cache indices even for dead slots; log(live) supplies
    // -infinity separately, so padding cannot accidentally duplicate a live cell.
    qsa_selected_idxs = ggml_cast(ctx0, ggml_clamp(ctx0,
            ggml_cast(ctx0, sel_idx, GGML_TYPE_F32), 0.0f, (float) (n_kv - 1)), GGML_TYPE_I32);
    qsa_selected_live = live;

    // Pad mask_all row width to a multiple of 8 (16B F16 alignment) while keeping only a 1-row
    // leaf tensor (via repeat_4d + reshape_3d) so ggml_gallocr does not pin 48 MiB/layer of
    // unread leaf memory across QSA layers. CUDA fuses the entire subgraph into sel_mask_topk_kernel.
    const int64_t n_mask_row = GGML_PAD(n_kv + n_sel, 8);
    ggml_tensor * mask_all = ggml_new_tensor_4d(ctx0, kq_mask->type, n_mask_row, 1, 1, 1);
    mask_all = ggml_fill(ctx0, mask_all, -INFINITY);
    mask_all = ggml_repeat_4d(ctx0, mask_all, n_mask_row, n_tokens, 1, 1);
    mask_all = ggml_reshape_3d(ctx0, mask_all, 1, n_mask_row, n_tokens);

    ggml_tensor * zeros = ggml_new_tensor_4d(ctx0, kq_mask->type, n_sel, 1, 1, 1);
    zeros = ggml_fill(ctx0, zeros, 0.0f);
    zeros = ggml_repeat_4d(ctx0, zeros, n_sel, n_tokens, 1, 1);
    zeros = ggml_reshape_3d(ctx0, zeros, 1, n_sel, n_tokens);

    // dump rows n_kv + slot as a cumulative sum: the meta backend cannot split an arange, which has no source
    ggml_tensor * dump  = ggml_scale_bias(ctx0, ggml_cumsum(ctx0, ggml_fill(ctx0, live, 1.0f)), 1.0f, (float) (n_kv - 1));
    ggml_tensor * idx_f = ggml_cast(ctx0, sel_idx, GGML_TYPE_F32);
    idx_f   = ggml_add(ctx0, ggml_mul(ctx0, ggml_sub(ctx0, idx_f, dump), live), dump);
    sel_idx = ggml_cast(ctx0, idx_f, GGML_TYPE_I32);

    ggml_tensor * sel = ggml_set_rows(ctx0, mask_all, zeros, ggml_reshape_3d(ctx0, sel_idx, n_sel, n_tokens, 1));

    GGML_ASSERT(kq_mask->ne[0] == n_kv && kq_mask->ne[1]*kq_mask->ne[2]*kq_mask->ne[3] == n_tokens);
    const size_t row = sel->nb[2];
    sel = ggml_view_4d(ctx0, sel, n_kv, kq_mask->ne[1], kq_mask->ne[2], kq_mask->ne[3],
            row, row*kq_mask->ne[1], row*kq_mask->ne[1]*kq_mask->ne[2], 0);
    sel = ggml_add(ctx0, sel, kq_mask);
    cb(sel, "indexer_sel", il);

    return sel;
}

// Dense GQA self-attention over the cells that the QSA mask keeps.
ggml_tensor * llama_model_qwen4exp::graph::build_attn_qsa(
        llm_graph_input_attn_kv * inp,
        ggml_tensor *             q_cur,
        ggml_tensor *             k_cur,
        ggml_tensor *             v_cur,
        ggml_tensor *             sel,
        int64_t                   n_sel,
        float                     kq_scale,
        int                       il) {
    // rotate q/k/v before they reach a quantized cache, as the dense path does. the indexer
    // has already scored with its own query in build_qsa_sel, so the selection is unaffected.
    q_cur = inp->mctx->scale_query(ctx0, q_cur, il);
    if (inp->self_k_rot) {
        q_cur = llama_mul_mat_hadamard(ctx0, q_cur, inp->self_k_rot);
        k_cur = llama_mul_mat_hadamard(ctx0, k_cur, inp->self_k_rot);
    }

    if (inp->self_v_rot) {
        v_cur = llama_mul_mat_hadamard(ctx0, v_cur, inp->self_v_rot);
    }

    // Keep k_cur adjacent to cpy_k and v_cur adjacent to cpy_v so CUDA fuses FWHT -> Q8_0 SET_ROWS.
    ggml_build_forward_expand(gf, q_cur);

    const auto * mctx_cur = inp->mctx;

    // store to KV cache
    {
        const auto & k_idxs = inp->get_k_idxs();
        const auto & v_idxs = inp->get_v_idxs();

        ggml_build_forward_expand(gf, k_cur);
        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il));
        ggml_build_forward_expand(gf, v_cur);
        ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, v_cur, v_idxs, il));
    }

    // the selection mask already carries the causal mask
    ggml_tensor * kq_mask = inp->get_kq_mask();
    ggml_tensor * mask    = ggml_reshape_4d(ctx0, sel, kq_mask->ne[0], kq_mask->ne[1], kq_mask->ne[2], kq_mask->ne[3]);
    cb(mask, "kq_mask_qsa", il);

    ggml_tensor * q = q_cur;
    ggml_tensor * k = mctx_cur->get_k(ctx0, il);
    ggml_tensor * v = mctx_cur->get_v(ctx0, il);

    const int64_t original_head_dim = q->ne[0];
    const bool head_padded = original_head_dim < k->ne[0];
    if (head_padded) {
        q = ggml_pad(ctx0, q, k->ne[0] - original_head_dim, 0, 0, 0);
    }
    const int64_t n_tps = mask->ne[1];
    ggml_tensor * cur = cparams.flash_attn && 4*n_tps*n_sel < mctx_cur->get_n_kv()
        ? build_qsa_gather(inp, q, kq_scale, il)
        : build_attn_mha(q, k, v, nullptr, mask, nullptr, nullptr, n_sel, kq_scale, il);
    cb(cur, "kqv_out", il);

    // Preserve the attention owner's full inverse, including Turbo/VBR WHT
    // and mean restoration, not just the optional upstream Hadamard tensor.
    cur = build_attn_v_unrotate(cur, v, inp->self_v_rot, inp->self_vmean, il);
    if (head_padded) {
        const int64_t n_head_q = cur->ne[0] / k->ne[0];
        const int64_t n_tok = cur->ne[1];
        cur = ggml_reshape_3d(ctx0, cur, k->ne[0], n_head_q, n_tok);
        cur = ggml_view_3d(ctx0, cur, original_head_dim, n_head_q, n_tok, cur->nb[1], cur->nb[2], 0);
        cur = ggml_reshape_2d(ctx0, ggml_cont(ctx0, cur), original_head_dim*n_head_q, n_tok);
    }

    return cur;
}

// Gather one selected K/V window per query. At long context this makes attention traffic follow
// the fixed QSA budget instead of the complete cache length.
ggml_tensor * llama_model_qwen4exp::graph::build_qsa_gather(
        llm_graph_input_attn_kv * inp,
        ggml_tensor *             q_cur,
        float                     kq_scale,
        int                       il) {
    const auto * mctx_cur = inp->mctx;

    const auto * kq = inp->get_kq_mask();
    const int64_t width    = qsa_selected_idxs->ne[0];
    const int64_t n_tps    = kq->ne[1];
    const int64_t n_stream = kq->ne[3];
    ggml_tensor * top_k = ggml_reshape_4d(ctx0, qsa_selected_idxs, width, n_tps, 1, n_stream);
    const int64_t n_q      = n_tps*n_stream;

    ggml_tensor * k_all = mctx_cur->get_k(ctx0, il);
    ggml_tensor * v_all = mctx_cur->get_v(ctx0, il);
    const int64_t n_kv = k_all->ne[2];

    // 0 for live slots, -inf for dead ones; expanded first so the K/V/mask gathers through attention stay one
    // closed interval that a backend can fuse
    ggml_tensor * live_bias = ggml_log(ctx0, qsa_selected_live);
    ggml_build_forward_expand(gf, live_bias);

    // All heads belonging to a cell are adjacent, so each gather row is one complete cell.
    ggml_tensor * k_cells = ggml_view_3d(ctx0, k_all, k_all->ne[0]*k_all->ne[1], n_kv, n_stream,
            k_all->nb[2], k_all->nb[3], 0);
    ggml_tensor * v_cells = ggml_view_3d(ctx0, v_all, v_all->ne[0]*v_all->ne[1], n_kv, n_stream,
            v_all->nb[2], v_all->nb[3], 0);

    // The ubatch lays each stream's queries contiguously, matching top_k's stream dimension.
    ggml_tensor * idx_stream = ggml_reshape_2d(ctx0, top_k, width*n_tps, n_stream);
    ggml_tensor * k_sel = ggml_get_rows(ctx0, k_cells, idx_stream);
    ggml_tensor * v_sel = ggml_get_rows(ctx0, v_cells, idx_stream);

    k_sel = ggml_reshape_4d(ctx0, k_sel, k_all->ne[0], k_all->ne[1], width, n_q);
    v_sel = ggml_reshape_4d(ctx0, v_sel, v_all->ne[0], v_all->ne[1], width, n_q);

    // GET_ROWS materializes a static Turbo cache as F32, but its K rows are still in the
    // rotated storage domain. The ordinary F32 attention below cannot infer that provenance,
    // so restore K to the original domain just as the non-gather Turbo attention kernels do.
    // Dynamic VBR exposes reconstructed F16 K and therefore deliberately does not enter here.
    if (ggml_is_turbo_kv_type(k_all->type)) {
        k_sel = ggml_turbo_wht(ctx0, k_sel, 1);
    }

    cb(k_sel, "qsa_k_sel", il);
    cb(v_sel, "qsa_v_sel", il);

    // Gather the ordinary causal/reachability mask at the same selected cells.
    ggml_tensor * kq_mask = inp->get_kq_mask();
    GGML_ASSERT(kq_mask->nb[3] == kq_mask->nb[1]*n_tps);

    if (!qsa_mask_cells || qsa_mask_cells->view_src != kq_mask) {
        qsa_mask_cells = ggml_view_3d(ctx0, kq_mask, 1, n_kv, n_q, kq_mask->nb[0], kq_mask->nb[1], 0);
    }
    GGML_ASSERT(qsa_mask_cells->ne[1] == n_kv && qsa_mask_cells->ne[2] == n_q);
    ggml_tensor * idx_query = ggml_reshape_3d(ctx0, top_k, width, n_q, 1);
    ggml_tensor * mask = ggml_get_rows(ctx0, qsa_mask_cells, idx_query);
    mask = ggml_add(ctx0, ggml_reshape_2d(ctx0, mask, width, n_q), live_bias);
    mask = ggml_cast(ctx0, ggml_reshape_4d(ctx0, mask, width, 1, 1, n_q), GGML_TYPE_F16);
    cb(mask, "qsa_mask_sel", il);

    return build_attn_mha(q_cur, k_sel, v_sel, nullptr, mask, nullptr, nullptr, 0, kq_scale, il);
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_attn(
        llm_graph_input_attn_kv * inp,
        const llama_memory_hybrid_idx_context * mctx_hyb,
        llm_graph_input_kpool *   inp_kpool,
        ggml_tensor *             cur,
        ggml_tensor *             inp_pos,
        int *                     sections,
        int                       il) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    // indexer reads the same block input as q/k/v; no cache or no ratio means dense
    const bool qsa = inp_kpool != nullptr &&
                     hparams.dsv4_compress_ratios[il] > 0;

    static const bool qsa_bundle_idx = [] {
        const char * e = std::getenv("LLAMA_QSA_BUNDLE_IDX");
        return e == nullptr || std::atoi(e) != 0;
    }();

    ggml_tensor * k_raw_pre = nullptr;
    ggml_tensor * q_idx_pre = nullptr;
    ggml_tensor * Qcur_full = nullptr;
    ggml_tensor * Kcur      = nullptr;
    ggml_tensor * Vcur      = nullptr;
    ggml_tensor * sel       = nullptr;

    if (qsa && qsa_bundle_idx && n_tokens <= 16) {
        // Schedule indexer k (+ indexer q when sparse) contiguously with Q/K/V so multi-GEMV
        // fusion executes all 4-5 shared-input projections in a single kernel launch.
        k_raw_pre = build_lora_mm(model.layers[il].index_k_proj, cur,
                model.layers[il].index_k_proj_s, model.layers[il].index_k_proj_in_s);
        const bool need_q_idx = (uint64_t) hparams.indexer_top_k + inp_kpool->kpool - 1 < inp_kpool->n_kv;
        if (need_q_idx) {
            q_idx_pre = build_lora_mm(model.layers[il].index_q_proj, cur,
                    model.layers[il].index_q_proj_s, model.layers[il].index_q_proj_in_s);
        }
        Qcur_full = build_lora_mm(model.layers[il].wq, cur, model.layers[il].wq_s, model.layers[il].wq_in_s);
        cb(Qcur_full, "Qcur_full", il);
        Kcur = build_lora_mm(model.layers[il].wk, cur, model.layers[il].wk_s, model.layers[il].wk_in_s);
        cb(Kcur, "Kcur", il);
        Vcur = build_lora_mm(model.layers[il].wv, cur, model.layers[il].wv_s, model.layers[il].wv_in_s);
        cb(Vcur, "Vcur", il);

        ggml_build_forward_expand(gf, k_raw_pre);
        if (q_idx_pre) {
            ggml_build_forward_expand(gf, q_idx_pre);
        }
        ggml_build_forward_expand(gf, Qcur_full);
        ggml_build_forward_expand(gf, Kcur);
        ggml_build_forward_expand(gf, Vcur);

        sel = build_qsa_sel(mctx_hyb, inp_kpool, cur, inp_pos, inp->get_kq_mask(), sections, il, k_raw_pre, q_idx_pre);
    } else {
        sel = qsa ? build_qsa_sel(mctx_hyb, inp_kpool, cur, inp_pos, inp->get_kq_mask(), sections, il) : nullptr;

        // Qwen3Next uses a single Q projection that outputs query + gate
        Qcur_full = build_lora_mm(model.layers[il].wq, cur, model.layers[il].wq_s, model.layers[il].wq_in_s); // [ (n_embd_head * 2) * n_head, n_tokens ]
        cb(Qcur_full, "Qcur_full", il);

        Kcur = build_lora_mm(model.layers[il].wk, cur, model.layers[il].wk_s, model.layers[il].wk_in_s);
        cb(Kcur, "Kcur", il);

        Vcur = build_lora_mm(model.layers[il].wv, cur, model.layers[il].wv_s, model.layers[il].wv_in_s);
        cb(Vcur, "Vcur", il);

        if (n_tokens <= 16) {
            // Schedule Q/K/V projections contiguously for decode/verify multi-GEMV fusion.
            ggml_build_forward_expand(gf, Qcur_full);
            ggml_build_forward_expand(gf, Kcur);
            ggml_build_forward_expand(gf, Vcur);
        }
    }

    ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head, 0);
    cb(Qcur, "Qcur_reshaped", il);

    Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, nullptr, LLM_NORM_RMS, il);
    cb(Qcur, "Qcur_normed", il);

    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
    Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(Kcur, "Kcur_normed", il);

    ggml_tensor * gate = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
        ggml_element_size(Qcur_full) * n_embd_head);
    cb(gate, "gate_reshaped", il);

    Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

    // Apply IMRoPE
    Qcur = ggml_rope_multi(
            ctx0, Qcur, inp_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow
            );

    Kcur = ggml_rope_multi(
            ctx0, Kcur, inp_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow
            );

    cb(Qcur, "Qcur", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    const float kq_scale = hparams.f_attention_scale == 0.0f ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    if (sel) {
        cur = build_attn_qsa(inp, Qcur, Kcur, Vcur, sel, inp_kpool->n_sel, kq_scale, il);
    } else {
        const bool kv_only = il == (int) hparams.n_layer() && n_outputs == 0 &&
            !cparams.embeddings && (!cparams.embeddings_nextn || cparams.embeddings_nextn_masked);
        cur = build_attn(inp,
                    nullptr, nullptr, nullptr,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il, nullptr, kv_only);
        if (kv_only) {
            return nullptr;
        }
    }
    cb(cur, "attn_pregate", il);

    ggml_tensor * gate_sigmoid = ggml_sigmoid(ctx0, gate);
    cb(gate_sigmoid, "gate_sigmoid", il);

    cur = ggml_reshape_3d(ctx0, cur, n_embd_head, n_head, n_tokens);
    cur = ggml_mul_inplace(ctx0, cur, gate_sigmoid);
    cur = ggml_reshape_2d(ctx0, cur, n_embd_head * n_head, n_tokens);
    cb(cur, "attn_gated", il);

    cur = build_lora_mm(model.layers[il].wo, cur, model.layers[il].wo_s, model.layers[il].wo_in_s);
    cb(cur, "attn_output", il);

    return cur;
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_attn_linear(
        llm_graph_input_rs * inp,
        ggml_tensor *        cur,
        int                  il) {
    const auto * mctx_cur = inp->mctx;

    const int64_t d_inner      = hparams.ssm_d_inner;
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t head_k_dim   = hparams.ssm_d_state;
    const int64_t num_k_heads  = hparams.ssm_n_group;
    const int64_t num_v_heads  = hparams.ssm_dt_rank;
    const int64_t head_v_dim   = hparams.ssm_d_state;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    GGML_ASSERT(n_seqs != 0);
    GGML_ASSERT(ubatch.equal_seqs());
    GGML_ASSERT(ubatch.n_tokens == n_seq_tokens * n_seqs);
    GGML_ASSERT(head_v_dim * num_v_heads == d_inner);

    ggml_tensor * beta  = nullptr;
    ggml_tensor * alpha = nullptr;
    if (model.layers[il].ssm_beta_alpha_cat) {
        // beta and alpha read the same input: one matmul, then the beta rows and the alpha rows
        ggml_tensor * ba = build_lora_mm(model.layers[il].ssm_beta_alpha_cat, cur);
        cb(ba, "beta_alpha", il);

        beta  = ggml_view_4d(ctx0, ba, 1, num_v_heads, n_seq_tokens, n_seqs,
                ggml_element_size(ba), ba->nb[1], ba->nb[1] * n_seq_tokens, 0);
        alpha = ggml_view_3d(ctx0, ba, num_v_heads, n_seq_tokens, n_seqs,
                ba->nb[1], ba->nb[1] * n_seq_tokens, ggml_row_size(ba->type, num_v_heads));
    } else {
        beta = build_lora_mm(model.layers[il].ssm_beta, cur, model.layers[il].ssm_beta_s, model.layers[il].ssm_beta_in_s);
        beta = ggml_reshape_4d(ctx0, beta, 1, num_v_heads, n_seq_tokens, n_seqs);

        alpha = build_lora_mm(model.layers[il].ssm_alpha, cur, model.layers[il].ssm_alpha_s, model.layers[il].ssm_alpha_in_s);
        alpha = ggml_reshape_3d(ctx0, alpha, num_v_heads, n_seq_tokens, n_seqs);
    }
    cb(beta, "beta", il);
    cb(alpha, "alpha", il);

    beta = ggml_sigmoid(ctx0, beta);
    cb(beta, "beta_sigmoid", il);

    ggml_tensor * alpha_biased   = ggml_add(ctx0, alpha, model.layers[il].ssm_dt);
    ggml_tensor * alpha_softplus = ggml_softplus(ctx0, alpha_biased);
    cb(alpha_softplus, "a_softplus", il);

    ggml_tensor * gate = ggml_mul(ctx0, alpha_softplus, model.layers[il].ssm_a);  // -A_log.exp() * softplus
    cb(gate, "gate", il);

    gate = ggml_reshape_4d(ctx0, gate, 1, num_v_heads, n_seq_tokens, n_seqs);

    // For decode/verify (T=1..16), emit recurrent gates (gate then beta, matching qwen35_recurrent_gates
    // fusion order) before qkvz so the CUDA backend can fork gates onto aux stream 1 concurrently with qkvz + conv.
    if (n_seq_tokens * n_seqs >= 1 && n_seq_tokens * n_seqs <= 16) {
        ggml_build_forward_expand(gf, gate);
        ggml_build_forward_expand(gf, beta);
    }

    auto qkvz = build_qkvz(cur, il);
    ggml_tensor * qkv_mixed = qkvz.first;
    ggml_tensor * z         = qkvz.second;
    if (!model.layers[il].wqkv_z && z != nullptr) {
        // Schedule z before GDN so CUDA FLA unpack can fuse sigmoid(z) and BF16 output;
        // for decode/verify, also schedule wqkv immediately after z for multi-GEMV fusion.
        ggml_build_forward_expand(gf, z);
        if (n_seq_tokens * n_seqs <= 16 && qkv_mixed != nullptr &&
                qkv_mixed->op == GGML_OP_RESHAPE && qkv_mixed->src[0] != nullptr) {
            ggml_build_forward_expand(gf, qkv_mixed->src[0]);
        }
    }

    ggml_tensor * conv_states_all = mctx_cur->get_r_l(il);
    ggml_tensor * ssm_states_all  = mctx_cur->get_s_l(il);

    ggml_tensor * conv_kernel      = model.layers[il].ssm_conv1d;
    const int64_t conv_kernel_size = conv_kernel->ne[0];

    // the channels must match how load_arch_tensors sizes wqkv, not ssm_d_inner
    const int64_t conv_channels    = head_k_dim * num_k_heads * 2 + head_v_dim * num_v_heads;

    ggml_tensor * state = build_rs_in(inp, ssm_states_all, hparams.n_embd_s(), n_seqs, /*multi_token_view =*/ true);
    state = ggml_reshape_4d(ctx0, state, head_v_dim, head_v_dim, num_v_heads, n_seqs);
    cb(state, "state_predelta", il);

    ggml_tensor * conv_input = build_conv_state_at(inp, conv_states_all, qkv_mixed,
            conv_kernel_size - 1, conv_channels, il);

    ggml_tensor * conv_output_proper = ggml_ssm_conv(ctx0, conv_input, conv_kernel);
    cb(conv_output_proper, "conv_output_raw", il);

    ggml_tensor * conv_output_silu = ggml_silu(ctx0, conv_output_proper);
    cb(conv_output_silu, "conv_output_silu", il);

    ggml_tensor * conv_qkv_mix = conv_output_silu;

    int64_t nb1_qkv = ggml_row_size(conv_qkv_mix->type, conv_channels);

    // Extract the convolved Q, K, V from conv_output
    ggml_tensor * q_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_k_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            0);

    ggml_tensor * k_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_k_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            head_k_dim * num_k_heads * ggml_element_size(conv_qkv_mix));

    ggml_tensor * v_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_v_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            ggml_row_size(conv_qkv_mix->type, 2 * head_k_dim * num_k_heads));

    cb(q_conv, "q_conv", il);
    cb(k_conv, "k_conv", il);
    cb(v_conv, "v_conv", il);

    const float eps_norm = hparams.f_norm_rms_eps;

    q_conv = build_gdn_l2_norm(ctx0, q_conv, eps_norm);
    k_conv = build_gdn_l2_norm(ctx0, k_conv, eps_norm);

    // repeat to match shapes when head keys != value keys; unneeded with the fused GDN
    if (num_k_heads != num_v_heads && (!cparams.fused_gdn_ar || !cparams.fused_gdn_ch)) {
        GGML_ASSERT(num_v_heads % num_k_heads == 0);
        q_conv = ggml_repeat_4d(ctx0, q_conv, head_k_dim, num_v_heads, n_seq_tokens, n_seqs);
        k_conv = ggml_repeat_4d(ctx0, k_conv, head_k_dim, num_v_heads, n_seq_tokens, n_seqs);
    }

    cb(q_conv, "q_conv_predelta", il);
    cb(k_conv, "k_conv_predelta", il);
    cb(v_conv, "v_conv_predelta", il);

    ggml_tensor * output = build_recurrent_attn(inp, ssm_states_all, q_conv, k_conv, v_conv, gate, beta, state, il);

    ggml_tensor * z_2d = ggml_view_4d(ctx0, z, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
            ggml_row_size(z->type, head_v_dim), z->nb[1], z->nb[1] * n_seq_tokens, 0);

    // gated normalization, as self.norm(core_attn_out, z) in the reference
    ggml_tensor * attn_out_norm = build_norm_gated(output, model.layers[il].ssm_norm, z_2d, il);

    ggml_tensor * final_output = ggml_reshape_2d(ctx0, attn_out_norm, head_v_dim * num_v_heads, n_seq_tokens * n_seqs);
    cb(final_output, "final_output", il);

    cur = build_lora_mm(model.layers[il].ssm_out, final_output, model.layers[il].ssm_out_s, model.layers[il].ssm_out_in_s);
    cb(cur, "linear_attn_out", il);

    cur = ggml_reshape_2d(ctx0, cur, n_embd, n_seq_tokens * n_seqs);

    return cur;
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_ffn(ggml_tensor * cur, const int il) {
    if (model.layers[il].ffn_gate_inp == nullptr) {
        cur = build_ffn(cur,
            model.layers[il].ffn_up,   NULL, NULL,
            model.layers[il].ffn_gate, NULL, NULL,
            model.layers[il].ffn_down, NULL, NULL,
            NULL,
            LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(cur, "ffn_out", il);
        return cur;
    }

    // For EXL3 MoE, place the shared-expert MLP immediately after routed MoE so
    // exl3_moe_mix can fuse routed MoE -> shared MLP -> shared_gate_add -> hc_post.
    // For all other quant formats (GGUF/NVFP4/etc.), place the independent shared-expert
    // MLP before routed MoE so it forks onto aux stream 1 concurrently with router + MoE
    // gate/up and fuses shared_gate_add + hc_post directly into moe_down_reduce.
    const bool shexp_after_moe = model.layers[il].ffn_down_exps != nullptr &&
                                 ggml_type_is_exl3(model.layers[il].ffn_down_exps->type);
    auto build_shexp = [&]() -> ggml_tensor * {
        if (model.layers[il].ffn_up_shexp == nullptr) {
            return nullptr;
        }
        ggml_tensor * se =
            build_ffn(cur,
                model.layers[il].ffn_up_shexp, NULL, model.layers[il].ffn_up_shexp_s,
                model.layers[il].ffn_gate_shexp, NULL, model.layers[il].ffn_gate_shexp_s,
                model.layers[il].ffn_down_shexp, NULL, model.layers[il].ffn_down_shexp_s,
                NULL,
                LLM_FFN_SILU, LLM_FFN_PAR, il,
                model.layers[il].ffn_up_shexp_in_s, model.layers[il].ffn_gate_shexp_in_s, model.layers[il].ffn_down_shexp_in_s);
        cb(se, "ffn_shexp", il);
        ggml_build_forward_expand(gf, se);
        return se;
    };

    ggml_tensor * ffn_shexp = shexp_after_moe ? nullptr : build_shexp();

    ggml_tensor * moe_out =
        build_moe_ffn(cur,
            model.layers[il].ffn_gate_inp,
            model.layers[il].ffn_up_exps,
            model.layers[il].ffn_gate_exps,
            model.layers[il].ffn_down_exps,
            nullptr,
            n_expert, cparams.warmup ? n_expert : hparams.n_expert_used(il),
            LLM_FFN_SILU, true,
            hparams.expert_weights_scale,
            LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, il,
            nullptr, model.layers[il].ffn_gate_up_exps,
            model.layers[il].ffn_up_exps_s,
            model.layers[il].ffn_gate_exps_s,
            model.layers[il].ffn_down_exps_s,
            nullptr,
            model.layers[il].ffn_up_exps_in_s,
            model.layers[il].ffn_gate_exps_in_s,
            model.layers[il].ffn_down_exps_in_s);
    cb(moe_out, "ffn_moe_out", il);

    if (shexp_after_moe) {
        ffn_shexp = build_shexp();
    }

    // shared experts, as in the Qwen3Next reference
    if (ffn_shexp != nullptr) {
        // shared expert has its own sigmoided gate (ffn_gate_inp_shexp, one value per token)
        ggml_tensor * shared_gate = build_lora_mm(model.layers[il].ffn_gate_inp_shexp, cur);
        cb(shared_gate, "shared_expert_gate", il);

        shared_gate = ggml_sigmoid(ctx0, shared_gate);
        cb(shared_gate, "shared_expert_gate_sigmoid", il);

        ffn_shexp = ggml_mul(ctx0, ffn_shexp, shared_gate);
        cb(ffn_shexp, "ffn_shexp_gated", il);

        cur = ggml_add(ctx0, moe_out, ffn_shexp);
        cb(cur, "ffn_out", il);
    } else {
        cur = moe_out;
    }

    return cur;
}

// PLE n-gram hash embedding: each token gathers ple_n_heads rows of a shared table.
//   mixed_n = (t[p]*m[0]) ^ ... ^ (t[p-n+1]*m[n-1]);  row = mixed_n % vocab[h] + offset[h]
// The hash runs host-side because ggml has no int64 and no xor. EOS resets the window.

class llm_graph_input_qwen4exp_ple : public llm_graph_input_i {
public:
    llm_graph_input_qwen4exp_ple(const llama_model & model,
                        const llama_kv_cache_context * mctx) : model(model),
                        pmodel(static_cast<const llama_model_qwen4exp &>(model)), mctx(mctx) {}
    virtual ~llm_graph_input_qwen4exp_ple() {
        if (pinned_buf != nullptr) {
            ggml_backend_buffer_free(pinned_buf);
            pinned_buf = nullptr;
        }
    }

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override {
        mctx = static_cast<const llama_memory_hybrid_idx_context *>(params.mctx)->get_attn();
        const int64_t n = rows ? rows->ne[0] : emb->ne[1];
        return n == (int64_t) pmodel.hparams.ple_n_heads * params.ubatch.n_tokens;
    }

    // one of the two: the row ids to gather from the mapped table, or the rows already read
    ggml_tensor * rows = nullptr;   // I32 [ple_n_heads * n_tokens]
    ggml_tensor * emb  = nullptr;   // F32 [ple_head_dim, ple_n_heads * n_tokens]

    const llama_model & model;
    const llama_model_qwen4exp & pmodel;

    // the predecessor tokens live in the attention KV cells (ext.tok)
    const llama_kv_cache_context * mctx;

    // scratch, reused across set_input() calls
    std::vector<llama_token> prev;
    llama_mmap::ranges spans;
    std::vector<uint8_t> raw;
    std::vector<int32_t> idx_buf;
    std::vector<float>   host_emb;
    ggml_backend_buffer_t pinned_buf   = nullptr;
    size_t                pinned_bytes = 0;
    bool                  madv_done    = false;
    float fp8_lut[256] = {};
    bool  fp8_lut_ready = false;
    bool fold_scale = false;
    bool fold_bias  = false;

private:
    void read_rows(const std::vector<int32_t> & idx);
};

// Persistent lightweight thread pool for parallel PLE minor-page-fault gather on decode (e.g. T=8 -> 128 rows).
// Spins briefly between active decode rounds (< 1 us wakeup) and sleeps cleanly on CV when idle.
struct qwen4exp_ple_pool {
    static constexpr size_t MAX_WORKERS = 7; // + caller = up to 8 threads
    std::vector<std::thread> workers;
    std::mutex               mu;
    std::mutex               run_mu;
    std::condition_variable  cv;
    uint64_t                 next_gen = 0;
    std::atomic<uint64_t>    gen{0};
    std::atomic<size_t>      remaining{0};
    std::atomic<bool>        stop{false};

    const std::function<void(size_t, size_t)> * cur_fn = nullptr;
    size_t cur_n_items   = 0;

    static void cpu_pause() {
#if defined(__x86_64__) || defined(_M_X64)
        _mm_pause();
#elif defined(__aarch64__)
        asm volatile("yield");
#else
        std::this_thread::yield();
#endif
    }

    qwen4exp_ple_pool() {
        const unsigned hc = std::thread::hardware_concurrency();
        const size_t nw = (hc >= 4) ? std::min<size_t>(MAX_WORKERS, (size_t) hc - 1) : 0;
        for (size_t wi = 0; wi < nw; ++wi) {
            auto work = [this, wi]() {
                uint64_t seen = 0;
                int64_t last_active = ggml_time_us();
                for (;;) {
                    uint64_t g = gen.load(std::memory_order_acquire);
                    while (g == seen) {
                        if (stop.load(std::memory_order_relaxed)) {
                            return;
                        }
                        if (ggml_time_us() - last_active < 15000) {
                            for (int p = 0; p < 32; ++p) { cpu_pause(); }
                            g = gen.load(std::memory_order_acquire);
                            continue;
                        }
                        {
                            std::unique_lock<std::mutex> lk(mu);
                            cv.wait(lk, [&]() {
                                return gen.load(std::memory_order_acquire) != seen ||
                                       stop.load(std::memory_order_relaxed);
                            });
                        }
                        g = gen.load(std::memory_order_acquire);
                        if (stop.load(std::memory_order_relaxed)) {
                            return;
                        }
                    }
                    seen = g;
                    // An inactive worker can lag by several jobs. It must decide
                    // whether to participate without touching a newer job's state.
                    const size_t nt = g & 0xffu;
                    const size_t tid = wi + 1;
                    if (tid < nt) {
                        const size_t per = (cur_n_items + nt - 1) / nt;
                        const size_t k0  = tid * per;
                        const size_t k1  = std::min(cur_n_items, k0 + per);
                        if (k0 < k1) {
                            (*cur_fn)(k0, k1);
                        }
                        remaining.fetch_sub(1, std::memory_order_release);
                    }
                    last_active = ggml_time_us();
                }
            };
            // Avoid unwinding joinable threads if the host hits its thread limit.
            // run() already bounds participation by the actual pool size.
            try {
                workers.emplace_back(work);
            } catch (const std::system_error &) {
                break;
            } catch (const std::bad_alloc &) {
                break;
            }
        }
    }

    ~qwen4exp_ple_pool() {
        stop.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(mu);
        }
        cv.notify_all();
        for (auto & w : workers) {
            if (w.joinable()) { w.join(); }
        }
    }

    void run(size_t n_items, size_t n_threads, const std::function<void(size_t, size_t)> & fn) {
        const size_t max_t = workers.size() + 1;
        const size_t nt = std::min(n_threads, max_t);
        if (nt <= 1) {
            fn(0, n_items);
            return;
        }
        std::lock_guard<std::mutex> run_lk(run_mu);
        cur_fn        = &fn;
        cur_n_items   = n_items;
        remaining.store(nt - 1, std::memory_order_release);
        {
            // Publish the generation and its thread count together, interlocked
            // with the condition-variable predicate to avoid missed wakeups.
            std::lock_guard<std::mutex> lk(mu);
            gen.store((++next_gen << 8) | nt, std::memory_order_release);
        }
        cv.notify_all();
        const size_t per = (n_items + nt - 1) / nt;
        fn(0, std::min(n_items, per));
        while (remaining.load(std::memory_order_acquire) != 0) {
            cpu_pause();
        }
    }
};

static qwen4exp_ple_pool & qwen4exp_get_ple_pool() {
    static qwen4exp_ple_pool pool;
    return pool;
}

// gather/pread each row into the emb input, converting it to F32 (and optionally folding host scale/bias)
void llm_graph_input_qwen4exp_ple::read_rows(const std::vector<int32_t> & idx) {
    const ggml_tensor * table = pmodel.per_layer_tok_embd;
    const size_t row_size = table->nb[1];
    const int64_t n_dim   = table->ne[0];
    const auto * traits   = ggml_get_type_traits(table->type);

    const bool emb_on_host = ggml_backend_buffer_is_host(emb->buffer);
    float * dst = nullptr;
    const size_t n_floats = idx.size() * (size_t) n_dim;
    const size_t n_bytes  = n_floats * sizeof(float);
    if (emb_on_host) {
        dst = (float *) emb->data;
    } else {
        // Use a pinned host staging buffer when available so ggml_backend_tensor_set
        // avoids pageable bounce copies on multi-GPU META uploads.
        if (n_bytes > pinned_bytes) {
            if (pinned_buf != nullptr) {
                ggml_backend_buffer_free(pinned_buf);
                pinned_buf = nullptr;
                pinned_bytes = 0;
            }
            ggml_backend_buffer_type_t host_buft = nullptr;
            if (emb->buffer) {
                ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(emb->buffer));
                if (dev) {
                    host_buft = ggml_backend_dev_host_buffer_type(dev);
                }
            }
            if (!host_buft) {
                const size_t n_dev = ggml_backend_dev_count();
                for (size_t di = 0; di < n_dev; ++di) {
                    ggml_backend_dev_t dev = ggml_backend_dev_get(di);
                    if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                        host_buft = ggml_backend_dev_host_buffer_type(dev);
                        if (host_buft) {
                            break;
                        }
                    }
                }
            }
            if (host_buft) {
                const size_t alloc_sz = std::max<size_t>(n_bytes, 65536);
                pinned_buf = ggml_backend_buft_alloc_buffer(host_buft, alloc_sz);
                if (pinned_buf) {
                    pinned_bytes = alloc_sz;
                }
            }
        }
        if (pinned_buf != nullptr && n_bytes <= pinned_bytes) {
            dst = (float *) ggml_backend_buffer_get_base(pinned_buf);
        } else {
            host_emb.resize(n_floats);
            dst = host_emb.data();
        }
    }

    auto apply_post = [&](size_t k0, size_t k1) {
        if (!fold_scale && !fold_bias) {
            return;
        }
        const float sc = (fold_scale && pmodel.per_layer_tok_embd_scale)
            ? *(const float *) pmodel.per_layer_tok_embd_scale->data
            : 1.0f;
        const float * bias = (fold_bias && pmodel.per_layer_tok_embd_bias)
            ? (const float *) pmodel.per_layer_tok_embd_bias->data
            : nullptr;
        const int64_t n_heads = pmodel.hparams.ple_n_heads;
        for (size_t k = k0; k < k1; ++k) {
            float * row = dst + k * (size_t) n_dim;
            const float * b = bias ? (bias + (k % (size_t) n_heads) * (size_t) n_dim) : nullptr;
            if (fold_scale && b) {
                for (int64_t d = 0; d < n_dim; ++d) { row[d] = row[d] * sc + b[d]; }
            } else if (fold_scale) {
                for (int64_t d = 0; d < n_dim; ++d) { row[d] *= sc; }
            } else if (b) {
                for (int64_t d = 0; d < n_dim; ++d) { row[d] += b[d]; }
            }
        }
    };

    if (pmodel.ple_fd >= 0) {
#ifdef __linux__
        const size_t n_idx = idx.size();
        raw.resize(n_idx * row_size);

        auto read = [&](size_t k0, size_t k1) {
            for (size_t k = k0; k < k1; ++k) {
                uint8_t * buf = raw.data() + k * row_size;
                const off_t offs = (off_t) (pmodel.ple_offs + (size_t) idx[k] * row_size);
                for (size_t done = 0; done < row_size; ) {
                    const ssize_t n = pread(pmodel.ple_fd, buf + done, row_size - done, offs + done);
                    if (n <= 0) {
                        GGML_ABORT("PLE row read failed: %s", n < 0 ? strerror(errno) : "end of file");
                    }
                    done += n;
                }
                traits->to_float(buf, dst + k * n_dim, n_dim);
            }
            apply_post(k0, k1);
        };

        // Use the persistent spin-wait PLE pool for decode/verify too (e.g. 128 rows for T=8 -> 8 threads x 16 preads)
        static const int ple_threads_env = [] {
            const char * e = getenv("LLAMA_PLE_THREADS");
            return (e && *e) ? std::atoi(e) : 0;
        }();
        const size_t n_threads = (ple_threads_env > 0)
            ? (size_t) ple_threads_env
            : ((n_idx >= 8) ? std::min<size_t>(8, n_idx / 2) : 1);
        if (n_threads <= 1) {
            read(0, n_idx);
        } else {
            qwen4exp_get_ple_pool().run(n_idx, n_threads, read);
        }
#else
        GGML_UNUSED(idx);
        GGML_ABORT("PLE row reads need Linux");
#endif
    } else {
        GGML_ASSERT(table->buffer && ggml_backend_buffer_is_host(table->buffer));
        const uint8_t * base = (const uint8_t *) table->data;
#ifdef __linux__
        if (base != nullptr) {
            static std::mutex s_madv_mu;
            static const void * s_madv_last = nullptr;
            if (base != s_madv_last) {
                std::lock_guard<std::mutex> lk(s_madv_mu);
                if (base != s_madv_last) {
                    const long pg = sysconf(_SC_PAGESIZE);
                    if (pg > 0) {
                        const uintptr_t p_lo = reinterpret_cast<uintptr_t>(base) & ~((uintptr_t) pg - 1U);
                        const size_t    len  = ggml_nbytes(table) + (size_t) (reinterpret_cast<uintptr_t>(base) - p_lo);
                        (void) madvise(reinterpret_cast<void *>(p_lo), len, MADV_RANDOM);
                    }
                    s_madv_last = base;
                }
            }
        }
#endif
        const size_t n_idx = idx.size();
        const float * bias = (fold_bias && pmodel.per_layer_tok_embd_bias)
            ? (const float *) pmodel.per_layer_tok_embd_bias->data
            : nullptr;
        const int64_t n_heads = pmodel.hparams.ple_n_heads;

        if (table->type == GGML_TYPE_F8_E4M3) {
            if (!fp8_lut_ready) {
                uint8_t all_bytes[256];
                for (int b = 0; b < 256; ++b) { all_bytes[b] = (uint8_t) b; }
                traits->to_float(all_bytes, fp8_lut, 256);
                const float sc = (fold_scale && pmodel.per_layer_tok_embd_scale)
                    ? *(const float *) pmodel.per_layer_tok_embd_scale->data
                    : 1.0f;
                if (fold_scale && sc != 1.0f) {
                    for (int b = 0; b < 256; ++b) { fp8_lut[b] *= sc; }
                }
                fp8_lut_ready = true;
            }
            auto gather_fp8 = [&](size_t k0, size_t k1) {
#if defined(__GNUC__) || defined(__clang__)
                const size_t pf_end = std::min(k1, k0 + 256);
                for (size_t k = k0; k < pf_end; ++k) {
                    const uint8_t * p = base + (size_t) idx[k] * row_size;
                    __builtin_prefetch(p, 0, 0);
                    if (row_size > 64) {
                        __builtin_prefetch(p + 64, 0, 0);
                    }
                }
#endif
                for (size_t k = k0; k < k1; ++k) {
#if defined(__GNUC__) || defined(__clang__)
                    if (k + 256 < k1) {
                        const uint8_t * pn = base + (size_t) idx[k + 256] * row_size;
                        __builtin_prefetch(pn, 0, 0);
                        if (row_size > 64) {
                            __builtin_prefetch(pn + 64, 0, 0);
                        }
                    }
#endif
                    const uint8_t * src_row = base + (size_t) idx[k] * row_size;
                    float * dst_row = dst + k * (size_t) n_dim;
                    if (bias) {
                        const float * b = bias + (k % (size_t) n_heads) * (size_t) n_dim;
                        int64_t d = 0;
                        for (; d + 4 <= n_dim; d += 4) {
                            dst_row[d + 0] = fp8_lut[src_row[d + 0]] + b[d + 0];
                            dst_row[d + 1] = fp8_lut[src_row[d + 1]] + b[d + 1];
                            dst_row[d + 2] = fp8_lut[src_row[d + 2]] + b[d + 2];
                            dst_row[d + 3] = fp8_lut[src_row[d + 3]] + b[d + 3];
                        }
                        for (; d < n_dim; ++d) {
                            dst_row[d] = fp8_lut[src_row[d]] + b[d];
                        }
                    } else {
                        int64_t d = 0;
                        for (; d + 4 <= n_dim; d += 4) {
                            dst_row[d + 0] = fp8_lut[src_row[d + 0]];
                            dst_row[d + 1] = fp8_lut[src_row[d + 1]];
                            dst_row[d + 2] = fp8_lut[src_row[d + 2]];
                            dst_row[d + 3] = fp8_lut[src_row[d + 3]];
                        }
                        for (; d < n_dim; ++d) {
                            dst_row[d] = fp8_lut[src_row[d]];
                        }
                    }
                }
            };
            static const int ple_threads_env = [] {
                const char * e = getenv("LLAMA_PLE_THREADS");
                return (e && *e) ? std::atoi(e) : 0;
            }();
            const size_t n_threads = (ple_threads_env > 0)
                ? (size_t) ple_threads_env
                : ((n_idx >= 32) ? std::min<size_t>(8, n_idx / 16) : 1);
            if (n_threads <= 1) {
                gather_fp8(0, n_idx);
            } else {
                qwen4exp_get_ple_pool().run(n_idx, n_threads, gather_fp8);
            }
        } else {
            auto gather = [&](size_t k0, size_t k1) {
#if defined(__GNUC__) || defined(__clang__)
                const size_t pf_end = std::min(k1, k0 + 256);
                for (size_t k = k0; k < pf_end; ++k) {
                    const uint8_t * p = base + (size_t) idx[k] * row_size;
                    __builtin_prefetch(p, 0, 0);
                    if (row_size > 64) { __builtin_prefetch(p + 64, 0, 0); }
                }
#endif
                for (size_t k = k0; k < k1; ++k) {
                    const uint8_t * src_row = base + (size_t) idx[k] * row_size;
                    float * dst_row = dst + k * (size_t) n_dim;
                    if (table->type == GGML_TYPE_F32) {
                        std::memcpy(dst_row, src_row, (size_t) n_dim * sizeof(float));
                    } else {
                        traits->to_float(src_row, dst_row, n_dim);
                    }
                }
                apply_post(k0, k1);
            };
            const size_t n_threads = std::min<size_t>(8, n_idx / 512);
            if (n_threads <= 1) {
                gather(0, n_idx);
            } else {
                std::vector<std::thread> workers;
                const size_t per = (n_idx + n_threads - 1) / n_threads;
                for (size_t t = 0; t < n_threads; ++t) {
                    workers.emplace_back(gather, t * per, std::min(n_idx, (t + 1) * per));
                }
                for (auto & w : workers) {
                    w.join();
                }
            }
        }
    }

    if (!emb_on_host) {
        ggml_backend_tensor_set(emb, dst, 0, n_bytes);
    }
}

void llm_graph_input_qwen4exp_ple::set_input(const llama_ubatch * ubatch) {
    const auto & hparams = pmodel.hparams;

    // an image arrives as an embd batch, so ubatch->token is null, but every position still needs a row for ggml_get_rows
    // stand in the image token id that the reference hashes, or EOS if the file has no such key
    // gemma3n and gemma4 do the same with a hardcoded row 0 of per_layer_token_embd.
    const llama_token img_tok = hparams.ple_image_token_id != 0
        ? (llama_token) hparams.ple_image_token_id
        : (llama_token) hparams.ple_eos_token_id;
    auto tok_of = [&](int64_t k) -> llama_token {
        const bool is_embd = !ubatch->token || (ubatch->is_mixed() && ubatch->type[k]);
        return is_embd ? img_tok : ubatch->token[k];
    };

    const int64_t n_tokens = ubatch->n_tokens;
    const int64_t n_gram   = hparams.ple_ngram_size;
    const int64_t n_heads  = hparams.ple_n_heads;
    const int64_t per_gram = hparams.ple_heads_per_ngram;
    const int64_t eos      = hparams.ple_eos_token_id;
    const int64_t n_prev   = n_gram - 1;

    idx_buf.resize(static_cast<size_t>(n_heads * n_tokens));
    auto & idx = idx_buf;

    GGML_ASSERT(mctx != nullptr);

    // predecessors come from the KV cells (ext.tok); apply_ubatch() already stored this ubatch, so its own tokens count too
    // Shared text tokens are valid when every owning sequence has the same
    // predecessor window. get_prev_tokens() verifies that invariant and uses
    // the common window; genuinely divergent histories remain ambiguous.
    mctx->get_prev_tokens(*ubatch, n_prev, prev);

    // Wave 20C: Fast consecutive identical n-gram window copy.
    int64_t prev_ctx[LLAMA_MAX_PLE_NGRAM] = {};
    bool have_prev_ctx = false;
    for (int64_t i = 0; i < n_tokens; ++i) {
        // an EOS in the window resets everything at or before it
        // a missing predecessor (before the sequence start, or no cached cell) reads as EOS
        // the EOS of the token itself does not cut its own context, as in the reference
        int64_t ctx[LLAMA_MAX_PLE_NGRAM];
        ctx[0] = tok_of(i);
        bool cut = false;
        for (int64_t s = 1; s < n_gram; ++s) {
            // predecessor s positions back; prev[] is oldest-first, missing entries are LLAMA_TOKEN_NULL
            const llama_token t = cut ? LLAMA_TOKEN_NULL : prev[i*n_prev + (n_prev - s)];
            cut = cut || t < 0 || t == eos;
            ctx[s] = cut ? eos : t;
        }

        bool same_ctx = have_prev_ctx;
        if (same_ctx) {
            for (int64_t s = 0; s < n_gram; ++s) {
                if (ctx[s] != prev_ctx[s]) {
                    same_ctx = false;
                    break;
                }
            }
        }
        if (same_ctx) {
            std::memcpy(&idx[static_cast<size_t>(i * n_heads)],
                        &idx[static_cast<size_t>((i - 1) * n_heads)],
                        static_cast<size_t>(n_heads) * sizeof(int32_t));
            continue;
        }
        for (int64_t s = 0; s < n_gram; ++s) {
            prev_ctx[s] = ctx[s];
        }
        have_prev_ctx = true;

        for (int64_t n = 2; n <= n_gram; ++n) {
            uint64_t mixed = (uint64_t) ctx[0] * hparams.ple_layer_multipliers[0];
            for (int64_t j = 1; j < n; ++j) {
                mixed ^= (uint64_t) ctx[j] * hparams.ple_layer_multipliers[j];
            }
            const int64_t base = (n - 2) * per_gram;
            for (int64_t g = 0; g < per_gram; ++g) {
                const int64_t h_i = base + g;
                idx[i * n_heads + h_i] =
                    (int32_t) (mixed % hparams.ple_head_vocab_sizes[h_i] + hparams.ple_head_offsets[h_i]);
            }
        }
    }

    if (emb) {
        read_rows(idx);
        return;
    }

    // the table is ~27 GB and usually a lazily read mapping: issue every row's read
    // asynchronously so warm mmap hits do not stall on thousands of synchronous madvise calls
    const ggml_tensor * table = pmodel.per_layer_tok_embd;
    if (model.can_prefetch.count(const_cast<ggml_tensor *>(table))) {
        llama_prefetch_rows(table, idx.data(), idx.size(), /*async =*/ true);
    }

    ggml_backend_tensor_set(rows, idx.data(), 0, idx.size()*ggml_element_size(rows));
}

// Read a conv history out of its own recurrent row and write the new tail back.
// The shared build_conv_state cannot do this: qwen4exp has two such rows per layer.
ggml_tensor * llama_model_qwen4exp::graph::build_conv_state_at(
        llm_graph_input_rs * inp,
        ggml_tensor *        conv_states_all,
        ggml_tensor *        x,
        int64_t              state_cols,
        int64_t              channels,
        int                  il) {
    const auto * mctx_cur = inp->mctx;

    const auto kv_head = mctx_cur->get_head();

    const int64_t n_seqs    = ubatch.n_seqs;
    const int64_t row_total = conv_states_all->ne[0];

    // the row is exactly this convolution's state, so the gather is reused as a whole
    GGML_ASSERT(state_cols * channels == row_total);

    auto it = rs_rows.find(conv_states_all);
    if (it == rs_rows.end()) {
        it = rs_rows.emplace(conv_states_all, build_rs_in(inp, conv_states_all, row_total, n_seqs)).first;
    }
    ggml_tensor * rows = it->second;

    ggml_tensor * state = ggml_reshape_3d(ctx0, rows, state_cols, channels, n_seqs);
    cb(state, "conv_state_at", il);

    ggml_tensor * conv_input = ggml_concat(ctx0, state, ggml_transpose(ctx0, x), 0);

    // Keep one history per rollback slot. Slot s ends s tokens earlier so a
    // speculative rollback never restores convolution state that already saw
    // a rejected token. Both the delta-net and PLE convolutions use this path.
    const size_t row_size = ggml_row_size(conv_states_all->type, row_total);
    const uint32_t mem_size = mctx_cur->get_size();

    for (int64_t slot = 0; slot <= (int64_t) cparams.n_rs_seq; ++slot) {
        const int64_t tail_offset = std::max<int64_t>(0, conv_input->ne[0] - state_cols - slot);

        ggml_tensor * tail = ggml_view_3d(ctx0, conv_input,
                state_cols, channels, n_seqs,
                conv_input->nb[1], conv_input->nb[2],
                ggml_row_size(conv_input->type, tail_offset));

        ggml_tensor * dst = ggml_view_2d(ctx0, conv_states_all,
                state_cols * channels, n_seqs,
                conv_states_all->nb[1],
                (slot * mem_size + kv_head) * row_size);

        ggml_build_forward_expand(gf, ggml_cpy(ctx0, tail, dst));
    }

    return conv_input;
}

ggml_tensor * llama_model_qwen4exp::graph::build_inp_ple(
        const llama_memory_hybrid_idx_context * mctx_hyb) {
    const int64_t n_heads = hparams.ple_n_heads;

    // the attention cells see every ubatch regardless of the layer types
    auto ple_inp = std::make_unique<llm_graph_input_qwen4exp_ple>(model, mctx_hyb->get_attn());

    // gather then flatten the heads: get_rows lays the head dimension out slowest, as the reference does.
    // When the PLE table lives in host RAM (e.g. safetensors or mmap GGUF), gather the tiny
    // decode/verify rows directly in set_input() so the GPU compute graph stays a single split
    // with zero mid-graph CPU fallback or GPU sync!
    const auto & qmodel = static_cast<const llama_model_qwen4exp &>(model);
    const bool table_host_gather =
        qmodel.ple_fd < 0 &&
        model.per_layer_tok_embd != nullptr &&
        model.per_layer_tok_embd->buffer != nullptr &&
        ggml_backend_buffer_is_host(model.per_layer_tok_embd->buffer) &&
        (model.per_layer_tok_embd->type == GGML_TYPE_F32 ||
         ggml_get_type_traits(model.per_layer_tok_embd->type)->to_float != nullptr);
    const bool use_host_emb = (qmodel.ple_fd >= 0) || table_host_gather;
    const bool fold_scale = use_host_emb && model.per_layer_tok_embd_scale != nullptr &&
        model.per_layer_tok_embd_scale->type == GGML_TYPE_F32 &&
        model.per_layer_tok_embd_scale->buffer != nullptr &&
        ggml_backend_buffer_is_host(model.per_layer_tok_embd_scale->buffer);
    const bool fold_bias  = use_host_emb && model.per_layer_tok_embd_bias != nullptr &&
        model.per_layer_tok_embd_bias->type == GGML_TYPE_F32 &&
        model.per_layer_tok_embd_bias->buffer != nullptr &&
        ggml_backend_buffer_is_host(model.per_layer_tok_embd_bias->buffer);

    ggml_tensor * emb = nullptr;
    if (use_host_emb) {
        ple_inp->emb = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.ple_head_dim, n_heads * n_tokens);
        ple_inp->fold_scale = fold_scale;
        ple_inp->fold_bias  = fold_bias;
        ggml_set_input(ple_inp->emb);
        emb = ple_inp->emb;
    } else {
        ple_inp->rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_heads * n_tokens);
        ggml_set_input(ple_inp->rows);
        emb = ggml_get_rows(ctx0, model.per_layer_tok_embd, ple_inp->rows);
    }
    res->add_input(std::move(ple_inp));

    if (model.per_layer_tok_embd_scale && !fold_scale) {
        emb = ggml_mul(ctx0, emb, model.per_layer_tok_embd_scale);
    }
    if (model.per_layer_tok_embd_bias && !fold_bias) {
        // rows are ordered token-major, head-minor: add the per-head bias over [dim, head, token]
        emb = ggml_reshape_3d(ctx0, emb, hparams.ple_head_dim, n_heads, n_tokens);
        emb = ggml_add(ctx0, emb, ggml_reshape_3d(ctx0, model.per_layer_tok_embd_bias, hparams.ple_head_dim, n_heads, 1));
    }
    emb = ggml_reshape_2d(ctx0, emb, hparams.ple_head_dim * n_heads, n_tokens);
    cb(emb, "ple_embd", -1);

    return emb;
}

ggml_tensor * llama_model_qwen4exp::graph::build_ple(
        llm_graph_input_rs * inp,
        ggml_tensor *        emb,
        ggml_tensor *        hidden,
        int                  il) {
    const int64_t hc      = hparams.dsv4_hc_mult;
    const int64_t hc_dim  = hc * n_embd;

    // both norms group over one hc stream, with a [n_embd, hc] weight
    auto grouped_norm = [&](ggml_tensor * x, ggml_tensor * w) {
        ggml_tensor * t = ggml_reshape_3d(ctx0, x, n_embd, hc, n_tokens);
        return ggml_mul(ctx0, ggml_rms_norm(ctx0, t, hparams.f_norm_rms_eps), w);
    };

    // Finish previous layer's FFN+HC_POST contiguously before PLE so Layer 0 fuses shexp+hc_post
    // into moe_down (and forks shexp onto aux stream 1).
    if (n_tokens >= 1 && n_tokens <= 16) {
        ggml_build_forward_expand(gf, hidden);
    }

    // Build query = grouped_norm(hidden, ple_norm_query) BEFORE key/value and place it as src[0]
    // of ggml_mul(query, key) so DFS places RMS_NORM+MUL right after DSV4_HC_POST(hidden) for fusion.
    ggml_tensor * query = grouped_norm(hidden->type == GGML_TYPE_F32 ? hidden : ggml_cast(ctx0, hidden, GGML_TYPE_F32),
            model.layers[il].ple_norm_query);

    ggml_tensor * key   = build_lora_mm(model.layers[il].ple_key,   emb, model.layers[il].ple_key_s);
    ggml_tensor * value = build_lora_mm(model.layers[il].ple_value, emb, model.layers[il].ple_value_s);
    if (n_tokens >= 1 && n_tokens <= 16) {
        // Schedule query, ple_key, and ple_value contiguously so T=1 multi-GEMV fusion and
        // PLE gate+norm fusion always see a closed subgraph.
        ggml_build_forward_expand(gf, query);
        ggml_build_forward_expand(gf, key);
        ggml_build_forward_expand(gf, value);
    }

    key = grouped_norm(key, model.layers[il].ple_norm_key);

    // per-stream dot product, then a signed square root before the sigmoid
    ggml_tensor * s = ggml_sum_rows(ctx0, ggml_mul(ctx0, query, key));
    s = ggml_scale(ctx0, s, 1.0f / sqrtf((float) n_embd));

    ggml_tensor * mag  = ggml_sqrt(ctx0, ggml_clamp(ctx0, ggml_abs(ctx0, s), 1e-6f, INFINITY));
    ggml_tensor * gate = ggml_sigmoid(ctx0, ggml_mul(ctx0, ggml_sgn(ctx0, s), mag));
    cb(gate, "ple_gate", il);

    // [n_embd, 1, T] value broadcast across the hc streams, scaled by the gate
    ggml_tensor * v3 = ggml_reshape_3d(ctx0, value, n_embd, 1, n_tokens);
    v3 = ggml_repeat_4d(ctx0, v3, n_embd, hc, n_tokens, 1);

    ggml_tensor * gated = ggml_mul(ctx0, v3, gate);
    cb(gated, "ple_gated_value", il);

    ggml_tensor * normalized = grouped_norm(
            ggml_reshape_2d(ctx0, gated, hc_dim, n_tokens),
            model.layers[il].ple_norm_conv);
    normalized = ggml_reshape_2d(ctx0, normalized, hc_dim, n_tokens);

    // depthwise causal conv, dilated by the n-gram size, as a sum of shifted copies
    // ggml_conv_1d_dw is documented as unreliable:
    //   out[c, t] = sum_k w[k, c] * x[c, t - (K-1-k)*dilation]
    // The history of the earlier ubatches is prepended, so a chunked prefill matches a single-shot one.
    const int64_t kern = hparams.ple_conv_kernel;
    const int64_t dil  = hparams.ple_ngram_size;
    const int64_t hist = (kern - 1) * dil;

    // the conv history is per sequence, so the input carries the sequence axis too
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    // [hist + n_seq_tokens, hc_dim, n_seqs], tokens on ne[0]
    ggml_tensor * padded = build_conv_state_at(inp, inp->mctx->get_p_l(il),
            ggml_reshape_3d(ctx0, normalized, hc_dim, n_seq_tokens, n_seqs),
            hist, hc_dim, il);

    ggml_tensor * w = model.layers[il].ple_conv1d;

    ggml_tensor * padded2 = ggml_reshape_3d(ctx0, padded, padded->ne[0], 1, hc_dim * n_seqs);
    ggml_tensor * kshape = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, kern, 1);
    ggml_tensor * im = ggml_im2col(ctx0, kshape, padded2, 1, 0, 0, 0, dil, 0, false, GGML_TYPE_F32);
    ggml_tensor * x = ggml_reshape_4d(ctx0, im, kern, n_seq_tokens, hc_dim, n_seqs);
    ggml_tensor * y = ggml_mul_mat(ctx0, w, x);
    y = ggml_cont(ctx0, ggml_permute(ctx0, y, 2, 1, 0, 3));
    ggml_tensor * conv_out = ggml_reshape_3d(ctx0, y, hc_dim, n_seq_tokens, n_seqs);

    conv_out = ggml_silu(ctx0, conv_out);
    conv_out = ggml_reshape_3d(ctx0, conv_out, n_embd, hc, n_tokens);
    cb(conv_out, "ple_conv_out", il);

    return ggml_add(ctx0, hidden, ggml_add(ctx0, gated, conv_out));
}
