#include "common.h"
#include "log.h"
#include "speculative.h"
#include "ggml-backend.h"
#include "ggml-vbr.h"
#include "ggml.h"
#include "gguf.h"
#include "ggml-cpp.h"
#include "llama.h"
#include "llama-cpp.h"

// Internal test helpers.
#include "../src/llama-arch.h"
#include "../src/llama-cparams.h"
#include "../src/llama-context.h"
#include "../src/llama-ext.h"
#include "../src/llama-memory.h"
#include "../src/llama-memory-hybrid-idx.h"
#include "../src/llama-memory-recurrent.h"
#include "../src/llama-memory-tree.h"
#include "../src/llama-model.h"
#include "../src/llama-model-loader.h"
#include "../src/llama-model-saver.h"
#include "../src/llama-io.h"
#include "../src/llama-vbr-artifact-adopt.h"
#include "../src/llama-vbr-artifact-capture.h"
#include "../src/llama-vbr-explicit-capture.h"
#include "../src/llama-vbr-qsa-index.h"
#include "../src/models/dflash-selector-family.h"

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <map>
#include <random>
#include <regex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#if !defined(_WIN32)
#include <unistd.h>
#endif

// Narrow production-path instrumentation for the Qwen4 live CUDA contract.
// The same friend name is already owned by the representation-epoch test in a
// separate executable; no hook or counter is compiled into production.
struct llama_kv_cache_vbr_epoch_test {
    static bool active(const llama_kv_cache * kv) {
        return kv != nullptr && kv->vbr_vmm_active() && kv->vbr_budget_bytes_ > 0;
    }

    static bool map_seed_watermark(llama_kv_cache * kv) {
        const uint32_t wm = kv->vbr_watermark_cells(1);
        return wm > 0 && kv->vbr_vmm_try_map(wm);
    }

    static bool force_degrade(llama_kv_cache * kv) {
        std::vector<ggml_type> sim;
        kv->vbr_sim_seed(
            sim, /* pooled_only = */ true,
            GGML_TYPE_COUNT, GGML_TYPE_COUNT,
            nullptr, nullptr, nullptr);
        bool has_mapped_step = false;
        for (size_t i = kv->vbr_degrade_cursor_;
             i < kv->vbr_degrade_order_.size(); ++i) {
            size_t slot = 0;
            const ggml_tensor * tensor = nullptr;
            ggml_type target = GGML_TYPE_COUNT;
            if (!kv->vbr_sim_step(sim, i, slot, tensor, target)) {
                continue;
            }
            const auto & units = kv->vbr_units_of(
                slot / 2, kv->vbr_degrade_order_[i].is_v != 0);
            has_mapped_step = !units.empty();
            for (const auto & [pool, extent] : units) {
                has_mapped_step = has_mapped_step && pool->vmm != nullptr &&
                    pool->wm_cells > 0 && extent->t != nullptr;
            }
            if (has_mapped_step) {
                break;
            }
        }
        if (!has_mapped_step) {
            return false;
        }
        const size_t saved_limit = kv->vbr_degrade_limit_;
        kv->vbr_degrade_limit_ = kv->vbr_degrade_order_.size();
        const bool changed =
            kv->vbr_degrade_next(kv->vbr_watermark_cells(0)) ==
            llama_kv_cache::vbr_degrade_result::applied;
        kv->vbr_degrade_limit_ = saved_limit;
        return changed;
    }

    static std::vector<ggml_type> storage_types(const llama_kv_cache * kv) {
        std::vector<ggml_type> result;
        result.reserve(kv->layers.size() * 2);
        for (const auto & layer : kv->layers) {
            GGML_ASSERT(layer.k != nullptr && layer.v != nullptr);
            result.push_back(layer.k->type);
            result.push_back(layer.v->type);
        }
        return result;
    }

    static uint32_t n_stream(const llama_kv_cache * kv) {
        return kv->n_stream;
    }
};

// normalized mean squared error = mse(a, b) / mse(a, 0)
static double nmse(const std::vector<float> & a, const std::vector<float> & b) {
    GGML_ASSERT(a.size() == b.size());
    double mse_a_b = 0.0;
    double mse_a_0 = 0.0;

    for (size_t i = 0; i < a.size(); i++) {
        float a_i = a[i];
        float b_i = b[i];

        mse_a_b += (a_i - b_i) * (a_i - b_i);
        mse_a_0 += a_i * a_i;
    }

    return mse_a_b / mse_a_0;
}

struct tensor_data_params {
    size_t seed;
    float  stdev;
};

static bool arch_matches(const std::string & filter, llm_arch arch) {
    return filter.empty() || std::regex_search(llm_arch_name(arch), std::regex(filter));
}

static void set_tensor_data(struct ggml_tensor * tensor, void * userdata) {
    const tensor_data_params & params = *(const tensor_data_params *) userdata;
    size_t seed = params.seed;
    std::hash<std::string> hasher;
    seed ^= hasher(tensor->name);
    std::mt19937 gen(seed);
    std::normal_distribution<float> dis(0.0f, params.stdev);

    // TODO: refactor per-tensor initialization logic in a cleaner way

    // note: Mamba A must be negative (state decay)
    const bool is_ssm_a = strstr(tensor->name, "ssm_a") != nullptr;
    const int64_t ne = ggml_nelements(tensor);
    if (tensor->type == GGML_TYPE_F32) {
        std::vector<float> tmp(ne);
        for (int64_t i = 0; i < ne; i++) {
            float val = dis(gen);
            tmp[i] = is_ssm_a ? -fabsf(val) : val;
        }
        ggml_backend_tensor_set(tensor, tmp.data(), 0, ggml_nbytes(tensor));
    } else if (tensor->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> tmp(ne);
        for (int64_t i = 0; i < ne; i++) {
            float val = dis(gen);
            tmp[i] = ggml_fp32_to_fp16(is_ssm_a ? -fabsf(val) : val);
        }
        ggml_backend_tensor_set(tensor, tmp.data(), 0, ggml_nbytes(tensor));
    } else {
        GGML_ABORT("fatal error");
    }
}

static void usage(char ** argv) {
    LOG("Usage: %s [options]\n\n", argv[0]);
    LOG("Options:\n");
    LOG("  -a, --arch <arch|regex>  Run only matching LLM architectures (default: all supported)\n");
    LOG("  -s, --seed <seed>        Set the random seed for tensor initialization and token generation\n");
    LOG("  -d, --stdev <stdev>      Set the standard deviation of the tensor initialization distribution (default: 0.1f)\n");
    LOG("  -o, --out <dir>          Save generated test models to <dir> instead of running backend tests\n");
    LOG("  -v <N>                   Set log verbosity level\n");
    LOG("  -b, --backend <backend>  Run only on the given backend device\n");
    LOG("  -h, --help               Show this help message\n\n");
    LOG("Examples:\n");
    LOG("  %s\n", argv[0]);
    LOG("  %s -a qwen35moe\n", argv[0]);
    LOG("  %s -a deepseek4 -o tests/test-models/\n", argv[0]);
    LOG("  %s -a cohere2moe -v 5\n", argv[0]);
}

static std::vector<llama_token> get_tokens(const uint32_t n_tokens, const uint32_t n_vocab, const size_t seed){
    std::mt19937 gen(seed);
    std::uniform_int_distribution<> dis(0, n_vocab - 1);
    std::vector<llama_token> ret;
    ret.reserve(n_tokens);
    for (uint32_t i = 0; i < n_tokens; i++) {
        ret.push_back(dis(gen));
    }
    return ret;
}

// MoE archs that are also tested with the experts in host memory
static bool host_experts_test(const llm_arch arch) {
    switch (arch) {
        case LLM_ARCH_DEEPSEEK2:
            return true;
        default:
            return false;
    }
}

static gguf_context_ptr get_gguf_ctx(const llm_arch arch, const bool moe) {
    gguf_context_ptr ret(gguf_init_empty());
    llama_model_saver ms(arch, ret.get());
    const uint32_t n_ctx = 256;

    uint32_t n_vocab = 128;
    uint32_t n_embd  = 256;
    uint32_t n_head  = 2;
    uint32_t n_ff    = 384;
    uint32_t n_layer = 2;
    if (arch == LLM_ARCH_LLAMA4) {
        n_layer = 4; // hparams.n_no_rope_layer_step is hard-coded to 4
    } else if (arch == LLM_ARCH_GEMMA4) {
        n_embd = 128;
        n_head = 2;
        n_ff   = 192;
        n_layer = 5; // need at least 5 for swa_pattern (every 5th is full_attention)
    } else if (arch == LLM_ARCH_GEMMA3N) {
        n_embd = 64;
        n_head = 1;
        n_ff   = 96;
        n_layer = 22; // hparams.n_layer_kv_from_start = 20 is hardcoded
    } else if (arch == LLM_ARCH_DEEPSEEK4) {
        // head size 64 so that GPU flash attention kernels support the model
        n_embd  = 512;
        n_head  = 8;
        n_ff    = 1024;
        n_layer = 4;
    } else if (arch == LLM_ARCH_DEEPSEEK41) {
        // window-only, Engram, ratio-2 and ratio-1 sources, top-k reuse and a candidate-masked index layer
        n_embd  = 512;
        n_head  = 8;
        n_ff    = 1024;
        n_layer = 6;
    } else if (arch == LLM_ARCH_STEP35 || arch == LLM_ARCH_LAGUNA) {
        n_embd = 160; // exercise per-head tensor split granularity with head size 80
    } else if (arch == LLM_ARCH_QWEN3 || arch == LLM_ARCH_MUSE_GLIMMER || arch == LLM_ARCH_AFMOE) {
        n_head = 4;
    } else if (arch == LLM_ARCH_DEEPSEEK2
            || arch == LLM_ARCH_DEEPSEEK32
            || arch == LLM_ARCH_GLM_DSA
            || arch == LLM_ARCH_DOTS3NOTE
            || arch == LLM_ARCH_KIMI_LINEAR
            || arch == LLM_ARCH_BAILINGMOE3
            || arch == LLM_ARCH_KIMI_K3
            || arch == LLM_ARCH_GLM5_NEXT
            || arch == LLM_ARCH_MISTRAL4
            || arch == LLM_ARCH_HY_V4) {
        n_embd = 128;
        n_head = 1;
        n_ff   = 192;
    } else if (arch == LLM_ARCH_NEMOTRON_H || arch == LLM_ARCH_NEMOTRON_H_MOE) {
        n_layer = 3;
    } else if (arch == LLM_ARCH_CHAMELEON) {
        n_vocab = 10240;
    } else if (arch == LLM_ARCH_QWEN3TTS) {
        //n_vocab = 4096; // must be >= the hard-coded codec head size (3072)
        n_vocab = 3072; // TODO: should be 4096, but user code cannot get `n_vocab_out` yet [TAG_LLAMA_N_VOCAB_OUT]
    } else if (arch == LLM_ARCH_HRM_TEXT) {
        n_layer = 6; // 1 layer per stack x 2 h-cycles x (2 l-cycles + 1) cache slots
    }

    uint32_t n_head_kv = n_head;
    if (arch == LLM_ARCH_QWEN3) {
        n_head_kv = 1; // MQA coverage
    } else if (arch == LLM_ARCH_MUSE_GLIMMER || arch == LLM_ARCH_AFMOE) {
        n_head_kv = 2; // GQA coverage
    }
    const uint32_t n_embd_head = n_embd / n_head;

    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,      llm_arch_name(arch));
    ms.add_kv(LLM_KV_VOCAB_SIZE,                n_vocab);
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,            n_ctx);
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,          n_embd);
    ms.add_kv(LLM_KV_FEATURES_LENGTH,           n_embd);
    ms.add_kv(LLM_KV_BLOCK_COUNT,               n_layer);
    ms.add_kv(LLM_KV_LEADING_DENSE_BLOCK_COUNT, uint32_t(1));

    if (arch == LLM_ARCH_K2_HORIZON) {
        ms.add_kv(LLM_KV_ROPE_SCALING_YARN_BETA_FAST, 128.0f);
        ms.add_kv(LLM_KV_ROPE_SCALING_YARN_BETA_SLOW,   4.0f);
    }

    if (arch == LLM_ARCH_NEMOTRON_H || arch == LLM_ARCH_NEMOTRON_H_MOE) {
        std::vector<uint32_t> n_ff_per_layer;
        n_ff_per_layer.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            n_ff_per_layer.push_back(il <= 1 ? 0 : n_ff);
        }
        ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH, n_ff_per_layer);
    } else {
        ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH, n_ff);
    }

    ms.add_kv(LLM_KV_USE_PARALLEL_RESIDUAL,   false);
    ms.add_kv(LLM_KV_LOGIT_SCALE,             1.0f);
    ms.add_kv(LLM_KV_TIME_MIX_EXTRA_DIM,      uint32_t(64));
    ms.add_kv(LLM_KV_TIME_DECAY_EXTRA_DIM,    uint32_t(128));
    ms.add_kv(LLM_KV_FULL_ATTENTION_INTERVAL, uint32_t(2));

    if (arch == LLM_ARCH_PLAMO2 || arch == LLM_ARCH_JAMBA || arch == LLM_ARCH_NEMOTRON_H || arch == LLM_ARCH_NEMOTRON_H_MOE ||
            arch == LLM_ARCH_GRANITE_HYBRID || arch == LLM_ARCH_LFM2 || arch == LLM_ARCH_LFM2MOE || arch == LLM_ARCH_KIMI_LINEAR ||
            arch == LLM_ARCH_BAILINGMOE3 || arch == LLM_ARCH_KIMI_K3 || arch == LLM_ARCH_GLM5_NEXT) {
        GGML_ASSERT(n_layer >= 2);
        std::vector<uint32_t> n_head_per_layer;
        n_head_per_layer.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            n_head_per_layer.push_back(il == 1 ? 0 : n_head);
        }
        // GLM5 next KDA heads come from the uniform head count, only head_count_kv is per layer.
        if (arch == LLM_ARCH_GLM5_NEXT) {
            ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT, n_head);
        } else {
            ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT, n_head_per_layer);
        }
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, n_head_per_layer);
    } else {
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT, n_head);
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, (arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41) ? uint32_t(1) : n_head_kv);
    }

    ms.add_kv(LLM_KV_ATTENTION_MAX_ALIBI_BIAS, 8.0f);
    if (arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41) {
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,   n_embd_head);
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH, n_embd_head);
        ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,   n_embd_head/2);
    } else if (arch == LLM_ARCH_DEEPSEEK2
            || arch == LLM_ARCH_DEEPSEEK32
            || arch == LLM_ARCH_GLM_DSA
            || arch == LLM_ARCH_DOTS3NOTE
            || arch == LLM_ARCH_KIMI_LINEAR
            || arch == LLM_ARCH_BAILINGMOE3
            || arch == LLM_ARCH_KIMI_K3
            || arch == LLM_ARCH_GLM5_NEXT
            || arch == LLM_ARCH_HY_V4
            || arch == LLM_ARCH_MISTRAL4) {
        // GLM5 next MLA is nope only, the cache row is the compressed latent alone.
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,       arch == LLM_ARCH_GLM5_NEXT ? uint32_t(512) : uint32_t(576));
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH,     uint32_t(512));
        ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,       arch == LLM_ARCH_GLM5_NEXT ? uint32_t(0) : uint32_t(64));
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_MLA,   uint32_t(192));
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_MLA, uint32_t(128));
        if (arch == LLM_ARCH_DOTS3NOTE) {
            // SWA layers reuse the same MLA geometry as the full layers in this fixture
            ms.add_kv(LLM_KV_ATTENTION_KV_LORA_RANK_SWA,     uint32_t(512));
            ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_SWA,       uint32_t(576));
            ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_SWA,     uint32_t(512));
            ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_MLA_SWA,   uint32_t(192));
            ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_MLA_SWA, uint32_t(128));
            ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA,             10000.0f);
            // indexer on the full-attention layers (inverse of the swa pattern)
            std::vector<uint32_t> indexer_types;
            indexer_types.reserve(n_layer);
            for (uint32_t il = 0; il < n_layer; il++) {
                indexer_types.push_back(il % 2 ? 0 : 1);
            }
            ms.add_kv(LLM_KV_ATTENTION_INDEXER_TYPES, indexer_types);
        }
    } else if (arch == LLM_ARCH_QWEN4EXP) {
        // Match the shipped Qwen3.8-Flash-Next geometry: partial 64-dim
        // interleaved M-RoPE in 128-dim attention heads.
        ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,       uint32_t(64));
    } else if (arch == LLM_ARCH_MINIMAX_M3) {
        // partial rotary: n_rot must not exceed the indexer key length (64)
        ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,       uint32_t(64));
    }
    ms.add_kv(LLM_KV_ATTENTION_CLAMP_KQV,              1.0f);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_EPS,          1e-5f);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,      1e-5f);
    ms.add_kv(LLM_KV_ATTENTION_GROUPNORM_EPS,          1e-5f);
    ms.add_kv(LLM_KV_ATTENTION_GROUPNORM_GROUPS,       uint32_t(8));
    ms.add_kv(LLM_KV_ATTENTION_Q_LORA_RANK,            (arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41) ? uint32_t(64) : uint32_t(512));
    ms.add_kv(LLM_KV_ATTENTION_KV_LORA_RANK,           uint32_t(512));
    ms.add_kv(LLM_KV_ATTENTION_RELATIVE_BUCKETS_COUNT, uint32_t(8));
    ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW,         n_ctx/8);

    if (arch == LLM_ARCH_GEMMA4) {
        ms.add_kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER,      n_embd/2);
        ms.add_kv(LLM_KV_ATTENTION_SHARED_KV_LAYERS,      uint32_t(0));
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_SWA,        n_embd_head);
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_SWA,      n_embd_head);
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA,              10000.0f);
        // SWA pattern: every 5th layer is full attention (matches E2B layer_types)
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, uint32_t(5));
    } else if (arch == LLM_ARCH_COHERE2MOE || arch == LLM_ARCH_MIMO2 || arch == LLM_ARCH_STEP35 || arch == LLM_ARCH_SPARK2_5 ||
            arch == LLM_ARCH_MUSE_GLIMMER || arch == LLM_ARCH_GRANITE_SWA || arch == LLM_ARCH_DOTS3NOTE ||
            arch == LLM_ARCH_MAPLE) {
        std::vector<uint32_t> pattern;
        pattern.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            pattern.push_back(il % 2);
        }
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, pattern);
    } else {
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, uint32_t(2));
    }

    // MSA requires one indexer head per GQA (KV) head, unlike the DSA archs where the
    // indexer head count is independent of the main attention head count.
    if (arch == LLM_ARCH_QWEN4EXP || arch == LLM_ARCH_GLM5_NEXT) {
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,    uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS, uint32_t(2));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,  1.0e-6f);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_LOW_RANK, uint32_t(8));
        // without this the QSA layers fall back to dense and go uncovered
        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS, std::vector<uint32_t>(n_layer, 4));

        // has_cell_ext() needs ple_n_heads here: the indexer cache serializes no ext without it
        const uint32_t ple_ngram_size      = 3;
        const uint32_t ple_heads_per_ngram = 2;
        const uint32_t ple_n_heads         = (ple_ngram_size - 1)*ple_heads_per_ngram;
        GGML_ASSERT(n_embd % ple_n_heads == 0);
        const uint32_t ple_head_dim = n_embd/ple_n_heads;

        std::vector<uint64_t> ple_head_offsets(ple_n_heads);
        std::vector<uint64_t> ple_head_vocab_sizes(ple_n_heads, n_vocab);
        for (uint32_t h = 0; h < ple_n_heads; h++) {
            ple_head_offsets[h] = uint64_t(h)*n_vocab;
        }

        // the PLE history lives in the recurrent cache, so it must sit on a linear attention layer
        ms.add_kv(LLM_KV_PLE_LAYERS,                  std::vector<uint32_t>({ 0 }));
        ms.add_kv(LLM_KV_PLE_NGRAM_SIZE,              ple_ngram_size);
        ms.add_kv(LLM_KV_PLE_HEADS_PER_NGRAM,         ple_heads_per_ngram);
        ms.add_kv(LLM_KV_PLE_CONV_KERNEL,             uint32_t(4));
        ms.add_kv(LLM_KV_PLE_EOS_TOKEN_ID,            uint32_t(0));
        ms.add_kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER,  ple_head_dim);
        ms.add_kv(LLM_KV_PLE_LAYER_MULTIPLIERS,       std::vector<uint64_t>({ 1, 3, 5 }));
        ms.add_kv(LLM_KV_PLE_HEAD_OFFSETS,            ple_head_offsets);
        ms.add_kv(LLM_KV_PLE_HEAD_VOCAB_SIZES,        ple_head_vocab_sizes);
    }

    // minimax-m3 keeps one indexer head per GQA head; the rest use a fixed 64 to match the fused
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT,   arch == LLM_ARCH_MINIMAX_M3 ? n_head : uint32_t(64));
    // qwen4exp ropes indexer keys with the main rotary width, so its head can't be < n_rot
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH,
              arch == LLM_ARCH_QWEN4EXP ? n_embd_head : uint32_t(128));

    // note: using a realistic top-k here makes the results unstable and hard to match between CPU and GPU
    //       a large value makes things deterministic since all data is selected by the indexer
    //ms.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K,        uint32_t(8));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K,        uint32_t(131072));

    ms.add_kv(LLM_KV_ATTENTION_INDEXER_BLOCK_SIZE,   uint32_t(4));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KPOOL,        uint32_t(4));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KPOOL_SELECT_TAIL, true);
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_LOCAL_BLOCKS, uint32_t(1));
    ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS,
            arch == LLM_ARCH_QWEN4EXP
                ? std::vector<uint32_t>({11, 11, 10, 0})
                : arch == LLM_ARCH_BAILINGMOE3
                    ? std::vector<uint32_t>({8, 12, 12, 0})
                    : std::vector<uint32_t>({n_embd_head/4, n_embd_head/4, n_embd_head/4, n_embd_head/4}));

    if (arch == LLM_ARCH_HY_V4) {
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,     uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,   1.0e-6f);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_MAGNITUDE, 2.0f);
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP,           10.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,       1.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,        true);
        // layer 0 must own an indexer, the odd layers share it
        std::vector<uint32_t> indexer_types;
        indexer_types.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            indexer_types.push_back(il % 2 ? 0 : 1);
        }
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_TYPES, indexer_types);
    }

    if (arch == LLM_ARCH_DEEPSEEK4) {
        ms.add_kv(LLM_KV_ATTENTION_OUTPUT_GROUP_COUNT,          uint32_t(8));
        ms.add_kv(LLM_KV_ATTENTION_OUTPUT_LORA_RANK,            uint32_t(32));
        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS,             std::vector<uint32_t>({0, 0, 4, 128}));
        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_ROPE_FREQ_BASE,     160000.0f);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,                uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS,  uint32_t(2));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,              1.0e-6f);
        ms.add_kv(LLM_KV_HASH_LAYER_COUNT,                      uint32_t(0));
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP,                      10.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,                  1.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,                   true);
    }

    if (arch == LLM_ARCH_DEEPSEEK41) {
        ms.add_kv(LLM_KV_ATTENTION_OUTPUT_GROUP_COUNT,          uint32_t(8));
        ms.add_kv(LLM_KV_ATTENTION_OUTPUT_LORA_RANK,            uint32_t(32));
        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS,             std::vector<uint32_t>({0, 0, 2, 2, 1, 1}));
        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_ROPE_FREQ_BASE,     160000.0f);
        ms.add_kv(LLM_KV_ATTENTION_KV_SOURCE_LAYERS,            std::vector<uint32_t>({2, 4}));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_SOURCE_LAYERS,       std::vector<uint32_t>({2, 4, 5}));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_CANDIDATE_SOURCE_LAYER, int32_t(4));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_CANDIDATE_TOP_K_BLOCKS, uint32_t(4096));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_CANDIDATE_BLOCK_SIZE,   uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,                uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS,  uint32_t(2));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,              1.0e-6f);
        ms.add_kv(LLM_KV_HASH_LAYER_COUNT,                      uint32_t(0));
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP,                      10.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,                  1.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,                   true);
        std::vector<int32_t> token_map(n_vocab);
        for (uint32_t i = 0; i < n_vocab; ++i) {
            token_map[i] = (int32_t) (i % 61);
        }
        ms.add_kv(LLM_KV_PLE_LAYERS,                   std::vector<uint32_t>({1, 3}));
        ms.add_kv(LLM_KV_PLE_NGRAM_SIZE,               uint32_t(3));
        ms.add_kv(LLM_KV_PLE_HEADS_PER_NGRAM,          uint32_t(2));
        ms.add_kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER,   uint32_t(64));
        ms.add_kv(LLM_KV_PLE_LAYER_MULTIPLIERS,        std::vector<uint64_t>({ 76632096046245ull, 4839876093313ull, 35959672319349ull,
                                                                               67716810739261ull, 51510806800915ull, 30921347202721ull }));
        ms.add_kv(LLM_KV_PLE_HEAD_OFFSETS,             std::vector<uint64_t>({0, 101, 204, 311, 420, 533, 660, 791}));
        ms.add_kv(LLM_KV_PLE_HEAD_VOCAB_SIZES,         std::vector<uint64_t>({101, 103, 107, 109, 113, 127, 131, 137}));
        ms.add_kv(LLM_KV_ENGRAM_PAD_TOKEN_ID,          uint32_t(2));
        ms.add_kv(LLM_KV_ENGRAM_TOKEN_MAP,             token_map);
    }

    if (arch == LLM_ARCH_HRM_TEXT) {
        // 6 cache slots alias 2 physical blocks: 1 low-stack layer + 1 high-stack layer
        ms.add_kv(LLM_KV_HRM_LAYERS_PER_STACK, uint32_t(1));
        ms.add_kv(LLM_KV_HRM_H_CYCLES,         uint32_t(2));
        ms.add_kv(LLM_KV_HRM_L_CYCLES,         uint32_t(2));
    }

    if (arch == LLM_ARCH_MAPLE) {
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP, 7.0f);
    }

    // dummy tokenizer: token ids are derived from fixed-size chunks and detokenized as hex ids
    {
        std::vector<std::string> tokenizer_list(n_vocab);
        std::vector<float>       tokenizer_scores(n_vocab, 0.0f);

        ms.add_kv(LLM_KV_TOKENIZER_MODEL,         "test");
        for (uint32_t i = 0; i < n_vocab; i++) {
            tokenizer_list[i] = "tok_" + std::to_string(i);
        }
        ms.add_kv(LLM_KV_TOKENIZER_LIST,   tokenizer_list);
        ms.add_kv(LLM_KV_TOKENIZER_SCORES, tokenizer_scores);
    }

    // ms.add_kv(LLM_KV_DENSE_2_FEAT_OUT,     n_embd);
    // ms.add_kv(LLM_KV_DENSE_3_FEAT_IN,      n_embd);

    if (moe) {
        ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, n_ff);
        ms.add_kv(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, n_ff / 2);  // distinct from n_ff so a saver key-clobber surfaces on reload
        ms.add_kv(LLM_KV_EXPERT_LATENT_LENGTH,       n_ff);
        ms.add_kv(LLM_KV_INTERLEAVE_MOE_LAYER_STEP,  uint32_t(2));
        // with more experts than a ubatch uses, the copy of the used experts in host memory skips some of them
        ms.add_kv(LLM_KV_EXPERT_COUNT,               uint32_t(host_experts_test(arch) ? 64 : 2));
        ms.add_kv(LLM_KV_EXPERT_USED_COUNT,          uint32_t(2));
        ms.add_kv(LLM_KV_EXPERT_SHARED_COUNT,        uint32_t(1));
        ms.add_kv(LLM_KV_EXPERT_GATING_FUNC,         arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41 ? uint32_t(4) : uint32_t(2)); // sqrtsoftplus : sigmoid
        ms.add_kv(LLM_KV_EXPERT_GROUP_SCALE,         1.0f);
        ms.add_kv(LLM_KV_EXPERTS_PER_GROUP,          uint32_t(1));
        if (arch == LLM_ARCH_K2_HORIZON) {
            ms.add_kv(LLM_KV_ATTENTION_VALUE_EXPERT_COUNT,      uint32_t(2));
            ms.add_kv(LLM_KV_ATTENTION_VALUE_EXPERT_USED_COUNT, uint32_t(2));
        }
    }

    ms.add_kv(LLM_KV_POSNET_EMBEDDING_LENGTH,   n_embd);
    ms.add_kv(LLM_KV_POSNET_BLOCK_COUNT,        n_layer);
    ms.add_kv(LLM_KV_CONVNEXT_EMBEDDING_LENGTH, n_embd);
    ms.add_kv(LLM_KV_CONVNEXT_BLOCK_COUNT,      n_layer);
    ms.add_kv(LLM_KV_XIELU_ALPHA_N,             1.0f);
    ms.add_kv(LLM_KV_XIELU_ALPHA_P,             1.0f);
    ms.add_kv(LLM_KV_XIELU_BETA,                1.0f);
    ms.add_kv(LLM_KV_XIELU_EPS,                 1.0e-7f);
    ms.add_kv(LLM_KV_SSM_INNER_SIZE,            arch == LLM_ARCH_QWEN3NEXT || arch == LLM_ARCH_QWEN35 || arch == LLM_ARCH_QWEN35MOE || arch == LLM_ARCH_QWEN4EXP ? 256 : 2*n_embd);
    ms.add_kv(LLM_KV_SSM_CONV_KERNEL,           uint32_t(4));
    ms.add_kv(LLM_KV_SSM_STATE_SIZE,            uint32_t(128));
    ms.add_kv(LLM_KV_SSM_TIME_STEP_RANK,        n_head);
    ms.add_kv(LLM_KV_SSM_GROUP_COUNT,           arch == LLM_ARCH_PLAMO2 ? 0 : uint32_t(2));
    if (arch == LLM_ARCH_NEMOCHONK) {
        std::vector<uint32_t> kv(n_layer), ff(n_layer), ff_exp(n_layer);
        kv[1] = 1;
        ff[0] = ff_exp[1] = n_ff;
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, kv);
        ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH, ff);
        ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, ff_exp);
        ms.add_kv(LLM_KV_SSM_GROUP_COUNT,       n_head);
        ms.add_kv(LLM_KV_SSM_INNER_SIZE,        n_head*64);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT, uint32_t(3));
        ms.add_kv(LLM_KV_ROUTER_BIAS_SPACE,     "logit");
        ms.add_kv(LLM_KV_MOE_LATENT_SIZE,       n_embd/2);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,  3.16f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,   true);
    }
    ms.add_kv(LLM_KV_KDA_HEAD_DIM,              uint32_t(128));
    ms.add_kv(LLM_KV_KDA_SAFE_GATE,             true);
    ms.add_kv(LLM_KV_KDA_GATE_LOWER_BOUND,      -5.0f);
    if (arch == LLM_ARCH_BAILINGMOE3) {
        // Exercise the ordinary text trunk without a NextN sidecar. Its graph
        // must still use the token/output selection path, not MTP-only inputs.
        ms.add_kv(LLM_KV_NEXTN_PREDICT_LAYERS, uint32_t(0));
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP,   std::vector<float>({0.0f, 4.0f}));
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_SHEXP, std::vector<float>({0.0f, 5.0f}));
    }
    ms.add_kv(LLM_KV_WKV_HEAD_SIZE,               n_embd/n_head);
    ms.add_kv(LLM_KV_SHORTCONV_L_CACHE,           uint32_t(3));
    ms.add_kv(LLM_KV_RESIDUAL_SCALE,              3.5565588200778455f);
    ms.add_kv(LLM_KV_ATTN_RES_BLOCK_SIZE,         uint32_t(12));
    ms.add_kv(LLM_KV_ACTIVATION_SITU_BETA,        4.0f);
    ms.add_kv(LLM_KV_ACTIVATION_SITU_LINEAR_BETA, 25.0f);
    ms.add_kv(LLM_KV_KDA_GATE_LOWER_BOUND,        -5.0f);

    for (uint32_t il = 0; il < n_layer; il++) {
        ggml_tensor t;
        memset(&t, 0, sizeof(ggml_tensor));
        t.type = GGML_TYPE_F16;
        ggml_format_name(&t, "conv%" PRIu32 "d.weight", il);
        gguf_add_tensor(ms.gguf_ctx, &t);
        ggml_format_name(&t, "posnet.%" PRIu32 ".conv1.weight", il);
        gguf_add_tensor(ms.gguf_ctx, &t);
        ggml_format_name(&t, "posnet.%" PRIu32 ".conv2.weight", il);
        gguf_add_tensor(ms.gguf_ctx, &t);
        ggml_format_name(&t, "convnext.%" PRIu32 ".dw.weight", il);
        gguf_add_tensor(ms.gguf_ctx, &t);
    }
    return ret;
}

static bool silent_model_load_progress(float /*progress*/, void * /*user_data*/) {
    return true;
}

static bool devices_support_vbr_vmm(const std::vector<ggml_backend_dev_t> & devices) {
    if (devices.empty()) {
        return false;
    }
    for (ggml_backend_dev_t device : devices) {
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(device);
        const auto get_iface = reg != nullptr
            ? reinterpret_cast<ggml_backend_vbr_iface_fn_t>(
                ggml_backend_reg_get_proc_address(reg, GGML_VBR_BACKEND_IFACE_PROC))
            : nullptr;
        const ggml_vbr_backend_iface * iface = get_iface != nullptr ? get_iface() : nullptr;
        bool found = false;
        if (iface != nullptr) {
            const ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(device);
            for (int i = 0; i < iface->get_device_count(); ++i) {
                if (iface->buffer_type(i) == buft) {
                    found = iface->vmm_available(i);
                    break;
                }
            }
        }
        if (!found) {
            return false;
        }
    }
    return true;
}

static std::pair<llama_model_ptr, llama_context_ptr> get_model_and_ctx(
        struct gguf_context * gguf_ctx, FILE * file, const size_t seed, const std::vector<ggml_backend_dev_t> & devs,
        const llama_split_mode split_mode = LLAMA_SPLIT_MODE_LAYER, bool encode = false,
        ggml_backend_sched_eval_callback cb_eval = nullptr, void * cb_eval_user_data = nullptr, float stdev = 0.01f,
        const llama_model_tensor_buft_override * tensor_buft_overrides = nullptr) {
    GGML_ASSERT((gguf_ctx == nullptr) != (file == nullptr));
    llama_model_params model_params = llama_model_default_params();
    model_params.progress_callback = silent_model_load_progress;
    std::vector<ggml_backend_dev_t> devs_copy = devs;
    devs_copy.push_back(nullptr);
    model_params.devices = devs_copy.data();
    model_params.split_mode = split_mode;
    model_params.tensor_buft_overrides = tensor_buft_overrides;

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx = 0;
    ctx_params.n_threads = 4;
    ctx_params.n_threads_batch = 4;
    ctx_params.cb_eval = cb_eval;
    ctx_params.cb_eval_user_data = cb_eval_user_data;
    if (!encode) {
        ctx_params.n_ubatch = 64;
    }

    tensor_data_params tensor_params = { seed, stdev };
    llama_model_ptr model(gguf_ctx != nullptr ?
        llama_model_init_from_user(gguf_ctx, set_tensor_data, &tensor_params, model_params) :
        llama_model_load_from_file_ptr(file, model_params));
    if (!model) {
        throw std::runtime_error("failed to create llama model");
    }
    llama_context_ptr lctx(llama_init_from_model(model.get(), ctx_params));
    if (!lctx) {
        throw std::runtime_error("failed to create llama context");
    }
    return std::make_pair(std::move(model), std::move(lctx));
}

static void test_bonsai_mapped_load(llama_model * model, gguf_context * meta, llama_model_params params);

static void test_mooney_loader(const size_t seed) {
    const auto metadata = [](bool mtp = false) {
        auto meta = get_gguf_ctx(LLM_ARCH_QWEN4EXP, true);
        if (mtp) {
            // Reinterpret the second block as an embedded draft block, which
            // a target-only load must skip even when its weights are folded.
            GGML_ASSERT(gguf_remove_key(meta.get(), "qwen4exp.ple.layers") >= 0);
            llama_model_saver saver(LLM_ARCH_QWEN4EXP, meta.get());
            saver.add_kv(LLM_KV_NEXTN_PREDICT_LAYERS, uint32_t(1));
            saver.add_kv(LLM_KV_FULL_ATTENTION_INTERVAL, uint32_t(1));
            saver.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS, std::vector<uint32_t>({4, 0}));
        }
        // Callback models synthesize a combined gate/up tensor. Use the two
        // required down tensors to exercise independent per-weight transforms.
        gguf_set_val_u32(meta.get(), "qwen4exp.expert_feed_forward_length", 256);
        const char * names[] = {"blk.0.ffn_down_exps.weight", "blk.1.ffn_down_exps.weight"};
        gguf_set_val_u32(meta.get(), "lowbitflash.rot.version", 1);
        gguf_set_arr_str(meta.get(), "lowbitflash.rot.weight_names", names, 2);
        const int32_t blocks[] = {128, 128};
        std::vector<int32_t> signs(256, 1);
        for (int i = 0; i < 2; ++i) {
            signs[3] = i ? -1 : 1; // same shape, deliberately different transforms
            signs[131] = i ? 1 : -1; // second segment must use its own offset
            gguf_set_arr_data(meta.get(), (std::string("lowbitflash.rot.blocks.")+names[i]).c_str(),
                              GGUF_TYPE_INT32, blocks, 2);
            gguf_set_arr_data(meta.get(), (std::string("lowbitflash.rot.signs.")+names[i]).c_str(),
                              GGUF_TYPE_INT32, signs.data(), signs.size());
        }
        return meta;
    };
    for (bool mtp : {false, true})
    for (bool load_mtp : {false, true})
    for (int offload : {0, 99}) {
        if (load_mtp && !mtp) continue;
        if (offload && !ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU)) continue;
        auto meta = metadata(mtp);
        auto mp = llama_model_default_params();
        mp.load_mtp = load_mtp;
        mp.n_gpu_layers = offload;
        mp.progress_callback = silent_model_load_progress;
        tensor_data_params data = {seed, 0.01f};
        llama_model_ptr real(llama_model_init_from_user(meta.get(), set_tensor_data, &data, mp));
        GGML_ASSERT(real);
        mp.no_alloc = true;
        llama_model_ptr dry(llama_model_init_from_user(meta.get(), set_tensor_data, nullptr, mp));
        GGML_ASSERT(dry && real->memory_breakdown() == dry->memory_breakdown());
        for (auto * model : {real.get(), dry.get()}) {
            GGML_ASSERT(model->hadamard_rotations.size() == (mtp && !load_mtp ? 1 : 2));
            ggml_tensor * shared = nullptr;
            std::vector<ggml_tensor *> sign_tensors;
            for (const auto & [weight, transform] : model->hadamard_rotations) {
                GGML_ASSERT(transform.segments.size() == 2);
                int offset = 0;
                for (const auto & segment : transform.segments) {
                    if (!shared) shared = segment.rot;
                    GGML_ASSERT(segment.rot == shared);
                    GGML_ASSERT((segment.rot->data == nullptr) == model->hparams.no_alloc);
                    GGML_ASSERT((segment.signs->data == nullptr) == model->hparams.no_alloc);
                    GGML_ASSERT(segment.offset == offset);
                    GGML_ASSERT(std::find(sign_tensors.begin(), sign_tensors.end(), segment.signs) == sign_tensors.end());
                    sign_tensors.push_back(segment.signs);
                    if (!model->hparams.no_alloc) {
                        std::vector<float> actual(128);
                        ggml_backend_tensor_get(segment.signs, actual.data(), 0, actual.size()*sizeof(float));
                        const bool second_weight = std::string(weight->name) == "blk.1.ffn_down_exps.weight";
                        for (int j = 0; j < 128; ++j) {
                            const int position = offset + j;
                            const float expected = (position == 3 && second_weight) ||
                                                   (position == 131 && !second_weight) ? -1.0f : 1.0f;
                            GGML_ASSERT(actual[j] == expected);
                        }
                    }
                    offset += 128;
                }
            }
            auto cp = llama_context_default_params();
            cp.n_ctx = 256;
            cp.n_batch = cp.n_ubatch = 32;
            cp.type_k = cp.type_v = GGML_TYPE_F16;
            llama_context_ptr context(llama_init_from_model(model, cp));
            GGML_ASSERT(context); // first-graph verifier must accept both exact sign chains
        }
    }
    for (int bad = 0; bad < 6; ++bad) {
        auto meta = metadata();
        const char * key = "lowbitflash.rot.signs.blk.0.ffn_down_exps.weight";
        if (bad == 0) gguf_set_val_u32(meta.get(), "lowbitflash.rot.version", 2);
        if (bad == 1) {
            std::vector<int32_t> signs(256, 1); signs[0] = 0;
            gguf_set_arr_data(meta.get(), key, GGUF_TYPE_INT32, signs.data(), signs.size());
        }
        if (bad == 2) gguf_set_val_str(meta.get(), key, "not an array");
        if (bad == 3) {
            const int32_t block = 192;
            gguf_set_arr_data(meta.get(), "lowbitflash.rot.blocks.blk.0.ffn_down_exps.weight", GGUF_TYPE_INT32, &block, 1);
        }
        if (bad == 4) {
            const char * names[] = {"token_embd.weight"};
            gguf_set_arr_str(meta.get(), "lowbitflash.rot.inverse_names", names, 1);
        }
        if (bad == 5) {
            const char * names[] = {"blk.9.ffn_down_exps.weight"};
            gguf_set_arr_str(meta.get(), "lowbitflash.rot.weight_names", names, 1);
            const int32_t block = 256;
            std::vector<int32_t> signs(256, 1);
            gguf_set_arr_data(meta.get(), "lowbitflash.rot.blocks.blk.9.ffn_down_exps.weight", GGUF_TYPE_INT32, &block, 1);
            gguf_set_arr_data(meta.get(), "lowbitflash.rot.signs.blk.9.ffn_down_exps.weight", GGUF_TYPE_INT32, signs.data(), signs.size());
        }
        auto mp = llama_model_default_params();
        mp.no_alloc = true;
        llama_model_ptr model(llama_model_init_from_user(meta.get(), set_tensor_data, nullptr, mp));
        GGML_ASSERT(!model);
    }
}

static void test_bonsai_loader(const size_t seed) {
    const auto metadata = [] {
        auto meta = get_gguf_ctx(LLM_ARCH_LLAMA, false);
        gguf_set_val_u32(meta.get(), "prism.hadamard.version", 1);
        gguf_set_val_u32(meta.get(), "prism.hadamard.block_size", 128);
        gguf_set_val_str(meta.get(), "prism.hadamard.transform", "normalized-sylvester-walsh-hadamard");
        gguf_set_val_str(meta.get(), "prism.hadamard.axis", "input-last-dimension");
        gguf_set_val_str(meta.get(), "prism.hadamard.sign_mode", "explicit");
        const char * weights[] = { "blk.0.attn_q.weight", "blk.1.attn_k.weight" };
        gguf_set_arr_str(meta.get(), "prism.hadamard.weight_names", weights, 2);
        const int32_t width = 256;
        std::vector<int32_t> signs(width, 1);
        signs[1] = -1;
        gguf_set_arr_data(meta.get(), "prism.hadamard.sign_widths", GGUF_TYPE_INT32, &width, 1);
        gguf_set_arr_data(meta.get(), "prism.hadamard.sign_values", GGUF_TYPE_INT32, signs.data(), signs.size());
        const char * inverse[] = { "token_embd.weight" };
        gguf_set_arr_str(meta.get(), "prism.hadamard.inverse_weight_names", inverse, 1);
        return meta;
    };

    std::vector<ggml_backend_dev_t> devices;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        auto * dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            devices.push_back(dev);
        }
    }
    devices.push_back(nullptr);
    // Two GPU layers offload blk.1 and output, leaving blk.0 (and its
    // embedding inverse) on CPU: the mixed placement that exposed the bug.
    for (int n_gpu : { 0, 2, 99 }) {
        if (n_gpu && devices.size() == 1) {
            continue;
        }
        auto meta = metadata();
        auto mp = llama_model_default_params();
        mp.devices = devices.data();
        mp.n_gpu_layers = n_gpu;
        mp.progress_callback = silent_model_load_progress;
        tensor_data_params tmp = { seed, 0.01f };
        llama_model_ptr real(llama_model_init_from_user(meta.get(), set_tensor_data, &tmp, mp));
        GGML_ASSERT(real);
        test_bonsai_mapped_load(real.get(), meta.get(), mp);
        mp.no_alloc = true;
        // Different metadata insertion order must not affect inverse placement.
        const char * reversed[] = { "blk.1.attn_k.weight", "blk.0.attn_q.weight" };
        gguf_set_arr_str(meta.get(), "prism.hadamard.weight_names", reversed, 2);
        llama_model_ptr dry(llama_model_init_from_user(meta.get(), set_tensor_data, &tmp, mp));
        GGML_ASSERT(dry);
        GGML_ASSERT(real->memory_breakdown() == dry->memory_breakdown());
        for (auto * model : { real.get(), dry.get() }) {
            if (n_gpu == 2) {
                GGML_ASSERT(ggml_backend_dev_type(model->dev_layer(0)) == GGML_BACKEND_DEVICE_TYPE_CPU);
                GGML_ASSERT(ggml_backend_dev_type(model->dev_layer(1)) == GGML_BACKEND_DEVICE_TYPE_GPU);
            }
            GGML_ASSERT(model->hadamard_rotations.size() == 2);
            GGML_ASSERT(model->hadamard_inverses.size() == 1);
            const auto & inverse = model->hadamard_inverses.begin()->second;
            GGML_ASSERT(ggml_backend_buffer_get_type(inverse.rot->buffer) ==
                    ggml_backend_dev_buffer_type(model->dev_layer(0)));
            for (const auto * transforms : { &model->hadamard_rotations, &model->hadamard_inverses }) {
                for (const auto & entry : *transforms) {
                    for (const auto * tensor : { entry.second.rot, entry.second.signs }) {
                        GGML_ASSERT(tensor && tensor->buffer);
                        GGML_ASSERT((tensor->data == nullptr) == model->hparams.no_alloc);
                    }
                }
            }
        }
        auto cp = llama_context_default_params();
        cp.n_ctx = 256;
        cp.n_batch = cp.n_ubatch = 32;
        cp.type_k = cp.type_v = GGML_TYPE_F16;
        llama_context_ptr real_ctx(llama_init_from_model(real.get(), cp));
        llama_context_ptr dry_ctx(llama_init_from_model(dry.get(), cp));
        GGML_ASSERT(real_ctx && dry_ctx);
        auto * real_gf = real_ctx->get_gf_res_reserve()->get_gf();
        auto * dry_gf = dry_ctx->get_gf_res_reserve()->get_gf();
        GGML_ASSERT(ggml_graph_n_nodes(real_gf) == ggml_graph_n_nodes(dry_gf));
        int rotations = 0;
        for (int i = 0; i < ggml_graph_n_nodes(real_gf); ++i) {
            const auto * a = ggml_graph_node(real_gf, i);
            const auto * b = ggml_graph_node(dry_gf, i);
            GGML_ASSERT(a->op == b->op && a->type == b->type && ggml_are_same_shape(a, b));
            rotations += a->op == GGML_OP_MUL_MAT &&
                reinterpret_cast<const int32_t *>(a->op_params)[1] == GGML_HINT_SRC0_IS_HADAMARD;
        }
        // two input rotations, plus the embedding inverse on both the token
        // and the mixed-batch lookup branch of the input select
        GGML_ASSERT(rotations == 4);
    }

    // Optional means absent is allowed, not that malformed metadata is ignored.
    for (int variant = 0; variant < 5; ++variant) {
        auto meta = metadata();
        if (variant == 0) {
            gguf_remove_key(meta.get(), "prism.hadamard.inverse_weight_names");
        } else if (variant == 1) {
            gguf_set_val_str(meta.get(), "prism.hadamard.inverse_weight_names", "token_embd.weight");
        } else if (variant == 2) {
            const int32_t value = 1;
            gguf_set_arr_data(meta.get(), "prism.hadamard.inverse_weight_names", GGUF_TYPE_INT32, &value, 1);
        } else if (variant == 3) {
            const int32_t widths[] = { 256, 256 };
            std::vector<int32_t> signs(512, 1);
            gguf_set_arr_data(meta.get(), "prism.hadamard.sign_widths", GGUF_TYPE_INT32, widths, 2);
            gguf_set_arr_data(meta.get(), "prism.hadamard.sign_values", GGUF_TYPE_INT32, signs.data(), signs.size());
        }
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = 0;
        mp.no_alloc = true;
        llama_model_ptr model(llama_model_init_from_user(meta.get(), set_tensor_data, nullptr, mp));
        GGML_ASSERT(bool(model) == (variant == 0 || variant == 4));
    }
    printf("Bonsai loader: dry-fit graph/memory, placement and metadata contracts passed\n");
}

static void test_qwen4_ple_recurrent_resize(const size_t seed) {
    gguf_context_ptr gguf = get_gguf_ctx(LLM_ARCH_QWEN4EXP, true);
    // These owners precede the model so its borrowed synthetic PLE weights stay
    // alive until after the model/context are destroyed.
    ggml_context_ptr ple_ctx;
    ggml_backend_buffer_ptr ple_buf;
    llama_model_params model_params = llama_model_default_params();
    model_params.progress_callback = silent_model_load_progress;
    ggml_backend_dev_t cpu_devices[] = { nullptr };
    model_params.devices = cpu_devices;
    tensor_data_params tmp = { seed, 0.01f };
    llama_model_ptr model(llama_model_init_from_user(gguf.get(), set_tensor_data, &tmp, model_params));
    GGML_ASSERT(model != nullptr);

    // Install a small but structurally complete PLE layer on the generated Qwen4
    // model. One 256-wide hash head keeps the embedding input compatible with the
    // ordinary model width without requiring a large real PLE GGUF fixture.
    auto & hp = model->hparams;
    hp.is_ple_impl.set(0);
    hp.ple_ngram_size = 2;
    hp.ple_heads_per_ngram = 1;
    hp.ple_conv_kernel = 2;
    hp.ple_n_heads = 1;
    hp.ple_head_dim = 256;
    hp.n_embd_per_layer = 256;
    hp.ple_eos_token_id = 0;
    hp.ple_layer_multipliers[0] = 1;
    hp.ple_layer_multipliers[1] = 3;
    hp.ple_head_offsets[0] = 0;
    hp.ple_head_vocab_sizes[0] = 128;
    GGML_ASSERT(hp.ple_conv_state() > 0);

    ggml_init_params tensor_params = {
        /* .mem_size   = */ 8*ggml_tensor_overhead(),
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ true,
    };
    ple_ctx.reset(ggml_init(tensor_params));
    GGML_ASSERT(ple_ctx != nullptr);
    auto make_2d = [&](int64_t ne0, int64_t ne1, const char * name) {
        ggml_tensor * tensor = ggml_new_tensor_2d(ple_ctx.get(), GGML_TYPE_F32, ne0, ne1);
        ggml_set_name(tensor, name);
        return tensor;
    };
    model->per_layer_tok_embd      = make_2d(256, 128, "per_layer_token_embd.weight");
    model->layers[0].ple_key        = make_2d(256, 1024, "blk.0.ple_key.weight");
    model->layers[0].ple_value      = make_2d(256, 256, "blk.0.ple_value.weight");
    model->layers[0].ple_norm_key   = make_2d(hp.n_embd, hp.dsv4_hc_mult, "blk.0.ple_norm_key.weight");
    model->layers[0].ple_norm_query = make_2d(hp.n_embd, hp.dsv4_hc_mult, "blk.0.ple_norm_query.weight");
    model->layers[0].ple_norm_conv  = make_2d(hp.n_embd, hp.dsv4_hc_mult, "blk.0.ple_norm_conv.weight");
    model->layers[0].ple_conv1d     = make_2d(2, 1024, "blk.0.ple_conv1d.weight");
    ple_buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(ple_ctx.get(), ggml_backend_cpu_buffer_type()));
    GGML_ASSERT(ple_buf != nullptr);
    for (ggml_tensor * tensor = ggml_get_first_tensor(ple_ctx.get()); tensor != nullptr;
            tensor = ggml_get_next_tensor(ple_ctx.get(), tensor)) {
        set_tensor_data(tensor, &tmp);
    }

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx = 16;
    ctx_params.n_batch = 16;
    ctx_params.n_ubatch = 16;
    ctx_params.n_seq_max = 4;
    ctx_params.n_rs_seq = 3;
    ctx_params.n_threads = 1;
    ctx_params.n_threads_batch = 1;
    llama_context_ptr ctx(llama_init_from_model(model.get(), ctx_params));
    GGML_ASSERT(ctx != nullptr);

    llama_memory_t memory = llama_get_memory(ctx.get());
    auto * hybrid = dynamic_cast<llama_memory_hybrid *>(memory);
    GGML_ASSERT(hybrid != nullptr);
    llama_memory_recurrent * recurrent = hybrid->get_mem_recr();
    GGML_ASSERT(recurrent != nullptr && recurrent->size == 4 && recurrent->n_rs_seq == 3);
    GGML_ASSERT(recurrent->p_l[0] != nullptr);

    const size_t row_bytes = ggml_row_size(recurrent->p_l[0]->type, model->hparams.ple_conv_state());
    std::vector<uint8_t> initial(row_bytes);
    for (size_t i = 0; i < initial.size(); ++i) {
        initial[i] = uint8_t((17*i + 29) & 0xff);
    }
    ggml_backend_tensor_set(recurrent->p_l[0], initial.data(), 0, initial.size());

    ggml_tensor * p_before_shrink = recurrent->p_l[0];
    GGML_ASSERT(llama_memory_recurrent_shrink(memory, 1));
    GGML_ASSERT(recurrent->size == 1 && recurrent->p_l[0] != p_before_shrink);
    GGML_ASSERT(recurrent->p_l[0]->ne[1] == int64_t(1 + recurrent->n_rs_seq));
    std::vector<uint8_t> copied(row_bytes);
    ggml_backend_tensor_get(recurrent->p_l[0], copied.data(), 0, copied.size());
    GGML_ASSERT(copied == initial);

    // This is the production failure: graph construction must observe the resized
    // PLE row rather than the stale four-cell allocation left by the old resize.
    llama_token first = 1;
    GGML_ASSERT(llama_decode(ctx.get(), llama_batch_get_one(&first, 1)) == 0);
    llama_synchronize(ctx.get());

    ggml_tensor * p_before_failure = recurrent->p_l[0];
    std::vector<uint8_t> state_before_failure(ggml_nbytes(p_before_failure));
    ggml_backend_tensor_get(p_before_failure, state_before_failure.data(), 0, state_before_failure.size());
#ifdef _WIN32
    _putenv_s("LLAMA_RECURRENT_RESIZE_TEST_FAIL", "before_publish");
#else
    setenv("LLAMA_RECURRENT_RESIZE_TEST_FAIL", "before_publish", 1);
#endif
    const bool failed_expand = llama_memory_recurrent_expand(memory, 2);
#ifdef _WIN32
    _putenv_s("LLAMA_RECURRENT_RESIZE_TEST_FAIL", "");
#else
    unsetenv("LLAMA_RECURRENT_RESIZE_TEST_FAIL");
#endif
    GGML_ASSERT(!failed_expand && recurrent->size == 1 && recurrent->p_l[0] == p_before_failure);
    std::vector<uint8_t> state_after_failure(state_before_failure.size());
    ggml_backend_tensor_get(recurrent->p_l[0], state_after_failure.data(), 0, state_after_failure.size());
    GGML_ASSERT(state_after_failure == state_before_failure);

    GGML_ASSERT(llama_memory_recurrent_expand(memory, 2));
    GGML_ASSERT(recurrent->size == 2 && recurrent->p_l[0] != p_before_failure);
    GGML_ASSERT(recurrent->p_l[0]->ne[1] == int64_t(2*(1 + recurrent->n_rs_seq)));
    llama_token second = 2;
    GGML_ASSERT(llama_decode(ctx.get(), llama_batch_get_one(&second, 1)) == 0);
    llama_synchronize(ctx.get());

    // A four-token speculative verify must populate rollback histories for
    // both Qwen4 convolution owners. Roll back two rejected tokens and compare
    // the next-token logits with a context that never observed them.
    llama_context_params rollback_params = ctx_params;
    rollback_params.n_seq_max = 1;
    llama_context_ptr rollback_ctx(llama_init_from_model(model.get(), rollback_params));
    llama_context_ptr reference_ctx(llama_init_from_model(model.get(), rollback_params));
    GGML_ASSERT(rollback_ctx != nullptr && reference_ctx != nullptr);

    const llama_token rollback_tokens[] = { 7, 11, 13, 17, 19, 23 };
    const auto decode_range = [&](llama_context * lctx, int begin, int end, bool logits) {
        llama_batch batch = llama_batch_init(end - begin, 0, 1);
        for (int i = begin; i < end; ++i) {
            common_batch_add(batch, rollback_tokens[i], i, { 0 }, logits && i + 1 == end);
        }
        const bool ok = llama_decode(lctx, batch) == 0;
        llama_batch_free(batch);
        return ok;
    };

    GGML_ASSERT(decode_range(reference_ctx.get(), 0, 4, false));
    GGML_ASSERT(decode_range(rollback_ctx.get(),  0, 2, false));
    GGML_ASSERT(decode_range(rollback_ctx.get(),  2, 6, false));
    GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(rollback_ctx.get()), 0, 4, -1));
    GGML_ASSERT(decode_range(reference_ctx.get(), 4, 5, true));
    GGML_ASSERT(decode_range(rollback_ctx.get(),  4, 5, true));
    llama_synchronize(reference_ctx.get());
    llama_synchronize(rollback_ctx.get());

    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    const float * reference_logits = llama_get_logits(reference_ctx.get());
    const float * rollback_logits  = llama_get_logits(rollback_ctx.get());
    GGML_ASSERT(reference_logits != nullptr && rollback_logits != nullptr);
    for (int32_t i = 0; i < n_vocab; ++i) {
        GGML_ASSERT(fabsf(reference_logits[i] - rollback_logits[i]) <= 1e-6f);
    }

    printf("Qwen4 PLE recurrent resize/rollback test PASSED\n");
}

static std::vector<float> get_logits(
        llama_model * model, llama_context * lctx, const std::vector<llama_token> & tokens, bool encode = false);

static void test_dflash_selector_family_contract() {
    using family = llm_dflash_selector_family;

    // Enum-to-enum checks alone miss collisions with unrelated architecture
    // tensors. Verify the wire names that the loader will actually request.
    const LLM_TN tn(LLM_ARCH_DFLASH);
    GGML_ASSERT(tn(LLM_TENSOR_DFLASH2_SELECTOR_HIDDEN, "weight").str() == "selector.hidden_proj.weight");
    GGML_ASSERT(tn(LLM_TENSOR_DFLASH2_SELECTOR_PRED).str() == "selector.pred_codebook");
    GGML_ASSERT(tn(LLM_TENSOR_DFLASH2_SELECTOR_SUCC).str() == "selector.succ_codebook");
    GGML_ASSERT(tn(LLM_TENSOR_DFLASH2_ATTN_CONV_BASE, 0).str() == "blk.0.attn_conv.base");
    GGML_ASSERT(tn(LLM_TENSOR_DFLASH2_ATTN_CONV_PROJ, "weight", 0).str() == "blk.0.attn_conv.proj.weight");
    GGML_ASSERT(tn(LLM_TENSOR_DFLASH2_FFN_CONV_BASE, 0).str() == "blk.0.ffn_conv.base");
    GGML_ASSERT(tn(LLM_TENSOR_DFLASH2_FFN_CONV_PROJ, "weight", 0).str() == "blk.0.ffn_conv.proj.weight");
    GGML_ASSERT(tn(LLM_TENSOR_SSM_G, 0).str() == "blk.0.ssm_g");
    GGML_ASSERT(tn(LLM_TENSOR_HRM_Z_L_INIT).str() == "hrm.z_l_init");

    GGML_ASSERT(llm_dflash_selector_family_from_identity(false, false, false) == family::none);
    GGML_ASSERT(llm_dflash_selector_family_from_identity(true,  false, false) == family::unidentified);
    GGML_ASSERT(llm_dflash_selector_family_from_identity(false, true,  false) == family::fork_dflash2);
    GGML_ASSERT(llm_dflash_selector_family_from_identity(true,  true,  false) == family::fork_dflash2);
    GGML_ASSERT(llm_dflash_selector_family_from_identity(false, false, true)  == family::upstream_compat);
    GGML_ASSERT(llm_dflash_selector_family_from_identity(true,  false, true)  == family::upstream_compat);
    GGML_ASSERT(llm_dflash_selector_family_from_identity(false, true,  true)  == family::mixed);
    GGML_ASSERT(llm_dflash_selector_family_from_identity(true,  true,  true)  == family::mixed);

    const auto fork_schema = llm_dflash_selector_tensor_schema_for_family(family::fork_dflash2);
    GGML_ASSERT(fork_schema.valid);
    GGML_ASSERT(fork_schema.selector_hidden == LLM_TENSOR_DFLASH2_SELECTOR_HIDDEN);
    GGML_ASSERT(fork_schema.selector_pred   == LLM_TENSOR_DFLASH2_SELECTOR_PRED);
    GGML_ASSERT(fork_schema.selector_succ   == LLM_TENSOR_DFLASH2_SELECTOR_SUCC);
    GGML_ASSERT(fork_schema.attn_conv_base  == LLM_TENSOR_DFLASH2_ATTN_CONV_BASE);
    GGML_ASSERT(fork_schema.attn_conv_proj  == LLM_TENSOR_DFLASH2_ATTN_CONV_PROJ);
    GGML_ASSERT(fork_schema.ffn_conv_base   == LLM_TENSOR_DFLASH2_FFN_CONV_BASE);
    GGML_ASSERT(fork_schema.ffn_conv_proj   == LLM_TENSOR_DFLASH2_FFN_CONV_PROJ);
    GGML_ASSERT(!fork_schema.selector_codebooks_have_weight_suffix);

    const auto upstream_schema = llm_dflash_selector_tensor_schema_for_family(family::upstream_compat);
    GGML_ASSERT(upstream_schema.valid);
    GGML_ASSERT(upstream_schema.selector_hidden == LLM_TENSOR_DFLASH_SELECTOR_HIDDEN);
    GGML_ASSERT(upstream_schema.selector_pred   == LLM_TENSOR_DFLASH_SELECTOR_PREV);
    GGML_ASSERT(upstream_schema.selector_succ   == LLM_TENSOR_DFLASH_SELECTOR_NEXT);
    GGML_ASSERT(upstream_schema.attn_conv_base  == LLM_TENSOR_DFLASH_ATTN_CONV_BASE);
    GGML_ASSERT(upstream_schema.attn_conv_proj  == LLM_TENSOR_DFLASH_ATTN_CONV_PROJ);
    GGML_ASSERT(upstream_schema.ffn_conv_base   == LLM_TENSOR_DFLASH_FFN_CONV_BASE);
    GGML_ASSERT(upstream_schema.ffn_conv_proj   == LLM_TENSOR_DFLASH_FFN_CONV_PROJ);
    GGML_ASSERT(upstream_schema.selector_codebooks_have_weight_suffix);

    GGML_ASSERT(!llm_dflash_selector_tensor_schema_for_family(family::none).valid);
    GGML_ASSERT(!llm_dflash_selector_tensor_schema_for_family(family::mixed).valid);
    GGML_ASSERT(!llm_dflash_selector_tensor_schema_for_family(family::unidentified).valid);
}

// Shared k-pool representatives must never name different member groups.
static void test_qwen4_kpool_remove_alias_cpu(llama_model * model) {
    auto params = llama_context_default_params();
    params.n_ctx = 128;
    params.n_batch = params.n_ubatch = 64;
    params.n_seq_max = 2;
    params.n_threads = params.n_threads_batch = 2;
    params.kv_unified = true;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    llama_context_ptr ctx(llama_init_from_model(model, params));
    GGML_ASSERT(ctx);
    auto * memory = dynamic_cast<llama_memory_hybrid_idx *>(llama_get_memory(ctx.get()));
    GGML_ASSERT(memory && memory->get_kpool() == 4 && memory->get_kpool_by_order());
    llama_batch batch = llama_batch_init(8, 0, 1);
    for (int p = 0; p < 8; ++p) {
        common_batch_add(batch, p + 1, p, {0}, true);
    }
    GGML_ASSERT(llama_decode(ctx.get(), batch) == 0);
    GGML_ASSERT(memory->try_seq_cp(0, 1, -1, -1));
    const auto snapshot = [&]() {
        std::vector<uint8_t> bytes(llama_state_get_size(ctx.get()));
        GGML_ASSERT(llama_state_get_data(ctx.get(), bytes.data(), bytes.size()) == bytes.size());
        return bytes;
    };
    const auto before = snapshot();
    using remove_fn = bool (llama_memory_hybrid_idx::*)(llama_seq_id, llama_pos, llama_pos);
    const remove_fn removals[] = {
        &llama_memory_hybrid_idx::seq_rm, &llama_memory_hybrid_idx::seq_rm_attn,
        &llama_memory_hybrid_idx::seq_rm_transient, &llama_memory_hybrid_idx::seq_rm_attn_transient,
    };
    for (const auto remove : removals) {
        // A's [4,5,6,7] and B's proposed [0,5,6,7] would share rep7.
        // Refuse before changing any of the three children, including bytes.
        GGML_ASSERT(!(memory->*remove)(1, 1, 5));
        GGML_ASSERT(snapshot() == before);
        for (llama_pos prefix : {2, 4}) {
            // Both unaligned and pool-aligned prefix trims are still valid.
            GGML_ASSERT((memory->*remove)(1, 0, prefix));
            GGML_ASSERT(memory->get_mem_idx()->seq_pos_min(1) == prefix);
            GGML_ASSERT(memory->get_mem_attn()->seq_pos_min(1) == prefix);
            GGML_ASSERT(memory->get_mem_idx()->get_cells(0).seq_pos_get(0).size() == 8);
            common_batch_clear(batch);
            common_batch_add(batch, 9, 8, {1}, true);
            GGML_ASSERT(llama_decode(ctx.get(), batch) == 0);
            GGML_ASSERT(llama_state_set_data(ctx.get(), before.data(), before.size()) == before.size());
        }
    }
    GGML_ASSERT(memory->seq_rm_attn_transient(1, 7, -1)); // valid shared suffix rollback
    GGML_ASSERT(memory->get_mem_idx()->get_cells(0).seq_pos_get(0).size() == 8);
    GGML_ASSERT(llama_state_set_data(ctx.get(), before.data(), before.size()) == before.size());
    // The same middle edit is supported once representatives are not shared.
    GGML_ASSERT(memory->seq_rm(1, -1, -1));
    GGML_ASSERT(memory->seq_rm(0, 1, 5));
    GGML_ASSERT(memory->get_mem_idx()->get_cells(0).seq_pos_get(0).size() == 4);
    GGML_ASSERT(memory->seq_rm(-1, -1, -1));
    llama_batch_free(batch);
    std::puts("Qwen4 kpool shared representative refusal / valid prefix trims: PASS");
}

// The loader admits only compress ratios in [1, 64], the k-pool width the index cache stores.
static void test_qwen4_compress_ratio_admission_cpu(size_t seed) {
    const auto load_with_ratios = [&](const std::array<uint32_t, 2> & ratios) {
        gguf_context_ptr gguf = get_gguf_ctx(LLM_ARCH_QWEN4EXP, true);
        gguf_set_arr_data(gguf.get(), "qwen4exp.attention.compress_ratios", GGUF_TYPE_UINT32,
                          ratios.data(), ratios.size());
        llama_model_params model_params = llama_model_default_params();
        model_params.progress_callback = silent_model_load_progress;
        ggml_backend_dev_t cpu_devices[] = { nullptr };
        model_params.devices = cpu_devices;
        tensor_data_params tmp = { seed, 0.01f };
        return llama_model_ptr(llama_model_init_from_user(
                gguf.get(), set_tensor_data, &tmp, model_params));
    };
    GGML_ASSERT(load_with_ratios({ 4, 8 }) != nullptr);
    GGML_ASSERT(load_with_ratios({ 4, 0 }) == nullptr);
    GGML_ASSERT(load_with_ratios({ 4, 65 }) == nullptr);
    {
        gguf_context_ptr gguf = get_gguf_ctx(LLM_ARCH_QWEN4EXP, true);
        const std::array<int32_t, 2> ratios = { 4, -1 };
        gguf_set_arr_data(gguf.get(), "qwen4exp.attention.compress_ratios", GGUF_TYPE_INT32,
                          ratios.data(), ratios.size());
        llama_model_params model_params = llama_model_default_params();
        model_params.progress_callback = silent_model_load_progress;
        ggml_backend_dev_t cpu_devices[] = { nullptr };
        model_params.devices = cpu_devices;
        tensor_data_params tmp = { seed, 0.01f };
        llama_model_ptr invalid(llama_model_init_from_user(
                gguf.get(), set_tensor_data, &tmp, model_params));
        GGML_ASSERT(invalid == nullptr);
    }
}

static void test_qwen4_indexed_cache_admission(const size_t seed) {
    // Keep model-level admission aligned with the implemented Meta split path.
    // Otherwise the generic backend test below silently skips its tensor arm.
    GGML_ASSERT(llm_arch_supports_sm_tensor(LLM_ARCH_QWEN4EXP));
    struct qsa_trace {
        size_t raw_key_nodes = 0;
        size_t score_nodes = 0;
        size_t top_k_nodes = 0;
        bool score_q_reshape_seen = false;
        bool score_q_has_redundant_cont = false;
    };

    const auto trace_qsa = [](ggml_tensor * tensor, bool ask, void * user_data) {
        if (!ask) {
            return true;
        }
        auto & trace = *static_cast<qsa_trace *>(user_data);
        const std::string name = ggml_get_name(tensor);
        trace.raw_key_nodes += name.find("indexer_k_raw") != std::string::npos;
        trace.score_nodes   += name.find("indexer_score") != std::string::npos;
        trace.top_k_nodes   += name.find("indexer_top_k") != std::string::npos;
        if (name.find("indexer_score-") != std::string::npos) {
            std::vector<ggml_tensor *> pending = { tensor };
            while (!pending.empty()) {
                ggml_tensor * node = pending.back();
                pending.pop_back();
                if (node->op == GGML_OP_MUL_MAT && node->src[1] != nullptr) {
                    trace.score_q_reshape_seen |= node->src[1]->op == GGML_OP_RESHAPE;
                    trace.score_q_has_redundant_cont |= node->src[1]->op == GGML_OP_RESHAPE &&
                            node->src[1]->src[0] != nullptr && node->src[1]->src[0]->op == GGML_OP_CONT;
                    continue;
                }
                for (ggml_tensor * src : node->src) {
                    if (src != nullptr) {
                        pending.push_back(src);
                    }
                }
            }
        }
        return false;
    };

    // The index cache must still be populated when every cache cell fits within
    // the QSA budget, but selection-only graph work must disappear.  Pin the exact
    // ratio-4 boundary: top_k 256 covers all 256 cells, while 252 selects 255.
    {
        gguf_context_ptr dense_gguf = get_gguf_ctx(LLM_ARCH_QWEN4EXP, true);
        gguf_set_val_u32(dense_gguf.get(), "qwen4exp.attention.indexer.top_k", 256);
        qsa_trace dense_trace;
        auto dense = get_model_and_ctx(
                dense_gguf.get(), nullptr, seed, {}, LLAMA_SPLIT_MODE_LAYER, false,
                trace_qsa, &dense_trace);
        // Persistence identity binds each active pooling semantic, including
        // GLM's configurable tail policy; inert defaults must not invalidate
        // ordinary non-pooled families.
        auto & hp = dense.first->hparams;
        const auto digest = [&]() {
            std::array<uint8_t, 32> value = {};
            GGML_ASSERT(llama_model_semantic_family_digest(dense.first.get(), value.data()));
            return value;
        };
        const auto pooled_identity = digest();
        const auto changes_identity = [&](auto & field, auto value) {
            const auto before = digest();
            const auto original = field;
            field = value;
            GGML_ASSERT(digest() != before);
            field = original;
            GGML_ASSERT(digest() == before);
        };
        changes_identity(hp.indexer_kpool, hp.indexer_kpool + 1);
        changes_identity(hp.indexer_kpool_row, hp.indexer_kpool_row + 1);
        changes_identity(hp.indexer_kpool_by_order, !hp.indexer_kpool_by_order);
        changes_identity(hp.indexer_kpool_select_tail, !hp.indexer_kpool_select_tail);
        changes_identity(hp.n_value_expert, 2u);
        hp.n_value_expert = 2;
        changes_identity(hp.n_value_expert_used, 1u);
        hp.n_value_expert = 0;
        changes_identity(hp.n_layer_decision, 1u);
        changes_identity(hp.pooling_type_cls, LLAMA_POOLING_TYPE_MEAN);
        hp.pooling_type_cls = LLAMA_POOLING_TYPE_CLS;
        GGML_ASSERT(digest() == pooled_identity); // explicit legacy default
        hp.pooling_type_cls = LLAMA_POOLING_TYPE_UNSPECIFIED;
        const auto saved_pool = hp.indexer_kpool;
        hp.indexer_kpool = 0;
        const auto ordinary_identity = digest();
        GGML_ASSERT(ordinary_identity != pooled_identity);
        const auto saved_row = hp.indexer_kpool_row;
        hp.indexer_kpool_row++;
        hp.indexer_kpool_by_order = !hp.indexer_kpool_by_order;
        hp.indexer_kpool_select_tail = !hp.indexer_kpool_select_tail;
        GGML_ASSERT(digest() == ordinary_identity);
        hp.indexer_kpool_row = saved_row;
        hp.indexer_kpool_by_order = !hp.indexer_kpool_by_order;
        hp.indexer_kpool_select_tail = !hp.indexer_kpool_select_tail;
        hp.indexer_kpool = saved_pool;
        GGML_ASSERT(digest() == pooled_identity);
        const auto dense_logits = get_logits(dense.first.get(), dense.second.get(), { 1, 2, 3, 4 });
        GGML_ASSERT(dense_trace.raw_key_nodes > 0);
        GGML_ASSERT(dense_trace.score_nodes == 0);
        GGML_ASSERT(dense_trace.top_k_nodes == 0);

        // Compare against the same loaded weights with QSA disabled.  This keeps
        // the random tensor realization fixed while proving the all-cell shortcut
        // is the ordinary dense-attention path, not merely a smaller graph.
        dense.second.reset();
        const auto compress_ratios = dense.first->hparams.dsv4_compress_ratios;
        std::fill(dense.first->hparams.dsv4_compress_ratios.begin(),
                  dense.first->hparams.dsv4_compress_ratios.end(), 0);
        llama_context_params dense_ref_params = llama_context_default_params();
        dense_ref_params.n_ctx = 0;
        dense_ref_params.n_threads = 4;
        dense_ref_params.n_threads_batch = 4;
        dense_ref_params.n_ubatch = 64;
        llama_context_ptr dense_ref(llama_init_from_model(dense.first.get(), dense_ref_params));
        GGML_ASSERT(dense_ref != nullptr);
        const auto dense_ref_logits = get_logits(dense.first.get(), dense_ref.get(), { 1, 2, 3, 4 });
        GGML_ASSERT(dense_logits.size() == dense_ref_logits.size());
        for (size_t i = 0; i < dense_logits.size(); ++i) {
            GGML_ASSERT(std::abs(dense_logits[i] - dense_ref_logits[i]) <= 1.0e-5f);
        }
        dense_ref.reset();
        dense.first->hparams.dsv4_compress_ratios = compress_ratios;

        gguf_context_ptr sparse_gguf = get_gguf_ctx(LLM_ARCH_QWEN4EXP, true);
        gguf_set_val_u32(sparse_gguf.get(), "qwen4exp.attention.indexer.top_k", 252);
        qsa_trace sparse_trace;
        auto sparse = get_model_and_ctx(
                sparse_gguf.get(), nullptr, seed, {}, LLAMA_SPLIT_MODE_LAYER, false,
                trace_qsa, &sparse_trace);
        (void) get_logits(sparse.first.get(), sparse.second.get(), { 1, 2, 3, 4 });
        GGML_ASSERT(sparse_trace.raw_key_nodes > 0);
        GGML_ASSERT(sparse_trace.score_nodes > 0);
        GGML_ASSERT(sparse_trace.top_k_nodes > 0);
        // Final upstream uses the fused lightning indexer, not the old explicit score matmul.
        GGML_ASSERT(!sparse_trace.score_q_has_redundant_cont);
    }

    // Ratio-1 native checkpoints use singleton pools with no tail. Exercise both
    // dense and sparse graphs, including the full cache where every cell is a rep.
    for (uint32_t budget : { 256u, 4u }) {
        gguf_context_ptr gguf = get_gguf_ctx(LLM_ARCH_QWEN4EXP, true);
        const std::array<uint32_t, 2> ratios = { 1, 1 };
        gguf_set_arr_data(gguf.get(), "qwen4exp.attention.compress_ratios", GGUF_TYPE_UINT32,
                          ratios.data(), ratios.size());
        gguf_set_val_u32(gguf.get(), "qwen4exp.attention.indexer.top_k", budget);
        qsa_trace trace;
        auto singleton = get_model_and_ctx(
                gguf.get(), nullptr, seed, {}, LLAMA_SPLIT_MODE_LAYER, false, trace_qsa, &trace);
        GGML_ASSERT(singleton.first->hparams.indexer_kpool == 1);
        const auto logits = get_logits(singleton.first.get(), singleton.second.get(),
                                       std::vector<llama_token>(256, 1));
        GGML_ASSERT(std::all_of(logits.begin(), logits.end(), [](float x) { return std::isfinite(x); }));
        GGML_ASSERT(trace.raw_key_nodes > 0);
        GGML_ASSERT((trace.top_k_nodes > 0) == (budget < 256));
    }

    // A graph built for the dense 256-cell watermark must be rejected and rebuilt
    // when the active cache pads to 512.  Also prove that the dense phase writes
    // real raw index keys into the mirrored cells needed by that later sparse graph.
    {
        gguf_context_ptr transition_gguf = get_gguf_ctx(LLM_ARCH_QWEN4EXP, true);
        gguf_set_val_u32(transition_gguf.get(), "qwen4exp.context_length", 512);
        gguf_set_val_u32(transition_gguf.get(), "qwen4exp.attention.indexer.top_k", 256);
        qsa_trace transition_trace;
        auto transition = get_model_and_ctx(
                transition_gguf.get(), nullptr, seed, {}, LLAMA_SPLIT_MODE_LAYER, false,
                trace_qsa, &transition_trace);

        auto * transition_memory = dynamic_cast<llama_memory_hybrid_idx *>(
                llama_get_memory(transition.second.get()));
        GGML_ASSERT(transition_memory != nullptr);
        auto * transition_idx = transition_memory->get_mem_idx();
        GGML_ASSERT(transition_idx != nullptr);
        const auto idx_layers = transition_idx->get_layer_ids();
        GGML_ASSERT(!idx_layers.empty());
        ggml_tensor * idx_storage = transition_idx->get_k_storage(idx_layers.front());
        GGML_ASSERT(idx_storage != nullptr);
        std::vector<uint8_t> idx_before(ggml_nbytes(idx_storage));
        ggml_backend_tensor_get(idx_storage, idx_before.data(), 0, idx_before.size());

        std::vector<llama_token> first_watermark(256, 1);
        (void) get_logits(transition.first.get(), transition.second.get(), first_watermark);
        GGML_ASSERT(transition_trace.raw_key_nodes > 0);
        GGML_ASSERT(transition_trace.score_nodes == 0);
        GGML_ASSERT(transition_trace.top_k_nodes == 0);
        GGML_ASSERT(transition_idx->seq_pos_max(0) == 255);

        std::vector<uint8_t> idx_after_dense(idx_before.size());
        ggml_backend_tensor_get(idx_storage, idx_after_dense.data(), 0, idx_after_dense.size());
        GGML_ASSERT(idx_after_dense != idx_before);

        const auto & dense_cells = transition_idx->get_cells(0);
        uint32_t late_cell = dense_cells.size();
        for (uint32_t i = 0; i < dense_cells.size(); ++i) {
            if (!dense_cells.is_empty(i) && dense_cells.seq_has(i, 0) && dense_cells.pos_get(i) == 255) {
                late_cell = i;
                break;
            }
        }
        GGML_ASSERT(late_cell < dense_cells.size());
        const size_t idx_row_size = ggml_row_size(idx_storage->type, idx_storage->ne[0]);
        const size_t late_offset = (size_t) late_cell * idx_row_size;
        GGML_ASSERT(late_offset + idx_row_size <= idx_before.size());
        GGML_ASSERT(!std::equal(
                idx_before.begin() + late_offset,
                idx_before.begin() + late_offset + idx_row_size,
                idx_after_dense.begin() + late_offset));

        transition_trace = {};
        // Keep the same 64-token ubatch geometry used at the dense watermark;
        // selection mode is then the only graph-reuse discriminator that changes.
        llama_batch next = llama_batch_init(64, 0, 1);
        for (llama_pos pos = 256; pos < 320; ++pos) {
            common_batch_add(next, 2, pos, { 0 }, true);
        }
        GGML_ASSERT(llama_decode(transition.second.get(), next) == 0);
        GGML_ASSERT(llama_get_logits_ith(transition.second.get(), 63) != nullptr);
        llama_batch_free(next);
        GGML_ASSERT(transition_trace.raw_key_nodes > 0);
        GGML_ASSERT(transition_trace.score_nodes > 0);
        GGML_ASSERT(transition_trace.top_k_nodes > 0);
        GGML_ASSERT(transition_idx->seq_pos_max(0) == 319);
    }

    gguf_context_ptr gguf_ctx = get_gguf_ctx(LLM_ARCH_QWEN4EXP, true);
    auto model_and_ctx = get_model_and_ctx(gguf_ctx.get(), nullptr, seed, {});
    test_qwen4_kpool_remove_alias_cpu(model_and_ctx.first.get());
    test_qwen4_compress_ratio_admission_cpu(seed);

    // Phase-0 VBR ownership/accounting contract. Qwen4's attention KV is the only storage whose
    // representation may be selected by Turbo/VBR; recurrent state is fixed and the QSA indexer
    // is a separate context-linear F16 cache. Pin both the production tree and the reference
    // full-model arithmetic before enabling the currently-refused controller.
    {
        constexpr uint64_t n_ctx_train       = 262144;
        constexpr uint64_t n_attn_layers     = 12;
        constexpr uint64_t n_kv_values_side  = 2 * 256;
        constexpr uint64_t n_index_values    = 128;
        constexpr uint64_t bytes_f16         = 2;
        constexpr uint64_t ref_attn_f16      = n_attn_layers * 2 * n_kv_values_side * bytes_f16 * n_ctx_train;
        constexpr uint64_t ref_index_generic = n_attn_layers * n_index_values * bytes_f16 * n_ctx_train;
        GGML_ASSERT(ref_attn_f16 == 6ULL * 1024 * 1024 * 1024);
        GGML_ASSERT(ref_index_generic == 768ULL * 1024 * 1024);

        auto * memory = dynamic_cast<llama_memory_hybrid_idx *>(llama_get_memory(model_and_ctx.second.get()));
        GGML_ASSERT(memory != nullptr);
        GGML_ASSERT(memory->get_mem_attn() != nullptr);
        GGML_ASSERT(memory->get_mem_recr() != nullptr);
        GGML_ASSERT(memory->get_mem_idx()  != nullptr);
        GGML_ASSERT(memory->get_mem_idx()->type_k() == GGML_TYPE_F16);
        GGML_ASSERT(memory->get_mem_idx()->type_v() == GGML_TYPE_COUNT);

        const auto merge = [](auto dst, const auto & src) {
            for (const auto & [buft, size] : src) {
                dst[buft] += size;
            }
            return dst;
        };

        const auto attn    = memory->get_mem_attn()->memory_breakdown();
        const auto recurrent = memory->get_mem_recr()->memory_breakdown();
        const auto index   = memory->get_mem_idx()->memory_breakdown();
        const auto managed = memory->memory_breakdown_vbr_managed();
        const auto fixed   = memory->memory_breakdown_fixed();
        const auto total   = memory->memory_breakdown();

        GGML_ASSERT(managed == memory->get_mem_attn()->memory_breakdown_vbr_managed());
        GGML_ASSERT(managed == attn);
        GGML_ASSERT(fixed == memory->get_mem_recr()->memory_breakdown_fixed());
        GGML_ASSERT(total == merge(merge(attn, recurrent), index));

        const llama_memory_breakdown public_breakdown = llama_get_memory_breakdown(model_and_ctx.second.get());
        for (const auto & [buft, mb] : public_breakdown) {
            const auto it = managed.find(buft);
            GGML_ASSERT(mb.context_vbr_managed == (it == managed.end() ? 0 : it->second));
            GGML_ASSERT(mb.context_vbr_managed <= mb.context);
        }
    }

    const auto make_indexed_memory = [&](ggml_type type_k, ggml_type type_v, const auto & configure) {
        llama_memory_params params = {};
        params.type_k = type_k;
        params.type_v = type_v;
        params.swa_full = true;
        params.ctx_type = LLAMA_CONTEXT_TYPE_DEFAULT;

        llama_cparams cparams = {};
        cparams.n_ctx = 128;
        cparams.n_ctx_seq = 128;
        cparams.n_seq_max = 1;
        configure(cparams);

        std::unique_ptr<llama_memory_i> memory(model_and_ctx.first->create_memory(params, cparams));
        auto * indexed_memory = dynamic_cast<llama_memory_hybrid_idx *>(memory.get());
        GGML_ASSERT(indexed_memory != nullptr);
        GGML_ASSERT(indexed_memory->get_mem_idx() != nullptr);
        GGML_ASSERT(indexed_memory->get_mem_idx()->type_k() == GGML_TYPE_F16);
        GGML_ASSERT(indexed_memory->get_mem_idx()->type_v() == GGML_TYPE_COUNT);
        return memory;
    };

    // Qwen4-family checkpoints without indexer tensors still use the indexed
    // hybrid wrapper, but they must not advertise an impossible QSA artifact
    // companion. Model the loader's absent-indexer state by clearing the
    // index width before constructing memory and pin the canonical tree.
    {
        const uint32_t saved_indexer_head_size =
            model_and_ctx.first->hparams.indexer_head_size;
        model_and_ctx.first->hparams.indexer_head_size = 0;
        llama_memory_params params = {};
        params.type_k = GGML_TYPE_F16;
        params.type_v = GGML_TYPE_F16;
        params.swa_full = true;
        params.ctx_type = LLAMA_CONTEXT_TYPE_DEFAULT;
        llama_cparams cparams = {};
        cparams.n_ctx = 128;
        cparams.n_ctx_seq = 128;
        cparams.n_seq_max = 1;
        std::unique_ptr<llama_memory_i> without_qsa(
            model_and_ctx.first->create_memory(params, cparams));
        model_and_ctx.first->hparams.indexer_head_size =
            saved_indexer_head_size;
        auto * wrapper = dynamic_cast<llama_memory_hybrid_idx *>(without_qsa.get());
        GGML_ASSERT(wrapper != nullptr && wrapper->get_mem_idx() == nullptr);
        std::vector<llama_memory_tree_child> tree;
        GGML_ASSERT(llama_memory_tree_collect(wrapper, tree));
        GGML_ASSERT(tree.size() == 2);
        GGML_ASSERT(std::none_of(tree.begin(), tree.end(), [](const auto & child) {
            return child.qsa_index_owner != nullptr;
        }));
    }

    // CPU-bound movable Turbo sides follow the generic partial-offload policy and
    // pin to Q8_0. This is a safe backend fallback, not an architecture refusal;
    // the fixed QSA child remains F16 in both asymmetric cases.
    const auto expect_cpu_turbo_fallback = [&](ggml_type type_k, ggml_type type_v) {
        auto memory = make_indexed_memory(type_k, type_v, [](llama_cparams &) {});
        auto * indexed_memory = dynamic_cast<llama_memory_hybrid_idx *>(memory.get());
        GGML_ASSERT(indexed_memory != nullptr);
        GGML_ASSERT(indexed_memory->get_mem_attn()->type_k() ==
                    (ggml_is_turbo_kv_type(type_k) ? GGML_TYPE_Q8_0 : type_k));
        GGML_ASSERT(indexed_memory->get_mem_attn()->type_v() ==
                    (ggml_is_turbo_kv_type(type_v) ? GGML_TYPE_Q8_0 : type_v));
    };
    expect_cpu_turbo_fallback(GGML_TYPE_TURBO3_TCQ, GGML_TYPE_F16);
    expect_cpu_turbo_fallback(GGML_TYPE_F16, GGML_TYPE_TURBO3_TCQ);

    // Controller requests are admitted and remain scoped to mem_attn. These CPU
    // construction cases deliberately do not claim that a CUDA VMM controller armed;
    // the focused CUDA gate below owns that runtime contract.
    (void) make_indexed_memory(GGML_TYPE_F16, GGML_TYPE_F16, [](llama_cparams & cparams) {
        cparams.vbr_dynamic = true;
    });
    (void) make_indexed_memory(GGML_TYPE_F16, GGML_TYPE_F16, [](llama_cparams & cparams) {
        cparams.vbr_vram_budget_bytes = 1;
    });
    (void) make_indexed_memory(GGML_TYPE_F16, GGML_TYPE_F16, [](llama_cparams & cparams) {
        cparams.vbr_min_bits = 1.0;
    });

    // The internal indexed owner is now representation-ready even though public Turbo/VBR
    // admission remains refused: an ordinary non-F16 attention type must never leak into the
    // fixed QSA index child.
    {
        llama_memory_params params = {};
        params.type_k = GGML_TYPE_Q8_0;
        params.type_v = GGML_TYPE_Q8_0;
        params.swa_full = true;
        params.ctx_type = LLAMA_CONTEXT_TYPE_DEFAULT;
        llama_cparams cparams = {};
        cparams.n_ctx = 128;
        cparams.n_ctx_seq = 128;
        cparams.n_seq_max = 1;
        std::unique_ptr<llama_memory_i> memory(model_and_ctx.first->create_memory(params, cparams));
        auto * q8_indexed = dynamic_cast<llama_memory_hybrid_idx *>(memory.get());
        GGML_ASSERT(q8_indexed != nullptr);
        GGML_ASSERT(q8_indexed->get_mem_attn()->type_k() == GGML_TYPE_Q8_0);
        GGML_ASSERT(q8_indexed->get_mem_attn()->type_v() == GGML_TYPE_Q8_0);
        GGML_ASSERT(q8_indexed->get_mem_idx()->type_k() == GGML_TYPE_F16);
        GGML_ASSERT(q8_indexed->get_mem_idx()->type_v() == GGML_TYPE_COUNT);
        GGML_ASSERT(q8_indexed->memory_breakdown_vbr_managed() ==
                    q8_indexed->get_mem_attn()->memory_breakdown_vbr_managed());
    }

    auto * indexed = dynamic_cast<llama_memory_hybrid_idx *>(llama_get_memory(model_and_ctx.second.get()));
    GGML_ASSERT(indexed != nullptr);
    GGML_ASSERT(llama_memory_can_shift(indexed));

    // All attention-only/transient/copy APIs must treat the QSA indexer as auxiliary attention
    // state. Fill both recurrent slots so the first copy deterministically fails after the base
    // attention mutation; the indexed wrapper must invalidate the destination in all children.
    {
        llama_context_params mutation_params = llama_context_default_params();
        mutation_params.n_ctx = 128;
        mutation_params.n_batch = 64;
        mutation_params.n_ubatch = 64;
        mutation_params.n_seq_max = 2;
        mutation_params.kv_unified = true;
        mutation_params.n_threads = 4;
        mutation_params.n_threads_batch = 4;
        llama_context_ptr mutation_ctx(llama_init_from_model(model_and_ctx.first.get(), mutation_params));
        GGML_ASSERT(mutation_ctx != nullptr);

        auto * mutation_memory = dynamic_cast<llama_memory_hybrid_idx *>(llama_get_memory(mutation_ctx.get()));
        GGML_ASSERT(mutation_memory != nullptr);
        auto * mutation_attn = mutation_memory->get_mem_attn();
        auto * mutation_idx  = mutation_memory->get_mem_idx();
        auto * mutation_recr = mutation_memory->get_mem_recr();
        GGML_ASSERT(mutation_idx != nullptr);

        const auto decode_seq = [&](llama_seq_id seq_id, llama_token token) {
            llama_batch batch = llama_batch_init(4, 0, 1);
            for (llama_pos pos = 0; pos < 4; ++pos) {
                common_batch_add(batch, token, pos, { seq_id }, pos == 3);
            }
            GGML_ASSERT(llama_decode(mutation_ctx.get(), batch) == 0);
            llama_batch_free(batch);
        };

        const auto assert_mirrored = [&](llama_seq_id seq_id) {
            const auto & attn_cells = mutation_attn->get_cells(0);
            const auto & idx_cells  = mutation_idx ->get_cells(0);
            GGML_ASSERT(attn_cells.size() == idx_cells.size());
            for (uint32_t i = 0; i < attn_cells.size(); ++i) {
                const bool in_attn = !attn_cells.is_empty(i) && attn_cells.seq_has(i, seq_id);
                const bool in_idx  = !idx_cells.is_empty(i)  && idx_cells.seq_has(i, seq_id);
                GGML_ASSERT(in_attn == in_idx);
                if (!in_attn) {
                    continue;
                }
                GGML_ASSERT(attn_cells.pos_get(i) == idx_cells.pos_get(i));
                GGML_ASSERT(attn_cells.ext_get(i).tok == idx_cells.ext_get(i).tok);
            }
            GGML_ASSERT(mutation_attn->seq_pos_max(seq_id) == mutation_idx->seq_pos_max(seq_id));
        };

        decode_seq(0, 1);
        decode_seq(1, 2);
        assert_mirrored(0);
        assert_mirrored(1);

        // Shared pooled representatives cannot express partial aliasing. Both
        // copy entry points must refuse before touching any child or metadata.
        const auto snapshot = [&]() {
            std::vector<uint8_t> data(llama_state_get_size(mutation_ctx.get()));
            const size_t written = llama_state_get_data(mutation_ctx.get(), data.data(), data.size());
            GGML_ASSERT(written == data.size());
            return data;
        };
        const auto before_partial_copy = snapshot();
        for (const auto & range : { std::pair<llama_pos, llama_pos>{ 1, -1 }, { 0, 3 } }) {
            GGML_ASSERT(!mutation_memory->try_seq_cp(0, 1, range.first, range.second));
            GGML_ASSERT(snapshot() == before_partial_copy);
            GGML_ASSERT(!mutation_memory->try_seq_cp_transient(0, 1, range.first, range.second));
            GGML_ASSERT(snapshot() == before_partial_copy);
            assert_mirrored(0);
            assert_mirrored(1);
        }

        GGML_ASSERT(!mutation_memory->try_seq_cp(0, 1, 0, -1));
        assert_mirrored(1);
        GGML_ASSERT(mutation_attn->seq_pos_max(1) == -1);
        GGML_ASSERT(mutation_idx ->seq_pos_max(1) == -1);
        GGML_ASSERT(mutation_recr->seq_pos_max(1) == -1);

        decode_seq(1, 2);
        GGML_ASSERT(!mutation_memory->try_seq_cp_transient(0, 1, 0, -1));
        assert_mirrored(1);
        GGML_ASSERT(mutation_attn->seq_pos_max(1) == -1);
        GGML_ASSERT(mutation_idx ->seq_pos_max(1) == -1);
        GGML_ASSERT(mutation_recr->seq_pos_max(1) == -1);

        GGML_ASSERT(mutation_memory->try_seq_cp(0, 1, 0, -1));
        assert_mirrored(1);
        GGML_ASSERT(mutation_attn->seq_pos_max(1) == 3);
        GGML_ASSERT(mutation_recr->seq_pos_max(1) == 3);

        GGML_ASSERT(mutation_memory->seq_rm_attn(1, 2, -1));
        assert_mirrored(1);
        GGML_ASSERT(mutation_attn->seq_pos_max(1) == 1);
        GGML_ASSERT(mutation_recr->seq_pos_max(1) == 3);

        GGML_ASSERT(mutation_memory->seq_rm_transient(1, -1, -1));
        assert_mirrored(1);
        GGML_ASSERT(mutation_attn->seq_pos_max(1) == -1);
        GGML_ASSERT(mutation_idx ->seq_pos_max(1) == -1);
        GGML_ASSERT(mutation_recr->seq_pos_max(1) == -1);

        GGML_ASSERT(mutation_memory->try_seq_cp_transient(0, 1, 0, -1));
        assert_mirrored(1);
        GGML_ASSERT(mutation_memory->seq_rm_attn_transient(1, 3, -1));
        assert_mirrored(1);
        GGML_ASSERT(mutation_attn->seq_pos_max(1) == 2);
        GGML_ASSERT(mutation_recr->seq_pos_max(1) == 3);

        GGML_ASSERT(mutation_memory->seq_rm_transient(1, -1, -1));
        assert_mirrored(1);
        GGML_ASSERT(mutation_attn->seq_pos_max(1) == -1);
        GGML_ASSERT(mutation_idx ->seq_pos_max(1) == -1);
        GGML_ASSERT(mutation_recr->seq_pos_max(1) == -1);

        mutation_memory->seq_cp(0, 1, 0, -1);
        assert_mirrored(1);
        GGML_ASSERT(mutation_attn->seq_pos_max(1) == 3);
        mutation_memory->seq_keep(0);
        assert_mirrored(0);
        assert_mirrored(1);
        GGML_ASSERT(mutation_attn->seq_pos_max(1) == -1);
        GGML_ASSERT(mutation_idx ->seq_pos_max(1) == -1);
        GGML_ASSERT(mutation_recr->seq_pos_max(1) == -1);

        mutation_memory->seq_cp(0, 1, 0, -1);
        GGML_ASSERT(mutation_memory->seq_rm(1, -1, -1));
        assert_mirrored(1);
        GGML_ASSERT(mutation_attn->seq_pos_max(1) == -1);
        GGML_ASSERT(mutation_idx ->seq_pos_max(1) == -1);
        GGML_ASSERT(mutation_recr->seq_pos_max(1) == -1);
    }

    // Mutation-resistant structural gate: architecture alone is insufficient,
    // and every component of the admitted layout is mandatory.
    const auto arch = model_and_ctx.first->arch;
    model_and_ctx.first->arch = LLM_ARCH_QWEN35;
    GGML_ASSERT(!llama_memory_can_shift(indexed));
    model_and_ctx.first->arch = arch;

    const auto rope_type = model_and_ctx.first->hparams.rope_type;
    model_and_ctx.first->hparams.rope_type = LLAMA_ROPE_TYPE_MROPE;
    GGML_ASSERT(!llama_memory_can_shift(indexed));
    model_and_ctx.first->hparams.rope_type = rope_type;

    const auto n_rot_full = model_and_ctx.first->hparams.n_rot_full;
    model_and_ctx.first->hparams.n_rot_full = 62;
    GGML_ASSERT(!llama_memory_can_shift(indexed));
    model_and_ctx.first->hparams.n_rot_full = n_rot_full;

    const auto sections = model_and_ctx.first->hparams.rope_sections;
    model_and_ctx.first->hparams.rope_sections[3] = 1;
    GGML_ASSERT(!llama_memory_can_shift(indexed));
    model_and_ctx.first->hparams.rope_sections = sections;
    GGML_ASSERT(llama_memory_can_shift(indexed));

    // Populate both mirrored caches through the real graph, then prove that a
    // text shift rotates only attention K while preserving raw QSA keys.
    (void) get_logits(model_and_ctx.first.get(), model_and_ctx.second.get(), { 1, 2, 3, 4 });

    auto * attn = indexed->get_mem_attn();
    auto * idx  = indexed->get_mem_idx();
    GGML_ASSERT(idx != nullptr);
    GGML_ASSERT(attn->can_shift_qwen4_text_range(0, 2, 4));
    GGML_ASSERT(idx ->can_shift_qwen4_text_range(0, 2, 4));

    const auto snapshot_k = [](const llama_kv_cache * cache) {
        const auto layer_ids = cache->get_layer_ids();
        GGML_ASSERT(!layer_ids.empty());
        ggml_tensor * tensor = cache->get_k_storage(layer_ids.front());
        GGML_ASSERT(tensor != nullptr);
        std::vector<uint8_t> bytes(ggml_nbytes(tensor));
        ggml_backend_tensor_get(tensor, bytes.data(), 0, bytes.size());
        return bytes;
    };
    const auto attn_k_before = snapshot_k(attn);
    const auto idx_k_before  = snapshot_k(idx);

    indexed->seq_add(0, 2, 4, -1);

    const auto check_shifted_token = [](const llama_kv_cache * cache, llama_token tok, bool rotates) {
        const auto & cells = cache->get_cells(0);
        bool found = false;
        for (uint32_t i = 0; i < cells.size(); ++i) {
            if (cells.is_empty(i) || !cells.seq_has(i, 0) || cells.ext_get(i).tok != tok) {
                continue;
            }
            found = true;
            GGML_ASSERT(cells.pos_get(i) == 1);
            GGML_ASSERT(cells.ext_get(i).x == 1);
            GGML_ASSERT(cells.ext_get(i).y == 1);
            GGML_ASSERT(cells.get_shift(i) == (rotates ? -1 : 0));
        }
        GGML_ASSERT(found);
    };

    check_shifted_token(attn, 3, true);
    check_shifted_token(idx,  3, false);
    GGML_ASSERT(attn->get_has_shift());
    GGML_ASSERT(!idx->get_has_shift());

    auto update = indexed->init_update(model_and_ctx.second.get(), false);
    GGML_ASSERT(update && update->apply());
    llama_synchronize(model_and_ctx.second.get());
    GGML_ASSERT(!attn->get_has_shift());
    GGML_ASSERT(!idx->get_has_shift());
    GGML_ASSERT(snapshot_k(attn) != attn_k_before);
    GGML_ASSERT(snapshot_k(idx)  == idx_k_before);

    // Exercise the first real QSA decode after the edit.  This traverses the
    // shifted attention cache, raw index cache, block-position construction,
    // and recurrent frontier together; metadata-only assertions cannot catch
    // a graph that consumes the three timelines differently.
    llama_batch continuation = llama_batch_init(1, 0, 1);
    common_batch_add(continuation, 5, 3, { 0 }, true);
    GGML_ASSERT(llama_decode(model_and_ctx.second.get(), continuation) == 0);

    const float * continuation_logits = llama_get_logits_ith(model_and_ctx.second.get(), 0);
    GGML_ASSERT(continuation_logits != nullptr);
    const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model_and_ctx.first.get()));
    for (uint32_t i = 0; i < n_vocab; ++i) {
        GGML_ASSERT(std::isfinite(continuation_logits[i]));
    }
    llama_batch_free(continuation);

    const auto & attn_cells = attn->get_cells(0);
    const auto & idx_cells  = idx ->get_cells(0);
    GGML_ASSERT(attn_cells.size() == idx_cells.size());
    for (uint32_t i = 0; i < attn_cells.size(); ++i) {
        GGML_ASSERT(attn_cells.is_empty(i) == idx_cells.is_empty(i));
        if (attn_cells.is_empty(i)) {
            continue;
        }
        GGML_ASSERT(attn_cells.seq_has(i, 0) == idx_cells.seq_has(i, 0));
        GGML_ASSERT(attn_cells.pos_get(i) == idx_cells.pos_get(i));
        GGML_ASSERT(attn_cells.ext_get(i).x == idx_cells.ext_get(i).x);
        GGML_ASSERT(attn_cells.ext_get(i).y == idx_cells.ext_get(i).y);
        GGML_ASSERT(attn_cells.ext_get(i).tok == idx_cells.ext_get(i).tok);
    }
    GGML_ASSERT(attn->seq_pos_max(0) == 3);
    GGML_ASSERT(idx ->seq_pos_max(0) == 3);
    GGML_ASSERT(indexed->get_mem_recr()->seq_pos_max(0) == 3);
    GGML_ASSERT(!attn->get_has_shift() && !idx->get_has_shift());

    // A real four-plane embedding position is not the broadcast text type.
    // Pin the preflight itself so a future broad "all IMRoPE" gate cannot
    // mutate one child before discovering the unsupported layout in another.
    indexed->clear(false);
    float embd_sentinel = 0.0f;
    llama_pos pos_2d[4] = { 5, 6, 7, 0 };
    int32_t n_seq_id[1] = { 1 };
    llama_seq_id seq_id = 0;
    llama_seq_id * seq_ids[1] = { &seq_id };
    int8_t output[1] = { 0 };
    llama_ubatch ubatch_2d {
        /*.b_equal_seqs =*/ true,
        /*.n_tokens     =*/ 1,
        /*.n_seq_tokens =*/ 1,
        /*.n_seqs       =*/ 1,
        /*.n_seqs_unq   =*/ 1,
        /*.n_pos        =*/ 4,
        /*.token        =*/ nullptr,
        /*.embd         =*/ &embd_sentinel,
        /*.pos          =*/ pos_2d,
        /*.n_seq_id     =*/ n_seq_id,
        /*.seq_id       =*/ seq_ids,
        /*.seq_id_unq   =*/ &seq_id,
        /*.seq_idx      =*/ nullptr,
        /*.output       =*/ output,
        /*.data         =*/ {},
    };
    const auto attn_slot = attn->find_slot(ubatch_2d, false);
    const auto idx_slot  = idx ->find_slot(ubatch_2d, false);
    GGML_ASSERT(!attn_slot.empty() && !idx_slot.empty());
    attn->apply_ubatch(attn_slot, ubatch_2d);
    idx ->apply_ubatch(idx_slot,  ubatch_2d);
    GGML_ASSERT(!attn->can_shift_qwen4_text_range(0, 0, 8));
    GGML_ASSERT(!idx ->can_shift_qwen4_text_range(0, 0, 8));
}

static void test_qwen4_vbr_cuda(const size_t seed) {
    ggml_backend_load_all();

    ggml_backend_dev_t vbr_device = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        auto * dev = ggml_backend_dev_get(i);
        auto * reg = ggml_backend_dev_backend_reg(dev);
        if (!reg) {
            continue;
        }
        const auto get = reinterpret_cast<ggml_backend_vbr_iface_fn_t>(
            ggml_backend_reg_get_proc_address(reg, GGML_VBR_BACKEND_IFACE_PROC));
        if (get != nullptr && get() != nullptr) {
            vbr_device = dev;
            break;
        }
    }
    if (!vbr_device) {
        std::printf("Qwen4 VBR CUDA contract test SKIP: no VBR-capable device\n");
        return;
    }

    gguf_context_ptr gguf_ctx = get_gguf_ctx(LLM_ARCH_QWEN4EXP, true);
    llama_model_params model_params = llama_model_default_params();
    model_params.progress_callback = silent_model_load_progress;
    std::array<ggml_backend_dev_t, 2> devices = { vbr_device, nullptr };
    model_params.devices = devices.data();
    tensor_data_params model_seed = { seed, 0.01f };
    llama_model_ptr model(llama_model_init_from_user(
        gguf_ctx.get(), set_tensor_data, &model_seed, model_params));
    GGML_ASSERT(model != nullptr);

    // The 256-cell padded dense frontier becomes sparse when the continuation
    // grows to 512. This is the same boundary used by the CPU QSA mutation test.
    model->hparams.indexer_top_k = 256;

    const auto assert_finite = [&](llama_context * ctx, int32_t i) {
        const float * logits = llama_get_logits_ith(ctx, i);
        GGML_ASSERT(logits != nullptr);
        const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
        for (uint32_t j = 0; j < n_vocab; ++j) {
            GGML_ASSERT(std::isfinite(logits[j]));
        }
    };

    const auto decode_range = [&](llama_context * ctx, llama_pos p0, uint32_t n_tokens) {
        llama_batch batch = llama_batch_init(n_tokens, 0, 1);
        for (uint32_t i = 0; i < n_tokens; ++i) {
            common_batch_add(batch, 1 + llama_token(i % 7), p0 + llama_pos(i), { 0 }, true);
        }
        GGML_ASSERT(llama_decode(ctx, batch) == 0);
        assert_finite(ctx, int32_t(n_tokens - 1));
        llama_batch_free(batch);
    };

    const auto last_logits = [&](llama_context * ctx) {
        const float * logits = llama_get_logits_ith(ctx, -1);
        GGML_ASSERT(logits != nullptr);
        const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
        return std::vector<float>(logits, logits + n_vocab);
    };

    llama_context_params static_ref_params = llama_context_default_params();
    static_ref_params.n_ctx = 512;
    static_ref_params.n_batch = 64;
    static_ref_params.n_ubatch = 64;
    static_ref_params.n_seq_max = 1;
    static_ref_params.kv_unified = true;
    static_ref_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    static_ref_params.type_k = GGML_TYPE_F16;
    static_ref_params.type_v = GGML_TYPE_F16;
    llama_context_ptr static_ref(llama_init_from_model(model.get(), static_ref_params));
    GGML_ASSERT(static_ref != nullptr);
    decode_range(static_ref.get(), 0, 4);
    const auto static_ref_logits = last_logits(static_ref.get());

    // Every static tier must be owned by mem_attn and execute through the real
    // CUDA attention graph. mem_idx stays F16 for every asymmetric layout.
    for (const ggml_type tier : {
             GGML_TYPE_TURBO8_0,
             GGML_TYPE_TURBO4_0,
             GGML_TYPE_TURBO3_TCQ,
             GGML_TYPE_TURBO2_TCQ,
             GGML_TYPE_TURBO1_TCQ,
         }) {
        llama_context_params params = llama_context_default_params();
        params.n_ctx = 512;
        params.n_batch = 64;
        params.n_ubatch = 64;
        params.n_seq_max = 1;
        params.kv_unified = true;
        params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        params.type_k = tier;
        params.type_v = tier;
        llama_context_ptr ctx(llama_init_from_model(model.get(), params));
        GGML_ASSERT(ctx != nullptr);
        auto * memory = dynamic_cast<llama_memory_hybrid_idx *>(llama_get_memory(ctx.get()));
        GGML_ASSERT(memory != nullptr);
        GGML_ASSERT(memory->get_mem_attn()->type_k() == tier);
        GGML_ASSERT(memory->get_mem_attn()->type_v() == tier);
        GGML_ASSERT(memory->get_mem_idx()->type_k() == GGML_TYPE_F16);
        GGML_ASSERT(memory->get_mem_idx()->type_v() == GGML_TYPE_COUNT);
        decode_range(ctx.get(), 0, 4);
        const double tier_nmse = nmse(static_ref_logits, last_logits(ctx.get()));
        GGML_ASSERT(std::isfinite(tier_nmse));
        GGML_ASSERT(tier_nmse <= 1.0e-6);
        printf("Qwen4 static %s vs F16 NMSE %.9g\n", ggml_type_name(tier), tier_nmse);
    }

    // Qwen4 switches from ordinary dense attention to its custom QSA graph once the padded
    // frontier crosses the top-k budget. Keep K and V asymmetric so this specifically pins the
    // value-side representation contract: Turbo K must not add an output inverse WHT, while
    // Turbo V must add one after the sparse attention result.
    struct turbo_wht_trace {
        size_t nodes = 0;
    };
    const auto trace_turbo_wht = [](ggml_tensor * tensor, bool ask, void * user_data) {
        if (ask && tensor->op == GGML_OP_TURBO_WHT) {
            ++static_cast<turbo_wht_trace *>(user_data)->nodes;
        }
        return false;
    };
    const auto sparse_asymmetric_logits = [&](ggml_type type_k, ggml_type type_v, turbo_wht_trace & wht) {
        llama_context_params sparse_params = static_ref_params;
        sparse_params.n_batch = 256;
        sparse_params.type_k = type_k;
        sparse_params.type_v = type_v;
        sparse_params.cb_eval = trace_turbo_wht;
        sparse_params.cb_eval_user_data = &wht;
        llama_context_ptr sparse(llama_init_from_model(model.get(), sparse_params));
        GGML_ASSERT(sparse != nullptr);
        decode_range(sparse.get(), 0, 256);
        wht.nodes = 0;
        decode_range(sparse.get(), 256, 64);
        return last_logits(sparse.get());
    };

    turbo_wht_trace sparse_ref_wht;
    turbo_wht_trace sparse_k_wht;
    turbo_wht_trace sparse_v_wht;
    const auto sparse_ref_logits = sparse_asymmetric_logits(
        GGML_TYPE_F16, GGML_TYPE_F16, sparse_ref_wht);
    const auto sparse_k_logits = sparse_asymmetric_logits(
        GGML_TYPE_TURBO8_0, GGML_TYPE_F16, sparse_k_wht);
    const auto sparse_v_logits = sparse_asymmetric_logits(
        GGML_TYPE_F16, GGML_TYPE_TURBO8_0, sparse_v_wht);
    const double sparse_k_nmse = nmse(sparse_ref_logits, sparse_k_logits);
    const double sparse_v_nmse = nmse(sparse_ref_logits, sparse_v_logits);
    GGML_ASSERT(sparse_ref_wht.nodes == 0);
    GGML_ASSERT(sparse_k_wht.nodes == 0);
    GGML_ASSERT(sparse_v_wht.nodes > 0);
    GGML_ASSERT(std::isfinite(sparse_k_nmse) && sparse_k_nmse <= 1.0e-5);
    GGML_ASSERT(std::isfinite(sparse_v_nmse) && sparse_v_nmse <= 1.0e-5);
    printf("Qwen4 sparse asymmetric Turbo8 K/F16 V NMSE %.9g, F16 K/Turbo8 V NMSE %.9g\n",
        sparse_k_nmse, sparse_v_nmse);

    // Force the long-context gather decision at a small synthetic budget. The ordinary sparse
    // tests above intentionally use the shipped-width boundary and therefore exercise the scan
    // path at this tiny fixture size. This contract pins the selected-cell production branch and
    // its V-cache restoration rather than merely testing graph construction helpers.
    struct qsa_gather_trace {
        size_t selected_k = 0;
        size_t selected_v = 0;
        size_t top_k = 0;
        size_t inverse_wht = 0;
    };
    const auto trace_qsa_gather = [](ggml_tensor * tensor, bool ask, void * user_data) {
        if (!ask) {
            return true;
        }
        auto & value = *static_cast<qsa_gather_trace *>(user_data);
        const std::string name = ggml_get_name(tensor);
        value.selected_k += name.find("qsa_k_sel") != std::string::npos;
        value.selected_v += name.find("qsa_v_sel") != std::string::npos;
        value.top_k += name.find("indexer_top_k") != std::string::npos;
        value.inverse_wht += tensor->op == GGML_OP_TURBO_WHT;
        return false;
    };
    const uint32_t saved_top_k = model->hparams.indexer_top_k;
    model->hparams.indexer_top_k = 8;
    const auto gathered_logits = [&](ggml_type type_k, ggml_type type_v, qsa_gather_trace & gather_trace) {
        llama_context_params gather_params = static_ref_params;
        gather_params.n_ctx = 128;
        gather_params.n_batch = 64;
        gather_params.n_ubatch = 64;
        gather_params.type_k = type_k;
        gather_params.type_v = type_v;
        gather_params.cb_eval = trace_qsa_gather;
        gather_params.cb_eval_user_data = &gather_trace;
        llama_context_ptr gather_ctx(llama_init_from_model(model.get(), gather_params));
        GGML_ASSERT(gather_ctx != nullptr);
        decode_range(gather_ctx.get(), 0, 64);
        gather_trace = {};
        decode_range(gather_ctx.get(), 64, 1);
        GGML_ASSERT(gather_trace.selected_k > 0 && gather_trace.selected_v > 0);
        return last_logits(gather_ctx.get());
    };
    qsa_gather_trace gather_f16_trace;
    qsa_gather_trace gather_turbo_k_trace;
    qsa_gather_trace gather_turbo_v_trace;
    const auto gather_f16_logits = gathered_logits(
        GGML_TYPE_F16, GGML_TYPE_F16, gather_f16_trace);
    const auto gather_turbo_k_logits = gathered_logits(
        GGML_TYPE_TURBO8_0, GGML_TYPE_F16, gather_turbo_k_trace);
    const auto gather_turbo_v_logits = gathered_logits(
        GGML_TYPE_F16, GGML_TYPE_TURBO8_0, gather_turbo_v_trace);
    const double gather_k_nmse = nmse(gather_f16_logits, gather_turbo_k_logits);
    const double gather_v_nmse = nmse(gather_f16_logits, gather_turbo_v_logits);
    GGML_ASSERT(gather_f16_trace.inverse_wht == 0);
    GGML_ASSERT(gather_turbo_k_trace.inverse_wht > 0);
    GGML_ASSERT(gather_turbo_v_trace.inverse_wht > 0);
    GGML_ASSERT(std::isfinite(gather_k_nmse) && gather_k_nmse <= 1.0e-5);
    GGML_ASSERT(std::isfinite(gather_v_nmse) && gather_v_nmse <= 1.0e-5);

    // The same eight-token continuation runs through gather when decoded token by token and scan
    // when decoded as one ubatch. Compare the established F16 results and pin the negative branch.
    qsa_gather_trace sequential_trace;
    llama_context_params sequential_params = static_ref_params;
    sequential_params.n_ctx = 128;
    sequential_params.n_batch = 64;
    sequential_params.n_ubatch = 64;
    sequential_params.cb_eval = trace_qsa_gather;
    sequential_params.cb_eval_user_data = &sequential_trace;
    llama_context_ptr sequential_ctx(llama_init_from_model(model.get(), sequential_params));
    GGML_ASSERT(sequential_ctx != nullptr);
    decode_range(sequential_ctx.get(), 0, 64);
    sequential_trace = {};
    for (llama_pos pos = 64; pos < 72; ++pos) {
        llama_batch one = llama_batch_init(1, 0, 1);
        common_batch_add(one, 1 + llama_token((pos - 64) % 7), pos, { 0 }, true);
        GGML_ASSERT(llama_decode(sequential_ctx.get(), one) == 0);
        llama_batch_free(one);
    }
    const auto sequential_logits = last_logits(sequential_ctx.get());
    GGML_ASSERT(sequential_trace.selected_k > 0 && sequential_trace.selected_v > 0);

    qsa_gather_trace scan_trace;
    llama_context_params scan_params = sequential_params;
    scan_params.cb_eval_user_data = &scan_trace;
    llama_context_ptr scan_ctx(llama_init_from_model(model.get(), scan_params));
    GGML_ASSERT(scan_ctx != nullptr);
    decode_range(scan_ctx.get(), 0, 64);
    scan_trace = {};
    decode_range(scan_ctx.get(), 64, 8);
    const auto scan_logits = last_logits(scan_ctx.get());
    GGML_ASSERT(scan_trace.selected_k == 0 && scan_trace.selected_v == 0);
    const double gather_scan_nmse = nmse(scan_logits, sequential_logits);
    GGML_ASSERT(std::isfinite(gather_scan_nmse) && gather_scan_nmse <= 1.0e-5);

    qsa_gather_trace non_fa_trace;
    llama_context_params non_fa_params = sequential_params;
    non_fa_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    non_fa_params.cb_eval_user_data = &non_fa_trace;
    llama_context_ptr non_fa_qsa(llama_init_from_model(model.get(), non_fa_params));
    GGML_ASSERT(non_fa_qsa != nullptr);
    decode_range(non_fa_qsa.get(), 0, 64);
    non_fa_trace = {};
    decode_range(non_fa_qsa.get(), 64, 1);
    GGML_ASSERT(non_fa_trace.selected_k == 0 && non_fa_trace.selected_v == 0);

    // Two non-unified streams exercise the gather's stream dimension. Compare each output against
    // an isolated context so stream/index association cannot be swapped without failing.
    const auto decode_prefix = [&](llama_context * ctx, llama_seq_id seq, llama_token base) {
        llama_batch batch = llama_batch_init(64, 0, 1);
        for (llama_pos pos = 0; pos < 64; ++pos) {
            common_batch_add(batch, base + llama_token(pos % 7), pos, { seq }, true);
        }
        GGML_ASSERT(llama_decode(ctx, batch) == 0);
        llama_batch_free(batch);
    };
    const auto logits_ith = [&](llama_context * ctx, int32_t i) {
        const float * logits = llama_get_logits_ith(ctx, i);
        GGML_ASSERT(logits != nullptr);
        const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
        return std::vector<float>(logits, logits + n_vocab);
    };
    const auto isolated_stream = [&](llama_token base, llama_token query_token) {
        llama_context_ptr isolated(llama_init_from_model(model.get(), sequential_params));
        GGML_ASSERT(isolated != nullptr);
        decode_prefix(isolated.get(), 0, base);
        llama_batch query = llama_batch_init(1, 0, 1);
        common_batch_add(query, query_token, 64, { 0 }, true);
        GGML_ASSERT(llama_decode(isolated.get(), query) == 0);
        llama_batch_free(query);
        return last_logits(isolated.get());
    };
    const auto isolated0 = isolated_stream(1, 17);
    const auto isolated1 = isolated_stream(9, 23);

    qsa_gather_trace streams_trace;
    llama_context_params streams_params = sequential_params;
    streams_params.n_ctx = 256;
    streams_params.n_batch = 128;
    streams_params.n_seq_max = 2;
    streams_params.kv_unified = false;
    streams_params.cb_eval_user_data = &streams_trace;
    llama_context_ptr streams_ctx(llama_init_from_model(model.get(), streams_params));
    GGML_ASSERT(streams_ctx != nullptr);
    decode_prefix(streams_ctx.get(), 0, 1);
    decode_prefix(streams_ctx.get(), 1, 9);
    streams_trace = {};
    llama_batch stream_query = llama_batch_init(2, 0, 1);
    common_batch_add(stream_query, 17, 64, { 0 }, true);
    common_batch_add(stream_query, 23, 64, { 1 }, true);
    GGML_ASSERT(llama_decode(streams_ctx.get(), stream_query) == 0);
    llama_batch_free(stream_query);
    GGML_ASSERT(streams_trace.selected_k > 0 && streams_trace.selected_v > 0);
    const double stream0_nmse = nmse(isolated0, logits_ith(streams_ctx.get(), 0));
    const double stream1_nmse = nmse(isolated1, logits_ith(streams_ctx.get(), 1));
    GGML_ASSERT(std::isfinite(stream0_nmse) && stream0_nmse <= 1.0e-10);
    GGML_ASSERT(std::isfinite(stream1_nmse) && stream1_nmse <= 1.0e-10);

    // Final kpool tracks per-sequence groups in unified KV, including a shared
    // prefix followed by private continuations. Compare sparse isolated histories.
    const auto isolated_fork = [&](llama_token private_base, llama_token query_token) {
        llama_context_ptr isolated(llama_init_from_model(model.get(), sequential_params));
        GGML_ASSERT(isolated != nullptr);
        llama_batch prefix = llama_batch_init(64, 0, 1);
        for (llama_pos pos = 0; pos < 2; ++pos) {
            common_batch_add(prefix, 1 + llama_token(pos % 7), pos, { 0 }, true);
        }
        for (llama_pos pos = 2; pos < 64; ++pos) {
            common_batch_add(prefix, private_base + llama_token(pos % 7), pos, { 0 }, true);
        }
        GGML_ASSERT(llama_decode(isolated.get(), prefix) == 0);
        llama_batch_free(prefix);
        llama_batch query = llama_batch_init(1, 0, 1);
        common_batch_add(query, query_token, 64, { 0 }, true);
        GGML_ASSERT(llama_decode(isolated.get(), query) == 0);
        llama_batch_free(query);
        return last_logits(isolated.get());
    };
    const auto fork_ref0 = isolated_fork(1, 17);
    const auto fork_ref1 = isolated_fork(9, 23);

    qsa_gather_trace fork_trace;
    llama_context_params fork_params = streams_params;
    fork_params.kv_unified = true;
    fork_params.cb_eval_user_data = &fork_trace;
    const auto populate_fork = [&](llama_context * ctx) {
        llama_batch shared = llama_batch_init(2, 0, 2);
        for (llama_pos pos = 0; pos < 2; ++pos) {
            common_batch_add(shared, 1 + llama_token(pos % 7), pos, { 0, 1 }, true);
        }
        GGML_ASSERT(llama_decode(ctx, shared) == 0);
        llama_batch_free(shared);
        llama_batch private_suffix = llama_batch_init(124, 0, 1);
        for (llama_seq_id seq = 0; seq < 2; ++seq) {
            const llama_token base = seq == 0 ? 1 : 9;
            for (llama_pos pos = 2; pos < 64; ++pos) {
                common_batch_add(private_suffix, base + llama_token(pos % 7), pos, { seq }, true);
            }
        }
        GGML_ASSERT(llama_decode(ctx, private_suffix) == 0);
        llama_batch_free(private_suffix);
    };

    // A dormant second sequence is harmless: a one-sequence ubatch gets its own filtered layout.
    llama_context_ptr dormant_ctx(llama_init_from_model(model.get(), fork_params));
    GGML_ASSERT(dormant_ctx != nullptr);
    populate_fork(dormant_ctx.get());
    fork_trace = {};
    llama_batch dormant_query = llama_batch_init(1, 0, 1);
    common_batch_add(dormant_query, 17, 64, { 0 }, true);
    GGML_ASSERT(llama_decode(dormant_ctx.get(), dormant_query) == 0);
    llama_batch_free(dormant_query);
    GGML_ASSERT(fork_trace.top_k > 0 && fork_trace.selected_k > 0 && fork_trace.selected_v > 0);
    const double dormant_nmse = nmse(isolated0, last_logits(dormant_ctx.get()));
    GGML_ASSERT(std::isfinite(dormant_nmse) && dormant_nmse <= 1.0e-10);

    llama_context_ptr fork_ctx(llama_init_from_model(model.get(), fork_params));
    GGML_ASSERT(fork_ctx != nullptr);
    populate_fork(fork_ctx.get());
    fork_trace = {};
    llama_batch fork_queries = llama_batch_init(2, 0, 1);
    common_batch_add(fork_queries, 17, 64, { 0 }, true);
    common_batch_add(fork_queries, 23, 64, { 1 }, true);
    GGML_ASSERT(llama_decode(fork_ctx.get(), fork_queries) == 0);
    llama_batch_free(fork_queries);
    GGML_ASSERT(fork_trace.top_k > 0 && fork_trace.selected_k > 0 && fork_trace.selected_v > 0);
    const double fork0_nmse = nmse(fork_ref0, logits_ith(fork_ctx.get(), 0));
    const double fork1_nmse = nmse(fork_ref1, logits_ith(fork_ctx.get(), 1));
    GGML_ASSERT(std::isfinite(fork0_nmse) && fork0_nmse <= 1.0e-10);
    GGML_ASSERT(std::isfinite(fork1_nmse) && fork1_nmse <= 1.0e-10);

    model->hparams.indexer_top_k = saved_top_k;
    printf("Qwen4 selected-cell gather Turbo8 K/V NMSE %.9g/%.9g, scan parity %.9g, "
           "streams %.9g/%.9g, dormant %.9g, unified fork %.9g/%.9g\n",
           gather_k_nmse, gather_v_nmse, gather_scan_nmse, stream0_nmse, stream1_nmse,
           dormant_nmse, fork0_nmse, fork1_nmse);

    // Dynamic device VBR needs a non-transposed FA cache, so an explicit FA-off
    // request is promoted before memory construction and must really arm. With
    // KV offload disabled, the host fallback instead stays static Q8 and usable;
    // it must never advertise a controller that cannot retier.
    {
        llama_context_params fallback = static_ref_params;
        fallback.vbr_dynamic = true;
        fallback.vbr_budget_explicit = true;
        fallback.vbr_vram_budget_bytes = 64ull * 1024 * 1024;
        fallback.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
        llama_context_ptr non_fa(llama_init_from_model(model.get(), fallback));
        GGML_ASSERT(non_fa != nullptr);
        auto * memory = dynamic_cast<llama_memory_hybrid_idx *>(llama_get_memory(non_fa.get()));
        GGML_ASSERT(memory != nullptr);
        GGML_ASSERT(llama_kv_cache_vbr_epoch_test::active(memory->get_mem_attn()));
        GGML_ASSERT(memory->get_mem_idx()->type_k() == GGML_TYPE_F16);
        decode_range(non_fa.get(), 0, 4);

        fallback.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        fallback.offload_kqv = false;
        llama_context_ptr cpu_kv(llama_init_from_model(model.get(), fallback));
        GGML_ASSERT(cpu_kv != nullptr);
        memory = dynamic_cast<llama_memory_hybrid_idx *>(llama_get_memory(cpu_kv.get()));
        GGML_ASSERT(memory != nullptr);
        GGML_ASSERT(!llama_kv_cache_vbr_epoch_test::active(memory->get_mem_attn()));
        GGML_ASSERT(memory->get_mem_attn()->type_k() == GGML_TYPE_Q8_0);
        GGML_ASSERT(memory->get_mem_attn()->type_v() == GGML_TYPE_Q8_0);
        GGML_ASSERT(memory->get_mem_idx()->type_k() == GGML_TYPE_F16);
        decode_range(cpu_kv.get(), 0, 4);
    }

    struct qsa_trace {
        size_t raw_key_nodes = 0;
        size_t score_nodes = 0;
        size_t top_k_nodes = 0;
    } trace;
    const auto trace_qsa = [](ggml_tensor * tensor, bool ask, void * user_data) {
        if (!ask) {
            return true;
        }
        auto & value = *static_cast<qsa_trace *>(user_data);
        const std::string name = ggml_get_name(tensor);
        value.raw_key_nodes += name.find("indexer_k_raw") != std::string::npos;
        value.score_nodes   += name.find("indexer_score") != std::string::npos;
        value.top_k_nodes   += name.find("indexer_top_k") != std::string::npos;
        return false;
    };

    llama_context_params params = llama_context_default_params();
    params.n_ctx = 512;
    params.n_batch = 256;
    params.n_ubatch = 64;
    params.n_seq_max = 2;
    params.kv_unified = false; // dynamic VBR must force the three children to unified storage
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    params.type_k = GGML_TYPE_F16;
    params.type_v = GGML_TYPE_F16;
    params.vbr_dynamic = true;
    params.vbr_budget_explicit = true;
    params.vbr_vram_budget_bytes = 64ull * 1024 * 1024;
    params.cb_eval = trace_qsa;
    params.cb_eval_user_data = &trace;
    llama_context_ptr ctx(llama_init_from_model(model.get(), params));
    GGML_ASSERT(ctx != nullptr);
    auto * memory = dynamic_cast<llama_memory_hybrid_idx *>(llama_get_memory(ctx.get()));
    GGML_ASSERT(memory != nullptr);
    auto * attn = memory->get_mem_attn();
    auto * idx = memory->get_mem_idx();
    GGML_ASSERT(llama_kv_cache_vbr_epoch_test::active(attn));
    GGML_ASSERT(llama_kv_cache_vbr_epoch_test::n_stream(attn) == 1);
    GGML_ASSERT(llama_kv_cache_vbr_epoch_test::n_stream(idx) == 1);
    GGML_ASSERT(llama_kv_cache_vbr_epoch_test::map_seed_watermark(attn));
    GGML_ASSERT(idx->type_k() == GGML_TYPE_F16 && idx->type_v() == GGML_TYPE_COUNT);

    // Entry and floor queries use the same bits-per-context-token unit. This pins the fit's
    // fractional-floor denominator against accidentally returning aggregate bits/value.
    const double entry_f16 = llama_vbr_entry_bits_per_token(ctx.get(), GGML_TYPE_F16, GGML_TYPE_F16);
    const double floor_f16 = llama_vbr_floor_bits_per_token(ctx.get(), GGML_TYPE_F16, GGML_TYPE_F16, 16.0);
    const double floor_six = llama_vbr_floor_bits_per_token(ctx.get(), GGML_TYPE_F16, GGML_TYPE_F16, 6.0);
    const double price_t4  = llama_vbr_entry_bits_per_token(ctx.get(), GGML_TYPE_TURBO4_0, GGML_TYPE_TURBO4_0);
    GGML_ASSERT(entry_f16 > 0.0 && std::abs(entry_f16 - floor_f16) <= entry_f16*1.0e-12);
    GGML_ASSERT(floor_six > price_t4 && floor_six/price_t4 < 2.0);

    decode_range(ctx.get(), 0, 256);
    GGML_ASSERT(trace.raw_key_nodes > 0);
    GGML_ASSERT(trace.score_nodes == 0 && trace.top_k_nodes == 0);

    const auto snapshot_index = [&]() {
        std::vector<std::vector<uint8_t>> result;
        for (const uint32_t il : idx->get_layer_ids()) {
            ggml_tensor * tensor = idx->get_k_storage(il);
            result.emplace_back(ggml_nbytes(tensor));
            ggml_backend_tensor_get(
                tensor, result.back().data(), 0, result.back().size());
        }
        return result;
    };
    const auto assert_index_snapshot = [&](const std::vector<std::vector<uint8_t>> & before) {
        size_t index_layer = 0;
        for (const uint32_t il : idx->get_layer_ids()) {
            ggml_tensor * tensor = idx->get_k_storage(il);
            std::vector<uint8_t> after(ggml_nbytes(tensor));
            ggml_backend_tensor_get(tensor, after.data(), 0, after.size());
            GGML_ASSERT(after == before.at(index_layer++));
        }
        GGML_ASSERT(index_layer == before.size());
    };
    const auto tier_ordinal = [](ggml_type type) -> int {
        switch (type) {
            case GGML_TYPE_TURBO8_0:   return 0;
            case GGML_TYPE_TURBO4_0:   return 1;
            case GGML_TYPE_TURBO3_TCQ: return 2;
            case GGML_TYPE_TURBO2_TCQ: return 3;
            case GGML_TYPE_TURBO1_TCQ: return 4;
            default:                   return -1;
        }
    };

    // Drive the real production order through every rung. Each applied step
    // must advance only the attention epoch, leave the fixed QSA index bytes
    // untouched, and remain executable before the next step is attempted.
    std::array<bool, 5> seen_tier = {};
    llama_pos next_pos = 256;
    trace = {};
    for (size_t step = 0; step < 64 && !std::all_of(
             seen_tier.begin(), seen_tier.end(), [](bool seen) { return seen; }); ++step) {
        const auto index_before = snapshot_index();
        const auto types_before = llama_kv_cache_vbr_epoch_test::storage_types(attn);
        const auto epoch_before = memory->vbr_representation_identity();
        GGML_ASSERT(llama_kv_cache_vbr_epoch_test::force_degrade(attn));
        const auto epoch_after = memory->vbr_representation_identity();
        const auto types_after = llama_kv_cache_vbr_epoch_test::storage_types(attn);
        GGML_ASSERT(types_after != types_before);
        GGML_ASSERT(epoch_after.tier_epoch > epoch_before.tier_epoch);
        GGML_ASSERT(epoch_after.tier_epoch_swa == epoch_before.tier_epoch_swa);
        assert_index_snapshot(index_before);
        for (const ggml_type type : types_after) {
            const int ordinal = tier_ordinal(type);
            if (ordinal >= 0) {
                seen_tier.at(size_t(ordinal)) = true;
            }
        }
        decode_range(ctx.get(), next_pos++, 1);
        GGML_ASSERT(idx->type_k() == GGML_TYPE_F16 && idx->type_v() == GGML_TYPE_COUNT);
    }
    GGML_ASSERT(std::all_of(
        seen_tier.begin(), seen_tier.end(), [](bool seen) { return seen; }));

    GGML_ASSERT(next_pos <= 320);
    if (next_pos < 320) {
        decode_range(ctx.get(), next_pos, uint32_t(320 - next_pos));
    }
    GGML_ASSERT(trace.raw_key_nodes > 0);
    GGML_ASSERT(trace.score_nodes > 0 && trace.top_k_nodes > 0);
    GGML_ASSERT(attn->seq_pos_max(0) == 319);
    GGML_ASSERT(idx ->seq_pos_max(0) == 319);
    GGML_ASSERT(idx->type_k() == GGML_TYPE_F16 && idx->type_v() == GGML_TYPE_COUNT);

    llama_batch two_seq = llama_batch_init(2, 0, 2);
    common_batch_add(two_seq, 3, 320, { 0 }, true);
    common_batch_add(two_seq, 4,   0, { 1 }, true);
    GGML_ASSERT(llama_decode(ctx.get(), two_seq) == 0);
    assert_finite(ctx.get(), 0);
    assert_finite(ctx.get(), 1);
    llama_batch_free(two_seq);
    GGML_ASSERT(attn->seq_pos_max(0) == 320 && idx->seq_pos_max(0) == 320);
    GGML_ASSERT(attn->seq_pos_max(1) ==   0 && idx->seq_pos_max(1) ==   0);

    // The indexed hybrid tree is now artifact-capable only as a complete
    // attention+QSA/recurrent unit. Prove that discovery binds the QSA owner
    // to the attention child and that its typed bytes seal this exact frontier.
    std::vector<llama_memory_tree_child> artifact_tree;
    GGML_ASSERT(llama_memory_tree_collect(memory, artifact_tree));
    GGML_ASSERT(artifact_tree.size() == 2);
    const auto qsa_child = std::find_if(
        artifact_tree.begin(), artifact_tree.end(), [](const auto & child) {
            return child.attention != nullptr && child.qsa_index_owner != nullptr;
        });
    const auto recurrent_child = std::find_if(
        artifact_tree.begin(), artifact_tree.end(), [](const auto & child) {
            return child.recurrent != nullptr;
        });
    GGML_ASSERT(qsa_child != artifact_tree.end());
    GGML_ASSERT(recurrent_child != artifact_tree.end());
    GGML_ASSERT(qsa_child->attention == attn);
    GGML_ASSERT(qsa_child->qsa_index_owner == memory);
    GGML_ASSERT(recurrent_child->qsa_index_owner == nullptr);

    const auto qsa_provider = vbr_qsa_index_capture_provider(*memory);
    uint64_t qsa_size = 0;
    std::vector<uint8_t> qsa_bytes;
    llama_pos qsa_terminal = -1;
    llama_pos serialized_terminal = -1;
    GGML_ASSERT(qsa_provider.kind ==
        vbr_artifact_companion_kind::qsa_index);
    GGML_ASSERT(qsa_provider.size && qsa_provider.capture &&
        qsa_provider.terminal_position);
    GGML_ASSERT(qsa_provider.size(qsa_provider.context, 0, qsa_size));
    GGML_ASSERT(qsa_provider.capture(
        qsa_provider.context, 0, qsa_bytes));
    GGML_ASSERT(qsa_size == qsa_bytes.size() && qsa_size != 0);
    GGML_ASSERT(qsa_provider.terminal_position(
        qsa_provider.context, 0, qsa_terminal));
    GGML_ASSERT(vbr_qsa_index_companion_terminal(
        qsa_bytes.data(), qsa_bytes.size(), serialized_terminal));
    GGML_ASSERT(qsa_terminal == 320 && serialized_terminal == qsa_terminal);

    // The attention artifact layout intentionally carries no token, whereas
    // the mirrored QSA index does.  Exercise the production relocation key:
    // position/x/y select the target cell and the authenticated native QSA
    // payload restores the token itself.
    artifact_segment_chain qsa_chain(qsa_bytes.size());
    GGML_ASSERT(qsa_chain.append(qsa_bytes.data(), qsa_bytes.size()));
    vbr_artifact_companion_payload qsa_descriptor;
    qsa_descriptor.kind = vbr_artifact_companion_kind::qsa_index;
    qsa_descriptor.format_version =
        vbr_qsa_index_companion_format_version();
    qsa_descriptor.build_identity_digest =
        vbr_qsa_index_companion_build_identity();
    qsa_descriptor.payload_bytes = qsa_chain.size();
    vbr_target_companion_snapshot qsa_target;
    qsa_target.kind = qsa_descriptor.kind;
    qsa_target.format_version = qsa_descriptor.format_version;
    qsa_target.build_identity_digest = qsa_descriptor.build_identity_digest;
    qsa_target.available = true;
    qsa_target.target_cookie = memory;
    const auto parse_qsa = [&](const artifact_segment_chain & source) {
        std::unique_ptr<vbr_parsed_companion_image> parsed;
        GGML_ASSERT(vbr_parse_qsa_index_companion(
            nullptr, qsa_descriptor, source, qsa_target, parsed));
        return parsed;
    };

    // The descriptor and the native header independently pin the codec. A
    // version drift must be refused before it can mutate the destination.
    {
        auto wrong_version = qsa_descriptor;
        ++wrong_version.format_version;
        std::unique_ptr<vbr_parsed_companion_image> refused;
        GGML_ASSERT(!vbr_parse_qsa_index_companion(
            nullptr, wrong_version, qsa_chain, qsa_target, refused));
        GGML_ASSERT(!refused);
    }

    // A legacy two-sided index image must not be read as key-only state. The
    // native header's V-type field distinguishes these storage layouts even
    // when model identity and all K dimensions match.
    {
        auto two_sided = qsa_bytes;
        const size_t v_type_offset = 4*sizeof(uint32_t) + sizeof(ggml_type);
        const ggml_type legacy_v_type = GGML_TYPE_F16;
        GGML_ASSERT(v_type_offset + sizeof(legacy_v_type) <= two_sided.size());
        std::memcpy(two_sided.data() + v_type_offset, &legacy_v_type, sizeof(legacy_v_type));
        artifact_segment_chain legacy_chain(two_sided.size());
        GGML_ASSERT(legacy_chain.append(two_sided.data(), two_sided.size()));
        std::unique_ptr<vbr_parsed_companion_image> refused;
        GGML_ASSERT(!vbr_parse_qsa_index_companion(
            nullptr, qsa_descriptor, legacy_chain, qsa_target, refused));
        GGML_ASSERT(!refused);
    }

    using qsa_test_key = std::tuple<llama_pos, int32_t, int32_t>;
    std::map<qsa_test_key, llama_token> qsa_tokens;
    std::map<qsa_test_key, std::vector<uint8_t>> qsa_rows;
    const auto & qsa_cells_before = idx->get_cells(0);
    for (uint32_t physical = 0; physical < qsa_cells_before.size(); ++physical) {
        if (!qsa_cells_before.seq_has(physical, 0)) {
            continue;
        }
        const auto ext = qsa_cells_before.ext_get(physical);
        const qsa_test_key key {
            qsa_cells_before.pos_get(physical), ext.x, ext.y,
        };
        GGML_ASSERT(qsa_tokens.emplace(key, ext.tok).second);
        auto & rows = qsa_rows[key];
        for (const uint32_t il : idx->get_layer_ids()) {
            ggml_tensor * tensor = idx->get_k_storage(il);
            const size_t row_size = ggml_row_size(tensor->type, tensor->ne[0]);
            const size_t start = rows.size();
            rows.resize(start + row_size);
            ggml_backend_tensor_get(
                tensor, rows.data() + start, physical*tensor->nb[1], row_size);
        }
    }
    vbr_companion_attention_layout qsa_layout;
    qsa_layout.child_id = qsa_child->child_id;
    const auto & attention_cells = attn->get_cells(0);
    const uint32_t attention_stream = attn->get_stream_for_seq(0);
    for (uint32_t physical = 0; physical < attention_cells.size(); ++physical) {
        if (!attention_cells.seq_has(physical, 0)) {
            continue;
        }
        const auto ext = attention_cells.ext_get(physical);
        qsa_layout.cells.push_back({
            attention_stream, physical, attention_cells.pos_get(physical),
            ext.x, ext.y, LLAMA_TOKEN_NULL,
        });
    }
    GGML_ASSERT(!qsa_tokens.empty() && !qsa_layout.cells.empty());

    // Record the exact continuation before removing the QSA state. The final
    // relocated restore must reproduce it, proving the restored index bytes
    // are not merely plausible metadata.
    GGML_ASSERT(memory->seq_rm(1, -1, -1));
    // Source ends at 320: final pooled indexers share only whole sequences.
    GGML_ASSERT(memory->try_seq_cp(0, 1, 0, -1));
    llama_batch qsa_reference_batch = llama_batch_init(1, 0, 1);
    common_batch_add(qsa_reference_batch, 1, 321, { 1 }, true);
    GGML_ASSERT(llama_decode(ctx.get(), qsa_reference_batch) == 0);
    const auto qsa_continuation_reference = last_logits(ctx.get());
    llama_batch_free(qsa_reference_batch);
    GGML_ASSERT(memory->seq_rm(1, -1, -1));
    GGML_ASSERT(attn->seq_pos_max(0) == 320 && idx->seq_pos_max(0) == 320);

    idx->seq_rm(0, -1, -1);
    idx->seq_rm(1, -1, -1);
    GGML_ASSERT(idx->state_empty());
    const auto qsa_adoption =
        vbr_qsa_index_adoption_provider(*memory, qsa_child->child_id);

    const auto read_qsa_rows = [&](uint32_t physical) {
        std::vector<uint8_t> restored;
        for (const uint32_t il : idx->get_layer_ids()) {
            ggml_tensor * tensor = idx->get_k_storage(il);
            const size_t row_size = ggml_row_size(tensor->type, tensor->ne[0]);
            const size_t start = restored.size();
            restored.resize(start + row_size);
            ggml_backend_tensor_get(
                tensor, restored.data() + start,
                physical*tensor->nb[1], row_size);
        }
        return restored;
    };

    const auto assert_qsa_image = [&](const vbr_companion_attention_layout & layout) {
        const auto & cells = idx->get_cells(0);
        size_t occupied = 0;
        for (const auto & expected : layout.cells) {
            GGML_ASSERT(expected.physical_cell < cells.size());
            GGML_ASSERT(cells.seq_has(expected.physical_cell, 0));
            const auto ext = cells.ext_get(expected.physical_cell);
            const qsa_test_key key {
                cells.pos_get(expected.physical_cell), ext.x, ext.y,
            };
            const auto token = qsa_tokens.find(key);
            const auto rows = qsa_rows.find(key);
            GGML_ASSERT(token != qsa_tokens.end() && token->second == ext.tok);
            GGML_ASSERT(rows != qsa_rows.end());
            GGML_ASSERT(read_qsa_rows(expected.physical_cell) == rows->second);
            ++occupied;
        }
        GGML_ASSERT(occupied == qsa_tokens.size());
    };

    // Restore into deliberately different physical cells. This catches both
    // ignored relocation maps and tensor readers that write the wrong rows.
    auto relocated_layout = qsa_layout;
    GGML_ASSERT(relocated_layout.cells.size() > 1);
    const uint32_t first_physical = relocated_layout.cells.front().physical_cell;
    for (size_t i = 0; i + 1 < relocated_layout.cells.size(); ++i) {
        relocated_layout.cells[i].physical_cell =
            relocated_layout.cells[i + 1].physical_cell;
    }
    relocated_layout.cells.back().physical_cell = first_physical;
    std::unique_ptr<vbr_prepared_companion_image> qsa_prepared;
    GGML_ASSERT(qsa_adoption.prepare_with_layout &&
        qsa_adoption.prepare_with_layout(
            qsa_adoption.context, parse_qsa(qsa_chain), 0,
            relocated_layout, qsa_prepared));
    GGML_ASSERT(qsa_prepared && qsa_adoption.recheck(
        qsa_adoption.context, *qsa_prepared));
    assert_qsa_image(relocated_layout);
    GGML_ASSERT(qsa_adoption.rollback(
        qsa_adoption.context, *qsa_prepared));
    GGML_ASSERT(idx->state_empty());

    // Install the production-aligned image and prove both exact tensor bytes
    // and the next-token computation match the pre-capture frontier.
    qsa_prepared.reset();
    GGML_ASSERT(qsa_adoption.prepare_with_layout(
        qsa_adoption.context, parse_qsa(qsa_chain), 0,
        qsa_layout, qsa_prepared));
    GGML_ASSERT(qsa_prepared && qsa_adoption.recheck(
        qsa_adoption.context, *qsa_prepared));
    assert_qsa_image(qsa_layout);
    qsa_adoption.publish_swap(qsa_adoption.context, *qsa_prepared);

    // Occupied adoption has a distinct destructive rollback contract. Make a
    // valid incoming image observably different from the incumbent by changing
    // one known native K-row byte while preserving its layout and metadata.
    // This proves both the incoming install and the recovery reinstall execute.
    const auto & changed_cell = qsa_layout.cells.front();
    const qsa_test_key changed_key {
        changed_cell.logical_position, changed_cell.ext_x, changed_cell.ext_y,
    };
    const auto changed_row = qsa_rows.find(changed_key);
    GGML_ASSERT(changed_row != qsa_rows.end());
    const auto index_layers = idx->get_layer_ids();
    GGML_ASSERT(!index_layers.empty());
    ggml_tensor * first_index_tensor = idx->get_k_storage(index_layers.front());
    const size_t first_row_size =
        ggml_row_size(first_index_tensor->type, first_index_tensor->ne[0]);
    GGML_ASSERT(first_row_size > 0 && changed_row->second.size() >= first_row_size);

    // Old codec envelopes and native payload versions must fail before mutation.
    {
        auto old_descriptor = qsa_descriptor;
        old_descriptor.format_version = 1;
        std::unique_ptr<vbr_parsed_companion_image> refused;
        GGML_ASSERT(!vbr_parse_qsa_index_companion(nullptr, old_descriptor, qsa_chain, qsa_target, refused));
        GGML_ASSERT(!refused);
        auto old_bytes = qsa_bytes;
        const uint32_t old_version = 1;
        GGML_ASSERT(old_bytes.size() >= 2*sizeof(old_version));
        std::memcpy(old_bytes.data() + sizeof(old_version), &old_version, sizeof(old_version));
        artifact_segment_chain old_chain(old_bytes.size());
        GGML_ASSERT(old_chain.append(old_bytes.data(), old_bytes.size()));
        GGML_ASSERT(!vbr_parse_qsa_index_companion(nullptr, qsa_descriptor, old_chain, qsa_target, refused));
        GGML_ASSERT(!refused);
        assert_qsa_image(qsa_layout);
    }

    // Walk the codec prefix and native KV metadata to the first layer's K
    // rows. The native rows are serialized in ascending physical-cell order.
    size_t native_offset = 0;
    const auto read_native_scalar = [&](auto & value) {
        GGML_ASSERT(native_offset + sizeof(value) <= qsa_bytes.size());
        std::memcpy(&value, qsa_bytes.data() + native_offset, sizeof(value));
        native_offset += sizeof(value);
    };
    uint32_t qsa_magic = 0, qsa_version = 0, qsa_cache_size = 0,
             qsa_streams = 0, qsa_layer_count = 0;
    ggml_type qsa_type_k = GGML_TYPE_COUNT, qsa_type_v = GGML_TYPE_COUNT;
    read_native_scalar(qsa_magic);
    read_native_scalar(qsa_version);
    read_native_scalar(qsa_cache_size);
    read_native_scalar(qsa_streams);
    read_native_scalar(qsa_type_k);
    read_native_scalar(qsa_type_v);
    read_native_scalar(qsa_layer_count);
    GGML_ASSERT(qsa_magic == 0x49534151 &&
        qsa_version == vbr_qsa_index_companion_format_version() &&
        qsa_cache_size == idx->get_size() && qsa_streams == idx->get_n_stream() &&
        qsa_type_k == idx->type_k() && qsa_type_v == idx->type_v() &&
        qsa_layer_count == index_layers.size());
    for (uint32_t i = 0; i < qsa_layer_count; ++i) {
        uint32_t layer = 0;
        uint64_t width = 0;
        read_native_scalar(layer);
        const size_t width_offset = native_offset;
        read_native_scalar(width);
        GGML_ASSERT(layer == index_layers[i] && width ==
            uint64_t(idx->get_k_storage(layer)->ne[0]));
        if (i == 0) {
            // A raw-only pre-kpool image cannot restore into raw|pooled rows.
            auto raw_only = qsa_bytes;
            const uint64_t old_width = model->hparams.indexer_head_size;
            GGML_ASSERT(old_width < width);
            std::memcpy(raw_only.data() + width_offset, &old_width, sizeof(old_width));
            artifact_segment_chain old_chain(raw_only.size());
            GGML_ASSERT(old_chain.append(raw_only.data(), raw_only.size()));
            std::unique_ptr<vbr_parsed_companion_image> refused;
            GGML_ASSERT(!vbr_parse_qsa_index_companion(nullptr, qsa_descriptor, old_chain, qsa_target, refused));
            GGML_ASSERT(!refused);
            assert_qsa_image(qsa_layout);
        }
    }
    llama_pos encoded_terminal = -1;
    uint32_t encoded_stream = 0, encoded_cells = 0;
    read_native_scalar(encoded_terminal);
    read_native_scalar(encoded_stream);
    read_native_scalar(encoded_cells);
    GGML_ASSERT(encoded_terminal == qsa_terminal && encoded_stream == 0 &&
        encoded_cells == qsa_tokens.size());
    for (uint32_t i = 0; i < encoded_cells; ++i) {
        llama_pos position = -1;
        llama_kv_cell_ext ext;
        read_native_scalar(position);
        read_native_scalar(ext);
        GGML_ASSERT(position >= 0);
    }
    uint32_t native_streams = 0, native_cells = 0;
    read_native_scalar(native_streams);
    read_native_scalar(native_cells);
    GGML_ASSERT(native_streams == 1 && native_cells == encoded_cells);
    for (uint32_t i = 0; i < native_cells; ++i) {
        llama_pos position = -1;
        uint32_t sequence_count = 0;
        llama_kv_cell_ext ext;
        read_native_scalar(position);
        read_native_scalar(sequence_count);
        read_native_scalar(ext);
        GGML_ASSERT(sequence_count == 1);
        llama_seq_id sequence = -1;
        read_native_scalar(sequence);
        GGML_ASSERT(position >= 0 && sequence == 0);
    }
    uint32_t v_trans = 0, native_layers = 0;
    uint32_t native_rot_k = 0, native_rot_v = 0;
    int32_t native_k_type = -1;
    uint64_t native_row_size = 0;
    read_native_scalar(v_trans);
    read_native_scalar(native_layers);
    read_native_scalar(native_rot_k);
    read_native_scalar(native_rot_v);
    read_native_scalar(native_k_type);
    read_native_scalar(native_row_size);
    GGML_ASSERT(v_trans <= 1 && native_layers == index_layers.size() &&
        native_rot_k == 0 && native_rot_v == 0 &&
        native_k_type == int32_t(first_index_tensor->type) &&
        native_row_size == first_row_size);
    size_t physical_ordinal = 0;
    for (uint32_t physical = 0; physical < changed_cell.physical_cell; ++physical) {
        physical_ordinal += qsa_cells_before.seq_has(physical, 0);
    }
    GGML_ASSERT(physical_ordinal < native_cells);

    std::vector<uint8_t> incoming_bytes = qsa_bytes;
    const size_t changed_offset =
        native_offset + physical_ordinal*size_t(native_row_size);
    GGML_ASSERT(changed_offset < incoming_bytes.size());
    incoming_bytes[changed_offset] ^= 1;
    std::vector<uint8_t> expected_incoming_row = changed_row->second;
    expected_incoming_row[0] ^= 1;
    artifact_segment_chain incoming_chain(incoming_bytes.size());
    GGML_ASSERT(incoming_chain.append(
        incoming_bytes.data(), incoming_bytes.size()));

    std::unique_ptr<vbr_prepared_companion_image> qsa_replacement;
    GGML_ASSERT(qsa_adoption.prepare_replacement_with_layout &&
        qsa_adoption.prepare_replacement_with_layout(
            qsa_adoption.context, parse_qsa(incoming_chain),
            parse_qsa(qsa_chain), 0,
            qsa_layout, qsa_replacement));
    GGML_ASSERT(qsa_replacement && qsa_adoption.recheck(
        qsa_adoption.context, *qsa_replacement));
    GGML_ASSERT(read_qsa_rows(changed_cell.physical_cell) ==
        expected_incoming_row);
    GGML_ASSERT(qsa_adoption.rollback(
        qsa_adoption.context, *qsa_replacement));
    assert_qsa_image(qsa_layout);

    decode_range(ctx.get(), 321, 1);
    const double qsa_restore_nmse = nmse(qsa_continuation_reference, last_logits(ctx.get()));
    std::printf("Qwen4 occupied QSA rollback continuation NMSE %.17g\n", qsa_restore_nmse);
    GGML_ASSERT(qsa_restore_nmse <= 1e-12);

    // Qwen4 recurrent sequence images interleave the PLE convolution-history
    // row immediately after each R row.  Prove the atomic recurrent companion
    // parser consumes that native layout instead of accepting only R/S-only
    // model state.
    class recurrent_bytes_writer final : public llama_io_write_i {
    public:
        void write(const void * data, size_t size) override {
            const auto * bytes = static_cast<const uint8_t *>(data);
            output.insert(output.end(), bytes, bytes + size);
        }
        void write_tensor(
                ggml_tensor * tensor, size_t offset, size_t size) override {
            const size_t start = output.size();
            output.resize(start + size);
            ggml_backend_tensor_get(
                tensor, output.data() + start, offset, size);
        }
        size_t n_bytes() override { return output.size(); }
        std::vector<uint8_t> output;
    } recurrent_writer;
    static constexpr uint32_t recurrent_magic = 0xaf143cd8;
    recurrent_writer.write(&recurrent_magic, sizeof(recurrent_magic));
    const llama_seq_id recurrent_source_sequence = 0;
    recurrent_writer.write(
        &recurrent_source_sequence, sizeof(recurrent_source_sequence));
    recurrent_child->recurrent->state_write(recurrent_writer, 0, 0);
    artifact_segment_chain recurrent_chain(recurrent_writer.output.size());
    GGML_ASSERT(recurrent_chain.append(
        recurrent_writer.output.data(), recurrent_writer.output.size()));
    vbr_artifact_companion_payload recurrent_descriptor;
    recurrent_descriptor.kind = vbr_artifact_companion_kind::recurrent;
    recurrent_descriptor.format_version = 1;
    recurrent_descriptor.build_identity_digest =
        vbr_explicit_recurrent_companion_build_identity();
    recurrent_descriptor.payload_bytes = recurrent_chain.size();
    vbr_target_companion_snapshot recurrent_target;
    recurrent_target.kind = vbr_artifact_companion_kind::recurrent;
    recurrent_target.format_version = 1;
    recurrent_target.build_identity_digest =
        recurrent_descriptor.build_identity_digest;
    recurrent_target.available = true;
    recurrent_target.target_cookie = recurrent_child->recurrent;
    std::unique_ptr<vbr_parsed_companion_image> recurrent_parsed;
    GGML_ASSERT(vbr_parse_recurrent_companion(
        nullptr, recurrent_descriptor, recurrent_chain,
        recurrent_target, recurrent_parsed));
    GGML_ASSERT(recurrent_parsed &&
        recurrent_parsed->kind() == vbr_artifact_companion_kind::recurrent);

    printf("Qwen4 static Turbo and dynamic dense/sparse QSA VBR CUDA test PASSED\n");
}

struct file_deleter {
    void operator()(FILE * file) const {
        if (file) {
            fclose(file);
        }
    }
};

using file_ptr = std::unique_ptr<FILE, file_deleter>;

static file_ptr make_test_tmpfile() {
#if defined(_WIN32)
    // tmpfile() can still require administrator privileges on Windows; callers
    // already treat an unavailable round-trip file as a skipped check.
    return file_ptr(tmpfile());
#else
    const char * tmpdir = std::getenv("TMPDIR");
    std::string path = std::string(tmpdir && tmpdir[0] ? tmpdir : "/tmp") +
        "/test-llama-archs-XXXXXX";
    const int fd = mkstemp(path.data());
    if (fd < 0) {
        return {};
    }
    FILE * file = fdopen(fd, "w+b");
    if (file == nullptr) {
        close(fd);
        unlink(path.c_str());
        return {};
    }
    // Retain tmpfile()'s anonymous lifetime while honoring the caller's
    // build-local TMPDIR instead of filling the system tmpfs.
    unlink(path.c_str());
    return file_ptr(file);
#endif
}

static void test_bonsai_mapped_load(llama_model * model, gguf_context * meta, llama_model_params params) {
    auto file = make_test_tmpfile();
    if (!file) {
        throw std::runtime_error("cannot create Bonsai mmap test fixture");
    }
    llama_model_saver saver(model);
    saver.add_kv_from_model();
    gguf_set_kv(saver.gguf_ctx, meta);
    saver.add_tensors_from_model();
    saver.save(file.get());
    rewind(file.get());
    params.load_mode = LLAMA_LOAD_MODE_MMAP;
    llama_model_ptr mapped(llama_model_load_from_file_ptr(file.get(), params));
    GGML_ASSERT(mapped);
    GGML_ASSERT(mapped->hadamard_rotations.size() == model->hadamard_rotations.size());
    GGML_ASSERT(mapped->hadamard_inverses.size() == model->hadamard_inverses.size());
}

static file_ptr make_dflash_selector_identity_file(std::initializer_list<const char *> tensor_names) {
    file_ptr file = make_test_tmpfile();
    if (!file) {
        return {};
    }

    ggml_init_params tensor_params = {
        /* .mem_size   = */ 1024,
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ false,
    };
    ggml_context * tensor_ctx = ggml_init(tensor_params);
    GGML_ASSERT(tensor_ctx != nullptr);

    gguf_context_ptr gguf_ctx(gguf_init_empty());
    gguf_set_val_str(gguf_ctx.get(), "general.architecture", "dflash");
    gguf_set_val_f32(gguf_ctx.get(), "dflash.attention.layer_norm_rms_epsilon", 1.0e-5f);
    gguf_set_val_u32(gguf_ctx.get(), "dflash.conv_kernel_size", 2);
    gguf_set_val_u32(gguf_ctx.get(), "dflash.conv_group_size", 1);
    gguf_set_val_u32(gguf_ctx.get(), "dflash.selector_rank", 1);
    gguf_set_val_u32(gguf_ctx.get(), "dflash.selector_top_k", 1);
    const int32_t target_layer = 0;
    gguf_set_arr_data(gguf_ctx.get(), "dflash.target_layers", GGUF_TYPE_INT32,
            &target_layer, 1);
    for (const char * tensor_name : tensor_names) {
        ggml_tensor * tensor = ggml_new_tensor_1d(tensor_ctx, GGML_TYPE_F32, 1);
        ggml_set_name(tensor, tensor_name);
        gguf_add_tensor(gguf_ctx.get(), tensor);
    }
    GGML_ASSERT(gguf_write_to_file_ptr(gguf_ctx.get(), file.get(), false));

    ggml_free(tensor_ctx);
    rewind(file.get());
    return file;
}

static void test_dflash_loader_exact_identity() {
    // Some Windows test environments cannot create anonymous temporary files.
    // The pure classifier still runs above; skip only the serialized-loader
    // identity proof when the platform refuses the file primitive.
    file_ptr tmpfile_probe = make_test_tmpfile();
    if (!tmpfile_probe) {
        std::fprintf(stderr, "DFlash exact-name loader test skipped: temporary file unavailable\n");
        return;
    }

    const auto check = [](const char * stored_name, bool fork_wire, llm_dflash_selector_family expected_family) {
        file_ptr file = make_dflash_selector_identity_file({ stored_name });
        GGML_ASSERT(file != nullptr);
        std::vector<std::string> splits;
        llama_model_loader loader(
                /* metadata        */ nullptr,
                /* set_tensor_data */ nullptr,
                /* user_data       */ nullptr,
                /* tensor_source   */ nullptr,
                /* fname           */ "",
                splits,
                file.get(),
                LLAMA_LOAD_MODE_NONE,
                /* check_tensors   */ false,
                /* no_alloc        */ true,
                /* load_mtp        */ false,
                /* kv_overrides    */ nullptr,
                /* tensor_overrides */ nullptr);

        // Generic tensor lookup must not cross the two wire families. Admission
        // below owns the compatibility decision before any tensor is loaded.
        GGML_ASSERT((loader.get_tensor_meta("selector.hidden_proj.weight") != nullptr) == fork_wire);
        GGML_ASSERT((loader.get_tensor_meta("selector_hidden.weight") != nullptr) != fork_wire);
        GGML_ASSERT((loader.get_tensor_meta_exact("selector.hidden_proj.weight") != nullptr) == fork_wire);
        GGML_ASSERT((loader.get_tensor_meta_exact("selector_hidden.weight") != nullptr) != fork_wire);
        GGML_ASSERT(llm_dflash_selector_family_from_loader(true, 1, loader) == expected_family);

        llama_model_params params = llama_model_default_params();
        llama_model_ptr model(llama_model_create(loader, params));
        GGML_ASSERT(model != nullptr);
        model->hparams.n_layer_all = 1;
        model->hparams.n_embd = 1;
        bool admitted = true;
        std::string refusal;
        try {
            model->load_arch_hparams(loader);
        } catch (const std::runtime_error & error) {
            admitted = false;
            refusal = error.what();
        }
        if (!admitted) {
            std::fprintf(stderr, "DFlash admission mismatch stored=%s admitted=%d refusal=%s\n",
                    stored_name, int(admitted), refusal.c_str());
        }
        GGML_ASSERT(admitted);
        GGML_ASSERT(model->hparams.dflash2_selector_rank == 1);
        GGML_ASSERT(llm_dflash_selector_tensor_schema_for_family(expected_family).valid);
    };

    check("selector.hidden_proj.weight", true,  llm_dflash_selector_family::fork_dflash2);
    check("selector_hidden.weight",      false, llm_dflash_selector_family::upstream_compat);

    file_ptr mixed_file = make_dflash_selector_identity_file({
        "selector.hidden_proj.weight",
        "selector_hidden.weight",
    });
    GGML_ASSERT(mixed_file != nullptr);
    std::vector<std::string> splits;
    llama_model_loader mixed_loader(
            nullptr, nullptr, nullptr, nullptr, "", splits, mixed_file.get(), LLAMA_LOAD_MODE_NONE,
            false, true, false, nullptr, nullptr);
    GGML_ASSERT(llm_dflash_selector_family_from_loader(true, 1, mixed_loader) ==
            llm_dflash_selector_family::mixed);
    {
        llama_model_params params = llama_model_default_params();
        llama_model_ptr model(llama_model_create(mixed_loader, params));
        GGML_ASSERT(model != nullptr);
        model->hparams.n_layer_all = 1;
        model->hparams.n_embd = 1;
        bool refused = false;
        try {
            model->load_arch_hparams(mixed_loader);
        } catch (const std::runtime_error & error) {
            refused = std::string(error.what()).find("mixes mutually exclusive") != std::string::npos;
        }
        GGML_ASSERT(refused);
    }

    file_ptr partial_mixed_file = make_dflash_selector_identity_file({
        "selector.hidden_proj.weight",
        "blk.0.attn_conv_base",
    });
    GGML_ASSERT(partial_mixed_file != nullptr);
    splits.clear();
    llama_model_loader partial_mixed_loader(
            nullptr, nullptr, nullptr, nullptr, "", splits, partial_mixed_file.get(), LLAMA_LOAD_MODE_NONE,
            false, true, false, nullptr, nullptr);
    GGML_ASSERT(llm_dflash_selector_family_from_loader(true, 1, partial_mixed_loader) ==
            llm_dflash_selector_family::mixed);
    {
        llama_model_params params = llama_model_default_params();
        llama_model_ptr model(llama_model_create(partial_mixed_loader, params));
        GGML_ASSERT(model != nullptr);
        model->hparams.n_layer_all = 1;
        model->hparams.n_embd = 1;
        bool refused = false;
        try {
            model->load_arch_hparams(partial_mixed_loader);
        } catch (const std::runtime_error & error) {
            refused = std::string(error.what()).find("mixes mutually exclusive") != std::string::npos;
        }
        GGML_ASSERT(refused);
    }

    file_ptr unidentified_file = make_dflash_selector_identity_file({ "unrelated.weight" });
    GGML_ASSERT(unidentified_file != nullptr);
    splits.clear();
    llama_model_loader unidentified_loader(
            nullptr, nullptr, nullptr, nullptr, "", splits, unidentified_file.get(), LLAMA_LOAD_MODE_NONE,
            false, true, false, nullptr, nullptr);
    {
        llama_model_params params = llama_model_default_params();
        llama_model_ptr model(llama_model_create(unidentified_loader, params));
        GGML_ASSERT(model != nullptr);
        model->hparams.n_layer_all = 1;
        model->hparams.n_embd = 1;
        bool refused = false;
        try {
            model->load_arch_hparams(unidentified_loader);
        } catch (const std::runtime_error & error) {
            refused = std::string(error.what()).find("has no recognized selector tensor schema") !=
                std::string::npos;
        }
        GGML_ASSERT(refused);
    }
}

static file_ptr make_qwen35_mtp_sidecar(const ggml_type d2t_type, const size_t seed,
        const bool fused_qkv = false, const llm_arch arch = LLM_ARCH_QWEN35) {
    GGML_ASSERT(d2t_type == GGML_TYPE_I32 || d2t_type == GGML_TYPE_I64);
    file_ptr file = make_test_tmpfile();
    if (!file) {
        return file;
    }

    gguf_context_ptr source_gguf = get_gguf_ctx(arch, arch == LLM_ARCH_QWEN35MOE);
    llama_model_saver source_meta(arch, source_gguf.get());
    source_meta.add_kv(LLM_KV_NEXTN_PREDICT_LAYERS, uint32_t(1));

    llama_model_params source_params = llama_model_default_params();
    source_params.progress_callback = silent_model_load_progress;
    source_params.load_mtp = true;
    ggml_backend_dev_t cpu_devices[] = { nullptr };
    source_params.devices = cpu_devices;

    tensor_data_params tmp = { seed, 0.01f };
    llama_model_ptr source(llama_model_init_from_user(
            source_gguf.get(), set_tensor_data, &tmp, source_params));
    if (!source) {
        throw std::runtime_error("failed to create synthetic Qwen3.5 MTP model");
    }

    // Write a genuine MTP-only sidecar: omit the trunk and the optional full-vocab
    // NextN embedding/head so the normal loader must select tok_embd/output
    // (with d2t for the compact-head fixture).
    gguf_context_ptr sidecar_gguf(gguf_init_empty());
    gguf_set_kv(sidecar_gguf.get(), source_gguf.get());
    llama_model_saver saver(arch, sidecar_gguf.get());
    const auto & mtp_layer = source->layers[source->hparams.n_layer()];
    for (const auto & entry : llama_internal_get_tensor_map(source.get())) {
        const std::string & name = entry.first;
        if (name.rfind("blk.0.", 0) == 0 ||
                name.find(".nextn.embed_tokens.") != std::string::npos ||
                name.find(".nextn.shared_head_head.") != std::string::npos ||
                name == "output.weight") {
            continue;
        }
        if (fused_qkv && (entry.second == mtp_layer.wq ||
                         entry.second == mtp_layer.wk || entry.second == mtp_layer.wv ||
                         entry.second == mtp_layer.wq_s || entry.second == mtp_layer.wk_s ||
                         entry.second == mtp_layer.wv_s)) {
            continue;
        }
        saver.add_tensor(entry.second);
    }

    ggml_init_params tensor_params = {
        /*.mem_size   =*/ 128*1024 + (fused_qkv ? ggml_nbytes(mtp_layer.wq) +
                ggml_nbytes(mtp_layer.wk) + ggml_nbytes(mtp_layer.wv) : 0),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ false,
    };
    ggml_context_ptr tensor_ctx(ggml_init(tensor_params));
    if (fused_qkv) {
        auto * qkv = ggml_new_tensor_2d(tensor_ctx.get(), mtp_layer.wq->type,
                mtp_layer.wq->ne[0], mtp_layer.wq->ne[1] + mtp_layer.wk->ne[1] + mtp_layer.wv->ne[1]);
        const std::string name = "blk." + std::to_string(source->hparams.n_layer()) + ".attn_qkv.weight";
        ggml_set_name(qkv, name.c_str());
        size_t offset = 0;
        for (auto * part : { mtp_layer.wq, mtp_layer.wk, mtp_layer.wv }) {
            ggml_backend_tensor_get(part, static_cast<char *>(qkv->data) + offset, 0, ggml_nbytes(part));
            offset += ggml_nbytes(part);
        }
        saver.add_tensor(qkv);
    }
    ggml_tensor * output = ggml_new_tensor_2d(tensor_ctx.get(), GGML_TYPE_F16, 256, fused_qkv ? 128 : 32);
    ggml_set_name(output, "output.weight");
    memset(output->data, 0, ggml_nbytes(output));
    saver.add_tensor(output);

    if (fused_qkv) {
        saver.save(file.get());
        fflush(file.get());
        rewind(file.get());
        return file;
    }

    ggml_tensor * d2t = ggml_new_tensor_1d(tensor_ctx.get(), d2t_type, 32);
    ggml_set_name(d2t, "d2t");
    if (d2t_type == GGML_TYPE_I32) {
        std::vector<int32_t> values(32);
        for (int32_t i = 0; i < 32; ++i) {
            values[i] = i;
        }
        memcpy(d2t->data, values.data(), ggml_nbytes(d2t));
    } else {
        std::vector<int64_t> values(32);
        for (int64_t i = 0; i < 32; ++i) {
            values[i] = i;
        }
        memcpy(d2t->data, values.data(), ggml_nbytes(d2t));
    }
    saver.add_tensor(d2t);
    saver.save(file.get());
    fflush(file.get());
    rewind(file.get());
    return file;
}

static std::pair<llama_model_ptr, llama_context_ptr> load_qwen35_mtp_sidecar(FILE * file) {
    llama_model_params model_params = llama_model_default_params();
    model_params.progress_callback = silent_model_load_progress;
    model_params.load_mtp = true;
    ggml_backend_dev_t cpu_devices[] = { nullptr };
    model_params.devices = cpu_devices;

    llama_model_ptr model(llama_model_load_from_file_ptr(file, model_params));
    if (!model) {
        throw std::runtime_error("failed to load synthetic Qwen3.5 MTP sidecar");
    }

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    ctx_params.n_ctx = 8;
    ctx_params.n_batch = 8;
    ctx_params.n_ubatch = 8;
    ctx_params.n_seq_max = 1;
    ctx_params.n_outputs_max = 1;
    ctx_params.n_threads = 1;
    ctx_params.n_threads_batch = 1;

    llama_context_ptr ctx(llama_init_from_model(model.get(), ctx_params));
    if (!ctx) {
        throw std::runtime_error("failed to create Qwen3.5 MTP context");
    }
    return std::make_pair(std::move(model), std::move(ctx));
}

static void test_qwen35_mtp_fused_qkv(const size_t seed, const llm_arch arch) {
    file_ptr file = make_qwen35_mtp_sidecar(GGML_TYPE_I32, seed, true, arch);
    if (!file) {
        printf("Qwen3.5 MTP fused QKV test SKIPPED (tmpfile unavailable)\n");
        return;
    }
    auto model_and_ctx = load_qwen35_mtp_sidecar(file.get());
    const auto & model = *model_and_ctx.first;
    const int il = model.hparams.n_layer();
    const auto & layer = model.layers[il];
    GGML_ASSERT(layer.wqkv && !layer.wq && !layer.wk && !layer.wv);

    for (const int n_tokens : { 1, 4 }) {
        auto * gf = llama_graph_reserve(model_and_ctx.second.get(), n_tokens, 1, 1);
        GGML_ASSERT(gf);
        const std::string suffix = "-" + std::to_string(il);
        auto * q = ggml_graph_get_tensor(gf, ("mtp_Qcur_full" + suffix).c_str());
        auto * v = ggml_graph_get_tensor(gf, ("mtp_Vcur" + suffix).c_str());
        GGML_ASSERT(q && v);
        GGML_ASSERT(q->ne[2] == n_tokens && v->ne[2] == n_tokens);
        const size_t token_stride = layer.wqkv->ne[1] * ggml_element_size(q);
        GGML_ASSERT(q->nb[2] == token_stride && v->nb[2] == token_stride);
        GGML_ASSERT(q->view_src == v->view_src);
    }
    printf("Qwen3.5 MTP fused QKV graph test OK (%s)\n", llm_arch_name(arch));
}

static void test_qwen35_mtp_d2t_contract(const size_t seed) {
    auto check_dense_fallback = [seed](const ggml_type d2t_type) {
        file_ptr file = make_qwen35_mtp_sidecar(d2t_type, seed);
        if (!file) {
            return false;
        }
        auto model_and_ctx = load_qwen35_mtp_sidecar(file.get());
        ggml_cgraph * gf = llama_graph_reserve(model_and_ctx.second.get(), 1, 1, 1);
        GGML_ASSERT(gf != nullptr);

        ggml_tensor * output = ggml_graph_get_tensor(gf, "result_output_d2t");
        GGML_ASSERT(output != nullptr);
        GGML_ASSERT(output->type == GGML_TYPE_F32 && output->ne[0] == 128 && output->ne[1] == 1);
        GGML_ASSERT(output->op == GGML_OP_RESHAPE && output->src[0] != nullptr);

        ggml_tensor * set_rows = output->src[0];
        GGML_ASSERT(set_rows->op == GGML_OP_SET_ROWS);
        GGML_ASSERT(set_rows->src[0] != nullptr && set_rows->src[0]->ne[1] == 32);
        GGML_ASSERT(set_rows->src[1] != nullptr && set_rows->src[1]->type == d2t_type);
        GGML_ASSERT(set_rows->src[1]->ne[0] == 32);
        GGML_ASSERT(set_rows->src[2] != nullptr && set_rows->src[2]->ne[1] == 128);
        return true;
    };

    if (!check_dense_fallback(GGML_TYPE_I64) || !check_dense_fallback(GGML_TYPE_I32)) {
        printf("Qwen3.5 MTP d2t loader/graph contract test SKIPPED (tmpfile unavailable)\n");
        return;
    }

    // A backend sampler may be valid without understanding a compact token-id
    // domain. Such chains must keep the dense scatter fallback. Greedy would
    // otherwise return the compact row index, while logit bias would use a full
    // token id as a compact-row index.
    for (int unsafe_kind = 0; unsafe_kind < 2; ++unsafe_kind) {
        file_ptr file = make_qwen35_mtp_sidecar(GGML_TYPE_I32, seed);
        if (!file) {
            printf("Qwen3.5 MTP d2t loader/graph contract test SKIPPED (tmpfile unavailable)\n");
            return;
        }
        auto model_and_ctx = load_qwen35_mtp_sidecar(file.get());

        llama_sampler_ptr sampler(llama_sampler_chain_init(llama_sampler_chain_default_params()));
        if (unsafe_kind == 0) {
            llama_sampler_chain_add(sampler.get(), llama_sampler_init_greedy());
        } else {
            const llama_logit_bias bias = { 101, 5.0f };
            llama_sampler_chain_add(sampler.get(), llama_sampler_init_logit_bias(128, 1, &bias));
        }
        GGML_ASSERT(llama_set_sampler(model_and_ctx.second.get(), 0, sampler.get()));

        ggml_cgraph * gf = llama_graph_reserve(model_and_ctx.second.get(), 1, 1, 1);
        GGML_ASSERT(gf != nullptr);
        GGML_ASSERT(ggml_graph_get_tensor(gf, "result_output_d2t") != nullptr);
    }

    {
        file_ptr file = make_qwen35_mtp_sidecar(GGML_TYPE_I32, seed);
        if (!file) {
            printf("Qwen3.5 MTP d2t loader/graph contract test SKIPPED (tmpfile unavailable)\n");
            return;
        }
        auto model_and_ctx = load_qwen35_mtp_sidecar(file.get());

        llama_sampler_ptr sampler(llama_sampler_chain_init(llama_sampler_chain_default_params()));
        // Disabled default stages lower to a backend-capable no-op. They must
        // preserve compact candidate-domain eligibility.
        llama_sampler_chain_add(sampler.get(), llama_sampler_init_penalties(128, 0, 1.0f, 0.0f, 0.0f));
        llama_sampler_chain_add(sampler.get(), llama_sampler_init_top_k(4));
        GGML_ASSERT(llama_set_sampler(model_and_ctx.second.get(), 0, sampler.get()));

        ggml_cgraph * gf = llama_graph_reserve(model_and_ctx.second.get(), 1, 1, 1);
        GGML_ASSERT(gf != nullptr);
        GGML_ASSERT(ggml_graph_get_tensor(gf, "result_output_d2t") == nullptr);

        ggml_tensor * output = ggml_graph_get_tensor(gf, "result_output");
        GGML_ASSERT(output != nullptr);
        GGML_ASSERT(output->type == GGML_TYPE_F32 && output->ne[0] == 32 && output->ne[1] == 1);

        ggml_tensor * candidates = ggml_graph_get_tensor(gf, "top_k_candidates");
        GGML_ASSERT(candidates != nullptr && candidates->type == GGML_TYPE_I32);
        GGML_ASSERT(ggml_nelements(candidates) == 4 && candidates->op == GGML_OP_GET_ROWS);
        GGML_ASSERT(candidates->src[0] != nullptr && candidates->src[0]->op == GGML_OP_RESHAPE);
        GGML_ASSERT(candidates->src[0]->src[0] != nullptr);
        GGML_ASSERT(candidates->src[0]->src[0]->type == GGML_TYPE_I32);
        GGML_ASSERT(ggml_nelements(candidates->src[0]->src[0]) == 32);
    }

    printf("Qwen3.5 MTP d2t loader/graph contract test PASSED\n");
}

static gguf_context_ptr get_qwen4_mtp_gguf_ctx(uint32_t n_nextn = 1) {
    gguf_context_ptr gguf_ctx = get_gguf_ctx(LLM_ARCH_QWEN4EXP, true);
    llama_model_saver metadata(LLM_ARCH_QWEN4EXP, gguf_ctx.get());

    // The ordinary fixture has two trunk blocks. Reinterpret the second as the
    // single dense MTP block and pin its lack of QSA compression in metadata.
    // This fixture exercises MTP rather than PLE, so remove the inherited PLE
    // layer before making the sole target block full attention.
    GGML_ASSERT(gguf_remove_key(gguf_ctx.get(), "qwen4exp.ple.layers") >= 0);
    metadata.add_kv(LLM_KV_NEXTN_PREDICT_LAYERS, n_nextn);
    metadata.add_kv(LLM_KV_FULL_ATTENTION_INTERVAL, uint32_t(1));
    metadata.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS, std::vector<uint32_t>({ 4, 0 }));
    return gguf_ctx;
}

static file_ptr make_qwen4_mtp_sidecar(
        const size_t seed,
        std::vector<float> & target_h,
        const char * omit_tensor = nullptr,
        bool shared_target_tensors = false) {
    file_ptr file = make_test_tmpfile();
    if (!file) {
        return file;
    }

    gguf_context_ptr source_gguf = get_qwen4_mtp_gguf_ctx();
    llama_model_params source_params = llama_model_default_params();
    source_params.progress_callback = silent_model_load_progress;
    source_params.load_mtp = true;
    ggml_backend_dev_t cpu_devices[] = { nullptr };
    source_params.devices = cpu_devices;

    tensor_data_params tmp = { seed, 0.01f };
    llama_model_ptr source(llama_model_init_from_user(
            source_gguf.get(), set_tensor_data, &tmp, source_params));
    if (!source) {
        throw std::runtime_error("failed to create synthetic Qwen4 MTP model");
    }
    GGML_ASSERT(source->hparams.n_layer() == 1);
    GGML_ASSERT(source->hparams.n_layer_nextn == 1);
    GGML_ASSERT(source->hparams.n_layer_all == 2);
    GGML_ASSERT(!source->hparams.is_recr(1));

    // Exercise the target half of the contract: it must publish the wide HC
    // residual that the draft head consumes, rather than the collapsed output.
    llama_context_params target_params = llama_context_default_params();
    target_params.n_ctx = 8;
    target_params.n_batch = 8;
    target_params.n_ubatch = 8;
    target_params.n_seq_max = 1;
    target_params.n_outputs_max = 1;
    target_params.n_threads = 1;
    target_params.n_threads_batch = 1;
    target_params.n_rs_seq = 3;
    llama_context_ptr target(llama_init_from_model(source.get(), target_params));
    if (!target) {
        throw std::runtime_error("failed to create synthetic Qwen4 target context");
    }
    GGML_ASSERT(llama_n_rs_seq(target.get()) == 3);
    llama_set_embeddings_nextn(target.get(), true, false);

    ggml_cgraph * target_gf = llama_graph_reserve(target.get(), 3, 1, 1);
    GGML_ASSERT(target_gf != nullptr);
    ggml_tensor * target_h_graph = ggml_graph_get_tensor(target_gf, "h_nextn");
    GGML_ASSERT(target_h_graph != nullptr);
    GGML_ASSERT(target_h_graph->ne[0] == source->hparams.n_embd);
    GGML_ASSERT(target_h_graph->ne[1] == source->hparams.dsv4_hc_mult);
    GGML_ASSERT(target_h_graph->ne[2] == 3);

    llama_token tokens[3] = { 5, 6, 7 };
    llama_batch target_batch = llama_batch_get_one(tokens, 3);
    GGML_ASSERT(llama_decode(target.get(), target_batch) == 0);
    llama_synchronize(target.get());

    const int64_t n_embd_out = source->hparams.n_embd_out();
    for (int32_t row = 0; row < 3; ++row) {
        const float * h = llama_get_embeddings_nextn_ith(target.get(), row);
        GGML_ASSERT(h != nullptr);
        GGML_ASSERT(std::all_of(h, h + n_embd_out, [](float value) {
            return std::isfinite(value);
        }));
    }
    const float * h_last = llama_get_embeddings_nextn_ith(target.get(), 2);
    target_h.assign(h_last, h_last + n_embd_out);
    GGML_ASSERT(std::all_of(target_h.begin(), target_h.end(), [](float value) {
        return std::isfinite(value);
    }));

    // Serialize a genuine standalone sidecar: retain global embedding/head
    // tensors and block 1, but omit every block-0 trunk tensor. The loader must
    // recognize this shape and still build the draft graph.
    gguf_context_ptr sidecar_gguf(gguf_init_empty());
    gguf_set_kv(sidecar_gguf.get(), source_gguf.get());
    llama_model_saver saver(LLM_ARCH_QWEN4EXP, sidecar_gguf.get());
    if (shared_target_tensors) {
        saver.add_kv(LLM_KV_NEXTN_SHARED_TARGET_TENSORS, true);
    }
    for (const auto & entry : llama_internal_get_tensor_map(source.get())) {
        if (entry.first.rfind("blk.0.", 0) == 0 ||
                entry.first.rfind("output_hc_", 0) == 0 ||
                (shared_target_tensors &&
                    (entry.first == "token_embd.weight" || entry.first == "output.weight")) ||
                (omit_tensor != nullptr && entry.first == omit_tensor)) {
            continue;
        }
        saver.add_tensor(entry.second);
    }
    saver.save(file.get());
    fflush(file.get());
    rewind(file.get());
    return file;
}

static file_ptr make_qwen4_mtp_combined(
        const size_t seed, bool add_bogus_tensor = false, bool add_fused_qkv = false) {
    file_ptr file = make_test_tmpfile();
    if (!file) {
        return file;
    }

    gguf_context_ptr source_gguf = get_qwen4_mtp_gguf_ctx();
    llama_model_params source_params = llama_model_default_params();
    source_params.progress_callback = silent_model_load_progress;
    source_params.load_mtp = true;
    ggml_backend_dev_t cpu_devices[] = { nullptr };
    source_params.devices = cpu_devices;

    tensor_data_params tmp = { seed, 0.01f };
    llama_model_ptr source(llama_model_init_from_user(
            source_gguf.get(), set_tensor_data, &tmp, source_params));
    GGML_ASSERT(source != nullptr);

    gguf_context_ptr combined_gguf(gguf_init_empty());
    gguf_set_kv(combined_gguf.get(), source_gguf.get());
    llama_model_saver saver(LLM_ARCH_QWEN4EXP, combined_gguf.get());
    for (const auto & entry : llama_internal_get_tensor_map(source.get())) {
        saver.add_tensor(entry.second);
    }

    ggml_context_ptr extra_ctx;
    if (add_bogus_tensor || add_fused_qkv) {
        ggml_init_params params = {
            /* .mem_size   = */ 4*1024*1024,
            /* .mem_buffer = */ nullptr,
            /* .no_alloc   = */ false,
        };
        extra_ctx.reset(ggml_init(params));
        GGML_ASSERT(extra_ctx != nullptr);
        if (add_bogus_tensor) {
            ggml_tensor * bogus = ggml_new_tensor_1d(extra_ctx.get(), GGML_TYPE_F32, 1);
            ggml_set_name(bogus, "qwen4exp.unrecognized_sibling.weight");
            saver.add_tensor(bogus);
        }
        if (add_fused_qkv) {
            const auto & mtp = source->layers[1];
            const int64_t n_qkv = mtp.wq->ne[1] + mtp.wk->ne[1] + mtp.wv->ne[1];
            ggml_tensor * qkv = ggml_new_tensor_2d(
                    extra_ctx.get(), GGML_TYPE_F32, source->hparams.n_embd, n_qkv);
            ggml_set_name(qkv, "blk.1.attn_qkv.weight");
            saver.add_tensor(qkv);
            // an F32 projection takes an output scale but no static activation scale
            // (input_scale is only created for FP8/I8/Q4_A32/MXFP4/EXL3 weights)
            for (const char * suffix : { "scale" }) {
                ggml_tensor * scale = ggml_new_tensor_1d(extra_ctx.get(), GGML_TYPE_F32, 1);
                ggml_set_name(scale, format("blk.1.attn_qkv.%s", suffix).c_str());
                saver.add_tensor(scale);
            }
        }
    }
    saver.save(file.get());
    fflush(file.get());
    rewind(file.get());
    return file;
}

static void test_qwen4_mtp_sidecar_contract(const size_t seed) {
    {
        llama_hparams predicate_hparams = {};
        predicate_hparams.n_layer_nextn = 1;
        predicate_hparams.router_layer = 0;
        GGML_ASSERT(!predicate_hparams.has_mtp());
        predicate_hparams.router_layer = -1;
        GGML_ASSERT(predicate_hparams.has_mtp());
    }

    // The target load must ignore the attached draft block entirely. This pins
    // TENSOR_SKIP for both split and optional fused-expert representations.
    {
        file_ptr integrated_file = make_qwen4_mtp_combined(seed);
        GGML_ASSERT(integrated_file != nullptr);
        llama_model_params target_model_params = llama_model_default_params();
        target_model_params.progress_callback = silent_model_load_progress;
        target_model_params.load_mtp = false;
        ggml_backend_dev_t cpu_devices[] = { nullptr };
        target_model_params.devices = cpu_devices;
        llama_model_ptr target_model(llama_model_load_from_file_ptr(
                integrated_file.get(), target_model_params));
        GGML_ASSERT(target_model != nullptr);
        GGML_ASSERT(llama_model_has_mtp(target_model.get()));
        GGML_ASSERT(target_model->layers[1].nextn.eh_proj == nullptr);
        GGML_ASSERT(target_model->layers[1].nextn.hc_head_norm == nullptr);
        GGML_ASSERT(target_model->layers[1].ffn_gate_exps == nullptr);
        GGML_ASSERT(target_model->layers[1].ffn_up_exps == nullptr);
        GGML_ASSERT(target_model->layers[1].ffn_gate_up_exps == nullptr);

        // Ordinary embedding extraction uses the model's advertised wide HC
        // width. It must publish the wide residual rather than overread the
        // collapsed output-head input.
        llama_context_params embd_params = llama_context_default_params();
        embd_params.n_ctx = 4;
        embd_params.n_batch = 4;
        embd_params.n_ubatch = 4;
        embd_params.n_seq_max = 1;
        embd_params.embeddings = true;
        embd_params.n_threads = 1;
        embd_params.n_threads_batch = 1;
        llama_context_ptr embd_ctx(llama_init_from_model(target_model.get(), embd_params));
        GGML_ASSERT(embd_ctx != nullptr);
        llama_token embd_token = 5;
        llama_batch embd_batch = llama_batch_get_one(&embd_token, 1);
        GGML_ASSERT(llama_decode(embd_ctx.get(), embd_batch) == 0);
        llama_synchronize(embd_ctx.get());
        const float * embd = llama_get_embeddings_ith(embd_ctx.get(), 0);
        GGML_ASSERT(embd != nullptr);
        GGML_ASSERT(std::all_of(embd, embd + target_model->hparams.n_embd_out(), [](float value) {
            return std::isfinite(value);
        }));

        file_ptr bogus_file = make_qwen4_mtp_combined(seed, true);
        GGML_ASSERT(bogus_file != nullptr);
        llama_model_ptr bogus_model(llama_model_load_from_file_ptr(
                bogus_file.get(), target_model_params));
        GGML_ASSERT(bogus_model == nullptr);

        file_ptr fused_qkv_file = make_qwen4_mtp_combined(seed, false, true);
        GGML_ASSERT(fused_qkv_file != nullptr);
        llama_model_ptr fused_qkv_model(llama_model_load_from_file_ptr(
                fused_qkv_file.get(), target_model_params));
        GGML_ASSERT(fused_qkv_model != nullptr);
        GGML_ASSERT(fused_qkv_model->layers[1].wqkv == nullptr);
    }

    // Reject unsupported multi-block artifacts during model load, before graph
    // construction can hit an assertion after allocating the draft weights.
    {
        gguf_context_ptr multi_gguf = get_qwen4_mtp_gguf_ctx(2);
        llama_model_params multi_params = llama_model_default_params();
        multi_params.progress_callback = silent_model_load_progress;
        multi_params.load_mtp = true;
        ggml_backend_dev_t cpu_devices[] = { nullptr };
        multi_params.devices = cpu_devices;
        tensor_data_params multi_seed = { seed, 0.01f };
        llama_model_ptr multi_model(llama_model_init_from_user(
                multi_gguf.get(), set_tensor_data, &multi_seed, multi_params));
        GGML_ASSERT(multi_model == nullptr);
    }

    std::vector<float> target_h;
    file_ptr file = make_qwen4_mtp_sidecar(seed, target_h);
    if (!file) {
        printf("Qwen4 MTP sidecar contract test SKIPPED (tmpfile unavailable)\n");
        return;
    }

    llama_model_params model_params = llama_model_default_params();
    model_params.progress_callback = silent_model_load_progress;
    model_params.load_mtp = true;
    ggml_backend_dev_t cpu_devices[] = { nullptr };
    model_params.devices = cpu_devices;

    // A standalone sidecar is not a valid target model. Without load_mtp the
    // absent trunk must fail model load rather than yielding null graph inputs.
    llama_model_params wrong_role_params = model_params;
    wrong_role_params.load_mtp = false;
    llama_model_ptr wrong_role(llama_model_load_from_file_ptr(file.get(), wrong_role_params));
    GGML_ASSERT(wrong_role == nullptr);
    rewind(file.get());

    llama_model_ptr model(llama_model_load_from_file_ptr(file.get(), model_params));
    if (!model) {
        throw std::runtime_error("failed to load synthetic Qwen4 MTP sidecar");
    }
    GGML_ASSERT(model->hparams.n_layer() == 1);
    GGML_ASSERT(model->hparams.n_layer_nextn == 1);
    GGML_ASSERT(llama_model_has_mtp(model.get()));
    GGML_ASSERT(model->hc_head_norm == nullptr);
    GGML_ASSERT(model->layers[0].hc_attn_norm == nullptr);
    GGML_ASSERT(model->layers[1].nextn.eh_proj != nullptr);
    GGML_ASSERT(model->layers[1].nextn.enorm != nullptr);
    GGML_ASSERT(model->layers[1].nextn.hnorm != nullptr);
    GGML_ASSERT(model->layers[1].nextn.hc_head_norm != nullptr);
    GGML_ASSERT(model->layers[1].nextn.hc_head_down != nullptr);
    GGML_ASSERT(model->layers[1].nextn.hc_head_up != nullptr);
    GGML_ASSERT(model->layers[1].index_q_proj == nullptr);
    GGML_ASSERT(model->layers[1].index_k_proj == nullptr);

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    ctx_params.n_ctx = 8;
    ctx_params.n_batch = 8;
    ctx_params.n_ubatch = 8;
    ctx_params.n_seq_max = 2;
    ctx_params.kv_unified = true;
    ctx_params.n_outputs_max = 2;
    ctx_params.n_threads = 1;
    ctx_params.n_threads_batch = 1;

    // A sidecar MTP context has the same linkage contract as native MTP: it
    // points at a target context through ctx_other. Qwen4 nevertheless owns a
    // separate filtered draft cache, so context linkage must not imply shared
    // physical KV cells.
    file_ptr target_file = make_qwen4_mtp_combined(seed);
    GGML_ASSERT(target_file != nullptr);
    llama_model_params target_model_params = llama_model_default_params();
    target_model_params.progress_callback = silent_model_load_progress;
    target_model_params.load_mtp = false;
    target_model_params.devices = cpu_devices;
    llama_model_ptr target_model(llama_model_load_from_file_ptr(
            target_file.get(), target_model_params));
    GGML_ASSERT(target_model != nullptr);

    // A self-contained MTP drafter owns its embedding and output head. Sharing
    // setup must not replace them with the target's tensors merely because the
    // drafter was supplied through -md --spec-type draft-mtp.
    ggml_tensor * self_embd = model->tok_embd;
    ggml_tensor * self_out  = model->output;
    GGML_ASSERT(self_embd != nullptr && self_out != nullptr);
    GGML_ASSERT(self_embd != target_model->tok_embd);
    llama_model_share_tensors(model.get(), target_model.get());
    GGML_ASSERT(model->tok_embd == self_embd);
    GGML_ASSERT(model->output   == self_out);

    uint8_t semantic_digest[32] = {};
    // This synthetic fixture intentionally has no production vocabulary, so
    // semantic identity is unavailable. It must nevertheless traverse the
    // appended MTP layer without calling a target-only layer accessor out of
    // bounds (the real integrated model used to abort here).
    (void) llama_model_semantic_family_digest(
            target_model.get(), semantic_digest);
    llama_context_params target_ctx_params = ctx_params;
    target_ctx_params.ctx_type = LLAMA_CONTEXT_TYPE_DEFAULT;
    llama_context_ptr target_ctx(llama_init_from_model(target_model.get(), target_ctx_params));
    GGML_ASSERT(target_ctx != nullptr);
    ctx_params.ctx_other = target_ctx.get();

    // The official compact sidecar declares that its global embedding and LM
    // head come from the target. It must fail closed on its own, then borrow
    // the exact target tensor objects without allocating duplicate weights.
    std::vector<float> shared_target_h;
    file_ptr shared_file = make_qwen4_mtp_sidecar(
            seed, shared_target_h, nullptr, /* shared_target_tensors = */ true);
    GGML_ASSERT(shared_file != nullptr);
    llama_model_params detached_shared_params = model_params;
    llama_model_ptr detached_shared(llama_model_load_from_file_ptr(
            shared_file.get(), detached_shared_params));
    GGML_ASSERT(detached_shared == nullptr);
    rewind(shared_file.get());

    llama_model_params shared_params = model_params;
    shared_params.model_shared = target_model.get();
    const int64_t target_embd_ne0 = target_model->tok_embd->ne[0];
    target_model->tok_embd->ne[0] = target_embd_ne0 + 1;
    llama_model_ptr mismatched_shared(llama_model_load_from_file_ptr(
            shared_file.get(), shared_params));
    target_model->tok_embd->ne[0] = target_embd_ne0;
    GGML_ASSERT(mismatched_shared == nullptr);
    rewind(shared_file.get());

    llama_model_ptr shared_model(llama_model_load_from_file_ptr(shared_file.get(), shared_params));
    GGML_ASSERT(shared_model != nullptr);
    GGML_ASSERT(shared_model->tok_embd == target_model->tok_embd);
    GGML_ASSERT(shared_model->output   == target_model->output);

    // A tied target has no distinct output tensor/name. Borrow by the model's
    // output role rather than by the sidecar's output.weight spelling.
    rewind(shared_file.get());
    ggml_tensor * target_output = target_model->output;
    target_model->output = target_model->tok_embd;
    llama_model_ptr tied_shared_model(llama_model_load_from_file_ptr(shared_file.get(), shared_params));
    target_model->output = target_output;
    GGML_ASSERT(tied_shared_model != nullptr);
    GGML_ASSERT(tied_shared_model->output == target_model->tok_embd);

    llama_context_ptr shared_ctx(llama_init_from_model(shared_model.get(), ctx_params));
    GGML_ASSERT(shared_ctx != nullptr);
    ggml_cgraph * shared_gf = llama_graph_reserve(shared_ctx.get(), 2, 1, 1);
    GGML_ASSERT(shared_gf != nullptr);
    GGML_ASSERT(ggml_graph_get_tensor(shared_gf, "mtp_h_input") != nullptr);
    GGML_ASSERT(ggml_graph_get_tensor(shared_gf, "result_output") != nullptr);

    // A target-only VBR restore cannot recover the predecessor hidden row for
    // its first suffix batch. That batch must become a bounded recovery
    // boundary: discard stale draft KV, seed the next carry from the verified
    // target output, then resume filling the draft cache on the following
    // batch instead of remaining target-only forever.
    {
        llama_context_params recovery_target_params = target_ctx_params;
        recovery_target_params.n_ctx = 8;
        recovery_target_params.n_batch = 8;
        recovery_target_params.n_ubatch = 8;
        recovery_target_params.n_seq_max = 1;
        recovery_target_params.n_outputs_max = 8;
        llama_context_ptr recovery_target(llama_init_from_model(
                target_model.get(), recovery_target_params));
        GGML_ASSERT(recovery_target != nullptr);

        llama_context_params recovery_draft_params = ctx_params;
        recovery_draft_params.n_seq_max = 1;
        recovery_draft_params.n_outputs_max = 1;
        recovery_draft_params.ctx_other = recovery_target.get();
        llama_context_ptr recovery_draft(llama_init_from_model(
                shared_model.get(), recovery_draft_params));
        GGML_ASSERT(recovery_draft != nullptr);

        common_params_speculative recovery_params;
        recovery_params.types = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
        recovery_params.draft.ctx_tgt = recovery_target.get();
        recovery_params.draft.ctx_dft = recovery_draft.get();
        recovery_params.draft.backend_sampling = false;
        common_speculative_ptr recovery_spec(
            common_speculative_init(recovery_params, 1));
        GGML_ASSERT(recovery_spec != nullptr);

        auto decode_target = [&](llama_token token, llama_pos pos) {
            llama_batch target_batch = llama_batch_init(1, 0, 1);
            common_batch_add(target_batch, token, pos, { 0 }, true);
            GGML_ASSERT(llama_decode(recovery_target.get(), target_batch) == 0);
            llama_synchronize(recovery_target.get());
            GGML_ASSERT(common_speculative_process(
                recovery_spec.get(), target_batch));
            llama_batch_free(target_batch);
        };

        decode_target(5, 0);
        decode_target(6, 1);
        GGML_ASSERT(llama_memory_seq_pos_max(
            llama_get_memory(recovery_draft.get()), 0) == 1);

        common_speculative_sequence_transition(
            recovery_spec.get(), 0,
            common_speculative_sequence_event::target_restored_without_draft);
        std::vector<uint8_t> recovered_carry;
        GGML_ASSERT(!common_speculative_get_state(
            recovery_spec.get(), 0, recovered_carry));

        decode_target(7, 2);
        GGML_ASSERT(llama_memory_seq_pos_max(
            llama_get_memory(recovery_draft.get()), 0) < 0);
        GGML_ASSERT(common_speculative_get_state(
            recovery_spec.get(), 0, recovered_carry));
        const float * verified_h = llama_get_embeddings_nextn_ith(
            recovery_target.get(), 0);
        constexpr size_t carry_header_size = 3*sizeof(uint32_t);
        GGML_ASSERT(verified_h != nullptr);
        GGML_ASSERT(recovered_carry.size() == carry_header_size +
            target_h.size()*sizeof(float));
        GGML_ASSERT(std::memcmp(
            recovered_carry.data() + carry_header_size, verified_h,
            target_h.size()*sizeof(float)) == 0);

        decode_target(8, 3);
        GGML_ASSERT(llama_memory_seq_pos_max(
            llama_get_memory(recovery_draft.get()), 0) == 3);
    }

    llama_context_ptr ctx(llama_init_from_model(model.get(), ctx_params));
    if (!ctx) {
        throw std::runtime_error("failed to create synthetic Qwen4 MTP context");
    }
    GGML_ASSERT(dynamic_cast<llama_memory_hybrid_idx *>(llama_get_memory(ctx.get())) == nullptr);
    GGML_ASSERT(llama_get_ctx_other(ctx.get()) == target_ctx.get());
    GGML_ASSERT(!llama_memory_has_shared_cells(llama_get_memory(ctx.get())));
    GGML_ASSERT(llama_n_ctx(ctx.get()) >= 8);
    GGML_ASSERT(llama_n_ctx_seq(ctx.get()) == llama_n_ctx(ctx.get()));

    llama_set_embeddings_nextn(ctx.get(), true, true);
    ggml_cgraph * gf = llama_graph_reserve(ctx.get(), 2, 1, 1);
    GGML_ASSERT(gf != nullptr);
    GGML_ASSERT(ggml_graph_get_tensor(gf, "mtp_h_input") != nullptr);
    ggml_tensor * eh_proj = ggml_graph_get_tensor(gf, "mtp_eh_proj-1");
    GGML_ASSERT(eh_proj != nullptr);
    ggml_tensor * eh_concat = nullptr;
    std::vector<ggml_tensor *> pending = { eh_proj };
    while (!pending.empty() && eh_concat == nullptr) {
        ggml_tensor * node = pending.back();
        pending.pop_back();
        if (node->op == GGML_OP_CONCAT) {
            eh_concat = node;
            break;
        }
        for (ggml_tensor * src : node->src) {
            if (src != nullptr) {
                pending.push_back(src);
            }
        }
    }
    GGML_ASSERT(eh_concat != nullptr);
    GGML_ASSERT(strcmp(ggml_get_name(eh_concat->src[0]), "mtp_enorm-1") == 0);
    GGML_ASSERT(strcmp(ggml_get_name(eh_concat->src[1]), "mtp_hnorm-1") == 0);
    GGML_ASSERT(ggml_graph_get_tensor(gf, "mtp_hc_attn_pre-1") != nullptr);
    GGML_ASSERT(ggml_graph_get_tensor(gf, "mtp_hc_head") != nullptr);
    GGML_ASSERT(ggml_graph_get_tensor(gf, "indexer_k_raw-1") == nullptr);
    GGML_ASSERT(ggml_graph_get_tensor(gf, "result_output") != nullptr);
    ggml_tensor * draft_h_graph = ggml_graph_get_tensor(gf, "h_nextn");
    GGML_ASSERT(draft_h_graph != nullptr);
    GGML_ASSERT(draft_h_graph->ne[0] == model->hparams.n_embd_out());
    GGML_ASSERT(draft_h_graph->ne[1] == 1);

    // Feed the exact target-published HC state together with one proposed token
    // for each logical sequence. This exercises both token and hidden inputs,
    // multi-slot unified draft KV, the one-layer graph, and chained t_h_nextn
    // publication.
    llama_batch batch = llama_batch_init(2, (int32_t) target_h.size(), 1);
    batch.token = (llama_token *) malloc(2 * sizeof(llama_token));
    GGML_ASSERT(batch.token != nullptr);
    batch.n_tokens = 2;
    batch.token[0] = 8;
    batch.token[1] = 9;
    memcpy(batch.embd, target_h.data(), target_h.size() * sizeof(float));
    memcpy(batch.embd + target_h.size(), target_h.data(), target_h.size() * sizeof(float));
    batch.pos[0] = 0;
    batch.pos[1] = 0;
    batch.n_seq_id[0] = 1;
    batch.n_seq_id[1] = 1;
    batch.seq_id[0][0] = 0;
    batch.seq_id[1][0] = 1;
    batch.logits[0] = 1;
    batch.logits[1] = 1;
    GGML_ASSERT(llama_decode(ctx.get(), batch) == 0);
    llama_synchronize(ctx.get());

    for (int32_t out = 0; out < 2; ++out) {
        const float * logits = llama_get_logits_ith(ctx.get(), out);
        GGML_ASSERT(logits != nullptr);
        for (int32_t i = 0; i < llama_vocab_n_tokens(llama_model_get_vocab(model.get())); ++i) {
            GGML_ASSERT(std::isfinite(logits[i]));
        }
        const float * next_h = llama_get_embeddings_nextn_ith(ctx.get(), out);
        GGML_ASSERT(next_h != nullptr);
        for (size_t i = 0; i < target_h.size(); ++i) {
            GGML_ASSERT(std::isfinite(next_h[i]));
        }
    }
    llama_batch_free(batch);

    // The three NextN input tensors are mandatory. A missing hidden-state norm
    // must fail load rather than silently build a graph with an absent operand.
    std::vector<float> ignored_h;
    file_ptr incomplete = make_qwen4_mtp_sidecar(seed, ignored_h, "blk.1.nextn.hnorm.weight");
    GGML_ASSERT(incomplete != nullptr);
    llama_model_ptr incomplete_model(llama_model_load_from_file_ptr(incomplete.get(), model_params));
    GGML_ASSERT(incomplete_model == nullptr);

    file_ptr incomplete_mixer = make_qwen4_mtp_sidecar(
            seed, ignored_h, "blk.1.nextn.hc_head_norm.weight");
    GGML_ASSERT(incomplete_mixer != nullptr);
    llama_model_ptr incomplete_mixer_model(
            llama_model_load_from_file_ptr(incomplete_mixer.get(), model_params));
    GGML_ASSERT(incomplete_mixer_model == nullptr);

    printf("Qwen4 MTP standalone sidecar/target handoff contract test PASSED\n");
}

static std::vector<float> get_logits(
        llama_model * model, llama_context * lctx, const std::vector<llama_token> & tokens, bool encode) {
    const uint32_t n_vocab  = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const uint32_t n_ctx    = llama_n_ctx(lctx);
    const uint32_t n_tokens = tokens.size();
    common_batch batch(lctx);
    GGML_ASSERT(n_tokens <= n_ctx);
    for (uint32_t pos = 0; pos < n_tokens; pos++) {
        batch.add(tokens[pos], pos, 0, true);
    }
    if (encode) {
        if (llama_process(lctx, LLAMA_PROCESS_TYPE_ENCODE, batch.get())) {
            throw std::runtime_error("failed to encode batch");
        }
    }
    if (llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
        throw std::runtime_error("failed to decode batch");
    }

    std::vector<float> ret;
    ret.reserve(n_tokens*n_vocab);
    for (uint32_t i = 0; i < n_tokens; i++) {
        const float * logits_ith = llama_get_logits_ith(lctx, i);
        for (uint32_t j = 0; j < n_vocab; j++) {
            ret.push_back(logits_ith[j]);
        }
    }
    return ret;
}

// entries [n/4, n/2) are embd rows, decoded either as token/embd/token chunks or as one mixed batch
// returns the llama_process() error code
static int32_t get_logits_mixed(
        llama_model * model, llama_context * lctx, const std::vector<llama_token> & tokens, const std::vector<float> & embd, bool mixed,
        std::vector<float> & ret) {
    const uint32_t n_vocab  = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const uint32_t n_embd   = llama_model_n_embd_inp(model);
    const uint32_t n_tokens = tokens.size();
    const uint32_t i_embd_0 = n_tokens/4;
    const uint32_t i_embd_1 = n_tokens/2;

    const std::vector<uint32_t> bounds = mixed
        ? std::vector<uint32_t>{0, n_tokens}
        : std::vector<uint32_t>{0, i_embd_0, i_embd_1, n_tokens};

    llama_memory_clear(llama_get_memory(lctx), true);
    llama_batch_ext_ptr batch(llama_batch_ext_init(lctx));

    ret.clear();
    ret.reserve(n_tokens*n_vocab);
    for (size_t c = 0; c + 1 < bounds.size(); c++) {
        llama_batch_ext_clear(batch.get());
        for (uint32_t i = bounds[c]; i < bounds[c + 1]; i++) {
            const bool is_embd = i >= i_embd_0 && i < i_embd_1;
            const int32_t idx = is_embd
                ? llama_batch_ext_add_embd(batch.get(), 0, { embd.data() + (size_t) (i - i_embd_0)*n_embd, 1, n_embd })
                : llama_batch_ext_add_token(batch.get(), 0, tokens[i]);
            GGML_ASSERT(idx >= 0);
            const llama_pos pos[4] = { (llama_pos) i, (llama_pos) i, (llama_pos) i, 0 };
            llama_batch_ext_set_pos(batch.get(), idx, pos);
            llama_batch_ext_set_output_logits(batch.get(), idx, true);
        }
        const int32_t err = llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (err != 0) {
            return err;
        }
        for (uint32_t i = 0; i < bounds[c + 1] - bounds[c]; i++) {
            const float * logits_ith = llama_get_logits_ith(lctx, i);
            ret.insert(ret.end(), logits_ith, logits_ith + n_vocab);
        }
    }
    return 0;
}

static bool check_causal_attn_toggle(
        llama_model * model, llama_context * lctx, const std::vector<llama_token> & tokens) {
    const uint32_t n_vocab  = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const uint32_t n_past   = tokens.size();
    const uint32_t n_ubatch = llama_n_ubatch(lctx);

    GGML_ASSERT(n_past + n_ubatch/2 + n_ubatch <= llama_n_ctx(lctx));

    llama_set_causal_attn(lctx, false);

    common_batch batch(lctx);

    bool ok = true;
    uint32_t pos = n_past;
    for (const uint32_t n_tokens : { n_ubatch/2, n_ubatch }) {
        batch.clear();
        for (uint32_t i = 0; i < n_tokens; i++) {
            batch.add(tokens[i], pos++, 0, true);
        }

        const int32_t rc = llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (rc != 0) {
            LOG_ERR("%s: n_tokens=%u: llama_process returned %d\n", __func__, n_tokens, rc);
            ok = false;
            break;
        }

        const float * logits = llama_get_logits_ith(lctx, n_tokens - 1);
        if (logits == nullptr) {
            LOG_ERR("%s: n_tokens=%u: no logits\n", __func__, n_tokens);
            ok = false;
            break;
        }
        for (uint32_t j = 0; j < n_vocab; j++) {
            if (std::isnan(logits[j])) {
                LOG_ERR("%s: n_tokens=%u: nan logit\n", __func__, n_tokens);
                ok = false;
                break;
            }
        }
    }

    return ok;
}

static bool moe_mandatory(const llm_arch arch) {
    switch (arch) {
        case LLM_ARCH_LLAMA4:
        case LLM_ARCH_COHERE2MOE:
        case LLM_ARCH_GROK:
        case LLM_ARCH_QWEN2MOE:
        case LLM_ARCH_QWEN3MOE:
        case LLM_ARCH_QWEN3NEXT:
        case LLM_ARCH_QWEN3VLMOE:
        case LLM_ARCH_QWEN35MOE:
        case LLM_ARCH_QWEN4EXP:
        case LLM_ARCH_PHIMOE:
        case LLM_ARCH_DBRX:
        case LLM_ARCH_OLMOE:
        case LLM_ARCH_ARCTIC:
        case LLM_ARCH_DEEPSEEK:
        case LLM_ARCH_DEEPSEEK2:
        case LLM_ARCH_DEEPSEEK32:
        case LLM_ARCH_DOTS3NOTE:
        case LLM_ARCH_DEEPSEEK4:
        case LLM_ARCH_DEEPSEEK41:
        case LLM_ARCH_GLM4_MOE:
        case LLM_ARCH_GLM_DSA:
        case LLM_ARCH_EXAONE_MOE:
        case LLM_ARCH_BAILINGMOE:
        case LLM_ARCH_BAILINGMOE2:
        case LLM_ARCH_BAILINGMOE3:
        case LLM_ARCH_DOTS1:
        case LLM_ARCH_AFMOE:
        case LLM_ARCH_ERNIE4_5:
        case LLM_ARCH_ERNIE4_5_MOE:
        case LLM_ARCH_HUNYUAN_MOE:
        case LLM_ARCH_HY_V3:
        case LLM_ARCH_HY_V4:
        case LLM_ARCH_OPENAI_MOE:
        case LLM_ARCH_LFM2MOE:
        case LLM_ARCH_SMALLTHINKER:
        case LLM_ARCH_LLADA_MOE:
        case LLM_ARCH_GROVEMOE:
        case LLM_ARCH_MINIMAX_01:
        case LLM_ARCH_MINIMAX_M2:
        case LLM_ARCH_MINIMAX_M3:
        case LLM_ARCH_RND1:
        case LLM_ARCH_PADDLEOCR:
        case LLM_ARCH_MIMO2:
        case LLM_ARCH_KIMI_LINEAR:
        case LLM_ARCH_KIMI_K3:
        case LLM_ARCH_GLM5_NEXT:
        case LLM_ARCH_STEP35:
        case LLM_ARCH_MISTRAL4:
        case LLM_ARCH_NEMOCHONK:
        case LLM_ARCH_MELLUM:
        case LLM_ARCH_LAGUNA:
        case LLM_ARCH_MAPLE:
            return true;
        default:
            return false;
    }
}

static bool moe_implemented(const llm_arch arch) {
    if (moe_mandatory(arch)) {
        return true;
    }
    switch (arch) {
        case LLM_ARCH_LLAMA:
        case LLM_ARCH_REFACT:
        case LLM_ARCH_MINICPM:
        case LLM_ARCH_GRANITE:
        case LLM_ARCH_GRANITE_MOE:
        case LLM_ARCH_MISTRAL3:
        case LLM_ARCH_LLAMA_EMBED:
        case LLM_ARCH_K2_HORIZON:
            return true;
        default:
            return false;
    }
}

static bool arch_supported(const llm_arch arch) {
    if (arch == LLM_ARCH_CLIP || arch == LLM_ARCH_GPTJ || arch == LLM_ARCH_UNKNOWN) {
        return false; // These models don't have usable implementations.
    }
    if (arch == LLM_ARCH_CHAMELEON) {
        return false; // Only half-implemented and to be removed in the future.
    }
    if (arch == LLM_ARCH_WAVTOKENIZER_DEC) {
        return false; // FIXME CUDA backend crashes.
    }
    if (arch == LLM_ARCH_GEMMA4 || arch == LLM_ARCH_GEMMA4_ASSISTANT) {
        return false; // FIXME @ngxson
    }
    if (arch == LLM_ARCH_GRANITE_SWITCH) {
        return false; // FIXME adapter fixture
    }
    if (arch == LLM_ARCH_LLAMA_EMBED || arch == LLM_ARCH_GEMMA_EMBEDDING || arch == LLM_ARCH_GEMMA_EMBEDDING2 || arch == LLM_ARCH_T5ENCODER) {
        return false; // FIXME Embedding (?) models produce inconsistent results.
    }
    if (arch == LLM_ARCH_RWKV6 || arch == LLM_ARCH_RWKV6QWEN2 || arch == LLM_ARCH_RWKV7 || arch == LLM_ARCH_ARWKV7) {
        return false; // FIXME RWKV models hang indefinitely.
    }
    if (arch == LLM_ARCH_BERT || arch == LLM_ARCH_MODERN_BERT || arch == LLM_ARCH_NOMIC_BERT || arch == LLM_ARCH_NOMIC_BERT_MOE ||
            arch == LLM_ARCH_NEO_BERT || arch == LLM_ARCH_JINA_BERT_V2 || arch == LLM_ARCH_JINA_BERT_V3 || arch == LLM_ARCH_EUROBERT) {
        return false; // TODO vocab
    }
    if (arch == LLM_ARCH_PLM) {
        return false; // TODO tensor shapes
    }
    if (arch == LLM_ARCH_CLEF) {
        return false; // TODO decision head tensors
    }
    if (arch == LLM_ARCH_DEEPSEEK2OCR) {
        return false;
    }
    // FIXME: these hit scheduler/view-backed-output issues with WebGPU on CI.
#ifdef GGML_USE_WEBGPU
    if (arch == LLM_ARCH_DEEPSEEK32 || arch == LLM_ARCH_GLM_DSA || arch == LLM_ARCH_DOTS3NOTE || arch == LLM_ARCH_QWEN4EXP ||
            arch == LLM_ARCH_HY_V4) {
        return false;
    }
#endif // GGML_USE_WEBGPU

    // FIXME: jamba produces incorrect output (~0.55 NMSE vs CPU) on the HIP
    // backend on RDNA3.5 (gfx1151); the SSM kernels need investigation.
#ifdef GGML_USE_HIP
    if (arch == LLM_ARCH_JAMBA) {
        return false;
    }
#endif // GGML_USE_HIP

    return true;
}

// Archs whose graphs the meta (tensor-parallel) split planner cannot split yet.
// These pass on single devices and are skipped ONLY for SPLIT_MODE_TENSOR.
static bool arch_tensor_split_supported(const llm_arch arch) {
    if (llm_arch_is_diffusion(arch)) {
        // diffusion graphs reshape a permuted tensor (ggml-backend-meta.cpp
        // handle_reshape asserts); verified dream + llada, family-wide skip
        return false;
    }
    if (arch == LLM_ARCH_DFLASH_DRAFT || arch == LLM_ARCH_GEMMA4_DFLASH_DRAFT) {
        // drafters are never tensor-split in production — TP spec-decode pins the
        // drafter to a single device (--spec-draft-device); same permuted-reshape
        // limitation as the diffusion family when forced onto the meta device
        return false;
    }
    return true;
}

static int save_models(const std::string & arch_filter, const size_t seed, const float stdev, const int verbosity, const std::string & dir) {
    struct user_data_t {
        struct {
            ggml_log_callback callback;
            void * user_data;
        } log_old;

        int verbosity;

        user_data_t(int verbosity) : verbosity(verbosity) {
            llama_log_get(&log_old.callback, &log_old.user_data);
        }
    };
    user_data_t ud(verbosity);

    llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
        const user_data_t * ud = (const user_data_t *) user_data;
        int verbosity = common_log_get_verbosity(level);
        if (verbosity <= ud->verbosity) {
            ud->log_old.callback(level, text, ud->log_old.user_data);
        }
    }, &ud);

    for (const llm_arch & arch : llm_arch_all()) {
        if (arch == LLM_ARCH_UNKNOWN) {
            continue;
        }
        if (!arch_matches(arch_filter, arch)) {
            continue;
        }
        if (arch == LLM_ARCH_GEMMA4 || arch == LLM_ARCH_GEMMA4_ASSISTANT) {
            continue; // FIXME: ISWA KV cache initialization needs more fixture params
        }
        if (arch == LLM_ARCH_EAGLE3 || arch == LLM_ARCH_DFLASH) {
            continue;
        }
        for (bool moe : {false, true}) {
            if (moe && !moe_implemented(arch)) {
                continue;
            }
            if (!moe && moe_mandatory(arch)) {
                continue;
            }
            if (!llama_model_saver_supports_arch(arch) || !arch_supported(arch)) {
                LOG_INF("%s: %s model (%s) is unsupported, skipping\n", __func__, llm_arch_name(arch), moe ? "MoE" : "dense");
                continue;
            }
            gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, moe);
            auto model_and_ctx = get_model_and_ctx(gguf_ctx.get(), nullptr, seed, {}, LLAMA_SPLIT_MODE_LAYER, false, nullptr, nullptr, stdev);
            const std::string path = dir + "/" + llm_arch_name(arch) + (moe ? "-moe.gguf" : "-dense.gguf");
            LOG_INF("%s: Saving %s model (%s) to %s...\n", __func__, llm_arch_name(arch), moe ? "MoE" : "dense", path.c_str());
            llama_model_saver saver(model_and_ctx.first.get());
            saver.add_kv_from_model();
            saver.add_tensors_from_model();
            if (!gguf_write_to_file(saver.gguf_ctx, path.c_str(), false)) {
                llama_log_set(ud.log_old.callback, ud.log_old.user_data);
                return 1;
            }
        }
    }
    llama_log_set(ud.log_old.callback, ud.log_old.user_data);
    return 0;
}

static int test_backends(const std::string & arch_filter, const size_t seed, const float stdev, const int verbosity, const char * target_backend) {
    struct user_data_t {
        struct {
            ggml_log_callback callback;
            void * user_data;
        } log_old;

        int verbosity;

        user_data_t(int verbosity) : verbosity(verbosity) {
            llama_log_get(&log_old.callback, &log_old.user_data);
        }
    };
    user_data_t ud(verbosity);

    llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
        const user_data_t * ud = (const user_data_t *) user_data;
        int verbosity = common_log_get_verbosity(level);
        if (verbosity <= ud->verbosity) {
            ud->log_old.callback(level, text, ud->log_old.user_data);
        }
    }, &ud);

    const std::vector<llama_token> tokens = get_tokens(128, 128, seed);

    struct device_config {
        std::vector<ggml_backend_dev_t> devs;
        std::string                     label;
        llama_split_mode                split_mode;
        bool                            host_experts; // keep the experts in host memory, see host_experts_test

        device_config(std::vector<ggml_backend_dev_t> devs, std::string name, llama_split_mode split_mode, bool host_experts = false)
            : devs(std::move(devs)), label(std::move(name)), split_mode(split_mode), host_experts(host_experts) {}
    };

    const llama_model_tensor_buft_override host_experts_overrides[] = {
        { LLM_FFN_EXPS_REGEX, ggml_backend_cpu_buffer_type() },
        { nullptr, nullptr },
    };

    std::vector<device_config> dev_configs;
    size_t max_device_label_length = 4;
    {
        std::vector<ggml_backend_dev_t> devices_meta;
        {
            const size_t device_count = ggml_backend_dev_count();
            for (size_t i = 0; i < device_count; i++) {
                ggml_backend_dev_t dev = ggml_backend_dev_get(i);
                if (target_backend != nullptr && strcmp(target_backend, ggml_backend_dev_name(dev)) != 0) {
                    continue;
                }
                dev_configs.emplace_back(std::vector<ggml_backend_dev_t>{dev}, ggml_backend_dev_description(dev), LLAMA_SPLIT_MODE_LAYER);
                max_device_label_length = std::max(max_device_label_length, dev_configs.back().label.length());

                // cpu-based devices cannot be used in tensor split mode
                if (ggml_backend_dev_buffer_type(dev) != ggml_backend_cpu_buffer_type()) {
                    devices_meta.push_back(dev);
                }
            }
        }

        if (target_backend == nullptr) {
            dev_configs.emplace_back(devices_meta, "Meta", LLAMA_SPLIT_MODE_TENSOR);
        }

        // the ops that use the experts are offloaded to the first device and the scheduler copies the used experts
        if (!devices_meta.empty()) {
            dev_configs.emplace_back(devices_meta, "Host experts", LLAMA_SPLIT_MODE_LAYER, true);
            max_device_label_length = std::max(max_device_label_length, dev_configs.back().label.length());
        }
    }

    size_t max_arch_name_length = 0;
    for (const llm_arch & arch : llm_arch_all()) {
        max_arch_name_length = std::max(max_arch_name_length, strlen(llm_arch_name(arch)));
    }

    const std::string template_header  = std::string("|%" + std::to_string(max_arch_name_length) + "s|%") + std::to_string(max_device_label_length) + "s|%6s|%15s|%9s|%15s|\n";
    const std::string template_row_cfg = std::string("|%" + std::to_string(max_arch_name_length) + "s|%") + std::to_string(max_device_label_length) + "s|%6s|";
    const std::string template_row_res = "%15s %10s|%20s|%15s %10s|\n";

    bool all_ok = true;
    size_t n_tests = 0;
    size_t n_failed = 0;
    common_log_flush(common_log_main());
    LOG(template_header.c_str(), "Model arch.", "Device", "Config", "NMSE vs. CPU", "Roundtrip", "Mixed batch");
    LOG("|");
    for (size_t i = 0; i < max_arch_name_length; i++) {
        LOG("-");
    }
    LOG("|");
    for (size_t i = 0; i < max_device_label_length; i++) {
        LOG("-");
    }
    LOG("|------|---------------|---------|---------------|\n");
    for (const llm_arch & arch : llm_arch_all()) {
        if (arch == LLM_ARCH_UNKNOWN) {
            continue;
        }
        if (!arch_matches(arch_filter, arch)) {
            continue;
        }
        if (arch == LLM_ARCH_GEMMA4 || arch == LLM_ARCH_GEMMA4_ASSISTANT) {
            continue; // FIXME: ISWA KV cache initialization needs more fixture params
        }
        if (arch == LLM_ARCH_EAGLE3 || arch == LLM_ARCH_DFLASH) {
            continue;
        }

        const bool encode = arch == LLM_ARCH_T5 || arch == LLM_ARCH_DREAM || arch == LLM_ARCH_LLADA || arch == LLM_ARCH_LLADA_MOE || arch == LLM_ARCH_RND1;
        for (bool moe : {false, true}) {
            if (moe && !moe_implemented(arch)) {
                continue;
            }
            if (!moe && moe_mandatory(arch)) {
                continue;
            }
            const std::string config_name = moe ? "MoE" : "Dense";
            gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, moe);
            if (arch == LLM_ARCH_BAILINGMOE3) {
                GGML_ASSERT(gguf_remove_key(gguf_ctx.get(), "bailingmoe3.kda.safe_gate") >= 0);
            }
            std::pair<llama_model_ptr, llama_context_ptr> model_and_ctx_cpu;
            std::vector<float> logits_cpu;
            for (device_config & dc : dev_configs) {
                if (dc.host_experts && (!moe || !host_experts_test(arch))) {
                    continue;
                }
                const llama_model_tensor_buft_override * overrides = dc.host_experts ? host_experts_overrides : nullptr;

                // print test config first; should anything fail during model loading or inference, at least we know which test case caused it
                LOG(template_row_cfg.c_str(), llm_arch_name(arch), dc.label.c_str(), config_name.c_str());
                fflush(stdout);

                std::pair<llama_model_ptr, llama_context_ptr> model_and_ctx_dev;
                std::vector<float> logits_dev;
                std::string status_nmse      = "\033[1;33mSKIP\033[0m";
                std::string status_roundtrip = "\033[1;33mSKIP\033[0m";
                std::string status_mixed     = "\033[1;33mSKIP\033[0m";
                char nmse_str[12] = {0};
                char mixed_str[12] = {0};
                bool test_executed = false;
                bool test_ok = true;
                bool skip = !arch_supported(arch) || (dc.split_mode == LLAMA_SPLIT_MODE_TENSOR &&
                        (dc.devs.empty() || !arch_tensor_split_supported(arch)));
                if (!skip) {
                    if (logits_cpu.empty()) {
                        model_and_ctx_cpu = get_model_and_ctx(gguf_ctx.get(), nullptr, seed, {}, LLAMA_SPLIT_MODE_LAYER, encode, nullptr, nullptr, stdev);
                        assert(model_and_ctx_cpu.first->supports_classic_vbr() ==
                               (arch == LLM_ARCH_BAILINGMOE3));
                        if (arch == LLM_ARCH_BAILINGMOE3) {
                            assert(!model_and_ctx_cpu.first->supports_turbo_vbr());
                        }
                        if (arch == LLM_ARCH_QWEN4EXP) {
                            assert(model_and_ctx_cpu.first->supports_turbo_vbr());
                        }
                        if (arch == LLM_ARCH_MINIMAX_M3 || arch == LLM_ARCH_GLM_DSA ||
                                arch == LLM_ARCH_DEEPSEEK32 || arch == LLM_ARCH_DOTS3NOTE) {
                            assert(!model_and_ctx_cpu.first->supports_turbo_vbr());
                        }
                        logits_cpu = get_logits(model_and_ctx_cpu.first.get(), model_and_ctx_cpu.second.get(), tokens, encode);
                    }
                    if (dc.split_mode != LLAMA_SPLIT_MODE_TENSOR || llm_arch_supports_sm_tensor(arch)) {
                        model_and_ctx_dev = get_model_and_ctx(gguf_ctx.get(), nullptr, seed, dc.devs, dc.split_mode, encode, nullptr, nullptr, stdev, overrides);
                        if (dc.split_mode == LLAMA_SPLIT_MODE_TENSOR &&
                            (arch == LLM_ARCH_QWEN3NEXT || arch == LLM_ARCH_QWEN35 ||
                             arch == LLM_ARCH_QWEN35MOE || arch == LLM_ARCH_QWEN4EXP)) {
                            const auto live = llama_get_live_memory_breakdown(
                                model_and_ctx_dev.second.get());
                            std::vector<ggml_backend_dev_t> state_devices;
                            for (const auto & [buft, row] : live) {
                                const size_t bytes = row.attention + row.recurrent +
                                    row.recurrent_rollback + row.rolling_window_tape;
                                if (bytes == 0 || ggml_backend_buft_is_host(buft)) {
                                    continue;
                                }
                                GGML_ASSERT(!ggml_backend_buft_is_meta(buft));
                                const ggml_backend_dev_t device =
                                    ggml_backend_buft_get_device(buft);
                                GGML_ASSERT(device != nullptr);
                                if (std::find(state_devices.begin(), state_devices.end(), device) ==
                                    state_devices.end()) {
                                    state_devices.push_back(device);
                                }
                            }
                            GGML_ASSERT(!state_devices.empty());
                            // The fixture has two KV heads, so only a two-device split is
                            // guaranteed to give every child a nonzero state shard.
                            if (dc.devs.size() == 2) {
                                GGML_ASSERT(state_devices.size() == dc.devs.size());
                                for (ggml_backend_dev_t device : dc.devs) {
                                    GGML_ASSERT(std::find(
                                        state_devices.begin(), state_devices.end(), device) !=
                                        state_devices.end());
                                }
                            }
                            const auto total = llama_get_memory_breakdown(
                                model_and_ctx_dev.second.get());
                            std::vector<ggml_backend_dev_t> compute_devices;
                            for (const auto & [buft, row] : total) {
                                if (row.compute == 0 || ggml_backend_buft_is_host(buft)) {
                                    continue;
                                }
                                GGML_ASSERT(!ggml_backend_buft_is_meta(buft));
                                const ggml_backend_dev_t device =
                                    ggml_backend_buft_get_device(buft);
                                GGML_ASSERT(device != nullptr);
                                if (std::find(compute_devices.begin(), compute_devices.end(), device) ==
                                    compute_devices.end()) {
                                    compute_devices.push_back(device);
                                }
                            }
                            GGML_ASSERT(compute_devices.size() == dc.devs.size());
                            for (ggml_backend_dev_t device : dc.devs) {
                                GGML_ASSERT(std::find(
                                    compute_devices.begin(), compute_devices.end(), device) !=
                                    compute_devices.end());
                            }

                            // Dry estimates, like live accounting, must charge the mirrored
                            // Meta workspace to every physical child. The fitter folds these
                            // rows into the target's balanced-equivalent budget.
                            if (arch == LLM_ARCH_QWEN35 && dc.devs.size() > 1) {
                                llama_model_params estimate_model_params = llama_model_default_params();
                                estimate_model_params.progress_callback = silent_model_load_progress;
                                estimate_model_params.no_alloc = true;
                                estimate_model_params.load_mode = LLAMA_LOAD_MODE_NONE;
                                estimate_model_params.split_mode = LLAMA_SPLIT_MODE_TENSOR;
                                std::vector<ggml_backend_dev_t> estimate_devices = dc.devs;
                                estimate_devices.push_back(nullptr);
                                estimate_model_params.devices = estimate_devices.data();
                                tensor_data_params estimate_seed = { seed, stdev };
                                llama_model_ptr estimate_model(llama_model_init_from_user(
                                    gguf_ctx.get(), set_tensor_data, &estimate_seed,
                                    estimate_model_params));
                                GGML_ASSERT(estimate_model != nullptr);
                                llama_context_params estimate_ctx_params = llama_context_default_params();
                                estimate_ctx_params.n_ctx = 256;
                                estimate_ctx_params.n_batch = 64;
                                estimate_ctx_params.n_ubatch = 64;
                                llama_context_ptr estimate_ctx(llama_init_from_model(
                                    estimate_model.get(), estimate_ctx_params));
                                GGML_ASSERT(estimate_ctx != nullptr);
                                std::vector<ggml_backend_dev_t> unmatched_compute = dc.devs;
                                for (const auto & [buft, row] :
                                        llama_get_memory_breakdown(estimate_ctx.get())) {
                                    if (row.compute == 0 || ggml_backend_buft_is_host(buft)) {
                                        continue;
                                    }
                                    GGML_ASSERT(!ggml_backend_buft_is_meta(buft));
                                    const auto device = ggml_backend_buft_get_device(buft);
                                    const auto it = std::find(
                                        unmatched_compute.begin(), unmatched_compute.end(), device);
                                    GGML_ASSERT(it != unmatched_compute.end());
                                    unmatched_compute.erase(it);
                                }
                                GGML_ASSERT(unmatched_compute.empty());
                            }

                            // Pool discovery has a separate physical-backend contract from
                            // memory accounting. Exercise it on one representative hybrid
                            // architecture when exactly two VMM-capable devices are present.
                            const bool supports_vbr_vmm = devices_support_vbr_vmm(dc.devs);
                            if (arch == LLM_ARCH_QWEN35 && dc.devs.size() == 2 &&
                                supports_vbr_vmm) {
                                llama_context_params vbr_params = llama_context_default_params();
                                vbr_params.n_ctx = 256;
                                vbr_params.n_batch = 64;
                                vbr_params.n_ubatch = 64;
                                vbr_params.n_threads = 4;
                                vbr_params.n_threads_batch = 4;
                                vbr_params.kv_unified = true;
                                vbr_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
                                vbr_params.vbr_dynamic = true;
                                vbr_params.vbr_budget_explicit = true;
                                vbr_params.vbr_vram_budget_bytes = 64ull * 1024 * 1024;
                                llama_context_ptr vbr_ctx(llama_init_from_model(
                                    model_and_ctx_dev.first.get(), vbr_params));
                                GGML_ASSERT(vbr_ctx != nullptr);

                                std::vector<vbr_explicit_capture_runtime_pool> pools;
                                uint32_t attention_children = 0;
                                GGML_ASSERT(vbr_explicit_capture_runtime_pools(
                                    *llama_get_memory(vbr_ctx.get()), pools, attention_children));
                                GGML_ASSERT(attention_children == 1);
                                GGML_ASSERT(pools.size() == dc.devs.size());
                                std::vector<ggml_backend_dev_t> unmatched = dc.devs;
                                for (const auto & pool : pools) {
                                    GGML_ASSERT(pool.backend != nullptr);
                                    GGML_ASSERT(pool.backend_device ==
                                                ggml_backend_get_device(pool.backend));
                                    const auto it = std::find(
                                        unmatched.begin(), unmatched.end(), pool.backend_device);
                                    GGML_ASSERT(it != unmatched.end());
                                    unmatched.erase(it);
                                }
                                GGML_ASSERT(unmatched.empty());
                            }
                        }
                        test_executed = true;
                        logits_dev = get_logits(model_and_ctx_dev.first.get(), model_and_ctx_dev.second.get(), tokens, encode);
                        const double nmse_val = nmse(logits_cpu, logits_dev);
                        snprintf(nmse_str, sizeof(nmse_str), "(%.2e)", nmse_val);
                        status_nmse = "\033[1;32mOK\033[0m";
                        if (!(nmse_val <= 1e-4)) {
                            test_ok = false;
                            status_nmse = "\033[1;31mFAIL\033[0m";
                        }

                        // chunked decode matches a single batch only with causal attention over a memory
                        llama_context * lctx_dev = model_and_ctx_dev.second.get();
                        if (!encode && llama_get_memory(lctx_dev) != nullptr) {
                            std::vector<float> embd_mixed((size_t) llama_model_n_embd_inp(model_and_ctx_dev.first.get())*tokens.size()/4);
                            std::mt19937 gen(seed);
                            std::normal_distribution<float> dis(0.0f, stdev);
                            for (float & v : embd_mixed) {
                                v = dis(gen);
                            }
                            std::vector<float> logits_mixed;
                            std::vector<float> logits_chunks;
                            if (llm_arch_supports_mixed_batch(arch)) {
                                if (get_logits_mixed(model_and_ctx_dev.first.get(), lctx_dev, tokens, embd_mixed, false, logits_chunks) != 0 ||
                                    get_logits_mixed(model_and_ctx_dev.first.get(), lctx_dev, tokens, embd_mixed, true,  logits_mixed)  != 0) {
                                    throw std::runtime_error("failed to decode mixed batch");
                                }
                                const double nmse_mixed = nmse(logits_chunks, logits_mixed);
                                snprintf(mixed_str, sizeof(mixed_str), "(%.2e)", nmse_mixed);
                                status_mixed = "\033[1;32mOK\033[0m";
                                if (!(nmse_mixed <= 1e-4)) {
                                    test_ok = false;
                                    status_mixed = "\033[1;31mFAIL\033[0m";
                                }
                            } else {
                                // must be rejected as an invalid batch, mute the expected error log
                                ud.verbosity = LOG_LEVEL_OUTPUT;
                                const int32_t err = get_logits_mixed(model_and_ctx_cpu.first.get(), model_and_ctx_cpu.second.get(), tokens, embd_mixed, true, logits_mixed);
                                ud.verbosity = verbosity;
                                if (err != -1) {
                                    test_ok = false;
                                    status_mixed = "\033[1;31mFAIL\033[0m";
                                }
                            }
                        }

                        // runs after the mixed batch check, as it leaves the context with non-causal attention;
                        // the DFlash drafters pin n_ubatch to n_batch, which leaves no room for the extra batches
                        const bool drafter = arch == LLM_ARCH_DFLASH_DRAFT || arch == LLM_ARCH_GEMMA4_DFLASH_DRAFT;
                        if (!encode && !drafter && !check_causal_attn_toggle(model_and_ctx_dev.first.get(), model_and_ctx_dev.second.get(), tokens)) {
                            if (test_ok) {
                                status_nmse = "\033[1;31mFAIL\033[0m (toggle)";
                            }
                            test_ok = false;
                        }
                    }

                    file_ptr file = make_test_tmpfile();
                    // FIXME: when adding a tensor to a gguf_context a copy is made, this changes the pointer which the meta backend
                    //     in turn uses to map the tensors to their simple equivalents - this is fundamentally incompatible
                    if (file && llama_model_saver_supports_arch(arch) && dc.split_mode != LLAMA_SPLIT_MODE_TENSOR) {
                        test_executed = true;
                        GGML_ASSERT(model_and_ctx_dev.first && model_and_ctx_dev.second);
                        llama_model_saver ms = llama_model_saver(model_and_ctx_dev.first.get());
                        ms.add_kv_from_model();
                        ms.add_tensors_from_model();
                        for (const ggml_tensor * tensor : {
                                model_and_ctx_dev.first->per_layer_tok_embd_scale,
                                model_and_ctx_dev.first->per_layer_tok_embd_bias }) {
                            if (tensor) {
                                GGML_ASSERT(gguf_find_tensor(ms.gguf_ctx, tensor->name) >= 0);
                            }
                        }
                        ms.save(file.get());
                        rewind(file.get());

                        auto model_and_ctx_roundtrip = get_model_and_ctx(nullptr, file.get(), seed, dc.devs, dc.split_mode, encode, nullptr, nullptr, stdev, overrides);
                        const std::vector<float> logits_roundtrip = get_logits(
                            model_and_ctx_roundtrip.first.get(), model_and_ctx_roundtrip.second.get(), tokens, encode);
                        status_roundtrip = "\033[1;32mOK\033[0m";
                        GGML_ASSERT(logits_roundtrip.size() == logits_dev.size());
                        for (size_t i = 0; i < logits_roundtrip.size(); i++) {
                            if (logits_roundtrip[i] != logits_dev[i]) {
                                test_ok = false;
                                status_roundtrip = "\033[1;31mFAIL\033[0m";
                                break;
                            }
                        }
                    }
                }

                if (test_executed) {
                    n_tests++;
                    if (!test_ok) {
                        n_failed++;
                        all_ok = false;
                    }
                }

                // log the results for this test case
                LOG(template_row_res.c_str(), status_nmse.c_str(), nmse_str, status_roundtrip.c_str(), status_mixed.c_str(), mixed_str);
            }
        }
    }

    if (n_tests == 0) {
        LOG("Summary: no tests executed\n");
    } else if (n_failed == 0) {
        LOG("Summary: all %zu test(s) passed\n", n_tests);
    } else {
        LOG("Summary: %zu test(s) executed, %zu failed\n", n_tests, n_failed);
    }

    llama_log_set(ud.log_old.callback, ud.log_old.user_data);
    return all_ok && n_tests > 0 ? 0 : 1;
}

static void test_extended_batch_view() {
    llama_batch_ext ext(4, 2, 4, 8, nullptr, 32, 4);
    const float media[] = { 0.25f, -0.5f };
    const llama_pos text_pos[] = { 7, 99, 99, 99 };
    const llama_pos media_pos[] = { 8, 2, 3, 0 };
    const int text = ext.add_token(6);
    const int embd = ext.add_token(6);
    GGML_ASSERT(ext.add_seq(text, 7));
    GGML_ASSERT(ext.set_token_id(text, 3));
    GGML_ASSERT(ext.set_token_pos(text, text_pos));
    GGML_ASSERT(ext.set_token_embd(embd, { media, 1, 2 }));
    GGML_ASSERT(ext.set_token_pos(embd, media_pos));
    GGML_ASSERT(ext.set_decision_order(text, 2));
    llama_batch view = {};
    GGML_ASSERT(!ext.get_batch(view)); // raw ABI cannot carry mixed/order metadata
    GGML_ASSERT(ext.get_batch(view, true));
    GGML_ASSERT(view.n_tokens == 2 && view.token[0] == 3 && view.token[1] == 0);
    GGML_ASSERT(view.embd[0] == 0 && view.embd[1] == 0 && view.embd[2] == media[0] && view.embd[3] == media[1]);
    GGML_ASSERT((ext.flat_type == std::vector<int8_t>{ 0, 1 }));
    GGML_ASSERT((ext.flat_decision_order == std::vector<int32_t>{ 2, 0 }));
    GGML_ASSERT((ext.flat_pos == std::vector<llama_pos>{ 7, 8, 7, 2, 7, 3, 0, 0 }));
    GGML_ASSERT(view.n_seq_id[0] == 2 && view.n_seq_id[1] == 1);
    ext.tokens[1].seq_ids.insert(8);
    GGML_ASSERT(!ext.get_batch(view, true));
    ext.tokens[1].seq_ids.erase(8);
    GGML_ASSERT(ext.get_batch(view, true));

    // All-embedding and all-both-bearing MTP batches retain borrowed storage.
    ext.clear();
    const int row = ext.add_token(0);
    GGML_ASSERT(ext.set_token_embd(row, { media, 1, 2 }));
    GGML_ASSERT(ext.set_token_pos(row, media_pos));
    GGML_ASSERT(ext.get_batch(view, true) && view.embd == ext.embd.data());
    GGML_ASSERT(ext.set_token_id(row, 4));
    GGML_ASSERT(ext.get_batch(view, true) && view.embd == ext.embd.data() && view.token[0] == 4);
    GGML_ASSERT(ext.flat_type.empty());
}

// A control vector (--control-vector, --decensor) only works if the Qwen4 layer loop calls build_cvec.
static void test_qwen4_control_vector_cpu(const size_t seed) {
    gguf_context_ptr gguf = get_gguf_ctx(LLM_ARCH_QWEN4EXP, true);
    auto [model, ctx] = get_model_and_ctx(gguf.get(), nullptr, seed, {});
    const int32_t n_embd  = llama_model_n_embd(model.get());
    const int32_t n_layer = llama_model_n_layer(model.get());
    const auto tokens = get_tokens(16, llama_vocab_n_tokens(llama_model_get_vocab(model.get())), seed);
    const auto logits = [&]() {
        llama_memory_clear(llama_get_memory(ctx.get()), true);
        return get_logits(model.get(), ctx.get(), tokens, false);
    };
    const auto base = logits();
    GGML_ASSERT(logits() == base);
    const std::vector<float> dir(size_t(n_embd) * size_t(n_layer - 1), 1.0f);
    for (const auto mode : { LLAMA_CVEC_MODE_ADD, LLAMA_CVEC_MODE_PROJECT }) {
        GGML_ASSERT(llama_set_adapter_cvec_ex(ctx.get(), dir.data(), dir.size(), n_embd, 1, 1, n_layer, mode, 1.0f) == 0);
        GGML_ASSERT(logits() != base);
        GGML_ASSERT(llama_set_adapter_cvec_ex(ctx.get(), nullptr, 0, n_embd, 1, 1, n_layer, mode, 1.0f) == 0);
        GGML_ASSERT(logits() == base);
    }
    std::puts("Qwen4 control vector reaches the graph (add, project): PASS");
}

int main(int argc, char ** argv) {
    // init the logger at max verbosity. filter with a custom callback respecting the user-configure verbosity
    common_log_set_verbosity_thold(LOG_LEVEL_DEBUG);
    common_init();
    llama_backend_init();
    test_extended_batch_view();

    std::random_device rd;

    std::string arch_filter;
    size_t seed = rd();
    float stdev = 0.1f;
    std::string out;
    const char * target_backend = nullptr;

    int verbosity = LOG_LEVEL_ERROR;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            usage(argv);
            return 0;
        } else if (strcmp(argv[i], "-a") == 0 || strcmp(argv[i], "--arch") == 0) {
            if (i + 1 < argc) {
                const std::string arch_name = argv[++i];
                if (llm_arch_from_string(arch_name) != LLM_ARCH_UNKNOWN) {
                    // exact architecture name
                    arch_filter = "^" + arch_name + "$";
                } else {
                    try {
                        std::regex re(arch_name);
                        arch_filter = arch_name;
                    } catch (const std::regex_error & err) {
                        LOG_ERR("%s: invalid architecture regex: %s (%s)\n", __func__, arch_name.c_str(), err.what());
                        return 1;
                    }
                }
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-s") == 0 || strcmp(argv[i], "--seed") == 0) {
            if (i + 1 < argc) {
                seed = std::stoull(argv[++i]);
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-d") == 0 || strcmp(argv[i], "--stdev") == 0) {
            if (i + 1 < argc) {
                stdev = std::stof(argv[++i]);
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-v") == 0) {
            if (i + 1 < argc) {
                verbosity = std::stoull(argv[++i]);
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-o") == 0 || strcmp(argv[i], "--out") == 0) {
            if (i + 1 < argc) {
                out = argv[++i];
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-b") == 0 || strcmp(argv[i], "--backend") == 0) {
            if (i + 1 < argc) {
                const char * backend_name = argv[++i];
                ggml_backend_dev_t dev = ggml_backend_dev_by_name(backend_name);
                if (dev == nullptr) {
                    LOG_ERR("%s: unknown backend device: %s\n", __func__, backend_name);
                    return 1;
                }
                target_backend = ggml_backend_dev_name(dev);
            } else {
                usage(argv);
                return 1;
            }
        } else {
            LOG_ERR("%s: unknown argument: %s\n", __func__, argv[i]);
            usage(argv);
            return 1;
        }
    }
    if (!(stdev > 0.0f) || !std::isfinite(stdev)) {
        LOG_ERR("%s: stdev must be > 0\n", __func__);
        return 1;
    }
    LOG_INF("%s: using seed %zu, stdev %f\n", __func__, seed, stdev);

    try {
        test_dflash_selector_family_contract();
        test_dflash_loader_exact_identity();
        if (!out.empty()) {
            return save_models(arch_filter, seed, stdev, verbosity, out);
        }
        if (arch_matches(arch_filter, LLM_ARCH_LLAMA)) {
            test_bonsai_loader(seed);
        }
        if (arch_matches(arch_filter, LLM_ARCH_QWEN35)) {
            test_qwen35_mtp_fused_qkv(seed, LLM_ARCH_QWEN35);
            test_qwen35_mtp_d2t_contract(seed);
        }
        if (arch_matches(arch_filter, LLM_ARCH_QWEN35MOE)) {
            test_qwen35_mtp_fused_qkv(seed, LLM_ARCH_QWEN35MOE);
        }
        if (arch_matches(arch_filter, LLM_ARCH_QWEN4EXP)) {
            test_qwen4_control_vector_cpu(seed);
            test_mooney_loader(seed);
            test_qwen4_ple_recurrent_resize(seed);
            test_qwen4_indexed_cache_admission(seed);
            test_qwen4_vbr_cuda(seed);
            test_qwen4_mtp_sidecar_contract(seed);
        }
        return test_backends(arch_filter, seed, stdev, verbosity, target_backend);
    } catch (const std::exception & err) {
        fprintf(stderr, "encountered runtime error: %s\n", err.what());
        return -1;
    }
}
