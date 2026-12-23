#include "llama-mtp-vocab.h"

#include "llama-arch.h"
#include "llama-impl.h"
#include "llama-model.h"
#include "llama-sha256.h"
#include "llama-vocab.h"

#include <array>
#include <cstdlib>
#include <cstring>
#include <string>

namespace {

using exl3_extract_fn_t = bool (*)(const void *, int, const void *, const void *, int64_t, int64_t,
        const int32_t *, const int32_t *, int64_t, void *, int, int64_t);

// Same identity constants as common/mtp-vocab-trim.cpp: the map is valid only
// for the exact Qwen-27B tokenizer content it was derived from.
constexpr const char * TOKENIZER_DOMAIN = "buun.qwen27b-tokenizer-tokens/v1";
constexpr const char * TOKENIZER_DIGEST = "fbbabd2048cbbddc2db0bd24f8812fa65215649d3d4b54223021ca47ae6be487";

// defines QWEN27B_65K_VOCAB: std::array<uint64_t, 3880> selection bitmap over
// the 248320-token vocabulary (bit i of word j = token j*64 + i selected)
#include "mtp-vocab-qwen27b-65k.inc"
// defines QWEN27B_BALANCED_VOCAB: 32,768 frequency-ranked tokens over the same vocabulary
#include "../common/mtp-vocab-qwen27b-balanced.inc"

constexpr size_t bit_count(uint64_t value) {
    size_t count = 0;
    while (value != 0) {
        value &= value - 1;
        ++count;
    }
    return count;
}

constexpr size_t builtin_map_size() {
    size_t count = 0;
    for (uint64_t word : QWEN27B_65K_VOCAB) {
        count += bit_count(word);
    }
    return count;
}

static_assert(builtin_map_size() == (size_t) LLAMA_MTP_VOCAB_BUILTIN_N_SEL,
              "the built-in 65K MTP draft vocabulary must contain exactly 65536 tokens");
static_assert(QWEN27B_65K_VOCAB.size() * 64 >= (size_t) LLAMA_MTP_VOCAB_BUILTIN_N_VOCAB,
              "the built-in 65K MTP draft vocabulary bitmap must cover the full tokenizer");

std::string hex_digest(const std::array<uint8_t, 32> & digest) {
    static constexpr char hex[] = "0123456789abcdef";
    std::string out;
    out.reserve(digest.size() * 2);
    for (uint8_t byte : digest) {
        out.push_back(hex[byte >> 4]);
        out.push_back(hex[byte & 0x0f]);
    }
    return out;
}

} // namespace

static void exl3_compact_config(const char * env, int64_t & base_n, int64_t & supp_cap, ggml_type & compact_type) {
    base_n = 49152;
    if (env != nullptr) {
        if (std::strcmp(env, "32k") == 0 || std::strcmp(env, "32768") == 0) {
            base_n = 32768;
        } else if (std::strcmp(env, "48k") == 0 || std::strcmp(env, "49152") == 0) {
            base_n = 49152;
        } else if (std::strcmp(env, "64k") == 0 || std::strcmp(env, "65k") == 0 || std::strcmp(env, "65536") == 0) {
            base_n = 65536;
        }
    }
    supp_cap = 1024;
    if (const char * s_env = std::getenv("LLAMA_MTP_VOCAB_SUPP")) {
        const int64_t s = std::atoll(s_env);
        if (s == 0 || (s >= 64 && s <= 4096 && (s % 64) == 0)) {
            supp_cap = s;
        }
    }
    compact_type = GGML_TYPE_Q4_0;
    if (const char * t_env = std::getenv("LLAMA_MTP_EXL3_HEAD_TYPE")) {
        if (std::strcmp(t_env, "q8_0") == 0 || std::strcmp(t_env, "Q8_0") == 0) {
            compact_type = GGML_TYPE_Q8_0;
        }
    }
}

size_t llama_mtp_exl3_draft_vocab_bytes(const llama_model & model) {
    const auto * head = model.output;
    if (model.arch != LLM_ARCH_NEMOCHONK || !head || !head->buffer || !model.output_s ||
            !model.output_in_s || model.d2t || !model.loras.empty() || model.hparams.n_layer_nextn <= 0 ||
            !ggml_type_is_exl3(head->type) || ggml_type_is_exl3_mixed(head->type) || head->ne[1] <= 65536 ||
            head->ne[0] % 128 || head->ne[1] % 128 || ggml_backend_buffer_is_host(head->buffer)) {
        return 0;
    }
    const auto & st = model.mtp_draft_vocab;
    if (!model.hparams.no_alloc) {
        return st.buf && st.vbuf ? ggml_backend_buffer_get_size(st.buf.get()) + ggml_backend_buffer_get_size(st.vbuf.get()) : 0;
    }
    const char * env = std::getenv("LLAMA_MTP_VOCAB_MAP");
    if (env && env[0] == '0') return 0;
    int64_t base, supp;
    ggml_type type;
    exl3_compact_config(env, base, supp, type);
    const size_t rows = size_t(std::min(head->ne[1], base + supp));
    const size_t alignment = ggml_backend_buft_get_alignment(ggml_backend_buffer_get_type(head->buffer));
    // The initial extraction also keeps its packed row/block index on device.
    return rows * (ggml_row_size(type, head->ne[0]) + sizeof(int32_t)) + 2 * alignment +
           (2 * rows + 2 * std::min(rows, size_t(head->ne[1] / 128)) + 1) * sizeof(int32_t);
}

bool llama_mtp_vocab_builtin_matches(const llama_vocab & vocab) {
    if ((int64_t) vocab.n_tokens() != LLAMA_MTP_VOCAB_BUILTIN_N_VOCAB) {
        return false;
    }
    llama_sha256_writer writer;
    writer.string(TOKENIZER_DOMAIN, std::strlen(TOKENIZER_DOMAIN));
    writer.u64(vocab.n_tokens());
    for (llama_token id = 0; id < (llama_token) vocab.n_tokens(); ++id) {
        const std::string & text = vocab.get_token_data(id).text;
        writer.string(text.data(), text.size());
    }
    return hex_digest(writer.finish()) == TOKENIZER_DIGEST;
}

std::vector<int32_t> llama_mtp_vocab_builtin_ids() {
    std::vector<int32_t> ids;
    ids.reserve((size_t) LLAMA_MTP_VOCAB_BUILTIN_N_SEL);
    for (size_t w = 0; w < QWEN27B_65K_VOCAB.size(); ++w) {
        for (int bit = 0; bit < 64; ++bit) {
            if (QWEN27B_65K_VOCAB[w] & (uint64_t(1) << bit)) {
                const int64_t id = (int64_t) w * 64 + bit;
                if (id >= LLAMA_MTP_VOCAB_BUILTIN_N_VOCAB) {
                    continue; // padding bits past the vocabulary
                }
                ids.push_back((int32_t) id);
            }
        }
    }
    GGML_ASSERT((int64_t) ids.size() == LLAMA_MTP_VOCAB_BUILTIN_N_SEL);
    return ids; // ascending by construction
}

bool llama_model_init_mtp_draft_vocab(const llama_model * model_c) {
    if (model_c == nullptr) {
        return false;
    }
    // lazy-build of a derived weight cache: logically const, mutates only the
    // model's mtp_draft_vocab member (guarded by `attempted`, built at most once)
    llama_model * model = const_cast<llama_model *>(model_c);

    auto & st = model->mtp_draft_vocab;
    std::lock_guard<std::mutex> lock(st.mtx);
    if (st.compact != nullptr) {
        return true; // already built
    }
    if (st.attempted) {
        return false; // previous attempt decided against it (logged then)
    }
    st.attempted = true;

    const char * env = std::getenv("LLAMA_MTP_VOCAB_MAP");
    if (env != nullptr && env[0] == '0') {
        LLAMA_LOG_INFO("%s: disabled via LLAMA_MTP_VOCAB_MAP=0; drafts score the full head\n", __func__);
        return false;
    }
    if (model->d2t != nullptr) {
        return false; // sidecar derivative GGUF owns the draft-vocab trim
    }
    if (model->hparams.n_layer_nextn <= 0) {
        return false; // no built-in MTP head
    }
    if (model->arch != LLM_ARCH_QWEN35 && model->arch != LLM_ARCH_QWEN4EXP && model->arch != LLM_ARCH_NEMOCHONK) {
        return false; // only qwen35, qwen4exp, and nemochonk builds consume mtp_draft_vocab today
    }
    if (!model->loras.empty()) {
        LLAMA_LOG_INFO("%s: LoRA adapters active; the compact draft head would bypass them, keeping the full head\n", __func__);
        return false;
    }

    ggml_tensor * head = model->output;
    if (head == nullptr || head->buffer == nullptr) {
        return false;
    }

    // EXL3 compact MTP draft head (e.g. NemoChonk 262K-vocab 6-bpw head):
    // Extract a frequency/ASCII-prioritized base + dynamic OOV ring buffer directly on GPU
    // into compact Q4_0 or Q8_0 rows (absorbing H_out, svh, H_in, suh).
    if (model->arch == LLM_ARCH_NEMOCHONK) {
        if (!ggml_type_is_exl3(head->type) || ggml_type_is_exl3_mixed(head->type) ||
                model->output_s == nullptr || model->output_in_s == nullptr ||
                (head->ne[0] % 128) != 0 || (head->ne[1] % 128) != 0 || head->ne[1] <= 65536) {
            return false;
        }
        ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(head->buffer);
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
        if (dev == nullptr || ggml_backend_dev_buffer_type(dev) != buft) {
            return false;
        }
        auto valid_scale = [&](const ggml_tensor * t, int64_t width) {
            return t->buffer && ggml_backend_buffer_get_type(t->buffer) == buft && t->data &&
                   t->type == GGML_TYPE_F16 && ggml_is_contiguous(t) && ggml_nelements(t) == width;
        };
        if (!head->data || !valid_scale(model->output_s, head->ne[1]) ||
                !valid_scale(model->output_in_s, head->ne[0])) {
            return false;
        }
        exl3_extract_fn_t extract_fn = nullptr;
        if (ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev)) {
            extract_fn = (exl3_extract_fn_t) ggml_backend_reg_get_proc_address(reg, "ggml_cuda_exl3_extract_rows_v2");
        }
        if (extract_fn == nullptr) {
            return false;
        }

        const int64_t t0 = ggml_time_us();
        const int64_t n_vocab = head->ne[1];
        int64_t base_n, supp_cap;
        ggml_type compact_type;
        exl3_compact_config(env, base_n, supp_cap, compact_type);

        std::vector<uint64_t> bitmap((size_t) ((n_vocab + 63) / 64), 0ULL);
        auto bm_has = [&](int64_t id) -> bool {
            return (bitmap[(size_t) (id >> 6)] & (uint64_t(1) << (id & 63))) != 0;
        };
        auto bm_set = [&](int64_t id) {
            bitmap[(size_t) (id >> 6)] |= (uint64_t(1) << (id & 63));
        };

        std::vector<int32_t> ids;
        ids.reserve((size_t) (base_n + supp_cap));
        const int64_t n_tok_vocab = std::min<int64_t>(n_vocab, (int64_t) model->vocab.n_tokens());

        // Pass 1: special/control tokens (<1000 or control) and single-byte tokens.
        for (int64_t id = 0; id < n_tok_vocab && (int64_t) ids.size() < base_n; ++id) {
            const bool is_ctrl = id < 1000 || model->vocab.is_control((llama_token) id);
            const std::string & piece = model->vocab.token_to_piece((llama_token) id);
            if (is_ctrl || piece.size() == 1) {
                bm_set(id);
                ids.push_back((int32_t) id);
            }
        }
        // Pass 2: lowest-rank printable ASCII tokens (code + English + punctuation).
        for (int64_t id = 0; id < n_tok_vocab && (int64_t) ids.size() < base_n; ++id) {
            if (bm_has(id)) {
                continue;
            }
            const std::string & piece = model->vocab.token_to_piece((llama_token) id);
            if (piece.empty()) {
                continue;
            }
            bool ascii_ok = true;
            for (unsigned char ch : piece) {
                if (!((ch >= 32 && ch < 127) || ch == '\n' || ch == '\r' || ch == '\t')) {
                    ascii_ok = false;
                    break;
                }
            }
            if (ascii_ok) {
                bm_set(id);
                ids.push_back((int32_t) id);
            }
        }
        // Pass 3: fill any remaining base slots with lowest-ID tokens.
        for (int64_t id = 0; id < n_vocab && (int64_t) ids.size() < base_n; ++id) {
            if (!bm_has(id)) {
                bm_set(id);
                ids.push_back((int32_t) id);
            }
        }
        const int64_t actual_base = (int64_t) ids.size();
        // Seed dynamic OOV ring buffer with distinct remaining low-ID tokens.
        for (int64_t id = 0; id < n_vocab && (int64_t) ids.size() < actual_base + supp_cap; ++id) {
            if (!bm_has(id)) {
                ids.push_back((int32_t) id);
            }
        }
        const int64_t n_sel = (int64_t) ids.size();
        const int64_t actual_supp = n_sel - actual_base;

        ggml_init_params ip = { 2 * ggml_tensor_overhead(), nullptr, true };
        st.ctx.reset(ggml_init(ip));
        ggml_init_params vip = { 4 * ggml_tensor_overhead(), nullptr, true };
        st.vctx.reset(ggml_init(vip));
        if (st.ctx == nullptr || st.vctx == nullptr) {
            st.ctx.reset();
            st.vctx.reset();
            return false;
        }
        st.compact = ggml_new_tensor_2d(st.ctx.get(), compact_type, head->ne[0], n_sel);
        ggml_set_name(st.compact, "mtp_draft_vocab_compact");
        st.ids = ggml_new_tensor_1d(st.vctx.get(), GGML_TYPE_I32, n_sel);
        ggml_set_name(st.ids, "mtp_draft_vocab_ids");
        st.scratch_ids = nullptr;

        st.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(st.ctx.get(), buft));
        st.vbuf.reset(st.buf ? ggml_backend_alloc_ctx_tensors_from_buft(st.vctx.get(), buft) : nullptr);
        if (st.buf == nullptr || st.vbuf == nullptr) {
            LLAMA_LOG_WARN("%s: failed to allocate EXL3 compact draft head (%.1f MiB); keeping full head\n",
                    __func__, (double) (ggml_row_size(compact_type, head->ne[0]) * (size_t) n_sel) / (1024.0 * 1024.0));
            st.ids = nullptr;
            st.compact = nullptr;
            st.vbuf.reset();
            st.buf.reset();
            st.vctx.reset();
            st.ctx.reset();
            return false;
        }
        ggml_backend_buffer_set_usage(st.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_tensor_set(st.ids, ids.data(), 0, ids.size() * sizeof(int32_t));

        const bool ok = extract_fn(
            head->data, (int) head->type,
            model->output_s->data, model->output_in_s->data,
            head->ne[0], head->ne[1],
            ids.data(), nullptr, n_sel,
            st.compact->data, (int) compact_type, n_sel);
        if (!ok) {
            LLAMA_LOG_WARN("%s: EXL3 compact draft head GPU extraction failed; keeping full head\n", __func__);
            st.ids = nullptr;
            st.compact = nullptr;
            st.vbuf.reset();
            st.buf.reset();
            st.vctx.reset();
            st.ctx.reset();
            return false;
        }

        if (actual_supp > 0) {
            st.src_output      = head;
            st.src_output_s    = model->output_s;
            st.src_output_in_s = model->output_in_s;
            st.dev             = dev;
            st.supp_offset     = actual_base;
            st.supp_cap        = actual_supp;
            st.ring_pos        = 0;
            st.base_bitmap     = std::move(bitmap);
            st.slot_tok.resize((size_t) actual_supp);
            st.tok_to_slot.clear();
            st.tok_to_slot.reserve((size_t) actual_supp * 2);
            for (int64_t i = 0; i < actual_supp; ++i) {
                const int32_t tid = ids[(size_t) (st.supp_offset + i)];
                st.slot_tok[(size_t) i] = tid;
                st.tok_to_slot[tid] = (int32_t) i;
            }
        }

        LLAMA_LOG_INFO("%s: built EXL3 compact MTP draft head: %lld/%lld rows (base=%lld+supp=%lld), %s -> %s, %.1f MiB (%.1f ms)\n",
                __func__, (long long) n_sel, (long long) n_vocab,
                (long long) actual_base, (long long) actual_supp,
                ggml_type_name(head->type), ggml_type_name(compact_type),
                (double) ggml_nbytes(st.compact) / (1024.0 * 1024.0),
                (double) (ggml_time_us() - t0) / 1000.0);
        return true;
    }
    if (model->output_s != nullptr || model->output_in_s != nullptr) {
        LLAMA_LOG_INFO("%s: speculative-scale head tensors present; keeping the full head\n", __func__);
        return false;
    }
    if (!ggml_is_contiguous(head)) {
        LLAMA_LOG_INFO("%s: head %s is not contiguous; keeping the full head\n", __func__, ggml_get_name(head));
        return false;
    }
    if (head->ne[1] <= LLAMA_MTP_VOCAB_BUILTIN_N_SEL) {
        return false; // nothing to trim
    }
    const ggml_type_traits * ttraits = ggml_get_type_traits(head->type);
    if (ttraits == nullptr || ttraits->to_float == nullptr) {
        LLAMA_LOG_INFO("%s: head type %s has no row decoder; keeping the full head\n", __func__, ggml_type_name(head->type));
        return false;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(head->buffer);
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
    if (dev == nullptr || ggml_backend_dev_buffer_type(dev) != buft) {
        // a split (multi-device row) or host buffer cannot hold the compact head as one tensor
        LLAMA_LOG_INFO("%s: head %s is in a split or host buffer (%s); keeping the full head\n",
                __func__, ggml_get_name(head), ggml_backend_buft_name(buft));
        return false;
    }
    if (!llama_mtp_vocab_builtin_matches(model->vocab)) {
        LLAMA_LOG_INFO("%s: tokenizer does not match the built-in 65K draft vocabulary; keeping the full head\n", __func__);
        return false;
    }

    const int64_t t0 = ggml_time_us();

    using copy_bytes_scatter_fn_t = bool (*)(const void *, const int32_t *, const int32_t *, void *, int64_t, int64_t);
    copy_bytes_scatter_fn_t copy_bytes_scatter_fn = nullptr;
    if (ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev)) {
        copy_bytes_scatter_fn = (copy_bytes_scatter_fn_t) ggml_backend_reg_get_proc_address(reg, "ggml_cuda_copy_bytes_rows_scatter");
    }

    const int il_mtp = model->hparams.n_layer();
    const ggml_tensor * embd_w = (il_mtp >= 0 && il_mtp < (int) model->layers.size() && model->layers[il_mtp].nextn.embed_tokens)
        ? model->layers[il_mtp].nextn.embed_tokens : model->tok_embd;
    const bool embd_on_host = embd_w != nullptr && embd_w->buffer != nullptr && ggml_backend_buffer_is_host(embd_w->buffer);
    const bool force_65k = env != nullptr && (std::strcmp(env, "65k") == 0 || std::strcmp(env, "65536") == 0);
    const bool use_32k_oov = !force_65k && copy_bytes_scatter_fn != nullptr && !embd_on_host;

    int64_t supp_cap = 0;
    std::vector<int32_t> ids;
    if (use_32k_oov) {
        supp_cap = 512;
        if (const char * s_env = std::getenv("LLAMA_MTP_VOCAB_SUPP")) {
            const int64_t s = std::atoll(s_env);
            if (s == 0 || (s >= 64 && s <= 4096 && (s % 64) == 0)) {
                supp_cap = s;
            }
        }
        ids.reserve(32768 + (size_t) supp_cap);
        for (size_t w = 0; w < QWEN27B_BALANCED_VOCAB.size(); ++w) {
            for (int bit = 0; bit < 64; ++bit) {
                if (QWEN27B_BALANCED_VOCAB[w] & (uint64_t(1) << bit)) {
                    const int64_t id = (int64_t) w * 64 + bit;
                    if (id < LLAMA_MTP_VOCAB_BUILTIN_N_VOCAB) {
                        ids.push_back((int32_t) id);
                    }
                }
            }
        }
        const int64_t base_n = (int64_t) ids.size();
        // Seed dynamic OOV slots with distinct high-frequency tokens from 65K \ 32K (zero duplicates).
        for (size_t w = 0; w < QWEN27B_65K_VOCAB.size() && (int64_t) ids.size() < base_n + supp_cap; ++w) {
            const uint64_t extra = QWEN27B_65K_VOCAB[w] & ~QWEN27B_BALANCED_VOCAB[w];
            if (extra == 0) {
                continue;
            }
            for (int bit = 0; bit < 64 && (int64_t) ids.size() < base_n + supp_cap; ++bit) {
                if (extra & (uint64_t(1) << bit)) {
                    const int64_t id = (int64_t) w * 64 + bit;
                    if (id < LLAMA_MTP_VOCAB_BUILTIN_N_VOCAB) {
                        ids.push_back((int32_t) id);
                    }
                }
            }
        }
    } else {
        ids = llama_mtp_vocab_builtin_ids();
    }

    const int64_t n_sel = (int64_t) ids.size();

    ggml_init_params ip = { 2 * ggml_tensor_overhead(), nullptr, true };
    st.ctx.reset(ggml_init(ip));
    ggml_init_params vip = { 4 * ggml_tensor_overhead(), nullptr, true };
    st.vctx.reset(ggml_init(vip));
    if (st.ctx == nullptr || st.vctx == nullptr) {
        st.ctx.reset();
        st.vctx.reset();
        return false;
    }
    st.compact = ggml_new_tensor_2d(st.ctx.get(), head->type, head->ne[0], n_sel);
    ggml_set_name(st.compact, "mtp_draft_vocab_compact");
    st.ids = ggml_new_tensor_1d(st.vctx.get(), GGML_TYPE_I32, n_sel);
    ggml_set_name(st.ids, "mtp_draft_vocab_ids");
    st.scratch_ids = supp_cap > 0
        ? ggml_new_tensor_1d(st.vctx.get(), GGML_TYPE_I32, 2 * supp_cap)
        : nullptr;
    if (st.scratch_ids) {
        ggml_set_name(st.scratch_ids, "mtp_draft_vocab_scratch");
    }

    st.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(st.ctx.get(), buft));
    st.vbuf.reset(st.buf ? ggml_backend_alloc_ctx_tensors_from_buft(st.vctx.get(), buft) : nullptr);
    if (st.buf == nullptr || st.vbuf == nullptr) {
        LLAMA_LOG_WARN("%s: failed to allocate the compact draft head (%.1f MiB); keeping the full head\n",
                __func__, (double) (ggml_row_size(head->type, head->ne[0]) * n_sel) / (1024.0*1024.0));
        st.ids         = nullptr;
        st.compact     = nullptr;
        st.scratch_ids = nullptr;
        st.vbuf.reset();
        st.buf.reset();
        st.vctx.reset();
        st.ctx.reset();
        return false;
    }
    // Keep weights in USAGE_WEIGHTS and dynamic ids/scratch in USAGE_ANY so OOV
    // ingest never bumps the weight buffer epoch or invalidates CUDA graphs.
    ggml_backend_buffer_set_usage(st.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    ggml_backend_tensor_set(st.ids, ids.data(), 0, ids.size() * sizeof(int32_t));

    const size_t row_bytes = ggml_row_size(head->type, head->ne[0]);
    bool gpu_copied = false;
    if (copy_bytes_scatter_fn != nullptr) {
        gpu_copied = copy_bytes_scatter_fn(
            head->data, (const int32_t *) st.ids->data, nullptr,
            st.compact->data, n_sel, (int64_t) row_bytes);
    }
    if (!gpu_copied) {
        std::vector<uint8_t> head_bytes(ggml_nbytes(head));
        ggml_backend_tensor_get(head, head_bytes.data(), 0, head_bytes.size());
        std::vector<uint8_t> compact_bytes(row_bytes * (size_t) n_sel);
        for (int64_t i = 0; i < n_sel; ++i) {
            const size_t src = (size_t) ids[(size_t) i] * row_bytes;
            GGML_ASSERT(src + row_bytes <= head_bytes.size());
            std::memcpy(compact_bytes.data() + (size_t) i * row_bytes, head_bytes.data() + src, row_bytes);
        }
        ggml_backend_tensor_set(st.compact, compact_bytes.data(), 0, compact_bytes.size());
    }

    if (use_32k_oov && supp_cap > 0 && gpu_copied) {
        st.src_output  = head;
        st.dev         = dev;
        st.supp_offset = n_sel - supp_cap;
        st.supp_cap    = supp_cap;
        st.ring_pos    = 0;
        st.base_bitmap.assign(QWEN27B_BALANCED_VOCAB.begin(), QWEN27B_BALANCED_VOCAB.end());
        st.slot_tok.resize((size_t) supp_cap);
        st.tok_to_slot.clear();
        st.tok_to_slot.reserve((size_t) supp_cap * 2);
        for (int64_t i = 0; i < supp_cap; ++i) {
            const int32_t tid = ids[(size_t) (st.supp_offset + i)];
            st.slot_tok[(size_t) i] = tid;
            st.tok_to_slot[tid] = (int32_t) i;
        }
    }

    LLAMA_LOG_INFO("%s: built compact MTP draft head: %lld/%lld rows (base=%lld+supp=%lld), %s, %.1f MiB (%.1f ms, %s)\n",
            __func__, (long long) n_sel, (long long) head->ne[1],
            (long long) (n_sel - (gpu_copied ? supp_cap : 0)), (long long) (gpu_copied ? supp_cap : 0),
            ggml_type_name(head->type),
            (double) (row_bytes * (size_t) n_sel) / (1024.0*1024.0),
            (double) (ggml_time_us() - t0) / 1000.0,
            gpu_copied ? "GPU scatter" : "CPU gather");
    return true;
}

void llama_model_mtp_draft_vocab_ingest(
        const llama_model * model_c,
        const int32_t     * tokens,
        int32_t             n_tokens) {
    if (model_c == nullptr || tokens == nullptr || n_tokens <= 0) {
        return;
    }
    llama_model * model = const_cast<llama_model *>(model_c);
    auto & st = model->mtp_draft_vocab;
    const bool is_exl3 = st.src_output_s != nullptr && st.src_output_in_s != nullptr;
    if (st.supp_cap <= 0 || !st.src_output || !st.compact || !st.ids || (!is_exl3 && !st.scratch_ids) || !st.dev) {
        return;
    }
    const int64_t n_vocab = st.src_output->ne[1];
    // Lock-free O(1) bitmap fast filter: skip immediately when all tokens are in the 32K base.
    bool any_oov = false;
    for (int32_t i = 0; i < n_tokens; ++i) {
        const int32_t t = tokens[i];
        if (t >= 0 && (int64_t) t < n_vocab) {
            const size_t w = (size_t) t >> 6;
            if (w >= st.base_bitmap.size() || (st.base_bitmap[w] & (uint64_t(1) << (t & 63))) == 0) {
                any_oov = true;
                break;
            }
        }
    }
    if (!any_oov) {
        return;
    }

    std::lock_guard<std::mutex> lock(st.mtx);
    std::vector<int32_t> src_rows;
    std::vector<int32_t> dst_slots;
    const auto old_ring_pos = st.ring_pos;
    for (int32_t i = 0; i < n_tokens; ++i) {
        const int32_t t = tokens[i];
        if (t < 0 || (int64_t) t >= n_vocab) {
            continue;
        }
        const size_t w = (size_t) t >> 6;
        if (w < st.base_bitmap.size() && (st.base_bitmap[w] & (uint64_t(1) << (t & 63))) != 0) {
            continue;
        }
        if (st.tok_to_slot.find(t) != st.tok_to_slot.end()) {
            continue;
        }
        const int32_t slot = (int32_t) st.ring_pos;
        st.ring_pos = (st.ring_pos + 1) % st.supp_cap;
        const int32_t old_tid = st.slot_tok[(size_t) slot];
        auto it_old = st.tok_to_slot.find(old_tid);
        if (it_old != st.tok_to_slot.end() && it_old->second == slot) {
            st.tok_to_slot.erase(it_old);
        }
        st.slot_tok[(size_t) slot] = t;
        st.tok_to_slot[t] = slot;
        src_rows.push_back(t);
        dst_slots.push_back((int32_t) (st.supp_offset + slot));
    }
    if (src_rows.empty()) {
        return;
    }
    if ((int64_t) src_rows.size() > st.supp_cap) {
        const size_t drop = src_rows.size() - (size_t) st.supp_cap;
        src_rows.erase(src_rows.begin(), src_rows.begin() + drop);
        dst_slots.erase(dst_slots.begin(), dst_slots.begin() + drop);
    }
    const int64_t n_upd = (int64_t) src_rows.size();
    if (is_exl3) {
        auto reg = ggml_backend_dev_backend_reg(st.dev);
        auto fn = reg ? (exl3_extract_fn_t) ggml_backend_reg_get_proc_address(reg, "ggml_cuda_exl3_extract_rows_v2") : nullptr;
        if (!fn || !fn(st.src_output->data, (int) st.src_output->type,
                       st.src_output_s->data, st.src_output_in_s->data,
                       st.src_output->ne[0], st.src_output->ne[1], src_rows.data(), dst_slots.data(),
                       n_upd, st.compact->data, (int) st.compact->type, st.compact->ne[1])) {
            // Nothing was launched. Recover the last published mapping, including
            // any evictions, without copying the entire ring on successful updates.
            ggml_backend_tensor_get(st.ids, st.slot_tok.data(), st.supp_offset * sizeof(int32_t),
                                    st.supp_cap * sizeof(int32_t));
            st.ring_pos = old_ring_pos;
            st.tok_to_slot.clear();
            for (int32_t slot = 0; slot < st.supp_cap; ++slot) {
                st.tok_to_slot[st.slot_tok[slot]] = slot;
            }
            LLAMA_LOG_WARN("%s: compact draft head update skipped; retained previous rows\n", __func__);
            return;
        }
        ggml_backend_tensor_set(st.ids, st.slot_tok.data(), st.supp_offset * sizeof(int32_t),
                                st.supp_cap * sizeof(int32_t));
        return;
    }

    ggml_backend_tensor_set(st.ids, st.slot_tok.data(), st.supp_offset * sizeof(int32_t),
                            st.supp_cap * sizeof(int32_t));
    ggml_backend_tensor_set(
        st.scratch_ids, src_rows.data(), 0, (size_t) n_upd * sizeof(int32_t));
    ggml_backend_tensor_set(
        st.scratch_ids, dst_slots.data(), (size_t) st.supp_cap * sizeof(int32_t), (size_t) n_upd * sizeof(int32_t));

    if (ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(st.dev)) {
        using cb_scatter_t = bool (*)(const void *, const int32_t *, const int32_t *, void *, int64_t, int64_t);
        auto fn = (cb_scatter_t) ggml_backend_reg_get_proc_address(reg, "ggml_cuda_copy_bytes_rows_scatter");
        if (fn) {
            const int32_t * d_src = (const int32_t *) st.scratch_ids->data;
            const int32_t * d_dst = d_src + st.supp_cap;
            fn(st.src_output->data, d_src, d_dst,
               st.compact->data, n_upd, (int64_t) st.src_output->nb[1]);
        }
    }
}
