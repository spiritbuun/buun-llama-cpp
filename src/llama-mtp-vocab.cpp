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
    if (model->arch != LLM_ARCH_QWEN35 && model->arch != LLM_ARCH_QWEN4EXP) {
        return false; // only the qwen35 and qwen4exp builds consume mtp_draft_vocab today
    }
    if (!model->loras.empty()) {
        LLAMA_LOG_INFO("%s: LoRA adapters active; the compact draft head would bypass them, keeping the full head\n", __func__);
        return false;
    }

    ggml_tensor * head = model->output;
    if (head == nullptr || head->buffer == nullptr) {
        return false;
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
    if (st.supp_cap <= 0 || !st.src_output || !st.compact || !st.ids || !st.scratch_ids || !st.dev) {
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
    ggml_backend_tensor_set(
        st.ids, st.slot_tok.data(),
        (size_t) st.supp_offset * sizeof(int32_t), (size_t) st.supp_cap * sizeof(int32_t));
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
