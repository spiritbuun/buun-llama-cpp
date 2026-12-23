#include "llama-adapter.h"

#include "llama-impl.h"
#include "llama-mmap.h"
#include "llama-model.h"
#include "llama-sha256.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstring>
#include <map>
#include <sstream>
#include <stdexcept>

namespace {

// SHA-256 and the length-delimited serialization live in llama-sha256.h (shared with the VBR
// checkpoint identity digest). The digest content below is versioned independently so it can be
// extended without silently aliasing the current domain.
class adapter_digest_writer : public llama_sha256_writer {
public:
    void string(const std::string & value) {
        llama_sha256_writer::string(value.data(), value.size());
    }

    void tensor(const ggml_tensor * tensor) {
        u32(uint32_t(tensor->type));
        for (size_t i = 0; i < GGML_MAX_DIMS; ++i) {
            u64(uint64_t(tensor->ne[i]));
        }

        const size_t size = ggml_nbytes(tensor);
        u64(size);

        // CPU/host buffers can be hashed in place. Device buffers use the same backend read path
        // as state serialization; this happens once at adapter load, outside graph construction.
        if (tensor->data != nullptr && ggml_backend_buffer_is_host(tensor->buffer)) {
            bytes(tensor->data, size);
        } else {
            std::vector<uint8_t> data(size);
            ggml_backend_tensor_get(tensor, data.data(), 0, size);
            bytes(data.data(), data.size());
        }
    }
};

static void llama_adapter_lora_set_digest(llama_adapter_lora & adapter) {
    adapter_digest_writer digest;
    static const char domain[] = "llama.cpp lora execution digest";
    digest.bytes(domain, sizeof(domain) - 1);
    digest.u32(1); // serialization version

    std::vector<std::pair<std::string, const llama_adapter_lora_weight *>> weights;
    weights.reserve(adapter.ab_map.size());
    for (const auto & entry : adapter.ab_map) {
        weights.emplace_back(entry.first, &entry.second);
    }
    std::sort(weights.begin(), weights.end(), [](const auto & lhs, const auto & rhs) {
        return lhs.first < rhs.first;
    });

    digest.u64(weights.size());
    for (const auto & entry : weights) {
        digest.string(entry.first);
        digest.tensor(entry.second->a);
        digest.tensor(entry.second->b);
    }

    float alpha = adapter.alpha;
    if (alpha == 0.0f) {
        alpha = 0.0f; // normalize -0.0: both signs select the no-alpha execution path
    }
    uint32_t alpha_bits;
    static_assert(sizeof(alpha_bits) == sizeof(adapter.alpha), "unexpected float size");
    memcpy(&alpha_bits, &alpha, sizeof(alpha_bits));
    digest.u32(alpha_bits);

    digest.u64(adapter.alora_invocation_tokens.size());
    for (llama_token token : adapter.alora_invocation_tokens) {
        digest.u32(uint32_t(token));
    }

    // Only metadata interpreted by the current execution loader belongs in the semantic domain.
    // alpha and aLoRA tokens are encoded above in their native representation. Rank semantics are
    // encoded by every A/B shape; also preserve either customary scalar rank spelling if present.
    static const std::array<const char *, 3> semantic_keys = {
        "general.type",
        "general.architecture",
        "adapter.type",
    };
    static const std::array<const char *, 2> optional_rank_keys = {
        "adapter.lora.rank",
        "adapter.lora.r",
    };

    size_t n_semantic_keys = semantic_keys.size();
    for (const char * key : optional_rank_keys) {
        n_semantic_keys += adapter.gguf_kv.count(key);
    }
    digest.u64(n_semantic_keys);
    for (const char * key : semantic_keys) {
        digest.string(key);
        const auto it = adapter.gguf_kv.find(key);
        digest.string(it == adapter.gguf_kv.end() ? std::string() : it->second);
    }
    for (const char * key : optional_rank_keys) {
        const auto it = adapter.gguf_kv.find(key);
        if (it != adapter.gguf_kv.end()) {
            digest.string(key);
            digest.string(it->second);
        }
    }

    adapter.digest = digest.finish();
}

} // namespace

// vec

ggml_tensor * llama_adapter_cvec::tensor_for(int il) const {
    if (il < 0 || il < layer_start || il > layer_end || (size_t) il >= tensors.size()) {
        return nullptr;
    }
    if ((size_t) il < layer_active.size() && !layer_active[il]) {
        return nullptr;
    }

    return tensors[il];
}

ggml_tensor * llama_adapter_cvec::tensor_t_for(int il) const {
    if (il < 0 || il < layer_start || il > layer_end || (size_t) il >= tensors_t.size()) {
        return nullptr;
    }
    if ((size_t) il < layer_active.size() && !layer_active[il]) {
        return nullptr;
    }

    return tensors_t[il];
}

uint32_t llama_adapter_cvec::get_n_nodes() const {
    if (layer_start < 0 || layer_end < layer_start || tensors.empty()) {
        return 0;
    }
    uint32_t n_active = 0;
    for (size_t il = 1; il < tensors.size(); ++il) {
        if ((int32_t) il >= layer_start && (int32_t) il <= layer_end &&
                tensors[il] != nullptr &&
                (il >= layer_active.size() || layer_active[il])) {
            n_active++;
        }
    }
    // ADD uses 1 node/layer; PROJECT/PROJECT_POS uses up to 8 nodes/layer
    return n_active * (mode == LLAMA_CVEC_MODE_ADD ? 1u : 8u);
}

ggml_tensor * llama_adapter_cvec::build_project_graph(
        ggml_context * ctx,
        ggml_tensor * cur,
        ggml_tensor * layer_dir,
        ggml_tensor * layer_dir_t,
        enum llama_cvec_mode mode) {
    GGML_ASSERT(layer_dir != nullptr && layer_dir_t != nullptr);

    const int64_t ne0 = cur->ne[0];
    const int64_t ne1 = cur->ne[1];
    const int64_t ne2 = cur->ne[2];
    const int64_t ne3 = cur->ne[3];

    ggml_tensor * cur_c = ggml_is_contiguous(cur) ? cur : ggml_cont(ctx, cur);
    const bool flatten = (ne2 > 1 || ne3 > 1);
    ggml_tensor * x2d = flatten
        ? ggml_reshape_2d(ctx, cur_c, ne0, ne1 * ne2 * ne3)
        : cur_c;

    ggml_tensor * dots = ggml_mul_mat(ctx, layer_dir, x2d);
    if (mode == LLAMA_CVEC_MODE_PROJECT_POS) {
        dots = ggml_relu(ctx, dots);
    }

    ggml_tensor * proj = ggml_mul_mat(ctx, layer_dir_t, dots);
    if (flatten) {
        proj = ggml_reshape_4d(ctx, proj, ne0, ne1, ne2, ne3);
    }

    return ggml_sub(ctx, cur, proj);
}

int32_t llama_adapter_cvec::orthonormalize_layer(
        const float * src,
        int32_t n_embd,
        int32_t n_dir,
        float scale,
        float * out_d,
        float * out_dt) {
    const size_t layer_stride = (size_t) n_embd * (size_t) n_dir;
    std::fill(out_d,  out_d  + layer_stride, 0.0f);
    std::fill(out_dt, out_dt + layer_stride, 0.0f);

    int32_t n_valid = 0;
    for (int32_t j = 0; j < n_dir; ++j) {
        const float * col_src = src + (size_t) j * n_embd;
        float * dst = out_d + (size_t) j * n_embd;
        std::memcpy(dst, col_src, (size_t) n_embd * sizeof(float));

        for (int32_t p = 0; p < j; ++p) {
            const float * prev = out_d + (size_t) p * n_embd;
            double dot = 0.0;
            for (int32_t i = 0; i < n_embd; ++i) {
                dot += (double) dst[i] * (double) prev[i];
            }
            if (dot != 0.0) {
                for (int32_t i = 0; i < n_embd; ++i) {
                    dst[i] = (float) ((double) dst[i] - dot * (double) prev[i]);
                }
            }
        }

        double norm2 = 0.0;
        for (int32_t i = 0; i < n_embd; ++i) {
            norm2 += (double) dst[i] * (double) dst[i];
        }
        if (norm2 > 1e-12) {
            const double inv_norm = 1.0 / std::sqrt(norm2);
            for (int32_t i = 0; i < n_embd; ++i) {
                dst[i] = (float) ((double) dst[i] * inv_norm);
            }
            n_valid++;
        } else {
            std::fill(dst, dst + n_embd, 0.0f);
        }
    }

    if (n_valid > 0 && scale != 0.0f) {
        for (int32_t i = 0; i < n_embd; ++i) {
            for (int32_t j = 0; j < n_dir; ++j) {
                out_dt[(size_t) i * n_dir + j] = scale * out_d[(size_t) j * n_embd + i];
            }
        }
    }

    return n_valid;
}

ggml_tensor * llama_adapter_cvec::apply_to(ggml_context * ctx, ggml_tensor * cur, int  il) const {
    ggml_tensor * layer_dir = tensor_for(il);
    if (layer_dir == nullptr) {
        return cur;
    }

    if (mode == LLAMA_CVEC_MODE_ADD) {
        return ggml_add(ctx, cur, layer_dir);
    }

    return build_project_graph(ctx, cur, layer_dir, tensor_t_for(il), mode);
}

bool llama_adapter_cvec::init(const llama_model & model, int32_t new_n_dir, enum llama_cvec_mode new_mode) {
    const auto & hparams = model.hparams;

    tensors.clear();
    tensors_t.clear();
    layer_active.clear();
    bufs.clear();
    ctxs.clear();

    const bool need_transpose = (new_mode != LLAMA_CVEC_MODE_ADD);
    const size_t tensors_per_layer = need_transpose ? 2u : 1u;

    // create a context for each buffer type
    std::map<ggml_backend_buffer_type_t, ggml_context *> ctx_map;
    auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        auto it = ctx_map.find(buft);
        if (it == ctx_map.end()) {
            ggml_init_params params = {
                /*.mem_size   =*/ hparams.n_layer() * tensors_per_layer * ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            ggml_context * ctx = ggml_init(params);
            if (!ctx) {
                return nullptr;
            }

            ctx_map[buft] = ctx;
            ctxs.emplace_back(ctx);

            return ctx;
        }

        return it->second;
    };

    // make tensors
    tensors.reserve(hparams.n_layer());
    tensors.push_back(nullptr); // there's never a tensor for layer 0
    if (need_transpose) {
        tensors_t.reserve(hparams.n_layer());
        tensors_t.push_back(nullptr);
    }
    layer_active.assign(hparams.n_layer(), 0);

    for (size_t il = 1; il < hparams.n_layer(); il++) {
        ggml_backend_buffer_type_t buft = model.select_buft(il);
        ggml_context * ctx = ctx_for_buft(buft);
        if (!ctx) {
            LLAMA_LOG_ERROR("%s: failed to allocate context for control vector\n", __func__);
            return false;
        }
        if (need_transpose) {
            ggml_tensor * t_dir   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hparams.n_embd, new_n_dir);
            ggml_tensor * t_dir_t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, new_n_dir, hparams.n_embd);
            tensors.push_back(t_dir);
            tensors_t.push_back(t_dir_t);
        } else {
            ggml_tensor * tensor = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hparams.n_embd);
            tensors.push_back(tensor);
        }
    }

    // allocate tensors / buffers and zero
    bufs.reserve(ctx_map.size());
    for (auto it : ctx_map) {
        ggml_backend_buffer_type_t buft = it.first;
        ggml_context * ctx = it.second;
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
        if (!buf) {
            LLAMA_LOG_ERROR("%s: failed to allocate buffer for control vector\n", __func__);
            return false;
        }
        ggml_backend_buffer_clear(buf, 0);
        bufs.emplace_back(buf);
    }

    n_dir = new_n_dir;
    mode  = new_mode;

    return true;
}

bool llama_adapter_cvec::apply(
        const llama_model & model,
        const float * data,
        size_t len,
        int32_t n_embd,
        int32_t il_start,
        int32_t il_end) {
    return apply_ex(model, data, len, n_embd, 1, il_start, il_end, LLAMA_CVEC_MODE_ADD, 1.0f);
}

bool llama_adapter_cvec::apply_ex(
        const llama_model & model,
        const float * data,
        size_t len,
        int32_t n_embd,
        int32_t new_n_dir,
        int32_t il_start,
        int32_t il_end,
        enum llama_cvec_mode new_mode,
        float new_scale) {
    const auto & hparams = model.hparams;

    if (data == nullptr) {
        // disable the current control vector (but leave allocated for later)
        layer_start = -1;
        layer_end   = -1;
        std::fill(layer_active.begin(), layer_active.end(), 0);
        version++;
        return true;
    }

    if (n_embd != (int) hparams.n_embd) {
        LLAMA_LOG_ERROR("%s: control vector n_embd does not match model\n", __func__);
        return false;
    }

    if (new_n_dir <= 0) {
        LLAMA_LOG_ERROR("%s: invalid control vector direction count %d\n", __func__, new_n_dir);
        return false;
    }

    if (new_mode == LLAMA_CVEC_MODE_ADD && new_n_dir != 1) {
        LLAMA_LOG_ERROR("%s: additive control vector mode requires n_dir == 1 (got %d)\n", __func__, new_n_dir);
        return false;
    }

    if (new_mode != LLAMA_CVEC_MODE_ADD &&
            new_mode != LLAMA_CVEC_MODE_PROJECT &&
            new_mode != LLAMA_CVEC_MODE_PROJECT_POS) {
        LLAMA_LOG_ERROR("%s: unknown control vector mode %d\n", __func__, (int) new_mode);
        return false;
    }

    const bool need_reinit = tensors.empty() || n_dir != new_n_dir || mode != new_mode;
    if (need_reinit) {
        if (!init(model, new_n_dir, new_mode)) {
            return false;
        }
    }

    layer_start = il_start;
    layer_end   = il_end;
    scale       = new_scale;
    std::fill(layer_active.begin(), layer_active.end(), 0);

    const size_t layer_stride = (size_t) n_embd * (size_t) new_n_dir;

    if (new_mode == LLAMA_CVEC_MODE_ADD) {
        for (size_t il = 1; il < hparams.n_layer(); il++) {
            assert(tensors[il] != nullptr);

            const size_t off = (size_t) n_embd * (il - 1);
            if (off + (size_t) n_embd <= len) {
                bool nonzero = false;
                for (int32_t i = 0; i < n_embd; ++i) {
                    if (data[off + i] != 0.0f) {
                        nonzero = true;
                        break;
                    }
                }
                ggml_backend_tensor_set(tensors[il], data + off, 0, (size_t) n_embd * ggml_element_size(tensors[il]));
                layer_active[il] = nonzero ? 1 : 0;
            }
        }
    } else {
        std::vector<float> ortho(layer_stride, 0.0f);
        std::vector<float> ortho_t(layer_stride, 0.0f);

        for (size_t il = 1; il < hparams.n_layer(); il++) {
            assert(tensors[il] != nullptr && tensors_t[il] != nullptr);

            const size_t off = layer_stride * (il - 1);
            if (off + layer_stride > len) {
                continue;
            }

            const int32_t n_valid = orthonormalize_layer(
                    data + off, n_embd, new_n_dir, new_scale, ortho.data(), ortho_t.data());

            if (n_valid > 0 && new_scale != 0.0f) {
                ggml_backend_tensor_set(tensors[il],   ortho.data(),   0, layer_stride * sizeof(float));
                ggml_backend_tensor_set(tensors_t[il], ortho_t.data(), 0, layer_stride * sizeof(float));
                layer_active[il] = 1;
            }
        }
    }

    version++;
    return true;
}

// lora

llama_adapter_lora_weight * llama_adapter_lora::get_weight(ggml_tensor * w) {
    const std::string name(w->name);

    const auto pos = ab_map.find(name);
    if (pos != ab_map.end()) {
        return &pos->second;
    }

    return nullptr;
}

static void llama_adapter_lora_init_impl(llama_model & model, FILE * file, llama_adapter_lora & adapter) {
    ggml_context * ctx_init;
    gguf_init_params meta_gguf_params = {
        /* .no_alloc = */ true,
        /* .ctx      = */ &ctx_init,
    };

    gguf_context_ptr ctx_gguf { gguf_init_from_file_ptr(file, meta_gguf_params) };
    if (!ctx_gguf) {
        throw std::runtime_error("failed to load lora adapter from file");
    }

    ggml_context_ptr ctx { ctx_init };

    // must come after gguf_init_from_file_ptr, the llama_file constructor moves the file position
    llama_file gguf_file(file);

    // check metadata
    {
        const gguf_context * gguf_ctx = ctx_gguf.get();

        LLAMA_LOG_INFO("%s: Dumping metadata keys/values.\n", __func__);

        // get metadata as string
        for (int i = 0; i < gguf_get_n_kv(gguf_ctx); i++) {
            gguf_type type = gguf_get_kv_type(gguf_ctx, i);
            const std::string type_name =
                type == GGUF_TYPE_ARRAY
                ? format("%s[%s,%zu]", gguf_type_name(type), gguf_type_name(gguf_get_arr_type(gguf_ctx, i)), gguf_get_arr_n(gguf_ctx, i))
                : gguf_type_name(type);
            const char * name = gguf_get_key(gguf_ctx, i);
            const std::string value = gguf_kv_to_str(gguf_ctx, i);

            if (type != GGUF_TYPE_ARRAY) {
                adapter.gguf_kv.emplace(name, value);
            }

            const size_t MAX_VALUE_LEN = 40;
            std::string print_value = value.size() > MAX_VALUE_LEN ? format("%s...", value.substr(0, MAX_VALUE_LEN - 3).c_str()) : value;
            replace_all(print_value, "\n", "\\n");

            LLAMA_LOG_INFO("%s: - kv %3d: %42s %-16s = %s\n", __func__, i, name, type_name.c_str(), print_value.c_str());
        }

        auto get_kv_str = [&](const std::string & key) -> std::string {
            int id = gguf_find_key(gguf_ctx, key.c_str());
            return id < 0 ? "" : std::string(gguf_get_val_str(gguf_ctx, id));
        };
        auto get_kv_f32 = [&](const std::string & key) -> float {
            int id = gguf_find_key(gguf_ctx, key.c_str());
            return id < 0 ? 0.0f : gguf_get_val_f32(gguf_ctx, id);
        };
        LLM_KV llm_kv = LLM_KV(LLM_ARCH_UNKNOWN);

        auto general_type = get_kv_str(llm_kv(LLM_KV_GENERAL_TYPE));
        if (general_type != "adapter") {
            throw std::runtime_error("expect general.type to be 'adapter', but got: " + general_type);
        }

        auto general_arch_str = get_kv_str(llm_kv(LLM_KV_GENERAL_ARCHITECTURE));
        auto general_arch = llm_arch_from_string(general_arch_str);
        if (general_arch != model.arch) {
            throw std::runtime_error("model arch and LoRA arch mismatch");
        }

        auto adapter_type = get_kv_str(llm_kv(LLM_KV_ADAPTER_TYPE));
        if (adapter_type != "lora") {
            throw std::runtime_error("expect adapter.type to be 'lora', but got: " + adapter_type);
        }

        adapter.alpha = get_kv_f32(llm_kv(LLM_KV_ADAPTER_LORA_ALPHA));

        // parse alora invocation sequence vector
        const auto & key = llm_kv(LLM_KV_ADAPTER_ALORA_INVOCATION_TOKENS);
        const int kid = gguf_find_key(ctx_gguf.get(), key.c_str());
        if (kid >= 0) {
            if (gguf_get_kv_type(ctx_gguf.get(), kid) != GGUF_TYPE_ARRAY) {
                throw std::runtime_error("invalid gguf type for " + key);
            }
            const auto arr_type = gguf_get_arr_type(ctx_gguf.get(), kid);
            if (arr_type != GGUF_TYPE_UINT32) {
                throw std::runtime_error("invalid gguf element type for " + key);
            }
            const size_t seq_len = gguf_get_arr_n(ctx_gguf.get(), kid);
            const void * data = gguf_get_arr_data(ctx_gguf.get(), kid);
            adapter.alora_invocation_tokens.resize(seq_len);
            std::copy(
                (const llama_token *)data,
                (const llama_token *)data + seq_len,
                adapter.alora_invocation_tokens.begin());
        }
    }

    int n_tensors = gguf_get_n_tensors(ctx_gguf.get());

    // contexts for each buffer type
    std::map<ggml_backend_buffer_type_t, ggml_context *> ctx_map;
    auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        auto it = ctx_map.find(buft);
        if (it == ctx_map.end()) {
            // add a new context
            ggml_init_params params = {
                /*.mem_size   =*/ n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };
            ggml_context * buft_ctx = ggml_init(params);
            if (!buft_ctx) {
                return nullptr;
            }
            ctx_map[buft] = buft_ctx;
            adapter.ctxs.emplace_back(buft_ctx);
            return buft_ctx;
        };
        return it->second;
    };

    // bundle lora_a and lora_b into pairs
    std::map<std::string, llama_adapter_lora_weight> ab_map;
    auto str_endswith = [](const std::string & str, const std::string & suffix) {
        return str.size() >= suffix.size() && str.compare(str.size()-suffix.size(), suffix.size(), suffix) == 0;
    };

    for (ggml_tensor * cur = ggml_get_first_tensor(ctx.get()); cur; cur = ggml_get_next_tensor(ctx.get(), cur)) {
        std::string name(cur->name);
        if (str_endswith(name, ".lora_a")) {
            replace_all(name, ".lora_a", "");
            if (ab_map.find(name) == ab_map.end()) {
                ab_map[name] = llama_adapter_lora_weight(cur, nullptr);
            } else {
                ab_map[name].a = cur;
            }
        } else if (str_endswith(name, ".lora_b")) {
            replace_all(name, ".lora_b", "");
            if (ab_map.find(name) == ab_map.end()) {
                ab_map[name] = llama_adapter_lora_weight(nullptr, cur);
            } else {
                ab_map[name].b = cur;
            }
        } else if (str_endswith(name, "_norm.weight")) {
            // TODO: add support for norm vector
            // for now, we don't really care because most adapters still work fine without it
            continue;
        } else {
            throw std::runtime_error("LoRA tensor '" + name + "' has unexpected suffix");
        }
    }

    // get extra buffer types of the CPU
    // TODO: a more general solution for non-CPU extra buft should be implemented in the future
    //       ref: https://github.com/ggml-org/llama.cpp/pull/12593#pullrequestreview-2718659948
    std::vector<ggml_backend_buffer_type_t> buft_extra;
    {
        auto * cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (!cpu_dev) {
            throw std::runtime_error(format("%s: no CPU backend found", __func__));
        }
        auto * cpu_reg = ggml_backend_dev_backend_reg(cpu_dev);

        auto ggml_backend_dev_get_extra_bufts_fn = (ggml_backend_dev_get_extra_bufts_t)
            ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_dev_get_extra_bufts");

        if (ggml_backend_dev_get_extra_bufts_fn) {
            ggml_backend_buffer_type_t * extra_bufts = ggml_backend_dev_get_extra_bufts_fn(cpu_dev);
            while (extra_bufts && *extra_bufts) {
                buft_extra.emplace_back(*extra_bufts);
                ++extra_bufts;
            }
        }
    }

    // add tensors
    for (auto & it : ab_map) {
        const std::string & name = it.first;
        llama_adapter_lora_weight & w = it.second;
        bool is_token_embd = str_endswith(name, "token_embd.weight");

        if (!w.a || !w.b) {
            throw std::runtime_error("LoRA tensor pair for '" + name + "' is missing one component");
        }

        // device buft and device ctx
        const auto * model_tensor = model.get_tensor(name.c_str());
        if (!model_tensor) {
            throw std::runtime_error("LoRA tensor '" + name + "' does not exist in base model (hint: maybe wrong base model?)");
        }

        auto * buft = ggml_backend_buffer_get_type(model_tensor->buffer);

        // do not load loras to extra buffer types (i.e. bufts for repacking) -> use the CPU in that case
        for (auto & ex : buft_extra) {
            if (ex == buft) {
                LLAMA_LOG_WARN("%s: lora for '%s' cannot use buft '%s', fallback to CPU\n", __func__, model_tensor->name, ggml_backend_buft_name(buft));

                auto * cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
                if (!cpu_dev) {
                    throw std::runtime_error(format("%s: no CPU backend found", __func__));
                }
                buft = ggml_backend_dev_buffer_type(cpu_dev);

                break;
            }
        }

        LLAMA_LOG_DEBUG("%s: lora for '%s' -> '%s'\n", __func__, model_tensor->name, ggml_backend_buft_name(buft));

        ggml_context * dev_ctx = ctx_for_buft(buft);
        // validate tensor shape
        if (is_token_embd) {
            // expect B to be non-transposed, A and B are flipped; see llm_build_inp_embd()
            if (model_tensor->ne[0] != w.b->ne[1] || model_tensor->ne[1] != w.a->ne[1]) {
                throw std::runtime_error("tensor '" + name + "' has incorrect shape (hint: maybe wrong base model?)");
            }
        } else {
            if (model_tensor->ne[0] != w.a->ne[0] || model_tensor->ne[1] != w.b->ne[1]) {
                throw std::runtime_error("tensor '" + name + "' has incorrect shape (hint: maybe wrong base model?)");
            }
            if (w.a->ne[1] != w.b->ne[0]) {
                throw std::runtime_error("lora_a tensor is not transposed (hint: adapter from \"finetune\" example is no longer supported)");
            }
        }

        // save tensor to adapter
        ggml_tensor * tensor_a = ggml_dup_tensor(dev_ctx, w.a);
        ggml_tensor * tensor_b = ggml_dup_tensor(dev_ctx, w.b);
        ggml_set_name(tensor_a, w.a->name);
        ggml_set_name(tensor_b, w.b->name);
        adapter.ab_map[name] = llama_adapter_lora_weight(tensor_a, tensor_b);
    }

    // allocate tensors / buffers and zero
    {
        adapter.ctxs.reserve(ctx_map.size());
        adapter.bufs.reserve(ctx_map.size());
        for (auto & it : ctx_map) {
            ggml_backend_buffer_type_t buft = it.first;
            ggml_context * ctx_dev = it.second;
            ggml_backend_buffer_ptr buf { ggml_backend_alloc_ctx_tensors_from_buft(ctx_dev, buft) };
            if (!buf) {
                throw std::runtime_error("failed to allocate buffer for lora adapter\n");
            }
            LLAMA_LOG_INFO("%s: %10s LoRA buffer size = %8.2f MiB\n", __func__, ggml_backend_buffer_name(buf.get()), ggml_backend_buffer_get_size(buf.get())/1024.0/1024.0);
            adapter.bufs.emplace_back(std::move(buf));
        }
    }

    // set tensor data
    {
        std::vector<uint8_t> read_buf;
        auto set_tensor = [&](ggml_tensor * orig, ggml_tensor * dev) {
            const size_t offs = gguf_get_data_offset(ctx_gguf.get()) + gguf_get_tensor_offset(ctx_gguf.get(), gguf_find_tensor(ctx_gguf.get(), orig->name));
            const size_t size = ggml_nbytes(orig);
            if (offs + size < offs || offs + size > gguf_file.size()) {
                throw std::runtime_error(format("LoRA tensor '%s' data is not within the file bounds, file is corrupted or incomplete", orig->name));
            }
            read_buf.resize(size);
            gguf_file.seek(offs, SEEK_SET);
            gguf_file.read_raw(read_buf.data(), size);
            ggml_backend_tensor_set(dev, read_buf.data(), 0, size);
        };
        for (auto & it : adapter.ab_map) {
            auto orig = ab_map[it.first];
            auto dev  = it.second;
            set_tensor(orig.a, dev.a);
            set_tensor(orig.b, dev.b);
        }
    }

    llama_adapter_lora_set_digest(adapter);

    // register adapter with model
    model.loras.insert(&adapter);

    LLAMA_LOG_INFO("%s: loaded %zu tensors from lora file\n", __func__, adapter.ab_map.size()*2);
}

llama_adapter_lora * llama_adapter_lora_init(llama_model * model, const char * path_lora) {
    LLAMA_LOG_INFO("%s: loading lora adapter from '%s' ...\n", __func__, path_lora);

    FILE * file = ggml_fopen(path_lora, "rb");
    if (!file) {
        LLAMA_LOG_ERROR("%s: failed to open '%s': %s\n", __func__, path_lora, strerror(errno));
        return nullptr;
    }

    llama_adapter_lora * adapter = llama_adapter_lora_init_from_file_ptr(model, file);
    fclose(file);

    return adapter;
}

llama_adapter_lora * llama_adapter_lora_init_from_file_ptr(llama_model * model, FILE * file) {
    if (!file) {
        LLAMA_LOG_ERROR("%s: file is NULL\n", __func__);
        return nullptr;
    }

    llama_adapter_lora * adapter = new llama_adapter_lora(model);

    try {
        llama_adapter_lora_init_impl(*model, file, *adapter);
        return adapter;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: failed to apply lora adapter: %s\n", __func__, err.what());

        delete adapter;
    }

    return nullptr;
}

int32_t llama_adapter_meta_val_str(const llama_adapter_lora * adapter, const char * key, char * buf, size_t buf_size) {
    const auto & it = adapter->gguf_kv.find(key);
    if (it == adapter->gguf_kv.end()) {
        if (buf_size > 0) {
            buf[0] = '\0';
        }
        return -1;
    }
    return snprintf(buf, buf_size, "%s", it->second.c_str());
}

int32_t llama_adapter_meta_count(const llama_adapter_lora * adapter) {
    return (int)adapter->gguf_kv.size();
}

int32_t llama_adapter_meta_key_by_index(const llama_adapter_lora * adapter, int i, char * buf, size_t buf_size) {
    if (i < 0 || i >= (int)adapter->gguf_kv.size()) {
        if (buf_size > 0) {
            buf[0] = '\0';
        }
        return -1;
    }
    auto it = adapter->gguf_kv.begin();
    std::advance(it, i);
    return snprintf(buf, buf_size, "%s", it->first.c_str());
}

int32_t llama_adapter_meta_val_str_by_index(const llama_adapter_lora * adapter, int32_t i, char * buf, size_t buf_size) {
    if (i < 0 || i >= (int)adapter->gguf_kv.size()) {
        if (buf_size > 0) {
            buf[0] = '\0';
        }
        return -1;
    }
    auto it = adapter->gguf_kv.begin();
    std::advance(it, i);
    return snprintf(buf, buf_size, "%s", it->second.c_str());
}

void llama_adapter_meta_digest(const llama_adapter_lora * adapter, uint8_t * out) {
    GGML_ASSERT(adapter != nullptr);
    GGML_ASSERT(out != nullptr);
    memcpy(out, adapter->digest.data(), adapter->digest.size());
}

void llama_adapter_lora_free(llama_adapter_lora * adapter) {
    if (adapter == nullptr) {
        return;
    }

    if (adapter->model != nullptr) {
        adapter->model->loras.erase(adapter);
        adapter->model = nullptr;
    }

    delete adapter;
}

uint64_t llama_adapter_get_alora_n_invocation_tokens(const struct llama_adapter_lora * adapter) {
    if (!adapter) {
        return 0;
    }
    return adapter->alora_invocation_tokens.size();
}

const llama_token * llama_adapter_get_alora_invocation_tokens(const llama_adapter_lora * adapter) {
    GGML_ASSERT(adapter);
    return adapter->alora_invocation_tokens.data();
}
