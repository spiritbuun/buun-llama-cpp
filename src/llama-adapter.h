#pragma once

#include "llama.h"

#include "ggml-cpp.h"

#include <array>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

// TODO: pimpl

//
// llama_adapter_cvec
//

struct llama_adapter_cvec {
    ggml_tensor * tensor_for(int il) const;
    ggml_tensor * tensor_t_for(int il) const;

    ggml_tensor * apply_to(ggml_context * ctx, ggml_tensor * cur, int  il) const;

    bool apply(
            const llama_model & model,
            const float * data,
            size_t len,
            int32_t n_embd,
            int32_t il_start,
            int32_t il_end);

    bool apply_ex(
            const llama_model & model,
            const float * data,
            size_t len,
            int32_t n_embd,
            int32_t n_dir,
            int32_t il_start,
            int32_t il_end,
            enum llama_cvec_mode mode,
            float scale);

    uint64_t get_version() const { return version; }

    uint32_t get_n_nodes() const;

    // Helpers exposed for unit testing (used directly by apply_ex / apply_to).
    static int32_t orthonormalize_layer(
            const float * src,
            int32_t n_embd,
            int32_t n_dir,
            float scale,
            float * out_d,
            float * out_dt);

    static ggml_tensor * build_project_graph(
            ggml_context * ctx,
            ggml_tensor * cur,
            ggml_tensor * layer_dir,
            ggml_tensor * layer_dir_t,
            enum llama_cvec_mode mode);

private:
    bool init(const llama_model & model, int32_t n_dir, enum llama_cvec_mode mode);

    int32_t layer_start = -1;
    int32_t layer_end   = -1;
    int32_t n_dir       = 1;
    enum llama_cvec_mode mode = LLAMA_CVEC_MODE_ADD;
    float   scale       = 1.0f;
    uint64_t version    = 0;

    std::vector<ggml_context_ptr> ctxs;
    std::vector<ggml_backend_buffer_ptr> bufs;

    std::vector<ggml_tensor *> tensors;      // per layer: [n_embd] (ADD) or [n_embd, n_dir] (PROJECT)
    std::vector<ggml_tensor *> tensors_t;    // per layer: [n_dir, n_embd] scaled transpose (PROJECT only)
    std::vector<uint8_t>       layer_active; // non-zero data present for layer il
};

using llama_adapter_cvec_ptr = std::shared_ptr<llama_adapter_cvec>;

//
// llama_adapter_lora
//

struct llama_adapter_lora_weight {
    ggml_tensor * a = nullptr;
    ggml_tensor * b = nullptr;

    // get actual scale based on rank and alpha
    float get_scale(float alpha, float adapter_scale) const {
        const float rank  = (float) b->ne[0];
        const float scale = alpha ? adapter_scale * alpha / rank : adapter_scale;
        return scale;
    }

    llama_adapter_lora_weight() = default;
    llama_adapter_lora_weight(ggml_tensor * a, ggml_tensor * b) : a(a), b(b) {}
};

struct llama_adapter_lora {
    llama_model * model = nullptr;

    // map tensor name to lora_a_b
    std::unordered_map<std::string, llama_adapter_lora_weight> ab_map;

    std::vector<ggml_context_ptr> ctxs;
    std::vector<ggml_backend_buffer_ptr> bufs;

    float alpha = 0.0f;

    // gguf metadata
    std::unordered_map<std::string, std::string> gguf_kv;

    // activated lora (aLoRA)
    std::vector<llama_token> alora_invocation_tokens;

    // SHA-256 over the execution-relevant adapter contents (see llama-adapter.cpp).
    std::array<uint8_t, 32> digest = {};

    explicit llama_adapter_lora(llama_model * model) : model(model) {}
    ~llama_adapter_lora() = default;

    llama_adapter_lora_weight * get_weight(ggml_tensor * w);

    uint32_t get_n_nodes() const {
        return ab_map.size() * 6u; // a, b, scale, add, 2 x mul_mat
    }
};

using llama_adapter_loras = std::unordered_map<llama_adapter_lora *, float>;
using llama_adapter_loras_ptr = std::unique_ptr<llama_adapter_loras>;

using llama_adapter_loras_ordered = std::vector<std::pair<llama_adapter_lora *, float>>;
using llama_adapter_loras_ordered_ptr = std::unique_ptr<llama_adapter_loras_ordered>;
