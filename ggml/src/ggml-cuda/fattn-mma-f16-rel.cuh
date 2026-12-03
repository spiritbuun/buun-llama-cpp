#pragma once

#include "common.cuh"

struct ggml_cuda_fattn_rel_bias_onfly {
    const ggml_tensor * w          = nullptr; // [16, n_ext] F32
    const ggml_tensor * r          = nullptr; // [16, n_head, T_total] F32
    const ggml_tensor * sinks      = nullptr; // [n_head, T_total] F32
    const void        * r_data     = nullptr; // overrides r->data if staged
    const void        * sinks_data = nullptr; // overrides sinks->data if staged
    bool                has_clip   = false;
    const ggml_tensor * clip_w     = nullptr;
    const ggml_tensor * clip_f     = nullptr;
    float               clip_eps   = 0.0f;
    float               clip_scale = 1.0f;
    float               clip_bias  = 0.0f;
};

bool ggml_cuda_flash_attn_ext_mma_f16_rel_supported(
        int device,
        const ggml_tensor * dst,
        const ggml_cuda_fattn_rel_bias_onfly * onfly = nullptr);

void ggml_cuda_flash_attn_ext_mma_f16_rel(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * dst,
        const ggml_cuda_fattn_rel_bias_onfly * onfly = nullptr);
