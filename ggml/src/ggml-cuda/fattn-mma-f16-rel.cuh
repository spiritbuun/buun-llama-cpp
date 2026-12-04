#pragma once

#include "common.cuh"

struct ggml_cuda_fattn_kv_minmax_cache {
    static constexpr int MAX_SLOTS = 4;
    struct entry {
        const void * mask_data  = nullptr;
        size_t       mask_bytes = 0;
        int64_t      ne01       = 0;
        int64_t      ne11       = 0;
        int64_t      ne33       = 0;
        size_t       nb1        = 0;
        size_t       nb3        = 0;
        int          ncols1     = 0;
        cudaStream_t stream     = nullptr;
        int2       * ptr        = nullptr;
    };
    entry   entries[MAX_SLOTS];
    int     n_entries = 0;
    int2  * slot_ptrs[MAX_SLOTS] = {};
    int     slot_cap_elems = 0;

    void invalidate_range(const void * ptr, size_t nbytes) {
        if (!ptr || nbytes == 0) {
            return;
        }
        const uintptr_t w0 = reinterpret_cast<uintptr_t>(ptr);
        const uintptr_t w1 = w0 + nbytes;
        for (int i = 0; i < n_entries; ++i) {
            auto & e = entries[i];
            if (!e.mask_data || e.mask_bytes == 0) {
                continue;
            }
            const uintptr_t e0 = reinterpret_cast<uintptr_t>(e.mask_data);
            const uintptr_t e1 = e0 + e.mask_bytes;
            if (w0 < e1 && e0 < w1) {
                e.mask_data  = nullptr;
                e.mask_bytes = 0;
                e.stream     = nullptr;
            }
        }
    }
};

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

bool ggml_cuda_flash_attn_ext_gqa_splitk_rel_supported(
        int device,
        const ggml_tensor * dst);

void ggml_cuda_flash_attn_ext_mma_f16_rel(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * dst,
        const ggml_cuda_fattn_rel_bias_onfly * onfly = nullptr,
        const ggml_tensor * gate_mul = nullptr,
        ggml_tensor * out_dst = nullptr,
        ggml_cuda_fattn_kv_minmax_cache * kv_cache = nullptr,
        bool gate_sigmoid = false,
        bool bf16_out = false,
        bool force_split = false);
