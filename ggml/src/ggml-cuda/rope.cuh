#include "common.cuh"

#define CUDA_ROPE_BLOCK_SIZE 256

void ggml_cuda_op_rope(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rope_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rope_back_concat(ggml_backend_cuda_context & ctx, ggml_tensor * rope, ggml_tensor * concat);

void ggml_cuda_op_rope_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * set_rows);

void ggml_cuda_op_rms_norm_mul_rope_fused(ggml_backend_cuda_context & ctx, ggml_tensor * rms_norm, ggml_tensor * mul, ggml_tensor * rope, ggml_tensor * set_rows, ggml_tensor * divide = nullptr);

// Wave 59A: Fused Q (RMS_NORM+MUL+ROPE -> F32) + K (RMS_NORM+MUL+ROPE+SET_ROWS -> F16) [+ optional V (SET_ROWS -> F16)].
// Executes all Q, K, and V CTAs concurrently after a single pdl_sync() on qkv.
bool ggml_cuda_op_qkv_norm_rope_set_rows_fused(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * q_norm, ggml_tensor * q_mul, ggml_tensor * q_rope,
        ggml_tensor * k_norm, ggml_tensor * k_mul, ggml_tensor * k_rope, ggml_tensor * k_set_rows,
        ggml_tensor * v_set_rows);

// Fused QSA kpool update (idx_dim=128, kpool=4, T<=8, n_new<=8, F16 cache):
// scatters raw key | zero into k_cache[k_idxs], then gathers 4 raw rows per new pool,
// computes exact left-associated mean, RMSNorm * norm_w, M-RoPE, and scatters pooled key into k_cache[new_pool_rep].
bool ggml_cuda_op_qsa_kpool_update(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * k_raw,
        const ggml_tensor * k_idxs,
        ggml_tensor       * k_cache_set1,
        const ggml_tensor * new_pool_idxs,
        const ggml_tensor * rms_norm,
        const ggml_tensor * norm_w,
        const ggml_tensor * rope,
        const ggml_tensor * new_pool_rep,
        ggml_tensor       * k_cache_set2);
