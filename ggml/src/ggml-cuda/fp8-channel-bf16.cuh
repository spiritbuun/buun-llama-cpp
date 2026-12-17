#pragma once

#include "common.cuh"

// Dynamic channel-FP8 with the ordinary executor's BF16 activation rounding.
// The caller must validate graph uses and storage before skipping SwiGLU.
// A declined operation launches no work and leaves the ordinary path intact.
bool ggml_cuda_mul_mat_fp8_channel_bf16(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, bool fuse_swiglu = false);

// Row-scaled FP8 E4M3 x F32 Tensor-Core m16n8k16 FP16 MMA GEMV for small T (1..16),
// with optional DSV4_HC_POST 4-stream inject epilogue and L2 evict-first / evict-last hints.
bool ggml_cuda_op_mul_mat_fp8_row_t8_mma(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * scale,
        ggml_tensor * dst,
        const ggml_tensor * hc_res = nullptr,
        const ggml_tensor * hc_inj = nullptr,
        float hc_inj_scale = 0.0f,
        const float * attn_gate = nullptr,
        int attn_gate_ne0 = 0,
        int attn_gate_s1 = 0);

// Zero-copy multi-GEMV fusion for 2..4 consecutive row-scaled FP8 E4M3 projections sharing src1
// (e.g. wqkv + wqkv_gate, wq + wk + wv, ple_key + ple_value).
bool ggml_cuda_op_mul_mat_fp8_row_t8_mma_multi(
        ggml_backend_cuda_context & ctx,
        int n_mats,
        ggml_tensor * const * mms);

// Fused row-scaled FP8 E4M3 gate + up + SwiGLU (T=1..16).
bool ggml_cuda_op_mul_mat_fp8_row_t8_mma_swiglu(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * up_mm,
        const ggml_tensor * gate_mm,
        const ggml_tensor * src1,
        ggml_tensor * dst);

// Fast prefill (T > 16) path for row-scaled FP8 E4M3: unpack to BF16 + cuBLAS GemmEx + row scale.
bool ggml_cuda_op_mul_mat_fp8_row_prefill(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * scale,
        ggml_tensor * dst);

// Per-context zero-launch FP16 shadow of the latest dsv4_hc_mix_up F32 output on stream 0,
// consumed directly by downstream Ampere T=2..16 FP8 MMA matmuls (attn_qkv, shexp, lm_head).
void *       ggml_cuda_hc_mix_f16_acquire(ggml_backend_cuda_context & ctx, int64_t n_elems, cudaStream_t stream, const void * exclude_ptr = nullptr);
void         ggml_cuda_hc_mix_f16_publish(ggml_backend_cuda_context & ctx, const ggml_tensor * dst, int stream_no, void * ptr, int64_t n_elems);
const void * ggml_cuda_hc_mix_f16_lookup(ggml_backend_cuda_context & ctx, const ggml_tensor * src, int stream_no);
void         ggml_cuda_hc_mix_f16_invalidate(ggml_backend_cuda_context & ctx, const ggml_tensor * written_dst, bool broad_write);
void         ggml_cuda_hc_mix_f16_clear(ggml_backend_cuda_context & ctx);

extern "C" bool ggml_cuda_quantize_bf16_to_fp8_row(
        const void * src_bf16,
        void * dst_fp8,
        void * dst_scale_f32,
        int64_t n_rows,
        int64_t n_cols);

extern "C" bool ggml_cuda_quantize_bf16_rows_to_fp8_row(
        const void * src_bf16,
        const int32_t * row_ids_host,
        void * dst_fp8,
        void * dst_scale_f32,
        int64_t n_rows,
        int64_t n_cols);

extern "C" bool ggml_cuda_quantize_bf16_rows_scatter_to_fp8_row(
        const void * src_bf16,
        const int32_t * src_rows_dev,
        const int32_t * dst_slots_dev,
        void * dst_fp8,
        void * dst_scale_f32,
        int64_t n_updates,
        int64_t n_cols);

extern "C" bool ggml_cuda_copy_fp8_rows_scatter(
        const void * src_fp8,
        const void * src_scale_f32,
        const int32_t * src_rows_dev,
        const int32_t * dst_slots_dev,
        void * dst_fp8,
        void * dst_scale_f32,
        int64_t n_updates,
        int64_t n_cols);

extern "C" bool ggml_cuda_copy_bytes_rows_scatter(
        const void * src,
        const int32_t * src_rows_dev,
        const int32_t * dst_slots_dev,
        void * dst,
        int64_t n_updates,
        int64_t row_bytes);
