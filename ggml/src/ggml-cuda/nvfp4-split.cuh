#pragma once

#include "common.cuh"

#include <cstdint>

struct ggml_backend_cuda_context;
struct ggml_tensor;

// Ampere (sm_80..86) split-layout NVFP4 MoE backend:
// Repacks immutable GPU block_nvfp4 MoE weights [K, M, E] in-place (0 extra VRAM) into per-expert
// separate contiguous codes [M, K/2] (adjacent nibble pairs) + scales [M, K/16] so decode/verify
// loads 128-bit coalesced uint4 chunks with zero warp shuffles and zero 32B sector overfetch.

bool ggml_cuda_nvfp4_split_is_repacked(const ggml_tensor * t);
bool ggml_cuda_nvfp4_split_has_fp16_scratch(ggml_backend_cuda_context & ctx, int64_t nelems);
bool ggml_cuda_nvfp4_split_prefill_fp16_enabled(int cc);
void ggml_cuda_nvfp4_split_get_router_piggyback(ggml_backend_cuda_context & ctx, half ** out_x_f16, float ** out_shgate);
void ggml_cuda_nvfp4_split_set_router_piggyback(
        ggml_backend_cuda_context & ctx,
        const void * x_data, int64_t K, int64_t n_tokens, int64_t s_x,
        const void * shgate_w_data, bool shgate_w_bf16);

// Repack one NVFP4 weight tensor [K, M, E] in-place from block_nvfp4 -> split (codes, scales),
// or unpack back from split -> block_nvfp4. Must run outside CUDA graph capture.
bool ggml_cuda_nvfp4_split_repack_inplace(ggml_backend_cuda_context & ctx, const ggml_tensor * t);
bool ggml_cuda_nvfp4_split_unpack_inplace(ggml_backend_cuda_context & ctx, const ggml_tensor * t);
bool ggml_cuda_nvfp4_split_unpack_inplace_stream(int device, const ggml_tensor * t, cudaStream_t st);

// Fused gate_up + SwiGLU (or up-only when gate == nullptr) on split-layout NVFP4 weights.
// Optional shexp_gate_w fuses the tiny shared-expert gate dot product into the x f32->f16 kernel (0 us marginal cost).
bool ggml_cuda_nvfp4_split_moe_gate_up(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * up_w,
        const ggml_tensor * gate_w,
        const ggml_tensor * x,
        const ggml_tensor * ids,
        const ggml_tensor * up_scale,
        const ggml_tensor * gate_scale,
        ggml_tensor * dst,
        ggml_glu_op glu_op,
        bool out_fp16_compact,
        const ggml_tensor * shexp_gate_w = nullptr);

// Fused down_exps + weighted reduction + optional shared-expert gate add + optional HC post-inject.
bool ggml_cuda_nvfp4_split_moe_down_reduce(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * down_w,
        const ggml_tensor * down_x,
        const ggml_tensor * down_ids,
        const ggml_tensor * expert_scale_table,
        const ggml_tensor * weights,
        const ggml_tensor * shexp_gate_w,
        const ggml_tensor * shexp_gate_x,
        const ggml_tensor * shexp_out,
        const ggml_tensor * hc_residual,
        const ggml_tensor * hc_inject,
        float hc_inject_scale,
        ggml_tensor * dst,
        bool x_is_fp16_compact);

// Generic unfused MUL_MAT_ID (any T >= 1, including prefill T > 16) on split-layout NVFP4 weights.
bool ggml_cuda_nvfp4_split_mul_mat_id(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * ids,
        ggml_tensor * dst);
