#pragma once

#include "common.cuh"

struct ggml_backend_cuda_context;
struct ggml_tensor;

// Dedicated Ampere (sm_80..86) native Q8_0 FlashAttention for DKQ=DV=256, GQA=8, 1 <= T <= 8.
// Uses single-launch split-K with atomic last-CTA merge (no separate fixup kernel), skips
// -inf masked KV cells without touching K/V, and reads Q8_0 blocks directly with zero F16 smem bloat.
bool ggml_cuda_qsa_attn_q8_d256(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// Zero-SMEM warp-per-row fused RMSNorm + MUL(norm_w) + IMRoPE/NeoX-RoPE + FWHT (+ optional Q8_0 SET_ROWS).
// Eliminates intermediate Q/K global writes & launches on QSA layers (D=128 or D=256, n_dims % 64 == 0).
bool ggml_cuda_op_rms_norm_mul_rope_fwht(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * rms_norm,
        const ggml_tensor * mul,
        const ggml_tensor * rope,
        ggml_tensor * fwht_dst,
        ggml_tensor * set_rows_q8 = nullptr);
