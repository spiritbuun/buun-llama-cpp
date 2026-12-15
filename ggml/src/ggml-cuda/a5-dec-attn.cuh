#pragma once
#include "common.cuh"

// a5 (GGML_A5_DEC_ATTN=1): flash-decoding attention for one query token per stream (D 256, GQA 8, f16 K/V, a KQ mask),
// split over a thread-block cluster per (stream, K/V head). Returns false (nothing launched) when it does not apply.
// GGML_A5_DEC_ATTN=10+n forces n CTAs per cluster (test only).
bool ggml_cuda_a5_dec_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
