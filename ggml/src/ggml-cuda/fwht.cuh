#include "common.cuh"

bool ggml_cuda_op_mul_mat_use_fwht(const struct ggml_tensor * op);

// Returns whether the Fast Walsh-Hadamard transform could be used.
bool ggml_cuda_op_fwht(ggml_backend_cuda_context & ctx, const ggml_tensor * src, ggml_tensor * dst);
bool ggml_cuda_op_fwht_signed(ggml_backend_cuda_context & ctx, const ggml_tensor * src,
                              const ggml_tensor * signs, ggml_tensor * dst);
bool ggml_cuda_op_fwht_segments(ggml_backend_cuda_context & ctx,
                                const ggml_tensor * const * transforms, int count, ggml_tensor * dst);

// Bonsai's 1024-wide transform, directly into the MMVQ activation layout.
void ggml_cuda_fwht_q8_1(ggml_backend_cuda_context & ctx, const ggml_tensor * src,
                         const ggml_tensor * signs, void * dst);

// Fuses ternary embedding lookup, inverse rotation, and post-transform signs.
bool ggml_cuda_get_rows_fwht(ggml_backend_cuda_context & ctx, const ggml_tensor * rows,
                             const ggml_tensor * signs, ggml_tensor * dst);

// Fuses FWHT (N in {64, 128, 256}) directly into Q8_0 KV-cache SET_ROWS (eliminates DRAM round-trip + launch).
bool ggml_cuda_op_fwht_set_rows_q8_0(ggml_backend_cuda_context & ctx,
                                     const ggml_tensor * src, const ggml_tensor * idx,
                                     ggml_tensor * dst, int head_dim, int n_heads, int n_tokens);

// Fuses FWHT (N in {64, 128, 256}) with post-attention sigmoid gating: dst = fwht(src) * sigmoid(gate).
bool ggml_cuda_op_fwht_mul_sigmoid(ggml_backend_cuda_context & ctx,
                                   const ggml_tensor * src, const ggml_tensor * gate,
                                   ggml_tensor * dst, int head_dim);
