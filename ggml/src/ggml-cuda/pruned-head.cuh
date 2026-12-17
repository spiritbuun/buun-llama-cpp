#pragma once

#include "common.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

// Exact pruned 4-bitplane Q6_K LM-head argmax (sm_80 / sm_86 / sm_89):
// Streams planes 0+1 (127 MB vs 417 MB Q6_K) through b1 XOR-POPC tensor cores,
// seeds top-16 exact Q6_K rows for a tight lower bound, prunes ~90-99% of vocab rows
// with mathematically sound Cauchy-Schwarz upper bounds across planes 2 and 3, and
// verifies every remaining survivor with exact Q6_K dot products.
// Returns true if executed, false to fall back to standard MUL_MAT + ARGMAX.
bool ggml_cuda_op_pruned_head_q6k_argmax(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * w,
        const ggml_tensor * x,
        ggml_tensor * am);

void ggml_cuda_pruned_head_free_device(int device);

#endif
