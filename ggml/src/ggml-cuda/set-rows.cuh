#pragma once

#include "common.cuh"

#define CUDA_SET_ROWS_BLOCK_SIZE 256

void ggml_cuda_op_set_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// Returns true iff a direct F16/BF16/F32 store into dst is equivalent to ggml_cuda_op_set_rows
// (i.e. neither TURBO_CERT_DUMP nor F16 TURBO_RAGGED_SCHEDULE round-trip applies).
bool ggml_cuda_set_rows_direct_store_eligible(const ggml_tensor * dst, int64_t ne00);
