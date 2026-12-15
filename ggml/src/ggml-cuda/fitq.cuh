#pragma once

#include "common.cuh"

bool ggml_cuda_fitq_supports_mul_mat(const ggml_tensor * dst);
bool ggml_cuda_fitq_supports_mul_mat_id(const ggml_tensor * dst);
bool ggml_cuda_fitq_mul_mat_fast(const ggml_tensor * dst);
bool ggml_cuda_fitq_mul_mat_id_fast(const ggml_tensor * dst);

void ggml_cuda_mul_mat_fitq(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cuda_mul_mat_id_fitq(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
