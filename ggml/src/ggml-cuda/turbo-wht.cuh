#include "common.cuh"

void ggml_cuda_op_turbo_wht(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
void ggml_cuda_op_turbo_wht_gate(ggml_backend_cuda_context & ctx, const ggml_tensor * x,
                                 const ggml_tensor * mu, const ggml_tensor * gate, ggml_tensor * dst);
#endif
