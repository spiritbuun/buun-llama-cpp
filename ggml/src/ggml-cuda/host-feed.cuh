#include "common.cuh"

bool ggml_cuda_host_feed_supported(const ggml_tensor * op);
void ggml_cuda_op_host_feed(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
