#include "common.cuh"

void ggml_cuda_argmax(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_argmax_top1_prob(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src_logits,
        const ggml_tensor * d2t,
        ggml_tensor * dst_tok,
        ggml_tensor * dst_prob);
