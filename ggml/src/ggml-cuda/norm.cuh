#include "common.cuh"

// gamma/beta (optional, [ne0] F32) fold a following MUL/ADD; the result then goes to out.
void ggml_cuda_op_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gamma = nullptr, const ggml_tensor * beta = nullptr, ggml_tensor * out = nullptr);

void ggml_cuda_op_group_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rms_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
void ggml_cuda_residual_rms_mul(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
#endif

void ggml_cuda_op_rms_norm_fused(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * dst,
        ggml_tensor * mul_tensor,
        bool retain_bf16_output = false);

void ggml_cuda_op_rms_norm_grouped_mul(
    ggml_backend_cuda_context & ctx, ggml_tensor * rms,
    ggml_tensor * gamma, ggml_tensor * dst);

void ggml_cuda_op_rms_norm_scale_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * scale_tensor);

void ggml_cuda_op_rms_norm_fused_add(ggml_backend_cuda_context & ctx,
                                     ggml_tensor *               dst,
                                     ggml_tensor *               mul_tensor,
                                     ggml_tensor *               add_tensor);

bool ggml_cuda_op_rms_norm_fused_add_rms_norm_mul(ggml_backend_cuda_context & ctx,
                                                  const ggml_tensor *         rms1,
                                                  const ggml_tensor *         mul1,
                                                  ggml_tensor *               add_tensor,
                                                  const ggml_tensor *         rms2,
                                                  ggml_tensor *               mul2);

void ggml_cuda_op_rms_norm_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_l2_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// [MUL by w ->] L2_NORM -> SCALE [-> MUL by f], w broadcasts over the rows, f is one value per channel/sample
void ggml_cuda_op_l2_clip(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * w, const ggml_tensor * l2_norm,
        const ggml_tensor * scale, const ggml_tensor * f, ggml_tensor * dst);

void ggml_cuda_op_l2_norm_pair(
        ggml_backend_cuda_context & ctx, ggml_tensor * q_dst, ggml_tensor * k_dst);

void ggml_cuda_op_rms_norm_silu(
        ggml_backend_cuda_context & ctx, const ggml_tensor * rms,
        const ggml_tensor * gamma, const ggml_tensor * gate, ggml_tensor * dst,
        const ggml_tensor * bf16_activation, bool sigmoid_gate = false);
