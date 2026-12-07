#include "common.cuh"

// The long form spans 2*k + 1 nodes. ggml_can_fuse_subgraph() accepts at most
// 31 nodes, so k <= 15; larger values use the per-operation path.
static constexpr int MOE_WEIGHTED_REDUCTION_MAX_EXPERTS = 15;

void ggml_cuda_op_moe_weighted_reduction(ggml_backend_cuda_context & ctx,
                                         const ggml_tensor *         experts,
                                         const ggml_tensor *         expert_scale,
                                         const ggml_tensor *         weights,
                                         ggml_tensor *               dst);

// Fused shared-expert gate dot (F32/BF16 [C, 1] x [C, T]) -> sigmoid -> mul(shexp) -> add(moe_out),
// with optional trailing HC post-inject epilogue (dst = hc_res + val * 2*sigmoid(hc_inj_scale * hc_inj)).
bool ggml_cuda_op_shared_expert_gate_add(ggml_backend_cuda_context & ctx,
                                         const ggml_tensor *         w,
                                         const ggml_tensor *         x,
                                         const ggml_tensor *         shexp,
                                         const ggml_tensor *         moe_out,
                                         ggml_tensor *               dst,
                                         bool                        round_x_bf16 = false,
                                         const ggml_tensor *         hc_residual = nullptr,
                                         const ggml_tensor *         hc_inject = nullptr,
                                         float                       hc_inject_scale = 0.0f);

// Fused Q4_K/Q6_K/Q8_0 down_exps MUL_MAT_ID + deterministic weighted expert reduction,
// with optional trailing shared-expert gate add and HC post-inject epilogue (T=1..8).
bool ggml_cuda_mmvq_moe_down_reduce(ggml_backend_cuda_context & ctx,
                                    const ggml_tensor *         down_w,
                                    const ggml_tensor *         down_x,
                                    const ggml_tensor *         down_ids,
                                    const ggml_tensor *         expert_scale,
                                    const ggml_tensor *         weights,
                                    ggml_tensor *               dst,
                                    const ggml_tensor *         shexp_gate_w = nullptr,
                                    const ggml_tensor *         shexp_gate_x = nullptr,
                                    const ggml_tensor *         shexp_out = nullptr,
                                    const ggml_tensor *         hc_residual = nullptr,
                                    const ggml_tensor *         hc_inject = nullptr,
                                    float                       hc_inject_scale = 0.0f);

// Fused Blackwell direct F32 x NVFP4 down_exps + per-expert scale + deterministic weighted
// reduction, with optional trailing shared-expert gate add and HC post-inject epilogue (T=1..8).
bool ggml_cuda_nvfp4_moe_down_reduce(ggml_backend_cuda_context & ctx,
                                     const ggml_tensor *         down_w,
                                     const ggml_tensor *         down_x,
                                     const ggml_tensor *         down_ids,
                                     const ggml_tensor *         expert_scale_table,
                                     const ggml_tensor *         weights,
                                     const ggml_tensor *         shexp_gate_w,
                                     const ggml_tensor *         shexp_gate_x,
                                     const ggml_tensor *         shexp_out,
                                     const ggml_tensor *         hc_residual,
                                     const ggml_tensor *         hc_inject,
                                     float                       hc_inject_scale,
                                     ggml_tensor *               dst,
                                     bool                        preload_before_sync = false,
                                     bool                        allow_bf16_act = true,
                                     bool                        x_is_bf16_interleaved = false);
