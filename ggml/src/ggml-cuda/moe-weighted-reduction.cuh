#include "common.cuh"

// The long form spans 2*k + 1 nodes. ggml_can_fuse_subgraph() accepts at most
// 31 nodes, so k <= 15; larger values use the per-operation path.
static constexpr int MOE_WEIGHTED_REDUCTION_MAX_EXPERTS = 15;

void ggml_cuda_op_moe_weighted_reduction(ggml_backend_cuda_context & ctx,
                                         const ggml_tensor *         experts,
                                         const ggml_tensor *         expert_scale,
                                         const ggml_tensor *         weights,
                                         ggml_tensor *               dst);

// Fused shared-expert gate dot (F32/BF16 [C, 1] x [C, T]) -> sigmoid -> mul(shexp) -> add(moe_out).
bool ggml_cuda_op_shared_expert_gate_add(ggml_backend_cuda_context & ctx,
                                         const ggml_tensor *         w,
                                         const ggml_tensor *         x,
                                         const ggml_tensor *         shexp,
                                         const ggml_tensor *         moe_out,
                                         ggml_tensor *               dst,
                                         bool                        round_x_bf16 = false);

// Fused T=1 Q4_K/Q6_K down_exps MUL_MAT_ID + deterministic weighted expert reduction.
bool ggml_cuda_mmvq_moe_down_reduce(ggml_backend_cuda_context & ctx,
                                    const ggml_tensor *         down_w,
                                    const ggml_tensor *         down_x,
                                    const ggml_tensor *         down_ids,
                                    const ggml_tensor *         expert_scale,
                                    const ggml_tensor *         weights,
                                    ggml_tensor *               dst);
