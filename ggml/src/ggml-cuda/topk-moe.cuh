#include "common.cuh"
#include "ggml.h"

#include <initializer_list>

// Rows that one CUDA block handles.
#define TOPK_MOE_ROWS_PER_BLOCK 8

struct ggml_cuda_topk_moe_args {
    bool sigmoid{};
    bool sqrt_softplus{};
    bool softmax{};
    bool delayed_softmax{};
    bool prob_bias{};
    bool norm{};
    bool norm_bias{};    // the weight sum gets SCALE (sum + bias) instead of CLAMP
    bool scale{};
};

void ggml_cuda_op_topk_moe(ggml_backend_cuda_context &     ctx,
                           const ggml_tensor *             logits,
                           ggml_tensor *                   weights,
                           ggml_tensor *                   ids,
                           const ggml_tensor *             clamp,
                           const ggml_tensor *             scale,
                           const ggml_tensor *             bias,
                           const ggml_cuda_topk_moe_args & args);

// Router matmul + top-k at decode, up to MMVF_F16_MULTI_MAX_TOKENS tokens.
bool ggml_cuda_router_topk_moe_supported(const ggml_tensor * mm);

// mm is the router MUL_MAT whose logits feed the gating op; the logits are still written to mm.
// Optional piggyback outputs allow Ampere MMA router to convert x (F32->F16) and compute shared-expert
// sigmoid gate on idle SMs in the same single-wave launch (zero marginal cost).
void ggml_cuda_op_router_topk_moe(ggml_backend_cuda_context &     ctx,
                                  const ggml_tensor *             mm,
                                  ggml_tensor *                   weights,
                                  ggml_tensor *                   ids,
                                  const ggml_tensor *             clamp,
                                  const ggml_tensor *             scale,
                                  const ggml_tensor *             bias,
                                  const ggml_cuda_topk_moe_args & args,
                                  const ggml_tensor *             shexp_gate_w    = nullptr,
                                  half *                          piggy_x_f16     = nullptr,
                                  float *                         piggy_shgate    = nullptr,
                                  bool *                          piggy_did_x_f16 = nullptr,
                                  bool *                          piggy_did_shg   = nullptr);

bool ggml_cuda_should_use_topk_moe(const ggml_tensor * gating_op,
                                   const ggml_tensor * weights,
                                   const ggml_tensor * logits,
                                   const ggml_tensor * ids);
