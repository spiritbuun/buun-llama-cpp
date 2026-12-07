#pragma once

#include "common.cuh"

void ggml_cuda_op_dflash2_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_dflash2_conv_add_rms_mul(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * conv,
        const ggml_tensor * residual,
        ggml_tensor * add_dst,
        const ggml_tensor * gamma,
        float eps,
        ggml_tensor * norm_dst);
void ggml_cuda_op_dflash2_greedy_selector(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * scalar_logits,
        const ggml_tensor * candidates_local,
        const ggml_tensor * draft_vocab,
        const int32_t * anchor_ptr,
        const ggml_tensor * projected,
        const ggml_tensor * succ_tbl,
        const ggml_tensor * pred_tbl,
        ggml_tensor * all_paths,
        const ggml_tensor * precomputed_unary = nullptr);
bool ggml_cuda_op_dflash2_attn_f16(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * dst,
        int q_start,
        int n_q_live);
