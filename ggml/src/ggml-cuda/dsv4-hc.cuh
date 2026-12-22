#include "common.cuh"
#include "ggml.h"

void ggml_cuda_op_dsv4_hc_params(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_dsv4_hc_comb(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst, bool w_is_bf16 = false);
void ggml_cuda_op_dsv4_hc_up_pre_bf16_mma(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * w_up,
        const ggml_tensor * lo,
        ggml_tensor * pre,
        const float * lo_override = nullptr,
        void * mm_scratch = nullptr,
        bool pre_overlaps_lo = false);
void ggml_cuda_op_dsv4_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_dsv4_hc_post_rms_norm_inject(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * post,
        const ggml_tensor * rms,
        ggml_tensor * mul,
        const ggml_tensor * mul_src,
        bool retain_bf16,
        const ggml_tensor * w_inject = nullptr,
        ggml_tensor * inject_dst = nullptr,
        void * xn_dst_override = nullptr,
        float * inject_tmp = nullptr,
        bool r16 = false);
void ggml_cuda_op_dsv4_hc_mix(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * hc_post = nullptr);
bool ggml_cuda_dsv4_hc_mix_supported(const ggml_tensor * op);
bool ggml_cuda_dsv4_hc_pre_fused_supported(const ggml_tensor * rms, const ggml_tensor * mm, const ggml_tensor * params);
bool ggml_cuda_dsv4_hc_pre_apply_supported(const ggml_tensor * params, const ggml_tensor * hc_pre);
// hc_post feeding rms: a DSV4_HC_POST with comb whose output rms normalizes, computed by the same pass
bool ggml_cuda_dsv4_hc_post_fold_supported(const ggml_tensor * hc_post, const ggml_tensor * rms);
// rms -> mul: RMS_NORM of the DSV4_HC_PRE output times a weight row; x is the stream the hc_pre RMS_NORM reads
bool ggml_cuda_dsv4_hc_pre_norm_supported(const ggml_tensor * x, const ggml_tensor * hc_pre, const ggml_tensor * rms,
        const ggml_tensor * mul);
// hc_pre (optional): an ungated DSV4_HC_PRE reading pre from params, computed in the same launch
// hc_post (optional): a DSV4_HC_POST passing ggml_cuda_dsv4_hc_post_fold_supported, computed in the same launch
// norm (optional, needs hc_pre): the MUL passing ggml_cuda_dsv4_hc_pre_norm_supported, computed in the same launch
void ggml_cuda_op_dsv4_hc_pre_fused(ggml_backend_cuda_context & ctx,
        const ggml_tensor * rms, const ggml_tensor * mm, ggml_tensor * params, ggml_tensor * hc_pre,
        ggml_tensor * hc_post = nullptr, ggml_tensor * norm = nullptr);

void ggml_cuda_op_hc_combine_fused(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * residual, const ggml_tensor * block,
        const ggml_tensor * repeated, const ggml_tensor * inject,
        ggml_tensor * dst, bool use_repeated_block);

// Fused dilated depthwise 1D causal conv + transpose + SiLU (+ optional trailing +add0+add1) for Qwen4 PLE:
// padded [L_in, C, B] (F32, L_in = T + (K-1)*dil) x w [K, 1, C] (F32 or BF16) -> dst [C, T, B] (F32).
// compute_type matches standalone ggml_cuda_mul_mat_cublas operand precision (F32 or BF16).
bool ggml_cuda_op_ple_conv1d_dw_silu(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * padded, const ggml_tensor * w, ggml_tensor * dst,
        int64_t C, int64_t T, int64_t B, int64_t K, int64_t dil,
        ggml_type compute_type,
        const ggml_tensor * add0 = nullptr,
        const ggml_tensor * add1 = nullptr);

// Fused 3-stream hyper-connection read + RMSNorm + gain multiply:
//   sum[c, t] = dot(w_read[0..2], streams[0..2, c + t*D])
//   dst[c, t] = rsqrt(mean_c(sum^2) + eps) * sum[c, t] * norm_w[c]
bool ggml_cuda_op_nemochonk_hc_read_rms(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * w_read,
        const ggml_tensor * streams,
        const ggml_tensor * norm_w,
        ggml_tensor * dst,
        float eps);

// Fused 3-stream hyper-connection write (+ optional fused next read + RMSNorm + gain):
//   streams_out[s, col] = sum_k mix[k, s] * streams_in[k, col] + w_write[s] * update[col]
//   if read_dst != nullptr:
//     v[c, t] = dot(r_w[0..2], streams_out[0..2, c + t*D])
//     read_dst[c, t] = rsqrt(mean_c(v^2) + eps) * v[c, t] * norm_w[c]
bool ggml_cuda_op_nemochonk_hc_write(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * mix,
        const ggml_tensor * w_write,
        const ggml_tensor * streams_in,
        const ggml_tensor * update,
        ggml_tensor * streams_out,
        const ggml_tensor * r_w = nullptr,
        const ggml_tensor * norm_w = nullptr,
        ggml_tensor * read_dst = nullptr,
        float eps = 0.0f,
        const ggml_tensor * update2 = nullptr,
        const ggml_tensor * r_w2 = nullptr,
        const ggml_tensor * norm_w2 = nullptr,
        ggml_tensor * read_dst2 = nullptr,
        float eps2 = 0.0f);

// Fused 1-pass relu(limit * tanh(x / limit))^2 elementwise kernel (F32, float4-vectorized).
bool ggml_cuda_op_relu_clamp_sqr(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src,
        ggml_tensor * dst,
        float limit);

// Fused Qwen4 PLE key-norm + dot + signed-sqrt sigmoid gate + value broadcast-mul + conv-norm:
// Collapses 15 PLE post-GEMV ops into a single 1-pass CTA-per-(stream, token) kernel producing
// both `dst_gated` ([n_embd, hc, T]) and `dst_norm` ([n_embd, hc, T]).
bool ggml_cuda_op_ple_gate_norm(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * query,
        const ggml_tensor * key,
        const ggml_tensor * value,
        const ggml_tensor * w_key,
        const ggml_tensor * w_conv,
        ggml_tensor * dst_gated,
        ggml_tensor * dst_norm,
        float eps_key,
        float eps_conv,
        float scale,
        float clamp_min,
        float clamp_max);

// Fused NemoChonk T = 1..8 GDP conv3 + K-slot state shift + SiLU (reads q_raw, k_raw, v_raw directly;
// optionally gathers conv state inline from cache_base[cache_rows[0] * cache_row_stride]).
bool ggml_cuda_op_nemochonk_gdp_conv3_silu(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * q_raw,
        const ggml_tensor * k_raw,
        const ggml_tensor * v_raw,
        const ggml_tensor * state_in,
        const ggml_tensor * conv_w,
        ggml_tensor * const * state_outs,
        const int * state_s_idx,
        int n_state_slots,
        ggml_tensor * mixed_out,
        const float * state_cache_base = nullptr,
        const int32_t * state_cache_rows = nullptr,
        int64_t state_cache_row_stride = 0);

// Fused NemoChonk T = 1..8 GDP dual BF16 GEMV for ssm_beta (sigmoid) and ssm_alpha (+ dt_b -> softplus * a [-> clamp]).
bool ggml_cuda_op_nemochonk_gdp_alpha_beta_bf16(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * w_beta,
        const ggml_tensor * w_alpha,
        const ggml_tensor * x,
        const ggml_tensor * dt_b,
        const ggml_tensor * ssm_a,
        ggml_tensor * beta_out,
        ggml_tensor * g_out,
        bool has_clamp,
        float clamp_min,
        float clamp_max);

// Fused NemoChonk T = 1..8 rectangular 128x64 r=3 Householder GDP recurrence with K-slot rollback snapshots:
// reads q/k/v directly from mixed, L2-norms q/k in registers, updates only cols [0..64) of the
// 128x128 state (halving state DRAM traffic), writes up to n_written snapshot slots, and applies
// silu(g_raw) -> RMSNorm(64) * ssm_norm. Optionally gathers initial state inline from cache_base[cache_rows[0]].
bool ggml_cuda_op_nemochonk_gdp_rect128x64_r3(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * mixed,
        const ggml_tensor * g,
        const ggml_tensor * beta,
        const ggml_tensor * g_raw,
        const ggml_tensor * ssm_norm,
        const ggml_tensor * state_in,
        ggml_tensor * state_dst,
        ggml_tensor * dst,
        int H,
        int T,
        int n_written,
        float eps_l2,
        float eps_rms,
        const float * state_cache_base = nullptr,
        const int32_t * state_cache_rows = nullptr,
        int64_t state_cache_row_stride = 0);
