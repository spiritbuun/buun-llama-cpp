#pragma once

#include "common.cuh"

// fused op chains of the Inkling 2 graph

// largest conv width and stack depth the fused kernels handle
#define GGML_CUDA_SHORT_CONV_MAX_K   8
#define GGML_CUDA_DEPTH_MIX_MAX_ROWS 16

// the most tokens the fused loop controller handles, larger batches use the matrix multiplications
#define GGML_CUDA_LOOP_CTRL_MAX_TOKENS 8

// situ(g, u) = (s1*tanh(s0*g + b0) + b1)*sigmoid(g)*(s3*tanh(s2*u + b2) + b3), with s and b of the four SCALE nodes
void ggml_cuda_op_situ(ggml_backend_cuda_context & ctx, const ggml_tensor * gate, const ggml_tensor * up,
        const float * s, const float * b, ggml_tensor * dst);

// causal short conv: x = [past; cur^T], y = conv(x, w) (+ input-dependent taps per head), dst = s*(cur + y) + b (+ res)
// the K - 1 columns of x that end at token Ts - 1 - slot are the conv state of slot, for the last kw slots (kw = 1 without rollback)
// each thread does `run` tokens of a sequence in order, run == Ts lets dst be cur
struct ggml_cuda_short_conv_args {
    const float * past;    // [K - 1, C, S], strides in elements
    int64_t       past_s1;
    int64_t       past_s2;
    const float * cur;     // [C, Ts*S], contiguous
    const float * w;       // [K, C], contiguous
    const float * dyn;     // [K*H, Ts*S] taps or nullptr
    int64_t       dyn_s1;
    int           n_heads;
    const float * res;     // [C, Ts*S], contiguous, or nullptr
    float       * dst;     // [C, Ts*S], contiguous
    float       * state;    // [K - 1, slot, C, S], strides in elements
    int64_t       state_slot_s;
    int64_t       state_ch_s;
    int64_t       state_seq_s;
    int           kw;
    int           run;
    int           C;
    int           K;
    int           Ts;
    int           S;
    float         scale;
    float         bias;
};

void ggml_cuda_op_short_conv(ggml_backend_cuda_context & ctx, const ggml_cuda_short_conv_args & args);

// Fused K/V short_conv + per-head l2_clip (K) or rms_norm (V) + direct KV-cache SET_ROWS write (F16/BF16/F32).
struct ggml_cuda_short_conv_kv_args {
    ggml_cuda_short_conv_args sc;
    void        * kv_dst;      // KV cache base pointer
    int64_t       kv_s1;       // KV cache row stride in elements
    const void  * idxs;        // row index tensor [Ts*S] (I64 or I32)
    int64_t       idx_s0;      // stride between consecutive indices in elements
    bool          idx_is_i64;
    ggml_type     kv_type;     // GGML_TYPE_F16, GGML_TYPE_BF16, or GGML_TYPE_F32
    int           head_dim;    // 128
    int           n_kv_heads;  // C / head_dim
    bool          is_v;        // false: K (l2_clip), true: V (rms_norm)
    float         norm_eps;
    float         clip_scale;
    float         clip_bias;
};

void ggml_cuda_op_short_conv_kv(ggml_backend_cuda_context & ctx, const ggml_cuda_short_conv_kv_args & args);

// Fused MoE weighted expert reduction + static short_conv + optional residual add.
struct ggml_cuda_moe_reduce_short_conv_args {
    ggml_cuda_short_conv_args sc;  // sc.cur and sc.dyn unused (static conv, S == 1)
    const float   * experts;       // [C, n_expert_used, Ts], contiguous
    const float   * weights;       // [1, n_expert_used, Ts], contiguous
    const float   * expert_scale;  // [1, n_expert_used, Ts] flat scale or nullptr
    const float   * scale_table;   // [n_expert] table indexed by ids, or nullptr
    const int32_t * ids;           // [n_expert_used, Ts] (only if scale_table != nullptr)
    int64_t         ids_s1;        // stride between tokens in ids (elements)
    int             n_expert_used;
};

void ggml_cuda_op_moe_reduce_short_conv(ggml_backend_cuda_context & ctx, const ggml_cuda_moe_reduce_short_conv_args & args);

// Fused Blackwell NVFP4 down_exps MUL_MAT_ID + 8-expert weighted reduction + static short_conv + residual add (Ts == 1).
bool ggml_cuda_nvfp4_moe_down_reduce_short_conv(ggml_backend_cuda_context & ctx,
        const ggml_tensor * down_w, const ggml_tensor * down_x, const ggml_tensor * down_ids,
        const ggml_cuda_moe_reduce_short_conv_args & args);

// depth mix: states = [stack; rms_norm(cur)], p = softmax(scale*(states . query)), dst = p . states,
// written as [Q, n, T] when !dst_ne_major or [n, Q, T] when dst_ne_major.
// norm_cur false: cur is already normalized.
// When post_norm_w != nullptr (Q == 1, dst_ne_major): fuses trailing rms_norm(dst, post_norm_eps) * post_norm_w.
void ggml_cuda_op_depth_mix(ggml_backend_cuda_context & ctx, const ggml_tensor * stack, const ggml_tensor * cur,
        bool norm_cur, float eps, const ggml_tensor * query, float scale, ggml_tensor * dst, bool dst_ne_major = false,
        const ggml_tensor * post_norm_w = nullptr, float post_norm_eps = 0.0f);

// Fused Q == 3 depth_mix + 3x independent trailing rms_norm(out[q], post_norm_eps) * post_norm_w[q] (dst_ne_major).
void ggml_cuda_op_depth_mix_post3(ggml_backend_cuda_context & ctx, const ggml_tensor * stack, const ggml_tensor * cur,
        bool norm_cur, float eps, const ggml_tensor * query, float scale,
        ggml_tensor * const dsts[3], const ggml_tensor * const post_norm_w[3], float post_norm_eps);

// relative-position bias: dst[d, h, t] = (d < n_ext ? dot(w[d, :], r[:, h, t]) : 0) - sinks[h, t]
// fuses PAD(w, 0, 1, 0, 0) -> MUL_MAT(pad, r) -> [RESHAPE(sinks)] -> SUB
// When has_clip is true (d_rel == 16): fuses leading l2_clip(r, clip_w, clip_eps, clip_scale, clip_bias, clip_f) into r.
void ggml_cuda_op_rel_bias(ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * r,
        const ggml_tensor * sinks, ggml_tensor * dst,
        bool has_clip = false, const ggml_tensor * clip_w = nullptr,
        float clip_eps = 0.0f, float clip_scale = 1.0f, float clip_bias = 0.0f,
        const ggml_tensor * clip_f = nullptr);

// loop controller: gate = w_down . [rms_norm(cur); rms_norm(msg)], dst = cur - tanh(w_forget . gate)*cur + tanh(w_gain . gate)*msg
void ggml_cuda_op_loop_ctrl(ggml_backend_cuda_context & ctx, const ggml_tensor * cur, const ggml_tensor * msg, float eps,
        const ggml_tensor * w_down, const ggml_tensor * w_gain, const ggml_tensor * w_forget, ggml_tensor * gate, ggml_tensor * dst);

// Batched 3x loop controller (Q, K, V) with optional fused trailing rms_norm(out, norm_eps) * norm_w[j].
// Uses ctx.pool() for internal gate/ctrl scratch when norm_w[0] != nullptr so aliased intermediates cannot collide.
void ggml_cuda_op_loop_ctrl_batch3(ggml_backend_cuda_context & ctx,
        const ggml_tensor * const cur[3], const ggml_tensor * const msg[3], float eps,
        const ggml_tensor * const w_down[3], const ggml_tensor * const w_gain[3], const ggml_tensor * const w_forget[3],
        ggml_tensor * const dst[3], const ggml_tensor * const norm_w[3], float norm_eps);
