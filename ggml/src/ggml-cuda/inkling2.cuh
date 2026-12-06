#pragma once

#include "common.cuh"

// Positive immutable-weight predicate for pre-ggml_cuda_pdl_sync() arithmetic loads:
// requires a non-view leaf backed by an immutable WEIGHTS buffer (not ANY/COMPUTE, not PARAM/INPUT).
static inline bool ggml_cuda_tensor_is_immutable_weights(const ggml_tensor * t) {
    if (!t || t->op != GGML_OP_NONE || t->view_src != nullptr) {
        return false;
    }
    if ((t->flags & GGML_TENSOR_FLAG_PARAM) || (t->flags & GGML_TENSOR_FLAG_INPUT)) {
        return false;
    }
    return t->buffer != nullptr &&
        ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
}

// fused op chains of the Inkling 2 graph

// largest conv width and stack depth the fused kernels handle
#define GGML_CUDA_SHORT_CONV_MAX_K   8
#define GGML_CUDA_DEPTH_MIX_MAX_ROWS 16

// the most tokens the fused loop controller handles, larger batches use the matrix multiplications
#define GGML_CUDA_LOOP_CTRL_MAX_TOKENS 8

// situ(g, u) = (s1*tanh(s0*g + b0) + b1)*sigmoid(g)*(s3*tanh(s2*u + b2) + b3), with s and b of the four SCALE nodes
// Optional per-row scalar broadcast multiplier `row_scale` ([1, ne1, ne2, ne3], F32) applied to g and u before SITU.
void ggml_cuda_op_situ(ggml_backend_cuda_context & ctx, const ggml_tensor * gate, const ggml_tensor * up,
        const float * s, const float * b, ggml_tensor * dst, const ggml_tensor * row_scale = nullptr);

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

// Fused Q in {3, 4} depth_mix directly writing Q separate contiguous [n, T] outputs (eliminates Qx VIEW->CONT copies).
void ggml_cuda_op_depth_mix_split(ggml_backend_cuda_context & ctx, const ggml_tensor * stack, const ggml_tensor * cur,
        bool norm_cur, float eps, const ggml_tensor * query, float scale,
        ggml_tensor * const * dsts, int Q);

// Fused elementwise dst[i] = a[i] * sigmoid(b[i]) for contiguous same-shape F32 tensors.
void ggml_cuda_op_mul_sigmoid(ggml_backend_cuda_context & ctx, const ggml_tensor * a, const ggml_tensor * b, ggml_tensor * dst,
        const ggml_tensor * bf16_activation = nullptr);

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// Vectorized split from a single packed [M_total, T] F32 GEMM output
// directly into K <= 8 contiguous F32 output tensors dst[0..K-1] (each M_k % 4 == 0).
void ggml_cuda_split_f32_multi(
        const float * src_f32, float * const * dsts, const int * row_ends,
        int n_mats, int M_total, int T, cudaStream_t stream);
#endif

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

// Prefill (T > GGML_CUDA_LOOP_CTRL_MAX_TOKENS) fused loop controller:
//   pair_rms_norm -> cuBLAS FP16/TF32 down -> fused TF32 MMA up + tanh + blend (zero gain/forget VRAM buffers).
// `gate` may be nullptr when the intermediate down projection has no external readers (allocated from ctx.pool()).
void ggml_cuda_op_loop_ctrl_prefill(ggml_backend_cuda_context & ctx, const ggml_tensor * cur, const ggml_tensor * msg, float eps,
        const ggml_tensor * w_down, const ggml_tensor * w_gain, const ggml_tensor * w_forget, ggml_tensor * gate, ggml_tensor * dst);

// Prefill batched 3x loop controller (Q, K, V): deduplicates cur reads on SWA layers (cur[0]==cur[1]==cur[2])
// and launches 1 batched pair_rms_norm_f16 + 1 strided-batched FP16 w_down GEMM + 1 batched up_blend_tf32.
void ggml_cuda_op_loop_ctrl_prefill_batch3(ggml_backend_cuda_context & ctx,
        const ggml_tensor * const cur[3], const ggml_tensor * const msg[3], float eps,
        const ggml_tensor * const w_down[3], const ggml_tensor * const w_gain[3], const ggml_tensor * const w_forget[3],
        ggml_tensor * const dst[3]);

// Batched 3x loop controller (Q, K, V) with optional fused trailing rms_norm(out, norm_eps) * norm_w[j].
// Uses ctx.pool() for internal gate/ctrl scratch when norm_w[0] != nullptr so aliased intermediates cannot collide.
void ggml_cuda_op_loop_ctrl_batch3(ggml_backend_cuda_context & ctx,
        const ggml_tensor * const cur[3], const ggml_tensor * const msg[3], float eps,
        const ggml_tensor * const w_down[3], const ggml_tensor * const w_gain[3], const ggml_tensor * const w_forget[3],
        ggml_tensor * const dst[3], const ggml_tensor * const norm_w[3], float norm_eps);

// Fused T == 1, S == 1 parallel pre-attention chain:
//   [optional Q l2_clip (d=128)] + [R l2_clip + rel_bias_f32_d16] + [K short_conv_kv_f32_d128] + [V short_conv_kv_f32_d128]
// Runs all independent pre-attention chains concurrently across SMs in a single 128-thread/CTA launch.
struct ggml_cuda_pre_attn_args {
    bool          has_q;
    bool          q_self_overlap;
    const float * q_x;
    const float * q_w;
    const float * q_f;
    float       * q_dst;
    int64_t       q_w_s1;
    int64_t       q_f_s2;
    int           q_n_head;
    float         q_eps;
    float         q_scale;
    float         q_bias;

    const float * rb_w;
    const float * r_x;
    const float * r_sinks;
    float       * rb_dst;
    const float * r_clip_w;
    const float * r_clip_f;
    int64_t       r_clip_w_s1;
    int64_t       r_clip_f_s2;
    int           rb_n_ext;
    int           rb_n_head;
    float         r_clip_eps;
    float         r_clip_scale;
    float         r_clip_bias;

    ggml_cuda_short_conv_kv_args k;
    ggml_cuda_short_conv_kv_args v;

    bool prefetch_static;
};

void ggml_cuda_op_pre_attn(ggml_backend_cuda_context & ctx, const ggml_cuda_pre_attn_args & args);

void ggml_cuda_op_kq_mask_pos(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// Vectorized BF16 K=256 GEMV + optional bias1 + optional bias2 + optional logit softcap
// for DSpark folded Markov vocab projection (256 x 200058 BF16 -> 1650+ GB/s).
bool ggml_cuda_op_dspark_fold_gemv_bf16_k256(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * w, const ggml_tensor * x,
        const ggml_tensor * b1, const ggml_tensor * b2,
        float inv_cap, float cap, ggml_tensor * dst);

// Fused DSpark folded BF16 K=256 GEMV + bias1 + bias2 + ARGMAX (skips writing 800KB logits to DRAM).
bool ggml_cuda_op_dspark_fold_gemv_bf16_k256_argmax(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * w, const ggml_tensor * x,
        const ggml_tensor * b1, const ggml_tensor * b2,
        ggml_tensor * dst_argmax);

// Fused 1-kernel DSpark RNN step (GET_ROWS + CONCAT + proj_state GEMV + ctx_s ADD + gate/cand/latent + state blend).
bool ggml_cuda_op_dspark_rnn_step(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * w1, const ggml_tensor * prev,
        const ggml_tensor * state_in, const ggml_tensor * proj_state,
        const ggml_tensor * ctx_s,
        ggml_tensor * latent_out, ggml_tensor * state_out);

// 1-kernel BF16 m16n8k16 MMA GEMM for small multi-token batches (2 <= T <= 16):
// reads F32 or retained BF16 activations directly, eliminates convert_unary + splitKreduce + split_bf16_to_f32.
// Optional xs[n_outs] enables multi-input fusion when each src[1] transition occurs at a 16-row boundary.
// Optional hc_res/hc_inj enables fused DSV4_HC_POST inject epilogue (n_outs == 1).
bool ggml_cuda_op_mul_mat_bf16_t8_mma(
        ggml_backend_cuda_context & ctx,
        const nv_bfloat16 * W, const void * X, bool x_is_bf16,
        int64_t M, int64_t K, int64_t T, int64_t stride_x,
        int n_outs, float * const * dsts, const int * row_ends,
        const void * const * xs = nullptr,
        bool w_immutable = true,
        const float * hc_res = nullptr, const float * hc_inj = nullptr,
        int64_t hc_inj_sp0 = 0, int64_t hc_inj_sp1 = 0, float hc_inj_scale = 0.0f,
        float softcap_s1 = 0.0f, float softcap_s2 = 0.0f);

// 1-kernel BF16 m16n8k16 MMA fused gate + up -> SwiGLU for small multi-token batches (2 <= T <= 8):
// reads F32 activations ONCE and runs both W_gate and W_up in the same K-loop without intermediate DRAM.
bool ggml_cuda_op_mul_mat_bf16_t8_mma_swiglu(
        ggml_backend_cuda_context & ctx,
        const nv_bfloat16 * W_up, const nv_bfloat16 * W_gate,
        const float * X, float * dst,
        int64_t M, int64_t K, int64_t T, int64_t stride_x,
        bool w_immutable = true);
