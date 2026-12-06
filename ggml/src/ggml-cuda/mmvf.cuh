#pragma once

#include "common.cuh"
#include "inkling2.cuh"

#define MMVF_MAX_BATCH_SIZE 8 // Max. batch size for which to use MMVF kernels.

void ggml_cuda_mul_mat_vec_f(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
    const ggml_cuda_mm_fusion_args_host * fusion = nullptr);

// Fused F16/BF16 MUL_MAT + softcap (scale1 -> tanh -> scale2) for small decode batches (1..8 tokens),
// eliminating the full-vocab softcap_f32 read/write pass on lm_head.
// When round_x_bf16 is true (BF16 weights where standalone dispatch would run BF16 MMA / cuBLAS BF16),
// F32 activations are rounded to BF16 inline to preserve parity with standalone MUL_MAT.
bool ggml_cuda_mul_mat_vec_f_softcap(ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
    float scale1, float scale2, bool round_x_bf16 = false);

struct ggml_cuda_mmvf_short_conv_epilogue {
    const float * past;
    int64_t       past_s1;
    const float * w;
    const float * res;
    float       * dst;
    float       * state;
    int64_t       state_ch_s;
    int           K;
    float         scale;
    float         bias;
};

// Fused F16/BF16 GEMV on elementwise product (src1 * src1_mul) for small decode batches (1..4 tokens),
// with optional fused static short_conv (+ residual add) epilogue for n_tokens == 1.
bool ggml_cuda_mul_mat_vec_f_mul_in(ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * src1_mul, ggml_tensor * dst,
    const ggml_cuda_mmvf_short_conv_epilogue * sc = nullptr);

// Fused BF16/F16 merged gate_up MUL_MAT_ID + Inkling-2 SITU activation for T == 1 decode.
bool ggml_cuda_mmvf_moe_gate_up_situ(ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
    const float situ_s[4], const float situ_b[4], ggml_tensor * dst);

// Fused BF16/F16 8-expert-in-1-block down_exps MUL_MAT_ID + weighted expert reduction + static short_conv (+ residual).
bool ggml_cuda_mmvf_moe_down_reduce_short_conv(ggml_backend_cuda_context & ctx,
    const ggml_tensor * down_w, const ggml_tensor * down_x, const ggml_tensor * down_ids,
    const ggml_cuda_moe_reduce_short_conv_args & args);

void ggml_cuda_op_mul_mat_vec_f(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream);

#define MMVF_F16_MULTI_MAX        8 // Max. matrices batched in one fused launch.
#define MMVF_F16_MULTI_MAX_TOKENS 4

// One warp's partial dot products of an f16 row w with n_tokens f32 rows of x, 8 columns per lane
// per step; w, x and stride_x must keep 16-byte alignment. The caller reduces sum across the warp.
// When do_pdl_sync is true, prefetches the first static weight chunk before ggml_cuda_pdl_sync().
template <int n_tokens, bool do_pdl_sync = false>
static __device__ __forceinline__ void mmvf_f16_row_dot(const half * w, const float * x, const int64_t stride_x,
        const int ncols, const int lane, float (&sum)[n_tokens]) {
    constexpr int STEP = WARP_SIZE * 8;
    int c = lane * 8;
    if constexpr (do_pdl_sync) {
        int4 raw0 = {};
        if (c < ncols) {
            raw0 = *reinterpret_cast<const int4 *>(w + c);
        }
        ggml_cuda_pdl_sync();
        if (c < ncols) {
            const half2 * h = reinterpret_cast<const half2 *>(&raw0);
            float2 wf[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                wf[k] = __half22float2(h[k]);
            }
#pragma unroll
            for (int t = 0; t < n_tokens; ++t) {
                const float4 x0 = *reinterpret_cast<const float4 *>(x + t * stride_x + c);
                const float4 x1 = *reinterpret_cast<const float4 *>(x + t * stride_x + c + 4);
                sum[t] += wf[0].x * x0.x + wf[0].y * x0.y + wf[1].x * x0.z + wf[1].y * x0.w +
                          wf[2].x * x1.x + wf[2].y * x1.y + wf[3].x * x1.z + wf[3].y * x1.w;
            }
            c += STEP;
        }
    }
#pragma unroll 4
    for (; c < ncols; c += STEP) {
        const int4 raw = *reinterpret_cast<const int4 *>(w + c);
        const half2 * h = reinterpret_cast<const half2 *>(&raw);
        float2 wf[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            wf[k] = __half22float2(h[k]);
        }
#pragma unroll
        for (int t = 0; t < n_tokens; ++t) {
            const float4 x0 = *reinterpret_cast<const float4 *>(x + t * stride_x + c);
            const float4 x1 = *reinterpret_cast<const float4 *>(x + t * stride_x + c + 4);
            sum[t] += wf[0].x * x0.x + wf[0].y * x0.y + wf[1].x * x0.z + wf[1].y * x0.w +
                      wf[2].x * x1.x + wf[2].y * x1.y + wf[3].x * x1.z + wf[3].y * x1.w;
        }
    }
}

static __device__ __forceinline__ float4 mmvf_round_f4_bf16(const float4 v) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const float2 lo = __bfloat1622float2(__float22bfloat162_rn(make_float2(v.x, v.y)));
    const float2 hi = __bfloat1622float2(__float22bfloat162_rn(make_float2(v.z, v.w)));
    return make_float4(lo.x, lo.y, hi.x, hi.y);
#else
    return make_float4(
        __bfloat162float(__float2bfloat16(v.x)),
        __bfloat162float(__float2bfloat16(v.y)),
        __bfloat162float(__float2bfloat16(v.z)),
        __bfloat162float(__float2bfloat16(v.w)));
#endif
}

static __device__ __forceinline__ int4 mmvf_load_bf16_cg(const nv_bfloat16 * p) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    int4 v;
    asm volatile("ld.global.cg.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
#elif !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    return __ldcs(reinterpret_cast<const int4 *>(p));
#else
    return *reinterpret_cast<const int4 *>(p);
#endif
}

template <int n_tokens, bool do_pdl_sync = false, bool round_x_bf16 = false>
static __device__ __forceinline__ void mmvf_bf16_row_dot(const nv_bfloat16 * w, const float * x, const int64_t stride_x,
        const int ncols, const int lane, float (&sum)[n_tokens]) {
    constexpr int STEP = WARP_SIZE * 8;
    int c = lane * 8;
    auto load_x4 = [](const float * p) -> float4 {
        const float4 v = *reinterpret_cast<const float4 *>(p);
        if constexpr (round_x_bf16) {
            return mmvf_round_f4_bf16(v);
        }
        return v;
    };
    if constexpr (n_tokens > 4) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        uint64_t l2_policy = 0;
        asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(l2_policy));
#endif
        auto load_w = [&](const nv_bfloat16 * p) -> int4 {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            int4 v;
            asm volatile("ld.global.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(l2_policy));
            return v;
#elif !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
            return __ldcs(reinterpret_cast<const int4 *>(p));
#else
            return *reinterpret_cast<const int4 *>(p);
#endif
        };
        if constexpr (do_pdl_sync) {
            int4 raw0 = {};
            if (c < ncols) {
                raw0 = load_w(w + c);
            }
            ggml_cuda_pdl_sync();
            ggml_cuda_pdl_lc();
            if (c < ncols) {
                const nv_bfloat162 * h = reinterpret_cast<const nv_bfloat162 *>(&raw0);
                float2 wf[4];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    wf[k] = __bfloat1622float2(h[k]);
#else
                    wf[k] = make_float2(__bfloat162float(h[k].x), __bfloat162float(h[k].y));
#endif
                }
#pragma unroll
                for (int t = 0; t < n_tokens; ++t) {
                    const float4 x0 = load_x4(x + t * stride_x + c);
                    const float4 x1 = load_x4(x + t * stride_x + c + 4);
                    sum[t] += wf[0].x * x0.x + wf[0].y * x0.y + wf[1].x * x0.z + wf[1].y * x0.w +
                              wf[2].x * x1.x + wf[2].y * x1.y + wf[3].x * x1.z + wf[3].y * x1.w;
                }
                c += STEP;
            }
        }
        for (; c < ncols; c += STEP) {
            const int4 raw = load_w(w + c);
            const nv_bfloat162 * h = reinterpret_cast<const nv_bfloat162 *>(&raw);
            float2 wf[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                wf[k] = __bfloat1622float2(h[k]);
#else
                wf[k] = make_float2(__bfloat162float(h[k].x), __bfloat162float(h[k].y));
#endif
            }
#pragma unroll
            for (int t = 0; t < n_tokens; ++t) {
                const float4 x0 = load_x4(x + t * stride_x + c);
                const float4 x1 = load_x4(x + t * stride_x + c + 4);
                sum[t] += wf[0].x * x0.x + wf[0].y * x0.y + wf[1].x * x0.z + wf[1].y * x0.w +
                          wf[2].x * x1.x + wf[2].y * x1.y + wf[3].x * x1.z + wf[3].y * x1.w;
            }
        }
        return;
    }
    float sum1[n_tokens] = { 0.0f };
    if constexpr (do_pdl_sync) {
        int4 raw0 = {};
        int4 raw1 = {};
        const bool has_pair = (c + STEP < ncols);
        if (has_pair) {
            raw0 = mmvf_load_bf16_cg(w + c);
            raw1 = mmvf_load_bf16_cg(w + c + STEP);
        } else if (c < ncols) {
            raw0 = mmvf_load_bf16_cg(w + c);
        }
        ggml_cuda_pdl_sync();
        ggml_cuda_pdl_lc();
        if (has_pair) {
            const nv_bfloat162 * h0 = reinterpret_cast<const nv_bfloat162 *>(&raw0);
            const nv_bfloat162 * h1 = reinterpret_cast<const nv_bfloat162 *>(&raw1);
            float2 wf0[4], wf1[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                wf0[k] = __bfloat1622float2(h0[k]);
                wf1[k] = __bfloat1622float2(h1[k]);
#else
                wf0[k] = make_float2(__bfloat162float(h0[k].x), __bfloat162float(h0[k].y));
                wf1[k] = make_float2(__bfloat162float(h1[k].x), __bfloat162float(h1[k].y));
#endif
            }
#pragma unroll
            for (int t = 0; t < n_tokens; ++t) {
                const float * xt = x + t * stride_x;
                const float4 x0 = load_x4(xt + c);
                const float4 x1 = load_x4(xt + c + 4);
                const float4 y0 = load_x4(xt + c + STEP);
                const float4 y1 = load_x4(xt + c + STEP + 4);
                sum[t]  += wf0[0].x * x0.x + wf0[0].y * x0.y + wf0[1].x * x0.z + wf0[1].y * x0.w +
                           wf0[2].x * x1.x + wf0[2].y * x1.y + wf0[3].x * x1.z + wf0[3].y * x1.w;
                sum1[t] += wf1[0].x * y0.x + wf1[0].y * y0.y + wf1[1].x * y0.z + wf1[1].y * y0.w +
                           wf1[2].x * y1.x + wf1[2].y * y1.y + wf1[3].x * y1.z + wf1[3].y * y1.w;
            }
            c += 2 * STEP;
        } else if (c < ncols) {
            const nv_bfloat162 * h = reinterpret_cast<const nv_bfloat162 *>(&raw0);
            float2 wf[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                wf[k] = __bfloat1622float2(h[k]);
#else
                wf[k] = make_float2(__bfloat162float(h[k].x), __bfloat162float(h[k].y));
#endif
            }
#pragma unroll
            for (int t = 0; t < n_tokens; ++t) {
                const float4 x0 = load_x4(x + t * stride_x + c);
                const float4 x1 = load_x4(x + t * stride_x + c + 4);
                sum[t] += wf[0].x * x0.x + wf[0].y * x0.y + wf[1].x * x0.z + wf[1].y * x0.w +
                          wf[2].x * x1.x + wf[2].y * x1.y + wf[3].x * x1.z + wf[3].y * x1.w;
            }
            c += STEP;
        }
    }
    for (; c + STEP < ncols; c += 2 * STEP) {
        const int4 raw0 = mmvf_load_bf16_cg(w + c);
        const int4 raw1 = mmvf_load_bf16_cg(w + c + STEP);
        const nv_bfloat162 * h0 = reinterpret_cast<const nv_bfloat162 *>(&raw0);
        const nv_bfloat162 * h1 = reinterpret_cast<const nv_bfloat162 *>(&raw1);
        float2 wf0[4], wf1[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            wf0[k] = __bfloat1622float2(h0[k]);
            wf1[k] = __bfloat1622float2(h1[k]);
#else
            wf0[k] = make_float2(__bfloat162float(h0[k].x), __bfloat162float(h0[k].y));
            wf1[k] = make_float2(__bfloat162float(h1[k].x), __bfloat162float(h1[k].y));
#endif
        }
#pragma unroll
        for (int t = 0; t < n_tokens; ++t) {
            const float * xt = x + t * stride_x;
            const float4 x0 = load_x4(xt + c);
            const float4 x1 = load_x4(xt + c + 4);
            const float4 y0 = load_x4(xt + c + STEP);
            const float4 y1 = load_x4(xt + c + STEP + 4);
            sum[t]  += wf0[0].x * x0.x + wf0[0].y * x0.y + wf0[1].x * x0.z + wf0[1].y * x0.w +
                       wf0[2].x * x1.x + wf0[2].y * x1.y + wf0[3].x * x1.z + wf0[3].y * x1.w;
            sum1[t] += wf1[0].x * y0.x + wf1[0].y * y0.y + wf1[1].x * y0.z + wf1[1].y * y0.w +
                       wf1[2].x * y1.x + wf1[2].y * y1.y + wf1[3].x * y1.z + wf1[3].y * y1.w;
        }
    }
    if (c < ncols) {
        const int4 raw = mmvf_load_bf16_cg(w + c);
        const nv_bfloat162 * h = reinterpret_cast<const nv_bfloat162 *>(&raw);
        float2 wf[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            wf[k] = __bfloat1622float2(h[k]);
#else
            wf[k] = make_float2(__bfloat162float(h[k].x), __bfloat162float(h[k].y));
#endif
        }
#pragma unroll
        for (int t = 0; t < n_tokens; ++t) {
            const float4 x0 = load_x4(x + t * stride_x + c);
            const float4 x1 = load_x4(x + t * stride_x + c + 4);
            sum[t] += wf[0].x * x0.x + wf[0].y * x0.y + wf[1].x * x0.z + wf[1].y * x0.w +
                      wf[2].x * x1.x + wf[2].y * x1.y + wf[3].x * x1.z + wf[3].y * x1.w;
        }
    }
#pragma unroll
    for (int t = 0; t < n_tokens; ++t) {
        sum[t] += sum1[t];
    }
}

template <int n_tokens>
static __device__ __forceinline__ void mmvf_f32_row_dot(const float * w, const float * x, const int64_t stride_x,
        const int ncols, const int lane, float (&sum)[n_tokens]) {
#pragma unroll 4
    for (int c = lane * 8; c < ncols; c += WARP_SIZE * 8) {
        const float4 w0 = *reinterpret_cast<const float4 *>(w + c);
        const float4 w1 = *reinterpret_cast<const float4 *>(w + c + 4);
#pragma unroll
        for (int t = 0; t < n_tokens; ++t) {
            const float4 x0 = *reinterpret_cast<const float4 *>(x + t * stride_x + c);
            const float4 x1 = *reinterpret_cast<const float4 *>(x + t * stride_x + c + 4);
            sum[t] += w0.x * x0.x + w0.y * x0.y + w0.z * x0.z + w0.w * x0.w +
                      w1.x * x1.x + w1.y * x1.y + w1.z * x1.z + w1.w * x1.w;
        }
    }
}

// mm is a MUL_MAT whose f16 weights can be batched with others that read src1.
bool ggml_cuda_mul_mat_vec_f16_multi_supported(const ggml_tensor * mm, const ggml_tensor * src1);

// Computes n_mats MUL_MATs that share src1 in one launch; sigmoid (optional) also receives the
// sigmoid of the last of mms, which must be contiguous like it.
void ggml_cuda_mul_mat_vec_f16_multi(ggml_backend_cuda_context & ctx, ggml_tensor * const * mms, int n_mats,
        const ggml_tensor * sigmoid = nullptr);

// Fused BF16 MUL_MAT (T=1..8) + DSV4_HC_POST inject epilogue (dst = hc_res + mm(w, x) * 2*sigmoid(scale*hc_inj)).
bool ggml_cuda_mul_mat_vec_bf16_hc_post(ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1,
        const ggml_tensor * hc_residual, const ggml_tensor * hc_inject, float hc_inject_scale,
        ggml_tensor * dst);

// mm is a small-batch f16 MUL_MAT the KDA gate launch can compute.
bool ggml_cuda_mul_mat_vec_f16_kda_gate_supported(const ggml_tensor * mm);

// KDA decay gate in one launch: g1 = SCALE(SIGMOID(scale0(MUL(ADD(mm, bias), a)))), with a broadcast
// over equal row groups and bias over tokens. mm2 (optional, same token count) is computed alongside.
void ggml_cuda_mul_mat_vec_f16_kda_gate(ggml_backend_cuda_context & ctx, const ggml_tensor * mm,
        const ggml_tensor * bias, const ggml_tensor * a, const ggml_tensor * scale0, ggml_tensor * g1,
        ggml_tensor * mm2 = nullptr);

bool ggml_cuda_should_use_mmvf(enum ggml_type type, int cc, int warp_size, const int64_t * src0_ne, const size_t * src0_nb, int64_t ne11);

void ggml_cuda_op_qwen35_recurrent_gates_f16(
        ggml_backend_cuda_context & ctx, const ggml_tensor * alpha_weight, const ggml_tensor * beta_weight,
        const ggml_tensor * input, const ggml_tensor * dt, const ggml_tensor * a,
        ggml_tensor * gate, ggml_tensor * beta);

void ggml_cuda_op_qwen35_recurrent_gates(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * alpha_weight, const ggml_tensor * beta_weight,
    const ggml_tensor * input, const ggml_tensor * dt, const ggml_tensor * a,
    ggml_tensor * gate, ggml_tensor * beta);

void ggml_cuda_op_qwen35_recurrent_gate_epilogue(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * alpha, const ggml_tensor * beta_input,
        const ggml_tensor * dt, const ggml_tensor * a,
        ggml_tensor * gate, ggml_tensor * beta);

void ggml_cuda_op_qwen35_recurrent_gate_epilogue_combined(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * mixed,
        const ggml_tensor * dt, const ggml_tensor * a,
        ggml_tensor * gate, ggml_tensor * beta);
