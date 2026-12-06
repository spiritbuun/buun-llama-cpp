#include "ggml.h"
#include "common.cuh"
#include "unary.cuh"
#include "mmvf.cuh"
#include "inkling2.cuh"
#include "mmf.cuh"
#include "convert.cuh"
#include "moe-cache.cuh"

static __global__ void qwen35_recurrent_gates_f16(
        const half * alpha_weight, const half * beta_weight, const float * input,
        const float * dt, const float * a, float * gate, float * beta, int ncols, int nrows) {
#ifdef FP16_AVAILABLE
    const int row = blockIdx.x, token = blockIdx.z, tid = threadIdx.x;
    const bool is_beta = blockIdx.y != 0;
    const half2 * w = reinterpret_cast<const half2 *>((is_beta ? beta_weight : alpha_weight) + row * ncols);
    const float2 * x = reinterpret_cast<const float2 *>(input + token * ncols);
    half2 sumh = make_half2(0.0f, 0.0f);
    // Match the ordinary 256-thread F16 MMVF dot, including activation casts.
    for (int col = tid; col < ncols / 2; col += 256) {
        const float2 value = x[col];
        sumh += w[col] * make_half2(value.x, value.y);
    }
    float sum = __low2float(sumh) + __high2float(sumh);
    sum = warp_reduce_sum<32>(sum);
    __shared__ float partial[32];
    if (tid >= 8 && tid < 32) partial[tid] = 0.0f;
    if (tid % 32 == 0) partial[tid / 32] = sum;
    __syncthreads();
    if (tid < 32) sum = warp_reduce_sum<32>(partial[tid]);
    if (tid == 0) {
        const int index = token * nrows + row;
        if (is_beta) beta[index] = 1.0f / (1.0f + expf(-sum));
        else {
            const float biased = sum + dt[row];
            const float softplus = biased > 20.0f ? biased : logf(1.0f + expf(biased));
            gate[index] = softplus * a[row];
        }
    }
#else
    NO_DEVICE_CODE;
#endif
}

void ggml_cuda_op_qwen35_recurrent_gates_f16(
        ggml_backend_cuda_context & ctx, const ggml_tensor * alpha_weight, const ggml_tensor * beta_weight,
        const ggml_tensor * input, const ggml_tensor * dt, const ggml_tensor * a,
        ggml_tensor * gate, ggml_tensor * beta) {
    qwen35_recurrent_gates_f16<<<dim3(alpha_weight->ne[1], 2, input->ne[1]), 256, 0, ctx.stream()>>>(
        static_cast<const half *>(alpha_weight->data), static_cast<const half *>(beta_weight->data),
        static_cast<const float *>(input->data), static_cast<const float *>(dt->data),
        static_cast<const float *>(a->data), static_cast<float *>(gate->data),
        static_cast<float *>(beta->data), alpha_weight->ne[0], alpha_weight->ne[1]);
}

template <typename T>
struct mmvf_multi_args {
    const T     * w[MMVF_F16_MULTI_MAX];
    const float * x[MMVF_F16_MULTI_MAX];
    float       * dst[MMVF_F16_MULTI_MAX];
    float       * sigmoid_dst; // optional sigmoid of the last dst, same layout
    int64_t       stride_w[MMVF_F16_MULTI_MAX];   // elements per row
    int64_t       stride_x[MMVF_F16_MULTI_MAX];   // floats per token
    int64_t       stride_dst[MMVF_F16_MULTI_MAX]; // floats per token
    int           row_end[MMVF_F16_MULTI_MAX];    // cumulative row count
};

// Zero-smem L1-direct 32-lane vectorized GEMV for single-matrix F16/BF16 with F32 accumulation.
// Optional bias (fused trailing add) has the layout of dst.
template <typename T, int n_tokens, bool has_softcap = false, bool round_x_bf16 = false, bool prefetch_w = false>
static __global__ void mul_mat_vec_f_vec4(
        const T * w_base, const float * x, float * dst,
        const int ncols, const int nrows, const int64_t stride_row, const int64_t stride_x, const int64_t stride_dst,
        const float sc_scale = 0.0f, const float sc_cap = 0.0f, const float * bias = nullptr) {
    const int row  = blockIdx.x * (blockDim.x / WARP_SIZE) + threadIdx.x / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    constexpr bool do_bf16_prefetch = prefetch_w && std::is_same_v<T, nv_bfloat16>;
    if constexpr (!do_bf16_prefetch) {
        ggml_cuda_pdl_sync();
        ggml_cuda_pdl_lc();
    }
    if (row >= nrows) {
        if constexpr (do_bf16_prefetch) {
            ggml_cuda_pdl_sync();
            ggml_cuda_pdl_lc();
        }
        return;
    }
    const T * w = w_base + int64_t(row) * stride_row;
    float sum[n_tokens] = { 0.0f };
    if constexpr (std::is_same_v<T, half>) {
        mmvf_f16_row_dot<n_tokens>(w, x, stride_x, ncols, lane, sum);
    } else {
        mmvf_bf16_row_dot<n_tokens, do_bf16_prefetch, round_x_bf16>(w, x, stride_x, ncols, lane, sum);
    }
    #pragma unroll
    for (int t = 0; t < n_tokens; ++t) {
        float s = warp_reduce_sum(sum[t]);
        if (lane == 0) {
            if constexpr (has_softcap) {
                s = tanhf(sc_scale * s) * sc_cap;
            }
            const int64_t i = int64_t(t) * stride_dst + row;
            dst[i] = bias ? s + bias[i] : s;
        }
    }
}

static __device__ __forceinline__ float mmvf_fma8_bf16(float acc, const int4 & raw, const float4 & x0, const float4 & x1) {
    const nv_bfloat162 * h = reinterpret_cast<const nv_bfloat162 *>(&raw);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const float2 w0 = __bfloat1622float2(h[0]);
    const float2 w1 = __bfloat1622float2(h[1]);
    const float2 w2 = __bfloat1622float2(h[2]);
    const float2 w3 = __bfloat1622float2(h[3]);
#else
    const float2 w0 = make_float2(__bfloat162float(h[0].x), __bfloat162float(h[0].y));
    const float2 w1 = make_float2(__bfloat162float(h[1].x), __bfloat162float(h[1].y));
    const float2 w2 = make_float2(__bfloat162float(h[2].x), __bfloat162float(h[2].y));
    const float2 w3 = make_float2(__bfloat162float(h[3].x), __bfloat162float(h[3].y));
#endif
    acc = fmaf(w0.x, x0.x, acc);
    acc = fmaf(w0.y, x0.y, acc);
    acc = fmaf(w1.x, x0.z, acc);
    acc = fmaf(w1.y, x0.w, acc);
    acc = fmaf(w2.x, x1.x, acc);
    acc = fmaf(w2.y, x1.y, acc);
    acc = fmaf(w3.x, x1.z, acc);
    acc = fmaf(w3.y, x1.w, acc);
    return acc;
}

// 2-row-per-warp BF16 GEMV for T=1 (4 warps/block = 8 rows/block): shares x loads across 2 rows,
// streams weights via ld.global.cg.L2::256B, software-pipelines weight loads, and preloads before pdl_sync.
template <bool prefetch_w>
static __global__ void __launch_bounds__(128) mul_mat_vec_f_vec4_r2_bf16(
        const nv_bfloat16 * w_base, const float * x, float * dst,
        const int ncols, const int nrows, const int64_t stride_row) {
    const int warp_id = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane    = threadIdx.x & 31;
    const int row0    = warp_id * 2;
    const bool has_r0 = row0 < nrows;
    const bool has_r1 = (row0 + 1) < nrows;
    const nv_bfloat16 * w0 = has_r0 ? (w_base + int64_t(row0 + 0) * stride_row) : nullptr;
    const nv_bfloat16 * w1 = has_r1 ? (w_base + int64_t(row0 + 1) * stride_row) : nullptr;

    constexpr int STEP = WARP_SIZE * 8;
    int c = lane * 8;
    float sum0 = 0.0f;
    float sum1 = 0.0f;

    int4 cur0 = {}, cur1 = {};
    if constexpr (prefetch_w) {
        if (has_r0 && c < ncols) {
            cur0 = mmvf_load_bf16_cg(w0 + c);
        }
        if (has_r1 && c < ncols) {
            cur1 = mmvf_load_bf16_cg(w1 + c);
        }
        ggml_cuda_pdl_sync();
        ggml_cuda_pdl_lc();
        if (!has_r0) {
            return;
        }
    } else {
        ggml_cuda_pdl_sync();
        ggml_cuda_pdl_lc();
        if (!has_r0) {
            return;
        }
        if (c < ncols) {
            cur0 = mmvf_load_bf16_cg(w0 + c);
            if (has_r1) {
                cur1 = mmvf_load_bf16_cg(w1 + c);
            }
        }
    }

#pragma unroll 4
    while (c < ncols) {
        const float4 x0 = *reinterpret_cast<const float4 *>(x + c);
        const float4 x1 = *reinterpret_cast<const float4 *>(x + c + 4);
        const int cn = c + STEP;
        int4 nxt0 = {}, nxt1 = {};
        if (cn < ncols) {
            nxt0 = mmvf_load_bf16_cg(w0 + cn);
            if (has_r1) {
                nxt1 = mmvf_load_bf16_cg(w1 + cn);
            }
        }
        sum0 = mmvf_fma8_bf16(sum0, cur0, x0, x1);
        if (has_r1) {
            sum1 = mmvf_fma8_bf16(sum1, cur1, x0, x1);
        }
        cur0 = nxt0;
        cur1 = nxt1;
        c = cn;
    }

    sum0 = warp_reduce_sum(sum0);
    if (has_r1) {
        sum1 = warp_reduce_sum(sum1);
    }
    if (lane == 0) {
        dst[row0] = sum0;
        if (has_r1) {
            dst[row0 + 1] = sum1;
        }
    }
}

// Fused T=1 BF16 1-row/warp GEMV + DSV4_HC_POST inject epilogue (4 warps/block = 4 rows/block).
// Better wave balance on Blackwell for nrows <= 2048, ncols >= 4096 (e.g. ssm_out/wo 2048x4096 -> 512 CTAs).
template <bool prefetch_w>
static __global__ void __launch_bounds__(128) mul_mat_vec_f_vec4_r1_hc_post_bf16(
        const nv_bfloat16 * w_base, const float * x,
        const float * hc_res, const float * hc_inj, float * dst,
        const int ncols, const int nrows, const int64_t stride_row,
        const int64_t hc_inj_sp0, const float hc_inj_scale) {
    const int row   = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane  = threadIdx.x & 31;
    const bool valid = row < nrows;
    const nv_bfloat16 * w0 = valid ? (w_base + int64_t(row) * stride_row) : nullptr;

    constexpr int STEP = WARP_SIZE * 8;
    int c = lane * 8;
    float sum0 = 0.0f;

    __shared__ float s_pv[4];
    int4 cur0 = {};
    if constexpr (prefetch_w) {
        if (valid && c < ncols) {
            cur0 = mmvf_load_bf16_cg(w0 + c);
        }
        ggml_cuda_pdl_sync();
        ggml_cuda_pdl_lc();
    } else {
        ggml_cuda_pdl_sync();
        ggml_cuda_pdl_lc();
        if (valid && c < ncols) {
            cur0 = mmvf_load_bf16_cg(w0 + c);
        }
    }

    if (threadIdx.x < 4) {
        const float pv_raw = hc_inj[(int64_t) threadIdx.x * hc_inj_sp0];
        const float scaled = __fmaf_rn(hc_inj_scale, pv_raw, 0.0f);
        s_pv[threadIdx.x] = __fmaf_rn(2.0f, 1.0f / (1.0f + expf(-scaled)), 0.0f);
    }
    __syncthreads();
    if (!valid) {
        return;
    }

#pragma unroll 4
    while (c < ncols) {
        const float4 x0 = *reinterpret_cast<const float4 *>(x + c);
        const float4 x1 = *reinterpret_cast<const float4 *>(x + c + 4);
        const int cn = c + STEP;
        int4 nxt0 = {};
        if (cn < ncols) {
            nxt0 = mmvf_load_bf16_cg(w0 + cn);
        }
        sum0 = mmvf_fma8_bf16(sum0, cur0, x0, x1);
        cur0 = nxt0;
        c = cn;
    }

    sum0 = warp_reduce_sum(sum0);
    if (lane == 0) {
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const int64_t idx = (int64_t) h * nrows + row;
            dst[idx] = __fadd_rn(__fmul_rn(sum0, s_pv[h]), hc_res[idx]);
        }
    }
}

// Fused T=1 BF16 2-row/warp GEMV + DSV4_HC_POST inject epilogue (4 warps/block = 8 rows/block).
template <bool prefetch_w>
static __global__ void __launch_bounds__(128) mul_mat_vec_f_vec4_r2_hc_post_bf16(
        const nv_bfloat16 * w_base, const float * x,
        const float * hc_res, const float * hc_inj, float * dst,
        const int ncols, const int nrows, const int64_t stride_row,
        const int64_t hc_inj_sp0, const float hc_inj_scale) {
    const int warp_id = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane    = threadIdx.x & 31;
    const int row0    = warp_id * 2;
    const bool has_r0 = row0 < nrows;
    const bool has_r1 = (row0 + 1) < nrows;
    const nv_bfloat16 * w0 = has_r0 ? (w_base + int64_t(row0 + 0) * stride_row) : nullptr;
    const nv_bfloat16 * w1 = has_r1 ? (w_base + int64_t(row0 + 1) * stride_row) : nullptr;

    constexpr int STEP = WARP_SIZE * 8;
    int c = lane * 8;
    float sum0 = 0.0f;
    float sum1 = 0.0f;

    __shared__ float s_pv[4];
    int4 cur0 = {}, cur1 = {};
    if constexpr (prefetch_w) {
        if (has_r0 && c < ncols) {
            cur0 = mmvf_load_bf16_cg(w0 + c);
        }
        if (has_r1 && c < ncols) {
            cur1 = mmvf_load_bf16_cg(w1 + c);
        }
        ggml_cuda_pdl_sync();
        ggml_cuda_pdl_lc();
    } else {
        ggml_cuda_pdl_sync();
        ggml_cuda_pdl_lc();
        if (has_r0 && c < ncols) {
            cur0 = mmvf_load_bf16_cg(w0 + c);
            if (has_r1) {
                cur1 = mmvf_load_bf16_cg(w1 + c);
            }
        }
    }

    if (threadIdx.x < 4) {
        const float pv_raw = hc_inj[(int64_t) threadIdx.x * hc_inj_sp0];
        const float scaled = __fmaf_rn(hc_inj_scale, pv_raw, 0.0f);
        s_pv[threadIdx.x] = __fmaf_rn(2.0f, 1.0f / (1.0f + expf(-scaled)), 0.0f);
    }
    __syncthreads();
    if (!has_r0) {
        return;
    }

#pragma unroll 4
    while (c < ncols) {
        const float4 x0 = *reinterpret_cast<const float4 *>(x + c);
        const float4 x1 = *reinterpret_cast<const float4 *>(x + c + 4);
        const int cn = c + STEP;
        int4 nxt0 = {}, nxt1 = {};
        if (cn < ncols) {
            nxt0 = mmvf_load_bf16_cg(w0 + cn);
            if (has_r1) {
                nxt1 = mmvf_load_bf16_cg(w1 + cn);
            }
        }
        sum0 = mmvf_fma8_bf16(sum0, cur0, x0, x1);
        if (has_r1) {
            sum1 = mmvf_fma8_bf16(sum1, cur1, x0, x1);
        }
        cur0 = nxt0;
        cur1 = nxt1;
        c = cn;
    }

    sum0 = warp_reduce_sum(sum0);
    if (has_r1) {
        sum1 = warp_reduce_sum(sum1);
    }
    if (lane == 0) {
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const float pv = s_pv[h];
            const int64_t idx0 = (int64_t) h * nrows + row0;
            dst[idx0] = __fadd_rn(__fmul_rn(sum0, pv), hc_res[idx0]);
            if (has_r1) {
                dst[idx0 + 1] = __fadd_rn(__fmul_rn(sum1, pv), hc_res[idx0 + 1]);
            }
        }
    }
}

// Fused T=2..8 BF16 GEMV + DSV4_HC_POST inject epilogue (4 warps/block = 4 rows/block).
template <int ncols_dst, bool prefetch_w>
static __global__ void __launch_bounds__(128) mul_mat_vec_f_vec4_hc_post_bf16(
        const nv_bfloat16 * w_base, const float * x,
        const float * hc_res, const float * hc_inj, float * dst,
        const int ncols, const int nrows, const int64_t stride_row, const int64_t stride_col_y,
        const int64_t hc_inj_sp0, const int64_t hc_inj_sp1, const float hc_inj_scale) {
    const int row  = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const bool valid = row < nrows;
    const nv_bfloat16 * wr = valid ? (w_base + int64_t(row) * stride_row) : nullptr;

    constexpr int STEP = WARP_SIZE * 8;
    int c = lane * 8;
    float sum[ncols_dst] = {};

    __shared__ float s_pv[ncols_dst][4];
    int4 cur = {};
    if constexpr (prefetch_w) {
        if (valid && c < ncols) {
            cur = mmvf_load_bf16_cg(wr + c);
        }
        ggml_cuda_pdl_sync();
        ggml_cuda_pdl_lc();
    } else {
        ggml_cuda_pdl_sync();
        ggml_cuda_pdl_lc();
        if (valid && c < ncols) {
            cur = mmvf_load_bf16_cg(wr + c);
        }
    }

    if (threadIdx.x < ncols_dst * 4) {
        const int tok = threadIdx.x >> 2;
        const int h   = threadIdx.x & 3;
        const float pv_raw = hc_inj[(int64_t) h * hc_inj_sp0 + (int64_t) tok * hc_inj_sp1];
        const float scaled = __fmaf_rn(hc_inj_scale, pv_raw, 0.0f);
        s_pv[tok][h] = __fmaf_rn(2.0f, 1.0f / (1.0f + expf(-scaled)), 0.0f);
    }
    __syncthreads();
    if (!valid) {
        return;
    }

#pragma unroll 2
    while (c < ncols) {
        const int cn = c + STEP;
        int4 nxt = {};
        if (cn < ncols) {
            nxt = mmvf_load_bf16_cg(wr + cn);
        }
#pragma unroll
        for (int t = 0; t < ncols_dst; ++t) {
            const float * xt = x + (int64_t) t * stride_col_y + c;
            const float4 x0 = *reinterpret_cast<const float4 *>(xt);
            const float4 x1 = *reinterpret_cast<const float4 *>(xt + 4);
            sum[t] = mmvf_fma8_bf16(sum[t], cur, x0, x1);
        }
        cur = nxt;
        c = cn;
    }

#pragma unroll
    for (int t = 0; t < ncols_dst; ++t) {
        sum[t] = warp_reduce_sum(sum[t]);
    }
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < ncols_dst; ++t) {
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                const int64_t idx = ((int64_t) t * 4 + h) * nrows + row;
                dst[idx] = __fadd_rn(__fmul_rn(sum[t], s_pv[t][h]), hc_res[idx]);
            }
        }
    }
}

bool ggml_cuda_mul_mat_vec_bf16_hc_post(ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1,
        const ggml_tensor * hc_residual, const ggml_tensor * hc_inject, float hc_inject_scale,
        ggml_tensor * dst) {
    if (!src0 || !src1 || !hc_residual || !hc_inject || !dst) {
        return false;
    }
    if (src0->type != GGML_TYPE_BF16 || src1->type != GGML_TYPE_F32 ||
            hc_residual->type != GGML_TYPE_F32 || hc_inject->type != GGML_TYPE_F32 ||
            dst->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t ncols    = src0->ne[0];
    const int64_t nrows    = src0->ne[1];
    const int64_t n_tokens = src1->ne[1];
    if (n_tokens < 1 || n_tokens > 8 || nrows < 64 || ncols < 64 ||
            src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[0] != ncols ||
            src1->ne[2] != 1 || src1->ne[3] != 1 ||
            (ncols % 8) != 0 || src0->nb[0] != sizeof(nv_bfloat16) ||
            ((uintptr_t) src0->data % 16) != 0 || (src0->nb[1] % 16) != 0 ||
            src1->nb[0] != sizeof(float) || ((uintptr_t) src1->data % 16) != 0 ||
            (n_tokens > 1 && (src1->nb[1] % 16) != 0) ||
            !ggml_is_contiguous(hc_residual) || !ggml_is_contiguous(dst) ||
            hc_residual->ne[0] != nrows || hc_residual->ne[1] != 4 ||
            hc_residual->ne[2] != n_tokens || hc_residual->ne[3] != 1 ||
            dst->ne[0] != nrows || dst->ne[1] != 4 || dst->ne[2] != n_tokens || dst->ne[3] != 1 ||
            hc_inject->ne[0] != 4 || hc_inject->ne[1] != n_tokens ||
            hc_inject->nb[0] != sizeof(float) || (hc_inject->nb[1] % sizeof(float)) != 0) {
        return false;
    }
    const int64_t stride_row   = src0->nb[1] / sizeof(nv_bfloat16);
    const int64_t stride_col_y = n_tokens > 1 ? (src1->nb[1] / sizeof(float)) : 0;
    const int64_t hc_inj_sp0   = hc_inject->nb[0] / sizeof(float);
    const int64_t hc_inj_sp1   = hc_inject->nb[1] / sizeof(float);
    const bool immutable_w     = ggml_cuda_tensor_is_immutable_weights(src0);
    cudaStream_t stream        = ctx.stream();

    if (n_tokens == 1) {
        if (nrows <= 2048 && ncols >= 4096) {
            const dim3 grid((unsigned) ((nrows + 3) / 4));
            const dim3 block(128);
            const ggml_cuda_kernel_launch_params params(grid, block, 0, stream);
            if (immutable_w) {
                ggml_cuda_kernel_launch(mul_mat_vec_f_vec4_r1_hc_post_bf16<true>, params,
                    (const nv_bfloat16 *) src0->data, (const float *) src1->data,
                    (const float *) hc_residual->data, (const float *) hc_inject->data, (float *) dst->data,
                    (int) ncols, (int) nrows, stride_row, hc_inj_sp0, hc_inject_scale);
            } else {
                ggml_cuda_kernel_launch(mul_mat_vec_f_vec4_r1_hc_post_bf16<false>, params,
                    (const nv_bfloat16 *) src0->data, (const float *) src1->data,
                    (const float *) hc_residual->data, (const float *) hc_inject->data, (float *) dst->data,
                    (int) ncols, (int) nrows, stride_row, hc_inj_sp0, hc_inject_scale);
            }
            return true;
        }
        const dim3 grid((unsigned) ((nrows + 7) / 8));
        const dim3 block(128);
        const ggml_cuda_kernel_launch_params params(grid, block, 0, stream);
        if (immutable_w) {
            ggml_cuda_kernel_launch(mul_mat_vec_f_vec4_r2_hc_post_bf16<true>, params,
                (const nv_bfloat16 *) src0->data, (const float *) src1->data,
                (const float *) hc_residual->data, (const float *) hc_inject->data, (float *) dst->data,
                (int) ncols, (int) nrows, stride_row, hc_inj_sp0, hc_inject_scale);
        } else {
            ggml_cuda_kernel_launch(mul_mat_vec_f_vec4_r2_hc_post_bf16<false>, params,
                (const nv_bfloat16 *) src0->data, (const float *) src1->data,
                (const float *) hc_residual->data, (const float *) hc_inject->data, (float *) dst->data,
                (int) ncols, (int) nrows, stride_row, hc_inj_sp0, hc_inject_scale);
        }
        return true;
    }

    const dim3 grid((unsigned) ((nrows + 3) / 4));
    const dim3 block(128);
    const ggml_cuda_kernel_launch_params params(grid, block, 0, stream);
    auto launch_t = [&](auto pw_tag) {
        constexpr bool PW = decltype(pw_tag)::value;
        switch (n_tokens) {
            case 2: ggml_cuda_kernel_launch(mul_mat_vec_f_vec4_hc_post_bf16<2, PW>, params, (const nv_bfloat16 *) src0->data, (const float *) src1->data, (const float *) hc_residual->data, (const float *) hc_inject->data, (float *) dst->data, (int) ncols, (int) nrows, stride_row, stride_col_y, hc_inj_sp0, hc_inj_sp1, hc_inject_scale); break;
            case 3: ggml_cuda_kernel_launch(mul_mat_vec_f_vec4_hc_post_bf16<3, PW>, params, (const nv_bfloat16 *) src0->data, (const float *) src1->data, (const float *) hc_residual->data, (const float *) hc_inject->data, (float *) dst->data, (int) ncols, (int) nrows, stride_row, stride_col_y, hc_inj_sp0, hc_inj_sp1, hc_inject_scale); break;
            case 4: ggml_cuda_kernel_launch(mul_mat_vec_f_vec4_hc_post_bf16<4, PW>, params, (const nv_bfloat16 *) src0->data, (const float *) src1->data, (const float *) hc_residual->data, (const float *) hc_inject->data, (float *) dst->data, (int) ncols, (int) nrows, stride_row, stride_col_y, hc_inj_sp0, hc_inj_sp1, hc_inject_scale); break;
            case 5: ggml_cuda_kernel_launch(mul_mat_vec_f_vec4_hc_post_bf16<5, PW>, params, (const nv_bfloat16 *) src0->data, (const float *) src1->data, (const float *) hc_residual->data, (const float *) hc_inject->data, (float *) dst->data, (int) ncols, (int) nrows, stride_row, stride_col_y, hc_inj_sp0, hc_inj_sp1, hc_inject_scale); break;
            case 6: ggml_cuda_kernel_launch(mul_mat_vec_f_vec4_hc_post_bf16<6, PW>, params, (const nv_bfloat16 *) src0->data, (const float *) src1->data, (const float *) hc_residual->data, (const float *) hc_inject->data, (float *) dst->data, (int) ncols, (int) nrows, stride_row, stride_col_y, hc_inj_sp0, hc_inj_sp1, hc_inject_scale); break;
            case 7: ggml_cuda_kernel_launch(mul_mat_vec_f_vec4_hc_post_bf16<7, PW>, params, (const nv_bfloat16 *) src0->data, (const float *) src1->data, (const float *) hc_residual->data, (const float *) hc_inject->data, (float *) dst->data, (int) ncols, (int) nrows, stride_row, stride_col_y, hc_inj_sp0, hc_inj_sp1, hc_inject_scale); break;
            case 8: ggml_cuda_kernel_launch(mul_mat_vec_f_vec4_hc_post_bf16<8, PW>, params, (const nv_bfloat16 *) src0->data, (const float *) src1->data, (const float *) hc_residual->data, (const float *) hc_inject->data, (float *) dst->data, (int) ncols, (int) nrows, stride_row, stride_col_y, hc_inj_sp0, hc_inj_sp1, hc_inject_scale); break;
            default: GGML_ABORT("fatal error");
        }
    };
    if (immutable_w) {
        launch_t(std::true_type{});
    } else {
        launch_t(std::false_type{});
    }
    return true;
}

// K-split BF16 GEMV for narrow-N matrices at T=1 (1 row/block, KS warps/block): boosts SM occupancy
// on wk/wv (N=512), index_k_proj (N=128), and hc_head_down (N=256) with deterministic reduction.
template <int KS, bool prefetch_w>
static __global__ void __launch_bounds__(KS * 32) mul_mat_vec_f_vec4_ksplit_bf16(
        const nv_bfloat16 * w_base, const float * x, float * dst,
        const int ncols, const int nrows, const int64_t stride_row) {
    const int row  = blockIdx.x;
    if (row >= nrows) {
        ggml_cuda_pdl_sync();
        ggml_cuda_pdl_lc();
        return;
    }
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int slice_k = ncols / KS;
    const int k_begin = warp * slice_k;
    const int k_end   = k_begin + slice_k;
    const nv_bfloat16 * w = w_base + int64_t(row) * stride_row;

    constexpr int STEP = WARP_SIZE * 8;
    int c = k_begin + lane * 8;
    float sum = 0.0f;

    int4 cur = {};
    if constexpr (prefetch_w) {
        cur = mmvf_load_bf16_cg(w + c);
        ggml_cuda_pdl_sync();
        ggml_cuda_pdl_lc();
    } else {
        ggml_cuda_pdl_sync();
        ggml_cuda_pdl_lc();
        cur = mmvf_load_bf16_cg(w + c);
    }

#pragma unroll 4
    while (c < k_end) {
        const float4 x0 = *reinterpret_cast<const float4 *>(x + c);
        const float4 x1 = *reinterpret_cast<const float4 *>(x + c + 4);
        const int cn = c + STEP;
        int4 nxt = {};
        if (cn < k_end) {
            nxt = mmvf_load_bf16_cg(w + cn);
        }
        sum = mmvf_fma8_bf16(sum, cur, x0, x1);
        cur = nxt;
        c = cn;
    }

    sum = warp_reduce_sum(sum);
    __shared__ float s_part[KS];
    if (lane == 0) {
        s_part[warp] = sum;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = s_part[0];
#pragma unroll
        for (int s = 1; s < KS; ++s) {
            total += s_part[s];
        }
        dst[row] = total;
    }
}

// K-split BF16 fused gate+up+SwiGLU GEMV for T=1..8 (1 row/block, KS warps/block):
// reads x once for both up and gate weights with deterministic K-split reduction.
template <int n_tokens, int KS, bool prefetch_w>
static __global__ void __launch_bounds__(KS * 32) mul_mat_vec_f_vec4_swiglu_bf16(
        const nv_bfloat16 * w_up_base, const nv_bfloat16 * w_gate_base,
        const float * x, float * dst,
        const int ncols, const int nrows, const int64_t stride_row,
        const int64_t stride_x, const int64_t stride_dst) {
    const int row  = blockIdx.x;
    if (row >= nrows) {
        ggml_cuda_pdl_sync();
        ggml_cuda_pdl_lc();
        return;
    }
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int slice_k = ncols / KS;
    const int k_begin = warp * slice_k;
    const int k_end   = k_begin + slice_k;
    const nv_bfloat16 * w_up   = w_up_base   + int64_t(row) * stride_row;
    const nv_bfloat16 * w_gate = w_gate_base + int64_t(row) * stride_row;

    constexpr int STEP = WARP_SIZE * 8;
    int c = k_begin + lane * 8;
    float sum_u[n_tokens] = { 0.0f };
    float sum_g[n_tokens] = { 0.0f };

    int4 cu = {}, cg = {};
    if constexpr (prefetch_w) {
        cu = mmvf_load_bf16_cg(w_up + c);
        cg = mmvf_load_bf16_cg(w_gate + c);
        ggml_cuda_pdl_sync();
        ggml_cuda_pdl_lc();
    } else {
        ggml_cuda_pdl_sync();
        ggml_cuda_pdl_lc();
        cu = mmvf_load_bf16_cg(w_up + c);
        cg = mmvf_load_bf16_cg(w_gate + c);
    }

#pragma unroll 4
    while (c < k_end) {
        const int cn = c + STEP;
        int4 nu = {}, ng = {};
        if (cn < k_end) {
            nu = mmvf_load_bf16_cg(w_up + cn);
            ng = mmvf_load_bf16_cg(w_gate + cn);
        }
#pragma unroll
        for (int t = 0; t < n_tokens; ++t) {
            const float4 x0 = *reinterpret_cast<const float4 *>(x + int64_t(t) * stride_x + c);
            const float4 x1 = *reinterpret_cast<const float4 *>(x + int64_t(t) * stride_x + c + 4);
            sum_u[t] = mmvf_fma8_bf16(sum_u[t], cu, x0, x1);
            sum_g[t] = mmvf_fma8_bf16(sum_g[t], cg, x0, x1);
        }
        cu = nu;
        cg = ng;
        c = cn;
    }

    __shared__ float s_u[KS][n_tokens];
    __shared__ float s_g[KS][n_tokens];
#pragma unroll
    for (int t = 0; t < n_tokens; ++t) {
        const float su = warp_reduce_sum(sum_u[t]);
        const float sg = warp_reduce_sum(sum_g[t]);
        if (lane == 0) {
            s_u[warp][t] = su;
            s_g[warp][t] = sg;
        }
    }
    __syncthreads();
    if (threadIdx.x < n_tokens) {
        const int t = threadIdx.x;
        float u = s_u[0][t];
        float g = s_g[0][t];
#pragma unroll
        for (int s = 1; s < KS; ++s) {
            u += s_u[s][t];
            g += s_g[s][t];
        }
        dst[int64_t(t) * stride_dst + row] = ggml_cuda_op_silu_single(g) * u;
    }
}

// 4-row-per-warp streaming GEMV for large vocab projections (lm_head, n_tokens == 1):
// loads x once per 4 rows (4x less L1/L2 x-traffic) and uses evict-first __ldcs on weights
// so streaming a ~922 MB lm_head does not thrash hot layer weights out of L2 cache.
template <typename T, bool has_softcap = false, bool round_x_bf16 = false>
static __global__ void mul_mat_vec_f_vec4_r4(
        const T * w_base, const float * x, float * dst,
        const int ncols, const int nrows, const int64_t stride_row,
        const float sc_scale = 0.0f, const float sc_cap = 0.0f) {
    const int warp_id = blockIdx.x * (blockDim.x / WARP_SIZE) + threadIdx.x / WARP_SIZE;
    const int lane    = threadIdx.x % WARP_SIZE;
    const int row0    = warp_id * 4;
    ggml_cuda_pdl_sync();
    ggml_cuda_pdl_lc();
    if (row0 >= nrows) {
        return;
    }

    constexpr int STEP = WARP_SIZE * 8;
    if (row0 + 3 < nrows) {
        const T * w0 = w_base + int64_t(row0 + 0) * stride_row;
        const T * w1 = w_base + int64_t(row0 + 1) * stride_row;
        const T * w2 = w_base + int64_t(row0 + 2) * stride_row;
        const T * w3 = w_base + int64_t(row0 + 3) * stride_row;
        float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;

        auto load_vec = [](const T * p) -> int4 {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
            return __ldcs(reinterpret_cast<const int4 *>(p));
#else
            return *reinterpret_cast<const int4 *>(p);
#endif
        };
        auto dot8 = [](const int4 & raw, const float4 & x0, const float4 & x1) -> float {
            float2 wf[4];
            if constexpr (std::is_same_v<T, half>) {
                const half2 * h = reinterpret_cast<const half2 *>(&raw);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    wf[k] = __half22float2(h[k]);
                }
            } else {
                const nv_bfloat162 * h = reinterpret_cast<const nv_bfloat162 *>(&raw);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    wf[k] = __bfloat1622float2(h[k]);
#else
                    wf[k] = make_float2(__bfloat162float(h[k].x), __bfloat162float(h[k].y));
#endif
                }
            }
            return wf[0].x * x0.x + wf[0].y * x0.y + wf[1].x * x0.z + wf[1].y * x0.w +
                   wf[2].x * x1.x + wf[2].y * x1.y + wf[3].x * x1.z + wf[3].y * x1.w;
        };

#pragma unroll 4
        for (int c = lane * 8; c < ncols; c += STEP) {
            float4 x0 = *reinterpret_cast<const float4 *>(x + c);
            float4 x1 = *reinterpret_cast<const float4 *>(x + c + 4);
            if constexpr (round_x_bf16) {
                x0 = mmvf_round_f4_bf16(x0);
                x1 = mmvf_round_f4_bf16(x1);
            }
            const int4 r0 = load_vec(w0 + c);
            const int4 r1 = load_vec(w1 + c);
            const int4 r2 = load_vec(w2 + c);
            const int4 r3 = load_vec(w3 + c);
            sum0 += dot8(r0, x0, x1);
            sum1 += dot8(r1, x0, x1);
            sum2 += dot8(r2, x0, x1);
            sum3 += dot8(r3, x0, x1);
        }
        sum0 = warp_reduce_sum(sum0);
        sum1 = warp_reduce_sum(sum1);
        sum2 = warp_reduce_sum(sum2);
        sum3 = warp_reduce_sum(sum3);
        if (lane == 0) {
            if constexpr (has_softcap) {
                sum0 = tanhf(sc_scale * sum0) * sc_cap;
                sum1 = tanhf(sc_scale * sum1) * sc_cap;
                sum2 = tanhf(sc_scale * sum2) * sc_cap;
                sum3 = tanhf(sc_scale * sum3) * sc_cap;
            }
            dst[row0 + 0] = sum0;
            dst[row0 + 1] = sum1;
            dst[row0 + 2] = sum2;
            dst[row0 + 3] = sum3;
        }
        return;
    }

    for (int r = row0; r < nrows; ++r) {
        const T * w = w_base + int64_t(r) * stride_row;
        float sum[1] = { 0.0f };
        if constexpr (std::is_same_v<T, half>) {
            mmvf_f16_row_dot<1>(w, x, 0, ncols, lane, sum);
        } else {
            mmvf_bf16_row_dot<1, false, round_x_bf16>(w, x, 0, ncols, lane, sum);
        }
        float s = warp_reduce_sum(sum[0]);
        if (lane == 0) {
            if constexpr (has_softcap) {
                s = tanhf(sc_scale * s) * sc_cap;
            }
            dst[r] = s;
        }
    }
}

// 2-row-per-warp streaming BF16 GEMV for wide vocab projections (lm_head, 2 <= n_tokens <= 8):
// halves L1 activation bandwidth by sharing each token's x load across 2 rows and streams weights
// via __ldcs while preserving exact FP32 accumulation (GGML_PREC_F32).
template <int n_tokens, bool has_softcap = false, bool round_x_bf16 = false>
static __global__ void __launch_bounds__(128) mul_mat_vec_f_vec4_r2_multi_bf16(
        const nv_bfloat16 * w_base, const float * x, float * dst,
        const int ncols, const int nrows, const int64_t stride_row,
        const int64_t stride_x, const int64_t stride_dst,
        const float sc_scale = 0.0f, const float sc_cap = 0.0f) {
    const int warp_id = blockIdx.x * (blockDim.x / WARP_SIZE) + threadIdx.x / WARP_SIZE;
    const int lane    = threadIdx.x % WARP_SIZE;
    const int row0    = warp_id * 2;
    ggml_cuda_pdl_sync();
    ggml_cuda_pdl_lc();
    if (row0 >= nrows) {
        return;
    }

    constexpr int STEP = WARP_SIZE * 8;
    auto load_w = [](const nv_bfloat16 * p) -> int4 {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        return __ldcs(reinterpret_cast<const int4 *>(p));
#else
        return *reinterpret_cast<const int4 *>(p);
#endif
    };
    auto load_x4 = [](const float * p) -> float4 {
        const float4 v = *reinterpret_cast<const float4 *>(p);
        if constexpr (round_x_bf16) {
            return mmvf_round_f4_bf16(v);
        }
        return v;
    };
    auto unpack_bf16_8 = [](const int4 & raw, float2 (&wf)[4]) {
        const nv_bfloat162 * h = reinterpret_cast<const nv_bfloat162 *>(&raw);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            wf[k] = __bfloat1622float2(h[k]);
#else
            wf[k] = make_float2(__bfloat162float(h[k].x), __bfloat162float(h[k].y));
#endif
        }
    };

    if (row0 + 1 < nrows) {
        const nv_bfloat16 * w0 = w_base + int64_t(row0 + 0) * stride_row;
        const nv_bfloat16 * w1 = w_base + int64_t(row0 + 1) * stride_row;
        float sum0[n_tokens] = { 0.0f };
        float sum1[n_tokens] = { 0.0f };

#pragma unroll 2
        for (int c = lane * 8; c < ncols; c += STEP) {
            const int4 r0 = load_w(w0 + c);
            const int4 r1 = load_w(w1 + c);
            float2 wf0[4], wf1[4];
            unpack_bf16_8(r0, wf0);
            unpack_bf16_8(r1, wf1);
#pragma unroll
            for (int t = 0; t < n_tokens; ++t) {
                const float4 x0 = load_x4(x + int64_t(t) * stride_x + c);
                const float4 x1 = load_x4(x + int64_t(t) * stride_x + c + 4);
                sum0[t] = fmaf(wf0[0].x, x0.x, sum0[t]);
                sum0[t] = fmaf(wf0[0].y, x0.y, sum0[t]);
                sum0[t] = fmaf(wf0[1].x, x0.z, sum0[t]);
                sum0[t] = fmaf(wf0[1].y, x0.w, sum0[t]);
                sum0[t] = fmaf(wf0[2].x, x1.x, sum0[t]);
                sum0[t] = fmaf(wf0[2].y, x1.y, sum0[t]);
                sum0[t] = fmaf(wf0[3].x, x1.z, sum0[t]);
                sum0[t] = fmaf(wf0[3].y, x1.w, sum0[t]);
                sum1[t] = fmaf(wf1[0].x, x0.x, sum1[t]);
                sum1[t] = fmaf(wf1[0].y, x0.y, sum1[t]);
                sum1[t] = fmaf(wf1[1].x, x0.z, sum1[t]);
                sum1[t] = fmaf(wf1[1].y, x0.w, sum1[t]);
                sum1[t] = fmaf(wf1[2].x, x1.x, sum1[t]);
                sum1[t] = fmaf(wf1[2].y, x1.y, sum1[t]);
                sum1[t] = fmaf(wf1[3].x, x1.z, sum1[t]);
                sum1[t] = fmaf(wf1[3].y, x1.w, sum1[t]);
            }
        }
#pragma unroll
        for (int t = 0; t < n_tokens; ++t) {
            float s0 = warp_reduce_sum(sum0[t]);
            float s1 = warp_reduce_sum(sum1[t]);
            if (lane == 0) {
                if constexpr (has_softcap) {
                    s0 = tanhf(sc_scale * s0) * sc_cap;
                    s1 = tanhf(sc_scale * s1) * sc_cap;
                }
                dst[int64_t(t) * stride_dst + row0 + 0] = s0;
                dst[int64_t(t) * stride_dst + row0 + 1] = s1;
            }
        }
        return;
    }

    const nv_bfloat16 * w0 = w_base + int64_t(row0) * stride_row;
    float sum0[n_tokens] = { 0.0f };
    for (int c = lane * 8; c < ncols; c += STEP) {
        const int4 r0 = load_w(w0 + c);
        float2 wf0[4];
        unpack_bf16_8(r0, wf0);
#pragma unroll
        for (int t = 0; t < n_tokens; ++t) {
            const float4 x0 = load_x4(x + int64_t(t) * stride_x + c);
            const float4 x1 = load_x4(x + int64_t(t) * stride_x + c + 4);
            sum0[t] = fmaf(wf0[0].x, x0.x, sum0[t]);
            sum0[t] = fmaf(wf0[0].y, x0.y, sum0[t]);
            sum0[t] = fmaf(wf0[1].x, x0.z, sum0[t]);
            sum0[t] = fmaf(wf0[1].y, x0.w, sum0[t]);
            sum0[t] = fmaf(wf0[2].x, x1.x, sum0[t]);
            sum0[t] = fmaf(wf0[2].y, x1.y, sum0[t]);
            sum0[t] = fmaf(wf0[3].x, x1.z, sum0[t]);
            sum0[t] = fmaf(wf0[3].y, x1.w, sum0[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < n_tokens; ++t) {
        float s0 = warp_reduce_sum(sum0[t]);
        if (lane == 0) {
            if constexpr (has_softcap) {
                s0 = tanhf(sc_scale * s0) * sc_cap;
            }
            dst[int64_t(t) * stride_dst + row0] = s0;
        }
    }
}

// Vectorized F16/BF16 GEMV reading (x * x_mul) inline, fusing trailing attention gate multiply into wo,
// with optional fused static short_conv (+ residual add) epilogue for n_tokens == 1.
template <typename T, int n_tokens, bool prefetch_w, bool has_sc = false>
static __global__ void mul_mat_vec_f_vec4_mul(
        const T * w_base, const float * x, const float * x_mul, float * dst,
        const int ncols, const int nrows, const int64_t stride_row,
        const int64_t stride_x, const int64_t stride_mul, const int64_t stride_dst,
        const ggml_cuda_mmvf_short_conv_epilogue sc = {}) {
    const int row  = blockIdx.x * (blockDim.x / WARP_SIZE) + threadIdx.x / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    if (row >= nrows) {
        return;
    }
    const T * w = w_base + int64_t(row) * stride_row;
    float sum[n_tokens]  = { 0.0f };
    constexpr int STEP = WARP_SIZE * 8;
    int c = lane * 8;
    if constexpr (n_tokens > 4) {
        auto load_w = [](const T * p) -> int4 {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
            return __ldcs(reinterpret_cast<const int4 *>(p));
#else
            return *reinterpret_cast<const int4 *>(p);
#endif
        };
        if constexpr (prefetch_w) {
            int4 raw0 = {};
            if (c < ncols) {
                raw0 = load_w(w + c);
            }
            ggml_cuda_pdl_sync();
            ggml_cuda_pdl_lc();
            if (c < ncols) {
                float2 wf[4];
                if constexpr (std::is_same_v<T, half>) {
                    const half2 * h = reinterpret_cast<const half2 *>(&raw0);
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        wf[k] = __half22float2(h[k]);
                    }
                } else {
                    const nv_bfloat162 * h = reinterpret_cast<const nv_bfloat162 *>(&raw0);
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                        wf[k] = __bfloat1622float2(h[k]);
#else
                        wf[k] = make_float2(__bfloat162float(h[k].x), __bfloat162float(h[k].y));
#endif
                    }
                }
#pragma unroll
                for (int t = 0; t < n_tokens; ++t) {
                    const float4 x0 = *reinterpret_cast<const float4 *>(x + t * stride_x + c);
                    const float4 x1 = *reinterpret_cast<const float4 *>(x + t * stride_x + c + 4);
                    const float4 g0 = *reinterpret_cast<const float4 *>(x_mul + t * stride_mul + c);
                    const float4 g1 = *reinterpret_cast<const float4 *>(x_mul + t * stride_mul + c + 4);
                    sum[t] += wf[0].x * (x0.x * g0.x) + wf[0].y * (x0.y * g0.y) +
                              wf[1].x * (x0.z * g0.z) + wf[1].y * (x0.w * g0.w) +
                              wf[2].x * (x1.x * g1.x) + wf[2].y * (x1.y * g1.y) +
                              wf[3].x * (x1.z * g1.z) + wf[3].y * (x1.w * g1.w);
                }
                c += STEP;
            }
        } else {
            ggml_cuda_pdl_sync();
            ggml_cuda_pdl_lc();
        }
        for (; c < ncols; c += STEP) {
            const int4 raw = load_w(w + c);
            float2 wf[4];
            if constexpr (std::is_same_v<T, half>) {
                const half2 * h = reinterpret_cast<const half2 *>(&raw);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    wf[k] = __half22float2(h[k]);
                }
            } else {
                const nv_bfloat162 * h = reinterpret_cast<const nv_bfloat162 *>(&raw);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    wf[k] = __bfloat1622float2(h[k]);
#else
                    wf[k] = make_float2(__bfloat162float(h[k].x), __bfloat162float(h[k].y));
#endif
                }
            }
#pragma unroll
            for (int t = 0; t < n_tokens; ++t) {
                const float4 x0 = *reinterpret_cast<const float4 *>(x + t * stride_x + c);
                const float4 x1 = *reinterpret_cast<const float4 *>(x + t * stride_x + c + 4);
                const float4 g0 = *reinterpret_cast<const float4 *>(x_mul + t * stride_mul + c);
                const float4 g1 = *reinterpret_cast<const float4 *>(x_mul + t * stride_mul + c + 4);
                sum[t] += wf[0].x * (x0.x * g0.x) + wf[0].y * (x0.y * g0.y) +
                          wf[1].x * (x0.z * g0.z) + wf[1].y * (x0.w * g0.w) +
                          wf[2].x * (x1.x * g1.x) + wf[2].y * (x1.y * g1.y) +
                          wf[3].x * (x1.z * g1.z) + wf[3].y * (x1.w * g1.w);
            }
        }
#pragma unroll
        for (int t = 0; t < n_tokens; ++t) {
            const float s = warp_reduce_sum(sum[t]);
            if (lane == 0) {
                dst[int64_t(t) * stride_dst + row] = s;
            }
        }
        return;
    }
    float sum1[n_tokens] = { 0.0f };
    if constexpr (prefetch_w) {
        int4 raw0 = {};
        int4 raw1 = {};
        const bool has_pair = (c + STEP < ncols);
        if (has_pair) {
            raw0 = *reinterpret_cast<const int4 *>(w + c);
            raw1 = *reinterpret_cast<const int4 *>(w + c + STEP);
        } else if (c < ncols) {
            raw0 = *reinterpret_cast<const int4 *>(w + c);
        }
        ggml_cuda_pdl_sync();
        ggml_cuda_pdl_lc();
        if (has_pair) {
            float2 wf0[4], wf1[4];
            if constexpr (std::is_same_v<T, half>) {
                const half2 * h0 = reinterpret_cast<const half2 *>(&raw0);
                const half2 * h1 = reinterpret_cast<const half2 *>(&raw1);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    wf0[k] = __half22float2(h0[k]);
                    wf1[k] = __half22float2(h1[k]);
                }
            } else {
                const nv_bfloat162 * h0 = reinterpret_cast<const nv_bfloat162 *>(&raw0);
                const nv_bfloat162 * h1 = reinterpret_cast<const nv_bfloat162 *>(&raw1);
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
            }
#pragma unroll
            for (int t = 0; t < n_tokens; ++t) {
                const float * xt = x + t * stride_x;
                const float * gt = x_mul + t * stride_mul;
                const float4 x0 = *reinterpret_cast<const float4 *>(xt + c);
                const float4 x1 = *reinterpret_cast<const float4 *>(xt + c + 4);
                const float4 g0 = *reinterpret_cast<const float4 *>(gt + c);
                const float4 g1 = *reinterpret_cast<const float4 *>(gt + c + 4);
                const float4 y0 = *reinterpret_cast<const float4 *>(xt + c + STEP);
                const float4 y1 = *reinterpret_cast<const float4 *>(xt + c + STEP + 4);
                const float4 h0 = *reinterpret_cast<const float4 *>(gt + c + STEP);
                const float4 h1 = *reinterpret_cast<const float4 *>(gt + c + STEP + 4);
                sum[t]  += wf0[0].x * (x0.x * g0.x) + wf0[0].y * (x0.y * g0.y) +
                           wf0[1].x * (x0.z * g0.z) + wf0[1].y * (x0.w * g0.w) +
                           wf0[2].x * (x1.x * g1.x) + wf0[2].y * (x1.y * g1.y) +
                           wf0[3].x * (x1.z * g1.z) + wf0[3].y * (x1.w * g1.w);
                sum1[t] += wf1[0].x * (y0.x * h0.x) + wf1[0].y * (y0.y * h0.y) +
                           wf1[1].x * (y0.z * h0.z) + wf1[1].y * (y0.w * h0.w) +
                           wf1[2].x * (y1.x * h1.x) + wf1[2].y * (y1.y * h1.y) +
                           wf1[3].x * (y1.z * h1.z) + wf1[3].y * (y1.w * h1.w);
            }
            c += 2 * STEP;
        } else if (c < ncols) {
            float2 wf[4];
            if constexpr (std::is_same_v<T, half>) {
                const half2 * h = reinterpret_cast<const half2 *>(&raw0);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    wf[k] = __half22float2(h[k]);
                }
            } else {
                const nv_bfloat162 * h = reinterpret_cast<const nv_bfloat162 *>(&raw0);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    wf[k] = __bfloat1622float2(h[k]);
#else
                    wf[k] = make_float2(__bfloat162float(h[k].x), __bfloat162float(h[k].y));
#endif
                }
            }
#pragma unroll
            for (int t = 0; t < n_tokens; ++t) {
                const float4 x0 = *reinterpret_cast<const float4 *>(x + t * stride_x + c);
                const float4 x1 = *reinterpret_cast<const float4 *>(x + t * stride_x + c + 4);
                const float4 g0 = *reinterpret_cast<const float4 *>(x_mul + t * stride_mul + c);
                const float4 g1 = *reinterpret_cast<const float4 *>(x_mul + t * stride_mul + c + 4);
                sum[t] += wf[0].x * (x0.x * g0.x) + wf[0].y * (x0.y * g0.y) +
                          wf[1].x * (x0.z * g0.z) + wf[1].y * (x0.w * g0.w) +
                          wf[2].x * (x1.x * g1.x) + wf[2].y * (x1.y * g1.y) +
                          wf[3].x * (x1.z * g1.z) + wf[3].y * (x1.w * g1.w);
            }
            c += STEP;
        }
    } else {
        ggml_cuda_pdl_sync();
        ggml_cuda_pdl_lc();
    }
    for (; c + STEP < ncols; c += 2 * STEP) {
        const int4 raw0 = *reinterpret_cast<const int4 *>(w + c);
        const int4 raw1 = *reinterpret_cast<const int4 *>(w + c + STEP);
        float2 wf0[4], wf1[4];
        if constexpr (std::is_same_v<T, half>) {
            const half2 * h0 = reinterpret_cast<const half2 *>(&raw0);
            const half2 * h1 = reinterpret_cast<const half2 *>(&raw1);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                wf0[k] = __half22float2(h0[k]);
                wf1[k] = __half22float2(h1[k]);
            }
        } else {
            const nv_bfloat162 * h0 = reinterpret_cast<const nv_bfloat162 *>(&raw0);
            const nv_bfloat162 * h1 = reinterpret_cast<const nv_bfloat162 *>(&raw1);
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
        }
#pragma unroll
        for (int t = 0; t < n_tokens; ++t) {
            const float * xt = x + t * stride_x;
            const float * gt = x_mul + t * stride_mul;
            const float4 x0 = *reinterpret_cast<const float4 *>(xt + c);
            const float4 x1 = *reinterpret_cast<const float4 *>(xt + c + 4);
            const float4 g0 = *reinterpret_cast<const float4 *>(gt + c);
            const float4 g1 = *reinterpret_cast<const float4 *>(gt + c + 4);
            const float4 y0 = *reinterpret_cast<const float4 *>(xt + c + STEP);
            const float4 y1 = *reinterpret_cast<const float4 *>(xt + c + STEP + 4);
            const float4 m0 = *reinterpret_cast<const float4 *>(gt + c + STEP);
            const float4 m1 = *reinterpret_cast<const float4 *>(gt + c + STEP + 4);
            sum[t]  += wf0[0].x * (x0.x * g0.x) + wf0[0].y * (x0.y * g0.y) +
                       wf0[1].x * (x0.z * g0.z) + wf0[1].y * (x0.w * g0.w) +
                       wf0[2].x * (x1.x * g1.x) + wf0[2].y * (x1.y * g1.y) +
                       wf0[3].x * (x1.z * g1.z) + wf0[3].y * (x1.w * g1.w);
            sum1[t] += wf1[0].x * (y0.x * m0.x) + wf1[0].y * (y0.y * m0.y) +
                       wf1[1].x * (y0.z * m0.z) + wf1[1].y * (y0.w * m0.w) +
                       wf1[2].x * (y1.x * m1.x) + wf1[2].y * (y1.y * m1.y) +
                       wf1[3].x * (y1.z * m1.z) + wf1[3].y * (y1.w * m1.w);
        }
    }
    if (c < ncols) {
        const int4 raw = *reinterpret_cast<const int4 *>(w + c);
        float2 wf[4];
        if constexpr (std::is_same_v<T, half>) {
            const half2 * h = reinterpret_cast<const half2 *>(&raw);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                wf[k] = __half22float2(h[k]);
            }
        } else {
            const nv_bfloat162 * h = reinterpret_cast<const nv_bfloat162 *>(&raw);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                wf[k] = __bfloat1622float2(h[k]);
#else
                wf[k] = make_float2(__bfloat162float(h[k].x), __bfloat162float(h[k].y));
#endif
            }
        }
#pragma unroll
        for (int t = 0; t < n_tokens; ++t) {
            const float4 x0 = *reinterpret_cast<const float4 *>(x + t * stride_x + c);
            const float4 x1 = *reinterpret_cast<const float4 *>(x + t * stride_x + c + 4);
            const float4 g0 = *reinterpret_cast<const float4 *>(x_mul + t * stride_mul + c);
            const float4 g1 = *reinterpret_cast<const float4 *>(x_mul + t * stride_mul + c + 4);
            sum[t] += wf[0].x * (x0.x * g0.x) + wf[0].y * (x0.y * g0.y) +
                      wf[1].x * (x0.z * g0.z) + wf[1].y * (x0.w * g0.w) +
                      wf[2].x * (x1.x * g1.x) + wf[2].y * (x1.y * g1.y) +
                      wf[3].x * (x1.z * g1.z) + wf[3].y * (x1.w * g1.w);
        }
    }
    if constexpr (has_sc && n_tokens == 1) {
        const float s = warp_reduce_sum(sum[0] + sum1[0]);
        if (lane == 0) {
            const int K  = sc.K;
            const int K1 = K - 1;
            const float * pc = sc.past + int64_t(row) * sc.past_s1;
            const float * wc = sc.w + int64_t(row) * K;
            float xbuf[8];
#pragma unroll
            for (int k = 0; k < 7; ++k) {
                if (k < K1) {
                    xbuf[k] = pc[k];
                }
            }
            xbuf[K1] = s;
            float y = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                if (k < K) {
                    y += xbuf[k] * wc[k];
                }
            }
            float o = sc.scale * __fadd_rn(s, y) + sc.bias;
            if (sc.res) {
                o = __fadd_rn(sc.res[row], o);
            }
            sc.dst[row] = o;
            float * st = sc.state + int64_t(row) * sc.state_ch_s;
#pragma unroll
            for (int k = 0; k < 7; ++k) {
                if (k < K1) {
                    st[k] = xbuf[k + 1];
                }
            }
        }
    } else {
#pragma unroll
        for (int t = 0; t < n_tokens; ++t) {
            const float s = warp_reduce_sum(sum[t] + sum1[t]);
            if (lane == 0) {
                dst[int64_t(t) * stride_dst + row] = s;
            }
        }
    }
}

bool ggml_cuda_mul_mat_vec_f_mul_in(ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * src1_mul, ggml_tensor * dst,
        const ggml_cuda_mmvf_short_conv_epilogue * sc) {
    if ((src0->type != GGML_TYPE_BF16 && src0->type != GGML_TYPE_F16) ||
            src1->type != GGML_TYPE_F32 || src1_mul->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t ncols = src0->ne[0];
    const int64_t nrows = src0->ne[1];
    const int64_t ntok  = src1->ne[1];
    const int64_t max_ntok = src0->type == GGML_TYPE_BF16 ? 8 : 4;
    if (ntok < 1 || ntok > max_ntok || src0->ne[2] != 1 || src0->ne[3] != 1 ||
            src1->ne[2] != 1 || src1->ne[3] != 1 || dst->ne[2] != 1 || dst->ne[3] != 1 ||
            !ggml_are_same_shape(src1, src1_mul) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(src1_mul) ||
            ncols % 8 != 0 || nrows < 512) {
        return false;
    }
    if (sc && (ntok != 1 || sc->K < 2 || sc->K > 8)) {
        return false;
    }
    const size_t ts0 = ggml_type_size(src0->type);
    if (src0->nb[0] != ts0 || dst->nb[0] != sizeof(float)) {
        return false;
    }
    const int64_t stride_row = src0->nb[1] / ts0;
    const int64_t stride_x   = src1->nb[1] / sizeof(float);
    const int64_t stride_mul = src1_mul->nb[1] / sizeof(float);
    const int64_t stride_dst = dst->nb[1] / sizeof(float);
    if ((uintptr_t) src0->data % 16 != 0 || stride_row % 8 != 0 ||
            (uintptr_t) src1->data % 16 != 0 || stride_x % 4 != 0 ||
            (uintptr_t) src1_mul->data % 16 != 0 || stride_mul % 4 != 0) {
        return false;
    }
    const int id = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[id].cc;
    const enum ggml_prec prec = fast_fp16_available(cc) ? ggml_prec(dst->op_params[0]) : GGML_PREC_F32;
    if (src0->type == GGML_TYPE_F16 && prec != GGML_PREC_F32 && fast_fp16_available(cc)) {
        return false;
    }
    const int warps = nrows <= 4096 ? 1 : 4;
    const dim3 grid((nrows + warps - 1) / warps);
    const dim3 block(warps * WARP_SIZE);
    const ggml_cuda_kernel_launch_params params(grid, block, 0, ctx.stream());
    const bool static_w = ggml_cuda_tensor_is_immutable_weights(src0);
    const ggml_cuda_mmvf_short_conv_epilogue sc_val = sc ? *sc : ggml_cuda_mmvf_short_conv_epilogue{};
    auto launch_mul = [&](auto type_tag, auto prefetch_tag) {
        using T = decltype(type_tag);
        constexpr bool PW = decltype(prefetch_tag)::value;
        const auto * w = (const T *) src0->data;
        if (sc) {
            ggml_cuda_kernel_launch(mul_mat_vec_f_vec4_mul<T, 1, PW, true>, params, w, (const float *) src1->data, (const float *) src1_mul->data, (float *) dst->data, (int) ncols, (int) nrows, stride_row, stride_x, stride_mul, stride_dst, sc_val);
            return true;
        }
        switch (ntok) {
            case 1: ggml_cuda_kernel_launch(mul_mat_vec_f_vec4_mul<T, 1, PW, false>, params, w, (const float *) src1->data, (const float *) src1_mul->data, (float *) dst->data, (int) ncols, (int) nrows, stride_row, stride_x, stride_mul, stride_dst, sc_val); return true;
            case 2: ggml_cuda_kernel_launch(mul_mat_vec_f_vec4_mul<T, 2, PW, false>, params, w, (const float *) src1->data, (const float *) src1_mul->data, (float *) dst->data, (int) ncols, (int) nrows, stride_row, stride_x, stride_mul, stride_dst, sc_val); return true;
            case 3: ggml_cuda_kernel_launch(mul_mat_vec_f_vec4_mul<T, 3, PW, false>, params, w, (const float *) src1->data, (const float *) src1_mul->data, (float *) dst->data, (int) ncols, (int) nrows, stride_row, stride_x, stride_mul, stride_dst, sc_val); return true;
            case 4: ggml_cuda_kernel_launch(mul_mat_vec_f_vec4_mul<T, 4, PW, false>, params, w, (const float *) src1->data, (const float *) src1_mul->data, (float *) dst->data, (int) ncols, (int) nrows, stride_row, stride_x, stride_mul, stride_dst, sc_val); return true;
            default:
                if constexpr (std::is_same_v<T, nv_bfloat16>) {
                    switch (ntok) {
                        case 5: ggml_cuda_kernel_launch(mul_mat_vec_f_vec4_mul<T, 5, PW, false>, params, w, (const float *) src1->data, (const float *) src1_mul->data, (float *) dst->data, (int) ncols, (int) nrows, stride_row, stride_x, stride_mul, stride_dst, sc_val); return true;
                        case 6: ggml_cuda_kernel_launch(mul_mat_vec_f_vec4_mul<T, 6, PW, false>, params, w, (const float *) src1->data, (const float *) src1_mul->data, (float *) dst->data, (int) ncols, (int) nrows, stride_row, stride_x, stride_mul, stride_dst, sc_val); return true;
                        case 7: ggml_cuda_kernel_launch(mul_mat_vec_f_vec4_mul<T, 7, PW, false>, params, w, (const float *) src1->data, (const float *) src1_mul->data, (float *) dst->data, (int) ncols, (int) nrows, stride_row, stride_x, stride_mul, stride_dst, sc_val); return true;
                        case 8: ggml_cuda_kernel_launch(mul_mat_vec_f_vec4_mul<T, 8, PW, false>, params, w, (const float *) src1->data, (const float *) src1_mul->data, (float *) dst->data, (int) ncols, (int) nrows, stride_row, stride_x, stride_mul, stride_dst, sc_val); return true;
                        default: break;
                    }
                }
                return false;
        }
    };
    if (src0->type == GGML_TYPE_BF16) {
        return static_w ? launch_mul(nv_bfloat16{}, std::true_type{}) : launch_mul(nv_bfloat16{}, std::false_type{});
    } else {
        return static_w ? launch_mul(half{}, std::true_type{}) : launch_mul(half{}, std::false_type{});
    }
    return false;
}

// Constant-index resolver keeps mmvf_multi_args in CONSTANT[0] (eliminates local stack spills).
template <typename T, int n_mats>
static __device__ __forceinline__ void mmvf_multi_resolve(
        const mmvf_multi_args<T> & args, const int row,
        int & local, const T * & w, const float * & x, int64_t & stride_x,
        float * & dst, int64_t & stride_dst, bool & is_last) {
    local      = row;
    w          = args.w[0];
    x          = args.x[0];
    int64_t sw = args.stride_w[0];
    stride_x   = args.stride_x[0];
    dst        = args.dst[0];
    stride_dst = args.stride_dst[0];
    is_last    = (n_mats == 1);
#pragma unroll
    for (int k = 1; k < n_mats; ++k) {
        if (row >= args.row_end[k - 1]) {
            local      = row - args.row_end[k - 1];
            w          = args.w[k];
            x          = args.x[k];
            sw         = args.stride_w[k];
            stride_x   = args.stride_x[k];
            dst        = args.dst[k];
            stride_dst = args.stride_dst[k];
            is_last    = (k == n_mats - 1);
        }
    }
    w += int64_t(local) * sw;
}

// One warp per output row over the concatenated rows of all matrices; supports per-matrix src1.
template <typename T, int n_mats, int n_tokens, bool prefetch_w>
static __global__ void mul_mat_vec_multi(
        const mmvf_multi_args<T> args, const int ncols) {
    const int row  = blockIdx.x * (blockDim.x / WARP_SIZE) + threadIdx.x / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    if constexpr (!prefetch_w) {
        ggml_cuda_pdl_sync();
        ggml_cuda_pdl_lc();
    }
    if (row >= args.row_end[n_mats - 1]) {
        if constexpr (prefetch_w) {
            ggml_cuda_pdl_sync();
            ggml_cuda_pdl_lc();
        }
        return;
    }
    int local = 0;
    const T * w = nullptr;
    const float * x = nullptr;
    int64_t stride_x = 0;
    float * dst = nullptr;
    int64_t stride_dst = 0;
    bool is_last = false;
    mmvf_multi_resolve<T, n_mats>(args, row, local, w, x, stride_x, dst, stride_dst, is_last);

    // When prefetch_w is true (all weights verified immutable WEIGHTS leaves), prefetch the
    // first weight chunk(s) before ggml_cuda_pdl_sync().
    float sum[n_tokens] = { 0.0f };
    if constexpr (std::is_same_v<T, half>) {
        mmvf_f16_row_dot<n_tokens, prefetch_w>(w, x, stride_x, ncols, lane, sum);
    } else {
        mmvf_bf16_row_dot<n_tokens, prefetch_w>(w, x, stride_x, ncols, lane, sum);
    }
    if constexpr (prefetch_w && !std::is_same_v<T, nv_bfloat16>) {
        ggml_cuda_pdl_lc();
    }
#pragma unroll
    for (int t = 0; t < n_tokens; ++t) {
        const float s = warp_reduce_sum(sum[t]);
        if (lane == 0) {
            const int64_t index = t * stride_dst + local;
            dst[index] = s;
            if (is_last && args.sigmoid_dst) {
                args.sigmoid_dst[index] = ggml_cuda_op_sigmoid_single(s);
            }
        }
    }
}

bool ggml_cuda_mul_mat_vec_f16_multi_supported(const ggml_tensor * mm, const ggml_tensor * ref_src1) {
    if (!mm || !ref_src1 || mm->op != GGML_OP_MUL_MAT || !mm->src[0] || !mm->src[1]) {
        return false;
    }
    const ggml_tensor * src0 = mm->src[0];
    const ggml_tensor * src1 = mm->src[1];
    if (src0->buffer && ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        return false;
    }
    const bool type_ok = (src0->type == GGML_TYPE_F16 && src0->nb[0] == sizeof(half)) ||
                         (src0->type == GGML_TYPE_BF16 && src0->nb[0] == sizeof(nv_bfloat16));
    const int max_tokens = (src0->type == GGML_TYPE_BF16) ? 8 : MMVF_F16_MULTI_MAX_TOKENS;
    return type_ok && src1->type == GGML_TYPE_F32 && mm->type == GGML_TYPE_F32 &&
        src0->ne[0] == src1->ne[0] && src1->ne[0] == ref_src1->ne[0] &&
        src1->ne[1] == ref_src1->ne[1] && src0->ne[0] % 8 == 0 &&
        src0->nb[1] % 16 == 0 && (uintptr_t) src0->data % 16 == 0 &&
        src0->ne[2] == 1 && src0->ne[3] == 1 &&
        src1->ne[1] >= 1 && src1->ne[1] <= max_tokens && src1->ne[2] == 1 && src1->ne[3] == 1 &&
        src1->nb[0] == sizeof(float) && src1->nb[1] % 16 == 0 && (uintptr_t) src1->data % 16 == 0 &&
        mm->nb[0] == sizeof(float);
}

// 2-row-per-warp BF16 multi-matrix GEMV at T=1 (4 warps/block = 8 rows/block).
// Requires every matrix in args to have an even row count so row0 and row0+1 always belong to the same matrix.
template <int n_mats, bool prefetch_w>
static __global__ void __launch_bounds__(128) mul_mat_vec_multi_r2_bf16(
        const mmvf_multi_args<nv_bfloat16> args, const int ncols) {
    const int warp_id = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane    = threadIdx.x & 31;
    const int row0    = warp_id * 2;
    const int total_rows = args.row_end[n_mats - 1];
    const bool valid  = row0 < total_rows;

    int m = 0;
    int base = 0;
    if (valid) {
#pragma unroll
        for (int k = 0; k < n_mats - 1; ++k) {
            if (row0 >= args.row_end[k]) {
                m = k + 1;
                base = args.row_end[k];
            }
        }
    }
    const int local_r0 = row0 - base;
    const nv_bfloat16 * w0 = valid ? (args.w[m] + int64_t(local_r0 + 0) * args.stride_w[m]) : nullptr;
    const nv_bfloat16 * w1 = valid ? (args.w[m] + int64_t(local_r0 + 1) * args.stride_w[m]) : nullptr;
    const float * x        = valid ? args.x[m] : nullptr;

    constexpr int STEP = WARP_SIZE * 8;
    int c = lane * 8;
    float sum0 = 0.0f;
    float sum1 = 0.0f;
    int4 cur0 = {}, cur1 = {};

    if constexpr (prefetch_w) {
        if (valid && c < ncols) {
            cur0 = mmvf_load_bf16_cg(w0 + c);
            cur1 = mmvf_load_bf16_cg(w1 + c);
        }
        ggml_cuda_pdl_sync();
        ggml_cuda_pdl_lc();
        if (!valid) {
            return;
        }
    } else {
        ggml_cuda_pdl_sync();
        ggml_cuda_pdl_lc();
        if (!valid) {
            return;
        }
        if (c < ncols) {
            cur0 = mmvf_load_bf16_cg(w0 + c);
            cur1 = mmvf_load_bf16_cg(w1 + c);
        }
    }

#pragma unroll 4
    while (c < ncols) {
        const float4 x0 = *reinterpret_cast<const float4 *>(x + c);
        const float4 x1 = *reinterpret_cast<const float4 *>(x + c + 4);
        const int cn = c + STEP;
        int4 nxt0 = {}, nxt1 = {};
        if (cn < ncols) {
            nxt0 = mmvf_load_bf16_cg(w0 + cn);
            nxt1 = mmvf_load_bf16_cg(w1 + cn);
        }
        sum0 = mmvf_fma8_bf16(sum0, cur0, x0, x1);
        sum1 = mmvf_fma8_bf16(sum1, cur1, x0, x1);
        cur0 = nxt0;
        cur1 = nxt1;
        c = cn;
    }

    sum0 = warp_reduce_sum(sum0);
    sum1 = warp_reduce_sum(sum1);
    if (lane == 0) {
        args.dst[m][local_r0 + 0] = sum0;
        args.dst[m][local_r0 + 1] = sum1;
    }
}

template <typename T, int n_mats>
static void mul_mat_vec_multi_launch(const mmvf_multi_args<T> & args,
        int ncols, int n_tokens, bool prefetch_w, cudaStream_t stream) {
    const int total_rows = args.row_end[n_mats - 1];
    if constexpr (std::is_same_v<T, nv_bfloat16>) {
        bool all_even = (args.sigmoid_dst == nullptr) && (n_tokens == 1) && (total_rows >= 1024);
        for (int k = 0; all_even && k < n_mats; ++k) {
            const int r = args.row_end[k] - (k > 0 ? args.row_end[k - 1] : 0);
            if ((r & 1) != 0) {
                all_even = false;
            }
        }
        if (all_even) {
            const dim3 grid((unsigned) ((total_rows + 7) / 8));
            const dim3 block(128);
            const ggml_cuda_kernel_launch_params params(grid, block, 0, stream);
            if (prefetch_w) {
                ggml_cuda_kernel_launch(mul_mat_vec_multi_r2_bf16<n_mats, true>, params, args, ncols);
            } else {
                ggml_cuda_kernel_launch(mul_mat_vec_multi_r2_bf16<n_mats, false>, params, args, ncols);
            }
            return;
        }
    }
    const int warps = (n_tokens > 4) ? 2 : (total_rows <= 4096 ? 1 : 2);
    const dim3 grid((total_rows + warps - 1) / warps);
    const dim3 block(warps * WARP_SIZE);
    const ggml_cuda_kernel_launch_params params(grid, block, 0, stream);
    auto go = [&](auto pw_tag) {
        constexpr bool PW = decltype(pw_tag)::value;
        switch (n_tokens) {
            case 1: ggml_cuda_kernel_launch(mul_mat_vec_multi<T, n_mats, 1, PW>, params, args, ncols); break;
            case 2: ggml_cuda_kernel_launch(mul_mat_vec_multi<T, n_mats, 2, PW>, params, args, ncols); break;
            case 3: ggml_cuda_kernel_launch(mul_mat_vec_multi<T, n_mats, 3, PW>, params, args, ncols); break;
            case 4: ggml_cuda_kernel_launch(mul_mat_vec_multi<T, n_mats, 4, PW>, params, args, ncols); break;
            default:
                if constexpr (std::is_same_v<T, nv_bfloat16>) {
                    switch (n_tokens) {
                        case 5: ggml_cuda_kernel_launch(mul_mat_vec_multi<T, n_mats, 5, PW>, params, args, ncols); break;
                        case 6: ggml_cuda_kernel_launch(mul_mat_vec_multi<T, n_mats, 6, PW>, params, args, ncols); break;
                        case 7: ggml_cuda_kernel_launch(mul_mat_vec_multi<T, n_mats, 7, PW>, params, args, ncols); break;
                        case 8: ggml_cuda_kernel_launch(mul_mat_vec_multi<T, n_mats, 8, PW>, params, args, ncols); break;
                        default: GGML_ABORT("fatal error");
                    }
                } else {
                    GGML_ABORT("fatal error");
                }
        }
    };
    if (prefetch_w) {
        go(std::true_type{});
    } else {
        go(std::false_type{});
    }
}

template <typename T>
static void mul_mat_vec_multi_dispatch(ggml_backend_cuda_context & ctx, ggml_tensor * const * mms, int n_mats,
        const ggml_tensor * sigmoid) {
    const ggml_tensor * ref_src1 = mms[0]->src[1];
    mmvf_multi_args<T> args = {};
    int rows = 0;
    bool all_immutable_w = true;
    for (int k = 0; k < n_mats; ++k) {
        const ggml_tensor * src0 = mms[k]->src[0];
        const ggml_tensor * src1 = mms[k]->src[1];
        if (!ggml_cuda_tensor_is_immutable_weights(src0)) {
            all_immutable_w = false;
        }
        rows += src0->ne[1];
        args.w[k]          = static_cast<const T *>(src0->data);
        args.x[k]          = static_cast<const float *>(src1->data);
        args.dst[k]        = static_cast<float *>(mms[k]->data);
        args.stride_w[k]   = src0->nb[1] / sizeof(T);
        args.stride_x[k]   = src1->nb[1] / sizeof(float);
        args.stride_dst[k] = mms[k]->nb[1] / sizeof(float);
        args.row_end[k]    = rows;
    }
    if (sigmoid) {
        args.sigmoid_dst = static_cast<float *>(sigmoid->data);
    }
    const int ncols = ref_src1->ne[0];
    const int n_tokens = ref_src1->ne[1];
    switch (n_mats) {
        case 2: mul_mat_vec_multi_launch<T, 2>(args, ncols, n_tokens, all_immutable_w, ctx.stream()); break;
        case 3: mul_mat_vec_multi_launch<T, 3>(args, ncols, n_tokens, all_immutable_w, ctx.stream()); break;
        case 4: mul_mat_vec_multi_launch<T, 4>(args, ncols, n_tokens, all_immutable_w, ctx.stream()); break;
        case 5: mul_mat_vec_multi_launch<T, 5>(args, ncols, n_tokens, all_immutable_w, ctx.stream()); break;
        case 6: mul_mat_vec_multi_launch<T, 6>(args, ncols, n_tokens, all_immutable_w, ctx.stream()); break;
        case 7: mul_mat_vec_multi_launch<T, 7>(args, ncols, n_tokens, all_immutable_w, ctx.stream()); break;
        case 8: mul_mat_vec_multi_launch<T, 8>(args, ncols, n_tokens, all_immutable_w, ctx.stream()); break;
        default: GGML_ABORT("fatal error");
    }
}

void ggml_cuda_mul_mat_vec_f16_multi(ggml_backend_cuda_context & ctx, ggml_tensor * const * mms, int n_mats,
        const ggml_tensor * sigmoid) {
    GGML_ASSERT(n_mats >= 2 && n_mats <= MMVF_F16_MULTI_MAX);
    if (mms[0]->src[0]->type == GGML_TYPE_BF16) {
        mul_mat_vec_multi_dispatch<nv_bfloat16>(ctx, mms, n_mats, sigmoid);
    } else {
        mul_mat_vec_multi_dispatch<half>(ctx, mms, n_mats, sigmoid);
    }
}

struct mmvf_kda_gate_args {
    const half  * w[2];
    const float * x[2];
    float       * dst[2];
    int64_t       stride_w[2];   // halves per row
    int64_t       stride_x[2];   // floats per token
    int64_t       stride_dst[2]; // floats per token
    int           rows0;
    int           rows;
    const float * bias;
    const float * a;
    int           head_dim;
    float         s0, b0, s1, b1;
};

// One warp per output row; rows [0, rows0) get the gate epilogue, the rest of matrix 1 is a plain product.
template <int n_tokens>
static __global__ void mul_mat_vec_f16_kda_gate(const mmvf_kda_gate_args args, const int ncols) {
    const int row  = blockIdx.x * (blockDim.x / WARP_SIZE) + threadIdx.x / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    if (row >= args.rows) {
        return;
    }
    const int m     = row >= args.rows0;
    const int local = m ? row - args.rows0 : row;
    const half  * w = args.w[m] + local * args.stride_w[m];
    const float * x = args.x[m];

    float sum[n_tokens] = { 0.0f };
    for (int c = lane * 4; c < ncols; c += WARP_SIZE * 4) {
        const int2 raw = *reinterpret_cast<const int2 *>(w + c);
        const half2 * h = reinterpret_cast<const half2 *>(&raw);
        const float2 w0 = __half22float2(h[0]);
        const float2 w1 = __half22float2(h[1]);
#pragma unroll
        for (int t = 0; t < n_tokens; ++t) {
            const float4 xv = *reinterpret_cast<const float4 *>(x + t * args.stride_x[m] + c);
            sum[t] += w0.x * xv.x + w0.y * xv.y + w1.x * xv.z + w1.y * xv.w;
        }
    }
#pragma unroll
    for (int t = 0; t < n_tokens; ++t) {
        float v = warp_reduce_sum(sum[t]);
        if (lane != 0) {
            continue;
        }
        if (m == 0) {
            // same operations and order as the ADD, MUL, SCALE, SIGMOID, SCALE nodes
            v = (v + args.bias[local]) * args.a[local / args.head_dim];
            v = args.s0 * v + args.b0;
            v = ggml_cuda_op_sigmoid_single(v);
            v = args.s1 * v + args.b1;
        }
        args.dst[m][t * args.stride_dst[m] + local] = v;
    }
}

bool ggml_cuda_mul_mat_vec_f16_kda_gate_supported(const ggml_tensor * mm) {
    const ggml_tensor * src0 = mm->src[0];
    const ggml_tensor * src1 = mm->src[1];
    return mm->op == GGML_OP_MUL_MAT && src0->type == GGML_TYPE_F16 && src1->type == GGML_TYPE_F32 &&
        mm->type == GGML_TYPE_F32 && ggml_is_contiguous(mm) &&
        src0->ne[0] % 4 == 0 && src0->nb[0] == sizeof(half) && src0->nb[1] % 8 == 0 && (uintptr_t) src0->data % 8 == 0 &&
        src0->ne[2] == 1 && src0->ne[3] == 1 &&
        src1->ne[1] >= 1 && src1->ne[1] <= MMVF_F16_MULTI_MAX_TOKENS && src1->ne[2] == 1 && src1->ne[3] == 1 &&
        src1->nb[0] == sizeof(float) && src1->nb[1] % 16 == 0 && (uintptr_t) src1->data % 16 == 0;
}

void ggml_cuda_mul_mat_vec_f16_kda_gate(ggml_backend_cuda_context & ctx, const ggml_tensor * mm,
        const ggml_tensor * bias, const ggml_tensor * a, const ggml_tensor * scale0, ggml_tensor * g1, ggml_tensor * mm2) {
    mmvf_kda_gate_args args = {};
    const ggml_tensor * mms[2] = { mm, mm2 };
    float * dsts[2] = { static_cast<float *>(g1->data), mm2 ? static_cast<float *>(mm2->data) : nullptr };
    for (int k = 0; k < (mm2 ? 2 : 1); ++k) {
        args.w[k]          = static_cast<const half *>(mms[k]->src[0]->data);
        args.x[k]          = static_cast<const float *>(mms[k]->src[1]->data);
        args.dst[k]        = dsts[k];
        args.stride_w[k]   = mms[k]->src[0]->nb[1] / sizeof(half);
        args.stride_x[k]   = mms[k]->src[1]->nb[1] / sizeof(float);
        // the gate output is contiguous but may be shaped per head
        args.stride_dst[k] = k == 0 ? mm->ne[0] : mms[k]->nb[1] / sizeof(float);
        args.rows         += mms[k]->ne[0];
    }
    args.rows0    = mm->ne[0];
    args.bias     = static_cast<const float *>(bias->data);
    args.a        = static_cast<const float *>(a->data);
    args.head_dim = mm->ne[0] / ggml_nelements(a);
    args.s0       = ggml_get_op_params_f32(scale0, 0);
    args.b0       = ggml_get_op_params_f32(scale0, 1);
    args.s1       = ggml_get_op_params_f32(g1, 0);
    args.b1       = ggml_get_op_params_f32(g1, 1);

    constexpr int warps = 4;
    const dim3 grid((args.rows + warps - 1) / warps);
    const dim3 block(warps * WARP_SIZE);
    const int ncols = mm->src[0]->ne[0];
    switch (mm->ne[1]) {
        case 1: mul_mat_vec_f16_kda_gate<1><<<grid, block, 0, ctx.stream()>>>(args, ncols); break;
        case 2: mul_mat_vec_f16_kda_gate<2><<<grid, block, 0, ctx.stream()>>>(args, ncols); break;
        case 3: mul_mat_vec_f16_kda_gate<3><<<grid, block, 0, ctx.stream()>>>(args, ncols); break;
        case 4: mul_mat_vec_f16_kda_gate<4><<<grid, block, 0, ctx.stream()>>>(args, ncols); break;
        default: GGML_ABORT("fatal error");
    }
}

template <int block_size, int fixed_ncols = 0>
static __global__ void qwen35_recurrent_gates_bf16(
        const nv_bfloat16 * alpha_weight, const nv_bfloat16 * beta_weight,
        const float * input, const float * dt, const float * a,
        float * gate, float * beta, int ncols_arg) {
    const int ncols = fixed_ncols == 0 ? ncols_arg : fixed_ncols;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const int row    = blockIdx.x;
    const int n_rows = gridDim.x;
    const int tid    = threadIdx.x;
    const bool is_beta = blockIdx.y != 0;
    const int tok    = blockIdx.z;

    // Independent projection rows share a launch, not a block. This exposes
    // twice as many blocks without changing either dot product's order.
    const nv_bfloat16 * weight = is_beta ? beta_weight : alpha_weight;
    const nv_bfloat162 * weight2 = reinterpret_cast<const nv_bfloat162 *>(weight + (size_t) row * ncols);
    const float2 * input2 = reinterpret_cast<const float2 *>(input + (size_t) tok * ncols);

    float sum = 0.0f;
    if constexpr (fixed_ncols == 2048) {
        // Preload all 4 BF16 pairs (16B/thread = entire 256 KB matrix) before PDL sync.
        nv_bfloat162 w0 = weight2[tid + 0 * block_size];
        nv_bfloat162 w1 = weight2[tid + 1 * block_size];
        nv_bfloat162 w2 = weight2[tid + 2 * block_size];
        nv_bfloat162 w3 = weight2[tid + 3 * block_size];
        ggml_cuda_pdl_sync();
        ggml_cuda_pdl_lc();
        const float2 x0 = input2[tid + 0 * block_size];
        ggml_cuda_mad(sum, w0.x, x0.x); ggml_cuda_mad(sum, w0.y, x0.y);
        const float2 x1 = input2[tid + 1 * block_size];
        ggml_cuda_mad(sum, w1.x, x1.x); ggml_cuda_mad(sum, w1.y, x1.y);
        const float2 x2 = input2[tid + 2 * block_size];
        ggml_cuda_mad(sum, w2.x, x2.x); ggml_cuda_mad(sum, w2.y, x2.y);
        const float2 x3 = input2[tid + 3 * block_size];
        ggml_cuda_mad(sum, w3.x, x3.x); ggml_cuda_mad(sum, w3.y, x3.y);
    } else {
        ggml_cuda_pdl_sync();
        ggml_cuda_pdl_lc();
#pragma unroll
        for (int col2 = tid; col2 < ncols/2; col2 += block_size) {
            const float2 x = input2[col2];
            const nv_bfloat162 w = weight2[col2];
            ggml_cuda_mad(sum, w.x, x.x);
            ggml_cuda_mad(sum, w.y, x.y);
        }
    }

    sum = warp_reduce_sum<warp_size>(sum);

    __shared__ float warp_sum[warp_size];
    // Only unused slots need zeros. Warp leaders write the remaining slots,
    // so initialization and publication can share one barrier.
    if (tid >= block_size/warp_size && tid < warp_size) {
        warp_sum[tid] = 0.0f;
    }
    // The XOR warp reduction returns a mathematically complete sum in every
    // lane, but floating-point association differs by lane. Letting all lanes
    // race on one shared slot therefore made the selected value scheduling-
    // dependent. Publish exactly one result per warp.
    if (tid % warp_size == 0) {
        warp_sum[tid/warp_size] = sum;
    }
    __syncthreads();

    if (tid < warp_size) {
        sum = warp_reduce_sum<warp_size>(warp_sum[tid]);
    }
    if (tid == 0) {
        const size_t out_idx = (size_t) tok * n_rows + row;
        if (is_beta) {
            beta[out_idx] = 1.0f / (1.0f + expf(-sum));
        } else {
            const float alpha_biased = sum + dt[row];
            const float alpha_softplus = alpha_biased > 20.0f
                ? alpha_biased : log1pf(expf(alpha_biased));
            gate[out_idx] = alpha_softplus * a[row];
        }
    }
}

template <int block_size>
static __global__ void qwen35_recurrent_gates_q8_0(
        const block_q8_0 * alpha_weight, const block_q8_0 * beta_weight,
        const float * input, const float * dt, const float * a,
        float * gate, float * beta, int ncols, int64_t sw_alpha, int64_t sw_beta) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const int row     = blockIdx.x;
    const int n_rows  = gridDim.x;
    const int tid     = threadIdx.x;
    const bool is_beta = blockIdx.y != 0;
    const int tok     = blockIdx.z;

    ggml_cuda_pdl_sync();
    ggml_cuda_pdl_lc();

    const block_q8_0 * weight = is_beta
        ? (beta_weight + (int64_t) row * sw_beta)
        : (alpha_weight + (int64_t) row * sw_alpha);
    const float4 * input4 = reinterpret_cast<const float4 *>(input + (size_t) tok * ncols);

    const int n_blk = ncols / QK8_0;
    const int g0    = tid >> 2;
    const int sub   = tid & 3;
    const int bstep = block_size >> 2;

    float sum = 0.0f;
    for (int b = g0; b < n_blk; b += bstep) {
        const block_q8_0 * blk = weight + b;
        const float d = __half2float(blk->d);
        uint16_t q16[4];
        memcpy(q16, blk->qs + sub * 8, 8);
        const int elem8 = b * 4 + sub;
        const float4 x0 = input4[2 * elem8 + 0];
        const float4 x1 = input4[2 * elem8 + 1];
        const float qdot =
            (float) (int8_t) (q16[0] & 0xff) * x0.x +
            (float) (int8_t) (q16[0] >> 8)   * x0.y +
            (float) (int8_t) (q16[1] & 0xff) * x0.z +
            (float) (int8_t) (q16[1] >> 8)   * x0.w +
            (float) (int8_t) (q16[2] & 0xff) * x1.x +
            (float) (int8_t) (q16[2] >> 8)   * x1.y +
            (float) (int8_t) (q16[3] & 0xff) * x1.z +
            (float) (int8_t) (q16[3] >> 8)   * x1.w;
        sum += d * qdot;
    }

    sum = warp_reduce_sum<warp_size>(sum);

    __shared__ float warp_sum[warp_size];
    if (tid >= block_size / warp_size && tid < warp_size) {
        warp_sum[tid] = 0.0f;
    }
    if (tid % warp_size == 0) {
        warp_sum[tid / warp_size] = sum;
    }
    __syncthreads();

    if (tid < warp_size) {
        sum = warp_reduce_sum<warp_size>(warp_sum[tid]);
    }
    if (tid == 0) {
        const size_t out_idx = (size_t) tok * n_rows + row;
        if (is_beta) {
            beta[out_idx] = 1.0f / (1.0f + expf(-sum));
        } else {
            const float alpha_biased = sum + dt[row];
            const float alpha_softplus = alpha_biased > 20.0f
                ? alpha_biased : log1pf(expf(alpha_biased));
            gate[out_idx] = alpha_softplus * a[row];
        }
    }
}

void ggml_cuda_op_qwen35_recurrent_gates(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * alpha_weight, const ggml_tensor * beta_weight,
        const ggml_tensor * input, const ggml_tensor * dt, const ggml_tensor * a,
        ggml_tensor * gate, ggml_tensor * beta) {
    GGML_ASSERT((alpha_weight->type == GGML_TYPE_BF16 && beta_weight->type == GGML_TYPE_BF16) ||
                (alpha_weight->type == GGML_TYPE_Q8_0 && beta_weight->type == GGML_TYPE_Q8_0));
    GGML_ASSERT(input->type == GGML_TYPE_F32 && dt->type == GGML_TYPE_F32 && a->type == GGML_TYPE_F32);
    GGML_ASSERT(gate->type == GGML_TYPE_F32 && beta->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(alpha_weight) && ggml_is_contiguous(beta_weight));
    GGML_ASSERT(ggml_is_contiguous(input) && ggml_is_contiguous(dt) && ggml_is_contiguous(a));
    GGML_ASSERT(ggml_is_contiguous(gate) && ggml_is_contiguous(beta));
    GGML_ASSERT(alpha_weight->ne[0] == beta_weight->ne[0] && alpha_weight->ne[1] == beta_weight->ne[1]);
    GGML_ASSERT(input->ne[0] == alpha_weight->ne[0] && input->ne[1] >= 1 && input->ne[1] <= 16 &&
                input->ne[2] == 1 && input->ne[3] == 1);
    GGML_ASSERT(ggml_nelements(dt) == alpha_weight->ne[1] && ggml_nelements(a) == alpha_weight->ne[1]);
    GGML_ASSERT(ggml_nelements(gate) == alpha_weight->ne[1] * input->ne[1] &&
                ggml_nelements(beta) == alpha_weight->ne[1] * input->ne[1]);

    constexpr int block_size = 256;
    const ggml_cuda_kernel_launch_params params(
        dim3((unsigned) alpha_weight->ne[1], 2, (unsigned) input->ne[1]), dim3(block_size), 0, ctx.stream());
    if (alpha_weight->type == GGML_TYPE_Q8_0) {
        GGML_ASSERT(alpha_weight->ne[0] % QK8_0 == 0);
        GGML_ASSERT(alpha_weight->nb[0] == sizeof(block_q8_0) && beta_weight->nb[0] == sizeof(block_q8_0));
        GGML_ASSERT((alpha_weight->nb[1] % sizeof(block_q8_0)) == 0 && (beta_weight->nb[1] % sizeof(block_q8_0)) == 0);
        GGML_ASSERT(((uintptr_t) input->data % 16) == 0);
        ggml_cuda_kernel_launch(qwen35_recurrent_gates_q8_0<block_size>, params,
            static_cast<const block_q8_0 *>(alpha_weight->data),
            static_cast<const block_q8_0 *>(beta_weight->data),
            static_cast<const float *>(input->data),
            static_cast<const float *>(dt->data),
            static_cast<const float *>(a->data),
            static_cast<float *>(gate->data),
            static_cast<float *>(beta->data),
            (int) alpha_weight->ne[0],
            (int64_t) (alpha_weight->nb[1] / sizeof(block_q8_0)),
            (int64_t) (beta_weight->nb[1] / sizeof(block_q8_0)));
        return;
    }

    GGML_ASSERT(alpha_weight->ne[0] % 2 == 0);
    GGML_ASSERT(((uintptr_t) input->data % 8) == 0);
    GGML_ASSERT(((uintptr_t) alpha_weight->data % 4) == 0 && ((uintptr_t) beta_weight->data % 4) == 0);

    const bool static_w = ggml_cuda_tensor_is_immutable_weights(alpha_weight) &&
                          ggml_cuda_tensor_is_immutable_weights(beta_weight);
    if (alpha_weight->ne[0] == 2048 && static_w) {
        ggml_cuda_kernel_launch(qwen35_recurrent_gates_bf16<block_size, 2048>, params,
            static_cast<const nv_bfloat16 *>(alpha_weight->data),
            static_cast<const nv_bfloat16 *>(beta_weight->data),
            static_cast<const float *>(input->data),
            static_cast<const float *>(dt->data),
            static_cast<const float *>(a->data),
            static_cast<float *>(gate->data),
            static_cast<float *>(beta->data),
            (int) alpha_weight->ne[0]);
    } else if (alpha_weight->ne[0] == 5120) {
        ggml_cuda_kernel_launch(qwen35_recurrent_gates_bf16<block_size, 5120>, params,
            static_cast<const nv_bfloat16 *>(alpha_weight->data),
            static_cast<const nv_bfloat16 *>(beta_weight->data),
            static_cast<const float *>(input->data),
            static_cast<const float *>(dt->data),
            static_cast<const float *>(a->data),
            static_cast<float *>(gate->data),
            static_cast<float *>(beta->data),
            (int) alpha_weight->ne[0]);
    } else {
        ggml_cuda_kernel_launch(qwen35_recurrent_gates_bf16<block_size, 0>, params,
            static_cast<const nv_bfloat16 *>(alpha_weight->data),
            static_cast<const nv_bfloat16 *>(beta_weight->data),
            static_cast<const float *>(input->data),
            static_cast<const float *>(dt->data),
            static_cast<const float *>(a->data),
            static_cast<float *>(gate->data),
            static_cast<float *>(beta->data),
            (int) alpha_weight->ne[0]);
    }
}

static __global__ void qwen35_recurrent_gate_epilogue(
        const float * alpha, const float * beta_input,
        const float * dt, const float * a,
        float * gate, float * beta, int nrows, int64_t nelements) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= nelements) {
        return;
    }
    const int row = i % nrows;
    const float alpha_biased = alpha[i] + dt[row];
    const float alpha_softplus = alpha_biased > 20.0f
        ? alpha_biased : logf(1.0f + expf(alpha_biased));
    gate[i] = alpha_softplus * a[row];
    beta[i] = 1.0f / (1.0f + expf(-beta_input[i]));
}

void ggml_cuda_op_qwen35_recurrent_gate_epilogue(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * alpha, const ggml_tensor * beta_input,
        const ggml_tensor * dt, const ggml_tensor * a,
        ggml_tensor * gate, ggml_tensor * beta) {
    GGML_ASSERT(alpha->type == GGML_TYPE_F32 && beta_input->type == GGML_TYPE_F32);
    GGML_ASSERT(dt->type == GGML_TYPE_F32 && a->type == GGML_TYPE_F32);
    GGML_ASSERT(gate->type == GGML_TYPE_F32 && beta->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(alpha) && ggml_is_contiguous(beta_input));
    GGML_ASSERT(ggml_is_contiguous(dt) && ggml_is_contiguous(a));
    GGML_ASSERT(ggml_is_contiguous(gate) && ggml_is_contiguous(beta));
    GGML_ASSERT(ggml_are_same_shape(alpha, beta_input));
    GGML_ASSERT(ggml_nelements(alpha) == ggml_nelements(gate));
    GGML_ASSERT(ggml_nelements(alpha) == ggml_nelements(beta));
    GGML_ASSERT(ggml_nelements(dt) == alpha->ne[0]);
    GGML_ASSERT(ggml_nelements(a) == alpha->ne[0]);

    constexpr int block_size = 256;
    const int64_t nelements = ggml_nelements(alpha);
    qwen35_recurrent_gate_epilogue<<<(nelements + block_size - 1) / block_size, block_size, 0, ctx.stream()>>>(
        static_cast<const float *>(alpha->data),
        static_cast<const float *>(beta_input->data),
        static_cast<const float *>(dt->data),
        static_cast<const float *>(a->data),
        static_cast<float *>(gate->data),
        static_cast<float *>(beta->data),
        alpha->ne[0], nelements);
}

static __global__ void qwen35_recurrent_gate_epilogue_combined(
        const float * mixed, const float * dt, const float * a,
        float * gate, float * beta, int nrows, int64_t nelements) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= nelements) {
        return;
    }
    const int row = i % nrows;
    const int64_t token = i / nrows;
    const int64_t base = token * 2 * nrows;
    const float alpha_biased = mixed[base + nrows + row] + dt[row];
    const float alpha_softplus = alpha_biased > 20.0f
        ? alpha_biased : logf(1.0f + expf(alpha_biased));
    gate[i] = alpha_softplus * a[row];
    beta[i] = 1.0f / (1.0f + expf(-mixed[base + row]));
}

void ggml_cuda_op_qwen35_recurrent_gate_epilogue_combined(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * mixed,
        const ggml_tensor * dt, const ggml_tensor * a,
        ggml_tensor * gate, ggml_tensor * beta) {
    GGML_ASSERT(mixed->type == GGML_TYPE_F32 && dt->type == GGML_TYPE_F32 && a->type == GGML_TYPE_F32);
    GGML_ASSERT(gate->type == GGML_TYPE_F32 && beta->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(mixed) && ggml_is_contiguous(dt) && ggml_is_contiguous(a));
    GGML_ASSERT(ggml_is_contiguous(gate) && ggml_is_contiguous(beta));
    GGML_ASSERT(mixed->ne[0] == 2 * gate->ne[1]);
    GGML_ASSERT(ggml_nelements(dt) == gate->ne[1] && ggml_nelements(a) == gate->ne[1]);
    GGML_ASSERT(ggml_nelements(gate) == ggml_nelements(beta));
    GGML_ASSERT(ggml_nelements(mixed) == 2 * ggml_nelements(gate));

    constexpr int block_size = 256;
    const int64_t nelements = ggml_nelements(gate);
    qwen35_recurrent_gate_epilogue_combined<<<
        (nelements + block_size - 1) / block_size, block_size, 0, ctx.stream()>>>(
            static_cast<const float *>(mixed->data),
            static_cast<const float *>(dt->data),
            static_cast<const float *>(a->data),
            static_cast<float *>(gate->data),
            static_cast<float *>(beta->data),
            gate->ne[1], nelements);
}

template <typename T, typename type_acc, int ncols_dst, int block_size, bool has_fusion = false, bool is_multi_token_id = false>
static __global__ void mul_mat_vec_f(
        const T * x_ptr, const float * y_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion, float * dst_ptr,
        const int ncols2, const uint3 nchannels_y, const int stride_row, const int stride_col_y2, const int stride_col_dst,
        const uint3 channel_ratio, const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const uint3 sample_ratio, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride) {
    const T       * GGML_CUDA_RESTRICT x   = x_ptr;
    const float   * GGML_CUDA_RESTRICT y   = y_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    float         * GGML_CUDA_RESTRICT dst = dst_ptr;
    const int row         = blockIdx.x;
    // for MUL_MAT_ID - blockIdx.y = n_expert_used, blockIdx.z = ncols_dst (tokens)
    const int channel_dst = blockIdx.y;
    const int tid         = threadIdx.x;

    int token_idx;
    int channel_x;
    int channel_y;
    int sample_dst;

    ggml_cuda_pdl_sync();
    if constexpr (is_multi_token_id) {
        // Multi-token MUL_MAT_ID path, adding these in the normal path causes a perf regression for n_tokens=1 case
        token_idx  = blockIdx.z;
        channel_x  = ids[channel_dst + token_idx * ids_stride];
        channel_y  = fastmodulo(channel_dst, nchannels_y);
        sample_dst = 0;
    } else {
        token_idx  = ids ? blockIdx.z                                          : 0;
        channel_x  = ids ? ids[blockIdx.y + token_idx * ids_stride]            : fastdiv((uint32_t) channel_dst, channel_ratio);
        channel_y  = ids ? fastmodulo(blockIdx.y, nchannels_y)                 : channel_dst;
        sample_dst = ids ? 0                                                   : blockIdx.z;
    }

    const int sample_x    = fastdiv((uint32_t) sample_dst, sample_ratio);
    const int sample_y    = sample_dst;

    if (ids && channel_x < 0) {
        dst += int64_t(sample_dst)*stride_sample_dst + channel_dst*stride_channel_dst;
        if constexpr (is_multi_token_id) {
            dst += token_idx*stride_col_dst;
        }
        if (tid < ncols_dst) {
            dst[tid*stride_col_dst + row] = 0.0f;
        }
        return;
    }

    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();

    x   += int64_t(sample_x)  *stride_sample_x   + channel_x  *stride_channel_x   + row*stride_row;
    y   += int64_t(sample_y)  *stride_sample_y   + channel_y  *stride_channel_y;
    dst += int64_t(sample_dst)*stride_sample_dst + channel_dst*stride_channel_dst;
    if constexpr (is_multi_token_id) {
        y   += token_idx*stride_col_y2*2;
        dst += token_idx*stride_col_dst;
    }

    bool use_gate = false;
    bool use_bias = false;
    bool use_gate_bias = false;
    ggml_glu_op glu_op = ggml_glu_op::GGML_GLU_OP_SWIGLU;
    float glu_limit = 0.0f;
    const T * gate_x = nullptr;
    const float * x_bias = nullptr;
    const float * gate_bias = nullptr;

    if constexpr (has_fusion) {
        use_gate = fusion.gate != nullptr;
        use_bias = fusion.x_bias != nullptr;
        use_gate_bias = fusion.gate_bias != nullptr;
        glu_op = fusion.glu_op;
        glu_limit = fusion.glu_limit;

        if (use_gate) {
            gate_x = static_cast<const T *>(fusion.gate);
        }
        if (use_bias) {
            x_bias = static_cast<const float *>(fusion.x_bias);
        }
        if (use_gate_bias) {
            gate_bias = static_cast<const float *>(fusion.gate_bias);
            use_gate_bias = use_gate;
        } else {
            use_gate_bias = false;
        }
    }

    if (use_gate) {
        gate_x += int64_t(sample_x)  *stride_sample_x   + channel_x  *stride_channel_x   + row*stride_row;
    }

    if constexpr (has_fusion) {
        const int channel_bias = ids ? channel_x : channel_dst;
        if (use_bias) {
            x_bias += int64_t(sample_dst)*stride_sample_dst + channel_bias*stride_channel_dst;
        }
        if (use_gate_bias) {
            gate_bias += int64_t(sample_dst)*stride_sample_dst + channel_bias*stride_channel_dst;
        }
    }

    const float2 * y2 = (const float2 *) y;

    extern __shared__ char data_mmv[];
    float * buf_iw = (float *) data_mmv;
    [[maybe_unused]] float * buf_iw_gate = nullptr;
    if constexpr (has_fusion) {
        buf_iw_gate = (float *) (data_mmv + warp_size*sizeof(float));
    }

    if (block_size > warp_size) {
        if (tid < warp_size) {
            buf_iw[tid] = 0.0f;
            if constexpr (has_fusion) {
                if (use_gate) {
                    buf_iw_gate[tid] = 0.0f;
                }
            }
        }
        __syncthreads();
    }

    float sumf[ncols_dst] = {0.0f};
    float sumf_gate[ncols_dst];
    if constexpr (has_fusion) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            sumf_gate[j] = 0.0f;
        }
    }

    if constexpr (std::is_same_v<T, float>) {
        const float2 * x2 = (const float2 *) x;
        [[maybe_unused]] const float2 * gate_x2 = nullptr;
        if constexpr (has_fusion) {
            if (use_gate) {
                gate_x2 = (const float2 *) gate_x;
            }
        }

        for (int col2 = tid; col2 < ncols2; col2 += block_size) {
            const float2 tmpx = x2[col2];
            float2 tmpx_gate = make_float2(0.0f, 0.0f);
            if constexpr (has_fusion) {
                if (use_gate) {
                    tmpx_gate = gate_x2[col2];
                }
            }

#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                const float2 tmpy = y2[j*stride_col_y2 + col2];
                ggml_cuda_mad(sumf[j], tmpx.x, tmpy.x);
                ggml_cuda_mad(sumf[j], tmpx.y, tmpy.y);

                if constexpr (has_fusion) {
                    if (use_gate) {
                        ggml_cuda_mad(sumf_gate[j], tmpx_gate.x, tmpy.x);
                        ggml_cuda_mad(sumf_gate[j], tmpx_gate.y, tmpy.y);
                    }
                }
            }
        }
    } else if constexpr (std::is_same_v<T, half>) {
        const half2 * x2 = (const half2 *) x;
        [[maybe_unused]] const half2 * gate_x2 = nullptr;
        if constexpr (has_fusion) {
            if (use_gate) {
                gate_x2 = (const half2 *) gate_x;
            }
        }

        if (std::is_same_v<type_acc, float>) {
            for (int col2 = tid; col2 < ncols2; col2 += block_size) {
                const float2 tmpx = __half22float2(x2[col2]);
                float2 tmpx_gate = make_float2(0.0f, 0.0f);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmpx_gate = __half22float2(gate_x2[col2]);
                    }
                }
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    const float2 tmpy = y2[j*stride_col_y2 + col2];
                    ggml_cuda_mad(sumf[j], tmpx.x, tmpy.x);
                    ggml_cuda_mad(sumf[j], tmpx.y, tmpy.y);

                    if constexpr (has_fusion) {
                        if (use_gate) {
                            ggml_cuda_mad(sumf_gate[j], tmpx_gate.x, tmpy.x);
                            ggml_cuda_mad(sumf_gate[j], tmpx_gate.y, tmpy.y);
                        }
                    }
                }
            }
        } else {
#ifdef FP16_AVAILABLE
            half2 sumh2[ncols_dst] = {{0.0f, 0.0f}};
            half2 sumh2_gate[ncols_dst] = {{0.0f, 0.0f}};

            for (int col2 = tid; col2 < ncols2; col2 += block_size) {
                const half2 tmpx = x2[col2];
                half2 tmpx_gate = make_half2(0.0f, 0.0f);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmpx_gate = gate_x2[col2];
                    }
                }
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    const float2 tmpy = y2[j*stride_col_y2 + col2];
                    sumh2[j] += tmpx * make_half2(tmpy.x, tmpy.y);

                    if constexpr (has_fusion) {
                        if (use_gate) {
                            sumh2_gate[j] += tmpx_gate * make_half2(tmpy.x, tmpy.y);
                        }
                    }
                }
            }

#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                sumf[j] = __low2float(sumh2[j]) + __high2float(sumh2[j]);
            }

            if constexpr (has_fusion) {
                if (use_gate) {
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        sumf_gate[j] = __low2float(sumh2_gate[j]) + __high2float(sumh2_gate[j]);
                    }
                }
            }
#else
            NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
        }
    } else if constexpr (std::is_same_v<T, nv_bfloat16>) {
//TODO: add support for ggml_cuda_mad for hip_bfloat162
#if defined(GGML_USE_HIP)
        const int * x2 = (const int *) x;
        const int * gate_x2 = nullptr;
        if constexpr (has_fusion) {
            if (use_gate) {
                gate_x2 = (const int *) gate_x;
            }
        }
        for (int col2 = tid; col2 < ncols2; col2 += block_size) {
            const int tmpx = x2[col2];
            int tmpx_gate = 0;
            if constexpr (has_fusion) {
                if (use_gate) {
                    tmpx_gate = gate_x2[col2];
                }
            }
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                const float2 tmpy = y2[j*stride_col_y2 + col2];
                const float tmpx0 = ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&tmpx)[0]);
                const float tmpx1 = ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&tmpx)[1]);
                ggml_cuda_mad(sumf[j], tmpx0, tmpy.x);
                ggml_cuda_mad(sumf[j], tmpx1, tmpy.y);

                if constexpr (has_fusion) {
                    if (use_gate) {
                        const float tmpx0_gate = ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&tmpx_gate)[0]);
                        const float tmpx1_gate = ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&tmpx_gate)[1]);
                        ggml_cuda_mad(sumf_gate[j], tmpx0_gate, tmpy.x);
                        ggml_cuda_mad(sumf_gate[j], tmpx1_gate, tmpy.y);
                    }
                }
            }
        }
#else
        const nv_bfloat162 * x2 = (const nv_bfloat162 *) x;
        [[maybe_unused]] const nv_bfloat162 * gate_x2 = nullptr;
        if constexpr (has_fusion) {
            if (use_gate) {
                gate_x2 = (const nv_bfloat162 *) gate_x;
            }
        }
        for (int col2 = tid; col2 < ncols2; col2 += block_size) {
            const nv_bfloat162 tmpx = x2[col2];
            [[maybe_unused]] nv_bfloat162 tmpx_gate;
            if constexpr (has_fusion) {
                if (use_gate) {
                    tmpx_gate = gate_x2[col2];
                }
            }
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                const float2 tmpy = y2[j*stride_col_y2 + col2];
                ggml_cuda_mad(sumf[j], tmpx.x, tmpy.x);
                ggml_cuda_mad(sumf[j], tmpx.y, tmpy.y);

                if constexpr (has_fusion) {
                    if (use_gate) {
                        ggml_cuda_mad(sumf_gate[j], tmpx_gate.x, tmpy.x);
                        ggml_cuda_mad(sumf_gate[j], tmpx_gate.y, tmpy.y);
                    }
                }
            }
        }
#endif
    } else {
        static_assert(std::is_same_v<T, void>, "unsupported type");
    }

    ggml_cuda_pdl_lc();
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        sumf[j] = warp_reduce_sum<warp_size>(sumf[j]);

        if constexpr (has_fusion) {
            if (use_gate) {
                sumf_gate[j] = warp_reduce_sum<warp_size>(sumf_gate[j]);
            }
        }

        if (block_size > warp_size) {
            buf_iw[tid/warp_size] = sumf[j];
            if constexpr (has_fusion) {
                if (use_gate) {
                    buf_iw_gate[tid/warp_size] = sumf_gate[j];
                }
            }
            __syncthreads();
            if (tid < warp_size) {
                sumf[j] = buf_iw[tid];
                sumf[j] = warp_reduce_sum<warp_size>(sumf[j]);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        sumf_gate[j] = buf_iw_gate[tid];
                        sumf_gate[j] = warp_reduce_sum<warp_size>(sumf_gate[j]);
                    }
                }
            }

            if (j < ncols_dst) {
                __syncthreads();
            }
        }
    }

    if (tid >= ncols_dst) {
        return;
    }

    float value = sumf[tid];

    if constexpr (has_fusion) {
        if (use_bias) {
            value += x_bias[tid*stride_col_dst + row];
        }

        if (use_gate) {
            float gate_value = sumf_gate[tid];
            if (use_gate_bias) {
                gate_value += gate_bias[tid*stride_col_dst + row];
            }
            switch (glu_op) {
                case GGML_GLU_OP_SWIGLU:
                    value *= ggml_cuda_op_silu_single(gate_value);
                    break;
                case GGML_GLU_OP_GEGLU:
                    value *= ggml_cuda_op_gelu_single(gate_value);
                    break;
                case GGML_GLU_OP_SWIGLU_OAI: {
                    value = ggml_cuda_op_swiglu_oai_single(gate_value, value);
                    break;
                }
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    value = ggml_cuda_op_swiglu_clamp_single(gate_value, value, glu_limit);
                    break;
                default:
                    break;
            }
        }
    }

    dst[tid*stride_col_dst + row] = value;

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, use_bias, use_gate_bias, glu_op, glu_limit, gate_x, x_bias, gate_bias, sumf_gate);
    }
}

static __device__ __forceinline__ void mul_mat_vec_f_unpack16(const uint4 & v, float * out, const float *) {
    const float4 * f = (const float4 *) &v;
    out[0] = f->x; out[1] = f->y; out[2] = f->z; out[3] = f->w;
}
static __device__ __forceinline__ void mul_mat_vec_f_unpack16(const uint4 & v, float * out, const half *) {
    const half2 * h = (const half2 *) &v;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __half22float2(h[i]);
        out[2*i + 0] = f.x;
        out[2*i + 1] = f.y;
    }
}
static __device__ __forceinline__ void mul_mat_vec_f_unpack16(const uint4 & v, float * out, const nv_bfloat16 *) {
    const nv_bfloat16 * b = (const nv_bfloat16 *) &v;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        out[i] = ggml_cuda_cast<float>(b[i]);
    }
}

// Short rows (e.g. a 320-wide low-rank projection): one block per row moves too few bytes to
// cover memory latency, so each warp takes one row with 16-byte loads instead.
template <typename T, int ncols_dst, int rows_per_block>
static __global__ void mul_mat_vec_f_short_rows(
        const T * x, const float * y, float * dst,
        const int ncols, const int nrows, const int stride_row, const int stride_col_y, const int stride_col_dst,
        const uint3 channel_ratio, const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const uint3 sample_ratio, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int vals      = 16/sizeof(T);

    const int row         = blockIdx.x*rows_per_block + threadIdx.y;
    const int channel_dst = blockIdx.y;
    const int sample_dst  = blockIdx.z;
    const int channel_x   = fastdiv((uint32_t) channel_dst, channel_ratio);
    const int sample_x    = fastdiv((uint32_t) sample_dst,  sample_ratio);

    ggml_cuda_pdl_sync();
    if (row >= nrows) {
        ggml_cuda_pdl_lc();
        return;
    }

    x   += int64_t(sample_x)  *stride_sample_x   + int64_t(channel_x)*stride_channel_x + int64_t(row)*stride_row;
    y   += int64_t(sample_dst)*stride_sample_y   + int64_t(channel_dst)*stride_channel_y;
    dst += int64_t(sample_dst)*stride_sample_dst + int64_t(channel_dst)*stride_channel_dst;

    const uint4 * x4 = (const uint4 *) x;
    float sumf[ncols_dst] = {0.0f};
    for (int i = threadIdx.x; i < ncols/vals; i += warp_size) {
        float xv[vals];
        mul_mat_vec_f_unpack16(x4[i], xv, x);
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            const float4 * y4 = (const float4 *) (y + j*stride_col_y + i*vals);
#pragma unroll
            for (int k = 0; k < vals/4; ++k) {
                const float4 yv = y4[k];
                sumf[j] += xv[4*k + 0]*yv.x + xv[4*k + 1]*yv.y + xv[4*k + 2]*yv.z + xv[4*k + 3]*yv.w;
            }
        }
    }
    ggml_cuda_pdl_lc();

#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        sumf[j] = warp_reduce_sum<warp_size>(sumf[j]);
        if (threadIdx.x == j) {
            dst[j*stride_col_dst + row] = sumf[j];
        }
    }
}

template<typename T, typename type_acc, int ncols_dst, int block_size, bool is_multi_token_id = false>
static void mul_mat_vec_f_switch_fusion(
        const T * x, const float * y, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int64_t ncols, const uint3 nchannels_y,
        const int64_t stride_row, const int64_t stride_col_y, const int64_t stride_col_dst,
        const uint3 channel_ratio, const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const uint3 sample_ratio, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const dim3 & block_dims, const dim3 & block_nums, const int nbytes_shared, const int ids_stride, const cudaStream_t stream) {

    const ggml_cuda_kernel_launch_params launch_params = {block_nums, block_dims, nbytes_shared, stream};

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr;
    if constexpr (ncols_dst == 1) {
        if (has_fusion) {
            ggml_cuda_kernel_launch(mul_mat_vec_f<T, type_acc, ncols_dst, block_size, true, is_multi_token_id>, launch_params,
                x, y, ids, fusion, dst, ncols, nchannels_y, stride_row, stride_col_y, stride_col_dst,
                channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
            return;
       }
    }

    GGML_ASSERT(!has_fusion && "fusion only supported for ncols_dst=1");

    ggml_cuda_kernel_launch(mul_mat_vec_f<T, type_acc, ncols_dst, block_size, false, is_multi_token_id>, launch_params,
        x, y, ids, fusion, dst, ncols, nchannels_y, stride_row, stride_col_y, stride_col_dst,
        channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
        sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);

}

template <typename T, typename type_acc, int ncols_dst, bool is_multi_token_id = false>
void launch_mul_mat_vec_f_cuda(
        const T * x, const float * y, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int64_t ncols, const int64_t nrows,
        const int64_t stride_row, const int64_t stride_col_y, const int64_t stride_col_dst,
        const int64_t nchannels_x, const int64_t nchannels_y, const int64_t nchannels_dst,
        const int64_t stride_channel_x, const int64_t stride_channel_y, const int64_t stride_channel_dst, const int64_t nsamples_x,
        const int64_t nsamples_dst, const int64_t stride_sample_x, const int64_t stride_sample_y, const int64_t stride_sample_dst,
        const int64_t nsamples_or_ntokens, const int64_t ids_stride, cudaStream_t stream) {
    GGML_ASSERT(ncols        % 2 == 0);
    GGML_ASSERT(stride_row   % 2 == 0);
    GGML_ASSERT(stride_col_y % 2 == 0);
    GGML_ASSERT(ids || nchannels_dst % nchannels_x == 0);
    GGML_ASSERT(       nsamples_dst  % nsamples_x  == 0);
    const uint3 nchannels_y_fd   = ids ? init_fastdiv_values(nchannels_y) : make_uint3(0, 0, 0);
    const uint3 channel_ratio_fd = ids ? make_uint3(0, 0, 0) : init_fastdiv_values(nchannels_dst / nchannels_x);
    const uint3 sample_ratio_fd  = init_fastdiv_values(nsamples_dst  / nsamples_x);

    const int device = ggml_cuda_get_device();
    const int warp_size = ggml_cuda_info().devices[device].warp_size;

    int64_t block_size_best = warp_size;
    int64_t niter_best      = (ncols + 2*warp_size - 1) / (2*warp_size);
    int64_t max_block_size  = 256;
    if(ggml_cuda_info().devices[device].cc > GGML_CUDA_CC_OFFSET_AMD && ggml_cuda_info().devices[device].cc < GGML_CUDA_CC_RDNA1) {
        max_block_size = 128;
    }
    for (int64_t block_size = 2*warp_size; block_size <= max_block_size; block_size += warp_size) {
        const int64_t niter = (ncols + 2*block_size - 1) / (2*block_size);
        if (niter < niter_best) {
            niter_best      = niter;
            block_size_best = block_size;
        }
    }

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr;

    const int nbytes_shared = warp_size*sizeof(float) + (has_fusion ? warp_size*sizeof(float) : 0);
    const dim3 block_nums(nrows, nchannels_dst, nsamples_or_ntokens);
    const dim3 block_dims(block_size_best, 1, 1);
    switch (block_size_best) {
        case   32: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 32, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        case   64: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 64, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        case   96: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 96, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        case  128: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 128, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        case  160: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 160, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        case  192: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 192, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        case  224: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 224, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        case  256: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 256, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        default: {
            GGML_ABORT("fatal error");
        } break;
    }
}

template <typename T, int ncols_dst>
static void launch_mul_mat_vec_f_short_rows(
        const T * x, const float * y, float * dst, const int64_t ncols, const int64_t nrows,
        const int64_t stride_row, const int64_t stride_col_y, const int64_t stride_col_dst,
        const int64_t nchannels_x, const int64_t nchannels_dst,
        const int64_t stride_channel_x, const int64_t stride_channel_y, const int64_t stride_channel_dst,
        const int64_t nsamples_x, const int64_t nsamples_dst,
        const int64_t stride_sample_x, const int64_t stride_sample_y, const int64_t stride_sample_dst, cudaStream_t stream) {
    constexpr int rows_per_block = 4;
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    const dim3 block_nums((nrows + rows_per_block - 1)/rows_per_block, nchannels_dst, nsamples_dst);
    const dim3 block_dims(warp_size, rows_per_block, 1);
    const ggml_cuda_kernel_launch_params launch_params = {block_nums, block_dims, 0, stream};
    ggml_cuda_kernel_launch(mul_mat_vec_f_short_rows<T, ncols_dst, rows_per_block>, launch_params,
        x, y, dst, (int) ncols, (int) nrows, (int) stride_row, (int) stride_col_y, (int) stride_col_dst,
        init_fastdiv_values(nchannels_dst / nchannels_x), (int) stride_channel_x, (int) stride_channel_y, (int) stride_channel_dst,
        init_fastdiv_values(nsamples_dst / nsamples_x), (int) stride_sample_x, (int) stride_sample_y, (int) stride_sample_dst);
}

template <typename T>
static bool mul_mat_vec_f_try_short_rows(
        const T * x, const float * y, const int32_t * ids, const ggml_cuda_mm_fusion_args_device & fusion, float * dst,
        const int64_t ncols, const int64_t nrows, const int64_t ncols_dst,
        const int64_t stride_row, const int64_t stride_col_y, const int64_t stride_col_dst,
        const int64_t nchannels_x, const int64_t nchannels_dst,
        const int64_t stride_channel_x, const int64_t stride_channel_y, const int64_t stride_channel_dst,
        const int64_t nsamples_x, const int64_t nsamples_dst,
        const int64_t stride_sample_x, const int64_t stride_sample_y, const int64_t stride_sample_dst, cudaStream_t stream) {
    constexpr int64_t vals = 16/sizeof(T);
    // Long rows already fill a block; few rows (across all channels/samples) would leave most SMs idle
    // with one warp per row.
    if (ids || fusion.gate || fusion.x_bias || fusion.gate_bias ||
            ncols*(int64_t) sizeof(T) > 2048 || ncols % vals != 0 || nrows*nchannels_dst*nsamples_dst < 1024 ||
            (uintptr_t) x % 16 != 0 || stride_row % vals != 0 || stride_channel_x % vals != 0 || stride_sample_x % vals != 0 ||
            (uintptr_t) y % 16 != 0 || stride_col_y % 4 != 0 || stride_channel_y % 4 != 0 || stride_sample_y % 4 != 0) {
        return false;
    }
    // the kernel takes its strides, and the column offsets they scale, as int
    if (std::max({stride_row, stride_channel_x, stride_sample_x, stride_channel_y, stride_sample_y,
            stride_channel_dst, stride_sample_dst, ncols_dst*stride_col_y, ncols_dst*stride_col_dst}) > INT_MAX) {
        return false;
    }
#define MMVF_SHORT_ROWS_CASE(n) \
    case n: launch_mul_mat_vec_f_short_rows<T, n>(x, y, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst, \
                nchannels_x, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst, \
                nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, stream); return true;
    switch (ncols_dst) {
        MMVF_SHORT_ROWS_CASE(1)
        MMVF_SHORT_ROWS_CASE(2)
        MMVF_SHORT_ROWS_CASE(3)
        MMVF_SHORT_ROWS_CASE(4)
        MMVF_SHORT_ROWS_CASE(5)
        MMVF_SHORT_ROWS_CASE(6)
        MMVF_SHORT_ROWS_CASE(7)
        MMVF_SHORT_ROWS_CASE(8)
        default: return false;
    }
#undef MMVF_SHORT_ROWS_CASE
}

template <typename T, typename type_acc>
static void mul_mat_vec_f_cuda_switch_ncols_dst(
        const T * x, const float * y, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int64_t ncols, const int64_t nrows, const int64_t ncols_dst,
        const int64_t stride_row, const int64_t stride_col_y, const int64_t stride_col_dst,
        const int64_t nchannels_x, const int64_t nchannels_y, const int64_t nchannels_dst,
        const int64_t stride_channel_x, const int64_t stride_channel_y, const int64_t stride_channel_dst, const int64_t nsamples_x,
        const int64_t nsamples_dst, const int64_t stride_sample_x, const int64_t stride_sample_y, const int64_t stride_sample_dst,
        const int64_t ids_stride, cudaStream_t stream, const bool immutable_w = false) {

    const bool has_ids = ids != nullptr;

    if constexpr ((std::is_same_v<T, nv_bfloat16> || std::is_same_v<T, half>) && std::is_same_v<type_acc, float>) {
        if constexpr (std::is_same_v<T, nv_bfloat16>) {
            // Fast vectorized BF16 fused gate+up+SwiGLU GEMV (T=1..8, e.g. shared expert FFN)
            if (!has_ids && fusion.gate != nullptr && fusion.x_bias == nullptr && fusion.gate_bias == nullptr &&
                    fusion.glu_op == GGML_GLU_OP_SWIGLU &&
                    ncols_dst >= 1 && ncols_dst <= 8 &&
                    nchannels_dst == 1 && nsamples_dst == 1 &&
                    nrows >= 64 && nrows <= 4096 && ncols >= 1024 && ncols % (4 * 256) == 0 &&
                    (uintptr_t) x % 16 == 0 && (uintptr_t) fusion.gate % 16 == 0 && stride_row % 8 == 0 &&
                    (uintptr_t) y % 16 == 0 && stride_col_y % 4 == 0) {
                const dim3 grid((unsigned) nrows);
                const dim3 block(4 * WARP_SIZE);
                const ggml_cuda_kernel_launch_params params(grid, block, 0, stream);
                const nv_bfloat16 * w_gate = (const nv_bfloat16 *) fusion.gate;
                auto launch_swiglu = [&](auto pw_tag) {
                    constexpr bool PW = decltype(pw_tag)::value;
                    switch (ncols_dst) {
                        case 1: ggml_cuda_kernel_launch(mul_mat_vec_f_vec4_swiglu_bf16<1, 4, PW>, params, x, w_gate, y, dst, (int) ncols, (int) nrows, stride_row, stride_col_y, stride_col_dst); return;
                        case 2: ggml_cuda_kernel_launch(mul_mat_vec_f_vec4_swiglu_bf16<2, 4, PW>, params, x, w_gate, y, dst, (int) ncols, (int) nrows, stride_row, stride_col_y, stride_col_dst); return;
                        case 3: ggml_cuda_kernel_launch(mul_mat_vec_f_vec4_swiglu_bf16<3, 4, PW>, params, x, w_gate, y, dst, (int) ncols, (int) nrows, stride_row, stride_col_y, stride_col_dst); return;
                        case 4: ggml_cuda_kernel_launch(mul_mat_vec_f_vec4_swiglu_bf16<4, 4, PW>, params, x, w_gate, y, dst, (int) ncols, (int) nrows, stride_row, stride_col_y, stride_col_dst); return;
                        case 5: ggml_cuda_kernel_launch(mul_mat_vec_f_vec4_swiglu_bf16<5, 4, PW>, params, x, w_gate, y, dst, (int) ncols, (int) nrows, stride_row, stride_col_y, stride_col_dst); return;
                        case 6: ggml_cuda_kernel_launch(mul_mat_vec_f_vec4_swiglu_bf16<6, 4, PW>, params, x, w_gate, y, dst, (int) ncols, (int) nrows, stride_row, stride_col_y, stride_col_dst); return;
                        case 7: ggml_cuda_kernel_launch(mul_mat_vec_f_vec4_swiglu_bf16<7, 4, PW>, params, x, w_gate, y, dst, (int) ncols, (int) nrows, stride_row, stride_col_y, stride_col_dst); return;
                        case 8: ggml_cuda_kernel_launch(mul_mat_vec_f_vec4_swiglu_bf16<8, 4, PW>, params, x, w_gate, y, dst, (int) ncols, (int) nrows, stride_row, stride_col_y, stride_col_dst); return;
                        default: break;
                    }
                };
                if (immutable_w) {
                    launch_swiglu(std::true_type{});
                } else {
                    launch_swiglu(std::false_type{});
                }
                return;
            }
            // Fast K-split BF16 GEMV for narrow-N at T=1 (wk/wv N=512, index_k_proj N=128, hc_head_down N=256)
            if (!has_ids && !fusion.x_bias && !fusion.gate && !fusion.gate_bias && ncols_dst == 1 &&
                    nchannels_dst == 1 && nsamples_dst == 1 &&
                    nrows >= 64 && nrows < 1024 && ncols >= 1024 && ncols % (4 * 256) == 0 &&
                    (uintptr_t) x % 16 == 0 && stride_row % 8 == 0 && (uintptr_t) y % 16 == 0) {
                const dim3 grid((unsigned) nrows);
                const dim3 block(4 * WARP_SIZE);
                const ggml_cuda_kernel_launch_params params(grid, block, 0, stream);
                if (immutable_w) {
                    ggml_cuda_kernel_launch(mul_mat_vec_f_vec4_ksplit_bf16<4, true>, params, x, y, dst, (int) ncols, (int) nrows, stride_row);
                } else {
                    ggml_cuda_kernel_launch(mul_mat_vec_f_vec4_ksplit_bf16<4, false>, params, x, y, dst, (int) ncols, (int) nrows, stride_row);
                }
                return;
            }
        }
        const float * bias = (const float *) fusion.x_bias;
        constexpr int64_t max_vec4_ncols = std::is_same_v<T, nv_bfloat16> ? 8 : 4;
        if (!has_ids && !fusion.gate && !fusion.gate_bias && ncols_dst >= 1 && ncols_dst <= max_vec4_ncols &&
                nchannels_dst == 1 && nsamples_dst == 1 &&
                ncols % 8 == 0 && nrows >= 512 &&
                (uintptr_t) x % 16 == 0 && stride_row % 8 == 0 &&
                (uintptr_t) y % 16 == 0 && stride_col_y % 4 == 0) {
            if (!bias && ncols_dst == 1 && nrows >= 16384 && ncols >= 512) {
                constexpr int warps = 4;
                const dim3 grid((nrows + warps * 4 - 1) / (warps * 4));
                const dim3 block(warps * WARP_SIZE);
                const ggml_cuda_kernel_launch_params params(grid, block, 0, stream);
                ggml_cuda_kernel_launch(mul_mat_vec_f_vec4_r4<T, false>, params, x, y, dst, (int) ncols, (int) nrows, stride_row, 0.0f, 0.0f);
                return;
            }
            if constexpr (std::is_same_v<T, nv_bfloat16>) {
                if (!bias && ncols_dst >= 2 && ncols_dst <= 8 && nrows >= 16384 && ncols >= 512) {
                    constexpr int warps = 4;
                    const dim3 grid((unsigned) ((nrows + warps * 2 - 1) / (warps * 2)));
                    const dim3 block(warps * WARP_SIZE);
                    const ggml_cuda_kernel_launch_params params(grid, block, 0, stream);
                    switch (ncols_dst) {
                        case 2: ggml_cuda_kernel_launch(mul_mat_vec_f_vec4_r2_multi_bf16<2, false, false>, params, x, y, dst, (int) ncols, (int) nrows, stride_row, stride_col_y, stride_col_dst, 0.0f, 0.0f); return;
                        case 3: ggml_cuda_kernel_launch(mul_mat_vec_f_vec4_r2_multi_bf16<3, false, false>, params, x, y, dst, (int) ncols, (int) nrows, stride_row, stride_col_y, stride_col_dst, 0.0f, 0.0f); return;
                        case 4: ggml_cuda_kernel_launch(mul_mat_vec_f_vec4_r2_multi_bf16<4, false, false>, params, x, y, dst, (int) ncols, (int) nrows, stride_row, stride_col_y, stride_col_dst, 0.0f, 0.0f); return;
                        case 5: ggml_cuda_kernel_launch(mul_mat_vec_f_vec4_r2_multi_bf16<5, false, false>, params, x, y, dst, (int) ncols, (int) nrows, stride_row, stride_col_y, stride_col_dst, 0.0f, 0.0f); return;
                        case 6: ggml_cuda_kernel_launch(mul_mat_vec_f_vec4_r2_multi_bf16<6, false, false>, params, x, y, dst, (int) ncols, (int) nrows, stride_row, stride_col_y, stride_col_dst, 0.0f, 0.0f); return;
                        case 7: ggml_cuda_kernel_launch(mul_mat_vec_f_vec4_r2_multi_bf16<7, false, false>, params, x, y, dst, (int) ncols, (int) nrows, stride_row, stride_col_y, stride_col_dst, 0.0f, 0.0f); return;
                        case 8: ggml_cuda_kernel_launch(mul_mat_vec_f_vec4_r2_multi_bf16<8, false, false>, params, x, y, dst, (int) ncols, (int) nrows, stride_row, stride_col_y, stride_col_dst, 0.0f, 0.0f); return;
                        default: break;
                    }
                }
                if (!bias && ncols_dst == 1 && nrows >= 1024) {
                    constexpr int warps = 4;
                    const dim3 grid((unsigned) ((nrows + warps * 2 - 1) / (warps * 2)));
                    const dim3 block(warps * WARP_SIZE);
                    const ggml_cuda_kernel_launch_params params(grid, block, 0, stream);
                    if (immutable_w) {
                        ggml_cuda_kernel_launch(mul_mat_vec_f_vec4_r2_bf16<true>, params, x, y, dst, (int) ncols, (int) nrows, stride_row);
                    } else {
                        ggml_cuda_kernel_launch(mul_mat_vec_f_vec4_r2_bf16<false>, params, x, y, dst, (int) ncols, (int) nrows, stride_row);
                    }
                    return;
                }
            }
            const int warps = std::is_same_v<T, nv_bfloat16> ? 4 : (nrows <= 4096 ? 1 : 4);
            const dim3 grid((nrows + warps - 1) / warps);
            const dim3 block(warps * WARP_SIZE);
            const ggml_cuda_kernel_launch_params params(grid, block, 0, stream);
            auto launch_vec4 = [&](auto pw_tag) {
                constexpr bool PW = decltype(pw_tag)::value;
                switch (ncols_dst) {
                    case 1: ggml_cuda_kernel_launch(mul_mat_vec_f_vec4<T, 1, false, false, PW>, params, x, y, dst, (int) ncols, (int) nrows, stride_row, stride_col_y, stride_col_dst, 0.0f, 0.0f, bias); return;
                    case 2: ggml_cuda_kernel_launch(mul_mat_vec_f_vec4<T, 2, false, false, PW>, params, x, y, dst, (int) ncols, (int) nrows, stride_row, stride_col_y, stride_col_dst, 0.0f, 0.0f, bias); return;
                    case 3: ggml_cuda_kernel_launch(mul_mat_vec_f_vec4<T, 3, false, false, PW>, params, x, y, dst, (int) ncols, (int) nrows, stride_row, stride_col_y, stride_col_dst, 0.0f, 0.0f, bias); return;
                    case 4: ggml_cuda_kernel_launch(mul_mat_vec_f_vec4<T, 4, false, false, PW>, params, x, y, dst, (int) ncols, (int) nrows, stride_row, stride_col_y, stride_col_dst, 0.0f, 0.0f, bias); return;
                    default:
                        if constexpr (std::is_same_v<T, nv_bfloat16>) {
                            switch (ncols_dst) {
                                case 5: ggml_cuda_kernel_launch(mul_mat_vec_f_vec4<T, 5, false, false, PW>, params, x, y, dst, (int) ncols, (int) nrows, stride_row, stride_col_y, stride_col_dst, 0.0f, 0.0f, bias); return;
                                case 6: ggml_cuda_kernel_launch(mul_mat_vec_f_vec4<T, 6, false, false, PW>, params, x, y, dst, (int) ncols, (int) nrows, stride_row, stride_col_y, stride_col_dst, 0.0f, 0.0f, bias); return;
                                case 7: ggml_cuda_kernel_launch(mul_mat_vec_f_vec4<T, 7, false, false, PW>, params, x, y, dst, (int) ncols, (int) nrows, stride_row, stride_col_y, stride_col_dst, 0.0f, 0.0f, bias); return;
                                case 8: ggml_cuda_kernel_launch(mul_mat_vec_f_vec4<T, 8, false, false, PW>, params, x, y, dst, (int) ncols, (int) nrows, stride_row, stride_col_y, stride_col_dst, 0.0f, 0.0f, bias); return;
                                default: break;
                            }
                        }
                        break;
                }
            };
            if (std::is_same_v<T, nv_bfloat16> && immutable_w) {
                launch_vec4(std::true_type{});
            } else {
                launch_vec4(std::false_type{});
            }
            return;
        }
    }

    if (mul_mat_vec_f_try_short_rows<T>(x, y, ids, fusion, dst, ncols, nrows, ncols_dst, stride_row, stride_col_y,
            stride_col_dst, nchannels_x, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
            nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, stream)) {
        return;
    }

    if (has_ids && ncols_dst > 1) {
        // Multi-token MUL_MAT_ID path only - single-token goes through regular path below
        constexpr int c_ncols_dst = 1;
        launch_mul_mat_vec_f_cuda<T, type_acc, c_ncols_dst, true>
            (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
             nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
             stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
             ncols_dst, ids_stride, stream);
        return;
    }

    if (has_ids) {
        // Single-token MUL_MAT_ID path
        constexpr int c_ncols_dst = 1;
        launch_mul_mat_vec_f_cuda<T, type_acc, c_ncols_dst>
            (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
             nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
             stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
             ncols_dst, ids_stride, stream);
        return;
    }

    switch (ncols_dst) {
        case 1:
            launch_mul_mat_vec_f_cuda<T, type_acc, 1>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        case 2:
            launch_mul_mat_vec_f_cuda<T, type_acc, 2>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        case 3:
            launch_mul_mat_vec_f_cuda<T, type_acc, 3>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        case 4:
            launch_mul_mat_vec_f_cuda<T, type_acc, 4>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        case 5:
            launch_mul_mat_vec_f_cuda<T, type_acc, 5>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        case 6:
            launch_mul_mat_vec_f_cuda<T, type_acc, 6>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        case 7:
            launch_mul_mat_vec_f_cuda<T, type_acc, 7>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        case 8:
            launch_mul_mat_vec_f_cuda<T, type_acc, 8>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        default:
            GGML_ABORT("fatal error");
            break;
    }
}

template<typename T>
static void mul_mat_vec_f_cuda(
        const T * x, const float * y, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int64_t ncols, const int64_t nrows, const int64_t ncols_dst,
        const int64_t stride_row, const int64_t stride_col_y, const int stride_col_dst,
        const int64_t nchannels_x, const int64_t nchannels_y, const int64_t nchannels_dst,
        const int64_t stride_channel_x, const int64_t stride_channel_y, const int64_t stride_channel_dst, const int64_t nsamples_x,
        const int64_t nsamples_dst, const int64_t stride_sample_x, const int64_t stride_sample_y, const int64_t stride_sample_dst,
        const int64_t ids_stride, enum ggml_prec prec, cudaStream_t stream, const bool immutable_w = false) {

    if constexpr(std::is_same_v<T, half>) {
        if (prec == GGML_PREC_DEFAULT) {
            mul_mat_vec_f_cuda_switch_ncols_dst<T, half>
                (x, y, ids, fusion, dst, ncols, nrows, ncols_dst, stride_row, stride_col_y, stride_col_dst,
                nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, immutable_w);
            return;
        }
    }
    mul_mat_vec_f_cuda_switch_ncols_dst<T, float>
        (x, y, ids, fusion, dst, ncols, nrows, ncols_dst, stride_row, stride_col_y, stride_col_dst,
        nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
        stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, immutable_w);
}

bool ggml_cuda_mul_mat_vec_f_softcap(ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
    const float scale1, const float scale2, const bool round_x_bf16) {
    if (!src0 || !src1 || !dst ||
            (src0->type != GGML_TYPE_BF16 && src0->type != GGML_TYPE_F16) ||
            src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 ||
            dst->ne[2] != 1 || dst->ne[3] != 1 ||
            !ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) {
        return false;
    }
    const int64_t ncols     = src0->ne[0];
    const int64_t nrows     = src0->ne[1];
    const int64_t ncols_dst = src1->ne[1];
    const int64_t max_ncols = src0->type == GGML_TYPE_BF16 ? 8 : 4;
    const int64_t stride_row     = src0->nb[1] / ggml_type_size(src0->type);
    const int64_t stride_col_y   = src1->nb[1] / sizeof(float);
    const int64_t stride_col_dst = dst->nb[1]  / sizeof(float);
    if (ncols_dst < 1 || ncols_dst > max_ncols || ncols % 8 != 0 || nrows < 512 ||
            (uintptr_t) src0->data % 16 != 0 || stride_row % 8 != 0 ||
            (uintptr_t) src1->data % 16 != 0 || stride_col_y % 4 != 0) {
        return false;
    }

    cudaStream_t stream = ctx.stream();
    auto dispatch = [&](auto type_tag, auto round_tag) -> bool {
        using T = decltype(type_tag);
        constexpr bool R = decltype(round_tag)::value;
        const T * w     = (const T *) src0->data;
        const float * x = (const float *) src1->data;
        float * out     = (float *) dst->data;
        if (ncols_dst == 1 && nrows >= 16384 && ncols >= 512) {
            constexpr int warps = 4;
            const dim3 grid((nrows + warps * 4 - 1) / (warps * 4));
            const dim3 block(warps * WARP_SIZE);
            const ggml_cuda_kernel_launch_params params(grid, block, 0, stream);
            ggml_cuda_kernel_launch(mul_mat_vec_f_vec4_r4<T, true, R>, params, w, x, out, (int) ncols, (int) nrows, stride_row, scale1, scale2);
            return true;
        }
        if constexpr (std::is_same_v<T, nv_bfloat16>) {
            if (ncols_dst >= 2 && ncols_dst <= 8 && nrows >= 16384 && ncols >= 512) {
                constexpr int warps = 4;
                const dim3 grid((unsigned) ((nrows + warps * 2 - 1) / (warps * 2)));
                const dim3 block(warps * WARP_SIZE);
                const ggml_cuda_kernel_launch_params params(grid, block, 0, stream);
                switch (ncols_dst) {
                    case 2: ggml_cuda_kernel_launch(mul_mat_vec_f_vec4_r2_multi_bf16<2, true, R>, params, w, x, out, (int) ncols, (int) nrows, stride_row, stride_col_y, stride_col_dst, scale1, scale2); return true;
                    case 3: ggml_cuda_kernel_launch(mul_mat_vec_f_vec4_r2_multi_bf16<3, true, R>, params, w, x, out, (int) ncols, (int) nrows, stride_row, stride_col_y, stride_col_dst, scale1, scale2); return true;
                    case 4: ggml_cuda_kernel_launch(mul_mat_vec_f_vec4_r2_multi_bf16<4, true, R>, params, w, x, out, (int) ncols, (int) nrows, stride_row, stride_col_y, stride_col_dst, scale1, scale2); return true;
                    case 5: ggml_cuda_kernel_launch(mul_mat_vec_f_vec4_r2_multi_bf16<5, true, R>, params, w, x, out, (int) ncols, (int) nrows, stride_row, stride_col_y, stride_col_dst, scale1, scale2); return true;
                    case 6: ggml_cuda_kernel_launch(mul_mat_vec_f_vec4_r2_multi_bf16<6, true, R>, params, w, x, out, (int) ncols, (int) nrows, stride_row, stride_col_y, stride_col_dst, scale1, scale2); return true;
                    case 7: ggml_cuda_kernel_launch(mul_mat_vec_f_vec4_r2_multi_bf16<7, true, R>, params, w, x, out, (int) ncols, (int) nrows, stride_row, stride_col_y, stride_col_dst, scale1, scale2); return true;
                    case 8: ggml_cuda_kernel_launch(mul_mat_vec_f_vec4_r2_multi_bf16<8, true, R>, params, w, x, out, (int) ncols, (int) nrows, stride_row, stride_col_y, stride_col_dst, scale1, scale2); return true;
                    default: break;
                }
            }
        }
        const int warps = nrows <= 4096 ? 1 : 4;
        const dim3 grid((nrows + warps - 1) / warps);
        const dim3 block(warps * WARP_SIZE);
        const ggml_cuda_kernel_launch_params params(grid, block, 0, stream);
        switch (ncols_dst) {
            case 1: ggml_cuda_kernel_launch(mul_mat_vec_f_vec4<T, 1, true, R>, params, w, x, out, (int) ncols, (int) nrows, stride_row, stride_col_y, stride_col_dst, scale1, scale2, (const float *) nullptr); return true;
            case 2: ggml_cuda_kernel_launch(mul_mat_vec_f_vec4<T, 2, true, R>, params, w, x, out, (int) ncols, (int) nrows, stride_row, stride_col_y, stride_col_dst, scale1, scale2, (const float *) nullptr); return true;
            case 3: ggml_cuda_kernel_launch(mul_mat_vec_f_vec4<T, 3, true, R>, params, w, x, out, (int) ncols, (int) nrows, stride_row, stride_col_y, stride_col_dst, scale1, scale2, (const float *) nullptr); return true;
            case 4: ggml_cuda_kernel_launch(mul_mat_vec_f_vec4<T, 4, true, R>, params, w, x, out, (int) ncols, (int) nrows, stride_row, stride_col_y, stride_col_dst, scale1, scale2, (const float *) nullptr); return true;
            default:
                if constexpr (std::is_same_v<T, nv_bfloat16>) {
                    switch (ncols_dst) {
                        case 5: ggml_cuda_kernel_launch(mul_mat_vec_f_vec4<T, 5, true, R>, params, w, x, out, (int) ncols, (int) nrows, stride_row, stride_col_y, stride_col_dst, scale1, scale2, (const float *) nullptr); return true;
                        case 6: ggml_cuda_kernel_launch(mul_mat_vec_f_vec4<T, 6, true, R>, params, w, x, out, (int) ncols, (int) nrows, stride_row, stride_col_y, stride_col_dst, scale1, scale2, (const float *) nullptr); return true;
                        case 7: ggml_cuda_kernel_launch(mul_mat_vec_f_vec4<T, 7, true, R>, params, w, x, out, (int) ncols, (int) nrows, stride_row, stride_col_y, stride_col_dst, scale1, scale2, (const float *) nullptr); return true;
                        case 8: ggml_cuda_kernel_launch(mul_mat_vec_f_vec4<T, 8, true, R>, params, w, x, out, (int) ncols, (int) nrows, stride_row, stride_col_y, stride_col_dst, scale1, scale2, (const float *) nullptr); return true;
                        default: break;
                    }
                }
                return false;
        }
    };
    if (src0->type == GGML_TYPE_BF16) {
        return round_x_bf16 ? dispatch(nv_bfloat16{}, std::true_type{})
                            : dispatch(nv_bfloat16{}, std::false_type{});
    }
    return dispatch(half{}, std::false_type{});
}

void ggml_cuda_mul_mat_vec_f(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
    const ggml_cuda_mm_fusion_args_host * fusion) {
    GGML_ASSERT(        src1->type == GGML_TYPE_F32);
    GGML_ASSERT(!ids ||  ids->type == GGML_TYPE_I32);
    GGML_ASSERT(         dst->type == GGML_TYPE_F32);

    GGML_TENSOR_BINARY_OP_LOCALS;

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(!ids || ne12 <= MMVF_MAX_BATCH_SIZE);
    GGML_ASSERT(ne13 == ne3);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));
    GGML_ASSERT(        nb0        == ts_dst);

    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const enum ggml_prec prec = fast_fp16_available(cc) ? ggml_prec(dst->op_params[0]) : GGML_PREC_F32;

    const float   * src1_d =       (const float   *) src1->data;
    const int32_t *  ids_d = ids ? (const int32_t *)  ids->data : nullptr;
    float         *  dst_d =       (float         *)  dst->data;

    ggml_cuda_mm_fusion_args_device fusion_local{};

    if (fusion) {
        GGML_ASSERT( !ids || dst->ne[2] == 1);
        GGML_ASSERT(  ids || dst->ne[1] == 1);
        if (fusion->x_bias) {
            GGML_ASSERT(fusion->x_bias->type == GGML_TYPE_F32);
            GGML_ASSERT(fusion->x_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->x_bias->ne[1] == src0->ne[2]);
            fusion_local.x_bias = fusion->x_bias->data;
        }
        if (fusion->gate) {
            GGML_ASSERT(fusion->gate->type == src0->type && ggml_are_same_stride(fusion->gate, src0));
            fusion_local.gate = fusion->gate->data;
        }
        if (fusion->gate_bias) {
            GGML_ASSERT(fusion->gate_bias->type == GGML_TYPE_F32);
            GGML_ASSERT(fusion->gate_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->gate_bias->ne[1] == src0->ne[2]);
            fusion_local.gate_bias = fusion->gate_bias->data;
        }
        fusion_local.glu_op = fusion->glu_op;
        fusion_local.glu_limit = fusion->glu_limit;
    }

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s11 = src1->nb[1] / ts_src1;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s12 = src1->nb[2] / ts_src1;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s13 = src1->nb[3] / ts_src1;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    // For MUL_MAT_ID the memory layout is different than for MUL_MAT:
    const int64_t ncols_dst          = ids ? ne2  : ne1;
    const int64_t nchannels_y        = ids ? ne11 : ne12;
    const int64_t nchannels_dst      = ids ? ne1  : ne2;
    const int64_t stride_col_dst     = ids ? s2   : s1;
    const int64_t stride_col_y       = ids ? s12  : s11;
    const int64_t stride_channel_dst = ids ? s1   : s2;
    const int64_t stride_channel_y   = ids ? s11  : s12;

    const int64_t ids_stride = ids ? ids->nb[1] / ggml_type_size(ids->type) : 0;

    switch (src0->type) {
        case GGML_TYPE_F32: {
            const float * src0_d = (const float *) src0->data;
            mul_mat_vec_f_cuda(src0_d, src1_d, ids_d, fusion_local, dst_d, ne00, ne01, ncols_dst, s01, stride_col_y, stride_col_dst,
                ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
                ne03,              ne3,           s03, s13,              s3,                 ids_stride, prec, ctx.stream());
        } break;
        case GGML_TYPE_F16: {
            const half * src0_d = (const half *) src0->data;
            mul_mat_vec_f_cuda(src0_d, src1_d, ids_d, fusion_local, dst_d, ne00, ne01, ncols_dst, s01, stride_col_y, stride_col_dst,
                ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
                ne03,              ne3,           s03, s13,              s3,                 ids_stride, prec, ctx.stream());
        } break;
        case GGML_TYPE_BF16: {
            const nv_bfloat16 * src0_d = (const nv_bfloat16 *) src0->data;
            const bool immutable_w = ggml_cuda_tensor_is_immutable_weights(src0) &&
                (!fusion || !fusion->gate || ggml_cuda_tensor_is_immutable_weights(fusion->gate));
            mul_mat_vec_f_cuda(src0_d, src1_d, ids_d, fusion_local, dst_d, ne00, ne01, ncols_dst, s01, stride_col_y, stride_col_dst,
                ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
                ne03,              ne3,           s03, s13,              s3,                 ids_stride, prec, ctx.stream(), immutable_w);
        } break;
        default:
            GGML_ABORT("unsupported type: %s", ggml_type_name(src0->type));
    }
}

void ggml_cuda_op_mul_mat_vec_f(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream) {

    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);

    const int64_t ne00 = src0->ne[0];
    const int64_t ne10 = src1->ne[0];
    const int64_t ne0  =  dst->ne[0];
    const int64_t row_diff = row_high - row_low;

    const int id = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[id].cc;
    const enum ggml_prec prec = fast_fp16_available(cc) ? ggml_prec(dst->op_params[0]) : GGML_PREC_F32;

    // ggml_cuda_op provides single, contiguous matrices
    const int64_t stride_row         = ne00;
    const int64_t stride_col_y       = ne10;
    const int64_t stride_col_dst     = id == ctx.device ? ne0 : row_diff; // main device has larger memory buffer
    const int64_t nchannels_x        = 1;
    const int64_t nchannels_y        = 1;
    const int64_t nchannels_dst      = 1;
    const int64_t stride_channel_x   = 0;
    const int64_t stride_channel_y   = 0;
    const int64_t stride_channel_dst = 0;
    const int64_t nsamples_x         = 1;
    const int64_t nsamples_dst       = 1;
    const int64_t stride_sample_x    = 0;
    const int64_t stride_sample_y    = 0;
    const int64_t stride_sample_dst  = 0;

    ggml_cuda_mm_fusion_args_device empty{};
    switch (src0->type) {
        case GGML_TYPE_F32: {
            const float * src0_d = (const float *) src0_dd_i;
            mul_mat_vec_f_cuda(src0_d, src1_ddf_i, nullptr, empty, dst_dd_i, ne00, row_diff, src1_ncols, stride_row, stride_col_y, stride_col_dst,
                nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, 0, prec, stream);
        } break;
        case GGML_TYPE_F16: {
            const half * src0_d = (const half *) src0_dd_i;
            mul_mat_vec_f_cuda(src0_d, src1_ddf_i, nullptr, empty, dst_dd_i, ne00, row_diff, src1_ncols, stride_row, stride_col_y, stride_col_dst,
                nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, 0, prec, stream);
        } break;
        case GGML_TYPE_BF16: {
            const nv_bfloat16 * src0_d = (const nv_bfloat16 *) src0_dd_i;
            mul_mat_vec_f_cuda(src0_d, src1_ddf_i, nullptr, empty, dst_dd_i, ne00, row_diff, src1_ncols, stride_row, stride_col_y, stride_col_dst,
                nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, 0, prec, stream);
        } break;
        default:
            GGML_ABORT("unsupported type: %s", ggml_type_name(src0->type));
    }

    GGML_UNUSED_VARS(ctx, src1, dst, src1_ddq_i, src1_ncols, src1_padded_row_size);
}

bool ggml_cuda_should_use_mmvf(enum ggml_type type, int cc, int warp_size, const int64_t * src0_ne, const size_t * src0_nb, int64_t ne11) {
    if (src0_ne[0] % 2 != 0) {
        return false;
    }

    const size_t ts = ggml_type_size(type);
    if (src0_nb[0] != ts) {
        return false;
    }

    // Pointers not aligned to the size of half2/nv_bfloat162/float2 would result in a crash:
    for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
        if (src0_nb[i] % (2*ts) != 0) {
            return false;
        }
    }

    switch (type) {
        case GGML_TYPE_F32:
            if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
                if (ampere_mma_available(cc)) {
                    return ne11 <= 3;
                }
                if (cc >= GGML_CUDA_CC_TURING) {
                    return ne11 <= 4;
                }
                return ne11 <= 3;
            } else if (GGML_CUDA_CC_IS_AMD(cc)) {
                if (fp32_mma_hardware_available(cc)) {
                    return ne11 <= 3;
                }
                return ne11 <= MMVF_MAX_BATCH_SIZE;
            }
            return ne11 <= MMVF_MAX_BATCH_SIZE;
        case GGML_TYPE_F16:
            if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
                const bool src0_small = (src0_ne[1] <= 512 || src0_ne[2]*src0_ne[3] == 1);
                const bool src0_thin  = src0_ne[1] <= 64 && src0_ne[2]*src0_ne[3] == 1;
                if (src0_small && !ggml_cuda_should_use_mmf(type, cc, warp_size, src0_ne, src0_nb, ne11, false)) {
                    return ne11 <= MMVF_MAX_BATCH_SIZE;
                }
                if (ampere_mma_available(cc)) {
                    return src0_small && (ne11 == 1 || (src0_thin && ne11 <= MMVF_MAX_BATCH_SIZE));
                }
                if (cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                    return src0_small && ne11 <= 4;
                }
                if (fp16_mma_hardware_available(cc)) {
                    return src0_small && ne11 <= 3;
                }
                return ne11 <= MMVF_MAX_BATCH_SIZE;
            } else if (GGML_CUDA_CC_IS_AMD(cc)) {
                if (GGML_CUDA_CC_IS_RDNA(cc) && !ggml_cuda_should_use_mmf(type, cc, warp_size, src0_ne, src0_nb, ne11, /*mul_mat_id =*/ false)) {
                    return ne11 <= MMVF_MAX_BATCH_SIZE;
                }
                if (fp16_mma_hardware_available(cc)) {
                    if (GGML_CUDA_CC_IS_RDNA3(cc)) {
                        return ne11 <= 3;
                    }
                    if (GGML_CUDA_CC_IS_RDNA4(cc)) {
                        return ne11 <= 5;
                    }
                    return ne11 <= 2;
                }
                return ne11 <= MMVF_MAX_BATCH_SIZE;
            }
            return ne11 <= MMVF_MAX_BATCH_SIZE;
        case GGML_TYPE_BF16:
            if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
                const bool src0_small = (src0_ne[1] <= 512 || src0_ne[2]*src0_ne[3] == 1);
                // A very thin projection (e.g. the 48-row GatedDeltaNet alpha/beta heads) cannot fill a
                // tensor-core GEMM: cuBLAS runs it as a 2-block 16x16 wmma kernel (~34 us) while the vector
                // kernel finishes in a few microseconds for every batch size it supports.
                const bool src0_thin = src0_ne[1] <= 64 && src0_ne[2]*src0_ne[3] == 1;
                if (src0_small && !ggml_cuda_should_use_mmf(type, cc, warp_size, src0_ne, src0_nb, ne11, false)) {
                    return ne11 <= MMVF_MAX_BATCH_SIZE;
                }
                if (cc == GGML_CUDA_CC_BLACKWELL && src0_ne[2]*src0_ne[3] == 1 &&
                        src0_ne[0] % 8 == 0 && src0_ne[1] >= 32768 && ne11 <= 8) {
                    return true;
                }
                if (ampere_mma_available(cc)) {
                    return src0_small && (ne11 == 1 || (src0_thin && ne11 <= MMVF_MAX_BATCH_SIZE));
                }
                if (cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                    return src0_small && ne11 <= 4;
                }
                if (bf16_mma_hardware_available(cc)) {
                    return src0_small && ne11 <= 3;
                }
                return ne11 <= MMVF_MAX_BATCH_SIZE;
            } else if (GGML_CUDA_CC_IS_AMD(cc)) {
                if (GGML_CUDA_CC_IS_RDNA(cc) && !ggml_cuda_should_use_mmf(type, cc, warp_size, src0_ne, src0_nb, ne11, /*mul_mat_id =*/ false)) {
                    return ne11 <= MMVF_MAX_BATCH_SIZE;
                }
                if (bf16_mma_hardware_available(cc)) {
                    return ne11 <= 3;
                }
                return ne11 <= MMVF_MAX_BATCH_SIZE;
            }
            return ne11 <= MMVF_MAX_BATCH_SIZE;
        default:
            return false;
    }
}

namespace {

static __device__ __forceinline__ int4 mmvf_load_cs_int4(const void * p) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    return __ldcs(reinterpret_cast<const int4 *>(p));
#else
    return *reinterpret_cast<const int4 *>(p);
#endif
}

template <typename T>
static __device__ __forceinline__ float mmvf_dot8_f32(const int4 raw, const float4 x0, const float4 x1) {
    // Round F32 activations to weight format T before F32 accumulation, matching NVIDIA mmf.cuh operand precision.
    if constexpr (std::is_same_v<T, nv_bfloat16>) {
        const nv_bfloat162 * h = reinterpret_cast<const nv_bfloat162 *>(&raw);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        const float2 w0 = __bfloat1622float2(h[0]);
        const float2 w1 = __bfloat1622float2(h[1]);
        const float2 w2 = __bfloat1622float2(h[2]);
        const float2 w3 = __bfloat1622float2(h[3]);
        const float2 a0 = __bfloat1622float2(__float22bfloat162_rn(make_float2(x0.x, x0.y)));
        const float2 a1 = __bfloat1622float2(__float22bfloat162_rn(make_float2(x0.z, x0.w)));
        const float2 a2 = __bfloat1622float2(__float22bfloat162_rn(make_float2(x1.x, x1.y)));
        const float2 a3 = __bfloat1622float2(__float22bfloat162_rn(make_float2(x1.z, x1.w)));
#else
        const float2 w0 = make_float2(__bfloat162float(h[0].x), __bfloat162float(h[0].y));
        const float2 w1 = make_float2(__bfloat162float(h[1].x), __bfloat162float(h[1].y));
        const float2 w2 = make_float2(__bfloat162float(h[2].x), __bfloat162float(h[2].y));
        const float2 w3 = make_float2(__bfloat162float(h[3].x), __bfloat162float(h[3].y));
        const float2 a0 = make_float2(__bfloat162float(__float2bfloat16(x0.x)), __bfloat162float(__float2bfloat16(x0.y)));
        const float2 a1 = make_float2(__bfloat162float(__float2bfloat16(x0.z)), __bfloat162float(__float2bfloat16(x0.w)));
        const float2 a2 = make_float2(__bfloat162float(__float2bfloat16(x1.x)), __bfloat162float(__float2bfloat16(x1.y)));
        const float2 a3 = make_float2(__bfloat162float(__float2bfloat16(x1.z)), __bfloat162float(__float2bfloat16(x1.w)));
#endif
        return w0.x * a0.x + w0.y * a0.y + w1.x * a1.x + w1.y * a1.y +
               w2.x * a2.x + w2.y * a2.y + w3.x * a3.x + w3.y * a3.y;
    } else {
        const half2 * h = reinterpret_cast<const half2 *>(&raw);
        const float2 w0 = __half22float2(h[0]);
        const float2 w1 = __half22float2(h[1]);
        const float2 w2 = __half22float2(h[2]);
        const float2 w3 = __half22float2(h[3]);
        const float2 a0 = __half22float2(__float22half2_rn(make_float2(x0.x, x0.y)));
        const float2 a1 = __half22float2(__float22half2_rn(make_float2(x0.z, x0.w)));
        const float2 a2 = __half22float2(__float22half2_rn(make_float2(x1.x, x1.y)));
        const float2 a3 = __half22float2(__float22half2_rn(make_float2(x1.z, x1.w)));
        return w0.x * a0.x + w0.y * a0.y + w1.x * a1.x + w1.y * a1.y +
               w2.x * a2.x + w2.y * a2.y + w3.x * a3.x + w3.y * a3.y;
    }
}

struct mmvf_situ_params {
    float s[4];
    float b[4];
};

// Fused BF16/F16 merged gate_up MUL_MAT_ID + Inkling-2 SITU for T == 1 decode:
// 1 warp computes both gate[row] and up[row] while loading x once into registers,
// with 16B streaming __ldcs weight loads and full PDL chaining.
template <typename T, int ROWS_PER_CTA>
static __global__ void mmvf_moe_gate_up_situ_f32(
        const T * w_ptr, const float * x_ptr, const int32_t * ids_ptr, float * dst_ptr,
        const int ncols, const int n_ff, const int nchannels_y,
        const int64_t stride_row_w, const int64_t stride_exp_w,
        const int64_t stride_ch_x, const int64_t stride_ch_dst,
        const mmvf_situ_params situ) {
    ggml_cuda_pdl_lc();

    const int lane = threadIdx.x;
    const int row  = blockIdx.x * ROWS_PER_CTA + threadIdx.y;
    const int e    = blockIdx.y;
    if (row >= n_ff) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int32_t expert = ids_ptr[e];
    float acc_g = 0.0f;
    float acc_u = 0.0f;
    if (expert >= 0) {
        const T     * wg = w_ptr + int64_t(expert) * stride_exp_w + int64_t(row) * stride_row_w;
        const T     * wu = wg + int64_t(n_ff) * stride_row_w;
        const float * xe = x_ptr + (nchannels_y == 1 ? 0 : int64_t(e % nchannels_y) * stride_ch_x);

        for (int c = lane * 8; c < ncols; c += WARP_SIZE * 8) {
            const float4 x0    = *reinterpret_cast<const float4 *>(xe + c);
            const float4 x1    = *reinterpret_cast<const float4 *>(xe + c + 4);
            const int4   raw_g = mmvf_load_cs_int4(wg + c);
            const int4   raw_u = mmvf_load_cs_int4(wu + c);
            acc_g += mmvf_dot8_f32<T>(raw_g, x0, x1);
            acc_u += mmvf_dot8_f32<T>(raw_u, x0, x1);
        }

        acc_g = warp_reduce_sum(acc_g);
        acc_u = warp_reduce_sum(acc_u);
    }

    if (lane == 0) {
        const float act = situ.s[1] * tanhf(situ.s[0] * acc_g + situ.b[0]) + situ.b[1];
        const float sig = 1.0f / (1.0f + expf(-acc_g));
        const float lin = situ.s[3] * tanhf(situ.s[2] * acc_u + situ.b[2]) + situ.b[3];
        dst_ptr[int64_t(e) * stride_ch_dst + row] = __fmul_rn(__fmul_rn(act, sig), lin);
    }
}

// Fused BF16/F16 8-expert-in-1-block down_exps MUL_MAT_ID + weighted expert reduction + static short_conv (+ residual).
// 8 warps/CTA (1 warp per active expert slot), SUBWARP=8 lanes/row x ROWS_PER_CTA=4 rows/CTA:
// 8 lanes x 16B __ldcs = exact 128B coalesced cache line per subwarp iteration.
template <typename T, int ROWS_PER_CTA, bool has_scale_table, bool has_scale_flat, bool has_res>
static __global__ void mmvf_moe_down_reduce_short_conv_f32(
        const T * w_ptr, const float * x_ptr, const int32_t * down_ids_ptr,
        const int ncols, const int nrows, const int nchannels_y,
        const int64_t stride_row_w, const int64_t stride_exp_w, const int64_t stride_ch_x,
        const ggml_cuda_moe_reduce_short_conv_args a) {
    ggml_cuda_pdl_lc();

    constexpr int SUBWARP = WARP_SIZE / ROWS_PER_CTA; // 8
    constexpr int M       = GGML_CUDA_SHORT_CONV_MAX_K;

    const int lane      = threadIdx.x;
    const int e         = threadIdx.y; // expert slot 0..7
    const int r_local   = lane / SUBWARP;
    const int sub_lane  = lane % SUBWARP;
    const int row       = blockIdx.x * ROWS_PER_CTA + r_local;

    __shared__ float s_exp[ROWS_PER_CTA][8];

    ggml_cuda_pdl_sync();

    float dot = 0.0f;
    if (e < a.n_expert_used && row < nrows) {
        const int32_t expert = down_ids_ptr[e];
        if (expert >= 0) {
            const T     * wr = w_ptr + int64_t(expert) * stride_exp_w + int64_t(row) * stride_row_w;
            const float * xe = x_ptr + (nchannels_y == 1 ? 0 : int64_t(e % nchannels_y) * stride_ch_x);
            for (int c = sub_lane * 8; c < ncols; c += SUBWARP * 8) {
                const int4   raw = mmvf_load_cs_int4(wr + c);
                const float4 x0  = *reinterpret_cast<const float4 *>(xe + c);
                const float4 x1  = *reinterpret_cast<const float4 *>(xe + c + 4);
                dot += mmvf_dot8_f32<T>(raw, x0, x1);
            }
        }
    }

#pragma unroll
    for (int off = SUBWARP / 2; off >= 1; off >>= 1) {
        dot += __shfl_xor_sync(0xffffffffu, dot, off, SUBWARP);
    }

    if (sub_lane == 0 && e < a.n_expert_used && row < nrows) {
        float sc_e = 1.0f;
        if constexpr (has_scale_table) {
            const int32_t id = a.ids[e];
            sc_e = id >= 0 ? a.scale_table[id] : 0.0f;
        } else if constexpr (has_scale_flat) {
            sc_e = a.expert_scale[e];
        }
        s_exp[r_local][e] = __fmul_rn(__fmul_rn(dot, sc_e), a.weights[e]);
    }

    __syncthreads();

    if (e == 0 && lane < ROWS_PER_CTA) {
        const int c = blockIdx.x * ROWS_PER_CTA + lane;
        if (c < nrows) {
            float cur_val = 0.0f;
            for (int j = 0; j < a.n_expert_used; ++j) {
                cur_val = j == 0 ? s_exp[lane][0] : __fadd_rn(cur_val, s_exp[lane][j]);
            }

            const int K = a.sc.K;
            float w_c[M];
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const int j = m - (M - K);
                w_c[m] = j < 0 ? 0.0f : a.sc.w[int64_t(c) * K + j];
            }

            const float * pc = a.sc.past + int64_t(c) * a.sc.past_s1;
            float xv[M];
#pragma unroll
            for (int m = 0; m < M - 1; ++m) {
                const int j = m - (M - K);
                xv[m] = j < 0 ? 0.0f : pc[j];
            }
            xv[M - 1] = cur_val;

            float y = 0.0f;
#pragma unroll
            for (int m = 0; m < M; ++m) {
                y += xv[m] * w_c[m];
            }

            float o = a.sc.scale * __fadd_rn(xv[M - 1], y) + a.sc.bias;
            if constexpr (has_res) {
                o = __fadd_rn(a.sc.res[c], o);
            }
            a.sc.dst[c] = o;

            float * st = a.sc.state + int64_t(c) * a.sc.state_ch_s;
#pragma unroll
            for (int m = 0; m < M - 1; ++m) {
                if (m >= M - K) {
                    st[m - (M - K)] = xv[m + 1];
                }
            }
        }
    }
}

} // namespace

bool ggml_cuda_mmvf_moe_gate_up_situ(ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
        const float situ_s[4], const float situ_b[4], ggml_tensor * dst) {
    if (!src0 || !src1 || !ids || !dst) {
        return false;
    }
    const bool is_bf16 = src0->type == GGML_TYPE_BF16 && src0->nb[0] == sizeof(nv_bfloat16);
    const bool is_f16  = src0->type == GGML_TYPE_F16  && src0->nb[0] == sizeof(half);
    if ((!is_bf16 && !is_f16) ||
            src1->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 || dst->type != GGML_TYPE_F32 ||
            (src0->buffer && ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE)) {
        return false;
    }
    ggml_moe_cache_route_table route;
    if (ggml_moe_cache_route_find(src0->data, route)) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    // Match exact baseline dispatch arithmetic: only fuse where NVIDIA mmf (T-rounded activations, F32 accum)
    // is the baseline executor (declines AMD F32-act mmvf and 1 < ne11 < n_used F16 cuBLAS fallback).
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) ||
            !ggml_cuda_should_use_mmf(src0->type, cc, WARP_SIZE, src0->ne, src0->nb, /*src1_ncols=*/1, /*mul_mat_id=*/true)) {
        return false;
    }
    const int64_t ncols         = src0->ne[0];
    const int64_t nrows_full    = src0->ne[1];
    const int64_t n_expert_used = ids->ne[0];
    if (nrows_full % 2 != 0 || ncols < 8 || ncols % 8 != 0 ||
            src1->ne[0] != ncols || src1->ne[2] != 1 || src1->ne[3] != 1 ||
            src0->ne[3] != 1 || ids->ne[1] != 1 || ids->ne[2] != 1 || ids->ne[3] != 1 ||
            dst->ne[0] != nrows_full / 2 || dst->ne[1] != n_expert_used || dst->ne[2] != 1 || dst->ne[3] != 1 ||
            n_expert_used < 1 || (src1->ne[1] != 1 && src1->ne[1] != n_expert_used) ||
            src0->nb[1] % 16 != 0 || src0->nb[2] % 16 != 0 || (uintptr_t) src0->data % 16 != 0 ||
            src1->nb[0] != sizeof(float) || src1->nb[1] % 16 != 0 || (uintptr_t) src1->data % 16 != 0 ||
            ids->nb[0] != sizeof(int32_t) || !ggml_is_contiguous(dst)) {
        return false;
    }

    const int64_t n_ff         = nrows_full / 2;
    const int64_t stride_row_w = src0->nb[1] / (is_bf16 ? sizeof(nv_bfloat16) : sizeof(half));
    const int64_t stride_exp_w = src0->nb[2] / (is_bf16 ? sizeof(nv_bfloat16) : sizeof(half));
    const int64_t stride_ch_x  = src1->nb[1] / sizeof(float);
    const int64_t stride_dst   = dst->nb[1] / sizeof(float);

    mmvf_situ_params sp = {};
    for (int j = 0; j < 4; ++j) {
        sp.s[j] = situ_s[j];
        sp.b[j] = situ_b[j];
    }

    constexpr int ROWS_PER_CTA = 2;
    const dim3 grid((unsigned) ((n_ff + ROWS_PER_CTA - 1) / ROWS_PER_CTA), (unsigned) n_expert_used, 1);
    const dim3 block(WARP_SIZE, ROWS_PER_CTA, 1);
    const ggml_cuda_kernel_launch_params params(grid, block, 0, ctx.stream());
    if (is_bf16) {
        ggml_cuda_kernel_launch(mmvf_moe_gate_up_situ_f32<nv_bfloat16, ROWS_PER_CTA>, params,
            (const nv_bfloat16 *) src0->data, (const float *) src1->data, (const int32_t *) ids->data,
            (float *) dst->data, (int) ncols, (int) n_ff, (int) src1->ne[1],
            stride_row_w, stride_exp_w, stride_ch_x, stride_dst, sp);
    } else {
        ggml_cuda_kernel_launch(mmvf_moe_gate_up_situ_f32<half, ROWS_PER_CTA>, params,
            (const half *) src0->data, (const float *) src1->data, (const int32_t *) ids->data,
            (float *) dst->data, (int) ncols, (int) n_ff, (int) src1->ne[1],
            stride_row_w, stride_exp_w, stride_ch_x, stride_dst, sp);
    }
    return true;
}

bool ggml_cuda_mmvf_moe_down_reduce_short_conv(ggml_backend_cuda_context & ctx,
        const ggml_tensor * down_w, const ggml_tensor * down_x, const ggml_tensor * down_ids,
        const ggml_cuda_moe_reduce_short_conv_args & args) {
    if (!down_w || !down_x || !down_ids) {
        return false;
    }
    const bool is_bf16 = down_w->type == GGML_TYPE_BF16 && down_w->nb[0] == sizeof(nv_bfloat16);
    const bool is_f16  = down_w->type == GGML_TYPE_F16  && down_w->nb[0] == sizeof(half);
    if ((!is_bf16 && !is_f16) ||
            down_x->type != GGML_TYPE_F32 || down_ids->type != GGML_TYPE_I32 ||
            (down_w->buffer && ggml_backend_buffer_get_usage(down_w->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) ||
            args.sc.S != 1 || args.sc.Ts != 1 || args.sc.kw != 1 || args.sc.dyn != nullptr ||
            args.sc.K < 2 || args.sc.K > GGML_CUDA_SHORT_CONV_MAX_K ||
            args.n_expert_used < 2 || args.n_expert_used > 8) {
        return false;
    }
    ggml_moe_cache_route_table route;
    if (ggml_moe_cache_route_find(down_w->data, route)) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) ||
            !ggml_cuda_should_use_mmf(down_w->type, cc, WARP_SIZE, down_w->ne, down_w->nb, /*src1_ncols=*/1, /*mul_mat_id=*/true)) {
        return false;
    }
    const int64_t ncols = down_w->ne[0];
    const int64_t nrows = down_w->ne[1];
    if (nrows != args.sc.C || ncols < 8 || ncols % 8 != 0 ||
            down_x->ne[0] != ncols || down_x->ne[2] != 1 || down_x->ne[3] != 1 ||
            (down_x->ne[1] != 1 && down_x->ne[1] != args.n_expert_used) ||
            down_w->ne[3] != 1 || down_ids->ne[0] != args.n_expert_used ||
            down_ids->ne[1] != 1 || down_ids->ne[2] != 1 || down_ids->ne[3] != 1 ||
            down_w->nb[1] % 16 != 0 || down_w->nb[2] % 16 != 0 || (uintptr_t) down_w->data % 16 != 0 ||
            down_x->nb[0] != sizeof(float) || down_x->nb[1] % 16 != 0 || (uintptr_t) down_x->data % 16 != 0 ||
            down_ids->nb[0] != sizeof(int32_t)) {
        return false;
    }
    const int64_t elem_sz      = is_bf16 ? sizeof(nv_bfloat16) : sizeof(half);
    const int64_t stride_row_w = down_w->nb[1] / elem_sz;
    const int64_t stride_exp_w = down_w->nb[2] / elem_sz;
    const int64_t stride_ch_x  = down_x->nb[1] / sizeof(float);
    const int     nchannels_y  = (int) down_x->ne[1];

    constexpr int ROWS_PER_CTA = 4;
    const dim3 grid((unsigned) ((nrows + ROWS_PER_CTA - 1) / ROWS_PER_CTA), 1, 1);
    const dim3 block(WARP_SIZE, 8, 1);
    const ggml_cuda_kernel_launch_params params(grid, block, 0, ctx.stream());

    const bool has_st = args.scale_table != nullptr;
    const bool has_sf = !has_st && args.expert_scale != nullptr;
    const bool has_r  = args.sc.res != nullptr;

    auto dispatch = [&](auto type_tag) {
        using T = decltype(type_tag);
        auto launch = [&](auto st_tag, auto sf_tag, auto r_tag) {
            constexpr bool ST = decltype(st_tag)::value;
            constexpr bool SF = decltype(sf_tag)::value;
            constexpr bool R  = decltype(r_tag)::value;
            ggml_cuda_kernel_launch(mmvf_moe_down_reduce_short_conv_f32<T, ROWS_PER_CTA, ST, SF, R>, params,
                (const T *) down_w->data, (const float *) down_x->data, (const int32_t *) down_ids->data,
                (int) ncols, (int) nrows, nchannels_y, stride_row_w, stride_exp_w, stride_ch_x, args);
        };
        if (has_st) {
            if (has_r) { launch(std::true_type{}, std::false_type{}, std::true_type{}); }
            else       { launch(std::true_type{}, std::false_type{}, std::false_type{}); }
        } else if (has_sf) {
            if (has_r) { launch(std::false_type{}, std::true_type{}, std::true_type{}); }
            else       { launch(std::false_type{}, std::true_type{}, std::false_type{}); }
        } else {
            if (has_r) { launch(std::false_type{}, std::false_type{}, std::true_type{}); }
            else       { launch(std::false_type{}, std::false_type{}, std::false_type{}); }
        }
    };
    if (is_bf16) {
        dispatch(nv_bfloat16{});
    } else {
        dispatch(half{});
    }
    return true;
}
