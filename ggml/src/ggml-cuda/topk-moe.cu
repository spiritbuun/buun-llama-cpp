#include "ggml-cuda/common.cuh"
#include "ggml.h"
#include "mmvf.cuh"
#include "mmvq.cuh"
#include "topk-moe.cuh"
#include "inkling2.cuh"

#include <cmath>
#include <initializer_list>

// Kernel config struct - passed by value to CUDA kernel
struct topk_moe_config {
    bool  use_sigmoid;
    bool  use_sqrt_softplus;
    bool  with_norm;
    bool  delayed_softmax;
    float norm_bias;
};

// Warp-local softmax used for both the pre-top-k logits and the post-top-k delayed path.
template <int experts_per_thread, bool use_limit>
__device__ void softmax_warp_inplace(float (&vals)[experts_per_thread], const int limit, const int lane) {
    float max_val = -INFINITY;

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * WARP_SIZE;
        const bool active = !use_limit || (idx < limit);
        if (active) {
            max_val = max(max_val, vals[i]);
        }
    }

    max_val = warp_reduce_max(max_val);

    float sum = 0.f;

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * WARP_SIZE;
        const bool active = !use_limit || (idx < limit);
        if (active) {
            const float val = expf(vals[i] - max_val);
            vals[i]         = val;
            sum += val;
        } else {
            vals[i] = 0.f;
        }
    }

    sum = warp_reduce_sum(sum);

    const float inv_sum = 1.0f / sum;

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * WARP_SIZE;
        const bool active = !use_limit || (idx < limit);
        if (active) {
            vals[i] *= inv_sum;
        }
    }
}

template <int experts_per_thread, bool use_limit>
__device__ void sigmoid_warp_inplace(float (&vals)[experts_per_thread], const int limit, const int lane) {
#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * WARP_SIZE;
        const bool active = !use_limit || (idx < limit);
        vals[i]           = active ? 1.f / (1.f + expf(-vals[i])) : -INFINITY;
    }
}

template <int experts_per_thread, bool use_limit>
__device__ void sqrt_softplus_warp_inplace(float (&vals)[experts_per_thread], const int limit, const int lane) {
#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * WARP_SIZE;
        const bool active = !use_limit || (idx < limit);
        vals[i]           = active ? sqrtf(vals[i] > 20.0f ? vals[i] : log1pf(expf(vals[i]))) : -INFINITY;
    }
}

static constexpr __host__ __device__ int topk_moe_experts_per_thread(int n_experts) {
    return n_experts > WARP_SIZE ? n_experts / WARP_SIZE : 1;
}

// steps 1-4 of topk_moe_cuda for one row whose logits are in wt, lane by lane across a warp
template <int n_experts, bool has_bias>
static __device__ __forceinline__ void topk_moe_select(float (&wt)[topk_moe_experts_per_thread(n_experts)],
        float * weights, int32_t * ids, const float * bias, bool valid_row, int n_expert_used, float clamp_val,
        float scale_val, const topk_moe_config & config, int lane) {
    constexpr int experts_per_thread = topk_moe_experts_per_thread(n_experts);

    if (!config.delayed_softmax) {
        if (config.use_sigmoid) {
           sigmoid_warp_inplace<experts_per_thread, false>(wt, n_experts, lane);
        } else if (config.use_sqrt_softplus) {
           sqrt_softplus_warp_inplace<experts_per_thread, false>(wt, n_experts, lane);
        } else {
           softmax_warp_inplace<experts_per_thread, false>(wt, n_experts, lane);
        }
    }

    // Sanitize NaN to -FLT_MAX so the iterative argmax produces unique expert IDs.
    // NaN comparisons always return false, which would cause the same expert to be
    // selected repeatedly. -FLT_MAX compares normally and is still excluded by the
    // -INFINITY sentinel used after each selection round.
    // More relevant for the cuBLAS path. See https://github.com/ggml-org/llama.cpp/issues/19659
#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        if (__isnanf(wt[i])) {
            wt[i] = -FLT_MAX;
        }
    }

    // selection_wt is only needed when bias is present (selection uses wt + bias)
    // when no bias, we use wt directly for both selection and weight values
    [[maybe_unused]] float selection_wt[has_bias ? experts_per_thread : 1];

    if constexpr (has_bias) {
#pragma unroll
        for (int i = 0; i < experts_per_thread; i++) {
            selection_wt[i] = -INFINITY;
        }
#pragma unroll
        for (int i = 0; i < n_experts; i += WARP_SIZE) {
            const int expert = i + lane;
            selection_wt[i / WARP_SIZE] =
                (n_experts % WARP_SIZE == 0 || expert < n_experts) ? wt[i / WARP_SIZE] + bias[expert] : -INFINITY;
        }
    }

    //at this point, each thread holds either a portion of the softmax distribution
    //or the raw logits. We do the argmax reduce over n_expert_used, each time marking
    //the expert weight as -inf to exclude from the next iteration

    float wt_sum = 0.f;

    float output_weights[experts_per_thread];

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        output_weights[i] = 0.f;
    }

    ggml_cuda_pdl_lc();
    for (int k = 0; k < n_expert_used; k++) {
        float max_val    = wt[0];
        int   max_expert = lane;

        if constexpr (has_bias) {
            float max_val_s = selection_wt[0];

#pragma unroll
            for (int i = 1; i < experts_per_thread; i++) {
                const int expert = lane + i * WARP_SIZE;
                if ((n_experts % WARP_SIZE == 0 || expert < n_experts) && selection_wt[i] > max_val_s) {
                    max_val    = wt[i];
                    max_val_s  = selection_wt[i];
                    max_expert = expert;
                }
            }

#pragma unroll
            for (int mask = WARP_SIZE / 2; mask > 0; mask /= 2) {
                const float val    = __shfl_xor_sync(0xFFFFFFFFULL, max_val, mask, WARP_SIZE);
                const float val_s  = __shfl_xor_sync(0xFFFFFFFFULL, max_val_s, mask, WARP_SIZE);
                const int   expert = __shfl_xor_sync(0xFFFFFFFFULL, max_expert, mask, WARP_SIZE);
                if (val_s > max_val_s || (val_s == max_val_s && expert < max_expert)) {
                    max_val    = val;
                    max_val_s  = val_s;
                    max_expert = expert;
                }
            }

#pragma unroll
            for (int i = 0; i < experts_per_thread; i++) {
                if (i * WARP_SIZE + lane == max_expert) {
                    selection_wt[i] = -INFINITY;
                }
            }
        } else {
#pragma unroll
            for (int i = 1; i < experts_per_thread; i++) {
                const int expert = lane + i * WARP_SIZE;
                if ((n_experts % WARP_SIZE == 0 || expert < n_experts) && wt[i] > max_val) {
                    max_val    = wt[i];
                    max_expert = expert;
                }
            }

#pragma unroll
            for (int mask = WARP_SIZE / 2; mask > 0; mask /= 2) {
                const float val    = __shfl_xor_sync(0xFFFFFFFFULL, max_val, mask, WARP_SIZE);
                const int   expert = __shfl_xor_sync(0xFFFFFFFFULL, max_expert, mask, WARP_SIZE);
                if (val > max_val || (val == max_val && expert < max_expert)) {
                    max_val    = val;
                    max_expert = expert;
                }
            }

#pragma unroll
            for (int i = 0; i < experts_per_thread; i++) {
                if (i * WARP_SIZE + lane == max_expert) {
                    wt[i] = -INFINITY;
                }
            }
        }

#pragma unroll
        for (int i = 0; i < experts_per_thread; i++) {
            if (i * WARP_SIZE + lane == k) {
                output_weights[i] = max_val;
            }
        }

        if ((max_expert & (WARP_SIZE - 1)) == lane) {
            if (valid_row) {
                ids[k] = max_expert;
            }
            if (config.with_norm) {
                wt_sum += max_val;
            }
        }
    }

    if (config.with_norm) {
        wt_sum              = warp_reduce_sum(wt_sum);
        wt_sum              = max(wt_sum, clamp_val) + config.norm_bias;
        const float inv_sum = 1.0f / wt_sum;

        for (int i = 0; i < experts_per_thread; i++) {
            output_weights[i] *= inv_sum;
        }
    }

    if (config.delayed_softmax) {
        softmax_warp_inplace<experts_per_thread, true>(output_weights, n_expert_used, lane);
    }

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int idx = i * WARP_SIZE + lane;
        if (valid_row && idx < n_expert_used) {
            weights[idx] = output_weights[i] * scale_val;
        }
    }
}

/*
    This kernel does the following:
    1. optionally softmax over the logits per token [n_experts, n_tokens]
    2. argmax reduce over the top-k (n_experts_used) logits
    3. write weights + ids to global memory
    4. optionally normalize the weights or apply softmax over the selected logits

    It is intended as fusion of softmax->top-k->get_rows pipeline for MoE models
*/
template <int n_experts, bool has_bias>
__launch_bounds__(TOPK_MOE_ROWS_PER_BLOCK * WARP_SIZE, 1)
__global__ void topk_moe_cuda(const float *         logits,
                              float *               weights,
                              int32_t *             ids,
                              float *               bias,
                              const int             n_rows,
                              const int             n_expert_used,
                              const float           clamp_val,
                              const float           scale_val,
                              const topk_moe_config config) {
    const bool valid_row = blockIdx.x * blockDim.y + threadIdx.y < n_rows;
#if defined(GGML_USE_MUSA)
    // MUSA: every warp of a partially filled block must reach the barrier below.
    const int row = MIN(blockIdx.x * blockDim.y + threadIdx.y, n_rows - 1);
#else
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
#endif // defined(GGML_USE_MUSA)
    if (row >= n_rows) {
        return;
    }

    logits += n_experts * row;
    weights += n_expert_used * row;
    ids += n_experts * row;

    constexpr int experts_per_thread = topk_moe_experts_per_thread(n_experts);

    float wt[experts_per_thread];

    // Initialize all slots to -INFINITY
#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        wt[i] = -INFINITY;
    }

    ggml_cuda_pdl_sync();
#pragma unroll
    for (int i = 0; i < n_experts; i += WARP_SIZE) {
        const int expert  = i + threadIdx.x;
        wt[i / WARP_SIZE] = (n_experts % WARP_SIZE == 0 || expert < n_experts) ? logits[expert] : -INFINITY;
    }

    // Weights and IDs can alias logits, so wait until every row in the block reads its logits.
    __syncthreads();

    topk_moe_select<n_experts, has_bias>(wt, weights, ids, bias, valid_row, n_expert_used, clamp_val, scale_val,
        config, threadIdx.x);
}

// One warp per token runs the selection in the last block, so a block has at least that many warps.
#define ROUTER_TOPK_MOE_WARPS MMVF_F16_MULTI_MAX_TOKENS

// Single-token router GEMV: NW warps per CTA cooperate on one expert row (no cross-block atomic ticket);
// pairs directly with topk_moe_cuda via PDL.
template <typename T, int NW, bool prefetch_w>
__launch_bounds__(NW * WARP_SIZE, 1)
static __global__ void router_gemv_t1(const T * w, const float * x,
        float * logits, const int k, const int64_t s_w) {
    ggml_cuda_pdl_lc();
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid  = warp * WARP_SIZE + lane;
    const int row  = blockIdx.x;

    float acc = 0.0f;
    const T * wr = w + int64_t(row) * s_w;
    if constexpr (std::is_same_v<T, float>) {
        constexpr int STEP = NW * WARP_SIZE * 4;
        int c = tid * 4;
        if constexpr (prefetch_w) {
            float4 wv0 = {};
            if (c < k) {
                wv0 = *reinterpret_cast<const float4 *>(wr + c);
            }
            ggml_cuda_pdl_sync();
            if (c < k) {
                const float4 xv = *reinterpret_cast<const float4 *>(x + c);
                acc += wv0.x * xv.x + wv0.y * xv.y + wv0.z * xv.z + wv0.w * xv.w;
                c += STEP;
            }
        } else {
            ggml_cuda_pdl_sync();
        }
        for (; c < k; c += STEP) {
            const float4 wv = *reinterpret_cast<const float4 *>(wr + c);
            const float4 xv = *reinterpret_cast<const float4 *>(x + c);
            acc += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
        }
    } else if constexpr (std::is_same_v<T, half>) {
        constexpr int STEP = NW * WARP_SIZE * 8;
        int c = tid * 8;
        if constexpr (prefetch_w) {
            int4 raw0 = {};
            if (c < k) {
                raw0 = *reinterpret_cast<const int4 *>(wr + c);
            }
            ggml_cuda_pdl_sync();
            if (c < k) {
                const half2 * h = reinterpret_cast<const half2 *>(&raw0);
                const float4 x0 = *reinterpret_cast<const float4 *>(x + c);
                const float4 x1 = *reinterpret_cast<const float4 *>(x + c + 4);
                const float2 w0 = __half22float2(h[0]);
                const float2 w1 = __half22float2(h[1]);
                const float2 w2 = __half22float2(h[2]);
                const float2 w3 = __half22float2(h[3]);
                acc += w0.x * x0.x + w0.y * x0.y + w1.x * x0.z + w1.y * x0.w +
                       w2.x * x1.x + w2.y * x1.y + w3.x * x1.z + w3.y * x1.w;
                c += STEP;
            }
        } else {
            ggml_cuda_pdl_sync();
        }
        for (; c < k; c += STEP) {
            const int4 raw = *reinterpret_cast<const int4 *>(wr + c);
            const half2 * h = reinterpret_cast<const half2 *>(&raw);
            const float4 x0 = *reinterpret_cast<const float4 *>(x + c);
            const float4 x1 = *reinterpret_cast<const float4 *>(x + c + 4);
            const float2 w0 = __half22float2(h[0]);
            const float2 w1 = __half22float2(h[1]);
            const float2 w2 = __half22float2(h[2]);
            const float2 w3 = __half22float2(h[3]);
            acc += w0.x * x0.x + w0.y * x0.y + w1.x * x0.z + w1.y * x0.w +
                   w2.x * x1.x + w2.y * x1.y + w3.x * x1.z + w3.y * x1.w;
        }
    } else {
        // Match F32's 4-elements-per-lane reduction grouping (uint2 = 4 BF16s) so exact-BF16 F32 router
        // substitution produces bit-identical lane accumulation order while halving DRAM bandwidth.
        constexpr int STEP = NW * WARP_SIZE * 4;
        int c = tid * 4;
        if constexpr (prefetch_w) {
            uint2 raw0 = {};
            if (c < k) {
                raw0 = *reinterpret_cast<const uint2 *>(wr + c);
            }
            ggml_cuda_pdl_sync();
            if (c < k) {
                const nv_bfloat162 * h = reinterpret_cast<const nv_bfloat162 *>(&raw0);
                const float4 xv = *reinterpret_cast<const float4 *>(x + c);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                const float2 w0 = __bfloat1622float2(h[0]);
                const float2 w1 = __bfloat1622float2(h[1]);
#else
                const float2 w0 = make_float2(__bfloat162float(h[0].x), __bfloat162float(h[0].y));
                const float2 w1 = make_float2(__bfloat162float(h[1].x), __bfloat162float(h[1].y));
#endif
                acc += w0.x * xv.x + w0.y * xv.y + w1.x * xv.z + w1.y * xv.w;
                c += STEP;
            }
        } else {
            ggml_cuda_pdl_sync();
        }
        for (; c < k; c += STEP) {
            const uint2 raw = *reinterpret_cast<const uint2 *>(wr + c);
            const nv_bfloat162 * h = reinterpret_cast<const nv_bfloat162 *>(&raw);
            const float4 xv = *reinterpret_cast<const float4 *>(x + c);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            const float2 w0 = __bfloat1622float2(h[0]);
            const float2 w1 = __bfloat1622float2(h[1]);
#else
            const float2 w0 = make_float2(__bfloat162float(h[0].x), __bfloat162float(h[0].y));
            const float2 w1 = make_float2(__bfloat162float(h[1].x), __bfloat162float(h[1].y));
#endif
            acc += w0.x * xv.x + w0.y * xv.y + w1.x * xv.z + w1.y * xv.w;
        }
    }
    acc = warp_reduce_sum(acc);
    __shared__ float s_part[NW];
    if (lane == 0) {
        s_part[warp] = acc;
    }
    __syncthreads();
    if (warp == 0) {
        float total = lane < NW ? s_part[lane] : 0.0f;
#pragma unroll
        for (int off = NW / 2; off >= 1; off >>= 1) {
            total += __shfl_xor_sync(0xffffffffu, total, off, NW);
        }
        if (lane == 0) {
            logits[row] = total;
        }
    }
}

// Single-launch T=1 router GEMV + top-k: identical accumulation order to router_gemv_t1,
// then the last CTA to finish runs topk_moe_select on warp 0, eliminating the separate
// topk_moe_cuda kernel launch.
template <typename T, int n_experts, bool has_bias, int NW, bool prefetch_w>
__launch_bounds__(NW * WARP_SIZE, 1)
static __global__ void router_gemv_t1_topk(const T * w, const float * x,
        float * logits, float * weights, int32_t * ids, const float * bias, unsigned int * ticket_counter,
        const int k, const int64_t s_w, const int n_expert_used, const float clamp_val,
        const float scale_val, const topk_moe_config config) {
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid  = warp * WARP_SIZE + lane;
    const int row  = blockIdx.x;

    float acc = 0.0f;
    const T * wr = w + int64_t(row) * s_w;
    if constexpr (std::is_same_v<T, float>) {
        constexpr int STEP = NW * WARP_SIZE * 4;
        int c = tid * 4;
        if constexpr (prefetch_w) {
            float4 wv0 = {};
            if (c < k) {
                wv0 = *reinterpret_cast<const float4 *>(wr + c);
            }
            ggml_cuda_pdl_sync();
            if (c < k) {
                const float4 xv = *reinterpret_cast<const float4 *>(x + c);
                acc += wv0.x * xv.x + wv0.y * xv.y + wv0.z * xv.z + wv0.w * xv.w;
                c += STEP;
            }
        } else {
            ggml_cuda_pdl_sync();
        }
        for (; c < k; c += STEP) {
            const float4 wv = *reinterpret_cast<const float4 *>(wr + c);
            const float4 xv = *reinterpret_cast<const float4 *>(x + c);
            acc += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
        }
    } else if constexpr (std::is_same_v<T, half>) {
        constexpr int STEP = NW * WARP_SIZE * 8;
        int c = tid * 8;
        if constexpr (prefetch_w) {
            int4 raw0 = {};
            if (c < k) {
                raw0 = *reinterpret_cast<const int4 *>(wr + c);
            }
            ggml_cuda_pdl_sync();
            if (c < k) {
                const half2 * h = reinterpret_cast<const half2 *>(&raw0);
                const float4 x0 = *reinterpret_cast<const float4 *>(x + c);
                const float4 x1 = *reinterpret_cast<const float4 *>(x + c + 4);
                const float2 w0 = __half22float2(h[0]);
                const float2 w1 = __half22float2(h[1]);
                const float2 w2 = __half22float2(h[2]);
                const float2 w3 = __half22float2(h[3]);
                acc += w0.x * x0.x + w0.y * x0.y + w1.x * x0.z + w1.y * x0.w +
                       w2.x * x1.x + w2.y * x1.y + w3.x * x1.z + w3.y * x1.w;
                c += STEP;
            }
        } else {
            ggml_cuda_pdl_sync();
        }
        for (; c < k; c += STEP) {
            const int4 raw = *reinterpret_cast<const int4 *>(wr + c);
            const half2 * h = reinterpret_cast<const half2 *>(&raw);
            const float4 x0 = *reinterpret_cast<const float4 *>(x + c);
            const float4 x1 = *reinterpret_cast<const float4 *>(x + c + 4);
            const float2 w0 = __half22float2(h[0]);
            const float2 w1 = __half22float2(h[1]);
            const float2 w2 = __half22float2(h[2]);
            const float2 w3 = __half22float2(h[3]);
            acc += w0.x * x0.x + w0.y * x0.y + w1.x * x0.z + w1.y * x0.w +
                   w2.x * x1.x + w2.y * x1.y + w3.x * x1.z + w3.y * x1.w;
        }
    } else {
        constexpr int STEP = NW * WARP_SIZE * 4;
        int c = tid * 4;
        if constexpr (prefetch_w) {
            uint2 raw0 = {};
            if (c < k) {
                raw0 = *reinterpret_cast<const uint2 *>(wr + c);
            }
            ggml_cuda_pdl_sync();
            if (c < k) {
                const nv_bfloat162 * h = reinterpret_cast<const nv_bfloat162 *>(&raw0);
                const float4 xv = *reinterpret_cast<const float4 *>(x + c);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                const float2 w0 = __bfloat1622float2(h[0]);
                const float2 w1 = __bfloat1622float2(h[1]);
#else
                const float2 w0 = make_float2(__bfloat162float(h[0].x), __bfloat162float(h[0].y));
                const float2 w1 = make_float2(__bfloat162float(h[1].x), __bfloat162float(h[1].y));
#endif
                acc += w0.x * xv.x + w0.y * xv.y + w1.x * xv.z + w1.y * xv.w;
                c += STEP;
            }
        } else {
            ggml_cuda_pdl_sync();
        }
        for (; c < k; c += STEP) {
            const uint2 raw = *reinterpret_cast<const uint2 *>(wr + c);
            const nv_bfloat162 * h = reinterpret_cast<const nv_bfloat162 *>(&raw);
            const float4 xv = *reinterpret_cast<const float4 *>(x + c);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            const float2 w0 = __bfloat1622float2(h[0]);
            const float2 w1 = __bfloat1622float2(h[1]);
#else
            const float2 w0 = make_float2(__bfloat162float(h[0].x), __bfloat162float(h[0].y));
            const float2 w1 = make_float2(__bfloat162float(h[1].x), __bfloat162float(h[1].y));
#endif
            acc += w0.x * xv.x + w0.y * xv.y + w1.x * xv.z + w1.y * xv.w;
        }
    }
    acc = warp_reduce_sum(acc);
    __shared__ float s_part[NW];
    if (lane == 0) {
        s_part[warp] = acc;
    }
    __syncthreads();
    if (warp == 0) {
        float total = lane < NW ? s_part[lane] : 0.0f;
#pragma unroll
        for (int off = NW / 2; off >= 1; off >>= 1) {
            total += __shfl_xor_sync(0xffffffffu, total, off, NW);
        }
        if (lane == 0) {
            logits[row] = total;
        }
    }

    if (ggml_cuda_block_ticket(ticket_counter) != gridDim.x - 1) {
        return;
    }

    ggml_cuda_pdl_lc();

    if (warp != 0) {
        return;
    }
    float wt[topk_moe_experts_per_thread(n_experts)];
#pragma unroll
    for (int i = 0; i < n_experts; i += WARP_SIZE) {
        const int expert  = i + lane;
        wt[i / WARP_SIZE] = (n_experts % WARP_SIZE == 0 || expert < n_experts) ?
            __ldcg(logits + expert) : -INFINITY;
    }
    topk_moe_select<n_experts, has_bias>(wt, weights, ids, bias, true, n_expert_used, clamp_val, scale_val, config, lane);
}

static __device__ __forceinline__ int4 router_load_bf16_cg(const nv_bfloat16 * p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    uint32_t v0, v1, v2, v3;
    asm volatile("ld.global.cg.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v0), "=r"(v1), "=r"(v2), "=r"(v3) : "l"(p));
    return make_int4((int) v0, (int) v1, (int) v2, (int) v3);
#else
    return *reinterpret_cast<const int4 *>(p);
#endif
}

static __device__ __forceinline__ float router_dot8_bf16(const int4 & raw, const float * x) {
    const nv_bfloat162 * h = reinterpret_cast<const nv_bfloat162 *>(&raw);
    const float4 x0 = *reinterpret_cast<const float4 *>(x);
    const float4 x1 = *reinterpret_cast<const float4 *>(x + 4);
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
    return w0.x * x0.x + w0.y * x0.y + w1.x * x0.z + w1.y * x0.w +
           w2.x * x1.x + w2.y * x1.y + w3.x * x1.z + w3.y * x1.w;
}

// 2-row-per-CTA BF16 router GEMV + fused top-k (T=1): fits 256 experts in 128 CTAs (1 wave on Blackwell),
// uses 16B L2::256B loads and prefetches up to 2048 BF16 elements per row before ggml_cuda_pdl_sync().
static __device__ __forceinline__ uint64_t router_score_id_key(float v, int expert) {
    uint32_t u = (v == 0.0f) ? 0u : __float_as_uint(v);
    uint32_t ord = u ^ ((u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u);
    return ((uint64_t) ord << 32) | (uint32_t) (0xFFFFFFFFu - (uint32_t) expert);
}

static __device__ __forceinline__ float router_score_from_key(uint64_t key) {
    uint32_t ord = (uint32_t) (key >> 32);
    uint32_t u = ord ^ ((ord & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu);
    return __uint_as_float(u);
}

template <int n_experts, bool has_bias, bool prefetch_w>
__launch_bounds__(8 * WARP_SIZE, 1)
static __global__ void router_gemv_t1_topk_bf16_r2(const nv_bfloat16 * w, const float * x,
        float * logits, float * weights, int32_t * ids, const float * bias, unsigned int * ticket_counter,
        const int k, const int64_t s_w, const int n_expert_used, const float clamp_val,
        const float scale_val, const topk_moe_config config) {
    const int lane     = threadIdx.x;
    const int warp     = threadIdx.y;
    const int sub_row  = warp >> 2;
    const int sub_warp = warp & 3;
    const int tid4     = sub_warp * WARP_SIZE + lane;
    const int row      = blockIdx.x * 2 + sub_row;

    constexpr int STEP = 4 * WARP_SIZE * 8;
    const nv_bfloat16 * wr = w + int64_t(row) * s_w;
    int c = tid4 * 8;
    float acc = 0.0f;

    if constexpr (prefetch_w) {
        int4 raw0 = {}, raw1 = {};
        if (c < k) {
            raw0 = router_load_bf16_cg(wr + c);
        }
        if (c + STEP < k) {
            raw1 = router_load_bf16_cg(wr + c + STEP);
        }
        ggml_cuda_pdl_sync();
        if (c < k) {
            acc += router_dot8_bf16(raw0, x + c);
        }
        if (c + STEP < k) {
            acc += router_dot8_bf16(raw1, x + c + STEP);
        }
        c += 2 * STEP;
    } else {
        ggml_cuda_pdl_sync();
    }

    for (; c < k; c += STEP) {
        const int4 raw = router_load_bf16_cg(wr + c);
        acc += router_dot8_bf16(raw, x + c);
    }

    acc = warp_reduce_sum(acc);
    __shared__ float s_part[2][4];
    if (lane == 0) {
        s_part[sub_row][sub_warp] = acc;
    }
    __syncthreads();
    if (sub_warp == 0) {
        float total = lane < 4 ? s_part[sub_row][lane] : 0.0f;
#pragma unroll
        for (int off = 2; off >= 1; off >>= 1) {
            total += __shfl_xor_sync(0xffffffffu, total, off, 4);
        }
        if (lane == 0) {
            logits[row] = total;
        }
    }

    if (ggml_cuda_block_ticket(ticket_counter) != gridDim.x - 1) {
        return;
    }

    ggml_cuda_pdl_lc();

    if (warp != 0) {
        return;
    }
    float wt[topk_moe_experts_per_thread(n_experts)];
#pragma unroll
    for (int i = 0; i < n_experts; i += WARP_SIZE) {
        const int expert  = i + lane;
        wt[i / WARP_SIZE] = (n_experts % WARP_SIZE == 0 || expert < n_experts) ?
            __ldcg(logits + expert) : -INFINITY;
    }
    if constexpr (n_experts == 256 && !has_bias) {
        if (n_expert_used == 8 && config.with_norm &&
                !config.use_sigmoid && !config.use_sqrt_softplus && !config.delayed_softmax &&
                config.norm_bias == 0.0f && clamp_val <= 0.015625f) {
            uint64_t keys[8];
            uint64_t my_best = 0ull;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint64_t ky = router_score_id_key(wt[i], lane + i * 32);
                keys[i] = ky;
                if (ky > my_best) { my_best = ky; }
            }
            int   sel_e[8];
            float sel_v[8];
#pragma unroll
            for (int k_i = 0; k_i < 8; ++k_i) {
                uint64_t win = my_best;
#pragma unroll
                for (int off = 16; off >= 1; off >>= 1) {
                    const uint64_t other = __shfl_xor_sync(0xFFFFFFFFu, win, off);
                    if (other > win) { win = other; }
                }
                sel_e[k_i] = (int) (0xFFFFFFFFu - (uint32_t) (win & 0xFFFFFFFFull));
                sel_v[k_i] = router_score_from_key(win);
                if (my_best == win) {
                    uint64_t nxt = 0ull;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        if (keys[i] == win) {
                            keys[i] = 0ull;
                        } else if (keys[i] > nxt) {
                            nxt = keys[i];
                        }
                    }
                    my_best = nxt;
                }
            }
            if (lane < 8) {
                const float ex = expf(sel_v[lane] - sel_v[0]);
                float esum = ex;
                esum += __shfl_xor_sync(0x000000FFu, esum, 4);
                esum += __shfl_xor_sync(0x000000FFu, esum, 2);
                esum += __shfl_xor_sync(0x000000FFu, esum, 1);
                const float inv_sum = 1.0f / fmaxf(esum, clamp_val);
                weights[lane] = ex * inv_sum * scale_val;
                ids[lane]     = sel_e[lane];
            }
            return;
        }
    }
    topk_moe_select<n_experts, has_bias>(wt, weights, ids, bias, true, n_expert_used, clamp_val, scale_val, config, lane);
}

static __device__ __forceinline__ int4 router_load_bf16_cs(const nv_bfloat16 * p) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t v0, v1, v2, v3;
    asm("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v0), "=r"(v1), "=r"(v2), "=r"(v3) : "l"(p));
    return make_int4((int) v0, (int) v1, (int) v2, (int) v3);
#else
    return *reinterpret_cast<const int4 *>(p);
#endif
}

// Single-wave Ampere-tuned BF16 router GEMV + fused top-k (T=1):
// Packs RPB (4 or 8) experts per 8-warp CTA so 256 experts fit in 64 (or 32) CTAs (<= 1 wave on
// 82-SM Ampere), loads x once per RPB rows, issues RPB non-volatile streaming weight loads in
// flight simultaneously, and cuts global ticket_counter atomic contention by 2x-4x.
template <int n_experts, bool has_bias, int RPB>
__launch_bounds__(8 * WARP_SIZE, 2)
static __global__ void router_gemv_t1_topk_bf16_rn(const nv_bfloat16 * __restrict__ w, const float * __restrict__ x,
        float * __restrict__ logits, float * __restrict__ weights, int32_t * __restrict__ ids,
        const float * __restrict__ bias, unsigned int * ticket_counter,
        const int k, const int64_t s_w, const int n_expert_used, const float clamp_val,
        const float scale_val, const topk_moe_config config,
        block_q8_1 * __restrict__ out_q8_swiz) {
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid  = warp * WARP_SIZE + lane; // 0..255
    const int row0 = blockIdx.x * RPB;

    constexpr int STEP = 8 * WARP_SIZE * 8; // 2048 elements per pass across all 256 threads
    float acc[RPB] = {};

    ggml_cuda_pdl_sync();
    for (int c = tid * 8; c < k; c += STEP) {
        const float4 x0 = *reinterpret_cast<const float4 *>(x + c);
        const float4 x1 = *reinterpret_cast<const float4 *>(x + c + 4);
        int4 raws[RPB];
#pragma unroll
        for (int ri = 0; ri < RPB; ++ri) {
            raws[ri] = router_load_bf16_cs(w + int64_t(row0 + ri) * s_w + c);
        }
#pragma unroll
        for (int ri = 0; ri < RPB; ++ri) {
            const nv_bfloat162 * h = reinterpret_cast<const nv_bfloat162 *>(&raws[ri]);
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
            acc[ri] += w0.x * x0.x + w0.y * x0.y + w1.x * x0.z + w1.y * x0.w +
                       w2.x * x1.x + w2.y * x1.y + w3.x * x1.z + w3.y * x1.w;
        }
    }

    __shared__ float s_part[RPB][8];
#pragma unroll
    for (int ri = 0; ri < RPB; ++ri) {
        const float s = warp_reduce_sum(acc[ri]);
        if (lane == 0) {
            s_part[ri][warp] = s;
        }
    }
    __syncthreads();

    if (warp < RPB) {
        float total = lane < 8 ? s_part[warp][lane] : 0.0f;
#pragma unroll
        for (int off = 4; off >= 1; off >>= 1) {
            total += __shfl_xor_sync(0xffffffffu, total, off, 8);
        }
        if (lane == 0) {
            logits[row0 + warp] = total;
        }
    } else if (out_q8_swiz != nullptr && warp == 4) {
        const int ib = (int) blockIdx.x;
        const float xi = x[ib * 32 + lane];
        float amax = warp_reduce_max<32>(fabsf(xi));
        float sum  = warp_reduce_sum<32>(xi);
        const float d = amax / 127.0f;
        const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);
        out_q8_swiz[ib].qs[2 * (lane & 15) + (lane >> 4)] = q;
        if (lane == 0) {
            out_q8_swiz[ib].ds = make_half2(d, sum);
        }
    }

    if (ggml_cuda_block_ticket(ticket_counter) != gridDim.x - 1) {
        return;
    }

    ggml_cuda_pdl_lc();

    if (warp != 0) {
        return;
    }
    float wt[topk_moe_experts_per_thread(n_experts)];
#pragma unroll
    for (int i = 0; i < n_experts; i += WARP_SIZE) {
        const int expert  = i + lane;
        wt[i / WARP_SIZE] = (n_experts % WARP_SIZE == 0 || expert < n_experts) ?
            __ldcg(logits + expert) : -INFINITY;
    }
    if constexpr (n_experts == 256 && !has_bias) {
        if (n_expert_used == 8 && config.with_norm &&
                !config.use_sigmoid && !config.use_sqrt_softplus && !config.delayed_softmax &&
                config.norm_bias == 0.0f && clamp_val <= 0.015625f) {
            uint64_t keys[8];
            uint64_t my_best = 0ull;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint64_t ky = router_score_id_key(wt[i], lane + i * 32);
                keys[i] = ky;
                if (ky > my_best) { my_best = ky; }
            }
            int   sel_e[8];
            float sel_v[8];
#pragma unroll
            for (int k_i = 0; k_i < 8; ++k_i) {
                uint64_t win = my_best;
#pragma unroll
                for (int off = 16; off >= 1; off >>= 1) {
                    const uint64_t other = __shfl_xor_sync(0xFFFFFFFFu, win, off);
                    if (other > win) { win = other; }
                }
                sel_e[k_i] = (int) (0xFFFFFFFFu - (uint32_t) (win & 0xFFFFFFFFull));
                sel_v[k_i] = router_score_from_key(win);
                if (my_best == win) {
                    uint64_t nxt = 0ull;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        if (keys[i] == win) {
                            keys[i] = 0ull;
                        } else if (keys[i] > nxt) {
                            nxt = keys[i];
                        }
                    }
                    my_best = nxt;
                }
            }
            if (lane < 8) {
                const float ex = expf(sel_v[lane] - sel_v[0]);
                float esum = ex;
                esum += __shfl_xor_sync(0x000000FFu, esum, 4);
                esum += __shfl_xor_sync(0x000000FFu, esum, 2);
                esum += __shfl_xor_sync(0x000000FFu, esum, 1);
                const float inv_sum = 1.0f / fmaxf(esum, clamp_val);
                weights[lane] = ex * inv_sum * scale_val;
                ids[lane]     = sel_e[lane];
            }
            return;
        }
    }
    topk_moe_select<n_experts, has_bias>(wt, weights, ids, bias, true, n_expert_used, clamp_val, scale_val, config, lane);
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// High-occupancy T == 1 BF16 router GEMV + cooperative 4-warp top-k for 512 experts with sigmoid + bias:
// 128 threads (4 warps), RPB = 2 (256 CTAs), STEP = 1024 (3 full passes for k = 3072, zero idle threads).
// Stores logits/selection scores in shared memory inside the last-block tail only, keeping registers ~36
// instead of ~142 so GEMV runs at full SM occupancy.
__launch_bounds__(128, 8)
static __global__ void router_gemv_t1_topk512_bf16_sigmoid_bias(
        const nv_bfloat16 * __restrict__ w,
        const float * __restrict__ x,
        float * __restrict__ logits,
        float * __restrict__ weights,
        int32_t * __restrict__ ids,
        const float * __restrict__ bias,
        unsigned int * ticket_counter,
        const int k,
        const int64_t s_w,
        const int n_expert_used,
        const float clamp_val,
        const float scale_val,
        const float norm_bias) {
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid  = warp * WARP_SIZE + lane; // 0..127
    const int row0 = blockIdx.x * 2;

    constexpr int STEP = 128 * 8; // 1024 elements per pass
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    const nv_bfloat16 * w0_p = w + int64_t(row0 + 0) * s_w;
    const nv_bfloat16 * w1_p = w + int64_t(row0 + 1) * s_w;

    ggml_cuda_pdl_sync();
    for (int c = tid * 8; c < k; c += STEP) {
        const float4 x0 = *reinterpret_cast<const float4 *>(x + c);
        const float4 x1 = *reinterpret_cast<const float4 *>(x + c + 4);
        const int4 r0 = router_load_bf16_cs(w0_p + c);
        const int4 r1 = router_load_bf16_cs(w1_p + c);
        const nv_bfloat162 * h0 = reinterpret_cast<const nv_bfloat162 *>(&r0);
        const nv_bfloat162 * h1 = reinterpret_cast<const nv_bfloat162 *>(&r1);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        const float2 a0 = __bfloat1622float2(h0[0]), a1 = __bfloat1622float2(h0[1]);
        const float2 a2 = __bfloat1622float2(h0[2]), a3 = __bfloat1622float2(h0[3]);
        const float2 b0 = __bfloat1622float2(h1[0]), b1 = __bfloat1622float2(h1[1]);
        const float2 b2 = __bfloat1622float2(h1[2]), b3 = __bfloat1622float2(h1[3]);
#else
        const float2 a0 = make_float2(__bfloat162float(h0[0].x), __bfloat162float(h0[0].y));
        const float2 a1 = make_float2(__bfloat162float(h0[1].x), __bfloat162float(h0[1].y));
        const float2 a2 = make_float2(__bfloat162float(h0[2].x), __bfloat162float(h0[2].y));
        const float2 a3 = make_float2(__bfloat162float(h0[3].x), __bfloat162float(h0[3].y));
        const float2 b0 = make_float2(__bfloat162float(h1[0].x), __bfloat162float(h1[0].y));
        const float2 b1 = make_float2(__bfloat162float(h1[1].x), __bfloat162float(h1[1].y));
        const float2 b2 = make_float2(__bfloat162float(h1[2].x), __bfloat162float(h1[2].y));
        const float2 b3 = make_float2(__bfloat162float(h1[3].x), __bfloat162float(h1[3].y));
#endif
        acc0 += a0.x * x0.x + a0.y * x0.y + a1.x * x0.z + a1.y * x0.w +
                a2.x * x1.x + a2.y * x1.y + a3.x * x1.z + a3.y * x1.w;
        acc1 += b0.x * x0.x + b0.y * x0.y + b1.x * x0.z + b1.y * x0.w +
                b2.x * x1.x + b2.y * x1.y + b3.x * x1.z + b3.y * x1.w;
    }

    __shared__ float sh_part[2][4];
    const float s0 = warp_reduce_sum(acc0);
    const float s1 = warp_reduce_sum(acc1);
    if (lane == 0) {
        sh_part[0][warp] = s0;
        sh_part[1][warp] = s1;
    }
    __syncthreads();
    if (warp < 2) {
        float tot = lane < 4 ? sh_part[warp][lane] : 0.0f;
        tot += __shfl_xor_sync(0xffffffffu, tot, 2, 4);
        tot += __shfl_xor_sync(0xffffffffu, tot, 1, 4);
        if (lane == 0) {
            logits[row0 + warp] = tot;
        }
    }

    if (ggml_cuda_block_ticket(ticket_counter) != gridDim.x - 1) {
        return;
    }

    ggml_cuda_pdl_lc();

    // Cooperative 4-warp (128-thread) top-k over 512 experts (4 experts per thread).
    __shared__ float sh_wt[512];
    __shared__ float sh_best_s[4];
    __shared__ int   sh_best_e[4];
    __shared__ float sh_out_w[32];

    float my_sel[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int e = tid + j * 128;
        float v = 1.0f / (1.0f + expf(-__ldcg(logits + e)));
        if (__isnanf(v)) {
            v = -FLT_MAX;
        }
        sh_wt[e] = v;
        my_sel[j] = v + bias[e];
    }
    __syncthreads();

    for (int ki = 0; ki < n_expert_used; ++ki) {
        float best_s = my_sel[0];
        int   best_e = tid;
#pragma unroll
        for (int j = 1; j < 4; ++j) {
            const int e = tid + j * 128;
            if (my_sel[j] > best_s) {
                best_s = my_sel[j];
                best_e = e;
            }
        }
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            const float os = __shfl_xor_sync(0xffffffffu, best_s, mask);
            const int   oe = __shfl_xor_sync(0xffffffffu, best_e, mask);
            if (os > best_s || (os == best_s && oe < best_e)) {
                best_s = os;
                best_e = oe;
            }
        }
        if (lane == 0) {
            sh_best_s[warp] = best_s;
            sh_best_e[warp] = best_e;
        }
        __syncthreads();

        float win_s = sh_best_s[0];
        int   win_e = sh_best_e[0];
#pragma unroll
        for (int w_i = 1; w_i < 4; ++w_i) {
            const float ws = sh_best_s[w_i];
            const int   we = sh_best_e[w_i];
            if (ws > win_s || (ws == win_s && we < win_e)) {
                win_s = ws;
                win_e = we;
            }
        }
        if ((win_e & 127) == tid) {
            my_sel[win_e >> 7] = -INFINITY;
        }
        if (tid == 0) {
            ids[ki]      = win_e;
            sh_out_w[ki] = sh_wt[win_e];
        }
    }
    __syncthreads();
    if (tid < n_expert_used) {
        float s = 0.0f;
        for (int ki = 0; ki < n_expert_used; ++ki) {
            s += sh_out_w[ki];
        }
        const float inv_sum = 1.0f / (fmaxf(s, clamp_val) + norm_bias);
        weights[tid] = sh_out_w[tid] * inv_sum * scale_val;
    }
}
#endif

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// Single-wave Ampere-tuned BF16 router GEMV + fused top-k for speculative verify (T = 2..4, 64 CTAs on 82 SMs):
// Loads 4 BF16 expert rows ONCE across all nt tokens, piggybacks swizzled IQ4_XS q8_1 quantization onto idle
// warps 4..4+nt-1, runs parallel per-token top-k in warps 0..nt-1 on the last block, and fuses 32-lane bitonic
// expert grouping into out_grp_tbl (eliminating both quantize_q8_1 and moe_group_ids_kernel on stream 0).
template <int n_experts, bool has_bias, int RPB, int nt>
__launch_bounds__(8 * WARP_SIZE, 2)
static __global__ void router_gemv_multi_topk_bf16_rn(
        const nv_bfloat16 * __restrict__ w, const float * __restrict__ x,
        float * __restrict__ logits, float * __restrict__ weights, int32_t * __restrict__ ids,
        const float * __restrict__ bias, unsigned int * ticket_counter,
        const int k, const int64_t s_w, const int64_t s_x, const int n_expert_used,
        const float clamp_val, const float scale_val, const topk_moe_config config,
        block_q8_1 * __restrict__ out_q8_swiz, moe_group_table * __restrict__ out_grp_tbl) {
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid  = warp * WARP_SIZE + lane; // 0..255
    const int row0 = blockIdx.x * RPB;

    constexpr int STEP = 8 * WARP_SIZE * 8; // 2048 elements per pass across all 256 threads
    float acc[nt][RPB] = {};

    ggml_cuda_pdl_sync();
    for (int c = tid * 8; c < k; c += STEP) {
        int4 raws[RPB];
#pragma unroll
        for (int ri = 0; ri < RPB; ++ri) {
            raws[ri] = router_load_bf16_cs(w + int64_t(row0 + ri) * s_w + c);
        }
        float4 x0[nt], x1[nt];
#pragma unroll
        for (int t = 0; t < nt; ++t) {
            x0[t] = *reinterpret_cast<const float4 *>(x + (int64_t) t * s_x + c);
            x1[t] = *reinterpret_cast<const float4 *>(x + (int64_t) t * s_x + c + 4);
        }
#pragma unroll
        for (int ri = 0; ri < RPB; ++ri) {
            const nv_bfloat162 * h = reinterpret_cast<const nv_bfloat162 *>(&raws[ri]);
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
#pragma unroll
            for (int t = 0; t < nt; ++t) {
                acc[t][ri] += w0.x * x0[t].x + w0.y * x0[t].y + w1.x * x0[t].z + w1.y * x0[t].w +
                              w2.x * x1[t].x + w2.y * x1[t].y + w3.x * x1[t].z + w3.y * x1[t].w;
            }
        }
    }

    __shared__ float s_part[nt][RPB][8];
#pragma unroll
    for (int t = 0; t < nt; ++t) {
#pragma unroll
        for (int ri = 0; ri < RPB; ++ri) {
            const float s = warp_reduce_sum(acc[t][ri]);
            if (lane == 0) {
                s_part[t][ri][warp] = s;
            }
        }
    }
    __syncthreads();

    if (warp < RPB) {
#pragma unroll
        for (int t = 0; t < nt; ++t) {
            float total = lane < 8 ? s_part[t][warp][lane] : 0.0f;
#pragma unroll
            for (int off = 4; off >= 1; off >>= 1) {
                total += __shfl_xor_sync(0xffffffffu, total, off, 8);
            }
            if (lane == 0) {
                logits[t * n_experts + row0 + warp] = total;
            }
        }
    } else if (out_q8_swiz != nullptr && warp < RPB + nt) {
        const int t  = warp - RPB;
        const int ib = (int) blockIdx.x; // 0..63
        const float xi = x[(int64_t) t * s_x + ib * 32 + lane];
        float amax = warp_reduce_max<32>(fabsf(xi));
        float sum  = warp_reduce_sum<32>(xi);
        const float d = amax / 127.0f;
        const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);
        block_q8_1 * dst_b = out_q8_swiz + t * 64 + ib;
        dst_b->qs[2 * (lane & 15) + (lane >> 4)] = q;
        if (lane == 0) {
            dst_b->ds = make_half2(d, sum);
        }
    }

    if (ggml_cuda_block_ticket(ticket_counter) != gridDim.x - 1) {
        return;
    }

    ggml_cuda_pdl_lc();

    if (warp < nt) {
        const int t = warp;
        float wt[topk_moe_experts_per_thread(n_experts)];
#pragma unroll
        for (int i = 0; i < n_experts; i += WARP_SIZE) {
            const int expert  = i + lane;
            wt[i / WARP_SIZE] = (n_experts % WARP_SIZE == 0 || expert < n_experts) ?
                __ldcg(logits + t * n_experts + expert) : -INFINITY;
        }
        float   * w_tok   = weights + (int64_t) t * n_expert_used;
        int32_t * ids_tok = ids     + (int64_t) t * n_experts;
        if constexpr (n_experts == 256 && !has_bias) {
            if (n_expert_used == 8 && config.with_norm &&
                    !config.use_sigmoid && !config.use_sqrt_softplus && !config.delayed_softmax &&
                    config.norm_bias == 0.0f && clamp_val <= 0.015625f) {
                uint64_t keys[8];
                uint64_t my_best = 0ull;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint64_t ky = router_score_id_key(wt[i], lane + i * 32);
                    keys[i] = ky;
                    if (ky > my_best) { my_best = ky; }
                }
                int   sel_e[8];
                float sel_v[8];
#pragma unroll
                for (int k_i = 0; k_i < 8; ++k_i) {
                    uint64_t win = my_best;
#pragma unroll
                    for (int off = 16; off >= 1; off >>= 1) {
                        const uint64_t other = __shfl_xor_sync(0xFFFFFFFFu, win, off);
                        if (other > win) { win = other; }
                    }
                    sel_e[k_i] = (int) (0xFFFFFFFFu - (uint32_t) (win & 0xFFFFFFFFull));
                    sel_v[k_i] = router_score_from_key(win);
                    if (my_best == win) {
                        uint64_t nxt = 0ull;
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            if (keys[i] == win) {
                                keys[i] = 0ull;
                            } else if (keys[i] > nxt) {
                                nxt = keys[i];
                            }
                        }
                        my_best = nxt;
                    }
                }
                if (lane < 8) {
                    const float ex = expf(sel_v[lane] - sel_v[0]);
                    float esum = ex;
                    esum += __shfl_xor_sync(0x000000FFu, esum, 4);
                    esum += __shfl_xor_sync(0x000000FFu, esum, 2);
                    esum += __shfl_xor_sync(0x000000FFu, esum, 1);
                    const float inv_sum = 1.0f / fmaxf(esum, clamp_val);
                    w_tok[lane]   = ex * inv_sum * scale_val;
                    ids_tok[lane] = sel_e[lane];
                }
            } else {
                topk_moe_select<n_experts, has_bias>(wt, w_tok, ids_tok, bias, true, n_expert_used, clamp_val, scale_val, config, lane);
            }
        } else {
            topk_moe_select<n_experts, has_bias>(wt, w_tok, ids_tok, bias, true, n_expert_used, clamp_val, scale_val, config, lane);
        }
    }

    if (out_grp_tbl == nullptr) {
        return;
    }
    __syncthreads();
    if (warp != 0) {
        return;
    }

    // Fused 32-lane bitonic sort & grouping of <= 64 (tok, slot) pairs into out_grp_tbl.
    const int N = n_expert_used * nt;
    if (N <= 32) {
        uint64_t key = 0xFFFFFFFFFFFFull;
        if (lane < N) {
            const int tok  = lane / n_expert_used;
            const int slot = lane - tok * n_expert_used;
            const uint32_t exp = (uint32_t) ids[(int64_t) tok * n_experts + slot];
            key = ((uint64_t) exp << 16) | (uint64_t) ((tok << 8) | slot);
        }
#pragma unroll
        for (int kk = 2; kk <= 32; kk <<= 1) {
            const bool asc = (lane & kk) == 0;
#pragma unroll
            for (int jj = kk >> 1; jj > 0; jj >>= 1) {
                const uint64_t other = __shfl_xor_sync(0xffffffffu, key, jj);
                const bool take_min  = (asc == ((lane & jj) == 0));
                key = take_min ? (key < other ? key : other) : (key > other ? key : other);
            }
        }
        const int32_t  my_exp   = (int32_t) (key >> 16);
        const uint16_t my_ts    = (uint16_t) (key & 0xFFFFu);
        const int32_t  prev_exp = __shfl_up_sync(0xffffffffu, my_exp, 1);
        const int32_t  fwd8_exp = __shfl_down_sync(0xffffffffu, my_exp, 8);
        const bool is_head = (lane < N) && (lane == 0 || my_exp != prev_exp);
        const uint32_t head_mask = __ballot_sync(0xffffffffu, is_head);
        if (lane < N) {
            out_grp_tbl->pair_tok[lane]  = (int32_t) (my_ts >> 8);
            out_grp_tbl->pair_slot[lane] = (int32_t) (my_ts & 0xFF);
        }
        if (!__any_sync(0xffffffffu, lane + 8 < N && my_exp == fwd8_exp)) {
            if (is_head) {
                const int g = __popc(head_mask & ((1u << lane) - 1u));
                out_grp_tbl->expert_id[g] = my_exp;
                out_grp_tbl->group_off[g] = lane;
            }
            if (lane == 0) {
                const int ng = __popc(head_mask);
                out_grp_tbl->group_off[ng] = N;
                out_grp_tbl->n_groups = ng;
            }
            return;
        }
    }
    __shared__ int32_t  s_exp[64];
    __shared__ uint16_t s_ts[64];
    for (int idx = lane; idx < 64; idx += 32) {
        if (idx < N) {
            const int tok  = idx / n_expert_used;
            const int slot = idx - tok * n_expert_used;
            s_exp[idx] = ids[(int64_t) tok * n_experts + slot];
            s_ts[idx]  = (uint16_t) ((tok << 8) | slot);
        } else {
            s_exp[idx] = INT32_MAX;
            s_ts[idx]  = 0xFFFFu;
        }
    }
    __syncwarp();
    for (int kk = 2; kk <= 64; kk <<= 1) {
        for (int jj = kk >> 1; jj > 0; jj >>= 1) {
            const int mask = jj - 1;
            const int i    = ((lane & ~mask) << 1) | (lane & mask);
            const int ixj  = i | jj;
            const bool asc = (i & kk) == 0;
            const int32_t  ei = s_exp[i];
            const int32_t  ej = s_exp[ixj];
            const uint16_t ti = s_ts[i];
            const uint16_t tj = s_ts[ixj];
            const bool do_swap = asc ? (ei > ej || (ei == ej && ti > tj))
                                     : (ei < ej || (ei == ej && ti < tj));
            if (do_swap) {
                s_exp[i] = ej; s_exp[ixj] = ei;
                s_ts[i]  = tj; s_ts[ixj]  = ti;
            }
            __syncwarp();
        }
    }
    const bool h0 = (lane < N) && (lane == 0 || s_exp[lane] != s_exp[lane - 1]);
    const bool h1 = (lane + 32 < N) && (s_exp[lane + 32] != s_exp[lane + 31]);
    const uint32_t head_lo = __ballot_sync(0xffffffffu, h0);
    const uint32_t head_hi = __ballot_sync(0xffffffffu, h1);
    const int n_lo = __popc(head_lo);
    const int n_hi = __popc(head_hi);
    for (int idx = lane; idx < N; idx += 32) {
        out_grp_tbl->pair_tok[idx]  = (int32_t) (s_ts[idx] >> 8);
        out_grp_tbl->pair_slot[idx] = (int32_t) (s_ts[idx] & 0xFF);
    }
    const bool any_long = __any_sync(0xffffffffu,
        (lane + 8 < N && s_exp[lane] == s_exp[lane + 8]) ||
        (lane + 40 < N && s_exp[lane + 32] == s_exp[lane + 40]));
    if (!any_long) {
        if ((head_lo >> lane) & 1u) {
            const int g = __popc(head_lo & ((1u << lane) - 1u));
            out_grp_tbl->expert_id[g] = s_exp[lane];
            out_grp_tbl->group_off[g] = lane;
        }
        if ((head_hi >> lane) & 1u) {
            const int g = n_lo + __popc(head_hi & ((1u << lane) - 1u));
            out_grp_tbl->expert_id[g] = s_exp[lane + 32];
            out_grp_tbl->group_off[g] = lane + 32;
        }
        if (lane == 0) {
            const int ng = n_lo + n_hi;
            out_grp_tbl->group_off[ng] = N;
            out_grp_tbl->n_groups = ng;
        }
    } else if (lane == 0) {
        int ng = 0, p = 0;
        while (p < N) {
            const int32_t exp = s_exp[p];
            int q = p + 1;
            while (q < N && s_exp[q] == exp && (q - p) < 8) { ++q; }
            out_grp_tbl->expert_id[ng] = exp;
            out_grp_tbl->group_off[ng] = p;
            ++ng;
            p = q;
        }
        out_grp_tbl->group_off[ng] = N;
        out_grp_tbl->n_groups = ng;
    }
}
#endif

static __device__ __forceinline__ unsigned int router_block_ticket(unsigned int * counter, unsigned int n_blocks) {
    __shared__ unsigned int ticket;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0) {
        ticket = atomicInc(counter, n_blocks - 1U);
    }
    __syncthreads();
    return ticket;
}

// Ampere (sm_80..86) zero-SMEM Tensor-Core BF16 MMA router + fused top-k for speculative verify (ncols = 2..8):
// 16 experts per CTA x KS K-splits -> 64 CTAs (1 single wave on 82 SMs), loads X directly from L1/L2 into
// registers as BF16 with zero K-loop SMEM / barriers, uses mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32,
// and optionally piggybacks x F32->F16 conversion + shared-expert sigmoid gate onto idle SMs (CTAs >= n_router_ctas).
template <int n_experts, bool has_bias, int ncols, int M_TILE = 16>
__launch_bounds__(8 * WARP_SIZE, 2)
static __global__ void router_gemv_multi_topk_bf16_mma(
        const nv_bfloat16 * __restrict__ w,
        const float       * __restrict__ x,
        float             * __restrict__ partials,
        float             * __restrict__ logits,
        float             * __restrict__ weights,
        int32_t           * __restrict__ ids,
        const float       * __restrict__ bias,
        unsigned int      *              ticket_counter,
        const int k, const int k_per_cta, const int ks_count, const int n_router_ctas,
        const int64_t s_w, const int64_t s_x, const int n_expert_used, const float clamp_val,
        const float scale_val, const topk_moe_config config,
        half              * __restrict__ piggy_x_f16,
        const void        * __restrict__ shexp_gate_w,
        float             * __restrict__ piggy_shgate,
        const bool                       shexp_bf16) {
#ifdef AMPERE_MMA_AVAILABLE
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid  = warp * WARP_SIZE + lane;

    if ((int) blockIdx.x >= n_router_ctas) {
        const int tok = (int) blockIdx.x - n_router_ctas;
        if (tok >= ncols || piggy_x_f16 == nullptr) {
            return;
        }
        const float * x_row = x + (int64_t) tok * s_x;
        half        * xh    = piggy_x_f16 + (int64_t) tok * k;
        const int n4_k      = k >> 2;
        const float4 * x4   = reinterpret_cast<const float4 *>(x_row);
        uint2        * xh4  = reinterpret_cast<uint2 *>(xh);
        float sh_sum = 0.0f;
        const bool do_sh = (shexp_gate_w != nullptr && piggy_shgate != nullptr);
        const uint2  * sw_bf16 = (do_sh && shexp_bf16)  ? reinterpret_cast<const uint2 *>(shexp_gate_w)  : nullptr;
        const float4 * sw_f32  = (do_sh && !shexp_bf16) ? reinterpret_cast<const float4 *>(shexp_gate_w) : nullptr;
        for (int c4 = tid; c4 < n4_k; c4 += 256) {
            const float4 fv = x4[c4];
            const __half2 h0 = __float22half2_rn(make_float2(fv.x, fv.y));
            const __half2 h1 = __float22half2_rn(make_float2(fv.z, fv.w));
            uint2 u;
            u.x = *reinterpret_cast<const uint32_t *>(&h0);
            u.y = *reinterpret_cast<const uint32_t *>(&h1);
            xh4[c4] = u;
            if (sw_bf16 != nullptr) {
                const uint2  wu = sw_bf16[c4];
                const float2 w0 = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162 *>(&wu.x));
                const float2 w1 = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162 *>(&wu.y));
                sh_sum = fmaf(w0.x, fv.x, sh_sum);
                sh_sum = fmaf(w0.y, fv.y, sh_sum);
                sh_sum = fmaf(w1.x, fv.z, sh_sum);
                sh_sum = fmaf(w1.y, fv.w, sh_sum);
            } else if (sw_f32 != nullptr) {
                const float4 tw = sw_f32[c4];
                sh_sum = fmaf(tw.x, fv.x, sh_sum);
                sh_sum = fmaf(tw.y, fv.y, sh_sum);
                sh_sum = fmaf(tw.z, fv.z, sh_sum);
                sh_sum = fmaf(tw.w, fv.w, sh_sum);
            }
        }
        if (do_sh) {
            sh_sum = warp_reduce_sum(sh_sum);
            __shared__ float s_sh[8];
            if (lane == 0) {
                s_sh[warp] = sh_sum;
            }
            __syncthreads();
            if (warp == 0) {
                float v = (lane < 8) ? s_sh[lane] : 0.0f;
                v = warp_reduce_sum(v);
                if (lane == 0) {
                    piggy_shgate[tok] = 1.0f / (1.0f + expf(-v));
                }
            }
        }
        return;
    }

    static_assert(M_TILE == 8 || M_TILE == 16, "M_TILE must be 8 or 16");
    const int m_tiles = n_experts / M_TILE;
    const int m_tile  = (int) blockIdx.x % m_tiles;
    const int ks      = (int) blockIdx.x / m_tiles;
    const int m0      = m_tile * M_TILE;
    const int k_beg   = ks * k_per_cta;
    const int k_end   = k_beg + k_per_cta;

    const int gid = lane >> 2; // 0..7
    const int gth = lane & 3;  // 0..3

    const int row0 = m0 + gid;
    const int row1 = m0 + gid + 8;
    const nv_bfloat16 * w0_base = w + (int64_t) row0 * s_w + gth * 8;
    const nv_bfloat16 * w1_base = (M_TILE == 16) ? (w + (int64_t) row1 * s_w + gth * 8) : nullptr;
    const float       * x_tok   = (gid < ncols) ? (x + (int64_t) gid * s_x + gth * 8) : nullptr;

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;

    const int kg_init = k_beg + warp * 32;
    uint4 w0_nxt = make_uint4(0u, 0u, 0u, 0u);
    uint4 w1_nxt = make_uint4(0u, 0u, 0u, 0u);
    if (kg_init < k_end) {
        asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
            : "=r"(w0_nxt.x), "=r"(w0_nxt.y), "=r"(w0_nxt.z), "=r"(w0_nxt.w) : "l"(w0_base + kg_init));
        if constexpr (M_TILE == 16) {
            asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                : "=r"(w1_nxt.x), "=r"(w1_nxt.y), "=r"(w1_nxt.z), "=r"(w1_nxt.w) : "l"(w1_base + kg_init));
        }
    }

#pragma unroll 2
    for (int kg = kg_init; kg < k_end; kg += 256) {
        const uint4 w0 = w0_nxt;
        const uint4 w1 = w1_nxt;
        const int kn = kg + 256;
        if (kn < k_end) {
            asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                : "=r"(w0_nxt.x), "=r"(w0_nxt.y), "=r"(w0_nxt.z), "=r"(w0_nxt.w) : "l"(w0_base + kn));
            if constexpr (M_TILE == 16) {
                asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                    : "=r"(w1_nxt.x), "=r"(w1_nxt.y), "=r"(w1_nxt.z), "=r"(w1_nxt.w) : "l"(w1_base + kn));
            }
        }
        uint4 xv = make_uint4(0u, 0u, 0u, 0u);
        if (x_tok != nullptr) {
            const float4 f0 = *reinterpret_cast<const float4 *>(x_tok + kg);
            const float4 f1 = *reinterpret_cast<const float4 *>(x_tok + kg + 4);
            const nv_bfloat162 b0 = __floats2bfloat162_rn(f0.x, f0.y);
            const nv_bfloat162 b1 = __floats2bfloat162_rn(f0.z, f0.w);
            const nv_bfloat162 b2 = __floats2bfloat162_rn(f1.x, f1.y);
            const nv_bfloat162 b3 = __floats2bfloat162_rn(f1.z, f1.w);
            xv.x = *reinterpret_cast<const uint32_t *>(&b0);
            xv.y = *reinterpret_cast<const uint32_t *>(&b1);
            xv.z = *reinterpret_cast<const uint32_t *>(&b2);
            xv.w = *reinterpret_cast<const uint32_t *>(&b3);
        }
        const uint32_t a1_0 = (M_TILE == 16) ? w1.x : 0u;
        const uint32_t a3_0 = (M_TILE == 16) ? w1.y : 0u;
        const uint32_t a1_1 = (M_TILE == 16) ? w1.z : 0u;
        const uint32_t a3_1 = (M_TILE == 16) ? w1.w : 0u;
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
            : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
            : "r"(w0.x), "r"(a1_0), "r"(w0.y), "r"(a3_0), "r"(xv.x), "r"(xv.y));
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
            : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
            : "r"(w0.z), "r"(a1_1), "r"(w0.w), "r"(a3_1), "r"(xv.z), "r"(xv.w));
    }

    __shared__ float s_C[8][M_TILE][9];
    s_C[warp][gid][2 * gth + 0] = c0;
    s_C[warp][gid][2 * gth + 1] = c1;
    if constexpr (M_TILE == 16) {
        s_C[warp][gid + 8][2 * gth + 0] = c2;
        s_C[warp][gid + 8][2 * gth + 1] = c3;
    }
    __syncthreads();

    if (tid < M_TILE * ncols) {
        const int t     = (M_TILE == 16) ? (tid >> 4) : (tid >> 3);
        const int r_loc = tid & (M_TILE - 1);
        float val = 0.0f;
#pragma unroll
        for (int wi = 0; wi < 8; ++wi) {
            val += s_C[wi][r_loc][t];
        }
        const int row = m0 + r_loc;
        if (ks_count == 1) {
            logits[(int64_t) t * n_experts + row] = val;
        } else {
            partials[((int64_t) ks * ncols + t) * n_experts + row] = val;
        }
    }

    if (router_block_ticket(ticket_counter, (unsigned int) n_router_ctas) != (unsigned int) (n_router_ctas - 1)) {
        return;
    }

    ggml_cuda_pdl_lc();

    const int t = warp;
    float wt[topk_moe_experts_per_thread(n_experts)];
    if (t < ncols) {
        if (ks_count == 1) {
            const float * row_logits = logits + (int64_t) t * n_experts;
#pragma unroll
            for (int i = 0; i < n_experts; i += WARP_SIZE) {
                const int expert = i + lane;
                wt[i / WARP_SIZE] = (n_experts % WARP_SIZE == 0 || expert < n_experts) ?
                    __ldcg(row_logits + expert) : -INFINITY;
            }
        } else {
#pragma unroll
            for (int i = 0; i < n_experts; i += WARP_SIZE) {
                const int expert = i + lane;
                float sum = 0.0f;
                if (n_experts % WARP_SIZE == 0 || expert < n_experts) {
                    for (int k_i = 0; k_i < ks_count; ++k_i) {
                        sum += __ldcg(partials + ((int64_t) k_i * ncols + t) * n_experts + expert);
                    }
                    wt[i / WARP_SIZE] = sum;
                } else {
                    wt[i / WARP_SIZE] = -INFINITY;
                }
            }
        }
    }
    __syncthreads();
    if (t >= ncols) {
        return;
    }
    if constexpr (n_experts == 256 && !has_bias) {
        if (n_expert_used == 8 && config.with_norm &&
                !config.use_sigmoid && !config.use_sqrt_softplus && !config.delayed_softmax &&
                config.norm_bias == 0.0f && clamp_val <= 0.015625f) {
            // Fast pre-softmax uint64 packed-key top-8: softmax(x)_k / sum_top8(softmax(x)_j)
            // equals exp(x_k - max_top8) / sum_top8(exp(x_j - max_top8)), avoiding 256 expf()s
            // and cutting warp shuffles in half with only the winning lane rescanning its 8 keys.
            uint64_t keys[8];
            uint64_t my_best = 0ull;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint64_t ky = router_score_id_key(wt[i], lane + i * 32);
                keys[i] = ky;
                if (ky > my_best) { my_best = ky; }
            }
            int   sel_e[8];
            float sel_v[8];
#pragma unroll
            for (int k_i = 0; k_i < 8; ++k_i) {
                uint64_t win = my_best;
#pragma unroll
                for (int off = 16; off >= 1; off >>= 1) {
                    const uint64_t other = __shfl_xor_sync(0xFFFFFFFFu, win, off);
                    if (other > win) { win = other; }
                }
                sel_e[k_i] = (int) (0xFFFFFFFFu - (uint32_t) (win & 0xFFFFFFFFull));
                sel_v[k_i] = router_score_from_key(win);
                if (my_best == win) {
                    uint64_t nxt = 0ull;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        if (keys[i] == win) {
                            keys[i] = 0ull;
                        } else if (keys[i] > nxt) {
                            nxt = keys[i];
                        }
                    }
                    my_best = nxt;
                }
            }
            if (lane < 8) {
                const float ex = expf(sel_v[lane] - sel_v[0]);
                float esum = ex;
                esum += __shfl_xor_sync(0x000000FFu, esum, 4);
                esum += __shfl_xor_sync(0x000000FFu, esum, 2);
                esum += __shfl_xor_sync(0x000000FFu, esum, 1);
                const float w_out = (ex / fmaxf(esum, clamp_val)) * scale_val;
                ids[(int64_t) t * n_experts + lane]         = sel_e[lane];
                weights[(int64_t) t * n_expert_used + lane] = w_out;
            }
            return;
        }
    }
    topk_moe_select<n_experts, has_bias>(
        wt, weights + (int64_t) t * n_expert_used, ids + (int64_t) t * n_experts,
        bias, true, n_expert_used, clamp_val, scale_val, config, lane);
#else
    GGML_UNUSED_VARS(w, x, partials, logits, weights, ids, bias, ticket_counter,
        k, k_per_cta, ks_count, n_router_ctas, s_w, s_x, n_expert_used, clamp_val, scale_val, config,
        piggy_x_f16, shexp_gate_w, piggy_shgate, shexp_bf16);
    NO_DEVICE_CODE;
#endif
}

// 2-row-per-CTA BF16 router GEMV + fused top-k for speculative verify (ncols = 5..8):
// fits 256 experts in 128 CTAs (1 single wave on Blackwell), preloads the entire K=2048 weight row
// via 16B L2::256B loads before ggml_cuda_pdl_sync(), and reuses each loaded weight across all ncols tokens.
template <int n_experts, bool has_bias, int ncols, bool static_w, bool fast_top8 = false>
__launch_bounds__(8 * WARP_SIZE, 2)
static __global__ void router_gemv_multi_topk_bf16_r2(const nv_bfloat16 * w, const float * x,
        float * logits, float * weights, int32_t * ids, const float * bias, unsigned int * ticket_counter,
        const int k, const int64_t s_w, const int64_t s_x, const int n_expert_used, const float clamp_val,
        const float scale_val, const topk_moe_config config,
        block_q8_1 * __restrict__ out_q8_swiz, moe_group_table * __restrict__ out_grp_tbl) {
    const int lane     = threadIdx.x;
    const int warp     = threadIdx.y;
    const int sub_row  = warp >> 2;
    const int sub_warp = warp & 3;
    const int tid4     = sub_warp * WARP_SIZE + lane;
    const int row      = blockIdx.x * 2 + sub_row;

    constexpr int STEP = 4 * WARP_SIZE * 8;
    const nv_bfloat16 * wr = w + (int64_t) row * s_w;
    const int c0 = tid4 * 8;
    const int c1 = c0 + STEP;

    int4 raw0 = {}, raw1 = {};
    if constexpr (static_w) {
        if (c0 < k) { raw0 = router_load_bf16_cg(wr + c0); }
        if (c1 < k) { raw1 = router_load_bf16_cg(wr + c1); }
    }
    ggml_cuda_pdl_sync();

    float acc[ncols];
#pragma unroll
    for (int t = 0; t < ncols; ++t) {
        acc[t] = 0.0f;
    }

    auto accum8 = [&](const int4 & raw, int cc) {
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
#pragma unroll
        for (int t = 0; t < ncols; ++t) {
            const float * xt = x + (int64_t) t * s_x + cc;
            const float4 x0 = *reinterpret_cast<const float4 *>(xt);
            const float4 x1 = *reinterpret_cast<const float4 *>(xt + 4);
            acc[t] = fmaf(w0.x, x0.x, acc[t]); acc[t] = fmaf(w0.y, x0.y, acc[t]);
            acc[t] = fmaf(w1.x, x0.z, acc[t]); acc[t] = fmaf(w1.y, x0.w, acc[t]);
            acc[t] = fmaf(w2.x, x1.x, acc[t]); acc[t] = fmaf(w2.y, x1.y, acc[t]);
            acc[t] = fmaf(w3.x, x1.z, acc[t]); acc[t] = fmaf(w3.y, x1.w, acc[t]);
        }
    };

    int c = c0;
    if constexpr (static_w) {
        if (c0 < k) { accum8(raw0, c0); }
        if (c1 < k) { accum8(raw1, c1); }
        c = c1 + STEP;
    }
    for (; c < k; c += STEP) {
        accum8(router_load_bf16_cg(wr + c), c);
    }

    __shared__ float s_part[2][ncols][4];
#pragma unroll
    for (int t = 0; t < ncols; ++t) {
        acc[t] = warp_reduce_sum(acc[t]);
        if (lane == 0) {
            s_part[sub_row][t][sub_warp] = acc[t];
        }
    }
    __syncthreads();

    if (warp < ncols) {
        const int t = warp;
        if (lane < 2) {
            const int r_i = blockIdx.x * 2 + lane;
            const float total = (s_part[lane][t][0] + s_part[lane][t][1]) +
                                (s_part[lane][t][2] + s_part[lane][t][3]);
            logits[(int64_t) t * n_experts + r_i] = total;
        }
    }

    if (ggml_cuda_block_ticket(ticket_counter) != gridDim.x - 1) {
        // Piggyback swizzled IQ4_XS q8_1 quantization (K=2048 -> 64 blocks) AFTER ticket increment so
        // the last CTA begins top-k + grouping immediately without waiting for q8_1 stores to flush.
        if (out_q8_swiz != nullptr && (int) blockIdx.x < 64 && warp < ncols) {
            const int t  = warp;
            const int ib = (int) blockIdx.x;
            const float xi = x[(int64_t) t * s_x + ib * 32 + lane];
            const float amax = warp_reduce_max<32>(fabsf(xi));
            const float sum  = warp_reduce_sum<32>(xi);
            const float d    = amax / 127.0f;
            const float inv  = amax > 0.0f ? 127.0f / amax : 0.0f;
            const int8_t q   = (int8_t) __float2int_rn(xi * inv);
            block_q8_1 * dst_b = out_q8_swiz + t * 64 + ib;
            dst_b->qs[2 * (lane & 15) + (lane >> 4)] = q;
            if (lane == 0) {
                dst_b->ds = make_half2(d, sum);
            }
        }
        return;
    }

    ggml_cuda_pdl_lc();

    // If the last CTA itself is in 0..63, emit its q8_1 slice before proceeding.
    if (out_q8_swiz != nullptr && (int) blockIdx.x < 64 && warp < ncols) {
        const int t  = warp;
        const int ib = (int) blockIdx.x;
        const float xi = x[(int64_t) t * s_x + ib * 32 + lane];
        const float amax = warp_reduce_max<32>(fabsf(xi));
        const float sum  = warp_reduce_sum<32>(xi);
        const float d    = amax / 127.0f;
        const float inv  = amax > 0.0f ? 127.0f / amax : 0.0f;
        const int8_t q   = (int8_t) __float2int_rn(xi * inv);
        block_q8_1 * dst_b = out_q8_swiz + t * 64 + ib;
        dst_b->qs[2 * (lane & 15) + (lane >> 4)] = q;
        if (lane == 0) {
            dst_b->ds = make_half2(d, sum);
        }
    }

    const int t = warp;
    float wt[topk_moe_experts_per_thread(n_experts)];
    if (t < ncols) {
        const float * row_logits = logits + (int64_t) t * n_experts;
#pragma unroll
        for (int i = 0; i < n_experts; i += WARP_SIZE) {
            const int expert  = i + lane;
            wt[i / WARP_SIZE] = (n_experts % WARP_SIZE == 0 || expert < n_experts) ?
                __ldcg(row_logits + expert) : -INFINITY;
        }
    }
    // weights and ids can alias the logits of other tokens
    __syncthreads();
    if (t < ncols) {
        float   * w_tok   = weights + (int64_t) t * n_expert_used;
        int32_t * ids_tok = ids     + (int64_t) t * n_experts;
        if constexpr (fast_top8 && n_experts == 256 && !has_bias) {
            // Compile-time fast top-8 path: dead-code eliminates topk_moe_select fallback to cut register count.
            uint32_t used = 0u;
            uint64_t my_best = 0ull;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint64_t ky = router_score_id_key(wt[i], lane + i * 32);
                if (ky > my_best) { my_best = ky; }
            }
            int   my_sel_e = 0;
            float my_sel_v = 0.0f;
            float top0_v   = 0.0f;
#pragma unroll
            for (int k_i = 0; k_i < 8; ++k_i) {
                uint64_t win = my_best;
#pragma unroll
                for (int off = 16; off >= 1; off >>= 1) {
                    const uint64_t other = __shfl_xor_sync(0xFFFFFFFFu, win, off);
                    if (other > win) { win = other; }
                }
                const int   win_e = (int) (0xFFFFFFFFu - (uint32_t) (win & 0xFFFFFFFFull));
                const float win_v = router_score_from_key(win);
                if (k_i == 0) { top0_v = win_v; }
                if (lane == k_i) { my_sel_e = win_e; my_sel_v = win_v; }
                if (my_best == win) {
                    used |= (1u << (win_e >> 5));
                    uint64_t nxt = 0ull;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        if ((used & (1u << i)) == 0u) {
                            const uint64_t ky = router_score_id_key(wt[i], lane + i * 32);
                            if (ky > nxt) { nxt = ky; }
                        }
                    }
                    my_best = nxt;
                }
            }
            if (lane < 8) {
                const float ex = expf(my_sel_v - top0_v);
                float esum = ex;
                esum += __shfl_xor_sync(0x000000FFu, esum, 4);
                esum += __shfl_xor_sync(0x000000FFu, esum, 2);
                esum += __shfl_xor_sync(0x000000FFu, esum, 1);
                const float inv_sum = 1.0f / fmaxf(esum, clamp_val);
                w_tok[lane]   = ex * inv_sum * scale_val;
                ids_tok[lane] = my_sel_e;
            }
        } else {
            topk_moe_select<n_experts, has_bias>(wt, w_tok, ids_tok, bias, true, n_expert_used, clamp_val, scale_val, config, lane);
        }
    }

    if (out_grp_tbl == nullptr) {
        return;
    }
    __syncthreads();
    if (warp != 0) {
        return;
    }
    // Zero-SMEM 1-warp 32-bit register bitonic sort of <= 64 (tok, slot) pairs into out_grp_tbl.
    const int N = n_expert_used * ncols;
    auto load_key = [&](int idx) -> uint32_t {
        if (idx < N) {
            const int tok  = idx / n_expert_used;
            const int slot = idx - tok * n_expert_used;
            const uint32_t exp = (uint32_t) ids[(int64_t) tok * n_experts + slot];
            return (exp << 12) | (uint32_t) ((tok << 6) | slot);
        }
        return 0xFFFFFFFFu;
    };
    uint32_t k0 = load_key(lane);
    uint32_t k1 = load_key(lane + 32);
    // Sort k0 ascending and k1 descending via 15 warp-shuffle stages to form a 64-element bitonic sequence.
#pragma unroll
    for (int kk = 2; kk <= 32; kk <<= 1) {
        const bool asc0 = (lane & kk) == 0;
        const bool asc1 = !asc0;
#pragma unroll
        for (int jj = kk >> 1; jj > 0; jj >>= 1) {
            const uint32_t o0 = __shfl_xor_sync(0xffffffffu, k0, jj);
            const uint32_t o1 = __shfl_xor_sync(0xffffffffu, k1, jj);
            const bool lo_lane = (lane & jj) == 0;
            k0 = (asc0 == lo_lane) ? (k0 < o0 ? k0 : o0) : (k0 > o0 ? k0 : o0);
            k1 = (asc1 == lo_lane) ? (k1 < o1 ? k1 : o1) : (k1 > o1 ? k1 : o1);
        }
    }
    if (N > 32) {
        const uint32_t lo = k0 < k1 ? k0 : k1;
        const uint32_t hi = k0 < k1 ? k1 : k0;
        k0 = lo;
        k1 = hi;
#pragma unroll
        for (int jj = 16; jj > 0; jj >>= 1) {
            const uint32_t o0 = __shfl_xor_sync(0xffffffffu, k0, jj);
            const uint32_t o1 = __shfl_xor_sync(0xffffffffu, k1, jj);
            const bool take_min = (lane & jj) == 0;
            k0 = take_min ? (k0 < o0 ? k0 : o0) : (k0 > o0 ? k0 : o0);
            k1 = take_min ? (k1 < o1 ? k1 : o1) : (k1 > o1 ? k1 : o1);
        }
    }

    const int32_t  e0 = (int32_t) (k0 >> 12);
    const uint32_t t0 = k0 & 0xFFFu;
    const int32_t  e1 = (int32_t) (k1 >> 12);
    const uint32_t t1 = k1 & 0xFFFu;

    if (lane < N) {
        out_grp_tbl->pair_tok[lane]  = (int32_t) (t0 >> 6);
        out_grp_tbl->pair_slot[lane] = (int32_t) (t0 & 0x3Fu);
    }
    if (lane + 32 < N) {
        out_grp_tbl->pair_tok[lane + 32]  = (int32_t) (t1 >> 6);
        out_grp_tbl->pair_slot[lane + 32] = (int32_t) (t1 & 0x3Fu);
    }

    const int32_t prev_e0 = __shfl_up_sync(0xffffffffu, e0, 1);
    const int32_t e0_31   = __shfl_sync(0xffffffffu, e0, 31);
    const int32_t shfl_e1 = __shfl_up_sync(0xffffffffu, e1, 1);
    const int32_t prev_e1 = (lane == 0) ? e0_31 : shfl_e1;
    const bool h0 = (lane < N)      && (lane == 0 || e0 != prev_e0);
    const bool h1 = (lane + 32 < N) && (e1 != prev_e1);
    const uint32_t head_lo = __ballot_sync(0xffffffffu, h0);
    const uint32_t head_hi = __ballot_sync(0xffffffffu, h1);
    const int n_lo = __popc(head_lo);
    const int n_hi = __popc(head_hi);
    if (h0) {
        const int g = __popc(head_lo & ((1u << lane) - 1u));
        out_grp_tbl->expert_id[g] = e0;
        out_grp_tbl->group_off[g] = lane;
    }
    if (h1) {
        const int g = n_lo + __popc(head_hi & ((1u << lane) - 1u));
        out_grp_tbl->expert_id[g] = e1;
        out_grp_tbl->group_off[g] = lane + 32;
    }
    if (lane == 0) {
        const int ng = n_lo + n_hi;
        out_grp_tbl->group_off[ng] = N;
        out_grp_tbl->n_groups = ng;
    }
}

// Fused multi-token router GEMV + top-k (5 <= ncols <= 8): 1 CTA per expert (8 warps split K),
// reads each expert's router weight row ONCE across all ncols tokens in registers, then the last
// block to finish runs topk_moe_select (1 warp per token), eliminating a separate topk_moe_cuda launch.
template <typename T, int n_experts, bool has_bias, int ncols, bool static_w = false>
__launch_bounds__(8 * WARP_SIZE, 1)
static __global__ void router_gemv_multi_topk(
        const T * w, const float * x,
        float * logits, float * weights, int32_t * ids, const float * bias, unsigned int * ticket_counter,
        const int k, const int64_t s_w, const int64_t s_x, const int n_expert_used, const float clamp_val,
        const float scale_val, const topk_moe_config config) {
    constexpr int NW = 8;
    const int row  = blockIdx.x;
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid  = warp * WARP_SIZE + lane;
    const T * wr   = w + (int64_t) row * s_w;

    float acc[ncols] = { 0.0f };
    if constexpr (std::is_same_v<T, float>) {
        constexpr int STEP = NW * WARP_SIZE * 4;
        const int c0 = tid * 4;
        const int c1 = c0 + STEP;
        float4 wv0 = {}, wv1 = {};
        if constexpr (static_w) {
            if (c0 < k) { wv0 = *reinterpret_cast<const float4 *>(wr + c0); }
            if (c1 < k) { wv1 = *reinterpret_cast<const float4 *>(wr + c1); }
        }
        ggml_cuda_pdl_sync();
        int c = c0;
        if constexpr (static_w) {
            if (c0 < k) {
#pragma unroll
                for (int t = 0; t < ncols; ++t) {
                    const float4 xv = *reinterpret_cast<const float4 *>(x + (int64_t) t * s_x + c0);
                    acc[t] = fmaf(wv0.x, xv.x, acc[t]);
                    acc[t] = fmaf(wv0.y, xv.y, acc[t]);
                    acc[t] = fmaf(wv0.z, xv.z, acc[t]);
                    acc[t] = fmaf(wv0.w, xv.w, acc[t]);
                }
            }
            if (c1 < k) {
#pragma unroll
                for (int t = 0; t < ncols; ++t) {
                    const float4 xv = *reinterpret_cast<const float4 *>(x + (int64_t) t * s_x + c1);
                    acc[t] = fmaf(wv1.x, xv.x, acc[t]);
                    acc[t] = fmaf(wv1.y, xv.y, acc[t]);
                    acc[t] = fmaf(wv1.z, xv.z, acc[t]);
                    acc[t] = fmaf(wv1.w, xv.w, acc[t]);
                }
            }
            c = c1 + STEP;
        }
        for (; c < k; c += STEP) {
            const float4 wv = *reinterpret_cast<const float4 *>(wr + c);
#pragma unroll
            for (int t = 0; t < ncols; ++t) {
                const float4 xv = *reinterpret_cast<const float4 *>(x + (int64_t) t * s_x + c);
                acc[t] = fmaf(wv.x, xv.x, acc[t]);
                acc[t] = fmaf(wv.y, xv.y, acc[t]);
                acc[t] = fmaf(wv.z, xv.z, acc[t]);
                acc[t] = fmaf(wv.w, xv.w, acc[t]);
            }
        }
    } else if constexpr (std::is_same_v<T, half>) {
        constexpr int STEP = NW * WARP_SIZE * 8;
        const int c0 = tid * 8;
        const int c1 = c0 + STEP;
        int4 raw0 = {}, raw1 = {};
        if constexpr (static_w) {
            if (c0 < k) { raw0 = *reinterpret_cast<const int4 *>(wr + c0); }
            if (c1 < k) { raw1 = *reinterpret_cast<const int4 *>(wr + c1); }
        }
        ggml_cuda_pdl_sync();
        auto accum_h8 = [&](const int4 raw, const int cc) {
            const half2 * h = reinterpret_cast<const half2 *>(&raw);
            const float2 w0 = __half22float2(h[0]);
            const float2 w1 = __half22float2(h[1]);
            const float2 w2 = __half22float2(h[2]);
            const float2 w3 = __half22float2(h[3]);
#pragma unroll
            for (int t = 0; t < ncols; ++t) {
                const float * xt = x + (int64_t) t * s_x + cc;
                const float4 x0 = *reinterpret_cast<const float4 *>(xt);
                const float4 x1 = *reinterpret_cast<const float4 *>(xt + 4);
                acc[t] = fmaf(w0.x, x0.x, acc[t]); acc[t] = fmaf(w0.y, x0.y, acc[t]);
                acc[t] = fmaf(w1.x, x0.z, acc[t]); acc[t] = fmaf(w1.y, x0.w, acc[t]);
                acc[t] = fmaf(w2.x, x1.x, acc[t]); acc[t] = fmaf(w2.y, x1.y, acc[t]);
                acc[t] = fmaf(w3.x, x1.z, acc[t]); acc[t] = fmaf(w3.y, x1.w, acc[t]);
            }
        };
        int c = c0;
        if constexpr (static_w) {
            if (c0 < k) { accum_h8(raw0, c0); }
            if (c1 < k) { accum_h8(raw1, c1); }
            c = c1 + STEP;
        }
        for (; c < k; c += STEP) {
            accum_h8(*reinterpret_cast<const int4 *>(wr + c), c);
        }
    } else {
        // Match F32's 4-elements-per-lane reduction grouping (uint2 = 4 BF16s) so exact-BF16 F32 router
        // substitution produces bit-identical lane accumulation order while halving DRAM bandwidth.
        constexpr int STEP = NW * WARP_SIZE * 4;
        const int c0 = tid * 4;
        const int c1 = c0 + STEP;
        uint2 raw0 = {}, raw1 = {};
        if constexpr (static_w) {
            if (c0 < k) { raw0 = *reinterpret_cast<const uint2 *>(wr + c0); }
            if (c1 < k) { raw1 = *reinterpret_cast<const uint2 *>(wr + c1); }
        }
        ggml_cuda_pdl_sync();
        auto accum_bf4 = [&](const uint2 raw, const int cc) {
            const nv_bfloat162 * h = reinterpret_cast<const nv_bfloat162 *>(&raw);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            const float2 w0 = __bfloat1622float2(h[0]);
            const float2 w1 = __bfloat1622float2(h[1]);
#else
            const float2 w0 = make_float2(__bfloat162float(h[0].x), __bfloat162float(h[0].y));
            const float2 w1 = make_float2(__bfloat162float(h[1].x), __bfloat162float(h[1].y));
#endif
#pragma unroll
            for (int t = 0; t < ncols; ++t) {
                const float4 xv = *reinterpret_cast<const float4 *>(x + (int64_t) t * s_x + cc);
                acc[t] = fmaf(w0.x, xv.x, acc[t]);
                acc[t] = fmaf(w0.y, xv.y, acc[t]);
                acc[t] = fmaf(w1.x, xv.z, acc[t]);
                acc[t] = fmaf(w1.y, xv.w, acc[t]);
            }
        };
        int c = c0;
        if constexpr (static_w) {
            if (c0 < k) { accum_bf4(raw0, c0); }
            if (c1 < k) { accum_bf4(raw1, c1); }
            c = c1 + STEP;
        }
        for (; c < k; c += STEP) {
            accum_bf4(*reinterpret_cast<const uint2 *>(wr + c), c);
        }
    }

    __shared__ float s_part[ncols][NW];
#pragma unroll
    for (int t = 0; t < ncols; ++t) {
        acc[t] = warp_reduce_sum(acc[t]);
        if (lane == 0) {
            s_part[t][warp] = acc[t];
        }
    }
    __syncthreads();

    // Parallelize final across-warp reduction: 1 warp per token t < ncols!
    if (warp < ncols) {
        float total = lane < NW ? s_part[warp][lane] : 0.0f;
#pragma unroll
        for (int off = NW / 2; off >= 1; off >>= 1) {
            total += __shfl_xor_sync(0xffffffffu, total, off, NW);
        }
        if (lane == 0) {
            logits[(int64_t) warp * n_experts + row] = total;
        }
    }

    if (ggml_cuda_block_ticket(ticket_counter) != gridDim.x - 1) {
        return;
    }

    ggml_cuda_pdl_lc();

    const int t = warp;
    float wt[topk_moe_experts_per_thread(n_experts)];
    if (t < ncols) {
#pragma unroll
        for (int i = 0; i < n_experts; i += WARP_SIZE) {
            const int expert  = i + lane;
            wt[i / WARP_SIZE] = (n_experts % WARP_SIZE == 0 || expert < n_experts) ?
                __ldcg(logits + (int64_t) t * n_experts + expert) : -INFINITY;
        }
    }
    // weights and ids can alias the logits of other tokens
    __syncthreads();
    if (t >= ncols) {
        return;
    }
    topk_moe_select<n_experts, has_bias>(wt, weights + (int64_t) t * n_expert_used, ids + (int64_t) t * n_experts,
        bias, true, n_expert_used, clamp_val, scale_val, config, lane);
}

// Router matmul + top-k at decode: one warp per expert computes the f16/bf16/f32 router logits of
// every token, then the last block to finish runs the selection, one warp per token.
template <typename T, int n_experts, bool has_bias, int ncols, int nwarps>
__launch_bounds__(nwarps * WARP_SIZE, 1)
static __global__ void router_topk_moe_cuda(const T * w, const float * x,
        float * logits, float * weights, int32_t * ids, const float * bias, unsigned int * ticket_counter,
        const int k, const int64_t s_w, const int64_t s_x, const int n_expert_used, const float clamp_val,
        const float scale_val, const topk_moe_config config) {
    const int lane = threadIdx.x;
    const int row  = blockIdx.x*nwarps + threadIdx.y;

    ggml_cuda_pdl_sync();
    if (row < n_experts) {
        float acc[ncols] = { 0.0f };
        if constexpr (std::is_same_v<T, half>) {
            mmvf_f16_row_dot<ncols>(w + row*s_w, x, s_x, k, lane, acc);
        } else if constexpr (std::is_same_v<T, nv_bfloat16>) {
            mmvf_bf16_row_dot<ncols>(w + row*s_w, x, s_x, k, lane, acc);
        } else {
            mmvf_f32_row_dot<ncols>(w + row*s_w, x, s_x, k, lane, acc);
        }
#pragma unroll
        for (int t = 0; t < ncols; ++t) {
            acc[t] = warp_reduce_sum(acc[t]);
            if (lane == 0) {
                logits[t*n_experts + row] = acc[t];
            }
        }
    }

    if (ggml_cuda_block_ticket(ticket_counter) != gridDim.x - 1) {
        return;
    }

    ggml_cuda_pdl_lc();

    const int t = threadIdx.y;
    float wt[topk_moe_experts_per_thread(n_experts)];
    if (t < ncols) {
#pragma unroll
        for (int i = 0; i < n_experts; i += WARP_SIZE) {
            const int expert  = i + lane;
            wt[i / WARP_SIZE] = (n_experts % WARP_SIZE == 0 || expert < n_experts) ?
                __ldcg(logits + t*n_experts + expert) : -INFINITY;
        }
    }
    // weights and ids can alias the logits of other tokens
    __syncthreads();
    if (t >= ncols) {
        return;
    }
    topk_moe_select<n_experts, has_bias>(wt, weights + t*n_expert_used, ids + t*n_experts, bias, true,
        n_expert_used, clamp_val, scale_val, config, lane);
}

// Large softmax routers must not change their reduction tree merely because
// allocator placement makes the fusion possible. Match soft_max_f32<512,512>
// first, then reduce selected weights in rank order like SUM_ROWS (not in
// expert-lane order). Small/decode routers retain the existing warp path.
static __global__ void topk_moe_softmax512_prefill(
        const float * logits, float * weights, int32_t * ids, int used, float clamp_val) {
    __shared__ float scratch[32];
    __shared__ float probs[512];
    __shared__ int order[512];
    const int lane = threadIdx.x;
    const int64_t row = blockIdx.x;
    const float value = logits[row*512 + lane] + 0.0f;
    const float maximum = block_reduce<block_reduce_method::MAX, 512>(value, scratch);
    const float exponential = expf(value - maximum);
    __syncthreads();
    const float total = block_reduce<block_reduce_method::SUM, 512>(exponential, scratch);
    probs[lane] = exponential * (1.0f / total);
    order[lane] = lane;
    __syncthreads();
    // Use the ordinary bitonic network, including its equal-score ordering.
    // Choosing the smallest expert ID on ties is NOT equivalent to argsort.
    for (int k = 2; k <= 512; k *= 2) {
        for (int j = k/2; j > 0; j /= 2) {
            const int partner = lane ^ j;
            if (partner > lane && ((lane & k) == 0 ?
                    probs[order[lane]] < probs[order[partner]] :
                    probs[order[lane]] > probs[order[partner]])) {
                const int previous = order[lane];
                order[lane] = order[partner];
                order[partner] = previous;
            }
            __syncthreads();
        }
    }
    if (lane >= 32) return;
    const float selected = lane < used ? probs[order[lane]] : 0.0f;
    const float denominator = fmaxf(warp_reduce_sum(selected), clamp_val);
    if (lane < used) {
        ids[row*512 + lane] = order[lane];
        weights[row*used + lane] = selected / denominator;
    }
}

template<bool has_bias>
static void launch_topk_moe_cuda(ggml_backend_cuda_context & ctx,
                                 const float *               logits,
                                 float *                     weights,
                                 int32_t *                   ids,
                                 float *                     bias,
                                 const int                   n_rows,
                                 const int                   n_expert,
                                 const int                   n_expert_used,
                                 const float                 clamp_val,
                                 const float                 scale_val,
                                 const topk_moe_config       config) {
    // Use 1 row/CTA when n_rows is small (e.g. T=8 DFlash2) and buffers do not alias so all rows
    // execute in parallel across SMs instead of serialized on 1 CTA (100% bit-exact).
    auto ranges_disjoint = [](const void * a, size_t sa, const void * b, size_t sb) -> bool {
        const uintptr_t pa = (uintptr_t) a;
        const uintptr_t pb = (uintptr_t) b;
        return (pa + sa <= pb) || (pb + sb <= pa);
    };
    const size_t logits_bytes  = (size_t) n_rows * (size_t) n_expert * sizeof(float);
    const size_t weights_bytes = (size_t) n_rows * (size_t) n_expert_used * sizeof(float);
    const size_t ids_bytes     = (size_t) n_rows * (size_t) n_expert * sizeof(int32_t);
    const bool   alias_free    = ranges_disjoint(logits, logits_bytes, weights, weights_bytes) &&
                                 ranges_disjoint(logits, logits_bytes, ids, ids_bytes);
    const int    nsm_1row      = std::max(82, ggml_cuda_info().devices[ctx.device].nsm);
    const int    rows_per_block = (alias_free && n_rows <= nsm_1row)
        ? 1
        : std::min(n_rows, TOPK_MOE_ROWS_PER_BLOCK);
    dim3         grid_dims((n_rows + rows_per_block - 1) / rows_per_block, 1, 1);
    dim3         block_dims(WARP_SIZE, rows_per_block, 1);
    cudaStream_t stream = ctx.stream();
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, stream);

    switch (n_expert) {
        case 1:
            ggml_cuda_kernel_launch(topk_moe_cuda<1, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 2:
            ggml_cuda_kernel_launch(topk_moe_cuda<2, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 4:
            ggml_cuda_kernel_launch(topk_moe_cuda<4, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 8:
            ggml_cuda_kernel_launch(topk_moe_cuda<8, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 16:
            ggml_cuda_kernel_launch(topk_moe_cuda<16, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 32:
            ggml_cuda_kernel_launch(topk_moe_cuda<32, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 64:
            ggml_cuda_kernel_launch(topk_moe_cuda<64, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 128:
            ggml_cuda_kernel_launch(topk_moe_cuda<128, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 256:
            ggml_cuda_kernel_launch(topk_moe_cuda<256, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 288: // StepFun 3.7
            ggml_cuda_kernel_launch(topk_moe_cuda<288, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 384: // DeepSeek V4.1
            ggml_cuda_kernel_launch(topk_moe_cuda<384, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 512:
            ggml_cuda_kernel_launch(topk_moe_cuda<512, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 576:
            ggml_cuda_kernel_launch(topk_moe_cuda<576, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        default:
            GGML_ASSERT(false && "fatal error");
            break;
    }
}

static topk_moe_config topk_moe_make_config(const ggml_cuda_topk_moe_args & args, const ggml_tensor * denom,
        const ggml_tensor * scale, float & clamp_val, float & scale_val) {
    // the sum is clamped from below (CLAMP) or gets an additive bias (SCALE with scale 1)
    clamp_val = -INFINITY;
    float norm_bias = 0.0f;
    if (denom && denom->op == GGML_OP_SCALE) {
        norm_bias = ggml_get_op_params_f32(denom, 1);
    } else if (denom) {
        clamp_val = ggml_get_op_params_f32(denom, 0);
    }
    scale_val = scale ? ggml_get_op_params_f32(scale, 0) : 1.0f;

    topk_moe_config config;
    config.use_sigmoid       = args.sigmoid;
    config.use_sqrt_softplus = args.sqrt_softplus;
    config.with_norm         = denom != nullptr;
    config.delayed_softmax   = args.delayed_softmax;
    config.norm_bias         = norm_bias;
    GGML_ASSERT(!(config.with_norm && config.delayed_softmax) &&
                "delayed softmax is not supported with weight normalization");
    return config;
}

bool ggml_cuda_router_topk_moe_supported(const ggml_tensor * mm) {
    const ggml_tensor * src0 = mm->src[0];
    const ggml_tensor * src1 = mm->src[1];
    if (!src0 || !src1) {
        return false;
    }
    const bool type_ok = (src0->type == GGML_TYPE_F16  && src0->nb[0] == sizeof(half)) ||
                         (src0->type == GGML_TYPE_BF16 && src0->nb[0] == sizeof(nv_bfloat16)) ||
                         (src0->type == GGML_TYPE_F32  && src0->nb[0] == sizeof(float));
    const int64_t n_expert = src0->ne[1];
    return mm->op == GGML_OP_MUL_MAT && type_ok && src1->type == GGML_TYPE_F32 && mm->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(mm) &&
        src0->ne[0] == src1->ne[0] && src0->ne[0] % 8 == 0 &&
        src0->nb[1] % 16 == 0 && (uintptr_t) src0->data % 16 == 0 &&
        src0->ne[2] == 1 && src0->ne[3] == 1 &&
        src1->ne[1] >= 1 && src1->ne[1] <= 8 && src1->ne[2] == 1 && src1->ne[3] == 1 &&
        src1->nb[0] == sizeof(float) && src1->nb[1] % 16 == 0 && (uintptr_t) src1->data % 16 == 0 &&
        mm->nb[0] == sizeof(float) &&
        (n_expert == 128 || n_expert == 256 || n_expert == 288 || n_expert == 512);
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
static __global__ void router_w_f32_to_bf16_check_kernel(
        const float * __restrict__ src, nv_bfloat16 * __restrict__ dst,
        const int64_t ne, uint32_t * __restrict__ non_exact) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < ne) {
        const float v = src[i];
        if ((__float_as_uint(v) & 0xFFFFu) != 0u) {
            atomicOr(non_exact, 1u);
        }
        dst[i] = __float2bfloat16(v);
    }
}

// Cache immutable F32 router weights as BF16 ONLY when every element is bit-exact BF16 (0 ULP),
// cutting router DRAM bandwidth 2x on native-BF16 checkpoints (e.g. Inkling-2) with zero precision loss.
static const nv_bfloat16 * ggml_cuda_router_get_exact_bf16_weight(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * w) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (cc < GGML_CUDA_CC_AMPERE || !w || w->type != GGML_TYPE_F32 ||
            !ggml_cuda_tensor_is_immutable_weights(w) ||
            (w->ne[0] % 8) != 0 || w->nb[1] != (size_t) w->ne[0] * sizeof(float)) {
        return nullptr;
    }
    if (ctx.cached_weight_epoch != ggml_cuda_weight_buffer_epoch().load(std::memory_order_relaxed)) {
        return nullptr;
    }
    const int64_t ne = w->ne[0] * w->ne[1];
    const ggml_backend_cuda_context::cached_weight_key key{w->data, nullptr, nullptr, ne, 3};
    auto it = ctx.loop_ctrl_wd_f16_cache.find(key);
    if (it != ctx.loop_ctrl_wd_f16_cache.end()) {
        ggml_backend_cuda_context::wait_cached_weight_ready(it->second.producer_stream, it->second.ready_event, ctx.stream());
        return reinterpret_cast<const nv_bfloat16 *>(it->second.dev_ptr);
    }
    cudaStream_t stream = ctx.stream();
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
            cap_status == cudaStreamCaptureStatusNone) {
        nv_bfloat16 * dev_w = nullptr;
        uint32_t * d_flag = nullptr;
        if (cudaMalloc(&dev_w, size_t(ne) * sizeof(nv_bfloat16)) == cudaSuccess &&
                cudaMalloc(&d_flag, sizeof(uint32_t)) == cudaSuccess) {
            CUDA_CHECK(cudaMemsetAsync(d_flag, 0, sizeof(uint32_t), stream));
            const int threads = 256;
            const int blocks  = int((ne + threads - 1) / threads);
            router_w_f32_to_bf16_check_kernel<<<blocks, threads, 0, stream>>>(
                (const float *) w->data, dev_w, ne, d_flag);
            CUDA_CHECK(cudaGetLastError());
            uint32_t h_flag = 1u;
            CUDA_CHECK(cudaMemcpyAsync(&h_flag, d_flag, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaFree(d_flag));
            if (h_flag == 0u) {
                // Already stream-synchronized above, so dev_w is globally visible on all streams.
                ctx.loop_ctrl_wd_f16_cache.emplace(key, ggml_backend_cuda_context::cached_weight_entry{dev_w, nullptr, nullptr});
                return dev_w;
            }
            CUDA_CHECK(cudaFree(dev_w));
            ctx.loop_ctrl_wd_f16_cache.emplace(key, ggml_backend_cuda_context::cached_weight_entry{nullptr, nullptr, nullptr});
            return nullptr;
        }
        if (dev_w) { (void) cudaFree(dev_w); }
        if (d_flag) { (void) cudaFree(d_flag); }
    }
    return nullptr;
}
#endif

template <typename T, int n_experts>
static void launch_router_topk_moe_cuda(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, float * weights,
        int32_t * ids, const float * bias, int n_expert_used, float clamp_val, float scale_val,
        const topk_moe_config & config, const T * w_override = nullptr,
        const ggml_tensor * shexp_gate_w = nullptr, half * piggy_x_f16 = nullptr,
        float * piggy_shgate = nullptr, bool * piggy_did_x_f16 = nullptr, bool * piggy_did_shg = nullptr) {
    static_assert(MMVF_F16_MULTI_MAX_TOKENS == 4, "update the token count switch");
    const ggml_tensor * w      = mm->src[0];
    const ggml_tensor * x      = mm->src[1];
    const T *           w_data = w_override ? w_override : (const T *) w->data;
    const int64_t       s_w    = w_override ? w->ne[0] : (w->nb[1] / sizeof(T));
    const int64_t       s_x    = x->nb[1] / sizeof(float);
    const bool          static_w = (w_override != nullptr) || ggml_cuda_tensor_is_immutable_weights(w);
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    ggml_cuda_moe_group_table_invalidate(ctx, ids, (size_t) n_experts * (size_t) x->ne[1] * sizeof(int32_t));
#endif
    if (x->ne[1] == 1) {
        unsigned int * ticket_counter = ggml_cuda_ticket_counter(ctx, GGML_CUDA_TICKET_ROUTER_TOPK_MOE);
        if constexpr (std::is_same_v<T, nv_bfloat16>) {
            if ((n_experts % 2) == 0 && n_experts >= 128 &&
                    (w->ne[0] % 8) == 0 && ((uintptr_t) w_data % 16) == 0 &&
                    (s_w % 8) == 0 && ((uintptr_t) x->data % 16) == 0) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
                static const int router_cfg_env = [] {
                    const char * e = std::getenv("GGML_CUDA_ROUTER_T1_CFG");
                    return e ? std::atoi(e) : -1;
                }();
                const int cc = ggml_cuda_info().devices[ctx.device].cc;
                const int router_cfg = router_cfg_env >= 0 ? router_cfg_env
                    : (cc >= GGML_CUDA_CC_AMPERE && cc < GGML_CUDA_CC_BLACKWELL ? 1 : 0);
                if (router_cfg == 1 && (n_experts % 4) == 0) {
                    if constexpr (n_experts == 512) {
                        if (bias != nullptr && config.use_sigmoid && config.with_norm &&
                                !config.use_sqrt_softplus && !config.delayed_softmax &&
                                n_expert_used >= 1 && n_expert_used <= 32) {
                            const dim3 grid(n_experts / 2, 1, 1);
                            const dim3 block(WARP_SIZE, 4, 1);
                            const ggml_cuda_kernel_launch_params params(grid, block, 0, ctx.stream());
                            ggml_cuda_kernel_launch(router_gemv_t1_topk512_bf16_sigmoid_bias, params,
                                w_data, (const float *) x->data, (float *) mm->data, weights, ids, bias, ticket_counter,
                                (int) w->ne[0], s_w, n_expert_used, clamp_val, scale_val, config.norm_bias);
                            return;
                        }
                    }
                    block_q8_1 * out_q8_swiz = nullptr;
                    if constexpr (n_experts == 256) {
                        const int64_t ne10_pad = GGML_PAD(x->ne[0], MATRIX_ROW_PADDING);
                        const size_t  q8_bytes = (size_t) ne10_pad * sizeof(block_q8_1) / QK8_1;
                        if (x->ne[0] == 2048 && ne10_pad == 2048 && x->ne[1] == 1 && x->ne[2] == 1 && x->ne[3] == 1 &&
                                ggml_is_contiguous(x) && x->buffer != nullptr && ggml_cuda_q8_cacheable(ctx, q8_bytes)) {
                            out_q8_swiz = reinterpret_cast<block_q8_1 *>(
                                ggml_cuda_q8_cache_claim(ctx, x, GGML_TYPE_IQ4_XS, q8_bytes, ne10_pad));
                        }
                    }
                    const dim3 grid(n_experts / 4, 1, 1);
                    const dim3 block(WARP_SIZE, 8, 1);
                    const ggml_cuda_kernel_launch_params params(grid, block, 0, ctx.stream());
                    if (bias) {
                        ggml_cuda_kernel_launch((router_gemv_t1_topk_bf16_rn<n_experts, true, 4>), params,
                            w_data, (const float *) x->data, (float *) mm->data, weights, ids, bias, ticket_counter,
                            (int) w->ne[0], s_w, n_expert_used, clamp_val, scale_val, config, out_q8_swiz);
                    } else {
                        ggml_cuda_kernel_launch((router_gemv_t1_topk_bf16_rn<n_experts, false, 4>), params,
                            w_data, (const float *) x->data, (float *) mm->data, weights, ids, bias, ticket_counter,
                            (int) w->ne[0], s_w, n_expert_used, clamp_val, scale_val, config, out_q8_swiz);
                    }
                    return;
                }
#endif
                const dim3 grid(n_experts / 2, 1, 1);
                const dim3 block(WARP_SIZE, 8, 1);
                const ggml_cuda_kernel_launch_params params(grid, block, 0, ctx.stream());
                auto launch_r2 = [&](auto has_bias_tag, auto static_w_tag) {
                    constexpr bool HB = decltype(has_bias_tag)::value;
                    constexpr bool SW = decltype(static_w_tag)::value;
                    ggml_cuda_kernel_launch(router_gemv_t1_topk_bf16_r2<n_experts, HB, SW>, params,
                        w_data, (const float *) x->data, (float *) mm->data, weights, ids, bias, ticket_counter,
                        (int) w->ne[0], s_w, n_expert_used, clamp_val, scale_val, config);
                };
                if (bias) {
                    if (static_w) { launch_r2(std::true_type{}, std::true_type{}); }
                    else          { launch_r2(std::true_type{}, std::false_type{}); }
                } else {
                    if (static_w) { launch_r2(std::false_type{}, std::true_type{}); }
                    else          { launch_r2(std::false_type{}, std::false_type{}); }
                }
                return;
            }
        }
        constexpr int NW = 4;
        const dim3 grid(n_experts, 1, 1);
        const dim3 block(WARP_SIZE, NW, 1);
        const ggml_cuda_kernel_launch_params params(grid, block, 0, ctx.stream());
        auto launch_t1 = [&](auto has_bias_tag, auto static_w_tag) {
            constexpr bool HB = decltype(has_bias_tag)::value;
            constexpr bool SW = decltype(static_w_tag)::value;
            ggml_cuda_kernel_launch(router_gemv_t1_topk<T, n_experts, HB, NW, SW>, params,
                w_data, (const float *) x->data, (float *) mm->data, weights, ids, bias, ticket_counter,
                (int) w->ne[0], s_w, n_expert_used, clamp_val, scale_val, config);
        };
        if (bias) {
            if (static_w) { launch_t1(std::true_type{}, std::true_type{}); }
            else          { launch_t1(std::true_type{}, std::false_type{}); }
        } else {
            if (static_w) { launch_t1(std::false_type{}, std::true_type{}); }
            else          { launch_t1(std::false_type{}, std::false_type{}); }
        }
        return;
    }
    if constexpr (std::is_same_v<T, nv_bfloat16>) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        const int cc = ggml_cuda_info().devices[ctx.device].cc;
        if (cc >= GGML_CUDA_CC_AMPERE && cc < 890 &&
                n_experts == 256 && x->ne[1] >= 2 && x->ne[1] <= 4 && piggy_x_f16 == nullptr &&
                w->ne[0] == 2048 && ((uintptr_t) w_data % 16) == 0 && (s_w % 8) == 0 &&
                ((uintptr_t) x->data % 16) == 0 && (s_x % 4) == 0) {
            const int nt = (int) x->ne[1];
            block_q8_1 * out_q8_swiz = nullptr;
            const int64_t ne10_pad = GGML_PAD(x->ne[0], MATRIX_ROW_PADDING);
            const size_t  q8_bytes = (size_t) nt * ne10_pad * sizeof(block_q8_1) / QK8_1;
            if (ne10_pad == 2048 && x->ne[2] == 1 && x->ne[3] == 1 &&
                    ggml_is_contiguous(x) && x->buffer != nullptr && ggml_cuda_q8_cacheable(ctx, q8_bytes)) {
                out_q8_swiz = reinterpret_cast<block_q8_1 *>(
                    ggml_cuda_q8_cache_claim(ctx, x, GGML_TYPE_IQ4_XS, q8_bytes, ne10_pad));
            }
            const size_t ids_bytes = (size_t) n_experts * (size_t) nt * sizeof(int32_t);
            moe_group_table * out_grp_tbl = (n_expert_used * nt <= 64)
                ? ggml_cuda_moe_group_table_claim(ctx, ids, ids_bytes, n_expert_used, nt)
                : nullptr;
            unsigned int * ticket_counter = ggml_cuda_ticket_counter(ctx, GGML_CUDA_TICKET_ROUTER_TOPK_MOE);
            const dim3 grid(n_experts / 4, 1, 1);
            const dim3 block(WARP_SIZE, 8, 1);
            const ggml_cuda_kernel_launch_params params(grid, block, 0, ctx.stream());
            auto launch_rn = [&](auto has_bias_tag) {
                constexpr bool HB = decltype(has_bias_tag)::value;
                switch (nt) {
                    case 2:
                        ggml_cuda_kernel_launch((router_gemv_multi_topk_bf16_rn<n_experts, HB, 4, 2>), params,
                            w_data, (const float *) x->data, (float *) mm->data, weights, ids, bias, ticket_counter,
                            (int) w->ne[0], s_w, s_x, n_expert_used, clamp_val, scale_val, config, out_q8_swiz, out_grp_tbl);
                        break;
                    case 3:
                        ggml_cuda_kernel_launch((router_gemv_multi_topk_bf16_rn<n_experts, HB, 4, 3>), params,
                            w_data, (const float *) x->data, (float *) mm->data, weights, ids, bias, ticket_counter,
                            (int) w->ne[0], s_w, s_x, n_expert_used, clamp_val, scale_val, config, out_q8_swiz, out_grp_tbl);
                        break;
                    case 4:
                        ggml_cuda_kernel_launch((router_gemv_multi_topk_bf16_rn<n_experts, HB, 4, 4>), params,
                            w_data, (const float *) x->data, (float *) mm->data, weights, ids, bias, ticket_counter,
                            (int) w->ne[0], s_w, s_x, n_expert_used, clamp_val, scale_val, config, out_q8_swiz, out_grp_tbl);
                        break;
                    default: GGML_ABORT("unsupported token count");
                }
            };
            if (bias) { launch_rn(std::true_type{}); }
            else      { launch_rn(std::false_type{}); }
            return;
        }
        if (ampere_mma_available(cc) && cc < 890 &&
                x->ne[1] >= 2 && x->ne[1] <= 8 && (n_experts % 16) == 0 && n_experts >= 128 &&
                w->ne[0] >= 512 && (w->ne[0] % 512) == 0 &&
                ((uintptr_t) w_data % 16) == 0 && (s_w % 8) == 0 &&
                ((uintptr_t) x->data % 16) == 0 && (s_x % 4) == 0) {
            const int k_dim = (int) w->ne[0];
            const int m_tiles = n_experts / 16;
            const int ks_count = 1;
            const int k_per_cta = k_dim;
            const int n_router_ctas = m_tiles;
            const bool do_piggy_x = (piggy_x_f16 != nullptr && k_dim <= 4096);
            const bool do_piggy_shg = (do_piggy_x && piggy_shgate != nullptr && shexp_gate_w != nullptr &&
                shexp_gate_w->ne[0] == k_dim && shexp_gate_w->ne[1] == 1 &&
                (shexp_gate_w->type == GGML_TYPE_BF16 || shexp_gate_w->type == GGML_TYPE_F32) &&
                (((uintptr_t) shexp_gate_w->data & (shexp_gate_w->type == GGML_TYPE_BF16 ? 7U : 15U)) == 0U));
            const int total_ctas = n_router_ctas + (do_piggy_x ? (int) x->ne[1] : 0);

            float * partials_d = nullptr;
            unsigned int * ticket_counter = ggml_cuda_ticket_counter(ctx, GGML_CUDA_TICKET_ROUTER_TOPK_MOE);
            const dim3 grid((unsigned) total_ctas, 1, 1);
            const dim3 block(WARP_SIZE, 8, 1);
            const ggml_cuda_kernel_launch_params params(grid, block, 0, ctx.stream());
            const auto launch_mma = [&](auto kernel) {
                ggml_cuda_kernel_launch(kernel, params, w_data, (const float *) x->data, partials_d,
                    (float *) mm->data, weights, ids, bias, ticket_counter,
                    k_dim, k_per_cta, ks_count, n_router_ctas, s_w, s_x, n_expert_used, clamp_val,
                    scale_val, config,
                    do_piggy_x ? piggy_x_f16 : nullptr,
                    do_piggy_shg ? shexp_gate_w->data : nullptr,
                    do_piggy_shg ? piggy_shgate : nullptr,
                    do_piggy_shg && shexp_gate_w->type == GGML_TYPE_BF16);
            };
            const auto launch_mma_ncols = [&](auto has_bias_tag) {
                constexpr bool has_bias = decltype(has_bias_tag)::value;
                switch (x->ne[1]) {
                    case 2: launch_mma(router_gemv_multi_topk_bf16_mma<n_experts, has_bias, 2, 16>); break;
                    case 3: launch_mma(router_gemv_multi_topk_bf16_mma<n_experts, has_bias, 3, 16>); break;
                    case 4: launch_mma(router_gemv_multi_topk_bf16_mma<n_experts, has_bias, 4, 16>); break;
                    case 5: launch_mma(router_gemv_multi_topk_bf16_mma<n_experts, has_bias, 5, 16>); break;
                    case 6: launch_mma(router_gemv_multi_topk_bf16_mma<n_experts, has_bias, 6, 16>); break;
                    case 7: launch_mma(router_gemv_multi_topk_bf16_mma<n_experts, has_bias, 7, 16>); break;
                    case 8: launch_mma(router_gemv_multi_topk_bf16_mma<n_experts, has_bias, 8, 16>); break;
                    default: GGML_ABORT("unsupported token count");
                }
            };
            if (bias) { launch_mma_ncols(std::true_type{}); }
            else      { launch_mma_ncols(std::false_type{}); }
            if (piggy_did_x_f16) { *piggy_did_x_f16 = do_piggy_x; }
            if (piggy_did_shg)   { *piggy_did_shg   = do_piggy_shg; }
            return;
        }
#else
        GGML_UNUSED_VARS(shexp_gate_w, piggy_x_f16, piggy_shgate, piggy_did_x_f16, piggy_did_shg);
#endif
        if (x->ne[1] >= 2 && x->ne[1] <= 8 && (n_experts % 2) == 0 && n_experts >= 128 &&
                (w->ne[0] % 8) == 0 && ((uintptr_t) w_data % 16) == 0 &&
                (s_w % 8) == 0 && ((uintptr_t) x->data % 16) == 0 && (s_x % 4) == 0) {
            const int nt = (int) x->ne[1];
            block_q8_1 * out_q8_swiz = nullptr;
            moe_group_table * out_grp_tbl = nullptr;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
            const int64_t ne10_pad = GGML_PAD(x->ne[0], MATRIX_ROW_PADDING);
            const size_t  q8_bytes = (size_t) nt * ne10_pad * sizeof(block_q8_1) / QK8_1;
            if (n_experts >= 128 && w->ne[0] == 2048 && ne10_pad == 2048 && x->ne[2] == 1 && x->ne[3] == 1 &&
                    ggml_is_contiguous(x) && x->buffer != nullptr && ggml_cuda_q8_cacheable(ctx, q8_bytes)) {
                out_q8_swiz = reinterpret_cast<block_q8_1 *>(
                    ggml_cuda_q8_cache_claim(ctx, x, GGML_TYPE_IQ4_XS, q8_bytes, ne10_pad));
            }
            const size_t ids_bytes = (size_t) n_experts * (size_t) nt * sizeof(int32_t);
            if (n_expert_used * nt <= 64) {
                out_grp_tbl = ggml_cuda_moe_group_table_claim(ctx, ids, ids_bytes, n_expert_used, nt);
            }
#endif
            unsigned int * ticket_counter = ggml_cuda_ticket_counter(ctx, GGML_CUDA_TICKET_ROUTER_TOPK_MOE);
            const dim3 grid(n_experts / 2, 1, 1);
            const dim3 block(WARP_SIZE, 8, 1);
            const ggml_cuda_kernel_launch_params params(grid, block, 0, ctx.stream());
            const auto launch_r2 = [&](auto kernel) {
                ggml_cuda_kernel_launch(kernel, params, w_data, (const float *) x->data, (float *) mm->data,
                    weights, ids, bias, ticket_counter, (int) w->ne[0], s_w, s_x, n_expert_used, clamp_val,
                    scale_val, config, out_q8_swiz, out_grp_tbl);
            };
            const bool fast_top8 = (WARP_SIZE == 32 && n_experts == 256 && !bias && n_expert_used == 8 && config.with_norm &&
                    !config.use_sigmoid && !config.use_sqrt_softplus && !config.delayed_softmax &&
                    config.norm_bias == 0.0f && clamp_val <= 0.015625f);
            const auto launch_r2_ncols = [&](auto has_bias_tag, auto static_w_tag, auto fast8_tag) {
                constexpr bool has_bias = decltype(has_bias_tag)::value;
                constexpr bool sw       = decltype(static_w_tag)::value;
                constexpr bool f8       = decltype(fast8_tag)::value;
                switch (x->ne[1]) {
                    case 2: launch_r2(router_gemv_multi_topk_bf16_r2<n_experts, has_bias, 2, sw, f8>); break;
                    case 3: launch_r2(router_gemv_multi_topk_bf16_r2<n_experts, has_bias, 3, sw, f8>); break;
                    case 4: launch_r2(router_gemv_multi_topk_bf16_r2<n_experts, has_bias, 4, sw, f8>); break;
                    case 5: launch_r2(router_gemv_multi_topk_bf16_r2<n_experts, has_bias, 5, sw, f8>); break;
                    case 6: launch_r2(router_gemv_multi_topk_bf16_r2<n_experts, has_bias, 6, sw, f8>); break;
                    case 7: launch_r2(router_gemv_multi_topk_bf16_r2<n_experts, has_bias, 7, sw, f8>); break;
                    case 8: launch_r2(router_gemv_multi_topk_bf16_r2<n_experts, has_bias, 8, sw, f8>); break;
                    default: GGML_ABORT("unsupported token count");
                }
            };
            if (bias) {
                if (static_w) { launch_r2_ncols(std::true_type{}, std::true_type{}, std::false_type{}); }
                else          { launch_r2_ncols(std::true_type{}, std::false_type{}, std::false_type{}); }
            } else if (fast_top8) {
                if (static_w) { launch_r2_ncols(std::false_type{}, std::true_type{}, std::true_type{}); }
                else          { launch_r2_ncols(std::false_type{}, std::false_type{}, std::true_type{}); }
            } else {
                if (static_w) { launch_r2_ncols(std::false_type{}, std::true_type{}, std::false_type{}); }
                else          { launch_r2_ncols(std::false_type{}, std::false_type{}, std::false_type{}); }
            }
            return;
        }
    }
    if (x->ne[1] > 4) {
        unsigned int * ticket_counter = ggml_cuda_ticket_counter(ctx, GGML_CUDA_TICKET_ROUTER_TOPK_MOE);
        const dim3 grid(n_experts, 1, 1);
        const dim3 block(WARP_SIZE, 8, 1);
        const ggml_cuda_kernel_launch_params params(grid, block, 0, ctx.stream());
        const auto launch_m = [&](auto kernel) {
            ggml_cuda_kernel_launch(kernel, params, w_data, (const float *) x->data, (float *) mm->data,
                weights, ids, bias, ticket_counter, (int) w->ne[0], s_w, s_x, n_expert_used, clamp_val, scale_val,
                config);
        };
        const auto launch_m_ncols = [&](auto has_bias_tag, auto static_w_tag) {
            constexpr bool has_bias = decltype(has_bias_tag)::value;
            constexpr bool sw       = decltype(static_w_tag)::value;
            switch (x->ne[1]) {
                case 5: launch_m(router_gemv_multi_topk<T, n_experts, has_bias, 5, sw>); break;
                case 6: launch_m(router_gemv_multi_topk<T, n_experts, has_bias, 6, sw>); break;
                case 7: launch_m(router_gemv_multi_topk<T, n_experts, has_bias, 7, sw>); break;
                case 8: launch_m(router_gemv_multi_topk<T, n_experts, has_bias, 8, sw>); break;
                default: GGML_ABORT("unsupported token count");
            }
        };
        if (bias) {
            if (static_w) { launch_m_ncols(std::true_type{}, std::true_type{}); }
            else          { launch_m_ncols(std::true_type{}, std::false_type{}); }
        } else {
            if (static_w) { launch_m_ncols(std::false_type{}, std::true_type{}); }
            else          { launch_m_ncols(std::false_type{}, std::false_type{}); }
        }
        return;
    }
    unsigned int * ticket_counter = ggml_cuda_ticket_counter(ctx, GGML_CUDA_TICKET_ROUTER_TOPK_MOE);
    const int           nwarps = ROUTER_TOPK_MOE_WARPS;
    const dim3 grid((n_experts + nwarps - 1) / nwarps, 1, 1);
    const dim3 block(WARP_SIZE, nwarps, 1);
    const ggml_cuda_kernel_launch_params params(grid, block, 0, ctx.stream());
    const auto launch = [&](auto kernel) {
        ggml_cuda_kernel_launch(kernel, params, w_data, (const float *) x->data, (float *) mm->data,
            weights, ids, bias, ticket_counter, (int) w->ne[0], s_w, s_x, n_expert_used, clamp_val, scale_val,
            config);
    };
    const auto launch_ncols = [&](auto has_bias_tag) {
        constexpr bool has_bias = decltype(has_bias_tag)::value;
        switch (x->ne[1]) {
            case 2: launch(router_topk_moe_cuda<T, n_experts, has_bias, 2, ROUTER_TOPK_MOE_WARPS>); break;
            case 3: launch(router_topk_moe_cuda<T, n_experts, has_bias, 3, ROUTER_TOPK_MOE_WARPS>); break;
            case 4: launch(router_topk_moe_cuda<T, n_experts, has_bias, 4, ROUTER_TOPK_MOE_WARPS>); break;
            default: GGML_ABORT("unsupported token count");
        }
    };
    if (bias) {
        launch_ncols(std::true_type{});
    } else {
        launch_ncols(std::false_type{});
    }
}

template <typename T>
static void dispatch_router_topk_moe_cuda(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, float * weights,
        int32_t * ids, const float * bias, int n_expert_used, float clamp_val, float scale_val,
        const topk_moe_config & config, const T * w_override = nullptr,
        const ggml_tensor * shexp_gate_w = nullptr, half * piggy_x_f16 = nullptr,
        float * piggy_shgate = nullptr, bool * piggy_did_x_f16 = nullptr, bool * piggy_did_shg = nullptr) {
    switch (mm->ne[0]) {
        case 128: launch_router_topk_moe_cuda<T, 128>(ctx, mm, weights, ids, bias, n_expert_used, clamp_val, scale_val, config, w_override, shexp_gate_w, piggy_x_f16, piggy_shgate, piggy_did_x_f16, piggy_did_shg); break;
        case 256: launch_router_topk_moe_cuda<T, 256>(ctx, mm, weights, ids, bias, n_expert_used, clamp_val, scale_val, config, w_override, shexp_gate_w, piggy_x_f16, piggy_shgate, piggy_did_x_f16, piggy_did_shg); break;
        case 288: launch_router_topk_moe_cuda<T, 288>(ctx, mm, weights, ids, bias, n_expert_used, clamp_val, scale_val, config, w_override, shexp_gate_w, piggy_x_f16, piggy_shgate, piggy_did_x_f16, piggy_did_shg); break;
        case 512: launch_router_topk_moe_cuda<T, 512>(ctx, mm, weights, ids, bias, n_expert_used, clamp_val, scale_val, config, w_override, shexp_gate_w, piggy_x_f16, piggy_shgate, piggy_did_x_f16, piggy_did_shg); break;
        default: GGML_ABORT("unsupported expert count");
    }
}

void ggml_cuda_op_router_topk_moe(ggml_backend_cuda_context &     ctx,
                                  const ggml_tensor *             mm,
                                  ggml_tensor *                   weights,
                                  ggml_tensor *                   ids,
                                  const ggml_tensor *             clamp,
                                  const ggml_tensor *             scale,
                                  const ggml_tensor *             bias,
                                  const ggml_cuda_topk_moe_args & args,
                                  const ggml_tensor *             shexp_gate_w,
                                  half *                          piggy_x_f16,
                                  float *                         piggy_shgate,
                                  bool *                          piggy_did_x_f16,
                                  bool *                          piggy_did_shg) {
    GGML_ASSERT(weights->type == GGML_TYPE_F32 && ids->type == GGML_TYPE_I32);
    GGML_ASSERT(ids->nb[1] / ggml_type_size(ids->type) == (size_t) mm->ne[0]);
    if (piggy_did_x_f16) { *piggy_did_x_f16 = false; }
    if (piggy_did_shg)   { *piggy_did_shg   = false; }

    float clamp_val;
    float scale_val;
    const topk_moe_config config = topk_moe_make_config(args, clamp, scale, clamp_val, scale_val);

    float *       weights_d     = (float *) weights->data;
    int32_t *     ids_d         = (int32_t *) ids->data;
    const float * bias_d        = bias ? (const float *) bias->data : nullptr;
    const int     n_expert_used = weights->ne[1];

    switch (mm->src[0]->type) {
        case GGML_TYPE_F16:  dispatch_router_topk_moe_cuda<half>       (ctx, mm, weights_d, ids_d, bias_d, n_expert_used, clamp_val, scale_val, config); break;
        case GGML_TYPE_BF16: dispatch_router_topk_moe_cuda<nv_bfloat16>(ctx, mm, weights_d, ids_d, bias_d, n_expert_used, clamp_val, scale_val, config, nullptr, shexp_gate_w, piggy_x_f16, piggy_shgate, piggy_did_x_f16, piggy_did_shg); break;
        case GGML_TYPE_F32: {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
            // Exact-BF16 weight substitution for T=1..8 (weights verified bit-exact in BF16;
            // r2 accumulates in F32 with 8-element vectorized loads).
            const int64_t n_tok = mm->src[1]->ne[1];
            const nv_bfloat16 * bf16_w = (n_tok >= 1 && n_tok <= 8)
                ? ggml_cuda_router_get_exact_bf16_weight(ctx, mm->src[0])
                : nullptr;
            if (bf16_w != nullptr) {
                dispatch_router_topk_moe_cuda<nv_bfloat16>(ctx, mm, weights_d, ids_d, bias_d, n_expert_used, clamp_val, scale_val, config, bf16_w, shexp_gate_w, piggy_x_f16, piggy_shgate, piggy_did_x_f16, piggy_did_shg);
                break;
            }
#endif
            dispatch_router_topk_moe_cuda<float>(ctx, mm, weights_d, ids_d, bias_d, n_expert_used, clamp_val, scale_val, config);
            break;
        }
        default: GGML_ABORT("unsupported router weight type");
    }
}

void ggml_cuda_op_topk_moe(ggml_backend_cuda_context &     ctx,
                           const ggml_tensor *             logits,
                           ggml_tensor *                   weights,
                           ggml_tensor *                   ids,
                           const ggml_tensor *             clamp,
                           const ggml_tensor *             scale,
                           const ggml_tensor *             bias,
                           const ggml_cuda_topk_moe_args & args) {
    GGML_ASSERT(logits->type == GGML_TYPE_F32);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(ids->type == GGML_TYPE_I32);

    const int n_experts = logits->ne[0];
    const int n_rows    = logits->ne[1];

    const float * logits_d  = (const float *) logits->data;
    float *       weights_d = (float *) weights->data;
    int32_t *     ids_d     = (int32_t *) ids->data;
    float *       bias_d    = bias ? (float *) bias->data : nullptr;

    GGML_ASSERT(ids->nb[1] / ggml_type_size(ids->type) == (size_t) n_experts);

    const int n_expert_used = weights->ne[1];

    float clamp_val;
    float scale_val;
    const topk_moe_config config    = topk_moe_make_config(args, clamp, scale, clamp_val, scale_val);
    const bool            with_norm = config.with_norm;

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    // Compact routing IDs expose this fusion from 256-row prefill batches
    // on both SM75 and SM86; preserve the unfused router's ordered arithmetic.
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if ((cc == 860 || cc == 750) && n_rows >= 256 &&
            n_experts == 512 && n_expert_used > 0 && n_expert_used <= 32 &&
            args.softmax && with_norm && !args.norm_bias && !args.sigmoid && !args.sqrt_softplus &&
            !args.delayed_softmax && !bias && !scale) {
        topk_moe_softmax512_prefill<<<n_rows, 512, 0, ctx.stream()>>>(
                logits_d, weights_d, ids_d, n_expert_used, clamp_val);
        return;
    }
#endif

    if (bias) {
        launch_topk_moe_cuda<true>(ctx, logits_d, weights_d, ids_d, bias_d, n_rows, n_experts, n_expert_used, clamp_val,
                             scale_val, config);
    } else {
        launch_topk_moe_cuda<false>(ctx, logits_d, weights_d, ids_d, bias_d, n_rows, n_experts, n_expert_used, clamp_val,
                             scale_val, config);
    }
}

bool ggml_cuda_should_use_topk_moe(const ggml_tensor * gating_op,
                                   const ggml_tensor * weights,
                                   const ggml_tensor * logits,
                                   const ggml_tensor * ids) {
    // must match an instantiation of launch_topk_moe_cuda: a power of 2 up to 512,
    // or one of the non-power-of-2 expert counts of supported models
    const int n_expert = ids->nb[1] / ids->nb[0];
    if (((n_expert & (n_expert - 1)) != 0 || n_expert > 512) && n_expert != 288 && n_expert != 384 && n_expert != 576) {
        return false;
    }

    if (!ggml_is_contiguous(weights) || !ggml_is_contiguous(logits)) {
        return false;
    }

    if (gating_op->op == GGML_OP_SOFT_MAX) {
        const ggml_tensor * softmax  = gating_op;
        float               scale    = 1.0f;
        float               max_bias = 0.0f;

        memcpy(&scale, (const float *) softmax->op_params + 0, sizeof(float));
        memcpy(&max_bias, (const float *) softmax->op_params + 1, sizeof(float));

        if (!ggml_is_contiguous(softmax->src[0])) {
            return false;
        }

        if (scale != 1.0f || max_bias != 0.0f) {
            return false;
        }

        // don't fuse when masks or sinks are present
        if (softmax->src[1] || softmax->src[2]) {
            return false;
        }
    } else if (gating_op->op == GGML_OP_UNARY) {
        ggml_unary_op op = ggml_get_unary_op(gating_op);

        if (op != GGML_UNARY_OP_SIGMOID && op != GGML_UNARY_OP_SOFTPLUS) {
            return false;
        }
    }

    return true;
}
