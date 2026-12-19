#include "norm.cuh"
#include "gdn-norm.cuh"
#include "mmvq.cuh"
#include "unary.cuh"
#include "fp8-channel-bf16.cuh"
#include <cstdint>
#include <mutex>
#include <vector>

// Decode-only, one complete normalization row per block. Load both inputs
// before the reduction barrier so an exactly in-place F32 output is safe.
// The gate goes through SiLU, or through a sigmoid with sigmoid_gate.
template <int block_size, typename dst_t>
static __global__ void rms_norm_silu_f32(
        const float * x, const float * gamma, const float * gate, dst_t * dst, half * dst_f16,
        int ncols, int64_t gate_stride, int64_t gate_channel, int64_t gate_sample, float eps, bool sigmoid_gate) {
    const int col = threadIdx.x;
    const int row = (blockIdx.z*gridDim.y + blockIdx.y)*gridDim.x + blockIdx.x;
    const float g_w = gamma[col];
    ggml_cuda_pdl_sync();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_HOPPER
    asm("" : "+l"(x));
    asm("" : "+l"(gate));
#endif
    x += row*ncols;
    gate += blockIdx.x*gate_stride + blockIdx.y*gate_channel + blockIdx.z*gate_sample;
    const float value = x[col];
    const float z = gate[col];
    float sum = 0.0f;
    sum += value*value;
    __shared__ float shared[32];
    sum = block_reduce<block_reduce_method::SUM, block_size>(sum, shared);
    const float scale = rsqrtf(sum/ncols + eps);
    const float normalized = __fmul_rn(__fmul_rn(scale, value), g_w);
    const float g = sigmoid_gate ? ggml_cuda_op_sigmoid_single(z) : ggml_cuda_op_silu_single(z);
    const float out_f = __fmul_rn(g, normalized);
    const int64_t out_idx = (int64_t) row * ncols + col;
    dst[out_idx] = dst_t(out_f);
    if constexpr (std::is_same_v<dst_t, float>) {
        if (dst_f16 != nullptr) {
            dst_f16[out_idx] = __float2half_rn(out_f);
        }
    }
    ggml_cuda_pdl_lc();
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// 1-warp/row, 4-rows/CTA vectorized gated RMS norm for ncols == 128.
// Matches rms_norm_mul_bcast_vec4_w4's exact float4 warp reduction order while
// eliminating shared memory, __syncthreads(), and the intermediate global round-trip.
template <typename dst_t>
static __global__ void __launch_bounds__(128) rms_norm_silu_vec4_w4(
        const float * x, const float * __restrict__ gamma,
        const float * gate, dst_t * dst, half * dst_f16,
        const int ncols, const int nrows,
        const int64_t gate_stride, const int64_t gate_channel, const int64_t gate_sample,
        const float eps, const bool sigmoid_gate) {
    const int row       = blockIdx.x * 4 + threadIdx.y;
    const int nchannels = gridDim.y;
    const int channel   = blockIdx.y;
    const int sample    = blockIdx.z;
    const int lane      = threadIdx.x;
    const int n4        = ncols >> 2;

    ggml_cuda_pdl_sync();

    if (row >= nrows) {
        ggml_cuda_pdl_lc();
        return;
    }

    const int64_t flat_row = (int64_t(sample)*nchannels + channel)*nrows + row;
    const float4 * x4     = reinterpret_cast<const float4 *>(x + flat_row * ncols);
    const float4 * gamma4 = reinterpret_cast<const float4 *>(gamma);
    const float4 * gate4  = reinterpret_cast<const float4 *>(
        gate + int64_t(row)*gate_stride + int64_t(channel)*gate_channel + int64_t(sample)*gate_sample);
    dst_t * dst_row       = dst + flat_row * ncols;

    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 g = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float ss = 0.0f;
    if (lane < n4) {
        v  = x4[lane];
        g  = gamma4[lane];
        z  = gate4[lane];
        ss = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    ss = warp_reduce_sum<WARP_SIZE>(ss);
    const float scale = rsqrtf(ss / float(ncols) + eps);

    if (lane < n4) {
        const float gx = sigmoid_gate ? ggml_cuda_op_sigmoid_single(z.x) : ggml_cuda_op_silu_single(z.x);
        const float gy = sigmoid_gate ? ggml_cuda_op_sigmoid_single(z.y) : ggml_cuda_op_silu_single(z.y);
        const float gz = sigmoid_gate ? ggml_cuda_op_sigmoid_single(z.z) : ggml_cuda_op_silu_single(z.z);
        const float gw = sigmoid_gate ? ggml_cuda_op_sigmoid_single(z.w) : ggml_cuda_op_silu_single(z.w);
        const float ox = __fmul_rn(gx, __fmul_rn(__fmul_rn(scale, v.x), g.x));
        const float oy = __fmul_rn(gy, __fmul_rn(__fmul_rn(scale, v.y), g.y));
        const float oz = __fmul_rn(gz, __fmul_rn(__fmul_rn(scale, v.z), g.z));
        const float ow = __fmul_rn(gw, __fmul_rn(__fmul_rn(scale, v.w), g.w));
        if constexpr (std::is_same_v<dst_t, nv_bfloat16>) {
            const nv_bfloat162 b0 = __floats2bfloat162_rn(ox, oy);
            const nv_bfloat162 b1 = __floats2bfloat162_rn(oz, ow);
            uint2 packed;
            packed.x = *reinterpret_cast<const uint32_t *>(&b0);
            packed.y = *reinterpret_cast<const uint32_t *>(&b1);
            reinterpret_cast<uint2 *>(dst_row)[lane] = packed;
        } else {
            reinterpret_cast<float4 *>(dst_row)[lane] = make_float4(ox, oy, oz, ow);
            if (dst_f16 != nullptr) {
                const __half2 h0 = __float22half2_rn(make_float2(ox, oy));
                const __half2 h1 = __float22half2_rn(make_float2(oz, ow));
                uint2 packed;
                packed.x = *reinterpret_cast<const uint32_t *>(&h0);
                packed.y = *reinterpret_cast<const uint32_t *>(&h1);
                reinterpret_cast<uint2 *>(dst_f16 + flat_row * ncols)[lane] = packed;
            }
        }
    }
    ggml_cuda_pdl_lc();
}
#endif

template <typename dst_t>
static void rms_norm_silu_cuda(ggml_backend_cuda_context & ctx, const ggml_tensor * x,
        const ggml_tensor * gamma, const ggml_tensor * gate, ggml_tensor * dst, float eps, bool sigmoid_gate) {
    half * dst_f16 = nullptr;
    int64_t dst_elems = 0;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if constexpr (std::is_same_v<dst_t, float>) {
        const int cc = ggml_cuda_info().devices[ctx.device].cc;
        if (cc >= GGML_CUDA_CC_AMPERE && cc < 890 && ctx.curr_stream_no == 0 &&
                dst->type == GGML_TYPE_F32 && ggml_is_contiguous(dst) &&
                x->ne[2] >= 1 && x->ne[2] <= 16 && x->ne[3] == 1) {
            dst_elems = ggml_nelements(dst);
            dst_f16 = static_cast<half *>(ggml_cuda_hc_mix_f16_acquire(ctx, dst_elems, ctx.stream()));
        }
    }
#endif
    const int64_t gs = gate->nb[1]/sizeof(float);
    const int64_t gc = gate->nb[2]/sizeof(float);
    const int64_t gp = gate->nb[3]/sizeof(float);
    if (x->ne[0] == 128) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        const int64_t total_rows = x->ne[1] * x->ne[2] * x->ne[3];
        const uintptr_t dst_mask = std::is_same_v<dst_t, nv_bfloat16> ? 7 : 15;
        const bool vec4_ok = x->ne[1] >= 4 && total_rows >= 16 &&
            (gs % 4) == 0 && (gc % 4) == 0 && (gp % 4) == 0 &&
            (((uintptr_t(x->data) | uintptr_t(gamma->data) | uintptr_t(gate->data)) & 15) == 0) &&
            ((uintptr_t(dst->data) & dst_mask) == 0) &&
            (dst_f16 == nullptr || ((uintptr_t(dst_f16) & 7) == 0));
        if (vec4_ok) {
            const dim3 g4((x->ne[1] + 3) / 4, x->ne[2], x->ne[3]);
            const ggml_cuda_kernel_launch_params params(g4, dim3(32, 4, 1), 0, ctx.stream());
            ggml_cuda_kernel_launch(rms_norm_silu_vec4_w4<dst_t>, params,
                static_cast<const float *>(x->data), static_cast<const float *>(gamma->data),
                static_cast<const float *>(gate->data), static_cast<dst_t *>(dst->data), dst_f16,
                (int) x->ne[0], (int) x->ne[1], gs, gc, gp, eps, sigmoid_gate);
        } else
#endif
        {
            const ggml_cuda_kernel_launch_params params(dim3(x->ne[1], x->ne[2], x->ne[3]), dim3(128), 0, ctx.stream());
            ggml_cuda_kernel_launch(rms_norm_silu_f32<128, dst_t>, params,
                static_cast<const float *>(x->data), static_cast<const float *>(gamma->data),
                static_cast<const float *>(gate->data), static_cast<dst_t *>(dst->data), dst_f16,
                (int) x->ne[0], gs, gc, gp, eps, sigmoid_gate);
        }
    } else {
        const ggml_cuda_kernel_launch_params params(dim3(x->ne[1], x->ne[2], x->ne[3]), dim3(256), 0, ctx.stream());
        ggml_cuda_kernel_launch(rms_norm_silu_f32<256, dst_t>, params,
            static_cast<const float *>(x->data), static_cast<const float *>(gamma->data),
            static_cast<const float *>(gate->data), static_cast<dst_t *>(dst->data), dst_f16,
            (int) x->ne[0], gs, gc, gp, eps, sigmoid_gate);
    }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (dst_f16 != nullptr) {
        ggml_cuda_hc_mix_f16_publish(ctx, dst, ctx.curr_stream_no, dst_f16, dst_elems);
    }
#endif
}

void ggml_cuda_op_rms_norm_silu(
        ggml_backend_cuda_context & ctx, const ggml_tensor * rms,
        const ggml_tensor * gamma, const ggml_tensor * gate, ggml_tensor * dst,
        const ggml_tensor * bf16_activation, bool sigmoid_gate) {
    const ggml_tensor * x = rms->src[0];
    float eps;
    memcpy(&eps, rms->op_params, sizeof(eps));
    GGML_ASSERT((x->ne[0] == 128 || x->ne[0] == 256) && ggml_is_contiguous(x));
#if !defined(GGML_USE_HIP)
    if (bf16_activation != nullptr) {
        rms_norm_silu_cuda<nv_bfloat16>(ctx, x, gamma, gate, dst, eps, sigmoid_gate);
        ctx.humming_bf16_activations.insert(bf16_activation);
    } else
#else
    GGML_UNUSED(bf16_activation);
#endif
    {
        rms_norm_silu_cuda<float>(ctx, x, gamma, gate, dst, eps, sigmoid_gate);
    }
    CUDA_CHECK(cudaGetLastError());
}

// gamma/beta, when set, fold a following per-column MUL/ADD with the unfused roundings.
template <int block_size>
static __global__ void norm_f32(
        const float * x, float * dst, const int ncols, const int64_t stride_row, const int64_t stride_channel,
        const int64_t stride_sample, const float eps, const float * gamma, const float * beta) {
    const int nrows     = gridDim.x;
    const int nchannels = gridDim.y;

    const int row       = blockIdx.x;
    const int channel   = blockIdx.y;
    const int sample    = blockIdx.z;
    const int tid       = threadIdx.x;

    x   += sample*stride_sample + channel*stride_channel + row*stride_row;
    dst += ((sample*nchannels + channel)*nrows + row)*ncols;

    float2 mean_var = make_float2(0.0f, 0.0f);

    ggml_cuda_pdl_sync();
    for (int col = tid; col < ncols; col += block_size) {
        const float xi = x[col];
        mean_var.x += xi;
        mean_var.y += xi * xi;
    }

    // sum up partial sums
    extern __shared__ float2 s_sum2[];
    mean_var = block_reduce<block_reduce_method::SUM, block_size>(mean_var, s_sum2);

    const float mean = mean_var.x / ncols;
    const float var = mean_var.y / ncols - mean * mean;
    const float inv_std = rsqrtf(var + eps);

    for (int col = tid; col < ncols; col += block_size) {
        float v = (x[col] - mean) * inv_std;
        if (gamma != nullptr) {
            v = __fmul_rn(v, gamma[col]);
        }
        if (beta != nullptr) {
            v = __fadd_rn(v, beta[col]);
        }
        dst[col] = v;
    }
}

template <int block_size>
static __global__ void group_norm_f32(const float * x, float * dst, const int group_size, const int ne_elements, const float eps) {
    // blockIdx.x: num_groups idx
    // threadIdx.x: block_size idx
    const int start =     blockIdx.x*group_size + threadIdx.x;
    const int end   = min(blockIdx.x*group_size + group_size,  ne_elements);

    float tmp = 0.0f; // partial sum for thread in warp

    ggml_cuda_pdl_sync();
    for (int j = start; j < end; j += block_size) {
        tmp += x[j];
    }

    extern __shared__ float s_sum[];
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

    const float mean = tmp / group_size;
    tmp = 0.0f;

    for (int j = start; j < end; j += block_size) {
        const float xi = x[j] - mean;
        dst[j] = xi;
        tmp += xi * xi;
    }

    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum + 32);

    const float variance = tmp / group_size;
    const float scale = rsqrtf(variance + eps);
    for (int j = start; j < end; j += block_size) {
        dst[j] *= scale;
    }
}

template <int block_size, bool do_multiply = false, bool do_add = false, bool do_scale = false>
static __global__ void rms_norm_f32(const float * x,
                                    float *       dst,
                                    const int     ncols,
                                    const int64_t stride_row,
                                    const int64_t stride_channel,
                                    const int64_t stride_sample,
                                    const float   eps,
                                    const float * mul                  = nullptr,
                                    const int64_t mul_stride_row       = 0,
                                    const int64_t mul_stride_channel   = 0,
                                    const int64_t mul_stride_sample    = 0,
                                    const uint3   mul_ncols_packed     = make_uint3(0, 0, 0),
                                    const uint3   mul_nrows_packed     = make_uint3(0, 0, 0),
                                    const uint3   mul_nchannels_packed = make_uint3(0, 0, 0),
                                    const uint3   mul_nsamples_packed  = make_uint3(0, 0, 0),
                                    const float * add                  = nullptr,
                                    const int64_t add_stride_row       = 0,
                                    const int64_t add_stride_channel   = 0,
                                    const int64_t add_stride_sample    = 0,
                                    const uint3   add_ncols_packed     = make_uint3(0, 0, 0),
                                    const uint3   add_nrows_packed     = make_uint3(0, 0, 0),
                                    const uint3   add_nchannels_packed = make_uint3(0, 0, 0),
                                    const uint3   add_nsamples_packed  = make_uint3(0, 0, 0),
                                    const float   scale_out            = 1.0f) {
    ggml_cuda_pdl_lc();
    const int nrows     = gridDim.x;
    const int nchannels = gridDim.y;

    const int row       = blockIdx.x;
    const int channel   = blockIdx.y;
    const int sample    = blockIdx.z;
    const int tid       = threadIdx.x;

    static_assert(!do_add || do_multiply, "fusing add is not supported without multiplying");
    static_assert(!do_scale || !do_multiply, "fusing scale is not supported with multiplying");

    x   += sample*stride_sample + channel*stride_channel + row*stride_row;
    dst += ((sample*nchannels + channel)*nrows + row)*ncols;

    if constexpr (do_multiply) {
        const uint32_t mul_row     = fastmodulo(row, mul_nrows_packed);
        const uint32_t mul_channel = fastmodulo(channel, mul_nchannels_packed);
        const uint32_t mul_sample  = fastmodulo(sample, mul_nsamples_packed);
        mul += mul_sample * mul_stride_sample + mul_channel * mul_stride_channel + mul_row * mul_stride_row;
    }

    if constexpr (do_add) {
        const int add_row     = fastmodulo(row, add_nrows_packed);
        const int add_channel = fastmodulo(channel, add_nchannels_packed);
        const int add_sample  = fastmodulo(sample, add_nsamples_packed);
        add += add_sample * add_stride_sample + add_channel * add_stride_channel + add_row * add_stride_row;
    }

    float tmp = 0.0f; // partial sum for thread in warp

    ggml_cuda_pdl_sync();
    for (int col = tid; col < ncols; col += block_size) {
        const float xi = x[col];
        tmp += xi * xi;
    }

    // sum up partial sums
    extern __shared__ float s_sum[];
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

    const float mean = tmp / ncols;
    const float scale = rsqrtf(mean + eps);

    for (int col = tid; col < ncols; col += block_size) {
        if constexpr (do_multiply && do_add) {
            const int mul_col = fastmodulo(col, mul_ncols_packed);
            const int add_col = fastmodulo(col, add_ncols_packed);
            dst[col]          = scale * x[col] * mul[mul_col] + add[add_col];
        } else if constexpr (do_multiply) {
            const int mul_col = fastmodulo(col, mul_ncols_packed);
            dst[col]          = scale * x[col] * mul[mul_col];
        } else if constexpr (do_scale) {
            dst[col] = scale_out * (scale * x[col]);
        } else {
            dst[col] = scale * x[col];
        }
    }
}

struct rms_residual_input {
    const float * x;
    const float * y;
    float * sum;
};

// Lean fast-path for the common fused rms_norm+mul: `mul` is a contiguous per-column
// weight broadcast across all rows/channels/samples, with no add. The minimal parameter
// list keeps register pressure low (recovering occupancy on the 1024-thread block that the
// general rms_norm_f32 loses), and indexing mul[col] directly drops the per-element
// fastmodulo. Reduction is the identical block_reduce<SUM> as the general kernel, so output
// is bit-for-bit the same in this case.
template <int block_size, typename dst_t = float, int cached_values = 0, typename input_t = const float *>
static __global__ void rms_norm_mul_bcast_f32(input_t       input,
                                              const float * mul,
                                              dst_t       * dst,
                                              const int     ncols,
                                              const int64_t stride_row,
                                              const int64_t stride_channel,
                                              const int64_t stride_sample,
                                              const float   eps,
                                              const int64_t mul_stride_row = 0) {
    ggml_cuda_pdl_lc();
    const int nrows     = gridDim.x;
    const int nchannels = gridDim.y;

    const int row     = blockIdx.x;
    const int channel = blockIdx.y;
    const int sample  = blockIdx.z;
    const int tid     = threadIdx.x;

    constexpr bool residual = std::is_same_v<input_t, rms_residual_input>;
    const int64_t offset = sample*stride_sample + channel*stride_channel + row*stride_row;
    const float * x;
    if constexpr (residual) {
        static_assert(cached_values > 0);
        x = input.x + offset;
    } else {
        x = input + offset;
    }
    mul += int64_t(row)*mul_stride_row;
    dst += ((sample*nchannels + channel)*nrows + row)*ncols;

    ggml_cuda_pdl_sync();

    float values[cached_values ? cached_values : 1];
    float gains[cached_values ? cached_values : 1];
    float tmp = 0.0f;
    if constexpr (cached_values > 0) {
#pragma unroll
        for (int i = 0; i < cached_values; ++i) {
            const int col = tid + i*block_size;
            if (col < ncols) {
                values[i] = x[col];
                if constexpr (residual) {
                    values[i] += input.y[offset + col];
                    input.sum[offset + col] = values[i];
                }
                gains[i] = mul[col];
                tmp += values[i] * values[i];
            }
        }
    } else {
        for (int col = tid; col < ncols; col += block_size) {
            const float xi = x[col];
            tmp += xi * xi;
        }
    }

    extern __shared__ float s_sum[];
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

    const float mean  = tmp / ncols;
    const float scale = rsqrtf(mean + eps);

    if constexpr (cached_values > 0) {
#pragma unroll
        for (int i = 0; i < cached_values; ++i) {
            const int col = tid + i*block_size;
            if (col < ncols) {
                dst[col] = scale * values[i] * gains[i];
            }
        }
    } else {
        for (int col = tid; col < ncols; col += block_size) {
            dst[col] = scale * x[col] * mul[col];
        }
    }
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
void ggml_cuda_residual_rms_mul(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    auto * rms = dst->src[0];
    auto * sum = rms->src[0];
    float eps;
    memcpy(&eps, rms->op_params, sizeof(eps));
    const rms_residual_input input{static_cast<const float *>(sum->src[0]->data),
                                   static_cast<const float *>(sum->src[1]->data), static_cast<float *>(sum->data)};
    const ggml_cuda_kernel_launch_params launch{dim3(sum->ne[1]), dim3(1024), 32*sizeof(float), ctx.stream()};
    ggml_cuda_kernel_launch(rms_norm_mul_bcast_f32<1024, float, 5, rms_residual_input>, launch, input,
        static_cast<const float *>(dst->src[1]->data), static_cast<float *>(dst->data),
        int(sum->ne[0]), sum->ne[0], int64_t(0), int64_t(0), eps, int64_t(0));
}
#endif

// RMS-normalize each [ncols] HC stream independently, then apply the flattened
// [nrows*ncols] gamma used by the reshaped HC representation. Keep the two
// multiply roundings explicit: the unfused graph stores RMS_NORM before MUL.
template <int block_size>
static __global__ void rms_norm_mul_grouped_f32(
        const float * x, const float * gamma,
        float * dst, const int ncols,
        const int64_t stride_row, const int64_t stride_channel,
        const int64_t stride_sample, const float eps) {
    const int nrows     = gridDim.x;
    const int nchannels = gridDim.y;
    const int row       = blockIdx.x;
    const int channel   = blockIdx.y;
    const int sample    = blockIdx.z;
    const int tid       = threadIdx.x;

    x     += sample*stride_sample + channel*stride_channel + row*stride_row;
    gamma += int64_t(row)*ncols;
    dst   += ((sample*nchannels + channel)*nrows + row)*ncols;

    float tmp = 0.0f;
    ggml_cuda_pdl_sync();
    for (int col = tid; col < ncols; col += block_size) {
        const float xi = x[col];
        tmp += xi * xi;
    }

    extern __shared__ float s_sum[];
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
    const float mean  = tmp / ncols;
    const float scale = rsqrtf(mean + eps);

    for (int col = tid; col < ncols; col += block_size) {
        const float normalized = __fmul_rn(scale, x[col]);
        dst[col] = __fmul_rn(normalized, gamma[col]);
    }
}
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// 1-pass float4-vectorized rms_norm+mul for prefill (nrows >= 16, ncols % 16 == 0, ncols/4 <= BS*MAX_V4):
// reads x and mul once via 128-bit float4 loads, reduces across BS/32 warps, and writes float4 or packed BF16.
template <int block_size, typename dst_t, int MAX_V4>
static __global__ void rms_norm_mul_bcast_vec4(
        const float * x, const float * mul, dst_t * dst,
        const int ncols, const int64_t stride_row, const int64_t stride_channel,
        const int64_t stride_sample, const float eps, const int64_t mul_stride_row = 0) {
    ggml_cuda_pdl_lc();
    const int nrows     = gridDim.x;
    const int nchannels = gridDim.y;
    const int row       = blockIdx.x;
    const int channel   = blockIdx.y;
    const int sample    = blockIdx.z;
    const int tid       = threadIdx.x;
    const int n4        = ncols / 4;

    const float4 * x4   = reinterpret_cast<const float4 *>(x + int64_t(sample)*stride_sample + int64_t(channel)*stride_channel + int64_t(row)*stride_row);
    const float4 * mul4 = reinterpret_cast<const float4 *>(mul + int64_t(row)*mul_stride_row);
    dst_t * dst_row     = dst + ((int64_t(sample)*nchannels + channel)*nrows + row)*ncols;

    ggml_cuda_pdl_sync();

    float4 xv[MAX_V4];
    float4 mv[MAX_V4];
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < MAX_V4; ++k) {
        const int i4 = tid + k * block_size;
        if (i4 < n4) {
            const float4 v = x4[i4];
            xv[k] = v;
            mv[k] = mul4[i4];
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    }

    constexpr int nwarps = block_size / WARP_SIZE;
    ss = warp_reduce_sum<WARP_SIZE>(ss);
    float scale;
    if constexpr (nwarps == 1) {
        scale = rsqrtf(ss / float(ncols) + eps);
    } else {
        __shared__ float s_sum[nwarps];
        const int warp = tid / WARP_SIZE;
        const int lane = tid % WARP_SIZE;
        if (lane == 0) {
            s_sum[warp] = ss;
        }
        __syncthreads();
        if (warp == 0) {
            float tot = lane < nwarps ? s_sum[lane] : 0.0f;
            tot = warp_reduce_sum<WARP_SIZE>(tot);
            if (lane == 0) {
                s_sum[0] = rsqrtf(tot / float(ncols) + eps);
            }
        }
        __syncthreads();
        scale = s_sum[0];
    }

#pragma unroll
    for (int k = 0; k < MAX_V4; ++k) {
        const int i4 = tid + k * block_size;
        if (i4 < n4) {
            const float4 v = xv[k];
            const float4 g = mv[k];
            if constexpr (std::is_same_v<dst_t, nv_bfloat16>) {
                const nv_bfloat162 b0 = __floats2bfloat162_rn(scale * v.x * g.x, scale * v.y * g.y);
                const nv_bfloat162 b1 = __floats2bfloat162_rn(scale * v.z * g.z, scale * v.w * g.w);
                uint2 packed;
                packed.x = *reinterpret_cast<const uint32_t *>(&b0);
                packed.y = *reinterpret_cast<const uint32_t *>(&b1);
                reinterpret_cast<uint2 *>(dst_row)[i4] = packed;
            } else {
                reinterpret_cast<float4 *>(dst_row)[i4] = make_float4(
                    scale * v.x * g.x, scale * v.y * g.y, scale * v.z * g.z, scale * v.w * g.w);
            }
        }
    }
}

// Wave 20A: 4-warp-per-CTA float4 rms_norm+mul for ncols <= 128 (0-ULP bit-identical to block_size=32,
// doubles occupancy, 4x fewer CTAs, 4x L1 reuse of mul).
template <typename dst_t>
static __global__ void __launch_bounds__(128) rms_norm_mul_bcast_vec4_w4(
        const float * __restrict__ x, const float * __restrict__ mul, dst_t * __restrict__ dst,
        const int ncols, const int nrows, const int64_t stride_row, const int64_t stride_channel,
        const int64_t stride_sample, const float eps, const int64_t mul_stride_row = 0) {
    ggml_cuda_pdl_lc();
    const int row       = blockIdx.x * 4 + threadIdx.y;
    const int nchannels = gridDim.y;
    const int channel   = blockIdx.y;
    const int sample    = blockIdx.z;
    const int lane      = threadIdx.x;
    const int n4        = ncols >> 2;

    ggml_cuda_pdl_sync();

    if (row >= nrows) {
        return;
    }

    const float4 * x4   = reinterpret_cast<const float4 *>(x + int64_t(sample)*stride_sample + int64_t(channel)*stride_channel + int64_t(row)*stride_row);
    const float4 * mul4 = reinterpret_cast<const float4 *>(mul + int64_t(row)*mul_stride_row);
    dst_t * dst_row     = dst + ((int64_t(sample)*nchannels + channel)*nrows + row)*ncols;

    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 g = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float ss = 0.0f;
    if (lane < n4) {
        v  = x4[lane];
        g  = mul4[lane];
        ss = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    ss = warp_reduce_sum<WARP_SIZE>(ss);
    const float scale = rsqrtf(ss / float(ncols) + eps);

    if (lane < n4) {
        if constexpr (std::is_same_v<dst_t, nv_bfloat16>) {
            const nv_bfloat162 b0 = __floats2bfloat162_rn(scale * v.x * g.x, scale * v.y * g.y);
            const nv_bfloat162 b1 = __floats2bfloat162_rn(scale * v.z * g.z, scale * v.w * g.w);
            uint2 packed;
            packed.x = *reinterpret_cast<const uint32_t *>(&b0);
            packed.y = *reinterpret_cast<const uint32_t *>(&b1);
            reinterpret_cast<uint2 *>(dst_row)[lane] = packed;
        } else {
            reinterpret_cast<float4 *>(dst_row)[lane] = make_float4(
                scale * v.x * g.x, scale * v.y * g.y, scale * v.z * g.z, scale * v.w * g.w);
        }
    }
}
#endif

static void rms_norm_mul_bcast_bf16_cuda(
        const float * x, const float * mul, nv_bfloat16 * dst,
        int ncols, int nrows, int nchannels, int nsamples,
        int64_t stride_row, int64_t stride_channel, int64_t stride_sample,
        int mul_nrows, int64_t mul_stride_row,
        float eps, cudaStream_t stream) {
    const dim3 blocks_num(nrows, nchannels, nsamples);
    const int64_t eff_mul_stride_row = mul_nrows > 1 ? mul_stride_row : 0;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const int64_t total_rows = (int64_t) nrows * (int64_t) nchannels * (int64_t) nsamples;
    const bool vec4_ok = total_rows >= 16 && (ncols % 16) == 0 && (ncols / 4) <= 576 &&
        (stride_row % 4) == 0 && (stride_channel % 4) == 0 && (stride_sample % 4) == 0 &&
        (eff_mul_stride_row % 4) == 0 &&
        (((uintptr_t(x) | uintptr_t(mul) | uintptr_t(dst)) & 15) == 0);
    if (vec4_ok) {
        const ggml_cuda_kernel_launch_params lp{blocks_num, dim3(192, 1, 1), 0, stream};
        ggml_cuda_kernel_launch(rms_norm_mul_bcast_vec4<192, nv_bfloat16, 3>, lp,
            x, mul, dst, ncols, stride_row, stride_channel, stride_sample, eps, eff_mul_stride_row);
        return;
    }
#endif
    const int block_size = ncols <= 128 ? 128 : ncols < 1024 ? 256 : 1024;
    const dim3 block_dims(block_size, 1, 1);
    const size_t nbytes_shared = block_size > WARP_SIZE ? 32 * sizeof(float) : 0;
    const ggml_cuda_kernel_launch_params launch_params{blocks_num, block_dims, nbytes_shared, stream};
    if (block_size == 128) {
        ggml_cuda_kernel_launch(rms_norm_mul_bcast_f32<128, nv_bfloat16>, launch_params,
            x, mul, dst, ncols, stride_row, stride_channel, stride_sample, eps, eff_mul_stride_row);
    } else if (block_size == 256) {
        ggml_cuda_kernel_launch(rms_norm_mul_bcast_f32<256, nv_bfloat16>, launch_params,
            x, mul, dst, ncols, stride_row, stride_channel, stride_sample, eps, eff_mul_stride_row);
    } else {
        ggml_cuda_kernel_launch(rms_norm_mul_bcast_f32<1024, nv_bfloat16>, launch_params,
            x, mul, dst, ncols, stride_row, stride_channel, stride_sample, eps, eff_mul_stride_row);
    }
}


template <int block_size>
static __global__ void rms_norm_bf16(const nv_bfloat16 * x,
                                     nv_bfloat16 *       dst,
                                     const int           ncols,
                                     const int64_t       stride_row,
                                     const int64_t       stride_channel,
                                     const int64_t       stride_sample,
                                     const float         eps) {
    const int nrows     = gridDim.x;
    const int nchannels = gridDim.y;

    const int row     = blockIdx.x;
    const int channel = blockIdx.y;
    const int sample  = blockIdx.z;
    const int tid     = threadIdx.x;

    x   += sample*stride_sample + channel*stride_channel + row*stride_row;
    dst += ((sample*nchannels + channel)*nrows + row)*ncols;

    float tmp = 0.0f;

    for (int col = tid; col < ncols; col += block_size) {
        const float xi = __bfloat162float(x[col]);
        tmp += xi * xi;
    }

    extern __shared__ float s_sum[];
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

    const float mean  = tmp / ncols;
    const float scale = rsqrtf(mean + eps);

    for (int col = tid; col < ncols; col += block_size) {
        dst[col] = __float2bfloat16(scale * __bfloat162float(x[col]));
    }
}

template <int block_size>
static __global__ void rms_norm_back_f32(
        const float * grad, const float * xf, float * dst, const int ncols, const float eps) {
    const int row = blockIdx.x*blockDim.y + threadIdx.y;
    const int tid = threadIdx.x;

    grad += int64_t(row)*ncols;
    xf   += int64_t(row)*ncols;
    dst  += int64_t(row)*ncols;

    float sum_xx = 0.0f; // sum for squares of x, equivalent to forward pass
    float sum_xg = 0.0f; // sum for x * gradient, needed because RMS norm mixes inputs

    ggml_cuda_pdl_sync();
    for (int col = tid; col < ncols; col += block_size) {
        const float xfi = xf[col];
        sum_xx += xfi * xfi;
        sum_xg += xfi * grad[col];
    }

    // sum up partial sums
    sum_xx = warp_reduce_sum(sum_xx);
    sum_xg = warp_reduce_sum(sum_xg);
    if constexpr (block_size > WARP_SIZE) {
        static_assert(block_size == 1024, "unexpected block_size");
        __shared__ float s_sum_xx[32];
        __shared__ float s_sum_xg[32];
        const int warp_id = threadIdx.x / WARP_SIZE;
        const int lane_id = threadIdx.x % WARP_SIZE;
        if (lane_id == 0) {
            s_sum_xx[warp_id] = sum_xx;
            s_sum_xg[warp_id] = sum_xg;
        }
        __syncthreads();

        sum_xx = s_sum_xx[lane_id];
        sum_xx = warp_reduce_sum(sum_xx);

        sum_xg = s_sum_xg[lane_id];
        sum_xg = warp_reduce_sum(sum_xg);
    }

    const float mean_eps = sum_xx / ncols + eps;
    const float sum_eps  = sum_xx + ncols*eps;

    const float scale_grad = rsqrtf(mean_eps);
    const float scale_x    = -scale_grad * sum_xg/sum_eps;

    for (int col = tid; col < ncols; col += block_size) {
        dst[col] = scale_grad*grad[col] + scale_x*xf[col];
    }
}

// template <int block_size>
// static __global__ void l2_norm_f32(const float * x, float * dst, const int ncols, const float eps) {
//     const int row = blockIdx.x*blockDim.y + threadIdx.y;
//     const int tid = threadIdx.x;

//     float tmp = 0.0f; // partial sum for thread in warp

//     for (int col = tid; col < ncols; col += block_size) {
//         const float xi = x[row*ncols + col];
//         tmp += xi * xi;
//     }

//     // sum up partial sums
//     tmp = warp_reduce_sum(tmp);
//     if (block_size > WARP_SIZE) {
//         __shared__ float s_sum[32];
//         int warp_id = threadIdx.x / WARP_SIZE;
//         int lane_id = threadIdx.x % WARP_SIZE;
//         if (lane_id == 0) {
//             s_sum[warp_id] = tmp;
//         }
//         __syncthreads();
//         tmp = s_sum[lane_id];
//         tmp = warp_reduce_sum(tmp);
//     }

//     // from https://pytorch.org/docs/stable/generated/torch.nn.functional.normalize.html
//     const float scale = rsqrtf(fmaxf(tmp, eps * eps));

//     for (int col = tid; col < ncols; col += block_size) {
//         dst[row*ncols + col] = scale * x[row*ncols + col];
//     }
// }

template <int block_size>
static __global__ void l2_norm_f32(
        const float * x, float * dst, const int ncols, const int64_t stride_row, const int64_t stride_channel,
        const int64_t stride_sample, const float eps) {
    const int nrows     = gridDim.x;
    const int nchannels = gridDim.y;

    const int row       = blockIdx.x;
    const int channel   = blockIdx.y;
    const int sample    = blockIdx.z;
    const int tid       = threadIdx.x;

    x   += sample*stride_sample + channel*stride_channel + row*stride_row;
    dst += ((sample*nchannels + channel)*nrows + row)*ncols;

    float tmp = 0.0f; // partial sum for thread in warp

    ggml_cuda_pdl_sync();
    for (int col = tid; col < ncols; col += block_size) {
        const float xi = x[col];
        tmp += xi * xi;
    }

    // sum up partial sums
    extern __shared__ float s_sum[];
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
    ggml_cuda_pdl_lc();

    // from https://pytorch.org/docs/stable/generated/torch.nn.functional.normalize.html
    const float scale = rsqrtf(fmaxf(tmp, eps * eps));

    for (int col = tid; col < ncols; col += block_size) {
        dst[col] = scale * x[col];
    }
}

// l2_norm with an optional per-column weight before it and SCALE (+ an optional MUL by a per-channel/sample factor) after it,
// with the reduction of l2_norm_f32
template <int block_size, bool has_w, bool has_f>
static __global__ void l2_clip_f32(
        const float * x, const float * w, const float * f, float * dst, const int ncols, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample,
        const int64_t w_stride_row, const int64_t w_stride_channel, const int64_t w_stride_sample,
        const int64_t f_stride_channel, const int64_t f_stride_sample, const float eps, const float scale, const float bias) {
    ggml_cuda_pdl_lc();
    const int nrows = gridDim.x;
    const int row   = blockIdx.x;
    const int tid   = threadIdx.x;

    extern __shared__ float s_sum[];

    ggml_cuda_pdl_sync();

    for (int sample = blockIdx.z; sample < nsamples; sample += gridDim.z) {
        for (int channel = blockIdx.y; channel < nchannels; channel += gridDim.y) {
            const float * xc   = x   + sample*stride_sample + channel*stride_channel + row*stride_row;
            const float * wc   = has_w ? w + sample*w_stride_sample + channel*w_stride_channel + row*w_stride_row : nullptr;
            float       * dstc = dst + ((sample*nchannels + channel)*nrows + row)*ncols;

            float tmp = 0.0f;

            for (int col = tid; col < ncols; col += block_size) {
                const float xi = has_w ? xc[col]*wc[col] : xc[col];
                tmp += xi * xi;
            }

            tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

            const float l2 = rsqrtf(fmaxf(tmp, eps * eps));
            const float fc = has_f ? f[sample*f_stride_sample + channel*f_stride_channel] : 1.0f;

            for (int col = tid; col < ncols; col += block_size) {
                const float xi = has_w ? xc[col]*wc[col] : xc[col];
                const float yi = scale*(l2*xi) + bias;
                dstc[col] = has_f ? yi*fc : yi;
            }

            if constexpr (block_size > WARP_SIZE) {
                __syncthreads();
            }
        }
    }
}

// 1-pass vectorized l2_clip for ncols == 128 (4 rows/CTA, 1 warp/row, 1 float4/thread).
template <bool has_w, bool has_f>
static __global__ void l2_clip_f32_d128_vec4(
        const float * x, const float * w, const float * f,
        float * dst, const int nrows, const int nchannels, const int nsamples,
        const int64_t stride_row4, const int64_t stride_channel4, const int64_t stride_sample4,
        const int64_t w_stride_row4, const int64_t w_stride_channel4, const int64_t w_stride_sample4,
        const int64_t f_stride_channel, const int64_t f_stride_sample,
        const float eps, const float scale, const float bias) {
    constexpr int ROWS_PER_CTA = 4;
    const int warp = threadIdx.x / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    const int64_t total_rows = int64_t(nrows) * nchannels * nsamples;
    const int64_t flat_row = int64_t(blockIdx.x) * ROWS_PER_CTA + warp;

    ggml_cuda_pdl_sync();
    ggml_cuda_pdl_lc();
    if (flat_row >= total_rows) {
        return;
    }

    const int row     = int(flat_row % nrows);
    const int64_t cs  = flat_row / nrows;
    const int channel = int(cs % nchannels);
    const int sample  = int(cs / nchannels);

    const float4 * x4 = reinterpret_cast<const float4 *>(x) +
        sample * stride_sample4 + channel * stride_channel4 + row * stride_row4;
    float4 xv = x4[lane];
    if constexpr (has_w) {
        const float4 * w4 = reinterpret_cast<const float4 *>(w) +
            sample * w_stride_sample4 + channel * w_stride_channel4 + row * w_stride_row4;
        const float4 wv = w4[lane];
        xv.x *= wv.x;
        xv.y *= wv.y;
        xv.z *= wv.z;
        xv.w *= wv.w;
    }

    float ss = xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
    ss = warp_reduce_sum<WARP_SIZE>(ss);

    const float l2 = rsqrtf(fmaxf(ss, eps * eps));
    const float fc = has_f ? f[sample * f_stride_sample + channel * f_stride_channel] : 1.0f;

    float4 yv = make_float4(
        scale * (l2 * xv.x) + bias,
        scale * (l2 * xv.y) + bias,
        scale * (l2 * xv.z) + bias,
        scale * (l2 * xv.w) + bias);
    if constexpr (has_f) {
        yv.x *= fc;
        yv.y *= fc;
        yv.z *= fc;
        yv.w *= fc;
    }

    float4 * dst4 = reinterpret_cast<float4 *>(dst) + flat_row * 32;
    dst4[lane] = yv;
}

// 1-pass half-warp l2_clip for ncols == 16 (8 rows/CTA, 16 threads/row, 1 float/thread).
template <bool has_w, bool has_f>
static __global__ void l2_clip_f32_d16(
        const float * x, const float * w, const float * f,
        float * dst, const int nrows, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample,
        const int64_t w_stride_row, const int64_t w_stride_channel, const int64_t w_stride_sample,
        const int64_t f_stride_channel, const int64_t f_stride_sample,
        const float eps, const float scale, const float bias) {
    constexpr int ROWS_PER_CTA = 8;
    const int sub_row = threadIdx.x / 16;
    const int lane16  = threadIdx.x % 16;
    const int64_t total_rows = int64_t(nrows) * nchannels * nsamples;
    const int64_t flat_row = int64_t(blockIdx.x) * ROWS_PER_CTA + sub_row;

    ggml_cuda_pdl_sync();
    ggml_cuda_pdl_lc();
    const bool active = flat_row < total_rows;
    const int row     = active ? int(flat_row % nrows) : 0;
    const int64_t cs  = active ? (flat_row / nrows) : 0;
    const int channel = active ? int(cs % nchannels) : 0;
    const int sample  = active ? int(cs / nchannels) : 0;

    float xi = 0.0f;
    if (active) {
        const float * xc = x + sample * stride_sample + channel * stride_channel + row * stride_row;
        xi = xc[lane16];
        if constexpr (has_w) {
            const float * wc = w + sample * w_stride_sample + channel * w_stride_channel + row * w_stride_row;
            xi *= wc[lane16];
        }
    }

    float ss = warp_reduce_sum<16>(xi * xi);
    if (active) {
        const float l2 = rsqrtf(fmaxf(ss, eps * eps));
        const float fc = has_f ? f[sample * f_stride_sample + channel * f_stride_channel] : 1.0f;
        const float yi = scale * (l2 * xi) + bias;
        dst[flat_row * 16 + lane16] = has_f ? yi * fc : yi;
    }
}

template <int block_size>
static __global__ void l2_norm_pair_f32(
        const float * q, float * q_dst, const float * k, float * k_dst,
        const int ncols, const int nrows, const int64_t stride_row,
        const int64_t stride_channel, const int64_t stride_sample, const ggml_cuda_gdn_norm norm) {
    const bool is_k     = blockIdx.x >= nrows;
    const int row       = blockIdx.x - (is_k ? nrows : 0);
    const int channel   = blockIdx.y;
    const int sample    = blockIdx.z;
    const int tid       = threadIdx.x;
    const int nchannels = gridDim.y;

    const float * x = is_k ? k : q;
    float * dst     = is_k ? k_dst : q_dst;
    x   += sample*stride_sample + channel*stride_channel + row*stride_row;
    dst += ((sample*nchannels + channel)*nrows + row)*ncols;

    float tmp = 0.0f;
    ggml_cuda_pdl_sync();
    for (int col = tid; col < ncols; col += block_size) {
        const float xi = x[col];
        tmp += xi * xi;
    }

    extern __shared__ float s_sum[];
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
    ggml_cuda_pdl_lc();

    const float scale = norm.inverse(tmp, ncols);
    for (int col = tid; col < ncols; col += block_size) {
        dst[col] = norm.apply(x[col], scale);
    }
}

static void norm_f32_cuda(
        const float * x, float * dst, const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps,
        const float * gamma, const float * beta, cudaStream_t stream) {
    const dim3 blocks_num(nrows, nchannels, nsamples);
    if (ncols < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        norm_f32<WARP_SIZE><<<blocks_num, block_dims, 0, stream>>>(
            x, dst, ncols, stride_row, stride_channel, stride_sample, eps, gamma, beta);
    } else {
        const dim3 block_dims(1024, 1, 1);
        norm_f32<1024><<<blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float2): 0, stream>>>(
            x, dst, ncols, stride_row, stride_channel, stride_sample, eps, gamma, beta);
    }
}

static void group_norm_f32_cuda(
        const float * x, float * dst, const int num_groups, const float eps, const int group_size, const int ne_elements, cudaStream_t stream) {
    if (group_size < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        group_norm_f32<WARP_SIZE><<<num_groups, block_dims, 0, stream>>>(x, dst, group_size, ne_elements, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        group_norm_f32<1024><<<num_groups, block_dims, block_dims.x > WARP_SIZE ? 2 * 32 * sizeof(float): 0, stream>>>(x, dst, group_size, ne_elements, eps);
    }
}

template <bool do_scale = false>
static void rms_norm_f32_cuda(
        const float * x, float * dst, const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps, cudaStream_t stream,
        const float scale_out = 1.0f) {
    const dim3 blocks_num(nrows, nchannels, nsamples);
    if (ncols < 1024) {
        const dim3 block_dims(256, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params = {blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream};
        ggml_cuda_kernel_launch(rms_norm_f32<256, false, false, do_scale>, launch_params,
            x, dst, ncols, stride_row, stride_channel, stride_sample, eps,
        // underlying cudaLaunchKernelEx does not support default params
        nullptr, 0, 0, 0, make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0),
        nullptr, 0, 0, 0, make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), scale_out);
    } else {
        const dim3 block_dims(1024, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream};
        ggml_cuda_kernel_launch(rms_norm_f32<1024, false, false, do_scale>, launch_params, x, dst, ncols, stride_row, stride_channel, stride_sample, eps,
        // underlying cudaLaunchKernelEx does not support default params
        nullptr, 0, 0, 0, make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0),
        nullptr, 0, 0, 0, make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), scale_out);
    }
}

static void rms_norm_bf16_cuda(
        const nv_bfloat16 * x, nv_bfloat16 * dst, const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps, cudaStream_t stream) {
    const dim3 blocks_num(nrows, nchannels, nsamples);
    if (ncols < 1024) {
        const dim3 block_dims(256, 1, 1);
        rms_norm_bf16<256><<<blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float) : 0, stream>>>(x, dst, ncols, stride_row, stride_channel, stride_sample, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        rms_norm_bf16<1024><<<blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float) : 0, stream>>>(x, dst, ncols, stride_row, stride_channel, stride_sample, eps);
    }
}

static void rms_norm_mul_f32_cuda(const float *  x,
                                  const float *  mul,
                                  const float *  add,
                                  float *        dst,
                                  const int      ncols,
                                  const int      nrows,
                                  const int      nchannels,
                                  const int      nsamples,
                                  const int64_t  stride_row,
                                  const int64_t  stride_channel,
                                  const int64_t  stride_sample,
                                  const int64_t  mul_stride_row,
                                  const int64_t  mul_stride_channel,
                                  const int64_t  mul_stride_sample,
                                  const uint32_t mul_ncols,
                                  const uint32_t mul_nrows,
                                  const uint32_t mul_nchannels,
                                  const uint32_t mul_nsamples,
                                  const int64_t  add_stride_row,
                                  const int64_t  add_stride_channel,
                                  const int64_t  add_stride_sample,
                                  const uint32_t add_ncols,
                                  const uint32_t add_nrows,
                                  const uint32_t add_nchannels,
                                  const uint32_t add_nsamples,
                                  const float    eps,
                                  cudaStream_t   stream) {
    const dim3 blocks_num(nrows, nchannels, nsamples);
    if (mul == nullptr) {
        rms_norm_f32_cuda(x, dst, ncols, nrows, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, stream);
        return;
    }
    // Lean fast-path: mul is a contiguous per-column (or per-row/stream, e.g. grouped HC norm)
    // weight broadcast across remaining dimensions, no add.
    if (add == nullptr && (mul_nrows == 1 || mul_nrows == (uint32_t) nrows) &&
            mul_nchannels == 1 && mul_nsamples == 1 && ncols > 0 && mul_ncols == (uint32_t) ncols) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        const int64_t total_rows = (int64_t) nrows * (int64_t) nchannels * (int64_t) nsamples;
        const int64_t eff_mul_stride_row = mul_nrows > 1 ? mul_stride_row : 0;
        const bool vec4_ok = total_rows >= 16 && (ncols % 16) == 0 && (ncols / 4) <= 576 &&
            (stride_row % 4) == 0 && (stride_channel % 4) == 0 && (stride_sample % 4) == 0 &&
            (eff_mul_stride_row % 4) == 0 &&
            (((uintptr_t(x) | uintptr_t(mul) | uintptr_t(dst)) & 15) == 0);
        if (vec4_ok) {
            if (ncols <= 128) {
                if (nrows >= 4) {
                    const dim3 g4((nrows + 3) / 4, nchannels, nsamples);
                    const ggml_cuda_kernel_launch_params lp{g4, dim3(32, 4, 1), 0, stream};
                    ggml_cuda_kernel_launch(rms_norm_mul_bcast_vec4_w4<float>, lp,
                        x, mul, dst, ncols, nrows, stride_row, stride_channel, stride_sample, eps, eff_mul_stride_row);
                } else {
                    const ggml_cuda_kernel_launch_params lp{blocks_num, dim3(32, 1, 1), 0, stream};
                    ggml_cuda_kernel_launch(rms_norm_mul_bcast_vec4<32, float, 1>, lp,
                        x, mul, dst, ncols, stride_row, stride_channel, stride_sample, eps, eff_mul_stride_row);
                }
            } else {
                const ggml_cuda_kernel_launch_params lp{blocks_num, dim3(192, 1, 1), 0, stream};
                ggml_cuda_kernel_launch(rms_norm_mul_bcast_vec4<192, float, 3>, lp,
                    x, mul, dst, ncols, stride_row, stride_channel, stride_sample, eps, eff_mul_stride_row);
            }
            return;
        }
#endif
        if (mul_nrows == 1) {
        const int block_size = ncols <= 128 ? 128 : ncols < 1024 ? 256 : 1024;
        const dim3 block_dims(block_size, 1, 1);
        const size_t nbytes_shared = block_size > WARP_SIZE ? 32 * sizeof(float) : 0;
        const ggml_cuda_kernel_launch_params launch_params{blocks_num, block_dims, nbytes_shared, stream};
        // Overlap gain loads with the unchanged sum-of-squares reduction (bit-identical to uncached loop).
        if (ncols == 5120 && nchannels == 1 && nsamples == 1 &&
                (ggml_cuda_info().devices[ggml_cuda_get_device()].cc == GGML_CUDA_CC_BLACKWELL ||
                 ggml_cuda_info().devices[ggml_cuda_get_device()].cc == 860)) {
            ggml_cuda_kernel_launch(rms_norm_mul_bcast_f32<1024, float, 5>, launch_params,
                x, mul, dst, ncols, stride_row, stride_channel, stride_sample, eps, int64_t(0));
            return;
        }
        if (block_size == 1024 && ncols <= 3072) {
            ggml_cuda_kernel_launch(rms_norm_mul_bcast_f32<1024, float, 3>, launch_params,
                x, mul, dst, ncols, stride_row, stride_channel, stride_sample, eps, int64_t(0));
            return;
        }
        if (block_size == 128) {
            ggml_cuda_kernel_launch(rms_norm_mul_bcast_f32<128>, launch_params,
                x, mul, dst, ncols, stride_row, stride_channel, stride_sample, eps, int64_t(0));
        } else if (block_size == 256) {
            ggml_cuda_kernel_launch(rms_norm_mul_bcast_f32<256>, launch_params,
                x, mul, dst, ncols, stride_row, stride_channel, stride_sample, eps, int64_t(0));
        } else {
            ggml_cuda_kernel_launch(rms_norm_mul_bcast_f32<1024>, launch_params,
                x, mul, dst, ncols, stride_row, stride_channel, stride_sample, eps, int64_t(0));
        }
        return;
        }
    }
    if (add == nullptr) {
        const uint3 mul_ncols_packed     = init_fastdiv_values(mul_ncols);
        const uint3 mul_nrows_packed     = init_fastdiv_values(mul_nrows);
        const uint3 mul_nchannels_packed = init_fastdiv_values(mul_nchannels);
        const uint3 mul_nsamples_packed  = init_fastdiv_values(mul_nsamples);
        if (ncols < 1024) {
            const dim3 block_dims(256, 1, 1);
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream};
            ggml_cuda_kernel_launch(rms_norm_f32<256, true>, launch_params,
                x, dst, ncols, stride_row, stride_channel, stride_sample, eps, mul, mul_stride_row, mul_stride_channel,
                mul_stride_sample, mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
                // underlying cudaLaunchKernelEx does not support default params
            nullptr, 0, 0, 0, make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), 1.0f);
        } else {
            const dim3 block_dims(1024, 1, 1);
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream};
            ggml_cuda_kernel_launch(rms_norm_f32<1024, true>, launch_params,
                x, dst, ncols, stride_row, stride_channel, stride_sample, eps, mul, mul_stride_row, mul_stride_channel,
                mul_stride_sample, mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
                // underlying cudaLaunchKernelEx does not support default params
            nullptr, 0, 0, 0, make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), 1.0f);
        }
    } else {
        const uint3 mul_ncols_packed     = init_fastdiv_values(mul_ncols);
        const uint3 mul_nrows_packed     = init_fastdiv_values(mul_nrows);
        const uint3 mul_nchannels_packed = init_fastdiv_values(mul_nchannels);
        const uint3 mul_nsamples_packed  = init_fastdiv_values(mul_nsamples);

        const uint3 add_ncols_packed     = init_fastdiv_values(add_ncols);
        const uint3 add_nrows_packed     = init_fastdiv_values(add_nrows);
        const uint3 add_nchannels_packed = init_fastdiv_values(add_nchannels);
        const uint3 add_nsamples_packed  = init_fastdiv_values(add_nsamples);
        if (ncols < 1024) {
            const dim3 block_dims(256, 1, 1);
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims,block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream};
            ggml_cuda_kernel_launch(rms_norm_f32<256, true, true>, launch_params,
                x, dst, ncols, stride_row, stride_channel, stride_sample, eps, mul, mul_stride_row, mul_stride_channel,
                mul_stride_sample, mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed, add,
                add_stride_row, add_stride_channel, add_stride_sample, add_ncols_packed, add_nrows_packed,
                add_nchannels_packed, add_nsamples_packed, 1.0f);
        } else {
            const dim3 block_dims(1024, 1, 1);
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream};
            ggml_cuda_kernel_launch(rms_norm_f32<1024, true, true>, launch_params,
                x, dst, ncols, stride_row, stride_channel, stride_sample, eps, mul, mul_stride_row, mul_stride_channel,
                mul_stride_sample, mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed, add,
                add_stride_row, add_stride_channel, add_stride_sample, add_ncols_packed, add_nrows_packed,
                add_nchannels_packed, add_nsamples_packed, 1.0f);
        }
    }
}

static void rms_norm_mul_grouped_f32_cuda(
        const float * x, const float * gamma, float * dst,
        const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel,
        const int64_t stride_sample, const float eps, cudaStream_t stream) {
    const dim3 blocks_num(nrows, nchannels, nsamples);
    const int block_size = ncols < 1024 ? 256 : 1024;
    const dim3 block_dims(block_size, 1, 1);
    const size_t nbytes_shared = block_size > WARP_SIZE ? 32*sizeof(float) : 0;
    if (block_size == 256) {
        rms_norm_mul_grouped_f32<256><<<blocks_num, block_dims, nbytes_shared, stream>>>(
            x, gamma, dst, ncols, stride_row, stride_channel, stride_sample, eps);
    } else {
        rms_norm_mul_grouped_f32<1024><<<blocks_num, block_dims, nbytes_shared, stream>>>(
            x, gamma, dst, ncols, stride_row, stride_channel, stride_sample, eps);
    }
}

static void rms_norm_back_f32_cuda(const float * grad, const float * xf, float * dst, const int ncols, const int nrows, const float eps, cudaStream_t stream) {
    if (ncols < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        rms_norm_back_f32<WARP_SIZE><<<nrows, block_dims, 0, stream>>>(grad, xf, dst, ncols, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        rms_norm_back_f32<1024><<<nrows, block_dims, 0, stream>>>(grad, xf, dst, ncols, eps);
    }
}

static void l2_norm_f32_cuda(
        const float * x, float * dst, const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps, cudaStream_t stream) {
    const dim3 blocks_num(nrows, nchannels, nsamples);
    if (ncols < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims, 0, stream};
        ggml_cuda_kernel_launch(l2_norm_f32<WARP_SIZE>, launch_params, x, dst, ncols, stride_row, stride_channel, stride_sample, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream};
        ggml_cuda_kernel_launch(l2_norm_f32<1024>, launch_params, x, dst, ncols, stride_row, stride_channel, stride_sample, eps);
    }
}

template <bool has_w, bool has_f>
static void l2_clip_f32_cuda(
        const float * x, const float * w, const float * f, float * dst, const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample,
        const int64_t w_stride_row, const int64_t w_stride_channel, const int64_t w_stride_sample,
        const int64_t f_stride_channel, const int64_t f_stride_sample, const float eps, const float scale, const float bias, cudaStream_t stream) {
    const int64_t total_rows = int64_t(nrows) * nchannels * nsamples;
    if (ncols == 128 && WARP_SIZE == 32 && total_rows > 0 &&
            ((uintptr_t(x) | uintptr_t(dst)) & 15) == 0 &&
            (stride_row & 3) == 0 && (stride_channel & 3) == 0 && (stride_sample & 3) == 0 &&
            (!has_w || ((uintptr_t(w) & 15) == 0 && (w_stride_row & 3) == 0 &&
                (w_stride_channel & 3) == 0 && (w_stride_sample & 3) == 0))) {
        const int64_t n_blocks = (total_rows + 3) / 4;
        if (n_blocks <= INT32_MAX) {
            const ggml_cuda_kernel_launch_params params(dim3((unsigned int) n_blocks, 1, 1), dim3(128, 1, 1), 0, stream);
            ggml_cuda_kernel_launch(l2_clip_f32_d128_vec4<has_w, has_f>, params,
                x, w, f, dst, nrows, nchannels, nsamples,
                stride_row / 4, stride_channel / 4, stride_sample / 4,
                w_stride_row / 4, w_stride_channel / 4, w_stride_sample / 4,
                f_stride_channel, f_stride_sample, eps, scale, bias);
            return;
        }
    }
    if (ncols == 16 && WARP_SIZE == 32 && total_rows > 0) {
        const int64_t n_blocks = (total_rows + 7) / 8;
        if (n_blocks <= INT32_MAX) {
            const ggml_cuda_kernel_launch_params params(dim3((unsigned int) n_blocks, 1, 1), dim3(128, 1, 1), 0, stream);
            ggml_cuda_kernel_launch(l2_clip_f32_d16<has_w, has_f>, params,
                x, w, f, dst, nrows, nchannels, nsamples,
                stride_row, stride_channel, stride_sample,
                w_stride_row, w_stride_channel, w_stride_sample,
                f_stride_channel, f_stride_sample, eps, scale, bias);
            return;
        }
    }
    const dim3 blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));
    if (ncols < 1024) {
        const ggml_cuda_kernel_launch_params params(blocks_num, dim3(WARP_SIZE, 1, 1), 0, stream);
        ggml_cuda_kernel_launch(l2_clip_f32<WARP_SIZE, has_w, has_f>, params, x, w, f, dst, ncols, nchannels, nsamples,
                stride_row, stride_channel, stride_sample, w_stride_row, w_stride_channel, w_stride_sample,
                f_stride_channel, f_stride_sample, eps, scale, bias);
    } else {
        const ggml_cuda_kernel_launch_params params(blocks_num, dim3(1024, 1, 1), 32 * sizeof(float), stream);
        ggml_cuda_kernel_launch(l2_clip_f32<1024, has_w, has_f>, params, x, w, f, dst, ncols, nchannels, nsamples,
                stride_row, stride_channel, stride_sample, w_stride_row, w_stride_channel, w_stride_sample,
                f_stride_channel, f_stride_sample, eps, scale, bias);
    }
}

void ggml_cuda_op_l2_clip(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * w, const ggml_tensor * l2_norm,
        const ggml_tensor * scale, const ggml_tensor * f, ggml_tensor * dst) {
    GGML_ASSERT(x->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 && x->nb[0] == sizeof(float));
    GGML_ASSERT(ggml_is_contiguous(dst) && ggml_are_same_shape(x, dst));

    GGML_TENSOR_LOCALS(int64_t, ne0, x, ne);
    GGML_TENSOR_LOCALS(size_t,  nb0, x, nb);

    // broadcast dimensions of w and f have a stride of 0
    auto bcast_stride = [](const ggml_tensor * t, int dim) -> int64_t {
        return t->ne[dim] == 1 ? 0 : (int64_t) (t->nb[dim]/sizeof(float));
    };

    const int64_t ws1 = w ? bcast_stride(w, 1) : 0;
    const int64_t ws2 = w ? bcast_stride(w, 2) : 0;
    const int64_t ws3 = w ? bcast_stride(w, 3) : 0;
    const int64_t fs2 = f ? bcast_stride(f, 2) : 0;
    const int64_t fs3 = f ? bcast_stride(f, 3) : 0;

    const float * x_d = (const float *) x->data;
    const float * w_d = w ? (const float *) w->data : nullptr;
    const float * f_d = f ? (const float *) f->data : nullptr;
    float       * d_d = (float *) dst->data;

    const float eps = ggml_get_op_params_f32(l2_norm, 0);
    const float s   = ggml_get_op_params_f32(scale, 0);
    const float b   = ggml_get_op_params_f32(scale, 1);

    const int64_t s01 = nb01/sizeof(float);
    const int64_t s02 = nb02/sizeof(float);
    const int64_t s03 = nb03/sizeof(float);

    cudaStream_t stream = ctx.stream();

    if (w && f) {
        l2_clip_f32_cuda<true,  true >(x_d, w_d, f_d, d_d, ne00, ne01, ne02, ne03, s01, s02, s03, ws1, ws2, ws3, fs2, fs3, eps, s, b, stream);
    } else if (w) {
        l2_clip_f32_cuda<true,  false>(x_d, w_d, f_d, d_d, ne00, ne01, ne02, ne03, s01, s02, s03, ws1, ws2, ws3, fs2, fs3, eps, s, b, stream);
    } else if (f) {
        l2_clip_f32_cuda<false, true >(x_d, w_d, f_d, d_d, ne00, ne01, ne02, ne03, s01, s02, s03, ws1, ws2, ws3, fs2, fs3, eps, s, b, stream);
    } else {
        l2_clip_f32_cuda<false, false>(x_d, w_d, f_d, d_d, ne00, ne01, ne02, ne03, s01, s02, s03, ws1, ws2, ws3, fs2, fs3, eps, s, b, stream);
    }
}

void ggml_cuda_op_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gamma, const ggml_tensor * beta, ggml_tensor * out) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *) src0->data;
    float * dst_d = (float *) (out ? out : dst)->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_TENSOR_UNARY_OP_LOCALS;

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const size_t ts0 = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == ts0);
    const int64_t s01 = nb01 / ts0;
    const int64_t s02 = nb02 / ts0;
    const int64_t s03 = nb03 / ts0;

    norm_f32_cuda(src0_d, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps,
        gamma ? (const float *) gamma->data : nullptr, beta ? (const float *) beta->data : nullptr, stream);
}

void ggml_cuda_op_group_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *)src0->data;
    float * dst_d = (float *)dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    int num_groups = dst->op_params[0];

    float eps;
    memcpy(&eps, dst->op_params + 1, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    int group_size = src0->ne[0] * src0->ne[1] * ((src0->ne[2] + num_groups - 1) / num_groups);
    group_norm_f32_cuda(src0_d, dst_d, num_groups * src0->ne[3], eps, group_size, ggml_nelements(src0), stream);
}

void ggml_cuda_op_rms_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == dst->type);
    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_BF16);

    GGML_TENSOR_UNARY_OP_LOCALS;

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const size_t ts0 = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == ts0);
    const int64_t s01 = nb01 / ts0;
    const int64_t s02 = nb02 / ts0;
    const int64_t s03 = nb03 / ts0;

    if (src0->type == GGML_TYPE_BF16) {
        rms_norm_bf16_cuda(
            (const nv_bfloat16 *) src0->data, (nv_bfloat16 *) dst->data,
            ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream);
    } else {
        rms_norm_f32_cuda(
            (const float *) src0->data, (float *) dst->data,
            ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream);
    }
}

void ggml_cuda_op_rms_norm_scale_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * scale_tensor) {
    const ggml_tensor * src0 = dst->src[0];
    GGML_ASSERT(src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(scale_tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(scale_tensor));
    GGML_ASSERT(src0->nb[0] == sizeof(float));
    const float eps = ggml_get_op_params_f32(dst, 0);
    const float scale = ggml_get_op_params_f32(scale_tensor, 0);
    GGML_ASSERT(eps >= 0.0f && ggml_get_op_params_f32(scale_tensor, 1) == 0.0f);
    rms_norm_f32_cuda<true>((const float *) src0->data, (float *) scale_tensor->data,
        src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3],
        src0->nb[1]/sizeof(float), src0->nb[2]/sizeof(float), src0->nb[3]/sizeof(float),
        eps, ctx.stream(), scale);
}

void ggml_cuda_op_rms_norm_fused(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * dst,
        ggml_tensor * mul_tensor,
        bool retain_bf16_output) {
    const ggml_tensor * rms_norm_src = (ggml_tensor *) dst->src[0];
    float eps = 0.0f;

    memcpy(&eps, dst->op_params, sizeof(float));

    const float * src0_d = (const float *) rms_norm_src->data;
    const float * mul_d = nullptr;
    const ggml_tensor * mul_src = nullptr;

    if (mul_tensor->src[0] == dst) {
        mul_d = (float *) mul_tensor->src[1]->data;
        mul_src = mul_tensor->src[1];
    } else if(mul_tensor->src[1] == dst) {
        mul_d = (float *) mul_tensor->src[0]->data;
        mul_src = mul_tensor->src[0];
    } else {
        GGML_ASSERT(false);
    }

    float * dst_d = (float *) mul_tensor->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(rms_norm_src->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(mul_tensor->type == GGML_TYPE_F32);
    GGML_ASSERT(eps >= 0.0f);

    const int64_t ne00 = rms_norm_src->ne[0];
    const int64_t ne01 = rms_norm_src->ne[1];
    const int64_t ne02 = rms_norm_src->ne[2];
    const int64_t ne03 = rms_norm_src->ne[3];

    const size_t ts0 = ggml_type_size(rms_norm_src->type);
    GGML_ASSERT(rms_norm_src->nb[0] == ts0);
    const int64_t s01 = rms_norm_src->nb[1] / ts0;
    const int64_t s02 = rms_norm_src->nb[2] / ts0;
    const int64_t s03 = rms_norm_src->nb[3] / ts0;

    const size_t ts_mul = ggml_type_size(mul_src->type);
    GGML_ASSERT(mul_src->nb[0] == ts_mul);
    const int64_t mul_s01 = mul_src->nb[1] / ts_mul;
    const int64_t mul_s02 = mul_src->nb[2] / ts_mul;
    const int64_t mul_s03 = mul_src->nb[3] / ts_mul;

    const int mul_ncols     = mul_src->ne[0];
    const int mul_nrows     = mul_src->ne[1];
    const int mul_nchannels = mul_src->ne[2];
    const int mul_nsamples  = mul_src->ne[3];

    if (retain_bf16_output) {
        GGML_ASSERT((mul_nrows == 1 || mul_nrows == ne01) &&
            mul_nchannels == 1 && mul_nsamples == 1 && mul_ncols == ne00);
        rms_norm_mul_bcast_bf16_cuda(
            src0_d, mul_d, static_cast<nv_bfloat16 *>(mul_tensor->data),
            ne00, ne01, ne02, ne03, s01, s02, s03, mul_nrows, mul_s01, eps, stream);
        return;
    }

    rms_norm_mul_f32_cuda(src0_d, mul_d, nullptr, dst_d,
                          ne00, ne01, ne02, ne03,
                          /*s00*/ s01, s02, s03,
                          /*mul_s00*/ mul_s01, mul_s02, mul_s03,
                          mul_ncols, mul_nrows, mul_nchannels, mul_nsamples,
                          /*add_s00*/ 0, 0, 0,
                          0, 0, 0, 0,
                          eps, stream);
}

void ggml_cuda_op_rms_norm_grouped_mul(
        ggml_backend_cuda_context & ctx, ggml_tensor * rms,
        ggml_tensor * gamma, ggml_tensor * dst) {
    const ggml_tensor * src = rms->src[0];
    GGML_ASSERT(src && src->type == GGML_TYPE_F32 && rms->type == GGML_TYPE_F32);
    GGML_ASSERT(gamma->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(src->nb[0] == sizeof(float));
    GGML_ASSERT(ggml_nelements(gamma) == src->ne[0]*src->ne[1]);

    float eps = 0.0f;
    memcpy(&eps, rms->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    rms_norm_mul_grouped_f32_cuda(
        (const float *) src->data, (const float *) gamma->data, (float *) dst->data,
        src->ne[0], src->ne[1], src->ne[2], src->ne[3],
        src->nb[1]/sizeof(float), src->nb[2]/sizeof(float), src->nb[3]/sizeof(float),
        eps, ctx.stream());
}

void ggml_cuda_op_rms_norm_fused_add(ggml_backend_cuda_context & ctx,
                                     ggml_tensor *               dst,
                                     ggml_tensor *               mul_tensor,
                                     ggml_tensor *               add_tensor) {
    const ggml_tensor * rms_norm_src = (ggml_tensor *) dst->src[0];
    float               eps          = 0.0f;

    memcpy(&eps, dst->op_params, sizeof(float));

    const float *       src0_d  = (const float *) rms_norm_src->data;
    const float *       mul_d   = nullptr;
    const ggml_tensor * mul_src = nullptr;

    if (mul_tensor->src[0] == dst) {
        mul_d   = (float *) mul_tensor->src[1]->data;
        mul_src = mul_tensor->src[1];
    } else if (mul_tensor->src[1] == dst) {
        mul_d   = (float *) mul_tensor->src[0]->data;
        mul_src = mul_tensor->src[0];
    } else {
        GGML_ASSERT(false);
    }

    const float *       add_d   = nullptr;
    const ggml_tensor * add_src = nullptr;

    if (add_tensor->src[0] == mul_tensor) {
        add_d   = (float *) add_tensor->src[1]->data;
        add_src = add_tensor->src[1];
    } else if (add_tensor->src[1] == mul_tensor) {
        add_d   = (float *) add_tensor->src[0]->data;
        add_src = add_tensor->src[0];
    } else {
        GGML_ASSERT(false);
    }

    float *      dst_d  = (float *) add_tensor->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(rms_norm_src->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(mul_tensor->type == GGML_TYPE_F32);
    GGML_ASSERT(add_tensor->type == GGML_TYPE_F32);
    GGML_ASSERT(eps >= 0.0f);

    const int64_t ne00 = rms_norm_src->ne[0];
    const int64_t ne01 = rms_norm_src->ne[1];
    const int64_t ne02 = rms_norm_src->ne[2];
    const int64_t ne03 = rms_norm_src->ne[3];

    const size_t ts0 = ggml_type_size(rms_norm_src->type);
    GGML_ASSERT(rms_norm_src->nb[0] == ts0);
    const int64_t s01 = rms_norm_src->nb[1] / ts0;
    const int64_t s02 = rms_norm_src->nb[2] / ts0;
    const int64_t s03 = rms_norm_src->nb[3] / ts0;

    const size_t ts_mul = ggml_type_size(mul_src->type);
    GGML_ASSERT(mul_src->nb[0] == ts_mul);
    const int64_t mul_s01 = mul_src->nb[1] / ts_mul;
    const int64_t mul_s02 = mul_src->nb[2] / ts_mul;
    const int64_t mul_s03 = mul_src->nb[3] / ts_mul;

    const int mul_ncols     = mul_src->ne[0];
    const int mul_nrows     = mul_src->ne[1];
    const int mul_nchannels = mul_src->ne[2];
    const int mul_nsamples  = mul_src->ne[3];

    const size_t ts_add = ggml_type_size(add_src->type);
    GGML_ASSERT(add_src->nb[0] == ts_add);
    const int64_t add_s01 = add_src->nb[1] / ts_add;
    const int64_t add_s02 = add_src->nb[2] / ts_add;
    const int64_t add_s03 = add_src->nb[3] / ts_add;

    const int add_ncols     = add_src->ne[0];
    const int add_nrows     = add_src->ne[1];
    const int add_nchannels = add_src->ne[2];
    const int add_nsamples  = add_src->ne[3];

    rms_norm_mul_f32_cuda(src0_d, mul_d,add_d,dst_d,
                          ne00,ne01, ne02, ne03,
                          /*s00*/ s01, s02, s03,
                          /*mul_s00*/ mul_s01, mul_s02, mul_s03,
                          mul_ncols, mul_nrows, mul_nchannels, mul_nsamples,
                          /*add_s00*/ add_s01, add_s02, add_s03,
                          add_ncols, add_nrows, add_nchannels, add_nsamples,
                          eps, stream);
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// Fused post-norm + residual add + pre-norm (5 ops -> 1 kernel, dual output):
//   add_dst[col]   = rsqrt(mean(x^2) + eps1) * x[col] * w1[col] + resid[col]
//   norm2_dst[col] = rsqrt(mean(add_dst^2) + eps2) * add_dst[col] * w2[col]
// Keeps x and add_dst in registers across both reductions so neither is re-read from VRAM.
template <int block_size, int max_v4, bool write_q8 = false>
static __global__ void rms_norm_mul_add_rms_norm_mul_f32_vec4(
        const float * __restrict__ x,
        const float * __restrict__ w1,
        const float * __restrict__ resid,
        const float * __restrict__ w2,
        float *       __restrict__ add_dst,
        float *       __restrict__ norm2_dst,
        block_q8_1 *  __restrict__ q8_dst,
        const int                  ncols,
        const int64_t              x_s01,
        const int64_t              r_s01,
        const float                eps1,
        const float                eps2) {
    ggml_cuda_pdl_lc();
    const int row    = blockIdx.x;
    const int tid    = threadIdx.x;
    const int nvec4  = ncols >> 2;

    const float4 * x4     = reinterpret_cast<const float4 *>(x     + (int64_t) row * x_s01);
    const float4 * r4     = reinterpret_cast<const float4 *>(resid + (int64_t) row * r_s01);
    const float4 * w1_4   = reinterpret_cast<const float4 *>(w1);
    const float4 * w2_4   = reinterpret_cast<const float4 *>(w2);
    float4 *       add4   = reinterpret_cast<float4 *>(add_dst   + (int64_t) row * ncols);
    float4 *       norm24 = reinterpret_cast<float4 *>(norm2_dst + (int64_t) row * ncols);

    ggml_cuda_pdl_sync();

    float4 xv[max_v4];
    float sum1 = 0.0f;
#pragma unroll
    for (int k = 0; k < max_v4; ++k) {
        const int idx = tid + k * block_size;
        if (idx < nvec4) {
            const float4 v = x4[idx];
            xv[k] = v;
            sum1 += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    }

    extern __shared__ float s_sum[];
    sum1 = block_reduce<block_reduce_method::SUM, block_size>(sum1, s_sum);
    const float s1 = rsqrtf(sum1 / (float) ncols + eps1);

    float4 rv[max_v4];
    float sum2 = 0.0f;
#pragma unroll
    for (int k = 0; k < max_v4; ++k) {
        const int idx = tid + k * block_size;
        if (idx < nvec4) {
            const float4 g1 = w1_4[idx];
            const float4 rs = r4[idx];
            float4 out;
            out.x = s1 * xv[k].x * g1.x + rs.x;
            out.y = s1 * xv[k].y * g1.y + rs.y;
            out.z = s1 * xv[k].z * g1.z + rs.z;
            out.w = s1 * xv[k].w * g1.w + rs.w;
            add4[idx] = out;
            rv[k] = out;
            sum2 += out.x * out.x + out.y * out.y + out.z * out.z + out.w * out.w;
        }
    }

    __syncthreads();
    sum2 = block_reduce<block_reduce_method::SUM, block_size>(sum2, s_sum);
    const float s2 = rsqrtf(sum2 / (float) ncols + eps2);

    block_q8_1 * y_row = write_q8 ? (q8_dst + (int64_t) row * (ncols / QK8_1)) : nullptr;

#pragma unroll
    for (int k = 0; k < max_v4; ++k) {
        const int idx = tid + k * block_size;
        if (idx < nvec4) {
            const float4 g2 = w2_4[idx];
            float4 out;
            out.x = s2 * rv[k].x * g2.x;
            out.y = s2 * rv[k].y * g2.y;
            out.z = s2 * rv[k].z * g2.z;
            out.w = s2 * rv[k].w * g2.w;
            norm24[idx] = out;
            if constexpr (write_q8) {
                // 8 consecutive threads own 32 consecutive floats = 1 block_q8_1 (nvec4 % 32 == 0 guarantees uniform warp).
                float amax = fmaxf(fmaxf(fabsf(out.x), fabsf(out.y)), fmaxf(fabsf(out.z), fabsf(out.w)));
                float qsum = out.x + out.y + out.z + out.w;
#pragma unroll
                for (int off = 4; off > 0; off >>= 1) {
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off, 32));
                    qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, off, 32);
                }
                const float d     = amax / 127.0f;
                const float d_inv = amax == 0.0f ? 0.0f : (127.0f / amax);
                char4 q4;
                q4.x = (int8_t) roundf(out.x * d_inv);
                q4.y = (int8_t) roundf(out.y * d_inv);
                q4.z = (int8_t) roundf(out.z * d_inv);
                q4.w = (int8_t) roundf(out.w * d_inv);
                const int ib  = idx >> 3;
                const int iq4 = idx & 7;
                reinterpret_cast<char4 *>(y_row[ib].qs)[iq4] = q4;
                if (iq4 == 0) {
                    y_row[ib].ds = make_half2(d, qsum);
                }
            }
        }
    }
}

struct dual_rms_mcta_sync {
    float        sum[2];
    unsigned int count[2];
    unsigned int ready[2];
};

static dual_rms_mcta_sync * get_dual_rms_mcta_sync(int device, cudaStream_t stream) {
    struct entry { int dev; cudaStream_t stream; dual_rms_mcta_sync * ptr; };
    static std::mutex mtx;
    static std::vector<entry> entries;
    {
        std::lock_guard<std::mutex> lk(mtx);
        for (const auto & e : entries) {
            if (e.dev == device && e.stream == stream) {
                return e.ptr;
            }
        }
    }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
        return nullptr;
    }
    dual_rms_mcta_sync * ptr = nullptr;
    if (cudaMalloc(&ptr, sizeof(dual_rms_mcta_sync)) != cudaSuccess || ptr == nullptr) {
        (void) cudaGetLastError();
        return nullptr;
    }
    CUDA_CHECK(cudaMemsetAsync(ptr, 0, sizeof(dual_rms_mcta_sync), stream));
    std::lock_guard<std::mutex> lk(mtx);
    for (const auto & e : entries) {
        if (e.dev == device && e.stream == stream) {
            cudaFree(ptr);
            return e.ptr;
        }
    }
    entries.push_back({device, stream, ptr});
    return ptr;
}

// Multi-CTA dual-RMS norm (nrows == 1, ncols % 128 == 0):
// Spreads all 4 input loads (x, w1, resid, w2) across n_cta SMs in parallel (1 float4/thread,
// preloaded up front in a single DRAM round-trip), synchronizes via a self-resetting 2-phase
// GPU barrier (100% CUDA-Graph safe, zero cudaMemsetAsync), and writes add_dst + norm2_dst + q8_dst.
template <bool write_q8>
static __global__ __launch_bounds__(512, 2) void rms_norm_mul_add_rms_norm_mul_f32_vec4_mcta(
        const float * __restrict__ x,
        const float * __restrict__ w1,
        const float * __restrict__ resid,
        const float * __restrict__ w2,
        float *       __restrict__ add_dst,
        float *       __restrict__ norm2_dst,
        block_q8_1 *  __restrict__ q8_dst,
        dual_rms_mcta_sync *       sync,
        const int                  ncols,
        const unsigned int         n_cta,
        const float                eps1,
        const float                eps2) {
    ggml_cuda_pdl_lc();
    const int tid   = threadIdx.x;
    const int idx   = (int) blockIdx.x * 512 + tid;
    const int nvec4 = ncols >> 2;

    const float4 * x4     = reinterpret_cast<const float4 *>(x);
    const float4 * r4     = reinterpret_cast<const float4 *>(resid);
    const float4 * w1_4   = reinterpret_cast<const float4 *>(w1);
    const float4 * w2_4   = reinterpret_cast<const float4 *>(w2);
    float4 *       add4   = reinterpret_cast<float4 *>(add_dst);
    float4 *       norm24 = reinterpret_cast<float4 *>(norm2_dst);

    ggml_cuda_pdl_sync();

    float4 xv = {}, w1v = {}, rv_in = {}, w2v = {};
    float sq1 = 0.0f;
    if (idx < nvec4) {
        xv    = __ldg(&x4[idx]);
        w1v   = __ldg(&w1_4[idx]);
        rv_in = __ldg(&r4[idx]);
        w2v   = __ldg(&w2_4[idx]);
        sq1   = xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
    }

    __shared__ float s_sum[32];
    const float cta_sum1 = block_reduce<block_reduce_method::SUM, 512>(sq1, s_sum);
    if (tid == 0) {
        atomicAdd(&sync->sum[0], cta_sum1);
        __threadfence();
        const unsigned int c = atomicAdd(&sync->count[0], 1u) + 1u;
        if (c == n_cta) {
            sync->sum[1]   = 0.0f;
            sync->count[1] = 0u;
            sync->ready[1] = 0u;
            __threadfence();
            atomicExch(&sync->ready[0], 1u);
        } else {
            unsigned int r = 0u;
            do {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                asm volatile("ld.acquire.gpu.u32 %0, [%1];" : "=r"(r) : "l"(&sync->ready[0]) : "memory");
#else
                r = atomicAdd(&sync->ready[0], 0u);
#endif
            } while (r == 0u);
        }
        s_sum[0] = sync->sum[0];
    }
    __syncthreads();
    const float s1 = rsqrtf(s_sum[0] / (float) ncols + eps1);

    float4 rv = {};
    float sq2 = 0.0f;
    if (idx < nvec4) {
        rv.x = s1 * xv.x * w1v.x + rv_in.x;
        rv.y = s1 * xv.y * w1v.y + rv_in.y;
        rv.z = s1 * xv.z * w1v.z + rv_in.z;
        rv.w = s1 * xv.w * w1v.w + rv_in.w;
        add4[idx] = rv;
        sq2 = rv.x * rv.x + rv.y * rv.y + rv.z * rv.z + rv.w * rv.w;
    }

    __syncthreads();
    const float cta_sum2 = block_reduce<block_reduce_method::SUM, 512>(sq2, s_sum);
    if (tid == 0) {
        atomicAdd(&sync->sum[1], cta_sum2);
        __threadfence();
        const unsigned int c = atomicAdd(&sync->count[1], 1u) + 1u;
        if (c == n_cta) {
            sync->sum[0]   = 0.0f;
            sync->count[0] = 0u;
            sync->ready[0] = 0u;
            __threadfence();
            atomicExch(&sync->ready[1], 1u);
        } else {
            unsigned int r = 0u;
            do {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                asm volatile("ld.acquire.gpu.u32 %0, [%1];" : "=r"(r) : "l"(&sync->ready[1]) : "memory");
#else
                r = atomicAdd(&sync->ready[1], 0u);
#endif
            } while (r == 0u);
        }
        s_sum[0] = sync->sum[1];
    }
    __syncthreads();
    const float s2 = rsqrtf(s_sum[0] / (float) ncols + eps2);

    if (idx < nvec4) {
        float4 out;
        out.x = s2 * rv.x * w2v.x;
        out.y = s2 * rv.y * w2v.y;
        out.z = s2 * rv.z * w2v.z;
        out.w = s2 * rv.w * w2v.w;
        norm24[idx] = out;
        if constexpr (write_q8) {
            // nvec4 % 32 == 0 guarantees uniform 32-lane warps across all CTAs.
            float amax = fmaxf(fmaxf(fabsf(out.x), fabsf(out.y)), fmaxf(fabsf(out.z), fabsf(out.w)));
            float qsum = out.x + out.y + out.z + out.w;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off, 32));
                qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, off, 32);
            }
            const float d     = amax / 127.0f;
            const float d_inv = amax == 0.0f ? 0.0f : (127.0f / amax);
            char4 q4;
            q4.x = (int8_t) roundf(out.x * d_inv);
            q4.y = (int8_t) roundf(out.y * d_inv);
            q4.z = (int8_t) roundf(out.z * d_inv);
            q4.w = (int8_t) roundf(out.w * d_inv);
            const int ib  = idx >> 3;
            const int iq4 = idx & 7;
            reinterpret_cast<char4 *>(q8_dst[ib].qs)[iq4] = q4;
            if (iq4 == 0) {
                q8_dst[ib].ds = make_half2(d, qsum);
            }
        }
    }
}
#endif

bool ggml_cuda_op_rms_norm_fused_add_rms_norm_mul(ggml_backend_cuda_context & ctx,
                                                  const ggml_tensor *         rms1,
                                                  const ggml_tensor *         mul1,
                                                  ggml_tensor *               add_tensor,
                                                  const ggml_tensor *         rms2,
                                                  ggml_tensor *               mul2) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const ggml_tensor * x = rms1->src[0];
    const ggml_tensor * w1 = (mul1->src[0] == rms1) ? mul1->src[1] : (mul1->src[1] == rms1 ? mul1->src[0] : nullptr);
    const ggml_tensor * resid = (add_tensor->src[0] == mul1) ? add_tensor->src[1] : (add_tensor->src[1] == mul1 ? add_tensor->src[0] : nullptr);
    const ggml_tensor * w2 = (mul2->src[0] == rms2) ? mul2->src[1] : (mul2->src[1] == rms2 ? mul2->src[0] : nullptr);

    if (!x || !w1 || !resid || !w2 || rms2->src[0] != add_tensor) {
        return false;
    }
    if (x->type != GGML_TYPE_F32 || w1->type != GGML_TYPE_F32 || resid->type != GGML_TYPE_F32 ||
            w2->type != GGML_TYPE_F32 || add_tensor->type != GGML_TYPE_F32 || mul2->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t ncols = x->ne[0];
    const int64_t nrows = x->ne[1];
    if (x->ne[2] != 1 || x->ne[3] != 1 ||
            !ggml_are_same_shape(x, resid) || !ggml_are_same_shape(x, add_tensor) || !ggml_are_same_shape(x, mul2) ||
            w1->ne[0] != ncols || ggml_nelements(w1) != ncols || !ggml_is_contiguous(w1) ||
            w2->ne[0] != ncols || ggml_nelements(w2) != ncols || !ggml_is_contiguous(w2) ||
            !ggml_is_contiguous_rows(x) || !ggml_is_contiguous_rows(resid) ||
            !ggml_is_contiguous(add_tensor) || !ggml_is_contiguous(mul2)) {
        return false;
    }
    if (ncols <= 0 || (ncols % 4) != 0 || ncols > 8192) {
        return false;
    }
    const int64_t x_s01 = x->nb[1] / sizeof(float);
    const int64_t r_s01 = resid->nb[1] / sizeof(float);
    if ((x_s01 % 4) != 0 || (r_s01 % 4) != 0) {
        return false;
    }
    if ((((uintptr_t) x->data | (uintptr_t) w1->data | (uintptr_t) resid->data |
          (uintptr_t) w2->data | (uintptr_t) add_tensor->data | (uintptr_t) mul2->data) & 15) != 0) {
        return false;
    }
    // Safety: outputs must not overlap each other or weights, and may only alias x/resid identically.
    auto tensors_overlap = [](const ggml_tensor * a, const ggml_tensor * b) {
        const char * pa = static_cast<const char *>(a->data);
        const char * pb = static_cast<const char *>(b->data);
        const size_t na = ggml_nbytes(a);
        const size_t nb = ggml_nbytes(b);
        return pa < pb + nb && pb < pa + na;
    };
    if (tensors_overlap(add_tensor, mul2) ||
            tensors_overlap(add_tensor, w1) || tensors_overlap(add_tensor, w2) ||
            tensors_overlap(mul2, w1) || tensors_overlap(mul2, w2)) {
        return false;
    }
    for (const ggml_tensor * in : { x, resid }) {
        for (const ggml_tensor * out : { add_tensor, mul2 }) {
            if (in->data != out->data && tensors_overlap(out, in)) {
                return false;
            }
            if (in->data == out->data && in->nb[1] != out->nb[1]) {
                return false;
            }
        }
    }

    float eps1 = 0.0f, eps2 = 0.0f;
    memcpy(&eps1, rms1->op_params, sizeof(float));
    memcpy(&eps2, rms2->op_params, sizeof(float));
    if (eps1 < 0.0f || eps2 < 0.0f) {
        return false;
    }

    const dim3 grid((unsigned) nrows, 1, 1);
    const size_t nbytes_shared = 32 * sizeof(float);
    cudaStream_t stream = ctx.stream();

    // Opportunistically publish pre-quantized Q8_1 into q8_cache for small-batch decode (T <= 16)
    // when ncols is aligned to MATRIX_ROW_PADDING (no padding blocks needed, uniform 32-lane warps).
    block_q8_1 * q8_dst = nullptr;
    if (nrows <= 16 && (ncols % MATRIX_ROW_PADDING) == 0 && mul2->buffer != nullptr) {
        const size_t q8_bytes = (size_t) nrows * (size_t) (ncols / QK8_1) * sizeof(block_q8_1);
        if (ggml_cuda_q8_cacheable(ctx, q8_bytes)) {
            char * claimed = ggml_cuda_q8_cache_claim_raw(
                ctx, mul2->data, ggml_cuda_tensor_span_bytes(mul2),
                GGML_TYPE_Q8_0, q8_bytes, ncols);
            q8_dst = reinterpret_cast<block_q8_1 *>(claimed);
        }
    }

    // Multi-CTA fast path for T=1 decode (ncols >= 2048, ncols % 128 == 0): spreads 4-input preload across SMs.
    static const bool dual_rms_mcta_en = [] {
        const char * e = std::getenv("GGML_CUDA_DUAL_RMS_MCTA");
        return e == nullptr || std::atoi(e) != 0;
    }();
    const auto & dev_info = ggml_cuda_info().devices[ctx.device];
    const int nvec4 = (int) (ncols >> 2);
    const int n_cta = (nvec4 + 511) / 512;
    if (dual_rms_mcta_en && nrows == 1 && ncols >= 2048 && ncols <= 8192 && (ncols % 128) == 0 &&
            GGML_CUDA_CC_IS_NVIDIA(dev_info.cc) && dev_info.cc >= GGML_CUDA_CC_VOLTA && dev_info.warp_size == 32 &&
            n_cta >= 2 && n_cta <= 16 && n_cta <= dev_info.nsm / 2) {
        dual_rms_mcta_sync * sync = get_dual_rms_mcta_sync(ctx.device, stream);
        if (sync != nullptr) {
            const ggml_cuda_kernel_launch_params lp_mcta{dim3((unsigned) n_cta, 1, 1), dim3(512, 1, 1), 0, stream};
            if (q8_dst != nullptr) {
                ggml_cuda_kernel_launch(rms_norm_mul_add_rms_norm_mul_f32_vec4_mcta<true>, lp_mcta,
                    (const float *) x->data, (const float *) w1->data, (const float *) resid->data, (const float *) w2->data,
                    (float *) add_tensor->data, (float *) mul2->data, q8_dst, sync,
                    (int) ncols, (unsigned) n_cta, eps1, eps2);
            } else {
                ggml_cuda_kernel_launch(rms_norm_mul_add_rms_norm_mul_f32_vec4_mcta<false>, lp_mcta,
                    (const float *) x->data, (const float *) w1->data, (const float *) resid->data, (const float *) w2->data,
                    (float *) add_tensor->data, (float *) mul2->data, (block_q8_1 *) nullptr, sync,
                    (int) ncols, (unsigned) n_cta, eps1, eps2);
            }
            return true;
        }
    }

    if (ncols <= 4096) {
        const ggml_cuda_kernel_launch_params lp{grid, dim3(256, 1, 1), nbytes_shared, stream};
        if (q8_dst != nullptr) {
            ggml_cuda_kernel_launch(rms_norm_mul_add_rms_norm_mul_f32_vec4<256, 4, true>, lp,
                (const float *) x->data, (const float *) w1->data, (const float *) resid->data, (const float *) w2->data,
                (float *) add_tensor->data, (float *) mul2->data, q8_dst,
                (int) ncols, x_s01, r_s01, eps1, eps2);
        } else {
            ggml_cuda_kernel_launch(rms_norm_mul_add_rms_norm_mul_f32_vec4<256, 4, false>, lp,
                (const float *) x->data, (const float *) w1->data, (const float *) resid->data, (const float *) w2->data,
                (float *) add_tensor->data, (float *) mul2->data, (block_q8_1 *) nullptr,
                (int) ncols, x_s01, r_s01, eps1, eps2);
        }
    } else {
        const ggml_cuda_kernel_launch_params lp{grid, dim3(512, 1, 1), nbytes_shared, stream};
        if (q8_dst != nullptr) {
            ggml_cuda_kernel_launch(rms_norm_mul_add_rms_norm_mul_f32_vec4<512, 4, true>, lp,
                (const float *) x->data, (const float *) w1->data, (const float *) resid->data, (const float *) w2->data,
                (float *) add_tensor->data, (float *) mul2->data, q8_dst,
                (int) ncols, x_s01, r_s01, eps1, eps2);
        } else {
            ggml_cuda_kernel_launch(rms_norm_mul_add_rms_norm_mul_f32_vec4<512, 4, false>, lp,
                (const float *) x->data, (const float *) w1->data, (const float *) resid->data, (const float *) w2->data,
                (float *) add_tensor->data, (float *) mul2->data, (block_q8_1 *) nullptr,
                (int) ncols, x_s01, r_s01, eps1, eps2);
        }
    }
    return true;
#else
    GGML_UNUSED_VARS(ctx, rms1, mul1, add_tensor, rms2, mul2);
    return false;
#endif
}

void ggml_cuda_op_rms_norm_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * grad  = dst->src[0]; // gradients
    const ggml_tensor * src0f = dst->src[1]; // src0 from forward pass

    const float * grad_d  = (const float *) grad->data;
    const float * src0f_d = (const float *) src0f->data;
    float       * dst_d   = (float       *) dst->data;

    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(ggml_is_contiguous(grad));

    GGML_ASSERT( grad->type == GGML_TYPE_F32);
    GGML_ASSERT(src0f->type == GGML_TYPE_F32);
    GGML_ASSERT(  dst->type == GGML_TYPE_F32);

    const int64_t ne00 = src0f->ne[0];
    const int64_t nrows = ggml_nrows(src0f);

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    rms_norm_back_f32_cuda(grad_d, src0f_d, dst_d, ne00, nrows, eps, stream);
}

void ggml_cuda_op_l2_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *) src0->data;
    float * dst_d = (float *) dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_TENSOR_UNARY_OP_LOCALS;

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const size_t ts0 = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == ts0);
    const int64_t s01 = nb01 / ts0;
    const int64_t s02 = nb02 / ts0;
    const int64_t s03 = nb03 / ts0;

    l2_norm_f32_cuda(src0_d, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream);
}

void ggml_cuda_op_l2_norm_pair(
        ggml_backend_cuda_context & ctx, ggml_tensor * q_dst, ggml_tensor * k_dst) {
    ggml_cuda_gdn_norm q_norm, k_norm;
    const ggml_tensor * q = ggml_cuda_gdn_norm_input(q_dst, q_norm);
    const ggml_tensor * k = ggml_cuda_gdn_norm_input(k_dst, k_norm);
    GGML_ASSERT(q && k);

    GGML_ASSERT(q->type == GGML_TYPE_F32 && k->type == GGML_TYPE_F32);
    GGML_ASSERT(q_dst->type == GGML_TYPE_F32 && k_dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_are_same_shape(q, k) && ggml_are_same_shape(q_dst, k_dst));
    GGML_ASSERT(q->ne[0] < 1024);

    GGML_ASSERT(q_norm.eps == k_norm.eps && q_norm.rms == k_norm.rms && q_norm.sum_eps == k_norm.sum_eps &&
                q_norm.post_scale == k_norm.post_scale);

    const size_t ts = sizeof(float);
    GGML_ASSERT(q->nb[0] == ts && k->nb[0] == ts);
    GGML_ASSERT(q->nb[1] == k->nb[1] && q->nb[2] == k->nb[2] && q->nb[3] == k->nb[3]);

    const dim3 blocks_num(2*q->ne[1], q->ne[2], q->ne[3]);
    const dim3 block_dims(WARP_SIZE, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = { blocks_num, block_dims, 0, ctx.stream() };
    ggml_cuda_kernel_launch(l2_norm_pair_f32<WARP_SIZE>, launch_params,
            (const float *) q->data, (float *) q_dst->data,
            (const float *) k->data, (float *) k_dst->data,
            q->ne[0], q->ne[1], q->nb[1]/ts, q->nb[2]/ts, q->nb[3]/ts, q_norm);
}
