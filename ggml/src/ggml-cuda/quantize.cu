#include "quantize.cuh"
#include "unary.cuh"
#include <cstdint>

#if defined(BLACKWELL_MMA_AVAILABLE)
// this maps to 256-bit loads in PTX on supported devices,
// and otherwise falls back to 2 128-bit loads
struct __builtin_align__(32) float8 {
    float x; float y; float z; float w;
    float p; float q; float r; float s;
};

#if CUDART_VERSION >= 12080
static __device__ __forceinline__ float nvfp4_native_scale_error(
        const float vals[QK_NVFP4_SUB], const float inv_col_scale, const float inv_scale, const float scale) {
    const float scale_dequant = 2.0f * scale;
    float err = 0.0f;

#pragma unroll
    for (int k = 0; k < QK_NVFP4_SUB; k += 4) {
        const float v0 = vals[k + 0] * inv_col_scale;
        const float v1 = vals[k + 1] * inv_col_scale;
        const float v2 = vals[k + 2] * inv_col_scale;
        const float v3 = vals[k + 3] * inv_col_scale;

        const __nv_fp4x4_e2m1 q(make_float4(v0 * inv_scale, v1 * inv_scale, v2 * inv_scale, v3 * inv_scale));
        const __nv_fp4x4_storage_t q_storage = q.__x;
        const __nv_fp4x2_storage_t q_lo = static_cast<__nv_fp4x2_storage_t>(q_storage);
        const __nv_fp4x2_storage_t q_hi = static_cast<__nv_fp4x2_storage_t>(q_storage >> 8U);

        const __half2_raw hraw2_lo = __nv_cvt_fp4x2_to_halfraw2(q_lo, __NV_E2M1);
        const __half2_raw hraw2_hi = __nv_cvt_fp4x2_to_halfraw2(q_hi, __NV_E2M1);
        const __half2 h2_lo = static_cast<__half2>(hraw2_lo);
        const __half2 h2_hi = static_cast<__half2>(hraw2_hi);
        const float2 dq_lo = __half22float2(h2_lo);
        const float2 dq_hi = __half22float2(h2_hi);

        const float err0 = fabsf(v0) - fabsf(dq_lo.x) * scale_dequant;
        const float err1 = fabsf(v1) - fabsf(dq_lo.y) * scale_dequant;
        const float err2 = fabsf(v2) - fabsf(dq_hi.x) * scale_dequant;
        const float err3 = fabsf(v3) - fabsf(dq_hi.y) * scale_dequant;

        err = fmaf(err0, err0, err);
        err = fmaf(err1, err1, err);
        err = fmaf(err2, err2, err);
        err = fmaf(err3, err3, err);
    }

    return err;
}
#endif // CUDART_VERSION >= 12080
#endif // defined(BLACKWELL_MMA_AVAILABLE)

// swizzle_iq4: activation layout consumed by vec_dot_iq4_xs_q8_1 (vecdotq.cuh). Within each
// 32-byte q8_1 block, element k is stored at byte 2*(k%16) + k/16 so that one 32-bit load
// holds the four activations paired with the low and high nibbles of two IQ4_XS bytes.
// ds is unchanged. Only the MMVQ path consumes this buffer, keyed on the weight type.
template <bool swizzle_iq4, bool has_mul = false>
__launch_bounds__(CUDA_QUANTIZE_BLOCK_SIZE, 1)
static __global__ void quantize_q8_1(
        const float * x_ptr, const float * x_mul_ptr, void * vy_ptr,
        const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne0, const uint32_t ne1, const uint3 ne2) {
    ggml_cuda_pdl_lc();
    const float * GGML_CUDA_RESTRICT x     = x_ptr;
    const float * GGML_CUDA_RESTRICT x_mul = x_mul_ptr;
    void        * GGML_CUDA_RESTRICT vy    = vy_ptr;
    const int64_t i0 = (int64_t)blockDim.x*blockIdx.x + threadIdx.x;

    if (i0 >= ne0) {
        return;
    }

    const int64_t i3 = fastdiv(blockIdx.z, ne2);
    const int64_t i2 = blockIdx.z - i3*ne2.z;
    const int64_t i1 = blockIdx.y;

    const int64_t & i00 = i0;
    const int64_t & i01 = i1;
    const int64_t & i02 = i2;
    const int64_t & i03 = i3;

    const int64_t i_cont = ((i3*ne2.z + i2) * ne1 + i1) * ne0 + i0;

    block_q8_1 * y = (block_q8_1 *) vy;

    const int64_t ib  = i_cont / QK8_1; // block index
    const int64_t iqs = i_cont % QK8_1; // quant index

    ggml_cuda_pdl_sync();
    const int64_t idx = i03*s03 + i02*s02 + i01*s01 + i00;
    float xi = i0 < ne00 ? x[idx] : 0.0f;
    if constexpr (has_mul) {
        if (i0 < ne00) {
            xi *= x_mul[idx];
        }
    }
    float amax = fabsf(xi);
    float sum = xi;

    amax = warp_reduce_max<QK8_1>(amax);
    sum  = warp_reduce_sum<QK8_1>(sum);

    const float  d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);

    if constexpr (swizzle_iq4) {
        y[ib].qs[2*(iqs % 16) + iqs/16] = q;
    } else {
        y[ib].qs[iqs] = q;
    }

    if (iqs > 0) {
        return;
    }

    y[ib].ds = make_half2(d, sum);
}

__launch_bounds__(CUDA_QUANTIZE_BLOCK_SIZE, 1)
static __global__ void quantize_q8_1_multi(
        const quantize_q8_1_multi_args args,
        const int64_t ne00, const int64_t ne0, const uint32_t ne1) {
    ggml_cuda_pdl_lc();
    const int64_t i0 = (int64_t) blockDim.x * blockIdx.x + threadIdx.x;
    if (i0 >= ne0) {
        return;
    }
    const int64_t i1 = blockIdx.y;
    const int     v  = blockIdx.z;

    const float * x = args.x[0];
    void        * vy = args.vy[0];
    int64_t       s01 = args.s01[0];
#pragma unroll
    for (int k = 1; k < CUDA_QUANTIZE_Q8_1_MULTI_MAX; ++k) {
        if (v == k) {
            x   = args.x[k];
            vy  = args.vy[k];
            s01 = args.s01[k];
        }
    }

    const int64_t i_cont = i1 * ne0 + i0;
    block_q8_1 * y = (block_q8_1 *) vy;
    const int64_t ib  = i_cont / QK8_1;
    const int64_t iqs = i_cont % QK8_1;

    ggml_cuda_pdl_sync();
    const float xi = i0 < ne00 ? x[i1 * s01 + i0] : 0.0f;
    float amax = fabsf(xi);
    float sum  = xi;

    amax = warp_reduce_max<QK8_1>(amax);
    sum  = warp_reduce_sum<QK8_1>(sum);

    const float  d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);

    y[ib].qs[iqs] = q;
    if (iqs == 0) {
        y[ib].ds = make_half2(d, sum);
    }
}

#if !defined(GGML_USE_HIP)
template<bool pdl = false>
static __global__ void quantize_fp8_q8_1(
        const float * x, const int32_t * marker, block_q8_1 * y,
        int64_t width, int64_t padded_width) {
    if constexpr (pdl) {
        ggml_cuda_pdl_lc();
        ggml_cuda_pdl_sync();
    }
    x += blockIdx.y * width;
    y += blockIdx.y * (padded_width / QK8_1);

    // Same reduction and scale operations as fp8_dynamic_fake_quant_kernel.
    float local_max = 0.0f;
    for (int64_t col = threadIdx.x; col < width; col += blockDim.x) {
        local_max = fmaxf(local_max, fabsf(x[col]));
    }
    __shared__ float maxima[256];
    maxima[threadIdx.x] = local_max;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            maxima[threadIdx.x] = fmaxf(maxima[threadIdx.x], maxima[threadIdx.x + stride]);
        }
        __syncthreads();
    }
    float absmax = maxima[0];
    if (marker != nullptr) {
        const float upper_bound = __int_as_float(marker[0]);
        if (upper_bound > 0.0f) {
            absmax = fminf(absmax, upper_bound);
        }
    }
    const float fp8_d = absmax / 448.0f;
    const float inverse = absmax == 0.0f ? 0.0f : 1.0f / fp8_d;
    // Replicate the maximum reduction so each CTA can pack a short independent
    // tile instead of serializing all block32 reductions on a single CTA.
    const int64_t col = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (col < padded_width) {
        float xi = 0.0f;
        if (col < width) {
            const __nv_fp8_e4m3 q(x[col] * inverse);
            xi = float(q) * fp8_d;
        }
        // Keep the existing Q8_1 warp reduction and rounding order.
        const float amax = warp_reduce_max<QK8_1>(fabsf(xi));
        const float sum = warp_reduce_sum<QK8_1>(xi);
        const float d = amax / 127.0f;
        const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);
        y[col / QK8_1].qs[col % QK8_1] = q;
        if (col % QK8_1 == 0) {
            y[col / QK8_1].ds = make_half2(d, sum);
        }
    }
}

void quantize_row_fp8_q8_1_cuda(
        const float * x, const int32_t * marker, void * vy,
        int64_t width, int64_t padded_width, int64_t rows, cudaStream_t stream) {
    GGML_ASSERT(width > 0 && padded_width >= width && padded_width % QK8_1 == 0);
    const dim3 grid((padded_width + 255) / 256, rows);
    // Let the one-token consumer prepare its weight/LUT data while packing runs.
    // Other architectures retain their existing launch path.
    const bool pdl = ggml_cuda_info().devices[ggml_cuda_get_device()].cc == GGML_CUDA_CC_BLACKWELL;
    if (pdl) {
        ggml_cuda_kernel_launch(quantize_fp8_q8_1<true>,
            ggml_cuda_kernel_launch_params(grid, dim3(256), 0, stream),
            x, marker, static_cast<block_q8_1 *>(vy), width, padded_width);
    } else {
        quantize_fp8_q8_1<false><<<grid, 256, 0, stream>>>(
            x, marker, static_cast<block_q8_1 *>(vy), width, padded_width);
        CUDA_CHECK(cudaGetLastError());
    }
}
#endif

__device__ __forceinline__ uint8_t compute_e8m0_scale(float amax) {
    if (!(amax > 0.0f)) {
        return 0;
    }

    // FP4 E2M1: max exponent (unbiased) is 2.
    constexpr int FP4_E2M1_EMAX = 2;

    const float e = log2f(amax);

    // "even" -> round-to-nearest integer, ties-to-even
    const int e_int = __float2int_rn(e);

    const int shared_exp = e_int - FP4_E2M1_EMAX;

    int biased = shared_exp + 127;

    biased = max(biased, 0);
    biased = min(biased, 254);

    return static_cast<uint8_t>(biased);
}

// scatter: grid over tokens, quantize once, write to all the token's compact rows
template <bool scatter, bool use_aligned_float8, int BLOCK_SIZE = CUDA_QUANTIZE_BLOCK_SIZE_MMQ, bool emit_pdl_lc = false>
static __global__ void quantize_mmq_nvfp4(
        const float * x, const int32_t * ids, void * vy, float * scale,
        const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne0, const int64_t ne1, const int64_t ne2, const int n_expert_used) {
#if defined(BLACKWELL_MMA_AVAILABLE)
    int64_t base_idx;
    int64_t scatter_row = -1;
    if constexpr (scatter) {
        // x_row depends only on blockIdx.x (token), NOT on ids: run amax scan concurrently
        // with preceding routing sort via PDL, then pdl_sync before reading ids.
        base_idx = (int64_t) blockIdx.x * s02; // one physical row per token
    } else {
        ggml_cuda_pdl_sync();
        const int64_t i2  = blockIdx.y % ne2;
        const int64_t i3  = blockIdx.y / ne2;
        const int64_t i01 = ids ? ids[blockIdx.x] : blockIdx.x;
        base_idx = i3 * s03 + i2 * s02 + i01 * s01;
    }
    const float * GGML_CUDA_RESTRICT x_row = x + base_idx;

    float amax = 0.0f;
    if constexpr (use_aligned_float8) {
        for (int64_t i0 = 8 * threadIdx.x; i0 < ne00; i0 += 8 * BLOCK_SIZE) {
            const float * x_base = x_row + i0;
            const float8 v = reinterpret_cast<const float8 *>(x_base)[0];
            amax = fmaxf(amax, fabsf(v.x));
            amax = fmaxf(amax, fabsf(v.y));
            amax = fmaxf(amax, fabsf(v.z));
            amax = fmaxf(amax, fabsf(v.w));
            amax = fmaxf(amax, fabsf(v.p));
            amax = fmaxf(amax, fabsf(v.q));
            amax = fmaxf(amax, fabsf(v.r));
            amax = fmaxf(amax, fabsf(v.s));
        }
    } else {
        for (int64_t i0 = threadIdx.x; i0 < ne00; i0 += BLOCK_SIZE) {
            amax = fmaxf(amax, fabsf(x_row[i0]));
        }
    }

    amax = warp_reduce_max<WARP_SIZE>(amax);

    __shared__ float warp_amax[BLOCK_SIZE / WARP_SIZE];
    const int lane = threadIdx.x % WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;

    if (lane == 0) {
        warp_amax[warp] = amax;
    }
    __syncthreads();

    if constexpr (scatter) {
        ggml_cuda_pdl_sync();
        if constexpr (emit_pdl_lc) {
            ggml_cuda_pdl_lc();
        }
        if (gridDim.y > 1) {
            scatter_row = ids[(int64_t) blockIdx.x * n_expert_used + blockIdx.y];
            if (scatter_row < 0) {
                return;
            }
        }
    }

    if (warp == 0) {
        amax = threadIdx.x < int(BLOCK_SIZE / WARP_SIZE) ? warp_amax[lane] : 0.0f;
        amax = warp_reduce_max<WARP_SIZE>(amax);
        if (lane == 0) {
            warp_amax[0] = amax / (6.0f * 448.0f);
            if constexpr (scatter) {
                if (gridDim.y > 1) {
                    scale[scatter_row] = warp_amax[0];
                } else {
#pragma unroll
                    for (int slot = 0; slot < n_expert_used; ++slot) {
                        const int64_t i = ids[(int64_t) blockIdx.x * n_expert_used + slot];
                        if (i < 0) { continue; } // slot routed to another device (expert-parallel window)
                        scale[i] = warp_amax[0];
                    }
                }
            } else {
                scale[blockIdx.y * ne1 + blockIdx.x] = warp_amax[0];
            }
        }
    }
    __syncthreads();

    block_fp4_mmq * y = (block_fp4_mmq *) vy;
    const int64_t n_subblocks = (ne0 + QK_NVFP4_SUB - 1) / QK_NVFP4_SUB;

    for (int64_t isb = threadIdx.x; isb < n_subblocks; isb += BLOCK_SIZE) {
        const int64_t i0_base = isb * QK_NVFP4_SUB;
        const int64_t k_block = i0_base / QK_FP4_MMQ;
        const int sub = (i0_base % QK_FP4_MMQ) / QK_NVFP4_SUB;

        const float row_scale = warp_amax[0];
        const float inv_col_scale = row_scale > 0.0f ? 1.0f / row_scale : 0.0f;

        float vals[QK_NVFP4_SUB];
        if constexpr (use_aligned_float8) {
            const float * x_base = x_row + i0_base;
            const float8 v0 = i0_base +  7 < ne00 ? reinterpret_cast<const float8 *>(x_base)[0]     : float8{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            const float8 v1 = i0_base + 15 < ne00 ? reinterpret_cast<const float8 *>(x_base + 8)[0] : float8{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            vals[0] = v0.x; vals[1] = v0.y; vals[2] = v0.z; vals[3] = v0.w;
            vals[4] = v0.p; vals[5] = v0.q; vals[6] = v0.r; vals[7] = v0.s;
            vals[8] = v1.x; vals[9] = v1.y; vals[10] = v1.z; vals[11] = v1.w;
            vals[12] = v1.p; vals[13] = v1.q; vals[14] = v1.r; vals[15] = v1.s;
        } else {
#pragma unroll
            for (int k = 0; k < QK_NVFP4_SUB; ++k) {
                const int64_t i00 = i0_base + k;
                vals[k] = i00 < ne00 ? x_row[i00] : 0.0f;
            }
        }

        uint32_t q0 = 0;
        uint32_t q1 = 0;

        float amax_sub = 0.0f;
#pragma unroll
        for (int k = 0; k < QK_NVFP4_SUB; ++k) {
            amax_sub = fmaxf(amax_sub, fabsf(vals[k] * inv_col_scale));
        }

        static constexpr int test_offsets[5] = { 0, -1, 1, -2, 2 };
        const int first_fp8_code = (int) ggml_cuda_fp32_to_ue4m3(amax_sub / 6.0f);

        uint8_t fp8_code = (uint8_t) first_fp8_code;
        float subblock_scale = ggml_cuda_ue4m3_to_fp32(fp8_code);
        float inv_scale_err = subblock_scale > 0.0f ? 0.5f / subblock_scale : 0.0f;
#if CUDART_VERSION >= 12080
        float best_err = nvfp4_native_scale_error(vals, inv_col_scale, inv_scale_err, subblock_scale);
#else
        float best_err = 0.0f;
#pragma unroll
        for (int k = 0; k < QK_NVFP4_SUB; ++k) {
            const float v = vals[k] * inv_col_scale;
            const uint8_t q = ggml_cuda_float_to_fp4_e2m1(v, inv_scale_err);
            const float err_diff = fabsf(v) - fabsf(kvalues_fp4[q & 0x7]) * subblock_scale;
            best_err = fmaf(err_diff, err_diff, best_err);
        }
#endif // CUDART_VERSION >= 12080

#pragma unroll
        for (int i = 1; i < 5; ++i) {
            const int test_code = first_fp8_code + test_offsets[i];
            if (test_code < 0 || test_code > 0x7e) {
                continue;
            }

            const float test_scale = ggml_cuda_ue4m3_to_fp32((uint8_t) test_code);
            const float test_inv_scale = test_scale > 0.0f ? 0.5f / test_scale : 0.0f;
#if CUDART_VERSION >= 12080
            const float cur_err = nvfp4_native_scale_error(vals, inv_col_scale, test_inv_scale, test_scale);
#else
            float cur_err = 0.0f;
#pragma unroll
            for (int k = 0; k < QK_NVFP4_SUB; ++k) {
                const float v = vals[k] * inv_col_scale;
                const uint8_t q = ggml_cuda_float_to_fp4_e2m1(v, test_inv_scale);
                const float err_diff = fabsf(v) - fabsf(kvalues_fp4[q & 0x7]) * test_scale;
                cur_err = fmaf(err_diff, err_diff, cur_err);
            }
#endif // CUDART_VERSION >= 12080

            if (cur_err < best_err) {
                best_err = cur_err;
                fp8_code = (uint8_t) test_code;
                subblock_scale = test_scale;
            }
        }
#if CUDART_VERSION >= 12080
        const float inv_scale = subblock_scale > 0.0f ? 0.5f / subblock_scale : 0.0f;
        const float s = inv_col_scale * inv_scale;

        __nv_fp4x4_e2m1 q0_lo(make_float4(vals[0] * s, vals[8]  * s, vals[1] * s, vals[9]  * s));
        __nv_fp4x4_e2m1 q0_hi(make_float4(vals[2] * s, vals[10] * s, vals[3] * s, vals[11] * s));
        __nv_fp4x4_e2m1 q1_lo(make_float4(vals[4] * s, vals[12] * s, vals[5] * s, vals[13] * s));
        __nv_fp4x4_e2m1 q1_hi(make_float4(vals[6] * s, vals[14] * s, vals[7] * s, vals[15] * s));

        const char2 q0_lo_c = *reinterpret_cast<char2 *>(&q0_lo);
        const char2 q0_hi_c = *reinterpret_cast<char2 *>(&q0_hi);
        const char2 q1_lo_c = *reinterpret_cast<char2 *>(&q1_lo);
        const char2 q1_hi_c = *reinterpret_cast<char2 *>(&q1_hi);

        q0 = uint32_t(uint8_t(q0_lo_c.x)) | (uint32_t(uint8_t(q0_lo_c.y)) <<  8) |
            (uint32_t(uint8_t(q0_hi_c.x)) << 16) | (uint32_t(uint8_t(q0_hi_c.y)) << 24);
        q1 = uint32_t(uint8_t(q1_lo_c.x)) | (uint32_t(uint8_t(q1_lo_c.y)) <<  8) |
            (uint32_t(uint8_t(q1_hi_c.x)) << 16) | (uint32_t(uint8_t(q1_hi_c.y)) << 24);
#else
        const float inv_scale = subblock_scale > 0.0f ? 0.5f / subblock_scale : 0.0f;
#pragma unroll
        for (int k = 0; k < QK_NVFP4_SUB / 4; ++k) {
            q0 |= uint32_t(ggml_cuda_float_to_fp4_e2m1(vals[k + 0] * inv_col_scale, inv_scale)) << (8 * k);
            q0 |= uint32_t(ggml_cuda_float_to_fp4_e2m1(vals[k + 8] * inv_col_scale, inv_scale)) << (8 * k + 4);
            q1 |= uint32_t(ggml_cuda_float_to_fp4_e2m1(vals[k + 4] * inv_col_scale, inv_scale)) << (8 * k);
            q1 |= uint32_t(ggml_cuda_float_to_fp4_e2m1(vals[k + 12] * inv_col_scale, inv_scale)) << (8 * k + 4);
        }
#endif // CUDART_VERSION >= 12080

        if constexpr (scatter) {
            if (gridDim.y > 1) {
                block_fp4_mmq * yb = y + (k_block * ne1 + scatter_row);
                uint32_t * yqs = reinterpret_cast<uint32_t *>(yb->qs);
                yqs[2 * sub + 0] = q0;
                yqs[2 * sub + 1] = q1;
                reinterpret_cast<uint8_t *>(yb->d4)[sub] = fp8_code;
            } else {
#pragma unroll
                for (int slot = 0; slot < n_expert_used; ++slot) {
                    const int64_t i = ids[(int64_t) blockIdx.x * n_expert_used + slot];
                    if (i < 0) { continue; } // slot routed to another device (expert-parallel window)
                    block_fp4_mmq * yb = y + (k_block * ne1 + i);
                    uint32_t * yqs = reinterpret_cast<uint32_t *>(yb->qs);
                    yqs[2 * sub + 0] = q0;
                    yqs[2 * sub + 1] = q1;
                    reinterpret_cast<uint8_t *>(yb->d4)[sub] = fp8_code;
                }
            }
        } else {
            const int64_t blocks_per_col = (ne0 + QK_FP4_MMQ - 1) / QK_FP4_MMQ;
            block_fp4_mmq * yb = y + (blockIdx.y * (blocks_per_col * ne1) + k_block * ne1 + blockIdx.x);
            uint32_t * yqs = reinterpret_cast<uint32_t *>(yb->qs);
            yqs[2 * sub + 0] = q0;
            yqs[2 * sub + 1] = q1;
            reinterpret_cast<uint8_t *>(yb->d4)[sub] = fp8_code;
        }
    }
#else
    GGML_UNUSED_VARS(x, ids, vy, scale, ne00, s01, s02, s03, ne0, ne1, ne2, n_expert_used);
    NO_DEVICE_CODE; // This is for Blackwell NVFP4 activations only.
#endif // defined(BLACKWELL_MMA_AVAILABLE)

}

static __device__ __forceinline__ float ggml_cuda_fast_tanhf(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750 && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    float y;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
#else
    return tanhf(x);
#endif
}

template <bool has_scale, int BLOCK_SIZE>
static __global__ void situ_quantize_mmq_nvfp4(
        const float * gate, const float * up,
        const float * row_scale, const int32_t * ids,
        void * vy, float * scale,
        const int64_t ne00, const int64_t g_s1, const int64_t u_s1,
        const int64_t ne0, const int64_t ne1,
        const float s0, const float b0, const float s1, const float b1,
        const float s2, const float b2, const float s3, const float b3) {
#if defined(BLACKWELL_MMA_AVAILABLE)
    ggml_cuda_pdl_lc();
    extern __shared__ float s_situ[];
    __shared__ float warp_amax[BLOCK_SIZE / WARP_SIZE];

    const int tid  = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int warp = tid / WARP_SIZE;

    ggml_cuda_pdl_sync();

    const int64_t i01 = ids ? ids[blockIdx.x] : blockIdx.x;
    const float rs = has_scale ? row_scale[i01] : 1.0f;

    const float4 * GGML_CUDA_RESTRICT gate4 = reinterpret_cast<const float4 *>(gate + i01 * g_s1);
    const float4 * GGML_CUDA_RESTRICT up4   = reinterpret_cast<const float4 *>(up   + i01 * u_s1);
    float4 * s_situ4 = reinterpret_cast<float4 *>(s_situ);

    auto eval_situ = [=] __device__ (float g, float u) -> float {
        if constexpr (has_scale) {
            g = __fmul_rn(g, rs);
            u = __fmul_rn(u, rs);
        }
        const float act = s1 * ggml_cuda_fast_tanhf(s0 * g + b0) + b1;
        const float sig = __fdividef(1.0f, 1.0f + __expf(-g));
        const float lin = s3 * ggml_cuda_fast_tanhf(s2 * u + b2) + b3;
        return __fmul_rn(__fmul_rn(act, sig), lin);
    };

    const int n4 = int(ne00 / 4);
    float amax = 0.0f;
    for (int i4 = tid; i4 < n4; i4 += BLOCK_SIZE) {
        const float4 gv = gate4[i4];
        const float4 uv = up4[i4];
        const float4 sv = make_float4(
            eval_situ(gv.x, uv.x),
            eval_situ(gv.y, uv.y),
            eval_situ(gv.z, uv.z),
            eval_situ(gv.w, uv.w));
        s_situ4[i4] = sv;
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(sv.x), fabsf(sv.y)), fmaxf(fabsf(sv.z), fabsf(sv.w))));
    }

    amax = warp_reduce_max<WARP_SIZE>(amax);
    if (lane == 0) {
        warp_amax[warp] = amax;
    }
    __syncthreads();

    if (warp == 0) {
        amax = tid < int(BLOCK_SIZE / WARP_SIZE) ? warp_amax[lane] : 0.0f;
        amax = warp_reduce_max<WARP_SIZE>(amax);
        if (lane == 0) {
            const float rscale = amax / (6.0f * 448.0f);
            warp_amax[0] = rscale;
            scale[blockIdx.x] = rscale;
        }
    }
    __syncthreads();

    block_fp4_mmq * y = (block_fp4_mmq *) vy;
    const int64_t n_subblocks = (ne0 + QK_NVFP4_SUB - 1) / QK_NVFP4_SUB;
    const float col_scale = warp_amax[0];
    const float inv_col_scale = col_scale > 0.0f ? 1.0f / col_scale : 0.0f;

    for (int64_t isb = tid; isb < n_subblocks; isb += BLOCK_SIZE) {
        const int64_t i0_base = isb * QK_NVFP4_SUB;
        const int64_t k_block = i0_base / QK_FP4_MMQ;
        const int sub = int((i0_base % QK_FP4_MMQ) / QK_NVFP4_SUB);

        block_fp4_mmq * yb = y + (k_block * ne1 + blockIdx.x);
        uint32_t * yqs = reinterpret_cast<uint32_t *>(yb->qs);

        if (i0_base >= ne00) {
            yqs[2 * sub + 0] = 0;
            yqs[2 * sub + 1] = 0;
            reinterpret_cast<uint8_t *>(yb->d4)[sub] = 0;
            continue;
        }

        const float4 v0 = s_situ4[i0_base / 4 + 0];
        const float4 v1 = s_situ4[i0_base / 4 + 1];
        const float4 v2 = s_situ4[i0_base / 4 + 2];
        const float4 v3 = s_situ4[i0_base / 4 + 3];
        float vals[QK_NVFP4_SUB] = {
            v0.x, v0.y, v0.z, v0.w,
            v1.x, v1.y, v1.z, v1.w,
            v2.x, v2.y, v2.z, v2.w,
            v3.x, v3.y, v3.z, v3.w
        };

        float amax_sub = 0.0f;
#pragma unroll
        for (int k = 0; k < QK_NVFP4_SUB; ++k) {
            amax_sub = fmaxf(amax_sub, fabsf(vals[k] * inv_col_scale));
        }

        static constexpr int test_offsets[5] = { 0, -1, 1, -2, 2 };
        const int first_fp8_code = (int) ggml_cuda_fp32_to_ue4m3(amax_sub / 6.0f);

        uint8_t fp8_code = (uint8_t) first_fp8_code;
        float subblock_scale = ggml_cuda_ue4m3_to_fp32(fp8_code);
        float inv_scale_err = subblock_scale > 0.0f ? 0.5f / subblock_scale : 0.0f;
#if CUDART_VERSION >= 12080
        float best_err = nvfp4_native_scale_error(vals, inv_col_scale, inv_scale_err, subblock_scale);
#else
        float best_err = 0.0f;
#pragma unroll
        for (int k = 0; k < QK_NVFP4_SUB; ++k) {
            const float v = vals[k] * inv_col_scale;
            const uint8_t q = ggml_cuda_float_to_fp4_e2m1(v, inv_scale_err);
            const float err_diff = fabsf(v) - fabsf(kvalues_fp4[q & 0x7]) * subblock_scale;
            best_err = fmaf(err_diff, err_diff, best_err);
        }
#endif

#pragma unroll
        for (int i = 1; i < 5; ++i) {
            const int test_code = first_fp8_code + test_offsets[i];
            if (test_code < 0 || test_code > 0x7e) {
                continue;
            }
            const float test_scale = ggml_cuda_ue4m3_to_fp32((uint8_t) test_code);
            const float test_inv_scale = test_scale > 0.0f ? 0.5f / test_scale : 0.0f;
#if CUDART_VERSION >= 12080
            const float cur_err = nvfp4_native_scale_error(vals, inv_col_scale, test_inv_scale, test_scale);
#else
            float cur_err = 0.0f;
#pragma unroll
            for (int k = 0; k < QK_NVFP4_SUB; ++k) {
                const float v = vals[k] * inv_col_scale;
                const uint8_t q = ggml_cuda_float_to_fp4_e2m1(v, test_inv_scale);
                const float err_diff = fabsf(v) - fabsf(kvalues_fp4[q & 0x7]) * test_scale;
                cur_err = fmaf(err_diff, err_diff, cur_err);
            }
#endif
            if (cur_err < best_err) {
                best_err = cur_err;
                fp8_code = (uint8_t) test_code;
                subblock_scale = test_scale;
            }
        }

        uint32_t q0 = 0;
        uint32_t q1 = 0;
#if CUDART_VERSION >= 12080
        const float inv_scale = subblock_scale > 0.0f ? 0.5f / subblock_scale : 0.0f;
        const float s = inv_col_scale * inv_scale;

        __nv_fp4x4_e2m1 q0_lo(make_float4(vals[0] * s, vals[8]  * s, vals[1] * s, vals[9]  * s));
        __nv_fp4x4_e2m1 q0_hi(make_float4(vals[2] * s, vals[10] * s, vals[3] * s, vals[11] * s));
        __nv_fp4x4_e2m1 q1_lo(make_float4(vals[4] * s, vals[12] * s, vals[5] * s, vals[13] * s));
        __nv_fp4x4_e2m1 q1_hi(make_float4(vals[6] * s, vals[14] * s, vals[7] * s, vals[15] * s));

        const char2 q0_lo_c = *reinterpret_cast<char2 *>(&q0_lo);
        const char2 q0_hi_c = *reinterpret_cast<char2 *>(&q0_hi);
        const char2 q1_lo_c = *reinterpret_cast<char2 *>(&q1_lo);
        const char2 q1_hi_c = *reinterpret_cast<char2 *>(&q1_hi);

        q0 = uint32_t(uint8_t(q0_lo_c.x)) | (uint32_t(uint8_t(q0_lo_c.y)) <<  8) |
            (uint32_t(uint8_t(q0_hi_c.x)) << 16) | (uint32_t(uint8_t(q0_hi_c.y)) << 24);
        q1 = uint32_t(uint8_t(q1_lo_c.x)) | (uint32_t(uint8_t(q1_lo_c.y)) <<  8) |
            (uint32_t(uint8_t(q1_hi_c.x)) << 16) | (uint32_t(uint8_t(q1_hi_c.y)) << 24);
#else
        const float inv_scale = subblock_scale > 0.0f ? 0.5f / subblock_scale : 0.0f;
#pragma unroll
        for (int k = 0; k < QK_NVFP4_SUB / 4; ++k) {
            q0 |= uint32_t(ggml_cuda_float_to_fp4_e2m1(vals[k + 0] * inv_col_scale, inv_scale)) << (8 * k);
            q0 |= uint32_t(ggml_cuda_float_to_fp4_e2m1(vals[k + 8] * inv_col_scale, inv_scale)) << (8 * k + 4);
            q1 |= uint32_t(ggml_cuda_float_to_fp4_e2m1(vals[k + 4] * inv_col_scale, inv_scale)) << (8 * k);
            q1 |= uint32_t(ggml_cuda_float_to_fp4_e2m1(vals[k + 12] * inv_col_scale, inv_scale)) << (8 * k + 4);
        }
#endif
        yqs[2 * sub + 0] = q0;
        yqs[2 * sub + 1] = q1;
        reinterpret_cast<uint8_t *>(yb->d4)[sub] = fp8_code;
    }
#else
    GGML_UNUSED_VARS(gate, up, row_scale, ids, vy, scale, ne00, g_s1, u_s1, ne0, ne1,
        s0, b0, s1, b1, s2, b2, s3, b3);
    NO_DEVICE_CODE;
#endif
}

// quantize values in the format mxfp4 is stored which is interleaved nibbles
// i.e. a block a0-a31 is represented as a0a16,a1a17 ...a15a31
// scatter: grid over tokens, quantize once, write to all the token's compact rows
template <bool scatter>
static __global__ void quantize_mmq_mxfp4(const float * x,
                                          const int32_t * ids,
                                          void * vy,
                                          const int64_t ne00,
                                          const int64_t s01,
                                          const int64_t s02,
                                          const int64_t s03,
                                          const int64_t ne0,
                                          const int     ne1,
                                          const int     ne2,
                                          const int     n_expert_used) {
    constexpr int vals_per_scale = 32;
    constexpr int vals_per_warp  = 2 * vals_per_scale;  // Each warp processes 2 blocks of 32 = 64 values

    const int warp_id = threadIdx.y;
    const int lane_id_32 = threadIdx.x;

    const int nwarps = blockDim.y;

    const int64_t warp_start_offset = (blockIdx.y * nwarps + warp_id) * vals_per_warp;

    if (warp_start_offset >= ne0) {
        return;
    }

    const int64_t block_fp4_mmq_size = QK_FP4_MMQ;
    const int64_t k_block            = warp_start_offset / block_fp4_mmq_size;
    const int64_t quad_idx_in_block  = (warp_start_offset % block_fp4_mmq_size) / vals_per_warp;

    const int group_id = lane_id_32 / 4;
    const int lane_in_group = lane_id_32 % 4;
    const int base = group_id * 2;

    ggml_cuda_pdl_sync();
    int64_t base_pos;
    if constexpr (scatter) {
        base_pos = (int64_t) blockIdx.x * s02; // one physical row per token
    } else {
        const int64_t i2  = blockIdx.z % ne2;
        const int64_t i3  = blockIdx.z / ne2;
        const int64_t i01 = ids ? ids[blockIdx.x] : blockIdx.x;
        base_pos = i3 * s03 + i2 * s02 + i01 * s01;
    }

    uint8_t scales[2];
    char2   packed[2];

#pragma unroll
    for (int b = 0; b < 2; ++b) {
        const int64_t i0 = warp_start_offset + b * vals_per_scale + lane_id_32;
        const float xi = (i0 < ne00) ? x[base_pos + i0] : 0.0f;

        float amax = fabsf(xi);
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFULL, amax, mask, WARP_SIZE));
        }

        const uint8_t e = compute_e8m0_scale(amax);
        scales[b] = e;
        const float inv_s = (amax == 0.0f) ? 0.0f : __frcp_rn(ggml_cuda_e8m0_to_fp32(e));

#if CUDART_VERSION >= 12080
        const float scaled_val = xi * inv_s;

        const float val0 = __shfl_sync(0xFFFFFFFFULL, scaled_val, base, WARP_SIZE);
        const float val1 = __shfl_sync(0xFFFFFFFFULL, scaled_val, base + 16, WARP_SIZE);
        const float val2 = __shfl_sync(0xFFFFFFFFULL, scaled_val, base + 1, WARP_SIZE);
        const float val3 = __shfl_sync(0xFFFFFFFFULL, scaled_val, base + 17, WARP_SIZE);

        __nv_fp4x4_e2m1 fp4_packed(make_float4(val0, val1, val2, val3));
        packed[b] = *(char2 *) &fp4_packed;
#else
        // Fallback: manual FP4 conversion using LUT
        const uint8_t q_val = ggml_cuda_float_to_fp4_e2m1(xi, inv_s);

        const uint8_t q_lo_0 = __shfl_sync(0xFFFFFFFFULL, q_val, base,      WARP_SIZE);
        const uint8_t q_lo_1 = __shfl_sync(0xFFFFFFFFULL, q_val, base + 1,  WARP_SIZE);
        const uint8_t q_hi_0 = __shfl_sync(0xFFFFFFFFULL, q_val, base + 16, WARP_SIZE);
        const uint8_t q_hi_1 = __shfl_sync(0xFFFFFFFFULL, q_val, base + 17, WARP_SIZE);

        char2 q;
        q.x = (q_hi_0 << 4) | q_lo_0;
        q.y = (q_hi_1 << 4) | q_lo_1;
        packed[b] = q;
#endif // CUDART_VERSION >= 12080
    }

    block_fp4_mmq * y = (block_fp4_mmq *) vy;
    if constexpr (scatter) {
#pragma unroll
        for (int slot = 0; slot < n_expert_used; ++slot) {
            const int64_t i = ids[(int64_t) blockIdx.x * n_expert_used + slot];
            if (i < 0) { continue; } // slot routed to another device (expert-parallel window)
            block_fp4_mmq * yb = y + (k_block * ne1 + i);
            char2 * yqs2 = (char2 *) yb->qs;
            if (lane_in_group == 0) {
                yqs2[quad_idx_in_block * 16 + 0 * 8 + group_id] = packed[0];
                yqs2[quad_idx_in_block * 16 + 1 * 8 + group_id] = packed[1];
            }
            if (lane_id_32 == 0) {
                yb->d4[quad_idx_in_block] = (scales[1] << 8) | scales[0];
            }
        }
    } else {
        const int64_t ib0 = blockIdx.z * ((int64_t) ne1 * (ne0 / block_fp4_mmq_size));
        block_fp4_mmq * yb = y + (ib0 + k_block * ne1 + blockIdx.x);
        char2 * yqs2 = (char2 *) yb->qs;
        if (lane_in_group == 0) {
            yqs2[quad_idx_in_block * 16 + 0 * 8 + group_id] = packed[0];
            yqs2[quad_idx_in_block * 16 + 1 * 8 + group_id] = packed[1];
        }
        if (lane_id_32 == 0) {
            yb->d4[quad_idx_in_block] = (scales[1] << 8) | scales[0];
        }
    }
    GGML_UNUSED(n_expert_used);
}

// scatter: grid over tokens, quantize once, write to all the token's compact rows
template <mmq_q8_1_ds_layout ds_layout, bool scatter, bool quantized_sum = false, bool swiglu = false>
static __global__ void quantize_mmq_q8_1(
        const float * x, const int32_t * ids, void * vy,
        const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne0, const int ne1, const int ne2, const int n_expert_used, const float * up = nullptr) {

    constexpr int vals_per_scale = ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6 ? 64 : 32;
    constexpr int vals_per_sum   = ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6 ? 16 : 32;

    const int64_t i0 = ((int64_t)blockDim.x*blockIdx.y + threadIdx.x)*4;

    if (i0 >= ne0) {
        return;
    }

    const int64_t i00 = i0;
    ggml_cuda_pdl_sync();

    int64_t base_idx;
    if constexpr (scatter) {
        base_idx = (int64_t) blockIdx.x * s02; // one physical row per token
    } else {
        const int64_t i2  = blockIdx.z % ne2;
        const int64_t i3  = blockIdx.z / ne2;
        const int64_t i01 = ids ? ids[blockIdx.x] : blockIdx.x;
        base_idx = i3*s03 + i2*s02 + i01*s01;
    }

    const float4 * x4 = (const float4 *) x;
    block_q8_1_mmq * y = (block_q8_1_mmq *) vy;

    const int64_t k_block = i0 / QK8_1_MMQ; // column block in the channel
    const int64_t iqs     = i0 % QK8_1_MMQ; // quant index in block

    // Load 4 floats per thread and calculate max. abs. value between them:
    float4 xi = i0 < ne00 ? x4[(base_idx + i00)/4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if constexpr (swiglu) {
        const float4 u = reinterpret_cast<const float4 *>(up)[(base_idx + i00)/4];
        xi = make_float4(ggml_cuda_op_silu_single(xi.x) * u.x, ggml_cuda_op_silu_single(xi.y) * u.y,
                         ggml_cuda_op_silu_single(xi.z) * u.z, ggml_cuda_op_silu_single(xi.w) * u.w);
    }
    float amax = fabsf(xi.x);
    amax = fmaxf(amax, fabsf(xi.y));
    amax = fmaxf(amax, fabsf(xi.z));
    amax = fmaxf(amax, fabsf(xi.w));

    // Exchange max. abs. value between vals_per_scale/4 threads.
#pragma unroll
    for (int offset = vals_per_scale/8; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFULL, amax, offset, WARP_SIZE));
    }

    float sum;
    if (ds_layout != MMQ_Q8_1_DS_LAYOUT_D4 && !quantized_sum) {
        sum = xi.x + xi.y + xi.z + xi.w;

        // Calculate sums across vals_per_sum/4 threads.
#pragma unroll
        for (int offset = vals_per_sum/8; offset > 0; offset >>= 1) {
            sum += __shfl_xor_sync(0xFFFFFFFFULL, sum, offset, WARP_SIZE);
        }
    }

    const float d_inv = 127.0f / amax;
    char4 q;
    q.x = roundf(xi.x*d_inv);
    q.y = roundf(xi.y*d_inv);
    q.z = roundf(xi.z*d_inv);
    q.w = roundf(xi.w*d_inv);
    const float d = 1.0f / d_inv;

    if constexpr (quantized_sum) {
        static_assert(ds_layout == MMQ_Q8_1_DS_LAYOUT_DS4);
        // MMVQ applies Q5's offset to the reconstructed Q8 activations, not to
        // the original float sums. Preserve that correction when moving a head
        // to MMQ; activation codes and their scales are unchanged.
        int qsum = int(q.x) + int(q.y) + int(q.z) + int(q.w);
#pragma unroll
        for (int offset = vals_per_sum/8; offset > 0; offset >>= 1) {
            qsum += __shfl_xor_sync(0xFFFFFFFFULL, qsum, offset, WARP_SIZE);
        }
        sum = __half2float(__float2half(d)) * qsum;
    }

    // write the block once (normal) or to each of the token's compact rows (scatter)
    const int nwrite = scatter ? n_expert_used : 1;
#pragma unroll
    for (int slot = 0; slot < nwrite; ++slot) {
        int64_t ib;
        if constexpr (scatter) {
            const int64_t i = ids[(int64_t) blockIdx.x * n_expert_used + slot];
            if (i < 0) { continue; } // slot routed to another device (expert-parallel window)
            ib = k_block*ne1 + i;
        } else {
            const int64_t ib0 = blockIdx.z*((int64_t)gridDim.x*gridDim.y*blockDim.x/QK8_1); // first block of channel
            ib = ib0 + k_block*ne1 + blockIdx.x;
        }

        // Write back 4 int8 values as a single 32 bit value for better memory bandwidth:
        char4 * yqs4 = (char4 *) y[ib].qs;
        yqs4[iqs/4] = q;

        if (ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6) {
            if (iqs % 16 == 0 && iqs < 96) {
                y[ib].d2s6[2 + iqs/16] = sum;
                if (iqs % 64 == 0) {
                    y[ib].d2s6[iqs/64] = d;
                }
            }
        } else if (iqs % 32 == 0) {
            if (ds_layout == MMQ_Q8_1_DS_LAYOUT_DS4) {
                y[ib].ds4[iqs/32] = make_half2(d, sum);
            } else {
                y[ib].d4[iqs/32]  = d;
            }
        }
    }
    GGML_UNUSED(n_expert_used);
}

void quantize_row_q8_1_cuda(
        const float * x, const int32_t * ids, void * vy, const ggml_type type_src0,
        const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne0, const int64_t ne1, const int64_t ne2, const int64_t ne3, cudaStream_t stream) {
    GGML_ASSERT(!ids);
    GGML_ASSERT(ne0 % QK8_1 == 0);

    const uint3 ne2_fastdiv = init_fastdiv_values(ne2);

    const int64_t block_num_x = (ne0 + CUDA_QUANTIZE_BLOCK_SIZE - 1) / CUDA_QUANTIZE_BLOCK_SIZE;
    const dim3 num_blocks(block_num_x, ne1, ne2*ne3);
    const dim3 block_size(CUDA_QUANTIZE_BLOCK_SIZE, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(num_blocks, block_size, 0, stream);
    if (type_src0 == GGML_TYPE_IQ4_XS) {
        ggml_cuda_kernel_launch(quantize_q8_1<true, false>, launch_params, x, (const float *) nullptr, vy, ne00, s01, s02, s03, ne0, ne1, ne2_fastdiv);
    } else {
        ggml_cuda_kernel_launch(quantize_q8_1<false, false>, launch_params, x, (const float *) nullptr, vy, ne00, s01, s02, s03, ne0, ne1, ne2_fastdiv);
    }
}

void quantize_row_q8_1_mul_cuda(
        const float * x, const float * x_mul, void * vy, const ggml_type type_src0,
        const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne0, const int64_t ne1, const int64_t ne2, const int64_t ne3, cudaStream_t stream) {
    GGML_ASSERT(x_mul != nullptr);
    GGML_ASSERT(ne0 % QK8_1 == 0);

    const uint3 ne2_fastdiv = init_fastdiv_values(ne2);

    const int64_t block_num_x = (ne0 + CUDA_QUANTIZE_BLOCK_SIZE - 1) / CUDA_QUANTIZE_BLOCK_SIZE;
    const dim3 num_blocks(block_num_x, ne1, ne2*ne3);
    const dim3 block_size(CUDA_QUANTIZE_BLOCK_SIZE, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(num_blocks, block_size, 0, stream);
    if (type_src0 == GGML_TYPE_IQ4_XS) {
        ggml_cuda_kernel_launch(quantize_q8_1<true, true>, launch_params, x, x_mul, vy, ne00, s01, s02, s03, ne0, ne1, ne2_fastdiv);
    } else {
        ggml_cuda_kernel_launch(quantize_q8_1<false, true>, launch_params, x, x_mul, vy, ne00, s01, s02, s03, ne0, ne1, ne2_fastdiv);
    }
}

void quantize_row_q8_1_multi_cuda(
        const quantize_q8_1_multi_args & args,
        const int64_t ne00, const int64_t ne0, const int64_t ne1, cudaStream_t stream) {
    GGML_ASSERT(args.n_vecs >= 1 && args.n_vecs <= CUDA_QUANTIZE_Q8_1_MULTI_MAX);
    GGML_ASSERT(ne0 % QK8_1 == 0);

    const int64_t block_num_x = (ne0 + CUDA_QUANTIZE_BLOCK_SIZE - 1) / CUDA_QUANTIZE_BLOCK_SIZE;
    const dim3 num_blocks((unsigned) block_num_x, (unsigned) ne1, (unsigned) args.n_vecs);
    const dim3 block_size(CUDA_QUANTIZE_BLOCK_SIZE, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params(num_blocks, block_size, 0, stream);
    ggml_cuda_kernel_launch(quantize_q8_1_multi, launch_params, args, ne00, ne0, (uint32_t) ne1);
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
void quantize_mmq_swiglu_q8_1_cuda(const ggml_tensor * glu, void * vy, mmq_q8_1_ds_layout layout, cudaStream_t stream) {
    // Dense, unpadded rows only. The two inputs have the same layout as the intermediate.
    const int64_t cols = glu->ne[0];
    const int64_t rows = glu->ne[1];
    GGML_ASSERT(cols % (4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ) == 0);
    const dim3 grid(rows, cols / (4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ));
    const auto * gate = static_cast<const float *>(glu->src[0]->data);
    const auto * up   = static_cast<const float *>(glu->src[1]->data);
    if (layout == MMQ_Q8_1_DS_LAYOUT_DS4) {
        // Q4_K needs the original activation sums for its minimum correction.
        quantize_mmq_q8_1<MMQ_Q8_1_DS_LAYOUT_DS4, false, false, true>
            <<<grid, CUDA_QUANTIZE_BLOCK_SIZE_MMQ, 0, stream>>>(gate, nullptr, vy, cols, cols, 0, 0, cols, rows, 1, 0, up);
    } else {
        GGML_ASSERT(layout == MMQ_Q8_1_DS_LAYOUT_D4);
        quantize_mmq_q8_1<MMQ_Q8_1_DS_LAYOUT_D4, false, false, true>
            <<<grid, CUDA_QUANTIZE_BLOCK_SIZE_MMQ, 0, stream>>>(gate, nullptr, vy, cols, cols, 0, 0, cols, rows, 1, 0, up);
    }
}
#endif

void quantize_mmq_q8_1_cuda(
        const float * x, const int32_t * ids, void * vy, const ggml_type type_src0,
        const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne0, const int64_t ne1, const int64_t ne2, const int64_t ne3, cudaStream_t stream) {
    GGML_ASSERT(ne00 % 4 == 0);
    GGML_ASSERT(ne0 % QK8_1_MMQ == 0);

    // ne1 tends to assume the highest values, therefore use it as the "x" dimension of the CUDA grid:
    const int64_t block_num_y = (ne0 + 4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ - 1) / (4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ);
    const dim3 num_blocks(ne1, block_num_y, ne2*ne3);
    const dim3 block_size(CUDA_QUANTIZE_BLOCK_SIZE_MMQ, 1, 1);
    switch (mmq_get_q8_1_ds_layout(type_src0)) {
        case MMQ_Q8_1_DS_LAYOUT_D4:
            quantize_mmq_q8_1<MMQ_Q8_1_DS_LAYOUT_D4, false>
                <<<num_blocks, block_size, 0, stream>>>(x, ids, vy, ne00, s01, s02, s03, ne0, ne1, ne2, /*n_expert_used=*/0);
            break;
        case MMQ_Q8_1_DS_LAYOUT_DS4:
            quantize_mmq_q8_1<MMQ_Q8_1_DS_LAYOUT_DS4, false>
                <<<num_blocks, block_size, 0, stream>>>(x, ids, vy, ne00, s01, s02, s03, ne0, ne1, ne2, /*n_expert_used=*/0);
            break;
        case MMQ_Q8_1_DS_LAYOUT_D2S6:
            quantize_mmq_q8_1<MMQ_Q8_1_DS_LAYOUT_D2S6, false>
                <<<num_blocks, block_size, 0, stream>>>(x, ids, vy, ne00, s01, s02, s03, ne0, ne1, ne2, /*n_expert_used=*/0);
            break;
        default:
            GGML_ABORT("fatal error");
            break;
    }
}

void quantize_mmq_q8_1_quantized_sum_cuda(
        const float * x, const int32_t * ids, void * vy, const ggml_type type_src0,
        const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne0, const int64_t ne1, const int64_t ne2, const int64_t ne3, cudaStream_t stream) {
    GGML_ASSERT(type_src0 == GGML_TYPE_Q5_K);
    GGML_ASSERT(ne00 % 4 == 0 && ne0 % QK8_1_MMQ == 0);
    const int64_t block_num_y = (ne0 + 4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ - 1) / (4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ);
    const dim3 num_blocks(ne1, block_num_y, ne2*ne3);
    const dim3 block_size(CUDA_QUANTIZE_BLOCK_SIZE_MMQ, 1, 1);
    quantize_mmq_q8_1<MMQ_Q8_1_DS_LAYOUT_DS4, false, true>
        <<<num_blocks, block_size, 0, stream>>>(x, ids, vy, ne00, s01, s02, s03, ne0, ne1, ne2, 0);
}

// scatter=true reuses the quant kernel: grid over tokens, ids = inverse map (token slot -> compact row)
void quantize_scatter_mmq_q8_1_cuda(
        const float * x, const int32_t * ids_src1_inv, void * vy, const ggml_type type_src0,
        const int64_t ne00, const int64_t stride_token, const int64_t ne0,
        const int64_t n_tokens, const int64_t nrows_dst, const int n_expert_used, cudaStream_t stream) {
    GGML_ASSERT(ne00 % 4 == 0);
    GGML_ASSERT(ne0 % QK8_1_MMQ == 0);

    const int64_t block_num_y = (ne0 + 4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ - 1) / (4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ);
    const dim3 num_blocks(n_tokens, block_num_y, 1);
    const dim3 block_size(CUDA_QUANTIZE_BLOCK_SIZE_MMQ, 1, 1);
    switch (mmq_get_q8_1_ds_layout(type_src0)) {
        case MMQ_Q8_1_DS_LAYOUT_D4:
            quantize_mmq_q8_1<MMQ_Q8_1_DS_LAYOUT_D4, true><<<num_blocks, block_size, 0, stream>>>(
                x, ids_src1_inv, vy, ne00, /*s01=*/0, /*s02=*/stride_token, /*s03=*/0, ne0, /*ne1=*/(int) nrows_dst, /*ne2=*/1, n_expert_used);
            break;
        case MMQ_Q8_1_DS_LAYOUT_DS4:
            quantize_mmq_q8_1<MMQ_Q8_1_DS_LAYOUT_DS4, true><<<num_blocks, block_size, 0, stream>>>(
                x, ids_src1_inv, vy, ne00, /*s01=*/0, /*s02=*/stride_token, /*s03=*/0, ne0, /*ne1=*/(int) nrows_dst, /*ne2=*/1, n_expert_used);
            break;
        case MMQ_Q8_1_DS_LAYOUT_D2S6:
            quantize_mmq_q8_1<MMQ_Q8_1_DS_LAYOUT_D2S6, true><<<num_blocks, block_size, 0, stream>>>(
                x, ids_src1_inv, vy, ne00, /*s01=*/0, /*s02=*/stride_token, /*s03=*/0, ne0, /*ne1=*/(int) nrows_dst, /*ne2=*/1, n_expert_used);
            break;
        default:
            GGML_ABORT("fatal error");
            break;
    }
}

// scatter=true reuses the quant kernels: grid over tokens, ids = inverse map (token slot -> compact row)
void quantize_scatter_mmq_fp4_cuda(
        const float * x, const int32_t * ids_src1_inv, void * vy, float * scale, const ggml_type type_src0, const bool use_aligned_float8,
        const int64_t ne00, const int64_t stride_token, const int64_t ne0,
        const int64_t n_tokens, const int64_t nrows_dst, const int n_expert_used, cudaStream_t stream, const bool emit_pdl_lc) {
    GGML_ASSERT(ne0 > 0);
    if (type_src0 == GGML_TYPE_NVFP4) {
        GGML_ASSERT(scale);
        GGML_ASSERT(ne00 % QK_NVFP4 == 0);
        if (n_tokens <= 16 && n_expert_used > 1) {
            constexpr int BS = 256;
            const dim3 block_size(BS, 1, 1);
            const dim3 num_blocks(n_tokens, n_expert_used, 1);
            const ggml_cuda_kernel_launch_params lp(num_blocks, block_size, 0, stream);
            if (emit_pdl_lc) {
                if (use_aligned_float8) {
                    ggml_cuda_kernel_launch(quantize_mmq_nvfp4<true, true, BS, true>, lp,
                        x, ids_src1_inv, vy, scale, ne00, /*s01=*/0, /*s02=*/stride_token, /*s03=*/0, ne0, /*ne1=*/nrows_dst, /*ne2=*/1, n_expert_used);
                } else {
                    ggml_cuda_kernel_launch(quantize_mmq_nvfp4<true, false, BS, true>, lp,
                        x, ids_src1_inv, vy, scale, ne00, /*s01=*/0, /*s02=*/stride_token, /*s03=*/0, ne0, /*ne1=*/nrows_dst, /*ne2=*/1, n_expert_used);
                }
            } else if (use_aligned_float8) {
                ggml_cuda_kernel_launch(quantize_mmq_nvfp4<true, true, BS, false>, lp,
                    x, ids_src1_inv, vy, scale, ne00, /*s01=*/0, /*s02=*/stride_token, /*s03=*/0, ne0, /*ne1=*/nrows_dst, /*ne2=*/1, n_expert_used);
            } else {
                ggml_cuda_kernel_launch(quantize_mmq_nvfp4<true, false, BS, false>, lp,
                    x, ids_src1_inv, vy, scale, ne00, /*s01=*/0, /*s02=*/stride_token, /*s03=*/0, ne0, /*ne1=*/nrows_dst, /*ne2=*/1, n_expert_used);
            }
        } else {
            const dim3 block_size(CUDA_QUANTIZE_BLOCK_SIZE_MMQ, 1, 1);
            const dim3 num_blocks(n_tokens, 1, 1);
            const ggml_cuda_kernel_launch_params lp(num_blocks, block_size, 0, stream);
            if (use_aligned_float8) {
                ggml_cuda_kernel_launch(quantize_mmq_nvfp4<true, true>, lp,
                    x, ids_src1_inv, vy, scale, ne00, /*s01=*/0, /*s02=*/stride_token, /*s03=*/0, ne0, /*ne1=*/nrows_dst, /*ne2=*/1, n_expert_used);
            } else {
                ggml_cuda_kernel_launch(quantize_mmq_nvfp4<true, false>, lp,
                    x, ids_src1_inv, vy, scale, ne00, /*s01=*/0, /*s02=*/stride_token, /*s03=*/0, ne0, /*ne1=*/nrows_dst, /*ne2=*/1, n_expert_used);
            }
        }
    } else {
        GGML_ASSERT(type_src0 == GGML_TYPE_MXFP4);
        constexpr int nwarps = 8;
        constexpr int vals_per_block = nwarps * 2 * QK_MXFP4;
        const int64_t block_num_y = (ne0 + vals_per_block - 1) / vals_per_block;
        const dim3 block_size(WARP_SIZE, nwarps, 1);
        const dim3 num_blocks(n_tokens, block_num_y, 1);
        quantize_mmq_mxfp4<true><<<num_blocks, block_size, 0, stream>>>(
            x, ids_src1_inv, vy, ne00, /*s01=*/0, /*s02=*/stride_token, /*s03=*/0, ne0, /*ne1=*/(int) nrows_dst, /*ne2=*/1, n_expert_used);
    }
}

void quantize_mmq_fp4_cuda(
        const float * x, const int32_t * ids, void * vy, float * scale, const ggml_type type_src0, const bool use_aligned_float8,
        const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne0, const int64_t ne1, const int64_t ne2, const int64_t ne3, cudaStream_t stream) {
    GGML_ASSERT(type_src0 == GGML_TYPE_MXFP4 || type_src0 == GGML_TYPE_NVFP4);
    GGML_ASSERT(ne0 > 0);

    if (type_src0 == GGML_TYPE_NVFP4) {
        GGML_ASSERT(scale);
        GGML_ASSERT(ne00 % QK_NVFP4 == 0);
        const dim3 block_size(CUDA_QUANTIZE_BLOCK_SIZE_MMQ, 1, 1);
        const dim3 num_blocks(ne1, ne2 * ne3, 1);
        if (use_aligned_float8) {
            quantize_mmq_nvfp4<false, true><<<num_blocks, block_size, 0, stream>>>(
                x, ids, vy, scale, ne00, s01, s02, s03, ne0, ne1, ne2, /*n_expert_used=*/0);
        } else {
            quantize_mmq_nvfp4<false, false><<<num_blocks, block_size, 0, stream>>>(
                x, ids, vy, scale, ne00, s01, s02, s03, ne0, ne1, ne2, /*n_expert_used=*/0);
        }
    } else {
        GGML_ASSERT(ne0 % (2 * QK_MXFP4) == 0);

        constexpr int nwarps = 8;
        constexpr int vals_per_warp  = 2 * QK_MXFP4;
        constexpr int vals_per_block = nwarps * vals_per_warp;

        const int64_t block_num_y = (ne0 + vals_per_block - 1) / vals_per_block;
        const dim3    num_blocks(ne1, block_num_y, ne2 * ne3);
        const dim3    block_size(WARP_SIZE, nwarps, 1);

        quantize_mmq_mxfp4<false><<<num_blocks, block_size, 0, stream>>>(x, ids, vy, ne00, s01, s02, s03, ne0, ne1, ne2, /*n_expert_used=*/0);
    }
}

template <int BLOCK_SIZE, bool emit_pdl_lc = false>
static __global__ void situ_quantize_mmq_nvfp4_bf16(
        const nv_bfloat16 * compact_gu,
        void * vy, float * scale,
        const int64_t ne00, const int64_t ne0, const int64_t ne1,
        const float s0, const float b0, const float s1, const float b1,
        const float s2, const float b2, const float s3, const float b3,
        unsigned int * work_counter,
        float * zero_buf,
        const int64_t zero_count) {
#if defined(BLACKWELL_MMA_AVAILABLE)
    extern __shared__ float s_situ[];
    __shared__ float warp_amax[BLOCK_SIZE / WARP_SIZE];

    const int tid  = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int warp = tid / WARP_SIZE;

    if (work_counter != nullptr && blockIdx.x == 0 && tid == 0) {
        *work_counter = 0U;
    }
    if (zero_buf != nullptr && zero_count > 0) {
        const int64_t gtid = int64_t(blockIdx.x) * BLOCK_SIZE + tid;
        const int64_t gstride = int64_t(gridDim.x) * BLOCK_SIZE;
        if ((zero_count & 3) == 0 && (((uintptr_t) zero_buf) & 15) == 0) {
            float4 * z4 = reinterpret_cast<float4 *>(zero_buf);
            const int64_t z4_cnt = zero_count >> 2;
            const float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int64_t idx = gtid; idx < z4_cnt; idx += gstride) {
                z4[idx] = z;
            }
        } else {
            for (int64_t idx = gtid; idx < zero_count; idx += gstride) {
                zero_buf[idx] = 0.0f;
            }
        }
    }

    // Zeroing zero_buf/work_counter does not alias compact_gu (gate_up only writes compact_gu, and work_counter is
    // only non-null on non-PDL paths); sync PDL right before reading compact_gu.
    ggml_cuda_pdl_sync();
    if constexpr (emit_pdl_lc) {
        ggml_cuda_pdl_lc();
    }

    const nv_bfloat16 * row_ptr = compact_gu + int64_t(blockIdx.x) * (2 * ne00);
    const uint2 * GGML_CUDA_RESTRICT gate4 = reinterpret_cast<const uint2 *>(row_ptr);
    const uint2 * GGML_CUDA_RESTRICT up4   = reinterpret_cast<const uint2 *>(row_ptr + ne00);
    float4 * s_situ4 = reinterpret_cast<float4 *>(s_situ);

    auto eval_situ = [=] __device__ (float g, float u) -> float {
        const float act = s1 * ggml_cuda_fast_tanhf(s0 * g + b0) + b1;
        const float sig = __fdividef(1.0f, 1.0f + __expf(-g));
        const float lin = s3 * ggml_cuda_fast_tanhf(s2 * u + b2) + b3;
        return __fmul_rn(__fmul_rn(act, sig), lin);
    };

    const int n4 = int(ne00 / 4);
    float amax = 0.0f;
    for (int i4 = tid; i4 < n4; i4 += BLOCK_SIZE) {
        const uint2 gp = gate4[i4];
        const uint2 up = up4[i4];
        const float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&gp.x));
        const float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&gp.y));
        const float2 u0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&up.x));
        const float2 u1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&up.y));
        const float4 sv = make_float4(
            eval_situ(g0.x, u0.x),
            eval_situ(g0.y, u0.y),
            eval_situ(g1.x, u1.x),
            eval_situ(g1.y, u1.y));
        s_situ4[i4] = sv;
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(sv.x), fabsf(sv.y)), fmaxf(fabsf(sv.z), fabsf(sv.w))));
    }

    amax = warp_reduce_max<WARP_SIZE>(amax);
    if (lane == 0) {
        warp_amax[warp] = amax;
    }
    __syncthreads();

    if (warp == 0) {
        amax = tid < int(BLOCK_SIZE / WARP_SIZE) ? warp_amax[lane] : 0.0f;
        amax = warp_reduce_max<WARP_SIZE>(amax);
        if (lane == 0) {
            const float rscale = amax / (6.0f * 448.0f);
            warp_amax[0] = rscale;
            scale[blockIdx.x] = rscale;
        }
    }
    __syncthreads();

    block_fp4_mmq * y = (block_fp4_mmq *) vy;
    const int64_t n_subblocks = (ne0 + QK_NVFP4_SUB - 1) / QK_NVFP4_SUB;
    const float col_scale = warp_amax[0];
    const float inv_col_scale = col_scale > 0.0f ? 1.0f / col_scale : 0.0f;

    for (int64_t isb = tid; isb < n_subblocks; isb += BLOCK_SIZE) {
        const int64_t i0_base = isb * QK_NVFP4_SUB;
        const int64_t k_block = i0_base / QK_FP4_MMQ;
        const int sub = int((i0_base % QK_FP4_MMQ) / QK_NVFP4_SUB);

        block_fp4_mmq * yb = y + (k_block * ne1 + blockIdx.x);
        uint32_t * yqs = reinterpret_cast<uint32_t *>(yb->qs);

        if (i0_base >= ne00) {
            yqs[2 * sub + 0] = 0;
            yqs[2 * sub + 1] = 0;
            reinterpret_cast<uint8_t *>(yb->d4)[sub] = 0;
            continue;
        }

        const float4 v0 = s_situ4[i0_base / 4 + 0];
        const float4 v1 = s_situ4[i0_base / 4 + 1];
        const float4 v2 = s_situ4[i0_base / 4 + 2];
        const float4 v3 = s_situ4[i0_base / 4 + 3];
        float vals[QK_NVFP4_SUB] = {
            v0.x, v0.y, v0.z, v0.w,
            v1.x, v1.y, v1.z, v1.w,
            v2.x, v2.y, v2.z, v2.w,
            v3.x, v3.y, v3.z, v3.w
        };

        float amax_sub = 0.0f;
#pragma unroll
        for (int k = 0; k < QK_NVFP4_SUB; ++k) {
            amax_sub = fmaxf(amax_sub, fabsf(vals[k] * inv_col_scale));
        }

        static constexpr int test_offsets[5] = { 0, -1, 1, -2, 2 };
        const int first_fp8_code = (int) ggml_cuda_fp32_to_ue4m3(amax_sub / 6.0f);

        uint8_t fp8_code = (uint8_t) first_fp8_code;
        float subblock_scale = ggml_cuda_ue4m3_to_fp32(fp8_code);
        float inv_scale_err = subblock_scale > 0.0f ? 0.5f / subblock_scale : 0.0f;
#if CUDART_VERSION >= 12080
        float best_err = nvfp4_native_scale_error(vals, inv_col_scale, inv_scale_err, subblock_scale);
#else
        float best_err = 0.0f;
#pragma unroll
        for (int k = 0; k < QK_NVFP4_SUB; ++k) {
            const float v = vals[k] * inv_col_scale;
            const uint8_t q = ggml_cuda_float_to_fp4_e2m1(v, inv_scale_err);
            const float err_diff = fabsf(v) - fabsf(kvalues_fp4[q & 0x7]) * subblock_scale;
            best_err = fmaf(err_diff, err_diff, best_err);
        }
#endif

#pragma unroll
        for (int i = 1; i < 5; ++i) {
            const int test_code = first_fp8_code + test_offsets[i];
            if (test_code < 0 || test_code > 0x7e) {
                continue;
            }
            const float test_scale = ggml_cuda_ue4m3_to_fp32((uint8_t) test_code);
            const float test_inv_scale = test_scale > 0.0f ? 0.5f / test_scale : 0.0f;
#if CUDART_VERSION >= 12080
            const float cur_err = nvfp4_native_scale_error(vals, inv_col_scale, test_inv_scale, test_scale);
#else
            float cur_err = 0.0f;
#pragma unroll
            for (int k = 0; k < QK_NVFP4_SUB; ++k) {
                const float v = vals[k] * inv_col_scale;
                const uint8_t q = ggml_cuda_float_to_fp4_e2m1(v, test_inv_scale);
                const float err_diff = fabsf(v) - fabsf(kvalues_fp4[q & 0x7]) * test_scale;
                cur_err = fmaf(err_diff, err_diff, cur_err);
            }
#endif
            if (cur_err < best_err) {
                best_err = cur_err;
                fp8_code = (uint8_t) test_code;
                subblock_scale = test_scale;
            }
        }

        uint32_t q0 = 0;
        uint32_t q1 = 0;
#if CUDART_VERSION >= 12080
        const float inv_scale = subblock_scale > 0.0f ? 0.5f / subblock_scale : 0.0f;
        const float s = inv_col_scale * inv_scale;

        __nv_fp4x4_e2m1 q0_lo(make_float4(vals[0] * s, vals[8]  * s, vals[1] * s, vals[9]  * s));
        __nv_fp4x4_e2m1 q0_hi(make_float4(vals[2] * s, vals[10] * s, vals[3] * s, vals[11] * s));
        __nv_fp4x4_e2m1 q1_lo(make_float4(vals[4] * s, vals[12] * s, vals[5] * s, vals[13] * s));
        __nv_fp4x4_e2m1 q1_hi(make_float4(vals[6] * s, vals[14] * s, vals[7] * s, vals[15] * s));

        const char2 q0_lo_c = *reinterpret_cast<char2 *>(&q0_lo);
        const char2 q0_hi_c = *reinterpret_cast<char2 *>(&q0_hi);
        const char2 q1_lo_c = *reinterpret_cast<char2 *>(&q1_lo);
        const char2 q1_hi_c = *reinterpret_cast<char2 *>(&q1_hi);

        q0 = uint32_t(uint8_t(q0_lo_c.x)) | (uint32_t(uint8_t(q0_lo_c.y)) <<  8) |
            (uint32_t(uint8_t(q0_hi_c.x)) << 16) | (uint32_t(uint8_t(q0_hi_c.y)) << 24);
        q1 = uint32_t(uint8_t(q1_lo_c.x)) | (uint32_t(uint8_t(q1_lo_c.y)) <<  8) |
            (uint32_t(uint8_t(q1_hi_c.x)) << 16) | (uint32_t(uint8_t(q1_hi_c.y)) << 24);
#else
        const float inv_scale = subblock_scale > 0.0f ? 0.5f / subblock_scale : 0.0f;
#pragma unroll
        for (int k = 0; k < QK_NVFP4_SUB / 4; ++k) {
            q0 |= uint32_t(ggml_cuda_float_to_fp4_e2m1(vals[k + 0] * inv_col_scale, inv_scale)) << (8 * k);
            q0 |= uint32_t(ggml_cuda_float_to_fp4_e2m1(vals[k + 8] * inv_col_scale, inv_scale)) << (8 * k + 4);
            q1 |= uint32_t(ggml_cuda_float_to_fp4_e2m1(vals[k + 4] * inv_col_scale, inv_scale)) << (8 * k);
            q1 |= uint32_t(ggml_cuda_float_to_fp4_e2m1(vals[k + 12] * inv_col_scale, inv_scale)) << (8 * k + 4);
        }
#endif
        yqs[2 * sub + 0] = q0;
        yqs[2 * sub + 1] = q1;
        reinterpret_cast<uint8_t *>(yb->d4)[sub] = fp8_code;
    }
#else
    GGML_UNUSED_VARS(compact_gu, vy, scale, ne00, ne0, ne1, s0, b0, s1, b1, s2, b2, s3, b3,
        work_counter, zero_buf, zero_count);
    NO_DEVICE_CODE;
#endif
}

void situ_quantize_mmq_nvfp4_bf16_cuda(
        const nv_bfloat16 * compact_gu,
        const float         s[4],
        const float         b[4],
        void *              vy,
        float *             scale,
        const int64_t       ne00,
        const int64_t       ne0,
        const int64_t       ne1,
        cudaStream_t        stream,
        unsigned int *      work_counter,
        float *             zero_buf,
        const int64_t       zero_count,
        const bool          emit_pdl_lc) {
    GGML_ASSERT(scale);
    GGML_ASSERT(ne0 > 0 && ne00 > 0 && ne00 % QK_NVFP4 == 0);
    const int64_t n4 = ne00 / 4;
    const int64_t n_subblocks = (ne0 + QK_NVFP4_SUB - 1) / QK_NVFP4_SUB;
    const bool use_96 = (n4 % 96 == 0) && (n_subblocks <= 96);
    const dim3 block_size(use_96 ? 96 : CUDA_QUANTIZE_BLOCK_SIZE_MMQ, 1, 1);
    const dim3 num_blocks((unsigned int) ne1, 1, 1);
    const size_t smem = (size_t) ne00 * sizeof(float);
    const ggml_cuda_kernel_launch_params lp(num_blocks, block_size, smem, stream);
    if (use_96) {
        if (emit_pdl_lc) {
            ggml_cuda_kernel_launch(situ_quantize_mmq_nvfp4_bf16<96, true>, lp,
                compact_gu, vy, scale, ne00, ne0, ne1,
                s[0], b[0], s[1], b[1], s[2], b[2], s[3], b[3],
                work_counter, zero_buf, zero_count);
        } else {
            ggml_cuda_kernel_launch(situ_quantize_mmq_nvfp4_bf16<96, false>, lp,
                compact_gu, vy, scale, ne00, ne0, ne1,
                s[0], b[0], s[1], b[1], s[2], b[2], s[3], b[3],
                work_counter, zero_buf, zero_count);
        }
    } else {
        if (emit_pdl_lc) {
            ggml_cuda_kernel_launch(situ_quantize_mmq_nvfp4_bf16<CUDA_QUANTIZE_BLOCK_SIZE_MMQ, true>, lp,
                compact_gu, vy, scale, ne00, ne0, ne1,
                s[0], b[0], s[1], b[1], s[2], b[2], s[3], b[3],
                work_counter, zero_buf, zero_count);
        } else {
            ggml_cuda_kernel_launch(situ_quantize_mmq_nvfp4_bf16<CUDA_QUANTIZE_BLOCK_SIZE_MMQ, false>, lp,
                compact_gu, vy, scale, ne00, ne0, ne1,
                s[0], b[0], s[1], b[1], s[2], b[2], s[3], b[3],
                work_counter, zero_buf, zero_count);
        }
    }
}

template <int BLOCK_SIZE, bool emit_pdl_lc = false>
static __global__ void swiglu_quantize_mmq_nvfp4_bf16(
        const nv_bfloat16 * __restrict__ compact_gate,
        const nv_bfloat16 * __restrict__ compact_up,
        void * __restrict__              vy,
        float * __restrict__             scale,
        const int64_t ne00, const int64_t ne0, const int64_t ne1,
        unsigned int * __restrict__ work_counter,
        float * __restrict__        zero_buf,
        const int64_t zero_count,
        const int32_t * __restrict__ n_valid_rows_ptr) {
#if defined(BLACKWELL_MMA_AVAILABLE)
    extern __shared__ float4 s_act4[];
    __shared__ float warp_amax[BLOCK_SIZE / WARP_SIZE];

    const int tid  = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int warp = tid / WARP_SIZE;

    if (work_counter != nullptr && blockIdx.x == 0 && tid == 0) {
        *work_counter = 0U;
    }
    if (zero_buf != nullptr && zero_count > 0) {
        const int64_t gtid = int64_t(blockIdx.x) * BLOCK_SIZE + tid;
        const int64_t gstride = int64_t(gridDim.x) * BLOCK_SIZE;
        if ((zero_count & 3) == 0 && (((uintptr_t) zero_buf) & 15) == 0) {
            float4 * z4 = reinterpret_cast<float4 *>(zero_buf);
            const int64_t z4_cnt = zero_count >> 2;
            const float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int64_t idx = gtid; idx < z4_cnt; idx += gstride) {
                z4[idx] = z;
            }
        } else {
            for (int64_t idx = gtid; idx < zero_count; idx += gstride) {
                zero_buf[idx] = 0.0f;
            }
        }
    }

    ggml_cuda_pdl_sync();
    if constexpr (emit_pdl_lc) {
        ggml_cuda_pdl_lc();
    }

    if (n_valid_rows_ptr != nullptr && int64_t(blockIdx.x) >= int64_t(*n_valid_rows_ptr)) {
        if (tid == 0) {
            scale[blockIdx.x] = 0.0f;
        }
        block_fp4_mmq * y = (block_fp4_mmq *) vy;
        const int64_t n_subblocks = (ne0 + QK_NVFP4_SUB - 1) / QK_NVFP4_SUB;
        for (int64_t isb = tid; isb < n_subblocks; isb += BLOCK_SIZE) {
            const int64_t i0_base = isb * QK_NVFP4_SUB;
            const int64_t k_block = i0_base / QK_FP4_MMQ;
            const int sub = int((i0_base % QK_FP4_MMQ) / QK_NVFP4_SUB);
            block_fp4_mmq * yb = y + (k_block * ne1 + blockIdx.x);
            uint32_t * yqs = reinterpret_cast<uint32_t *>(yb->qs);
            yqs[2 * sub + 0] = 0;
            yqs[2 * sub + 1] = 0;
            reinterpret_cast<uint8_t *>(yb->d4)[sub] = 0;
        }
        return;
    }

    const uint2 * GGML_CUDA_RESTRICT gate4 = reinterpret_cast<const uint2 *>(compact_gate + int64_t(blockIdx.x) * ne00);
    const uint2 * GGML_CUDA_RESTRICT up4   = reinterpret_cast<const uint2 *>(compact_up   + int64_t(blockIdx.x) * ne00);

    auto eval_swiglu = [] __device__ (float g, float u) -> float {
        return __fmul_rn(__fdividef(g, 1.0f + __expf(-g)), u);
    };

    const int n4 = int(ne00 / 4);
    float amax = 0.0f;
    for (int i4 = tid; i4 < n4; i4 += BLOCK_SIZE) {
        const uint2 gp = gate4[i4];
        const uint2 up = up4[i4];
        const float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&gp.x));
        const float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&gp.y));
        const float2 u0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&up.x));
        const float2 u1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&up.y));
        const float4 sv = make_float4(
            eval_swiglu(g0.x, u0.x),
            eval_swiglu(g0.y, u0.y),
            eval_swiglu(g1.x, u1.x),
            eval_swiglu(g1.y, u1.y));
        s_act4[i4] = sv;
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(sv.x), fabsf(sv.y)), fmaxf(fabsf(sv.z), fabsf(sv.w))));
    }

    amax = warp_reduce_max<WARP_SIZE>(amax);
    if (lane == 0) {
        warp_amax[warp] = amax;
    }
    __syncthreads();

    if (warp == 0) {
        amax = tid < int(BLOCK_SIZE / WARP_SIZE) ? warp_amax[lane] : 0.0f;
        amax = warp_reduce_max<WARP_SIZE>(amax);
        if (lane == 0) {
            const float rscale = amax / (6.0f * 448.0f);
            warp_amax[0] = rscale;
            scale[blockIdx.x] = rscale;
        }
    }
    __syncthreads();

    block_fp4_mmq * y = (block_fp4_mmq *) vy;
    const int64_t n_subblocks = (ne0 + QK_NVFP4_SUB - 1) / QK_NVFP4_SUB;
    const float col_scale = warp_amax[0];
    const float inv_col_scale = col_scale > 0.0f ? 1.0f / col_scale : 0.0f;

    for (int64_t isb = tid; isb < n_subblocks; isb += BLOCK_SIZE) {
        const int64_t i0_base = isb * QK_NVFP4_SUB;
        const int64_t k_block = i0_base / QK_FP4_MMQ;
        const int sub = int((i0_base % QK_FP4_MMQ) / QK_NVFP4_SUB);

        block_fp4_mmq * yb = y + (k_block * ne1 + blockIdx.x);
        uint32_t * yqs = reinterpret_cast<uint32_t *>(yb->qs);

        if (i0_base >= ne00) {
            yqs[2 * sub + 0] = 0;
            yqs[2 * sub + 1] = 0;
            reinterpret_cast<uint8_t *>(yb->d4)[sub] = 0;
            continue;
        }

        const float4 v0 = s_act4[i0_base / 4 + 0];
        const float4 v1 = s_act4[i0_base / 4 + 1];
        const float4 v2 = s_act4[i0_base / 4 + 2];
        const float4 v3 = s_act4[i0_base / 4 + 3];
        float vals[QK_NVFP4_SUB] = {
            v0.x, v0.y, v0.z, v0.w,
            v1.x, v1.y, v1.z, v1.w,
            v2.x, v2.y, v2.z, v2.w,
            v3.x, v3.y, v3.z, v3.w
        };

        float amax_sub = 0.0f;
#pragma unroll
        for (int k = 0; k < QK_NVFP4_SUB; ++k) {
            amax_sub = fmaxf(amax_sub, fabsf(vals[k] * inv_col_scale));
        }

        static constexpr int test_offsets[5] = { 0, -1, 1, -2, 2 };
        const int first_fp8_code = (int) ggml_cuda_fp32_to_ue4m3(amax_sub / 6.0f);

        uint8_t fp8_code = (uint8_t) first_fp8_code;
        float subblock_scale = ggml_cuda_ue4m3_to_fp32(fp8_code);
        float inv_scale_err = subblock_scale > 0.0f ? 0.5f / subblock_scale : 0.0f;
#if CUDART_VERSION >= 12080
        float best_err = nvfp4_native_scale_error(vals, inv_col_scale, inv_scale_err, subblock_scale);
#else
        float best_err = 0.0f;
#pragma unroll
        for (int k = 0; k < QK_NVFP4_SUB; ++k) {
            const float v = vals[k] * inv_col_scale;
            const uint8_t q = ggml_cuda_float_to_fp4_e2m1(v, inv_scale_err);
            const float err_diff = fabsf(v) - fabsf(kvalues_fp4[q & 0x7]) * subblock_scale;
            best_err = fmaf(err_diff, err_diff, best_err);
        }
#endif

#pragma unroll
        for (int i = 1; i < 5; ++i) {
            const int test_code = first_fp8_code + test_offsets[i];
            if (test_code < 0 || test_code > 0x7e) {
                continue;
            }
            const float test_scale = ggml_cuda_ue4m3_to_fp32((uint8_t) test_code);
            const float test_inv_scale = test_scale > 0.0f ? 0.5f / test_scale : 0.0f;
#if CUDART_VERSION >= 12080
            const float cur_err = nvfp4_native_scale_error(vals, inv_col_scale, test_inv_scale, test_scale);
#else
            float cur_err = 0.0f;
#pragma unroll
            for (int k = 0; k < QK_NVFP4_SUB; ++k) {
                const float v = vals[k] * inv_col_scale;
                const uint8_t q = ggml_cuda_float_to_fp4_e2m1(v, test_inv_scale);
                const float err_diff = fabsf(v) - fabsf(kvalues_fp4[q & 0x7]) * test_scale;
                cur_err = fmaf(err_diff, err_diff, cur_err);
            }
#endif
            if (cur_err < best_err) {
                best_err = cur_err;
                fp8_code = (uint8_t) test_code;
                subblock_scale = test_scale;
            }
        }

        uint32_t q0 = 0;
        uint32_t q1 = 0;
#if CUDART_VERSION >= 12080
        const float inv_scale = subblock_scale > 0.0f ? 0.5f / subblock_scale : 0.0f;
        const float s = inv_col_scale * inv_scale;

        __nv_fp4x4_e2m1 q0_lo(make_float4(vals[0] * s, vals[8]  * s, vals[1] * s, vals[9]  * s));
        __nv_fp4x4_e2m1 q0_hi(make_float4(vals[2] * s, vals[10] * s, vals[3] * s, vals[11] * s));
        __nv_fp4x4_e2m1 q1_lo(make_float4(vals[4] * s, vals[12] * s, vals[5] * s, vals[13] * s));
        __nv_fp4x4_e2m1 q1_hi(make_float4(vals[6] * s, vals[14] * s, vals[7] * s, vals[15] * s));

        const char2 q0_lo_c = *reinterpret_cast<char2 *>(&q0_lo);
        const char2 q0_hi_c = *reinterpret_cast<char2 *>(&q0_hi);
        const char2 q1_lo_c = *reinterpret_cast<char2 *>(&q1_lo);
        const char2 q1_hi_c = *reinterpret_cast<char2 *>(&q1_hi);

        q0 = uint32_t(uint8_t(q0_lo_c.x)) | (uint32_t(uint8_t(q0_lo_c.y)) <<  8) |
            (uint32_t(uint8_t(q0_hi_c.x)) << 16) | (uint32_t(uint8_t(q0_hi_c.y)) << 24);
        q1 = uint32_t(uint8_t(q1_lo_c.x)) | (uint32_t(uint8_t(q1_lo_c.y)) <<  8) |
            (uint32_t(uint8_t(q1_hi_c.x)) << 16) | (uint32_t(uint8_t(q1_hi_c.y)) << 24);
#else
        const float inv_scale = subblock_scale > 0.0f ? 0.5f / subblock_scale : 0.0f;
#pragma unroll
        for (int k = 0; k < QK_NVFP4_SUB / 4; ++k) {
            q0 |= uint32_t(ggml_cuda_float_to_fp4_e2m1(vals[k + 0] * inv_col_scale, inv_scale)) << (8 * k);
            q0 |= uint32_t(ggml_cuda_float_to_fp4_e2m1(vals[k + 8] * inv_col_scale, inv_scale)) << (8 * k + 4);
            q1 |= uint32_t(ggml_cuda_float_to_fp4_e2m1(vals[k + 4] * inv_col_scale, inv_scale)) << (8 * k);
            q1 |= uint32_t(ggml_cuda_float_to_fp4_e2m1(vals[k + 12] * inv_col_scale, inv_scale)) << (8 * k + 4);
        }
#endif
        yqs[2 * sub + 0] = q0;
        yqs[2 * sub + 1] = q1;
        reinterpret_cast<uint8_t *>(yb->d4)[sub] = fp8_code;
    }
#else
    GGML_UNUSED_VARS(compact_gate, compact_up, vy, scale, ne00, ne0, ne1,
        work_counter, zero_buf, zero_count, n_valid_rows_ptr);
    NO_DEVICE_CODE;
#endif
}

void swiglu_quantize_mmq_nvfp4_bf16_cuda(
        const nv_bfloat16 * compact_gate,
        const nv_bfloat16 * compact_up,
        void *              vy,
        float *             scale,
        const int64_t       ne00,
        const int64_t       ne0,
        const int64_t       ne1,
        cudaStream_t        stream,
        unsigned int *      work_counter,
        float *             zero_buf,
        const int64_t       zero_count,
        const bool          emit_pdl_lc,
        const int32_t *     n_valid_rows_ptr) {
    GGML_ASSERT(scale);
    GGML_ASSERT(ne0 > 0 && ne00 > 0 && ne00 % QK_NVFP4 == 0);
    const int64_t n4 = ne00 / 4;
    const int64_t n_subblocks = (ne0 + QK_NVFP4_SUB - 1) / QK_NVFP4_SUB;
    const bool use_128 = (n4 % 128 == 0) && (n_subblocks <= 128);
    const bool use_96  = !use_128 && (n4 % 96 == 0) && (n_subblocks <= 96);
    const int bs = use_128 ? 128 : (use_96 ? 96 : CUDA_QUANTIZE_BLOCK_SIZE_MMQ);
    const dim3 block_size(bs, 1, 1);
    const dim3 num_blocks((unsigned int) ne1, 1, 1);
    const size_t smem = (size_t) ne00 * sizeof(float);
    const ggml_cuda_kernel_launch_params lp(num_blocks, block_size, smem, stream);
    if (use_128) {
        if (emit_pdl_lc) {
            ggml_cuda_kernel_launch(swiglu_quantize_mmq_nvfp4_bf16<128, true>, lp,
                compact_gate, compact_up, vy, scale, ne00, ne0, ne1, work_counter, zero_buf, zero_count, n_valid_rows_ptr);
        } else {
            ggml_cuda_kernel_launch(swiglu_quantize_mmq_nvfp4_bf16<128, false>, lp,
                compact_gate, compact_up, vy, scale, ne00, ne0, ne1, work_counter, zero_buf, zero_count, n_valid_rows_ptr);
        }
    } else if (use_96) {
        if (emit_pdl_lc) {
            ggml_cuda_kernel_launch(swiglu_quantize_mmq_nvfp4_bf16<96, true>, lp,
                compact_gate, compact_up, vy, scale, ne00, ne0, ne1, work_counter, zero_buf, zero_count, n_valid_rows_ptr);
        } else {
            ggml_cuda_kernel_launch(swiglu_quantize_mmq_nvfp4_bf16<96, false>, lp,
                compact_gate, compact_up, vy, scale, ne00, ne0, ne1, work_counter, zero_buf, zero_count, n_valid_rows_ptr);
        }
    } else {
        if (emit_pdl_lc) {
            ggml_cuda_kernel_launch(swiglu_quantize_mmq_nvfp4_bf16<CUDA_QUANTIZE_BLOCK_SIZE_MMQ, true>, lp,
                compact_gate, compact_up, vy, scale, ne00, ne0, ne1, work_counter, zero_buf, zero_count, n_valid_rows_ptr);
        } else {
            ggml_cuda_kernel_launch(swiglu_quantize_mmq_nvfp4_bf16<CUDA_QUANTIZE_BLOCK_SIZE_MMQ, false>, lp,
                compact_gate, compact_up, vy, scale, ne00, ne0, ne1, work_counter, zero_buf, zero_count, n_valid_rows_ptr);
        }
    }
}

void situ_quantize_mmq_nvfp4_cuda(
        const ggml_cuda_situ_quant_args & situ,
        const int32_t * ids,
        void *          vy,
        float *         scale,
        const int64_t   ne00,
        const int64_t   ne0,
        const int64_t   ne1,
        cudaStream_t    stream) {
    GGML_ASSERT(scale);
    GGML_ASSERT(ne0 > 0 && ne00 > 0 && ne00 % QK_NVFP4 == 0);
    const int64_t n4 = ne00 / 4;
    const int64_t n_subblocks = (ne0 + QK_NVFP4_SUB - 1) / QK_NVFP4_SUB;
    const bool use_96 = (n4 % 96 == 0) && (n_subblocks <= 96);
    const dim3 block_size(use_96 ? 96 : CUDA_QUANTIZE_BLOCK_SIZE_MMQ, 1, 1);
    const dim3 num_blocks((unsigned int) ne1, 1, 1);
    const size_t smem = (size_t) ne00 * sizeof(float);
    const ggml_cuda_kernel_launch_params params(num_blocks, block_size, smem, stream);
    if (use_96) {
        if (situ.row_scale) {
            ggml_cuda_kernel_launch(situ_quantize_mmq_nvfp4<true, 96>, params,
                situ.gate, situ.up, situ.row_scale, ids, vy, scale,
                ne00, situ.g_s1, situ.u_s1, ne0, ne1,
                situ.s[0], situ.b[0], situ.s[1], situ.b[1], situ.s[2], situ.b[2], situ.s[3], situ.b[3]);
        } else {
            ggml_cuda_kernel_launch(situ_quantize_mmq_nvfp4<false, 96>, params,
                situ.gate, situ.up, (const float *) nullptr, ids, vy, scale,
                ne00, situ.g_s1, situ.u_s1, ne0, ne1,
                situ.s[0], situ.b[0], situ.s[1], situ.b[1], situ.s[2], situ.b[2], situ.s[3], situ.b[3]);
        }
    } else if (situ.row_scale) {
        ggml_cuda_kernel_launch(situ_quantize_mmq_nvfp4<true, CUDA_QUANTIZE_BLOCK_SIZE_MMQ>, params,
            situ.gate, situ.up, situ.row_scale, ids, vy, scale,
            ne00, situ.g_s1, situ.u_s1, ne0, ne1,
            situ.s[0], situ.b[0], situ.s[1], situ.b[1], situ.s[2], situ.b[2], situ.s[3], situ.b[3]);
    } else {
        ggml_cuda_kernel_launch(situ_quantize_mmq_nvfp4<false, CUDA_QUANTIZE_BLOCK_SIZE_MMQ>, params,
            situ.gate, situ.up, (const float *) nullptr, ids, vy, scale,
            ne00, situ.g_s1, situ.u_s1, ne0, ne1,
            situ.s[0], situ.b[0], situ.s[1], situ.b[1], situ.s[2], situ.b[2], situ.s[3], situ.b[3]);
    }
}
