// EXL3 (exllamav3) trellis-coded weights: decode gemv, prefill reconstruct + cuBLAS,
// and the 128-block Hadamard input/output transforms.
// The tile decode and the gemv structure follow exllamav3 (MIT, Copyright (c) 2025 Turboderp):
// exllamav3_ext/quant/{exl3_gemv_kernel,hadamard_inner,reconstruct}.cu*.
#include "exl3.cuh"
#include "inkling2.cuh"
#include "mmvq.cuh"

#define EXL3_DISPATCH_CB(fn, bits, cb, ...)                    \
    switch (bits) {                                          \
        case 1: fn<1, cb>(__VA_ARGS__); break;                \
        case 2: fn<2, cb>(__VA_ARGS__); break;                \
        case 3: fn<3, cb>(__VA_ARGS__); break;                \
        case 4: fn<4, cb>(__VA_ARGS__); break;                \
        case 5: fn<5, cb>(__VA_ARGS__); break;                \
        case 6: fn<6, cb>(__VA_ARGS__); break;                \
        case 7: fn<7, cb>(__VA_ARGS__); break;                \
        case 8: fn<8, cb>(__VA_ARGS__); break;                \
        default: GGML_ABORT("invalid EXL3 bit width");        \
    }

// bits x codebook (2 = mul1, 1 = mcg, 0 = 3inst)
#define EXL3_DISPATCH(fn, bits, cb, ...)                       \
    switch (cb) {                                            \
        case 2: EXL3_DISPATCH_CB(fn, bits, 2, __VA_ARGS__); break; \
        case 1: EXL3_DISPATCH_CB(fn, bits, 1, __VA_ARGS__); break; \
        case 0: EXL3_DISPATCH_CB(fn, bits, 0, __VA_ARGS__); break; \
        default: GGML_ABORT("invalid EXL3 codebook");         \
    }

#include <cstring>
#include <mutex>
#include <vector>
#include "exl3-dq.cuh"
#include "exl3-had.cuh"
#include "exl3-gemv.cuh"
#include "exl3-gemv-int8.cuh"
#include "exl3-int8-warpk.cuh"
#include "exl3-moe-fused.cuh"
#include "moe-cache.cuh"
#include "moe-tier.cuh"
#include "moe-cpu-share.cuh"
#include "moe-stage.cuh"
#if !defined(GGML_USE_HIP)
#include "exl3-gemm.cuh"
#include "exl3-head.cuh"
#include "exl3-igemm.cuh"
#endif

namespace {

using exl3::FragB;
using exl3::FragC_h;

constexpr float EXL3_HAD_SCALE = exl3_had::SCALE;

// Runtime CC alone is insufficient: a compatible older cubin/PTX can execute
// on SM86 without the SM86-only kernels or their compact shared-memory layout.
static bool exl3_sm86_available(int cc) {
    return cc == 860 && ggml_cuda_highest_compiled_arch(cc) == 860;
}
constexpr int EXL3_GEMV_MAX_M = 8;

// tile element order (exllamav3 tensor_core_perm): lane t = idx/8, slot j = idx%8
__device__ __forceinline__ void exl3_tile_rc(int idx, int & r, int & c) {
    const int t = idx >> 3;
    const int j = idx & 7;
    r = (t & 3) * 2 + (j & 1) + ((j & 2) ? 8 : 0);   // k within the tile
    c = (t >> 2) + ((j & 4) ? 8 : 0);                 // n within the tile
}

// n-tile-major tile stream: tile (nt, kt) of a [k, n] tensor (K2 = 2*K half-bits)
__device__ __forceinline__ const uint32_t * exl3_tile_hb(const uint8_t * data, int k2, int nt, int kt, int k_tiles) {
    return reinterpret_cast<const uint32_t *>(data + (size_t(nt) * k_tiles + kt) * 16 * k2);
}

// ---- reconstruct: rows [n0, n1) of W[n][k] as F16 ------------------------------------------

// One warp per 16x16 tile: lane l decodes run t = 8l..8l+7 (rows (l%4)*2 + {0,1,8,9}, cols l/4 and
// l/4 + 8) and writes W[n][k] as half2 pairs.  grid = tiles / 8, 256 threads.
template <int K2, int cb>
__global__ void __launch_bounds__(256) exl3_reconstruct_kernel(const uint8_t * __restrict__ data, half * __restrict__ dst,
        int k, int nt0, int nt1) {
    const int lane = threadIdx.x & 31;
    const size_t tile = size_t(blockIdx.x) * 8 + (threadIdx.x >> 5);
    const int k_tiles = k / 16;
    const int nt = nt0 + int(tile / k_tiles);
    const int kt = int(tile % k_tiles);
    if (nt >= nt1) {
        return;
    }
    const uint32_t * tp = exl3_tile_hb(data, K2, nt, kt, k_tiles);
    uint32_t w[8];
    exl3_int8::ext8w_hb<K2>(tp, lane << 3, w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]);
    const half2 v01 = exl3_gemv::exl3_decode_pair<cb>(w[0], w[1]);   // rows r, r+1     col c
    const half2 v23 = exl3_gemv::exl3_decode_pair<cb>(w[2], w[3]);   // rows r+8, r+9   col c
    const half2 v45 = exl3_gemv::exl3_decode_pair<cb>(w[4], w[5]);   // rows r, r+1     col c+8
    const half2 v67 = exl3_gemv::exl3_decode_pair<cb>(w[6], w[7]);   // rows r+8, r+9   col c+8
    const int r = (lane & 3) * 2;
    const int c = lane >> 2;
    half * row0 = dst + (size_t(nt - nt0) * 16 + c) * k + size_t(kt) * 16 + r;
    half * row8 = row0 + size_t(8) * k;
    *reinterpret_cast<half2 *>(row0)     = v01;
    *reinterpret_cast<half2 *>(row0 + 8) = v23;
    *reinterpret_cast<half2 *>(row8)     = v45;
    *reinterpret_cast<half2 *>(row8 + 8) = v67;
}

#if !defined(GGML_USE_HIP)
// Helper: compute exact power-of-2 row scale so scaled absmax lands in [16.0, 32.0).
// Staying ~8x above [2, 4) keeps non-outlier channels out of FP16 subnormals while
// preserving >20x headroom below FP16 max (65504) during FP16-accumulate GEMM.
__device__ __forceinline__ void exl3_compute_row_scale(float rmax, float & scale, float & inv_scale) {
    scale     = 1.0f;
    inv_scale = 1.0f;
    if (rmax > 0.0f && isfinite(rmax)) {
        int e = 0;
        frexpf(rmax, &e); // rmax = mant * 2^e, mant in [0.5, 1.0) -> scaled max in [16.0, 32.0)
        const int s_exp = max(-100, min(100, e - 5));
        scale     = ldexpf(1.0f,  s_exp);
        inv_scale = ldexpf(1.0f, -s_exp);
    }
}

// Single-DRAM-read smem-staged per-row power-of-2 scaled input transform.
// When GLU_SILU is true, computes silu(x) * up inline, skipping the F32 SwiGLU intermediate completely.
template <bool GLU_SILU>
__global__ void __launch_bounds__(256) exl3_had_in_scaled_smem_kernel(
        const float * __restrict__ x, const float * __restrict__ up, const half * __restrict__ suh,
        half * __restrict__ xh, float * __restrict__ row_scales, int k) {
    extern __shared__ float4 sx4[];
    const int row     = blockIdx.x;
    const int tid     = threadIdx.x;
    const int lane    = tid & 31;
    const int warp_id = tid >> 5;
    const float4 * x4  = reinterpret_cast<const float4 *>(x + size_t(row) * k);
    const float4 * up4 = GLU_SILU ? reinterpret_cast<const float4 *>(up + size_t(row) * k) : nullptr;
    const int k4 = k >> 2;

    float local_max = 0.0f;
    for (int i = tid; i < k4; i += 256) {
        float4 xv = x4[i];
        if constexpr (GLU_SILU) {
            const float4 uv = up4[i];
            xv.x = (xv.x / (1.0f + __expf(-xv.x))) * uv.x;
            xv.y = (xv.y / (1.0f + __expf(-xv.y))) * uv.y;
            xv.z = (xv.z / (1.0f + __expf(-xv.z))) * uv.z;
            xv.w = (xv.w / (1.0f + __expf(-xv.w))) * uv.w;
        }
        sx4[i] = xv;
        const float m01 = fmaxf(fabsf(xv.x), fabsf(xv.y));
        const float m23 = fmaxf(fabsf(xv.z), fabsf(xv.w));
        local_max = fmaxf(local_max, fmaxf(m01, m23));
    }
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off));
    }
    __shared__ float smem_max[8];
    if (lane == 0) {
        smem_max[warp_id] = local_max;
    }
    __syncthreads();
    __shared__ float s_inv_scale;
    if (tid == 0) {
        float rmax = 0.0f;
        for (int w = 0; w < 8; ++w) {
            rmax = fmaxf(rmax, smem_max[w]);
        }
        float scale, inv_scale;
        exl3_compute_row_scale(rmax, scale, inv_scale);
        row_scales[row] = scale;
        s_inv_scale     = inv_scale;
    }
    __syncthreads();
    const float inv_scale = s_inv_scale;

    const int n_chunks = k >> 7; // k / 128
    half * xh_row = xh + size_t(row) * k;
    for (int blk = warp_id; blk < n_chunks; blk += 8) {
        const int col = blk * 128 + lane * 4;
        const float4 xv = sx4[col >> 2];
        const half2 s01 = *reinterpret_cast<const half2 *>(suh + col);
        const half2 s23 = *reinterpret_cast<const half2 *>(suh + col + 2);
        float v0 = xv.x * inv_scale * __low2float(s01);
        float v1 = xv.y * inv_scale * __high2float(s01);
        float v2 = xv.z * inv_scale * __low2float(s23);
        float v3 = xv.w * inv_scale * __high2float(s23);
        exl3_had::had128(v0, v1, v2, v3, lane);
        half2 * out = reinterpret_cast<half2 *>(xh_row + col);
        out[0] = __floats2half2_rn(v0 * EXL3_HAD_SCALE, v1 * EXL3_HAD_SCALE);
        out[1] = __floats2half2_rn(v2 * EXL3_HAD_SCALE, v3 * EXL3_HAD_SCALE);
    }
}

// Fallback 2-pass per-row power-of-2 scaled input transform when k*4 exceeds device max smem.
__global__ void __launch_bounds__(256) exl3_had_in_scaled_kernel(
        const float * __restrict__ x, const half * __restrict__ suh,
        half * __restrict__ xh, float * __restrict__ row_scales, int k) {
    const int row     = blockIdx.x;
    const int tid     = threadIdx.x;
    const int lane    = tid & 31;
    const int warp_id = tid >> 5;
    const float4 * x4 = reinterpret_cast<const float4 *>(x + size_t(row) * k);
    const int k4 = k >> 2;

    float local_max = 0.0f;
    for (int i = tid; i < k4; i += 256) {
        const float4 xv = x4[i];
        const float m01 = fmaxf(fabsf(xv.x), fabsf(xv.y));
        const float m23 = fmaxf(fabsf(xv.z), fabsf(xv.w));
        local_max = fmaxf(local_max, fmaxf(m01, m23));
    }
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off));
    }
    __shared__ float smem_max[8];
    if (lane == 0) {
        smem_max[warp_id] = local_max;
    }
    __syncthreads();
    __shared__ float s_inv_scale;
    if (tid == 0) {
        float rmax = 0.0f;
        for (int w = 0; w < 8; ++w) {
            rmax = fmaxf(rmax, smem_max[w]);
        }
        float scale, inv_scale;
        exl3_compute_row_scale(rmax, scale, inv_scale);
        row_scales[row] = scale;
        s_inv_scale     = inv_scale;
    }
    __syncthreads();
    const float inv_scale = s_inv_scale;

    const int n_chunks = k >> 7; // k / 128
    half * xh_row = xh + size_t(row) * k;
    for (int blk = warp_id; blk < n_chunks; blk += 8) {
        const int col = blk * 128 + lane * 4;
        const float4 xv = x4[col >> 2];
        const half2 s01 = *reinterpret_cast<const half2 *>(suh + col);
        const half2 s23 = *reinterpret_cast<const half2 *>(suh + col + 2);
        float v0 = xv.x * inv_scale * __low2float(s01);
        float v1 = xv.y * inv_scale * __high2float(s01);
        float v2 = xv.z * inv_scale * __low2float(s23);
        float v3 = xv.w * inv_scale * __high2float(s23);
        exl3_had::had128(v0, v1, v2, v3, lane);
        half2 * out = reinterpret_cast<half2 *>(xh_row + col);
        out[0] = __floats2half2_rn(v0 * EXL3_HAD_SCALE, v1 * EXL3_HAD_SCALE);
        out[1] = __floats2half2_rn(v2 * EXL3_HAD_SCALE, v3 * EXL3_HAD_SCALE);
    }
}

static constexpr size_t EXL3_HAD_IN_STATIC_SMEM = 256;

static bool exl3_had_in_scaled_smem_fits(int device, int k) {
    const size_t smem_bytes = size_t(k) * sizeof(float);
    const size_t max_smem   = size_t(ggml_cuda_info().devices[device].smpbo);
    return smem_bytes + EXL3_HAD_IN_STATIC_SMEM <= max_smem;
}

template <bool GLU_SILU>
static void exl3_launch_had_in_scaled(
        ggml_backend_cuda_context & ctx, const float * x, const float * up,
        const half * suh, half * xh, float * row_scales, int k, int m, cudaStream_t stream) {
    const size_t smem_bytes = size_t(k) * sizeof(float);
    if (exl3_had_in_scaled_smem_fits(ctx.device, k)) {
        const size_t max_smem = size_t(ggml_cuda_info().devices[ctx.device].smpbo);
        if (smem_bytes + EXL3_HAD_IN_STATIC_SMEM > 48u * 1024u) {
            static std::once_flag attr_once[GGML_CUDA_MAX_DEVICES];
            std::call_once(attr_once[ctx.device], [&]() {
                ggml_cuda_set_max_dynamic_smem(
                    exl3_had_in_scaled_smem_kernel<GLU_SILU>,
                    int(max_smem - EXL3_HAD_IN_STATIC_SMEM));
            });
        }
        exl3_had_in_scaled_smem_kernel<GLU_SILU><<<m, 256, smem_bytes, stream>>>(
            x, up, suh, xh, row_scales, k);
    } else {
        GGML_ASSERT(!GLU_SILU);
        exl3_had_in_scaled_kernel<<<m, 256, 0, stream>>>(x, suh, xh, row_scales, k);
    }
}
#endif

// xh[m][k] (F16) = had128(x[m][k] * suh) / sqrt(128); 4 warps/CTA (4 rows/CTA) for full SM occupancy.
__global__ void exl3_had_in_4w_kernel(const float * __restrict__ x, const half * __restrict__ suh,
        half * __restrict__ xh, int k, int m) {
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.y * 4 + (threadIdx.x >> 5);
    if (row >= m) {
        return;
    }
    const int col  = blockIdx.x * 128 + lane * 4;
    const size_t base = size_t(row) * k + col;
    const float4 xv = *reinterpret_cast<const float4 *>(x + base);
    const half2 s01 = *reinterpret_cast<const half2 *>(suh + col);
    const half2 s23 = *reinterpret_cast<const half2 *>(suh + col + 2);
    float v0 = xv.x * __low2float(s01);
    float v1 = xv.y * __high2float(s01);
    float v2 = xv.z * __low2float(s23);
    float v3 = xv.w * __high2float(s23);
    exl3_had::had128(v0, v1, v2, v3, lane);
    half2 * out = reinterpret_cast<half2 *>(xh + base);
    out[0] = __floats2half2_rn(v0 * EXL3_HAD_SCALE, v1 * EXL3_HAD_SCALE);
    out[1] = __floats2half2_rn(v2 * EXL3_HAD_SCALE, v3 * EXL3_HAD_SCALE);
}

#if !defined(GGML_USE_HIP)
// Reads FP16 chunk yh[m][rows], applies had128 / sqrt(128) * row_scales[row] * svh[row0..row0+rows),
// writes FP32 y[m][row0..row0+rows) (stride n). 4 warps/CTA (4 rows/CTA).
__global__ void exl3_had_out_f16_to_f32_chunk_kernel(
        const half * __restrict__ yh, const half * __restrict__ svh, const float * __restrict__ row_scales,
        float * __restrict__ y, int rows, int row0, int n, int m) {
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.y * 4 + (threadIdx.x >> 5);
    if (row >= m) {
        return;
    }
    const int col = blockIdx.x * 128 + lane * 4;
    const size_t src_base = size_t(row) * rows + col;
    const size_t dst_base = size_t(row) * n + row0 + col;
    const half2 h01 = *reinterpret_cast<const half2 *>(yh + src_base);
    const half2 h23 = *reinterpret_cast<const half2 *>(yh + src_base + 2);
    float4 v;
    v.x = __low2float(h01);
    v.y = __high2float(h01);
    v.z = __low2float(h23);
    v.w = __high2float(h23);
    exl3_had::had128(v.x, v.y, v.z, v.w, lane);
    const float rscale = EXL3_HAD_SCALE * row_scales[row];
    const half2 s01 = *reinterpret_cast<const half2 *>(svh + row0 + col);
    const half2 s23 = *reinterpret_cast<const half2 *>(svh + row0 + col + 2);
    v.x = v.x * rscale * __low2float(s01);
    v.y = v.y * rscale * __high2float(s01);
    v.z = v.z * rscale * __low2float(s23);
    v.w = v.w * rscale * __high2float(s23);
    *reinterpret_cast<float4 *>(y + dst_base) = v;
}
#endif

// xh[m][k] (F16) = had128(x[m][k] * suh) / sqrt(128); grid (k/128, m), block 32
__global__ void exl3_had_in_kernel(const float * __restrict__ x, const half * __restrict__ suh,
        half * __restrict__ xh, int k) {
    const int lane = threadIdx.x;
    const int col  = blockIdx.x * 128 + lane * 4;
    const size_t base = size_t(blockIdx.y) * k + col;
    const float4 xv = *reinterpret_cast<const float4 *>(x + base);
    const half2 s01 = *reinterpret_cast<const half2 *>(suh + col);
    const half2 s23 = *reinterpret_cast<const half2 *>(suh + col + 2);
    float v0 = xv.x * __low2float(s01);
    float v1 = xv.y * __high2float(s01);
    float v2 = xv.z * __low2float(s23);
    float v3 = xv.w * __high2float(s23);
    exl3_had::had128(v0, v1, v2, v3, lane);
    half2 * out = reinterpret_cast<half2 *>(xh + base);
    out[0] = __floats2half2_rn(v0 * EXL3_HAD_SCALE, v1 * EXL3_HAD_SCALE);
    out[1] = __floats2half2_rn(v2 * EXL3_HAD_SCALE, v3 * EXL3_HAD_SCALE);
}

// y[m][n] (F32, in place) = had128(y) / sqrt(128) * svh; grid (n/128, m), block 32
__device__ __forceinline__ void exl3_had_out(float * __restrict__ y, const half * __restrict__ svh, int n) {
    const int lane = threadIdx.x;
    const int col  = blockIdx.x * 128 + lane * 4;
    const size_t base = size_t(blockIdx.y) * n + col;
    float4 v = *reinterpret_cast<const float4 *>(y + base);
    exl3_had::had128(v.x, v.y, v.z, v.w, lane);
    const half2 s01 = *reinterpret_cast<const half2 *>(svh + col);
    const half2 s23 = *reinterpret_cast<const half2 *>(svh + col + 2);
    v.x = v.x * EXL3_HAD_SCALE * __low2float(s01);
    v.y = v.y * EXL3_HAD_SCALE * __high2float(s01);
    v.z = v.z * EXL3_HAD_SCALE * __low2float(s23);
    v.w = v.w * EXL3_HAD_SCALE * __high2float(s23);
    *reinterpret_cast<float4 *>(y + base) = v;
}

__global__ void exl3_had_out_kernel(float * y, const half * svh, int n) {
    exl3_had_out(y, svh, n);
}

__global__ void exl3_had_out_pair(float * y0, const half * s0, float * y1, const half * s1, int n, int n1) {
    if (blockIdx.z) n = n1;
    if (blockIdx.x >= n / 128) return;
    exl3_had_out(blockIdx.z ? y1 : y0, blockIdx.z ? s1 : s0, n);
}

// Grouped input transform for sorted MoE prefill:
// xh[row][k] (F16) = had128(x[row] * suh[expert_of_row[idx]]) / sqrt(128), where row = row_indices[idx].
// 4 warps/CTA (128 threads, 4 rows/CTA): grid ((n_rows + 3) / 4, k / 128), block 128.
__global__ void exl3_had_in_grouped_kernel(
        const float * __restrict__ x, const half * __restrict__ suh_base, size_t suh_stride,
        const int32_t * __restrict__ row_indices, const int32_t * __restrict__ expert_of_row,
        half * __restrict__ xh, int k, int n_rows) {
    const int lane = threadIdx.x & 31;
    const int idx  = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (idx >= n_rows) {
        return;
    }
    const int row  = row_indices[idx];
    const int col  = blockIdx.y * 128 + lane * 4;
    const int e    = expert_of_row[idx];
    const size_t base = size_t(row) * k + col;
    const float4 xv   = *reinterpret_cast<const float4 *>(x + base);
    const half * suh  = suh_base + size_t(e) * suh_stride;
    const half2 s01   = *reinterpret_cast<const half2 *>(suh + col);
    const half2 s23   = *reinterpret_cast<const half2 *>(suh + col + 2);
    float v0 = xv.x * __low2float(s01);
    float v1 = xv.y * __high2float(s01);
    float v2 = xv.z * __low2float(s23);
    float v3 = xv.w * __high2float(s23);
    exl3_had::had128(v0, v1, v2, v3, lane);
    half2 * out = reinterpret_cast<half2 *>(xh + base);
    out[0] = __floats2half2_rn(v0 * EXL3_HAD_SCALE, v1 * EXL3_HAD_SCALE);
    out[1] = __floats2half2_rn(v2 * EXL3_HAD_SCALE, v3 * EXL3_HAD_SCALE);
}

// Grouped output transform in place for sorted MoE prefill:
// y[row][n] (F32) = had128(y[row]) / sqrt(128) * svh[expert_of_row[idx]], where row = row_indices[idx].
// 4 warps/CTA (128 threads, 4 rows/CTA): grid ((n_rows + 3) / 4, n / 128), block 128.
__global__ void exl3_had_out_grouped_kernel(
        float * __restrict__ y, const half * __restrict__ svh_base, size_t svh_stride,
        const int32_t * __restrict__ row_indices, const int32_t * __restrict__ expert_of_row,
        int n, int n_rows) {
    const int lane = threadIdx.x & 31;
    const int idx  = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (idx >= n_rows) {
        return;
    }
    const int row  = row_indices[idx];
    const int col  = blockIdx.y * 128 + lane * 4;
    const int e    = expert_of_row[idx];
    const size_t base = size_t(row) * n + col;
    float4 v          = *reinterpret_cast<const float4 *>(y + base);
    exl3_had::had128(v.x, v.y, v.z, v.w, lane);
    const half * svh  = svh_base + size_t(e) * svh_stride;
    const half2 s01   = *reinterpret_cast<const half2 *>(svh + col);
    const half2 s23   = *reinterpret_cast<const half2 *>(svh + col + 2);
    v.x = v.x * EXL3_HAD_SCALE * __low2float(s01);
    v.y = v.y * EXL3_HAD_SCALE * __high2float(s01);
    v.z = v.z * EXL3_HAD_SCALE * __low2float(s23);
    v.w = v.w * EXL3_HAD_SCALE * __high2float(s23);
    *reinterpret_cast<float4 *>(y + base) = v;
}

template <int bits, int cb>
void exl3_gemv_launch(const half * A, const uint8_t * B, float * C, int m, int k, int n, int sms, cudaStream_t stream) {
    // Micro-benchmarked on A100 (bench_gemv.cu): 16 k-splits x 2 tiles/warp with a 4-deep prefetch
    // ring and one block per 32-column group is the best single config across the Qwen3.8 shapes.
    constexpr int WK = 16, WNT = 2, PF = 4;
    const int grid = n / (WNT * 16);
    GGML_UNUSED(sms);
    exl3_gemv::exl3_gemv_kernel<bits, cb, WK, WNT, PF, false><<<grid, WK * 32, 0, stream>>>(A, B, C, m, k, n);
}

template <int K2, int cb>
void exl3_reconstruct_launch(const uint8_t * data, half * dst, int k, int n0, int n1, cudaStream_t stream) {
    const size_t tiles = size_t(n1 - n0) / 16 * (k / 16);
    exl3_reconstruct_kernel<K2, cb><<<unsigned((tiles + 7) / 8), 256, 0, stream>>>(data, dst, k, n0 / 16, n1 / 16);
}

#define EXL3_DISPATCH_HB_MUL1(fn, k2, ...)                    \
    switch (k2) {                                             \
        case 2:  fn<2,  2>(__VA_ARGS__); break;               \
        case 3:  fn<3,  2>(__VA_ARGS__); break;               \
        case 4:  fn<4,  2>(__VA_ARGS__); break;               \
        case 5:  fn<5,  2>(__VA_ARGS__); break;               \
        case 6:  fn<6,  2>(__VA_ARGS__); break;               \
        case 7:  fn<7,  2>(__VA_ARGS__); break;               \
        case 8:  fn<8,  2>(__VA_ARGS__); break;               \
        case 10: fn<10, 2>(__VA_ARGS__); break;               \
        case 12: fn<12, 2>(__VA_ARGS__); break;               \
        case 14: fn<14, 2>(__VA_ARGS__); break;               \
        case 16: fn<16, 2>(__VA_ARGS__); break;               \
        default: GGML_ABORT("invalid EXL3 mul1 half-bit width"); \
    }

#define EXL3_DISPATCH_HB_INT(fn, k2, cb, ...)                 \
    switch (k2) {                                             \
        case 2:  fn<2,  cb>(__VA_ARGS__); break;              \
        case 4:  fn<4,  cb>(__VA_ARGS__); break;              \
        case 6:  fn<6,  cb>(__VA_ARGS__); break;              \
        case 8:  fn<8,  cb>(__VA_ARGS__); break;              \
        case 10: fn<10, cb>(__VA_ARGS__); break;              \
        case 12: fn<12, cb>(__VA_ARGS__); break;              \
        case 14: fn<14, cb>(__VA_ARGS__); break;              \
        case 16: fn<16, cb>(__VA_ARGS__); break;              \
        default: GGML_ABORT("invalid EXL3 half-bit width");   \
    }

#define EXL3_DISPATCH_HB(fn, k2, cb, ...)                     \
    switch (cb) {                                             \
        case 2: EXL3_DISPATCH_HB_MUL1(fn, k2, __VA_ARGS__); break; \
        case 1: EXL3_DISPATCH_HB_INT(fn, k2, 1, __VA_ARGS__); break; \
        case 0: EXL3_DISPATCH_HB_INT(fn, k2, 0, __VA_ARGS__); break; \
        default: GGML_ABORT("invalid EXL3 codebook");         \
    }

// ---- int8 activation path (up to MAX_M rows per launch) ---------------------------------
// GGML_EXL3_INT8: 0 = off (fp16 tensor-core gemv), 1 = int8 + error-feedback residual everywhere,
// 2 = plain int8 (residual only for the head), unset = per-tensor rule: plain for K <= 6, residual for K >= 7,
// with the SM86 six-bit vocabulary head using F16 activations and F32 accumulation at M=1..13.
// The residual limits additional activation error for high-bit weights. Plain activations at lower
// bit widths are a precision/performance policy, not exact agreement with the F16-activation executor.

int exl3_int8_mode() {
    static const int mode = [] {
        const char * e = getenv("GGML_EXL3_INT8");
        return e ? atoi(e) : -1;
    }();
    return mode;
}

// whether the int8 path takes the error-feedback residual pass for a weight of this bit width
static bool exl3_int8_resid(int bits, bool head) {
    const int mode = exl3_int8_mode();
    if (mode == 1) {
        return true;
    }
    // The head (output.weight) feeds the logits directly and is DRAM-bound anyway, so it always takes it
    return head || (mode != 2 && bits >= 7);
}

// Self-cleaning context/stream counter block (one int per column group and pair), zero at rest.
constexpr size_t EXL3_INT8_MAX_N = 262144;
constexpr size_t EXL3_INT8_COUNTERS = 65536;   // column groups x (token, expert) pairs

int * exl3_int8_counters(ggml_backend_cuda_context & ctx) {
    int * & ws = ctx.exl3_int8_counter_storage[ctx.curr_stream_no];
    bool & inited = ctx.exl3_int8_counter_init[ctx.curr_stream_no];
    if (ws == nullptr || !inited) {
        ggml_cuda_set_device(ctx.device);
        const size_t bytes = EXL3_INT8_COUNTERS * sizeof(int);
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &cap_status));
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        if (cap_status != cudaStreamCaptureStatusNone) {
            // Initialize outside the active capture on a dedicated non-blocking stream so
            // an aborted graph capture can never leave the published counter block unzeroed.
            cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
            CUDA_CHECK(cudaThreadExchangeStreamCaptureMode(&mode));
            int * ptr = ws;
            if (ptr == nullptr) {
                CUDA_CHECK(cudaMalloc(&ptr, bytes));
            }
            cudaStream_t init_stream = nullptr;
            CUDA_CHECK(cudaStreamCreateWithFlags(&init_stream, cudaStreamNonBlocking));
            CUDA_CHECK(cudaMemsetAsync(ptr, 0, bytes, init_stream));
            CUDA_CHECK(cudaStreamSynchronize(init_stream));
            CUDA_CHECK(cudaStreamDestroy(init_stream));
            CUDA_CHECK(cudaThreadExchangeStreamCaptureMode(&mode));
            ws     = ptr;
            inited = true;
            return ws;
        }
#endif
        if (ws == nullptr) {
            CUDA_CHECK(cudaMalloc(&ws, bytes));
        }
        CUDA_CHECK(cudaMemsetAsync(ws, 0, bytes, ctx.stream()));
        // On HIP/MUSA, if first init happens during capture, leave inited=false so an aborted
        // capture still re-initializes the counter block on the next retry.
        if (cap_status == cudaStreamCaptureStatusNone) {
            inited = true;
        }
    }
    return ws;
}

// Persistent zero-at-rest scratch for fused NemoChonk single-read HC3 epilogue (rms_sq[1], done_cnt[1]).
struct exl3_nc_hc3_scratch {
    float        * rms_sq   = nullptr;
    unsigned int * done_cnt = nullptr;
};

static bool exl3_nc_hc3_get_scratch(ggml_backend_cuda_context & ctx, exl3_nc_hc3_scratch & out) {
    static exl3_nc_hc3_scratch tbl[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS];
    auto & sc = tbl[ctx.device][ctx.curr_stream_no];
    if (sc.rms_sq == nullptr) {
        ggml_cuda_set_device(ctx.device);
        const size_t bytes = 2 * sizeof(uint32_t);
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &cap_status));
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        if (cap_status != cudaStreamCaptureStatusNone) {
            cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
            CUDA_CHECK(cudaThreadExchangeStreamCaptureMode(&mode));
            void * mem = nullptr;
            CUDA_CHECK(cudaMalloc(&mem, bytes));
            cudaStream_t init_s = nullptr;
            CUDA_CHECK(cudaStreamCreateWithFlags(&init_s, cudaStreamNonBlocking));
            CUDA_CHECK(cudaMemsetAsync(mem, 0, bytes, init_s));
            CUDA_CHECK(cudaStreamSynchronize(init_s));
            CUDA_CHECK(cudaStreamDestroy(init_s));
            uint32_t * u = static_cast<uint32_t *>(mem);
            sc.rms_sq   = reinterpret_cast<float *>(u);
            sc.done_cnt = u + 1;
            CUDA_CHECK(cudaThreadExchangeStreamCaptureMode(&mode));
        } else
#endif
        {
            void * mem = nullptr;
            CUDA_CHECK(cudaMalloc(&mem, bytes));
            CUDA_CHECK(cudaMemset(mem, 0, bytes));
            uint32_t * u = static_cast<uint32_t *>(mem);
            sc.rms_sq   = reinterpret_cast<float *>(u);
            sc.done_cnt = u + 1;
        }
    }
    out = sc;
    return true;
}

static bool exl3_nc_hc3_build_args(ggml_backend_cuda_context & ctx, int n,
        const ggml_cuda_exl3_nc_hc3_params & p, exl3_int8::nc_hc3_args & out) {
    if (!p.mix || !p.w_write || !p.streams_in || !p.r_w || !p.norm_w || !p.read_dst ||
            p.read_dst2 != nullptr || p.add_two ||
            p.mix->type != GGML_TYPE_F32 || p.w_write->type != GGML_TYPE_F32 ||
            p.streams_in->type != GGML_TYPE_F32 || p.r_w->type != GGML_TYPE_F32 ||
            p.norm_w->type != GGML_TYPE_F32 || p.read_dst->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(p.mix) || !ggml_is_contiguous(p.w_write) ||
            !ggml_is_contiguous(p.streams_in) || !ggml_is_contiguous(p.r_w) ||
            !ggml_is_contiguous(p.norm_w) || !ggml_is_contiguous(p.read_dst) ||
            ggml_nelements(p.mix) != 9 || ggml_nelements(p.w_write) != 3 ||
            ggml_nelements(p.streams_in) != 3 * n || ggml_nelements(p.r_w) != 3 ||
            ggml_nelements(p.norm_w) != n || ggml_nelements(p.read_dst) != n ||
            (((uintptr_t(p.streams_in->data) | uintptr_t(p.norm_w->data) | uintptr_t(p.read_dst->data)) & 15) != 0)) {
        return false;
    }
    if (p.streams_out != nullptr && (p.streams_out->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(p.streams_out) || ggml_nelements(p.streams_out) != 3 * n ||
            ((uintptr_t) p.streams_out->data & 15) != 0)) {
        return false;
    }
    exl3_nc_hc3_scratch sc {};
    if (!exl3_nc_hc3_get_scratch(ctx, sc)) {
        return false;
    }
    out.mix         = static_cast<const float *>(p.mix->data);
    out.w_write     = static_cast<const float *>(p.w_write->data);
    out.streams_in  = static_cast<const float *>(p.streams_in->data);
    out.streams_out = p.streams_out ? static_cast<float *>(p.streams_out->data) : nullptr;
    out.r_w         = static_cast<const float *>(p.r_w->data);
    out.norm_w      = static_cast<const float *>(p.norm_w->data);
    out.read_dst    = static_cast<float *>(p.read_dst->data);
    out.rms_sq      = sc.rms_sq;
    out.done_cnt    = sc.done_cnt;
    out.eps         = p.eps;
    return true;
}

// Dynamic shared-memory budget per device: the 96 KB design cap, or what the device leaves after the
// largest instantiation's static smem (sh_y[MAX_M][COLS] + reductions; sm_86 opts in to 99 KB total).
// One value for every instantiation so the k-split below does not depend on M.
size_t exl3_int8_smem_cap(int device) {
    constexpr size_t static_worst = size_t(exl3_int8::MAX_M) * exl3_int8::COLS * sizeof(float) + 4096;
    return std::min<size_t>(96 * 1024, ggml_cuda_info().devices[device].smpbo - static_worst);
}

// k-split geometry: ~640 blocks in flight, 128-aligned slices, rows bounded by the shared-memory cap
// at the worst-case per-row cost (M = MAX_M with residual). Dense cb2 calls pass pairs = 1, so fixed
// K/N and device give the same slices at M = 1..MAX_M. This keeps activation scales and partial-sum
// order stable within this path; it does not establish whole-model speculative trajectory equality.
void exl3_int8_geometry(int bits, int nacc, int m, int k, int colblocks, int pairs, size_t cap, int & ksplit, int & nrows, size_t & smem, int nsm) {
    const int target_blocks = std::max(640, 8 * nsm);
    constexpr int worst_row_bytes = 2 * exl3_int8::MAX_M * 64 + exl3_int8::MAX_M * 32;
    const int kslices = k / 16;
    ksplit = std::max(1, (target_blocks + colblocks * pairs - 1) / (colblocks * pairs));
    nrows  = std::max(8, ((kslices + ksplit - 1) / ksplit + 7) / 8 * 8);
    nrows  = std::min(nrows, int(cap - exl3_int8::stage_bytes(bits)) / worst_row_bytes / 8 * 8);
    GGML_ASSERT(nrows >= 8 && "EXL3 int8 gemv: device shared memory too small");
    ksplit = (kslices + nrows - 1) / nrows;
    smem   = size_t(nrows) * 16 * (size_t(nacc) * 4 + size_t(m) * 2) + exl3_int8::stage_bytes(bits);
}

void exl3_int8_geometry_hb(int k2, int nacc, int m, int k, int colblocks, int pairs, size_t cap, int & ksplit, int & nrows, size_t & smem, int nsm) {
    const int target_blocks = std::max(640, 8 * nsm);
    const int row_bytes = nacc * 64 + m * 32;
    const int kslices = k / 16;
    ksplit = std::max(1, (target_blocks + colblocks * pairs - 1) / (colblocks * pairs));
    nrows  = std::max(8, ((kslices + ksplit - 1) / ksplit + 7) / 8 * 8);
    nrows  = std::min(nrows, int(cap - exl3_int8::stage_bytes_hb(k2)) / row_bytes / 8 * 8);
    GGML_ASSERT(nrows >= 8 && "EXL3 int8 hb gemv: device shared memory too small");
    ksplit = (kslices + nrows - 1) / nrows;
    smem   = size_t(nrows) * 16 * (size_t(nacc) * 4 + size_t(m) * 2) + exl3_int8::stage_bytes_hb(k2);
}

#if !defined(GGML_USE_HIP)
static int exl3_narrow128_target_mult(int nsm, int k2) {
    static const int env_mult = [] {
        const char * e = getenv("GGML_EXL3_128_TARGET");
        return e ? std::max(1, atoi(e)) : 0;
    }();
    if (env_mult > 0) return env_mult;
    // On high-SM GPUs (>=128 SMs, e.g. RTX PRO 6000), K>=5 weights have large per-slice
    // footprints where 6*nsm over-splits and adds partial-reduction traffic; 4*nsm peaks K5/K6
    // while K<=3.5 still benefits from 6*nsm.
    return (nsm >= 128 && k2 >= 10) ? 4 : 6;
}

template <int K2>
static bool exl3_narrow128_m1_launch(
        ggml_backend_cuda_context & ctx, const uint8_t * B, const float * x,
        const half * suh, const half * svh, float * y, int k, int n, cudaStream_t stream) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE ||
            ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_AMPERE ||
            (n % 128) != 0 || (k % 128) != 0 || n / 128 > int(EXL3_INT8_COUNTERS)) {
        return false;
    }
    const int nsm = ggml_cuda_info().devices[ctx.device].nsm;
    const int colblocks = n / 128;
    const int kslices   = k / 16;
    const int target    = exl3_narrow128_target_mult(nsm, K2) * nsm;
    int ksplit = std::max(1, (target + colblocks - 1) / colblocks);
    int nrows  = std::max(8, ((kslices + ksplit - 1) / ksplit + 7) / 8 * 8);
    nrows = std::min(nrows, 256); // sh_gs[32] holds up to 32 groups = 256 slices
    ksplit = (kslices + nrows - 1) / nrows;
    constexpr int SD = 4;
    const size_t stage_w = (K2 == 8) ? 0 : size_t(4) * SD * 8 * K2;
    const size_t smem = (stage_w + size_t(nrows) * 16) * sizeof(uint32_t);
    float * parts = nullptr;
    ggml_cuda_pool_alloc<float> partials(ctx.pool());
    if (ksplit > 1) {
        partials.alloc(size_t(ksplit) * n);
        parts = partials.get();
    }
    if constexpr (K2 != 8) {
        static bool carveout_set[GGML_CUDA_MAX_DEVICES] = {};
        if (!carveout_set[ctx.device]) {
            carveout_set[ctx.device] = true;
            cudaFuncSetAttribute(exl3_int8::gemv_int8_128_m1_kernel<K2, SD, false>,
                cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        }
    }
    int * counters = exl3_int8_counters(ctx);
    exl3_int8::gemv_int8_128_m1_kernel<K2, SD, false><<<dim3(colblocks, ksplit, 1), 128, smem, stream>>>(
        B, x, suh, svh, y, parts, counters, k, n, nrows);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

template <int K2, int M>
static bool exl3_narrow128_mt_launch(ggml_backend_cuda_context & ctx, const uint8_t * B, const float * x,
        const half * suh, const half * svh, float * y, int k, int n, cudaStream_t stream) {
    static_assert(M >= 2 && M <= 8);
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (cc < GGML_CUDA_CC_AMPERE || ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_AMPERE ||
            (k % 128) != 0 || (n % 128) != 0 || n / 128 > int(EXL3_INT8_COUNTERS) ||
            (((uintptr_t(x) | uintptr_t(y)) & 15) != 0) ||
            (((uintptr_t(suh) | uintptr_t(svh)) & 3) != 0)) {
        return false;
    }
    const int nsm       = ggml_cuda_info().devices[ctx.device].nsm;
    const int colblocks = n / 128;
    const int kslices   = k / 16;
    const int target    = exl3_narrow128_target_mult(nsm, K2) * nsm;
    const int max_nr    = (M <= 2) ? 128 : 256;
    int ksplit = std::max(1, (target + colblocks - 1) / colblocks);
    int nrows  = std::max(8, ((kslices + ksplit - 1) / ksplit + 7) / 8 * 8);
    nrows = std::min(nrows, max_nr);
    ksplit = (kslices + nrows - 1) / nrows;
    constexpr int SD = 4;
    const size_t stage_bytes = (K2 == 8) ? 0 : size_t(4) * SD * 8 * K2 * sizeof(uint32_t);
    const size_t as_bytes    = (M <= 2) ? (size_t(M) * nrows * 16 * sizeof(uint32_t))
                                        : (size_t(M) * (size_t(nrows) * 4 + 4) * sizeof(uint32_t));
    const size_t smem = stage_bytes + as_bytes;
    const size_t cap = std::min(exl3_int8_smem_cap(ctx.device),
            size_t(ggml_cuda_info().devices[ctx.device].smpbo) - size_t(M) * 128 * sizeof(float) - 4096);
    if (smem > cap) {
        return false;
    }
    float * parts = nullptr;
    ggml_cuda_pool_alloc<float> partials(ctx.pool());
    if (ksplit > 1) {
        partials.alloc(size_t(ksplit) * M * n);
        parts = partials.get();
    }
    static bool carveout_set[GGML_CUDA_MAX_DEVICES] = {};
    if (!carveout_set[ctx.device]) {
        carveout_set[ctx.device] = true;
        cudaFuncSetAttribute(exl3_int8::gemv_int8_128_mt_kernel<K2, M, SD, false>,
            cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    }
    int * counters = exl3_int8_counters(ctx);
    exl3_int8::gemv_int8_128_mt_kernel<K2, M, SD, false><<<dim3(colblocks, ksplit, 1), 128, smem, stream>>>(
        B, x, suh, svh, y, parts, counters, k, n, nrows);
    CUDA_CHECK(cudaGetLastError());
    return true;
}
#endif

template <int K2, int M, bool RESID, bool GROUPED, bool MIXED = false>
void exl3_gemv_int8_hb_launch(ggml_backend_cuda_context & ctx, const uint8_t * B, const float * x, const half * suh, const half * svh,
        float * y, int k, int n, int pairs, exl3_int8::grouped_args ga, cudaStream_t stream) {
#if !defined(GGML_USE_HIP)
    if constexpr (M == 1 && !RESID && !GROUPED && !MIXED && (K2 == 3 || K2 == 5 || K2 == 7)) {
        if (pairs == 1 && exl3_narrow128_m1_launch<K2>(ctx, B, x, suh, svh, y, k, n, stream)) {
            return;
        }
    }
#endif
    const auto kernel = exl3_int8::gemv_int8_hb_kernel<K2, M, RESID, GROUPED, MIXED>;
    const size_t cap = exl3_int8_smem_cap(ctx.device);
    static std::once_flag attr_once[GGML_CUDA_MAX_DEVICES];
    std::call_once(attr_once[ctx.device], [&]() {
        ggml_cuda_set_max_dynamic_smem(kernel, int(cap));
    });
    const int colblocks = (n + exl3_int8::COLS - 1) / exl3_int8::COLS;
    const int nacc = (RESID ? 2 : 1) * M;
    const int stage_k2 = MIXED ? 16 : K2;
    int ksplit, nrows; size_t smem;
    exl3_int8_geometry_hb(stage_k2, nacc, M, k, colblocks, pairs, cap, ksplit, nrows, smem, ggml_cuda_info().devices[ctx.device].nsm);
    GGML_ASSERT(smem <= cap);
    ggml_cuda_pool_alloc<float> partials(ctx.pool(), size_t(ksplit) * M * pairs * n);
    int * counters = exl3_int8_counters(ctx);
    const ggml_cuda_kernel_launch_params launch_params(dim3(colblocks, ksplit, pairs), dim3(exl3_int8::THREADS), smem, stream);
    ggml_cuda_kernel_launch(kernel, launch_params,
        B, x, suh, svh, y, partials.get(), counters, k, n, nrows, ga);
}

// Small N cannot amortize preparation; large split counts exceed the ordered
// reduction's shared-memory budget. K6 qualification covers five/six K groups.
static bool exl3_warpk_shape(int bits, bool residual, int n, int ksplit) {
    return (bits == 4 && !residual && n >= 4096 && ksplit <= 40) ||
           (bits == 6 && residual && n >= 131072 && (ksplit == 5 || ksplit == 6));
}

template <int BITS, bool RESID, bool PAIR, int M = 8>
static void exl3_warpk_launch(ggml_backend_cuda_context & ctx, const uint8_t * weights, const float * x,
        const half * suh, const half * svh, float * output, int k, int n, int rows, int splits, int m,
        exl3_int8::warpk_pair pair = {}, const half * svh1 = nullptr) {
    constexpr int NACC = M * (RESID ? 2 : 1);
    const size_t bytes = size_t(splits) * (8 * NACC + NACC * rows * 32);
    const size_t pair_bytes = PAIR ? size_t(pair.splits) * (8 * NACC + NACC * pair.rows * 32) : 0;
    ggml_cuda_pool_alloc<uint8_t> prepared(ctx.pool(), bytes + pair_bytes);
    if constexpr (PAIR) pair.prepared = prepared.get() + bytes;
    const auto stream = ctx.stream();
    const int max_splits = PAIR ? std::max(splits, pair.splits) : splits;
    const int max_rows = PAIR ? std::max(rows, pair.rows) : rows;
    const int max_n = PAIR ? std::max(n, pair.n) : n;
    if constexpr (M == 16) {
        static std::once_flag attr_once[GGML_CUDA_MAX_DEVICES];
        std::call_once(attr_once[ctx.device], [&]() {
            // The K6 consumer also owns a 4.5 KiB static weight stage.
            const int cap = int(ggml_cuda_info().devices[ctx.device].smpbo) - 8192;
            ggml_cuda_set_max_dynamic_smem(exl3_int8::prepare_warpk<RESID, PAIR, M>, cap);
            if constexpr (BITS == 4) {
                ggml_cuda_set_max_dynamic_smem(exl3_int8::gemv_warpk<4, BITS, RESID, PAIR, M>, cap);
                ggml_cuda_set_max_dynamic_smem(exl3_int8::gemv_warpk<5, BITS, RESID, PAIR, M>, cap);
                ggml_cuda_set_max_dynamic_smem(exl3_int8::gemv_warpk<16, BITS, RESID, PAIR, M>, cap);
            } else {
                ggml_cuda_set_max_dynamic_smem(exl3_int8::gemv_warpk<5, BITS, RESID, PAIR, M>, cap);
                ggml_cuda_set_max_dynamic_smem(exl3_int8::gemv_warpk<6, BITS, RESID, PAIR, M>, cap);
            }
        });
    }
    exl3_int8::prepare_warpk<RESID, PAIR, M><<<dim3(1, max_splits, PAIR ? 2 : 1), M * 32, size_t(max_rows) * 16 * (NACC + 2 * M), stream>>>(
            x, suh, prepared.get(), k, rows, m, pair);
    const dim3 grid(max_n / 32, 1, PAIR ? 2 : 1);
    const size_t smem = size_t(max_splits) * M * 32 * sizeof(float);
    if constexpr (BITS == 4) {
        // Wide output projections favor fewer K warps; narrower projections
        // have more original K groups and benefit from the larger block.
        if (n >= 3 * k) {
            // Five warps divide ten original K groups evenly for wider verify
            // batches. Keep the independently measured eight-row schedule.
            if (M == 16 && splits == 10 && (!PAIR || pair.splits == 10)) {
                exl3_int8::gemv_warpk<5, BITS, RESID, PAIR, M><<<grid, 160, smem, stream>>>(weights, prepared.get(), output, k, n, rows, splits, m, pair);
            } else {
                exl3_int8::gemv_warpk<4, BITS, RESID, PAIR, M><<<grid, 128, smem, stream>>>(weights, prepared.get(), output, k, n, rows, splits, m, pair);
            }
        } else {
            if constexpr (M == 16 && !RESID) {
                // Two blocks fit by shared memory, but the unconstrained M16
                // kernel's 81-100 registers otherwise limit residency to one.
                // Drop unused partial rows when that also brings a larger
                // shared-memory projection below the two-block limit.
                const size_t live_smem = size_t(max_splits) * m * 32 * sizeof(float);
                if (smem > 48 * 1024 && live_smem <= 48 * 1024) {
                    exl3_int8::gemv_warpk_m16_compact<PAIR><<<grid, 512, live_smem, stream>>>(weights, prepared.get(), output, k, n, rows, splits, m, pair);
                } else if (smem <= 48 * 1024) {
                    exl3_int8::gemv_warpk_m16<PAIR><<<grid, 512, smem, stream>>>(weights, prepared.get(), output, k, n, rows, splits, m, pair);
                } else {
                    exl3_int8::gemv_warpk<16, BITS, RESID, PAIR, M><<<grid, 512, smem, stream>>>(weights, prepared.get(), output, k, n, rows, splits, m, pair);
                }
            } else {
                exl3_int8::gemv_warpk<16, BITS, RESID, PAIR, M><<<grid, 512, smem, stream>>>(weights, prepared.get(), output, k, n, rows, splits, m, pair);
            }
        }
    } else {
        // One useful warp per original K group avoids idle warps in the head.
        if (splits == 5) {
            exl3_int8::gemv_warpk<5, BITS, RESID, PAIR, M><<<grid, 160, smem, stream>>>(weights, prepared.get(), output, k, n, rows, splits, m, pair);
        } else if (M == 8 && m >= 7 && splits == 6 && n >= 200000) {
            // Large-vocabulary verification benefits from two K groups per
            // warp; smaller heads retain the independently measured schedule.
            exl3_int8::gemv_warpk<3, BITS, RESID, PAIR, M><<<grid, 96, smem, stream>>>(weights, prepared.get(), output, k, n, rows, splits, m, pair);
        } else {
            exl3_int8::gemv_warpk<6, BITS, RESID, PAIR, M><<<grid, 192, smem, stream>>>(weights, prepared.get(), output, k, n, rows, splits, m, pair);
        }
    }
    if constexpr (PAIR) {
        exl3_had_out_pair<<<dim3(max_n / 128, m, 2), 32, 0, stream>>>(output, svh, pair.output, svh1, n, pair.n);
    } else {
        exl3_had_out_kernel<<<dim3(n / 128, m), 32, 0, stream>>>(output, svh, n);
    }
}

// One launch = grid (n/256, ksplit, pairs); dense calls pass pairs = 1 with M tokens, the grouped
// MoE path M = 1 with one (token, expert) pair per block-z.
template <int bits, int cb, int M, bool RESID, bool GROUPED, bool GLU = false>
void exl3_gemv_int8_launch(ggml_backend_cuda_context & ctx, const uint8_t * B, const float * x, const half * suh, const half * svh,
        float * y, int k, int n, int pairs, exl3_int8::grouped_args ga, cudaStream_t stream, exl3_int8::glu_args glu = {},
        int geometry_pairs = 0) {
#if !defined(GGML_USE_HIP)
    if constexpr (cb == 2 && M == 1 && !RESID && !GROUPED && !GLU && (bits == 3 || bits == 4 || bits == 5 || bits == 6)) {
        if (pairs == 1 && exl3_narrow128_m1_launch<2 * bits>(ctx, B, x, suh, svh, y, k, n, stream)) {
            return;
        }
    }
    if constexpr (cb == 2 && M >= 2 && M <= 8 && !RESID && !GROUPED && !GLU && (bits == 4 || bits == 5 || bits == 6)) {
        if (pairs == 1 && exl3_narrow128_mt_launch<2 * bits, M>(ctx, B, x, suh, svh, y, k, n, stream)) {
            return;
        }
    }
#endif
    const auto kernel = exl3_int8::gemv_int8_kernel<bits, cb, M, RESID, GROUPED, false, exl3_int8::input_mode::inline_quantize, GLU>;
    const size_t cap = M > exl3_int8::MAX_M
        ? std::min(exl3_int8_smem_cap(ctx.device),
                size_t(ggml_cuda_info().devices[ctx.device].smpbo) - size_t(M) * exl3_int8::COLS * sizeof(float) - 4096)
        : exl3_int8_smem_cap(ctx.device);
    // function attributes are per device: opt this instantiation in once on each
    static std::once_flag attr_once[GGML_CUDA_MAX_DEVICES];
    std::call_once(attr_once[ctx.device], [&]() {
        ggml_cuda_set_max_dynamic_smem(kernel, int(cap));
    });
    const int colblocks = (n + exl3_int8::COLS - 1) / exl3_int8::COLS;
    // The kernel reserves the accumulator offset even for F16 codebooks.
    const int nacc = (RESID ? 2 : 1) * M;
    // Grouped launches size the split by pair count for occupancy; their activation scales can
    // therefore differ across batches. The fixed dense geometry does not apply to this grouped path.
    int ksplit, nrows; size_t smem;
    // Keep activation scales and partial-sum order identical to smaller batches.
    // Larger specializations are admitted only when this geometry fits their cap.
    exl3_int8_geometry(bits, nacc, M, k, colblocks, geometry_pairs ? geometry_pairs : pairs,
            exl3_int8_smem_cap(ctx.device), ksplit, nrows, smem, ggml_cuda_info().devices[ctx.device].nsm);
    if constexpr (M >= 3 && M <= 8 && exl3_int8::sm86_matrix_shape(bits, cb, M, RESID, GROUPED)) {
        if (exl3_sm86_available(ggml_cuda_info().devices[ctx.device].cc)) {
            // Byte activations, F16 transform scratch, and the head's weight ring.
            smem = size_t(nrows) * 16 * (nacc + M * 2) + exl3_int8::head_stage_bytes(bits);
        }
    }
    GGML_ASSERT(smem <= cap);
    if constexpr (cb == 2 && !GLU && !GROUPED && ((bits == 4 && !RESID && M >= 4 && M <= 8) || (bits == 6 && RESID && M >= 5 && M <= 8))) {
        if (exl3_sm86_available(ggml_cuda_info().devices[ctx.device].cc) && exl3_warpk_shape(bits, RESID, n, ksplit)) {
            exl3_warpk_launch<bits, RESID, false>(ctx, B, x, suh, svh, y, k, n, nrows, ksplit, M);
            return;
        }
    }
    ggml_cuda_pool_alloc<float> partials(ctx.pool(), size_t(ksplit) * M * pairs * n);
    int * counters = exl3_int8_counters(ctx);
    if constexpr (cb == 2 && bits == 6 && M >= 3 && M <= 8 && RESID && !GROUPED && !GLU) {
        if (exl3_sm86_available(ggml_cuda_info().devices[ctx.device].cc)) {
            const auto prepare = exl3_int8::gemv_int8_kernel<bits, cb, M, RESID, false, false, exl3_int8::input_mode::prepare>;
            const auto consume = exl3_int8::gemv_int8_kernel<bits, cb, M, RESID, false, false, exl3_int8::input_mode::consume>;
            static std::once_flag prep_attr_once[GGML_CUDA_MAX_DEVICES];
            std::call_once(prep_attr_once[ctx.device], [&]() {
                ggml_cuda_set_max_dynamic_smem(prepare, int(cap));
                ggml_cuda_set_max_dynamic_smem(consume, int(cap));
            });
            ggml_cuda_pool_alloc<uint8_t> prepared(ctx.pool(), size_t(ksplit) * (2 * nacc * sizeof(uint32_t) + nacc * nrows * 16));
            prepare<<<dim3(1, ksplit), exl3_int8::THREADS, smem, stream>>>(
                B, x, suh, svh, y, partials.get(), counters, k, n, nrows, ga, {}, prepared.get(), {}, {});
            const size_t consume_smem = size_t(nacc) * nrows * 16 + exl3_int8::head_stage_bytes(bits);
            consume<<<dim3(colblocks, ksplit), exl3_int8::THREADS, consume_smem, stream>>>(
                B, x, suh, svh, y, partials.get(), counters, k, n, nrows, ga, {}, prepared.get(), {}, {});
            return;
        }
    }
    const ggml_cuda_kernel_launch_params launch_params(dim3(colblocks, ksplit, pairs), dim3(exl3_int8::THREADS), smem, stream);
    ggml_cuda_kernel_launch(kernel, launch_params,
        B, x, suh, svh, y, partials.get(), counters, k, n, nrows, ga, exl3_int8::bundle_args{}, (uint8_t *) nullptr, glu, exl3_int8::multi_args{});
}

template <int bits, bool RESID>
void exl3_int8_run(ggml_backend_cuda_context & ctx, const float * x, const half * suh, const uint8_t * B, const half * svh,
        float * y, int m, int k, int n, cudaStream_t stream) {
    const exl3_int8::grouped_args ga {};
    switch (m) {
        case 1: exl3_gemv_int8_launch<bits, 2, 1, RESID, false>(ctx, B, x, suh, svh, y, k, n, 1, ga, stream); break;
        case 2: exl3_gemv_int8_launch<bits, 2, 2, RESID, false>(ctx, B, x, suh, svh, y, k, n, 1, ga, stream); break;
        case 3: exl3_gemv_int8_launch<bits, 2, 3, RESID, false>(ctx, B, x, suh, svh, y, k, n, 1, ga, stream); break;
        case 4: exl3_gemv_int8_launch<bits, 2, 4, RESID, false>(ctx, B, x, suh, svh, y, k, n, 1, ga, stream); break;
        case 5: exl3_gemv_int8_launch<bits, 2, 5, RESID, false>(ctx, B, x, suh, svh, y, k, n, 1, ga, stream); break;
        case 6: exl3_gemv_int8_launch<bits, 2, 6, RESID, false>(ctx, B, x, suh, svh, y, k, n, 1, ga, stream); break;
        case 7: exl3_gemv_int8_launch<bits, 2, 7, RESID, false>(ctx, B, x, suh, svh, y, k, n, 1, ga, stream); break;
        case 8: exl3_gemv_int8_launch<bits, 2, 8, RESID, false>(ctx, B, x, suh, svh, y, k, n, 1, ga, stream); break;
        default: GGML_ABORT("EXL3 int8 gemv: m = %d exceeds MAX_M", m);
    }
}

template <int K2, bool RESID>
void exl3_int8_hb_run(ggml_backend_cuda_context & ctx, const float * x, const half * suh, const uint8_t * B, const half * svh,
        float * y, int m, int k, int n, cudaStream_t stream) {
    const exl3_int8::grouped_args ga {};
    switch (m) {
        case 1: exl3_gemv_int8_hb_launch<K2, 1, RESID, false>(ctx, B, x, suh, svh, y, k, n, 1, ga, stream); break;
        case 2: exl3_gemv_int8_hb_launch<K2, 2, RESID, false>(ctx, B, x, suh, svh, y, k, n, 1, ga, stream); break;
        case 3: exl3_gemv_int8_hb_launch<K2, 3, RESID, false>(ctx, B, x, suh, svh, y, k, n, 1, ga, stream); break;
        case 4: exl3_gemv_int8_hb_launch<K2, 4, RESID, false>(ctx, B, x, suh, svh, y, k, n, 1, ga, stream); break;
        case 5: exl3_gemv_int8_hb_launch<K2, 5, RESID, false>(ctx, B, x, suh, svh, y, k, n, 1, ga, stream); break;
        case 6: exl3_gemv_int8_hb_launch<K2, 6, RESID, false>(ctx, B, x, suh, svh, y, k, n, 1, ga, stream); break;
        case 7: exl3_gemv_int8_hb_launch<K2, 7, RESID, false>(ctx, B, x, suh, svh, y, k, n, 1, ga, stream); break;
        case 8: exl3_gemv_int8_hb_launch<K2, 8, RESID, false>(ctx, B, x, suh, svh, y, k, n, 1, ga, stream); break;
        default: GGML_ABORT("EXL3 int8 hb gemv: m = %d exceeds MAX_M", m);
    }
}

// grouped MoE launch: one block-z per (token, expert slot) pair, expert ids read on the device
template <int bits, int cb>
void exl3_moe_run(ggml_backend_cuda_context & ctx, const float * x, const half * suh, const uint8_t * B, const half * svh,
        float * y, int k, int n, int pairs, exl3_int8::grouped_args ga, cudaStream_t stream) {
    // The mul1 codebook uses int8 activations in both executors. Preserve the
    // dense executor's residual policy when an expert takes the grouped path.
    if constexpr (cb == 2) {
        if (exl3_int8_resid(bits, false)) {
            exl3_gemv_int8_launch<bits, cb, 1, true, true>(ctx, B, x, suh, svh, y, k, n, pairs, ga, stream);
            return;
        }
    }
    exl3_gemv_int8_launch<bits, cb, 1, false, true>(ctx, B, x, suh, svh, y, k, n, pairs, ga, stream);
}

// grouped MoE launch for half-integer K=2.5/3.5 (K2=5/7) EXL3 mul1 stacks
template <int K2>
void exl3_moe_hb_run(ggml_backend_cuda_context & ctx, const float * x, const half * suh, const uint8_t * B, const half * svh,
        float * y, int k, int n, int pairs, exl3_int8::grouped_args ga, cudaStream_t stream) {
    if (exl3_int8_resid(K2 / 2, false)) {
        exl3_gemv_int8_hb_launch<K2, 1, true, true>(ctx, B, x, suh, svh, y, k, n, pairs, ga, stream);
    } else {
        exl3_gemv_int8_hb_launch<K2, 1, false, true>(ctx, B, x, suh, svh, y, k, n, pairs, ga, stream);
    }
}

// grouped MoE launch for mixed-K EXL3 mul1 stacks: each block-z dispatches its expert's exact K2
void exl3_moe_mix_run(ggml_backend_cuda_context & ctx, const float * x, const half * suh, const uint8_t * B, const half * svh,
        float * y, int k, int n, int pairs, exl3_int8::grouped_args ga, cudaStream_t stream) {
    if (exl3_int8_mode() == 1) {
        exl3_gemv_int8_hb_launch<0, 1, true, true, true>(ctx, B, x, suh, svh, y, k, n, pairs, ga, stream);
    } else {
        exl3_gemv_int8_hb_launch<0, 1, false, true, true>(ctx, B, x, suh, svh, y, k, n, pairs, ga, stream);
    }
}

// (token, expert) pairs the grouped gemv takes before the per-expert fallback. The grouped kernel
// reads an expert once per pair, the fallback reads each active expert once but pays a launch per
// expert (Qwen3.8-Flash-Next: ~15k launches for a 32-token prompt). Measured crossover on 4x3090
// (top-10 of 512 experts): 32-token prompts 2.2x faster grouped, 64-token 1.8x, 128-token 1.3x,
// equal near 256 tokens (2560 pairs), fallback ahead at 512. Larger prompts want a sorted-token
// tensor-core grouped GEMM instead of either.
constexpr int EXL3_MOE_PAIRS_MAX = 2048;

// Check effective byte alignment of a tensor both before allocation (planning time: walk view_offs
// against >=32B root allocation guarantee) and after allocation (runtime data pointer).
static bool exl3_ptr_aligned(const ggml_tensor * t, size_t align) {
    if (t == nullptr) {
        return false;
    }
    if (t->data != nullptr) {
        return (((uintptr_t) t->data) & (align - 1)) == 0;
    }
    size_t off = 0;
    for (const ggml_tensor * cur = t; cur != nullptr; cur = cur->view_src) {
        off += cur->view_offs;
        if (cur->view_src == nullptr && cur->data != nullptr) {
            return ((((uintptr_t) cur->data) + off) & (align - 1)) == 0;
        }
    }
    return (off & (align - 1)) == 0;
}

// MoE shapes the grouped kernel takes: F32 in/out, contiguous dst, pair count under the crossover
bool exl3_mul_mat_id_fast_shape(const ggml_tensor * dst) {
    const ggml_tensor * w = dst->src[0], * x = dst->src[1], * ids = dst->src[2];
    const ggml_tensor * svh = dst->src[3], * suh = dst->src[4];
    if (svh == nullptr || suh == nullptr) {
        return false;
    }
    const bool mixed    = ggml_cuda_is_exl3_mixed(w->type);
    const int64_t k     = mixed ? suh->ne[0] : w->ne[0];
    const int64_t n     = mixed ? svh->ne[0] : w->ne[1];
    const int64_t n_exp = mixed ? svh->ne[1] : w->ne[2];
    const int64_t pairs = ids->ne[0] * ids->ne[1];
    return k % 128 == 0 && n % 128 == 0 && n <= int64_t(EXL3_INT8_MAX_N) &&
        x->type == GGML_TYPE_F32 && x->nb[0] == sizeof(float) && dst->type == GGML_TYPE_F32 && ggml_is_contiguous(dst) &&
        ids->type == GGML_TYPE_I32 && ids->nb[0] == sizeof(int32_t) &&
        x->ne[1] > 0 && ids->ne[0] % x->ne[1] == 0 &&
        exl3_ptr_aligned(x, 16) && (x->nb[1] & 15) == 0 && (x->nb[2] & 15) == 0 &&
        exl3_ptr_aligned(dst, 16) && (dst->nb[1] & 15) == 0 &&
        pairs >= 1 && pairs <= EXL3_MOE_PAIRS_MAX && size_t(pairs) * ((n + exl3_int8::COLS - 1) / exl3_int8::COLS) <= EXL3_INT8_COUNTERS &&
        svh->type == GGML_TYPE_F16 && suh->type == GGML_TYPE_F16 &&
        svh->nb[0] == sizeof(half) && suh->nb[0] == sizeof(half) &&
        svh->ne[0] == n && svh->ne[1] == n_exp && svh->nb[1] == size_t(n) * sizeof(half) &&
        suh->ne[0] == k && suh->ne[1] == n_exp && suh->nb[1] == size_t(k) * sizeof(half) &&
        exl3_ptr_aligned(svh, 4) && exl3_ptr_aligned(suh, 4);
}

bool exl3_int8_applicable(int bits, int m, int k, int n, int cc) {
    // SM86: bounded speculative batches reuse the existing eight-row kernels
    // instead of reconstructing the entire weight matrix above eight rows.
    // Dense/head sweeps retain M<=16 for K2..4 and M<=13 for K5..8;
    // wider high-bit batches and K1 residual heads can lose to reconstruction.
    // Keep other architectures at their measured crossover.
    const int max_m = exl3_sm86_available(cc) && bits >= 2 ? (bits <= 4 ? 16 : 13) : exl3_int8::MAX_M;
    return exl3_int8_mode() != 0 && bits >= 1 && bits <= 8 && m >= 1 && m <= max_m &&
        n % 128 == 0 && k % 128 == 0 && size_t(n) <= EXL3_INT8_MAX_N;
}

bool exl3_int8_applicable_hb(int k2, int m, int k, int n, int cc) {
    const int max_m = exl3_sm86_available(cc) ? 16 : exl3_int8::MAX_M;
    return exl3_int8_mode() != 0 && (k2 == 3 || k2 == 5 || k2 == 7) && m >= 1 && m <= max_m &&
        n % 128 == 0 && k % 128 == 0 && size_t(n) <= EXL3_INT8_MAX_N;
}

} // namespace

template <int bits, bool RESID, int M>
static bool exl3_int8_bundle_launch(ggml_backend_cuda_context & ctx, ggml_tensor * a, ggml_tensor * b) {
    const auto kernel = exl3_int8::gemv_int8_kernel<bits, 2, M, RESID, false, true>;
    const int k = a->src[0]->ne[0], n0 = a->ne[0], n1 = b->ne[0];
    const int c0 = (n0 + exl3_int8::COLS - 1) / exl3_int8::COLS;
    const int c1 = (n1 + exl3_int8::COLS - 1) / exl3_int8::COLS;
    if (size_t(c0 + c1) > EXL3_INT8_COUNTERS) {
        return false;
    }
    const int nacc = (RESID ? 2 : 1) * M;
    const size_t cap = std::min(exl3_int8_smem_cap(ctx.device),
            size_t(ggml_cuda_info().devices[ctx.device].smpbo) - M * exl3_int8::COLS * sizeof(float) - 4096);
    int s0, r0, s1, r1;
    size_t sm0, sm1;
    const int nsm = ggml_cuda_info().devices[ctx.device].nsm;
    exl3_int8_geometry(bits, nacc, M, k, c0, 1, exl3_int8_smem_cap(ctx.device), s0, r0, sm0, nsm);
    exl3_int8_geometry(bits, nacc, M, k, c1, 1, exl3_int8_smem_cap(ctx.device), s1, r1, sm1, nsm);
    if constexpr (bits == 4 && !RESID && M >= 4 && M <= 8) {
        sm0 = size_t(r0) * 16 * M * 3;
        sm1 = size_t(r1) * 16 * M * 3;
    }
    if (std::max(sm0, sm1) > cap) {
        return false;
    }
    static std::once_flag attr_once[GGML_CUDA_MAX_DEVICES];
    std::call_once(attr_once[ctx.device], [&]() {
        ggml_cuda_set_max_dynamic_smem(kernel, int(cap));
    });
    ggml_cuda_pool_alloc<float> partials(ctx.pool(), size_t(M) * (size_t(s0) * n0 + size_t(s1) * n1));
    int * counters = exl3_int8_counters(ctx);
    const exl3_int8::bundle_args args {
        static_cast<const uint8_t *>(b->src[0]->data), static_cast<const half *>(b->src[3]->data),
        static_cast<const half *>(b->src[2]->data), static_cast<float *>(b->data),
        partials.get() + size_t(M) * s0 * n0, counters + c0, n1, r1, s1, c0 * s0, c1 * s1,
    };
    const ggml_cuda_kernel_launch_params launch_params(dim3(c0 * s0 + c1 * s1), dim3(exl3_int8::THREADS), std::max(sm0, sm1), ctx.stream());
    ggml_cuda_kernel_launch(kernel, launch_params,
        static_cast<const uint8_t *>(a->src[0]->data), static_cast<const float *>(a->src[1]->data),
        static_cast<const half *>(a->src[3]->data), static_cast<const half *>(a->src[2]->data),
        static_cast<float *>(a->data), partials.get(), counters, k, n0, r0, exl3_int8::grouped_args{}, args, (uint8_t *) nullptr, exl3_int8::glu_args{}, exl3_int8::multi_args{});
    return true;
}

struct exl3_stage_x_args {
    const float * src[exl3_int8::EXL3_MULTI_MAX];
    float       * dst[exl3_int8::EXL3_MULTI_MAX];
    int           n4[exl3_int8::EXL3_MULTI_MAX];
};

static __global__ void exl3_stage_x_f32_vec4(const exl3_stage_x_args a) {
    ggml_cuda_pdl_lc();
    const int v = blockIdx.x;
    const float4 * s = reinterpret_cast<const float4 *>(a.src[v]);
    float4       * d = reinterpret_cast<float4 *>(a.dst[v]);
    const int n4 = a.n4[v];
    ggml_cuda_pdl_sync();
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        d[i] = s[i];
    }
}

template <int bits, bool RESID>
static bool exl3_int8_multi_launch(ggml_backend_cuda_context & ctx, ggml_tensor * const * mms, int n_mats,
        ggml_tensor * sigmoid_dst) {
    const auto kernel = exl3_int8::gemv_int8_kernel<bits, 2, 1, RESID, false, false, exl3_int8::input_mode::inline_quantize, false, true>;
    const int k = int(mms[0]->src[0]->ne[0]);
    const int nacc = RESID ? 2 : 1;
    const size_t cap = std::min(exl3_int8_smem_cap(ctx.device),
            size_t(ggml_cuda_info().devices[ctx.device].smpbo) - exl3_int8::COLS * sizeof(float) - 4096);
    const int nsm = ggml_cuda_info().devices[ctx.device].nsm;

    bool use_narrow128 = false;
#if !defined(GGML_USE_HIP)
    if constexpr (!RESID && (bits == 3 || bits == 4 || bits == 5 || bits == 6)) {
        const int cc = ggml_cuda_info().devices[ctx.device].cc;
        if (cc >= GGML_CUDA_CC_AMPERE && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_AMPERE && (k % 128) == 0) {
            use_narrow128 = true;
            for (int p = 0; p < n_mats; ++p) {
                if ((int(mms[p]->ne[0]) % 128) != 0) {
                    use_narrow128 = false;
                    break;
                }
            }
        }
    }
#endif

    int colblocks[exl3_int8::EXL3_MULTI_MAX];
    int splits[exl3_int8::EXL3_MULTI_MAX];
    int rows[exl3_int8::EXL3_MULTI_MAX];
    size_t total_colblocks = 0;
    size_t total_partials  = 0;
    size_t max_smem        = 0;
    int    total_blocks    = 0;
    if (use_narrow128) {
        const int kslices = k / 16;
        for (int p = 0; p < n_mats; ++p) {
            colblocks[p] = int(mms[p]->ne[0]) / 128;
            total_colblocks += size_t(colblocks[p]);
        }
        const int target = exl3_narrow128_target_mult(nsm, 2 * bits) * nsm;
        int ksplit_shared = std::max(1, (target + int(total_colblocks) - 1) / int(total_colblocks));
        int nrows_shared  = std::max(8, ((kslices + ksplit_shared - 1) / ksplit_shared + 7) / 8 * 8);
        nrows_shared = std::min(nrows_shared, 256);
        ksplit_shared = (kslices + nrows_shared - 1) / nrows_shared;
        constexpr int SD = 4;
        const size_t stage_w = (bits == 4) ? 0 : size_t(4) * SD * 16 * bits;
        max_smem = (stage_w + size_t(nrows_shared) * 16) * sizeof(uint32_t);
        for (int p = 0; p < n_mats; ++p) {
            splits[p] = ksplit_shared;
            rows[p]   = nrows_shared;
            if (ksplit_shared > 1) {
                total_partials += size_t(ksplit_shared) * size_t(mms[p]->ne[0]);
            }
            total_blocks += colblocks[p] * ksplit_shared;
        }
    } else {
        for (int p = 0; p < n_mats; ++p) {
            const int np = int(mms[p]->ne[0]);
            colblocks[p] = (np + exl3_int8::COLS - 1) / exl3_int8::COLS;
            total_colblocks += size_t(colblocks[p]);
            size_t smp = 0;
            exl3_int8_geometry(bits, nacc, 1, k, colblocks[p], 1, exl3_int8_smem_cap(ctx.device), splits[p], rows[p], smp, nsm);
            max_smem = std::max(max_smem, smp);
            total_partials += size_t(splits[p]) * size_t(np);
            total_blocks += colblocks[p] * splits[p];
        }
    }
    if (total_colblocks > EXL3_INT8_COUNTERS || max_smem > cap || total_blocks <= 0) {
        return false;
    }
    static std::once_flag attr_once[GGML_CUDA_MAX_DEVICES];
    std::call_once(attr_once[ctx.device], [&]() {
        ggml_cuda_set_max_dynamic_smem(kernel, int(cap));
    });

    // If any projection output aliases an earlier slot's dead src[1] buffer (common on looped SWA
    // layers where inputs[1]/inputs[2] die after K/V), stage the aliased src[1] vectors into fresh
    // pool memory first so the single fused EXL3 multi-projection launch is race-free.
    auto ranges_overlap = [](const void * a, size_t na, const void * b, size_t nb) {
        const char * pa = static_cast<const char *>(a);
        const char * pb = static_cast<const char *>(b);
        return pa < pb + nb && pb < pa + na;
    };
    const float * staged_srcs[exl3_int8::EXL3_MULTI_MAX] = {};
    int slot_stage_idx[exl3_int8::EXL3_MULTI_MAX];
    int n_stage = 0;
    for (int p = 0; p < n_mats; ++p) {
        slot_stage_idx[p] = -1;
        const ggml_tensor * in_p = mms[p]->src[1];
        const size_t in_bytes = ggml_nbytes(in_p);
        bool aliased = false;
        for (int q = 0; q < n_mats; ++q) {
            const ggml_tensor * out_q = (q == n_mats - 1 && sigmoid_dst) ? sigmoid_dst : mms[q];
            if (ranges_overlap(out_q->data, ggml_nbytes(out_q), in_p->data, in_bytes)) {
                aliased = true;
                break;
            }
        }
        if (aliased) {
            if (((uintptr_t) in_p->data & 15) != 0 || (k % 4) != 0) {
                return false;
            }
            const float * ptr = static_cast<const float *>(in_p->data);
            int idx = -1;
            for (int s = 0; s < n_stage; ++s) {
                if (staged_srcs[s] == ptr) {
                    idx = s;
                    break;
                }
            }
            if (idx < 0) {
                idx = n_stage++;
                staged_srcs[idx] = ptr;
            }
            slot_stage_idx[p] = idx;
        }
    }

    ggml_cuda_pool_alloc<float> partials(ctx.pool(), total_partials + size_t(n_stage) * size_t(k));
    float * stage_base = partials.get() + total_partials;
    if (n_stage > 0) {
        exl3_stage_x_args sa {};
        for (int s = 0; s < n_stage; ++s) {
            sa.src[s] = staged_srcs[s];
            sa.dst[s] = stage_base + size_t(s) * size_t(k);
            sa.n4[s]  = k / 4;
        }
        const ggml_cuda_kernel_launch_params slp(dim3(n_stage), dim3(256), 0, ctx.stream());
        ggml_cuda_kernel_launch(exl3_stage_x_f32_vec4, slp, sa);
    }
    int * counters = exl3_int8_counters(ctx);

    exl3_int8::multi_args ma {};
    ma.n_proj       = n_mats;
    ma.sigmoid_last = sigmoid_dst != nullptr;
    size_t part_off = 0;
    size_t cnt_off  = 0;
    int    blk_acc  = 0;
    for (int p = 0; p < n_mats; ++p) {
        const int np = int(mms[p]->ne[0]);
        const bool is_last = (p == n_mats - 1);
        ma.weights[p]  = static_cast<const uint8_t *>(mms[p]->src[0]->data);
        ma.x[p]        = slot_stage_idx[p] >= 0
            ? (stage_base + size_t(slot_stage_idx[p]) * size_t(k))
            : static_cast<const float *>(mms[p]->src[1]->data);
        ma.suh[p]      = static_cast<const half *>(mms[p]->src[3]->data);
        ma.svh[p]      = static_cast<const half *>(mms[p]->src[2]->data);
        ma.output[p]   = static_cast<float *>((is_last && sigmoid_dst) ? sigmoid_dst->data : mms[p]->data);
        ma.partials[p] = partials.get() + part_off;
        ma.counters[p] = counters + cnt_off;
        ma.n[p]        = np;
        ma.nrows[p]    = rows[p];
        ma.ksplit[p]   = splits[p];
        blk_acc       += colblocks[p] * splits[p];
        ma.block_end[p] = blk_acc;
        part_off      += size_t(splits[p]) * size_t(np);
        cnt_off       += size_t(colblocks[p]);
    }
    for (int p = n_mats; p < exl3_int8::EXL3_MULTI_MAX; ++p) {
        ma.block_end[p] = blk_acc;
    }
    // Invalidate any live q8_cache entries whose source bytes will be overwritten by this EXL3 multi-launch
    // (including the actual redirected sigmoid destination when present).
    for (int p = 0; p < n_mats; ++p) {
        const ggml_tensor * out_p = (p == n_mats - 1 && sigmoid_dst) ? sigmoid_dst : mms[p];
        ggml_cuda_q8_cache_invalidate_range(ctx, out_p->data, ggml_cuda_tensor_span_bytes(out_p));
    }
    if (use_narrow128) {
#if !defined(GGML_USE_HIP)
        if constexpr (!RESID && (bits == 3 || bits == 4 || bits == 5 || bits == 6)) {
            if constexpr (bits != 4) {
                static bool carveout_set[GGML_CUDA_MAX_DEVICES] = {};
                if (!carveout_set[ctx.device]) {
                    carveout_set[ctx.device] = true;
                    cudaFuncSetAttribute(exl3_int8::gemv_int8_128_m1_kernel<2 * bits, 4, true>,
                        cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                }
            }
            exl3_int8::gemv_int8_128_m1_kernel<2 * bits, 4, true><<<unsigned(total_blocks), 128, max_smem, ctx.stream()>>>(
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, k, 0, 0, ma);
            CUDA_CHECK(cudaGetLastError());
            return true;
        }
#endif
    }
    const ggml_cuda_kernel_launch_params launch_params(dim3(total_blocks), dim3(exl3_int8::THREADS), max_smem, ctx.stream());
    ggml_cuda_kernel_launch(kernel, launch_params,
        (const uint8_t *) nullptr, (const float *) nullptr, (const half *) nullptr, (const half *) nullptr,
        (float *) nullptr, (float *) nullptr, (int *) nullptr, k, 0, 0,
        exl3_int8::grouped_args{}, exl3_int8::bundle_args{}, (uint8_t *) nullptr, exl3_int8::glu_args{}, ma);
    return true;
}

#if !defined(GGML_USE_HIP)
static bool exl3_int8_multi_mix56_launch(ggml_backend_cuda_context & ctx, ggml_tensor * const * mms, int n_mats,
        ggml_tensor * sigmoid_dst, const ggml_tensor * const * in_override, const float * relu_clamp,
        const ggml_cuda_exl3_nc_hc3_params * hc3 = nullptr) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (cc < GGML_CUDA_CC_AMPERE || ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_AMPERE) {
        return false;
    }
    exl3_int8::nc_hc3_args hc_args {};
    if (hc3 != nullptr) {
        if (sigmoid_dst != nullptr) {
            return false;
        }
        if (hc3->add_two ? (n_mats != 2 || mms[0]->ne[0] != mms[1]->ne[0]) : (n_mats != 1)) {
            return false;
        }
        if (!exl3_nc_hc3_build_args(ctx, int(mms[0]->ne[0]), *hc3, hc_args)) {
            return false;
        }
    }
    const size_t cap = std::min(exl3_int8_smem_cap(ctx.device),
            size_t(ggml_cuda_info().devices[ctx.device].smpbo) - exl3_int8::COLS * sizeof(float) - 4096);
    const int nsm = ggml_cuda_info().devices[ctx.device].nsm;

    int kp_arr[exl3_int8::EXL3_MULTI_MAX];
    int colblocks[exl3_int8::EXL3_MULTI_MAX];
    int splits[exl3_int8::EXL3_MULTI_MAX];
    int rows[exl3_int8::EXL3_MULTI_MAX];
    uint8_t bits_arr[exl3_int8::EXL3_MULTI_MAX];
    size_t total_colblocks = 0;
    uint64_t total_work = 0;
    bool uniform_k = true;
    for (int p = 0; p < n_mats; ++p) {
        const int kp = int(mms[p]->src[0]->ne[0]);
        const int np = int(mms[p]->ne[0]);
        if ((kp % 128) != 0 || (np % 128) != 0) {
            return false;
        }
        kp_arr[p]    = kp;
        colblocks[p] = np / 128;
        bits_arr[p]  = uint8_t(ggml_cuda_exl3_bits(mms[p]->src[0]->type));
        total_colblocks += size_t(colblocks[p]);
        total_work += uint64_t(colblocks[p]) * uint64_t(kp / 16) * uint64_t(bits_arr[p]);
        if (kp != kp_arr[0]) {
            uniform_k = false;
        }
    }
    const int target = exl3_narrow128_target_mult(nsm, 10) * nsm;
    int max_nrows = 0;
    size_t total_partials = 0;
    int total_blocks = 0;
    if (uniform_k) {
        const int kslices = kp_arr[0] / 16;
        int ksplit_shared = std::max(1, (target + int(total_colblocks) - 1) / int(total_colblocks));
        int nrows_shared  = std::max(8, ((kslices + ksplit_shared - 1) / ksplit_shared + 7) / 8 * 8);
        nrows_shared = std::min(nrows_shared, 256);
        ksplit_shared = (kslices + nrows_shared - 1) / nrows_shared;
        max_nrows = nrows_shared;
        for (int p = 0; p < n_mats; ++p) {
            splits[p] = ksplit_shared;
            rows[p]   = nrows_shared;
            if (ksplit_shared > 1) {
                total_partials += size_t(ksplit_shared) * size_t(mms[p]->ne[0]);
            }
            total_blocks += colblocks[p] * ksplit_shared;
        }
    } else {
        for (int p = 0; p < n_mats; ++p) {
            const int kslices = kp_arr[p] / 16;
            const uint64_t wp = uint64_t(colblocks[p]) * uint64_t(kslices) * uint64_t(bits_arr[p]);
            const int target_p = std::max(colblocks[p], int((uint64_t(target) * wp + total_work / 2) / total_work));
            int ks = std::max(1, (target_p + colblocks[p] - 1) / colblocks[p]);
            int nr = std::max(8, ((kslices + ks - 1) / ks + 7) / 8 * 8);
            nr = std::min(nr, 256);
            ks = (kslices + nr - 1) / nr;
            splits[p] = ks;
            rows[p]   = nr;
            max_nrows = std::max(max_nrows, nr);
            if (ks > 1) {
                total_partials += size_t(ks) * size_t(mms[p]->ne[0]);
            }
            total_blocks += colblocks[p] * ks;
        }
    }
    constexpr int SD = 4;
    const size_t max_smem = (size_t(4) * SD * 16 * 6 + size_t(max_nrows) * 16) * sizeof(uint32_t);
    if (total_colblocks > EXL3_INT8_COUNTERS || max_smem > cap || total_blocks <= 0) {
        return false;
    }

    auto ranges_overlap = [](const void * a, size_t na, const void * b, size_t nb) {
        const char * pa = static_cast<const char *>(a);
        const char * pb = static_cast<const char *>(b);
        return pa < pb + nb && pb < pa + na;
    };
    const float * staged_srcs[exl3_int8::EXL3_MULTI_MAX] = {};
    int staged_k[exl3_int8::EXL3_MULTI_MAX] = {};
    size_t staged_off[exl3_int8::EXL3_MULTI_MAX] = {};
    int slot_stage_idx[exl3_int8::EXL3_MULTI_MAX];
    int n_stage = 0;
    size_t total_stage_elems = 0;
    for (int p = 0; p < n_mats; ++p) {
        slot_stage_idx[p] = -1;
        const ggml_tensor * in_p = (in_override && in_override[p]) ? in_override[p] : mms[p]->src[1];
        const size_t in_bytes = ggml_nbytes(in_p);
        bool aliased = false;
        for (int q = 0; q < n_mats; ++q) {
            const ggml_tensor * out_q = (q == n_mats - 1 && sigmoid_dst) ? sigmoid_dst : mms[q];
            if (ranges_overlap(out_q->data, ggml_nbytes(out_q), in_p->data, in_bytes)) {
                aliased = true;
                break;
            }
        }
        if (aliased) {
            if (((uintptr_t) in_p->data & 15) != 0 || (kp_arr[p] % 4) != 0) {
                return false;
            }
            const float * ptr = static_cast<const float *>(in_p->data);
            int idx = -1;
            for (int s = 0; s < n_stage; ++s) {
                if (staged_srcs[s] == ptr && staged_k[s] == kp_arr[p]) {
                    idx = s;
                    break;
                }
            }
            if (idx < 0) {
                idx = n_stage++;
                staged_srcs[idx] = ptr;
                staged_k[idx]    = kp_arr[p];
                staged_off[idx]  = total_stage_elems;
                total_stage_elems += size_t(kp_arr[p]);
            }
            slot_stage_idx[p] = idx;
        }
    }

    ggml_cuda_pool_alloc<float> partials(ctx.pool(), total_partials + total_stage_elems);
    float * parts_ptr  = partials.get();
    float * stage_base = parts_ptr + total_partials;
    if (n_stage > 0) {
        exl3_stage_x_args sa {};
        for (int s = 0; s < n_stage; ++s) {
            sa.src[s] = staged_srcs[s];
            sa.dst[s] = stage_base + staged_off[s];
            sa.n4[s]  = staged_k[s] / 4;
        }
        const ggml_cuda_kernel_launch_params slp(dim3(n_stage), dim3(256), 0, ctx.stream());
        ggml_cuda_kernel_launch(exl3_stage_x_f32_vec4, slp, sa);
    }
    int * counters = exl3_int8_counters(ctx);

    exl3_int8::multi_args ma {};
    ma.n_proj       = n_mats;
    ma.sigmoid_last = sigmoid_dst != nullptr;
    size_t part_off = 0;
    size_t cnt_off  = 0;
    int    blk_acc  = 0;
    for (int p = 0; p < n_mats; ++p) {
        const int np = int(mms[p]->ne[0]);
        const bool is_last = (p == n_mats - 1);
        const ggml_tensor * in_p = (in_override && in_override[p]) ? in_override[p] : mms[p]->src[1];
        ma.weights[p]    = static_cast<const uint8_t *>(mms[p]->src[0]->data);
        ma.x[p]          = slot_stage_idx[p] >= 0
            ? (stage_base + staged_off[slot_stage_idx[p]])
            : static_cast<const float *>(in_p->data);
        ma.suh[p]        = static_cast<const half *>(mms[p]->src[3]->data);
        ma.svh[p]        = static_cast<const half *>(mms[p]->src[2]->data);
        ma.output[p]     = static_cast<float *>((is_last && sigmoid_dst) ? sigmoid_dst->data : mms[p]->data);
        ma.partials[p]   = parts_ptr + part_off;
        ma.counters[p]   = counters + cnt_off;
        ma.k[p]          = kp_arr[p];
        ma.n[p]          = np;
        ma.nrows[p]      = rows[p];
        ma.ksplit[p]     = splits[p];
        ma.relu_clamp[p] = relu_clamp ? relu_clamp[p] : 0.0f;
        ma.bits[p]       = bits_arr[p];
        blk_acc         += colblocks[p] * splits[p];
        ma.block_end[p]  = blk_acc;
        if (splits[p] > 1) {
            part_off += size_t(splits[p]) * size_t(np);
        }
        cnt_off += size_t(colblocks[p]);
    }
    for (int p = n_mats; p < exl3_int8::EXL3_MULTI_MAX; ++p) {
        ma.block_end[p] = blk_acc;
    }
    for (int p = 0; p < n_mats; ++p) {
        const ggml_tensor * out_p = (p == n_mats - 1 && sigmoid_dst) ? sigmoid_dst : mms[p];
        ggml_cuda_q8_cache_invalidate_range(ctx, out_p->data, ggml_cuda_tensor_span_bytes(out_p));
    }
    if (hc3 != nullptr) {
        if (hc3->streams_out != nullptr) {
            ggml_cuda_q8_cache_invalidate_range(ctx, hc3->streams_out->data, ggml_cuda_tensor_span_bytes(hc3->streams_out));
        }
        ggml_cuda_q8_cache_invalidate_range(ctx, hc3->read_dst->data, ggml_cuda_tensor_span_bytes(hc3->read_dst));
        if (hc3->read_dst2 != nullptr) {
            ggml_cuda_q8_cache_invalidate_range(ctx, hc3->read_dst2->data, ggml_cuda_tensor_span_bytes(hc3->read_dst2));
        }
        static bool carveout_hc3_set[GGML_CUDA_MAX_DEVICES] = {};
        if (!carveout_hc3_set[ctx.device]) {
            carveout_hc3_set[ctx.device] = true;
            cudaFuncSetAttribute(exl3_int8::gemv_int8_128_m1_mix56_kernel<SD, true>,
                cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        }
        exl3_int8::gemv_int8_128_m1_mix56_kernel<SD, true><<<unsigned(total_blocks), 128, max_smem, ctx.stream()>>>(kp_arr[0], ma, hc_args);
    } else {
        static bool carveout_set[GGML_CUDA_MAX_DEVICES] = {};
        if (!carveout_set[ctx.device]) {
            carveout_set[ctx.device] = true;
            cudaFuncSetAttribute(exl3_int8::gemv_int8_128_m1_mix56_kernel<SD, false>,
                cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        }
        exl3_int8::gemv_int8_128_m1_mix56_kernel<SD, false><<<unsigned(total_blocks), 128, max_smem, ctx.stream()>>>(kp_arr[0], ma);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}
#endif

#if !defined(GGML_USE_HIP)
template <int K2>
static bool exl3_int8_multi_hb_launch(ggml_backend_cuda_context & ctx, ggml_tensor * const * mms, int n_mats,
        ggml_tensor * sigmoid_dst) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const int k  = int(mms[0]->src[0]->ne[0]);
    if (cc < GGML_CUDA_CC_AMPERE || ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_AMPERE || (k % 128) != 0) {
        return false;
    }
    const size_t cap = std::min(exl3_int8_smem_cap(ctx.device),
            size_t(ggml_cuda_info().devices[ctx.device].smpbo) - exl3_int8::COLS * sizeof(float) - 4096);
    const int nsm = ggml_cuda_info().devices[ctx.device].nsm;

    int colblocks[exl3_int8::EXL3_MULTI_MAX];
    size_t total_colblocks = 0;
    for (int p = 0; p < n_mats; ++p) {
        const int np = int(mms[p]->ne[0]);
        if ((np % 128) != 0) return false;
        colblocks[p] = np / 128;
        total_colblocks += size_t(colblocks[p]);
    }
    const int kslices = k / 16;
    const int target = exl3_narrow128_target_mult(nsm, K2) * nsm;
    int ksplit_shared = std::max(1, (target + int(total_colblocks) - 1) / int(total_colblocks));
    int nrows_shared  = std::max(8, ((kslices + ksplit_shared - 1) / ksplit_shared + 7) / 8 * 8);
    nrows_shared = std::min(nrows_shared, 256);
    ksplit_shared = (kslices + nrows_shared - 1) / nrows_shared;
    constexpr int SD = 4;
    const size_t max_smem = (size_t(4) * SD * 8 * K2 + size_t(nrows_shared) * 16) * sizeof(uint32_t);
    size_t total_partials = 0;
    int total_blocks = 0;
    for (int p = 0; p < n_mats; ++p) {
        if (ksplit_shared > 1) total_partials += size_t(ksplit_shared) * size_t(mms[p]->ne[0]);
        total_blocks += colblocks[p] * ksplit_shared;
    }
    if (total_colblocks > EXL3_INT8_COUNTERS || max_smem > cap || total_blocks <= 0) return false;

    auto ranges_overlap = [](const void * a, size_t na, const void * b, size_t nb) {
        const char * pa = static_cast<const char *>(a);
        const char * pb = static_cast<const char *>(b);
        return pa < pb + nb && pb < pa + na;
    };
    const float * staged_srcs[exl3_int8::EXL3_MULTI_MAX] = {};
    int slot_stage_idx[exl3_int8::EXL3_MULTI_MAX];
    int n_stage = 0;
    for (int p = 0; p < n_mats; ++p) {
        slot_stage_idx[p] = -1;
        const ggml_tensor * in_p = mms[p]->src[1];
        const size_t in_bytes = ggml_nbytes(in_p);
        bool aliased = false;
        for (int q = 0; q < n_mats; ++q) {
            const ggml_tensor * out_q = (q == n_mats - 1 && sigmoid_dst) ? sigmoid_dst : mms[q];
            if (ranges_overlap(out_q->data, ggml_nbytes(out_q), in_p->data, in_bytes)) { aliased = true; break; }
        }
        if (aliased) {
            if (((uintptr_t) in_p->data & 15) != 0 || (k % 4) != 0) return false;
            const float * ptr = static_cast<const float *>(in_p->data);
            int idx = -1;
            for (int s = 0; s < n_stage; ++s) { if (staged_srcs[s] == ptr) { idx = s; break; } }
            if (idx < 0) { idx = n_stage++; staged_srcs[idx] = ptr; }
            slot_stage_idx[p] = idx;
        }
    }
    ggml_cuda_pool_alloc<float> partials(ctx.pool(), total_partials + size_t(n_stage) * size_t(k));
    float * stage_base = partials.get() + total_partials;
    if (n_stage > 0) {
        exl3_stage_x_args sa {};
        for (int s = 0; s < n_stage; ++s) {
            sa.src[s] = staged_srcs[s];
            sa.dst[s] = stage_base + size_t(s) * size_t(k);
            sa.n4[s]  = k / 4;
        }
        ggml_cuda_kernel_launch(exl3_stage_x_f32_vec4, ggml_cuda_kernel_launch_params(dim3(n_stage), dim3(256), 0, ctx.stream()), sa);
    }
    int * counters = exl3_int8_counters(ctx);
    exl3_int8::multi_args ma {};
    ma.n_proj = n_mats; ma.sigmoid_last = sigmoid_dst != nullptr;
    size_t part_off = 0, cnt_off = 0; int blk_acc = 0;
    for (int p = 0; p < n_mats; ++p) {
        const int np = int(mms[p]->ne[0]);
        const bool is_last = (p == n_mats - 1);
        ma.weights[p]  = static_cast<const uint8_t *>(mms[p]->src[0]->data);
        ma.x[p]        = slot_stage_idx[p] >= 0 ? (stage_base + size_t(slot_stage_idx[p]) * size_t(k))
                                                : static_cast<const float *>(mms[p]->src[1]->data);
        ma.suh[p]      = static_cast<const half *>(mms[p]->src[3]->data);
        ma.svh[p]      = static_cast<const half *>(mms[p]->src[2]->data);
        ma.output[p]   = static_cast<float *>((is_last && sigmoid_dst) ? sigmoid_dst->data : mms[p]->data);
        ma.partials[p] = partials.get() + part_off;
        ma.counters[p] = counters + cnt_off;
        ma.n[p]        = np;
        ma.nrows[p]    = nrows_shared;
        ma.ksplit[p]   = ksplit_shared;
        blk_acc       += colblocks[p] * ksplit_shared;
        ma.block_end[p] = blk_acc;
        if (ksplit_shared > 1) part_off += size_t(ksplit_shared) * size_t(np);
        cnt_off += size_t(colblocks[p]);
    }
    for (int p = n_mats; p < exl3_int8::EXL3_MULTI_MAX; ++p) ma.block_end[p] = blk_acc;
    for (int p = 0; p < n_mats; ++p) {
        const ggml_tensor * out_p = (p == n_mats - 1 && sigmoid_dst) ? sigmoid_dst : mms[p];
        ggml_cuda_q8_cache_invalidate_range(ctx, out_p->data, ggml_cuda_tensor_span_bytes(out_p));
    }
    exl3_int8::gemv_int8_128_m1_kernel<K2, SD, true><<<unsigned(total_blocks), 128, max_smem, ctx.stream()>>>(
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, k, 0, 0, ma);
    CUDA_CHECK(cudaGetLastError());
    return true;
}
#endif

#if !defined(GGML_USE_HIP)
template <int bits, int M>
static bool exl3_int8_multi_mt_launch(ggml_backend_cuda_context & ctx, ggml_tensor * const * mms, int n_mats,
        ggml_tensor * sigmoid_dst) {
    static_assert(M >= 2 && M <= 8);
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const int k  = int(mms[0]->src[0]->ne[0]);
    if (cc < GGML_CUDA_CC_AMPERE || ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_AMPERE || (k % 128) != 0) {
        return false;
    }
    const size_t cap = std::min(exl3_int8_smem_cap(ctx.device),
            size_t(ggml_cuda_info().devices[ctx.device].smpbo) - size_t(M) * 128 * sizeof(float) - 4096);
    const int nsm = ggml_cuda_info().devices[ctx.device].nsm;

    int colblocks[exl3_int8::EXL3_MULTI_MAX];
    size_t total_colblocks = 0;
    for (int p = 0; p < n_mats; ++p) {
        const int np = int(mms[p]->ne[0]);
        if ((np % 128) != 0) return false;
        colblocks[p] = np / 128;
        total_colblocks += size_t(colblocks[p]);
    }
    const int kslices = k / 16;
    const int target  = exl3_narrow128_target_mult(nsm, 2 * bits) * nsm;
    const int max_nr  = (M <= 2) ? 128 : 256;
    int ksplit_shared = std::max(1, (target + int(total_colblocks) - 1) / int(total_colblocks));
    int nrows_shared  = std::max(8, ((kslices + ksplit_shared - 1) / ksplit_shared + 7) / 8 * 8);
    nrows_shared      = std::min(nrows_shared, max_nr);
    ksplit_shared     = (kslices + nrows_shared - 1) / nrows_shared;
    constexpr int SD  = 4;
    const size_t stage_bytes = (bits == 4) ? 0 : size_t(4) * SD * 16 * bits * sizeof(uint32_t);
    const size_t as_bytes    = (M <= 2) ? (size_t(M) * nrows_shared * 16 * sizeof(uint32_t))
                                        : (size_t(M) * (size_t(nrows_shared) * 4 + 4) * sizeof(uint32_t));
    const size_t max_smem = stage_bytes + as_bytes;
    size_t total_partials = 0;
    int total_blocks = 0;
    for (int p = 0; p < n_mats; ++p) {
        if (ksplit_shared > 1) total_partials += size_t(ksplit_shared) * M * size_t(mms[p]->ne[0]);
        total_blocks += colblocks[p] * ksplit_shared;
    }
    if (total_colblocks > EXL3_INT8_COUNTERS || max_smem > cap || total_blocks <= 0) return false;

    auto ranges_overlap = [](const void * a, size_t na, const void * b, size_t nb) {
        const char * pa = static_cast<const char *>(a);
        const char * pb = static_cast<const char *>(b);
        return pa < pb + nb && pb < pa + na;
    };
    const float * staged_srcs[exl3_int8::EXL3_MULTI_MAX] = {};
    int slot_stage_idx[exl3_int8::EXL3_MULTI_MAX];
    int n_stage = 0;
    for (int p = 0; p < n_mats; ++p) {
        slot_stage_idx[p] = -1;
        const ggml_tensor * in_p = mms[p]->src[1];
        const size_t in_bytes = ggml_nbytes(in_p);
        bool aliased = false;
        for (int q = 0; q < n_mats; ++q) {
            const ggml_tensor * out_q = (q == n_mats - 1 && sigmoid_dst) ? sigmoid_dst : mms[q];
            if (ranges_overlap(out_q->data, ggml_nbytes(out_q), in_p->data, in_bytes)) { aliased = true; break; }
        }
        if (aliased) {
            if (((uintptr_t) in_p->data & 15) != 0 || ((k * M) % 4) != 0) return false;
            const float * ptr = static_cast<const float *>(in_p->data);
            int idx = -1;
            for (int s = 0; s < n_stage; ++s) { if (staged_srcs[s] == ptr) { idx = s; break; } }
            if (idx < 0) { idx = n_stage++; staged_srcs[idx] = ptr; }
            slot_stage_idx[p] = idx;
        }
    }
    const size_t x_elems = size_t(k) * M;
    ggml_cuda_pool_alloc<float> partials(ctx.pool(), total_partials + size_t(n_stage) * x_elems);
    float * stage_base = partials.get() + total_partials;
    if (n_stage > 0) {
        exl3_stage_x_args sa {};
        for (int s = 0; s < n_stage; ++s) {
            sa.src[s] = staged_srcs[s];
            sa.dst[s] = stage_base + size_t(s) * x_elems;
            sa.n4[s]  = int(x_elems / 4);
        }
        ggml_cuda_kernel_launch(exl3_stage_x_f32_vec4, ggml_cuda_kernel_launch_params(dim3(n_stage), dim3(256), 0, ctx.stream()), sa);
    }
    int * counters = exl3_int8_counters(ctx);
    exl3_int8::multi_args ma {};
    ma.n_proj = n_mats; ma.sigmoid_last = sigmoid_dst != nullptr;
    size_t part_off = 0, cnt_off = 0; int blk_acc = 0;
    for (int p = 0; p < n_mats; ++p) {
        const int np = int(mms[p]->ne[0]);
        const bool is_last = (p == n_mats - 1);
        ma.weights[p]  = static_cast<const uint8_t *>(mms[p]->src[0]->data);
        ma.x[p]        = slot_stage_idx[p] >= 0 ? (stage_base + size_t(slot_stage_idx[p]) * x_elems)
                                                : static_cast<const float *>(mms[p]->src[1]->data);
        ma.suh[p]      = static_cast<const half *>(mms[p]->src[3]->data);
        ma.svh[p]      = static_cast<const half *>(mms[p]->src[2]->data);
        ma.output[p]   = static_cast<float *>((is_last && sigmoid_dst) ? sigmoid_dst->data : mms[p]->data);
        ma.partials[p] = partials.get() + part_off;
        ma.counters[p] = counters + cnt_off;
        ma.n[p]        = np;
        ma.nrows[p]    = nrows_shared;
        ma.ksplit[p]   = ksplit_shared;
        blk_acc       += colblocks[p] * ksplit_shared;
        ma.block_end[p] = blk_acc;
        if (ksplit_shared > 1) part_off += size_t(ksplit_shared) * M * size_t(np);
        cnt_off += size_t(colblocks[p]);
    }
    for (int p = n_mats; p < exl3_int8::EXL3_MULTI_MAX; ++p) ma.block_end[p] = blk_acc;
    for (int p = 0; p < n_mats; ++p) {
        const ggml_tensor * out_p = (p == n_mats - 1 && sigmoid_dst) ? sigmoid_dst : mms[p];
        ggml_cuda_q8_cache_invalidate_range(ctx, out_p->data, ggml_cuda_tensor_span_bytes(out_p));
    }
    static bool carveout_set[GGML_CUDA_MAX_DEVICES] = {};
    if (!carveout_set[ctx.device]) {
        carveout_set[ctx.device] = true;
        cudaFuncSetAttribute(exl3_int8::gemv_int8_128_mt_kernel<2 * bits, M, SD, true>,
            cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    }
    exl3_int8::gemv_int8_128_mt_kernel<2 * bits, M, SD, true><<<unsigned(total_blocks), 128, max_smem, ctx.stream()>>>(
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, k, 0, 0, ma);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

template <int M>
static bool exl3_int8_multi_mix56_mt_launch(ggml_backend_cuda_context & ctx, ggml_tensor * const * mms, int n_mats,
        ggml_tensor * sigmoid_dst, const ggml_tensor * const * in_override, const float * relu_clamp) {
    static_assert(M >= 2 && M <= 8);
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (cc < GGML_CUDA_CC_AMPERE || ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_AMPERE) {
        return false;
    }
    const size_t cap = std::min(exl3_int8_smem_cap(ctx.device),
            size_t(ggml_cuda_info().devices[ctx.device].smpbo) - size_t(M) * 128 * sizeof(float) - 4096);
    const int nsm = ggml_cuda_info().devices[ctx.device].nsm;

    int kp_arr[exl3_int8::EXL3_MULTI_MAX];
    int colblocks[exl3_int8::EXL3_MULTI_MAX];
    int splits[exl3_int8::EXL3_MULTI_MAX];
    int rows[exl3_int8::EXL3_MULTI_MAX];
    uint8_t bits_arr[exl3_int8::EXL3_MULTI_MAX];
    size_t total_colblocks = 0;
    uint64_t total_work = 0;
    bool uniform_k = true;
    for (int p = 0; p < n_mats; ++p) {
        const int kp = int(mms[p]->src[0]->ne[0]);
        const int np = int(mms[p]->ne[0]);
        if ((kp % 128) != 0 || (np % 128) != 0) return false;
        kp_arr[p]    = kp;
        colblocks[p] = np / 128;
        bits_arr[p]  = uint8_t(ggml_cuda_exl3_bits(mms[p]->src[0]->type));
        total_colblocks += size_t(colblocks[p]);
        total_work += uint64_t(colblocks[p]) * uint64_t(kp / 16) * uint64_t(bits_arr[p]);
        if (kp != kp_arr[0]) uniform_k = false;
    }
    const int target = exl3_narrow128_target_mult(nsm, 10) * nsm;
    const int max_nr = (M <= 2) ? 128 : 256;
    int max_nrows = 0;
    size_t total_partials = 0;
    int total_blocks = 0;
    if (uniform_k) {
        const int kslices = kp_arr[0] / 16;
        int ksplit_shared = std::max(1, (target + int(total_colblocks) - 1) / int(total_colblocks));
        int nrows_shared  = std::max(8, ((kslices + ksplit_shared - 1) / ksplit_shared + 7) / 8 * 8);
        nrows_shared      = std::min(nrows_shared, max_nr);
        ksplit_shared     = (kslices + nrows_shared - 1) / nrows_shared;
        max_nrows         = nrows_shared;
        for (int p = 0; p < n_mats; ++p) {
            splits[p] = ksplit_shared;
            rows[p]   = nrows_shared;
            if (ksplit_shared > 1) total_partials += size_t(ksplit_shared) * M * size_t(mms[p]->ne[0]);
            total_blocks += colblocks[p] * ksplit_shared;
        }
    } else {
        for (int p = 0; p < n_mats; ++p) {
            const int kslices = kp_arr[p] / 16;
            const uint64_t wp = uint64_t(colblocks[p]) * uint64_t(kslices) * uint64_t(bits_arr[p]);
            const int target_p = std::max(colblocks[p], int((uint64_t(target) * wp + total_work / 2) / total_work));
            int ks = std::max(1, (target_p + colblocks[p] - 1) / colblocks[p]);
            int nr = std::max(8, ((kslices + ks - 1) / ks + 7) / 8 * 8);
            nr = std::min(nr, max_nr);
            ks = (kslices + nr - 1) / nr;
            splits[p] = ks;
            rows[p]   = nr;
            max_nrows = std::max(max_nrows, nr);
            if (ks > 1) total_partials += size_t(ks) * M * size_t(mms[p]->ne[0]);
            total_blocks += colblocks[p] * ks;
        }
    }
    constexpr int SD = 4;
    const size_t as_bytes = (M <= 2) ? (size_t(M) * max_nrows * 16 * sizeof(uint32_t))
                                     : (size_t(M) * (size_t(max_nrows) * 4 + 4) * sizeof(uint32_t));
    const size_t max_smem = size_t(4) * SD * 16 * 6 * sizeof(uint32_t) + as_bytes;
    if (total_colblocks > EXL3_INT8_COUNTERS || max_smem > cap || total_blocks <= 0) return false;

    auto ranges_overlap = [](const void * a, size_t na, const void * b, size_t nb) {
        const char * pa = static_cast<const char *>(a);
        const char * pb = static_cast<const char *>(b);
        return pa < pb + nb && pb < pa + na;
    };
    const float * staged_srcs[exl3_int8::EXL3_MULTI_MAX] = {};
    int staged_elems[exl3_int8::EXL3_MULTI_MAX] = {};
    size_t staged_off[exl3_int8::EXL3_MULTI_MAX] = {};
    int slot_stage_idx[exl3_int8::EXL3_MULTI_MAX];
    int n_stage = 0;
    size_t total_stage_elems = 0;
    for (int p = 0; p < n_mats; ++p) {
        slot_stage_idx[p] = -1;
        const ggml_tensor * in_p = (in_override && in_override[p]) ? in_override[p] : mms[p]->src[1];
        const size_t in_bytes = ggml_nbytes(in_p);
        bool aliased = false;
        for (int q = 0; q < n_mats; ++q) {
            const ggml_tensor * out_q = (q == n_mats - 1 && sigmoid_dst) ? sigmoid_dst : mms[q];
            if (ranges_overlap(out_q->data, ggml_nbytes(out_q), in_p->data, in_bytes)) { aliased = true; break; }
        }
        if (aliased) {
            const int ne = kp_arr[p] * M;
            if (((uintptr_t) in_p->data & 15) != 0 || (ne % 4) != 0) return false;
            const float * ptr = static_cast<const float *>(in_p->data);
            int idx = -1;
            for (int s = 0; s < n_stage; ++s) { if (staged_srcs[s] == ptr && staged_elems[s] == ne) { idx = s; break; } }
            if (idx < 0) {
                idx = n_stage++;
                staged_srcs[idx]  = ptr;
                staged_elems[idx] = ne;
                staged_off[idx]   = total_stage_elems;
                total_stage_elems += size_t(ne);
            }
            slot_stage_idx[p] = idx;
        }
    }
    ggml_cuda_pool_alloc<float> partials(ctx.pool(), total_partials + total_stage_elems);
    float * parts_ptr  = partials.get();
    float * stage_base = parts_ptr + total_partials;
    if (n_stage > 0) {
        exl3_stage_x_args sa {};
        for (int s = 0; s < n_stage; ++s) {
            sa.src[s] = staged_srcs[s];
            sa.dst[s] = stage_base + staged_off[s];
            sa.n4[s]  = staged_elems[s] / 4;
        }
        ggml_cuda_kernel_launch(exl3_stage_x_f32_vec4, ggml_cuda_kernel_launch_params(dim3(n_stage), dim3(256), 0, ctx.stream()), sa);
    }
    int * counters = exl3_int8_counters(ctx);
    exl3_int8::multi_args ma {};
    ma.n_proj = n_mats; ma.sigmoid_last = sigmoid_dst != nullptr;
    size_t part_off = 0, cnt_off = 0; int blk_acc = 0;
    for (int p = 0; p < n_mats; ++p) {
        const int np = int(mms[p]->ne[0]);
        const bool is_last = (p == n_mats - 1);
        const ggml_tensor * in_p = (in_override && in_override[p]) ? in_override[p] : mms[p]->src[1];
        ma.weights[p]    = static_cast<const uint8_t *>(mms[p]->src[0]->data);
        ma.x[p]          = slot_stage_idx[p] >= 0 ? (stage_base + staged_off[slot_stage_idx[p]])
                                                  : static_cast<const float *>(in_p->data);
        ma.suh[p]        = static_cast<const half *>(mms[p]->src[3]->data);
        ma.svh[p]        = static_cast<const half *>(mms[p]->src[2]->data);
        ma.output[p]     = static_cast<float *>((is_last && sigmoid_dst) ? sigmoid_dst->data : mms[p]->data);
        ma.partials[p]   = parts_ptr + part_off;
        ma.counters[p]   = counters + cnt_off;
        ma.k[p]          = kp_arr[p];
        ma.n[p]          = np;
        ma.nrows[p]      = rows[p];
        ma.ksplit[p]     = splits[p];
        ma.relu_clamp[p] = relu_clamp ? relu_clamp[p] : 0.0f;
        ma.bits[p]       = bits_arr[p];
        blk_acc         += colblocks[p] * splits[p];
        ma.block_end[p]  = blk_acc;
        if (splits[p] > 1) part_off += size_t(splits[p]) * M * size_t(np);
        cnt_off += size_t(colblocks[p]);
    }
    for (int p = n_mats; p < exl3_int8::EXL3_MULTI_MAX; ++p) ma.block_end[p] = blk_acc;
    for (int p = 0; p < n_mats; ++p) {
        const ggml_tensor * out_p = (p == n_mats - 1 && sigmoid_dst) ? sigmoid_dst : mms[p];
        ggml_cuda_q8_cache_invalidate_range(ctx, out_p->data, ggml_cuda_tensor_span_bytes(out_p));
    }
    static bool carveout_set[GGML_CUDA_MAX_DEVICES] = {};
    if (!carveout_set[ctx.device]) {
        carveout_set[ctx.device] = true;
        cudaFuncSetAttribute(exl3_int8::gemv_int8_128_mt_mix56_kernel<M, SD>,
            cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    }
    exl3_int8::gemv_int8_128_mt_mix56_kernel<M, SD><<<unsigned(total_blocks), 128, max_smem, ctx.stream()>>>(kp_arr[0], ma);
    CUDA_CHECK(cudaGetLastError());
    return true;
}
#endif

bool ggml_cuda_exl3_multi(ggml_backend_cuda_context & ctx, ggml_tensor * const * mms, int n_mats,
        ggml_tensor * sigmoid_dst, const ggml_tensor * const * in_override, const float * relu_clamp,
        const ggml_cuda_exl3_nc_hc3_params * hc3) {
    bool has_relu_clamp = false;
    if (relu_clamp != nullptr) {
        for (int p = 0; p < n_mats; ++p) {
            if (relu_clamp[p] > 0.0f) { has_relu_clamp = true; break; }
        }
    }
    if (n_mats < ((has_relu_clamp || hc3 != nullptr) ? 1 : 2) || n_mats > GGML_CUDA_EXL3_MULTI_MAX || exl3_int8_mode() == 0) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE) {
        return false;
    }
    const int M = int(mms[0]->ne[1]);
    if (M < 1 || M > 4 || (M > 1 && hc3 != nullptr)) {
        return false;
    }
    const ggml_type ref_type = mms[0]->src[0]->type;
    if (!ggml_cuda_is_exl3(ref_type) || ggml_cuda_exl3_codebook(ref_type) != 2) {
        return false;
    }
    const int ref_k2   = ggml_cuda_exl3_half_bits(ref_type);
    const bool ref_hb  = (ref_k2 & 1) != 0;
    const int ref_bits = ref_k2 / 2;
    const int k        = int(mms[0]->src[0]->ne[0]);
    bool uniform_type  = true;
    bool uniform_k     = true;
    bool all_56        = !ref_hb && (ref_bits == 5 || ref_bits == 6);
    for (int p = 0; p < n_mats; ++p) {
        const ggml_tensor * mm = mms[p];
        if (!mm || mm->ne[1] != M || !ggml_cuda_is_exl3(mm->src[0]->type) ||
                ggml_cuda_exl3_codebook(mm->src[0]->type) != 2 ||
                !ggml_cuda_exl3_supports_mul_mat(mm) ||
                !mm->src[2] || !mm->src[3] ||
                mm->ne[0] > 32768 ||
                !ggml_cuda_tensor_is_immutable_weights(mm->src[0]) ||
                strcmp(mm->src[0]->name, "output.weight") == 0) {
            return false;
        }
        const int kp = int(mm->src[0]->ne[0]);
        if (kp != k) {
            uniform_k = false;
        }
        const int k2p = ggml_cuda_exl3_half_bits(mm->src[0]->type);
        const bool hbp = (k2p & 1) != 0;
        const int bp = k2p / 2;
        if (mm->src[0]->type != ref_type) {
            uniform_type = false;
        }
        if (hbp || (bp != 5 && bp != 6)) {
            all_56 = false;
        }
        if (hbp ? !exl3_int8_applicable_hb(k2p, M, kp, int(mm->ne[0]), cc)
                : !exl3_int8_applicable(bp, M, kp, int(mm->ne[0]), cc)) {
            return false;
        }
        const ggml_tensor * in_p  = (in_override && in_override[p]) ? in_override[p] : mm->src[1];
        const ggml_tensor * out_p = (p == n_mats - 1 && sigmoid_dst) ? sigmoid_dst : mm;
        if (p == n_mats - 1 && sigmoid_dst &&
                (sigmoid_dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(sigmoid_dst) ||
                 ggml_nelements(sigmoid_dst) != ggml_nelements(mm))) {
            return false;
        }
        if (!in_p || in_p->type != GGML_TYPE_F32 || !ggml_is_contiguous(in_p) ||
                ggml_nelements(in_p) != int64_t(kp) * M ||
                ((uintptr_t) in_p->data & 15) != 0 || ((uintptr_t) out_p->data & 15) != 0 ||
                mm->src[2]->type != GGML_TYPE_F16 || mm->src[3]->type != GGML_TYPE_F16 ||
                mm->src[2]->nb[0] != sizeof(half) || mm->src[3]->nb[0] != sizeof(half) ||
                mm->src[2]->ne[0] != mm->ne[0] || mm->src[3]->ne[0] != kp ||
                ((uintptr_t) mm->src[2]->data & 3) != 0 || ((uintptr_t) mm->src[3]->data & 3) != 0) {
            return false;
        }
    }
    if (M > 1) {
#if !defined(GGML_USE_HIP)
        if (!uniform_type || !uniform_k || has_relu_clamp) {
            static const bool mix_en = [] {
                const char * e = std::getenv("GGML_CUDA_EXL3_MULTI_MIX");
                return e == nullptr || std::atoi(e) != 0;
            }();
            if (mix_en && all_56 && !exl3_int8_resid(5, false) && !exl3_int8_resid(6, false)) {
                switch (M) {
                    case 2: return exl3_int8_multi_mix56_mt_launch<2>(ctx, mms, n_mats, sigmoid_dst, in_override, relu_clamp);
                    case 3: return exl3_int8_multi_mix56_mt_launch<3>(ctx, mms, n_mats, sigmoid_dst, in_override, relu_clamp);
                    case 4: return exl3_int8_multi_mix56_mt_launch<4>(ctx, mms, n_mats, sigmoid_dst, in_override, relu_clamp);
                    case 5: return exl3_int8_multi_mix56_mt_launch<5>(ctx, mms, n_mats, sigmoid_dst, in_override, relu_clamp);
                    case 6: return exl3_int8_multi_mix56_mt_launch<6>(ctx, mms, n_mats, sigmoid_dst, in_override, relu_clamp);
                    case 7: return exl3_int8_multi_mix56_mt_launch<7>(ctx, mms, n_mats, sigmoid_dst, in_override, relu_clamp);
                    case 8: return exl3_int8_multi_mix56_mt_launch<8>(ctx, mms, n_mats, sigmoid_dst, in_override, relu_clamp);
                    default: return false;
                }
            }
            return false;
        }
        if (!ref_hb && !exl3_int8_resid(ref_bits, false) && (ref_bits == 4 || ref_bits == 5 || ref_bits == 6)) {
            if (ref_bits == 4) {
                switch (M) {
                    case 2: return exl3_int8_multi_mt_launch<4, 2>(ctx, mms, n_mats, sigmoid_dst);
                    case 3: return exl3_int8_multi_mt_launch<4, 3>(ctx, mms, n_mats, sigmoid_dst);
                    case 4: return exl3_int8_multi_mt_launch<4, 4>(ctx, mms, n_mats, sigmoid_dst);
                    case 5: return exl3_int8_multi_mt_launch<4, 5>(ctx, mms, n_mats, sigmoid_dst);
                    case 6: return exl3_int8_multi_mt_launch<4, 6>(ctx, mms, n_mats, sigmoid_dst);
                    case 7: return exl3_int8_multi_mt_launch<4, 7>(ctx, mms, n_mats, sigmoid_dst);
                    case 8: return exl3_int8_multi_mt_launch<4, 8>(ctx, mms, n_mats, sigmoid_dst);
                    default: return false;
                }
            }
            if (ref_bits == 5) {
                switch (M) {
                    case 2: return exl3_int8_multi_mt_launch<5, 2>(ctx, mms, n_mats, sigmoid_dst);
                    case 3: return exl3_int8_multi_mt_launch<5, 3>(ctx, mms, n_mats, sigmoid_dst);
                    case 4: return exl3_int8_multi_mt_launch<5, 4>(ctx, mms, n_mats, sigmoid_dst);
                    case 5: return exl3_int8_multi_mt_launch<5, 5>(ctx, mms, n_mats, sigmoid_dst);
                    case 6: return exl3_int8_multi_mt_launch<5, 6>(ctx, mms, n_mats, sigmoid_dst);
                    case 7: return exl3_int8_multi_mt_launch<5, 7>(ctx, mms, n_mats, sigmoid_dst);
                    case 8: return exl3_int8_multi_mt_launch<5, 8>(ctx, mms, n_mats, sigmoid_dst);
                    default: return false;
                }
            }
            switch (M) {
                case 2: return exl3_int8_multi_mt_launch<6, 2>(ctx, mms, n_mats, sigmoid_dst);
                case 3: return exl3_int8_multi_mt_launch<6, 3>(ctx, mms, n_mats, sigmoid_dst);
                case 4: return exl3_int8_multi_mt_launch<6, 4>(ctx, mms, n_mats, sigmoid_dst);
                case 5: return exl3_int8_multi_mt_launch<6, 5>(ctx, mms, n_mats, sigmoid_dst);
                case 6: return exl3_int8_multi_mt_launch<6, 6>(ctx, mms, n_mats, sigmoid_dst);
                case 7: return exl3_int8_multi_mt_launch<6, 7>(ctx, mms, n_mats, sigmoid_dst);
                case 8: return exl3_int8_multi_mt_launch<6, 8>(ctx, mms, n_mats, sigmoid_dst);
                default: return false;
            }
        }
#endif
        return false;
    }
    if (!uniform_type || !uniform_k || has_relu_clamp || hc3 != nullptr) {
#if !defined(GGML_USE_HIP)
        static const bool mix_en = [] {
            const char * e = std::getenv("GGML_CUDA_EXL3_MULTI_MIX");
            return e == nullptr || std::atoi(e) != 0;
        }();
        if (mix_en && all_56 && !exl3_int8_resid(5, false) && !exl3_int8_resid(6, false)) {
            return exl3_int8_multi_mix56_launch(ctx, mms, n_mats, sigmoid_dst, in_override, relu_clamp, hc3);
        }
#endif
        return false;
    }
    if (ref_hb) {
#if !defined(GGML_USE_HIP)
        if (!exl3_int8_resid(ref_bits, false)) {
            if (ref_k2 == 3) return exl3_int8_multi_hb_launch<3>(ctx, mms, n_mats, sigmoid_dst);
            if (ref_k2 == 5) return exl3_int8_multi_hb_launch<5>(ctx, mms, n_mats, sigmoid_dst);
            if (ref_k2 == 7) return exl3_int8_multi_hb_launch<7>(ctx, mms, n_mats, sigmoid_dst);
        }
#endif
        return false;
    }
    const int bits = ref_bits;
    const bool resid = exl3_int8_resid(bits, false);
    if (resid) {
        switch (bits) {
#define EXL3_MULTI_R_CASE(K) case K: return exl3_int8_multi_launch<K, true>(ctx, mms, n_mats, sigmoid_dst);
            EXL3_MULTI_R_CASE(6) EXL3_MULTI_R_CASE(7) EXL3_MULTI_R_CASE(8)
#undef EXL3_MULTI_R_CASE
            default: return false;
        }
    } else {
        switch (bits) {
#define EXL3_MULTI_CASE(K) case K: return exl3_int8_multi_launch<K, false>(ctx, mms, n_mats, sigmoid_dst);
            EXL3_MULTI_CASE(2) EXL3_MULTI_CASE(3) EXL3_MULTI_CASE(4) EXL3_MULTI_CASE(5) EXL3_MULTI_CASE(6)
#undef EXL3_MULTI_CASE
            default: return false;
        }
    }
}

bool ggml_cuda_exl3_mul_mat_hc_post(ggml_backend_cuda_context & ctx, const ggml_tensor * mm,
        const ggml_tensor * hc_res, const ggml_tensor * hc_inj, float hc_inj_scale, ggml_tensor * hc_dst) {
#if defined(GGML_USE_HIP)
    GGML_UNUSED_VARS(ctx, mm, hc_res, hc_inj, hc_inj_scale, hc_dst);
    return false;
#else
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (exl3_int8_mode() == 0 || !GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE ||
            ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_AMPERE ||
            mm == nullptr || hc_res == nullptr || hc_inj == nullptr || hc_dst == nullptr ||
            mm->ne[1] != 1 || mm->ne[2] != 1 || mm->ne[3] != 1 ||
            !ggml_cuda_exl3_supports_mul_mat(mm) || mm->src[2] == nullptr || mm->src[3] == nullptr) {
        return false;
    }
    const ggml_tensor * src0 = mm->src[0];
    const ggml_tensor * src1 = mm->src[1];
    const int k2 = ggml_cuda_exl3_half_bits(src0->type);
    const int bits = k2 / 2;
    const int cb = ggml_cuda_exl3_codebook(src0->type);
    if ((k2 & 1) != 0 || cb != 2 || (bits != 5 && bits != 6) ||
            exl3_int8_resid(bits, strcmp(src0->name, "output.weight") == 0)) {
        return false;
    }
    const int k = int(src0->ne[0]);
    const int n = int(src0->ne[1]);
    if ((k % 128) != 0 || (n % 128) != 0 || n / 128 > int(EXL3_INT8_COUNTERS) ||
            src1->type != GGML_TYPE_F32 || !ggml_is_contiguous(src1) || ggml_nelements(src1) != k ||
            mm->src[2]->type != GGML_TYPE_F16 || mm->src[3]->type != GGML_TYPE_F16 ||
            mm->src[2]->nb[0] != sizeof(half) || mm->src[3]->nb[0] != sizeof(half) ||
            mm->src[2]->ne[0] != n || mm->src[3]->ne[0] != k ||
            hc_res->type != GGML_TYPE_F32 || hc_inj->type != GGML_TYPE_F32 || hc_dst->type != GGML_TYPE_F32 ||
            hc_res->ne[0] != n || hc_res->ne[1] != 4 || hc_res->ne[2] != 1 || hc_res->ne[3] != 1 ||
            hc_dst->ne[0] != n || hc_dst->ne[1] != 4 || hc_dst->ne[2] != 1 || hc_dst->ne[3] != 1 ||
            hc_inj->ne[0] != 4 || (hc_inj->nb[0] % sizeof(float)) != 0 ||
            !ggml_is_contiguous(hc_res) || !ggml_is_contiguous(hc_dst) ||
            (((uintptr_t(src1->data) | uintptr_t(hc_res->data) | uintptr_t(hc_dst->data)) & 15) != 0) ||
            (((uintptr_t(mm->src[2]->data) | uintptr_t(mm->src[3]->data)) & 3) != 0)) {
        return false;
    }
    const int nsm       = ggml_cuda_info().devices[ctx.device].nsm;
    const int colblocks = n / 128;
    const int kslices   = k / 16;
    const int target    = 6 * nsm;
    int ksplit = std::max(1, (target + colblocks - 1) / colblocks);
    int nrows  = std::max(8, ((kslices + ksplit - 1) / ksplit + 7) / 8 * 8);
    nrows = std::min(nrows, 256);
    ksplit = (kslices + nrows - 1) / nrows;
    constexpr int SD = 4;
    const size_t smem = (size_t(4) * SD * 16 * bits + size_t(nrows) * 16) * sizeof(uint32_t);
    cudaStream_t stream = ctx.stream();
    float * parts = nullptr;
    ggml_cuda_pool_alloc<float> partials(ctx.pool());
    if (ksplit > 1) {
        partials.alloc(size_t(ksplit) * n);
        parts = partials.get();
    }
    const float * x = static_cast<const float *>(src1->data);
    int * counters = exl3_int8_counters(ctx);
    const exl3_int8::hc_post_args hp {
        static_cast<const float *>(hc_res->data),
        static_cast<const float *>(hc_inj->data),
        static_cast<float *>(hc_dst->data),
        int64_t(hc_inj->nb[0] / sizeof(float)),
        hc_inj_scale,
    };
    const uint8_t * B   = static_cast<const uint8_t *>(src0->data);
    const half    * suh = static_cast<const half *>(mm->src[3]->data);
    const half    * svh = static_cast<const half *>(mm->src[2]->data);
    if (bits == 5) {
        exl3_int8::gemv_int8_128_m1_kernel<10, SD, false, true><<<dim3(colblocks, ksplit, 1), 128, smem, stream>>>(
            B, x, suh, svh, nullptr, parts, counters, k, n, nrows, {}, hp);
    } else {
        exl3_int8::gemv_int8_128_m1_kernel<12, SD, false, true><<<dim3(colblocks, ksplit, 1), 128, smem, stream>>>(
            B, x, suh, svh, nullptr, parts, counters, k, n, nrows, {}, hp);
    }
    CUDA_CHECK(cudaGetLastError());
    ggml_cuda_q8_cache_invalidate_range(ctx, hc_dst->data, ggml_cuda_tensor_span_bytes(hc_dst));
    return true;
#endif
}

bool ggml_cuda_exl3_mul_mat_nc_hc3(ggml_backend_cuda_context & ctx, const ggml_tensor * mm,
        const ggml_cuda_exl3_nc_hc3_params & hc3) {
#if defined(GGML_USE_HIP)
    GGML_UNUSED_VARS(ctx, mm, hc3);
    return false;
#else
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (exl3_int8_mode() == 0 || !GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE ||
            ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_AMPERE ||
            mm == nullptr || hc3.add_two ||
            mm->ne[1] != 1 || mm->ne[2] != 1 || mm->ne[3] != 1 ||
            !ggml_cuda_exl3_supports_mul_mat(mm) || mm->src[2] == nullptr || mm->src[3] == nullptr) {
        return false;
    }
    const ggml_tensor * src0 = mm->src[0];
    const ggml_tensor * src1 = mm->src[1];
    const int k2   = ggml_cuda_exl3_half_bits(src0->type);
    const int bits = k2 / 2;
    const int cb   = ggml_cuda_exl3_codebook(src0->type);
    if ((k2 & 1) != 0 || cb != 2 || (bits != 4 && bits != 5 && bits != 6) ||
            exl3_int8_resid(bits, strcmp(src0->name, "output.weight") == 0)) {
        return false;
    }
    const int k = int(src0->ne[0]);
    const int n = int(src0->ne[1]);
    if ((k % 128) != 0 || (n % 128) != 0 || n / 128 > int(EXL3_INT8_COUNTERS) ||
            src1->type != GGML_TYPE_F32 || !ggml_is_contiguous(src1) || ggml_nelements(src1) != k ||
            mm->src[2]->type != GGML_TYPE_F16 || mm->src[3]->type != GGML_TYPE_F16 ||
            mm->src[2]->nb[0] != sizeof(half) || mm->src[3]->nb[0] != sizeof(half) ||
            mm->src[2]->ne[0] != n || mm->src[3]->ne[0] != k ||
            ((uintptr_t) src1->data & 15) != 0 ||
            (((uintptr_t(mm->src[2]->data) | uintptr_t(mm->src[3]->data)) & 3) != 0)) {
        return false;
    }
    exl3_int8::nc_hc3_args hc_args {};
    if (!exl3_nc_hc3_build_args(ctx, n, hc3, hc_args)) {
        return false;
    }
    const int nsm       = ggml_cuda_info().devices[ctx.device].nsm;
    const int colblocks = n / 128;
    const int kslices   = k / 16;
    const int target    = exl3_narrow128_target_mult(nsm, 10) * nsm;
    int ksplit = std::max(1, (target + colblocks - 1) / colblocks);
    int nrows  = std::max(8, ((kslices + ksplit - 1) / ksplit + 7) / 8 * 8);
    nrows = std::min(nrows, 256);
    ksplit = (kslices + nrows - 1) / nrows;
    constexpr int SD = 4;
    const size_t stage_w = (bits == 4) ? 0 : size_t(4) * SD * 16 * bits;
    const size_t smem = (stage_w + size_t(nrows) * 16) * sizeof(uint32_t);
    const size_t cap = std::min(exl3_int8_smem_cap(ctx.device),
            size_t(ggml_cuda_info().devices[ctx.device].smpbo) - exl3_int8::COLS * sizeof(float) - 4096);
    if (smem > cap) {
        return false;
    }
    cudaStream_t stream = ctx.stream();
    float * parts = nullptr;
    ggml_cuda_pool_alloc<float> partials(ctx.pool());
    if (ksplit > 1) {
        partials.alloc(size_t(ksplit) * n);
        parts = partials.get();
    }
    const uint8_t * B   = static_cast<const uint8_t *>(src0->data);
    const float   * x   = static_cast<const float *>(src1->data);
    const half    * suh = static_cast<const half *>(mm->src[3]->data);
    const half    * svh = static_cast<const half *>(mm->src[2]->data);
    int * counters = exl3_int8_counters(ctx);
    if (bits == 4) {
        exl3_int8::gemv_int8_128_m1_kernel<8, SD, false, false, true><<<dim3(colblocks, ksplit, 1), 128, smem, stream>>>(
            B, x, suh, svh, nullptr, parts, counters, k, n, nrows, {}, {}, hc_args);
    } else if (bits == 5) {
        static bool carveout5[GGML_CUDA_MAX_DEVICES] = {};
        if (!carveout5[ctx.device]) {
            carveout5[ctx.device] = true;
            cudaFuncSetAttribute(exl3_int8::gemv_int8_128_m1_kernel<10, SD, false, false, true>,
                cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        }
        exl3_int8::gemv_int8_128_m1_kernel<10, SD, false, false, true><<<dim3(colblocks, ksplit, 1), 128, smem, stream>>>(
            B, x, suh, svh, nullptr, parts, counters, k, n, nrows, {}, {}, hc_args);
    } else {
        static bool carveout6[GGML_CUDA_MAX_DEVICES] = {};
        if (!carveout6[ctx.device]) {
            carveout6[ctx.device] = true;
            cudaFuncSetAttribute(exl3_int8::gemv_int8_128_m1_kernel<12, SD, false, false, true>,
                cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        }
        exl3_int8::gemv_int8_128_m1_kernel<12, SD, false, false, true><<<dim3(colblocks, ksplit, 1), 128, smem, stream>>>(
            B, x, suh, svh, nullptr, parts, counters, k, n, nrows, {}, {}, hc_args);
    }
    CUDA_CHECK(cudaGetLastError());
    if (hc3.streams_out != nullptr) {
        ggml_cuda_q8_cache_invalidate_range(ctx, hc3.streams_out->data, ggml_cuda_tensor_span_bytes(hc3.streams_out));
    }
    ggml_cuda_q8_cache_invalidate_range(ctx, hc3.read_dst->data, ggml_cuda_tensor_span_bytes(hc3.read_dst));
    if (hc3.read_dst2 != nullptr) {
        ggml_cuda_q8_cache_invalidate_range(ctx, hc3.read_dst2->data, ggml_cuda_tensor_span_bytes(hc3.read_dst2));
    }
    return true;
#endif
}

bool ggml_cuda_exl3_bundle(ggml_backend_cuda_context & ctx, ggml_tensor * a, ggml_tensor * b) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const bool sm86 = exl3_sm86_available(cc);
    const bool t1_ampere_plus = GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_AMPERE && a->ne[1] == 1;
    // Each source keeps its own signs; concatenating these weights into an ordinary projection is not equivalent.
    if ((!sm86 && !t1_ampere_plus) ||
            exl3_int8_mode() == 0 || exl3_int8_mode() == 1 ||
            a->src[1] != b->src[1] || a->src[0]->type != b->src[0]->type ||
            !ggml_cuda_exl3_supports_mul_mat(a) || !ggml_cuda_exl3_supports_mul_mat(b) ||
            !a->src[2] || !a->src[3] || !b->src[2] || !b->src[3] ||
            a->src[2]->type != GGML_TYPE_F16 || a->src[3]->type != GGML_TYPE_F16 ||
            b->src[2]->type != GGML_TYPE_F16 || b->src[3]->type != GGML_TYPE_F16 ||
            a->src[2]->nb[0] != sizeof(half) || a->src[3]->nb[0] != sizeof(half) ||
            b->src[2]->nb[0] != sizeof(half) || b->src[3]->nb[0] != sizeof(half) ||
            a->src[2]->ne[0] != a->ne[0] || a->src[3]->ne[0] != a->src[0]->ne[0] ||
            b->src[2]->ne[0] != b->ne[0] || b->src[3]->ne[0] != b->src[0]->ne[0] ||
            (((uintptr_t) a->src[1]->data | (uintptr_t) a->data | (uintptr_t) b->data) & 15) != 0 ||
            (((uintptr_t) a->src[2]->data | (uintptr_t) a->src[3]->data |
              (uintptr_t) b->src[2]->data | (uintptr_t) b->src[3]->data) & 3) != 0 ||
            a->ne[0] > 32768 || b->ne[0] > 32768 ||
            strcmp(a->src[0]->name, "output.weight") == 0 || strcmp(b->src[0]->name, "output.weight") == 0) {
        return false;
    }
    const bool is_k4 = a->src[0]->type == ggml_exl3_type(4, 2);
    const bool is_k8 = a->src[0]->type == ggml_exl3_type(8, 2);
    if (!is_k4 && !(t1_ampere_plus && is_k8)) {
        return false;
    }
    if (is_k8) {
        return exl3_int8_resid(8, false)
            ? exl3_int8_bundle_launch<8, true, 1>(ctx, a, b)
            : exl3_int8_bundle_launch<8, false, 1>(ctx, a, b);
    }
    const int m = a->ne[1], k = a->src[0]->ne[0], n = a->ne[0], n1 = b->ne[0];
    if (sm86 && ((m >= 4 && m <= 8) || m == 13) && n >= 4096 && n1 >= 4096 &&
            (n >= 3 * k) == (n1 >= 3 * k)) {
        // Keep each projection's original quantization slices and input signs.
        int splits, rows, splits1, rows1; size_t smem;
        const int nsm = ggml_cuda_info().devices[ctx.device].nsm;
        exl3_int8_geometry(4, 8, 8, k, (n + 255) / 256, 1, exl3_int8_smem_cap(ctx.device), splits, rows, smem, nsm);
        exl3_int8_geometry(4, 8, 8, k, (n1 + 255) / 256, 1, exl3_int8_smem_cap(ctx.device), splits1, rows1, smem, nsm);
        if (exl3_warpk_shape(4, false, n, splits) && exl3_warpk_shape(4, false, n1, splits1)) {
            exl3_int8::warpk_pair pair {
                static_cast<const uint8_t *>(b->src[0]->data), static_cast<const half *>(b->src[3]->data),
                nullptr, static_cast<float *>(b->data), n1, rows1, splits1,
            };
            if (m == 13) {
                exl3_warpk_launch<4, false, true, 16>(ctx, static_cast<const uint8_t *>(a->src[0]->data),
                        static_cast<const float *>(a->src[1]->data),
                        static_cast<const half *>(a->src[3]->data), static_cast<const half *>(a->src[2]->data),
                        static_cast<float *>(a->data), k, n, rows, splits, m, pair,
                        static_cast<const half *>(b->src[2]->data));
                return true;
            }
            // Smaller adaptive widths use the padded eight-row executor.
            for (int row = 0; row < m; row += 8) {
                pair.output = static_cast<float *>(b->data) + size_t(row) * n1;
                exl3_warpk_launch<4, false, true>(ctx, static_cast<const uint8_t *>(a->src[0]->data),
                        static_cast<const float *>(a->src[1]->data) + size_t(row) * k,
                        static_cast<const half *>(a->src[3]->data), static_cast<const half *>(a->src[2]->data),
                        static_cast<float *>(a->data) + size_t(row) * n, k, n, rows, splits,
                        std::min(8, m - row), pair, static_cast<const half *>(b->src[2]->data));
            }
            return true;
        }
    }
    // Preserve the measured scalar fallback outside the matrix executor's shapes.
    if (m == 13 && n == n1) return false;
    switch (a->ne[1]) {
        case 1:  return exl3_int8_bundle_launch<4, false, 1>(ctx, a, b);
        case 4:  return sm86 ? exl3_int8_bundle_launch<4, false, 4>(ctx, a, b) : false;
        case 7:  return sm86 ? exl3_int8_bundle_launch<4, false, 7>(ctx, a, b) : false;
        case 13: return sm86 ? exl3_int8_bundle_launch<4, false, 13>(ctx, a, b) : false;
        default: return false;
    }
}

void ggml_cuda_exl3_prepare_capture(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph) {
    if (cgraph == nullptr) {
        return;
    }
    bool has_exl3 = false;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        if ((node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID) &&
                node->src[0] != nullptr && ggml_cuda_is_exl3(node->src[0]->type)) {
            has_exl3 = true;
            break;
        }
    }
    if (!has_exl3) {
        return;
    }
    ggml_moe_cpu_share_exl3_prepare_capture(cgraph);
    int max_stream = 0;
    for (const auto & kv : ctx.stream_context().concurrent_events) {
        if (kv.second.is_valid()) {
            max_stream = std::max(max_stream, kv.second.n_streams);
        }
    }
    max_stream = std::min(max_stream, GGML_CUDA_MAX_STREAMS - 1);
    const int saved_stream_no = ctx.curr_stream_no;
    for (int s = 0; s <= max_stream; ++s) {
        const bool needed_init = ctx.exl3_int8_counter_storage[s] == nullptr || !ctx.exl3_int8_counter_init[s];
        if (!needed_init) {
            continue;
        }
        ctx.curr_stream_no = s;
        (void) exl3_int8_counters(ctx);
        if (s > 0) {
            // Order newly initialized sibling counter resets before capture begins on stream 0:
            // an in-graph fork/join orders graph nodes only, not external work queued prior to capture.
            CUDA_CHECK(cudaStreamSynchronize(ctx.stream(ctx.device, s)));
        }
    }
    ctx.curr_stream_no = saved_stream_no;
}

int ggml_cuda_exl3_int8_max_m(int device, int bits) {
    if (exl3_int8_mode() == 0 || bits < 1 || bits > 8) {
        return 0;
    }
    const int cc = ggml_cuda_info().devices[device].cc;
    return exl3_sm86_available(cc) && bits >= 2 ? (bits <= 4 ? 16 : 13) : exl3_int8::MAX_M;
}

bool ggml_cuda_exl3_supports_mul_mat(const ggml_tensor * dst) {
    const ggml_tensor * w   = dst->src[0];
    const ggml_tensor * x   = dst->src[1];
    const ggml_tensor * svh = dst->src[2];
    const ggml_tensor * suh = dst->src[3];
    // The loader probes buffer-type support with a bare MUL_MAT (no scale sources); the real
    // graph always carries svh/suh, which the executor asserts.
    return w != nullptr && x != nullptr &&
        ggml_cuda_is_exl3(w->type) && !ggml_cuda_is_exl3_mixed(w->type) && w->ne[0] % 128 == 0 && w->ne[1] % 128 == 0 &&
        w->ne[2] == 1 && w->ne[3] == 1 &&
        x->type == GGML_TYPE_F32 && ggml_is_contiguous(x) && x->ne[0] == w->ne[0] &&
        x->ne[2] == 1 && x->ne[3] == 1 &&
        dst->type == GGML_TYPE_F32 && ggml_is_contiguous(dst) &&
        ((svh == nullptr && suh == nullptr) ||
         (svh != nullptr && suh != nullptr &&
          svh->type == GGML_TYPE_F16 && ggml_is_contiguous(svh) && ggml_nelements(svh) == w->ne[1] &&
          suh->type == GGML_TYPE_F16 && ggml_is_contiguous(suh) && ggml_nelements(suh) == w->ne[0]));
}

void ggml_cuda_exl3_reconstruct_rows(const ggml_tensor * src0, int64_t n0, int64_t n1, half * dst, cudaStream_t stream) {
    const int k2 = ggml_cuda_exl3_half_bits(src0->type);
    const int cb = ggml_cuda_exl3_codebook(src0->type);
    EXL3_DISPATCH_HB(exl3_reconstruct_launch, k2, cb, static_cast<const uint8_t *>(src0->data), dst,
        int(src0->ne[0]), int(n0), int(n1), stream);
}

bool ggml_cuda_exl3_supports_mul_mat_batched(const ggml_tensor * dst) {
    const ggml_tensor * w = dst->src[0];
    const ggml_tensor * x = dst->src[1];
    if (w == nullptr || x == nullptr || w->ne[2] == 1) {
        return ggml_cuda_exl3_supports_mul_mat(dst);
    }
    const ggml_tensor * svh = dst->src[2];
    const ggml_tensor * suh = dst->src[3];
    const int64_t planes = w->ne[2];
    // weight planes matched to src1/dst planes; svh [n, planes], suh [k, planes]
    return ggml_cuda_is_exl3(w->type) && w->ne[0] % 128 == 0 && w->ne[1] % 128 == 0 && w->ne[3] == 1 &&
        x->type == GGML_TYPE_F32 && ggml_is_contiguous(x) && x->ne[0] == w->ne[0] && x->ne[2] == planes && x->ne[3] == 1 &&
        dst->type == GGML_TYPE_F32 && ggml_is_contiguous(dst) && dst->ne[2] == planes &&
        ((svh == nullptr && suh == nullptr) ||
         (svh != nullptr && suh != nullptr &&
          svh->type == GGML_TYPE_F16 && ggml_is_contiguous(svh) && ggml_nelements(svh) == w->ne[1]*planes &&
          suh->type == GGML_TYPE_F16 && ggml_is_contiguous(suh) && ggml_nelements(suh) == w->ne[0]*planes));
}

bool ggml_cuda_exl3_supports_mul_mat_id(const ggml_tensor * dst, bool allow_bare_probe) {
    const ggml_tensor * w   = dst != nullptr ? dst->src[0] : nullptr;
    const ggml_tensor * x   = dst != nullptr ? dst->src[1] : nullptr;
    const ggml_tensor * ids = dst != nullptr ? dst->src[2] : nullptr;
    const ggml_tensor * svh = dst != nullptr ? dst->src[3] : nullptr;
    const ggml_tensor * suh = dst != nullptr ? dst->src[4] : nullptr;
    if (w == nullptr || x == nullptr || !ggml_cuda_is_exl3(w->type)) {
        return false;
    }
    if (ggml_cuda_is_exl3_mixed(w->type)) {
        if (x->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
                x->ne[3] != 1 || dst->ne[3] != 1 ||
                x->ne[0] <= 0 || x->ne[0] % 128 != 0 ||
                dst->ne[0] <= 0 || dst->ne[0] % 128 != 0) {
            return false;
        }
        if (ids != nullptr && ids->type != GGML_TYPE_I32) {
            return false;
        }
        if (svh == nullptr && suh == nullptr) {
            return allow_bare_probe;
        }
        if (svh == nullptr || suh == nullptr) {
            return false;
        }
        return svh->type == GGML_TYPE_F16 && suh->type == GGML_TYPE_F16 &&
            svh->nb[0] == sizeof(half) && suh->nb[0] == sizeof(half) &&
            svh->ne[0] == dst->ne[0] && svh->ne[1] > 0 && svh->ne[2] == 1 && svh->ne[3] == 1 &&
            suh->ne[0] == x->ne[0] && suh->ne[1] == svh->ne[1] && suh->ne[2] == 1 && suh->ne[3] == 1 &&
            svh->nb[1] >= size_t(dst->ne[0]) * sizeof(half) && (svh->nb[1] % sizeof(half)) == 0 &&
            suh->nb[1] >= size_t(x->ne[0]) * sizeof(half) && (suh->nb[1] % sizeof(half)) == 0;
    }
    if (w->ne[0] <= 0 || w->ne[1] <= 0 || w->ne[2] <= 0 || w->ne[3] != 1 ||
            w->ne[0] % 128 != 0 || w->ne[1] % 128 != 0 ||
            x->type != GGML_TYPE_F32 || x->ne[0] != w->ne[0] || x->ne[3] != 1 ||
            dst->type != GGML_TYPE_F32 || dst->ne[0] != w->ne[1] || dst->ne[3] != 1) {
        return false;
    }
    // Dense ids->nb[0] == sizeof(int32_t) is checked by fast-path kernels; sorted fallback reads both ID strides.
    if (ids != nullptr && ids->type != GGML_TYPE_I32) {
        return false;
    }
    if (svh == nullptr && suh == nullptr) {
        return allow_bare_probe;
    }
    if (svh == nullptr || suh == nullptr) {
        return false;
    }
    return svh->type == GGML_TYPE_F16 && suh->type == GGML_TYPE_F16 &&
        svh->nb[0] == sizeof(half) && suh->nb[0] == sizeof(half) &&
        svh->ne[0] == w->ne[1] && svh->ne[1] == w->ne[2] && svh->ne[2] == 1 && svh->ne[3] == 1 &&
        suh->ne[0] == w->ne[0] && suh->ne[1] == w->ne[2] && suh->ne[2] == 1 && suh->ne[3] == 1 &&
        svh->nb[1] >= size_t(w->ne[1]) * sizeof(half) && (svh->nb[1] % sizeof(half)) == 0 &&
        suh->nb[1] >= size_t(w->ne[0]) * sizeof(half) && (suh->nb[1] % sizeof(half)) == 0;
}

static void exl3_mul_mat_plane(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

// one plane per block-z of a grouped launch, at the K-split a single plane would use
template <int bits, int cb>
static void exl3_planes_run(ggml_backend_cuda_context & ctx, const float * x, const half * suh, const uint8_t * B, const half * svh,
        float * y, int k, int n, int planes, exl3_int8::grouped_args ga, cudaStream_t stream) {
    if constexpr (cb == 2) {
        if (exl3_int8_resid(bits, false)) {
            exl3_gemv_int8_launch<bits, cb, 1, true, true>(ctx, B, x, suh, svh, y, k, n, planes, ga, stream, {}, 1);
        } else {
            exl3_gemv_int8_launch<bits, cb, 1, false, true>(ctx, B, x, suh, svh, y, k, n, planes, ga, stream, {}, 1);
        }
    }
}

void ggml_cuda_mul_mat_exl3(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    if (src0->ne[2] == 1) {
        exl3_mul_mat_plane(ctx, src0, src1, dst);
        return;
    }
    GGML_ASSERT(ggml_cuda_exl3_supports_mul_mat_batched(dst));
    if (dst->src[2] == nullptr || dst->src[3] == nullptr) {
        GGML_ABORT("EXL3 MUL_MAT on '%s' is missing its svh/suh sources", src0->name);
    }
    // Single-row decode runs every plane in one launch.
    static const bool planes_one_launch = [] {
        const char * e = getenv("GGML_EXL3_PLANES");
        return e == nullptr || atoi(e) != 0;
    }();
    const int bits = ggml_cuda_exl3_bits(src0->type);
    const int cb   = ggml_cuda_exl3_codebook(src0->type);
    const int k = int(src0->ne[0]), n = int(src0->ne[1]), planes = int(src0->ne[2]);
    // Unaligned views need the per-plane staging below; the head uses its own precision policy.
    if (planes_one_launch && cb == 2 && (ggml_cuda_exl3_half_bits(src0->type) & 1) == 0 &&
            src1->ne[1] == 1 && src0->ne[2] <= 65535 &&
            exl3_ptr_aligned(src1, 16) && exl3_ptr_aligned(dst, 16) &&
            exl3_ptr_aligned(dst->src[2], 4) && exl3_ptr_aligned(dst->src[3], 4) &&
            strcmp(src0->name, "output.weight") != 0 &&
            exl3_int8_applicable(bits, 1, k, n, ggml_cuda_info().devices[ctx.device].cc) &&
            size_t(planes) * ((n + exl3_int8::COLS - 1) / exl3_int8::COLS) <= EXL3_INT8_COUNTERS) {
        exl3_int8::grouped_args ga = {};
        ga.n_expert_used = planes;
        ga.ne11          = planes;
        ga.x_nb1         = src1->nb[2] / sizeof(float);
        ga.expert_stride = src0->nb[2];
        EXL3_DISPATCH_CB(exl3_planes_run, bits, 2, ctx, static_cast<const float *>(src1->data),
            static_cast<const half *>(dst->src[3]->data), static_cast<const uint8_t *>(src0->data),
            static_cast<const half *>(dst->src[2]->data), static_cast<float *>(dst->data), k, n, planes, ga, ctx.stream());
        return;
    }
    // batched MUL_MAT: one 2-D product per weight plane, as the MUL_MAT_ID fallback slices experts
    for (int64_t i2 = 0; i2 < src0->ne[2]; ++i2) {
        ggml_tensor w = *src0, x = *src1, y = *dst, svh = *dst->src[2], suh = *dst->src[3];
        w.ne[2] = x.ne[2] = y.ne[2] = 1;
        w.data = (char *) src0->data + i2*src0->nb[2];
        x.data = (char *) src1->data + i2*src1->nb[2];
        y.data = (char *) dst->data  + i2*dst->nb[2];
        svh.ne[0] = src0->ne[1]; svh.ne[1] = svh.ne[2] = svh.ne[3] = 1;
        svh.nb[1] = svh.nb[2] = svh.nb[3] = svh.ne[0]*svh.nb[0];
        svh.data = (char *) dst->src[2]->data + i2*svh.nb[1];
        suh.ne[0] = src0->ne[0]; suh.ne[1] = suh.ne[2] = suh.ne[3] = 1;
        suh.nb[1] = suh.nb[2] = suh.nb[3] = suh.ne[0]*suh.nb[0];
        suh.data = (char *) dst->src[3]->data + i2*suh.nb[1];
        y.src[0] = &w; y.src[1] = &x; y.src[2] = &svh; y.src[3] = &suh;
        exl3_mul_mat_plane(ctx, &w, &x, &y);
    }
}

#if !defined(GGML_USE_HIP)
// Whether exl3_mul_mat_plane runs a K4 mul1 product of m FP16-activation rows on the tiled GEMM.
static bool exl3_tile_gemm_applicable(int cc, int m, int n, int k) {
    return (exl3_sm86_available(cc) && m >= 17) ||
        ggml_cuda_exl3_turing_gemm_supported(cc, ggml_cuda_highest_compiled_arch(cc), m, n, k);
}
#endif

#if !defined(GGML_USE_HIP)
// Above m = 128, reconstructing once + full-rate FP16-accumulate cuBLAS beats the
// inline-dequant FP32-accumulate tiled GEMM.
constexpr int    EXL3_TILE_GEMM_MAX_M    = 128;
constexpr int    EXL3_IGEMM_MIN_M        = 65;
constexpr size_t EXL3_RECON_CHUNK_BYTES  = size_t(128) << 20;

static bool exl3_igemm_prefill_allowed(const ggml_backend_cuda_context & ctx, const ggml_tensor * src0, int m) {
    static const bool enabled = []() {
        const char * env = std::getenv("GGML_CUDA_EXL3_INT8_PREFILL");
        return env == nullptr || std::atoi(env) != 0;
    }();
    if (!enabled || m < EXL3_IGEMM_MIN_M) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE || ggml_cuda_highest_compiled_arch(cc) < 800) {
        return false;
    }
    const int cb = ggml_cuda_exl3_codebook(src0->type);
    const int k2 = ggml_cuda_exl3_half_bits(src0->type);
    // Exact affine INT8 reconstruction applies to mul1 codebook with K <= 5 (1..5 bpw, incl. half-int).
    if (cb != 2 || k2 < 2 || k2 > 10 || (src0->ne[0] % 128) != 0 || (src0->ne[1] % 128) != 0) {
        return false;
    }
    // INT8 prefill accumulates in exact INT32 (unlike 10-bit FP16-acc), so ssm_* and
    // ffn_down_shexp retain PPL parity while gaining ~14% prefill throughput on hybrid MoE models.
    if (strcmp(src0->name, "output.weight") == 0) {
        return false;
    }
    return true;
}

static void exl3_prefill_int8_igemm(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0,
        const int8_t * xq, const half * svh, const float * row_scales,
        float * y, int k, int n, int m, cudaStream_t stream) {
    constexpr size_t chunk_bytes = size_t(96) << 20;
    const int64_t max_rows = std::max<int64_t>(128, int64_t(chunk_bytes / size_t(k)) / 128 * 128);
    const int64_t n_chunks = (int64_t(n) + max_rows - 1) / max_rows;
    const int rows_per_chunk = int(std::min<int64_t>(n, ((int64_t(n) + n_chunks - 1) / n_chunks + 127) / 128 * 128));
    ggml_cuda_pool_alloc<int8_t> wq(ctx.pool(), size_t(rows_per_chunk) * k);
    const uint8_t * weights = static_cast<const uint8_t *>(src0->data);
    const int k2 = ggml_cuda_exl3_half_bits(src0->type);
    for (int row0 = 0; row0 < n; row0 += rows_per_chunk) {
        const int rows = std::min(rows_per_chunk, n - row0);
        exl3_igemm::reconstruct_int8_rows(weights, k2, k, row0, rows, wq.get(), stream);
        exl3_igemm::launch_igemm_had_f32(ctx.device, xq, wq.get(), y, row_scales, svh, m, rows, k, row0, n, stream);
    }
}

static bool exl3_fp16_acc_allowed(const ggml_backend_cuda_context & ctx, const ggml_tensor * src0, int m) {
    static const bool enabled = []() {
        const char * env = std::getenv("GGML_CUDA_EXL3_FP16_ACC");
        return env == nullptr || std::atoi(env) != 0;
    }();
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!enabled || m < 17 || !GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_TURING) {
        return false;
    }
    // Keep LM head logits, recurrent SSM/GDN state projections, and MoE shared-expert down
    // projections on FP32 accumulate: they are small FLOPs but sensitive to 10-bit accumulation.
    if (strcmp(src0->name, "output.weight") == 0 ||
            strstr(src0->name, "ssm_") != nullptr ||
            strstr(src0->name, "ffn_down_shexp") != nullptr) {
        return false;
    }
    return true;
}

static void exl3_prefill_fp16_cublas(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0,
        const half * xh, const half * svh, const float * row_scales,
        float * y, int k, int n, int m, cudaStream_t stream) {
    const size_t row_bytes_max = std::max<size_t>(size_t(k), size_t(m)) * sizeof(half);
    const int64_t max_rows = std::max<int64_t>(128, int64_t(EXL3_RECON_CHUNK_BYTES / row_bytes_max) / 128 * 128);
    const int64_t n_chunks = (int64_t(n) + max_rows - 1) / max_rows;
    const int rows_per_chunk = int(std::min<int64_t>(n, ((int64_t(n) + n_chunks - 1) / n_chunks + 127) / 128 * 128));
    ggml_cuda_pool_alloc<half> w(ctx.pool(), size_t(rows_per_chunk) * k);
    ggml_cuda_pool_alloc<half> yh(ctx.pool(), size_t(rows_per_chunk) * m);
    CUBLAS_CHECK(cublasSetStream(ctx.cublas_handle(), stream));
    const half alpha_h = __float2half(1.0f);
    const half beta_h  = __float2half(0.0f);
    for (int row0 = 0; row0 < n; row0 += rows_per_chunk) {
        const int rows = std::min(rows_per_chunk, n - row0);
        ggml_cuda_exl3_reconstruct_rows(src0, row0, row0 + rows, w.get(), stream);
        CUBLAS_CHECK(cublasGemmEx(ctx.cublas_handle(), CUBLAS_OP_T, CUBLAS_OP_N, rows, m, k,
            &alpha_h, w.get(), CUDA_R_16F, k, xh, CUDA_R_16F, k,
            &beta_h, yh.get(), CUDA_R_16F, rows, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        exl3_had_out_f16_to_f32_chunk_kernel<<<dim3(rows / 128, (m + 3) / 4), 128, 0, stream>>>(
            yh.get(), svh, row_scales, y, rows, row0, n, m);
    }
}
#endif

static void exl3_mul_mat_plane(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(ggml_cuda_exl3_supports_mul_mat(dst));
    if (dst->src[2] == nullptr || dst->src[3] == nullptr) {
        GGML_ABORT("EXL3 MUL_MAT on '%s' is missing its svh/suh sources", src0->name);
    }
    const int k = int(src0->ne[0]);
    const int n = int(src0->ne[1]);
    const int m = int(src1->ne[1]);
    cudaStream_t stream = ctx.stream();
    // EXL3 kernels issue 16B float4 loads/stores on src1/dst and 4B half2 loads on svh/suh.
    // If a legal contiguous view is misaligned, stage through pool scratch so fallback stays safe.
    const bool align_x   = (((uintptr_t) src1->data) & 15) != 0;
    const bool align_y   = (((uintptr_t) dst->data)  & 15) != 0;
    const bool align_svh = (((uintptr_t) dst->src[2]->data) & 3) != 0;
    const bool align_suh = (((uintptr_t) dst->src[3]->data) & 3) != 0;
    if (align_x || align_y || align_svh || align_suh) {
        ggml_tensor x_st = *src1, y_st = *dst, svh_st = *dst->src[2], suh_st = *dst->src[3];
        ggml_cuda_pool_alloc<float> x_buf(ctx.pool()), y_buf(ctx.pool());
        ggml_cuda_pool_alloc<half>  svh_buf(ctx.pool()), suh_buf(ctx.pool());
        if (align_x) {
            x_buf.alloc(size_t(m) * size_t(k));
            CUDA_CHECK(cudaMemcpyAsync(x_buf.get(), src1->data, size_t(m) * size_t(k) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            x_st.data = x_buf.get();
            y_st.src[1] = &x_st;
        }
        if (align_y) {
            y_buf.alloc(size_t(m) * size_t(n));
            y_st.data = y_buf.get();
        }
        if (align_svh) {
            svh_buf.alloc(size_t(n));
            CUDA_CHECK(cudaMemcpyAsync(svh_buf.get(), dst->src[2]->data, size_t(n) * sizeof(half), cudaMemcpyDeviceToDevice, stream));
            svh_st.data = svh_buf.get();
            y_st.src[2] = &svh_st;
        }
        if (align_suh) {
            suh_buf.alloc(size_t(k));
            CUDA_CHECK(cudaMemcpyAsync(suh_buf.get(), dst->src[3]->data, size_t(k) * sizeof(half), cudaMemcpyDeviceToDevice, stream));
            suh_st.data = suh_buf.get();
            y_st.src[3] = &suh_st;
        }
        exl3_mul_mat_plane(ctx, src0, &x_st, &y_st);
        if (align_y) {
            CUDA_CHECK(cudaMemcpyAsync(dst->data, y_buf.get(), size_t(m) * size_t(n) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        }
        return;
    }
    const int k2        = ggml_cuda_exl3_half_bits(src0->type);
    const bool half_int = (k2 & 1) != 0;
    const int bits      = k2 / 2;
    const int cb        = ggml_cuda_exl3_codebook(src0->type);
    const half * suh = static_cast<const half *>(dst->src[3]->data);
    const half * svh = static_cast<const half *>(dst->src[2]->data);
    float * y = static_cast<float *>(dst->data);

#if !defined(GGML_USE_HIP)
    // Keep one head arithmetic policy across single-row decode and verification.
    // Explicit INT8 modes retain their original executors; this is the default
    // SM86 policy, not a drafting-only switch or an expanded-weight cache.
    if (exl3_int8_mode() == -1 && exl3_sm86_available(ggml_cuda_info().devices[ctx.device].cc) && bits == 6 && cb == 2 &&
            m >= 1 && m <= 13 && k % 128 == 0 && n >= 131072 && n % 128 == 0 &&
            strcmp(src0->name, "output.weight") == 0) {
        ggml_cuda_pool_alloc<half> transformed(ctx.pool(), size_t(m) * k);
        exl3_had_in_kernel<<<dim3(k / 128, m), 32, 0, stream>>>(
            static_cast<const float *>(src1->data), suh, transformed.get(), k);
        const auto * weights = static_cast<const uint8_t *>(src0->data);
        if (m <= 8) {
            exl3_head::project<1><<<n / 32, 512, 0, stream>>>(transformed.get(), weights, y, m, k, n);
        } else {
            exl3_head::project<2><<<n / 32, 512, 0, stream>>>(transformed.get(), weights, y, m, k, n);
        }
        exl3_had_out_kernel<<<dim3(n / 128, m), 32, 0, stream>>>(y, svh, n);
        return;
    }
#endif

    // the int8 path relies on the mul1 codebook being affine in the byte sum
    if (half_int && cb == 2 && exl3_int8_applicable_hb(k2, m, k, n, ggml_cuda_info().devices[ctx.device].cc)) {
        const uint8_t * B = static_cast<const uint8_t *>(src0->data);
        const float * x = static_cast<const float *>(src1->data);
        const bool resid = exl3_int8_resid(bits, strcmp(src0->name, "output.weight") == 0);
        for (int row = 0; row < m; row += exl3_int8::MAX_M) {
            const int rows = std::min(exl3_int8::MAX_M, m - row);
            const float * x_rows = x + size_t(row) * k;
            float * y_rows = y + size_t(row) * n;
            if (k2 == 3) {
                resid ? exl3_int8_hb_run<3, true>(ctx, x_rows, suh, B, svh, y_rows, rows, k, n, stream)
                      : exl3_int8_hb_run<3, false>(ctx, x_rows, suh, B, svh, y_rows, rows, k, n, stream);
            } else if (k2 == 5) {
                resid ? exl3_int8_hb_run<5, true>(ctx, x_rows, suh, B, svh, y_rows, rows, k, n, stream)
                      : exl3_int8_hb_run<5, false>(ctx, x_rows, suh, B, svh, y_rows, rows, k, n, stream);
            } else {
                resid ? exl3_int8_hb_run<7, true>(ctx, x_rows, suh, B, svh, y_rows, rows, k, n, stream)
                      : exl3_int8_hb_run<7, false>(ctx, x_rows, suh, B, svh, y_rows, rows, k, n, stream);
            }
        }
        return;
    }
    if (!half_int && cb == 2 && exl3_int8_applicable(bits, m, k, n, ggml_cuda_info().devices[ctx.device].cc)) {
        // int8 activation path: fused input transform, per-slice quantization, fused output transform
        const uint8_t * B = static_cast<const uint8_t *>(src0->data);
        const float * x = static_cast<const float *>(src1->data);
        const bool resid = exl3_int8_resid(bits, strcmp(src0->name, "output.weight") == 0);
        const int nsm = ggml_cuda_info().devices[ctx.device].nsm;
        if (exl3_sm86_available(ggml_cuda_info().devices[ctx.device].cc) && m == 13 && bits == 6 && resid) {
            int splits, rows; size_t smem;
            exl3_int8_geometry(bits, 16, 8, k, (n + 255) / 256, 1,
                    exl3_int8_smem_cap(ctx.device), splits, rows, smem, nsm);
            if (exl3_warpk_shape(bits, resid, n, splits)) {
                exl3_warpk_launch<6, true, false, 16>(ctx, B, x, suh, svh, y, k, n, rows, splits, m);
                return;
            }
        }
        if (exl3_sm86_available(ggml_cuda_info().devices[ctx.device].cc) && bits == 4 &&
                m == 13 && n <= 32768 && !resid) {
            const size_t cap = std::min(exl3_int8_smem_cap(ctx.device),
                    size_t(ggml_cuda_info().devices[ctx.device].smpbo) - 13 * exl3_int8::COLS * sizeof(float) - 4096);
            int ksplit, nrows; size_t smem;
            exl3_int8_geometry(bits, 13, 13, k, (n + exl3_int8::COLS - 1) / exl3_int8::COLS,
                    1, exl3_int8_smem_cap(ctx.device), ksplit, nrows, smem, nsm);
            if (exl3_warpk_shape(bits, resid, n, ksplit)) {
                exl3_warpk_launch<4, false, false, 16>(ctx, B, x, suh, svh, y, k, n, nrows, ksplit, m);
                return;
            }
            if (smem <= cap) {
                exl3_gemv_int8_launch<4, 2, 13, false, false>(
                        ctx, B, x, suh, svh, y, k, n, 1, {}, stream);
                return;
            }
        }
        for (int row = 0; row < m; row += exl3_int8::MAX_M) {
            const int rows = std::min(exl3_int8::MAX_M, m - row);
            const float * x_rows = x + size_t(row) * k;
            float * y_rows = y + size_t(row) * n;
            switch (bits) {
#define EXL3_INT8_CASE(K) case K: resid ? exl3_int8_run<K, true>(ctx, x_rows, suh, B, svh, y_rows, rows, k, n, stream) \
                                       : exl3_int8_run<K, false>(ctx, x_rows, suh, B, svh, y_rows, rows, k, n, stream); break;
                EXL3_INT8_CASE(1) EXL3_INT8_CASE(2) EXL3_INT8_CASE(3) EXL3_INT8_CASE(4)
                EXL3_INT8_CASE(5) EXL3_INT8_CASE(6) EXL3_INT8_CASE(7) EXL3_INT8_CASE(8)
#undef EXL3_INT8_CASE
                default: GGML_ABORT("EXL3 int8 path: unsupported bit width %d", bits);
            }
        }
        return;
    }

#if !defined(GGML_USE_HIP)
    if (exl3_igemm_prefill_allowed(ctx, src0, m)) {
        ggml_cuda_pool_alloc<int8_t> xq(ctx.pool(), size_t(m) * k);
        ggml_cuda_pool_alloc<float> row_scales(ctx.pool(), size_t(m));
        exl3_igemm::launch_had_in_quant_int8<false>(
            ctx, static_cast<const float *>(src1->data), nullptr, suh, xq.get(), row_scales.get(), k, m, stream);
        exl3_prefill_int8_igemm(ctx, src0, xq.get(), svh, row_scales.get(), y, k, n, m, stream);
        return;
    }
    const bool will_use_tile_gemm = !half_int && bits == 4 && cb == 2 && m <= EXL3_TILE_GEMM_MAX_M &&
            exl3_tile_gemm_applicable(ggml_cuda_info().devices[ctx.device].cc, m, n, k);
    const bool will_use_gemv = !will_use_tile_gemm && !half_int && m <= EXL3_GEMV_MAX_M &&
            ampere_mma_available(ggml_cuda_info().devices[ctx.device].cc);
    const bool use_fp16_acc = !will_use_tile_gemm && !will_use_gemv &&
            exl3_fp16_acc_allowed(ctx, src0, m);
#endif

    // input transform: xh = had128(x * [inv_scale] * suh) / sqrt(128), F16 [m][k]
    ggml_cuda_pool_alloc<half> xh(ctx.pool(), size_t(m) * k);
#if !defined(GGML_USE_HIP)
    ggml_cuda_pool_alloc<float> row_scales(ctx.pool());
    if (use_fp16_acc) {
        row_scales.alloc(size_t(m));
        exl3_launch_had_in_scaled<false>(
            ctx, static_cast<const float *>(src1->data), nullptr, suh, xh.get(), row_scales.get(), k, m, stream);
    } else
#endif
    if (m >= 4) {
        exl3_had_in_4w_kernel<<<dim3(k / 128, (m + 3) / 4), 128, 0, stream>>>(
            static_cast<const float *>(src1->data), suh, xh.get(), k, m);
    } else {
        exl3_had_in_kernel<<<dim3(k / 128, m), 32, 0, stream>>>(
            static_cast<const float *>(src1->data), suh, xh.get(), k);
    }

#if !defined(GGML_USE_HIP)
    // Consume decoded shared tiles instead of reconstructing the entire
    // projection. At large m (>= 256), reconstructing once + cuBLAS FP16-acc
    // avoids redundant tile decodes and uses full-rate Tensor Cores.
    if (will_use_tile_gemm) {
        const uint8_t * weights = static_cast<const uint8_t *>(src0->data);
        const int nsm = ggml_cuda_info().devices[ctx.device].nsm;
        // Short batches benefit from smaller row tiles. Keep enough blocks for
        // narrow outputs: BM128 halves their grid and can lose to BM32/64.
        if (m <= 32 || (m <= 64 && n / 64 < nsm)) {
            exl3_gemm_kernel<4, 2, 32, 3><<<dim3(n / 64, (m + 31) / 32), 256, 0, stream>>>(weights, xh.get(), y, k, n, m);
        } else if (m <= 64 || (m <= 128 && n / 64 < (3 * nsm + 1) / 2)) {
            exl3_gemm_kernel<4, 2, 64, 2><<<dim3(n / 64, (m + 63) / 64), 256, 0, stream>>>(weights, xh.get(), y, k, n, m);
        } else {
            const dim3 grid(n / 64, (m + 127) / 128);
            const int blocks = grid.x * grid.y;
            const int sms = ggml_cuda_info().devices[ctx.device].nsm;
            // A third resident CTA shortens some launch tails, but its tighter
            // register budget loses when two CTAs/SM finish in as few waves.
            const int waves2 = (blocks + 2 * sms - 1) / (2 * sms);
            const int waves3 = (blocks + 3 * sms - 1) / (3 * sms);
            if (waves3 < waves2) {
                exl3_gemm_kernel<4, 2, 128, 3><<<grid, 256, 0, stream>>>(weights, xh.get(), y, k, n, m);
            } else {
                exl3_gemm_kernel<4, 2, 128, 2><<<grid, 256, 0, stream>>>(weights, xh.get(), y, k, n, m);
            }
        }
        exl3_had_out_kernel<<<dim3(n / 128, m), 32, 0, stream>>>(y, svh, n);
        return;
    }
#endif

#if !defined(GGML_USE_HIP)
    if (will_use_gemv) {
        const int sms = ggml_cuda_info().devices[ctx.device].nsm;
        EXL3_DISPATCH(exl3_gemv_launch, bits, cb, xh.get(), static_cast<const uint8_t *>(src0->data), y, m, k, n, sms, stream);
    } else if (use_fp16_acc) {
        exl3_prefill_fp16_cublas(ctx, src0, xh.get(), svh, row_scales.get(), y, k, n, m, stream);
        return;
    } else
#endif
    {
        constexpr size_t chunk_bytes = size_t(128) << 20;
        const int64_t max_rows = std::max<int64_t>(128, int64_t(chunk_bytes / (size_t(k) * sizeof(half))) / 128 * 128);
        const int64_t n_chunks = (int64_t(n) + max_rows - 1) / max_rows;
        const int rows_per_chunk = int(std::min<int64_t>(n, ((int64_t(n) + n_chunks - 1) / n_chunks + 127) / 128 * 128));
        ggml_cuda_pool_alloc<half> w(ctx.pool(), size_t(rows_per_chunk) * k);
        CUBLAS_CHECK(cublasSetStream(ctx.cublas_handle(), stream));
        const float alpha = 1.0f;
        const float beta  = 0.0f;
        for (int row0 = 0; row0 < n; row0 += rows_per_chunk) {
            const int rows = std::min(rows_per_chunk, n - row0);
            ggml_cuda_exl3_reconstruct_rows(src0, row0, row0 + rows, w.get(), stream);
            CUBLAS_CHECK(cublasGemmEx(ctx.cublas_handle(), CUBLAS_OP_T, CUBLAS_OP_N, rows, m, k,
                &alpha, w.get(), CUDA_R_16F, k, xh.get(), CUDA_R_16F, k,
                &beta, y + row0, CUDA_R_32F, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
    }
    // output transform in place: y = had128(y) / sqrt(128) * svh
    exl3_had_out_kernel<<<dim3(n / 128, m), 32, 0, stream>>>(y, svh, n);
}

bool ggml_cuda_mul_mat_exl3_glu(ggml_backend_cuda_context & ctx, const ggml_tensor * glu, ggml_tensor * dst,
        const ggml_tensor * residual, ggml_tensor * sum) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * gate = glu->src[0];
    const ggml_tensor * up   = glu->src[1];
    const ggml_tensor * out  = sum ? sum : dst;
    const ggml_glu_op glu_op = ggml_get_glu_op(glu);
    if (!ggml_cuda_exl3_supports_mul_mat(dst) || dst->src[1] != glu || dst->src[2] == nullptr || dst->src[3] == nullptr ||
            glu->op != GGML_OP_GLU || (glu_op != GGML_GLU_OP_SWIGLU_CLAMP && glu_op != GGML_GLU_OP_SWIGLU) || up == nullptr ||
            ggml_get_op_params_i32(glu, 1) != 0 || gate->type != GGML_TYPE_F32 || up->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(gate) || !ggml_is_contiguous(up) ||
            !ggml_are_same_shape(gate, glu) || !ggml_are_same_shape(up, glu) ||
            !exl3_ptr_aligned(gate, 16) || !exl3_ptr_aligned(up, 16) ||
            !exl3_ptr_aligned(out, 16) || (sum && !exl3_ptr_aligned(residual, 16)) ||
            !exl3_ptr_aligned(dst->src[2], 4) || !exl3_ptr_aligned(dst->src[3], 4)) {
        return false;
    }
    const int k = int(src0->ne[0]);
    const int n = int(src0->ne[1]);
    const int m = int(glu->ne[1]);
    const int bits = ggml_cuda_exl3_bits(src0->type);
#if !defined(GGML_USE_HIP)
    // Prefill fusion: compute silu(gate) * up inline inside the smem-staged input Hadamard,
    // eliminating the full [k, m] F32 SwiGLU intermediate round-trip.
    if (m >= 17 && sum == nullptr && glu_op == GGML_GLU_OP_SWIGLU) {
        if (exl3_igemm::had_in_quant_smem_fits(ctx.device, k) &&
                exl3_igemm_prefill_allowed(ctx, src0, m)) {
            cudaStream_t stream = ctx.stream();
            const half * suh = static_cast<const half *>(dst->src[3]->data);
            const half * svh = static_cast<const half *>(dst->src[2]->data);
            float * y = static_cast<float *>(dst->data);
            ggml_cuda_pool_alloc<int8_t> xq(ctx.pool(), size_t(m) * k);
            ggml_cuda_pool_alloc<float> row_scales(ctx.pool(), size_t(m));
            exl3_igemm::launch_had_in_quant_int8<true>(
                ctx, static_cast<const float *>(gate->data), static_cast<const float *>(up->data),
                suh, xq.get(), row_scales.get(), k, m, stream);
            exl3_prefill_int8_igemm(ctx, src0, xq.get(), svh, row_scales.get(), y, k, n, m, stream);
            return true;
        }
        if (exl3_had_in_scaled_smem_fits(ctx.device, k) &&
                exl3_fp16_acc_allowed(ctx, src0, m)) {
            const int half_bits = ggml_cuda_exl3_half_bits(src0->type);
            const bool half_int = (half_bits & 1) != 0;
            const int cb = ggml_cuda_exl3_codebook(src0->type);
            const bool will_use_tile_gemm = !half_int && bits == 4 && cb == 2 && m <= EXL3_TILE_GEMM_MAX_M &&
                    exl3_tile_gemm_applicable(ggml_cuda_info().devices[ctx.device].cc, m, n, k);
            if (!will_use_tile_gemm) {
                cudaStream_t stream = ctx.stream();
                const half * suh = static_cast<const half *>(dst->src[3]->data);
                const half * svh = static_cast<const half *>(dst->src[2]->data);
                float * y = static_cast<float *>(dst->data);
                ggml_cuda_pool_alloc<half> xh(ctx.pool(), size_t(m) * k);
                ggml_cuda_pool_alloc<float> row_scales(ctx.pool(), size_t(m));
                exl3_launch_had_in_scaled<true>(
                    ctx, static_cast<const float *>(gate->data), static_cast<const float *>(up->data),
                    suh, xh.get(), row_scales.get(), k, m, stream);
                exl3_prefill_fp16_cublas(ctx, src0, xh.get(), svh, row_scales.get(), y, k, n, m, stream);
                return true;
            }
        }
    }
#endif
    // Single-row plain int8 only: the one executor the int8 path reaches for these shapes.
    if (glu_op != GGML_GLU_OP_SWIGLU_CLAMP || m != 1 || ggml_cuda_exl3_codebook(src0->type) != 2 ||
            (ggml_cuda_exl3_half_bits(src0->type) & 1) != 0 ||
            strcmp(src0->name, "output.weight") == 0 ||
            !exl3_int8_applicable(bits, 1, k, n, ggml_cuda_info().devices[ctx.device].cc) || exl3_int8_resid(bits, false)) {
        return false;
    }
    const uint8_t * B = static_cast<const uint8_t *>(src0->data);
    const float * x = static_cast<const float *>(gate->data);
    const half * suh = static_cast<const half *>(dst->src[3]->data);
    const half * svh = static_cast<const half *>(dst->src[2]->data);
    float * y = static_cast<float *>(sum ? sum->data : dst->data);
    const exl3_int8::glu_args args { static_cast<const float *>(up->data), ggml_get_op_params_f32(glu, 3),
        sum ? static_cast<const float *>(residual->data) : nullptr, false, {} };
    switch (bits) {
#define EXL3_GLU_CASE(K) case K: exl3_gemv_int8_launch<K, 2, 1, false, false, true>(ctx, B, x, suh, svh, y, k, n, 1, {}, ctx.stream(), args); return true;
        EXL3_GLU_CASE(2) EXL3_GLU_CASE(3) EXL3_GLU_CASE(4) EXL3_GLU_CASE(5) EXL3_GLU_CASE(6)
#undef EXL3_GLU_CASE
        default: return false;
    }
}

bool ggml_cuda_mul_mat_exl3_mul_in(ggml_backend_cuda_context & ctx,
        const ggml_tensor * a, const ggml_tensor * b, ggml_tensor * dst,
        const ggml_cuda_mmvf_short_conv_epilogue * sc) {
    const ggml_tensor * src0 = dst->src[0];
    if (!ggml_cuda_exl3_supports_mul_mat(dst) || dst->src[2] == nullptr || dst->src[3] == nullptr ||
            dst->src[2]->type != GGML_TYPE_F16 || dst->src[3]->type != GGML_TYPE_F16 ||
            dst->src[2]->nb[0] != sizeof(half) || dst->src[3]->nb[0] != sizeof(half) ||
            dst->src[2]->ne[0] != src0->ne[1] || dst->src[3]->ne[0] != src0->ne[0] ||
            a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(a) || !ggml_is_contiguous(b) || !ggml_are_same_shape(a, b) ||
            !exl3_ptr_aligned(a, 16) || !exl3_ptr_aligned(b, 16) ||
            (!sc && !exl3_ptr_aligned(dst, 16)) ||
            !exl3_ptr_aligned(dst->src[2], 4) || !exl3_ptr_aligned(dst->src[3], 4) ||
            a->ne[1] != 1 || a->ne[2] != 1 || a->ne[3] != 1) {
        return false;
    }
    if (sc && (sc->K < 2 || sc->K > 8 || sc->dst == nullptr || sc->past == nullptr || sc->w == nullptr || sc->state == nullptr)) {
        return false;
    }
    const int k = int(src0->ne[0]);
    const int n = int(src0->ne[1]);
    const int bits = ggml_cuda_exl3_bits(src0->type);
    if (ggml_cuda_exl3_codebook(src0->type) != 2 ||
            (ggml_cuda_exl3_half_bits(src0->type) & 1) != 0 ||
            strcmp(src0->name, "output.weight") == 0 ||
            !exl3_int8_applicable(bits, 1, k, n, ggml_cuda_info().devices[ctx.device].cc)) {
        return false;
    }
    const uint8_t * B   = static_cast<const uint8_t *>(src0->data);
    const float   * x   = static_cast<const float *>(a->data);
    const half    * suh = static_cast<const half *>(dst->src[3]->data);
    const half    * svh = static_cast<const half *>(dst->src[2]->data);
    float         * y   = static_cast<float *>(dst->data);
    exl3_int8::glu_args args { static_cast<const float *>(b->data), 0.0f, nullptr, true, {} };
    if (sc) {
        args.sc = *sc;
    }
    const bool resid = exl3_int8_resid(bits, false);
    if (resid) {
        switch (bits) {
#define EXL3_MUL_R_CASE(K) case K: exl3_gemv_int8_launch<K, 2, 1, true, false, true>(ctx, B, x, suh, svh, y, k, n, 1, {}, ctx.stream(), args); return true;
            EXL3_MUL_R_CASE(6) EXL3_MUL_R_CASE(7) EXL3_MUL_R_CASE(8)
#undef EXL3_MUL_R_CASE
            default: return false;
        }
    } else {
        switch (bits) {
#define EXL3_MUL_CASE(K) case K: exl3_gemv_int8_launch<K, 2, 1, false, false, true>(ctx, B, x, suh, svh, y, k, n, 1, {}, ctx.stream(), args); return true;
            EXL3_MUL_CASE(2) EXL3_MUL_CASE(3) EXL3_MUL_CASE(4) EXL3_MUL_CASE(5) EXL3_MUL_CASE(6)
#undef EXL3_MUL_CASE
            default: return false;
        }
    }
}

bool ggml_cuda_exl3_mul_mat_id_fast(const ggml_tensor * dst) {
    return exl3_int8_mode() != 0 && exl3_mul_mat_id_fast_shape(dst);
}

// Expert windows this file's launch takes whole: the stage plan zeroes the rows of other devices' experts.
bool ggml_cuda_exl3_mul_mat_id_window(const ggml_tensor * dst) {
    const ggml_tensor * w = dst->src[0], * ids = dst->src[2];
    ggml_moe_cache_route_table route;
    return ggml_cuda_is_exl3(w->type) && ggml_cuda_exl3_mul_mat_id_fast(dst) &&
        ggml_mmid_window_n_local(dst) == w->ne[2] && ggml_moe_cache_route_find(w->data, route) &&
        ggml_moe_stage_slots(route, ids->ne[0] * ids->ne[1]) > 0;
}

void ggml_cuda_mul_mat_id_exl3(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * w = dst->src[0], * x = dst->src[1], * ids = dst->src[2];
    const ggml_tensor * svh = dst->src[3], * suh = dst->src[4];
    GGML_ASSERT(exl3_mul_mat_id_fast_shape(dst));
    const bool mixed = ggml_cuda_is_exl3_mixed(w->type);
    const int k = int(mixed ? suh->ne[0] : w->ne[0]);
    const int n = int(mixed ? svh->ne[0] : w->ne[1]);
    exl3_int8::grouped_args ga;
    ga.ids           = static_cast<const int32_t *>(ids->data);
    ga.ids_nb1       = int(ids->nb[1] / sizeof(int32_t));
    ga.n_expert_used = int(ids->ne[0]);
    ga.ne11          = int(x->ne[1]);
    ga.x_nb1         = x->nb[1] / sizeof(float);
    ga.x_nb2         = x->nb[2] / sizeof(float);
    ga.expert_stride = mixed ? 0 : w->nb[2];
    ga.n_local       = ggml_mmid_window_n_local(dst);
    ga.id_lo         = ga.n_local != 0 ? ggml_mmid_window_lo(dst) : 0;
    const void * svh_data = svh->data, * suh_data = suh->data;
    cudaStream_t stream = ctx.stream();
    const int pairs = int(ids->ne[0] * ids->ne[1]);
    if (mixed) {
        exl3_moe_mix_run(ctx, static_cast<const float *>(x->data), static_cast<const half *>(suh_data),
            static_cast<const uint8_t *>(w->data), static_cast<const half *>(svh_data), static_cast<float *>(dst->data), k, n, pairs, ga, stream);
        return;
    }
    const int k2 = ggml_cuda_exl3_half_bits(w->type);
    const int cb = ggml_cuda_exl3_codebook(w->type);
    if ((k2 & 1) != 0) {
        if (k2 == 3) {
            exl3_moe_hb_run<3>(ctx, static_cast<const float *>(x->data), static_cast<const half *>(suh_data),
                static_cast<const uint8_t *>(w->data), static_cast<const half *>(svh_data), static_cast<float *>(dst->data), k, n, pairs, ga, stream);
        } else if (k2 == 5) {
            exl3_moe_hb_run<5>(ctx, static_cast<const float *>(x->data), static_cast<const half *>(suh_data),
                static_cast<const uint8_t *>(w->data), static_cast<const half *>(svh_data), static_cast<float *>(dst->data), k, n, pairs, ga, stream);
        } else {
            exl3_moe_hb_run<7>(ctx, static_cast<const float *>(x->data), static_cast<const half *>(suh_data),
                static_cast<const uint8_t *>(w->data), static_cast<const half *>(svh_data), static_cast<float *>(dst->data), k, n, pairs, ga, stream);
        }
        return;
    }
    const int bits = k2 / 2;
    ggml_moe_cache_route_table route;
    ggml_moe_stage_bufs stage(ctx.pool());
    if (ggml_moe_cache_route_find(w->data, route)) {
        ga.route_log = route.log;
        if (route.scales[0]) {
            svh_data = route.scales[0];
            suh_data = route.scales[1];
        }
        ggml_moe_tier_resolve(route, nullptr, ids, x, stream, ga.id_lo);
        // The host computes its assigned misses without staging them.
        const uint8_t * host_skip = ggml_moe_cpu_share_exl3_launch(dst, route, stream, ga.id_lo, ga.n_local);
        ggml_moe_stage_mat mat;
        mat.route = &route;
        mat.y = ga.n_local != 0 ? static_cast<float *>(dst->data) : nullptr;
        mat.n_out = n;
        ggml_moe_stage(stage, &mat, 1, ids, ga.id_lo, host_skip, stream);
        ga.table = mat.table;
    }
    GGML_ASSERT(ga.n_local == 0 || ga.table != route.table); // a window's foreign rows are zeroed by the stage plan
    EXL3_DISPATCH(exl3_moe_run, bits, cb, ctx, static_cast<const float *>(x->data), static_cast<const half *>(suh_data),
        static_cast<const uint8_t *>(w->data), static_cast<const half *>(svh_data), static_cast<float *>(dst->data), k, n, pairs, ga, stream);
}

bool ggml_cuda_exl3_moe_gate_up_situ(ggml_backend_cuda_context & ctx,
        const ggml_tensor * gate_mm, const ggml_tensor * up_mm,
        const float situ_s[4], const float situ_b[4], ggml_tensor * dst) {
    if (!gate_mm || !up_mm || !dst || exl3_int8_mode() == 0 || exl3_int8_resid(4, false)) {
        return false;
    }
    if (!exl3_mul_mat_id_fast_shape(gate_mm) || !exl3_mul_mat_id_fast_shape(up_mm) ||
            ggml_mmid_window_n_local(gate_mm) != 0 || ggml_mmid_window_n_local(up_mm) != 0) {
        return false;
    }
    const ggml_tensor * wg = gate_mm->src[0], * wu = up_mm->src[0];
    const ggml_tensor * x  = gate_mm->src[1], * ids = gate_mm->src[2];
    const ggml_tensor * svh_g = gate_mm->src[3], * suh_g = gate_mm->src[4];
    const ggml_tensor * svh_u = up_mm->src[3],   * suh_u = up_mm->src[4];
    if (wg->type != ggml_exl3_type(4, 2) || wu->type != ggml_exl3_type(4, 2) ||
            up_mm->src[1] != x || up_mm->src[2] != ids ||
            wg->ne[0] != wu->ne[0] || wg->ne[1] != wu->ne[1] || wg->ne[2] != wu->ne[2] ||
            ids->ne[1] != 1 || ids->ne[2] != 1 || ids->ne[3] != 1 || ids->nb[0] != sizeof(int32_t) ||
            x->ne[1] <= 0 || ids->ne[0] % x->ne[1] != 0 || x->ne[2] != 1 || x->ne[3] != 1 ||
            !ggml_is_contiguous(dst) || dst->type != GGML_TYPE_F32 ||
            dst->ne[0] != wg->ne[1] || dst->ne[1] != ids->ne[0] || dst->ne[2] != 1 || dst->ne[3] != 1 ||
            ((uintptr_t) x->data & 15) != 0 || (x->nb[1] & 15) != 0 ||
            ((uintptr_t) dst->data & 15) != 0 || (dst->nb[1] & 15) != 0 ||
            ((uintptr_t) suh_g->data & 3) != 0 || ((uintptr_t) svh_g->data & 3) != 0 ||
            ((uintptr_t) suh_u->data & 3) != 0 || ((uintptr_t) svh_u->data & 3) != 0) {
        return false;
    }
    ggml_moe_cache_route_table route;
    if (ggml_moe_cache_route_find(wg->data, route) || ggml_moe_cache_route_find(wu->data, route)) {
        return false;
    }

    const int k = int(wg->ne[0]);
    const int n = int(wg->ne[1]);
    const int pairs = int(ids->ne[0]);
    const int colblocks = (n + exl3_int8::COLS - 1) / exl3_int8::COLS;
    if (size_t(pairs) * size_t(colblocks) > EXL3_INT8_COUNTERS) {
        return false;
    }

    int ksplit = 0, nrows = 0;
    size_t smem = 0;
    exl3_int8_geometry(4, 1, 1, k, colblocks, pairs,
        exl3_int8_smem_cap(ctx.device), ksplit, nrows, smem, ggml_cuda_info().devices[ctx.device].nsm);
    const size_t cap = std::min(exl3_int8_smem_cap(ctx.device),
        size_t(ggml_cuda_info().devices[ctx.device].smpbo) - 2 * exl3_int8::COLS * sizeof(float) - 4096);
    if (smem > cap) {
        return false;
    }
    static std::once_flag attr_once[GGML_CUDA_MAX_DEVICES];
    std::call_once(attr_once[ctx.device], [&]() {
        ggml_cuda_set_max_dynamic_smem(exl3_int8::exl3_moe_gate_up_situ_k4_kernel, int(cap));
    });

    const size_t one_part = size_t(ksplit) * size_t(pairs) * size_t(n);
    ggml_cuda_pool_alloc<float> partials(ctx.pool(), 2 * one_part);
    int * counters = exl3_int8_counters(ctx);

    exl3_int8::moe_situ_k4_args a {};
    a.B_gate           = static_cast<const uint8_t *>(wg->data);
    a.B_up             = static_cast<const uint8_t *>(wu->data);
    a.suh_gate         = static_cast<const half *>(suh_g->data);
    a.svh_gate         = static_cast<const half *>(svh_g->data);
    a.suh_up           = static_cast<const half *>(suh_u->data);
    a.svh_up           = static_cast<const half *>(svh_u->data);
    a.x                = static_cast<const float *>(x->data);
    a.y                = static_cast<float *>(dst->data);
    a.partials_g       = partials.get();
    a.partials_u       = partials.get() + one_part;
    a.counters         = counters;
    a.ga.ids           = static_cast<const int32_t *>(ids->data);
    a.ga.ids_nb1       = int(ids->nb[1] / sizeof(int32_t));
    a.ga.n_expert_used = pairs;
    a.ga.ne11          = int(x->ne[1]);
    a.ga.x_nb1         = x->nb[1] / sizeof(float);
    a.ga.x_nb2         = x->nb[2] / sizeof(float);
    a.ga.expert_stride = wg->nb[2];
    a.expert_stride_up = wu->nb[2];
    a.k                = k;
    a.n                = n;
    a.nrows_max        = nrows;
    for (int j = 0; j < 4; ++j) {
        a.situ_s[j] = situ_s[j];
        a.situ_b[j] = situ_b[j];
    }

    const ggml_cuda_kernel_launch_params lp(dim3(colblocks, ksplit, pairs), dim3(exl3_int8::THREADS), smem, ctx.stream());
    ggml_cuda_kernel_launch(exl3_int8::exl3_moe_gate_up_situ_k4_kernel, lp, a);
    return true;
}

bool ggml_cuda_exl3_moe_down_reduce_short_conv(ggml_backend_cuda_context & ctx,
        const ggml_tensor * down_mm, const ggml_cuda_moe_reduce_short_conv_args & args) {
    if (!down_mm || exl3_int8_mode() == 0 || exl3_int8_resid(4, false) ||
            !exl3_mul_mat_id_fast_shape(down_mm) || ggml_mmid_window_n_local(down_mm) != 0) {
        return false;
    }
    const ggml_tensor * w = down_mm->src[0], * x = down_mm->src[1], * ids = down_mm->src[2];
    const ggml_tensor * svh = down_mm->src[3], * suh = down_mm->src[4];
    if (w->type != ggml_exl3_type(4, 2) ||
            args.sc.S != 1 || args.sc.Ts != 1 || args.sc.kw != 1 || args.sc.dyn != nullptr ||
            args.sc.K < 2 || args.sc.K > GGML_CUDA_SHORT_CONV_MAX_K ||
            args.n_expert_used < 2 || args.n_expert_used > 8 ||
            ids->ne[0] != args.n_expert_used || ids->ne[1] != 1 || ids->ne[2] != 1 || ids->ne[3] != 1 ||
            ids->nb[0] != sizeof(int32_t) ||
            x->ne[1] <= 0 || ids->ne[0] % x->ne[1] != 0 || x->ne[2] != 1 || x->ne[3] != 1 ||
            w->ne[1] != args.sc.C ||
            ((uintptr_t) x->data & 15) != 0 || (x->nb[1] & 15) != 0 ||
            ((uintptr_t) suh->data & 3) != 0 || ((uintptr_t) svh->data & 3) != 0) {
        return false;
    }
    ggml_moe_cache_route_table route;
    if (ggml_moe_cache_route_find(w->data, route)) {
        return false;
    }

    const int k = int(w->ne[0]);
    const int n = int(w->ne[1]);
    const int pairs = args.n_expert_used;
    const int colblocks = (n + exl3_int8::COLS - 1) / exl3_int8::COLS;
    if (size_t(pairs + 1) * size_t(colblocks) > EXL3_INT8_COUNTERS) {
        return false;
    }

    int ksplit = 0, nrows = 0;
    size_t smem = 0;
    exl3_int8_geometry(4, 1, 1, k, colblocks, pairs,
        exl3_int8_smem_cap(ctx.device), ksplit, nrows, smem, ggml_cuda_info().devices[ctx.device].nsm);
    const size_t cap = std::min(exl3_int8_smem_cap(ctx.device),
        size_t(ggml_cuda_info().devices[ctx.device].smpbo) - exl3_int8::COLS * sizeof(float) - 4096);
    if (smem > cap) {
        return false;
    }

    const size_t part_elems = size_t(ksplit) * size_t(pairs) * size_t(n);
    const size_t exp_elems  = size_t(pairs) * size_t(n);
    ggml_cuda_pool_alloc<float> scratch(ctx.pool(), part_elems + exp_elems);
    float * partials   = scratch.get();
    float * expert_out = scratch.get() + part_elems;
    int   * k_counters = exl3_int8_counters(ctx);
    int   * e_counters = k_counters + size_t(pairs) * size_t(colblocks);

    exl3_int8::grouped_args ga {};
    ga.ids           = static_cast<const int32_t *>(ids->data);
    ga.ids_nb1       = int(ids->nb[1] / sizeof(int32_t));
    ga.n_expert_used = pairs;
    ga.ne11          = int(x->ne[1]);
    ga.x_nb1         = x->nb[1] / sizeof(float);
    ga.x_nb2         = x->nb[2] / sizeof(float);
    ga.expert_stride = w->nb[2];

    const ggml_cuda_kernel_launch_params lp(dim3(colblocks, ksplit, pairs), dim3(exl3_int8::THREADS), smem, ctx.stream());
    const bool has_st = args.scale_table != nullptr;
    const bool has_sf = !has_st && args.expert_scale != nullptr;
    const bool has_r  = args.sc.res != nullptr;

    auto launch = [&](auto st_tag, auto sf_tag, auto r_tag) {
        constexpr bool ST = decltype(st_tag)::value;
        constexpr bool SF = decltype(sf_tag)::value;
        constexpr bool R  = decltype(r_tag)::value;
        const auto kernel = exl3_int8::exl3_moe_down_reduce_short_conv_k4_kernel<ST, SF, R>;
        static std::once_flag attr_once[GGML_CUDA_MAX_DEVICES];
        std::call_once(attr_once[ctx.device], [&] {
            ggml_cuda_set_max_dynamic_smem(kernel, int(cap));
        });
        ggml_cuda_kernel_launch(kernel, lp,
            static_cast<const uint8_t *>(w->data), static_cast<const float *>(x->data),
            static_cast<const half *>(suh->data), static_cast<const half *>(svh->data),
            partials, expert_out, k_counters, e_counters, k, n, nrows, ga, args);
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
    return true;
}

static void exl3_moe_fused_mix_launch(ggml_backend_cuda_context & ctx, const exl3_moe_fused::args & a) {
    if (a.n_tok == 1 && (a.k1 % (128 * exl3_moe_fused::NG1)) == 0 && (a.n1 % 128) == 0 &&
            size_t(a.pairs) * size_t(a.n1 / 128) <= EXL3_INT8_COUNTERS && size_t(a.k1 / 128) <= EXL3_INT8_COUNTERS) {
        const int nb1 = a.n1 / 128;
        const int nb2 = a.k1 / 128;
        const int kw1 = a.k1 / 512; // NG_GU = 4
        const int kw2 = (nb1 + 1) / 2; // NG_D = 2
        cudaStream_t stream = ctx.stream();
        exl3_moe_fused::moe_mix_gu_c_kernel<4, 4><<<dim3(nb1, kw1, a.pairs * 2), 128, 0, stream>>>(a);
        exl3_moe_fused::moe_mix_down_r_kernel<4, 2><<<dim3(nb2, kw2, a.pairs), 128, 0, stream>>>(a);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const auto kernel = exl3_moe_fused::moe_mix<512, 8>;
    static int occ[GGML_CUDA_MAX_DEVICES] = {};
    if (occ[ctx.device] == 0) {
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ[ctx.device], kernel, exl3_moe_fused::THREADS, 0));
    }
    const int P   = a.pairs;
    const int nb1 = a.n1 / 128;
    const int nb2 = a.k1 / 128;
    const int kw1 = (nb2 + exl3_moe_fused::NG1 - 1) / exl3_moe_fused::NG1;
    const int kw2 = (nb1 + exl3_moe_fused::NG2 - 1) / exl3_moe_fused::NG2;
    const int max_phase = std::max(P * 2 * kw1 * nb1, P * kw2 * nb2);
    int grid = occ[ctx.device] * ggml_cuda_info().devices[ctx.device].nsm;
    if (max_phase > 0 && grid > max_phase) {
        grid = max_phase;
    }
    kernel<<<grid, exl3_moe_fused::THREADS, 0, ctx.stream()>>>(a);
    CUDA_CHECK(cudaGetLastError());
}

template <int BG, int BD, int BS>
static void exl3_moe_fused_launch(ggml_backend_cuda_context & ctx, const exl3_moe_fused::args & a) {
    const auto kernel = exl3_moe_fused::moe<BG, BD, BS>;
    static int occ[GGML_CUDA_MAX_DEVICES] = {};
    if (occ[ctx.device] == 0) {
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ[ctx.device], kernel, exl3_moe_fused::THREADS, 0));
    }
    const int grid = occ[ctx.device] * ggml_cuda_info().devices[ctx.device].nsm;
    // Persistent MoE kernel reads shared per-stream counters/ids immediately without ggml_cuda_pdl_sync().
    kernel<<<grid, exl3_moe_fused::THREADS, 0, ctx.stream()>>>(a);
    CUDA_CHECK(cudaGetLastError());
}

bool ggml_cuda_mul_mat_id_exl3_prefill(ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * dst,
        const float * src1_sorted, float * dst_sorted,
        const int32_t * tokens_per_expert, int64_t n_experts, int64_t ne_active_rows) {
#if defined(GGML_USE_HIP)
    GGML_UNUSED_VARS(ctx, src0, dst, src1_sorted, dst_sorted, tokens_per_expert, n_experts, ne_active_rows);
    return false;
#else
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!turing_mma_available(cc) || ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_TURING) {
        return false;
    }
    if (src0 == nullptr || dst == nullptr) {
        return false;
    }
    const bool mixed = ggml_cuda_is_exl3_mixed(src0->type);
    if (!mixed && src0->type != ggml_exl3_type(4, 2)) {
        return false;
    }
    if (src0->buffer && ggml_backend_buffer_is_host(src0->buffer)) {
        return false;
    }
    ggml_moe_cache_route_table route;
    if (ggml_moe_cache_route_find(src0->data, route)) {
        return false;
    }
    const ggml_tensor * svh = dst->src[3];
    const ggml_tensor * suh = dst->src[4];
    if (svh == nullptr || suh == nullptr) {
        return false;
    }
    const int64_t k = mixed ? suh->ne[0] : src0->ne[0];
    const int64_t n = mixed ? svh->ne[0] : src0->ne[1];
    if (k <= 0 || n <= 0 || k % 128 != 0 || n % 128 != 0 || n_experts <= 0) {
        return false;
    }
    if (svh->type != GGML_TYPE_F16 || suh->type != GGML_TYPE_F16 ||
            svh->nb[0] != sizeof(half) || suh->nb[0] != sizeof(half) ||
            svh->ne[0] != n || svh->ne[1] != n_experts || svh->ne[2] != 1 || svh->ne[3] != 1 ||
            suh->ne[0] != k || suh->ne[1] != n_experts || suh->ne[2] != 1 || suh->ne[3] != 1 ||
            (((uintptr_t) svh->data) & 3) != 0 || (svh->nb[1] & 3) != 0 ||
            (((uintptr_t) suh->data) & 3) != 0 || (suh->nb[1] & 3) != 0) {
        return false;
    }
    if (ne_active_rows <= 0) {
        return true;
    }
    if (ne_active_rows > INT32_MAX || k / 128 > 65535 || n / 128 > 65535) {
        return false;
    }

    // Partition active experts: for EXL3_MIX run all active experts in one grouped tensor-core
    // launch (eliminating hundreds of tiny per-expert launches); for uniform K4 match
    // exl3_mul_mat_plane's exact FP16/INT8 policy.
    auto grouped = [&](int32_t m_e) {
        if (mixed) {
            return m_e > 0;
        }
        return m_e > 0 && !exl3_int8_applicable(4, m_e, int(k), int(n), cc) &&
            exl3_tile_gemm_applicable(cc, m_e, int(n), int(k));
    };
    int64_t fp16_experts = 0;
    int64_t fp16_rows    = 0;
    int64_t fp16_max_m   = 0;
    for (int64_t e = 0; e < n_experts; ++e) {
        const int32_t m_e = tokens_per_expert[e];
        if (grouped(m_e)) {
            ++fp16_experts;
            fp16_rows += m_e;
            if (m_e > fp16_max_m) {
                fp16_max_m = m_e;
            }
        }
    }

    cudaStream_t stream = ctx.stream();
    if (fp16_experts > 0) {
        const int64_t avg_m = (fp16_rows + fp16_experts - 1) / fp16_experts;
        const int bm = (fp16_max_m <= 32 || avg_m <= 16) ? 32
                     : ((fp16_max_m <= 64 || avg_m <= 64) ? 64 : 128);

        // Pack fp16_row_indices[fp16_rows], fp16_expert_of_row[fp16_rows], and exl3_grouped_tile[n_tasks].
        std::vector<int32_t> meta_host;
        meta_host.reserve(size_t(fp16_rows) * 2 + size_t(fp16_experts + fp16_rows / bm + 1) * 3);
        int32_t cur_row = 0;
        for (int64_t e = 0; e < n_experts; ++e) {
            const int32_t m_e = tokens_per_expert[e];
            if (grouped(m_e)) {
                for (int32_t r = 0; r < m_e; ++r) {
                    meta_host.push_back(cur_row + r);
                }
            }
            cur_row += m_e;
        }
        cur_row = 0;
        for (int64_t e = 0; e < n_experts; ++e) {
            const int32_t m_e = tokens_per_expert[e];
            if (grouped(m_e)) {
                for (int32_t r = 0; r < m_e; ++r) {
                    meta_host.push_back(int32_t(e));
                }
            }
            cur_row += m_e;
        }
        int64_t n_tasks = 0, n_t32 = 0, n_t64 = 0, n_t128 = 0;
        if (mixed) {
            std::vector<int32_t> t32, t64, t128;
            cur_row = 0;
            for (int64_t e = 0; e < n_experts; ++e) {
                const int32_t m_e = tokens_per_expert[e];
                if (grouped(m_e)) {
                    int32_t off = 0;
                    while (off < m_e) {
                        const int32_t rem = m_e - off;
                        if (rem > 64) {
                            const int32_t take = std::min<int32_t>(128, rem);
                            t128.push_back(int32_t(e)); t128.push_back(cur_row + off); t128.push_back(take);
                            ++n_t128; off += take;
                        } else if (rem > 32) {
                            t64.push_back(int32_t(e)); t64.push_back(cur_row + off); t64.push_back(rem);
                            ++n_t64; off += rem;
                        } else {
                            t32.push_back(int32_t(e)); t32.push_back(cur_row + off); t32.push_back(rem);
                            ++n_t32; off += rem;
                        }
                    }
                }
                cur_row += m_e;
            }
            meta_host.insert(meta_host.end(), t32.begin(), t32.end());
            meta_host.insert(meta_host.end(), t64.begin(), t64.end());
            meta_host.insert(meta_host.end(), t128.begin(), t128.end());
            n_tasks = n_t32 + n_t64 + n_t128;
        } else {
            cur_row = 0;
            for (int64_t e = 0; e < n_experts; ++e) {
                const int32_t m_e = tokens_per_expert[e];
                if (grouped(m_e)) {
                    for (int32_t off = 0; off < m_e; off += bm) {
                        meta_host.push_back(int32_t(e));
                        meta_host.push_back(cur_row + off);
                        meta_host.push_back(std::min<int32_t>(bm, m_e - off));
                        ++n_tasks;
                    }
                }
                cur_row += m_e;
            }
        }
        const size_t total_blocks = size_t(n_tasks) * size_t(n / 64);
        if (n_tasks <= 0 || total_blocks > size_t(INT32_MAX)) {
            return false;
        }

        ggml_cuda_pool_alloc<int32_t> meta_dev(ctx.pool(), meta_host.size());
        ggml_cuda_pool_alloc<half> xh(ctx.pool(), size_t(ne_active_rows) * size_t(k));
        {
            // Small pinned ring avoids draining the GPU stream 120x/prefill on cudaStreamSynchronize.
            struct pinned_slot {
                int32_t * ptr = nullptr;
                size_t    cap = 0;
                cudaEvent_t ev = nullptr;
                bool      pending = false;
            };
            static constexpr int RING_N = 16;
            static thread_local pinned_slot ring[RING_N];
            static thread_local int ring_idx = 0;
            pinned_slot & sl = ring[ring_idx];
            ring_idx = (ring_idx + 1) & (RING_N - 1);
            if (sl.pending) {
                CUDA_CHECK(cudaEventSynchronize(sl.ev));
                sl.pending = false;
            }
            const size_t need = meta_host.size();
            if (need > sl.cap) {
                if (sl.ptr) {
                    CUDA_CHECK(cudaFreeHost(sl.ptr));
                    sl.ptr = nullptr;
                    sl.cap = 0;
                }
                const size_t alloc_n = std::max<size_t>(need, 16384);
                CUDA_CHECK(cudaHostAlloc(&sl.ptr, alloc_n * sizeof(int32_t), cudaHostAllocDefault));
                sl.cap = alloc_n;
            }
            if (!sl.ev) {
                CUDA_CHECK(cudaEventCreateWithFlags(&sl.ev, cudaEventDisableTiming));
            }
            memcpy(sl.ptr, meta_host.data(), need * sizeof(int32_t));
            CUDA_CHECK(cudaMemcpyAsync(meta_dev.get(), sl.ptr, need * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaEventRecord(sl.ev, stream));
            sl.pending = true;
        }

        const int32_t * row_indices   = meta_dev.get();
        const int32_t * expert_of_row = meta_dev.get() + fp16_rows;
        const exl3_grouped_tile * tasks = reinterpret_cast<const exl3_grouped_tile *>(meta_dev.get() + 2 * fp16_rows);
        const size_t suh_stride = suh->nb[1] / sizeof(half);
        const size_t svh_stride = svh->nb[1] / sizeof(half);

        exl3_had_in_grouped_kernel<<<dim3(unsigned((fp16_rows + 3) / 4), unsigned(k / 128)), 128, 0, stream>>>(
            src1_sorted, static_cast<const half *>(suh->data), suh_stride, row_indices, expert_of_row,
            xh.get(), int(k), int(fp16_rows));

        const uint8_t * w_base = static_cast<const uint8_t *>(src0->data);
        if (mixed) {
            const size_t n_blk = size_t(n / 64);
            if (n_t32 > 0) {
                exl3_gemm_grouped_mix_kernel<32, 3, 128><<<unsigned(size_t(n_t32) * n_blk), 256, 0, stream>>>(
                    w_base, xh.get(), dst_sorted, tasks, int(k), int(n));
            }
            if (n_t64 > 0) {
                exl3_gemm_grouped_mix_kernel<64, 2, 128><<<unsigned(size_t(n_t64) * n_blk), 256, 0, stream>>>(
                    w_base, xh.get(), dst_sorted, tasks + n_t32, int(k), int(n));
            }
            if (n_t128 > 0) {
                exl3_gemm_grouped_mix_kernel<128, 2, 64><<<unsigned(size_t(n_t128) * n_blk), 256, 0, stream>>>(
                    w_base, xh.get(), dst_sorted, tasks + n_t32 + n_t64, int(k), int(n));
            }
        } else if (bm == 32) {
            exl3_gemm_grouped_kernel<4, 2, 32, 3><<<unsigned(total_blocks), 256, 0, stream>>>(
                w_base, src0->nb[2], xh.get(), dst_sorted, tasks, int(k), int(n));
        } else if (bm == 64) {
            exl3_gemm_grouped_kernel<4, 2, 64, 2><<<unsigned(total_blocks), 256, 0, stream>>>(
                w_base, src0->nb[2], xh.get(), dst_sorted, tasks, int(k), int(n));
        } else {
            exl3_gemm_grouped_kernel<4, 2, 128, 2><<<unsigned(total_blocks), 256, 0, stream>>>(
                w_base, src0->nb[2], xh.get(), dst_sorted, tasks, int(k), int(n));
        }

        exl3_had_out_grouped_kernel<<<dim3(unsigned((fp16_rows + 3) / 4), unsigned(n / 128)), 128, 0, stream>>>(
            dst_sorted, static_cast<const half *>(svh->data), svh_stride, row_indices, expert_of_row,
            int(n), int(fp16_rows));
    }

    // Dispatch the remaining experts via the exact exl3_mul_mat_plane path.
    int32_t cur_row = 0;
    for (int64_t e = 0; e < n_experts; ++e) {
        const int32_t m_e = tokens_per_expert[e];
        if (m_e > 0 && !grouped(m_e)) {
            ggml_tensor src0_slice = *src0;
            src0_slice.ne[2] = 1; src0_slice.nb[3] = src0_slice.nb[2];
            src0_slice.op = GGML_OP_VIEW; src0_slice.view_src = dst->src[0];
            src0_slice.data = (char *) src0->data + e * src0->nb[2];

            ggml_tensor src1_slice {};
            src1_slice.type = GGML_TYPE_F32;
            src1_slice.ne[0] = k; src1_slice.ne[1] = m_e; src1_slice.ne[2] = 1; src1_slice.ne[3] = 1;
            src1_slice.nb[0] = sizeof(float);
            src1_slice.nb[1] = size_t(k) * sizeof(float);
            src1_slice.nb[2] = size_t(m_e) * src1_slice.nb[1];
            src1_slice.nb[3] = src1_slice.nb[2];
            src1_slice.data  = const_cast<float *>(src1_sorted + size_t(cur_row) * size_t(k));

            ggml_tensor svh_slice = *svh;
            svh_slice.ne[1] = 1; svh_slice.nb[2] = svh_slice.nb[1]; svh_slice.nb[3] = svh_slice.nb[1];
            svh_slice.data = (char *) svh->data + e * svh->nb[1];

            ggml_tensor suh_slice = *suh;
            suh_slice.ne[1] = 1; suh_slice.nb[2] = suh_slice.nb[1]; suh_slice.nb[3] = suh_slice.nb[1];
            suh_slice.data = (char *) suh->data + e * suh->nb[1];

            ggml_tensor dst_slice {};
            dst_slice.type = GGML_TYPE_F32;
            dst_slice.op   = GGML_OP_MUL_MAT;
            dst_slice.ne[0] = n; dst_slice.ne[1] = m_e; dst_slice.ne[2] = 1; dst_slice.ne[3] = 1;
            dst_slice.nb[0] = sizeof(float);
            dst_slice.nb[1] = size_t(n) * sizeof(float);
            dst_slice.nb[2] = size_t(m_e) * dst_slice.nb[1];
            dst_slice.nb[3] = dst_slice.nb[2];
            dst_slice.data   = dst_sorted + size_t(cur_row) * size_t(n);
            dst_slice.src[0] = &src0_slice;
            dst_slice.src[1] = &src1_slice;
            dst_slice.src[2] = &svh_slice;
            dst_slice.src[3] = &suh_slice;
            exl3_mul_mat_plane(ctx, &src0_slice, &src1_slice, &dst_slice);
        }
        cur_row += m_e;
    }

    CUDA_CHECK(cudaGetLastError());
    return true;
#endif
}

bool ggml_cuda_exl3_moe_fused(ggml_backend_cuda_context & ctx, const ggml_tensor * up, const ggml_tensor * gate,
        const ggml_tensor * down, float limit, const ggml_tensor * weights, const ggml_tensor * sh_up,
        const ggml_tensor * sh_gate, const ggml_tensor * sh_down, ggml_tensor * dst, bool dst_aliases_src,
        const ggml_tensor * sh_gate_w, bool sh_gate_round_x_bf16,
        const ggml_tensor * hc_res, const ggml_tensor * hc_inj, float hc_inj_scale) {
    static const bool enabled = [] {
        const char * e = getenv("GGML_EXL3_MOE_FUSED");
        return e == nullptr || atoi(e) != 0;
    }();
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!enabled || GGML_CUDA_CC_IS_AMD(cc) || cc < GGML_CUDA_CC_AMPERE ||
            ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_AMPERE || exl3_int8_mode() == 0) {
        return false;
    }
    const ggml_tensor * wu = up->src[0], * wg = gate->src[0], * wd = down->src[0];
    const ggml_tensor * x = up->src[1], * ids = up->src[2];
    const bool mixed = ggml_cuda_is_exl3_mixed(wg->type);
    if (!mixed && (sh_gate_w != nullptr || hc_res != nullptr || hc_inj != nullptr)) {
        return false;
    }
    if (mixed && (gate->src[3] == nullptr || gate->src[4] == nullptr ||
            up->src[3] == nullptr || up->src[4] == nullptr || down->src[3] == nullptr || down->src[4] == nullptr)) {
        return false;
    }
    const int bg = mixed ? 0 : ggml_cuda_exl3_bits(wg->type);
    const int bd = mixed ? 0 : ggml_cuda_exl3_bits(wd->type);
    const int k1 = int(mixed ? gate->src[4]->ne[0] : wg->ne[0]);
    const int n1 = int(mixed ? gate->src[3]->ne[0] : wg->ne[1]);
    const int n_used = int(ids->ne[0]), n_tok = int(ids->ne[1]);
    // shared expert: plain MUL_MATs on the same rows, n1 wide, one bit width
    const int bs    = (sh_gate && !mixed) ? ggml_cuda_exl3_bits(sh_gate->src[0]->type) : 0;
    const int sh_k2 = (sh_gate && mixed)  ? ggml_exl3_half_bits(sh_gate->src[0]->type) : 0;
    if (sh_gate) {
        if (sh_up == nullptr || sh_down == nullptr) {
            return false;
        }
        const ggml_tensor * sx = sh_gate->src[1];
        for (const ggml_tensor * mm : { sh_up, sh_gate, sh_down }) {
            if (!ggml_cuda_exl3_supports_mul_mat(mm) || mm->src[2] == nullptr || mm->src[3] == nullptr ||
                    ggml_cuda_exl3_codebook(mm->src[0]->type) != 2) {
                return false;
            }
            if (mixed) {
                if (ggml_exl3_half_bits(mm->src[0]->type) != sh_k2 || sh_k2 < 2 || sh_k2 > 16) {
                    return false;
                }
            } else {
                if ((ggml_cuda_exl3_half_bits(mm->src[0]->type) & 1) != 0 ||
                        ggml_cuda_exl3_bits(mm->src[0]->type) != bs || exl3_int8_resid(bs, false)) {
                    return false;
                }
            }
        }
        // same rows of the same tensor: equal addresses alone could be a reused buffer
        const ggml_tensor * sroot = sx->view_src ? sx->view_src : sx;
        const ggml_tensor * xroot = x->view_src ? x->view_src : x;
        if ((!mixed && bs != bg && bs != 4) || sh_up->src[1] != sx || sroot != xroot || sx->data != x->data || sx->ne[1] != n_tok || sx->nb[1] != x->nb[2] ||
                sh_gate->src[0]->ne[0] != k1 || sh_gate->src[0]->ne[1] != n1 || !ggml_are_same_shape(sh_up->src[0], sh_gate->src[0]) ||
                sh_down->src[0]->ne[0] != n1 || sh_down->src[0]->ne[1] != k1) {
            return false;
        }
    }
    if (sh_gate_w != nullptr) {
        if (!sh_gate || (sh_gate_w->type != GGML_TYPE_BF16 && sh_gate_w->type != GGML_TYPE_F32) ||
                sh_gate_w->ne[0] != k1 || sh_gate_w->ne[1] != 1 || !ggml_is_contiguous(sh_gate_w)) {
            return false;
        }
    }
    const bool has_hc_post = (hc_res != nullptr || hc_inj != nullptr);
    if (has_hc_post) {
        if (hc_res == nullptr || hc_inj == nullptr ||
                hc_res->type != GGML_TYPE_F32 || hc_inj->type != GGML_TYPE_F32 ||
                !ggml_is_contiguous(hc_res) || hc_res->ne[0] != k1 || ggml_nrows(hc_res) != 4 * n_tok) {
            return false;
        }
    }
    const int n_shared = sh_gate ? n_tok : 0, pairs = n_shared + n_used * n_tok;
    for (const ggml_tensor * mm : { up, gate, down }) {
        ggml_moe_cache_route_table route;
        if (mixed) {
            if (!ggml_cuda_is_exl3_mixed(mm->src[0]->type) ||
                    !exl3_mul_mat_id_fast_shape(mm) || ggml_mmid_window_n_local(mm) != 0 ||
                    ggml_moe_cache_route_find(mm->src[0]->data, route) ||
                    exl3_int8_mode() == 1) {
                return false;
            }
        } else if (!ggml_cuda_is_exl3(mm->src[0]->type) || ggml_cuda_exl3_codebook(mm->src[0]->type) != 2 ||
                (ggml_cuda_exl3_half_bits(mm->src[0]->type) & 1) != 0 ||
                !exl3_mul_mat_id_fast_shape(mm) || ggml_mmid_window_n_local(mm) != 0 ||
                ggml_moe_cache_route_find(mm->src[0]->data, route) ||
                exl3_int8_resid(ggml_cuda_exl3_bits(mm->src[0]->type), false)) {
            return false;
        }
    }
    // a few tokens, gate/up with identical layout, down mapping n1 back to k1
    const bool shape_ok = mixed
        ? (wu->type == GGML_TYPE_EXL3_MIX && wd->type == GGML_TYPE_EXL3_MIX &&
           up->src[4]->ne[0] == k1 && up->src[3]->ne[0] == n1 && up->src[3]->ne[1] == gate->src[3]->ne[1] &&
           down->src[4]->ne[0] == n1 && down->src[3]->ne[0] == k1 && down->src[3]->ne[1] == gate->src[3]->ne[1])
        : (wu->type == wg->type && bg == bd && bg >= 2 && bg <= 4 &&
           ggml_are_same_shape(wu, wg) && wu->nb[2] == wg->nb[2] && wd->ne[0] == n1 && wd->ne[1] == k1);
    const int64_t expected_dst_rows = has_hc_post ? int64_t(4) * n_tok : int64_t(n_tok);
    if (!shape_ok || gate->src[1] != x || gate->src[2] != ids || down->src[2] != ids ||
            k1 % (128 * exl3_moe_fused::NG1) != 0 || n1 % (128 * exl3_moe_fused::NG2) != 0 ||
            n_tok > exl3_moe_fused::MAX_TOKENS || x->ne[1] != 1 || x->ne[2] != n_tok || x->ne[3] != 1 ||
            weights->nb[1] != sizeof(float) || dst->ne[0] != k1 || ggml_nrows(dst) != expected_dst_rows || !ggml_is_contiguous(dst) ||
            size_t(exl3_moe_fused::sync_count(pairs, k1)) > EXL3_INT8_COUNTERS) {
        return false;
    }

    const int KW1 = k1 / 128 / exl3_moe_fused::NG1, KW2 = n1 / 128 / exl3_moe_fused::NG2;
    const int KW2_alloc = (mixed && n_tok == 1)
        ? std::max(KW2, (n1 / 128 + 1) / 2)
        : KW2;
    ggml_cuda_pool_alloc<float> part1(ctx.pool(), size_t(pairs) * 2 * KW1 * n1);
    ggml_cuda_pool_alloc<float> part2(ctx.pool(), size_t(pairs) * KW2_alloc * k1);
    ggml_cuda_pool_alloc<uint32_t> xq2(ctx.pool(), size_t(pairs) * n1);
    ggml_cuda_pool_alloc<float2> xs2(ctx.pool(), size_t(pairs) * (n1 / 128) + 1);
    // items read ids/weights/x until late in the launch, so an aliased dst is written via scratch
    ggml_cuda_pool_alloc<float> out_tmp(ctx.pool());
    if (dst_aliases_src) {
        out_tmp.alloc(size_t(expected_dst_rows) * k1);
    }

    exl3_moe_fused::args a {};
    const ggml_tensor * mats[2][3] = { { gate, up, down }, { sh_gate, sh_up, sh_down } };
    for (int s = 0; s < (sh_gate ? 2 : 1); ++s) {
        for (int m = 0; m < 3; ++m) {
            // MUL_MAT_ID carries svh/suh in src[3]/src[4], MUL_MAT in src[2]/src[3]
            const ggml_tensor * mm = mats[s][m];
            a.m[s][m] = { static_cast<const uint8_t *>(mm->src[0]->data), (s || mixed) ? 0 : mm->src[0]->nb[2],
                static_cast<const half *>(mm->src[s ? 3 : 4]->data), static_cast<const half *>(mm->src[s ? 2 : 3]->data), nullptr };
        }
    }
    a.x = static_cast<const float *>(x->data);           a.x_nb1 = int(x->nb[2] / sizeof(float));
    a.ids = static_cast<const int32_t *>(ids->data);     a.ids_nb1 = int(ids->nb[1] / sizeof(int32_t));
    a.w = static_cast<const float *>(weights->data);     a.w_nb1 = int(weights->nb[2] / sizeof(float));
    a.n_used = n_used;
    a.n_tok = n_tok;
    a.pairs = pairs;
    a.limit = limit;
    a.out = dst_aliases_src ? out_tmp.get() : static_cast<float *>(dst->data);
    a.part1 = part1.get(); a.part2 = part2.get(); a.xq2 = xq2.get(); a.xs2 = xs2.get();
    a.sync = exl3_int8_counters(ctx);
    a.k1 = k1; a.n1 = n1;
    a.sh_k2 = sh_k2;
    a.sh_gate_w = sh_gate_w ? sh_gate_w->data : nullptr;
    a.sh_gate_bf16 = sh_gate_w && sh_gate_w->type == GGML_TYPE_BF16;
    a.sh_gate_round_x_bf16 = sh_gate_round_x_bf16;
    if (has_hc_post) {
        a.hc_res = static_cast<const float *>(hc_res->data);
        a.hc_inj = static_cast<const float *>(hc_inj->data);
        a.hc_inj_sp0 = int64_t(hc_inj->nb[0] / sizeof(float));
        a.hc_inj_sp1 = int64_t(hc_inj->nb[1] / sizeof(float));
        a.hc_inj_scale = hc_inj_scale;
    }
    if (mixed) {
        exl3_moe_fused_mix_launch(ctx, a);
    } else {
        switch (bg * 10 + bs) {
            case 20: exl3_moe_fused_launch<2, 2, 0>(ctx, a); break;
            case 22: exl3_moe_fused_launch<2, 2, 2>(ctx, a); break;
            case 24: exl3_moe_fused_launch<2, 2, 4>(ctx, a); break;
            case 30: exl3_moe_fused_launch<3, 3, 0>(ctx, a); break;
            case 33: exl3_moe_fused_launch<3, 3, 3>(ctx, a); break;
            case 34: exl3_moe_fused_launch<3, 3, 4>(ctx, a); break;
            case 40: exl3_moe_fused_launch<4, 4, 0>(ctx, a); break;
            case 44: exl3_moe_fused_launch<4, 4, 4>(ctx, a); break;
            default: GGML_ABORT("unreachable");
        }
    }
    if (dst_aliases_src) {
        CUDA_CHECK(cudaMemcpyAsync(dst->data, a.out, size_t(expected_dst_rows) * k1 * sizeof(float), cudaMemcpyDeviceToDevice, ctx.stream()));
    }
    ggml_cuda_q8_cache_invalidate_range(ctx, dst->data, ggml_cuda_tensor_span_bytes(dst));
    return true;
}

bool ggml_cuda_exl3_moe_fused_relu_sqr(ggml_backend_cuda_context & ctx, const ggml_tensor * up,
        const ggml_tensor * down, float limit, const ggml_tensor * weights, ggml_tensor * dst, bool dst_aliases_src,
        const ggml_tensor * routed_norm_w, float routed_norm_eps) {
    static const bool enabled = [] {
        const char * e = getenv("GGML_EXL3_MOE_FUSED");
        return e == nullptr || atoi(e) != 0;
    }();
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!enabled || GGML_CUDA_CC_IS_AMD(cc) || cc < GGML_CUDA_CC_AMPERE ||
            ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_AMPERE ||
            exl3_int8_mode() == 0 || exl3_int8_mode() == 1) {
        return false;
    }
    if (!up || !down || !weights || !dst ||
            !up->src[0] || !up->src[1] || !up->src[2] || !up->src[3] || !up->src[4] ||
            !down->src[0] || !down->src[2] || !down->src[3] || !down->src[4]) {
        return false;
    }
    if (routed_norm_w != nullptr &&
            (routed_norm_w->type != GGML_TYPE_F32 || !ggml_is_contiguous(routed_norm_w))) {
        return false;
    }
    const ggml_tensor * wu = up->src[0];
    const ggml_tensor * wd = down->src[0];
    const ggml_tensor * x  = up->src[1];
    const ggml_tensor * ids = up->src[2];
    const int n_tok = int(ids->ne[1]);
    if (down->src[2] != ids || n_tok < 1 || n_tok > 8 || ids->ne[2] != 1 || ids->ne[3] != 1 ||
            ids->type != GGML_TYPE_I32 || ids->nb[0] != sizeof(int32_t) || (ids->nb[1] % sizeof(int32_t)) != 0 ||
            x->ne[3] != 1 || x->type != GGML_TYPE_F32 ||
            !((x->ne[1] == 1 && x->ne[2] == n_tok) || (x->ne[1] == n_tok && x->ne[2] == 1))) {
        return false;
    }
    const size_t x_tok_stride_bytes = (x->ne[2] == n_tok) ? x->nb[2] : x->nb[1];
    if (x->nb[0] != sizeof(float) || (x_tok_stride_bytes % sizeof(float)) != 0) {
        return false;
    }
    auto check_mm = [](const ggml_tensor * mm, int & out_k2) -> bool {
        const ggml_tensor * w = mm->src[0];
        ggml_moe_cache_route_table route;
        if (!exl3_mul_mat_id_fast_shape(mm) || ggml_mmid_window_n_local(mm) != 0 ||
                ggml_moe_cache_route_find(w->data, route) ||
                mm->src[3]->type != GGML_TYPE_F16 || mm->src[4]->type != GGML_TYPE_F16 ||
                !ggml_is_contiguous(mm->src[3]) || !ggml_is_contiguous(mm->src[4])) {
            return false;
        }
        if (ggml_cuda_is_exl3_mixed(w->type)) {
            out_k2 = 0;
            return true;
        }
        if (ggml_cuda_is_exl3(w->type) && ggml_cuda_exl3_codebook(w->type) == 2) {
            const int k2 = ggml_exl3_half_bits(w->type);
            if (k2 >= 2 && k2 <= 16) {
                out_k2 = k2;
                return true;
            }
        }
        return false;
    };
    int up_k2 = 0, down_k2 = 0;
    if (!check_mm(up, up_k2) || !check_mm(down, down_k2)) {
        return false;
    }
    const int k1 = int(up->src[4]->ne[0]);
    const int n1 = int(up->src[3]->ne[0]);
    const int n_used = int(ids->ne[0]);
    const int pairs  = n_tok * n_used;
    if (k1 < 128 || k1 > 1024 || (k1 % 128) != 0 || n1 < 128 || (n1 % 128) != 0 ||
            x->ne[0] != k1 ||
            down->src[4]->ne[0] != n1 || down->src[3]->ne[0] != k1 ||
            down->src[3]->ne[1] != up->src[3]->ne[1] ||
            n_used < 1 ||
            weights->type != GGML_TYPE_F32 || weights->ne[0] != 1 || weights->ne[1] != n_used ||
            weights->ne[2] != n_tok || weights->ne[3] != 1 ||
            weights->nb[1] != sizeof(float) || (weights->nb[2] % sizeof(float)) != 0 ||
            dst->ne[0] != k1 || ggml_nrows(dst) != n_tok || !ggml_is_contiguous(dst) ||
            (routed_norm_w != nullptr && ggml_nelements(routed_norm_w) != k1) ||
            size_t(n_tok) * size_t(k1 / 128) > EXL3_INT8_COUNTERS) {
        return false;
    }
    float * rms_sq_ptr = nullptr;
    unsigned int * rms_cnt_ptr = nullptr;
    if (routed_norm_w != nullptr) {
#if defined(GGML_USE_HIP)
        return false;
#else
        constexpr int MAX_RMS_TOK = 16;
        struct exl3_moe_rms_scratch { float * sq = nullptr; unsigned int * cnt = nullptr; };
        static exl3_moe_rms_scratch tbl[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS];
        auto & sc = tbl[ctx.device][ctx.curr_stream_no];
        if (sc.sq == nullptr) {
            cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(ctx.stream(), &st) == cudaSuccess && st != cudaStreamCaptureStatusNone) {
                return false;
            }
            ggml_cuda_set_device(ctx.device);
            void * p = nullptr;
            CUDA_CHECK(cudaMalloc(&p, 2 * MAX_RMS_TOK * sizeof(uint32_t)));
            CUDA_CHECK(cudaMemset(p, 0, 2 * MAX_RMS_TOK * sizeof(uint32_t)));
            sc.sq  = static_cast<float *>(p);
            sc.cnt = reinterpret_cast<unsigned int *>(sc.sq + MAX_RMS_TOK);
        }
        rms_sq_ptr  = sc.sq;
        rms_cnt_ptr = sc.cnt;
#endif
    }
    const int nb1 = n1 / 128;
    const int nb2 = k1 / 128;
    const int kw2 = (nb1 + 3) / 4; // NG_D = 4
    ggml_cuda_pool_alloc<float>    part2(ctx.pool(), size_t(pairs) * kw2 * k1);
    ggml_cuda_pool_alloc<uint32_t> xq2(ctx.pool(), size_t(pairs) * n1);
    ggml_cuda_pool_alloc<float2>   xs2(ctx.pool(), size_t(pairs) * nb1 + 1);
    // In the 2-kernel moe_mix_up_relu_sqr -> moe_mix_down_r pipeline, Stage 1 finishes reading x
    // completely before Stage 2 writes dst (and Stage 2 never reads x since has_shexp is false).
    // Only stage dst via out_tmp if dst overlaps an input read by Stage 2.
    auto overlaps_t = [](const ggml_tensor * a, const ggml_tensor * b) -> bool {
        if (!a || !b || !a->data || !b->data) { return false; }
        const uintptr_t pa = (uintptr_t) a->data;
        const uintptr_t pb = (uintptr_t) b->data;
        const size_t    na = ggml_nbytes(a);
        const size_t    nb = ggml_nbytes(b);
        return pa < pb + nb && pb < pa + na;
    };
    const bool need_out_tmp = dst_aliases_src && (
        overlaps_t(dst, ids) ||
        overlaps_t(dst, weights) ||
        overlaps_t(dst, routed_norm_w) ||
        overlaps_t(dst, wd) ||
        overlaps_t(dst, down->src[3]) ||
        overlaps_t(dst, down->src[4]));
    ggml_cuda_pool_alloc<float>    out_tmp(ctx.pool());
    if (need_out_tmp) {
        out_tmp.alloc(size_t(n_tok) * k1);
    }

    exl3_moe_fused::args a {};
    a.m[0][1] = { static_cast<const uint8_t *>(wu->data), up_k2 ? wu->nb[2] : 0,
                  static_cast<const half *>(up->src[4]->data), static_cast<const half *>(up->src[3]->data), nullptr };
    a.m[0][2] = { static_cast<const uint8_t *>(wd->data), down_k2 ? wd->nb[2] : 0,
                  static_cast<const half *>(down->src[4]->data), static_cast<const half *>(down->src[3]->data), nullptr };
    a.x       = static_cast<const float *>(x->data);
    a.x_nb1   = int(x_tok_stride_bytes / sizeof(float));
    a.ids     = static_cast<const int32_t *>(ids->data);
    a.ids_nb1 = int(ids->nb[1] / sizeof(int32_t));
    a.w       = static_cast<const float *>(weights->data);
    a.w_nb1   = int(weights->nb[2] / sizeof(float));
    a.n_used  = n_used;
    a.n_tok   = n_tok;
    a.pairs   = pairs;
    a.limit   = limit;
    a.out     = need_out_tmp ? out_tmp.get() : static_cast<float *>(dst->data);
    a.part2   = part2.get();
    a.xq2     = xq2.get();
    a.xs2     = xs2.get();
    a.sync    = exl3_int8_counters(ctx);
    a.k1      = k1;
    a.n1      = n1;
    a.up_k2   = up_k2;
    a.down_k2 = down_k2;
    a.routed_norm_w   = routed_norm_w ? static_cast<const float *>(routed_norm_w->data) : nullptr;
    a.routed_norm_eps = routed_norm_eps;
    a.rms_sq          = rms_sq_ptr;
    a.rms_cnt         = rms_cnt_ptr;

    static bool carveout_set[GGML_CUDA_MAX_DEVICES] = {};
    if (!carveout_set[ctx.device]) {
        carveout_set[ctx.device] = true;
        cudaFuncSetAttribute(exl3_moe_fused::moe_mix_up_relu_sqr_kernel<4, 8>,
            cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(exl3_moe_fused::moe_mix_down_r_kernel<4, 4, true>,
            cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    }

    cudaStream_t stream = ctx.stream();
    exl3_moe_fused::moe_mix_up_relu_sqr_kernel<4, 8><<<dim3(pairs, nb1, 1), 128, 0, stream>>>(a);
    exl3_moe_fused::moe_mix_down_r_kernel<4, 4, true><<<dim3(nb2, kw2, pairs), 128, 0, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());

    if (need_out_tmp) {
        CUDA_CHECK(cudaMemcpyAsync(dst->data, a.out, size_t(n_tok) * k1 * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    }
    ggml_cuda_q8_cache_invalidate_range(ctx, dst->data, ggml_cuda_tensor_span_bytes(dst));
    return true;
}

// The cache receives CPU-transformed activations and returns untransformed
// dot products. It needs no NVIDIA MMA instructions; keep its accumulation
// order and F16 codebook rounding identical to the CPU fallback on HIP too.
template<int cb>
__device__ __forceinline__ float exl3_cache_value(uint32_t state) {
#if defined(GGML_USE_HIP)
    if constexpr (cb == 2) {
        const uint32_t x = state * 0x83dcd12du;
        const uint16_t sum = 0x6400 + (x & 255) + ((x >> 8) & 255) +
                             ((x >> 16) & 255) + (x >> 24);
        return __half2float(__float2half_rn(fmaf(__half2float(__ushort_as_half(sum)),
            __half2float(__ushort_as_half(0x1eee)), __half2float(__ushort_as_half(0xc931)))));
    } else {
        uint32_t x = cb == 1 ? state * 0xcbac1fedu : state * 89226354u + 64248484u;
        x = (x & 0x8fff8fffu) ^ 0x3b603b60u;
        return __half2float(__float2half_rn(__half2float(__ushort_as_half(uint16_t(x))) +
                                           __half2float(__ushort_as_half(uint16_t(x >> 16)))));
    }
#else
    return __half2float(exl3::decode_3inst<cb>(state));
#endif
}

template<int bits, int cb>
__global__ void exl3_cache_dot(const uint8_t * weights, const float * activations,
        const int32_t * slots, const int32_t * activation_ids, float * output,
        int k, int n, size_t expert_bytes, int activation_rows) {
    const int col = blockIdx.x*128 + threadIdx.x;
    const int row = blockIdx.y;
    if (col >= n) return;
    const int activation = activation_ids ? activation_ids[row] : row % activation_rows;
    const float * x = activations + size_t(activation)*k;
    const uint8_t * w = weights + size_t(slots[row])*expert_bytes;
    float sum = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 860
    // Expose independent tile loads/decodes without changing the FMA order.
    // SM86 sweeps across expert shapes favor four tiles for mul1 2-4 bit,
    // two for 3inst 8-bit. Other combinations regress on some down shapes.
    constexpr int tile_unroll = cb == 2 && bits >= 2 && bits <= 4 ? 4 :
                               cb == 0 && bits == 8 ? 2 : 1;
#pragma unroll tile_unroll
#endif
    for (int kt = 0; kt < k/16; ++kt) {
        const uint32_t * tile = reinterpret_cast<const uint32_t *>(
            w + (size_t(col/16) * (k/16) + kt) * 32 * bits);
        const int c = col%16;
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int element = ((c%8)*4+(r%8)/2)*8 + r%2 + (r/8)*2 + (c/8)*4;
            const int pos = ((element+1)*bits + 256*bits - 16) % (256*bits);
            const uint64_t words = (uint64_t(tile[pos/32]) << 32) | tile[(pos/32+1) % (8*bits)];
            const uint32_t state = (words >> (48-pos%32)) & 65535;
            sum = fmaf(exl3_cache_value<cb>(state), x[kt*16+r], sum);
        }
    }
    output[size_t(row)*n+col] = sum;
}

template<int bits, int cb>
void exl3_cache_launch(const void * weights, const float * activations,
        const int32_t * slots, const int32_t * activation_ids, float * output,
        int k, int n, size_t expert_bytes, int rows, int activation_rows, cudaStream_t stream) {
    exl3_cache_dot<bits, cb><<<dim3((n+127)/128, rows), 128, 0, stream>>>(
        static_cast<const uint8_t *>(weights), activations, slots, activation_ids,
        output, k, n, expert_bytes, activation_rows);
}

void ggml_cuda_exl3_cache_mmv(const void * weights, ggml_type type,
        const float * activations, const int32_t * slots, const int32_t * activation_ids,
        float * output, int k, int n, size_t expert_bytes, int rows, int activation_rows, cudaStream_t stream) {
    EXL3_DISPATCH(exl3_cache_launch, ggml_exl3_bits(type), ggml_exl3_codebook(type),
        weights, activations, slots, activation_ids, output, k, n, expert_bytes, rows, activation_rows, stream);
}

namespace {

// Extract selected rows from an EXL3 [k, n] tensor (absorbing H_out, svh, H_in, suh) directly
// into compact Q8_0 or Q4_0 rows on GPU. Grid: (n_blks, k / 128), block: 256 (8 warps).
template <int K2, int cb, bool IS_Q4>
__global__ void __launch_bounds__(256) exl3_extract_rows_kernel(
        const uint8_t * __restrict__ data,
        const half    * __restrict__ svh,
        const half    * __restrict__ suh,
        const int32_t * __restrict__ blk_ids,
        const int32_t * __restrict__ blk_off,
        const int32_t * __restrict__ item_j,
        const int32_t * __restrict__ item_dst,
        int k,
        void          * __restrict__ dst) {
    __shared__ half smem[128][129];

    const int warp    = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int b       = int(blockIdx.x);
    const int kg      = int(blockIdx.y);
    const int blk     = blk_ids[b];
    const int k_tiles = k / 16;

    // Step 1: Decode 8x8 tiles (128x128) for Hadamard block `blk` and K-group `kg` into smem.
    const int nt = blk * 8 + warp;
    const int r  = (lane & 3) * 2;
    const int c  = lane >> 2;
    const int r0 = warp * 16 + c;
    const int r8 = r0 + 8;
#pragma unroll
    for (int kt_l = 0; kt_l < 8; ++kt_l) {
        const uint32_t * tp = exl3_tile_hb(data, K2, nt, kg * 8 + kt_l, k_tiles);
        uint32_t w[8];
        exl3_int8::ext8w_hb<K2>(tp, lane << 3, w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]);
        const half2 v01 = exl3_gemv::exl3_decode_pair<cb>(w[0], w[1]);
        const half2 v23 = exl3_gemv::exl3_decode_pair<cb>(w[2], w[3]);
        const half2 v45 = exl3_gemv::exl3_decode_pair<cb>(w[4], w[5]);
        const half2 v67 = exl3_gemv::exl3_decode_pair<cb>(w[6], w[7]);
        const int k0 = kt_l * 16 + r;
        smem[r0][k0]     = __low2half(v01); smem[r0][k0 + 1] = __high2half(v01);
        smem[r0][k0 + 8] = __low2half(v23); smem[r0][k0 + 9] = __high2half(v23);
        smem[r8][k0]     = __low2half(v45); smem[r8][k0 + 1] = __high2half(v45);
        smem[r8][k0 + 8] = __low2half(v67); smem[r8][k0 + 9] = __high2half(v67);
    }
    __syncthreads();

    // Step 2: Apply H_out (had128 / sqrt(128)) along the 128 output rows for each of the 128 columns.
    const int row_base = lane * 4;
    for (int col = warp; col < 128; col += 8) {
        float v0 = __half2float(smem[row_base + 0][col]);
        float v1 = __half2float(smem[row_base + 1][col]);
        float v2 = __half2float(smem[row_base + 2][col]);
        float v3 = __half2float(smem[row_base + 3][col]);
        exl3_had::had128(v0, v1, v2, v3, lane);
        smem[row_base + 0][col] = __float2half_rn(v0 * EXL3_HAD_SCALE);
        smem[row_base + 1][col] = __float2half_rn(v1 * EXL3_HAD_SCALE);
        smem[row_base + 2][col] = __float2half_rn(v2 * EXL3_HAD_SCALE);
        smem[row_base + 3][col] = __float2half_rn(v3 * EXL3_HAD_SCALE);
    }
    __syncthreads();

    // Step 3: For each selected row j in this block, apply H_in + svh * suh and quantize 4 blocks (128 elems).
    const int start    = blk_off[b];
    const int end      = blk_off[b + 1];
    const int col_base = lane * 4;
    const half2 su01   = *reinterpret_cast<const half2 *>(suh + kg * 128 + col_base);
    const half2 su23   = *reinterpret_cast<const half2 *>(suh + kg * 128 + col_base + 2);
    const float u0     = __low2float(su01)  * EXL3_HAD_SCALE;
    const float u1     = __high2float(su01) * EXL3_HAD_SCALE;
    const float u2     = __low2float(su23)  * EXL3_HAD_SCALE;
    const float u3     = __high2float(su23) * EXL3_HAD_SCALE;

    for (int idx = start + warp; idx < end; idx += 8) {
        const int j        = item_j[idx];
        const int dst_slot = item_dst[idx];
        float v0 = __half2float(smem[j][col_base + 0]);
        float v1 = __half2float(smem[j][col_base + 1]);
        float v2 = __half2float(smem[j][col_base + 2]);
        float v3 = __half2float(smem[j][col_base + 3]);
        exl3_had::had128(v0, v1, v2, v3, lane);
        const float sv = __half2float(svh[blk * 128 + j]);
        v0 *= sv * u0;
        v1 *= sv * u1;
        v2 *= sv * u2;
        v3 *= sv * u3;

        if constexpr (IS_Q4) {
            float mx = v0;
            if (fabsf(v1) > fabsf(mx)) mx = v1;
            if (fabsf(v2) > fabsf(mx)) mx = v2;
            if (fabsf(v3) > fabsf(mx)) mx = v3;
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) {
                const float omx = __shfl_xor_sync(0xffffffffu, mx, o);
                if (fabsf(omx) > fabsf(mx)) mx = omx;
            }
            // Equal-magnitude extrema can have opposite signs. Use the
            // same signed scale as the lane that writes the block header.
            mx = __shfl_sync(0xffffffffu, mx, lane & ~7);
            const float d  = mx / -8.0f;
            const float id = d != 0.0f ? (1.0f / d) : 0.0f;
            auto q4 = [&](float v) -> uint32_t {
                const int q = __float2int_rd(v * id + 8.5f);
                return uint32_t(max(0, min(15, q)));
            };
            const uint32_t p0 = q4(v0), p1 = q4(v1), p2 = q4(v2), p3 = q4(v3);
            const uint32_t h0 = __shfl_xor_sync(0xffffffffu, p0, 4);
            const uint32_t h1 = __shfl_xor_sync(0xffffffffu, p1, 4);
            const uint32_t h2 = __shfl_xor_sync(0xffffffffu, p2, 4);
            const uint32_t h3 = __shfl_xor_sync(0xffffffffu, p3, 4);
            block_q4_0 * out_b = reinterpret_cast<block_q4_0 *>(dst) + size_t(dst_slot) * (k / 32) + kg * 4 + (lane >> 3);
            if ((lane & 7) == 0) {
                out_b->d = __float2half_rn(d);
            }
            if ((lane & 7) < 4) {
                const int j0 = (lane & 3) * 4;
                out_b->qs[j0 + 0] = uint8_t(p0 | (h0 << 4));
                out_b->qs[j0 + 1] = uint8_t(p1 | (h1 << 4));
                out_b->qs[j0 + 2] = uint8_t(p2 | (h2 << 4));
                out_b->qs[j0 + 3] = uint8_t(p3 | (h3 << 4));
            }
        } else {
            float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            const float d  = amax / 127.0f;
            const float id = d > 0.0f ? (1.0f / d) : 0.0f;
            block_q8_0 * out_b = reinterpret_cast<block_q8_0 *>(dst) + size_t(dst_slot) * (k / 32) + kg * 4 + (lane >> 3);
            if ((lane & 7) == 0) {
                out_b->d = __float2half_rn(d);
            }
            const int j0 = (lane & 7) * 4;
            out_b->qs[j0 + 0] = int8_t(max(-127, min(127, __float2int_rn(v0 * id))));
            out_b->qs[j0 + 1] = int8_t(max(-127, min(127, __float2int_rn(v1 * id))));
            out_b->qs[j0 + 2] = int8_t(max(-127, min(127, __float2int_rn(v2 * id))));
            out_b->qs[j0 + 3] = int8_t(max(-127, min(127, __float2int_rn(v3 * id))));
        }
    }
}

template <int K2, bool IS_Q4>
static bool exl3_extract_rows_launch(
        const void * src_exl3, int cb, const void * svh, const void * suh,
        const int32_t * d_blk_ids, const int32_t * d_blk_off,
        const int32_t * d_item_j, const int32_t * d_item_dst,
        int n_blks, int k, void * dst) {
    const dim3 grid(unsigned(n_blks), unsigned(k / 128), 1);
    switch (cb) {
        case 2:
            exl3_extract_rows_kernel<K2, 2, IS_Q4><<<grid, 256>>>(
                static_cast<const uint8_t *>(src_exl3), static_cast<const half *>(svh), static_cast<const half *>(suh),
                d_blk_ids, d_blk_off, d_item_j, d_item_dst, k, dst);
            return true;
        case 1:
            exl3_extract_rows_kernel<K2, 1, IS_Q4><<<grid, 256>>>(
                static_cast<const uint8_t *>(src_exl3), static_cast<const half *>(svh), static_cast<const half *>(suh),
                d_blk_ids, d_blk_off, d_item_j, d_item_dst, k, dst);
            return true;
        case 0:
            exl3_extract_rows_kernel<K2, 0, IS_Q4><<<grid, 256>>>(
                static_cast<const uint8_t *>(src_exl3), static_cast<const half *>(svh), static_cast<const half *>(suh),
                d_blk_ids, d_blk_off, d_item_j, d_item_dst, k, dst);
            return true;
        default:
            return false;
    }
}

} // namespace

extern "C" bool ggml_cuda_exl3_extract_rows_v2(
        const void    * src_exl3,
        int             src_type,
        const void    * svh,
        const void    * suh,
        int64_t         k,
        int64_t         n,
        const int32_t * h_src_rows,
        const int32_t * h_dst_rows,
        int64_t         n_upd,
        void          * dst,
        int             dst_type,
        int64_t         dst_rows) {
    if (!src_exl3 || !svh || !suh || !h_src_rows || !dst || n_upd <= 0 ||
            k <= 0 || k / 128 > 65535 || (k % 128) != 0 || n <= 0 || n > INT32_MAX ||
            (n % 128) != 0 || n_upd > dst_rows || dst_rows > INT32_MAX) {
        return false;
    }
    const ggml_type st = static_cast<ggml_type>(src_type);
    const ggml_type dt = static_cast<ggml_type>(dst_type);
    if (!ggml_cuda_is_exl3(st) || ggml_cuda_is_exl3_mixed(st)) {
        return false;
    }
    if (dt != GGML_TYPE_Q8_0 && dt != GGML_TYPE_Q4_0) {
        return false;
    }
    const int k2 = ggml_cuda_exl3_half_bits(st);
    const int cb = ggml_cuda_exl3_codebook(st);
    if (k2 != 8 && k2 != 10 && k2 != 12 && k2 != 16) {
        return false;
    }

    // Group requested rows by 128-row Hadamard block so each 128x128 EXL3 tile is decoded once.
    struct row_pair { int32_t src; int32_t dst; };
    std::vector<row_pair> pairs((size_t) n_upd);
    for (int64_t i = 0; i < n_upd; ++i) {
        const int32_t sr = h_src_rows[i];
        const int32_t dr = h_dst_rows ? h_dst_rows[i] : int32_t(i);
        if (sr < 0 || sr >= n || dr < 0 || dr >= dst_rows) {
            return false;
        }
        pairs[(size_t) i] = { sr, dr };
    }
    std::sort(pairs.begin(), pairs.end(), [](const row_pair & a, const row_pair & b) {
        return a.src < b.src;
    });

    std::vector<int32_t> h_blk_ids;
    std::vector<int32_t> h_blk_off;
    std::vector<int32_t> h_item_j((size_t) n_upd);
    std::vector<int32_t> h_item_dst((size_t) n_upd);
    h_blk_ids.reserve(std::min<size_t>((size_t) n_upd, (size_t) (n / 128)));
    h_blk_off.reserve(std::min<size_t>((size_t) n_upd, (size_t) (n / 128)) + 1);
    for (int64_t i = 0; i < n_upd; ++i) {
        const int32_t blk = pairs[(size_t) i].src >> 7;
        if (h_blk_ids.empty() || h_blk_ids.back() != blk) {
            h_blk_ids.push_back(blk);
            h_blk_off.push_back(int32_t(i));
        }
        h_item_j[(size_t) i]   = pairs[(size_t) i].src & 127;
        h_item_dst[(size_t) i] = pairs[(size_t) i].dst;
    }
    h_blk_off.push_back(int32_t(n_upd));

    const int n_blks = int(h_blk_ids.size());
    const size_t n_ints = size_t(n_blks) + size_t(n_blks + 1) + size_t(n_upd) * 2;
    std::vector<int32_t> h_pack;
    h_pack.reserve(n_ints);
    h_pack.insert(h_pack.end(), h_blk_ids.begin(), h_blk_ids.end());
    h_pack.insert(h_pack.end(), h_blk_off.begin(), h_blk_off.end());
    h_pack.insert(h_pack.end(), h_item_j.begin(), h_item_j.end());
    h_pack.insert(h_pack.end(), h_item_dst.begin(), h_item_dst.end());

    int prev_dev = -1;
    cudaPointerAttributes attr{};
    if (cudaPointerGetAttributes(&attr, dst) != cudaSuccess || attr.type != cudaMemoryTypeDevice ||
        cudaGetDevice(&prev_dev) != cudaSuccess) {
        return false;
    }
    if (prev_dev == attr.device) {
        prev_dev = -1;
    } else if (cudaSetDevice(attr.device) != cudaSuccess) {
        return false;
    }

    int32_t * d_pack = nullptr;
    cudaError_t err = cudaMalloc(&d_pack, n_ints * sizeof(int32_t));
    bool ok = false;
    if (err == cudaSuccess) {
        err = cudaMemcpy(d_pack, h_pack.data(), n_ints * sizeof(int32_t), cudaMemcpyHostToDevice);
        if (err == cudaSuccess && cudaGetLastError() == cudaSuccess) {
            const int32_t * d_blk_ids  = d_pack;
            const int32_t * d_blk_off  = d_blk_ids  + n_blks;
            const int32_t * d_item_j   = d_blk_off  + (n_blks + 1);
            const int32_t * d_item_dst = d_item_j   + n_upd;
            const bool is_q4 = (dt == GGML_TYPE_Q4_0);
            if (is_q4) {
                switch (k2) {
                    case 8:  ok = exl3_extract_rows_launch<8,  true>(src_exl3, cb, svh, suh, d_blk_ids, d_blk_off, d_item_j, d_item_dst, n_blks, int(k), dst); break;
                    case 10: ok = exl3_extract_rows_launch<10, true>(src_exl3, cb, svh, suh, d_blk_ids, d_blk_off, d_item_j, d_item_dst, n_blks, int(k), dst); break;
                    case 12: ok = exl3_extract_rows_launch<12, true>(src_exl3, cb, svh, suh, d_blk_ids, d_blk_off, d_item_j, d_item_dst, n_blks, int(k), dst); break;
                    case 16: ok = exl3_extract_rows_launch<16, true>(src_exl3, cb, svh, suh, d_blk_ids, d_blk_off, d_item_j, d_item_dst, n_blks, int(k), dst); break;
                    default: break;
                }
            } else {
                switch (k2) {
                    case 8:  ok = exl3_extract_rows_launch<8,  false>(src_exl3, cb, svh, suh, d_blk_ids, d_blk_off, d_item_j, d_item_dst, n_blks, int(k), dst); break;
                    case 10: ok = exl3_extract_rows_launch<10, false>(src_exl3, cb, svh, suh, d_blk_ids, d_blk_off, d_item_j, d_item_dst, n_blks, int(k), dst); break;
                    case 12: ok = exl3_extract_rows_launch<12, false>(src_exl3, cb, svh, suh, d_blk_ids, d_blk_off, d_item_j, d_item_dst, n_blks, int(k), dst); break;
                    case 16: ok = exl3_extract_rows_launch<16, false>(src_exl3, cb, svh, suh, d_blk_ids, d_blk_off, d_item_j, d_item_dst, n_blks, int(k), dst); break;
                    default: break;
                }
            }
            if (ok) {
                // A launch failure wrote nothing. An execution fault may have
                // partially overwritten live rows: don't resume with stale IDs.
                ok = cudaGetLastError() == cudaSuccess;
                if (ok) {
                    CUDA_CHECK(cudaStreamSynchronize(0));
                }
            }
        }
        cudaFree(d_pack);
    }

    if (prev_dev >= 0) {
        cudaSetDevice(prev_dev);
    }
    return ok;
}
