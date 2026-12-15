#include "nvfp4-split.cuh"
#include "ggml-cuda/common.cuh"
#include "ggml-impl.h"
#include "mmvq.cuh"
#include "unary.cuh"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <mutex>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 12080

template <bool USE_L2_256B = false>
static __device__ __forceinline__ uint4 nvfp4_split_ld_u128(const uint4 * p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    uint4 v;
    if constexpr (USE_L2_256B) {
        asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
            : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    } else {
        asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
            : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    }
    return v;
#else
    return __ldcs(p);
#endif
}

template <bool USE_L2_256B = false>
static __device__ __forceinline__ uint16_t nvfp4_split_ld_u16(const uint16_t * p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    uint16_t v;
    if constexpr (USE_L2_256B) {
        asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(v) : "l"(p));
    } else {
        asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(v) : "l"(p));
    }
    return v;
#else
    return __ldcs(p);
#endif
}

static __device__ __forceinline__ __half2 nvfp4_split_e2m1x2_raw_half2(uint32_t byte_val) {
    // Raw E2M1 bits placed at FP16 [11:9] represent exact_value * 2^-14 (including subnormal 0.5).
    const uint32_t s   = ((byte_val & 0x08U) << 12) | ((byte_val & 0x80U) << 24);
    const uint32_t em  = ((byte_val & 0x07U) <<  9) | ((byte_val & 0x70U) << 21);
    const uint32_t raw = s | em;
    return *reinterpret_cast<const __half2 *>(&raw);
}

static __device__ __forceinline__ __half2 nvfp4_split_fp8_scales_x128_half2(uint8_t d0_raw, uint8_t d1_raw) {
    // Fast exact dual E4M3FN -> FP16x2(d * 128.0h) in a single HMUL2 (weights never store E4M3 NaN).
    const uint32_t c0  = (uint32_t) d0_raw;
    const uint32_t c1  = (uint32_t) d1_raw;
    const uint32_t s   = ((c0 & 0x80U) << 8) | ((c1 & 0x80U) << 24);
    const uint32_t em  = ((c0 & 0x7FU) << 7) | ((c1 & 0x7FU) << 23);
    const uint32_t raw = s | em;
    constexpr uint32_t k32768 = 0x78007800U;
    return __hmul2(*reinterpret_cast<const __half2 *>(&raw),
                   *reinterpret_cast<const __half2 *>(&k32768));
}

static __device__ __forceinline__ __half2 nvfp4_split_fp8_scales_x32_half2(uint8_t d0_raw, uint8_t d1_raw) {
    // Dual E4M3FN -> FP16x2(d * 32.0h) for periodic-FP32-flush FP16-accumulate MMA on sm_86/sm_89:
    // keeps max |w * d * 2^-9| <= 5.25 so 64-element BK accumulation cannot overflow FP16.
    const uint32_t c0  = (uint32_t) d0_raw;
    const uint32_t c1  = (uint32_t) d1_raw;
    const uint32_t s   = ((c0 & 0x80U) << 8) | ((c1 & 0x80U) << 24);
    const uint32_t em  = ((c0 & 0x7FU) << 7) | ((c1 & 0x7FU) << 23);
    const uint32_t raw = s | em;
    constexpr uint32_t k8192 = 0x70007000U;
    return __hmul2(*reinterpret_cast<const __half2 *>(&raw),
                   *reinterpret_cast<const __half2 *>(&k8192));
}

static __device__ __noinline__ float nvfp4_split_dot32_f32_cold(uint4 q, uint16_t s, const float * __restrict__ xf) {
    // Full FP64-accumulated dot fallback taken ONLY when amax(x) > 1024: preserves exact
    // physical scaling across the entire finite FP32 dynamic range (neither w*x overflow before
    // applying small E4M3 block scales nor tiny-term underflow is possible in IEEE double).
    const __half2 sc = nvfp4_split_fp8_scales_x128_half2((uint8_t) (s & 0xFFU), (uint8_t) (s >> 8));
    const float2 sc_f = __half22float2(sc);
    const double sc0 = (double) sc_f.x * (1.0 / 128.0);
    const double sc1 = (double) sc_f.y * (1.0 / 128.0);
    const float4 * x4 = reinterpret_cast<const float4 *>(xf);
    auto acc_u32 = [&](uint32_t qw, int idx, double & acc) {
        const float4 xv0 = x4[idx];
        const float2 w0  = __half22float2(nvfp4_split_e2m1x2_raw_half2(qw      ));
        const float2 w1  = __half22float2(nvfp4_split_e2m1x2_raw_half2(qw >>  8));
        acc = fma((double) w0.x * 16384.0, (double) xv0.x, acc);
        acc = fma((double) w0.y * 16384.0, (double) xv0.y, acc);
        acc = fma((double) w1.x * 16384.0, (double) xv0.z, acc);
        acc = fma((double) w1.y * 16384.0, (double) xv0.w, acc);
        const float4 xv1 = x4[idx + 1];
        const float2 w2  = __half22float2(nvfp4_split_e2m1x2_raw_half2(qw >> 16));
        const float2 w3  = __half22float2(nvfp4_split_e2m1x2_raw_half2(qw >> 24));
        acc = fma((double) w2.x * 16384.0, (double) xv1.x, acc);
        acc = fma((double) w2.y * 16384.0, (double) xv1.y, acc);
        acc = fma((double) w3.x * 16384.0, (double) xv1.z, acc);
        acc = fma((double) w3.y * 16384.0, (double) xv1.w, acc);
    };
    double acc0 = 0.0;
    acc_u32(q.x, 0, acc0);
    acc_u32(q.y, 2, acc0);
    double acc1 = 0.0;
    acc_u32(q.z, 4, acc1);
    acc_u32(q.w, 6, acc1);
    return (float) fma(sc0, acc0, sc1 * acc1);
}

static __device__ __forceinline__ float nvfp4_split_dot32_hfma2(uint4 q, uint16_t s, const __half2 * __restrict__ xh) {
    // Callers guarantee |xh[k]| <= 1024.0h (via per-vector amax_x pre-scaling when amax_x > 1024),
    // so every 8-pair sum is bounded by 8 * 6.0 * 1024.0 = 49,152 < 65,504 (FP16 max) and can
    // never overflow FP16 for any finite FP32 activation vector.
    constexpr uint32_t k16384_raw = 0x74007400U;
    const __half2 k16384 = *reinterpret_cast<const __half2 *>(&k16384_raw);
    const __half2 sc = nvfp4_split_fp8_scales_x128_half2((uint8_t) (s & 0xFFU), (uint8_t) (s >> 8));
    const float2 sc_f = __half22float2(sc);

    __half2 acc0 = __hmul2(__hmul2(nvfp4_split_e2m1x2_raw_half2(q.x      ), k16384), xh[0]);
    acc0 = __hfma2(__hmul2(nvfp4_split_e2m1x2_raw_half2(q.x >>  8), k16384), xh[1], acc0);
    acc0 = __hfma2(__hmul2(nvfp4_split_e2m1x2_raw_half2(q.x >> 16), k16384), xh[2], acc0);
    acc0 = __hfma2(__hmul2(nvfp4_split_e2m1x2_raw_half2(q.x >> 24), k16384), xh[3], acc0);
    acc0 = __hfma2(__hmul2(nvfp4_split_e2m1x2_raw_half2(q.y      ), k16384), xh[4], acc0);
    acc0 = __hfma2(__hmul2(nvfp4_split_e2m1x2_raw_half2(q.y >>  8), k16384), xh[5], acc0);
    acc0 = __hfma2(__hmul2(nvfp4_split_e2m1x2_raw_half2(q.y >> 16), k16384), xh[6], acc0);
    acc0 = __hfma2(__hmul2(nvfp4_split_e2m1x2_raw_half2(q.y >> 24), k16384), xh[7], acc0);

    __half2 acc1 = __hmul2(__hmul2(nvfp4_split_e2m1x2_raw_half2(q.z      ), k16384), xh[8]);
    acc1 = __hfma2(__hmul2(nvfp4_split_e2m1x2_raw_half2(q.z >>  8), k16384), xh[9], acc1);
    acc1 = __hfma2(__hmul2(nvfp4_split_e2m1x2_raw_half2(q.z >> 16), k16384), xh[10], acc1);
    acc1 = __hfma2(__hmul2(nvfp4_split_e2m1x2_raw_half2(q.z >> 24), k16384), xh[11], acc1);
    acc1 = __hfma2(__hmul2(nvfp4_split_e2m1x2_raw_half2(q.w      ), k16384), xh[12], acc1);
    acc1 = __hfma2(__hmul2(nvfp4_split_e2m1x2_raw_half2(q.w >>  8), k16384), xh[13], acc1);
    acc1 = __hfma2(__hmul2(nvfp4_split_e2m1x2_raw_half2(q.w >> 16), k16384), xh[14], acc1);
    acc1 = __hfma2(__hmul2(nvfp4_split_e2m1x2_raw_half2(q.w >> 24), k16384), xh[15], acc1);

    const float2 f0 = __half22float2(acc0);
    const float2 f1 = __half22float2(acc1);
    return fmaf(sc_f.x, f0.x + f0.y, sc_f.y * (f1.x + f1.y));
}

static __device__ __forceinline__ void nvfp4_split_load_x32_f16frag(
        const __half * __restrict__ xp_h, uint4 (&xq)[4]) {
    if (xp_h) {
        const uint4 * qp = reinterpret_cast<const uint4 *>(xp_h);
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            xq[w] = qp[w];
        }
    } else {
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            xq[w] = make_uint4(0U, 0U, 0U, 0U);
        }
    }
}

static __device__ __forceinline__ void nvfp4_split_mma_chunk32_f16frag(
        uint4 q0, uint16_t s0_raw,
        uint4 q1, uint16_t s1_raw,
        const uint4 (&xq)[4],
        float & c0, float & c1, float & c2, float & c3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    const __half2 s0   = nvfp4_split_fp8_scales_x128_half2((uint8_t) (s0_raw & 0xFFU), (uint8_t) (s0_raw >> 8));
    const __half2 s1   = nvfp4_split_fp8_scales_x128_half2((uint8_t) (s1_raw & 0xFFU), (uint8_t) (s1_raw >> 8));
    const __half2 s0lo = __low2half2(s0);
    const __half2 s0hi = __high2half2(s0);
    const __half2 s1lo = __low2half2(s1);
    const __half2 s1hi = __high2half2(s1);
    const uint32_t w0[4] = { q0.x, q0.y, q0.z, q0.w };
    const uint32_t w1[4] = { q1.x, q1.y, q1.z, q1.w };
    auto mma_pair = [&](uint32_t b0_w, uint32_t b1_w, __half2 sc0, __half2 sc1, uint32_t bx0, uint32_t bx1) {
        const __half2 ha0 = __hmul2(nvfp4_split_e2m1x2_raw_half2(b0_w     ), sc0);
        const __half2 ha2 = __hmul2(nvfp4_split_e2m1x2_raw_half2(b0_w >> 8), sc0);
        const __half2 ha1 = __hmul2(nvfp4_split_e2m1x2_raw_half2(b1_w     ), sc1);
        const __half2 ha3 = __hmul2(nvfp4_split_e2m1x2_raw_half2(b1_w >> 8), sc1);
        const uint32_t a0 = *reinterpret_cast<const uint32_t *>(&ha0);
        const uint32_t a1 = *reinterpret_cast<const uint32_t *>(&ha1);
        const uint32_t a2 = *reinterpret_cast<const uint32_t *>(&ha2);
        const uint32_t a3 = *reinterpret_cast<const uint32_t *>(&ha3);
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
            : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bx0), "r"(bx1));
    };
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const __half2 sc0 = (w < 2) ? s0lo : s0hi;
        const __half2 sc1 = (w < 2) ? s1lo : s1hi;
        mma_pair(w0[w] & 0xFFFFU, w1[w] & 0xFFFFU, sc0, sc1, xq[w].x, xq[w].y);
        mma_pair(w0[w] >> 16,     w1[w] >> 16,     sc0, sc1, xq[w].z, xq[w].w);
    }
#else
    GGML_UNUSED_VARS(q0, s0_raw, q1, s1_raw, xq, c0, c1, c2, c3);
#endif
}

static __device__ __forceinline__ void nvfp4_split_mma_chunk32_f16ptr(
        uint4 q0, uint16_t s0_raw,
        uint4 q1, uint16_t s1_raw,
        const __half * __restrict__ xp_h,
        float & c0, float & c1, float & c2, float & c3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    const __half2 s0   = nvfp4_split_fp8_scales_x128_half2((uint8_t) (s0_raw & 0xFFU), (uint8_t) (s0_raw >> 8));
    const __half2 s1   = nvfp4_split_fp8_scales_x128_half2((uint8_t) (s1_raw & 0xFFU), (uint8_t) (s1_raw >> 8));
    const __half2 s0lo = __low2half2(s0);
    const __half2 s0hi = __high2half2(s0);
    const __half2 s1lo = __low2half2(s1);
    const __half2 s1hi = __high2half2(s1);
    const uint32_t w0[4] = { q0.x, q0.y, q0.z, q0.w };
    const uint32_t w1[4] = { q1.x, q1.y, q1.z, q1.w };
    const uint4 * qp = reinterpret_cast<const uint4 *>(xp_h);
    auto mma_pair = [&](uint32_t b0_w, uint32_t b1_w, __half2 sc0, __half2 sc1, uint32_t bx0, uint32_t bx1) {
        const __half2 ha0 = __hmul2(nvfp4_split_e2m1x2_raw_half2(b0_w     ), sc0);
        const __half2 ha2 = __hmul2(nvfp4_split_e2m1x2_raw_half2(b0_w >> 8), sc0);
        const __half2 ha1 = __hmul2(nvfp4_split_e2m1x2_raw_half2(b1_w     ), sc1);
        const __half2 ha3 = __hmul2(nvfp4_split_e2m1x2_raw_half2(b1_w >> 8), sc1);
        const uint32_t a0 = *reinterpret_cast<const uint32_t *>(&ha0);
        const uint32_t a1 = *reinterpret_cast<const uint32_t *>(&ha1);
        const uint32_t a2 = *reinterpret_cast<const uint32_t *>(&ha2);
        const uint32_t a3 = *reinterpret_cast<const uint32_t *>(&ha3);
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
            : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bx0), "r"(bx1));
    };
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const __half2 sc0 = (w < 2) ? s0lo : s0hi;
        const __half2 sc1 = (w < 2) ? s1lo : s1hi;
        const uint4 xq = qp ? qp[w] : make_uint4(0U, 0U, 0U, 0U);
        mma_pair(w0[w] & 0xFFFFU, w1[w] & 0xFFFFU, sc0, sc1, xq.x, xq.y);
        mma_pair(w0[w] >> 16,     w1[w] >> 16,     sc0, sc1, xq.z, xq.w);
    }
#else
    GGML_UNUSED_VARS(q0, s0_raw, q1, s1_raw, xp_h, c0, c1, c2, c3);
#endif
}

static __device__ __forceinline__ void nvfp4_split_mma_chunk32_f32ptr(
        uint4 q0, uint16_t s0_raw,
        uint4 q1, uint16_t s1_raw,
        const float * __restrict__ xp_f,
        float & c0, float & c1, float & c2, float & c3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    const __half2 s0   = nvfp4_split_fp8_scales_x128_half2((uint8_t) (s0_raw & 0xFFU), (uint8_t) (s0_raw >> 8));
    const __half2 s1   = nvfp4_split_fp8_scales_x128_half2((uint8_t) (s1_raw & 0xFFU), (uint8_t) (s1_raw >> 8));
    const __half2 s0lo = __low2half2(s0);
    const __half2 s0hi = __high2half2(s0);
    const __half2 s1lo = __low2half2(s1);
    const __half2 s1hi = __high2half2(s1);
    const uint32_t w0[4] = { q0.x, q0.y, q0.z, q0.w };
    const uint32_t w1[4] = { q1.x, q1.y, q1.z, q1.w };
    const float4 * fp = reinterpret_cast<const float4 *>(xp_f);
    auto mma_pair = [&](uint32_t b0_w, uint32_t b1_w, __half2 sc0, __half2 sc1, uint32_t bx0, uint32_t bx1) {
        const __half2 ha0 = __hmul2(nvfp4_split_e2m1x2_raw_half2(b0_w     ), sc0);
        const __half2 ha2 = __hmul2(nvfp4_split_e2m1x2_raw_half2(b0_w >> 8), sc0);
        const __half2 ha1 = __hmul2(nvfp4_split_e2m1x2_raw_half2(b1_w     ), sc1);
        const __half2 ha3 = __hmul2(nvfp4_split_e2m1x2_raw_half2(b1_w >> 8), sc1);
        const uint32_t a0 = *reinterpret_cast<const uint32_t *>(&ha0);
        const uint32_t a1 = *reinterpret_cast<const uint32_t *>(&ha1);
        const uint32_t a2 = *reinterpret_cast<const uint32_t *>(&ha2);
        const uint32_t a3 = *reinterpret_cast<const uint32_t *>(&ha3);
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
            : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bx0), "r"(bx1));
    };
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const __half2 sc0 = (w < 2) ? s0lo : s0hi;
        const __half2 sc1 = (w < 2) ? s1lo : s1hi;
        uint32_t bx0 = 0U, bx1 = 0U, bx2 = 0U, bx3 = 0U;
        if (fp) {
            const float4 v0 = fp[2 * w + 0];
            const float4 v1 = fp[2 * w + 1];
            const __half2 h0 = __float22half2_rn(make_float2(v0.x, v0.y));
            const __half2 h1 = __float22half2_rn(make_float2(v0.z, v0.w));
            const __half2 h2 = __float22half2_rn(make_float2(v1.x, v1.y));
            const __half2 h3 = __float22half2_rn(make_float2(v1.z, v1.w));
            bx0 = *reinterpret_cast<const uint32_t *>(&h0);
            bx1 = *reinterpret_cast<const uint32_t *>(&h1);
            bx2 = *reinterpret_cast<const uint32_t *>(&h2);
            bx3 = *reinterpret_cast<const uint32_t *>(&h3);
        }
        mma_pair(w0[w] & 0xFFFFU, w1[w] & 0xFFFFU, sc0, sc1, bx0, bx1);
        mma_pair(w0[w] >> 16,     w1[w] >> 16,     sc0, sc1, bx2, bx3);
    }
#else
    GGML_UNUSED_VARS(q0, s0_raw, q1, s1_raw, xp_f, c0, c1, c2, c3);
#endif
}

static __global__ void nvfp4_split_f32_to_f16_kernel(
        const float * __restrict__ src, __half * __restrict__ dst, int64_t n4, int64_t K4, int64_t s12_4,
        int cb_x, const void * __restrict__ shgate_w_ptr, float * __restrict__ dst_shgate,
        int K, bool shexp_bf16) {
    if ((int) blockIdx.x < cb_x) {
        const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= n4) {
            return;
        }
        const int64_t t  = idx / K4;
        const int64_t c4 = idx - t * K4;
        const float4 v = reinterpret_cast<const float4 *>(src)[t * s12_4 + c4];
        const __half2 h0 = __float22half2_rn(make_float2(v.x, v.y));
        const __half2 h1 = __float22half2_rn(make_float2(v.z, v.w));
        uint2 u;
        u.x = *reinterpret_cast<const uint32_t *>(&h0);
        u.y = *reinterpret_cast<const uint32_t *>(&h1);
        reinterpret_cast<uint2 *>(dst)[idx] = u;
        return;
    }
    // Piggybacked shared-expert gate sigmoid(dot(shgate_w, x[tok])) on idle SMs (zero marginal launch cost).
    const int tok  = (int) blockIdx.x - cb_x;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float * x_row = src + (int64_t) tok * (s12_4 << 2);
    float sum = 0.0f;
    if ((K & 3) == 0 && (((uintptr_t) x_row & 15U) == 0U) &&
            (((uintptr_t) shgate_w_ptr & (shexp_bf16 ? 7U : 15U)) == 0U)) {
        const int n4_k = K >> 2;
        const float4 * x4 = reinterpret_cast<const float4 *>(x_row);
        if (shexp_bf16) {
            const uint2 * w4 = reinterpret_cast<const uint2 *>(shgate_w_ptr);
            for (int c = tid; c < n4_k; c += 256) {
                const uint2  wu = w4[c];
                const float2 w0 = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162 *>(&wu.x));
                const float2 w1 = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162 *>(&wu.y));
                const float4 tx = x4[c];
                sum = fmaf(w0.x, tx.x, sum);
                sum = fmaf(w0.y, tx.y, sum);
                sum = fmaf(w1.x, tx.z, sum);
                sum = fmaf(w1.y, tx.w, sum);
            }
        } else {
            const float4 * w4 = reinterpret_cast<const float4 *>(shgate_w_ptr);
            for (int c = tid; c < n4_k; c += 256) {
                const float4 tw = w4[c];
                const float4 tx = x4[c];
                sum = fmaf(tw.x, tx.x, sum);
                sum = fmaf(tw.y, tx.y, sum);
                sum = fmaf(tw.z, tx.z, sum);
                sum = fmaf(tw.w, tx.w, sum);
            }
        }
    } else {
        for (int c = tid; c < K; c += 256) {
            const float w = shexp_bf16
                ? __bfloat162float(reinterpret_cast<const nv_bfloat16 *>(shgate_w_ptr)[c])
                : reinterpret_cast<const float *>(shgate_w_ptr)[c];
            sum = fmaf(w, x_row[c], sum);
        }
    }
    sum = warp_reduce_sum(sum);
    __shared__ float s_w[8];
    if (lane == 0) {
        s_w[warp] = sum;
    }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_w[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) {
            dst_shgate[tok] = 1.0f / (1.0f + expf(-v));
        }
    }
}

// -----------------------------------------------------------------------------
// In-place repack / unpack kernels (per expert slice: block_nvfp4 <-> split)
// -----------------------------------------------------------------------------
static __global__ void nvfp4_block_to_split_expert_kernel(
        const block_nvfp4 * __restrict__ src_exp,
        uint8_t * __restrict__ dst_base,
        int64_t nrows, int64_t nblk_row, int64_t codes_bytes, int64_t expert_bytes) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total_blk = nrows * nblk_row;
    if (idx >= total_blk) {
        return;
    }
    const int64_t e_off = (int64_t) blockIdx.y;
    const block_nvfp4 * src_e = src_exp + e_off * total_blk;
    uint8_t * dst_e      = dst_base + e_off * expert_bytes;
    uint8_t * dst_codes  = dst_e;
    uint8_t * dst_scales = dst_e + codes_bytes;
    const int64_t r  = idx / nblk_row;
    const int64_t kb = idx - r * nblk_row;
    const block_nvfp4 blk = src_e[idx];
    uint8_t * sc_out = dst_scales + r * (nblk_row * 4) + kb * 4;
    uint8_t * cd_out = dst_codes  + r * (nblk_row * 32) + kb * 32;
#pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
        sc_out[sub] = blk.d[sub];
        const uint8_t * qs = blk.qs + sub * 8;
        uint8_t * out = cd_out + sub * 8;
        out[0] = (uint8_t) ((qs[0] & 0x0FU) | ((qs[1] & 0x0FU) << 4));
        out[1] = (uint8_t) ((qs[2] & 0x0FU) | ((qs[3] & 0x0FU) << 4));
        out[2] = (uint8_t) ((qs[4] & 0x0FU) | ((qs[5] & 0x0FU) << 4));
        out[3] = (uint8_t) ((qs[6] & 0x0FU) | ((qs[7] & 0x0FU) << 4));
        out[4] = (uint8_t) ((qs[0] >> 4)    | (qs[1] & 0xF0U));
        out[5] = (uint8_t) ((qs[2] >> 4)    | (qs[3] & 0xF0U));
        out[6] = (uint8_t) ((qs[4] >> 4)    | (qs[5] & 0xF0U));
        out[7] = (uint8_t) ((qs[6] >> 4)    | (qs[7] & 0xF0U));
    }
}

static __global__ void nvfp4_split_to_block_expert_kernel(
        const uint8_t * __restrict__ src_base,
        block_nvfp4 * __restrict__ dst_exp,
        int64_t nrows, int64_t nblk_row, int64_t codes_bytes, int64_t expert_bytes) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total_blk = nrows * nblk_row;
    if (idx >= total_blk) {
        return;
    }
    const int64_t e_off = (int64_t) blockIdx.y;
    const uint8_t * src_e      = src_base + e_off * expert_bytes;
    const uint8_t * src_codes  = src_e;
    const uint8_t * src_scales = src_e + codes_bytes;
    block_nvfp4 * dst_e        = dst_exp + e_off * total_blk;
    const int64_t r  = idx / nblk_row;
    const int64_t kb = idx - r * nblk_row;
    const uint8_t * sc_in = src_scales + r * (nblk_row * 4) + kb * 4;
    const uint8_t * cd_in = src_codes  + r * (nblk_row * 32) + kb * 32;
    block_nvfp4 blk;
#pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
        blk.d[sub] = sc_in[sub];
        const uint8_t * in = cd_in + sub * 8;
        uint8_t * qs = blk.qs + sub * 8;
        qs[0] = (uint8_t) ((in[0] & 0x0FU) | ((in[4] & 0x0FU) << 4));
        qs[1] = (uint8_t) ((in[0] >> 4)    | (in[4] & 0xF0U));
        qs[2] = (uint8_t) ((in[1] & 0x0FU) | ((in[5] & 0x0FU) << 4));
        qs[3] = (uint8_t) ((in[1] >> 4)    | (in[5] & 0xF0U));
        qs[4] = (uint8_t) ((in[2] & 0x0FU) | ((in[6] & 0x0FU) << 4));
        qs[5] = (uint8_t) ((in[2] >> 4)    | (in[6] & 0xF0U));
        qs[6] = (uint8_t) ((in[3] & 0x0FU) | ((in[7] & 0x0FU) << 4));
        qs[7] = (uint8_t) ((in[3] >> 4)    | (in[7] & 0xF0U));
    }
    dst_e[idx] = blk;
}

// -----------------------------------------------------------------------------
// T=1 Split-NVFP4 GEMV (up-only or fused gate_up + SwiGLU)
// Shared FP16 activation cache + SUBWARP=8 (16 rows/CTA) + software-pipelined
// 128-bit coalesced weight loads + hfma2 inner dot product.
// -----------------------------------------------------------------------------
template <int SUBWARP, bool HAS_GATE, bool SBUF = false>
static __global__ __launch_bounds__(128, SBUF ? 6 : 4) void nvfp4_split_moe_gemv_t1(
        const uint8_t * __restrict__ up_ptr,
        const uint8_t * __restrict__ gate_ptr,
        const float * __restrict__ x_ptr,
        const int32_t * __restrict__ ids_ptr,
        const float * __restrict__ up_scale_ptr,
        const float * __restrict__ gate_scale_ptr,
        float * __restrict__ dst_ptr,
        const int ncols_x, const int nrows_x, const int n_experts, const int nchannels_y,
        const int64_t expert_bytes,
        const int64_t stride_channel_y, const int64_t stride_channel_dst,
        const int64_t stride_col_ids, const int64_t stride_col_y, const int64_t stride_col_dst,
        const int gx_moe, const void * __restrict__ shgate_w_ptr, float * __restrict__ dst_shgate,
        const bool shexp_bf16) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    // Piggybacked T=1 shared-expert gate sigmoid(dot(shgate_w, x)) on 1 extra CTA (0 us marginal cost!).
    if ((int) blockIdx.x >= gx_moe) {
        if (blockIdx.y != 0 || blockIdx.z != 0 || shgate_w_ptr == nullptr) {
            return;
        }
        const int tid  = threadIdx.x;
        const int lane = tid & 31;
        const int warp = tid >> 5;
        float sum = 0.0f;
        if ((ncols_x & 3) == 0 && (((uintptr_t) x_ptr & 15U) == 0U) &&
                (((uintptr_t) shgate_w_ptr & (shexp_bf16 ? 7U : 15U)) == 0U)) {
            const int n4_k = ncols_x >> 2;
            const float4 * x4 = reinterpret_cast<const float4 *>(x_ptr);
            if (shexp_bf16) {
                const uint2 * w4 = reinterpret_cast<const uint2 *>(shgate_w_ptr);
                for (int c = tid; c < n4_k; c += 128) {
                    const uint2  wu = w4[c];
                    const float2 w0 = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162 *>(&wu.x));
                    const float2 w1 = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162 *>(&wu.y));
                    const float4 tx = x4[c];
                    sum = fmaf(w0.x, tx.x, sum);
                    sum = fmaf(w0.y, tx.y, sum);
                    sum = fmaf(w1.x, tx.z, sum);
                    sum = fmaf(w1.y, tx.w, sum);
                }
            } else {
                const float4 * w4 = reinterpret_cast<const float4 *>(shgate_w_ptr);
                for (int c = tid; c < n4_k; c += 128) {
                    const float4 tw = w4[c];
                    const float4 tx = x4[c];
                    sum = fmaf(tw.x, tx.x, sum);
                    sum = fmaf(tw.y, tx.y, sum);
                    sum = fmaf(tw.z, tx.z, sum);
                    sum = fmaf(tw.w, tx.w, sum);
                }
            }
        } else {
            for (int c = tid; c < ncols_x; c += 128) {
                const float w = shexp_bf16
                    ? __bfloat162float(reinterpret_cast<const nv_bfloat16 *>(shgate_w_ptr)[c])
                    : reinterpret_cast<const float *>(shgate_w_ptr)[c];
                sum = fmaf(w, x_ptr[c], sum);
            }
        }
        sum = warp_reduce_sum(sum);
        __shared__ float s_w[4];
        if (lane == 0) { s_w[warp] = sum; }
        __syncthreads();
        if (warp == 0) {
            float v = (lane < 4) ? s_w[lane] : 0.0f;
            v += __shfl_xor_sync(0xffffffffU, v, 2);
            v += __shfl_xor_sync(0xffffffffU, v, 1);
            if (lane == 0) {
                dst_shgate[0] = 1.0f / (1.0f + expf(-v));
            }
        }
        return;
    }

    constexpr int ROWS_PER_BLOCK = 128 / SUBWARP;
    const int tid  = threadIdx.x;
    const int row  = blockIdx.x * ROWS_PER_BLOCK + tid / SUBWARP;
    const int lane = tid % SUBWARP;
    const int ch   = blockIdx.y;
    const int col  = blockIdx.z;

    const int32_t expert = ids_ptr[(int64_t) col * stride_col_ids + ch];
    if (expert < 0 || expert >= n_experts) {
        if (row < nrows_x && lane == 0) {
            dst_ptr[(int64_t) col * stride_col_dst + (int64_t) ch * stride_channel_dst + row] = 0.0f;
        }
        return;
    }

    const int ch_y = (nchannels_y == 1) ? 0 : (ch % nchannels_y);
    const float * x = x_ptr + (int64_t) col * stride_col_y + (int64_t) ch_y * stride_channel_y;

    // Cache x[0..ncols_x-1] in shared memory as __half2 (4 KB for K=2048).
    // Track amax(x) in parallel: if amax > 1024 (cold overflow-risk path), bypass __hfma2 and
    // run the full-FP32 direct dot fallback so neither large nor tiny elements lose precision.
    extern __shared__ __half2 s_x[];
    __shared__ float s_amax[4];
    const float4 * x4 = reinterpret_cast<const float4 *>(x);
    const int n4 = ncols_x >> 2;
    float local_max = 0.0f;
    for (int i = tid; i < n4; i += 128) {
        const float4 v = x4[i];
        local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        s_x[2 * i + 0] = __float22half2_rn(make_float2(v.x, v.y));
        s_x[2 * i + 1] = __float22half2_rn(make_float2(v.z, v.w));
    }
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffU, local_max, off));
    }
    if ((tid & 31) == 0) {
        s_amax[tid >> 5] = local_max;
    }
    __syncthreads();
    const bool use_f32_cold = (fmaxf(fmaxf(s_amax[0], s_amax[1]), fmaxf(s_amax[2], s_amax[3])) > 1024.0f);

    if (row >= nrows_x) {
        return;
    }

    const int64_t cb = ncols_x >> 1;
    const int64_t sb = ncols_x >> 4;
    const int64_t codes_bytes = (int64_t) nrows_x * cb;
    const uint8_t * u_codes  = up_ptr + (int64_t) expert * expert_bytes + (int64_t) row * cb;
    const uint8_t * u_scales = up_ptr + (int64_t) expert * expert_bytes + codes_bytes + (int64_t) row * sb;
    const uint8_t * g_codes  = HAS_GATE ? (gate_ptr + (int64_t) expert * expert_bytes + (int64_t) row * cb) : nullptr;
    const uint8_t * g_scales = HAS_GATE ? (gate_ptr + (int64_t) expert * expert_bytes + codes_bytes + (int64_t) row * sb) : nullptr;

    const int n_chunks = ncols_x >> 5;
    float acc_up   = 0.0f;
    float acc_gate = 0.0f;

    if (use_f32_cold) {
        for (int c = lane; c < n_chunks; c += SUBWARP) {
            const uint4    qu = nvfp4_split_ld_u128(reinterpret_cast<const uint4 *>(u_codes + c * 16));
            const uint16_t su = nvfp4_split_ld_u16(reinterpret_cast<const uint16_t *>(u_scales + c * 2));
            const float *  xf = x + c * 32;
            acc_up += nvfp4_split_dot32_f32_cold(qu, su, xf);
            if constexpr (HAS_GATE) {
                const uint4    qg = nvfp4_split_ld_u128(reinterpret_cast<const uint4 *>(g_codes + c * 16));
                const uint16_t sg = nvfp4_split_ld_u16(reinterpret_cast<const uint16_t *>(g_scales + c * 2));
                acc_gate += nvfp4_split_dot32_f32_cold(qg, sg, xf);
            }
        }
    } else if constexpr (SBUF) {
#pragma unroll 2
        for (int c = lane; c < n_chunks; c += SUBWARP) {
            const uint4    qu = nvfp4_split_ld_u128(reinterpret_cast<const uint4 *>(u_codes + c * 16));
            const uint16_t su = nvfp4_split_ld_u16(reinterpret_cast<const uint16_t *>(u_scales + c * 2));
            const __half2 * xh = s_x + c * 16;
            if constexpr (HAS_GATE) {
                const uint4    qg = nvfp4_split_ld_u128(reinterpret_cast<const uint4 *>(g_codes + c * 16));
                const uint16_t sg = nvfp4_split_ld_u16(reinterpret_cast<const uint16_t *>(g_scales + c * 2));
                acc_up   += nvfp4_split_dot32_hfma2(qu, su, xh);
                acc_gate += nvfp4_split_dot32_hfma2(qg, sg, xh);
            } else {
                acc_up   += nvfp4_split_dot32_hfma2(qu, su, xh);
            }
        }
    } else {
        uint4    qu_nxt = make_uint4(0U, 0U, 0U, 0U);
        uint16_t su_nxt = 0U;
        uint4    qg_nxt = make_uint4(0U, 0U, 0U, 0U);
        uint16_t sg_nxt = 0U;
        if (lane < n_chunks) {
            qu_nxt = nvfp4_split_ld_u128(reinterpret_cast<const uint4 *>(u_codes + lane * 16));
            su_nxt = nvfp4_split_ld_u16(reinterpret_cast<const uint16_t *>(u_scales + lane * 2));
            if constexpr (HAS_GATE) {
                qg_nxt = nvfp4_split_ld_u128(reinterpret_cast<const uint4 *>(g_codes + lane * 16));
                sg_nxt = nvfp4_split_ld_u16(reinterpret_cast<const uint16_t *>(g_scales + lane * 2));
            }
        }

#pragma unroll 4
        for (int c = lane; c < n_chunks; c += SUBWARP) {
            const uint4    qu = qu_nxt;
            const uint16_t su = su_nxt;
            const uint4    qg = qg_nxt;
            const uint16_t sg = sg_nxt;
            const int cn = c + SUBWARP;
            if (cn < n_chunks) {
                qu_nxt = nvfp4_split_ld_u128(reinterpret_cast<const uint4 *>(u_codes + cn * 16));
                su_nxt = nvfp4_split_ld_u16(reinterpret_cast<const uint16_t *>(u_scales + cn * 2));
                if constexpr (HAS_GATE) {
                    qg_nxt = nvfp4_split_ld_u128(reinterpret_cast<const uint4 *>(g_codes + cn * 16));
                    sg_nxt = nvfp4_split_ld_u16(reinterpret_cast<const uint16_t *>(g_scales + cn * 2));
                }
            }
            const __half2 * xh = s_x + c * 16;
            acc_up += nvfp4_split_dot32_hfma2(qu, su, xh);
            if constexpr (HAS_GATE) {
                acc_gate += nvfp4_split_dot32_hfma2(qg, sg, xh);
            }
        }
    }

#pragma unroll
    for (int off = SUBWARP / 2; off >= 1; off >>= 1) {
        acc_up += __shfl_xor_sync(0xffffffffu, acc_up, off, SUBWARP);
        if constexpr (HAS_GATE) {
            acc_gate += __shfl_xor_sync(0xffffffffu, acc_gate, off, SUBWARP);
        }
    }

    if (lane == 0) {
        const float inv_scale = use_f32_cold ? 1.0f : (1.0f / 128.0f);
        const float xsc = (up_scale_ptr ? up_scale_ptr[expert] : 1.0f) * inv_scale;
        float res = acc_up * xsc;
        if constexpr (HAS_GATE) {
            const float gsc = (gate_scale_ptr ? gate_scale_ptr[expert] : 1.0f) * inv_scale;
            res *= ggml_cuda_op_silu_single(acc_gate * gsc);
        }
        dst_ptr[(int64_t) col * stride_col_dst + (int64_t) ch * stride_channel_dst + row] = res;
    }
#else
    GGML_UNUSED_VARS(up_ptr, gate_ptr, x_ptr, ids_ptr, up_scale_ptr, gate_scale_ptr, dst_ptr,
        ncols_x, nrows_x, n_experts, nchannels_y, expert_bytes,
        stride_channel_y, stride_channel_dst, stride_col_ids, stride_col_y, stride_col_dst,
        gx_moe, shgate_w_ptr, dst_shgate, shexp_bf16);
    NO_DEVICE_CODE;
#endif
}

// Tiny n_tokens-CTA kernel: computes d_shgate[tok] = sigmoid(dot(shgate_x[tok], shgate_w)) once
// instead of redundantly recomputing the 2048-elem dot product inside all 128 MoE down CTAs.
static __global__ void nvfp4_split_shgate_kernel(
        const void  * __restrict__ shgate_w_ptr,
        const float * __restrict__ shgate_x_ptr,
        float       * __restrict__ dst_shgate,
        const int nrows_x,
        const int64_t stride_shgate_x,
        const bool shexp_bf16) {
    const int tok  = (int) blockIdx.x;
    const int tid  = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float * x_row = shgate_x_ptr + (int64_t) tok * stride_shgate_x;
    float sum = 0.0f;
    if ((nrows_x & 3) == 0 && (((uintptr_t) x_row & 15U) == 0U) &&
            (((uintptr_t) shgate_w_ptr & (shexp_bf16 ? 7U : 15U)) == 0U)) {
        const int n4 = nrows_x >> 2;
        const float4 * x4 = reinterpret_cast<const float4 *>(x_row);
        if (shexp_bf16) {
            const uint2 * w4 = reinterpret_cast<const uint2 *>(shgate_w_ptr);
            for (int c = tid; c < n4; c += 256) {
                const uint2  wu = w4[c];
                const float2 w0 = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162 *>(&wu.x));
                const float2 w1 = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162 *>(&wu.y));
                const float4 tx = x4[c];
                sum = fmaf(w0.x, tx.x, sum);
                sum = fmaf(w0.y, tx.y, sum);
                sum = fmaf(w1.x, tx.z, sum);
                sum = fmaf(w1.y, tx.w, sum);
            }
        } else {
            const float4 * w4 = reinterpret_cast<const float4 *>(shgate_w_ptr);
            for (int c = tid; c < n4; c += 256) {
                const float4 tw = w4[c];
                const float4 tx = x4[c];
                sum = fmaf(tw.x, tx.x, sum);
                sum = fmaf(tw.y, tx.y, sum);
                sum = fmaf(tw.z, tx.z, sum);
                sum = fmaf(tw.w, tx.w, sum);
            }
        }
    } else {
        for (int c = tid; c < nrows_x; c += 256) {
            const float w = shexp_bf16
                ? __bfloat162float(reinterpret_cast<const nv_bfloat16 *>(shgate_w_ptr)[c])
                : reinterpret_cast<const float *>(shgate_w_ptr)[c];
            sum = fmaf(w, x_row[c], sum);
        }
    }
    sum = warp_reduce_sum(sum);
    __shared__ float s_w[8];
    if (lane == 0) {
        s_w[warp] = sum;
    }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_w[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) {
            dst_shgate[tok] = 1.0f / (1.0f + expf(-v));
        }
    }
}

// -----------------------------------------------------------------------------
// T=1 Split-NVFP4 Down + Reduction + Optional Shared Expert Gate + HC Post
// RPB=16 (128 CTAs for M=2048): each warp owns 1 active expert, caches x[e] in
// shared memory (<= 8 KB), computes 2 rows/lane simultaneously with software-
// pipelined 128-bit weight loads.
// -----------------------------------------------------------------------------
template <bool HAS_SHEXP, bool SBUF = false>
static __global__ __launch_bounds__(256, SBUF ? 4 : 3) void nvfp4_split_moe_down_t1(
        const uint8_t * __restrict__ vx_ptr,
        const float * __restrict__ x_ptr,
        const int32_t * __restrict__ ids_ptr,
        const float * __restrict__ x_scale_ptr,
        const float * __restrict__ weights_ptr,
        const float * __restrict__ d_shgate_ptr,
        const float * __restrict__ shexp_out_ptr,
        const float * __restrict__ hc_res_ptr,
        const float * __restrict__ hc_inj_ptr,
        float * __restrict__ dst_ptr,
        const int ncols_x, const int nrows_x, const int n_experts, const int n_expert_used,
        const int nchannels_y, const int64_t expert_bytes,
        const int64_t stride_channel_y, const int64_t stride_col_y, const int64_t stride_col_ids,
        const int64_t stride_shexp_out,
        const int64_t hc_inj_sp0, const int64_t hc_inj_sp1, const float hc_inj_scale,
        const bool has_hc_post) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    constexpr int RPB = 16;
    const int lane = threadIdx.x;
    const int e    = threadIdx.y;
    const int tid  = e * WARP_SIZE + lane;
    const int row0 = blockIdx.x * RPB;
    const int tok  = blockIdx.y;

    __shared__ __half2 s_x[8][256]; // up to K=512 (256 half2 per expert = 8 KB)
    __shared__ float   s_exp[8][RPB];
    __shared__ float   s_pv[4];

    const int32_t expert = ids_ptr[(int64_t) tok * stride_col_ids + e];
    const float   ew     = weights_ptr[(int64_t) tok * n_expert_used + e];
    const bool valid_exp = (expert >= 0 && expert < n_experts);

    const int64_t cb = ncols_x >> 1;
    const int64_t sb = ncols_x >> 4;
    const int n_chunks = ncols_x >> 5; // 8 for K=256, 16 for K=512
    const int r_loc = lane >> 2;       // 0..7
    const int gth   = lane & 3;        // 0..3
    const int row_a = row0 + r_loc;
    const int row_b = row0 + r_loc + 8;

    const uint8_t * rc_a = nullptr, * rs_a = nullptr;
    const uint8_t * rc_b = nullptr, * rs_b = nullptr;
    uint4    qa_nxt = make_uint4(0U, 0U, 0U, 0U), qb_nxt = make_uint4(0U, 0U, 0U, 0U);
    uint16_t sa_nxt = 0U, sb_nxt = 0U;

    // Issue the very first GDDR6X weight loads BEFORE s_x setup to hide memory latency!
    const float * x_exp_ptr = nullptr;
    bool use_f32_cold = false;
    if (valid_exp) {
        const uint8_t * exp_base   = vx_ptr + (int64_t) expert * expert_bytes;
        const uint8_t * exp_scales = exp_base + (int64_t) nrows_x * cb;
        if (row_a < nrows_x) {
            rc_a = exp_base   + (int64_t) row_a * cb;
            rs_a = exp_scales + (int64_t) row_a * sb;
            if constexpr (!SBUF) {
                qa_nxt = nvfp4_split_ld_u128(reinterpret_cast<const uint4 *>(rc_a + gth * 16));
                sa_nxt = nvfp4_split_ld_u16(reinterpret_cast<const uint16_t *>(rs_a + gth * 2));
            }
        }
        if (row_b < nrows_x) {
            rc_b = exp_base   + (int64_t) row_b * cb;
            rs_b = exp_scales + (int64_t) row_b * sb;
            if constexpr (!SBUF) {
                qb_nxt = nvfp4_split_ld_u128(reinterpret_cast<const uint4 *>(rc_b + gth * 16));
                sb_nxt = nvfp4_split_ld_u16(reinterpret_cast<const uint16_t *>(rs_b + gth * 2));
            }
        }
        // Cache this expert's activation vector into s_x[e] (warp-private, no barrier needed!).
        // If amax(x) > 1024, bypass __hfma2 and use full-FP32 direct dot fallback (no overflow or underflow).
        const int ch_y = (nchannels_y == 1) ? 0 : (e % nchannels_y);
        x_exp_ptr = x_ptr + (int64_t) tok * stride_col_y + (int64_t) ch_y * stride_channel_y;
        const float4 * x4 = reinterpret_cast<const float4 *>(x_exp_ptr);
        const int n4 = ncols_x >> 2;
        float local_max = 0.0f;
        for (int i = lane; i < n4; i += 32) {
            const float4 v = x4[i];
            local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
            s_x[e][2 * i + 0] = __float22half2_rn(make_float2(v.x, v.y));
            s_x[e][2 * i + 1] = __float22half2_rn(make_float2(v.z, v.w));
        }
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffU, local_max, off));
        }
        use_f32_cold = (local_max > 1024.0f);
        __syncwarp();
    }

    if (has_hc_post && tid < 4) {
        const float pv_raw = hc_inj_ptr[(int64_t) tid * hc_inj_sp0 + (int64_t) tok * hc_inj_sp1];
        const float scaled = __fmaf_rn(hc_inj_scale, pv_raw, 0.0f);
        s_pv[tid] = __fmaf_rn(2.0f, 1.0f / (1.0f + expf(-scaled)), 0.0f);
    }

    if (!valid_exp) {
        if (lane == 0) {
#pragma unroll
            for (int r = 0; r < RPB; ++r) {
                s_exp[e][r] = 0.0f;
            }
        }
    } else {
        const float es = (x_scale_ptr ? x_scale_ptr[expert] : 1.0f) * (use_f32_cold ? 1.0f : (1.0f / 128.0f));
        float acc_a = 0.0f;
        float acc_b = 0.0f;
        if (use_f32_cold) {
            for (int c = gth; c < n_chunks; c += 4) {
                const float * xf = x_exp_ptr + c * 32;
                if (rc_a) {
                    const uint4    qa = nvfp4_split_ld_u128(reinterpret_cast<const uint4 *>(rc_a + c * 16));
                    const uint16_t sa = nvfp4_split_ld_u16(reinterpret_cast<const uint16_t *>(rs_a + c * 2));
                    acc_a += nvfp4_split_dot32_f32_cold(qa, sa, xf);
                }
                if (rc_b) {
                    const uint4    qb = nvfp4_split_ld_u128(reinterpret_cast<const uint4 *>(rc_b + c * 16));
                    const uint16_t sb_v = nvfp4_split_ld_u16(reinterpret_cast<const uint16_t *>(rs_b + c * 2));
                    acc_b += nvfp4_split_dot32_f32_cold(qb, sb_v, xf);
                }
            }
        } else if constexpr (SBUF) {
#pragma unroll 2
            for (int c = gth; c < n_chunks; c += 4) {
                const __half2 * xh = s_x[e] + c * 16;
                if (rc_a) {
                    const uint4    qa = nvfp4_split_ld_u128(reinterpret_cast<const uint4 *>(rc_a + c * 16));
                    const uint16_t sa = nvfp4_split_ld_u16(reinterpret_cast<const uint16_t *>(rs_a + c * 2));
                    acc_a += nvfp4_split_dot32_hfma2(qa, sa, xh);
                }
                if (rc_b) {
                    const uint4    qb = nvfp4_split_ld_u128(reinterpret_cast<const uint4 *>(rc_b + c * 16));
                    const uint16_t sb_v = nvfp4_split_ld_u16(reinterpret_cast<const uint16_t *>(rs_b + c * 2));
                    acc_b += nvfp4_split_dot32_hfma2(qb, sb_v, xh);
                }
            }
        } else {
#pragma unroll
            for (int c = gth; c < n_chunks; c += 4) {
                const uint4    qa = qa_nxt, qb = qb_nxt;
                const uint16_t sa = sa_nxt, sb_v = sb_nxt;
                const int cn = c + 4;
                if (cn < n_chunks) {
                    if (rc_a) {
                        qa_nxt = nvfp4_split_ld_u128(reinterpret_cast<const uint4 *>(rc_a + cn * 16));
                        sa_nxt = nvfp4_split_ld_u16(reinterpret_cast<const uint16_t *>(rs_a + cn * 2));
                    }
                    if (rc_b) {
                        qb_nxt = nvfp4_split_ld_u128(reinterpret_cast<const uint4 *>(rc_b + cn * 16));
                        sb_nxt = nvfp4_split_ld_u16(reinterpret_cast<const uint16_t *>(rs_b + cn * 2));
                    }
                }
                const __half2 * xh = s_x[e] + c * 16;
                if (rc_a) { acc_a += nvfp4_split_dot32_hfma2(qa, sa, xh); }
                if (rc_b) { acc_b += nvfp4_split_dot32_hfma2(qb, sb_v, xh); }
            }
        }
        acc_a += __shfl_xor_sync(0xffffffffu, acc_a, 2, 4);
        acc_a += __shfl_xor_sync(0xffffffffu, acc_a, 1, 4);
        acc_b += __shfl_xor_sync(0xffffffffu, acc_b, 2, 4);
        acc_b += __shfl_xor_sync(0xffffffffu, acc_b, 1, 4);
        if (gth == 0) {
            const float ew_es = __fmul_rn(es, ew);
            s_exp[e][r_loc]     = __fmul_rn(acc_a, ew_es);
            s_exp[e][r_loc + 8] = __fmul_rn(acc_b, ew_es);
        }
    }

    __syncthreads();

    if (tid < RPB) {
        const int row = row0 + tid;
        if (row < nrows_x) {
            float val = s_exp[0][tid];
            for (int j = 1; j < n_expert_used; ++j) {
                val = __fadd_rn(val, s_exp[j][tid]);
            }
            if constexpr (HAS_SHEXP) {
                val = __fadd_rn(val, __fmul_rn(shexp_out_ptr[(int64_t) tok * stride_shexp_out + row], d_shgate_ptr[tok]));
            }
            if (has_hc_post) {
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    const int64_t idx = ((int64_t) tok * 4 + h) * nrows_x + row;
                    dst_ptr[idx] = __fadd_rn(hc_res_ptr[idx], __fmul_rn(val, s_pv[h]));
                }
            } else {
                dst_ptr[(int64_t) tok * nrows_x + row] = val;
            }
        }
    }
#else
    GGML_UNUSED_VARS(vx_ptr, x_ptr, ids_ptr, x_scale_ptr, weights_ptr,
        d_shgate_ptr, shexp_out_ptr, hc_res_ptr, hc_inj_ptr, dst_ptr,
        ncols_x, nrows_x, n_experts, n_expert_used, nchannels_y, expert_bytes,
        stride_channel_y, stride_col_y, stride_col_ids,
        stride_shexp_out, hc_inj_sp0, hc_inj_sp1, hc_inj_scale, has_hc_post);
    NO_DEVICE_CODE;
#endif
}

// -----------------------------------------------------------------------------
// Prefill (T >= 16) Grouped/Sorted Split-NVFP4 Tensor-Core MMA (Gate+Up+SwiGLU & Down)
// -----------------------------------------------------------------------------
// Sorts all (token, topk_slot) pairs by expert ID on GPU and tiles TM tokens x TN_W weight
// rows per CTA using 3-stage cp.async + ldmatrix.x4 + m16n8k16 FP16 Tensor Core MMA, reading
// each expert's NVFP4 weights ONCE per layer instead of once per 8-token slice.
// Invalid/foreign expert IDs (e < 0 || e >= E, e.g. TP windowed expert-parallel) are routed
// to an extra bucket whose tiles skip the K-loop and write exact 0.0f in the epilogue.
static constexpr int NVFP4_PREFILL_MAX_EXPERTS = 512;

static __device__ __forceinline__ unsigned nvfp4_prefill_smem_u32(const void * ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    return static_cast<unsigned>(__cvta_generic_to_shared(ptr));
#else
    GGML_UNUSED(ptr);
    return 0U;
#endif
}

static __device__ __forceinline__ int nvfp4_prefill_swz_a(int row, int chunk8) {
    return row * 64 + ((chunk8 ^ (row & 7)) << 3);
}

static __global__ void nvfp4_split_prefill_x_to_f16_kernel(
        const float * __restrict__ src,
        __half * __restrict__ dst,
        int64_t n_rows, int K, int nchannels_y,
        int64_t s11, int64_t s12) {
    const int K4 = K >> 2;
    const int64_t total4 = n_rows * K4;
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total4) {
        return;
    }
    const int64_t r  = idx / K4;
    const int     c4 = (int) (idx - r * K4);
    const int64_t tok = (nchannels_y == 1) ? r : (r / nchannels_y);
    const int64_t ch  = (nchannels_y == 1) ? 0 : (r - tok * nchannels_y);
    const float4 v = reinterpret_cast<const float4 *>(src + tok * s12 + ch * s11)[c4];
    const float x0 = fminf(fmaxf(v.x, -65504.0f), 65504.0f);
    const float x1 = fminf(fmaxf(v.y, -65504.0f), 65504.0f);
    const float x2 = fminf(fmaxf(v.z, -65504.0f), 65504.0f);
    const float x3 = fminf(fmaxf(v.w, -65504.0f), 65504.0f);
    const __half2 h0 = __float22half2_rn(make_float2(x0, x1));
    const __half2 h1 = __float22half2_rn(make_float2(x2, x3));
    uint2 u;
    u.x = *reinterpret_cast<const uint32_t *>(&h0);
    u.y = *reinterpret_cast<const uint32_t *>(&h1);
    reinterpret_cast<uint2 *>(dst)[idx] = u;
}

static __global__ __launch_bounds__(512) void nvfp4_split_prefill_route_kernel(
        const int32_t * __restrict__ ids_ptr,
        int n_tokens, int n_used, int n_experts, int64_t s_ids, int TM,
        int32_t * __restrict__ pair_tok,
        int32_t * __restrict__ pair_sl,
        int4 * __restrict__ tiles,
        int32_t * __restrict__ tiles_n) {
    __shared__ int counts[NVFP4_PREFILL_MAX_EXPERTS + 1];
    __shared__ int offs[NVFP4_PREFILL_MAX_EXPERTS + 1];
    __shared__ int tile0[NVFP4_PREFILL_MAX_EXPERTS + 2];
    __shared__ int cursor[NVFP4_PREFILL_MAX_EXPERTS + 1];

    const int tid = (int) threadIdx.x;
    const int nbuckets = n_experts + 1; // bucket n_experts holds invalid/foreign ids (<0 || >=E)
    for (int b = tid; b < nbuckets; b += (int) blockDim.x) {
        counts[b] = 0;
        cursor[b] = 0;
    }
    __syncthreads();

    const int nslots = n_tokens * n_used;
    for (int p = tid; p < nslots; p += (int) blockDim.x) {
        const int tok = p / n_used;
        const int sl  = p - tok * n_used;
        const int e   = ids_ptr[(int64_t) tok * s_ids + sl];
        const int b   = (e >= 0 && e < n_experts) ? e : n_experts;
        atomicAdd(&counts[b], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int o  = 0;
        int tl = 0;
        for (int b = 0; b < nbuckets; ++b) {
            const int c = counts[b];
            offs[b]  = o;
            tile0[b] = tl;
            o  += c;
            tl += (c + TM - 1) / TM;
        }
        tile0[nbuckets] = tl;
        *tiles_n = tl;
    }
    __syncthreads();

    for (int b = tid; b < nbuckets; b += (int) blockDim.x) {
        const int c = counts[b];
        const int exp_id = (b < n_experts) ? b : -1;
        for (int i = 0; i * TM < c; ++i) {
            const int len = (c - i * TM < TM) ? (c - i * TM) : TM;
            tiles[tile0[b] + i] = make_int4(exp_id, offs[b] + i * TM, len, 0);
        }
    }
    for (int p = tid; p < nslots; p += (int) blockDim.x) {
        const int tok = p / n_used;
        const int sl  = p - tok * n_used;
        const int e   = ids_ptr[(int64_t) tok * s_ids + sl];
        const int b   = (e >= 0 && e < n_experts) ? e : n_experts;
        const int pos = offs[b] + atomicAdd(&cursor[b], 1);
        pair_tok[pos] = tok;
        pair_sl[pos]  = sl;
    }
}

template <bool HAS_GATE, int TM, bool FUSED_REDUCE = false, bool USE_F16_ACC = false>
static __global__ __launch_bounds__(256, TM <= 32 ? 4 : 2) void nvfp4_split_moe_prefill_mma_kernel(
        const uint8_t * __restrict__ up_ptr,
        const uint8_t * __restrict__ gate_ptr,
        const __half * __restrict__ x_fp16,
        const float * __restrict__ up_scale_ptr,
        const float * __restrict__ gate_scale_ptr,
        const float * __restrict__ weights_ptr,
        const int32_t * __restrict__ pair_tok,
        const int32_t * __restrict__ pair_sl,
        const int4 * __restrict__ tiles,
        const int32_t * __restrict__ tiles_n,
        float * __restrict__ dst_ptr,
        int K, int M, int nchannels_y, int n_used, int64_t expert_bytes,
        int64_t sd1, int64_t sd2, bool out_fp16) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    static_assert(!(HAS_GATE && FUSED_REDUCE), "FUSED_REDUCE is only for Down projection");
    const int tile_idx = (int) blockIdx.y;
    if (tile_idx >= *tiles_n) {
        return;
    }

    constexpr int BK            = 64;
    constexpr int STAGES        = HAS_GATE ? 3 : 2;
    constexpr int TN_OUT        = HAS_GATE ? 64 : 128;
    constexpr int TN_W          = 128;
    constexpr int W_CODE_STRIDE = 48; // 3 x 16B: 16B-aligned cp.async & 0 bank conflicts across gid=0..7
    constexpr int M_SUB         = TM / 32; // 1 for TM=32, 2 for TM=64

    const int4 tile   = tiles[tile_idx];
    const int  expert = tile.x;
    if constexpr (FUSED_REDUCE) {
        if (expert < 0) {
            return;
        }
    }
    const int  p_off  = tile.y;
    const int  p_len  = tile.z;
    const int  n0     = (int) blockIdx.x * TN_OUT;
    const int  tid    = (int) threadIdx.x;
    const int  warp   = tid >> 5;
    const int  lane   = tid & 31;
    const int  gid    = lane >> 2; // 0..7
    const int  gth    = lane & 3;  // 0..3
    const int  warp_m = warp >> 2; // 0..1
    const int  warp_n = warp & 3;  // 0..3

    __shared__ int32_t s_tok[TM];
    __shared__ int32_t s_sl[TM];
    __shared__ float   s_w[FUSED_REDUCE ? TM : 1];
    if (tid < TM) {
        if (tid < p_len) {
            const int32_t t_i = pair_tok[p_off + tid];
            const int32_t s_i = pair_sl[p_off + tid];
            s_tok[tid] = t_i;
            s_sl[tid]  = s_i;
            if constexpr (FUSED_REDUCE) {
                s_w[tid] = weights_ptr[(int64_t) t_i * n_used + s_i];
            }
        } else {
            s_tok[tid] = 0;
            s_sl[tid]  = 0;
            if constexpr (FUSED_REDUCE) {
                s_w[tid] = 0.0f;
            }
        }
    }
    __syncthreads();

    float acc[M_SUB][4][4];
#pragma unroll
    for (int m = 0; m < M_SUB; ++m) {
#pragma unroll
        for (int w = 0; w < 4; ++w) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                acc[m][w][c] = 0.0f;
            }
        }
    }

    if (expert >= 0) {
        __shared__ alignas(16) __half  s_A[STAGES][TM * BK];
        __shared__ alignas(16) uint8_t s_Wc[STAGES][TN_W * W_CODE_STRIDE];
        __shared__ alignas(16) uint8_t s_Ws[STAGES][TN_W * 4];

        const int64_t cb          = K >> 1;
        const int64_t sb          = K >> 4;
        const int64_t codes_bytes = (int64_t) M * cb;
        const uint8_t * up_exp    = up_ptr + (int64_t) expert * expert_bytes;
        const uint8_t * gate_exp  = HAS_GATE ? (gate_ptr + (int64_t) expert * expert_bytes) : up_exp;

        auto issue_stage = [&](int st, int k_off) {
            // 1) A tile: TM x 64 halfs = TM * 8 16B chunks (swizzled for conflict-free ldmatrix.x4)
#pragma unroll
            for (int idx = tid; idx < TM * 8; idx += 256) {
                const int r = idx >> 3;
                const int c = idx & 7;
                const bool valid = (r < p_len);
                const int64_t row_x = valid
                    ? ((int64_t) s_tok[r] * nchannels_y + (nchannels_y > 1 ? (s_sl[r] % nchannels_y) : 0))
                    : 0;
                const __half * gsrc = valid ? (x_fp16 + row_x * K + k_off + (c << 3)) : x_fp16;
                const unsigned sdst = nvfp4_prefill_smem_u32(&s_A[st][nvfp4_prefill_swz_a(r, c)]);
                const int zbytes = valid ? 16 : 0;
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                    :: "r"(sdst), "l"(gsrc), "r"(zbytes));
            }
            // 2) W_codes: all 256 threads load 128 rows x 2 16B chunks = 256 chunks
            {
                const int w_r = tid >> 1;
                const int w_c = tid & 1;
                const bool is_gate = HAS_GATE && (w_r >= 64);
                const int out_row  = n0 + (HAS_GATE ? (w_r & 63) : w_r);
                const bool valid_w = (out_row < M);
                const uint8_t * base = is_gate ? gate_exp : up_exp;
                const uint8_t * gsrc = valid_w ? (base + (int64_t) out_row * cb + (k_off >> 1) + (w_c << 4)) : up_exp;
                const unsigned sdst  = nvfp4_prefill_smem_u32(&s_Wc[st][w_r * W_CODE_STRIDE + (w_c << 4)]);
                const int zbytes = valid_w ? 16 : 0;
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                    :: "r"(sdst), "l"(gsrc), "r"(zbytes));
            }
            // 3) W_scales: tid 0..127 load 128 rows x 4B
            if (tid < 128) {
                const int w_r = tid;
                const bool is_gate = HAS_GATE && (w_r >= 64);
                const int out_row  = n0 + (HAS_GATE ? (w_r & 63) : w_r);
                const bool valid_w = (out_row < M);
                const uint8_t * base = is_gate ? gate_exp : up_exp;
                const uint8_t * gsrc = valid_w ? (base + codes_bytes + (int64_t) out_row * sb + (k_off >> 4)) : up_exp;
                const unsigned sdst  = nvfp4_prefill_smem_u32(&s_Ws[st][w_r * 4]);
                const int zbytes = valid_w ? 4 : 0;
                asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
                    :: "r"(sdst), "l"(gsrc), "r"(zbytes));
            }
            asm volatile("cp.async.commit_group;\n");
        };

        const int n_k_iters = K / BK; // >= 2 because K % 128 == 0
        issue_stage(0, 0);
        if constexpr (STAGES >= 3) {
            issue_stage(1, BK);
        }

        const int w_r[4] = {
            HAS_GATE ? (warp_n * 16 + gid)          : (warp_n * 32 +  0 + gid),
            HAS_GATE ? (64 + warp_n * 16 + gid)     : (warp_n * 32 +  8 + gid),
            HAS_GATE ? (warp_n * 16 + 8 + gid)      : (warp_n * 32 + 16 + gid),
            HAS_GATE ? (64 + warp_n * 16 + 8 + gid) : (warp_n * 32 + 24 + gid),
        };
        const int m_warp_base = warp_m * (TM / 2);

        for (int k_it = 0; k_it < n_k_iters; ++k_it) {
            if constexpr (STAGES >= 3) {
                if (k_it + 2 < n_k_iters) {
                    issue_stage((k_it + 2) % STAGES, (k_it + 2) * BK);
                    asm volatile("cp.async.wait_group 2;\n");
                } else if (k_it + 1 < n_k_iters) {
                    asm volatile("cp.async.wait_group 1;\n");
                } else {
                    asm volatile("cp.async.wait_group 0;\n");
                }
            } else {
                if (k_it + 1 < n_k_iters) {
                    issue_stage((k_it + 1) & 1, (k_it + 1) * BK);
                    asm volatile("cp.async.wait_group 1;\n");
                } else {
                    asm volatile("cp.async.wait_group 0;\n");
                }
            }
            __syncthreads();

            const int st = (STAGES == 2) ? (k_it & 1) : (k_it % STAGES);
            uint32_t sc_u[4];
            const uint8_t * wc[4];
#pragma unroll
            for (int ws = 0; ws < 4; ++ws) {
                sc_u[ws] = *reinterpret_cast<const uint32_t *>(&s_Ws[st][w_r[ws] * 4]);
                wc[ws]   = &s_Wc[st][w_r[ws] * W_CODE_STRIDE];
            }

            uint32_t h_acc[M_SUB][4][2];
            if constexpr (USE_F16_ACC) {
#pragma unroll
                for (int ms = 0; ms < M_SUB; ++ms) {
#pragma unroll
                    for (int ws = 0; ws < 4; ++ws) {
                        h_acc[ms][ws][0] = 0u;
                        h_acc[ms][ws][1] = 0u;
                    }
                }
            }

#pragma unroll
            for (int kpair = 0; kpair < 2; ++kpair) {
                __half2 sc_lo[4];
                __half2 sc_hi[4];
#pragma unroll
                for (int ws = 0; ws < 4; ++ws) {
                    const uint32_t pair_u = sc_u[ws] >> (kpair * 16);
                    const __half2 sc_pair = USE_F16_ACC
                        ? nvfp4_split_fp8_scales_x32_half2((uint8_t) (pair_u), (uint8_t) (pair_u >> 8))
                        : nvfp4_split_fp8_scales_x128_half2((uint8_t) (pair_u), (uint8_t) (pair_u >> 8));
                    sc_lo[ws] = __low2half2(sc_pair);
                    sc_hi[ws] = __high2half2(sc_pair);
                }
#pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    const int ks = kpair * 2 + kh;
                    uint32_t a_frag[M_SUB][4];
#pragma unroll
                    for (int ms = 0; ms < M_SUB; ++ms) {
                        const int r_ld = m_warp_base + ms * 16 + (lane & 15);
                        const int c_ld = (ks << 1) + (lane >> 4);
                        const unsigned a_addr = nvfp4_prefill_smem_u32(&s_A[st][nvfp4_prefill_swz_a(r_ld, c_ld)]);
                        asm volatile(
                            "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(a_frag[ms][0]), "=r"(a_frag[ms][1]), "=r"(a_frag[ms][2]), "=r"(a_frag[ms][3])
                            : "r"(a_addr));
                    }

                    const int boff = (ks << 3) + gth;
#pragma unroll
                    for (int ws = 0; ws < 4; ++ws) {
                        const __half2 sc_cur = (kh == 0) ? sc_lo[ws] : sc_hi[ws];
                        const __half2 hb0 = __hmul2(nvfp4_split_e2m1x2_raw_half2(wc[ws][boff    ]), sc_cur);
                        const __half2 hb1 = __hmul2(nvfp4_split_e2m1x2_raw_half2(wc[ws][boff + 4]), sc_cur);
                        const uint32_t b0 = *reinterpret_cast<const uint32_t *>(&hb0);
                        const uint32_t b1 = *reinterpret_cast<const uint32_t *>(&hb1);
#pragma unroll
                        for (int ms = 0; ms < M_SUB; ++ms) {
                            if constexpr (USE_F16_ACC) {
                                asm volatile(
                                    "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                                    "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};"
                                    : "+r"(h_acc[ms][ws][0]), "+r"(h_acc[ms][ws][1])
                                    : "r"(a_frag[ms][0]), "r"(a_frag[ms][1]), "r"(a_frag[ms][2]), "r"(a_frag[ms][3]),
                                      "r"(b0), "r"(b1));
                            } else {
                                asm volatile(
                                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                                    : "+f"(acc[ms][ws][0]), "+f"(acc[ms][ws][1]), "+f"(acc[ms][ws][2]), "+f"(acc[ms][ws][3])
                                    : "r"(a_frag[ms][0]), "r"(a_frag[ms][1]), "r"(a_frag[ms][2]), "r"(a_frag[ms][3]),
                                      "r"(b0), "r"(b1));
                            }
                        }
                    }
                }
            }
            if constexpr (USE_F16_ACC) {
#pragma unroll
                for (int ms = 0; ms < M_SUB; ++ms) {
#pragma unroll
                    for (int ws = 0; ws < 4; ++ws) {
                        const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&h_acc[ms][ws][0]));
                        const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&h_acc[ms][ws][1]));
                        acc[ms][ws][0] += f0.x;
                        acc[ms][ws][1] += f0.y;
                        acc[ms][ws][2] += f1.x;
                        acc[ms][ws][3] += f1.y;
                    }
                }
            }
            if (k_it + 1 < n_k_iters) {
                __syncthreads();
            }
        }
    }

    // Epilogue: apply expert scale_2 * (512 for x32 f16acc, 128 for x128 f32acc) + SwiGLU or FUSED_REDUCE.
    constexpr float k_scale_mult = USE_F16_ACC ? 512.0f : 128.0f;
    const float xsc = ((expert >= 0 && up_scale_ptr) ? up_scale_ptr[expert] : 1.0f) * k_scale_mult;
    const float gsc = ((expert >= 0 && HAS_GATE && gate_scale_ptr) ? gate_scale_ptr[expert] : 1.0f) * k_scale_mult;
    const int m_warp_base = warp_m * (TM / 2);

    auto store_pair = [&](int r, int col, float v0, float v1) {
        if (r >= p_len || col >= M) {
            return;
        }
        if constexpr (FUSED_REDUCE) {
            const float w = s_w[r];
            const int64_t row_off = (int64_t) s_tok[r] * sd2 + col;
            atomicAdd(dst_ptr + row_off, v0 * w);
            if (col + 1 < M) {
                atomicAdd(dst_ptr + row_off + 1, v1 * w);
            }
        } else {
            const int64_t row_off = (int64_t) s_tok[r] * sd2 + (int64_t) s_sl[r] * sd1 + col;
            if (HAS_GATE && out_fp16) {
                __half * dh = reinterpret_cast<__half *>(dst_ptr) + row_off;
                const float c0 = fminf(fmaxf(v0, -65504.0f), 65504.0f);
                const float c1 = fminf(fmaxf(v1, -65504.0f), 65504.0f);
                if (col + 1 < M && (((uintptr_t) dh & 3U) == 0U)) {
                    *reinterpret_cast<__half2 *>(dh) = __floats2half2_rn(c0, c1);
                } else {
                    dh[0] = __float2half_rn(c0);
                    if (col + 1 < M) {
                        dh[1] = __float2half_rn(c1);
                    }
                }
            } else if (col + 1 < M && (((uintptr_t) (dst_ptr + row_off) & 7U) == 0U)) {
                *reinterpret_cast<float2 *>(dst_ptr + row_off) = make_float2(v0, v1);
            } else {
                dst_ptr[row_off] = v0;
                if (col + 1 < M) {
                    dst_ptr[row_off + 1] = v1;
                }
            }
        }
    };

#pragma unroll
    for (int ms = 0; ms < M_SUB; ++ms) {
        const int r_lo = m_warp_base + ms * 16 + gid;
        const int r_hi = r_lo + 8;
        if constexpr (HAS_GATE) {
#pragma unroll
            for (int ws = 0; ws < 2; ++ws) {
                const int col = n0 + warp_n * 16 + ws * 8 + (gth << 1);
                const float lo0 = (expert >= 0) ? ((acc[ms][ws * 2][0] * xsc) * ggml_cuda_op_silu_single(acc[ms][ws * 2 + 1][0] * gsc)) : 0.0f;
                const float lo1 = (expert >= 0) ? ((acc[ms][ws * 2][1] * xsc) * ggml_cuda_op_silu_single(acc[ms][ws * 2 + 1][1] * gsc)) : 0.0f;
                const float hi0 = (expert >= 0) ? ((acc[ms][ws * 2][2] * xsc) * ggml_cuda_op_silu_single(acc[ms][ws * 2 + 1][2] * gsc)) : 0.0f;
                const float hi1 = (expert >= 0) ? ((acc[ms][ws * 2][3] * xsc) * ggml_cuda_op_silu_single(acc[ms][ws * 2 + 1][3] * gsc)) : 0.0f;
                store_pair(r_lo, col, lo0, lo1);
                store_pair(r_hi, col, hi0, hi1);
            }
        } else {
#pragma unroll
            for (int ws = 0; ws < 4; ++ws) {
                const int col = n0 + warp_n * 32 + ws * 8 + (gth << 1);
                const float lo0 = (expert >= 0) ? (acc[ms][ws][0] * xsc) : 0.0f;
                const float lo1 = (expert >= 0) ? (acc[ms][ws][1] * xsc) : 0.0f;
                const float hi0 = (expert >= 0) ? (acc[ms][ws][2] * xsc) : 0.0f;
                const float hi1 = (expert >= 0) ? (acc[ms][ws][3] * xsc) : 0.0f;
                store_pair(r_lo, col, lo0, lo1);
                store_pair(r_hi, col, hi0, hi1);
            }
        }
    }
#else
    GGML_UNUSED_VARS(up_ptr, gate_ptr, x_fp16, up_scale_ptr, gate_scale_ptr, weights_ptr,
        pair_tok, pair_sl, tiles, tiles_n, dst_ptr,
        K, M, nchannels_y, n_used, expert_bytes, sd1, sd2, out_fp16);
    NO_DEVICE_CODE;
#endif
}

static __global__ void nvfp4_split_prefill_init_shexp_kernel(
        const void  * __restrict__ shgate_w_ptr,
        const float * __restrict__ shgate_x_ptr,
        const float * __restrict__ shexp_out_ptr,
        float       * __restrict__ dst_ptr,
        int shexp_k, int M,
        int64_t stride_shgate_x, int64_t stride_shexp_out,
        bool shexp_bf16) {
    const int tok  = (int) blockIdx.x;
    const int tid  = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float * x_row = shgate_x_ptr + (int64_t) tok * stride_shgate_x;
    float sum = 0.0f;
    if ((shexp_k & 3) == 0 && (((uintptr_t) x_row & 15U) == 0U) &&
            (((uintptr_t) shgate_w_ptr & (shexp_bf16 ? 7U : 15U)) == 0U)) {
        const int n4 = shexp_k >> 2;
        const float4 * x4 = reinterpret_cast<const float4 *>(x_row);
        if (shexp_bf16) {
            const uint2 * w4 = reinterpret_cast<const uint2 *>(shgate_w_ptr);
            for (int c = tid; c < n4; c += 256) {
                const uint2  wu = w4[c];
                const float2 w0 = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162 *>(&wu.x));
                const float2 w1 = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162 *>(&wu.y));
                const float4 tx = x4[c];
                sum = fmaf(w0.x, tx.x, sum);
                sum = fmaf(w0.y, tx.y, sum);
                sum = fmaf(w1.x, tx.z, sum);
                sum = fmaf(w1.y, tx.w, sum);
            }
        } else {
            const float4 * w4 = reinterpret_cast<const float4 *>(shgate_w_ptr);
            for (int c = tid; c < n4; c += 256) {
                const float4 tw = w4[c];
                const float4 tx = x4[c];
                sum = fmaf(tw.x, tx.x, sum);
                sum = fmaf(tw.y, tx.y, sum);
                sum = fmaf(tw.z, tx.z, sum);
                sum = fmaf(tw.w, tx.w, sum);
            }
        }
    } else {
        for (int c = tid; c < shexp_k; c += 256) {
            const float w = shexp_bf16
                ? __bfloat162float(reinterpret_cast<const nv_bfloat16 *>(shgate_w_ptr)[c])
                : reinterpret_cast<const float *>(shgate_w_ptr)[c];
            sum = fmaf(w, x_row[c], sum);
        }
    }
    sum = warp_reduce_sum(sum);
    __shared__ float s_red[8];
    __shared__ float s_g;
    if (lane == 0) {
        s_red[warp] = sum;
    }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_red[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) {
            s_g = 1.0f / (1.0f + expf(-v));
        }
    }
    __syncthreads();
    const float g = s_g;
    const float * sh_row = shexp_out_ptr + (int64_t) tok * stride_shexp_out;
    float * dst_row      = dst_ptr + (int64_t) tok * M;
    if ((M & 3) == 0 && (((uintptr_t) sh_row & 15U) == 0U) && (((uintptr_t) dst_row & 15U) == 0U)) {
        const int m4 = M >> 2;
        const float4 * s4 = reinterpret_cast<const float4 *>(sh_row);
        float4 * d4       = reinterpret_cast<float4 *>(dst_row);
        for (int i = tid; i < m4; i += 256) {
            const float4 sv = s4[i];
            d4[i] = make_float4(g * sv.x, g * sv.y, g * sv.z, g * sv.w);
        }
    } else {
        for (int m = tid; m < M; m += 256) {
            dst_row[m] = g * sh_row[m];
        }
    }
}

static void nvfp4_split_prefill_set_carveout_once(int device) {
    static std::atomic<uint32_t> configured_mask{0};
    if (device < 0 || device >= 32) {
        return;
    }
    const uint32_t bit = 1u << device;
    if ((configured_mask.load(std::memory_order_acquire) & bit) != 0) {
        return;
    }
    (void) cudaFuncSetAttribute(nvfp4_split_moe_prefill_mma_kernel<true, 32, false, false>,
        cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void) cudaFuncSetAttribute(nvfp4_split_moe_prefill_mma_kernel<true, 64, false, false>,
        cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void) cudaFuncSetAttribute(nvfp4_split_moe_prefill_mma_kernel<true, 64, false, true>,
        cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void) cudaFuncSetAttribute(nvfp4_split_moe_prefill_mma_kernel<false, 32, false, false>,
        cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void) cudaFuncSetAttribute(nvfp4_split_moe_prefill_mma_kernel<false, 64, false, false>,
        cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void) cudaFuncSetAttribute(nvfp4_split_moe_prefill_mma_kernel<false, 64, false, true>,
        cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void) cudaFuncSetAttribute(nvfp4_split_moe_prefill_mma_kernel<false, 32, true, false>,
        cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void) cudaFuncSetAttribute(nvfp4_split_moe_prefill_mma_kernel<false, 64, true, false>,
        cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void) cudaFuncSetAttribute(nvfp4_split_moe_prefill_mma_kernel<false, 64, true, true>,
        cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void) cudaGetLastError();
    configured_mask.fetch_or(bit, std::memory_order_release);
}

static bool ggml_cuda_nvfp4_split_prefill_grouped_enabled() {
    static const bool enabled = []() {
        const char * env = std::getenv("GGML_CUDA_NVFP4_PREFILL_GROUPED");
        return env == nullptr || std::atoi(env) != 0;
    }();
    return enabled;
}

static bool ggml_cuda_nvfp4_split_prefill_reduce_enabled() {
    static const bool enabled = []() {
        const char * env = std::getenv("GGML_CUDA_NVFP4_PREFILL_REDUCE");
        return env == nullptr || std::atoi(env) != 0;
    }();
    return enabled;
}

static bool ggml_cuda_nvfp4_split_prefill_f16acc_enabled(int cc) {
    static const int env_mode = []() {
        const char * env = std::getenv("GGML_CUDA_NVFP4_PREFILL_F16ACC");
        if (env == nullptr) {
            return -1;
        }
        return std::atoi(env) != 0 ? 1 : 0;
    }();
    if (env_mode >= 0) {
        return env_mode != 0;
    }
    // Consumer Ampere (sm_86/sm_87) and Ada (sm_89) have 2x Tensor Core throughput for FP16-accumulate MMA.
    return cc == 860 || cc == 870 || cc == 890;
}

bool ggml_cuda_nvfp4_split_prefill_fp16_enabled(int cc) {
    static const bool enabled = []() {
        const char * env = std::getenv("GGML_CUDA_NVFP4_PREFILL_FP16");
        return env == nullptr || std::atoi(env) != 0;
    }();
    return enabled && cc >= GGML_CUDA_CC_AMPERE &&
        ggml_cuda_nvfp4_split_prefill_grouped_enabled() &&
        ggml_cuda_nvfp4_split_prefill_reduce_enabled();
}

struct nvfp4_prefill_route_cache_entry {
    std::mutex   mtx;
    int32_t *    pair_tok  = nullptr;
    int32_t *    pair_sl   = nullptr;
    int4 *       tiles     = nullptr;
    int32_t *    tiles_n   = nullptr;
    int64_t      cap_pairs = 0;
    int64_t      cap_tiles = 0;
    const void * ids_tensor = nullptr;
    const void * ids_data   = nullptr;
    cudaStream_t stream     = nullptr;
    int64_t      n_tokens   = 0;
    int64_t      n_used     = 0;
    int64_t      E          = 0;
    int64_t      s_ids      = 0;
    int          tm         = 0;
    bool         valid      = false;

    bool ensure_locked(int device, int64_t need_pairs, int64_t need_tiles) {
        if (pair_tok && pair_sl && tiles && tiles_n &&
                cap_pairs >= need_pairs && cap_tiles >= need_tiles) {
            return true;
        }
        ggml_cuda_set_device(device);
        const int64_t alloc_pairs = std::max<int64_t>(need_pairs, 2048 * 8);
        const int64_t alloc_tiles = std::max<int64_t>(need_tiles, 1024);
        int32_t * n_pt = nullptr;
        int32_t * n_ps = nullptr;
        int4 *    n_tl = nullptr;
        int32_t * n_tn = nullptr;
        if (cudaMalloc(&n_pt, (size_t) alloc_pairs * sizeof(int32_t)) != cudaSuccess ||
                cudaMalloc(&n_ps, (size_t) alloc_pairs * sizeof(int32_t)) != cudaSuccess ||
                cudaMalloc(&n_tl, (size_t) alloc_tiles * sizeof(int4)) != cudaSuccess ||
                cudaMalloc(&n_tn, sizeof(int32_t)) != cudaSuccess) {
            (void) cudaGetLastError();
            if (n_pt) cudaFree(n_pt);
            if (n_ps) cudaFree(n_ps);
            if (n_tl) cudaFree(n_tl);
            if (n_tn) cudaFree(n_tn);
            return false;
        }
        if (pair_tok) cudaFree(pair_tok);
        if (pair_sl)  cudaFree(pair_sl);
        if (tiles)    cudaFree(tiles);
        if (tiles_n)  cudaFree(tiles_n);
        pair_tok  = n_pt;
        pair_sl   = n_ps;
        tiles     = n_tl;
        tiles_n   = n_tn;
        cap_pairs = alloc_pairs;
        cap_tiles = alloc_tiles;
        valid     = false;
        return true;
    }
};

static nvfp4_prefill_route_cache_entry & nvfp4_prefill_get_route_cache(int device) {
    // Intentionally immortal to avoid cudaFree during libcudart process teardown.
    static auto * table = new nvfp4_prefill_route_cache_entry[32]();
    return table[device];
}

static bool nvfp4_prefill_route_cache_would_hit(
        int device, cudaStream_t stream,
        const ggml_tensor * ids, const void * ids_data,
        int64_t n_tokens, int64_t n_used, int64_t E, int64_t s_ids) {
    if (device < 0 || device >= 32 || n_tokens > 2048 || ids == nullptr || ids->op == GGML_OP_NONE) {
        return false;
    }
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_st) != cudaSuccess || cap_st != cudaStreamCaptureStatusNone) {
        return false;
    }
    const int tm = (n_tokens <= 512) ? 32 : 64;
    auto & rc = nvfp4_prefill_get_route_cache(device);
    std::lock_guard<std::mutex> lock(rc.mtx);
    return rc.valid && rc.stream == stream &&
        rc.ids_tensor == ids && rc.ids_data == ids_data &&
        rc.n_tokens == n_tokens && rc.n_used == n_used &&
        rc.E == E && rc.s_ids == s_ids && rc.tm == tm;
}

static bool ggml_cuda_nvfp4_split_moe_prefill_grouped(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * up_w,
        const ggml_tensor * gate_w,
        const ggml_tensor * x,
        const ggml_tensor * ids,
        const float * us_p,
        const float * gs_p,
        ggml_tensor * dst,
        int64_t K, int64_t M, int64_t E,
        int64_t n_used, int64_t n_tokens, int64_t expert_bytes,
        int64_t s11, int64_t s12, int64_t s_ids, int64_t sd1, int64_t sd2,
        bool fused_reduce = false,
        const float * weights_d = nullptr,
        const int32_t * ids_override = nullptr,
        bool out_fp16 = false,
        bool x_is_fp16 = false,
        const __half * x_h_override = nullptr) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!ggml_cuda_nvfp4_split_prefill_grouped_enabled() ||
            cc < GGML_CUDA_CC_AMPERE ||
            E < 1 || E > NVFP4_PREFILL_MAX_EXPERTS || n_tokens < 16) {
        return false;
    }

    const bool has_gate    = (gate_w != nullptr);
    const bool use_f16_acc = ggml_cuda_nvfp4_split_prefill_f16acc_enabled(cc);
    const int  nchannels_y = (int) x->ne[1];
    constexpr int64_t MAX_CHUNK_TOKENS = 2048;
    const int64_t alloc_tokens = std::min<int64_t>(n_tokens, MAX_CHUNK_TOKENS);
    const int64_t max_pairs    = alloc_tokens * n_used;
    const int64_t max_tiles_a  = std::max(
        (E + 1) + max_pairs / 64,
        (E + 1) + (std::min<int64_t>(alloc_tokens, 512) * n_used) / 32);

    cudaStream_t stream = ctx.stream();
    nvfp4_split_prefill_set_carveout_once(ctx.device);

    const int32_t * ids_base = ids_override ? ids_override : (const int32_t *) ids->data;
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    const bool allow_route_cache = (ctx.device >= 0 && ctx.device < 32 &&
        n_tokens <= MAX_CHUNK_TOKENS &&
        ids->op != GGML_OP_NONE &&
        cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
        cap_st == cudaStreamCaptureStatusNone);

    ggml_cuda_pool_alloc<__half>  x_fp16_buf(ctx.pool());
    if (!x_is_fp16 && x_h_override == nullptr) {
        x_fp16_buf.alloc((size_t) alloc_tokens * (size_t) nchannels_y * (size_t) K);
    }
    ggml_cuda_pool_alloc<int32_t> pair_tok_buf(ctx.pool());
    ggml_cuda_pool_alloc<int32_t> pair_sl_buf(ctx.pool());
    ggml_cuda_pool_alloc<int4>    tiles_buf(ctx.pool());
    ggml_cuda_pool_alloc<int32_t> tiles_n_buf(ctx.pool());

    const int tn_out = has_gate ? 64 : 128;
    const int gx     = (int) ((M + tn_out - 1) / tn_out);

    for (int64_t t0 = 0; t0 < n_tokens; t0 += MAX_CHUNK_TOKENS) {
        const int nt       = (int) std::min<int64_t>(MAX_CHUNK_TOKENS, n_tokens - t0);
        const int tm       = (nt <= 512) ? 32 : 64;
        const int max_tile = (int) ((E + 1) + ((int64_t) nt * n_used) / tm);

        const float   * x_off   = (const float *) x->data + t0 * s12;
        const int32_t * ids_off = ids_base + t0 * s_ids;
        const float   * w_off   = weights_d ? (weights_d + t0 * n_used) : nullptr;
        float         * dst_off = (has_gate && out_fp16)
            ? reinterpret_cast<float *>(reinterpret_cast<__half *>(dst->data) + t0 * sd2)
            : ((float *) dst->data + t0 * sd2);

        const __half * x_h_ptr = nullptr;
        if (x_h_override != nullptr) {
            x_h_ptr = x_h_override + t0 * (int64_t) nchannels_y * K;
        } else if (x_is_fp16) {
            x_h_ptr = reinterpret_cast<const __half *>(x->data) + t0 * (int64_t) nchannels_y * K;
        } else {
            const int64_t n_rows_x = (int64_t) nt * nchannels_y;
            const int64_t total4   = n_rows_x * (K >> 2);
            const int     xb       = (int) ((total4 + 255) / 256);
            nvfp4_split_prefill_x_to_f16_kernel<<<(unsigned) xb, 256, 0, stream>>>(
                x_off, x_fp16_buf.get(), n_rows_x, (int) K, nchannels_y, s11, s12);
            x_h_ptr = x_fp16_buf.get();
        }

        int32_t * pt_ptr = nullptr;
        int32_t * ps_ptr = nullptr;
        int4    * tl_ptr = nullptr;
        int32_t * tn_ptr = nullptr;
        bool route_hit = false;

        if (allow_route_cache) {
            auto & rc = nvfp4_prefill_get_route_cache(ctx.device);
            std::lock_guard<std::mutex> lock(rc.mtx);
            if (!has_gate && rc.valid && rc.stream == stream &&
                    rc.ids_tensor == ids && rc.ids_data == ids->data &&
                    rc.n_tokens == n_tokens && rc.n_used == n_used &&
                    rc.E == E && rc.s_ids == s_ids && rc.tm == tm) {
                pt_ptr = rc.pair_tok;
                ps_ptr = rc.pair_sl;
                tl_ptr = rc.tiles;
                tn_ptr = rc.tiles_n;
                rc.valid = false; // single-use handoff Gate+Up -> Down
                route_hit = true;
            } else if (has_gate && rc.ensure_locked(ctx.device, max_pairs, max_tiles_a)) {
                pt_ptr = rc.pair_tok;
                ps_ptr = rc.pair_sl;
                tl_ptr = rc.tiles;
                tn_ptr = rc.tiles_n;
                // Only publish if dst cannot alias ids.
                const uintptr_t d0 = (uintptr_t) dst->data, d1 = d0 + ggml_cuda_tensor_span_bytes(dst);
                const uintptr_t i0 = (uintptr_t) ids_base,  i1 = i0 + ggml_cuda_tensor_span_bytes(ids);
                const bool overlap = (d0 < i1 && i0 < d1);
                rc.ids_tensor = ids;
                rc.ids_data   = ids_base;
                rc.stream     = stream;
                rc.n_tokens   = n_tokens;
                rc.n_used     = n_used;
                rc.E          = E;
                rc.s_ids      = s_ids;
                rc.tm         = tm;
                rc.valid      = !overlap;
            } else {
                rc.valid = false;
            }
        }
        if (pt_ptr == nullptr) {
            if (pair_tok_buf.get() == nullptr) {
                pair_tok_buf.alloc((size_t) max_pairs);
                pair_sl_buf.alloc((size_t) max_pairs);
                tiles_buf.alloc((size_t) max_tiles_a);
                tiles_n_buf.alloc(1);
            }
            pt_ptr = pair_tok_buf.get();
            ps_ptr = pair_sl_buf.get();
            tl_ptr = tiles_buf.get();
            tn_ptr = tiles_n_buf.get();
        }

        if (!route_hit) {
            nvfp4_split_prefill_route_kernel<<<1, 512, 0, stream>>>(
                ids_off, nt, (int) n_used, (int) E, s_ids, tm,
                pt_ptr, ps_ptr, tl_ptr, tn_ptr);
        }

        const dim3 grid((unsigned) gx, (unsigned) max_tile, 1);
        if (has_gate) {
            if (tm == 32) {
                nvfp4_split_moe_prefill_mma_kernel<true, 32, false, false><<<grid, 256, 0, stream>>>(
                    (const uint8_t *) up_w->data, (const uint8_t *) gate_w->data,
                    x_h_ptr, us_p, gs_p, nullptr,
                    pt_ptr, ps_ptr, tl_ptr, tn_ptr,
                    dst_off, (int) K, (int) M, nchannels_y, (int) n_used, expert_bytes, sd1, sd2, out_fp16);
            } else if (use_f16_acc) {
                nvfp4_split_moe_prefill_mma_kernel<true, 64, false, true><<<grid, 256, 0, stream>>>(
                    (const uint8_t *) up_w->data, (const uint8_t *) gate_w->data,
                    x_h_ptr, us_p, gs_p, nullptr,
                    pt_ptr, ps_ptr, tl_ptr, tn_ptr,
                    dst_off, (int) K, (int) M, nchannels_y, (int) n_used, expert_bytes, sd1, sd2, out_fp16);
            } else {
                nvfp4_split_moe_prefill_mma_kernel<true, 64, false, false><<<grid, 256, 0, stream>>>(
                    (const uint8_t *) up_w->data, (const uint8_t *) gate_w->data,
                    x_h_ptr, us_p, gs_p, nullptr,
                    pt_ptr, ps_ptr, tl_ptr, tn_ptr,
                    dst_off, (int) K, (int) M, nchannels_y, (int) n_used, expert_bytes, sd1, sd2, out_fp16);
            }
        } else if (fused_reduce) {
            if (tm == 32) {
                nvfp4_split_moe_prefill_mma_kernel<false, 32, true, false><<<grid, 256, 0, stream>>>(
                    (const uint8_t *) up_w->data, nullptr,
                    x_h_ptr, us_p, nullptr, w_off,
                    pt_ptr, ps_ptr, tl_ptr, tn_ptr,
                    dst_off, (int) K, (int) M, nchannels_y, (int) n_used, expert_bytes, sd1, sd2, false);
            } else if (use_f16_acc) {
                nvfp4_split_moe_prefill_mma_kernel<false, 64, true, true><<<grid, 256, 0, stream>>>(
                    (const uint8_t *) up_w->data, nullptr,
                    x_h_ptr, us_p, nullptr, w_off,
                    pt_ptr, ps_ptr, tl_ptr, tn_ptr,
                    dst_off, (int) K, (int) M, nchannels_y, (int) n_used, expert_bytes, sd1, sd2, false);
            } else {
                nvfp4_split_moe_prefill_mma_kernel<false, 64, true, false><<<grid, 256, 0, stream>>>(
                    (const uint8_t *) up_w->data, nullptr,
                    x_h_ptr, us_p, nullptr, w_off,
                    pt_ptr, ps_ptr, tl_ptr, tn_ptr,
                    dst_off, (int) K, (int) M, nchannels_y, (int) n_used, expert_bytes, sd1, sd2, false);
            }
        } else {
            if (tm == 32) {
                nvfp4_split_moe_prefill_mma_kernel<false, 32, false, false><<<grid, 256, 0, stream>>>(
                    (const uint8_t *) up_w->data, nullptr,
                    x_h_ptr, us_p, nullptr, nullptr,
                    pt_ptr, ps_ptr, tl_ptr, tn_ptr,
                    dst_off, (int) K, (int) M, nchannels_y, (int) n_used, expert_bytes, sd1, sd2, false);
            } else if (use_f16_acc) {
                nvfp4_split_moe_prefill_mma_kernel<false, 64, false, true><<<grid, 256, 0, stream>>>(
                    (const uint8_t *) up_w->data, nullptr,
                    x_h_ptr, us_p, nullptr, nullptr,
                    pt_ptr, ps_ptr, tl_ptr, tn_ptr,
                    dst_off, (int) K, (int) M, nchannels_y, (int) n_used, expert_bytes, sd1, sd2, false);
            } else {
                nvfp4_split_moe_prefill_mma_kernel<false, 64, false, false><<<grid, 256, 0, stream>>>(
                    (const uint8_t *) up_w->data, nullptr,
                    x_h_ptr, us_p, nullptr, nullptr,
                    pt_ptr, ps_ptr, tl_ptr, tn_ptr,
                    dst_off, (int) K, (int) M, nchannels_y, (int) n_used, expert_bytes, sd1, sd2, false);
            }
        }
    }
    return true;
}

// -----------------------------------------------------------------------------
// Multi-token (2 <= T <= 8) Split-NVFP4 Gate/Up (or generic MUL_MAT_ID) MMA
// -----------------------------------------------------------------------------
template <bool HAS_GATE, bool OUT_FP16, bool X_FP16 = false, bool USE_L2_256B = false, bool FAST_2048_K8 = false>
static __global__ __launch_bounds__(4 * 32, 6) void nvfp4_split_moe_gate_up_t8_mma(
        const uint8_t * __restrict__ up_ptr,
        const uint8_t * __restrict__ gate_ptr,
        const float * __restrict__ x_ptr,
        const int32_t * __restrict__ ids_ptr,
        const float * __restrict__ up_scale_ptr,
        const float * __restrict__ gate_scale_ptr,
        float * __restrict__ dst_ptr,
        const int ncols_x, const int nrows_x, const int n_experts,
        const int n_expert_used, const int n_tokens, const int nchannels_y,
        const int64_t expert_bytes,
        const int64_t stride_channel_y, const int64_t stride_col_y,
        const int64_t stride_channel_dst, const int64_t stride_col_ids, const int64_t stride_col_dst) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    constexpr int NWARPS   = 4;
    constexpr int ROWS_CTA = HAS_GATE ? 8 : 16;

    const int lane   = threadIdx.x; // 0..31
    const int warp   = threadIdx.y; // 0..3
    const int gid    = lane >> 2;   // 0..7
    const int gth    = lane & 3;    // 0..3
    const int slot   = (int) blockIdx.y;
    const int m0     = (int) blockIdx.x * ROWS_CTA;
    const int row0   = m0 + gid;
    const int row1   = HAS_GATE ? row0 : (m0 + gid + 8);
    const bool has_r0 = FAST_2048_K8 ? true : (row0 < nrows_x);
    const bool has_r1 = FAST_2048_K8 ? true : (HAS_GATE ? has_r0 : (row1 < nrows_x));
    const int n_used_eff = FAST_2048_K8 ? 8 : n_expert_used;
    const int nslots  = n_tokens * n_used_eff;
    const uint32_t slot_bits = FAST_2048_K8 ? 0xFFU : ((1U << n_used_eff) - 1U);

    const int s_lo = lane;
    const int s_hi = lane + 32;
    const bool used_eq_8 = FAST_2048_K8 || (n_expert_used == 8);
    int e_lo = -1, e_hi = -1;
    if (s_lo < nslots) {
        const int tok = used_eq_8 ? (s_lo >> 3) : (s_lo / n_used_eff);
        const int sl  = used_eq_8 ? (s_lo & 7)  : (s_lo - tok * n_used_eff);
        e_lo = ids_ptr[(int64_t) tok * stride_col_ids + sl];
    }
    if (s_hi < nslots) {
        const int tok = used_eq_8 ? (s_hi >> 3) : (s_hi / n_used_eff);
        const int sl  = used_eq_8 ? (s_hi & 7)  : (s_hi - tok * n_used_eff);
        e_hi = ids_ptr[(int64_t) tok * stride_col_ids + sl];
    }
    const int expert    = __shfl_sync(0xffffffffU, (slot < 32) ? e_lo : e_hi, slot & 31);
    const uint32_t m_lo = __ballot_sync(0xffffffffU, s_lo < nslots && e_lo == expert);
    const uint32_t m_hi = __ballot_sync(0xffffffffU, s_hi < nslots && e_hi == expert);
    uint64_t mask = uint64_t(m_lo) | (uint64_t(m_hi) << 32);

    if constexpr (FAST_2048_K8) {
        if (__ffsll((long long) mask) - 1 != slot) {
            return;
        }
    } else if (nchannels_y > 1) {
        const int my_tok = slot / n_used_eff;
        const int my_sl  = slot - my_tok * n_used_eff;
        const uint32_t my_tm = uint32_t(mask >> (my_tok * n_used_eff)) & slot_bits;
        const int first_sl_in_tok = __ffs(my_tm) - 1;
        if (my_sl != first_sl_in_tok) {
            // Handle duplicate same-expert slot within the same token independently (rare).
            mask = 1ULL << slot;
        } else {
            // Build group mask with only the first matching slot of each token.
            uint64_t lane_bit = 0ULL;
            if (lane < n_tokens) {
                const uint32_t tm = uint32_t(mask >> (lane * n_used_eff)) & slot_bits;
                if (tm) {
                    const uint32_t low = tm & (~tm + 1U);
                    lane_bit = uint64_t(low) << (lane * n_used_eff);
                }
            }
            lane_bit |= __shfl_xor_sync(0xffffffffU, lane_bit, 1);
            lane_bit |= __shfl_xor_sync(0xffffffffU, lane_bit, 2);
            lane_bit |= __shfl_xor_sync(0xffffffffU, lane_bit, 4);
            mask = __shfl_sync(0xffffffffU, lane_bit, 0);
            if (__ffsll((long long) mask) - 1 != slot) {
                return;
            }
        }
    } else {
        if (__ffsll((long long) mask) - 1 != slot) {
            return;
        }
    }

    __shared__ float s_part[NWARPS][4][32];

    const bool valid_exp = (expert >= 0 && expert < n_experts);
    const int  ncols_eff = FAST_2048_K8 ? 2048 : ncols_x;
    const int  n_chunks  = ncols_eff >> 5; // 32 weights per chunk
    const int  n_groups  = n_chunks >> 2;  // 128 weights per warp-group (4 lanes x 32 weights)
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;

    if (valid_exp && (FAST_2048_K8 || warp < n_groups)) {
        const int64_t cb = ncols_eff >> 1;
        const int64_t sb = ncols_eff >> 4;
        const int64_t codes_bytes = (int64_t) nrows_x * cb;
        const uint8_t * w0_base = up_ptr + (int64_t) expert * expert_bytes;
        const uint8_t * w1_base = HAS_GATE ? (gate_ptr + (int64_t) expert * expert_bytes) : w0_base;
        const uint8_t * r0_c = has_r0 ? (w0_base + (int64_t) row0 * cb) : nullptr;
        const uint8_t * r0_s = has_r0 ? (w0_base + codes_bytes + (int64_t) row0 * sb) : nullptr;
        const uint8_t * r1_c = has_r1 ? (w1_base + (int64_t) row1 * cb) : nullptr;
        const uint8_t * r1_s = has_r1 ? (w1_base + codes_bytes + (int64_t) row1 * sb) : nullptr;

        const uint32_t tm_gid = (gid < n_tokens) ? (uint32_t(mask >> (gid * n_used_eff)) & slot_bits) : 0U;
        const bool tok_active = (tm_gid != 0U);
        int ch_y = 0;
        if (!FAST_2048_K8 && tok_active && nchannels_y > 1) {
            const int sl_gid = __ffs(tm_gid) - 1;
            ch_y = sl_gid % nchannels_y;
        }
        const float * x_tok_f = (!X_FP16 && tok_active)
            ? (x_ptr + (int64_t) gid * stride_col_y + (int64_t) ch_y * stride_channel_y) : nullptr;
        const __half * x_tok_h = (X_FP16 && tok_active)
            ? (reinterpret_cast<const __half *>(x_ptr) + (int64_t) gid * (FAST_2048_K8 ? 2048 : stride_col_y) + (int64_t) ch_y * stride_channel_y) : nullptr;

        // Double-buffer weight fragments only (keep x_tok_h loads in L1) so register count stays <= 80
        // under __launch_bounds__(128, 6) for 6 active blocks/SM and zero local-memory spills.
        struct split_w_frag {
            uint4 q0, q1;
            uint16_t s0, s1;
        };
        auto load_w = [&](int c_idx, split_w_frag & f) {
            if (has_r0) {
                f.q0 = nvfp4_split_ld_u128<USE_L2_256B>(reinterpret_cast<const uint4 *>(r0_c + c_idx * 16));
                f.s0 = nvfp4_split_ld_u16<USE_L2_256B>(reinterpret_cast<const uint16_t *>(r0_s + c_idx * 2));
            } else {
                f.q0 = make_uint4(0U, 0U, 0U, 0U); f.s0 = 0U;
            }
            if (has_r1) {
                f.q1 = nvfp4_split_ld_u128<USE_L2_256B>(reinterpret_cast<const uint4 *>(r1_c + c_idx * 16));
                f.s1 = nvfp4_split_ld_u16<USE_L2_256B>(reinterpret_cast<const uint16_t *>(r1_s + c_idx * 2));
            } else {
                f.q1 = make_uint4(0U, 0U, 0U, 0U); f.s1 = 0U;
            }
        };

        split_w_frag nxt;
        load_w(4 * warp + gth, nxt);
        if (FAST_2048_K8 || n_groups == 16) {
            // Specialized unrolled K=2048 fast path (4 iterations per warp, zero loop branch overhead).
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int grp = warp + it * NWARPS;
                const split_w_frag cur = nxt;
                if (it + 1 < 4) {
                    load_w(4 * (grp + NWARPS) + gth, nxt);
                }
                const int x_off = (4 * grp + gth) * 32;
                if constexpr (X_FP16) {
                    nvfp4_split_mma_chunk32_f16ptr(cur.q0, cur.s0, cur.q1, cur.s1,
                        x_tok_h ? (x_tok_h + x_off) : nullptr, c0, c1, c2, c3);
                } else {
                    nvfp4_split_mma_chunk32_f32ptr(cur.q0, cur.s0, cur.q1, cur.s1,
                        x_tok_f ? (x_tok_f + x_off) : nullptr, c0, c1, c2, c3);
                }
            }
        } else {
            for (int grp = warp; grp < n_groups; grp += NWARPS) {
                const split_w_frag cur = nxt;
                if (grp + NWARPS < n_groups) {
                    load_w(4 * (grp + NWARPS) + gth, nxt);
                }
                const int x_off = (4 * grp + gth) * 32;
                if constexpr (X_FP16) {
                    nvfp4_split_mma_chunk32_f16ptr(cur.q0, cur.s0, cur.q1, cur.s1,
                        x_tok_h ? (x_tok_h + x_off) : nullptr, c0, c1, c2, c3);
                } else {
                    nvfp4_split_mma_chunk32_f32ptr(cur.q0, cur.s0, cur.q1, cur.s1,
                        x_tok_f ? (x_tok_f + x_off) : nullptr, c0, c1, c2, c3);
                }
            }
        }
    }

    s_part[warp][0][lane] = c0;
    s_part[warp][1][lane] = c1;
    s_part[warp][2][lane] = c2;
    s_part[warp][3][lane] = c3;
    __syncthreads();

    if (warp == 0) {
        float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
        if (valid_exp) {
#pragma unroll
            for (int w = 0; w < NWARPS; ++w) {
                r0 += s_part[w][0][lane];
                r1 += s_part[w][1][lane];
                r2 += s_part[w][2][lane];
                r3 += s_part[w][3][lane];
            }
        }
        const float xsc = ((valid_exp && up_scale_ptr) ? up_scale_ptr[expert] : 1.0f) * 128.0f;
        const float gsc = ((valid_exp && gate_scale_ptr) ? gate_scale_ptr[expert] : 1.0f) * 128.0f;

        auto emit_row = [&](int tok, float v0_raw, float v1_raw) {
            if (tok >= n_tokens) {
                return;
            }
            uint32_t tm = uint32_t(mask >> (tok * n_used_eff)) & slot_bits;
            if (!tm) {
                return;
            }
            if constexpr (HAS_GATE) {
                if (has_r0) {
                    const float v = valid_exp ? ((v0_raw * xsc) * ggml_cuda_op_silu_single(v1_raw * gsc)) : 0.0f;
                    __half vh;
                    if constexpr (OUT_FP16) {
                        vh = __float2half_rn(fminf(fmaxf(v, -65504.0f), 65504.0f));
                    }
                    while (tm) {
                        const int sl = __ffs(tm) - 1;
                        tm &= tm - 1U;
                        const int64_t idx = (int64_t) tok * stride_col_dst + (int64_t) sl * stride_channel_dst + row0;
                        if constexpr (OUT_FP16) {
                            reinterpret_cast<__half *>(dst_ptr)[idx] = vh;
                        } else {
                            dst_ptr[idx] = v;
                        }
                    }
                }
            } else {
                const float v0 = (valid_exp && has_r0) ? (v0_raw * xsc) : 0.0f;
                const float v1 = (valid_exp && has_r1) ? (v1_raw * xsc) : 0.0f;
                while (tm) {
                    const int sl = __ffs(tm) - 1;
                    tm &= tm - 1U;
                    const int64_t base_off = (int64_t) tok * stride_col_dst + (int64_t) sl * stride_channel_dst;
                    if (has_r0) { dst_ptr[base_off + row0] = v0; }
                    if (has_r1) { dst_ptr[base_off + row1] = v1; }
                }
            }
        };
        emit_row(2 * gth + 0, r0, r2);
        emit_row(2 * gth + 1, r1, r3);
    }
#else
    GGML_UNUSED_VARS(up_ptr, gate_ptr, x_ptr, ids_ptr, up_scale_ptr, gate_scale_ptr, dst_ptr,
        ncols_x, nrows_x, n_experts, n_expert_used, n_tokens, nchannels_y, expert_bytes,
        stride_channel_y, stride_col_y, stride_channel_dst, stride_col_ids, stride_col_dst);
    NO_DEVICE_CODE;
#endif
}

// -----------------------------------------------------------------------------
// Multi-token (2 <= T <= 8) Split-NVFP4 Down + Reduction + Optional ShExp + HC Post
// 8 warps/CTA (DOWN_PAR=4 x DOWN_GROUPS=2 for K=256; DOWN_PAR=2 x DOWN_GROUPS=4 for K=512),
// double-buffered s_part[2] + bank-conflict-free s_ybuf[8][8][18], zero register spills,
// preloaded epilogue (shexp_out + hc_res) hidden behind W2, 128-thread parallel epilogue!
// -----------------------------------------------------------------------------
template <bool HAS_SHEXP, bool HAS_HC_POST, bool X_FP16, int DOWN_GROUPS, bool FAST_2048_K8, bool USE_L2_256B = false>
static __global__ __launch_bounds__(8 * 32) void nvfp4_split_moe_down_t8_mma(
        const uint8_t * __restrict__ vx_ptr,
        const float * __restrict__ x_ptr,
        const int32_t * __restrict__ ids_ptr,
        const float * __restrict__ x_scale_ptr,
        const float * __restrict__ weights_ptr,
        const float * __restrict__ d_shgate_ptr,
        const float * __restrict__ shexp_out_ptr,
        const float * __restrict__ hc_res_ptr,
        const float * __restrict__ hc_inj_ptr,
        float * __restrict__ dst_ptr,
        const int ncols_x, const int nrows_x, const int n_experts, const int n_expert_used,
        const int n_tokens, const int nchannels_y, const int64_t expert_bytes,
        const int64_t stride_channel_y, const int64_t stride_col_y, const int64_t stride_col_ids,
        const int64_t stride_shexp_out,
        const int64_t hc_inj_sp0, const int64_t hc_inj_sp1, const float hc_inj_scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    constexpr int NWARPS      = 8;
    constexpr int DOWN_PAR    = NWARPS / DOWN_GROUPS; // 4 for K=256 (DG=2), 2 for K=512 (DG=4)
    constexpr int YBUF_STRIDE = 18; // 8*18=144 = 16 mod 32 -> zero bank conflicts on epilogue reads
    constexpr int K_CONST     = DOWN_GROUPS * 128; // 256 for DG=2, 512 for DG=4
    constexpr int CB_CONST    = K_CONST >> 1;      // 128 or 256
    constexpr int SB_CONST    = K_CONST >> 4;      // 16 or 32
    constexpr int R_FAST      = 2048;
    constexpr int TOPK_FAST   = 8;
    constexpr int64_t CODES_BYTES_FAST = (int64_t) R_FAST * CB_CONST;
    constexpr int64_t EXP_BYTES_FAST   = (int64_t) R_FAST * (CB_CONST + SB_CONST);

    const int lane   = threadIdx.x; // 0..31
    const int warp   = threadIdx.y; // 0..7
    const int tid    = warp * 32 + lane;
    const int gid    = lane >> 2;   // 0..7
    const int gth    = lane & 3;    // 0..3
    const int m0     = (int) blockIdx.x * 16;
    const int row0   = m0 + gid;
    const int row1   = m0 + gid + 8;
    const int R_eff  = FAST_2048_K8 ? R_FAST : nrows_x;
    const int K_used = FAST_2048_K8 ? TOPK_FAST : n_expert_used;
    const bool has_r0 = FAST_2048_K8 ? true : (row0 < nrows_x);
    const bool has_r1 = FAST_2048_K8 ? true : (row1 < nrows_x);
    const int nslots  = n_tokens * K_used;
    const uint32_t slot_bits = FAST_2048_K8 ? 0xFFU : ((1U << n_expert_used) - 1U);

    __shared__ alignas(16) float s_part[2][NWARPS][32][4];
    __shared__ float    s_ybuf[8][8][YBUF_STRIDE];
    __shared__ int32_t  s_uexp[64];
    __shared__ uint64_t s_umask[64];
    __shared__ int      s_nuniq;
    __shared__ float    s_pv[8][4];

    if (warp == 0) {
        const int s_lo = lane;
        const int s_hi = lane + 32;
        int e_lo = -1, e_hi = -1;
        if constexpr (FAST_2048_K8) {
            if (s_lo < nslots) { e_lo = ids_ptr[(int64_t) (s_lo >> 3) * stride_col_ids + (s_lo & 7)]; }
            if (s_hi < nslots) { e_hi = ids_ptr[(int64_t) (s_hi >> 3) * stride_col_ids + (s_hi & 7)]; }
        } else {
            const bool used_eq_8 = (n_expert_used == 8);
            if (s_lo < nslots) {
                const int tok = used_eq_8 ? (s_lo >> 3) : (s_lo / n_expert_used);
                const int sl  = used_eq_8 ? (s_lo & 7)  : (s_lo - tok * n_expert_used);
                e_lo = ids_ptr[(int64_t) tok * stride_col_ids + sl];
            }
            if (s_hi < nslots) {
                const int tok = used_eq_8 ? (s_hi >> 3) : (s_hi / n_expert_used);
                const int sl  = used_eq_8 ? (s_hi & 7)  : (s_hi - tok * n_expert_used);
                e_hi = ids_ptr[(int64_t) tok * stride_col_ids + sl];
            }
        }
        uint64_t rem = (nslots == 64) ? ~0ULL : ((1ULL << nslots) - 1ULL);
        int u = 0;
        while (rem) {
            const int first = __ffsll((long long) rem) - 1;
            const int exp   = __shfl_sync(0xffffffffU, first < 32 ? e_lo : e_hi, first & 31);
            const uint32_t m_lo = __ballot_sync(0xffffffffU, s_lo < nslots && e_lo == exp);
            const uint32_t m_hi = __ballot_sync(0xffffffffU, s_hi < nslots && e_hi == exp);
            const uint64_t mask = (uint64_t(m_lo) | (uint64_t(m_hi) << 32)) & rem;
            uint64_t group_mask = mask;
            if constexpr (!FAST_2048_K8) {
                if (nchannels_y > 1) {
                    uint64_t lane_bit = 0ULL;
                    if (lane < n_tokens) {
                        const uint32_t tm = uint32_t(mask >> (lane * n_expert_used)) & slot_bits;
                        if (tm) {
                            const uint32_t low = tm & (~tm + 1U);
                            lane_bit = uint64_t(low) << (lane * n_expert_used);
                        }
                    }
                    lane_bit |= __shfl_xor_sync(0xffffffffU, lane_bit, 1);
                    lane_bit |= __shfl_xor_sync(0xffffffffU, lane_bit, 2);
                    lane_bit |= __shfl_xor_sync(0xffffffffU, lane_bit, 4);
                    group_mask = __shfl_sync(0xffffffffU, lane_bit, 0);
                }
            }
            rem &= ~group_mask;
            if (lane == 0) {
                s_uexp[u]  = exp;
                s_umask[u] = group_mask;
            }
            ++u;
        }
        if (lane == 0) {
            s_nuniq = u;
        }
    }
    if constexpr (HAS_HC_POST) {
        if (warp == 1 && lane < n_tokens * 4) {
            const int t = lane >> 2;
            const int h = lane & 3;
            const float pv_raw = hc_inj_ptr[(int64_t) h * hc_inj_sp0 + (int64_t) t * hc_inj_sp1];
            const float scaled = __fmaf_rn(hc_inj_scale, pv_raw, 0.0f);
            s_pv[t][h] = __fmaf_rn(2.0f, 1.0f / (1.0f + expf(-scaled)), 0.0f);
        }
    }
    __syncthreads();

    const int U  = s_nuniq;
    const int p  = warp / DOWN_GROUPS; // 0..DOWN_PAR-1
    const int kg = warp % DOWN_GROUPS; // 0..DOWN_GROUPS-1
    const int c_idx = 4 * kg + gth;
    const int64_t codes_bytes = FAST_2048_K8 ? CODES_BYTES_FAST : ((int64_t) nrows_x * CB_CONST);
    const int64_t exp_bytes   = FAST_2048_K8 ? EXP_BYTES_FAST : expert_bytes;
    const int64_t row0_c_off  = (int64_t) row0 * CB_CONST + c_idx * 16;
    const int64_t row0_s_off  = codes_bytes + (int64_t) row0 * SB_CONST + c_idx * 2;
    const int t0 = 2 * gth + 0;
    const int t1 = 2 * gth + 1;
    const __half * x_h_base = reinterpret_cast<const __half *>(x_ptr) +
        (FAST_2048_K8 ? ((int64_t) gid * (TOPK_FAST * K_CONST)) : ((int64_t) gid * stride_col_y)) + c_idx * 32;
    const float  * x_f_base = x_ptr + (int64_t) gid * stride_col_y + c_idx * 32;

    struct split_down_w_frag {
        uint4 q0, q1;
        uint16_t s0, s1;
        uint4 xq[4];
    };
    auto x_ptr_for_u = [&](int u) -> const void * {
        const uint64_t mask = s_umask[u];
        const uint32_t tm_gid = (gid < n_tokens)
            ? (FAST_2048_K8 ? (uint32_t(mask >> (gid << 3)) & 0xFFU)
                            : (uint32_t(mask >> (gid * n_expert_used)) & slot_bits))
            : 0U;
        if (!tm_gid) {
            return nullptr;
        }
        const int sl_gid = __ffs(tm_gid) - 1;
        if constexpr (FAST_2048_K8) {
            return x_h_base + (int64_t) sl_gid * K_CONST;
        } else {
            const int ch_y = (nchannels_y == 1) ? 0 : (sl_gid % nchannels_y);
            if constexpr (X_FP16) {
                return x_h_base + (int64_t) ch_y * stride_channel_y;
            } else {
                return x_f_base + (int64_t) ch_y * stride_channel_y;
            }
        }
    };
    auto load_wx_frag = [&](int u, split_down_w_frag & f) {
        const int32_t expert = s_uexp[u];
        if constexpr (FAST_2048_K8) {
            const uint8_t * exp_base = vx_ptr + (int64_t) expert * exp_bytes;
            const uint8_t * wc = exp_base + row0_c_off;
            const uint8_t * ws = exp_base + row0_s_off;
            f.q0 = nvfp4_split_ld_u128<USE_L2_256B>(reinterpret_cast<const uint4 *>(wc));
            f.q1 = nvfp4_split_ld_u128<USE_L2_256B>(reinterpret_cast<const uint4 *>(wc + 8 * CB_CONST));
            f.s0 = nvfp4_split_ld_u16<USE_L2_256B>(reinterpret_cast<const uint16_t *>(ws));
            f.s1 = nvfp4_split_ld_u16<USE_L2_256B>(reinterpret_cast<const uint16_t *>(ws + 8 * SB_CONST));
        } else if (expert >= 0 && expert < n_experts) {
            const uint8_t * exp_base = vx_ptr + (int64_t) expert * exp_bytes;
            const uint8_t * wc = exp_base + row0_c_off;
            const uint8_t * ws = exp_base + row0_s_off;
            if (has_r0) {
                f.q0 = nvfp4_split_ld_u128<USE_L2_256B>(reinterpret_cast<const uint4 *>(wc));
                f.s0 = nvfp4_split_ld_u16<USE_L2_256B>(reinterpret_cast<const uint16_t *>(ws));
            } else {
                f.q0 = make_uint4(0U, 0U, 0U, 0U); f.s0 = 0U;
            }
            if (has_r1) {
                f.q1 = nvfp4_split_ld_u128<USE_L2_256B>(reinterpret_cast<const uint4 *>(wc + 8 * CB_CONST));
                f.s1 = nvfp4_split_ld_u16<USE_L2_256B>(reinterpret_cast<const uint16_t *>(ws + 8 * SB_CONST));
            } else {
                f.q1 = make_uint4(0U, 0U, 0U, 0U); f.s1 = 0U;
            }
        } else {
            f.q0 = make_uint4(0U, 0U, 0U, 0U); f.s0 = 0U;
            f.q1 = make_uint4(0U, 0U, 0U, 0U); f.s1 = 0U;
        }
        if constexpr (X_FP16) {
            nvfp4_split_load_x32_f16frag(reinterpret_cast<const __half *>(x_ptr_for_u(u)), f.xq);
        }
    };

    split_down_w_frag nxt;
    if (p < U) {
        load_wx_frag(p, nxt);
    }

    // Preload epilogue inputs (shexp_out * d_shgate and optional hc_res[0..3]) across up to 128 threads
    // so DRAM/L2 latency hides completely behind the W2 weight loop!
    float pre_ys = 0.0f;
    float pre_x0 = 0.0f, pre_x1 = 0.0f, pre_x2 = 0.0f, pre_x3 = 0.0f;
    if (tid < 16 * n_tokens) {
        const int er  = tid & 15;
        const int et  = tid >> 4;
        const int ech = m0 + er;
        if (FAST_2048_K8 || ech < R_eff) {
            if constexpr (HAS_SHEXP) {
                pre_ys = __fmul_rn(shexp_out_ptr[(int64_t) et * stride_shexp_out + ech], d_shgate_ptr[et]);
            }
            if constexpr (HAS_HC_POST) {
                const float * xb = hc_res_ptr + (int64_t) et * 4 * R_eff + ech;
                pre_x0 = xb[0 * R_eff];
                pre_x1 = xb[1 * R_eff];
                pre_x2 = xb[2 * R_eff];
                pre_x3 = xb[3 * R_eff];
            }
        }
    }

    int stage = 0;
#pragma unroll 1
    for (int base = 0; base < U; base += DOWN_PAR) {
        const int st = stage;
        const split_down_w_frag cur = nxt;
        const int u = base + p;
        if (u + DOWN_PAR < U) {
            load_wx_frag(u + DOWN_PAR, nxt);
        }
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        if (u < U) {
            if constexpr (X_FP16) {
                nvfp4_split_mma_chunk32_f16frag(cur.q0, cur.s0, cur.q1, cur.s1, cur.xq, d0, d1, d2, d3);
            } else {
                nvfp4_split_mma_chunk32_f32ptr(cur.q0, cur.s0, cur.q1, cur.s1,
                    reinterpret_cast<const float *>(x_ptr_for_u(u)), d0, d1, d2, d3);
            }
        }
        *reinterpret_cast<float4 *>(s_part[st][warp][lane]) = make_float4(d0, d1, d2, d3);
        __syncthreads();

        if (warp < DOWN_PAR && base + warp < U) {
            const int uu     = base + warp;
            const int expert = s_uexp[uu];
            const uint64_t um = s_umask[uu];
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            if (FAST_2048_K8 || (expert >= 0 && expert < n_experts)) {
#pragma unroll
                for (int j = 0; j < DOWN_GROUPS; ++j) {
                    const float4 pv = *reinterpret_cast<const float4 *>(s_part[st][warp * DOWN_GROUPS + j][lane]);
                    s0 += pv.x; s1 += pv.y; s2 += pv.z; s3 += pv.w;
                }
                const float xsc = (FAST_2048_K8 ? x_scale_ptr[expert] : (x_scale_ptr ? x_scale_ptr[expert] : 1.0f)) * 128.0f;
                s0 *= xsc; s1 *= xsc; s2 *= xsc; s3 *= xsc;
            }
            if (t0 < n_tokens) {
                uint32_t tm0 = FAST_2048_K8 ? (uint32_t(um >> (t0 << 3)) & 0xFFU)
                                            : (uint32_t(um >> (t0 * n_expert_used)) & slot_bits);
                while (tm0) {
                    const int sl = __ffs(tm0) - 1;
                    tm0 &= tm0 - 1U;
                    s_ybuf[t0][sl][gid]     = s0;
                    s_ybuf[t0][sl][gid + 8] = s2;
                }
            }
            if (t1 < n_tokens) {
                uint32_t tm1 = FAST_2048_K8 ? (uint32_t(um >> (t1 << 3)) & 0xFFU)
                                            : (uint32_t(um >> (t1 * n_expert_used)) & slot_bits);
                while (tm1) {
                    const int sl = __ffs(tm1) - 1;
                    tm1 &= tm1 - 1U;
                    s_ybuf[t1][sl][gid]     = s1;
                    s_ybuf[t1][sl][gid + 8] = s3;
                }
            }
        }
        stage ^= 1;
    }
    __syncthreads();

    // 128-thread parallel weighted combine + fused shexp + optional hc_post epilogue!
    if (tid < 16 * n_tokens) {
        const int er  = tid & 15;
        const int et  = tid >> 4;
        const int ech = m0 + er;
        if (FAST_2048_K8 || ech < R_eff) {
            float acc = 0.0f;
            if constexpr (FAST_2048_K8) {
#pragma unroll
                for (int sl = 0; sl < TOPK_FAST; ++sl) {
                    acc = fmaf(weights_ptr[et * TOPK_FAST + sl], s_ybuf[et][sl][er], acc);
                }
            } else {
                for (int sl = 0; sl < n_expert_used; ++sl) {
                    acc = fmaf(weights_ptr[et * n_expert_used + sl], s_ybuf[et][sl][er], acc);
                }
            }
            if constexpr (HAS_SHEXP) {
                acc = __fadd_rn(acc, pre_ys);
            }
            if constexpr (HAS_HC_POST) {
                float * db = dst_ptr + (int64_t) et * 4 * R_eff + ech;
                db[0 * R_eff] = __fadd_rn(pre_x0, __fmul_rn(acc, s_pv[et][0]));
                db[1 * R_eff] = __fadd_rn(pre_x1, __fmul_rn(acc, s_pv[et][1]));
                db[2 * R_eff] = __fadd_rn(pre_x2, __fmul_rn(acc, s_pv[et][2]));
                db[3 * R_eff] = __fadd_rn(pre_x3, __fmul_rn(acc, s_pv[et][3]));
            } else {
                dst_ptr[(int64_t) et * R_eff + ech] = acc;
            }
        }
    }
    GGML_UNUSED_VARS(ncols_x, n_experts, nchannels_y, stride_channel_y, stride_col_y, stride_col_ids,
        expert_bytes, nrows_x, n_expert_used);
#else
    GGML_UNUSED_VARS(vx_ptr, x_ptr, ids_ptr, x_scale_ptr, weights_ptr,
        d_shgate_ptr, shexp_out_ptr, hc_res_ptr, hc_inj_ptr, dst_ptr,
        ncols_x, nrows_x, n_experts, n_expert_used, n_tokens, nchannels_y, expert_bytes,
        stride_channel_y, stride_col_y, stride_col_ids,
        stride_shexp_out, hc_inj_sp0, hc_inj_sp1, hc_inj_scale);
    NO_DEVICE_CODE;
#endif
}

// -----------------------------------------------------------------------------
// Host API implementations
// -----------------------------------------------------------------------------
bool ggml_cuda_nvfp4_split_repack_inplace(ggml_backend_cuda_context & ctx, const ggml_tensor * t) {
    if (!t || t->type != GGML_TYPE_NVFP4 || !ggml_is_contiguous(t) ||
            t->ne[0] < 128 || (t->ne[0] % 128) != 0 || t->ne[1] < 16 || t->ne[2] < 1 || t->ne[3] != 1 ||
            ((uintptr_t) t->data & 15) != 0) {
        return false;
    }
    const int64_t K = t->ne[0];
    const int64_t M = t->ne[1];
    const int64_t E = t->ne[2];
    const int64_t nblk_row = K / QK_NVFP4;
    const size_t  expert_bytes = (size_t) M * (size_t) nblk_row * sizeof(block_nvfp4);
    if (E > 1 && (expert_bytes & 15U) != 0U) {
        return false;
    }
    const size_t  codes_bytes  = (size_t) M * (size_t) (K / 2);

    ggml_cuda_set_device(ctx.device);
    int64_t batch_e = std::min<int64_t>(E, 32);
    uint8_t * tmp = nullptr;
    while (batch_e >= 1) {
        if (cudaMalloc(&tmp, (size_t) batch_e * expert_bytes) == cudaSuccess) {
            break;
        }
        (void) cudaGetLastError();
        tmp = nullptr;
        batch_e >>= 1;
    }
    if (tmp == nullptr) {
        return false;
    }
    cudaStream_t st = ctx.stream();
    const int64_t total_blk = M * nblk_row;
    const int threads = 256;
    const int blocks  = (int) ((total_blk + threads - 1) / threads);
    uint8_t * base = reinterpret_cast<uint8_t *>(t->data);
    for (int64_t e = 0; e < E; e += batch_e) {
        const int64_t cur_batch = std::min<int64_t>(batch_e, E - e);
        uint8_t * exp_ptr = base + (size_t) e * expert_bytes;
        const dim3 grid((unsigned) blocks, (unsigned) cur_batch, 1);
        nvfp4_block_to_split_expert_kernel<<<grid, threads, 0, st>>>(
            reinterpret_cast<const block_nvfp4 *>(exp_ptr),
            tmp, M, nblk_row, (int64_t) codes_bytes, (int64_t) expert_bytes);
        CUDA_CHECK(cudaMemcpyAsync(exp_ptr, tmp, (size_t) cur_batch * expert_bytes, cudaMemcpyDeviceToDevice, st));
    }
    CUDA_CHECK(cudaStreamSynchronize(st));
    CUDA_CHECK(cudaFree(tmp));
    return true;
}

bool ggml_cuda_nvfp4_split_unpack_inplace_stream(int device, const ggml_tensor * t, cudaStream_t st) {
    if (!t || t->type != GGML_TYPE_NVFP4 || !ggml_is_contiguous(t) ||
            t->ne[0] < 128 || (t->ne[0] % 128) != 0 || t->ne[1] < 16 || t->ne[2] < 1 || t->ne[3] != 1) {
        return false;
    }
    const int64_t K = t->ne[0];
    const int64_t M = t->ne[1];
    const int64_t E = t->ne[2];
    const int64_t nblk_row = K / QK_NVFP4;
    const size_t  expert_bytes = (size_t) M * (size_t) nblk_row * sizeof(block_nvfp4);
    if (E > 1 && (expert_bytes & 15U) != 0U) {
        return false;
    }
    const size_t  codes_bytes  = (size_t) M * (size_t) (K / 2);

    ggml_cuda_set_device(device);
    int64_t batch_e = std::min<int64_t>(E, 32);
    uint8_t * tmp = nullptr;
    while (batch_e >= 1) {
        if (cudaMalloc(&tmp, (size_t) batch_e * expert_bytes) == cudaSuccess) {
            break;
        }
        (void) cudaGetLastError();
        tmp = nullptr;
        batch_e >>= 1;
    }
    if (tmp == nullptr) {
        return false;
    }
    const int64_t total_blk = M * nblk_row;
    const int threads = 256;
    const int blocks  = (int) ((total_blk + threads - 1) / threads);
    uint8_t * base = reinterpret_cast<uint8_t *>(t->data);
    for (int64_t e = 0; e < E; e += batch_e) {
        const int64_t cur_batch = std::min<int64_t>(batch_e, E - e);
        uint8_t * exp_ptr = base + (size_t) e * expert_bytes;
        const dim3 grid((unsigned) blocks, (unsigned) cur_batch, 1);
        nvfp4_split_to_block_expert_kernel<<<grid, threads, 0, st>>>(
            exp_ptr, reinterpret_cast<block_nvfp4 *>(tmp),
            M, nblk_row, (int64_t) codes_bytes, (int64_t) expert_bytes);
        CUDA_CHECK(cudaMemcpyAsync(exp_ptr, tmp, (size_t) cur_batch * expert_bytes, cudaMemcpyDeviceToDevice, st));
    }
    CUDA_CHECK(cudaStreamSynchronize(st));
    CUDA_CHECK(cudaFree(tmp));
    return true;
}

bool ggml_cuda_nvfp4_split_unpack_inplace(ggml_backend_cuda_context & ctx, const ggml_tensor * t) {
    return ggml_cuda_nvfp4_split_unpack_inplace_stream(ctx.device, t, ctx.stream());
}

static constexpr size_t NVFP4_SPLIT_FP16_SCRATCH_ELEMS = 512 * 8 * 16;

static __half * nvfp4_split_get_fp16_scratch(ggml_backend_cuda_context & ctx) {
    const int stream_no = ctx.curr_stream_no;
    if (stream_no < 0 || stream_no >= GGML_CUDA_MAX_STREAMS) {
        return nullptr;
    }
    void * & slot = ctx.nvfp4_ctx.fp16_scratch[stream_no];
    if (slot != nullptr) {
        return static_cast<__half *>(slot);
    }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(ctx.stream(), &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
        return nullptr;
    }
    ggml_cuda_set_device(ctx.device);
    __half * ptr = nullptr;
    if (cudaMalloc(&ptr, NVFP4_SPLIT_FP16_SCRATCH_ELEMS * sizeof(__half)) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    slot = ptr;
    return ptr;
}

static __half * nvfp4_split_get_x_fp16_scratch(ggml_backend_cuda_context & ctx) {
    static constexpr size_t X_FP16_SCRATCH_ELEMS = 4096 * 8; // 64 KB
    const int stream_no = ctx.curr_stream_no;
    if (stream_no < 0 || stream_no >= GGML_CUDA_MAX_STREAMS) {
        return nullptr;
    }
    void * & slot = ctx.nvfp4_ctx.x_fp16_scratch[stream_no];
    if (slot != nullptr) {
        return static_cast<__half *>(slot);
    }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(ctx.stream(), &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
        return nullptr;
    }
    ggml_cuda_set_device(ctx.device);
    __half * ptr = nullptr;
    if (cudaMalloc(&ptr, X_FP16_SCRATCH_ELEMS * sizeof(__half)) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    slot = ptr;
    return ptr;
}

static float * nvfp4_split_get_shgate_scratch(ggml_backend_cuda_context & ctx) {
    const int stream_no = ctx.curr_stream_no;
    if (stream_no < 0 || stream_no >= GGML_CUDA_MAX_STREAMS) {
        return nullptr;
    }
    float * & slot = ctx.nvfp4_ctx.shgate_scratch[stream_no];
    if (slot != nullptr) {
        return slot;
    }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(ctx.stream(), &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
        return nullptr;
    }
    ggml_cuda_set_device(ctx.device);
    float * ptr = nullptr;
    if (cudaMalloc(&ptr, 16 * sizeof(float)) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    slot = ptr;
    return ptr;
}

bool ggml_cuda_nvfp4_split_has_fp16_scratch(ggml_backend_cuda_context & ctx, int64_t nelems) {
    if (nelems <= 0 || (size_t) nelems > NVFP4_SPLIT_FP16_SCRATCH_ELEMS) {
        return false;
    }
    (void) nvfp4_split_get_x_fp16_scratch(ctx);
    (void) nvfp4_split_get_shgate_scratch(ctx);
    return nvfp4_split_get_fp16_scratch(ctx) != nullptr;
}

void ggml_cuda_nvfp4_split_get_router_piggyback(ggml_backend_cuda_context & ctx, half ** out_x_f16, float ** out_shgate) {
    if (out_x_f16) {
        *out_x_f16 = nvfp4_split_get_x_fp16_scratch(ctx);
    }
    if (out_shgate) {
        *out_shgate = nvfp4_split_get_shgate_scratch(ctx);
    }
}

void ggml_cuda_nvfp4_split_set_router_piggyback(
        ggml_backend_cuda_context & ctx,
        const void * x_data, int64_t K, int64_t n_tokens, int64_t s_x,
        const void * shgate_w_data, bool shgate_w_bf16) {
    __half * xbuf = nvfp4_split_get_x_fp16_scratch(ctx);
    if (xbuf != nullptr) {
        ctx.nvfp4_ctx.xf16_cache[ctx.curr_stream_no] = { x_data, K, n_tokens, s_x, xbuf };
    }
    if (shgate_w_data != nullptr) {
        float * sbuf = nvfp4_split_get_shgate_scratch(ctx);
        if (sbuf != nullptr) {
            ctx.nvfp4_ctx.shgate_cache[ctx.curr_stream_no] = {
                shgate_w_data, x_data, K, n_tokens, s_x, shgate_w_bf16, sbuf
            };
        }
    }
}

bool ggml_cuda_nvfp4_split_moe_gate_up(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * up_w,
        const ggml_tensor * gate_w,
        const ggml_tensor * x,
        const ggml_tensor * ids,
        const ggml_tensor * up_scale,
        const ggml_tensor * gate_scale,
        ggml_tensor * dst,
        ggml_glu_op glu_op,
        bool out_fp16_compact,
        const ggml_tensor * shexp_gate_w) {
    if (!up_w || !x || !ids || !dst || up_w->type != GGML_TYPE_NVFP4 ||
            x->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    const bool has_gate = (gate_w != nullptr);
    if (has_gate && (glu_op != GGML_GLU_OP_SWIGLU || gate_w->type != GGML_TYPE_NVFP4 ||
            !ggml_cuda_nvfp4_split_is_repacked(gate_w) ||
            gate_w->ne[0] != up_w->ne[0] || gate_w->ne[1] != up_w->ne[1] || gate_w->ne[2] != up_w->ne[2])) {
        return false;
    }
    const int64_t K = up_w->ne[0];
    const int64_t M = up_w->ne[1];
    const int64_t E = up_w->ne[2];
    const int64_t n_used   = ids->ne[0];
    const int64_t n_tokens = ids->ne[1];
    if ((K % 128) != 0 || M < 16 || n_used < 1 || n_used > 8 || n_tokens < 1 ||
            x->ne[0] != K || dst->ne[0] != M || dst->ne[1] != n_used || dst->ne[2] != n_tokens ||
            ((uintptr_t) x->data & 15) != 0 || (x->nb[1] & 15) != 0 || (n_tokens > 1 && (x->nb[2] & 15) != 0)) {
        return false;
    }

    const int64_t expert_bytes = M * (K / QK_NVFP4) * (int64_t) sizeof(block_nvfp4);
    const int64_t s11 = x->nb[1] / sizeof(float);
    const int64_t s12 = n_tokens == 1 ? 0 : (x->nb[2] / sizeof(float));
    const int64_t s_ids = n_tokens == 1 ? 0 : (ids->nb[1] / sizeof(int32_t));
    const int64_t sd1 = out_fp16_compact ? M : (int64_t) (dst->nb[1] / sizeof(float));
    const int64_t sd2 = out_fp16_compact ? (M * n_used) : (int64_t) (dst->nb[2] / sizeof(float));

    const float * us_p = up_scale ? (const float *) up_scale->data : nullptr;
    const float * gs_p = gate_scale ? (const float *) gate_scale->data : nullptr;

    if (n_tokens == 1 && !out_fp16_compact && K <= 8192) {
        constexpr int SUBWARP = 8;
        constexpr int RPB = 128 / SUBWARP;
        const int gx_moe = (int) ((M + RPB - 1) / RPB);
        float * shgate_sc = nullptr;
        const bool fuse_shgate = has_gate && x->ne[1] == 1 && shexp_gate_w != nullptr &&
            shexp_gate_w->ne[0] == K && shexp_gate_w->ne[1] == 1 &&
            (shexp_gate_w->type == GGML_TYPE_BF16 || shexp_gate_w->type == GGML_TYPE_F32) &&
            (shgate_sc = nvfp4_split_get_shgate_scratch(ctx)) != nullptr;
        const dim3 grid((unsigned) (gx_moe + (fuse_shgate ? 1 : 0)), (unsigned) n_used, 1);
        const dim3 block(128, 1, 1);
        const size_t smem = (size_t) K * sizeof(__half);
        if (has_gate) {
            nvfp4_split_moe_gemv_t1<SUBWARP, true, false><<<grid, block, smem, ctx.stream()>>>(
                (const uint8_t *) up_w->data, (const uint8_t *) gate_w->data,
                (const float *) x->data, (const int32_t *) ids->data,
                us_p, gs_p, (float *) dst->data,
                (int) K, (int) M, (int) E, (int) x->ne[1], expert_bytes,
                s11, sd1, s_ids, s12, sd2,
                gx_moe, fuse_shgate ? shexp_gate_w->data : nullptr, shgate_sc,
                fuse_shgate && shexp_gate_w->type == GGML_TYPE_BF16);
            if (fuse_shgate) {
                ctx.nvfp4_ctx.shgate_cache[ctx.curr_stream_no] = {
                    shexp_gate_w->data, x->data, K, 1, 0,
                    shexp_gate_w->type == GGML_TYPE_BF16, shgate_sc
                };
            }
        } else {
            nvfp4_split_moe_gemv_t1<SUBWARP, false, false><<<grid, block, smem, ctx.stream()>>>(
                (const uint8_t *) up_w->data, nullptr,
                (const float *) x->data, (const int32_t *) ids->data,
                us_p, nullptr, (float *) dst->data,
                (int) K, (int) M, (int) E, (int) x->ne[1], expert_bytes,
                s11, sd1, s_ids, s12, sd2,
                gx_moe, nullptr, nullptr, false);
        }
        return true;
    }

    if (n_tokens >= 16 && (!out_fp16_compact || has_gate)) {
        if (ggml_cuda_nvfp4_split_moe_prefill_grouped(
                ctx, up_w, gate_w, x, ids, us_p, gs_p, dst,
                K, M, E, n_used, n_tokens, expert_bytes,
                s11, s12, s_ids, sd1, sd2,
                /*fused_reduce=*/false, nullptr, nullptr,
                /*out_fp16=*/has_gate && out_fp16_compact, /*x_is_fp16=*/false)) {
            if (has_gate && out_fp16_compact) {
                ctx.last_nvfp4_moe_bf16_dst = dst;
            }
            return true;
        }
        if (out_fp16_compact) {
            return false;
        }
    }

    __half * fp16_scratch = nullptr;
    if (out_fp16_compact && (size_t) M * (size_t) n_used * (size_t) n_tokens <= NVFP4_SPLIT_FP16_SCRATCH_ELEMS) {
        fp16_scratch = nvfp4_split_get_fp16_scratch(ctx);
    }
    __half * x_fp16_buf = nullptr;
    if (has_gate && x->ne[1] == 1 && n_tokens >= 2 && n_tokens <= 8 && K <= 4096) {
        x_fp16_buf = nvfp4_split_get_x_fp16_scratch(ctx);
    }
    const int rows_cta = has_gate ? 8 : 16;
    const int gx = (int) ((M + rows_cta - 1) / rows_cta);
    const dim3 block(WARP_SIZE, 4, 1);
    for (int64_t t0 = 0; t0 < n_tokens; t0 += 8) {
        const int nt = (int) std::min<int64_t>(8, n_tokens - t0);
        const dim3 grid((unsigned) gx, (unsigned) (nt * n_used), 1);
        const float   * x_off   = (const float *) x->data + t0 * s12;
        const int32_t * ids_off = (const int32_t *) ids->data + t0 * s_ids;
        float         * dst_off = out_fp16_compact
            ? reinterpret_cast<float *>((fp16_scratch ? fp16_scratch : reinterpret_cast<__half *>(dst->data)) + t0 * sd2)
            : ((float *) dst->data + t0 * sd2);
        if (has_gate) {
            if (x_fp16_buf != nullptr) {
                const int64_t n4 = (int64_t) nt * (K >> 2);
                const int cb = (int) ((n4 + 255) / 256);
                float * shgate_sc = nullptr;
                const bool fuse_shgate = (t0 == 0 && n_tokens <= 8 && shexp_gate_w != nullptr &&
                    shexp_gate_w->ne[0] == K && shexp_gate_w->ne[1] == 1 &&
                    (shexp_gate_w->type == GGML_TYPE_BF16 || shexp_gate_w->type == GGML_TYPE_F32) &&
                    (shgate_sc = nvfp4_split_get_shgate_scratch(ctx)) != nullptr);
                auto & xf_entry = ctx.nvfp4_ctx.xf16_cache[ctx.curr_stream_no];
                auto & sg_entry = ctx.nvfp4_ctx.shgate_cache[ctx.curr_stream_no];
                const bool xf_hit = (t0 == 0 && xf_entry.buf == x_fp16_buf &&
                    xf_entry.x_data == x->data && xf_entry.K == K &&
                    xf_entry.n_tokens == n_tokens && xf_entry.s_x == s12);
                const bool shg_bf16 = fuse_shgate && shexp_gate_w->type == GGML_TYPE_BF16;
                const bool sg_hit = (!fuse_shgate || (sg_entry.buf == shgate_sc &&
                    sg_entry.w_data == shexp_gate_w->data && sg_entry.x_data == x->data &&
                    sg_entry.K == K && sg_entry.n_tokens == n_tokens &&
                    sg_entry.s_x == s12 && sg_entry.w_bf16 == shg_bf16));
                xf_entry = {};
                if (!(xf_hit && sg_hit)) {
                    nvfp4_split_f32_to_f16_kernel<<<(unsigned) (cb + (fuse_shgate ? nt : 0)), 256, 0, ctx.stream()>>>(
                        x_off, x_fp16_buf, n4, K >> 2, s12 >> 2,
                        cb, fuse_shgate ? shexp_gate_w->data : nullptr, shgate_sc,
                        (int) K, shg_bf16);
                    if (fuse_shgate) {
                        sg_entry = { shexp_gate_w->data, x->data, K, n_tokens, s12, shg_bf16, shgate_sc };
                    }
                }
                const float * xh_as_f = reinterpret_cast<const float *>(x_fp16_buf);
                if (out_fp16_compact) {
                    const bool fast_2048_k8 = (K == 2048 && n_used == 8 && (M & 7) == 0);
                    if (fast_2048_k8) {
                        nvfp4_split_moe_gate_up_t8_mma<true, true, true, false, true><<<grid, block, 0, ctx.stream()>>>(
                            (const uint8_t *) up_w->data, (const uint8_t *) gate_w->data,
                            xh_as_f, ids_off, us_p, gs_p, dst_off,
                            (int) K, (int) M, (int) E, (int) n_used, nt, 1, expert_bytes,
                            K, K, sd1, s_ids, sd2);
                    } else {
                        nvfp4_split_moe_gate_up_t8_mma<true, true, true, false, false><<<grid, block, 0, ctx.stream()>>>(
                            (const uint8_t *) up_w->data, (const uint8_t *) gate_w->data,
                            xh_as_f, ids_off, us_p, gs_p, dst_off,
                            (int) K, (int) M, (int) E, (int) n_used, nt, 1, expert_bytes,
                            K, K, sd1, s_ids, sd2);
                    }
                } else {
                    nvfp4_split_moe_gate_up_t8_mma<true, false, true, false><<<grid, block, 0, ctx.stream()>>>(
                        (const uint8_t *) up_w->data, (const uint8_t *) gate_w->data,
                        xh_as_f, ids_off, us_p, gs_p, dst_off,
                        (int) K, (int) M, (int) E, (int) n_used, nt, 1, expert_bytes,
                        K, K, sd1, s_ids, sd2);
                }
            } else if (out_fp16_compact) {
                nvfp4_split_moe_gate_up_t8_mma<true, true, false><<<grid, block, 0, ctx.stream()>>>(
                    (const uint8_t *) up_w->data, (const uint8_t *) gate_w->data,
                    x_off, ids_off, us_p, gs_p, dst_off,
                    (int) K, (int) M, (int) E, (int) n_used, nt, (int) x->ne[1], expert_bytes,
                    s11, s12, sd1, s_ids, sd2);
            } else {
                nvfp4_split_moe_gate_up_t8_mma<true, false, false><<<grid, block, 0, ctx.stream()>>>(
                    (const uint8_t *) up_w->data, (const uint8_t *) gate_w->data,
                    x_off, ids_off, us_p, gs_p, dst_off,
                    (int) K, (int) M, (int) E, (int) n_used, nt, (int) x->ne[1], expert_bytes,
                    s11, s12, sd1, s_ids, sd2);
            }
        } else {
            nvfp4_split_moe_gate_up_t8_mma<false, false, false><<<grid, block, 0, ctx.stream()>>>(
                (const uint8_t *) up_w->data, nullptr,
                x_off, ids_off, us_p, nullptr, dst_off,
                (int) K, (int) M, (int) E, (int) n_used, nt, (int) x->ne[1], expert_bytes,
                s11, s12, sd1, s_ids, sd2);
        }
    }
    if (out_fp16_compact) {
        ctx.last_nvfp4_moe_bf16_dst = dst;
    }
    return true;
}

bool ggml_cuda_nvfp4_split_mul_mat_id(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * ids,
        ggml_tensor * dst) {
    return ggml_cuda_nvfp4_split_moe_gate_up(
        ctx, src0, nullptr, src1, ids, nullptr, nullptr, dst, GGML_GLU_OP_SWIGLU, false);
}

bool ggml_cuda_nvfp4_split_moe_down_reduce(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * down_w,
        const ggml_tensor * down_x,
        const ggml_tensor * down_ids,
        const ggml_tensor * expert_scale_table,
        const ggml_tensor * weights,
        const ggml_tensor * shexp_gate_w,
        const ggml_tensor * shexp_gate_x,
        const ggml_tensor * shexp_out,
        const ggml_tensor * hc_residual,
        const ggml_tensor * hc_inject,
        float hc_inject_scale,
        ggml_tensor * dst,
        bool x_is_fp16_compact) {
    if (!down_w || !down_x || !down_ids || !weights || !dst ||
            down_w->type != GGML_TYPE_NVFP4 || down_x->type != GGML_TYPE_F32 ||
            down_ids->type != GGML_TYPE_I32 || weights->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t K = down_w->ne[0];
    const int64_t M = down_w->ne[1];
    const int64_t E = down_w->ne[2];
    const int64_t n_used   = down_ids->ne[0];
    const int64_t n_tokens = down_ids->ne[1];
    const bool is_prefill  = (n_tokens >= 16);
    if (is_prefill) {
        if (K < 128 || (K % 128) != 0 || M < 16 || E < 1 || E > NVFP4_PREFILL_MAX_EXPERTS ||
                n_used < 1 || n_used > 8 || hc_residual != nullptr ||
                (x_is_fp16_compact && (down_x->ne[1] != n_used || !ggml_is_contiguous(down_x))) ||
                !ggml_cuda_nvfp4_split_prefill_reduce_enabled() ||
                !ggml_cuda_nvfp4_split_prefill_grouped_enabled() ||
                ggml_cuda_info().devices[ctx.device].cc < GGML_CUDA_CC_AMPERE ||
                !ggml_is_contiguous(weights) || ggml_nelements(weights) != n_used * n_tokens ||
                down_x->ne[0] != K || down_x->nb[0] != sizeof(float) ||
                (down_x->nb[1] % sizeof(float)) != 0 || (down_x->nb[2] % sizeof(float)) != 0 ||
                (down_ids->nb[1] % sizeof(int32_t)) != 0 ||
                ((uintptr_t) down_x->data & 15) != 0) {
            return false;
        }
    } else if ((K != 256 && K != 512) || M < 16 || n_used < 1 || n_used > 8 || n_tokens < 1 || n_tokens > 8 ||
            down_x->ne[0] != K || ((uintptr_t) down_x->data & 15) != 0) {
        return false;
    }
    const bool has_shexp   = (shexp_gate_w != nullptr);
    const bool has_hc_post = (hc_residual != nullptr);
    const bool shexp_bf16  = has_shexp && (shexp_gate_w->type == GGML_TYPE_BF16);
    const int64_t shexp_k  = has_shexp ? shexp_gate_w->ne[0] : 0;
    if (has_shexp && (!shexp_gate_x || !shexp_out ||
            (!shexp_bf16 && shexp_gate_w->type != GGML_TYPE_F32) ||
            shexp_gate_x->type != GGML_TYPE_F32 || shexp_out->type != GGML_TYPE_F32 ||
            shexp_k <= 0 || shexp_gate_w->ne[1] != 1 || shexp_gate_w->ne[2] != 1 || shexp_gate_w->ne[3] != 1 ||
            !ggml_is_contiguous(shexp_gate_w) ||
            shexp_gate_x->ne[0] != shexp_k || shexp_gate_x->ne[1] != n_tokens ||
            shexp_gate_x->ne[2] != 1 || shexp_gate_x->ne[3] != 1 ||
            shexp_gate_x->nb[0] != sizeof(float) || (shexp_gate_x->nb[1] % sizeof(float)) != 0 ||
            shexp_out->ne[0] != M || shexp_out->ne[1] != n_tokens ||
            shexp_out->ne[2] != 1 || shexp_out->ne[3] != 1 ||
            shexp_out->nb[0] != sizeof(float) || (shexp_out->nb[1] % sizeof(float)) != 0)) {
        return false;
    }
    if (has_hc_post) {
        if (!hc_inject ||
                hc_residual->type != GGML_TYPE_F32 || !ggml_is_contiguous(hc_residual) ||
                hc_residual->ne[0] != M || hc_residual->ne[1] != 4 ||
                hc_residual->ne[2] != n_tokens || hc_residual->ne[3] != 1 ||
                hc_inject->type != GGML_TYPE_F32 || hc_inject->ne[0] != 4 ||
                hc_inject->ne[1] != n_tokens || hc_inject->ne[2] != 1 || hc_inject->ne[3] != 1 ||
                hc_inject->nb[0] != sizeof(float) || (hc_inject->nb[1] % sizeof(float)) != 0 ||
                !ggml_is_contiguous(dst) ||
                dst->ne[0] != M || dst->ne[1] != 4 || dst->ne[2] != n_tokens || dst->ne[3] != 1) {
            return false;
        }
    } else {
        if (!ggml_is_contiguous(dst) || dst->ne[0] != M || dst->ne[3] != 1 ||
                ggml_nelements(dst) != M * n_tokens ||
                !(dst->ne[1] == n_tokens || (dst->ne[1] == 1 && dst->ne[2] == n_tokens))) {
            return false;
        }
    }

    ggml_cuda_q8_cache_invalidate_range(ctx, dst->data, ggml_cuda_tensor_span_bytes(dst));

    // Stage overlapping tiny weights / ids into pool scratch if gallocr aliased dst over them.
    auto spans_overlap = [](const void * a, size_t a_sz, const void * b, size_t b_sz) -> bool {
        const uintptr_t a0 = (uintptr_t) a, a1 = a0 + a_sz;
        const uintptr_t b0 = (uintptr_t) b, b1 = b0 + b_sz;
        return a0 < b1 && b0 < a1;
    };
    const size_t dst_bytes = ggml_cuda_tensor_span_bytes(dst);
    ggml_cuda_pool_alloc<float> weights_scratch;
    const float * weights_d = (const float *) weights->data;
    if (spans_overlap(dst->data, dst_bytes, weights->data, ggml_cuda_tensor_span_bytes(weights))) {
        const size_t wb = ggml_cuda_tensor_span_bytes(weights);
        weights_scratch.alloc(ctx.pool(), (wb + sizeof(float) - 1) / sizeof(float));
        CUDA_CHECK(cudaMemcpyAsync(weights_scratch.get(), weights->data, wb, cudaMemcpyDeviceToDevice, ctx.stream()));
        weights_d = weights_scratch.get();
    }
    ggml_cuda_pool_alloc<int32_t> ids_scratch;
    const int32_t * ids_d = (const int32_t *) down_ids->data;
    int64_t s1_ids = n_tokens == 1 ? 0 : (int64_t) (down_ids->nb[1] / sizeof(int32_t));
    const bool prefill_route_cached = is_prefill &&
        nvfp4_prefill_route_cache_would_hit(ctx.device, ctx.stream(), down_ids, down_ids->data, n_tokens, n_used, E, s1_ids);
    if (!prefill_route_cached && spans_overlap(dst->data, dst_bytes, down_ids->data, ggml_cuda_tensor_span_bytes(down_ids))) {
        const size_t row_bytes = (size_t) n_used * sizeof(int32_t);
        ids_scratch.alloc(ctx.pool(), (size_t) n_used * (size_t) n_tokens);
        if (n_tokens == 1 || down_ids->nb[1] == row_bytes) {
            CUDA_CHECK(cudaMemcpyAsync(ids_scratch.get(), down_ids->data,
                row_bytes * (size_t) n_tokens, cudaMemcpyDeviceToDevice, ctx.stream()));
        } else {
            CUDA_CHECK(cudaMemcpy2DAsync(ids_scratch.get(), row_bytes,
                down_ids->data, down_ids->nb[1], row_bytes, (size_t) n_tokens,
                cudaMemcpyDeviceToDevice, ctx.stream()));
        }
        ids_d = ids_scratch.get();
        s1_ids = n_used;
    }

    const int64_t expert_bytes = M * (K / QK_NVFP4) * (int64_t) sizeof(block_nvfp4);
    const int64_t s11 = x_is_fp16_compact ? K : (int64_t) (down_x->nb[1] / sizeof(float));
    const int64_t s12 = x_is_fp16_compact ? (K * down_x->ne[1]) : (n_tokens == 1 ? 0 : (int64_t) (down_x->nb[2] / sizeof(float)));
    const int64_t stride_shgate_x  = has_shexp ? (int64_t) (shexp_gate_x->nb[1] / sizeof(float)) : 0;
    const int64_t stride_shexp_out = has_shexp ? (int64_t) (shexp_out->nb[1] / sizeof(float)) : 0;
    const int64_t hc_inj_sp0       = has_hc_post ? (int64_t) (hc_inject->nb[0] / sizeof(float)) : 0;
    const int64_t hc_inj_sp1       = has_hc_post ? (int64_t) (hc_inject->nb[1] / sizeof(float)) : 0;

    if (is_prefill) {
        ggml_cuda_pool_alloc<__half> x_h_stage(ctx.pool());
        const __half * x_h_override = nullptr;
        if (spans_overlap(dst->data, dst_bytes, down_x->data, ggml_cuda_tensor_span_bytes(down_x))) {
            if (n_tokens > 2048) {
                return false;
            }
            const int64_t n_rows_x = n_tokens * down_x->ne[1];
            x_h_stage.alloc((size_t) n_rows_x * (size_t) K);
            if (x_is_fp16_compact) {
                CUDA_CHECK(cudaMemcpyAsync(x_h_stage.get(), down_x->data,
                    (size_t) n_rows_x * (size_t) K * sizeof(__half),
                    cudaMemcpyDeviceToDevice, ctx.stream()));
            } else {
                const int64_t total4 = n_rows_x * (K >> 2);
                const int xb = (int) ((total4 + 255) / 256);
                nvfp4_split_prefill_x_to_f16_kernel<<<(unsigned) xb, 256, 0, ctx.stream()>>>(
                    (const float *) down_x->data, x_h_stage.get(), n_rows_x, (int) K, (int) down_x->ne[1], s11, s12);
            }
            x_h_override = x_h_stage.get();
        }
        if (has_shexp) {
            nvfp4_split_prefill_init_shexp_kernel<<<(unsigned) n_tokens, 256, 0, ctx.stream()>>>(
                shexp_gate_w->data, (const float *) shexp_gate_x->data,
                (const float *) shexp_out->data, (float *) dst->data,
                (int) shexp_k, (int) M, stride_shgate_x, stride_shexp_out, shexp_bf16);
        } else {
            CUDA_CHECK(cudaMemsetAsync(dst->data, 0, (size_t) M * (size_t) n_tokens * sizeof(float), ctx.stream()));
        }
        return ggml_cuda_nvfp4_split_moe_prefill_grouped(
            ctx, down_w, nullptr, down_x, down_ids,
            expert_scale_table ? (const float *) expert_scale_table->data : nullptr, nullptr,
            dst, K, M, E, n_used, n_tokens, expert_bytes,
            s11, s12, s1_ids, 0, M,
            /*fused_reduce=*/true, weights_d, ids_d,
            /*out_fp16=*/false, /*x_is_fp16=*/x_is_fp16_compact, /*x_h_override=*/x_h_override);
    }

    const float * down_x_d = (const float *) down_x->data;
    if (x_is_fp16_compact && (size_t) K * (size_t) down_x->ne[1] * (size_t) n_tokens <= NVFP4_SPLIT_FP16_SCRATCH_ELEMS) {
        if (__half * sc = nvfp4_split_get_fp16_scratch(ctx)) {
            down_x_d = reinterpret_cast<const float *>(sc);
        }
    }

    ggml_cuda_pool_alloc<float> shgate_buf;
    const float * d_shgate_ptr = nullptr;
    if (has_shexp) {
        const int64_t match_sx = (n_tokens == 1) ? 0 : stride_shgate_x;
        auto & sc_entry = ctx.nvfp4_ctx.shgate_cache[ctx.curr_stream_no];
        if (sc_entry.buf != nullptr && sc_entry.w_data == shexp_gate_w->data &&
                sc_entry.x_data == shexp_gate_x->data && sc_entry.K == shexp_k &&
                sc_entry.n_tokens == n_tokens && sc_entry.s_x == match_sx &&
                sc_entry.w_bf16 == shexp_bf16) {
            d_shgate_ptr = sc_entry.buf;
            sc_entry = {};
        } else {
            sc_entry = {};
            shgate_buf.alloc(ctx.pool(), (size_t) n_tokens);
            nvfp4_split_shgate_kernel<<<(unsigned) n_tokens, 256, 0, ctx.stream()>>>(
                shexp_gate_w->data, (const float *) shexp_gate_x->data, shgate_buf.get(),
                (int) shexp_k, stride_shgate_x, shexp_bf16);
            d_shgate_ptr = shgate_buf.get();
        }
    }

    auto launch_all = [&](auto sh_tag) {
        // MSVC cannot use captured outer constexpr locals as template arguments in nested lambdas.
        using HS = decltype(sh_tag);
        if (n_tokens == 1 && !x_is_fp16_compact) {
            const dim3 grid((unsigned) ((M + 15) / 16), 1, 1);
            const dim3 block(WARP_SIZE, (unsigned) n_used, 1);
            nvfp4_split_moe_down_t1<HS::value, false><<<grid, block, 0, ctx.stream()>>>(
                (const uint8_t *) down_w->data, down_x_d, ids_d,
                expert_scale_table ? (const float *) expert_scale_table->data : nullptr,
                weights_d,
                d_shgate_ptr,
                has_shexp ? (const float *) shexp_out->data : nullptr,
                has_hc_post ? (const float *) hc_residual->data : nullptr,
                has_hc_post ? (const float *) hc_inject->data : nullptr,
                (float *) dst->data,
                (int) K, (int) M, (int) E, (int) n_used, (int) down_x->ne[1], expert_bytes,
                s11, s12, s1_ids, stride_shexp_out,
                hc_inj_sp0, hc_inj_sp1, hc_inject_scale, has_hc_post);
        } else {
            const dim3 grid((unsigned) ((M + 15) / 16), 1, 1);
            const dim3 block(WARP_SIZE, 8, 1);
            const bool fast_2048_k8 = x_is_fp16_compact &&
                M == 2048 && n_used == 8 && down_x->ne[1] == 8 &&
                s11 == K && s12 == 8 * K &&
                expert_scale_table != nullptr;
            auto launch_t8 = [&](auto hc_tag, auto xfp16_tag, auto fast_tag, auto l2_tag) {
                constexpr bool HC    = decltype(hc_tag)::value;
                constexpr bool XFP16 = decltype(xfp16_tag)::value;
                constexpr bool FAST  = decltype(fast_tag)::value;
                constexpr bool L2B   = decltype(l2_tag)::value;
                if (K == 256) {
                    nvfp4_split_moe_down_t8_mma<HS::value, HC, XFP16, 2, FAST, L2B><<<grid, block, 0, ctx.stream()>>>(
                        (const uint8_t *) down_w->data, down_x_d, ids_d,
                        expert_scale_table ? (const float *) expert_scale_table->data : nullptr,
                        weights_d,
                        d_shgate_ptr,
                        has_shexp ? (const float *) shexp_out->data : nullptr,
                        has_hc_post ? (const float *) hc_residual->data : nullptr,
                        has_hc_post ? (const float *) hc_inject->data : nullptr,
                        (float *) dst->data,
                        (int) K, (int) M, (int) E, (int) n_used, (int) n_tokens, (int) down_x->ne[1], expert_bytes,
                        s11, s12, s1_ids, stride_shexp_out,
                        hc_inj_sp0, hc_inj_sp1, hc_inject_scale);
                } else {
                    nvfp4_split_moe_down_t8_mma<HS::value, HC, XFP16, 4, FAST, L2B><<<grid, block, 0, ctx.stream()>>>(
                        (const uint8_t *) down_w->data, down_x_d, ids_d,
                        expert_scale_table ? (const float *) expert_scale_table->data : nullptr,
                        weights_d,
                        d_shgate_ptr,
                        has_shexp ? (const float *) shexp_out->data : nullptr,
                        has_hc_post ? (const float *) hc_residual->data : nullptr,
                        has_hc_post ? (const float *) hc_inject->data : nullptr,
                        (float *) dst->data,
                        (int) K, (int) M, (int) E, (int) n_used, (int) n_tokens, (int) down_x->ne[1], expert_bytes,
                        s11, s12, s1_ids, stride_shexp_out,
                        hc_inj_sp0, hc_inj_sp1, hc_inject_scale);
                }
            };
            auto dispatch_hc = [&](auto hc_tag) {
                if (fast_2048_k8) {
                    launch_t8(hc_tag, std::true_type{}, std::true_type{}, std::true_type{});
                } else if (x_is_fp16_compact) {
                    launch_t8(hc_tag, std::true_type{}, std::false_type{}, std::false_type{});
                } else {
                    launch_t8(hc_tag, std::false_type{}, std::false_type{}, std::false_type{});
                }
            };
            if (has_hc_post) { dispatch_hc(std::true_type{}); }
            else             { dispatch_hc(std::false_type{}); }
        }
    };

    if (has_shexp) { launch_all(std::true_type{}); }
    else           { launch_all(std::false_type{}); }
    return true;
}

#else

bool ggml_cuda_nvfp4_split_has_fp16_scratch(ggml_backend_cuda_context &, int64_t) { return false; }
bool ggml_cuda_nvfp4_split_prefill_fp16_enabled(int) { return false; }
void ggml_cuda_nvfp4_split_get_router_piggyback(ggml_backend_cuda_context &, half ** out_x_f16, float ** out_shgate) {
    if (out_x_f16) { *out_x_f16 = nullptr; }
    if (out_shgate) { *out_shgate = nullptr; }
}
void ggml_cuda_nvfp4_split_set_router_piggyback(
        ggml_backend_cuda_context &, const void *, int64_t, int64_t, int64_t, const void *, bool) {}
bool ggml_cuda_nvfp4_split_repack_inplace(ggml_backend_cuda_context &, const ggml_tensor *) { return false; }
bool ggml_cuda_nvfp4_split_unpack_inplace(ggml_backend_cuda_context &, const ggml_tensor *) { return false; }
bool ggml_cuda_nvfp4_split_unpack_inplace_stream(int, const ggml_tensor *, cudaStream_t) { return false; }
bool ggml_cuda_nvfp4_split_moe_gate_up(
        ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *,
        const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, ggml_tensor *, ggml_glu_op, bool,
        const ggml_tensor *) {
    return false;
}
bool ggml_cuda_nvfp4_split_moe_down_reduce(
        ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *,
        const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *,
        const ggml_tensor *, const ggml_tensor *, float, ggml_tensor *, bool) {
    return false;
}
bool ggml_cuda_nvfp4_split_mul_mat_id(
        ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, ggml_tensor *) {
    return false;
}

#endif
