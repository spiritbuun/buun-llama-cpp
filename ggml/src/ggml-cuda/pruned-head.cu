#include "pruned-head.cuh"
#include "inkling2.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

#include <cuda_fp16.h>
#include <math_constants.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace {

constexpr int   PH_MAX_M          = 8;
constexpr int   PH_MAX_K_TILES    = 32;  // up to H = 8192 (32 * 256)
constexpr int   PH_MAX_CTAS       = 256;
constexpr int   PH_SEED_TOP       = 16;
constexpr float PH_STEP_OPT3      = 0.586f;
constexpr float PH_RAD_PAD        = 1.0002f;
constexpr float PH_ERR_REL_PAD    = 2e-4f;
constexpr float PH_BOUND_EPS      = 2e-3f;
constexpr int32_t PH_B16_MAX      = 65535;

struct alignas(256) PrunedScratchHeader {
    uint4    b_planes[PH_MAX_M * PH_MAX_K_TILES * 32]; // [m][kt][lane]
    float    h_norm[PH_MAX_M];
    float    h_hat_norm[PH_MAX_M];
    float    h_err_eps[PH_MAX_M];
    float    h_delta[PH_MAX_M];
    float    mu_dot_h[PH_MAX_M];
    float    thresh_raw[PH_MAX_M];
    float    seed_best_val[PH_MAX_M];
    int32_t  seed_best_row[PH_MAX_M];
    float    cta_cand_est[PH_MAX_M][PH_MAX_CTAS];
    int32_t  cta_cand_row[PH_MAX_M][PH_MAX_CTAS];
    uint32_t surv3_count;
    uint32_t surv4_count;
};

struct PrunedIndex {
    int        device  = -1;
    const void * w_ptr = nullptr;
    int        cols    = 0;
    int        rows    = 0;
    uint64_t   w_epoch = 0;

    float    * mu       = nullptr; // [cols]
    uint32_t * plane012 = nullptr; // [n_row_tiles * htiles * 384] (3 planes x 128 u32 per tile/kt)
    uint2    * plane3   = nullptr; // [rows * htiles * 4]
    float4   * meta012  = nullptr; // [rows] = (a0, a1, a2, 0)
    uint32_t * r3_w     = nullptr; // [rows] = packed half2_ru(r3, w_norm)
    float4   * meta3    = nullptr; // [rows] = (a3, r4, w_norm, 0)
};

struct PrunedWorkspace {
    int      device   = -1;
    int      cap_rows = 0;
    PrunedScratchHeader * hdr = nullptr;
    float    * est         = nullptr; // [PH_MAX_M * cap_rows]
    int32_t  * surv3_rows  = nullptr;
    int32_t  * surv4_rows  = nullptr;
    uint32_t * surv3_masks = nullptr;
    uint32_t * surv4_masks = nullptr;
    float    * part_val    = nullptr; // [PH_MAX_M * PH_MAX_CTAS]
    int32_t  * part_idx    = nullptr; // [PH_MAX_M * PH_MAX_CTAS]
};

static std::mutex g_ph_mu;
static std::vector<PrunedIndex> g_ph_indices;
static PrunedWorkspace g_ph_ws[GGML_CUDA_MAX_DEVICES];

static void free_index_locked(PrunedIndex & idx) {
    if (idx.device >= 0) {
        ggml_cuda_set_device(idx.device);
        if (idx.mu)       { cudaFree(idx.mu); }
        if (idx.plane012) { cudaFree(idx.plane012); }
        if (idx.plane3)   { cudaFree(idx.plane3); }
        if (idx.meta012)  { cudaFree(idx.meta012); }
        if (idx.r3_w)     { cudaFree(idx.r3_w); }
        if (idx.meta3)    { cudaFree(idx.meta3); }
    }
    idx = {};
}

static void free_workspace_locked(PrunedWorkspace & ws) {
    if (ws.device >= 0) {
        ggml_cuda_set_device(ws.device);
        if (ws.hdr)         { cudaFree(ws.hdr); }
        if (ws.est)         { cudaFree(ws.est); }
        if (ws.surv3_rows)  { cudaFree(ws.surv3_rows); }
        if (ws.surv4_rows)  { cudaFree(ws.surv4_rows); }
        if (ws.surv3_masks) { cudaFree(ws.surv3_masks); }
        if (ws.surv4_masks) { cudaFree(ws.surv4_masks); }
        if (ws.part_val)    { cudaFree(ws.part_val); }
        if (ws.part_idx)    { cudaFree(ws.part_idx); }
    }
    ws = {};
}

// ============================================================================
// Device primitives
// ============================================================================

__device__ __forceinline__ void mma_m16n8k256_b1_xor(
        int32_t (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 1000
    asm volatile(
        "mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.xor.popc "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void) d; (void) a; (void) b0; (void) b1;
#endif
}

__device__ __forceinline__ int32_t fold_b16_lane(
        const int32_t (&lo)[4], const int32_t (&hi)[4], int base, int t) {
    return (lo[base] << (2 * t)) + (lo[base + 1] << (2 * t + 1)) +
           (hi[base] << (2 * t + 8)) + (hi[base + 1] << (2 * t + 9));
}

__device__ __forceinline__ void mma_b16_accum(
        const uint32_t (&a)[4], uint4 bp, int t, int32_t & acc_a, int32_t & acc_b) {
    int32_t dlo[4] = {0, 0, 0, 0};
    int32_t dhi[4] = {0, 0, 0, 0};
    mma_m16n8k256_b1_xor(dlo, a, bp.x, bp.y);
    mma_m16n8k256_b1_xor(dhi, a, bp.z, bp.w);
    acc_a += fold_b16_lane(dlo, dhi, 0, t);
    acc_b += fold_b16_lane(dlo, dhi, 2, t);
}

__device__ __forceinline__ float finish_b16_dot(int32_t v, float delta, int cols) {
    const int32_t bias = cols * PH_B16_MAX;
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    return delta * static_cast<float>(bias - 2 * v);
}

__device__ __forceinline__ uint32_t pack_f16x2_ru(float a, float b) {
    const uint16_t ha = (a > 65504.0f) ? 0x7C00u : __half_as_ushort(__float2half_ru(a));
    const uint16_t hb = (b > 65504.0f) ? 0x7C00u : __half_as_ushort(__float2half_ru(b));
    return static_cast<uint32_t>(ha) | (static_cast<uint32_t>(hb) << 16);
}

__device__ __forceinline__ float2 unpack_f16x2_u32(uint32_t v) {
    return make_float2(
        __half2float(__ushort_as_half(static_cast<uint16_t>(v & 0xFFFFu))),
        __half2float(__ushort_as_half(static_cast<uint16_t>(v >> 16))));
}

// Exact Q6_K single-block decode into 256-float tile (1 warp = 32 lanes, 8 weights/lane).
__device__ __forceinline__ void decode_q6k_block_to_smem(
        const block_q6_K * __restrict__ blk,
        const float * __restrict__ mu_tile,
        float * __restrict__ tv,
        int lane) {
    const float d = __half2float(__ldg(&blk->d));
#pragma unroll
    for (int ip = 0; ip < 2; ++ip) {
        const int is = 8 * ip + (lane >> 4);
        const uint8_t ql0 = __ldg(&blk->ql[64 * ip + lane]);
        const uint8_t ql1 = __ldg(&blk->ql[64 * ip + 32 + lane]);
        const uint8_t qh  = __ldg(&blk->qh[32 * ip + lane]);
        const float ds0 = d * static_cast<float>(__ldg(&blk->scales[is + 0]));
        const float ds2 = d * static_cast<float>(__ldg(&blk->scales[is + 2]));
        const float ds4 = d * static_cast<float>(__ldg(&blk->scales[is + 4]));
        const float ds6 = d * static_cast<float>(__ldg(&blk->scales[is + 6]));
        const int q0 = static_cast<int>((ql0 & 0x0Fu) | (((qh >> 0) & 3u) << 4)) - 32;
        const int q1 = static_cast<int>((ql1 & 0x0Fu) | (((qh >> 2) & 3u) << 4)) - 32;
        const int q2 = static_cast<int>((ql0 >> 4)    | (((qh >> 4) & 3u) << 4)) - 32;
        const int q3 = static_cast<int>((ql1 >> 4)    | (((qh >> 6) & 3u) << 4)) - 32;
        const int base = 128 * ip + lane;
        tv[base +  0] = ds0 * static_cast<float>(q0) - (mu_tile ? __ldg(mu_tile + base +  0) : 0.0f);
        tv[base + 32] = ds2 * static_cast<float>(q1) - (mu_tile ? __ldg(mu_tile + base + 32) : 0.0f);
        tv[base + 64] = ds4 * static_cast<float>(q2) - (mu_tile ? __ldg(mu_tile + base + 64) : 0.0f);
        tv[base + 96] = ds6 * static_cast<float>(q3) - (mu_tile ? __ldg(mu_tile + base + 96) : 0.0f);
    }
    __syncwarp();
}

// Exact Q6_K warp dot product for 1 vocab row against 1..M float queries (exact FP32 FMA).
template <int MAX_M>
__device__ __forceinline__ void exact_q6k_row_dot_warp(
        const block_q6_K * __restrict__ w_row,
        const float * __restrict__ x,
        int htiles,
        int cols,
        int m_count,
        uint32_t mask,
        int lane,
        float (&acc)[MAX_M]) {
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        acc[m] = 0.0f;
    }
    for (int kt = 0; kt < htiles; ++kt) {
        const block_q6_K * blk = w_row + kt;
        const float d = __half2float(__ldg(&blk->d));
#pragma unroll
        for (int ip = 0; ip < 2; ++ip) {
            const int is = 8 * ip + (lane >> 4);
            const uint8_t ql0 = __ldg(&blk->ql[64 * ip + lane]);
            const uint8_t ql1 = __ldg(&blk->ql[64 * ip + 32 + lane]);
            const uint8_t qh  = __ldg(&blk->qh[32 * ip + lane]);
            const float w0 = (d * static_cast<float>(__ldg(&blk->scales[is + 0]))) *
                             static_cast<float>(static_cast<int>((ql0 & 0x0Fu) | (((qh >> 0) & 3u) << 4)) - 32);
            const float w1 = (d * static_cast<float>(__ldg(&blk->scales[is + 2]))) *
                             static_cast<float>(static_cast<int>((ql1 & 0x0Fu) | (((qh >> 2) & 3u) << 4)) - 32);
            const float w2 = (d * static_cast<float>(__ldg(&blk->scales[is + 4]))) *
                             static_cast<float>(static_cast<int>((ql0 >> 4)    | (((qh >> 4) & 3u) << 4)) - 32);
            const float w3 = (d * static_cast<float>(__ldg(&blk->scales[is + 6]))) *
                             static_cast<float>(static_cast<int>((ql1 >> 4)    | (((qh >> 6) & 3u) << 4)) - 32);
            const int col0 = kt * 256 + 128 * ip + lane;
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < m_count && ((mask & (1u << m)) != 0u)) {
                    const float * xm = x + static_cast<size_t>(m) * cols + col0;
                    acc[m] = fmaf(w0, __ldg(xm +  0), acc[m]);
                    acc[m] = fmaf(w1, __ldg(xm + 32), acc[m]);
                    acc[m] = fmaf(w2, __ldg(xm + 64), acc[m]);
                    acc[m] = fmaf(w3, __ldg(xm + 96), acc[m]);
                }
            }
        }
    }
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < m_count && ((mask & (1u << m)) != 0u)) {
            acc[m] = warp_reduce_sum<32>(acc[m]);
        }
    }
}

__device__ __forceinline__ void solve_ols2(
        int cols, double g01, double rhs0, double rhs1, float & a0, float & a1) {
    const double nd  = static_cast<double>(cols);
    const double det = nd * nd - g01 * g01;
    if (fabs(det) > 1e-6 * nd * nd) {
        const double inv = 1.0 / det;
        a0 = static_cast<float>((nd * rhs0 - g01 * rhs1) * inv);
        a1 = static_cast<float>((nd * rhs1 - g01 * rhs0) * inv);
    } else {
        a0 = static_cast<float>(rhs0 / nd);
        a1 = 0.0f;
    }
}

__device__ __forceinline__ void solve_ols3(
        int cols, double g01, double g02, double g12,
        double rhs0, double rhs1, double rhs2,
        float & a0, float & a1, float & a2) {
    const double nd  = static_cast<double>(cols);
    const double c00 = nd * nd - g12 * g12;
    const double c01 = g02 * g12 - g01 * nd;
    const double c02 = g01 * g12 - g02 * nd;
    const double det = nd * c00 + g01 * c01 + g02 * c02;
    if (fabs(det) > 1e-3 * nd * nd * nd) {
        const double inv = 1.0 / det;
        const double c11 = nd * nd - g02 * g02;
        const double c12 = g01 * g02 - g12 * nd;
        const double c22 = nd * nd - g01 * g01;
        a0 = static_cast<float>((c00 * rhs0 + c01 * rhs1 + c02 * rhs2) * inv);
        a1 = static_cast<float>((c01 * rhs0 + c11 * rhs1 + c12 * rhs2) * inv);
        a2 = static_cast<float>((c02 * rhs0 + c12 * rhs1 + c22 * rhs2) * inv);
    } else {
        solve_ols2(cols, g01, rhs0, rhs1, a0, a1);
        a2 = 0.0f;
    }
}

// ============================================================================
// One-time index construction kernels
// ============================================================================

// Compute column mean mu[cols] over all V Q6_K rows.
__global__ void ph_compute_mu_q6k_kernel(
        const block_q6_K * __restrict__ w,
        float * __restrict__ mu,
        int rows,
        int cols) {
    const int kt = static_cast<int>(blockIdx.x); // 0..htiles-1 (256 cols per CTA)
    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int htiles = cols >> 8;
    const int ip = tid >> 7;
    const int rem = tid & 127;
    const int grp = rem >> 5;   // 0..3 (0,32,64,96)
    const int il  = rem & 31;
    const int is  = 8 * ip + (il >> 4);
    const int q_shift = 2 * grp;
    const int ql_off = 64 * ip + ((grp & 1) ? 32 : 0) + il;
    const int sc_idx = is + 2 * grp;
    const bool hi_nib = (grp >= 2);

    double sum = 0.0;
    for (int r = 0; r < rows; ++r) {
        const block_q6_K * blk = w + static_cast<size_t>(r) * htiles + kt;
        const float d = __half2float(__ldg(&blk->d));
        const uint8_t ql = __ldg(&blk->ql[ql_off]);
        const uint8_t qh = __ldg(&blk->qh[32 * ip + il]);
        const int nib = hi_nib ? (ql >> 4) : (ql & 0x0Fu);
        const int q = (nib | (((qh >> q_shift) & 3u) << 4)) - 32;
        const float sc = static_cast<float>(__ldg(&blk->scales[sc_idx]));
        sum += static_cast<double>(d * sc * static_cast<float>(q));
    }
    mu[kt * 256 + tid] = static_cast<float>(sum / static_cast<double>(rows));
}

// Build 4-bitplane index (3 coalesced pass1 planes + 1 refine plane) + OLS coefficients + exact radii.
__global__ void __launch_bounds__(128, 2)
ph_build_index_q6k_kernel(
        const block_q6_K * __restrict__ w,
        const float * __restrict__ mu,
        uint32_t * __restrict__ plane012,
        uint2 * __restrict__ plane3,
        float4 * __restrict__ meta012,
        uint32_t * __restrict__ r3_w,
        float4 * __restrict__ meta3,
        int rows,
        int cols) {
    const int htiles = cols >> 8;
    const int hwords = cols >> 5;
    __shared__ float tile_v[4][256];

    const int warp     = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int tile_idx = static_cast<int>(blockIdx.x);
    const int r_base   = tile_idx * 16;
    float * tv          = tile_v[warp];
    uint32_t * tile_p   = plane012 + static_cast<size_t>(tile_idx) * (htiles * 384);

    for (int sub = 0; sub < 4; ++sub) {
        const int local_r = sub * 4 + warp;
        const int r       = r_base + local_r;
        const int g       = local_r & 7;
        const int is_rb   = local_r >> 3;

        if (r >= rows) {
            if (lane == 0) {
                for (int k = 0; k < hwords; ++k) {
                    const int kt    = k >> 3;
                    const int w_in  = k & 7;
                    const int t     = w_in & 3;
                    const int is_hi = w_in >> 2;
                    const int comp  = is_hi * 2 + is_rb;
                    const int m_lane = g * 4 + t;
                    tile_p[kt * 384 + 0 * 128 + m_lane * 4 + comp] = 0u;
                    tile_p[kt * 384 + 1 * 128 + m_lane * 4 + comp] = 0u;
                    tile_p[kt * 384 + 2 * 128 + m_lane * 4 + comp] = 0u;
                }
            }
        } else {
            const block_q6_K * w_row = w + static_cast<size_t>(r) * htiles;
            float sum_sq = 0.0f;
            for (int kt = 0; kt < htiles; ++kt) {
                decode_q6k_block_to_smem(w_row + kt, mu + kt * 256, tv, lane);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float v = tv[j * 32 + lane];
                    sum_sq = fmaf(v, v, sum_sq);
                }
            }
            const float w_sq     = warp_reduce_sum<32>(sum_sq);
            const float w_norm   = sqrtf(w_sq);
            const float rms      = w_norm * (1.0f / sqrtf(static_cast<float>(cols)));
            const float step     = PH_STEP_OPT3 * rms;
            const float inv_step = (step > 1e-12f) ? (1.0f / step) : 0.0f;

            auto quant_u = [&](float v) {
                int q = static_cast<int>(fabsf(v) * inv_step);
                if (q > 3) q = 3;
                return (v < 0.0f) ? (3 - q) : (4 + q);
            };

            float g01_f = 0.0f, g02_f = 0.0f, g12_f = 0.0f;
            float rhs0_f = 0.0f, rhs1_f = 0.0f, rhs2_f = 0.0f;

            auto emit_p012 = [&](int local_w, uint32_t & m0, uint32_t & m1, uint32_t & m2) {
                const float v  = tv[local_w * 32 + lane];
                const int   u  = quant_u(v);
                const bool  b0 = (u & 4) != 0;
                const bool  b1 = (u & 2) != 0;
                const bool  b2 = (u & 1) != 0;
                const float s0 = b0 ? 1.0f : -1.0f;
                const float s1 = b1 ? 1.0f : -1.0f;
                const float s2 = b2 ? 1.0f : -1.0f;
                g01_f  = fmaf(s0, s1, g01_f);
                g02_f  = fmaf(s0, s2, g02_f);
                g12_f  = fmaf(s1, s2, g12_f);
                rhs0_f = fmaf(v, s0, rhs0_f);
                rhs1_f = fmaf(v, s1, rhs1_f);
                rhs2_f = fmaf(v, s2, rhs2_f);
                m0 = __ballot_sync(0xFFFFFFFFu, b0);
                m1 = __ballot_sync(0xFFFFFFFFu, b1);
                m2 = __ballot_sync(0xFFFFFFFFu, b2);
            };

            for (int kt = 0; kt < htiles; ++kt) {
                decode_q6k_block_to_smem(w_row + kt, mu + kt * 256, tv, lane);
                for (int t = 0; t < 4; ++t) {
                    uint32_t m0_lo, m1_lo, m2_lo, m0_hi, m1_hi, m2_hi;
                    emit_p012(t,     m0_lo, m1_lo, m2_lo);
                    emit_p012(4 + t, m0_hi, m1_hi, m2_hi);
                    if (lane == 0) {
                        const int m_lane = g * 4 + t;
                        tile_p[kt * 384 + 0 * 128 + m_lane * 4 + is_rb]     = m0_lo;
                        tile_p[kt * 384 + 0 * 128 + m_lane * 4 + 2 + is_rb] = m0_hi;
                        tile_p[kt * 384 + 1 * 128 + m_lane * 4 + is_rb]     = m1_lo;
                        tile_p[kt * 384 + 1 * 128 + m_lane * 4 + 2 + is_rb] = m1_hi;
                        tile_p[kt * 384 + 2 * 128 + m_lane * 4 + is_rb]     = m2_lo;
                        tile_p[kt * 384 + 2 * 128 + m_lane * 4 + 2 + is_rb] = m2_hi;
                    }
                }
                __syncwarp();
            }

            const double g01  = static_cast<double>(warp_reduce_sum<32>(g01_f));
            const double g02  = static_cast<double>(warp_reduce_sum<32>(g02_f));
            const double g12  = static_cast<double>(warp_reduce_sum<32>(g12_f));
            const double rhs0 = static_cast<double>(warp_reduce_sum<32>(rhs0_f));
            const double rhs1 = static_cast<double>(warp_reduce_sum<32>(rhs1_f));
            const double rhs2 = static_cast<double>(warp_reduce_sum<32>(rhs2_f));

            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
            if (step > 1e-12f) {
                solve_ols3(cols, g01, g02, g12, rhs0, rhs1, rhs2, a0, a1, a2);
            }

            float r3_sq = 0.0f, abs_r3 = 0.0f;
            uint2 * p3_row = plane3 + static_cast<size_t>(r) * (htiles * 4);

            auto emit_p3 = [&](int local_w) {
                const float v    = tv[local_w * 32 + lane];
                const int   u    = quant_u(v);
                const float p012 = ((u & 4) ? a0 : -a0) + ((u & 2) ? a1 : -a1) + ((u & 1) ? a2 : -a2);
                const float res3 = v - p012;
                r3_sq  = fmaf(res3, res3, r3_sq);
                abs_r3 += fabsf(res3);
                return __ballot_sync(0xFFFFFFFFu, res3 >= 0.0f);
            };

            for (int kt = 0; kt < htiles; ++kt) {
                decode_q6k_block_to_smem(w_row + kt, mu + kt * 256, tv, lane);
                for (int t = 0; t < 4; ++t) {
                    const uint32_t m3_lo = emit_p3(t);
                    const uint32_t m3_hi = emit_p3(4 + t);
                    if (lane == 0) {
                        p3_row[kt * 4 + t] = make_uint2(m3_lo, m3_hi);
                    }
                }
                __syncwarp();
            }

            const float r3 = sqrtf(warp_reduce_sum<32>(r3_sq)) * PH_RAD_PAD;
            const float a3 = warp_reduce_sum<32>(abs_r3) * (1.0f / static_cast<float>(cols));

            float r4_sq = 0.0f;
            for (int kt = 0; kt < htiles; ++kt) {
                decode_q6k_block_to_smem(w_row + kt, mu + kt * 256, tv, lane);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float v    = tv[j * 32 + lane];
                    const int   u    = quant_u(v);
                    const float res3 = v - (((u & 4) ? a0 : -a0) + ((u & 2) ? a1 : -a1) + ((u & 1) ? a2 : -a2));
                    const float res4 = res3 - (res3 >= 0.0f ? a3 : -a3);
                    r4_sq = fmaf(res4, res4, r4_sq);
                }
            }
            const float r4 = sqrtf(warp_reduce_sum<32>(r4_sq)) * PH_RAD_PAD;

            if (lane == 0) {
                meta012[r] = make_float4(a0, a1, a2, 0.0f);
                r3_w[r]    = pack_f16x2_ru(r3, w_norm);
                meta3[r]   = make_float4(a3, r4, w_norm, 0.0f);
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// Runtime pruned argmax kernels
// ============================================================================

// Stage 1: quantize queries h[0..m-1] into 16 bitplanes + compute norms & error radii.
__global__ void __launch_bounds__(256)
ph_prep_query_kernel(
        const float * __restrict__ x,
        const float * __restrict__ mu,
        int m_count,
        int cols,
        PrunedScratchHeader * __restrict__ hdr) {
    const int m      = static_cast<int>(blockIdx.x);
    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int htiles = cols >> 8;

    const float * xm = x + static_cast<size_t>(m) * cols;

    __shared__ float s_max[8];
    __shared__ float s_hsq[8];
    __shared__ float s_mu[8];
    __shared__ float s_hatsq[8];
    __shared__ float s_errsq[8];
    __shared__ uint16_t s_u[256];

    float l_max = 0.0f;
    float l_hsq = 0.0f;
    float l_mu  = 0.0f;
    for (int c = tid; c < cols; c += 256) {
        const float v = __ldg(xm + c);
        l_max = fmaxf(l_max, fabsf(v));
        l_hsq = fmaf(v, v, l_hsq);
        l_mu  = fmaf(v, __ldg(mu + c), l_mu);
    }
    l_max = warp_reduce_max<32>(l_max);
    l_hsq = warp_reduce_sum<32>(l_hsq);
    l_mu  = warp_reduce_sum<32>(l_mu);
    if (lane == 0) {
        s_max[warp] = l_max;
        s_hsq[warp] = l_hsq;
        s_mu[warp]  = l_mu;
    }
    __syncthreads();

    float h_max = 0.0f, h_sq = 0.0f, mu_dot = 0.0f;
    if (warp == 0) {
        h_max  = (lane < 8) ? s_max[lane] : 0.0f;
        h_sq   = (lane < 8) ? s_hsq[lane] : 0.0f;
        mu_dot = (lane < 8) ? s_mu[lane]  : 0.0f;
        h_max  = warp_reduce_max<32>(h_max);
        h_sq   = warp_reduce_sum<32>(h_sq);
        mu_dot = warp_reduce_sum<32>(mu_dot);
        if (lane == 0) {
            s_max[0] = h_max;
            s_hsq[0] = h_sq;
            s_mu[0]  = mu_dot;
        }
    }
    __syncthreads();

    h_max  = s_max[0];
    h_sq   = s_hsq[0];
    mu_dot = s_mu[0];
    const float h_norm = sqrtf(h_sq);
    const float delta  = (h_max > 0.0f) ? (h_max / static_cast<float>(PH_B16_MAX)) : 0.0f;
    const float inv_d  = (delta > 0.0f) ? (1.0f / delta) : 0.0f;

    float l_hatsq = 0.0f;
    float l_errsq = 0.0f;

    for (int kt = 0; kt < htiles; ++kt) {
        const float v = __ldg(xm + kt * 256 + tid);
        int u_i = 0;
        if (inv_d > 0.0f) {
            const float scaled = fmaf(v, inv_d, static_cast<float>(PH_B16_MAX)) * 0.5f;
            u_i = __float2int_rn(scaled);
            if (u_i < 0) u_i = 0;
            if (u_i > PH_B16_MAX) u_i = PH_B16_MAX;
        }
        s_u[tid] = static_cast<uint16_t>(u_i);
        const float h_hat = delta * static_cast<float>(2 * u_i - PH_B16_MAX);
        const float diff  = v - h_hat;
        l_hatsq = fmaf(h_hat, h_hat, l_hatsq);
        l_errsq = fmaf(diff, diff, l_errsq);
        __syncthreads();

        // Pack 16 bitplanes of this 256-elem tile into 32 uint4s (1 per lane).
        // Warp 0..7 packs bitplanes: each warp handles 2 bitplanes? Even simpler:
        // Warp w (0..7) packs bitplane w (lo) and bitplane 8+w (hi) across words 0..7!
        // Lane l (0..31) reads element word*32 + l -> ballot gives the exact 32-bit mask!
        uint32_t lo_w[8], hi_w[8];
#pragma unroll
        for (int wi = 0; wi < 8; ++wi) {
            const uint16_t uv = s_u[wi * 32 + lane];
            lo_w[wi] = __ballot_sync(0xFFFFFFFFu, ((uv >> warp) & 1u) != 0u);
            hi_w[wi] = __ballot_sync(0xFFFFFFFFu, ((uv >> (8 + warp)) & 1u) != 0u);
        }
        // Only lane 0..3 of warp `g` writes b_planes[(m * htiles + kt) * 32 + (g * 4 + t)]!
        if (lane < 4) {
            const int b_idx = (m * htiles + kt) * 32 + (warp * 4 + lane);
            hdr->b_planes[b_idx] = make_uint4(lo_w[lane], lo_w[4 + lane], hi_w[lane], hi_w[4 + lane]);
        }
        __syncthreads();
    }

    l_hatsq = warp_reduce_sum<32>(l_hatsq);
    l_errsq = warp_reduce_sum<32>(l_errsq);
    if (lane == 0) {
        s_hatsq[warp] = l_hatsq;
        s_errsq[warp] = l_errsq;
    }
    __syncthreads();

    if (warp == 0) {
        float hatsq = (lane < 8) ? s_hatsq[lane] : 0.0f;
        float errsq = (lane < 8) ? s_errsq[lane] : 0.0f;
        hatsq = warp_reduce_sum<32>(hatsq);
        errsq = warp_reduce_sum<32>(errsq);
        if (lane == 0) {
            hdr->h_norm[m]     = h_norm;
            hdr->h_hat_norm[m] = sqrtf(hatsq);
            hdr->h_err_eps[m]  = sqrtf(errsq) + PH_ERR_REL_PAD * h_norm;
            hdr->h_delta[m]    = delta;
            hdr->mu_dot_h[m]   = mu_dot;
            if (m == 0) {
                hdr->surv3_count = 0u;
                hdr->surv4_count = 0u;
            }
        }
    }
}

// Stage 2: stream coalesced 3-bitplane plane012 through b1 XOR-POPC tensor cores,
// store e3 and per-CTA top-1 candidate into hdr->cta_cand_*.
template <int MAX_M>
__global__ void __launch_bounds__(256, 2)
ph_pass1_plane012_b1_kernel(
        const uint4 * __restrict__ plane012_u4,
        const float4 * __restrict__ meta012,
        PrunedScratchHeader * __restrict__ hdr,
        float * __restrict__ est,
        int rows,
        int cols,
        int m_count) {
    const int htiles    = cols >> 8;
    const int n_tiles   = (rows + 15) >> 4;
    const int tid       = static_cast<int>(threadIdx.x);
    const int warp      = tid >> 5;
    const int lane      = tid & 31;
    const int g         = lane >> 2;
    const int t         = lane & 3;
    const int tile_u4s  = htiles * 96; // 96 uint4 per (tile, kt) = 32 each for p0, p1, p2

    extern __shared__ uint4 s_bp[]; // [m_count * htiles * 32]
    const int bp_total = m_count * htiles * 32;
    for (int i = tid; i < bp_total; i += 256) {
        s_bp[i] = hdr->b_planes[i];
    }
    __shared__ float   s_we[MAX_M][8];
    __shared__ int32_t s_wr[MAX_M][8];
    __syncthreads();

    float   best_e[MAX_M];
    int32_t best_r[MAX_M];
    float   h_delta[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        best_e[m]  = -CUDART_INF_F;
        best_r[m]  = -1;
        h_delta[m] = (m < m_count) ? hdr->h_delta[m] : 0.0f;
    }

    const int step_tiles = static_cast<int>(gridDim.x) * 8;
    for (int tile_idx = static_cast<int>(blockIdx.x) * 8 + warp; tile_idx < n_tiles; tile_idx += step_tiles) {
        const uint4 * tile_p = plane012_u4 + static_cast<size_t>(tile_idx) * tile_u4s;
        int32_t acc0a[MAX_M], acc0b[MAX_M], acc1a[MAX_M], acc1b[MAX_M], acc2a[MAX_M], acc2b[MAX_M];
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            acc0a[m] = 0; acc0b[m] = 0;
            acc1a[m] = 0; acc1b[m] = 0;
            acc2a[m] = 0; acc2b[m] = 0;
        }
        for (int kt = 0; kt < htiles; ++kt) {
            const uint4 w0_u4 = __ldcs(tile_p + kt * 96 + 0  + lane);
            const uint4 w1_u4 = __ldcs(tile_p + kt * 96 + 32 + lane);
            const uint4 w2_u4 = __ldcs(tile_p + kt * 96 + 64 + lane);
            const uint32_t a0[4] = { w0_u4.x, w0_u4.y, w0_u4.z, w0_u4.w };
            const uint32_t a1[4] = { w1_u4.x, w1_u4.y, w1_u4.z, w1_u4.w };
            const uint32_t a2[4] = { w2_u4.x, w2_u4.y, w2_u4.z, w2_u4.w };
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < m_count) {
                    const uint4 bp = s_bp[(m * htiles + kt) * 32 + lane];
                    mma_b16_accum(a0, bp, t, acc0a[m], acc0b[m]);
                    mma_b16_accum(a1, bp, t, acc1a[m], acc1b[m]);
                    mma_b16_accum(a2, bp, t, acc2a[m], acc2b[m]);
                }
            }
        }
        const int ra = tile_idx * 16 + g;
        const int rb = ra + 8;
        const bool is_a = (t == 0 && ra < rows);
        const bool is_b = (t == 1 && rb < rows);
        const int  r    = is_a ? ra : rb;
        const float4 m012 = (is_a || is_b) ? __ldg(meta012 + r) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < m_count) {
                const float d0a = finish_b16_dot(acc0a[m], h_delta[m], cols);
                const float d1a = finish_b16_dot(acc1a[m], h_delta[m], cols);
                const float d2a = finish_b16_dot(acc2a[m], h_delta[m], cols);
                const float d0b = finish_b16_dot(acc0b[m], h_delta[m], cols);
                const float d1b = finish_b16_dot(acc1b[m], h_delta[m], cols);
                const float d2b = finish_b16_dot(acc2b[m], h_delta[m], cols);
                if (is_a || is_b) {
                    const float d0 = is_a ? d0a : d0b;
                    const float d1 = is_a ? d1a : d1b;
                    const float d2 = is_a ? d2a : d2b;
                    const float e3 = fmaf(m012.z, d2, fmaf(m012.x, d0, m012.y * d1));
                    est[static_cast<size_t>(m) * rows + r] = e3;
                    if (e3 > best_e[m] || (e3 == best_e[m] && (best_r[m] < 0 || r < best_r[m]))) {
                        best_e[m] = e3;
                        best_r[m] = r;
                    }
                }
            }
        }
    }

    // Reduce each warp's best, then reduce across 8 warps -> 1 candidate per CTA.
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < m_count) {
            float   be = best_e[m];
            int32_t br = best_r[m];
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                const float   ov = __shfl_xor_sync(0xFFFFFFFFu, be, off);
                const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, br, off);
                if (ov > be || (ov == be && oi >= 0 && (br < 0 || oi < br))) {
                    be = ov;
                    br = oi;
                }
            }
            if (lane == 0) {
                s_we[m][warp] = be;
                s_wr[m][warp] = br;
            }
        }
    }
    __syncthreads();

    if (warp < m_count) {
        float   be = (lane < 8) ? s_we[warp][lane] : -CUDART_INF_F;
        int32_t br = (lane < 8) ? s_wr[warp][lane] : -1;
#pragma unroll
        for (int off = 4; off >= 1; off >>= 1) {
            const float   ov = __shfl_xor_sync(0xFFFFFFFFu, be, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, br, off);
            if (ov > be || (ov == be && oi >= 0 && (br < 0 || oi < br))) {
                be = ov;
                br = oi;
            }
        }
        if (lane == 0) {
            hdr->cta_cand_est[warp][blockIdx.x] = be;
            hdr->cta_cand_row[warp][blockIdx.x] = br;
        }
    }
}

// Stage 3: 512-thread (16-warp) fast seed kernel: load <= 256 per-CTA candidates into SMEM,
// select top-16 in 1 warp, then score all 16 exact Q6_K rows in parallel (1 warp/row).
__global__ void __launch_bounds__(512, 1)
ph_seed_exact_q6k_kernel(
        const block_q6_K * __restrict__ w,
        const float * __restrict__ x,
        PrunedScratchHeader * __restrict__ hdr,
        int cols,
        int n_cands) {
    const int m    = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5; // 0..15
    const int lane = tid & 31;
    const int htiles = cols >> 8;

    __shared__ float   s_cand_e[PH_MAX_CTAS];
    __shared__ int32_t s_cand_r[PH_MAX_CTAS];
    __shared__ int32_t s_top_rows[PH_SEED_TOP];
    __shared__ float   s_exact_val[PH_SEED_TOP];

    if (tid < n_cands) {
        s_cand_e[tid] = hdr->cta_cand_est[m][tid];
        s_cand_r[tid] = hdr->cta_cand_row[m][tid];
    }
    __syncthreads();

    // Single warp picks top-16 from <= 256 candidates completely in SMEM (8 items/lane).
    if (warp == 0) {
        float   ce[8];
        int32_t cr[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int idx = j * 32 + lane;
            ce[j] = (idx < n_cands) ? s_cand_e[idx] : -CUDART_INF_F;
            cr[j] = (idx < n_cands) ? s_cand_r[idx] : -1;
        }
        for (int k = 0; k < PH_SEED_TOP; ++k) {
            float   be = -CUDART_INF_F;
            int32_t br = -1;
            int     bj = -1;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (cr[j] >= 0 && (ce[j] > be || (ce[j] == be && (br < 0 || cr[j] < br)))) {
                    be = ce[j];
                    br = cr[j];
                    bj = j;
                }
            }
            float   wbe = be;
            int32_t wbr = br;
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                const float   ov = __shfl_xor_sync(0xFFFFFFFFu, wbe, off);
                const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wbr, off);
                if (oi >= 0 && (ov > wbe || (ov == wbe && (wbr < 0 || oi < wbr)))) {
                    wbe = ov;
                    wbr = oi;
                }
            }
            if (bj >= 0 && br == wbr) {
                cr[bj] = -1;
                ce[bj] = -CUDART_INF_F;
            }
            if (lane == 0) {
                s_top_rows[k] = wbr;
            }
        }
    }
    __syncthreads();

    // All 16 warps score the 16 seed rows in parallel (1 warp per row).
    const int32_t r = s_top_rows[warp];
    float val = -CUDART_INF_F;
    if (r >= 0) {
        float acc[1];
        exact_q6k_row_dot_warp<1>(w + static_cast<size_t>(r) * htiles,
            x + static_cast<size_t>(m) * cols, htiles, cols, 1, 1u, lane, acc);
        val = acc[0];
    }
    if (lane == 0) {
        s_exact_val[warp] = val;
    }
    __syncthreads();

    if (warp == 0) {
        float   bv = (lane < PH_SEED_TOP) ? s_exact_val[lane] : -CUDART_INF_F;
        int32_t br = (lane < PH_SEED_TOP) ? s_top_rows[lane]  : -1;
#pragma unroll
        for (int off = 8; off >= 1; off >>= 1) {
            const float   ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, br, off);
            if (oi >= 0 && (ov > bv || (ov == bv && (br < 0 || oi < br)))) {
                bv = ov;
                br = oi;
            }
        }
        if (lane == 0) {
            hdr->seed_best_val[m] = bv;
            hdr->seed_best_row[m] = br;
            hdr->thresh_raw[m]    = bv - hdr->mu_dot_h[m] - PH_BOUND_EPS;
        }
    }
}

__device__ __forceinline__ void emit_warp_survivors(
        bool keep, int32_t row, uint32_t mask, int lane,
        uint32_t * cnt_ptr, int32_t * out_rows, uint32_t * out_masks) {
    const uint32_t active = __ballot_sync(0xFFFFFFFFu, keep);
    if (active == 0u) return;
    uint32_t warp_off = 0u;
    if (lane == 0) {
        warp_off = atomicAdd(cnt_ptr, static_cast<uint32_t>(__popc(active)));
    }
    warp_off = __shfl_sync(0xFFFFFFFFu, warp_off, 0);
    if (keep) {
        const uint32_t pos = warp_off + static_cast<uint32_t>(__popc(active & ((1u << lane) - 1u)));
        out_rows[pos]  = row;
        out_masks[pos] = mask;
    }
}

// Stage 4: filter all V rows using e3 + tight 3-bitplane Cauchy-Schwarz bound -> compact surv3 list.
template <int MAX_M>
__global__ void __launch_bounds__(256)
ph_filter_plane3_kernel(
        const uint32_t * __restrict__ r3_w,
        const float * __restrict__ est,
        PrunedScratchHeader * __restrict__ hdr,
        int32_t * __restrict__ surv3_rows,
        uint32_t * __restrict__ surv3_masks,
        int rows,
        int m_count) {
    float hat_n[MAX_M], err_e[MAX_M], thr[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        hat_n[m] = (m < m_count) ? hdr->h_hat_norm[m] : 0.0f;
        err_e[m] = (m < m_count) ? hdr->h_err_eps[m]  : 0.0f;
        thr[m]   = (m < m_count) ? hdr->thresh_raw[m] : CUDART_INF_F;
    }

    const int tid    = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int stride = static_cast<int>(gridDim.x) * 256;
    const int lane   = static_cast<int>(threadIdx.x) & 31;

    for (int r = tid; r < rows; r += stride) {
        const float2 rw = unpack_f16x2_u32(__ldg(r3_w + r));
        uint32_t mask = 0u;
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < m_count) {
                const float e3 = __ldg(est + static_cast<size_t>(m) * rows + r);
                const float ub = fmaf(rw.x, hat_n[m], fmaf(rw.y, err_e[m], e3));
                if (ub >= thr[m]) {
                    mask |= (1u << m);
                }
            }
        }
        emit_warp_survivors(mask != 0u, r, mask, lane, &hdr->surv3_count, surv3_rows, surv3_masks);
    }
}

// Stage 5: refine surviving rows with plane3 using b1 MMA -> surv4.
template <int MAX_M>
__global__ void __launch_bounds__(256)
ph_refine_plane3_b1_kernel(
        const uint2 * __restrict__ plane3,
        const float4 * __restrict__ meta3,
        PrunedScratchHeader * __restrict__ hdr,
        const float * __restrict__ est,
        const int32_t * __restrict__ in_rows,
        const uint32_t * __restrict__ in_masks,
        int32_t * __restrict__ out_rows,
        uint32_t * __restrict__ out_masks,
        int rows,
        int cols,
        int m_count) {
    const uint32_t n_in = hdr->surv3_count;
    if (n_in == 0u) return;

    const int htiles  = cols >> 8;
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int g       = lane >> 2;
    const int t       = lane & 3;

    extern __shared__ uint4 s_bp[];
    const int bp_total = m_count * htiles * 32;
    for (int i = tid; i < bp_total; i += 256) {
        s_bp[i] = hdr->b_planes[i];
    }
    __syncthreads();

    float h_delta[MAX_M], hat_n[MAX_M], err_e[MAX_M], thr[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        h_delta[m] = (m < m_count) ? hdr->h_delta[m]    : 0.0f;
        hat_n[m]   = (m < m_count) ? hdr->h_hat_norm[m] : 0.0f;
        err_e[m]   = (m < m_count) ? hdr->h_err_eps[m]  : 0.0f;
        thr[m]     = (m < m_count) ? hdr->thresh_raw[m] : CUDART_INF_F;
    }

    const int n_groups  = static_cast<int>((n_in + 15u) >> 4);
    const int grp_step  = static_cast<int>(gridDim.x) * 8;

    for (int grp = static_cast<int>(blockIdx.x) * 8 + warp; grp < n_groups; grp += grp_step) {
        const int base = grp * 16;
        const int ia   = base + g;
        const int ib   = base + g + 8;
        const int32_t ra = (ia < static_cast<int>(n_in)) ? in_rows[ia] : -1;
        const int32_t rb = (ib < static_cast<int>(n_in)) ? in_rows[ib] : -1;
        const uint32_t ma = (ia < static_cast<int>(n_in)) ? in_masks[ia] : 0u;
        const uint32_t mb = (ib < static_cast<int>(n_in)) ? in_masks[ib] : 0u;
        uint32_t union_mask = ma | mb;
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            union_mask |= __shfl_xor_sync(0xFFFFFFFFu, union_mask, off);
        }

        int32_t acc_a[MAX_M], acc_b[MAX_M];
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            acc_a[m] = 0; acc_b[m] = 0;
        }

        const uint2 * pa_base = (ra >= 0) ? (plane3 + static_cast<size_t>(ra) * (htiles * 4)) : nullptr;
        const uint2 * pb_base = (rb >= 0) ? (plane3 + static_cast<size_t>(rb) * (htiles * 4)) : nullptr;

        for (int kt = 0; kt < htiles; ++kt) {
            const uint2 pa = pa_base ? __ldg(pa_base + kt * 4 + t) : make_uint2(0u, 0u);
            const uint2 pb = pb_base ? __ldg(pb_base + kt * 4 + t) : make_uint2(0u, 0u);
            const uint32_t a[4] = { pa.x, pb.x, pa.y, pb.y };
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < m_count && ((union_mask & (1u << m)) != 0u)) {
                    const uint4 bp = s_bp[(m * htiles + kt) * 32 + lane];
                    mma_b16_accum(a, bp, t, acc_a[m], acc_b[m]);
                }
            }
        }

        const bool is_a = (t == 0 && ra >= 0);
        const bool is_b = (t == 1 && rb >= 0);
        const int32_t  r     = is_a ? ra : (is_b ? rb : -1);
        const uint32_t old_m = is_a ? ma : (is_b ? mb : 0u);

        float a_coef = 0.0f, rad = 0.0f, wn = 0.0f;
        if (r >= 0) {
            const float4 m3 = __ldg(meta3 + r);
            a_coef = m3.x;
            rad    = m3.y;
            wn     = m3.z;
        }

        uint32_t new_mask = 0u;
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < m_count && ((union_mask & (1u << m)) != 0u)) {
                const float da = finish_b16_dot(acc_a[m], h_delta[m], cols);
                const float db = finish_b16_dot(acc_b[m], h_delta[m], cols);
                if (r >= 0 && ((old_m & (1u << m)) != 0u)) {
                    const float dm = is_a ? da : db;
                    const float e_prev = __ldg(est + static_cast<size_t>(m) * rows + r);
                    const float e_new  = fmaf(a_coef, dm, e_prev);
                    const float ub = fmaf(rad, hat_n[m], fmaf(wn, err_e[m], e_new));
                    if (ub >= thr[m]) {
                        new_mask |= (1u << m);
                    }
                }
            }
        }
        emit_warp_survivors(r >= 0 && new_mask != 0u, r, new_mask, lane, &hdr->surv4_count, out_rows, out_masks);
    }
}

// Stage 7a: score all final survivors with exact Q6_K dot product -> per-CTA partial best.
template <int MAX_M>
__global__ void __launch_bounds__(256)
ph_verify_stage1_q6k_kernel(
        const block_q6_K * __restrict__ w,
        const float * __restrict__ x,
        const PrunedScratchHeader * __restrict__ hdr,
        const int32_t * __restrict__ surv4_rows,
        const uint32_t * __restrict__ surv4_masks,
        float * __restrict__ part_val,
        int32_t * __restrict__ part_idx,
        int cols,
        int m_count) {
    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int htiles = cols >> 8;
    const uint32_t n_surv = hdr->surv4_count;

    float   best_v[MAX_M];
    int32_t best_r[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        best_v[m] = -CUDART_INF_F;
        best_r[m] = -1;
    }

    const int stride = static_cast<int>(gridDim.x) * 8;
    for (int idx = static_cast<int>(blockIdx.x) * 8 + warp; idx < static_cast<int>(n_surv); idx += stride) {
        const int32_t  r    = surv4_rows[idx];
        const uint32_t mask = surv4_masks[idx];
        float acc[MAX_M];
        exact_q6k_row_dot_warp<MAX_M>(w + static_cast<size_t>(r) * htiles, x, htiles, cols, m_count, mask, lane, acc);
        if (lane == 0) {
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < m_count && ((mask & (1u << m)) != 0u)) {
                    const float v = acc[m];
                    if (v > best_v[m] || (v == best_v[m] && (best_r[m] < 0 || r < best_r[m]))) {
                        best_v[m] = v;
                        best_r[m] = r;
                    }
                }
            }
        }
    }

    __shared__ float   s_v[MAX_M][8];
    __shared__ int32_t s_r[MAX_M][8];
    if (lane == 0) {
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < m_count) {
                s_v[m][warp] = best_v[m];
                s_r[m][warp] = best_r[m];
            }
        }
    }
    __syncthreads();

    if (warp < m_count && lane == 0) {
        float   bv = -CUDART_INF_F;
        int32_t br = -1;
#pragma unroll
        for (int wi = 0; wi < 8; ++wi) {
            const float   v = s_v[warp][wi];
            const int32_t r = s_r[warp][wi];
            if (r >= 0 && (v > bv || (v == bv && (br < 0 || r < br)))) {
                bv = v;
                br = r;
            }
        }
        const int out_i = warp * static_cast<int>(gridDim.x) + static_cast<int>(blockIdx.x);
        part_val[out_i] = bv;
        part_idx[out_i] = br;
    }
}

// Stage 7b: merge per-CTA partial maxima + seed_best -> final argmax[m] (and optional raw maxval).
__global__ void __launch_bounds__(32)
ph_verify_stage2_kernel(
        const PrunedScratchHeader * __restrict__ hdr,
        const float * __restrict__ part_val,
        const int32_t * __restrict__ part_idx,
        int32_t * __restrict__ dst,
        int n_parts,
        int m_count,
        float inv_temp,
        bool output_raw_val) {
    const int m    = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);

    float   bv = (lane == 0) ? hdr->seed_best_val[m] : -CUDART_INF_F;
    int32_t br = (lane == 0) ? hdr->seed_best_row[m] : -1;

    const float   * pv = part_val + m * n_parts;
    const int32_t * pi = part_idx + m * n_parts;
    for (int i = lane; i < n_parts; i += 32) {
        const float   v = pv[i];
        const int32_t r = pi[i];
        if (r >= 0 && (v > bv || (v == bv && (br < 0 || r < br)))) {
            bv = v;
            br = r;
        }
    }
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        const float   ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, br, off);
        if (oi >= 0 && (ov > bv || (ov == bv && (br < 0 || oi < br)))) {
            bv = ov;
            br = oi;
        }
    }
    if (lane == 0) {
        dst[m] = br;
        if (output_raw_val) {
            const float scaled = bv * inv_temp;
            int32_t bits;
            memcpy(&bits, &scaled, sizeof(float));
            dst[m_count + m] = bits;
        }
    }
}

static bool ensure_workspace_locked(int device, int rows, PrunedWorkspace & ws) {
    if (ws.device == device && ws.cap_rows >= rows && ws.hdr != nullptr) {
        return true;
    }
    free_workspace_locked(ws);
    ggml_cuda_set_device(device);
    const size_t v = static_cast<size_t>(rows);
    auto alloc_ok = [&](void ** p, size_t bytes) -> bool {
        if (cudaMalloc(p, bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        return true;
    };
    ws.device = device;
    if (!alloc_ok((void **) &ws.hdr,         sizeof(PrunedScratchHeader)) ||
        !alloc_ok((void **) &ws.est,         static_cast<size_t>(PH_MAX_M) * v * sizeof(float)) ||
        !alloc_ok((void **) &ws.surv3_rows,  v * sizeof(int32_t)) ||
        !alloc_ok((void **) &ws.surv4_rows,  v * sizeof(int32_t)) ||
        !alloc_ok((void **) &ws.surv3_masks, v * sizeof(uint32_t)) ||
        !alloc_ok((void **) &ws.surv4_masks, v * sizeof(uint32_t)) ||
        !alloc_ok((void **) &ws.part_val,    static_cast<size_t>(PH_MAX_M) * PH_MAX_CTAS * sizeof(float)) ||
        !alloc_ok((void **) &ws.part_idx,    static_cast<size_t>(PH_MAX_M) * PH_MAX_CTAS * sizeof(int32_t))) {
        free_workspace_locked(ws);
        return false;
    }
    ws.cap_rows = rows;
    return true;
}

static const PrunedIndex * find_or_build_index(
        int device, const void * w_ptr, int cols, int rows, uint64_t w_epoch,
        cudaStream_t stream, bool is_capturing) {
    std::lock_guard<std::mutex> lk(g_ph_mu);
    for (const auto & e : g_ph_indices) {
        if (e.device == device && e.w_ptr == w_ptr && e.cols == cols && e.rows == rows && e.w_epoch == w_epoch) {
            return &e;
        }
    }
    if (is_capturing) {
        return nullptr; // never run index build kernels inside CUDA graph capture
    }
    // Evict stale weight-epoch entries for this device before allocating a new index.
    for (auto it = g_ph_indices.begin(); it != g_ph_indices.end(); ) {
        if (it->device == device && it->w_epoch != w_epoch) {
            free_index_locked(*it);
            it = g_ph_indices.erase(it);
        } else {
            ++it;
        }
    }

    ggml_cuda_set_device(device);
    const size_t htiles      = static_cast<size_t>(cols >> 8);
    const size_t n_row_tiles = static_cast<size_t>((rows + 15) >> 4);
    const size_t v           = static_cast<size_t>(rows);

    // Require >= 512 MiB VRAM headroom after index allocation so we never OOM.
    const size_t need_bytes =
        static_cast<size_t>(cols) * sizeof(float) +
        n_row_tiles * htiles * 384 * sizeof(uint32_t) +
        v * htiles * 4 * sizeof(uint2) +
        v * (sizeof(float4) + sizeof(uint32_t) + sizeof(float4));
    size_t free_mem = 0, total_mem = 0;
    if (cudaMemGetInfo(&free_mem, &total_mem) != cudaSuccess || free_mem < need_bytes + (512ull << 20)) {
        (void) cudaGetLastError();
        return nullptr;
    }

    PrunedIndex idx{};
    idx.device  = device;
    idx.w_ptr   = w_ptr;
    idx.cols    = cols;
    idx.rows    = rows;
    idx.w_epoch = w_epoch;

    auto alloc_ok = [&](void ** p, size_t bytes) -> bool {
        if (cudaMalloc(p, bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        return true;
    };
    if (!alloc_ok((void **) &idx.mu,       static_cast<size_t>(cols) * sizeof(float)) ||
        !alloc_ok((void **) &idx.plane012, n_row_tiles * htiles * 384 * sizeof(uint32_t)) ||
        !alloc_ok((void **) &idx.plane3,   v * htiles * 4 * sizeof(uint2)) ||
        !alloc_ok((void **) &idx.meta012,  v * sizeof(float4)) ||
        !alloc_ok((void **) &idx.r3_w,     v * sizeof(uint32_t)) ||
        !alloc_ok((void **) &idx.meta3,    v * sizeof(float4))) {
        free_index_locked(idx);
        return nullptr;
    }

    ph_compute_mu_q6k_kernel<<<dim3(static_cast<unsigned>(htiles)), dim3(256), 0, stream>>>(
        static_cast<const block_q6_K *>(w_ptr), idx.mu, rows, cols);
    ph_build_index_q6k_kernel<<<dim3(static_cast<unsigned>(n_row_tiles)), dim3(128), 0, stream>>>(
        static_cast<const block_q6_K *>(w_ptr), idx.mu,
        idx.plane012, idx.plane3, idx.meta012, idx.r3_w, idx.meta3,
        rows, cols);
    if (cudaGetLastError() != cudaSuccess) {
        free_index_locked(idx);
        return nullptr;
    }

    g_ph_indices.push_back(idx);
    return &g_ph_indices.back();
}

template <int MAX_M>
static void launch_pruned_head_typed(
        const PrunedIndex & idx,
        const PrunedWorkspace & ws,
        const block_q6_K * w,
        const float * x,
        int32_t * dst,
        int m_count,
        int sm_count,
        float inv_temp,
        bool output_raw_val,
        cudaStream_t stream) {
    const int rows   = idx.rows;
    const int cols   = idx.cols;
    const int htiles = cols >> 8;
    const size_t bp_smem = static_cast<size_t>(m_count) * static_cast<size_t>(htiles) * 32 * sizeof(uint4);

    // 1. Query prep (16-bitplane decomposition + norms + mu·h)
    ph_prep_query_kernel<<<dim3(static_cast<unsigned>(m_count)), dim3(256), 0, stream>>>(
        x, idx.mu, m_count, cols, ws.hdr);

    // 2. Pass 1: coalesced 3-bitplane plane012 via b1 XOR-POPC tensor cores
    const int n_p1_ctas = std::min(PH_MAX_CTAS, std::max(sm_count * 2, 64));
    ph_pass1_plane012_b1_kernel<MAX_M><<<dim3(static_cast<unsigned>(n_p1_ctas)), dim3(256), bp_smem, stream>>>(
        reinterpret_cast<const uint4 *>(idx.plane012), idx.meta012, ws.hdr, ws.est, rows, cols, m_count);

    // 3. Seed top-16 exact Q6_K rows in parallel (16 warps) -> tight threshold
    ph_seed_exact_q6k_kernel<<<dim3(static_cast<unsigned>(m_count)), dim3(512), 0, stream>>>(
        w, x, ws.hdr, cols, n_p1_ctas);

    // 4. Filter all V rows with tight 3-bitplane Cauchy-Schwarz bound -> surv3
    const int n_flt_ctas = std::min(PH_MAX_CTAS, (rows + 255) / 256);
    ph_filter_plane3_kernel<MAX_M><<<dim3(static_cast<unsigned>(n_flt_ctas)), dim3(256), 0, stream>>>(
        idx.r3_w, ws.est, ws.hdr, ws.surv3_rows, ws.surv3_masks, rows, m_count);

    // 5. Refine surv3 with plane 3 -> surv4
    const int n_ref_ctas = std::min(PH_MAX_CTAS, std::max(sm_count * 2, 64));
    ph_refine_plane3_b1_kernel<MAX_M><<<dim3(static_cast<unsigned>(n_ref_ctas)), dim3(256), bp_smem, stream>>>(
        idx.plane3, idx.meta3, ws.hdr, ws.est,
        ws.surv3_rows, ws.surv3_masks, ws.surv4_rows, ws.surv4_masks, rows, cols, m_count);

    // 6. Exact Q6_K verify on surv4 + final argmax reduction
    const int n_ver_ctas = std::min(PH_MAX_CTAS, std::max(sm_count, 64));
    ph_verify_stage1_q6k_kernel<MAX_M><<<dim3(static_cast<unsigned>(n_ver_ctas)), dim3(256), 0, stream>>>(
        w, x, ws.hdr, ws.surv4_rows, ws.surv4_masks, ws.part_val, ws.part_idx, cols, m_count);
    ph_verify_stage2_kernel<<<dim3(static_cast<unsigned>(m_count)), dim3(32), 0, stream>>>(
        ws.hdr, ws.part_val, ws.part_idx, dst, n_ver_ctas, m_count, inv_temp, output_raw_val);
}

} // namespace

bool ggml_cuda_op_pruned_head_q6k_argmax(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * w,
        const ggml_tensor * x,
        ggml_tensor * am) {
    static const bool enabled = [] {
        const char * e = std::getenv("GGML_CUDA_PRUNED_HEAD");
        return e == nullptr || std::atoi(e) != 0;
    }();
    if (!enabled || !w || !x || !am) {
        return false;
    }
    const auto & dev_info = ggml_cuda_info().devices[ctx.device];
    if (!GGML_CUDA_CC_IS_NVIDIA(dev_info.cc) || dev_info.cc < GGML_CUDA_CC_AMPERE ||
            dev_info.cc >= 1000 || dev_info.warp_size != 32) {
        return false;
    }
    if (ctx.curr_stream_no != 0 || ctx.has_concurrent_events) {
        return false;
    }
    if (w->type != GGML_TYPE_Q6_K || x->type != GGML_TYPE_F32 || am->type != GGML_TYPE_I32 ||
            !ggml_is_contiguous(w) || !ggml_is_contiguous(x) || !ggml_is_contiguous(am) ||
            w->ne[2] != 1 || w->ne[3] != 1 || x->ne[2] != 1 || x->ne[3] != 1) {
        return false;
    }
    const int64_t cols    = w->ne[0];
    const int64_t rows    = w->ne[1];
    const int64_t m_count = x->ne[1];
    if (x->ne[0] != cols || cols < 256 || cols > PH_MAX_K_TILES * 256 || (cols % 256) != 0 ||
            rows < 32768 || m_count < 1 || m_count > PH_MAX_M) {
        return false;
    }
    const size_t bp_smem_chk = static_cast<size_t>(m_count) * static_cast<size_t>(cols >> 8) * 32 * sizeof(uint4);
    if (bp_smem_chk > 48u * 1024u) {
        return false;
    }
    if (!ggml_cuda_tensor_is_immutable_weights(w)) {
        return false;
    }

    float temp = 0.0f;
    uint32_t seed_lo = 0, seed_hi = 0;
    int32_t K_param = 0;
    memcpy(&temp,    &am->op_params[0], sizeof(float));
    memcpy(&seed_lo, &am->op_params[1], sizeof(uint32_t));
    memcpy(&seed_hi, &am->op_params[2], sizeof(uint32_t));
    memcpy(&K_param, &am->op_params[3], sizeof(int32_t));
    const uint64_t seed = (static_cast<uint64_t>(seed_hi) << 32) | seed_lo;
    const bool output_raw_val = (K_param < 0);
    const int32_t K = output_raw_val ? -K_param : (K_param > 0 ? K_param : 1);
    const bool output_logprob = !output_raw_val && ggml_nelements(am) >= 2 * m_count;
    if (K != 1 || seed != 0 || output_logprob || temp < 0.0f) {
        return false;
    }
    const float inv_temp = (temp > 0.0f) ? (1.0f / temp) : 1.0f;

    cudaStream_t stream = ctx.stream();
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const bool is_capturing = (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
                               cap_status != cudaStreamCaptureStatusNone);

    const uint64_t w_epoch = ggml_cuda_weight_buffer_epoch().load(std::memory_order_relaxed);
    const PrunedIndex * idx = find_or_build_index(
        ctx.device, w->data, static_cast<int>(cols), static_cast<int>(rows), w_epoch, stream, is_capturing);
    if (idx == nullptr) {
        return false;
    }

    PrunedWorkspace ws_copy{};
    {
        std::lock_guard<std::mutex> lk(g_ph_mu);
        if (is_capturing && (g_ph_ws[ctx.device].device != ctx.device || g_ph_ws[ctx.device].cap_rows < rows)) {
            return false;
        }
        if (!ensure_workspace_locked(ctx.device, static_cast<int>(rows), g_ph_ws[ctx.device])) {
            return false;
        }
        ws_copy = g_ph_ws[ctx.device];
    }

    const block_q6_K * w_d   = static_cast<const block_q6_K *>(w->data);
    const float      * x_d   = static_cast<const float *>(x->data);
    int32_t          * dst_d = static_cast<int32_t *>(am->data);

    if (m_count == 1) {
        launch_pruned_head_typed<1>(*idx, ws_copy, w_d, x_d, dst_d, 1, dev_info.nsm, inv_temp, output_raw_val, stream);
    } else if (m_count <= 4) {
        launch_pruned_head_typed<4>(*idx, ws_copy, w_d, x_d, dst_d, static_cast<int>(m_count), dev_info.nsm, inv_temp, output_raw_val, stream);
    } else {
        launch_pruned_head_typed<8>(*idx, ws_copy, w_d, x_d, dst_d, static_cast<int>(m_count), dev_info.nsm, inv_temp, output_raw_val, stream);
    }
    return true;
}

void ggml_cuda_pruned_head_free_device(int device) {
    std::lock_guard<std::mutex> lk(g_ph_mu);
    for (auto it = g_ph_indices.begin(); it != g_ph_indices.end(); ) {
        if (it->device == device) {
            free_index_locked(*it);
            it = g_ph_indices.erase(it);
        } else {
            ++it;
        }
    }
    if (device >= 0 && device < GGML_CUDA_MAX_DEVICES) {
        free_workspace_locked(g_ph_ws[device]);
    }
}

#endif
