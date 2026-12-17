#include "qsa-attn-q8.cuh"
#include "ggml-cuda/common.cuh"
#include "ggml-impl.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

namespace {

constexpr int QSA_Q8_D         = 256;
constexpr int QSA_Q8_NBLOCKS   = QSA_Q8_D / QK8_0; // 8
constexpr int QSA_Q8_GQA       = 8;
constexpr int QSA_Q8_CHUNK_K   = 32;
constexpr int QSA_Q8_STRIDE_H  = 264; // +8 halfs padding (528B = 33*16B) for 16B alignment & low bank conflicts
constexpr int QSA_Q8_P_STRIDE  = 40;  // +8 halfs padding (80B = 5*16B) for 16B alignment
constexpr int QSA_Q8_MAX_TILES = 64;  // max T * n_head_kv (8 * 8 = 64)
constexpr int QSA_Q8_WS_STRIDE = 2 + QSA_Q8_D; // [m_max, l_sum, o[0..255]]
constexpr float QSA_Q8_LOG2E   = 1.4426950408889634f;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
static __device__ __forceinline__ uint32_t qsa_smem_u32(const void * ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

static __device__ __forceinline__ void qsa_ldmatrix_x2(uint32_t & r0, uint32_t & r1, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0, %1}, [%2];"
        : "=r"(r0), "=r"(r1) : "r"(addr));
}

static __device__ __forceinline__ void qsa_ldmatrix_x4(uint32_t & r0, uint32_t & r1, uint32_t & r2, uint32_t & r3, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

static __device__ __forceinline__ void qsa_ldmatrix_x4_trans(uint32_t & r0, uint32_t & r1, uint32_t & r2, uint32_t & r3, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

static __device__ __forceinline__ void qsa_mma_half(float & c0, float & c1, uint32_t a0, uint32_t a2, uint32_t b0, uint32_t b1) {
    float c2 = 0.0f, c3 = 0.0f;
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(0U), "r"(a2), "r"(0U), "r"(b0), "r"(b1));
}
#endif

static __device__ __forceinline__ void qsa_q8_dequant_kv_to_smem(
        const char * __restrict__ K_h,
        const int64_t nb_k1,
        const char * __restrict__ V_h,
        const int64_t nb_v1,
        const int * __restrict__ live_j,
        const int n_live,
        __half (* __restrict__ s_k)[QSA_Q8_STRIDE_H],
        __half (* __restrict__ s_v)[QSA_Q8_STRIDE_H],
        uint32_t (* __restrict__ s_q8_raw_k)[68],
        uint32_t (* __restrict__ s_q8_raw_v)[68],
        const int warp,
        const int lane) {
    constexpr uint32_t k1152_raw = 0x64806480U; // (1152.0h, 1152.0h)
    const __half2 k1152 = *reinterpret_cast<const __half2 *>(&k1152_raw);
    auto cvt_i8x2_scaled = [&](uint16_t u, __half2 d2) -> uint32_t {
        const uint32_t ux = (uint32_t) u ^ 0x8080U;
        const uint32_t p  = 0x64006400U | (ux & 0x00FFU) | ((ux & 0xFF00U) << 8);
        const __half2  h  = __hmul2(__hsub2(*reinterpret_cast<const __half2 *>(&p), k1152), d2);
        return *reinterpret_cast<const uint32_t *>(&h);
    };

    const int blk = lane >> 2; // 0..7
    const int sub = lane & 3;  // 0..3 -> 8 elements per lane
    const bool aligned_k = ((((uintptr_t) K_h) & 15U) == 0U) && ((nb_k1 & 15) == 0);
    const bool aligned_v = ((((uintptr_t) V_h) & 15U) == 0U) && ((nb_v1 & 15) == 0);
    for (int ki = warp; ki < QSA_Q8_CHUNK_K; ki += 4) {
        if (ki < n_live) {
            const int64_t j = (int64_t) live_j[ki];
            const char * k_ptr = K_h + j * nb_k1;
            const char * v_ptr = V_h + j * nb_v1;
            const block_q8_0 * bpk;
            const block_q8_0 * bpv;
            if (aligned_k && aligned_v) {
                // Issue both K and V 128-bit coalesced loads back-to-back so both DRAM/L2
                // transfers overlap in flight before decoding into s_k and s_v!
                if (lane < 17) {
                    const uint4 vk = reinterpret_cast<const uint4 *>(k_ptr)[lane];
                    const uint4 vv = reinterpret_cast<const uint4 *>(v_ptr)[lane];
                    reinterpret_cast<uint4 *>(s_q8_raw_k[warp])[lane] = vk;
                    reinterpret_cast<uint4 *>(s_q8_raw_v[warp])[lane] = vv;
                }
                __syncwarp();
                bpk = reinterpret_cast<const block_q8_0 *>(s_q8_raw_k[warp]) + blk;
                bpv = reinterpret_cast<const block_q8_0 *>(s_q8_raw_v[warp]) + blk;
            } else {
                bpk = reinterpret_cast<const block_q8_0 *>(k_ptr) + blk;
                bpv = reinterpret_cast<const block_q8_0 *>(v_ptr) + blk;
            }
            {
                const __half2 d2 = __half2half2(bpk->d);
                const uint16_t * q16 = reinterpret_cast<const uint16_t *>(bpk->qs + sub * 8);
                uint4 out;
                out.x = cvt_i8x2_scaled(q16[0], d2);
                out.y = cvt_i8x2_scaled(q16[1], d2);
                out.z = cvt_i8x2_scaled(q16[2], d2);
                out.w = cvt_i8x2_scaled(q16[3], d2);
                *reinterpret_cast<uint4 *>(&s_k[ki][blk * 32 + sub * 8]) = out;
            }
            {
                const __half2 d2 = __half2half2(bpv->d);
                const uint16_t * q16 = reinterpret_cast<const uint16_t *>(bpv->qs + sub * 8);
                uint4 out;
                out.x = cvt_i8x2_scaled(q16[0], d2);
                out.y = cvt_i8x2_scaled(q16[1], d2);
                out.z = cvt_i8x2_scaled(q16[2], d2);
                out.w = cvt_i8x2_scaled(q16[3], d2);
                *reinterpret_cast<uint4 *>(&s_v[ki][blk * 32 + sub * 8]) = out;
            }
        } else {
            *reinterpret_cast<uint4 *>(&s_v[ki][blk * 32 + sub * 8]) = make_uint4(0U, 0U, 0U, 0U);
        }
    }
}

// Ampere (sm_80..86) Tensor-Core MMA QSA Q8_0 Attention kernel (D=256, GQA=8, K=Q8_0, V=Q8_0):
// - Cyclic split-K distributes live prefix/sparse keys evenly across all splits.
// - Zero-barrier empty-chunk skipping when all 32 keys in a chunk are masked (-inf).
// - Overlapped K+V Q8_0 loads into separate s_k / s_v tiles (hides V DRAM latency behind K + QK MMA).
// - ldmatrix.x4 for K and ldmatrix.x4.trans for V (eliminates scalar LDS.U16).
// - Single-pass FP16 Q (11-bit mantissa >> 8-bit Q8_0 K) cuts QK MMAs 2x and halves register pressure.
static __global__ __launch_bounds__(128, 2) void qsa_attn_q8_d256_mma_kernel(
        const float * __restrict__ Q_ptr,
        const char  * __restrict__ K_ptr,
        const char  * __restrict__ V_ptr,
        const half  * __restrict__ mask_ptr,
        float       * __restrict__ dst_ptr,
        float       * __restrict__ ws_ptr,
        unsigned int * __restrict__ done_ptr,
        const int n_q,
        const int n_kv,
        const int n_head_kv,
        const int n_splits,
        const int64_t s_q1,
        const int64_t s_q2,
        const int64_t nb_k1,
        const int64_t nb_k2,
        const int64_t nb_v1,
        const int64_t nb_v2,
        const int64_t s_m1,
        const float scale_log2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    const int lane  = threadIdx.x; // 0..31
    const int warp  = threadIdx.y; // 0..3
    const int gid   = lane >> 2;   // 0..7
    const int gth   = lane & 3;    // 0..3
    const int tile  = (int) blockIdx.x;
    const int split = (int) blockIdx.y;

    const int hkv = tile / n_q;
    const int t   = tile - hkv * n_q;

    __shared__ alignas(16) __half   s_q[QSA_Q8_GQA][QSA_Q8_STRIDE_H];
    __shared__ alignas(16) __half   s_k[QSA_Q8_CHUNK_K][QSA_Q8_STRIDE_H];
    __shared__ alignas(16) __half   s_v[QSA_Q8_CHUNK_K][QSA_Q8_STRIDE_H];
    __shared__ alignas(16) uint32_t s_q8_raw_k[4][68];
    __shared__ alignas(16) uint32_t s_q8_raw_v[4][68];
    __shared__ alignas(16) float    s_s[QSA_Q8_GQA][36];
    __shared__ alignas(16) __half   s_p[QSA_Q8_GQA][QSA_Q8_P_STRIDE];
    __shared__ float s_alpha[QSA_Q8_GQA];
    __shared__ float s_m_out[QSA_Q8_GQA];
    __shared__ float s_l_out[QSA_Q8_GQA];
    __shared__ int   s_live_j[QSA_Q8_CHUNK_K];
    __shared__ float s_live_m[QSA_Q8_CHUNK_K];
    __shared__ int   s_n_live;

    const half * mask_row = mask_ptr + (int64_t) t * s_m1;
    const int chunk_stride = n_splits * QSA_Q8_CHUNK_K;
    const bool mask_aligned_16 = (((uintptr_t) mask_row & 15U) == 0U);

    // 0) Fast empty-split probe BEFORE loading Q into s_q (crucial when n_kv is padded to 2048):
    // Find first live chunk for this split; if none, skip Q load & MMA completely!
    int first_live_j0 = n_kv;
    for (int j0 = split * QSA_Q8_CHUNK_K; j0 < n_kv; j0 += chunk_stride) {
        if (mask_aligned_16 && j0 + 32 <= n_kv) {
            const uint32_t m_bits = *reinterpret_cast<const uint32_t *>(mask_row + j0 + (lane & 15) * 2);
            if (__all_sync(0xffffffffU, m_bits == 0xFC00FC00U)) {
                continue;
            }
        }
        const int j = j0 + lane;
        const bool live = (j < n_kv) && isfinite(__half2float(mask_row[j]));
        if (__ballot_sync(0xffffffffU, live) != 0U) {
            first_live_j0 = j0;
            break;
        }
    }

    // Fast empty-split early exit BEFORE loading Q into s_q or touching o_reg/barriers!
    if (first_live_j0 >= n_kv) {
        if (n_splits == 1) {
            const int n_head_q = n_head_kv * QSA_Q8_GQA;
            for (int row = warp; row < QSA_Q8_GQA; row += 4) {
                const int hq = hkv * QSA_Q8_GQA + row;
                float * dst_row = dst_ptr + ((int64_t) t * n_head_q + hq) * QSA_Q8_D;
#pragma unroll
                for (int b = 0; b < QSA_Q8_NBLOCKS; ++b) {
                    dst_row[b * 32 + lane] = 0.0f;
                }
            }
        } else if (warp == 0 && lane < QSA_Q8_GQA) {
            const int64_t ws_sp_base = ((int64_t) tile * n_splits + split) * QSA_Q8_GQA * QSA_Q8_WS_STRIDE;
            float * ws_row = ws_ptr + ws_sp_base + (int64_t) lane * QSA_Q8_WS_STRIDE;
            ws_row[0] = -INFINITY;
            ws_row[1] = 0.0f;
        }
        return;
    }

    // Running softmax state in log2 domain (each warp owns 2 rows: warp*2, warp*2+1).
    float m_run[2] = { -INFINITY, -INFINITY };
    float l_run[2] = { 0.0f, 0.0f };

    // Running output O accumulator: each warp owns 64 output dims (8 tiles of n=8).
    float o_reg[8][2];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        o_reg[nt][0] = 0.0f;
        o_reg[nt][1] = 0.0f;
    }

    {
        // 1) Load all 8 GQA query heads for (hkv, t) into s_q (FP16).
        for (int row = warp; row < QSA_Q8_GQA; row += 4) {
            const int hq = hkv * QSA_Q8_GQA + row;
            const float * q_row = Q_ptr + (int64_t) hq * s_q2 + (int64_t) t * s_q1;
#pragma unroll
            for (int b = 0; b < QSA_Q8_NBLOCKS; ++b) {
                s_q[row][b * 32 + lane] = __float2half_rn(q_row[b * 32 + lane]);
            }
        }
        __syncthreads();

        // Load Q fragments via ldmatrix.x2 into registers.
        uint32_t qa[16][2];
        const int q_ld_row = lane & 7;
        const int q_ld_sub = ((lane >> 3) & 1) * 8;
#pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
            qsa_ldmatrix_x2(qa[ks][0], qa[ks][1], qsa_smem_u32(&s_q[q_ld_row][ks * 16 + q_ld_sub]));
        }

        const char * K_h = K_ptr + (int64_t) hkv * nb_k2;
        const char * V_h = V_ptr + (int64_t) hkv * nb_v2;

        for (int j0 = first_live_j0; j0 < n_kv; j0 += chunk_stride) {
            if (j0 > first_live_j0 && mask_aligned_16 && j0 + 32 <= n_kv) {
                const uint32_t m_bits = *reinterpret_cast<const uint32_t *>(mask_row + j0 + (lane & 15) * 2);
                if (__all_sync(0xffffffffU, m_bits == 0xFC00FC00U)) {
                    continue;
                }
            }
            const int j = j0 + lane;
            float mf = -INFINITY;
            bool live = false;
            if (j < n_kv) {
                mf = __half2float(mask_row[j]);
                live = isfinite(mf);
            }
            const uint32_t ballot = __ballot_sync(0xffffffffU, live);
            if (ballot == 0U) {
                continue;
            }
            if (warp == 0) {
                if (live) {
                    const int pos = __popc(ballot & ((1U << lane) - 1U));
                    s_live_j[pos] = j;
                    s_live_m[pos] = mf * QSA_Q8_LOG2E;
                }
                if (lane == 0) {
                    s_n_live = __popc(ballot);
                }
            }
            __syncthreads();
            const int n_live = s_n_live;

            // 2) Dequantize live K and V rows together into s_k and s_v (overlapped DRAM/L2 loads).
            qsa_q8_dequant_kv_to_smem(K_h, nb_k1, V_h, nb_v1, s_live_j, n_live, s_k, s_v, s_q8_raw_k, s_q8_raw_v, warp, lane);
            __syncthreads();

            // 3) S = Q K^T via ldmatrix.x4 + mma.m16n8k16 (each warp computes 8 keys: k0 = warp*8..+7).
            const int k0 = warp * 8;
            float c0 = 0.0f, c1 = 0.0f;
            if (k0 < n_live) {
                const int k_ld_row = k0 + (lane & 7);
                const int k_ld_sub = (lane >> 3) * 8;
#pragma unroll
                for (int ks = 0; ks < 16; ks += 2) {
                    uint32_t b0, b1, b2, b3;
                    qsa_ldmatrix_x4(b0, b1, b2, b3, qsa_smem_u32(&s_k[k_ld_row][ks * 16 + k_ld_sub]));
                    qsa_mma_half(c0, c1, qa[ks][0],     qa[ks][1],     b0, b1);
                    qsa_mma_half(c0, c1, qa[ks + 1][0], qa[ks + 1][1], b2, b3);
                }
            }
            const int key0 = k0 + 2 * gth;
            const int key1 = key0 + 1;
            s_s[gid][key0] = (key0 < n_live) ? (c0 * scale_log2 + s_live_m[key0]) : -INFINITY;
            s_s[gid][key1] = (key1 < n_live) ? (c1 * scale_log2 + s_live_m[key1]) : -INFINITY;
            __syncthreads();

            // 4) Online softmax in log2 domain across 8 rows (each warp owns 2 rows).
#pragma unroll
            for (int ri = 0; ri < 2; ++ri) {
                const int row = warp * 2 + ri;
                const float sv = s_s[row][lane];
                const float m_blk = warp_reduce_max(sv);
                const float m_new = fmaxf(m_run[ri], m_blk);
                const float alpha = (m_run[ri] > -1e20f && m_new > -1e20f) ? exp2f(m_run[ri] - m_new) : 0.0f;
                const float pv = (sv > -1e20f && m_new > -1e20f) ? exp2f(sv - m_new) : 0.0f;
                const float l_blk = warp_reduce_sum(pv);
                l_run[ri] = l_run[ri] * alpha + l_blk;
                m_run[ri] = m_new;
                s_p[row][lane] = __float2half_rn(pv);
                if (lane == 0) {
                    s_alpha[row] = alpha;
                }
            }
            __syncthreads();

            // 5) Rescale running O and compute O += P V via ldmatrix.x4.trans (s_v already ready in SMEM!).
            const float a_row = s_alpha[gid];
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                o_reg[nt][0] *= a_row;
                o_reg[nt][1] *= a_row;
            }

            uint32_t p0_a0, p0_a2, p1_a0, p1_a2;
            qsa_ldmatrix_x4(p0_a0, p0_a2, p1_a0, p1_a2, qsa_smem_u32(&s_p[lane & 7][(lane >> 3) * 8]));

            const int d0 = warp * 64;
            const int v_k_row = lane & 15;
            const int v_d_sub = (lane >> 4) * 8;
#pragma unroll
            for (int nt = 0; nt < 8; nt += 2) {
                uint32_t b0, b1, b2, b3;
                qsa_ldmatrix_x4_trans(b0, b1, b2, b3, qsa_smem_u32(&s_v[v_k_row][d0 + nt * 8 + v_d_sub]));
                qsa_mma_half(o_reg[nt + 0][0], o_reg[nt + 0][1], p0_a0, p0_a2, b0, b1);
                qsa_mma_half(o_reg[nt + 1][0], o_reg[nt + 1][1], p0_a0, p0_a2, b2, b3);
                if (n_live > 16) {
                    qsa_ldmatrix_x4_trans(b0, b1, b2, b3, qsa_smem_u32(&s_v[16 + v_k_row][d0 + nt * 8 + v_d_sub]));
                    qsa_mma_half(o_reg[nt + 0][0], o_reg[nt + 0][1], p1_a0, p1_a2, b0, b1);
                    qsa_mma_half(o_reg[nt + 1][0], o_reg[nt + 1][1], p1_a0, p1_a2, b2, b3);
                }
            }
            __syncthreads();
        }
    }

    // Broadcast m_run / l_run to all warps.
    if (lane == 0) {
        s_m_out[warp * 2 + 0] = m_run[0];
        s_l_out[warp * 2 + 0] = l_run[0];
        s_m_out[warp * 2 + 1] = m_run[1];
        s_l_out[warp * 2 + 1] = l_run[1];
    }
    __syncthreads();

    const int n_head_q = n_head_kv * QSA_Q8_GQA;
    const int d0 = warp * 64;

    if (n_splits == 1) {
        const float l_val = s_l_out[gid];
        const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
        const int hq = hkv * QSA_Q8_GQA + gid;
        float * dst_row = dst_ptr + ((int64_t) t * n_head_q + hq) * QSA_Q8_D;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int d_out = d0 + nt * 8 + 2 * gth;
            dst_row[d_out + 0] = o_reg[nt][0] * inv_l;
            dst_row[d_out + 1] = o_reg[nt][1] * inv_l;
        }
        return;
    }

    // Multi-split: write partial (m, l, o) to workspace and exit (dedicated 64-CTA merge kernel combines!).
    const int64_t ws_sp_base = ((int64_t) tile * n_splits + split) * QSA_Q8_GQA * QSA_Q8_WS_STRIDE;
    float * ws_row = ws_ptr + ws_sp_base + (int64_t) gid * QSA_Q8_WS_STRIDE;
    if (warp == 0 && gth == 0) {
        ws_row[0] = s_m_out[gid];
        ws_row[1] = s_l_out[gid];
    }
    if (s_l_out[gid] > 0.0f) {
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int d_out = d0 + nt * 8 + 2 * gth;
            ws_row[2 + d_out + 0] = o_reg[nt][0];
            ws_row[2 + d_out + 1] = o_reg[nt][1];
        }
    }
#else
    GGML_UNUSED_VARS(Q_ptr, K_ptr, V_ptr, mask_ptr, dst_ptr, ws_ptr, done_ptr,
        n_q, n_kv, n_head_kv, n_splits, s_q1, s_q2, nb_k1, nb_k2, nb_v1, nb_v2, s_m1, scale_log2);
    NO_DEVICE_CODE;
#endif
}

// Dedicated 64-CTA (n_tiles * 8) parallel split-K merge kernel: 1 CTA per (token, head_q), 256 threads = 1 dim/thread.
// Eliminates __threadfence(), atomicAdd serialization, and 8-CTA serial combine bottleneck!
static __global__ __launch_bounds__(256) void qsa_attn_q8_d256_merge_kernel(
        const float * __restrict__ ws_ptr,
        float       * __restrict__ dst_ptr,
        const int n_q,
        const int n_head_kv,
        const int n_splits) {
    const int block = (int) blockIdx.x;
    const int tile  = block / QSA_Q8_GQA;
    const int row   = block - tile * QSA_Q8_GQA;
    const int d     = (int) threadIdx.x; // 0..255
    const int hkv   = tile / n_q;
    const int t     = tile - hkv * n_q;
    const int n_head_q = n_head_kv * QSA_Q8_GQA;
    const int hq    = hkv * QSA_Q8_GQA + row;

    const int64_t ws_tile_base = (int64_t) tile * n_splits * QSA_Q8_GQA * QSA_Q8_WS_STRIDE;

    __shared__ float s_m[24];
    __shared__ float s_l[24];
    __shared__ float s_m_glob;
    if (d < n_splits) {
        const float * wr = ws_ptr + ws_tile_base + ((int64_t) d * QSA_Q8_GQA + row) * QSA_Q8_WS_STRIDE;
        s_m[d] = wr[0];
        s_l[d] = wr[1];
    }
    __syncthreads();
    if (d == 0) {
        float mg = -INFINITY;
        for (int sp = 0; sp < n_splits; ++sp) {
            mg = fmaxf(mg, s_m[sp]);
        }
        s_m_glob = mg;
    }
    __syncthreads();

    const float m_glob = s_m_glob;
    float l_glob = 0.0f;
    float out_v  = 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
        const float ls = s_l[sp];
        const float ms = s_m[sp];
        if (ls > 0.0f && ms > -1e20f) {
            const float w_sp = exp2f(ms - m_glob);
            l_glob += ls * w_sp;
            const float * wr = ws_ptr + ws_tile_base + ((int64_t) sp * QSA_Q8_GQA + row) * QSA_Q8_WS_STRIDE;
            out_v = fmaf(wr[2 + d], w_sp, out_v);
        }
    }
    const float inv_l = (l_glob > 0.0f) ? (1.0f / l_glob) : 0.0f;
    dst_ptr[((int64_t) t * n_head_q + hq) * QSA_Q8_D + d] = out_v * inv_l;
}

} // namespace

bool ggml_cuda_qsa_attn_q8_d256(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (cc < GGML_CUDA_CC_AMPERE || cc >= 900) {
        return false;
    }
    static const bool enabled = [] {
        const char * e = getenv("GGML_CUDA_QSA_Q8_ATTN");
        return e == nullptr || std::atoi(e) != 0;
    }();
    if (!enabled) {
        return false;
    }

    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * V     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];
    if (!Q || !K || !V || !mask || sinks != nullptr) {
        return false;
    }
    if (Q->type != GGML_TYPE_F32 || K->type != GGML_TYPE_Q8_0 || V->type != GGML_TYPE_Q8_0 ||
            mask->type != GGML_TYPE_F16 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (Q->ne[0] != QSA_Q8_D || K->ne[0] != QSA_Q8_D || V->ne[0] != QSA_Q8_D || dst->ne[0] != QSA_Q8_D) {
        return false;
    }
    const int64_t n_q       = Q->ne[1];
    const int64_t n_head_q  = Q->ne[2];
    const int64_t n_kv      = K->ne[1];
    const int64_t n_head_kv = K->ne[2];
    if (n_q < 1 || n_q > 8 || Q->ne[3] != 1 || K->ne[3] != 1 || V->ne[3] != 1 ||
            V->ne[1] != n_kv || V->ne[2] != n_head_kv ||
            n_head_q != n_head_kv * QSA_Q8_GQA ||
            mask->ne[0] < n_kv || mask->ne[1] < n_q || mask->ne[2] != 1 || mask->ne[3] != 1 ||
            Q->nb[0] != sizeof(float) || mask->nb[0] != sizeof(half) ||
            K->nb[0] != sizeof(block_q8_0) || V->nb[0] != sizeof(block_q8_0) ||
            !ggml_is_contiguous(dst) || dst->ne[1] != n_head_q || dst->ne[2] != n_q || dst->ne[3] != 1) {
        return false;
    }

    float scale = 1.0f, max_bias = 0.0f, logit_softcap = 0.0f;
    memcpy(&scale,         (const float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f) {
        return false;
    }

    const int n_tiles = (int) (n_q * n_head_kv);
    if (n_tiles > QSA_Q8_MAX_TILES) {
        return false;
    }

    static const int env_t1_ctas = [] {
        const char * e = getenv("GGML_CUDA_QSA_Q8_CTAS");
        return (e && std::atoi(e) > 0) ? std::atoi(e) : 0;
    }();
    const int target_ctas = (n_q == 1) ? (env_t1_ctas > 0 ? env_t1_ctas : 32) : 128;
    const int max_useful_splits = std::max(1, (int) ((n_kv + QSA_Q8_CHUNK_K - 1) / QSA_Q8_CHUNK_K));
    const int n_splits = std::max(1, std::min(24, std::min(max_useful_splits, (target_ctas + n_tiles - 1) / n_tiles)));

    ggml_cuda_pool_alloc<float> ws;
    if (n_splits > 1) {
        const size_t ws_elems = (size_t) n_tiles * (size_t) n_splits * QSA_Q8_GQA * QSA_Q8_WS_STRIDE;
        ws.alloc(ctx.pool(), ws_elems);
    }

    const dim3 grid((unsigned) n_tiles, (unsigned) n_splits, 1);
    const dim3 block(32, 4, 1);
    qsa_attn_q8_d256_mma_kernel<<<grid, block, 0, ctx.stream()>>>(
        (const float *) Q->data,
        (const char *) K->data,
        (const char *) V->data,
        (const half *) mask->data,
        (float *) dst->data,
        n_splits > 1 ? ws.get() : nullptr,
        nullptr,
        (int) n_q, (int) n_kv, (int) n_head_kv, n_splits,
        (int64_t) (Q->nb[1] / sizeof(float)),
        (int64_t) (Q->nb[2] / sizeof(float)),
        (int64_t) K->nb[1], (int64_t) K->nb[2],
        (int64_t) V->nb[1], (int64_t) V->nb[2],
        (int64_t) (mask->nb[1] / sizeof(half)),
        scale * QSA_Q8_LOG2E);
    if (n_splits > 1) {
        qsa_attn_q8_d256_merge_kernel<<<(unsigned) (n_tiles * QSA_Q8_GQA), 256, 0, ctx.stream()>>>(
            ws.get(), (float *) dst->data, (int) n_q, (int) n_head_kv, n_splits);
    }
    return true;
}

namespace {

struct qsa_rope_sections {
    int v[4];
};

struct qsa_rope_corr {
    float v[2];
};

static __device__ __forceinline__ float qsa_yarn_ramp(float low, float high, int i0) {
    const float y = (i0 / 2 - low) / fmaxf(0.001f, high - low);
    return 1.0f - fminf(1.0f, fmaxf(0.0f, y));
}

template <int N>
static __device__ __forceinline__ void qsa_fwht_regs(float * reg, int lane) {
    constexpr int el_w = N / 32;
#pragma unroll
    for (int h = 1; h < 32; h *= 2) {
#pragma unroll
        for (int j = 0; j < el_w; ++j) {
            const float x = reg[j];
            const float y = __shfl_xor_sync(0xFFFFFFFFu, x, h, 32);
            reg[j] = (lane & h) == 0 ? x + y : y - x;
        }
    }
#pragma unroll
    for (int h = 32; h < N; h *= 2) {
        const int step = h / 32;
#pragma unroll
        for (int j = 0; j < el_w; j += 2 * step) {
#pragma unroll
            for (int k = 0; k < step; ++k) {
                const float x = reg[j + k];
                const float y = reg[j + k + step];
                reg[j + k]        = x + y;
                reg[j + k + step] = x - y;
            }
        }
    }
}

template <int N, bool TO_Q8, typename idx_t>
__launch_bounds__(4 * WARP_SIZE, 2)
static __global__ void rms_norm_mul_rope_fwht_kernel(
        const float   * x,
        const float   * __restrict__ norm_w,
        const int32_t * __restrict__ pos,
        float         * dst_f32,
        block_q8_0    * __restrict__ dst_q8,
        const idx_t   * __restrict__ idxs,
        const int n_heads,
        const int n_tokens,
        const int64_t s01,
        const int64_t s02,
        const int64_t idx_s0,
        const int64_t dst_row_blocks,
        const float eps,
        const int n_dims,
        const float freq_scale,
        const float theta_scale,
        const float ext_factor,
        const float mscale,
        const qsa_rope_corr corr_dims,
        const qsa_rope_sections sections,
        const bool is_mrope,
        const bool is_imrope) {
    static_assert(N == 128 || N == 256);
    constexpr int el_w = N / 32;

    const int64_t r = (int64_t) blockIdx.x * blockDim.y + threadIdx.y;
    const int64_t n_rows = (int64_t) n_heads * n_tokens;
    if (r >= n_rows) {
        return;
    }
    const int t = (int) (r / n_heads);
    const int h = (int) (r - (int64_t) t * n_heads);
    const int lane = threadIdx.x;

    int64_t dst_row = 0;
    if constexpr (TO_Q8) {
        dst_row = (int64_t) idxs[t * idx_s0];
        if (dst_row < 0) {
            return;
        }
    }

    const float * x_row = x + (int64_t) t * s02 + (int64_t) h * s01;
    float reg[el_w];
    float sq = 0.0f;
#pragma unroll
    for (int i = 0; i < el_w; ++i) {
        const float v = x_row[i * 32 + lane];
        reg[i] = v;
        sq += v * v;
    }
    sq = warp_reduce_sum(sq);
    const float inv_rms = rsqrtf(sq * (1.0f / (float) N) + eps);
#pragma unroll
    for (int i = 0; i < el_w; ++i) {
        reg[i] = reg[i] * inv_rms * norm_w[i * 32 + lane];
    }

    // NeoX / M-RoPE / IM-RoPE in registers: since n_dims % 64 == 0, every pair
    // (pair, pair + n_dims/2) resides in reg[p] and reg[p + stride_r] of the same lane!
    const int stride_r = n_dims >> 6; // 1 for n_dims=64, 2 for 128, 4 for 256
    const int sect_dims = is_mrope ? (sections.v[0] + sections.v[1] + sections.v[2] + sections.v[3]) : 1;
    const int sec_w     = sections.v[1] + sections.v[0];
    for (int p = 0; p < stride_r; ++p) {
        const int pair = p * 32 + lane;
        const int i0   = pair * 2;
        const float pw = powf(theta_scale, (float) pair);
        float theta_base;
        if (is_mrope) {
            const int sector = pair % sect_dims;
            if (is_imrope) {
                if (sector % 3 == 1 && sector < 3 * sections.v[1]) {
                    theta_base = pos[t + n_tokens * 1] * pw;
                } else if (sector % 3 == 2 && sector < 3 * sections.v[2]) {
                    theta_base = pos[t + n_tokens * 2] * pw;
                } else if (sector % 3 == 0 && sector < 3 * sections.v[0]) {
                    theta_base = pos[t] * pw;
                } else {
                    theta_base = pos[t + n_tokens * 3] * pw;
                }
            } else {
                if (sector < sections.v[0]) {
                    theta_base = pos[t] * pw;
                } else if (sector < sec_w) {
                    theta_base = pos[t + n_tokens * 1] * pw;
                } else if (sector < sec_w + sections.v[2]) {
                    theta_base = pos[t + n_tokens * 2] * pw;
                } else {
                    theta_base = pos[t + n_tokens * 3] * pw;
                }
            }
        } else {
            theta_base = pos[t] * pw;
        }
        float theta_interp = freq_scale * theta_base;
        float theta = theta_interp;
        if (ext_factor != 0.0f) {
            const float ramp_mix = qsa_yarn_ramp(corr_dims.v[0], corr_dims.v[1], i0) * ext_factor;
            theta = theta_interp * (1.0f - ramp_mix) + theta_base * ramp_mix;
        }
        float sin_theta, cos_theta;
        __sincosf(theta, &sin_theta, &cos_theta);
        cos_theta *= mscale;
        sin_theta *= mscale;

        const float x0 = reg[p];
        const float x1 = reg[p + stride_r];
        reg[p]            = x0 * cos_theta - x1 * sin_theta;
        reg[p + stride_r] = x0 * sin_theta + x1 * cos_theta;
    }

    const float fwht_scale = (N == 256) ? 0.0625f : 0.08838834764831845f; // 1/sqrt(N)
#pragma unroll
    for (int i = 0; i < el_w; ++i) {
        reg[i] *= fwht_scale;
    }
    qsa_fwht_regs<N>(reg, lane);

    if constexpr (TO_Q8) {
        block_q8_0 * dst_blk = dst_q8 + dst_row * dst_row_blocks + (int64_t) h * el_w;
#pragma unroll
        for (int i = 0; i < el_w; ++i) {
            const float v = reg[i];
            float amax = fabsf(v);
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            }
            const float d  = amax / 127.0f;
            const float id = d ? (1.0f / d) : 0.0f;
            if (lane == 0) {
                dst_blk[i].d = d;
            }
            dst_blk[i].qs[lane] = (int8_t) roundf(v * id);
        }
    } else {
        float * dst_row_f = dst_f32 + r * N;
#pragma unroll
        for (int i = 0; i < el_w; ++i) {
            dst_row_f[i * 32 + lane] = reg[i];
        }
    }
}

} // namespace

bool ggml_cuda_op_rms_norm_mul_rope_fwht(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * rms_norm,
        const ggml_tensor * mul,
        const ggml_tensor * rope,
        ggml_tensor * fwht_dst,
        ggml_tensor * set_rows_q8) {
    if (!rms_norm || !mul || !rope || !fwht_dst) {
        return false;
    }
    const ggml_tensor * x = rms_norm->src[0];
    const ggml_tensor * norm_w = (mul->src[0] == rms_norm) ? mul->src[1] : mul->src[0];
    if (!x || !norm_w || x->type != GGML_TYPE_F32 || norm_w->type != GGML_TYPE_F32 ||
            rope->type != GGML_TYPE_F32 || fwht_dst->type != GGML_TYPE_F32 ||
            x->nb[0] != sizeof(float) || (x->nb[1] % sizeof(float)) != 0 || (x->nb[2] % sizeof(float)) != 0 ||
            !ggml_is_contiguous(norm_w) || norm_w->ne[0] != x->ne[0] ||
            norm_w->ne[1] != 1 || norm_w->ne[2] != 1 || norm_w->ne[3] != 1 ||
            x->ne[3] != 1 || rope->ne[3] != 1 ||
            rope->src[0] != mul || rope->src[1] == nullptr || rope->src[1]->type != GGML_TYPE_I32 ||
            !ggml_is_contiguous(rope->src[1]) || rope->src[2] != nullptr) {
        return false;
    }
    const int head_dim = (int) x->ne[0];
    const int n_heads  = (int) x->ne[1];
    const int n_tokens = (int) x->ne[2];
    if ((head_dim != 128 && head_dim != 256) || n_heads < 1 || n_tokens < 1 ||
            fwht_dst->ne[0] != head_dim || ggml_nelements(fwht_dst) != ggml_nelements(x) ||
            !ggml_is_contiguous(fwht_dst)) {
        return false;
    }

    float eps = 0.0f;
    memcpy(&eps, rms_norm->op_params, sizeof(float));
    if (eps < 0.0f) {
        return false;
    }
    const int n_dims     = ((const int32_t *) rope->op_params)[1];
    const int mode       = ((const int32_t *) rope->op_params)[2];
    const int n_ctx_orig = ((const int32_t *) rope->op_params)[4];
    const int n_offs     = ((const int32_t *) rope->op_params)[15];
    const bool is_neox   = (mode & GGML_ROPE_TYPE_NEOX) != 0;
    const bool is_mrope  = (mode & GGML_ROPE_TYPE_MROPE) != 0;
    const bool is_imrope = mode == GGML_ROPE_TYPE_IMROPE;
    const bool is_vision = mode == GGML_ROPE_TYPE_VISION;
    if (n_dims <= 0 || n_dims > head_dim || (n_dims % 64) != 0 || n_offs != 0 ||
            (!is_neox && !is_mrope) || is_vision) {
        return false;
    }

    float freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow;
    memcpy(&freq_base,   (const int32_t *) rope->op_params +  5, sizeof(float));
    memcpy(&freq_scale,  (const int32_t *) rope->op_params +  6, sizeof(float));
    memcpy(&ext_factor,  (const int32_t *) rope->op_params +  7, sizeof(float));
    memcpy(&attn_factor, (const int32_t *) rope->op_params +  8, sizeof(float));
    memcpy(&beta_fast,   (const int32_t *) rope->op_params +  9, sizeof(float));
    memcpy(&beta_slow,   (const int32_t *) rope->op_params + 10, sizeof(float));

    qsa_rope_sections sections;
    memcpy(sections.v, (const int32_t *) rope->op_params + 11, sizeof(int) * 4);
    if (is_mrope) {
        const int sect_dims = sections.v[0] + sections.v[1] + sections.v[2] + sections.v[3];
        if (sect_dims <= 0 || ggml_nelements(rope->src[1]) < 4 * n_tokens) {
            return false;
        }
    } else if (ggml_nelements(rope->src[1]) < n_tokens) {
        return false;
    }

    qsa_rope_corr corr_dims;
    ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow, corr_dims.v);
    float mscale = attn_factor;
    if (ext_factor != 0.0f) {
        mscale *= (1.0f + 0.1f * logf(1.0f / freq_scale));
    }
    const float theta_scale = powf(freq_base, -2.0f / (float) n_dims);
    const int64_t s01 = (int64_t) (x->nb[1] / sizeof(float));
    const int64_t s02 = (int64_t) (x->nb[2] / sizeof(float));

    const int64_t n_rows = (int64_t) n_heads * n_tokens;
    const dim3 grid((unsigned) ((n_rows + 3) / 4), 1, 1);
    const dim3 block(WARP_SIZE, 4, 1);

    if (set_rows_q8 != nullptr) {
        if (set_rows_q8->type != GGML_TYPE_Q8_0 || (set_rows_q8->nb[1] % sizeof(block_q8_0)) != 0 ||
                set_rows_q8->src[1] == nullptr ||
                (set_rows_q8->src[1]->type != GGML_TYPE_I64 && set_rows_q8->src[1]->type != GGML_TYPE_I32)) {
            return false;
        }
        const int64_t dst_row_blocks = (int64_t) (set_rows_q8->nb[1] / sizeof(block_q8_0));
        const ggml_tensor * idx = set_rows_q8->src[1];
        if (idx->type == GGML_TYPE_I64) {
            const int64_t idx_s0 = (int64_t) (idx->nb[0] / sizeof(int64_t));
            if (head_dim == 256) {
                rms_norm_mul_rope_fwht_kernel<256, true, int64_t><<<grid, block, 0, ctx.stream()>>>(
                    (const float *) x->data, (const float *) norm_w->data, (const int32_t *) rope->src[1]->data,
                    nullptr, (block_q8_0 *) set_rows_q8->data, (const int64_t *) idx->data,
                    n_heads, n_tokens, s01, s02, idx_s0, dst_row_blocks,
                    eps, n_dims, freq_scale, theta_scale, ext_factor, mscale, corr_dims, sections, is_mrope, is_imrope);
            } else {
                rms_norm_mul_rope_fwht_kernel<128, true, int64_t><<<grid, block, 0, ctx.stream()>>>(
                    (const float *) x->data, (const float *) norm_w->data, (const int32_t *) rope->src[1]->data,
                    nullptr, (block_q8_0 *) set_rows_q8->data, (const int64_t *) idx->data,
                    n_heads, n_tokens, s01, s02, idx_s0, dst_row_blocks,
                    eps, n_dims, freq_scale, theta_scale, ext_factor, mscale, corr_dims, sections, is_mrope, is_imrope);
            }
        } else {
            const int64_t idx_s0 = (int64_t) (idx->nb[0] / sizeof(int32_t));
            if (head_dim == 256) {
                rms_norm_mul_rope_fwht_kernel<256, true, int32_t><<<grid, block, 0, ctx.stream()>>>(
                    (const float *) x->data, (const float *) norm_w->data, (const int32_t *) rope->src[1]->data,
                    nullptr, (block_q8_0 *) set_rows_q8->data, (const int32_t *) idx->data,
                    n_heads, n_tokens, s01, s02, idx_s0, dst_row_blocks,
                    eps, n_dims, freq_scale, theta_scale, ext_factor, mscale, corr_dims, sections, is_mrope, is_imrope);
            } else {
                rms_norm_mul_rope_fwht_kernel<128, true, int32_t><<<grid, block, 0, ctx.stream()>>>(
                    (const float *) x->data, (const float *) norm_w->data, (const int32_t *) rope->src[1]->data,
                    nullptr, (block_q8_0 *) set_rows_q8->data, (const int32_t *) idx->data,
                    n_heads, n_tokens, s01, s02, idx_s0, dst_row_blocks,
                    eps, n_dims, freq_scale, theta_scale, ext_factor, mscale, corr_dims, sections, is_mrope, is_imrope);
            }
        }
        return true;
    }

    if (head_dim == 256) {
        rms_norm_mul_rope_fwht_kernel<256, false, int64_t><<<grid, block, 0, ctx.stream()>>>(
            (const float *) x->data, (const float *) norm_w->data, (const int32_t *) rope->src[1]->data,
            (float *) fwht_dst->data, nullptr, nullptr,
            n_heads, n_tokens, s01, s02, 0, 0,
            eps, n_dims, freq_scale, theta_scale, ext_factor, mscale, corr_dims, sections, is_mrope, is_imrope);
    } else {
        rms_norm_mul_rope_fwht_kernel<128, false, int64_t><<<grid, block, 0, ctx.stream()>>>(
            (const float *) x->data, (const float *) norm_w->data, (const int32_t *) rope->src[1]->data,
            (float *) fwht_dst->data, nullptr, nullptr,
            n_heads, n_tokens, s01, s02, 0, 0,
            eps, n_dims, freq_scale, theta_scale, ext_factor, mscale, corr_dims, sections, is_mrope, is_imrope);
    }
    return true;
}

#else

bool ggml_cuda_qsa_attn_q8_d256(ggml_backend_cuda_context &, ggml_tensor *) {
    return false;
}

bool ggml_cuda_op_rms_norm_mul_rope_fwht(
        ggml_backend_cuda_context &,
        const ggml_tensor *,
        const ggml_tensor *,
        const ggml_tensor *,
        ggml_tensor *,
        ggml_tensor *) {
    return false;
}

#endif
