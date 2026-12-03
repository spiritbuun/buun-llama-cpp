#include "fattn-mma-f16-rel.cuh"
#include "cp-async.cuh"
#include "mma.cuh"
#include "fattn-common.cuh"

#include <cmath>
#include <cstdint>
#include <cstring>

using namespace ggml_cuda_mma;

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

namespace {

constexpr int REL_DKQ       = 128;
constexpr int REL_DV        = 128;
constexpr int REL_NBATCH_FA = 64;
constexpr int REL_STRIDE_Q  = REL_DKQ / 2 + 4; // 68 half2
constexpr int REL_STRIDE_KV = REL_DKQ / 2;     // 64 half2 (swizzled)
constexpr int REL_STRIDE_M  = REL_NBATCH_FA + 8; // 72 half

struct rel_bias_dev_args {
    const float   * w;
    const float   * r;
    const float   * sinks;
    const float   * bias;       // materialized fallback when !on_the_fly
    const int32_t * bias_idxs;
    const float   * clip_w;
    const float   * clip_f;
    int64_t         clip_w_s1;
    int64_t         clip_w_s2;
    int64_t         clip_f_s2;
    int64_t         n_bins;
    int64_t         n_keys;
    int64_t         query_stride;
    int32_t         n_ext;
    int32_t         n_head;
    float           clip_eps;
    float           clip_scale;
    float           clip_bias;
};

static __global__ void flash_attn_mask_to_KV_minmax_init(
        int2 * __restrict__ KV_minmax, const int n, const int iter_k) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        KV_minmax[i] = make_int2(iter_k, 0);
    }
}

// 2D-parallel (jt, k_blk, seq) scan: 1 warp checks one 64x64 mask tile and updates KV_minmax[seq*iter_j + jt].
template <int ncols1>
__launch_bounds__(32, 8)
static __global__ void flash_attn_mask_to_KV_minmax_2d(
        const half * __restrict__ mask_ptr,
        int2       * __restrict__ KV_minmax,
        const int ne01,
        const int ne11,
        const int64_t s31,
        const int64_t s33) {
    const int jt       = blockIdx.x;
    const int kb       = blockIdx.y;
    const int sequence = blockIdx.z;
    const int iter_j   = gridDim.x;
    const int lane     = threadIdx.x;

    const int q0     = jt * ncols1;
    const int j_lim  = min(ncols1, ne01 - q0);
    const int k0     = kb * REL_NBATCH_FA + lane * 2;
    const int k1     = k0 + 1;

    const half * mask = mask_ptr + int64_t(sequence) * s33 + int64_t(q0) * s31;

    int found = 0;
    if (k1 < ne11) {
        for (int j = 0; j < j_lim; ++j) {
            const half2 h2 = *reinterpret_cast<const half2 *>(mask + int64_t(j) * s31 + k0);
            const float2 f2 = __half22float2(h2);
            if (isfinite(f2.x) || isfinite(f2.y)) {
                found = 1;
                break;
            }
        }
    } else if (k0 < ne11) {
        for (int j = 0; j < j_lim; ++j) {
            if (isfinite(__half2float(mask[int64_t(j) * s31 + k0]))) {
                found = 1;
                break;
            }
        }
    }

    if (__any_sync(0xFFFFFFFFu, found) && lane == 0) {
        const int idx = sequence * iter_j + jt;
        atomicMin(&KV_minmax[idx].x, kb);
        atomicMax(&KV_minmax[idx].y, kb + 1);
    }
}

template <int nwarps, bool use_cp_async, bool oob_check>
static __device__ __forceinline__ void rel_load_kv_tile(
        const half2 * __restrict__ KV,
        half2       * __restrict__ tile_KV,
        const int stride_KV,
        const int i_sup) {
    constexpr int chunk_size   = 16;
    constexpr int h2_per_chunk = chunk_size / sizeof(half2); // 4 half2
    constexpr int stride_k = 16;
    constexpr int stride_i = 32 / stride_k; // 2 rows per warp

    const int lane_i = threadIdx.x / stride_k;
    const int k      = threadIdx.x % stride_k;

    if constexpr (use_cp_async) {
        static_assert(!oob_check, "cp.async requires aligned K/V");
        const unsigned int tile_KV_32 = ggml_cuda_cvta_generic_to_shared(tile_KV);
#pragma unroll
        for (int i0 = 0; i0 < REL_NBATCH_FA; i0 += nwarps * stride_i) {
            const int i = i0 + threadIdx.y * stride_i + lane_i;
            cp_async_cg_16<64>(
                tile_KV_32 + swizzle<REL_STRIDE_KV * sizeof(half2), char>(i * REL_STRIDE_KV * sizeof(half2) + k * chunk_size, i),
                KV + int64_t(i) * stride_KV + k * h2_per_chunk);
        }
    } else {
        const half2 zero[4] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
#pragma unroll
        for (int i0 = 0; i0 < REL_NBATCH_FA; i0 += nwarps * stride_i) {
            const int i = i0 + threadIdx.y * stride_i + lane_i;
            const half2 * src = (!oob_check || i < i_sup) ? (KV + int64_t(i) * stride_KV + k * h2_per_chunk) : zero;
            ggml_cuda_memcpy_1<16>(swizzle<REL_STRIDE_KV>(tile_KV, i * REL_STRIDE_KV + k * h2_per_chunk, i), src);
        }
    }
}

template <int ncols1, int nwarps, bool use_cp_async, bool oob_check>
static __device__ __forceinline__ void rel_load_mask_tile(
        const half * __restrict__ mask_h,
        half       * __restrict__ tile_mask,
        const int stride_mask,
        const int i_sup,
        const int j0,
        const int ne01) {
    constexpr int stride_k = 8; // 8 * 8 halves = 64 halves = REL_NBATCH_FA
    constexpr int stride_j = 32 / stride_k; // 4 rows per warp

    const int lane_j = threadIdx.x / stride_k;
    const int k8     = (threadIdx.x % stride_k) * 8;

    if constexpr (use_cp_async) {
        static_assert(!oob_check, "cp.async requires aligned mask");
        const unsigned int tile_mask_32 = ggml_cuda_cvta_generic_to_shared(tile_mask);
#pragma unroll
        for (int j_base = 0; j_base < ncols1; j_base += nwarps * stride_j) {
            const int j_sram = j_base + threadIdx.y * stride_j + lane_j;
            if (j_sram < ncols1) {
                const int j_vram = (j0 + j_sram < ne01) ? (j0 + j_sram) : (ne01 - 1);
                cp_async_cg_16<0>(
                    tile_mask_32 + (j_sram * REL_STRIDE_M + k8) * sizeof(half),
                    mask_h + int64_t(j_vram) * stride_mask + k8);
            }
        }
    } else {
        const int tid = threadIdx.y * 32 + threadIdx.x;
        const int total = ncols1 * REL_NBATCH_FA;
        for (int idx = tid; idx < total; idx += nwarps * 32) {
            const int j_sram = idx / REL_NBATCH_FA;
            const int i      = idx % REL_NBATCH_FA;
            const int j_vram = (j0 + j_sram < ne01) ? (j0 + j_sram) : (ne01 - 1);
            tile_mask[j_sram * REL_STRIDE_M + i] = (!oob_check || i < i_sup)
                ? mask_h[int64_t(j_vram) * stride_mask + i]
                : half(-INFINITY);
        }
    }
}

constexpr int REL_SW_ROWS   = 128;
constexpr int REL_SW_STRIDE = 5; // 5 float4 = 80 B/row (padded to avoid smem bank conflicts; 128*80 = 10240 B <= 16384 B tile_K)
static_assert(REL_SW_ROWS * REL_SW_STRIDE * sizeof(float4) <= REL_NBATCH_FA * REL_STRIDE_KV * sizeof(half2),
        "s_W must fit inside dead tile_K");

constexpr int REL_SB_ROWS   = 48;
constexpr int REL_SB_STRIDE = 52; // 4 warps * 16 rows * 52 floats * 4 B = 13312 B <= 16384 B tile_K
static_assert(4 * 16 * REL_SB_STRIDE * sizeof(float) <= REL_NBATCH_FA * REL_STRIDE_KV * sizeof(half2),
        "warp-private s_B must fit inside dead tile_K");

static __device__ __forceinline__ uint32_t rel_f32_to_tf32(float x) {
    uint32_t r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
#else
    r = __float_as_uint(x);
#endif
    return r;
}

static __device__ __forceinline__ float rel_dot16_ldg_smem_r(
        const rel_bias_dev_args & rel,
        const float4 * __restrict__ r_row,
        const float sink,
        const int bin) {
    if (bin < 0 || bin >= rel.n_bins) {
        return 0.0f;
    }
    float val = -sink;
    if (bin < rel.n_ext) {
        const float4 * wd = reinterpret_cast<const float4 *>(rel.w + int64_t(bin) * 16);
        const float4 w0 = __ldg(wd + 0), w1 = __ldg(wd + 1), w2 = __ldg(wd + 2), w3 = __ldg(wd + 3);
        const float4 r0 = r_row[0], r1 = r_row[1], r2 = r_row[2], r3 = r_row[3];
        val += (w0.x * r0.x + w0.y * r0.y + w0.z * r0.z + w0.w * r0.w)
             + (w1.x * r1.x + w1.y * r1.y + w1.z * r1.z + w1.w * r1.w)
             + (w2.x * r2.x + w2.y * r2.y + w2.z * r2.z + w2.w * r2.w)
             + (w3.x * r3.x + w3.y * r3.y + w3.z * r3.z + w3.w * r3.w);
    }
    return val;
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < GGML_CUDA_CC_AMPERE
static __device__ __forceinline__ float rel_dot16_from_w(
        const rel_bias_dev_args & rel,
        const float4 * __restrict__ s_W,
        const int bin_base,
        const bool has_sw,
        const float4 r0, const float4 r1, const float4 r2, const float4 r3,
        const float sink,
        const int bin) {
    if (bin < 0 || bin >= rel.n_bins) {
        return 0.0f;
    }
    float val = -sink;
    if (bin < rel.n_ext) {
        float4 w0, w1, w2, w3;
        const int off = bin - bin_base;
        if (has_sw && off >= 0 && off < REL_SW_ROWS) {
            const float4 * sw = s_W + off * REL_SW_STRIDE;
            w0 = sw[0]; w1 = sw[1]; w2 = sw[2]; w3 = sw[3];
        } else {
            const float4 * wd = reinterpret_cast<const float4 *>(rel.w + int64_t(bin) * 16);
            w0 = __ldg(wd + 0); w1 = __ldg(wd + 1); w2 = __ldg(wd + 2); w3 = __ldg(wd + 3);
        }
        val += (w0.x * r0.x + w0.y * r0.y + w0.z * r0.z + w0.w * r0.w)
             + (w1.x * r1.x + w1.y * r1.y + w1.z * r1.z + w1.w * r1.w)
             + (w2.x * r2.x + w2.y * r2.y + w2.z * r2.z + w2.w * r2.w)
             + (w3.x * r3.x + w3.y * r3.y + w3.z * r3.z + w3.w * r3.w);
    }
    return val;
}
#endif

template <int ncols1, int nwarps, bool on_the_fly, bool has_clip, bool has_clip_w, bool has_clip_f, bool k_aligned>
__launch_bounds__(nwarps * 32, nwarps == 4 ? 2 : (nwarps == 2 ? 4 : 4))
static __global__ void flash_attn_ext_f16_rel_kernel(
        const char * __restrict__ Q_ptr,
        const char * __restrict__ K_ptr,
        const char * __restrict__ V_ptr,
        const char * __restrict__ mask_ptr,
        const float * __restrict__ sinks_attn_ptr,
        const int2  * __restrict__ KV_minmax_ptr,
        const float * __restrict__ gate_mul_in_ptr,
        float       * __restrict__ dst_ptr,
        const float scale,
        const int32_t ne01,
        const int32_t ne02,
        const int32_t ne11,
        const int32_t ne12,
        const int32_t ne33,
        const int32_t nb01, const int32_t nb02, const int64_t nb03,
        const int32_t nb11, const int32_t nb12, const int64_t nb13,
        const int32_t nb21, const int32_t nb22, const int64_t nb23,
        const int32_t nb31, const int64_t nb33,
        const rel_bias_dev_args rel) {
#if defined(TURING_MMA_AVAILABLE)
    static_assert(ncols1 == nwarps * 16, "1 warp per 16 queries (np == 1)");

    using T_A_KQ  = tile<16,  8, half2>;
    using T_B_KQ  = tile<16,  8, half2>;
    using T_C_KQ  = tile<16, 16, float>;
    using T_A_VKQ = tile<16,  8, half2>;
    using T_B_VKQ = tile<16,  8, half2>;
    using T_C_VKQ = tile<16,  8, half2>;

    // Schedule longest query tiles first (reverse jt) to eliminate causal tail bubbles across waves.
    ggml_cuda_pdl_lc();
    const int iter_j   = gridDim.x;
    const int jt       = (iter_j - 1) - int(blockIdx.x);
    const int head     = blockIdx.y;
    const int sequence = blockIdx.z;
    const int gqa_ratio = ne02 / ne12;
    const int z_KV     = head / gqa_ratio;

    ggml_cuda_pdl_sync();
    const int2 kb_range = KV_minmax_ptr[int64_t(sequence % ne33) * iter_j + jt];
    const int kb0_start = kb_range.x;
    const int kb0_stop  = kb_range.y;

    const float2 * Q_f2   = reinterpret_cast<const float2 *>(Q_ptr + nb03 * sequence + int64_t(nb02) * head);
    const half2  * K_h2   = reinterpret_cast<const half2  *>(K_ptr + nb13 * sequence + int64_t(nb12) * z_KV);
    const half2  * V_h2   = reinterpret_cast<const half2  *>(V_ptr + nb23 * sequence + int64_t(nb22) * z_KV);
    const half   * mask_h   = reinterpret_cast<const half   *>(mask_ptr + nb33 * (sequence % ne33));
    const float2 * gate_mul = gate_mul_in_ptr
        ? reinterpret_cast<const float2 *>(gate_mul_in_ptr) + (int64_t(sequence) * ne01 * ne02 + head) * (REL_DV / 2)
        : nullptr;
    float2       * dstk     = reinterpret_cast<float2       *>(dst_ptr) + (int64_t(sequence) * ne01 * ne02 + head) * (REL_DV / 2);

    const int stride_Q1   = nb01 / sizeof(float2);
    const int stride_K    = nb11 / sizeof(half2);
    const int stride_V    = nb21 / sizeof(half2);
    const int stride_mask = nb31 / sizeof(half);

    // Shared memory layout:
    //   tile_K:    64 * 64 half2  = 16384 B  (also stages s_W [10 KiB] after Q@K^T)
    //   tile_V:    64 * 64 half2  = 16384 B  (tile_Q overlaps tile_K + tile_V during prologue/epilogue)
    //   tile_mask: ncols1 * 72 half <= 9216 B
    //   tile_R:    ncols1 * 4 float4 <= 4096 B (when on_the_fly)
    //   tile_sink: ncols1 float      <=  256 B (when on_the_fly)
    extern __shared__ half2 smem[];
    half2  * tile_K    = smem;
    half2  * tile_V    = tile_K + REL_NBATCH_FA * REL_STRIDE_KV;
    half   * tile_mask = reinterpret_cast<half *>(tile_V + REL_NBATCH_FA * REL_STRIDE_KV);
    float4 * tile_R    = on_the_fly ? reinterpret_cast<float4 *>(tile_mask + ncols1 * REL_STRIDE_M) : nullptr;
    float  * tile_sink = on_the_fly ? reinterpret_cast<float  *>(tile_R + ncols1 * 4) : nullptr;
    half2  * tile_Q    = tile_K;

    // 1. Load Q into tile_Q (scaled to half2), then into registers Q_B[0..7].
    const half2 scale_h2 = make_half2(scale, scale);
    {
        const int tid = threadIdx.y * 32 + threadIdx.x;
        for (int idx = tid; idx < ncols1 * (REL_DKQ / 2); idx += nwarps * 32) {
            const int j = idx / (REL_DKQ / 2);
            const int k = idx % (REL_DKQ / 2);
            if (jt * ncols1 + j < ne01) {
                const float2 tmp = Q_f2[int64_t(jt * ncols1 + j) * stride_Q1 + k];
                tile_Q[j * REL_STRIDE_Q + k] = scale_h2 * make_half2(tmp.x, tmp.y);
            } else {
                tile_Q[j * REL_STRIDE_Q + k] = make_half2(0.0f, 0.0f);
            }
        }
    }

    // 2. Load exact FP32 tile_R (with optional inline l2_clip) and tile_sink once per CTA.
    if constexpr (on_the_fly) {
        const int tid  = threadIdx.y * 32 + threadIdx.x;
        const int lane = threadIdx.x;
        if constexpr (has_clip) {
            for (int j_base = 0; j_base < ncols1; j_base += nwarps * 8) {
                const int j = j_base + threadIdx.y * 8 + (lane >> 2);
                const int kk = lane & 3;
                float4 rv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                const int q_local = jt * ncols1 + j;
                const int q_global = sequence * ne01 + q_local;
                if (j < ncols1 && q_local < ne01) {
                    rv = reinterpret_cast<const float4 *>(rel.r + (int64_t(q_global) * rel.n_head + head) * 16)[kk];
                    if constexpr (has_clip_w) {
                        const float4 cw = reinterpret_cast<const float4 *>(
                            rel.clip_w + int64_t(q_global) * rel.clip_w_s2 + int64_t(head) * rel.clip_w_s1)[kk];
                        rv.x *= cw.x; rv.y *= cw.y; rv.z *= cw.z; rv.w *= cw.w;
                    }
                }
                float ss = rv.x * rv.x + rv.y * rv.y + rv.z * rv.z + rv.w * rv.w;
                ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 1);
                ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 2);
                if (j < ncols1) {
                    if (q_local < ne01) {
                        const float l2 = rsqrtf(fmaxf(ss, rel.clip_eps * rel.clip_eps));
                        float y0 = rel.clip_scale * (l2 * rv.x) + rel.clip_bias;
                        float y1 = rel.clip_scale * (l2 * rv.y) + rel.clip_bias;
                        float y2 = rel.clip_scale * (l2 * rv.z) + rel.clip_bias;
                        float y3 = rel.clip_scale * (l2 * rv.w) + rel.clip_bias;
                        if constexpr (has_clip_f) {
                            const float fc = rel.clip_f[int64_t(q_global) * rel.clip_f_s2];
                            y0 *= fc; y1 *= fc; y2 *= fc; y3 *= fc;
                        }
                        tile_R[j * 4 + kk] = make_float4(y0, y1, y2, y3);
                    } else {
                        tile_R[j * 4 + kk] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    }
                }
            }
        } else {
            for (int idx = tid; idx < ncols1 * 4; idx += nwarps * 32) {
                const int j  = idx >> 2;
                const int kk = idx & 3;
                const int q_local = jt * ncols1 + j;
                const int q_global = sequence * ne01 + q_local;
                tile_R[idx] = (q_local < ne01)
                    ? reinterpret_cast<const float4 *>(rel.r + (int64_t(q_global) * rel.n_head + head) * 16)[kk]
                    : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        for (int j = tid; j < ncols1; j += nwarps * 32) {
            const int q_local = jt * ncols1 + j;
            const int q_global = sequence * ne01 + q_local;
            tile_sink[j] = (q_local < ne01) ? rel.sinks[int64_t(q_global) * rel.n_head + head] : 0.0f;
        }
    }

    __syncthreads();

    T_B_KQ Q_B[REL_DKQ / (2 * T_B_KQ::J)]; // 8 tiles
    {
        const int j0 = threadIdx.y * 16;
#pragma unroll
        for (int k0 = 0; k0 < REL_DKQ / 2; k0 += T_B_KQ::J) {
            load_ldmatrix(Q_B[k0 / T_B_KQ::J], tile_Q + j0 * REL_STRIDE_Q + k0, REL_STRIDE_Q);
        }
    }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    uint32_t r_tf32[8];
    if constexpr (on_the_fly) {
        const float * r_ptr = reinterpret_cast<const float *>(tile_R);
        const int r0 = threadIdx.y * 16 + (threadIdx.x >> 2);
        const int r1 = r0 + 8;
        const int c0 = threadIdx.x & 3;
        r_tf32[0] = rel_f32_to_tf32(r_ptr[r0 * 16 + c0 +  0]);
        r_tf32[1] = rel_f32_to_tf32(r_ptr[r1 * 16 + c0 +  0]);
        r_tf32[2] = rel_f32_to_tf32(r_ptr[r0 * 16 + c0 +  4]);
        r_tf32[3] = rel_f32_to_tf32(r_ptr[r1 * 16 + c0 +  4]);
        r_tf32[4] = rel_f32_to_tf32(r_ptr[r0 * 16 + c0 +  8]);
        r_tf32[5] = rel_f32_to_tf32(r_ptr[r1 * 16 + c0 +  8]);
        r_tf32[6] = rel_f32_to_tf32(r_ptr[r0 * 16 + c0 + 12]);
        r_tf32[7] = rel_f32_to_tf32(r_ptr[r1 * 16 + c0 + 12]);
    }
#endif

    __syncthreads();

    T_C_VKQ VKQ_C[REL_DV / (2 * T_C_VKQ::J)]; // 8 tiles (zero-initialized by tile ctor)
    float KQ_rowsum[2] = {0.0f, 0.0f};
    float KQ_max[2]    = {-FLT_MAX / 2.0f, -FLT_MAX / 2.0f};

    if (kb0_start < kb0_stop) {
        if constexpr (k_aligned) {
            // Preload first tile_mask and tile_K asynchronously.
            rel_load_mask_tile<ncols1, nwarps, true, false>(
                mask_h + kb0_start * REL_NBATCH_FA, tile_mask, stride_mask, REL_NBATCH_FA, jt * ncols1, ne01);
            rel_load_kv_tile<nwarps, true, false>(
                K_h2 + int64_t(kb0_start) * REL_NBATCH_FA * stride_K, tile_K, stride_K, REL_NBATCH_FA);
        }

        for (int kb0 = kb0_start; kb0 < kb0_stop; ++kb0) {
            const int k_VKQ_0   = kb0 * REL_NBATCH_FA;
            const int k_VKQ_sup = k_aligned ? REL_NBATCH_FA : min(REL_NBATCH_FA, ne11 - k_VKQ_0);
            const bool last_iter = (kb0 + 1 == kb0_stop);

            if constexpr (k_aligned) {
                cp_async_wait_all();
                __syncthreads();
                rel_load_kv_tile<nwarps, true, false>(
                    V_h2 + int64_t(k_VKQ_0) * stride_V, tile_V, stride_V, REL_NBATCH_FA);
            } else {
                rel_load_mask_tile<ncols1, nwarps, false, true>(
                    mask_h + k_VKQ_0, tile_mask, stride_mask, k_VKQ_sup, jt * ncols1, ne01);
                rel_load_kv_tile<nwarps, false, true>(
                    K_h2 + int64_t(k_VKQ_0) * stride_K, tile_K, stride_K, k_VKQ_sup);
                __syncthreads();
            }

            // Q @ K^T -> KQ_C[0..3]
            T_C_KQ KQ_C[REL_NBATCH_FA / T_C_KQ::J]; // 4 tiles
#pragma unroll
            for (int i_KQ_0 = 0; i_KQ_0 < REL_NBATCH_FA; i_KQ_0 += T_A_KQ::I) {
#pragma unroll
                for (int k_KQ_0 = 0; k_KQ_0 < REL_DKQ / 2; k_KQ_0 += T_A_KQ::J) {
                    T_A_KQ K_A;
                    load_ldmatrix_swizzled<REL_STRIDE_KV>(K_A, tile_K, i_KQ_0 * REL_STRIDE_KV + k_KQ_0);
                    mma(KQ_C[i_KQ_0 / T_A_KQ::I], Q_B[k_KQ_0 / T_A_KQ::J], K_A);
                }
            }

            // Add mask + relative bias (warp-private TF32 MMA R @ W^T staged in dead tile_K on SM80+, or FP32 scalar fallback).
            if constexpr (on_the_fly) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
                __syncthreads(); // tile_K is dead for all warps after Q @ K^T
                float * s_B = reinterpret_cast<float *>(tile_K) + threadIdx.y * (16 * REL_SB_STRIDE);

                const int lane    = threadIdx.x;
                const int l_n     = lane >> 2; // 0..7
                const int l_k     = lane & 3;  // 0..3
                const int j_a     = threadIdx.y * 16 + l_n;
                const int j_b     = j_a + 8;
                const int q_loc_a = jt * ncols1 + j_a;
                const int q_loc_b = jt * ncols1 + j_b;
                const int q_glb_a = sequence * ne01 + q_loc_a;
                const int q_glb_b = sequence * ne01 + q_loc_b;
                const bool valid_a = q_loc_a < ne01;
                const bool valid_b = q_loc_b < ne01;
                const float sa = tile_sink[j_a];
                const float sb = tile_sink[j_b];
                const int32_t * bidx_a = rel.bias_idxs + int64_t(q_glb_a) * rel.n_keys + k_VKQ_0;
                const int32_t * bidx_b = rel.bias_idxs + int64_t(q_glb_b) * rel.n_keys + k_VKQ_0;
                const half2 * mask_a = reinterpret_cast<const half2 *>(tile_mask) + j_a * (REL_STRIDE_M / 2);
                const half2 * mask_b = reinterpret_cast<const half2 *>(tile_mask) + j_b * (REL_STRIDE_M / 2);

                const int q_w0_loc = jt * ncols1 + threadIdx.y * 16;
                const int q_w1_loc = min(q_w0_loc + 15, ne01 - 1);
                const int q_w0     = sequence * ne01 + min(q_w0_loc, ne01 - 1);
                const int q_w1     = sequence * ne01 + q_w1_loc;
                const int dq_span  = q_w1 - q_w0;

#pragma unroll
                for (int half_idx = 0; half_idx < 2; ++half_idx) {
                    const int k_sub0 = half_idx * 32;
                    const int k_w0   = min(k_VKQ_0 + k_sub0, ne11 - 1);
                    const int k_w1   = min(k_VKQ_0 + k_sub0 + 31, ne11 - 1);
                    const int dk_span = k_w1 - k_w0;

                    const int b00 = rel.bias_idxs[int64_t(q_w0) * rel.n_keys + k_w0];
                    const int b01 = rel.bias_idxs[int64_t(q_w0) * rel.n_keys + k_w1];
                    const int b10 = rel.bias_idxs[int64_t(q_w1) * rel.n_keys + k_w0];
                    const int b11 = rel.bias_idxs[int64_t(q_w1) * rel.n_keys + k_w1];

                    int bin_lo_valid = rel.n_ext;
                    int bin_hi_valid = -1;
                    auto upd = [&](int b) {
                        if (b >= 0) {
                            if (b < bin_lo_valid) bin_lo_valid = b;
                            if (b < rel.n_ext && b > bin_hi_valid) bin_hi_valid = b;
                        }
                    };
                    upd(b00); upd(b01); upd(b10); upd(b11);
                    const bool all_beyond = (bin_hi_valid < 0) && (b00 >= rel.n_ext || b00 < 0) &&
                                            (b01 >= rel.n_ext || b01 < 0) && (b10 >= rel.n_ext || b10 < 0) &&
                                            (b11 >= rel.n_ext || b11 < 0) && (bin_lo_valid >= rel.n_ext);
                    const int warp_bin_base = (bin_hi_valid >= 0) ? max(0, bin_hi_valid - (REL_SB_ROWS - 1)) : 0;
                    const bool fast_toeplitz = k_aligned && (q_w0_loc + 15 < ne01) &&
                        (b00 >= 0 && b01 >= 0 && b10 >= 0 && b11 >= 0 && b10 < rel.n_ext) &&
                        (b10 - b00 == dq_span) && (b00 - b01 == dk_span) && (b11 == b10 - dk_span);

                    if (!all_beyond) {
#pragma unroll
                        for (int mt = 0; mt < 6; ++mt) {
                            const int w_row = warp_bin_base + mt * 8 + l_n;
                            uint32_t w0 = 0, w1 = 0, w2 = 0, w3 = 0;
                            if (w_row < rel.n_ext) {
                                const float * wp = rel.w + int64_t(w_row) * 16;
                                w0 = rel_f32_to_tf32(__ldg(wp + l_k +  0));
                                w1 = rel_f32_to_tf32(__ldg(wp + l_k +  4));
                                w2 = rel_f32_to_tf32(__ldg(wp + l_k +  8));
                                w3 = rel_f32_to_tf32(__ldg(wp + l_k + 12));
                            }
                            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                            asm volatile(
                                "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
                                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                                : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                                : "r"(r_tf32[0]), "r"(r_tf32[1]), "r"(r_tf32[2]), "r"(r_tf32[3]), "r"(w0), "r"(w1));
                            asm volatile(
                                "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
                                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                                : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                                : "r"(r_tf32[4]), "r"(r_tf32[5]), "r"(r_tf32[6]), "r"(r_tf32[7]), "r"(w2), "r"(w3));
                            const int sc = mt * 8 + l_k * 2;
                            s_B[l_n * REL_SB_STRIDE + sc + 0]       = d0 - sa;
                            s_B[l_n * REL_SB_STRIDE + sc + 1]       = d1 - sa;
                            s_B[(l_n + 8) * REL_SB_STRIDE + sc + 0] = d2 - sb;
                            s_B[(l_n + 8) * REL_SB_STRIDE + sc + 1] = d3 - sb;
                        }
                        __syncwarp();
                    }

                    if (fast_toeplitz) {
                        const float * s_Ba = s_B + l_n * REL_SB_STRIDE - warp_bin_base;
                        const float * s_Bb = s_B + (l_n + 8) * REL_SB_STRIDE - warp_bin_base;
#pragma unroll
                        for (int sub_tc = 0; sub_tc < 2; ++sub_tc) {
                            const int tc   = half_idx * 2 + sub_tc;
                            const int i0   = tc * T_C_KQ::J;
                            const int i2_0 = (i0 + l_k * 2) / 2;
                            const int i2_1 = i2_0 + 4;

                            const int ba0 = b00 + l_n - (2 * i2_0 - k_sub0);
                            const int ba1 = ba0 - 8;
                            const float2 ma0 = __half22float2(mask_a[i2_0]);
                            const float2 ma1 = __half22float2(mask_a[i2_1]);
                            KQ_C[tc].x[0] += ma0.x + s_Ba[ba0];
                            KQ_C[tc].x[1] += ma0.y + s_Ba[ba0 - 1];
                            KQ_C[tc].x[4] += ma1.x + s_Ba[ba1];
                            KQ_C[tc].x[5] += ma1.y + s_Ba[ba1 - 1];

                            const int bb0 = ba0 + 8;
                            const int bb1 = ba0;
                            const float2 mb0 = __half22float2(mask_b[i2_0]);
                            const float2 mb1 = __half22float2(mask_b[i2_1]);
                            KQ_C[tc].x[2] += mb0.x + s_Bb[bb0];
                            KQ_C[tc].x[3] += mb0.y + s_Bb[bb0 - 1];
                            KQ_C[tc].x[6] += mb1.x + s_Bb[bb1];
                            KQ_C[tc].x[7] += mb1.y + s_Bb[bb1 - 1];
                        }
                    } else {
                        auto eval_bin = [&] __device__ (int row_in_warp, int j_smem, float sink_v, int bin) -> float {
                            if (bin < 0 || bin >= rel.n_bins) {
                                return 0.0f;
                            }
                            if (bin >= rel.n_ext) {
                                return -sink_v;
                            }
                            const int off = bin - warp_bin_base;
                            if (!all_beyond && unsigned(off) < unsigned(REL_SB_ROWS)) {
                                return s_B[row_in_warp * REL_SB_STRIDE + off];
                            }
                            return rel_dot16_ldg_smem_r(rel, tile_R + j_smem * 4, sink_v, bin);
                        };

#pragma unroll
                        for (int sub_tc = 0; sub_tc < 2; ++sub_tc) {
                            const int tc   = half_idx * 2 + sub_tc;
                            const int i0   = tc * T_C_KQ::J;
                            const int i2_0 = (i0 + l_k * 2) / 2;
                            const int i2_1 = i2_0 + 4;

                            // Row j_a (row_in_warp = l_n)
                            {
                                const float2 m0 = __half22float2(mask_a[i2_0]);
                                float add0 = m0.x, add1 = m0.y;
                                if (valid_a && (isfinite(m0.x) || isfinite(m0.y))) {
                                    const int k0 = 2 * i2_0;
                                    if constexpr (k_aligned) {
                                        const int2 bins = *reinterpret_cast<const int2 *>(bidx_a + k0);
                                        if (isfinite(m0.x)) add0 += eval_bin(l_n, j_a, sa, bins.x);
                                        if (isfinite(m0.y)) add1 += eval_bin(l_n, j_a, sa, bins.y);
                                    } else {
                                        if (k_VKQ_0 + k0 < ne11 && isfinite(m0.x))     add0 += eval_bin(l_n, j_a, sa, bidx_a[k0]);
                                        if (k_VKQ_0 + k0 + 1 < ne11 && isfinite(m0.y)) add1 += eval_bin(l_n, j_a, sa, bidx_a[k0 + 1]);
                                    }
                                }
                                KQ_C[tc].x[0] += add0;
                                KQ_C[tc].x[1] += add1;

                                const float2 m1 = __half22float2(mask_a[i2_1]);
                                float add4 = m1.x, add5 = m1.y;
                                if (valid_a && (isfinite(m1.x) || isfinite(m1.y))) {
                                    const int k0 = 2 * i2_1;
                                    if constexpr (k_aligned) {
                                        const int2 bins = *reinterpret_cast<const int2 *>(bidx_a + k0);
                                        if (isfinite(m1.x)) add4 += eval_bin(l_n, j_a, sa, bins.x);
                                        if (isfinite(m1.y)) add5 += eval_bin(l_n, j_a, sa, bins.y);
                                    } else {
                                        if (k_VKQ_0 + k0 < ne11 && isfinite(m1.x))     add4 += eval_bin(l_n, j_a, sa, bidx_a[k0]);
                                        if (k_VKQ_0 + k0 + 1 < ne11 && isfinite(m1.y)) add5 += eval_bin(l_n, j_a, sa, bidx_a[k0 + 1]);
                                    }
                                }
                                KQ_C[tc].x[4] += add4;
                                KQ_C[tc].x[5] += add5;
                            }
                            // Row j_b (row_in_warp = l_n + 8)
                            {
                                const float2 m0 = __half22float2(mask_b[i2_0]);
                                float add2 = m0.x, add3 = m0.y;
                                if (valid_b && (isfinite(m0.x) || isfinite(m0.y))) {
                                    const int k0 = 2 * i2_0;
                                    if constexpr (k_aligned) {
                                        const int2 bins = *reinterpret_cast<const int2 *>(bidx_b + k0);
                                        if (isfinite(m0.x)) add2 += eval_bin(l_n + 8, j_b, sb, bins.x);
                                        if (isfinite(m0.y)) add3 += eval_bin(l_n + 8, j_b, sb, bins.y);
                                    } else {
                                        if (k_VKQ_0 + k0 < ne11 && isfinite(m0.x))     add2 += eval_bin(l_n + 8, j_b, sb, bidx_b[k0]);
                                        if (k_VKQ_0 + k0 + 1 < ne11 && isfinite(m0.y)) add3 += eval_bin(l_n + 8, j_b, sb, bidx_b[k0 + 1]);
                                    }
                                }
                                KQ_C[tc].x[2] += add2;
                                KQ_C[tc].x[3] += add3;

                                const float2 m1 = __half22float2(mask_b[i2_1]);
                                float add6 = m1.x, add7 = m1.y;
                                if (valid_b && (isfinite(m1.x) || isfinite(m1.y))) {
                                    const int k0 = 2 * i2_1;
                                    if constexpr (k_aligned) {
                                        const int2 bins = *reinterpret_cast<const int2 *>(bidx_b + k0);
                                        if (isfinite(m1.x)) add6 += eval_bin(l_n + 8, j_b, sb, bins.x);
                                        if (isfinite(m1.y)) add7 += eval_bin(l_n + 8, j_b, sb, bins.y);
                                    } else {
                                        if (k_VKQ_0 + k0 < ne11 && isfinite(m1.x))     add6 += eval_bin(l_n + 8, j_b, sb, bidx_b[k0]);
                                        if (k_VKQ_0 + k0 + 1 < ne11 && isfinite(m1.y)) add7 += eval_bin(l_n + 8, j_b, sb, bidx_b[k0 + 1]);
                                    }
                                }
                                KQ_C[tc].x[6] += add6;
                                KQ_C[tc].x[7] += add7;
                            }
                        }
                    }
                    __syncwarp();
                }
#else
                const int q_lo = sequence * ne01 + jt * ncols1;
                const int q_hi = sequence * ne01 + min(jt * ncols1 + ncols1 - 1, ne01 - 1);
                const int k_hi = min(k_VKQ_0 + REL_NBATCH_FA - 1, ne11 - 1);
                // Inspect all 4 tile corners so both causal right-edges and SWA left-edges find valid bin bounds.
                const int b00 = rel.bias_idxs[int64_t(q_lo) * rel.n_keys + k_VKQ_0];
                const int b01 = rel.bias_idxs[int64_t(q_lo) * rel.n_keys + k_hi];
                const int b10 = rel.bias_idxs[int64_t(q_hi) * rel.n_keys + k_VKQ_0];
                const int b11 = rel.bias_idxs[int64_t(q_hi) * rel.n_keys + k_hi];
                int bin_lo_valid = rel.n_ext;
                int bin_hi_valid = -1;
                auto upd = [&](int b) {
                    if (b >= 0) {
                        if (b < bin_lo_valid) bin_lo_valid = b;
                        if (b < rel.n_ext && b > bin_hi_valid) bin_hi_valid = b;
                    }
                };
                upd(b00); upd(b01); upd(b10); upd(b11);
                const bool all_beyond = (bin_hi_valid < 0) && (b00 >= rel.n_ext || b00 < 0) &&
                                        (b01 >= rel.n_ext || b01 < 0) && (b10 >= rel.n_ext || b10 < 0) &&
                                        (b11 >= rel.n_ext || b11 < 0) && (bin_lo_valid >= rel.n_ext);
                const int bin_base = (bin_hi_valid >= 0) ? max(0, bin_hi_valid - (REL_SW_ROWS - 1)) : 0;

                float4 * s_W = reinterpret_cast<float4 *>(tile_K);
                if (!all_beyond) {
                    __syncthreads();
                    const int tid = threadIdx.y * 32 + threadIdx.x;
                    for (int rw = tid; rw < REL_SW_ROWS; rw += nwarps * 32) {
                        const int row = bin_base + rw;
                        if (row < rel.n_ext) {
                            const float4 * src = reinterpret_cast<const float4 *>(rel.w + int64_t(row) * 16);
                            float4 * dst_w = s_W + rw * REL_SW_STRIDE;
                            dst_w[0] = __ldg(src + 0);
                            dst_w[1] = __ldg(src + 1);
                            dst_w[2] = __ldg(src + 2);
                            dst_w[3] = __ldg(src + 3);
                        }
                    }
                    __syncthreads();
                }

                const int j_a     = threadIdx.y * 16 + (threadIdx.x >> 2);
                const int j_b     = j_a + 8;
                const int q_loc_a = jt * ncols1 + j_a;
                const int q_loc_b = jt * ncols1 + j_b;
                const int q_glb_a = sequence * ne01 + q_loc_a;
                const int q_glb_b = sequence * ne01 + q_loc_b;
                const bool valid_a = q_loc_a < ne01;
                const bool valid_b = q_loc_b < ne01;
                const float4 ra0 = tile_R[j_a * 4 + 0], ra1 = tile_R[j_a * 4 + 1], ra2 = tile_R[j_a * 4 + 2], ra3 = tile_R[j_a * 4 + 3];
                const float  sa  = tile_sink[j_a];
                const float4 rb0 = tile_R[j_b * 4 + 0], rb1 = tile_R[j_b * 4 + 1], rb2 = tile_R[j_b * 4 + 2], rb3 = tile_R[j_b * 4 + 3];
                const float  sb  = tile_sink[j_b];
                const int32_t * bidx_a = rel.bias_idxs + int64_t(q_glb_a) * rel.n_keys + k_VKQ_0;
                const int32_t * bidx_b = rel.bias_idxs + int64_t(q_glb_b) * rel.n_keys + k_VKQ_0;
                const half2 * mask_a = reinterpret_cast<const half2 *>(tile_mask) + j_a * (REL_STRIDE_M / 2);
                const half2 * mask_b = reinterpret_cast<const half2 *>(tile_mask) + j_b * (REL_STRIDE_M / 2);

#pragma unroll
                for (int i0 = 0; i0 < REL_NBATCH_FA; i0 += T_C_KQ::J) {
                    const int tc = i0 / T_C_KQ::J;
                    const int i2_0 = (i0 + (threadIdx.x & 3) * 2) / 2;
                    const int i2_1 = i2_0 + 4;
                    // Row j_a: l0 = 0 (i2_0) and l0 = 4 (i2_1)
                    {
                        const float2 m0 = __half22float2(mask_a[i2_0]);
                        float add0 = m0.x, add1 = m0.y;
                        if (valid_a && (isfinite(m0.x) || isfinite(m0.y))) {
                            const int k0 = 2 * i2_0;
                            if constexpr (k_aligned) {
                                const int2 bins = *reinterpret_cast<const int2 *>(bidx_a + k0);
                                if (isfinite(m0.x)) add0 += rel_dot16_from_w(rel, s_W, bin_base, !all_beyond, ra0, ra1, ra2, ra3, sa, bins.x);
                                if (isfinite(m0.y)) add1 += rel_dot16_from_w(rel, s_W, bin_base, !all_beyond, ra0, ra1, ra2, ra3, sa, bins.y);
                            } else {
                                if (k_VKQ_0 + k0 < ne11 && isfinite(m0.x)) add0 += rel_dot16_from_w(rel, s_W, bin_base, !all_beyond, ra0, ra1, ra2, ra3, sa, bidx_a[k0]);
                                if (k_VKQ_0 + k0 + 1 < ne11 && isfinite(m0.y)) add1 += rel_dot16_from_w(rel, s_W, bin_base, !all_beyond, ra0, ra1, ra2, ra3, sa, bidx_a[k0 + 1]);
                            }
                        }
                        KQ_C[tc].x[0] += add0;
                        KQ_C[tc].x[1] += add1;

                        const float2 m1 = __half22float2(mask_a[i2_1]);
                        float add4 = m1.x, add5 = m1.y;
                        if (valid_a && (isfinite(m1.x) || isfinite(m1.y))) {
                            const int k0 = 2 * i2_1;
                            if constexpr (k_aligned) {
                                const int2 bins = *reinterpret_cast<const int2 *>(bidx_a + k0);
                                if (isfinite(m1.x)) add4 += rel_dot16_from_w(rel, s_W, bin_base, !all_beyond, ra0, ra1, ra2, ra3, sa, bins.x);
                                if (isfinite(m1.y)) add5 += rel_dot16_from_w(rel, s_W, bin_base, !all_beyond, ra0, ra1, ra2, ra3, sa, bins.y);
                            } else {
                                if (k_VKQ_0 + k0 < ne11 && isfinite(m1.x)) add4 += rel_dot16_from_w(rel, s_W, bin_base, !all_beyond, ra0, ra1, ra2, ra3, sa, bidx_a[k0]);
                                if (k_VKQ_0 + k0 + 1 < ne11 && isfinite(m1.y)) add5 += rel_dot16_from_w(rel, s_W, bin_base, !all_beyond, ra0, ra1, ra2, ra3, sa, bidx_a[k0 + 1]);
                            }
                        }
                        KQ_C[tc].x[4] += add4;
                        KQ_C[tc].x[5] += add5;
                    }
                    // Row j_b: l0 = 2 (i2_0) and l0 = 6 (i2_1)
                    {
                        const float2 m0 = __half22float2(mask_b[i2_0]);
                        float add2 = m0.x, add3 = m0.y;
                        if (valid_b && (isfinite(m0.x) || isfinite(m0.y))) {
                            const int k0 = 2 * i2_0;
                            if constexpr (k_aligned) {
                                const int2 bins = *reinterpret_cast<const int2 *>(bidx_b + k0);
                                if (isfinite(m0.x)) add2 += rel_dot16_from_w(rel, s_W, bin_base, !all_beyond, rb0, rb1, rb2, rb3, sb, bins.x);
                                if (isfinite(m0.y)) add3 += rel_dot16_from_w(rel, s_W, bin_base, !all_beyond, rb0, rb1, rb2, rb3, sb, bins.y);
                            } else {
                                if (k_VKQ_0 + k0 < ne11 && isfinite(m0.x)) add2 += rel_dot16_from_w(rel, s_W, bin_base, !all_beyond, rb0, rb1, rb2, rb3, sb, bidx_b[k0]);
                                if (k_VKQ_0 + k0 + 1 < ne11 && isfinite(m0.y)) add3 += rel_dot16_from_w(rel, s_W, bin_base, !all_beyond, rb0, rb1, rb2, rb3, sb, bidx_b[k0 + 1]);
                            }
                        }
                        KQ_C[tc].x[2] += add2;
                        KQ_C[tc].x[3] += add3;

                        const float2 m1 = __half22float2(mask_b[i2_1]);
                        float add6 = m1.x, add7 = m1.y;
                        if (valid_b && (isfinite(m1.x) || isfinite(m1.y))) {
                            const int k0 = 2 * i2_1;
                            if constexpr (k_aligned) {
                                const int2 bins = *reinterpret_cast<const int2 *>(bidx_b + k0);
                                if (isfinite(m1.x)) add6 += rel_dot16_from_w(rel, s_W, bin_base, !all_beyond, rb0, rb1, rb2, rb3, sb, bins.x);
                                if (isfinite(m1.y)) add7 += rel_dot16_from_w(rel, s_W, bin_base, !all_beyond, rb0, rb1, rb2, rb3, sb, bins.y);
                            } else {
                                if (k_VKQ_0 + k0 < ne11 && isfinite(m1.x)) add6 += rel_dot16_from_w(rel, s_W, bin_base, !all_beyond, rb0, rb1, rb2, rb3, sb, bidx_b[k0]);
                                if (k_VKQ_0 + k0 + 1 < ne11 && isfinite(m1.y)) add7 += rel_dot16_from_w(rel, s_W, bin_base, !all_beyond, rb0, rb1, rb2, rb3, sb, bidx_b[k0 + 1]);
                            }
                        }
                        KQ_C[tc].x[6] += add6;
                        KQ_C[tc].x[7] += add7;
                    }
                }
#endif
            } else {
#pragma unroll
                for (int i0 = 0; i0 < REL_NBATCH_FA; i0 += T_C_KQ::J) {
#pragma unroll
                    for (int l0 = 0; l0 < T_C_KQ::ne; l0 += 2) {
                        const int i2 = (i0 + T_C_KQ::get_j(l0)) / 2;
                        const int j  = threadIdx.y * 16 + T_C_KQ::get_i(l0);
                        const float2 m2 = __half22float2(reinterpret_cast<const half2 *>(tile_mask)[j * (REL_STRIDE_M / 2) + i2]);

                        const int q_local  = jt * ncols1 + j;
                        const int q_global = sequence * ne01 + q_local;
                        const int k_col0   = k_VKQ_0 + 2 * i2;
                        const int k_col1   = k_col0 + 1;

                        float add0 = m2.x;
                        if (isfinite(m2.x) && q_local < ne01 && (k_aligned || k_col0 < ne11)) {
                            const int bin = rel.bias_idxs[int64_t(q_global) * rel.n_keys + k_col0];
                            if (bin >= 0 && bin < rel.n_bins) {
                                add0 += rel.bias[int64_t(q_global) * rel.query_stride + int64_t(head) * rel.n_bins + bin];
                            }
                        }
                        float add1 = m2.y;
                        if (isfinite(m2.y) && q_local < ne01 && (k_aligned || k_col1 < ne11)) {
                            const int bin = rel.bias_idxs[int64_t(q_global) * rel.n_keys + k_col1];
                            if (bin >= 0 && bin < rel.n_bins) {
                                add1 += rel.bias[int64_t(q_global) * rel.query_stride + int64_t(head) * rel.n_bins + bin];
                            }
                        }
                        KQ_C[i0 / T_C_KQ::J].x[l0 + 0] += add0;
                        KQ_C[i0 / T_C_KQ::J].x[l0 + 1] += add1;
                    }
                }
            }

            // Online softmax over the 64 keys.
            float KQ_max_new[2]    = {KQ_max[0], KQ_max[1]};
            float KQ_rowsum_add[2] = {0.0f, 0.0f};
#pragma unroll
            for (int k0 = 0; k0 < REL_NBATCH_FA; k0 += T_C_KQ::J) {
#pragma unroll
                for (int l = 0; l < T_C_KQ::ne; ++l) {
                    if (k_aligned || k0 + T_C_KQ::get_j(l) < k_VKQ_sup) {
                        const int KQ_idx = (l / 2) % 2;
                        KQ_max_new[KQ_idx] = fmaxf(KQ_max_new[KQ_idx], KQ_C[k0 / T_C_KQ::J].x[l] + FATTN_KQ_MAX_OFFSET);
                    }
                }
            }
#pragma unroll
            for (int col = 0; col < 2; ++col) {
                KQ_max_new[col] = fmaxf(KQ_max_new[col], __shfl_xor_sync(0xFFFFFFFFu, KQ_max_new[col], 2));
                KQ_max_new[col] = fmaxf(KQ_max_new[col], __shfl_xor_sync(0xFFFFFFFFu, KQ_max_new[col], 1));
            }
#pragma unroll
            for (int k0 = 0; k0 < REL_NBATCH_FA; k0 += T_C_KQ::J) {
#pragma unroll
                for (int l = 0; l < T_C_KQ::ne; ++l) {
                    if (k_aligned || k0 + T_C_KQ::get_j(l) < k_VKQ_sup) {
                        const int KQ_idx = (l / 2) % 2;
                        const float p = __expf(KQ_C[k0 / T_C_KQ::J].x[l] - KQ_max_new[KQ_idx]);
                        KQ_C[k0 / T_C_KQ::J].x[l] = p;
                        KQ_rowsum_add[KQ_idx] += p;
                    } else {
                        KQ_C[k0 / T_C_KQ::J].x[l] = 0.0f;
                    }
                }
            }

            float KQ_max_scale[2];
#pragma unroll
            for (int col = 0; col < 2; ++col) {
                const float diff = KQ_max[col] - KQ_max_new[col];
                KQ_max_scale[col] = __expf(diff);
                KQ_max[col] = KQ_max_new[col];
                *reinterpret_cast<uint32_t *>(&KQ_max_scale[col]) *= (diff >= SOFTMAX_FTZ_THRESHOLD);
                KQ_rowsum[col] = KQ_max_scale[col] * KQ_rowsum[col] + KQ_rowsum_add[col];
            }
#pragma unroll
            for (int col = 0; col < 2; ++col) {
                const half2 s_h2 = make_half2(KQ_max_scale[col], KQ_max_scale[col]);
#pragma unroll
                for (int i = 0; i < (REL_DV / 2) / T_C_VKQ::J; ++i) {
#pragma unroll
                    for (int l0 = 0; l0 < T_C_VKQ::ne; l0 += 2) {
                        VKQ_C[i].x[l0 + col] *= s_h2;
                    }
                }
            }

            T_B_VKQ B[REL_NBATCH_FA / (2 * T_B_VKQ::J)]; // 4 tiles
#pragma unroll
            for (int k = 0; k < REL_NBATCH_FA / (2 * T_B_VKQ::J); ++k) {
                B[k] = get_half2(KQ_C[k]);
            }

            if constexpr (k_aligned) {
                cp_async_wait_all();
                __syncthreads();
                if (!last_iter) {
                    rel_load_mask_tile<ncols1, nwarps, true, false>(
                        mask_h + k_VKQ_0 + REL_NBATCH_FA, tile_mask, stride_mask, REL_NBATCH_FA, jt * ncols1, ne01);
                    rel_load_kv_tile<nwarps, true, false>(
                        K_h2 + int64_t(k_VKQ_0 + REL_NBATCH_FA) * stride_K, tile_K, stride_K, REL_NBATCH_FA);
                }
            } else {
                __syncthreads();
                rel_load_kv_tile<nwarps, false, true>(
                    V_h2 + int64_t(k_VKQ_0) * stride_V, tile_V, stride_V, k_VKQ_sup);
                __syncthreads();
            }

            // P @ V -> VKQ_C[0..7]
#pragma unroll
            for (int i_VKQ_0 = 0; i_VKQ_0 < REL_DV; i_VKQ_0 += T_A_VKQ::I) {
#pragma unroll
                for (int k0 = 0; k0 < REL_NBATCH_FA / 2; k0 += T_A_VKQ::J) {
                    T_A_VKQ A;
                    load_ldmatrix_trans_swizzled<REL_STRIDE_KV>(A, tile_V, 2 * k0 * REL_STRIDE_KV + i_VKQ_0 / 2);
                    mma(VKQ_C[i_VKQ_0 / T_A_VKQ::I], B[k0 / T_A_VKQ::J], A);
                }
            }

            if constexpr (!k_aligned) {
                __syncthreads();
            }
        }
    }

    __syncthreads();

    // Finalize rowsums.
#pragma unroll
    for (int col = 0; col < 2; ++col) {
        KQ_rowsum[col] += __shfl_xor_sync(0xFFFFFFFFu, KQ_rowsum[col], 2);
        KQ_rowsum[col] += __shfl_xor_sync(0xFFFFFFFFu, KQ_rowsum[col], 1);
    }

    // Apply attention sinks (e.g. Inkling-2 zero_sinks = 0.0f).
    if (sinks_attn_ptr) {
        const float sink = sinks_attn_ptr[head];
        float KQ_max_scale[2];
#pragma unroll
        for (int col = 0; col < 2; ++col) {
            const float KQ_max_new = fmaxf(KQ_max[col], sink);
            const float diff       = KQ_max[col] - KQ_max_new;
            KQ_max_scale[col] = __expf(diff);
            KQ_max[col]       = KQ_max_new;
            *reinterpret_cast<uint32_t *>(&KQ_max_scale[col]) *= (diff >= SOFTMAX_FTZ_THRESHOLD);
            KQ_rowsum[col] = KQ_max_scale[col] * KQ_rowsum[col] + __expf(sink - KQ_max_new);
        }
#pragma unroll
        for (int col = 0; col < 2; ++col) {
            const half2 s_h2 = make_half2(KQ_max_scale[col], KQ_max_scale[col]);
#pragma unroll
            for (int i = 0; i < (REL_DV / 2) / T_C_VKQ::J; ++i) {
#pragma unroll
                for (int l0 = 0; l0 < T_C_VKQ::ne; l0 += 2) {
                    VKQ_C[i].x[l0 + col] *= s_h2;
                }
            }
        }
    }

    // Stage VKQ_C + rowsums into tile_Q (68 half2 stride: [0..63] data, [64..65] float rowsum).
    {
        const int j0 = threadIdx.y * 16;
#pragma unroll
        for (int k1 = 0; k1 < REL_DV / 2; k1 += T_C_VKQ::J) {
#pragma unroll
            for (int l = 0; l < T_C_VKQ::ne; ++l) {
                const int j = j0 + T_C_VKQ::get_i(l);
                const int k = k1 + T_C_VKQ::get_j(l);
                tile_Q[j * REL_STRIDE_Q + k] = VKQ_C[k1 / T_C_VKQ::J].x[l];
            }
        }
        if ((threadIdx.x & 3) == 0) {
            const int j_a = j0 + (threadIdx.x >> 2);
            const int j_b = j_a + 8;
            *reinterpret_cast<float *>(tile_Q + j_a * REL_STRIDE_Q + REL_DV / 2) = KQ_rowsum[0];
            *reinterpret_cast<float *>(tile_Q + j_b * REL_STRIDE_Q + REL_DV / 2) = KQ_rowsum[1];
        }
    }

    __syncthreads();

    // Coalesced float2 writeback to dstk[((jt*ncols1 + j) * ne02) * (DV/2) + k].
    {
        const int tid = threadIdx.y * 32 + threadIdx.x;
        for (int idx = tid; idx < ncols1 * (REL_DV / 2); idx += nwarps * 32) {
            const int j = idx / (REL_DV / 2);
            const int k = idx % (REL_DV / 2);
            if (jt * ncols1 + j < ne01) {
                const float rowsum = *reinterpret_cast<const float *>(tile_Q + j * REL_STRIDE_Q + REL_DV / 2);
                float2 val = make_float2(0.0f, 0.0f);
                if (rowsum != 0.0f) {
                    const float inv = 1.0f / rowsum;
                    const float2 raw = __half22float2(tile_Q[j * REL_STRIDE_Q + k]);
                    val.x = raw.x * inv;
                    val.y = raw.y * inv;
                }
                const int64_t out_off = int64_t(jt * ncols1 + j) * ne02 * (REL_DV / 2) + k;
                if (gate_mul) {
                    const float2 gv = gate_mul[out_off];
                    val.x *= gv.x;
                    val.y *= gv.y;
                }
                dstk[out_off] = val;
            }
        }
    }
#else
    GGML_UNUSED_VARS(Q_ptr, K_ptr, V_ptr, mask_ptr, sinks_attn_ptr, KV_minmax_ptr, gate_mul_in_ptr, dst_ptr, scale,
        ne01, ne02, ne11, ne12, ne33, nb01, nb02, nb03, nb11, nb12, nb13, nb21, nb22, nb23, nb31, nb33, rel);
    NO_DEVICE_CODE;
#endif
}

template <int ncols1, int nwarps, bool on_the_fly>
static void launch_rel_kernel_impl(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * Q, const ggml_tensor * K, const ggml_tensor * V,
        const ggml_tensor * mask, const ggml_tensor * sinks_attn,
        const ggml_tensor * gate_mul, ggml_tensor * dst,
        const float scale, const rel_bias_dev_args & rel,
        const bool has_clip, const bool has_clip_w, const bool has_clip_f,
        ggml_cuda_fattn_kv_minmax_cache * kv_cache) {
    cudaStream_t stream = ctx.stream();
    const int iter_j = int((Q->ne[1] + ncols1 - 1) / ncols1);
    const int iter_k = int((K->ne[1] + REL_NBATCH_FA - 1) / REL_NBATCH_FA);
    const bool k_aligned = (K->ne[1] % REL_NBATCH_FA == 0);
    const int n_mm = iter_j * int(mask->ne[3]);

    const bool mask_immutable =
        (mask->op == GGML_OP_NONE || mask->op == GGML_OP_KQ_MASK_POS) ||
        (mask->view_src != nullptr &&
         (mask->view_src->op == GGML_OP_NONE || mask->view_src->op == GGML_OP_KQ_MASK_POS));

    ggml_cuda_pool_alloc<int2> kv_minmax_local(ctx.pool());
    int2 * kv_minmax_ptr = nullptr;
    if (kv_cache && mask_immutable) {
        for (int e_i = 0; e_i < kv_cache->n_entries; ++e_i) {
            const auto & e = kv_cache->entries[e_i];
            if (e.mask_data == mask->data && e.ne01 == Q->ne[1] && e.ne11 == K->ne[1] &&
                    e.ne33 == mask->ne[3] && e.nb1 == mask->nb[1] && e.nb3 == mask->nb[3] &&
                    e.ncols1 == ncols1) {
                kv_minmax_ptr = e.ptr;
                break;
            }
        }
    }
    if (!kv_minmax_ptr) {
        if (kv_cache && mask_immutable &&
                kv_cache->n_entries < ggml_cuda_fattn_kv_minmax_cache::MAX_SLOTS &&
                n_mm <= kv_cache->slot_cap_elems &&
                kv_cache->slot_ptrs[kv_cache->n_entries] != nullptr) {
            auto & e = kv_cache->entries[kv_cache->n_entries];
            e.mask_data = mask->data;
            e.ne01      = Q->ne[1];
            e.ne11      = K->ne[1];
            e.ne33      = mask->ne[3];
            e.nb1       = mask->nb[1];
            e.nb3       = mask->nb[3];
            e.ncols1    = ncols1;
            e.ptr       = kv_cache->slot_ptrs[kv_cache->n_entries];
            kv_cache->n_entries++;
            kv_minmax_ptr = e.ptr;
        } else {
            kv_minmax_local.alloc(size_t(n_mm));
            kv_minmax_ptr = kv_minmax_local.ptr;
        }
        flash_attn_mask_to_KV_minmax_init<<<(n_mm + 127) / 128, 128, 0, stream>>>(
            kv_minmax_ptr, n_mm, iter_k);
        const dim3 grid_mm(iter_j, iter_k, int(mask->ne[3]));
        flash_attn_mask_to_KV_minmax_2d<ncols1><<<grid_mm, 32, 0, stream>>>(
            (const half *) mask->data, kv_minmax_ptr,
            int(Q->ne[1]), int(K->ne[1]),
            mask->nb[1] / sizeof(half), mask->nb[3] / sizeof(half));
        CUDA_CHECK(cudaGetLastError());
    }

    const size_t nbytes_shared =
        (2 * REL_NBATCH_FA * REL_STRIDE_KV) * sizeof(half2) +
        (ncols1 * REL_STRIDE_M) * sizeof(half) +
        (on_the_fly ? (ncols1 * 4 * sizeof(float4) + ncols1 * sizeof(float)) : 0);

    const dim3 grid(iter_j, int(Q->ne[2]), int(Q->ne[3]));
    const dim3 block(32, nwarps, 1);

    auto launch = [&](auto kernel) {
        CUDA_SET_SHARED_MEMORY_LIMIT(kernel, nbytes_shared);
        const ggml_cuda_kernel_launch_params params(grid, block, nbytes_shared, stream);
        ggml_cuda_kernel_launch(kernel, params,
            (const char *) Q->data,
            (const char *) K->data,
            (const char *) V->data,
            (const char *) mask->data,
            sinks_attn ? (const float *) sinks_attn->data : nullptr,
            kv_minmax_ptr,
            gate_mul ? (const float *) gate_mul->data : nullptr,
            (float *) dst->data,
            scale,
            int32_t(Q->ne[1]), int32_t(Q->ne[2]), int32_t(K->ne[1]), int32_t(K->ne[2]), int32_t(mask->ne[3]),
            int32_t(Q->nb[1]), int32_t(Q->nb[2]), int64_t(Q->nb[3]),
            int32_t(K->nb[1]), int32_t(K->nb[2]), int64_t(K->nb[3]),
            int32_t(V->nb[1]), int32_t(V->nb[2]), int64_t(V->nb[3]),
            int32_t(mask->nb[1]), int64_t(mask->nb[3]),
            rel);
    };

    if constexpr (on_the_fly) {
        if (k_aligned) {
            if (!has_clip) {
                launch(flash_attn_ext_f16_rel_kernel<ncols1, nwarps, true, false, false, false, true>);
            } else if (has_clip_w && has_clip_f) {
                launch(flash_attn_ext_f16_rel_kernel<ncols1, nwarps, true, true, true, true, true>);
            } else if (has_clip_w) {
                launch(flash_attn_ext_f16_rel_kernel<ncols1, nwarps, true, true, true, false, true>);
            } else if (has_clip_f) {
                launch(flash_attn_ext_f16_rel_kernel<ncols1, nwarps, true, true, false, true, true>);
            } else {
                launch(flash_attn_ext_f16_rel_kernel<ncols1, nwarps, true, true, false, false, true>);
            }
        } else {
            if (!has_clip) {
                launch(flash_attn_ext_f16_rel_kernel<ncols1, nwarps, true, false, false, false, false>);
            } else if (has_clip_w && has_clip_f) {
                launch(flash_attn_ext_f16_rel_kernel<ncols1, nwarps, true, true, true, true, false>);
            } else if (has_clip_w) {
                launch(flash_attn_ext_f16_rel_kernel<ncols1, nwarps, true, true, true, false, false>);
            } else if (has_clip_f) {
                launch(flash_attn_ext_f16_rel_kernel<ncols1, nwarps, true, true, false, true, false>);
            } else {
                launch(flash_attn_ext_f16_rel_kernel<ncols1, nwarps, true, true, false, false, false>);
            }
        }
    } else {
        if (k_aligned) {
            launch(flash_attn_ext_f16_rel_kernel<ncols1, nwarps, false, false, false, false, true>);
        } else {
            launch(flash_attn_ext_f16_rel_kernel<ncols1, nwarps, false, false, false, false, false>);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

bool ggml_cuda_flash_attn_ext_mma_f16_rel_supported(
        const int device,
        const ggml_tensor * dst,
        const ggml_cuda_fattn_rel_bias_onfly * onfly) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA) || !defined(FLASH_ATTN_AVAILABLE)
    GGML_UNUSED_VARS(device, dst, onfly);
    return false;
#else
    const int cc = ggml_cuda_info().devices[device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || !turing_mma_available(cc)) {
        return false;
    }
    if (ggml_cuda_info().devices[device].smpbo < 48 * 1024) {
        return false;
    }
    if (!dst || dst->op != GGML_OP_FLASH_ATTN_EXT || !ggml_flash_attn_ext_bias_is_indexed(dst)) {
        return false;
    }

    float max_bias = 0.0f;
    float logit_softcap = 0.0f;
    std::memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    std::memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f) {
        return false;
    }

    const ggml_tensor * Q         = dst->src[0];
    const ggml_tensor * K         = dst->src[1];
    const ggml_tensor * V         = dst->src[2];
    const ggml_tensor * mask      = dst->src[3];
    const ggml_tensor * sinks     = dst->src[4];
    const ggml_tensor * bias      = dst->src[6];
    const ggml_tensor * bias_idxs = dst->src[7];

    if (!Q || !K || !V || !mask || !bias || !bias_idxs) {
        return false;
    }
    if (Q->type != GGML_TYPE_F32 || K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16 ||
            mask->type != GGML_TYPE_F16 || dst->type != GGML_TYPE_F32 ||
            bias->type != GGML_TYPE_F32 || bias_idxs->type != GGML_TYPE_I32 ||
            (sinks && (sinks->type != GGML_TYPE_F32 || !ggml_is_contiguous(sinks) || sinks->ne[0] < Q->ne[2]))) {
        return false;
    }
    if (Q->ne[0] != REL_DKQ || K->ne[0] != REL_DKQ || V->ne[0] != REL_DV || dst->ne[0] != REL_DV) {
        return false;
    }
    if (Q->ne[1] < 2 || K->ne[1] < 1 || K->ne[1] != V->ne[1] || K->ne[2] != V->ne[2] ||
            Q->ne[2] % K->ne[2] != 0 || Q->ne[3] != K->ne[3] || Q->ne[3] != V->ne[3]) {
        return false;
    }
    if (mask->ne[0] != K->ne[1] || mask->ne[1] < Q->ne[1] || mask->ne[2] != 1 ||
            (mask->ne[3] != 1 && mask->ne[3] != Q->ne[3])) {
        return false;
    }
    if (!ggml_is_contiguous(dst) || !ggml_is_contiguous(bias_idxs) || bias_idxs->ne[0] != K->ne[1] ||
            bias_idxs->ne[1] < Q->ne[1] * Q->ne[3]) {
        return false;
    }
    if (Q->nb[0] != sizeof(float) || (Q->nb[1] % sizeof(float2)) != 0 || (Q->nb[2] % sizeof(float2)) != 0 || (Q->nb[3] % sizeof(float2)) != 0 ||
            K->nb[0] != sizeof(half) || (K->nb[1] % 16) != 0 || (K->nb[2] % 16) != 0 || (K->nb[3] % 16) != 0 ||
            V->nb[0] != sizeof(half) || (V->nb[1] % 16) != 0 || (V->nb[2] % 16) != 0 || (V->nb[3] % 16) != 0 ||
            mask->nb[0] != sizeof(half) || (mask->nb[1] % 16) != 0 || (mask->nb[3] % 16) != 0) {
        return false;
    }
    if (K->ne[1] % REL_NBATCH_FA == 0) {
        if ((uintptr_t(K->data) & 15) != 0 || (uintptr_t(V->data) & 15) != 0 ||
                (uintptr_t(mask->data) & 15) != 0 || (uintptr_t(bias_idxs->data) & 7) != 0) {
            return false;
        }
    }
    if (Q->ne[1] > 65535 * 64 || Q->ne[2] > 65535 || Q->ne[3] > 65535) {
        return false;
    }

    if (onfly) {
        const ggml_tensor * w = onfly->w;
        const ggml_tensor * r = onfly->r;
        const ggml_tensor * rs = onfly->sinks;
        const int64_t T_total = Q->ne[1] * Q->ne[3];
        if (!w || !r || !rs ||
                w->type != GGML_TYPE_F32 || r->type != GGML_TYPE_F32 || rs->type != GGML_TYPE_F32 ||
                !ggml_is_contiguous(w) || !ggml_is_contiguous(r) || !ggml_is_contiguous(rs) ||
                w->ne[0] != 16 || r->ne[0] != 16 || r->ne[1] != Q->ne[2] || r->ne[2] != T_total ||
                ggml_nelements(rs) != Q->ne[2] * T_total ||
                bias->ne[0] != w->ne[1] + 1 || bias->ne[1] != Q->ne[2] || bias->ne[2] != T_total) {
            return false;
        }
        const void * r_ptr = onfly->r_data ? onfly->r_data : r->data;
        if (((uintptr_t(w->data) | uintptr_t(r_ptr)) & 15) != 0) {
            return false;
        }
        if (onfly->clip_w) {
            if (onfly->clip_w->type != GGML_TYPE_F32 ||
                    (uintptr_t(onfly->clip_w->data) & 15) != 0 ||
                    (onfly->clip_w->nb[1] & 15) != 0 || (onfly->clip_w->nb[2] & 15) != 0) {
                return false;
            }
        }
        if (onfly->clip_f && onfly->clip_f->type != GGML_TYPE_F32) {
            return false;
        }
    } else {
        if (!ggml_is_contiguous(bias) || bias->ne[1] != Q->ne[2]) {
            return false;
        }
    }

    return true;
#endif
}

void ggml_cuda_flash_attn_ext_mma_f16_rel(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * dst,
        const ggml_cuda_fattn_rel_bias_onfly * onfly,
        const ggml_tensor * gate_mul,
        ggml_tensor * out_dst,
        ggml_cuda_fattn_kv_minmax_cache * kv_cache) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA) || !defined(FLASH_ATTN_AVAILABLE)
    GGML_UNUSED_VARS(ctx, dst, onfly, gate_mul, out_dst, kv_cache);
    GGML_ABORT("fattn-mma-f16-rel is NVIDIA CUDA only");
#else
    const ggml_tensor * Q          = dst->src[0];
    const ggml_tensor * K          = dst->src[1];
    const ggml_tensor * V          = dst->src[2];
    const ggml_tensor * mask       = dst->src[3];
    const ggml_tensor * sinks_attn = dst->src[4];
    const ggml_tensor * bias       = dst->src[6];
    const ggml_tensor * bias_idxs  = dst->src[7];
    ggml_tensor * write_dst        = out_dst ? out_dst : dst;

    float scale = 1.0f;
    std::memcpy(&scale, (const float *) dst->op_params + 0, sizeof(float));

    rel_bias_dev_args rel = {};
    rel.bias_idxs    = (const int32_t *) bias_idxs->data;
    rel.n_bins       = bias->ne[0];
    rel.n_keys       = bias_idxs->ne[0];
    rel.query_stride = bias->ne[0] * bias->ne[1];
    rel.n_head       = int32_t(Q->ne[2]);

    bool has_clip   = false;
    bool has_clip_w = false;
    bool has_clip_f = false;

    if (onfly) {
        rel.w          = (const float *) onfly->w->data;
        rel.r          = (const float *) (onfly->r_data ? onfly->r_data : onfly->r->data);
        rel.sinks      = (const float *) (onfly->sinks_data ? onfly->sinks_data : onfly->sinks->data);
        rel.n_ext      = int32_t(onfly->w->ne[1]);
        rel.clip_w     = onfly->clip_w ? (const float *) onfly->clip_w->data : nullptr;
        rel.clip_f     = onfly->clip_f ? (const float *) onfly->clip_f->data : nullptr;
        rel.clip_w_s1  = (onfly->clip_w && onfly->clip_w->ne[1] > 1) ? (onfly->clip_w->nb[1] / sizeof(float)) : 0;
        rel.clip_w_s2  = (onfly->clip_w && onfly->clip_w->ne[2] > 1) ? (onfly->clip_w->nb[2] / sizeof(float)) : 0;
        rel.clip_f_s2  = (onfly->clip_f && onfly->clip_f->ne[2] > 1) ? (onfly->clip_f->nb[2] / sizeof(float)) : 0;
        rel.clip_eps   = onfly->clip_eps;
        rel.clip_scale = onfly->clip_scale;
        rel.clip_bias  = onfly->clip_bias;
        has_clip       = onfly->has_clip;
        has_clip_w     = onfly->clip_w != nullptr;
        has_clip_f     = onfly->clip_f != nullptr;
    } else {
        rel.bias = (const float *) bias->data;
    }

    const int64_t nq = Q->ne[1];
    if (onfly) {
        if (nq > 32) {
            launch_rel_kernel_impl<64, 4, true>(ctx, Q, K, V, mask, sinks_attn, gate_mul, write_dst, scale, rel, has_clip, has_clip_w, has_clip_f, kv_cache);
        } else if (nq > 16) {
            launch_rel_kernel_impl<32, 2, true>(ctx, Q, K, V, mask, sinks_attn, gate_mul, write_dst, scale, rel, has_clip, has_clip_w, has_clip_f, kv_cache);
        } else {
            launch_rel_kernel_impl<16, 1, true>(ctx, Q, K, V, mask, sinks_attn, gate_mul, write_dst, scale, rel, has_clip, has_clip_w, has_clip_f, kv_cache);
        }
    } else {
        if (nq > 32) {
            launch_rel_kernel_impl<64, 4, false>(ctx, Q, K, V, mask, sinks_attn, gate_mul, write_dst, scale, rel, false, false, false, kv_cache);
        } else if (nq > 16) {
            launch_rel_kernel_impl<32, 2, false>(ctx, Q, K, V, mask, sinks_attn, gate_mul, write_dst, scale, rel, false, false, false, kv_cache);
        } else {
            launch_rel_kernel_impl<16, 1, false>(ctx, Q, K, V, mask, sinks_attn, gate_mul, write_dst, scale, rel, false, false, false, kv_cache);
        }
    }
#endif
}
