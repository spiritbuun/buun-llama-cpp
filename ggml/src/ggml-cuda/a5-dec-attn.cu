// a5 (GGML_A5_DEC_ATTN=1): decode attention for one query token per stream (Qwen4: D 256, 8 q heads per K/V head, f16 K/V).
//
// Flash-decoding over a thread-block cluster: for each (stream, K/V head) a cluster of nch CTAs splits the stream's valid
// cells (the KQ mask's extent), each CTA runs an online softmax over its share and the partials meet in distributed shared
// memory, so there is neither a stream-K fixup kernel nor a global round trip. Inside a CTA every warp takes 16-cell
// sub-tiles: S^T = K Q^T (mma m16n8k16, the 8 heads are the n dimension), P to f16, O^T += V^T P (V^T through
// ldmatrix.trans). Numerics follow flash_attn_ext_f16: Q * scale in f16, f32 scores and accumulators, f16 P, the
// FATTN_KQ_MAX_OFFSET max offset; only the summation order differs.

#include "a5-dec-attn.cuh"
#include "fattn-common.cuh"
#include "cp-async.cuh"

#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
bool ggml_cuda_a5_dec_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_UNUSED_VARS(ctx, dst);
    return false;
}
#else

#include <cooperative_groups.h>
namespace cg = cooperative_groups;

namespace {

constexpr int A5D_D      = 256;
constexpr int A5D_G      = 8;    // q heads per K/V head
constexpr int A5D_NW     = 4;
constexpr int A5D_NT     = A5D_NW * 32;
constexpr int A5D_SUB    = 16;   // cells per warp sub-tile
constexpr int A5D_PSUB   = 5;    // sub-tiles per staged piece
constexpr int A5D_PIECE  = A5D_PSUB * A5D_SUB;
constexpr int A5D_STRIDE = A5D_D + 8; // halves per staged row (ldmatrix rows in distinct 16 B bank groups)
constexpr int A5D_MAXCH  = 8;

struct a5d_params {
    const float * Q;  const char * K; const char * V; const half * M; float * dst;
    int64_t nbq2, nbq3;          // Q bytes: head, stream (one token per stream)
    int64_t nbk1, nbk2, nbk3;    // K bytes: cell, head, stream
    int64_t nbv1, nbv2, nbv3;
    int64_t nbm3;                // mask bytes per stream
    int     n_kv, n_head, nch;
    float   scale;
    int     dbg;                 // A5_DEC_DBG (measurement only): 1 no mask scan, 2 no cluster combine
    float * part;                // [n_stream*n_hkv][nch][2*8 + 8*256]: m, l, O of each CTA (non-cluster combine)
    unsigned int * cnt;          // [n_stream*n_hkv] arrival counters, zero between launches
};

static __device__ __forceinline__ void a5d_mma(float (&c)[4], const uint32_t a0, const uint32_t a1, const uint32_t a2,
        const uint32_t a3, const uint32_t b0, const uint32_t b1) {
#if defined(TURING_MMA_AVAILABLE)
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    GGML_UNUSED_VARS(c, a0, a1, a2, a3, b0, b1);
    NO_DEVICE_CODE;
#endif
}

static __device__ __forceinline__ void a5d_ldsm_x4(uint32_t (&r)[4], const half * p) {
#if defined(TURING_MMA_AVAILABLE)
    const unsigned a = ggml_cuda_cvta_generic_to_shared((void *) p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
#else
    GGML_UNUSED_VARS(r, p);
    NO_DEVICE_CODE;
#endif
}

static __device__ __forceinline__ void a5d_ldsm_x4_t(uint32_t (&r)[4], const half * p) {
#if defined(TURING_MMA_AVAILABLE)
    const unsigned a = ggml_cuda_cvta_generic_to_shared((void *) p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
#else
    GGML_UNUSED_VARS(r, p);
    NO_DEVICE_CODE;
#endif
}

template <bool clustered>
static __global__ void __launch_bounds__(A5D_NT, 1) a5_dec_attn_kernel(const a5d_params p) {
#if defined(TURING_MMA_AVAILABLE) && defined(CP_ASYNC_AVAILABLE)
    extern __shared__ __align__(16) half a5d_smem[];
    half * Ks = a5d_smem;                               // [A5D_PIECE][A5D_STRIDE]
    half * Vs = a5d_smem + A5D_PIECE * A5D_STRIDE;      // [A5D_PIECE][A5D_STRIDE]
    __shared__ __align__(16) half  Pt[A5D_NW][A5D_G][A5D_SUB + 8];  // P^T of a warp's sub-tile
    __shared__ float cta_O[A5D_G][A5D_D];               // CTA partial (unnormalized, relative to cta_m)
    __shared__ float cta_m[A5D_G], cta_l[A5D_G];
    __shared__ float w_m[A5D_NW][A5D_G], w_l[A5D_NW][A5D_G];
    __shared__ int   s_last;

    const int rank = (int) blockIdx.x;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int hkv = blockIdx.y, s = blockIdx.z;

    ggml_cuda_pdl_sync();

    // Q^T fragments (k = dim, n = head g): b0 dims 16kc + 2t, +1; b1 dims 16kc + 2t + 8, +9; Q * scale in f16 like FA
    uint32_t qb[A5D_D/16][2];
    {
        const float * qh = (const float *) ((const char *) p.Q + (int64_t) (hkv*A5D_G + g)*p.nbq2 + (int64_t) s*p.nbq3);
        const half2 sc = __float2half2_rn(p.scale);
#pragma unroll
        for (int kc = 0; kc < A5D_D/16; ++kc) {
            const float2 x0 = *(const float2 *) (qh + 16*kc + 2*t);
            const float2 x1 = *(const float2 *) (qh + 16*kc + 2*t + 8);
            const half2 h0 = __hmul2(sc, __floats2half2_rn(x0.x, x0.y));
            const half2 h1 = __hmul2(sc, __floats2half2_rn(x1.x, x1.y));
            qb[kc][0] = *(const uint32_t *) &h0;
            qb[kc][1] = *(const uint32_t *) &h1;
        }
    }

    const half * mrow = (const half *) ((const char *) p.M + (int64_t) s * p.nbm3);
    // the valid extent: one past the last finite mask cell
    if (tid == 0) s_last = -1;
    __syncthreads();
    {
        int last = -1;
        for (int c = tid; c < p.n_kv; c += A5D_NT) {
            if ((__half_as_ushort(mrow[c]) & 0x7C00u) != 0x7C00u) { // finite
                last = c;
            }
        }
        for (int o = 16; o > 0; o >>= 1) last = max(last, __shfl_xor_sync(0xFFFFFFFFu, last, o));
        if (lane == 0) atomicMax(&s_last, last);
    }
    __syncthreads();
    const int n_valid = (p.dbg & 1) ? p.n_kv : s_last + 1;
    const int n_sub   = (n_valid + A5D_SUB - 1) / A5D_SUB;
    const int sub0    = (int) ((int64_t) n_sub * rank / p.nch);
    const int sub1    = (int) ((int64_t) n_sub * (rank + 1) / p.nch);

    float O[A5D_D/16][4];
#pragma unroll
    for (int mt = 0; mt < A5D_D/16; ++mt) O[mt][0] = O[mt][1] = O[mt][2] = O[mt][3] = 0.0f;
    float m0 = -FLT_MAX/2.0f, m1 = -FLT_MAX/2.0f; // running max of heads 2t, 2t+1 (as FA initializes it)
    float l0 = 0.0f, l1 = 0.0f;                   // this lane's partial row sums

    const char * Kb = p.K + (int64_t) hkv*p.nbk2 + (int64_t) s*p.nbk3;
    const char * Vb = p.V + (int64_t) hkv*p.nbv2 + (int64_t) s*p.nbv3;

    for (int ps = sub0; ps < sub1; ps += A5D_PSUB) {
        const int nps = min(A5D_PSUB, sub1 - ps);
        const int c0  = ps * A5D_SUB;
        __syncthreads(); // the previous piece's sub-tiles are done with Ks / Vs
        for (int i = tid; i < nps * A5D_SUB * 32; i += A5D_NT) {
            const int r = i >> 5, ch = i & 31;
            const int c = c0 + r;
            half * kd = Ks + r*A5D_STRIDE + 8*ch;
            half * vd = Vs + r*A5D_STRIDE + 8*ch;
            if (c < n_valid) {
                cp_async_cg_16<0>(ggml_cuda_cvta_generic_to_shared(kd), Kb + (int64_t) c*p.nbk1 + 16*ch);
                cp_async_cg_16<0>(ggml_cuda_cvta_generic_to_shared(vd), Vb + (int64_t) c*p.nbv1 + 16*ch);
            } else {
                *(uint4 *) kd = make_uint4(0u, 0u, 0u, 0u);
                *(uint4 *) vd = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        cp_async_wait_all();
        __syncthreads();

        for (int st = warp; st < nps; st += A5D_NW) {
            const half * kt = Ks + st*A5D_SUB*A5D_STRIDE;
            const half * vt = Vs + st*A5D_SUB*A5D_STRIDE;
            // S^T [16 cells x 8 heads]
            float S[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            {
                const half * a_row = kt + ((lane & 7) + ((lane >> 3) & 1)*8)*A5D_STRIDE + (lane >> 4)*8;
#pragma unroll
                for (int kc = 0; kc < A5D_D/16; ++kc) {
                    uint32_t a[4];
                    a5d_ldsm_x4(a, a_row + 16*kc);
                    a5d_mma(S, a[0], a[1], a[2], a[3], qb[kc][0], qb[kc][1]);
                }
            }
            const int ca = c0 + st*A5D_SUB + g, cb = ca + 8;
            const float ma = ca < n_valid ? __half2float(mrow[ca]) : -INFINITY;
            const float mb = cb < n_valid ? __half2float(mrow[cb]) : -INFINITY;
            S[0] += ma; S[1] += ma; S[2] += mb; S[3] += mb;
            // column (head) max over the 16 cells: lanes with the same t
            float x0 = fmaxf(S[0], S[2]) + FATTN_KQ_MAX_OFFSET, x1 = fmaxf(S[1], S[3]) + FATTN_KQ_MAX_OFFSET;
#pragma unroll
            for (int o = 4; o <= 16; o <<= 1) {
                x0 = fmaxf(x0, __shfl_xor_sync(0xFFFFFFFFu, x0, o));
                x1 = fmaxf(x1, __shfl_xor_sync(0xFFFFFFFFu, x1, o));
            }
            const float mn0 = fmaxf(m0, x0), mn1 = fmaxf(m1, x1);
            const float d0 = m0 - mn0, d1 = m1 - mn1;
            const float f0 = d0 >= SOFTMAX_FTZ_THRESHOLD ? expf(d0) : 0.0f;
            const float f1 = d1 >= SOFTMAX_FTZ_THRESHOLD ? expf(d1) : 0.0f;
            m0 = mn0; m1 = mn1;
            l0 *= f0; l1 *= f1;
#pragma unroll
            for (int mt = 0; mt < A5D_D/16; ++mt) {
                O[mt][0] *= f0; O[mt][1] *= f1; O[mt][2] *= f0; O[mt][3] *= f1;
            }
            const float p00 = expf(S[0] - m0), p01 = expf(S[1] - m1), p10 = expf(S[2] - m0), p11 = expf(S[3] - m1);
            l0 += p00 + p10; l1 += p01 + p11;
            Pt[warp][2*t    ][g]     = __float2half(p00);
            Pt[warp][2*t + 1][g]     = __float2half(p01);
            Pt[warp][2*t    ][g + 8] = __float2half(p10);
            Pt[warp][2*t + 1][g + 8] = __float2half(p11);
            __syncwarp();
            const uint32_t b0 = *(const uint32_t *) &Pt[warp][g][2*t];
            const uint32_t b1 = *(const uint32_t *) &Pt[warp][g][2*t + 8];
            // O^T [256 dims x 8 heads] += V^T [dims x 16 cells] P [16 cells x 8 heads]
            const half * v_row = vt + ((lane & 7) + (lane >> 4)*8)*A5D_STRIDE + ((lane >> 3) & 1)*8;
#pragma unroll
            for (int mt = 0; mt < A5D_D/16; ++mt) {
                uint32_t a[4];
                a5d_ldsm_x4_t(a, v_row + 16*mt);
                a5d_mma(O[mt], a[0], a[1], a[2], a[3], b0, b1);
            }
            __syncwarp();
        }
    }

    // row sums of heads 2t, 2t+1 over the warp
#pragma unroll
    for (int o = 4; o <= 16; o <<= 1) {
        l0 += __shfl_xor_sync(0xFFFFFFFFu, l0, o);
        l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, o);
    }
    __syncthreads(); // Ks is reused for the warp partials
    float * wO = (float *) a5d_smem; // [A5D_NW][A5D_G][A5D_D]
    if (g == 0) {
        w_m[warp][2*t] = m0; w_m[warp][2*t + 1] = m1;
        w_l[warp][2*t] = l0; w_l[warp][2*t + 1] = l1;
    }
#pragma unroll
    for (int mt = 0; mt < A5D_D/16; ++mt) {
        const int d = 16*mt + g;
        wO[(warp*A5D_G + 2*t    )*A5D_D + d    ] = O[mt][0];
        wO[(warp*A5D_G + 2*t + 1)*A5D_D + d    ] = O[mt][1];
        wO[(warp*A5D_G + 2*t    )*A5D_D + d + 8] = O[mt][2];
        wO[(warp*A5D_G + 2*t + 1)*A5D_D + d + 8] = O[mt][3];
    }
    __syncthreads();
    if (tid < A5D_G) {
        float M = w_m[0][tid];
        for (int w = 1; w < A5D_NW; ++w) M = fmaxf(M, w_m[w][tid]);
        float L = 0.0f;
        for (int w = 0; w < A5D_NW; ++w) {
            const float d = w_m[w][tid] - M;
            L += (d >= SOFTMAX_FTZ_THRESHOLD ? expf(d) : 0.0f) * w_l[w][tid];
        }
        cta_m[tid] = M; cta_l[tid] = L;
    }
    for (int e = tid; e < A5D_G*A5D_D; e += A5D_NT) {
        const int h = e / A5D_D;
        float M = w_m[0][h];
        for (int w = 1; w < A5D_NW; ++w) M = fmaxf(M, w_m[w][h]);
        float acc = 0.0f;
        for (int w = 0; w < A5D_NW; ++w) {
            const float d = w_m[w][h] - M;
            acc += (d >= SOFTMAX_FTZ_THRESHOLD ? expf(d) : 0.0f) * wO[w*A5D_G*A5D_D + e];
        }
        cta_O[h][e % A5D_D] = acc;
    }

    if (p.dbg & 2) {
        float * dl = p.dst + ((int64_t) s*p.n_head + hkv*A5D_G)*A5D_D;
        __syncthreads();
        for (int e = tid; e < A5D_G*A5D_D; e += A5D_NT) {
            if (rank == 0) dl[e] = cta_O[e / A5D_D][e % A5D_D] / fmaxf(cta_l[e / A5D_D], 1e-30f);
        }
        return;
    }
    if constexpr (clustered) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cg::cluster_group cluster = cg::this_cluster();
    // combine the cluster's partials: rank r finalizes elements r, r + nch*NT, ...
    cluster.sync();
    float * dst = p.dst + ((int64_t) s*p.n_head + hkv*A5D_G)*A5D_D;
    for (int e = rank*A5D_NT + tid; e < A5D_G*A5D_D; e += p.nch*A5D_NT) {
        const int h = e / A5D_D, d = e % A5D_D;
        float rm[A5D_MAXCH], rl[A5D_MAXCH], ro[A5D_MAXCH];
#pragma unroll
        for (int r = 0; r < A5D_MAXCH; ++r) {
            if (r < p.nch) {
                rm[r] = *cluster.map_shared_rank(&cta_m[h], r);
                rl[r] = *cluster.map_shared_rank(&cta_l[h], r);
                ro[r] = *cluster.map_shared_rank(&cta_O[h][d], r);
            }
        }
        float M = -FLT_MAX;
#pragma unroll
        for (int r = 0; r < A5D_MAXCH; ++r) {
            if (r < p.nch) M = fmaxf(M, rm[r]);
        }
        float L = 0.0f, acc = 0.0f;
#pragma unroll
        for (int r = 0; r < A5D_MAXCH; ++r) {
            if (r < p.nch) {
                const float dd = rm[r] - M;
                const float f = dd >= SOFTMAX_FTZ_THRESHOLD ? expf(dd) : 0.0f;
                L += f * rl[r]; acc += f * ro[r];
            }
        }
        dst[h*A5D_D + d] = L > 0.0f ? acc / L : 0.0f;
    }
    cluster.sync(); // keep this CTA's shared memory alive until every rank has read it
#else
    NO_DEVICE_CODE;
#endif
    } else {
        // last-arriving CTA of the (stream, K/V head) combines the partials from global memory
        __shared__ int s_last_cta;
        const int tile = s*gridDim.y + hkv;
        float * part = p.part + (int64_t) tile*p.nch*(2*A5D_G + A5D_G*A5D_D);
        __syncthreads();
        float * mine = part + rank*(2*A5D_G + A5D_G*A5D_D);
        if (tid < A5D_G) { mine[tid] = cta_m[tid]; mine[A5D_G + tid] = cta_l[tid]; }
        for (int e = tid; e < A5D_G*A5D_D; e += A5D_NT) mine[2*A5D_G + e] = cta_O[e / A5D_D][e % A5D_D];
        __threadfence();
        __syncthreads();
        if (tid == 0) s_last_cta = atomicAdd(&p.cnt[tile], 1u) == (unsigned) (p.nch - 1);
        __syncthreads();
        if (!s_last_cta) return;
        __threadfence();
        float * dst = p.dst + ((int64_t) s*p.n_head + hkv*A5D_G)*A5D_D;
        // every thread owns 16 consecutive outputs of one head and loads all ranks' partials at once
        static_assert(A5D_G*A5D_D == 16*A5D_NT, "16 outputs per thread");
        const int e0 = 16*tid, h = e0 / A5D_D;
        float rm[A5D_MAXCH], rl[A5D_MAXCH];
        float4 ro[A5D_MAXCH][4];
#pragma unroll
        for (int r = 0; r < A5D_MAXCH; ++r) {
            if (r < p.nch) {
                const float * pr = part + r*(2*A5D_G + A5D_G*A5D_D);
                rm[r] = __ldcg(pr + h); rl[r] = __ldcg(pr + A5D_G + h);
#pragma unroll
                for (int q = 0; q < 4; ++q) ro[r][q] = __ldcg((const float4 *) (pr + 2*A5D_G + e0) + q);
            }
        }
        float M = -FLT_MAX;
#pragma unroll
        for (int r = 0; r < A5D_MAXCH; ++r) if (r < p.nch) M = fmaxf(M, rm[r]);
        float L = 0.0f, f[A5D_MAXCH];
#pragma unroll
        for (int r = 0; r < A5D_MAXCH; ++r) {
            f[r] = 0.0f;
            if (r < p.nch) {
                const float dd = rm[r] - M;
                f[r] = dd >= SOFTMAX_FTZ_THRESHOLD ? expf(dd) : 0.0f;
                L += f[r] * rl[r];
            }
        }
        const float inv = L > 0.0f ? 1.0f / L : 0.0f;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
            for (int r = 0; r < A5D_MAXCH; ++r) {
                if (r < p.nch) {
                    acc.x += f[r]*ro[r][q].x; acc.y += f[r]*ro[r][q].y; acc.z += f[r]*ro[r][q].z; acc.w += f[r]*ro[r][q].w;
                }
            }
            *((float4 *) (dst + e0) + q) = make_float4(acc.x*inv, acc.y*inv, acc.z*inv, acc.w*inv);
        }
        if (tid == 0) p.cnt[tile] = 0u; // ready for the next launch / graph replay
    }
#else
    GGML_UNUSED(p);
    NO_DEVICE_CODE;
#endif
}

} // namespace

static int a5_dec_attn_mode() {
    // default 1 (global-memory combine, works on Ampere sm_80+ and Hopper/Blackwell); 0 disables; 9 = Hopper+ clusters
    static const int v = []() { const char * e = getenv("GGML_A5_DEC_ATTN"); return e != nullptr ? atoi(e) : 1; }();
    return v;
}

bool ggml_cuda_a5_dec_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (a5_dec_attn_mode() == 0) {
        return false;
    }
    const ggml_tensor * Q = dst->src[0], * K = dst->src[1], * V = dst->src[2], * mask = dst->src[3];
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const bool clustered = a5_dec_attn_mode() == 9;
    float scale, max_bias, softcap;
    memcpy(&scale,    (const float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&softcap,  (const float *) dst->op_params + 2, sizeof(float));
    const int min_cc = clustered ? GGML_CUDA_CC_HOPPER : GGML_CUDA_CC_AMPERE;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < min_cc || !mask || dst->src[4] || ggml_flash_attn_ext_has_bias(dst) ||
            max_bias != 0.0f || softcap != 0.0f || ggml_get_op_params_i32(dst, 4) > 0 ||
            Q->type != GGML_TYPE_F32 || K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16 || mask->type != GGML_TYPE_F16 ||
            dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) ||
            Q->ne[0] != A5D_D || K->ne[0] != A5D_D || V->ne[0] != A5D_D || Q->ne[1] != 1 ||
            K->ne[2] <= 0 || Q->ne[2] != A5D_G*K->ne[2] || V->ne[2] != K->ne[2] ||
            K->ne[3] != Q->ne[3] || V->ne[3] != Q->ne[3] || K->ne[1] != V->ne[1] || K->ne[1] > 16384 ||
            mask->ne[0] != K->ne[1] || mask->ne[1] < 1 || mask->ne[2] != 1 || (mask->ne[3] != Q->ne[3] && mask->ne[3] != 1) ||
            K->data == V->data || Q->nb[0] != sizeof(float) || K->nb[0] != sizeof(half) || V->nb[0] != sizeof(half) ||
            mask->nb[0] != sizeof(half) ||
            (Q->nb[2] % 8) != 0 || (K->nb[1] % 16) != 0 || (K->nb[2] % 16) != 0 || (K->nb[3] % 16) != 0 ||
            (V->nb[1] % 16) != 0 || (V->nb[2] % 16) != 0 || (V->nb[3] % 16) != 0 ||
            ((uintptr_t) K->data % 16) != 0 || ((uintptr_t) V->data % 16) != 0) {
        return false;
    }
    const int n_stream = (int) Q->ne[3];
    const int n_hkv    = (int) K->ne[2];
    // below 8 streams the stock 8-column FA tile is as fast in the engine (latency bound either way)
    static const int min_s = []() { const char * e = getenv("GGML_A5_DEC_MIN_S"); return e != nullptr ? atoi(e) : 8; }();
    if (n_stream < min_s) {
        return false;
    }
    const int nsm      = ggml_cuda_info().devices[ctx.device].nsm;
    // enough CTAs to fill the GPU once, at most one cluster of 8 per (stream, K/V head)
    int nch = std::max(1, std::min(A5D_MAXCH, nsm / std::max(1, n_stream*n_hkv)));
    if (a5_dec_attn_mode() > 10 && a5_dec_attn_mode() <= 10 + A5D_MAXCH) {
        nch = a5_dec_attn_mode() - 10; // test: force the cluster size
    }

    a5d_params p;
    p.Q = (const float *) Q->data; p.K = (const char *) K->data; p.V = (const char *) V->data;
    p.M = (const half *) mask->data; p.dst = (float *) dst->data;
    p.nbq2 = Q->nb[2]; p.nbq3 = Q->nb[3];
    p.nbk1 = K->nb[1]; p.nbk2 = K->nb[2]; p.nbk3 = K->nb[3];
    p.nbv1 = V->nb[1]; p.nbv2 = V->nb[2]; p.nbv3 = V->nb[3];
    p.nbm3 = mask->ne[3] == 1 ? 0 : mask->nb[3];
    p.n_kv = (int) K->ne[1]; p.n_head = (int) Q->ne[2]; p.nch = nch; p.scale = scale;
    static const int dbg = []() { const char * e = getenv("A5_DEC_DBG"); return e != nullptr ? atoi(e) : 0; }();
    p.dbg = dbg;

    // GGML_A5_DEC_ATTN=1: global-memory combine by the last CTA (plain launch, Ampere+); =9: Hopper+ thread-block cluster
    const int n_tiles = n_stream*n_hkv;
    ggml_cuda_pool_alloc<float> part(ctx.pool());
    if (!clustered) {
        static unsigned int * cnt[GGML_CUDA_MAX_DEVICES] = {};
        static int cnt_n[GGML_CUDA_MAX_DEVICES] = {};
        if (cnt_n[ctx.device] < n_tiles) {
            cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(ctx.stream(), &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) {
                return false; // grow outside of a capture
            }
            const int n_alloc = std::max(n_tiles, 1024);
            CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
            if (cnt[ctx.device]) CUDA_CHECK(cudaFree(cnt[ctx.device]));
            CUDA_CHECK(cudaMalloc(&cnt[ctx.device], n_alloc*sizeof(unsigned int)));
            CUDA_CHECK(cudaMemset(cnt[ctx.device], 0, n_alloc*sizeof(unsigned int)));
            cnt_n[ctx.device] = n_alloc;
        }
        p.cnt  = cnt[ctx.device];
        p.part = part.alloc((size_t) n_tiles*nch*(2*A5D_G + A5D_G*A5D_D));
    } else {
        p.cnt = nullptr; p.part = nullptr;
    }
    const size_t smem = (size_t) 2 * A5D_PIECE * A5D_STRIDE * sizeof(half);
    static_assert((size_t) 2 * A5D_PIECE * A5D_STRIDE * sizeof(half) >= (size_t) A5D_NW * A5D_G * A5D_D * sizeof(float),
        "the staged pieces hold the warp partials");
    static bool smem_raised[GGML_CUDA_MAX_DEVICES] = {};
    if (!smem_raised[ctx.device]) {
        if (cc >= GGML_CUDA_CC_HOPPER) {
            CUDA_CHECK(cudaFuncSetAttribute(a5_dec_attn_kernel<true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem));
        }
        CUDA_CHECK(cudaFuncSetAttribute(a5_dec_attn_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem));
        smem_raised[ctx.device] = true;
    }

    if (clustered) {
        cudaLaunchAttribute attrs[2] = {};
        int n_attrs = 0;
        attrs[n_attrs].id = cudaLaunchAttributeClusterDimension;
        attrs[n_attrs].val.clusterDim.x = nch;
        attrs[n_attrs].val.clusterDim.y = 1;
        attrs[n_attrs].val.clusterDim.z = 1;
        n_attrs++;
#if defined(GGML_CUDA_USE_PDL)
        attrs[n_attrs].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attrs[n_attrs].val.programmaticStreamSerializationAllowed = 1;
        n_attrs++;
#endif
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim          = dim3((unsigned) nch, (unsigned) n_hkv, (unsigned) n_stream);
        cfg.blockDim         = dim3(A5D_NT, 1, 1);
        cfg.dynamicSmemBytes = smem;
        cfg.stream           = ctx.stream();
        cfg.attrs            = attrs;
        cfg.numAttrs         = n_attrs;
        CUDA_CHECK(cudaLaunchKernelEx(&cfg, a5_dec_attn_kernel<true>, p));
    } else {
        const ggml_cuda_kernel_launch_params lp(
            dim3((unsigned) nch, (unsigned) n_hkv, (unsigned) n_stream),
            dim3(A5D_NT, 1, 1), smem, ctx.stream());
        ggml_cuda_kernel_launch(a5_dec_attn_kernel<false>, lp, p);
    }
    return true;
}
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
