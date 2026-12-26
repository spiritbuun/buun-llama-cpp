#pragma once
// Fused chunked gated delta rule (scalar gate, dk = dv = 128) for sm_80+ mma.sync bf16.
//
// One CTA (8 warps) owns one (sequence, v-head) and walks its tokens in chunks of 64 with the f32 state in
// registers. Per chunk, with G the in-chunk inclusive cumsum of the log decays g, gamma = exp(G):
//   A  = strict_lower(beta_i * exp(G_i - G_j) * k_i.k_j),  T = (I + A)^-1        (f32, blocked 16x16 inverse)
//   W  = T diag(beta * gamma) K,  U = T diag(beta) V,   delta = U - W M^T        (WY form)
//   O  = scale * (diag(gamma) Q M^T + causal(exp(G_t - G_j) q_t.k_j) delta)
//   M' = gamma_last M + delta^T diag(exp(G_last - G)) K
// which is the token recurrence M_t = e^{g_t} M_{t-1} + beta_t (v_t - e^{g_t} M_{t-1} k_t) k_t^T, o_t = scale M_t q_t
// of gated_delta_net_cuda_ilp, evaluated with bf16 tensor-core products (f32 accumulation, f32 state).
// Warp w owns state rows v in [16w, 16w + 16): its mma C fragments are the state, and they double as the bf16 B
// fragments of W M^T and Q M^T, so the state never leaves registers inside a sequence. kkt + solve + w/u + the
// state recurrence + the output are one kernel; q/k/v/g/beta are read once (q/k once per v-head).
//
// The state is read once from its source row and written once to its destination row by the same CTA, so source
// == destination (in place) is safe; a source row that is another sequence's destination must be copied out
// first (gdn_chunk_alias_fix).

#include "common.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <mutex>
#include <stdint.h>

namespace gdn_chunk {

constexpr int BT = 64;   // chunk length
constexpr int D  = 128;  // dk = dv
constexpr int NTHREADS = 256;

struct norm_params {
    float eps;        // < 0: q/k are already normalized
    float post_scale;
    bool  rms;
    bool  sum_eps;
};

struct args {
    const float * q; const float * k; const float * v; const float * g; const float * beta;
    int64_t sq1, sq2, sq3;   // q/k strides (floats): head, token, seq
    int64_t sv1, sv2, sv3;   // v strides
    int64_t sb1, sb2, sb3;   // g/beta strides
    const float *   state_in;       // source states
    const int32_t * in_rows;        // optional: sequence s reads row in_rows[s] (stride in_row_stride floats)
    int64_t         in_row_stride;
    const int32_t * alias_flags;    // optional: flags[s] != 0 -> read alias_scratch + s * H * D * D instead
    const float *   alias_scratch;
    float *         state_out;      // sequence s writes state_out + s * H * D * D
    float *         dst;            // attention output [n_seqs][n_tokens][H][D]
    int H, HK, n_tokens, n_seqs, rq3;
    float scale;
    norm_params norm;
    // optional gated RMS epilogue (the graph's rms_norm(o) * w * act(z), folded by the cache fusion): when rms_out is
    // set, dst is not written; out[s][t][h][:] = act(z) * (rsqrt(mean(o^2) + eps) * o * w), z in the dst layout
    const float * rms_w = nullptr;
    const float * rms_gate = nullptr;
    void *        rms_out = nullptr;
    bool          rms_out_bf16 = false;
    bool          rms_gate_sigmoid = false;
    float         rms_eps = 0.0f;
    const void *  rms_ws = nullptr;     // deferred FP8 scale of the gate (z *= ws[h * D + v] * xs[row token])
    const float * rms_xs = nullptr;
    bool          rms_ws_bf16 = false;
    // optional deferred DConv4 + SiLU (CONV): q/k/v are computed from the raw projection rows instead of read
    const float * cv_prefix = nullptr;   // conv state rows [s][c][3]
    const float * cv_body = nullptr;     // raw projection [s][t][C]
    const float * cv_w = nullptr;        // [C][4]
    float *       cv_state_out = nullptr;// new conv state [s][c][3]
    int64_t       cv_pss = 0, cv_bts = 0, cv_bss = 0, cv_sos = 0;
    long long * prof = nullptr;  // harness only: clock64 at phase boundaries of CTA (0, 0)
};

// smem layout (bytes)
constexpr int OFF_K  = 0;
constexpr int OFF_Q  = 16384;
constexpr int OFF_V  = 32768;            // V, then delta
constexpr int OFF_W  = 49152;
constexpr int OFF_A  = 65536;            // A/T f32 [64][65], then Tw/Tu bf16, then delta~ bf16
constexpr int LDA    = 65;
constexpr int OFF_P  = OFF_A + 64 * LDA * 4;   // 82176
constexpr int OFF_G  = OFF_P + 8192;           // 90368
constexpr int OFF_B  = OFF_G + 256;
constexpr int OFF_X  = OFF_B + 256;            // 3 x 16x16 f32
constexpr int OFF_R  = OFF_X + 3 * 256 * 4;    // f32 [8 warps][64 tokens] partial sums of o^2
constexpr int SMEM_BYTES = OFF_R + 8 * 64 * 4; // 96000

__device__ __forceinline__ uint32_t sw128(int r, int c) { return r * 256 + ((((c >> 3) ^ (r & 7))) << 4) + ((c & 7) << 1); }
__device__ __forceinline__ uint32_t sw64 (int r, int c) { return r * 128 + ((((c >> 3) ^ (r & 7))) << 4) + ((c & 7) << 1); }

__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t & r0, uint32_t & r1, uint32_t & r2, uint32_t & r3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
#else
    (void) addr; r0 = r1 = r2 = r3 = 0;
#endif
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t addr, uint32_t & r0, uint32_t & r1, uint32_t & r2, uint32_t & r3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
#else
    (void) addr; r0 = r1 = r2 = r3 = 0;
#endif
}
__device__ __forceinline__ void mma(float * c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void) c; (void) a0; (void) a1; (void) a2; (void) a3; (void) b0; (void) b1;
#endif
}
__device__ __forceinline__ void mma_f16(float * c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void) c; (void) a0; (void) a1; (void) a2; (void) a3; (void) b0; (void) b1;
#endif
}
__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
    __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<uint32_t *>(&v);
}
__device__ __forceinline__ uint32_t pack_f16(float lo, float hi) {
    __half2 v = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<uint32_t *>(&v);
}
// tensor-core operand type of the chunk kernel: fp16 (F16, 10-bit mantissa; every operand is range-bounded: unit q/k,
// |P| <= 1, T/W/U/delta/state at v scale) or bf16
template <bool F16> __device__ __forceinline__ uint32_t pack_op(float lo, float hi) { return F16 ? pack_f16(lo, hi) : pack_bf16(lo, hi); }
template <bool F16> __device__ __forceinline__ void mma_op(float * c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    if constexpr (F16) { mma_f16(c, a0, a1, a2, a3, b0, b1); } else { mma(c, a0, a1, a2, a3, b0, b1); }
}

__device__ __forceinline__ float norm_inverse(const norm_params & n, float sum) {
    if (n.sum_eps) {
        return rsqrtf(sum + n.eps);
    }
    return n.rms ? rsqrtf(sum / D + n.eps) : rsqrtf(fmaxf(sum, n.eps * n.eps));
}
__device__ __forceinline__ float norm_apply(const norm_params & n, float x, float inv) {
    return n.rms && !n.sum_eps ? (inv * x) * n.post_scale : inv * x;
}

template <bool NORM, bool RMS, bool F16, bool CONV>
__global__ void __launch_bounds__(NTHREADS, 1) gdn_chunk_kernel(const args a) {
    extern __shared__ __align__(128) uint8_t smem[];
    const uint32_t sbase = (uint32_t) __cvta_generic_to_shared(smem);
    float * sA    = reinterpret_cast<float *>(smem + OFF_A);
    float * sG    = reinterpret_cast<float *>(smem + OFF_G);
    float * sBeta = reinterpret_cast<float *>(smem + OFF_B);
    float * sX    = reinterpret_cast<float *>(smem + OFF_X);

    const int h    = blockIdx.x;
    const int s    = blockIdx.y;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g4   = lane >> 2;
    const int t4   = lane & 3;
    const int v0   = warp * 16;
    const bool prof = a.prof != nullptr && blockIdx.x == 0 && blockIdx.y == 0 && tid == 0;
    int np = 0;
#define GC_PROF() do { if (prof) a.prof[np++] = clock64(); } while (0)
    GC_PROF();

    const int hk  = h % a.HK;
    const int iq3 = s / a.rq3;
    const float * qb = a.q + iq3 * a.sq3 + hk * a.sq1;
    const float * kb = a.k + iq3 * a.sq3 + hk * a.sq1;
    const float * vb = a.v + (int64_t) s * a.sv3 + (int64_t) h * a.sv1;
    const float * gb = a.g    + (int64_t) s * a.sb3 + (int64_t) h * a.sb1;
    const float * bb = a.beta + (int64_t) s * a.sb3 + (int64_t) h * a.sb1;

    const int64_t DD = (int64_t) D * D;
    const float * sin;
    if (a.alias_flags != nullptr && a.alias_flags[s] != 0) {
        sin = a.alias_scratch + ((int64_t) s * a.H + h) * DD;
    } else if (a.in_rows != nullptr) {
        sin = a.state_in + (int64_t) a.in_rows[s] * a.in_row_stride + (int64_t) h * DD;
    } else {
        sin = a.state_in + ((int64_t) s * a.H + h) * DD;
    }
    float * sout = a.state_out + ((int64_t) s * a.H + h) * DD;
    float * ob   = a.dst + ((int64_t) s * a.n_tokens * a.H + h) * D;
    const int64_t o_tok = (int64_t) a.H * D;

    // state rows v0 + g4 (c0, c1) and v0 + 8 + g4 (c2, c3), columns 8 j + 2 t4 (+1)
    float M[16][4];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const float2 x = *reinterpret_cast<const float2 *>(sin + (v0 + g4) * D + 8 * j + 2 * t4);
        const float2 y = *reinterpret_cast<const float2 *>(sin + (v0 + 8 + g4) * D + 8 * j + 2 * t4);
        M[j][0] = x.x; M[j][1] = x.y; M[j][2] = y.x; M[j][3] = y.y;
    }

    for (int t0 = 0; t0 < a.n_tokens; t0 += BT) {
        const int L = min(BT, a.n_tokens - t0);

        // ---- g cumsum, beta (warp 0); K, Q, V rows -> bf16 smem (all warps)
        if (warp == 0) {
            const int i0 = 2 * lane;
            const float ga = i0     < L ? gb[(int64_t) (t0 + i0)     * a.sb2] : 0.0f;
            const float gc = i0 + 1 < L ? gb[(int64_t) (t0 + i0 + 1) * a.sb2] : 0.0f;
            sBeta[i0]     = i0     < L ? bb[(int64_t) (t0 + i0)     * a.sb2] : 0.0f;
            sBeta[i0 + 1] = i0 + 1 < L ? bb[(int64_t) (t0 + i0 + 1) * a.sb2] : 0.0f;
            float incl = ga + gc;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const float y = __shfl_up_sync(0xffffffff, incl, o);
                if (lane >= o) incl += y;
            }
            const float excl = incl - (ga + gc);
            sG[i0]     = excl + ga;
            sG[i0 + 1] = incl;
        }
        auto store_row = [&](int mat, int tok, float4 y) {
            if (NORM && mat < 2 && tok < L) {
                float ss = y.x * y.x + y.y * y.y + y.z * y.z + y.w * y.w;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    ss += __shfl_xor_sync(0xffffffff, ss, o);
                }
                const float inv = norm_inverse(a.norm, ss);
                y.x = norm_apply(a.norm, y.x, inv); y.y = norm_apply(a.norm, y.y, inv);
                y.z = norm_apply(a.norm, y.z, inv); y.w = norm_apply(a.norm, y.w, inv);
            }
            const int off = mat == 0 ? OFF_K : mat == 1 ? OFF_Q : OFF_V;
            uint2 p;
            p.x = pack_op<F16>(y.x, y.y);
            p.y = pack_op<F16>(y.z, y.w);
            *reinterpret_cast<uint2 *>(smem + off + sw128(tok, 4 * lane)) = p;
        };
        if constexpr (CONV) {
            // warp w: rows 24 w .. 24 w + 23 (K 0-63, Q 64-127, V 128-191) in batches of 4 consecutive tokens of one
            // matrix; a 3-tap window slides along, weights load once per matrix
            int cur_mat = -1, next_tok = -1, c = 0;
            float wt[4][4];
            float4 xw[3];
            auto body_or_prefix = [&](int tau) -> float4 {
                if (tau >= a.n_tokens) {
                    return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
                if (tau >= 0) {
                    return *reinterpret_cast<const float4 *>(a.cv_body + (int64_t) s * a.cv_bss + (int64_t) tau * a.cv_bts + c);
                }
                const float * pf = a.cv_prefix + (int64_t) s * a.cv_pss + (int64_t) c * 3 + (tau + 3);
                return make_float4(pf[0], pf[3], pf[6], pf[9]);
            };
#pragma unroll 1
            for (int b = 0; b < 6; ++b) {
                const int r0 = 24 * warp + 4 * b;
                const int mat = r0 >> 6, tok0 = r0 & 63, tg0 = t0 + tok0;
                if (mat != cur_mat || tok0 != next_tok) {
                    if (mat != cur_mat) {
                        c = (mat == 0 ? a.HK * D + hk * D : mat == 1 ? hk * D : 2 * a.HK * D + h * D) + 4 * lane;
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float4 w = *reinterpret_cast<const float4 *>(a.cv_w + (int64_t) (c + i) * 4);
                            wt[i][0] = w.x; wt[i][1] = w.y; wt[i][2] = w.z; wt[i][3] = w.w;
                        }
                        cur_mat = mat;
                    }
                    xw[0] = body_or_prefix(tg0 - 3);
                    xw[1] = body_or_prefix(tg0 - 2);
                    xw[2] = body_or_prefix(tg0 - 1);
                }
                float4 xn[4];
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    xn[u] = body_or_prefix(tg0 + u);
                }
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const float4 x0 = u == 0 ? xw[0] : u == 1 ? xw[1] : u == 2 ? xw[2] : xn[0];
                    const float4 x1 = u == 0 ? xw[1] : u == 1 ? xw[2] : u == 2 ? xn[0] : xn[1];
                    const float4 x2 = u == 0 ? xw[2] : u == 1 ? xn[0] : u == 2 ? xn[1] : xn[2];
                    const float4 x3 = xn[u];
                    float o[4];
                    o[0] = wt[0][0] * x0.x + wt[0][1] * x1.x + wt[0][2] * x2.x + wt[0][3] * x3.x;
                    o[1] = wt[1][0] * x0.y + wt[1][1] * x1.y + wt[1][2] * x2.y + wt[1][3] * x3.y;
                    o[2] = wt[2][0] * x0.z + wt[2][1] * x1.z + wt[2][2] * x2.z + wt[2][3] * x3.z;
                    o[3] = wt[3][0] * x0.w + wt[3][1] * x1.w + wt[3][2] * x2.w + wt[3][3] * x3.w;
                    float4 y = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if (tok0 + u < L) {
                        y = make_float4(o[0] / (1.0f + __expf(-o[0])), o[1] / (1.0f + __expf(-o[1])),
                                        o[2] / (1.0f + __expf(-o[2])), o[3] / (1.0f + __expf(-o[3])));
                    }
                    store_row(mat, tok0 + u, y);
                }
                xw[0] = xn[1]; xw[1] = xn[2]; xw[2] = xn[3];
                next_tok = tok0 + 4;
            }
        } else {
#pragma unroll 1
        for (int r0 = warp; r0 < 3 * BT; r0 += 8 * 4) {
            float4 x[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int r   = r0 + 8 * u;
                const int mat = r >> 6;
                const int tok = r & 63;
                x[u] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (r < 3 * BT && tok < L) {
                    const float * src = mat == 0 ? kb + (int64_t) (t0 + tok) * a.sq2 :
                                        mat == 1 ? qb + (int64_t) (t0 + tok) * a.sq2 :
                                                   vb + (int64_t) (t0 + tok) * a.sv2;
                    x[u] = *reinterpret_cast<const float4 *>(src + 4 * lane);
                }
            }
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int r = r0 + 8 * u;
                if (r < 3 * BT) {
                    store_row(r >> 6, r & 63, x[u]);
                }
            }
        }
        }
        __syncthreads();

        GC_PROF();
        // ---- A = beta_i e^{G_i - G_j} k_i.k_j (j < i, f32) by warps 0-3; P = e^{G_i - G_j} q_i.k_j (j <= i, bf16) by 4-7
        {
            const int mi  = warp & 3;
            const bool isP = warp >= 4;
            const int xoff = isP ? OFF_Q : OFF_K;
            float acc[8][4];
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
            }
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                uint32_t a0, a1, a2, a3;
                ldsm_x4(sbase + xoff + sw128(16 * mi + (lane & 7) + 8 * ((lane >> 3) & 1), 16 * kk + 8 * (lane >> 4)), a0, a1, a2, a3);
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    if (p <= mi) {
                        uint32_t b0, b1, b2, b3;
                        ldsm_x4(sbase + OFF_K + sw128(16 * p + (lane & 7) + 8 * (lane >> 4), 16 * kk + 8 * ((lane >> 3) & 1)), b0, b1, b2, b3);
                        mma_op<F16>(acc[2 * p],     a0, a1, a2, a3, b0, b1);
                        mma_op<F16>(acc[2 * p + 1], a0, a1, a2, a3, b2, b3);
                    }
                }
            }
#pragma unroll
            for (int n = 0; n < 8; ++n) {
#pragma unroll
                for (int hh = 0; hh < 2; ++hh) {
                    const int i  = 16 * mi + g4 + 8 * hh;
                    const int j  = 8 * n + 2 * t4;
                    const float Gi = sG[i];
                    if (!isP) {
                        const float bi = sBeta[i];
                        if (j < i)     sA[i * LDA + j]     = bi * __expf(Gi - sG[j])     * acc[n][2 * hh];
                        if (j + 1 < i) sA[i * LDA + j + 1] = bi * __expf(Gi - sG[j + 1]) * acc[n][2 * hh + 1];
                    } else {
                        const float p0 = j     <= i ? __expf(Gi - sG[j])     * acc[n][2 * hh]     : 0.0f;
                        const float p1 = j + 1 <= i ? __expf(Gi - sG[j + 1]) * acc[n][2 * hh + 1] : 0.0f;
                        *reinterpret_cast<uint32_t *>(smem + OFF_P + sw64(i, j)) = pack_op<F16>(p0, p1);
                    }
                }
            }
        }
        __syncthreads();

        GC_PROF();
        // ---- T = (I + A)^-1, unit lower; T_ij (i > j) stored at sA[j][i]
        if (tid < 64) {
            const int b = tid >> 4;
            const int c = tid & 15;
            const float * Ab = sA + (16 * b) * LDA + 16 * b;
            float x[16];
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                float sum = 0.0f;
#pragma unroll
                for (int j = 0; j < i; ++j) {
                    sum += Ab[i * LDA + j] * x[j];
                }
                x[i] = i < c ? 0.0f : (i == c ? 1.0f : -sum);
            }
            float * Tb = sA + (16 * b + c) * LDA + 16 * b;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                if (i > c) Tb[i] = x[i];
            }
        }
        __syncthreads();
        GC_PROF();
        {
            const int i = tid >> 4;
            const int j = tid & 15;
#pragma unroll
            for (int d = 1; d < 4; ++d) {
#pragma unroll
                for (int J = 0; J + d < 4; ++J) {
                    const int I  = J + d;
                    const float * Ar = sA + (16 * I + i) * LDA + 16 * J;
                    const float * Tr = sA + (16 * J + j) * LDA + 16 * J;
                    // X_ij = A[gi][gj] + sum_{gj < kx < 16 I} A[gi][kx] T[kx][gj]   (T[kx][gj] at sA[gj][kx])
                    float x[4] = { Ar[j], 0.0f, 0.0f, 0.0f };
#pragma unroll
                    for (int m = 1; m < 16 * d; ++m) {
                        const float pr = Ar[m] * Tr[m];
                        x[m & 3] += m > j ? pr : 0.0f;
                    }
                    sX[J * 256 + i * 16 + j] = (x[0] + x[1]) + (x[2] + x[3]);
                }
                __syncthreads();
#pragma unroll
                for (int J = 0; J + d < 4; ++J) {
                    const int I = J + d;
                    // T_IJ = -T_II X, T_II[i][ip] (ip < i) at sA[16 I + ip][16 I + i]
                    float y[4] = { sX[J * 256 + i * 16 + j], 0.0f, 0.0f, 0.0f };
#pragma unroll
                    for (int ip = 0; ip < 15; ++ip) {
                        const float pr = sA[(16 * I + ip) * LDA + 16 * I + i] * sX[J * 256 + ip * 16 + j];
                        y[ip & 3] += ip < i ? pr : 0.0f;
                    }
                    sA[(16 * J + j) * LDA + 16 * I + i] = -((y[0] + y[1]) + (y[2] + y[3]));
                }
                __syncthreads();
            }
        }

        // ---- Tw = T diag(beta gamma), Tu = T diag(beta) -> bf16 [64][64] at OFF_A, OFF_A + 8192
        {
            const int i  = tid >> 2;
            const int j0 = (tid & 3) * 16;
            float tw[16], tu[16];
#pragma unroll
            for (int jj = 0; jj < 16; ++jj) {
                const int j = j0 + jj;
                const float t = j < i ? sA[j * LDA + i] : (j == i ? 1.0f : 0.0f);
                const float bj = sBeta[j];
                tu[jj] = t * bj;
                tw[jj] = t * bj * __expf(sG[j]);
            }
            __syncthreads();
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                uint4 pw, pu;
                pw.x = pack_op<F16>(tw[8 * hh + 0], tw[8 * hh + 1]); pw.y = pack_op<F16>(tw[8 * hh + 2], tw[8 * hh + 3]);
                pw.z = pack_op<F16>(tw[8 * hh + 4], tw[8 * hh + 5]); pw.w = pack_op<F16>(tw[8 * hh + 6], tw[8 * hh + 7]);
                pu.x = pack_op<F16>(tu[8 * hh + 0], tu[8 * hh + 1]); pu.y = pack_op<F16>(tu[8 * hh + 2], tu[8 * hh + 3]);
                pu.z = pack_op<F16>(tu[8 * hh + 4], tu[8 * hh + 5]); pu.w = pack_op<F16>(tu[8 * hh + 6], tu[8 * hh + 7]);
                *reinterpret_cast<uint4 *>(smem + OFF_A        + sw64(i, j0 + 8 * hh)) = pw;
                *reinterpret_cast<uint4 *>(smem + OFF_A + 8192 + sw64(i, j0 + 8 * hh)) = pu;
            }
        }
        __syncthreads();

        GC_PROF();
        // ---- W[:, v0:v0+16] = Tw K -> smem; U[:, v0:v0+16] = Tu V -> registers (acc)
        float acc[4][2][4];
        {
            float wacc[4][2][4];
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
#pragma unroll
                for (int n = 0; n < 2; ++n) {
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        wacc[mi][n][e] = 0.0f;
                        acc[mi][n][e]  = 0.0f;
                    }
                }
            }
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                uint32_t bk0, bk1, bk2, bk3, bv0, bv1, bv2, bv3;
                ldsm_x4_t(sbase + OFF_K + sw128(16 * kk + (lane & 7) + 8 * ((lane >> 3) & 1), v0 + 8 * (lane >> 4)), bk0, bk1, bk2, bk3);
                ldsm_x4_t(sbase + OFF_V + sw128(16 * kk + (lane & 7) + 8 * ((lane >> 3) & 1), v0 + 8 * (lane >> 4)), bv0, bv1, bv2, bv3);
#pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    if (kk <= mi) {
                        uint32_t a0, a1, a2, a3;
                        const int ar = 16 * mi + (lane & 7) + 8 * ((lane >> 3) & 1);
                        const int ac = 16 * kk + 8 * (lane >> 4);
                        ldsm_x4(sbase + OFF_A + sw64(ar, ac), a0, a1, a2, a3);
                        mma_op<F16>(wacc[mi][0], a0, a1, a2, a3, bk0, bk1);
                        mma_op<F16>(wacc[mi][1], a0, a1, a2, a3, bk2, bk3);
                        ldsm_x4(sbase + OFF_A + 8192 + sw64(ar, ac), a0, a1, a2, a3);
                        mma_op<F16>(acc[mi][0], a0, a1, a2, a3, bv0, bv1);
                        mma_op<F16>(acc[mi][1], a0, a1, a2, a3, bv2, bv3);
                    }
                }
            }
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
#pragma unroll
                for (int n = 0; n < 2; ++n) {
                    const int r = 16 * mi + g4;
                    const int c = v0 + 8 * n + 2 * t4;
                    *reinterpret_cast<uint32_t *>(smem + OFF_W + sw128(r,     c)) = pack_op<F16>(wacc[mi][n][0], wacc[mi][n][1]);
                    *reinterpret_cast<uint32_t *>(smem + OFF_W + sw128(r + 8, c)) = pack_op<F16>(wacc[mi][n][2], wacc[mi][n][3]);
                }
            }
        }
        __syncthreads();

        GC_PROF();
        // ---- negated bf16 state fragments: B[k = d][n = v] for W M^T and Q M^T
        uint32_t Mb[16][2];
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            Mb[j][0] = pack_op<F16>(-M[j][0], -M[j][1]);
            Mb[j][1] = pack_op<F16>(-M[j][2], -M[j][3]);
        }

        // ---- delta = U - W M^T
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                uint32_t a0, a1, a2, a3;
                ldsm_x4(sbase + OFF_W + sw128(16 * mi + (lane & 7) + 8 * ((lane >> 3) & 1), 16 * kk + 8 * (lane >> 4)), a0, a1, a2, a3);
                mma_op<F16>(acc[mi][0], a0, a1, a2, a3, Mb[2 * kk][0], Mb[2 * kk + 1][0]);
                mma_op<F16>(acc[mi][1], a0, a1, a2, a3, Mb[2 * kk][1], Mb[2 * kk + 1][1]);
            }
        }
        // delta -> V region (own columns), delta~ = e^{G_last - G_t} delta -> A region
        const float G_last = sG[BT - 1];
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int r  = 16 * mi + g4;
            const float e0 = __expf(G_last - sG[r]);
            const float e1 = __expf(G_last - sG[r + 8]);
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                const int c = v0 + 8 * n + 2 * t4;
                *reinterpret_cast<uint32_t *>(smem + OFF_V + sw128(r,     c)) = pack_op<F16>(acc[mi][n][0], acc[mi][n][1]);
                *reinterpret_cast<uint32_t *>(smem + OFF_V + sw128(r + 8, c)) = pack_op<F16>(acc[mi][n][2], acc[mi][n][3]);
                *reinterpret_cast<uint32_t *>(smem + OFF_A + sw128(r,     c)) = pack_op<F16>(e0 * acc[mi][n][0], e0 * acc[mi][n][1]);
                *reinterpret_cast<uint32_t *>(smem + OFF_A + sw128(r + 8, c)) = pack_op<F16>(e1 * acc[mi][n][2], e1 * acc[mi][n][3]);
            }
        }
        __syncwarp();

        GC_PROF();
        // ---- O = scale (gamma_t Q M^T + P delta)
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                acc[mi][n][0] = acc[mi][n][1] = acc[mi][n][2] = acc[mi][n][3] = 0.0f;
            }
        }
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                uint32_t a0, a1, a2, a3;
                ldsm_x4(sbase + OFF_Q + sw128(16 * mi + (lane & 7) + 8 * ((lane >> 3) & 1), 16 * kk + 8 * (lane >> 4)), a0, a1, a2, a3);
                mma_op<F16>(acc[mi][0], a0, a1, a2, a3, Mb[2 * kk][0], Mb[2 * kk + 1][0]);
                mma_op<F16>(acc[mi][1], a0, a1, a2, a3, Mb[2 * kk][1], Mb[2 * kk + 1][1]);
            }
        }
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const float e0 = -__expf(sG[16 * mi + g4]);
            const float e1 = -__expf(sG[16 * mi + g4 + 8]);
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                acc[mi][n][0] *= e0; acc[mi][n][1] *= e0;
                acc[mi][n][2] *= e1; acc[mi][n][3] *= e1;
            }
        }
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            uint32_t b0, b1, b2, b3;
            ldsm_x4_t(sbase + OFF_V + sw128(16 * kk + (lane & 7) + 8 * ((lane >> 3) & 1), v0 + 8 * (lane >> 4)), b0, b1, b2, b3);
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                if (kk <= mi) {
                    uint32_t a0, a1, a2, a3;
                    ldsm_x4(sbase + OFF_P + sw64(16 * mi + (lane & 7) + 8 * ((lane >> 3) & 1), 16 * kk + 8 * (lane >> 4)), a0, a1, a2, a3);
                    mma_op<F16>(acc[mi][0], a0, a1, a2, a3, b0, b1);
                    mma_op<F16>(acc[mi][1], a0, a1, a2, a3, b2, b3);
                }
            }
        }
        if constexpr (!RMS) {
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
#pragma unroll
                for (int hh = 0; hh < 2; ++hh) {
                    const int t = 16 * mi + g4 + 8 * hh;
                    if (t < L) {
                        float * orow = ob + (int64_t) (t0 + t) * o_tok;
#pragma unroll
                        for (int n = 0; n < 2; ++n) {
                            *reinterpret_cast<float2 *>(orow + v0 + 8 * n + 2 * t4) =
                                make_float2(a.scale * acc[mi][n][2 * hh], a.scale * acc[mi][n][2 * hh + 1]);
                        }
                    }
                }
            }
        } else {
            // per-token sum of o^2 over the head: quad (4 lanes x 4 values) per warp, then 8 warps through smem
            float * sR = reinterpret_cast<float *>(smem + OFF_R);
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
#pragma unroll
                for (int hh = 0; hh < 2; ++hh) {
                    float ss = 0.0f;
#pragma unroll
                    for (int n = 0; n < 2; ++n) {
                        const float x0 = a.scale * acc[mi][n][2 * hh], x1 = a.scale * acc[mi][n][2 * hh + 1];
                        ss += x0 * x0 + x1 * x1;
                    }
                    ss += __shfl_xor_sync(0xffffffff, ss, 1);
                    ss += __shfl_xor_sync(0xffffffff, ss, 2);
                    if (t4 == 0) {
                        sR[warp * 64 + 16 * mi + g4 + 8 * hh] = ss;
                    }
                }
            }
            __syncthreads();
            float wv[2][2];
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                wv[n][0] = a.rms_w[v0 + 8 * n + 2 * t4];
                wv[n][1] = a.rms_w[v0 + 8 * n + 2 * t4 + 1];
            }
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
#pragma unroll
                for (int hh = 0; hh < 2; ++hh) {
                    const int t = 16 * mi + g4 + 8 * hh;
                    float ss = 0.0f;
#pragma unroll
                    for (int w = 0; w < 8; ++w) ss += sR[w * 64 + t];
                    const float rs = rsqrtf(ss / D + a.rms_eps);
                    if (t < L) {
                        const int64_t row = ((int64_t) s * a.n_tokens + t0 + t) * a.H + h;
#pragma unroll
                        for (int n = 0; n < 2; ++n) {
                            const int col = v0 + 8 * n + 2 * t4;
                            float2 z = *reinterpret_cast<const float2 *>(a.rms_gate + row * D + col);
                            if (a.rms_xs != nullptr) {
                                const float xs = a.rms_xs[(int64_t) s * a.n_tokens + t0 + t];
                                const int64_t ch = (int64_t) h * D + col;
                                const float w0 = a.rms_ws_bf16 ? __bfloat162float(reinterpret_cast<const __nv_bfloat16 *>(a.rms_ws)[ch])
                                                               : reinterpret_cast<const float *>(a.rms_ws)[ch];
                                const float w1 = a.rms_ws_bf16 ? __bfloat162float(reinterpret_cast<const __nv_bfloat16 *>(a.rms_ws)[ch + 1])
                                                               : reinterpret_cast<const float *>(a.rms_ws)[ch + 1];
                                z.x *= w0 * xs;
                                z.y *= w1 * xs;
                            }
                            const float az0 = a.rms_gate_sigmoid ? 1.0f / (1.0f + __expf(-z.x)) : z.x / (1.0f + __expf(-z.x));
                            const float az1 = a.rms_gate_sigmoid ? 1.0f / (1.0f + __expf(-z.y)) : z.y / (1.0f + __expf(-z.y));
                            const float o0 = az0 * (rs * (a.scale * acc[mi][n][2 * hh])     * wv[n][0]);
                            const float o1 = az1 * (rs * (a.scale * acc[mi][n][2 * hh + 1]) * wv[n][1]);
                            if (a.rms_out_bf16) {
                                *reinterpret_cast<uint32_t *>(reinterpret_cast<__nv_bfloat16 *>(a.rms_out) + row * D + col) = pack_bf16(o0, o1);
                            } else {
                                *reinterpret_cast<float2 *>(reinterpret_cast<float *>(a.rms_out) + row * D + col) = make_float2(o0, o1);
                            }
                        }
                    }
                }
            }
        }

        GC_PROF();
        // ---- M = gamma_last M + delta~^T K
        const float gl = __expf(G_last);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            M[j][0] *= gl; M[j][1] *= gl; M[j][2] *= gl; M[j][3] *= gl;
        }
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            uint32_t a0, a1, a2, a3;
            ldsm_x4_t(sbase + OFF_A + sw128(16 * kk + (lane & 7) + 8 * (lane >> 4), v0 + 8 * ((lane >> 3) & 1)), a0, a1, a2, a3);
#pragma unroll
            for (int p = 0; p < 8; ++p) {
                uint32_t b0, b1, b2, b3;
                ldsm_x4_t(sbase + OFF_K + sw128(16 * kk + (lane & 7) + 8 * ((lane >> 3) & 1), 16 * p + 8 * (lane >> 4)), b0, b1, b2, b3);
                mma_op<F16>(M[2 * p],     a0, a1, a2, a3, b0, b1);
                mma_op<F16>(M[2 * p + 1], a0, a1, a2, a3, b2, b3);
            }
        }
        __syncthreads();
    }

    if constexpr (CONV) {
        // new conv state = the last 3 conv inputs; v channels by every CTA, q / k channels by the CTA of v-head hk
        const bool shared_prefix = a.H > a.HK && a.cv_prefix == a.cv_state_out;
        const int ngrp = !shared_prefix && h < a.HK ? 3 : 1;
        for (int i = tid; i < ngrp * D * 3; i += NTHREADS) {
            const int grp = i / (D * 3), cj = i % (D * 3), cl = cj / 3, j = cj % 3;
            const int c = (grp == 0 ? 2 * a.HK * D + h * D : grp == 1 ? hk * D : a.HK * D + hk * D) + cl;
            const int tau = a.n_tokens - 3 + j;
            const float val = tau >= 0 ? a.cv_body[(int64_t) s * a.cv_bss + (int64_t) tau * a.cv_bts + c]
                                       : a.cv_prefix[(int64_t) s * a.cv_pss + (int64_t) c * 3 + (tau + 3)];
            a.cv_state_out[(int64_t) s * a.cv_sos + (int64_t) c * 3 + j] = val;
        }
    }
    GC_PROF();
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        *reinterpret_cast<float2 *>(sout + (v0 + g4) * D + 8 * j + 2 * t4)     = make_float2(M[j][0], M[j][1]);
        *reinterpret_cast<float2 *>(sout + (v0 + 8 + g4) * D + 8 * j + 2 * t4) = make_float2(M[j][2], M[j][3]);
    }
    GC_PROF();
#undef GC_PROF
}

// Sequence s reading row rows[s] of the cache while another sequence s' != s writes it (rows[s] == dst_row0 + s'):
// copy that row out first and flag it; the chunk kernel then reads the copy. Normally no row is copied.
static __global__ void gdn_chunk_alias_fix(const float * base, const int32_t * rows, int64_t row_stride, int64_t dst_row0,
                                    int n_seqs, int64_t row_len, float * scratch, int32_t * flags) {
    const int s = blockIdx.x;
    const int64_t rel = (int64_t) rows[s] - dst_row0;
    const bool alias = rel >= 0 && rel < n_seqs && rel != s;
    if (threadIdx.x == 0) {
        flags[s] = alias ? 1 : 0;
    }
    if (!alias) {
        return;
    }
    const float4 * src = reinterpret_cast<const float4 *>(base + (int64_t) rows[s] * row_stride);
    float4 * dst = reinterpret_cast<float4 *>(scratch + (int64_t) s * row_len);
    for (int64_t i = threadIdx.x; i < row_len / 4; i += blockDim.x) {
        dst[i] = src[i];
    }
}

template <bool NORM, bool RMS, bool F16, bool CONV>
static inline void launch_t(const args & a, cudaStream_t stream) {
    static std::once_flag attr_once[GGML_CUDA_MAX_DEVICES];
    std::call_once(attr_once[ggml_cuda_get_device()], [] {
        ggml_cuda_set_max_dynamic_smem(gdn_chunk_kernel<NORM, RMS, F16, CONV>, SMEM_BYTES);
    });
    gdn_chunk_kernel<NORM, RMS, F16, CONV><<<dim3(a.H, a.n_seqs, 1), NTHREADS, SMEM_BYTES, stream>>>(a);
}

template <bool F16>
static inline void launch_f(const args & a, cudaStream_t stream) {
    const bool norm = a.norm.eps >= 0.0f, rms = a.rms_out != nullptr;
    if (a.cv_body != nullptr) {   // the deferred conv always carries the q/k norm
        rms ? launch_t<true, true, F16, true>(a, stream) : launch_t<true, false, F16, true>(a, stream);
    } else if (norm) {
        rms ? launch_t<true, true, F16, false>(a, stream) : launch_t<true, false, F16, false>(a, stream);
    } else {
        rms ? launch_t<false, true, F16, false>(a, stream) : launch_t<false, false, F16, false>(a, stream);
    }
}

// Several V-head CTAs read the same Q/K convolution prefix. For an
// in-place update, publish these channels only after all readers finish.
// The deferred conv path always has at least three new tokens.
static __global__ void store_qk_prefix(args a) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < 2 * a.HK * D) {
        const int64_t s = blockIdx.y;
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            a.cv_state_out[s * a.cv_sos + c * 3 + j] =
                a.cv_body[s * a.cv_bss + (a.n_tokens - 3 + j) * a.cv_bts + c];
        }
    }
}

// f16: fp16 tensor-core operands (default in ggml: GGML_CUDA_GDN_CHUNK_BF16=1 selects bf16)
static inline void launch(const args & a, cudaStream_t stream, bool f16 = true) {
    f16 ? launch_f<true>(a, stream) : launch_f<false>(a, stream);
    if (a.cv_body && a.H > a.HK && a.cv_prefix == a.cv_state_out) {
        GGML_ASSERT(a.n_tokens >= 3);
        store_qk_prefix<<<dim3((2 * a.HK * D + NTHREADS - 1) / NTHREADS, a.n_seqs), NTHREADS, 0, stream>>>(a);
    }
}

} // namespace gdn_chunk
