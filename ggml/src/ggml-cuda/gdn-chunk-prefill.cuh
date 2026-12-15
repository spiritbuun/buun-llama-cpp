#pragma once
// Chunked gated delta rule for long single-sequence prefill (dk = dv = 128), two kernels in place of the six FLA
// kernels (cumsum, kkt, 16->64 inverse, recompute w/u, h recurrence, output):
//   prep  (grid: chunks x heads, fully parallel): per 32-token chunk G = cumsum(g), A = beta e^{G_i - G_j} k_i.k_j
//         (j < i), T = (I + A)^-1 (f32), W = T diag(beta e^G) K, U = T diag(beta) V, P = causal e^{G_i - G_j} q_i.k_j;
//         writes W, U, P (bf16) and G (f32). Native heads only (no 2:1 -> 3:1 slot padding work).
//   state (grid: heads x v-tiles of 32 rows, sequential over chunks): f32 state tile in registers, per chunk
//         delta = U - W M^T, O = scale (e^G Q M^T + P delta), M = e^{G_L} M + delta~^T K; h is never written,
//         W/Q/K/P/U stream through a 3-stage cp.async pipeline.
// Inputs/outputs use the FLA packed layouts of gated_delta_net_fla_ptx.cu (q/k [T][16][128], v / out [T][48][128]
// at slot (h % HK) * 3 + h / HK, g / beta [T][48], states [48][128][128] in the ggml [v][k] order), so the
// existing conv / L2 / pack and RMS / gate unpack kernels are reused unchanged.

#include "gdn-chunk-kernel.cuh"

namespace gdn_pf {

using gdn_chunk::ldsm_x4;
using gdn_chunk::ldsm_x4_t;
using gdn_chunk::mma;
using gdn_chunk::pack_bf16;
using gdn_chunk::sw128;

constexpr int BT = 32;
constexpr int D  = 128;
constexpr int FLA_H  = 48;
constexpr int FLA_HK = 16;

// 32-column bf16 rows (64 B): 16 B chunk c ^ ((r >> 1) & 3) keeps 8-row ldmatrix reads conflict-free
__device__ __forceinline__ uint32_t sw32(int r, int c) { return r * 64 + ((((c >> 3) ^ ((r >> 1) & 3))) << 4) + ((c & 7) << 1); }

__device__ __forceinline__ int slot_of(int h, int HK) { return (h % HK) * 3 + h / HK; }

struct args {
    const __nv_bfloat16 * qp; const __nv_bfloat16 * kp; const __nv_bfloat16 * vp;
    const float * gp; const float * betap;
    const float * state_in;    // [48][128][128] slots
    float *       state_out;   // [48][128][128] slots
    __nv_bfloat16 * out;       // [T][48][128] slots
    __nv_bfloat16 * W; __nv_bfloat16 * U; __nv_bfloat16 * P; float * G;   // scratch [H][Tpad][..]
    int T, Tpad, H, HK;
    float scale;
};

// ---------------------------------------------------------------- prep
constexpr int P_OFF_K  = 0;
constexpr int P_OFF_Q  = 8192;
constexpr int P_OFF_V  = 16384;
constexpr int P_OFF_A  = 24576;               // f32 [32][33]
constexpr int P_LDA    = 33;
constexpr int P_OFF_TW = P_OFF_A + 32 * P_LDA * 4;   // 28800
constexpr int P_OFF_TU = P_OFF_TW + 2048;
constexpr int P_OFF_G  = P_OFF_TU + 2048;
constexpr int P_OFF_B  = P_OFF_G + 128;
constexpr int P_OFF_X  = P_OFF_B + 128;       // f32 16x16
constexpr int P_SMEM   = P_OFF_X + 1024;

static __global__ void __launch_bounds__(128) gdn_pf_prep(const args a) {
    __shared__ __align__(128) uint8_t smem[P_SMEM];
    const uint32_t sbase = (uint32_t) __cvta_generic_to_shared(smem);
    float * sA = reinterpret_cast<float *>(smem + P_OFF_A);
    float * sG = reinterpret_cast<float *>(smem + P_OFF_G);
    float * sBeta = reinterpret_cast<float *>(smem + P_OFF_B);
    float * sX = reinterpret_cast<float *>(smem + P_OFF_X);

    const int c = blockIdx.x, h = blockIdx.y;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g4 = lane >> 2, t4 = lane & 3;
    const int t0 = c * BT;
    const int L = min(BT, a.T - t0);
    const int hk = h % a.HK, slot = slot_of(h, a.HK);

    // K, Q, V rows (bf16, 16 B per lane, 2 rows per warp instruction)
#pragma unroll
    for (int it = 0; it < 12; ++it) {
        const int r = (warp * 12 + it) * 2 + (lane >> 4);   // 0..95
        const int mat = r >> 5, tok = r & 31, ch = lane & 15;
        uint4 x = make_uint4(0, 0, 0, 0);
        if (tok < L) {
            const __nv_bfloat16 * src = mat == 0 ? a.kp + ((int64_t) (t0 + tok) * FLA_HK + hk) * D :
                                        mat == 1 ? a.qp + ((int64_t) (t0 + tok) * FLA_HK + hk) * D :
                                                   a.vp + ((int64_t) (t0 + tok) * FLA_H + slot) * D;
            x = *reinterpret_cast<const uint4 *>(src + 8 * ch);
        }
        const int off = mat == 0 ? P_OFF_K : mat == 1 ? P_OFF_Q : P_OFF_V;
        *reinterpret_cast<uint4 *>(smem + off + sw128(tok, 8 * ch)) = x;
    }
    if (warp == 0) {
        const float gv = lane < L ? a.gp[(int64_t) (t0 + lane) * FLA_H + slot] : 0.0f;
        sBeta[lane]    = lane < L ? a.betap[(int64_t) (t0 + lane) * FLA_H + slot] : 0.0f;
        float incl = gv;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const float y = __shfl_up_sync(0xffffffff, incl, o);
            if (lane >= o) incl += y;
        }
        sG[lane] = incl;
        a.G[(int64_t) h * a.Tpad + t0 + lane] = incl;
    }
    __syncthreads();

    // A (warps 0, 1: m-tile = warp) and P (warps 2, 3: m-tile = warp - 2), 32 x 32
    {
        const int mi = warp & 1;
        const bool isP = warp >= 2;
        float acc[4][4];
#pragma unroll
        for (int n = 0; n < 4; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            uint32_t a0, a1, a2, a3;
            ldsm_x4(sbase + (isP ? P_OFF_Q : P_OFF_K) + sw128(16 * mi + (lane & 7) + 8 * ((lane >> 3) & 1), 16 * kk + 8 * (lane >> 4)), a0, a1, a2, a3);
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                if (p <= mi) {
                    uint32_t b0, b1, b2, b3;
                    ldsm_x4(sbase + P_OFF_K + sw128(16 * p + (lane & 7) + 8 * (lane >> 4), 16 * kk + 8 * ((lane >> 3) & 1)), b0, b1, b2, b3);
                    mma(acc[2 * p], a0, a1, a2, a3, b0, b1);
                    mma(acc[2 * p + 1], a0, a1, a2, a3, b2, b3);
                }
            }
        }
#pragma unroll
        for (int n = 0; n < 4; ++n) {
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                const int i = 16 * mi + g4 + 8 * hh;
                const int j = 8 * n + 2 * t4;
                const float Gi = sG[i];
                if (!isP) {
                    const float bi = sBeta[i];
                    if (j < i)     sA[i * P_LDA + j]     = bi * __expf(Gi - sG[j])     * acc[n][2 * hh];
                    if (j + 1 < i) sA[i * P_LDA + j + 1] = bi * __expf(Gi - sG[j + 1]) * acc[n][2 * hh + 1];
                } else {
                    const float p0 = j     <= i ? __expf(Gi - sG[j])     * acc[n][2 * hh]     : 0.0f;
                    const float p1 = j + 1 <= i ? __expf(Gi - sG[j + 1]) * acc[n][2 * hh + 1] : 0.0f;
                    *reinterpret_cast<uint32_t *>(a.P + ((int64_t) h * a.Tpad + t0 + i) * BT + j) = pack_bf16(p0, p1);
                }
            }
        }
    }
    __syncthreads();

    // T = (I + A)^-1: diagonal 16x16 blocks by forward substitution (one column per thread), T_ij at sA[j][i]
    if (tid < 32) {
        const int b = tid >> 4, cc = tid & 15;
        const float * Ab = sA + (16 * b) * P_LDA + 16 * b;
        float x[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < i; ++j) sum += Ab[i * P_LDA + j] * x[j];
            x[i] = i < cc ? 0.0f : (i == cc ? 1.0f : -sum);
        }
        float * Tb = sA + (16 * b + cc) * P_LDA + 16 * b;
#pragma unroll
        for (int i = 0; i < 16; ++i) if (i > cc) Tb[i] = x[i];
    }
    __syncthreads();
    // T_10 = -T_11 (A_10 T_00): two elements per thread
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const int idx = tid + 128 * e, i = idx >> 4, j = idx & 15;
        const float * Ar = sA + (16 + i) * P_LDA;
        const float * Tr = sA + j * P_LDA;
        float x[4] = { Ar[j], 0.0f, 0.0f, 0.0f };
#pragma unroll
        for (int m = 1; m < 16; ++m) x[m & 3] += m > j ? Ar[m] * Tr[m] : 0.0f;
        sX[i * 16 + j] = (x[0] + x[1]) + (x[2] + x[3]);
    }
    __syncthreads();
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const int idx = tid + 128 * e, i = idx >> 4, j = idx & 15;
        float y[4] = { sX[i * 16 + j], 0.0f, 0.0f, 0.0f };
#pragma unroll
        for (int ip = 0; ip < 15; ++ip) y[ip & 3] += ip < i ? sA[(16 + ip) * P_LDA + 16 + i] * sX[ip * 16 + j] : 0.0f;
        sA[j * P_LDA + 16 + i] = -((y[0] + y[1]) + (y[2] + y[3]));
    }
    __syncthreads();
    // Tw = T diag(beta e^G), Tu = T diag(beta), bf16 32 x 32
    {
        const int i = tid >> 2, j0 = (tid & 3) * 8;
        uint4 pw, pu;
        float tw[8], tu[8];
#pragma unroll
        for (int jj = 0; jj < 8; ++jj) {
            const int j = j0 + jj;
            const float t = j < i ? sA[j * P_LDA + i] : (j == i ? 1.0f : 0.0f);
            tu[jj] = t * sBeta[j];
            tw[jj] = tu[jj] * __expf(sG[j]);
        }
        pw.x = pack_bf16(tw[0], tw[1]); pw.y = pack_bf16(tw[2], tw[3]); pw.z = pack_bf16(tw[4], tw[5]); pw.w = pack_bf16(tw[6], tw[7]);
        pu.x = pack_bf16(tu[0], tu[1]); pu.y = pack_bf16(tu[2], tu[3]); pu.z = pack_bf16(tu[4], tu[5]); pu.w = pack_bf16(tu[6], tu[7]);
        *reinterpret_cast<uint4 *>(smem + P_OFF_TW + sw32(i, j0)) = pw;
        *reinterpret_cast<uint4 *>(smem + P_OFF_TU + sw32(i, j0)) = pu;
    }
    __syncthreads();
    // W[:, 32w : 32w + 32] = Tw K, U[...] = Tu V -> global bf16
    {
        float wacc[2][4][4], uacc[2][4][4];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
#pragma unroll
            for (int n = 0; n < 4; ++n)
#pragma unroll
                for (int e = 0; e < 4; ++e) wacc[mi][n][e] = uacc[mi][n][e] = 0.0f;
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            uint32_t bk[2][4], bv[2][4];
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int br = 16 * kk + (lane & 7) + 8 * ((lane >> 3) & 1), bc = 32 * warp + 16 * p + 8 * (lane >> 4);
                ldsm_x4_t(sbase + P_OFF_K + sw128(br, bc), bk[p][0], bk[p][1], bk[p][2], bk[p][3]);
                ldsm_x4_t(sbase + P_OFF_V + sw128(br, bc), bv[p][0], bv[p][1], bv[p][2], bv[p][3]);
            }
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                if (kk <= mi) {
                    const int ar = 16 * mi + (lane & 7) + 8 * ((lane >> 3) & 1), ac = 16 * kk + 8 * (lane >> 4);
                    uint32_t a0, a1, a2, a3;
                    ldsm_x4(sbase + P_OFF_TW + sw32(ar, ac), a0, a1, a2, a3);
#pragma unroll
                    for (int p = 0; p < 2; ++p) {
                        mma(wacc[mi][2 * p], a0, a1, a2, a3, bk[p][0], bk[p][1]);
                        mma(wacc[mi][2 * p + 1], a0, a1, a2, a3, bk[p][2], bk[p][3]);
                    }
                    ldsm_x4(sbase + P_OFF_TU + sw32(ar, ac), a0, a1, a2, a3);
#pragma unroll
                    for (int p = 0; p < 2; ++p) {
                        mma(uacc[mi][2 * p], a0, a1, a2, a3, bv[p][0], bv[p][1]);
                        mma(uacc[mi][2 * p + 1], a0, a1, a2, a3, bv[p][2], bv[p][3]);
                    }
                }
            }
        }
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int r = 16 * mi + g4, col = 32 * warp + 8 * n + 2 * t4;
                const int64_t o0 = ((int64_t) h * a.Tpad + t0 + r) * D + col, o1 = o0 + 8 * D;
                *reinterpret_cast<uint32_t *>(a.W + o0) = pack_bf16(wacc[mi][n][0], wacc[mi][n][1]);
                *reinterpret_cast<uint32_t *>(a.W + o1) = pack_bf16(wacc[mi][n][2], wacc[mi][n][3]);
                *reinterpret_cast<uint32_t *>(a.U + o0) = pack_bf16(uacc[mi][n][0], uacc[mi][n][1]);
                *reinterpret_cast<uint32_t *>(a.U + o1) = pack_bf16(uacc[mi][n][2], uacc[mi][n][3]);
            }
        }
    }
}

// ---------------------------------------------------------------- state
constexpr int BV = 32;                  // state rows per CTA (2 warps x 16)
constexpr int NSTAGE = 3;
constexpr int S_W = 0, S_Q = 8192, S_K = 16384, S_P = 24576, S_U = 26624, S_G = 28672;
constexpr int STAGE = 28800;            // 28672 + 128
constexpr int S_OFF_D  = NSTAGE * STAGE;          // delta  [32 t][32 v] bf16 (sw32)
constexpr int S_OFF_DT = S_OFF_D + 2048;          // delta~
constexpr int S_SMEM   = S_OFF_DT + 2048;

__device__ __forceinline__ void cp16(uint32_t dst, const void * src, bool valid) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(valid ? 16 : 0));
#else
    (void) dst; (void) src; (void) valid;
#endif
}
__device__ __forceinline__ void cp_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}
template <int N> __device__ __forceinline__ void cp_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
#endif
}

static __global__ void __launch_bounds__(64, 1) gdn_pf_state(const args a) {
    extern __shared__ __align__(128) uint8_t smem[];
    const uint32_t sbase = (uint32_t) __cvta_generic_to_shared(smem);
    const int h = blockIdx.x, vt = blockIdx.y;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g4 = lane >> 2, t4 = lane & 3;
    const int hk = h % a.HK, slot = slot_of(h, a.HK);
    const int vrow0 = vt * BV + 16 * warp;     // this warp's state rows (global v index)
    const int vl0 = 16 * warp;                 // ... within the CTA's 32-column U / delta tiles
    const int n_chunks = a.Tpad / BT;

    const float * sin = a.state_in + (int64_t) slot * D * D;
    float M[16][4];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const float2 x = *reinterpret_cast<const float2 *>(sin + (vrow0 + g4) * D + 8 * j + 2 * t4);
        const float2 y = *reinterpret_cast<const float2 *>(sin + (vrow0 + 8 + g4) * D + 8 * j + 2 * t4);
        M[j][0] = x.x; M[j][1] = x.y; M[j][2] = y.x; M[j][3] = y.y;
    }

    auto issue = [&](int c) {
        if (c < n_chunks) {
            const uint32_t st = sbase + (c % NSTAGE) * STAGE;
            const int t0 = c * BT;
            // W, Q, K: 3 x 32 rows x 16 chunks of 16 B
            for (int i = tid; i < 3 * 512; i += 64) {
                const int mat = i >> 9, r = (i >> 4) & 31, ch = i & 15;
                const int t = t0 + r;
                const __nv_bfloat16 * src = mat == 0 ? a.W + ((int64_t) h * a.Tpad + t) * D :
                                            mat == 1 ? a.qp + ((int64_t) min(t, a.T - 1) * FLA_HK + hk) * D :
                                                       a.kp + ((int64_t) min(t, a.T - 1) * FLA_HK + hk) * D;
                cp16(st + (mat == 0 ? S_W : mat == 1 ? S_Q : S_K) + sw128(r, 8 * ch), src + 8 * ch, mat == 0 || t < a.T);
            }
            // P [32][32] and U [32][BV]: 128 + 128 chunks; G: 8 chunks
            for (int i = tid; i < 264; i += 64) {
                if (i < 128) {
                    const int r = i >> 2, ch = i & 3;
                    cp16(st + S_P + sw32(r, 8 * ch), a.P + ((int64_t) h * a.Tpad + t0 + r) * BT + 8 * ch, true);
                } else if (i < 256) {
                    const int r = (i - 128) >> 2, ch = (i - 128) & 3;
                    cp16(st + S_U + sw32(r, 8 * ch), a.U + ((int64_t) h * a.Tpad + t0 + r) * D + vt * BV + 8 * ch, true);
                } else {
                    cp16(st + S_G + 16 * (i - 256), a.G + (int64_t) h * a.Tpad + t0 + 4 * (i - 256), true);
                }
            }
        }
        cp_commit();
    };

    issue(0);
    issue(1);
    for (int c = 0; c < n_chunks; ++c) {
        issue(c + 2);
        cp_wait<2>();
        __syncthreads();
        const uint32_t st = sbase + (c % NSTAGE) * STAGE;
        const float * sG = reinterpret_cast<const float *>(smem + (c % NSTAGE) * STAGE + S_G);
        const int t0 = c * BT;

        uint32_t Mb[16][2];
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            Mb[j][0] = pack_bf16(-M[j][0], -M[j][1]);
            Mb[j][1] = pack_bf16(-M[j][2], -M[j][3]);
        }
        // delta = U - W M^T and -Q M^T in one pass over d
        float dl[2][2][4], qm[2][2][4];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                const int r = 16 * mi + g4, col = vl0 + 8 * n + 2 * t4;
                const __nv_bfloat162 u0 = *reinterpret_cast<const __nv_bfloat162 *>(smem + (c % NSTAGE) * STAGE + S_U + sw32(r, col));
                const __nv_bfloat162 u1 = *reinterpret_cast<const __nv_bfloat162 *>(smem + (c % NSTAGE) * STAGE + S_U + sw32(r + 8, col));
                dl[mi][n][0] = __low2float(u0); dl[mi][n][1] = __high2float(u0);
                dl[mi][n][2] = __low2float(u1); dl[mi][n][3] = __high2float(u1);
                qm[mi][n][0] = qm[mi][n][1] = qm[mi][n][2] = qm[mi][n][3] = 0.0f;
            }
        }
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int ar = 16 * mi + (lane & 7) + 8 * ((lane >> 3) & 1), ac = 16 * kk + 8 * (lane >> 4);
                uint32_t a0, a1, a2, a3;
                ldsm_x4(st + S_W + sw128(ar, ac), a0, a1, a2, a3);
                mma(dl[mi][0], a0, a1, a2, a3, Mb[2 * kk][0], Mb[2 * kk + 1][0]);
                mma(dl[mi][1], a0, a1, a2, a3, Mb[2 * kk][1], Mb[2 * kk + 1][1]);
                ldsm_x4(st + S_Q + sw128(ar, ac), a0, a1, a2, a3);
                mma(qm[mi][0], a0, a1, a2, a3, Mb[2 * kk][0], Mb[2 * kk + 1][0]);
                mma(qm[mi][1], a0, a1, a2, a3, Mb[2 * kk][1], Mb[2 * kk + 1][1]);
            }
        }
        const float G_last = sG[BT - 1];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int r = 16 * mi + g4;
            const float e0 = __expf(G_last - sG[r]), e1 = __expf(G_last - sG[r + 8]);
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                const int col = vl0 + 8 * n + 2 * t4;
                *reinterpret_cast<uint32_t *>(smem + S_OFF_D  + sw32(r,     col)) = pack_bf16(dl[mi][n][0], dl[mi][n][1]);
                *reinterpret_cast<uint32_t *>(smem + S_OFF_D  + sw32(r + 8, col)) = pack_bf16(dl[mi][n][2], dl[mi][n][3]);
                *reinterpret_cast<uint32_t *>(smem + S_OFF_DT + sw32(r,     col)) = pack_bf16(e0 * dl[mi][n][0], e0 * dl[mi][n][1]);
                *reinterpret_cast<uint32_t *>(smem + S_OFF_DT + sw32(r + 8, col)) = pack_bf16(e1 * dl[mi][n][2], e1 * dl[mi][n][3]);
            }
        }
        __syncwarp();
        // O = scale (e^G Q M^T + P delta)
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const float e0 = -__expf(sG[16 * mi + g4]), e1 = -__expf(sG[16 * mi + g4 + 8]);
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                qm[mi][n][0] *= e0; qm[mi][n][1] *= e0; qm[mi][n][2] *= e1; qm[mi][n][3] *= e1;
            }
        }
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            uint32_t b0, b1, b2, b3;
            ldsm_x4_t(sbase + S_OFF_D + sw32(16 * kk + (lane & 7) + 8 * ((lane >> 3) & 1), vl0 + 8 * (lane >> 4)), b0, b1, b2, b3);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                if (kk <= mi) {
                    uint32_t a0, a1, a2, a3;
                    ldsm_x4(st + S_P + sw32(16 * mi + (lane & 7) + 8 * ((lane >> 3) & 1), 16 * kk + 8 * (lane >> 4)), a0, a1, a2, a3);
                    mma(qm[mi][0], a0, a1, a2, a3, b0, b1);
                    mma(qm[mi][1], a0, a1, a2, a3, b2, b3);
                }
            }
        }
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                const int t = t0 + 16 * mi + g4 + 8 * hh;
                if (t < a.T) {
                    __nv_bfloat16 * orow = a.out + ((int64_t) t * FLA_H + slot) * D + vrow0;
#pragma unroll
                    for (int n = 0; n < 2; ++n) {
                        *reinterpret_cast<uint32_t *>(orow + 8 * n + 2 * t4) =
                            pack_bf16(a.scale * qm[mi][n][2 * hh], a.scale * qm[mi][n][2 * hh + 1]);
                    }
                }
            }
        }
        // M = e^{G_L} M + delta~^T K
        const float gl = __expf(G_last);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            M[j][0] *= gl; M[j][1] *= gl; M[j][2] *= gl; M[j][3] *= gl;
        }
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            uint32_t a0, a1, a2, a3;
            ldsm_x4_t(sbase + S_OFF_DT + sw32(16 * kk + (lane & 7) + 8 * (lane >> 4), vl0 + 8 * ((lane >> 3) & 1)), a0, a1, a2, a3);
#pragma unroll
            for (int p = 0; p < 8; ++p) {
                uint32_t b0, b1, b2, b3;
                ldsm_x4_t(st + S_K + sw128(16 * kk + (lane & 7) + 8 * ((lane >> 3) & 1), 16 * p + 8 * (lane >> 4)), b0, b1, b2, b3);
                mma(M[2 * p], a0, a1, a2, a3, b0, b1);
                mma(M[2 * p + 1], a0, a1, a2, a3, b2, b3);
            }
        }
        __syncthreads();
    }
    cp_wait<0>();

    float * sout = a.state_out + (int64_t) slot * D * D;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        *reinterpret_cast<float2 *>(sout + (vrow0 + g4) * D + 8 * j + 2 * t4)     = make_float2(M[j][0], M[j][1]);
        *reinterpret_cast<float2 *>(sout + (vrow0 + 8 + g4) * D + 8 * j + 2 * t4) = make_float2(M[j][2], M[j][3]);
    }
}

static inline void launch(const args & a, cudaStream_t stream) {
    static bool attr[GGML_CUDA_MAX_DEVICES] = {};
    const int dev = ggml_cuda_get_device();
    if (!attr[dev]) { // the smem limit is per device
        cudaFuncSetAttribute(gdn_pf_state, cudaFuncAttributeMaxDynamicSharedMemorySize, S_SMEM);
        attr[dev] = true;
    }
    gdn_pf_prep<<<dim3(a.Tpad / BT, a.H), 128, 0, stream>>>(a);
    gdn_pf_state<<<dim3(a.H, D / BV), 64, S_SMEM, stream>>>(a);
}


// ================================================================ v2: T-only prep + role-split state kernel
// prep2 (grid: chunks x key heads): K K^T and Q K^T once per key head, then per v-head of the group: G, A, P, the
// 32x32 inverse, Tw = T diag(beta e^G), Tu = T diag(beta) -> global (3 x 2 KB per chunk and head, no W / U).
// state2 (grid: heads x 32-row v-tiles, 4 warps): warps 0, 1 (state) own 16 state rows each:
//   KM = K M^T, U = Tu V, delta = U - Tw KM, M = e^{G_L} M + delta~^T K, and publish the state's packed bf16 B
//   fragments; warps 2, 3 (output) compute Q M^T from the published fragments while the state warp works, then
//   O = scale (e^G Q M^T + P delta) after a pairwise named barrier.
struct args2 {
    const __nv_bfloat16 * qp; const __nv_bfloat16 * kp; const __nv_bfloat16 * vp;
    const float * gp; const float * betap;
    const float * state_in; float * state_out; __nv_bfloat16 * out;
    __nv_bfloat16 * Tw; __nv_bfloat16 * Tu; __nv_bfloat16 * P; float * G;   // [H][Tpad][32], G [H][Tpad]
    int T, Tpad, H, HK;
    float scale;
};

constexpr int Q2_OFF_K  = 0;
constexpr int Q2_OFF_Q  = 8192;
constexpr int Q2_OFF_KK = 16384;                 // f32 [32][33]
constexpr int Q2_OFF_QK = Q2_OFF_KK + 32 * 33 * 4;
constexpr int Q2_OFF_A  = Q2_OFF_QK + 32 * 33 * 4;
constexpr int Q2_OFF_G  = Q2_OFF_A + 32 * 33 * 4;
constexpr int Q2_OFF_B  = Q2_OFF_G + 128;
constexpr int Q2_OFF_X  = Q2_OFF_B + 128;
constexpr int Q2_SMEM   = Q2_OFF_X + 1024;

static __global__ void __launch_bounds__(128) gdn_pf_prep2(const args2 a) {
    __shared__ __align__(128) uint8_t smem[Q2_SMEM];
    const uint32_t sbase = (uint32_t) __cvta_generic_to_shared(smem);
    float * sKK = reinterpret_cast<float *>(smem + Q2_OFF_KK);
    float * sQK = reinterpret_cast<float *>(smem + Q2_OFF_QK);
    float * sA  = reinterpret_cast<float *>(smem + Q2_OFF_A);
    float * sG  = reinterpret_cast<float *>(smem + Q2_OFF_G);
    float * sBeta = reinterpret_cast<float *>(smem + Q2_OFF_B);
    float * sX  = reinterpret_cast<float *>(smem + Q2_OFF_X);
    const int c = blockIdx.x, hk = blockIdx.y;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g4 = lane >> 2, t4 = lane & 3;
    const int t0 = c * BT, L = min(BT, a.T - t0);

#pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int r = (warp * 8 + it) * 2 + (lane >> 4);   // 0..63
        const int mat = r >> 5, tok = r & 31, ch = lane & 15;
        uint4 x = make_uint4(0, 0, 0, 0);
        if (tok < L) {
            const __nv_bfloat16 * src = (mat == 0 ? a.kp : a.qp) + ((int64_t) (t0 + tok) * FLA_HK + hk) * D;
            x = *reinterpret_cast<const uint4 *>(src + 8 * ch);
        }
        *reinterpret_cast<uint4 *>(smem + (mat == 0 ? Q2_OFF_K : Q2_OFF_Q) + sw128(tok, 8 * ch)) = x;
    }
    __syncthreads();
    {
        const int mi = warp & 1;
        const bool isQ = warp >= 2;
        float acc[4][4];
#pragma unroll
        for (int n = 0; n < 4; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            uint32_t a0, a1, a2, a3;
            ldsm_x4(sbase + (isQ ? Q2_OFF_Q : Q2_OFF_K) + sw128(16 * mi + (lane & 7) + 8 * ((lane >> 3) & 1), 16 * kk + 8 * (lane >> 4)), a0, a1, a2, a3);
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                if (p <= mi) {
                    uint32_t b0, b1, b2, b3;
                    ldsm_x4(sbase + Q2_OFF_K + sw128(16 * p + (lane & 7) + 8 * (lane >> 4), 16 * kk + 8 * ((lane >> 3) & 1)), b0, b1, b2, b3);
                    mma(acc[2 * p], a0, a1, a2, a3, b0, b1);
                    mma(acc[2 * p + 1], a0, a1, a2, a3, b2, b3);
                }
            }
        }
        float * dst = isQ ? sQK : sKK;
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int i = 16 * mi + g4, j = 8 * n + 2 * t4;
            dst[i * 33 + j] = acc[n][0]; dst[i * 33 + j + 1] = acc[n][1];
            dst[(i + 8) * 33 + j] = acc[n][2]; dst[(i + 8) * 33 + j + 1] = acc[n][3];
        }
    }
    __syncthreads();

    const int ri = tid >> 2, rj0 = (tid & 3) * 8;   // this thread's row and 8 columns
    for (int hh = hk; hh < a.H; hh += a.HK) {
        const int slot = slot_of(hh, a.HK);
        if (warp == 0) {
            const float gv = lane < L ? a.gp[(int64_t) (t0 + lane) * FLA_H + slot] : 0.0f;
            sBeta[lane]    = lane < L ? a.betap[(int64_t) (t0 + lane) * FLA_H + slot] : 0.0f;
            float incl = gv;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const float y = __shfl_up_sync(0xffffffff, incl, o);
                if (lane >= o) incl += y;
            }
            sG[lane] = incl;
            a.G[(int64_t) hh * a.Tpad + t0 + lane] = incl;
        }
        __syncthreads();
        {
            const float Gi = sG[ri], bi = sBeta[ri];
            float pv[8];
#pragma unroll
            for (int jj = 0; jj < 8; ++jj) {
                const int j = rj0 + jj;
                const float e = __expf(Gi - sG[j]);
                if (j < ri) sA[ri * 33 + j] = bi * e * sKK[ri * 33 + j];
                pv[jj] = j <= ri ? e * sQK[ri * 33 + j] : 0.0f;
            }
            uint4 pp;
            pp.x = pack_bf16(pv[0], pv[1]); pp.y = pack_bf16(pv[2], pv[3]); pp.z = pack_bf16(pv[4], pv[5]); pp.w = pack_bf16(pv[6], pv[7]);
            *reinterpret_cast<uint4 *>(a.P + ((int64_t) hh * a.Tpad + t0 + ri) * BT + rj0) = pp;
        }
        __syncthreads();
        if (tid < 32) {
            const int b = tid >> 4, cc = tid & 15;
            const float * Ab = sA + (16 * b) * 33 + 16 * b;
            float x[16];
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                float sum = 0.0f;
#pragma unroll
                for (int j = 0; j < i; ++j) sum += Ab[i * 33 + j] * x[j];
                x[i] = i < cc ? 0.0f : (i == cc ? 1.0f : -sum);
            }
            float * Tb = sA + (16 * b + cc) * 33 + 16 * b;
#pragma unroll
            for (int i = 0; i < 16; ++i) if (i > cc) Tb[i] = x[i];
        }
        __syncthreads();
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int idx = tid + 128 * e, i = idx >> 4, j = idx & 15;
            const float * Ar = sA + (16 + i) * 33;
            const float * Tr = sA + j * 33;
            float x[4] = { Ar[j], 0.0f, 0.0f, 0.0f };
#pragma unroll
            for (int m = 1; m < 16; ++m) x[m & 3] += m > j ? Ar[m] * Tr[m] : 0.0f;
            sX[i * 16 + j] = (x[0] + x[1]) + (x[2] + x[3]);
        }
        __syncthreads();
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int idx = tid + 128 * e, i = idx >> 4, j = idx & 15;
            float y[4] = { sX[i * 16 + j], 0.0f, 0.0f, 0.0f };
#pragma unroll
            for (int ip = 0; ip < 15; ++ip) y[ip & 3] += ip < i ? sA[(16 + ip) * 33 + 16 + i] * sX[ip * 16 + j] : 0.0f;
            sA[j * 33 + 16 + i] = -((y[0] + y[1]) + (y[2] + y[3]));
        }
        __syncthreads();
        {
            float tw[8], tu[8];
#pragma unroll
            for (int jj = 0; jj < 8; ++jj) {
                const int j = rj0 + jj;
                const float t = j < ri ? sA[j * 33 + ri] : (j == ri ? 1.0f : 0.0f);
                tu[jj] = t * sBeta[j];
                tw[jj] = tu[jj] * __expf(sG[j]);
            }
            uint4 pw, pu;
            pw.x = pack_bf16(tw[0], tw[1]); pw.y = pack_bf16(tw[2], tw[3]); pw.z = pack_bf16(tw[4], tw[5]); pw.w = pack_bf16(tw[6], tw[7]);
            pu.x = pack_bf16(tu[0], tu[1]); pu.y = pack_bf16(tu[2], tu[3]); pu.z = pack_bf16(tu[4], tu[5]); pu.w = pack_bf16(tu[6], tu[7]);
            const int64_t o = ((int64_t) hh * a.Tpad + t0 + ri) * BT + rj0;
            *reinterpret_cast<uint4 *>(a.Tw + o) = pw;
            *reinterpret_cast<uint4 *>(a.Tu + o) = pu;
        }
        __syncthreads();
    }
}

constexpr int S2_K = 0, S2_Q = 8192, S2_V = 16384, S2_TW = 18432, S2_TU = 20480, S2_P = 22528, S2_G = 24576;
constexpr int S2_STAGE  = 24704;
constexpr int S2_NSTAGE = 3;
constexpr int S2_OFF_KM = S2_NSTAGE * S2_STAGE;    // KM  [32 t][32 v] bf16
constexpr int S2_OFF_D  = S2_OFF_KM + 2048;        // delta
constexpr int S2_OFF_DT = S2_OFF_D + 2048;         // delta~
constexpr int S2_OFF_MB = S2_OFF_DT + 2048;        // [2 buffers][2 state warps][32 lanes][32 x u32]
constexpr int S2_SMEM   = S2_OFF_MB + 2 * 2 * 4096;

__device__ __forceinline__ void named_bar(int id, int n) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(n));
#else
    (void) id; (void) n; __syncthreads();
#endif
}

static __global__ void __launch_bounds__(128, 1) gdn_pf_state2(const args2 a) {
    extern __shared__ __align__(128) uint8_t smem[];
    const uint32_t sbase = (uint32_t) __cvta_generic_to_shared(smem);
    const int h = blockIdx.x, vt = blockIdx.y;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g4 = lane >> 2, t4 = lane & 3;
    const bool is_state = warp < 2;
    const int pw = warp & 1;                       // pair index: state warp pw <-> output warp 2 + pw
    const int hk = h % a.HK, slot = slot_of(h, a.HK);
    const int vrow0 = vt * BV + 16 * pw;
    const int vl0 = 16 * pw;
    const int n_chunks = a.Tpad / BT;

    float M[16][4];
    uint32_t Mb[16][2];   // state warps: packed -M of the current chunk (published to the output warp too)
    if (is_state) {
        const float * sin = a.state_in + (int64_t) slot * D * D;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float2 x = *reinterpret_cast<const float2 *>(sin + (vrow0 + g4) * D + 8 * j + 2 * t4);
            const float2 y = *reinterpret_cast<const float2 *>(sin + (vrow0 + 8 + g4) * D + 8 * j + 2 * t4);
            M[j][0] = x.x; M[j][1] = x.y; M[j][2] = y.x; M[j][3] = y.y;
        }
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            Mb[j][0] = pack_bf16(-M[j][0], -M[j][1]);
            Mb[j][1] = pack_bf16(-M[j][2], -M[j][3]);
        }
        uint4 * mb = reinterpret_cast<uint4 *>(smem + S2_OFF_MB + (0 * 2 + pw) * 4096 + lane * 128);
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            mb[q] = make_uint4(Mb[2 * q][0], Mb[2 * q][1], Mb[2 * q + 1][0], Mb[2 * q + 1][1]);
        }
    }

    auto issue = [&](int c) {
        if (c < n_chunks) {
            const uint32_t st = sbase + (c % S2_NSTAGE) * S2_STAGE;
            const int t0 = c * BT;
            for (int i = tid; i < 2 * 512; i += 128) {
                const int mat = i >> 9, r = (i >> 4) & 31, ch = i & 15;
                const int t = t0 + r;
                const __nv_bfloat16 * src = (mat == 0 ? a.kp : a.qp) + ((int64_t) min(t, a.T - 1) * FLA_HK + hk) * D;
                cp16(st + (mat == 0 ? S2_K : S2_Q) + sw128(r, 8 * ch), src + 8 * ch, t < a.T);
            }
            for (int i = tid; i < 4 * 128 + 8; i += 128) {
                const int mat = i >> 7, r = (i >> 2) & 31, ch = i & 3;
                if (mat == 0) {
                    const int t = t0 + r;
                    cp16(st + S2_V + sw32(r, 8 * ch), a.vp + ((int64_t) min(t, a.T - 1) * FLA_H + slot) * D + vt * BV + 8 * ch, t < a.T);
                } else if (mat < 4) {
                    const __nv_bfloat16 * base = mat == 1 ? a.Tw : mat == 2 ? a.Tu : a.P;
                    cp16(st + (mat == 1 ? S2_TW : mat == 2 ? S2_TU : S2_P) + sw32(r, 8 * ch),
                         base + ((int64_t) h * a.Tpad + t0 + r) * BT + 8 * ch, true);
                } else {
                    const int q = i - 512;
                    cp16(st + S2_G + 16 * q, a.G + (int64_t) h * a.Tpad + t0 + 4 * q, true);
                }
            }
        }
        cp_commit();
    };

    issue(0);
    issue(1);
    for (int c = 0; c < n_chunks; ++c) {
        issue(c + 2);
        cp_wait<2>();
        __syncthreads();
        const uint32_t st = sbase + (c % S2_NSTAGE) * S2_STAGE;
        const float * sG = reinterpret_cast<const float *>(smem + (c % S2_NSTAGE) * S2_STAGE + S2_G);
        const int t0 = c * BT;
        const float G_last = sG[BT - 1];

        if (is_state) {
            // U = Tu V (own 16 columns) and KM = -K M^T
            float dl[2][2][4], km[2][2][4];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                for (int n = 0; n < 2; ++n)
#pragma unroll
                    for (int e = 0; e < 4; ++e) dl[mi][n][e] = km[mi][n][e] = 0.0f;
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                uint32_t b0, b1, b2, b3;
                ldsm_x4_t(st + S2_V + sw32(16 * kk + (lane & 7) + 8 * ((lane >> 3) & 1), vl0 + 8 * (lane >> 4)), b0, b1, b2, b3);
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    if (kk <= mi) {
                        uint32_t a0, a1, a2, a3;
                        ldsm_x4(st + S2_TU + sw32(16 * mi + (lane & 7) + 8 * ((lane >> 3) & 1), 16 * kk + 8 * (lane >> 4)), a0, a1, a2, a3);
                        mma(dl[mi][0], a0, a1, a2, a3, b0, b1);
                        mma(dl[mi][1], a0, a1, a2, a3, b2, b3);
                    }
                }
            }
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    uint32_t a0, a1, a2, a3;
                    ldsm_x4(st + S2_K + sw128(16 * mi + (lane & 7) + 8 * ((lane >> 3) & 1), 16 * kk + 8 * (lane >> 4)), a0, a1, a2, a3);
                    mma(km[mi][0], a0, a1, a2, a3, Mb[2 * kk][0], Mb[2 * kk + 1][0]);
                    mma(km[mi][1], a0, a1, a2, a3, Mb[2 * kk][1], Mb[2 * kk + 1][1]);
                }
            }
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                for (int n = 0; n < 2; ++n) {
                    const int r = 16 * mi + g4, col = vl0 + 8 * n + 2 * t4;
                    *reinterpret_cast<uint32_t *>(smem + S2_OFF_KM + sw32(r,     col)) = pack_bf16(km[mi][n][0], km[mi][n][1]);
                    *reinterpret_cast<uint32_t *>(smem + S2_OFF_KM + sw32(r + 8, col)) = pack_bf16(km[mi][n][2], km[mi][n][3]);
                }
            }
            __syncwarp();
            // delta = U + Tw (-K M^T)
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                uint32_t b0, b1, b2, b3;
                ldsm_x4_t(sbase + S2_OFF_KM + sw32(16 * kk + (lane & 7) + 8 * ((lane >> 3) & 1), vl0 + 8 * (lane >> 4)), b0, b1, b2, b3);
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    if (kk <= mi) {
                        uint32_t a0, a1, a2, a3;
                        ldsm_x4(st + S2_TW + sw32(16 * mi + (lane & 7) + 8 * ((lane >> 3) & 1), 16 * kk + 8 * (lane >> 4)), a0, a1, a2, a3);
                        mma(dl[mi][0], a0, a1, a2, a3, b0, b1);
                        mma(dl[mi][1], a0, a1, a2, a3, b2, b3);
                    }
                }
            }
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int r = 16 * mi + g4;
                const float e0 = __expf(G_last - sG[r]), e1 = __expf(G_last - sG[r + 8]);
#pragma unroll
                for (int n = 0; n < 2; ++n) {
                    const int col = vl0 + 8 * n + 2 * t4;
                    *reinterpret_cast<uint32_t *>(smem + S2_OFF_D  + sw32(r,     col)) = pack_bf16(dl[mi][n][0], dl[mi][n][1]);
                    *reinterpret_cast<uint32_t *>(smem + S2_OFF_D  + sw32(r + 8, col)) = pack_bf16(dl[mi][n][2], dl[mi][n][3]);
                    *reinterpret_cast<uint32_t *>(smem + S2_OFF_DT + sw32(r,     col)) = pack_bf16(e0 * dl[mi][n][0], e0 * dl[mi][n][1]);
                    *reinterpret_cast<uint32_t *>(smem + S2_OFF_DT + sw32(r + 8, col)) = pack_bf16(e1 * dl[mi][n][2], e1 * dl[mi][n][3]);
                }
            }
            __syncwarp();
            named_bar(1 + pw, 64);   // delta ready for the output warp
            // M = e^{G_L} M + delta~^T K
            const float gl = __expf(G_last);
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                M[j][0] *= gl; M[j][1] *= gl; M[j][2] *= gl; M[j][3] *= gl;
            }
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                uint32_t a0, a1, a2, a3;
                ldsm_x4_t(sbase + S2_OFF_DT + sw32(16 * kk + (lane & 7) + 8 * (lane >> 4), vl0 + 8 * ((lane >> 3) & 1)), a0, a1, a2, a3);
#pragma unroll
                for (int p = 0; p < 8; ++p) {
                    uint32_t b0, b1, b2, b3;
                    ldsm_x4_t(st + S2_K + sw128(16 * kk + (lane & 7) + 8 * ((lane >> 3) & 1), 16 * p + 8 * (lane >> 4)), b0, b1, b2, b3);
                    mma(M[2 * p], a0, a1, a2, a3, b0, b1);
                    mma(M[2 * p + 1], a0, a1, a2, a3, b2, b3);
                }
            }
            // publish the next chunk's state fragments
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                Mb[j][0] = pack_bf16(-M[j][0], -M[j][1]);
                Mb[j][1] = pack_bf16(-M[j][2], -M[j][3]);
            }
            uint4 * mb = reinterpret_cast<uint4 *>(smem + S2_OFF_MB + (((c + 1) & 1) * 2 + pw) * 4096 + lane * 128);
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                mb[q] = make_uint4(Mb[2 * q][0], Mb[2 * q][1], Mb[2 * q + 1][0], Mb[2 * q + 1][1]);
            }
        } else {
            // -Q M^T from the published fragments
            const uint4 * mb = reinterpret_cast<const uint4 *>(smem + S2_OFF_MB + ((c & 1) * 2 + pw) * 4096 + lane * 128);
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                const uint4 x = mb[q];
                Mb[2 * q][0] = x.x; Mb[2 * q][1] = x.y; Mb[2 * q + 1][0] = x.z; Mb[2 * q + 1][1] = x.w;
            }
            float qm[2][2][4];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                for (int n = 0; n < 2; ++n) qm[mi][n][0] = qm[mi][n][1] = qm[mi][n][2] = qm[mi][n][3] = 0.0f;
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    uint32_t a0, a1, a2, a3;
                    ldsm_x4(st + S2_Q + sw128(16 * mi + (lane & 7) + 8 * ((lane >> 3) & 1), 16 * kk + 8 * (lane >> 4)), a0, a1, a2, a3);
                    mma(qm[mi][0], a0, a1, a2, a3, Mb[2 * kk][0], Mb[2 * kk + 1][0]);
                    mma(qm[mi][1], a0, a1, a2, a3, Mb[2 * kk][1], Mb[2 * kk + 1][1]);
                }
            }
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const float e0 = -__expf(sG[16 * mi + g4]), e1 = -__expf(sG[16 * mi + g4 + 8]);
#pragma unroll
                for (int n = 0; n < 2; ++n) {
                    qm[mi][n][0] *= e0; qm[mi][n][1] *= e0; qm[mi][n][2] *= e1; qm[mi][n][3] *= e1;
                }
            }
            named_bar(1 + pw, 64);   // wait for delta
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                uint32_t b0, b1, b2, b3;
                ldsm_x4_t(sbase + S2_OFF_D + sw32(16 * kk + (lane & 7) + 8 * ((lane >> 3) & 1), vl0 + 8 * (lane >> 4)), b0, b1, b2, b3);
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    if (kk <= mi) {
                        uint32_t a0, a1, a2, a3;
                        ldsm_x4(st + S2_P + sw32(16 * mi + (lane & 7) + 8 * ((lane >> 3) & 1), 16 * kk + 8 * (lane >> 4)), a0, a1, a2, a3);
                        mma(qm[mi][0], a0, a1, a2, a3, b0, b1);
                        mma(qm[mi][1], a0, a1, a2, a3, b2, b3);
                    }
                }
            }
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                for (int hh = 0; hh < 2; ++hh) {
                    const int t = t0 + 16 * mi + g4 + 8 * hh;
                    if (t < a.T) {
                        __nv_bfloat16 * orow = a.out + ((int64_t) t * FLA_H + slot) * D + vrow0;
#pragma unroll
                        for (int n = 0; n < 2; ++n) {
                            *reinterpret_cast<uint32_t *>(orow + 8 * n + 2 * t4) =
                                pack_bf16(a.scale * qm[mi][n][2 * hh], a.scale * qm[mi][n][2 * hh + 1]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
    cp_wait<0>();

    if (is_state) {
        float * sout = a.state_out + (int64_t) slot * D * D;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            *reinterpret_cast<float2 *>(sout + (vrow0 + g4) * D + 8 * j + 2 * t4)     = make_float2(M[j][0], M[j][1]);
            *reinterpret_cast<float2 *>(sout + (vrow0 + 8 + g4) * D + 8 * j + 2 * t4) = make_float2(M[j][2], M[j][3]);
        }
    }
}

static inline void launch2(const args2 & a, cudaStream_t stream) {
    static bool attr[GGML_CUDA_MAX_DEVICES] = {};
    const int dev = ggml_cuda_get_device();
    if (!attr[dev]) { // the smem limit is per device
        cudaFuncSetAttribute(gdn_pf_state2, cudaFuncAttributeMaxDynamicSharedMemorySize, S2_SMEM);
        attr[dev] = true;
    }
    gdn_pf_prep2<<<dim3(a.Tpad / BT, a.HK), 128, 0, stream>>>(a);
    gdn_pf_state2<<<dim3(a.H, D / BV), 128, S2_SMEM, stream>>>(a);
}

} // namespace gdn_pf
