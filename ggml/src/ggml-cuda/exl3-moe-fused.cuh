#pragma once

// Fused single-token EXL3 MoE layer (mul1 codebook experts): gate/up gemv -> swiglu(_clamp) -> down gemv ->
// router-weighted expert sum, in ONE persistent launch. Blocks (8 warps) pull work items from a global
// ticket counter in dependency order, so an item only ever waits on items that were handed out before it
// and are therefore held by resident blocks (forward progress with an occupancy-sized grid). Weight
// strips are cp.async'd before an item waits on its inputs, so DRAM streams across phase boundaries.
//   GU item (pair, mat, 128-col block, k-range): quantizes its own activation slice, writes partials
//   C  warp (pair, 128-col group): sums gate/up partials, had + svh, glu, * down suh, had, int8 quant
//   D  item (128-col block, pair, k-range): down partials
//   E  warp (128-col group): sums down partials per pair, had + svh, * router weight, sum over experts
// The last block to exit resets the ticket and dependency counters for the next launch.
// An optional dense shared expert (same n1, own bit width) joins as one extra pair per token with weight 1;
// its wider strips stream through a ring of the routed experts' per-warp weight buffers.

#include "exl3-gemv-int8.cuh"
#include "unary.cuh"

namespace exl3_moe_fused {

constexpr int THREADS = 256;
constexpr int NG1     = 4;   // 128-groups per gate/up item (k range 512)
constexpr int NG2     = 4;   // 128-groups per down item
constexpr int MIN_BLOCKS = 4;
constexpr int LAG     = 8;   // pairs of gate/up issued ahead of the down pass
constexpr int MAX_TOKENS = 8;

// one projection: weights with expert stride s (bytes, 0 for the shared expert), input/output signs
struct proj {
    const uint8_t * B; size_t s;
    const half * suh; const half * svh;
    const void * const * table;          // device-routed experts: per-expert weights, else B + expert * s
};

struct args {
    proj m[2][3];                        // [routed, shared][gate, up, down]
    const float * x; int x_nb1;          // [n_tokens][k1]
    const int32_t * ids; int ids_nb1;    // [n_tokens][n_used]
    const float * w; int w_nb1;          // [n_tokens][n_used]
    int n_used, n_tok, pairs;            // pairs = (shared ? n_tok : 0) + n_tok * n_used, shared pairs first
    float limit;                         // 0: plain swiglu
    float * out;                         // [n_tokens][k1]
    float * part1;                       // [pairs][2][KW1][n1]
    uint32_t * xq2;                      // [pairs][n1/16][16]
    float2 * xs2;                        // [pairs][n1/128]
    float * part2;                       // [pairs][KW2][k1]
    int * sync;                          // ticket, done, gu[pairs], c[pairs], d[k1/128]; zero at rest
    int k1, n1;
    int sh_k2;                           // shared expert half-bit width for moe_mix (0 = none)
    int up_k2;                           // uniform routed up half-bit width (0 = EXL3_MIX)
    int down_k2;                         // uniform routed down half-bit width (0 = EXL3_MIX)
    const float * routed_norm_w;         // optional trailing RMSNorm weight [k1] on routed sum
    float routed_norm_eps;
    float * rms_sq;                      // zero-at-rest single-float accumulator for trailing RMSNorm
    unsigned int * rms_cnt;              // zero-at-rest single-uint barrier counter for trailing RMSNorm
    const void * sh_gate_w;              // optional [k1] scalar gate weight for shared expert
    bool sh_gate_bf16;
    bool sh_gate_round_x_bf16;
    const float * hc_res;                // optional DSV4_HC_POST residual [n_tok, 4, k1]
    const float * hc_inj;                // optional DSV4_HC_POST inject
    int64_t hc_inj_sp0, hc_inj_sp1;
    float hc_inj_scale;
};

// sync ints a launch uses
static __host__ __device__ inline int sync_count(int pairs, int k1) {
    return 2 + 2 * pairs + k1 / 128;
}

#if !defined(GGML_USE_HIP) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
__device__ __forceinline__ int ld_acquire(const int * p) {
    int v;
    asm volatile("ld.acquire.gpu.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ void wait_ge(const int * p, int target) {
    while (ld_acquire(p) < target) __nanosleep(64);
}

// 2-bit window extraction for 8 consecutive trellis positions (all 8 from two words)
__device__ __forceinline__ void ext8w_2(const uint32_t * ptr, int t0, uint32_t (&w)[8]) {
    const uint32_t i1 = t0 >> 4;
    const uint32_t i0 = (i1 + 15) & 15;
    const uint32_t a = ptr[i0];
    const uint32_t b = ptr[i1];
    const uint32_t s = ((~t0) & 8) << 1;
    const uint32_t c0 = __funnelshift_r(b, a, s);
    const uint32_t c2 = __funnelshift_r(b, a, s + 2);
    const uint32_t c4 = __funnelshift_r(b, a, s + 4);
    const uint32_t c6 = __funnelshift_r(b, a, s + 6);
    w[7] = __byte_perm(c0, 0, 0x4410); w[3] = __byte_perm(c0, 0, 0x4421);
    w[6] = __byte_perm(c2, 0, 0x4410); w[2] = __byte_perm(c2, 0, 0x4421);
    w[5] = __byte_perm(c4, 0, 0x4410); w[1] = __byte_perm(c4, 0, 0x4421);
    w[4] = __byte_perm(c6, 0, 0x4410); w[0] = __byte_perm(c6, 0, 0x4421);
}

// int8-quantize one 128-group held as 4 values per lane into the pre-splatted layout at dst (128 words)
__device__ __forceinline__ float2 quant_group(float (&v)[4], int lane, uint32_t * dst) {
    const float k_inv = __half2float(__ushort_as_half(0x1eee));
    const float bias  = __half2float(__ushort_as_half(0xc931));
    const float cbias = 1024.0f * k_inv + bias;
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) { v[i] *= exl3_had::SCALE; amax = fmaxf(amax, fabsf(v[i])); }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float q = fmaxf(amax, 1e-30f) / 127.0f;
    const float qi = 1.0f / q;
    int s = 0;
    dst += (lane >> 2) * 16;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int iq = max(-127, min(127, __float2int_rn(v[i] * qi)));
        s += iq;
        const int r = (lane & 3) * 4 + i;
        dst[((r & 7) >> 1) * 4 + ((r & 1) | (r >> 3) << 1)] = uint32_t(uint8_t(iq)) * 0x01010101u;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    return make_float2(q * k_inv, q * cbias * float(s));
}

__device__ __forceinline__ float4 ld_half4(const half * p) {
    const half2 a = *reinterpret_cast<const half2 *>(p), b = *reinterpret_cast<const half2 *>(p + 2);
    return make_float4(__low2float(a), __high2float(a), __low2float(b), __high2float(b));
}

// the 16-column strip starting at k-tile kt0 of column tile nt (K2 = 2*K half-bits)
template <int K2>
__device__ __forceinline__ const uint32_t * strip_hb(const uint8_t * B, int nt, int kslices, int kt0) {
    return reinterpret_cast<const uint32_t *>(B) + (size_t(nt) * kslices + kt0) * (4 * K2);
}

// the 16-column strip starting at k-tile kt0 of column tile nt
template <int bits>
__device__ __forceinline__ const uint32_t * strip(const uint8_t * B, int nt, int kslices, int kt0) {
    return strip_hb<2 * bits>(B, nt, kslices, kt0);
}

__device__ __forceinline__ void cp_async_wait_n(int n) {
    if      (n <= 0) exl3_int8::cp_async_wait<0>();
    else if (n == 1) exl3_int8::cp_async_wait<1>();
    else if (n == 2) exl3_int8::cp_async_wait<2>();
    else if (n == 3) exl3_int8::cp_async_wait<3>();
    else             exl3_int8::cp_async_wait<4>();
}

// one 128-group of a strip (8 k-tiles = 32*K2 words, always 16B-aligned) into a warp buffer slot
template <int K2>
__device__ __forceinline__ void load_group_hb(uint32_t * dst, const uint32_t * src, int lane) {
#pragma unroll
    for (int i = lane * 4; i < 32 * K2; i += 128) exl3_int8::cp_async16(dst + i, src + i);
    exl3_int8::cp_async_commit();
}

// one 128-group of a strip (8 k-tiles) into a warp buffer slot, as its own cp.async group
template <int bits>
__device__ __forceinline__ void load_group(uint32_t * dst, const uint32_t * src, int lane) {
    load_group_hb<2 * bits>(dst, src, lane);
}

template <int K2, int NG, int SLOTS>
__device__ __forceinline__ void load_weights_hb(uint32_t * sw, const uint32_t * src, int lane, int ng = NG) {
#pragma unroll
    for (int g = 0; g < (NG < SLOTS ? NG : SLOTS); ++g) {
        if (g < ng) load_group_hb<K2>(sw + g * (32 * K2), src + g * (32 * K2), lane);
    }
}

// prime the warp's SLOTS group buffers with the strip's first groups; dot_tile streams the rest
template <int bits, int NG, int SLOTS>
__device__ __forceinline__ void load_weights(uint32_t * sw, const uint32_t * src, int lane, int ng = NG) {
    load_weights_hb<2 * bits, NG, SLOTS>(sw, src, lane, ng);
}

// one warp: 16 columns x ng <= NG groups for half-bit width K2; sa pre-splatted; lane g < ng holds gs
template <int K2, int NG, int SLOTS>
__device__ __forceinline__ float2 dot_tile_hb(uint32_t * sw, const uint32_t * src, const uint32_t * sa, float2 gs, int lane, int ng = NG) {
    static_assert(NG <= 5 && SLOTS >= 1, "cp.async wait depth");
    constexpr int TW = 4 * K2;
    const int t0 = lane << 3;
    float f0 = 0.0f, f1 = 0.0f;
#pragma unroll
    for (int g = 0; g < NG; ++g) {
        if (g >= ng) break;
        cp_async_wait_n(min(SLOTS, ng - g) - 1);
        __syncwarp();
        const uint32_t * sg = sw + (g % SLOTS) * 8 * TW;
        int a0 = 0, a1 = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int kb = g * 8 + j;
            uint32_t w[8];
            if constexpr (K2 == 4) ext8w_2(sg + j * TW, t0, w);
            else exl3_int8::ext8w_hb<K2>(sg + j * TW, t0, w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]);
#pragma unroll
            for (int i = 0; i < 8; ++i) w[i] *= 0x83DCD12Du;
            const uint4 av = *reinterpret_cast<const uint4 *>(sa + kb * 16 + (lane & 3) * 4);
            a0 = exl3_int8::dp4a_us(w[0], av.x, a0); a0 = exl3_int8::dp4a_us(w[1], av.y, a0);
            a0 = exl3_int8::dp4a_us(w[2], av.z, a0); a0 = exl3_int8::dp4a_us(w[3], av.w, a0);
            a1 = exl3_int8::dp4a_us(w[4], av.x, a1); a1 = exl3_int8::dp4a_us(w[5], av.y, a1);
            a1 = exl3_int8::dp4a_us(w[6], av.z, a1); a1 = exl3_int8::dp4a_us(w[7], av.w, a1);
        }
        const float qk = __shfl_sync(0xffffffffu, gs.x, g);
        f0 += qk * float(a0);
        f1 += qk * float(a1);
        if (g + SLOTS < ng) {
            // every lane is done reading the slot before the next group lands in it
            __syncwarp();
            load_group_hb<K2>(sw + (g % SLOTS) * 8 * TW, src + (g + SLOTS) * 8 * TW, lane);
        }
    }
    f0 += __shfl_xor_sync(0xffffffffu, f0, 1); f0 += __shfl_xor_sync(0xffffffffu, f0, 2);
    f1 += __shfl_xor_sync(0xffffffffu, f1, 1); f1 += __shfl_xor_sync(0xffffffffu, f1, 2);
    float bsum = lane < ng ? gs.y : 0.0f;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) bsum += __shfl_xor_sync(0xffffffffu, bsum, o);
    return make_float2(f0 + bsum, f1 + bsum);
}

// one warp: 16 columns x ng <= NG groups; sa pre-splatted; lane g < ng holds gs = group g scales
template <int bits, int NG, int SLOTS>
__device__ __forceinline__ float2 dot_tile(uint32_t * sw, const uint32_t * src, const uint32_t * sa, float2 gs, int lane, int ng = NG) {
    return dot_tile_hb<2 * bits, NG, SLOTS>(sw, src, sa, gs, lane, ng);
}

__device__ __forceinline__ void store_tile(float * dst, float2 f, int lane) {
    if (!(lane & 3)) {
        dst[lane >> 2]       = f.x;
        dst[(lane >> 2) + 8] = f.y;
    }
}

// block-level release: every thread's prior global writes, then one counter increment
__device__ __forceinline__ void signal_block(int * ctr) {
    __syncthreads();
    if (threadIdx.x == 0) { __threadfence(); atomicAdd(ctr, 1); }
}
#endif // !defined(GGML_USE_HIP) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE

// BS: shared expert bits (0: none). Weight buffers are sized for the routed strips only.
template <int BG, int BD, int BS>
struct cfg {
    static constexpr int WW = NG1 * 64 * BG > NG2 * 64 * BD ? NG1 * 64 * BG : NG2 * 64 * BD;  // words per warp
    static constexpr int SA = (NG1 > NG2 ? NG1 : NG2) * 128;
    static constexpr int BSX = BS ? BS : BG;
    static constexpr int SLOTS1 = WW / (64 * BSX) < NG1 ? WW / (64 * BSX) : NG1;
    static constexpr int SLOTS2 = WW / (64 * BSX) < NG2 ? WW / (64 * BSX) : NG2;
};

// grid = resident blocks, block = THREADS
template <int BG, int BD, int BS>
__global__ void __launch_bounds__(THREADS, MIN_BLOCKS) moe(const args a) {
#if !defined(GGML_USE_HIP) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    using C = cfg<BG, BD, BS>;
    constexpr int BSX = C::BSX;
    __shared__ __align__(16) uint32_t sw_all[8 * C::WW];
    __shared__ __align__(16) uint32_t sa[C::SA];
    __shared__ __align__(16) float sfin[128];
    __shared__ float2 sgs[8];
    __shared__ int s_ticket;

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int k1 = a.k1, n1 = a.n1, P = a.pairs, NS = BS ? a.n_tok : 0;
    uint32_t * sw = sw_all + warp * C::WW;
    const int NB1 = n1 / 128, KW1 = k1 / 128 / NG1;
    const int NB2 = k1 / 128, KW2 = (NB1 + NG2 - 1) / NG2;   // the last down item may hold fewer groups
    // per pair: G gate/up items, then Cp glu items + Dp down items issued lag pairs later; E items last
    const int G = 2 * NB1 * KW1, Cp = (NB1 + 7) / 8, Dp = NB2 * KW2, CD = Cp + Dp;
    const int lag = min(LAG, P);
    const int head = lag * G, mid = (P - lag) * (G + CD), tail = lag * CD;
    const int total = head + mid + tail + (NB2 + 7) / 8;
    int * ctr_gu = a.sync + 2;
    int * ctr_c  = ctr_gu + P;
    int * ctr_d  = ctr_c + P;

    for (;;) {
        if (threadIdx.x == 0) s_ticket = atomicAdd(a.sync, 1);
        __syncthreads();
        const int it = s_ticket;
        __syncthreads();
        if (it >= total) break;
        // kind 0 = gate/up, 1 = glu, 2 = down, 3 = expert sum
        int kind, pair = 0, r;
        if (it < head) {
            kind = 0; pair = it / G; r = it - pair * G;
        } else if (it < head + mid) {
            const int s = (it - head) / (G + CD);
            r = it - head - s * (G + CD);
            if (r < G) { kind = 0; pair = s + lag; }
            else       { kind = 1; pair = s; r -= G; }
        } else if (it < head + mid + tail) {
            const int s = (it - head - mid) / CD;
            kind = 1; pair = P - lag + s; r = it - head - mid - s * CD;
        } else {
            kind = 3; r = it - head - mid - tail;
        }
        if (kind == 1 && r >= Cp) { kind = 2; r -= Cp; }
        const bool sh = pair < NS;
        const int t = sh ? pair : (pair - NS) / a.n_used, e = sh ? 0 : pair - NS - t * a.n_used;
        const int expert = kind == 3 || sh ? 0 : a.ids[size_t(t) * a.ids_nb1 + e];

        if (kind == 0) {
            const int mat = r / (NB1 * KW1); r -= mat * NB1 * KW1;
            const int nb = r / KW1, wk = r - nb * KW1;
            if (expert >= 0) {
                const proj & p = a.m[sh][mat];
                const uint8_t * B = p.table ? static_cast<const uint8_t *>(p.table[expert]) : p.B + size_t(expert) * p.s;
                const int nt = nb * 8 + warp, kt0 = wk * NG1 * 8;
                if (BS && sh) load_weights<BSX, NG1, C::SLOTS1>(sw, strip<BSX>(B, nt, k1 / 16, kt0), lane);
                else          load_weights<BG,  NG1, NG1>      (sw, strip<BG> (B, nt, k1 / 16, kt0), lane);
                if (warp < NG1) {
                    const int col = (wk * NG1 + warp) * 128 + lane * 4;
                    const float4 xv = *reinterpret_cast<const float4 *>(a.x + size_t(t) * a.x_nb1 + col);
                    const float4 s = ld_half4(p.suh + size_t(expert) * k1 + col);
                    float v[4] = { xv.x * s.x, xv.y * s.y, xv.z * s.z, xv.w * s.w };
                    exl3_had::had128(v[0], v[1], v[2], v[3], lane);
                    const float2 gs = quant_group(v, lane, sa + warp * 128);
                    if (lane == 0) sgs[warp] = gs;
                }
                __syncthreads();
                const float2 gs = lane < NG1 ? sgs[lane] : make_float2(0.0f, 0.0f);
                const float2 f = BS && sh ? dot_tile<BSX, NG1, C::SLOTS1>(sw, strip<BSX>(B, nt, k1 / 16, kt0), sa, gs, lane)
                                          : dot_tile<BG,  NG1, NG1>      (sw, strip<BG> (B, nt, k1 / 16, kt0), sa, gs, lane);
                store_tile(a.part1 + ((size_t(pair) * 2 + mat) * KW1 + wk) * n1 + nt * 16, f, lane);
            }
            signal_block(ctr_gu + pair);
        } else if (kind == 1) {
            const int cg = r * 8 + warp;
            if (cg < NB1) {
                if (lane == 0) wait_ge(ctr_gu + pair, G);
                __syncwarp();
                if (expert >= 0) {
                    const int c = cg * 128 + lane * 4;
                    float h[2][4];
                    float4 accs[2] = { make_float4(0.0f, 0.0f, 0.0f, 0.0f), make_float4(0.0f, 0.0f, 0.0f, 0.0f) };
                    // both matrices' partials in batches of 4 independent loads (L2 latency, not a serial chain)
                    for (int wk = 0; wk < KW1; wk += 4) {
                        float4 q[2][4];
#pragma unroll
                        for (int mat = 0; mat < 2; ++mat) {
                            const float * p = a.part1 + (size_t(pair) * 2 + mat) * KW1 * n1 + c;
#pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                q[mat][i] = wk + i < KW1 ? __ldcg(reinterpret_cast<const float4 *>(p + size_t(wk + i) * n1))
                                                         : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                            }
                        }
#pragma unroll
                        for (int mat = 0; mat < 2; ++mat) {
#pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                accs[mat].x += q[mat][i].x; accs[mat].y += q[mat][i].y;
                                accs[mat].z += q[mat][i].z; accs[mat].w += q[mat][i].w;
                            }
                        }
                    }
#pragma unroll
                    for (int mat = 0; mat < 2; ++mat) {
                        float4 acc = accs[mat];
                        exl3_had::had128(acc.x, acc.y, acc.z, acc.w, lane);
                        const float4 sv = ld_half4(a.m[sh][mat].svh + size_t(expert) * n1 + c);
                        h[mat][0] = acc.x * exl3_had::SCALE * sv.x; h[mat][1] = acc.y * exl3_had::SCALE * sv.y;
                        h[mat][2] = acc.z * exl3_had::SCALE * sv.z; h[mat][3] = acc.w * exl3_had::SCALE * sv.w;
                    }
                    const float4 sd = ld_half4(a.m[sh][2].suh + size_t(expert) * n1 + c);
                    const float sdv[4] = { sd.x, sd.y, sd.z, sd.w };
                    float v[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float g = h[0][i], up = h[1][i];
                        v[i] = (a.limit > 0.0f ? ggml_cuda_op_swiglu_clamp_single(g, up, a.limit) :
                                                 ggml_cuda_op_silu_single(g) * up) * sdv[i];
                    }
                    exl3_had::had128(v[0], v[1], v[2], v[3], lane);
                    const float2 gs = quant_group(v, lane, a.xq2 + (size_t(pair) * NB1 + cg) * 128);
                    if (lane == 0) a.xs2[size_t(pair) * NB1 + cg] = gs;
                }
                __syncwarp();
                if (lane == 0) { __threadfence(); atomicAdd(ctr_c + pair, 1); }
            }
        } else if (kind == 2) {
            const int nb = r / KW2, wk = r - nb * KW2;
            if (expert >= 0) {
                const proj & p = a.m[sh][2];
                const uint8_t * B = p.table ? static_cast<const uint8_t *>(p.table[expert]) : p.B + size_t(expert) * p.s;
                const int nt = nb * 8 + warp, kt0 = wk * NG2 * 8, ng = min(NG2, NB1 - wk * NG2);
                if (BS && sh) load_weights<BSX, NG2, C::SLOTS2>(sw, strip<BSX>(B, nt, n1 / 16, kt0), lane, ng);
                else          load_weights<BD,  NG2, NG2>      (sw, strip<BD> (B, nt, n1 / 16, kt0), lane, ng);
                if (threadIdx.x == 0) wait_ge(ctr_c + pair, NB1);
                __syncthreads();
                const uint32_t * xsrc = a.xq2 + (size_t(pair) * NB1 + wk * NG2) * 128;
                for (int i = threadIdx.x * 4; i < ng * 128; i += 4 * THREADS) exl3_int8::cp_async16(sa + i, xsrc + i);
                exl3_int8::cp_async_commit();
                const float2 gs = lane < ng ? __ldcg(a.xs2 + size_t(pair) * NB1 + wk * NG2 + lane) : make_float2(0.0f, 0.0f);
                exl3_int8::cp_async_wait<0>();
                __syncthreads();
                const float2 f = BS && sh ? dot_tile<BSX, NG2, C::SLOTS2>(sw, strip<BSX>(B, nt, n1 / 16, kt0), sa, gs, lane, ng)
                                          : dot_tile<BD,  NG2, NG2>      (sw, strip<BD> (B, nt, n1 / 16, kt0), sa, gs, lane, ng);
                if (KW2 == 1) {
                    // whole k range: finish the 128 columns here, pre-scaled by the router weight
                    store_tile(sfin + warp * 16, f, lane);
                    __syncthreads();
                    if (warp == 0) {
                        float4 v = *reinterpret_cast<const float4 *>(sfin + lane * 4);
                        exl3_had::had128(v.x, v.y, v.z, v.w, lane);
                        const int c = nb * 128 + lane * 4;
                        const float4 sv = ld_half4(p.svh + size_t(expert) * k1 + c);
                        const float wt = (sh ? 1.0f : a.w[size_t(t) * a.w_nb1 + e]) * exl3_had::SCALE;
                        *reinterpret_cast<float4 *>(a.part2 + size_t(pair) * k1 + c) =
                            make_float4(v.x * sv.x * wt, v.y * sv.y * wt, v.z * sv.z * wt, v.w * sv.w * wt);
                    }
                } else {
                    store_tile(a.part2 + (size_t(pair) * KW2 + wk) * k1 + nt * 16, f, lane);
                }
            }
            signal_block(ctr_d + nb);
        } else {
            const int cg = r * 8 + warp;
            if (cg < NB2) {
                if (lane == 0) wait_ge(ctr_d + cg, P * KW2);
                __syncwarp();
                const int c = cg * 128 + lane * 4;
                for (int t = 0; t < a.n_tok; ++t) {
                    float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if (KW2 == 1 && a.n_used <= 8) {
                        // independent loads; skipped experts contribute zero via the predicate
                        float4 q[9];
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            const bool ok = e < a.n_used && a.ids[size_t(t) * a.ids_nb1 + e] >= 0;
                            q[e] = ok ? __ldcg(reinterpret_cast<const float4 *>(a.part2 + size_t(NS + t * a.n_used + e) * k1 + c))
                                      : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        }
                        q[8] = NS ? __ldcg(reinterpret_cast<const float4 *>(a.part2 + size_t(t) * k1 + c))
                                  : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
                        for (int e = 0; e < 9; ++e) { o.x += q[e].x; o.y += q[e].y; o.z += q[e].z; o.w += q[e].w; }
                        *reinterpret_cast<float4 *>(a.out + size_t(t) * k1 + c) = o;
                        continue;
                    }
                    // e = -1: the shared expert
                    for (int e = NS ? -1 : 0; e < a.n_used; ++e) {
                        const bool se = e < 0;
                        const int pr = se ? t : NS + t * a.n_used + e;
                        const int ex = se ? 0 : a.ids[size_t(t) * a.ids_nb1 + e];
                        if (ex < 0) continue;
                        const float * p = a.part2 + size_t(pr) * KW2 * k1 + c;
                        float4 acc = __ldcg(reinterpret_cast<const float4 *>(p));
                        if (KW2 > 1) {
                            for (int wk = 1; wk < KW2; ++wk) {
                                const float4 q = __ldcg(reinterpret_cast<const float4 *>(p + size_t(wk) * k1));
                                acc.x += q.x; acc.y += q.y; acc.z += q.z; acc.w += q.w;
                            }
                            exl3_had::had128(acc.x, acc.y, acc.z, acc.w, lane);
                            const float4 sv = ld_half4(a.m[se][2].svh + size_t(ex) * k1 + c);
                            const float wt = (se ? 1.0f : a.w[size_t(t) * a.w_nb1 + e]) * exl3_had::SCALE;
                            acc.x *= sv.x * wt; acc.y *= sv.y * wt; acc.z *= sv.z * wt; acc.w *= sv.w * wt;
                        }
                        o.x += acc.x; o.y += acc.y; o.z += acc.z; o.w += acc.w;
                    }
                    *reinterpret_cast<float4 *>(a.out + size_t(t) * k1 + c) = o;
                }
            }
        }
    }

    // the last block out resets the schedule for the next launch
    if (threadIdx.x == 0) {
        __threadfence();
        if (atomicAdd(a.sync + 1, 1) == int(gridDim.x) - 1) {
            const int n = sync_count(P, k1);
            for (int i = 0; i < n; ++i) a.sync[i] = 0;
            __threadfence();
        }
    }
#else
    GGML_UNUSED(a);
    NO_DEVICE_CODE;
#endif // !defined(GGML_USE_HIP) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
}

#if !defined(GGML_USE_HIP) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
// Compact compile-time-specialized EXL3_MIX dot_tile: pure shared-memory addressing, zero runtime
// modulo/division, no inner-loop switch, and #pragma unroll 1 on g/j so SASS stays L1 I-cache hot!
template <int K2, int NG, int SLOTS>
__device__ __forceinline__ float2 dot_tile_hb_compact(uint32_t * sw, const uint32_t * src, const uint32_t * sa, float2 gs, int lane, int ng) {
    constexpr int TW = 4 * K2;
    constexpr int GW = 32 * K2;
    const int t0 = lane << 3;
    float f0 = 0.0f, f1 = 0.0f;
    int slot = 0;
#pragma unroll 1
    for (int g = 0; g < ng; ++g) {
        cp_async_wait_n(min(SLOTS, ng - g) - 1);
        __syncwarp();
        const uint32_t * sg = sw + slot * GW;
        int a0 = 0, a1 = 0;
#pragma unroll 2
        for (int j = 0; j < 8; ++j) {
            const int kb = g * 8 + j;
            uint32_t w[8];
            if constexpr (K2 == 4) ext8w_2(sg + j * TW, t0, w);
            else exl3_int8::ext8w_hb<K2>(sg + j * TW, t0, w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]);
#pragma unroll
            for (int i = 0; i < 8; ++i) w[i] *= 0x83DCD12Du;
            const uint4 av = *reinterpret_cast<const uint4 *>(sa + kb * 16 + (lane & 3) * 4);
            a0 = exl3_int8::dp4a_us(w[0], av.x, a0); a0 = exl3_int8::dp4a_us(w[1], av.y, a0);
            a0 = exl3_int8::dp4a_us(w[2], av.z, a0); a0 = exl3_int8::dp4a_us(w[3], av.w, a0);
            a1 = exl3_int8::dp4a_us(w[4], av.x, a1); a1 = exl3_int8::dp4a_us(w[5], av.y, a1);
            a1 = exl3_int8::dp4a_us(w[6], av.z, a1); a1 = exl3_int8::dp4a_us(w[7], av.w, a1);
        }
        const float qk = __shfl_sync(0xffffffffu, gs.x, g);
        f0 += qk * float(a0);
        f1 += qk * float(a1);
        if constexpr (SLOTS < NG) {
            if (g + SLOTS < ng) {
                __syncwarp();
                load_group_hb<K2>(sw + slot * GW, src + (g + SLOTS) * GW, lane);
            }
            if (++slot == SLOTS) slot = 0;
        } else {
            ++slot;
        }
    }
    f0 += __shfl_xor_sync(0xffffffffu, f0, 1); f0 += __shfl_xor_sync(0xffffffffu, f0, 2);
    f1 += __shfl_xor_sync(0xffffffffu, f1, 1); f1 += __shfl_xor_sync(0xffffffffu, f1, 2);
    float bsum = lane < ng ? gs.y : 0.0f;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) bsum += __shfl_xor_sync(0xffffffffu, bsum, o);
    return make_float2(f0 + bsum, f1 + bsum);
}

template <int NG, int WW>
__device__ __noinline__ void load_weights_mix_rare(int k2, uint32_t * sw, const uint8_t * B, int nt, int kslices, int kt0, int lane, int ng) {
    switch (k2) {
        case 2:  load_weights_hb<2,  NG, (WW / 64  < NG ? WW / 64  : NG)>(sw, strip_hb<2> (B, nt, kslices, kt0), lane, ng); break;
        case 3:  load_weights_hb<3,  NG, (WW / 96  < NG ? WW / 96  : NG)>(sw, strip_hb<3> (B, nt, kslices, kt0), lane, ng); break;
        case 12: load_weights_hb<12, NG, (WW / 384 < NG ? WW / 384 : NG)>(sw, strip_hb<12>(B, nt, kslices, kt0), lane, ng); break;
        case 14: load_weights_hb<14, NG, (WW / 448 < NG ? WW / 448 : NG)>(sw, strip_hb<14>(B, nt, kslices, kt0), lane, ng); break;
        case 16: load_weights_hb<16, NG, (WW / 512 < NG ? WW / 512 : NG)>(sw, strip_hb<16>(B, nt, kslices, kt0), lane, ng); break;
        default: break;
    }
}

template <int NG, int WW>
__device__ __noinline__ float2 dot_tile_mix_rare(int k2, uint32_t * sw, const uint8_t * B, int nt, int kslices, int kt0, const uint32_t * sa, float2 gs, int lane, int ng) {
    switch (k2) {
        case 2:  return dot_tile_hb_compact<2,  NG, (WW / 64  < NG ? WW / 64  : NG)>(sw, strip_hb<2> (B, nt, kslices, kt0), sa, gs, lane, ng);
        case 3:  return dot_tile_hb_compact<3,  NG, (WW / 96  < NG ? WW / 96  : NG)>(sw, strip_hb<3> (B, nt, kslices, kt0), sa, gs, lane, ng);
        case 12: return dot_tile_hb_compact<12, NG, (WW / 384 < NG ? WW / 384 : NG)>(sw, strip_hb<12>(B, nt, kslices, kt0), sa, gs, lane, ng);
        case 14: return dot_tile_hb_compact<14, NG, (WW / 448 < NG ? WW / 448 : NG)>(sw, strip_hb<14>(B, nt, kslices, kt0), sa, gs, lane, ng);
        case 16: return dot_tile_hb_compact<16, NG, (WW / 512 < NG ? WW / 512 : NG)>(sw, strip_hb<16>(B, nt, kslices, kt0), sa, gs, lane, ng);
        default: return make_float2(0.0f, 0.0f);
    }
}

template <int NG, int WW>
__device__ __forceinline__ void load_weights_mix(int k2, uint32_t * sw, const uint8_t * B, int nt, int kslices, int kt0, int lane, int ng = NG) {
    switch (k2) {
        case 4:  load_weights_hb<4,  NG, (WW / 128 < NG ? WW / 128 : NG)>(sw, strip_hb<4> (B, nt, kslices, kt0), lane, ng); break;
        case 5:  load_weights_hb<5,  NG, (WW / 160 < NG ? WW / 160 : NG)>(sw, strip_hb<5> (B, nt, kslices, kt0), lane, ng); break;
        case 6:  load_weights_hb<6,  NG, (WW / 192 < NG ? WW / 192 : NG)>(sw, strip_hb<6> (B, nt, kslices, kt0), lane, ng); break;
        case 7:  load_weights_hb<7,  NG, (WW / 224 < NG ? WW / 224 : NG)>(sw, strip_hb<7> (B, nt, kslices, kt0), lane, ng); break;
        case 8:  load_weights_hb<8,  NG, (WW / 256 < NG ? WW / 256 : NG)>(sw, strip_hb<8> (B, nt, kslices, kt0), lane, ng); break;
        case 10: load_weights_hb<10, NG, (WW / 320 < NG ? WW / 320 : NG)>(sw, strip_hb<10>(B, nt, kslices, kt0), lane, ng); break;
        default: load_weights_mix_rare<NG, WW>(k2, sw, B, nt, kslices, kt0, lane, ng); break;
    }
}

template <int NG, int WW>
__device__ __forceinline__ float2 dot_tile_mix(int k2, uint32_t * sw, const uint8_t * B, int nt, int kslices, int kt0, const uint32_t * sa, float2 gs, int lane, int ng) {
    switch (k2) {
        case 4:  return dot_tile_hb_compact<4,  NG, (WW / 128 < NG ? WW / 128 : NG)>(sw, strip_hb<4> (B, nt, kslices, kt0), sa, gs, lane, ng);
        case 5:  return dot_tile_hb_compact<5,  NG, (WW / 160 < NG ? WW / 160 : NG)>(sw, strip_hb<5> (B, nt, kslices, kt0), sa, gs, lane, ng);
        case 6:  return dot_tile_hb_compact<6,  NG, (WW / 192 < NG ? WW / 192 : NG)>(sw, strip_hb<6> (B, nt, kslices, kt0), sa, gs, lane, ng);
        case 7:  return dot_tile_hb_compact<7,  NG, (WW / 224 < NG ? WW / 224 : NG)>(sw, strip_hb<7> (B, nt, kslices, kt0), sa, gs, lane, ng);
        case 8:  return dot_tile_hb_compact<8,  NG, (WW / 256 < NG ? WW / 256 : NG)>(sw, strip_hb<8> (B, nt, kslices, kt0), sa, gs, lane, ng);
        case 10: return dot_tile_hb_compact<10, NG, (WW / 320 < NG ? WW / 320 : NG)>(sw, strip_hb<10>(B, nt, kslices, kt0), sa, gs, lane, ng);
        default: return dot_tile_mix_rare<NG, WW>(k2, sw, B, nt, kslices, kt0, sa, gs, lane, ng);
    }
}
#endif

// Persistent single-launch fused MoE for EXL3_MIX (compact loops + shared GU/D dot_tile_mix call site).
template <int WW = 640, int LAG_MIX = 8>
__global__ void __launch_bounds__(THREADS, WW <= 640 ? 4 : 2) moe_mix(const args a) {
#if !defined(GGML_USE_HIP) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    constexpr int SA = (NG1 > NG2 ? NG1 : NG2) * 128;
    __shared__ __align__(16) uint32_t sw_all[8 * WW];
    __shared__ __align__(16) uint32_t sa[SA];
    __shared__ __align__(16) float sfin[128];
    __shared__ float2 sgs[8];
    __shared__ float s_sh_gate[MAX_TOKENS];
    __shared__ float s_pv[MAX_TOKENS][4];
    __shared__ int s_ticket;

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int k1 = a.k1, n1 = a.n1, P = a.pairs;
    const int n_sh = a.sh_k2 ? a.n_tok : 0;
    uint32_t * sw = sw_all + warp * WW;
    const int NB1 = n1 / 128, KW1 = k1 / 128 / NG1;
    const int NB2 = k1 / 128, KW2 = (NB1 + NG2 - 1) / NG2;
    const int G = 2 * NB1 * KW1, Cp = (NB1 + 7) / 8, Dp = NB2 * KW2, CD = Cp + Dp;
    const int lag = min(LAG_MIX, P);
    const int head = lag * G, mid = (P - lag) * (G + CD), tail = lag * CD;
    const int total = head + mid + tail + (NB2 + 7) / 8;
    int * ctr_gu = a.sync + 2;
    int * ctr_c  = ctr_gu + P;
    int * ctr_d  = ctr_c + P;

    for (;;) {
        if (threadIdx.x == 0) s_ticket = atomicAdd(a.sync, 1);
        __syncthreads();
        const int it = s_ticket;
        __syncthreads();
        if (it >= total) break;
        int kind, pair = 0, r;
        if (it < head) {
            kind = 0; pair = it / G; r = it - pair * G;
        } else if (it < head + mid) {
            const int s = (it - head) / (G + CD);
            r = it - head - s * (G + CD);
            if (r < G) { kind = 0; pair = s + lag; }
            else       { kind = 1; pair = s; r -= G; }
        } else if (it < head + mid + tail) {
            const int s = (it - head - mid) / CD;
            kind = 1; pair = P - lag + s; r = it - head - mid - s * CD;
        } else {
            kind = 3; r = it - head - mid - tail;
        }
        if (kind == 1 && r >= Cp) { kind = 2; r -= Cp; }
        const bool shared = (kind != 3) && (pair < n_sh);
        const int t = shared ? pair : (pair - n_sh) / a.n_used;
        const int e = shared ? 0    : (pair - n_sh) - t * a.n_used;
        const int expert = (kind == 3 || shared) ? 0 : a.ids[size_t(t) * a.ids_nb1 + e];

        if (kind == 0 || kind == 2) {
            static_assert(NG1 == NG2, "merged GU/D mix path assumes NG1 == NG2");
            const bool is_down = (kind == 2);
            const int mat = is_down ? 2 : (r / (NB1 * KW1));
            if (!is_down) r -= mat * NB1 * KW1;
            const int kw = is_down ? KW2 : KW1;
            const int nb = r / kw, wk = r - nb * kw;
            if (expert >= 0) {
                const proj & p = a.m[shared ? 1 : 0][mat];
                const uint8_t * B;
                int k2;
                if (shared) {
                    B  = p.B;
                    k2 = a.sh_k2;
                } else {
                    const uint64_t entry = reinterpret_cast<const uint64_t *>(p.B + sizeof(ggml_exl3_mix_header))[expert];
                    B  = p.B + (entry >> 8);
                    k2 = int(entry & 0xFFu);
                }
                const int kslices = (is_down ? n1 : k1) / 16;
                const int nt = nb * 8 + warp, kt0 = wk * NG1 * 8;
                const int ng = is_down ? min(NG2, NB1 - wk * NG2) : NG1;
                load_weights_mix<NG1, WW>(k2, sw, B, nt, kslices, kt0, lane, ng);
                float2 gs;
                if (!is_down) {
                    if (warp < NG1) {
                        const int col = (wk * NG1 + warp) * 128 + lane * 4;
                        const float4 xv = *reinterpret_cast<const float4 *>(a.x + size_t(t) * a.x_nb1 + col);
                        const float4 s = ld_half4(p.suh + size_t(expert) * k1 + col);
                        float v[4] = { xv.x * s.x, xv.y * s.y, xv.z * s.z, xv.w * s.w };
                        exl3_had::had128(v[0], v[1], v[2], v[3], lane);
                        const float2 gsq = quant_group(v, lane, sa + warp * 128);
                        if (lane == 0) sgs[warp] = gsq;
                    }
                    __syncthreads();
                    gs = lane < NG1 ? sgs[lane] : make_float2(0.0f, 0.0f);
                } else {
                    if (threadIdx.x == 0) wait_ge(ctr_c + pair, NB1);
                    __syncthreads();
                    const uint32_t * xsrc = a.xq2 + (size_t(pair) * NB1 + wk * NG2) * 128;
                    for (int i = threadIdx.x * 4; i < ng * 128; i += 4 * THREADS) exl3_int8::cp_async16(sa + i, xsrc + i);
                    exl3_int8::cp_async_commit();
                    gs = lane < ng ? __ldcg(a.xs2 + size_t(pair) * NB1 + wk * NG2 + lane) : make_float2(0.0f, 0.0f);
                    exl3_int8::cp_async_wait<0>();
                    __syncthreads();
                }
                const float2 f = dot_tile_mix<NG1, WW>(k2, sw, B, nt, kslices, kt0, sa, gs, lane, ng);
                if (!is_down) {
                    store_tile(a.part1 + ((size_t(pair) * 2 + mat) * KW1 + wk) * n1 + nt * 16, f, lane);
                } else if (KW2 == 1) {
                    store_tile(sfin + warp * 16, f, lane);
                    __syncthreads();
                    if (warp == 0) {
                        float4 v = *reinterpret_cast<const float4 *>(sfin + lane * 4);
                        exl3_had::had128(v.x, v.y, v.z, v.w, lane);
                        const int c = nb * 128 + lane * 4;
                        const float4 sv = ld_half4(p.svh + size_t(expert) * k1 + c);
                        const float wt = (shared ? 1.0f : a.w[size_t(t) * a.w_nb1 + e]) * exl3_had::SCALE;
                        *reinterpret_cast<float4 *>(a.part2 + size_t(pair) * k1 + c) =
                            make_float4(v.x * sv.x * wt, v.y * sv.y * wt, v.z * sv.z * wt, v.w * sv.w * wt);
                    }
                } else {
                    store_tile(a.part2 + (size_t(pair) * KW2 + wk) * k1 + nt * 16, f, lane);
                }
            }
            signal_block(is_down ? (ctr_d + nb) : (ctr_gu + pair));
        } else if (kind == 1) {
            const int cg = r * 8 + warp;
            if (cg < NB1) {
                if (lane == 0) wait_ge(ctr_gu + pair, G);
                __syncwarp();
                if (expert >= 0) {
                    const int c = cg * 128 + lane * 4;
                    float h[2][4];
                    float4 accs[2] = { make_float4(0.0f, 0.0f, 0.0f, 0.0f), make_float4(0.0f, 0.0f, 0.0f, 0.0f) };
                    for (int wk = 0; wk < KW1; wk += 4) {
                        float4 q[2][4];
#pragma unroll
                        for (int mat = 0; mat < 2; ++mat) {
                            const float * p = a.part1 + (size_t(pair) * 2 + mat) * KW1 * n1 + c;
#pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                q[mat][i] = wk + i < KW1 ? __ldcg(reinterpret_cast<const float4 *>(p + size_t(wk + i) * n1))
                                                         : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                            }
                        }
#pragma unroll
                        for (int mat = 0; mat < 2; ++mat) {
#pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                accs[mat].x += q[mat][i].x; accs[mat].y += q[mat][i].y;
                                accs[mat].z += q[mat][i].z; accs[mat].w += q[mat][i].w;
                            }
                        }
                    }
#pragma unroll
                    for (int mat = 0; mat < 2; ++mat) {
                        float4 acc = accs[mat];
                        exl3_had::had128(acc.x, acc.y, acc.z, acc.w, lane);
                        const float4 sv = ld_half4(a.m[shared ? 1 : 0][mat].svh + size_t(expert) * n1 + c);
                        h[mat][0] = acc.x * exl3_had::SCALE * sv.x; h[mat][1] = acc.y * exl3_had::SCALE * sv.y;
                        h[mat][2] = acc.z * exl3_had::SCALE * sv.z; h[mat][3] = acc.w * exl3_had::SCALE * sv.w;
                    }
                    const float4 sd = ld_half4(a.m[shared ? 1 : 0][2].suh + size_t(expert) * n1 + c);
                    const float sdv[4] = { sd.x, sd.y, sd.z, sd.w };
                    float v[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float g = h[0][i], up = h[1][i];
                        v[i] = (a.limit > 0.0f ? ggml_cuda_op_swiglu_clamp_single(g, up, a.limit) :
                                                 ggml_cuda_op_silu_single(g) * up) * sdv[i];
                    }
                    exl3_had::had128(v[0], v[1], v[2], v[3], lane);
                    const float2 gs = quant_group(v, lane, a.xq2 + (size_t(pair) * NB1 + cg) * 128);
                    if (lane == 0) a.xs2[size_t(pair) * NB1 + cg] = gs;
                }
                __syncwarp();
                if (lane == 0) { __threadfence(); atomicAdd(ctr_c + pair, 1); }
            }
        } else {
            if (n_sh && a.sh_gate_w != nullptr) {
                const int ncols2 = k1 / 2;
                for (int t = 0; t < a.n_tok; ++t) {
                    const float2 * x2 = reinterpret_cast<const float2 *>(a.x + size_t(t) * a.x_nb1);
                    float sumf = 0.0f;
                    for (int col2 = threadIdx.x; col2 < ncols2; col2 += THREADS) {
                        float2 tw;
                        if (a.sh_gate_bf16) {
                            tw = __bfloat1622float2(reinterpret_cast<const nv_bfloat162 *>(a.sh_gate_w)[col2]);
                        } else {
                            tw = reinterpret_cast<const float2 *>(a.sh_gate_w)[col2];
                        }
                        float2 tx = x2[col2];
                        if (a.sh_gate_round_x_bf16) {
                            tx = make_float2(__bfloat162float(__float2bfloat16(tx.x)),
                                             __bfloat162float(__float2bfloat16(tx.y)));
                        }
                        sumf = fmaf(tw.x, tx.x, sumf);
                        sumf = fmaf(tw.y, tx.y, sumf);
                    }
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) sumf += __shfl_xor_sync(0xffffffffu, sumf, o);
                    if (lane == 0) sfin[warp] = sumf;
                    __syncthreads();
                    if (warp == 0) {
                        float v = lane < 8 ? sfin[lane] : 0.0f;
#pragma unroll
                        for (int o = 4; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                        if (lane == 0) s_sh_gate[t] = 1.0f / (1.0f + expf(-v));
                    }
                    __syncthreads();
                }
            }
            if (a.hc_res != nullptr) {
                for (int t = 0; t < a.n_tok; ++t) {
                    if (threadIdx.x < 4) {
                        const float pv_raw = a.hc_inj[int64_t(threadIdx.x) * a.hc_inj_sp0 + int64_t(t) * a.hc_inj_sp1];
                        const float scaled = __fmaf_rn(a.hc_inj_scale, pv_raw, 0.0f);
                        s_pv[t][threadIdx.x] = __fmaf_rn(2.0f, 1.0f / (1.0f + expf(-scaled)), 0.0f);
                    }
                }
                __syncthreads();
            }
            const int cg = r * 8 + warp;
            if (cg < NB2) {
                if (lane == 0) wait_ge(ctr_d + cg, P * KW2);
                __syncwarp();
                const int c = cg * 128 + lane * 4;
                for (int t = 0; t < a.n_tok; ++t) {
                    float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if (KW2 == 1 && a.n_used <= 8) {
                        float4 q[8];
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            const bool ok = e < a.n_used && a.ids[size_t(t) * a.ids_nb1 + e] >= 0;
                            q[e] = ok ? __ldcg(reinterpret_cast<const float4 *>(a.part2 + size_t(n_sh + t * a.n_used + e) * k1 + c))
                                      : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        }
#pragma unroll
                        for (int e = 0; e < 8; ++e) { o.x += q[e].x; o.y += q[e].y; o.z += q[e].z; o.w += q[e].w; }
                        if (n_sh) {
                            const float4 sv = __ldcg(reinterpret_cast<const float4 *>(a.part2 + size_t(t) * k1 + c));
                            const float g = a.sh_gate_w ? s_sh_gate[t] : 1.0f;
                            o.x = __fadd_rn(o.x, __fmul_rn(sv.x, g));
                            o.y = __fadd_rn(o.y, __fmul_rn(sv.y, g));
                            o.z = __fadd_rn(o.z, __fmul_rn(sv.z, g));
                            o.w = __fadd_rn(o.w, __fmul_rn(sv.w, g));
                        }
                    } else {
                        for (int e = 0; e < a.n_used; ++e) {
                            const int pr = n_sh + t * a.n_used + e;
                            const int ex = a.ids[size_t(t) * a.ids_nb1 + e];
                            if (ex < 0) continue;
                            const float * p = a.part2 + size_t(pr) * KW2 * k1 + c;
                            float4 acc = __ldcg(reinterpret_cast<const float4 *>(p));
                            if (KW2 > 1) {
                                for (int wk = 1; wk < KW2; ++wk) {
                                    const float4 q = __ldcg(reinterpret_cast<const float4 *>(p + size_t(wk) * k1));
                                    acc.x += q.x; acc.y += q.y; acc.z += q.z; acc.w += q.w;
                                }
                                exl3_had::had128(acc.x, acc.y, acc.z, acc.w, lane);
                                const float4 sv = ld_half4(a.m[0][2].svh + size_t(ex) * k1 + c);
                                const float wt = a.w[size_t(t) * a.w_nb1 + e] * exl3_had::SCALE;
                                acc.x *= sv.x * wt; acc.y *= sv.y * wt; acc.z *= sv.z * wt; acc.w *= sv.w * wt;
                            }
                            o.x += acc.x; o.y += acc.y; o.z += acc.z; o.w += acc.w;
                        }
                        if (n_sh) {
                            const float * p = a.part2 + size_t(t) * KW2 * k1 + c;
                            float4 acc = __ldcg(reinterpret_cast<const float4 *>(p));
                            if (KW2 > 1) {
                                for (int wk = 1; wk < KW2; ++wk) {
                                    const float4 q = __ldcg(reinterpret_cast<const float4 *>(p + size_t(wk) * k1));
                                    acc.x += q.x; acc.y += q.y; acc.z += q.z; acc.w += q.w;
                                }
                                exl3_had::had128(acc.x, acc.y, acc.z, acc.w, lane);
                                const float4 sv = ld_half4(a.m[1][2].svh + c);
                                const float wt = exl3_had::SCALE;
                                acc.x *= sv.x * wt; acc.y *= sv.y * wt; acc.z *= sv.z * wt; acc.w *= sv.w * wt;
                            }
                            const float g = a.sh_gate_w ? s_sh_gate[t] : 1.0f;
                            o.x = __fadd_rn(o.x, __fmul_rn(acc.x, g));
                            o.y = __fadd_rn(o.y, __fmul_rn(acc.y, g));
                            o.z = __fadd_rn(o.z, __fmul_rn(acc.z, g));
                            o.w = __fadd_rn(o.w, __fmul_rn(acc.w, g));
                        }
                    }
                    if (a.hc_res != nullptr) {
#pragma unroll
                        for (int h = 0; h < 4; ++h) {
                            const float pvh = s_pv[t][h];
                            const size_t idx = (size_t(t) * 4 + h) * k1 + c;
                            const float4 rv = *reinterpret_cast<const float4 *>(a.hc_res + idx);
                            *reinterpret_cast<float4 *>(a.out + idx) = make_float4(
                                __fadd_rn(__fmul_rn(o.x, pvh), rv.x),
                                __fadd_rn(__fmul_rn(o.y, pvh), rv.y),
                                __fadd_rn(__fmul_rn(o.z, pvh), rv.z),
                                __fadd_rn(__fmul_rn(o.w, pvh), rv.w));
                        }
                    } else {
                        *reinterpret_cast<float4 *>(a.out + size_t(t) * k1 + c) = o;
                    }
                }
            }
        }
    }

    if (threadIdx.x == 0) {
        __threadfence();
        if (atomicAdd(a.sync + 1, 1) == int(gridDim.x) - 1) {
            const int n = sync_count(P, k1);
            for (int i = 0; i < n; ++i) a.sync[i] = 0;
            __threadfence();
        }
    }
#else
    GGML_UNUSED(a);
    NO_DEVICE_CODE;
#endif
}

#if !defined(GGML_USE_HIP) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
// Linear-layout per-128-group INT8 quantize (matches gemv_int8_128_m1_kernel):
// lane l holds 4 values at indices 4*l..4*l+3; writes 128 splatted uint32s to dst.
__device__ __forceinline__ float2 quant_group_lin(float v0, float v1, float v2, float v3, int lane, uint32_t * dst) {
    const float k_inv = __half2float(__ushort_as_half(0x1eee));
    const float bias  = __half2float(__ushort_as_half(0xc931));
    const float cbias = 1024.0f * k_inv + bias;
    v0 *= exl3_had::SCALE; v1 *= exl3_had::SCALE; v2 *= exl3_had::SCALE; v3 *= exl3_had::SCALE;
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float q  = fmaxf(amax, 1e-30f) / 127.0f;
    const float qi = 1.0f / q;
    const int q0 = max(-127, min(127, __float2int_rn(v0 * qi)));
    const int q1 = max(-127, min(127, __float2int_rn(v1 * qi)));
    const int q2 = max(-127, min(127, __float2int_rn(v2 * qi)));
    const int q3 = max(-127, min(127, __float2int_rn(v3 * qi)));
    int s = q0 + q1 + q2 + q3;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    *reinterpret_cast<uint4 *>(dst + lane * 4) = make_uint4(
        uint32_t(uint8_t(int8_t(q0))) * 0x01010101u,
        uint32_t(uint8_t(int8_t(q1))) * 0x01010101u,
        uint32_t(uint8_t(int8_t(q2))) * 0x01010101u,
        uint32_t(uint8_t(int8_t(q3))) * 0x01010101u);
    return make_float2(q * k_inv, q * cbias * float(s));
}

template <int K2, int SD>
__device__ __forceinline__ void stage_2tile_hb(uint32_t * sb, const uint32_t * bpA, const uint32_t * bpB, int kb, int nrows, int lane) {
    constexpr int TW = 4 * K2;
    constexpr int PAIRW = 8 * K2;
    constexpr int CHUNKS = 2 * K2;
    if (kb < nrows && lane < CHUNKS) {
        const uint32_t * src = lane < K2 ? bpA + size_t(kb) * TW + 4 * lane
                                         : bpB + size_t(kb) * TW + 4 * (lane - K2);
        exl3_int8::cp_async16(sb + (kb % SD) * PAIRW + 4 * lane, src);
    }
    exl3_int8::cp_async_commit();
}

template <int K2, int SD>
__device__ __forceinline__ void prime_2tile_hb(uint32_t * sb, const uint8_t * B, int ntA, int kslices, int kt0, int nrows, int lane) {
    const uint32_t * bpA = strip_hb<K2>(B, ntA,     kslices, kt0);
    const uint32_t * bpB = strip_hb<K2>(B, ntA + 1, kslices, kt0);
#pragma unroll
    for (int r = 0; r < SD - 1; ++r) {
        stage_2tile_hb<K2, SD>(sb, bpA, bpB, r, nrows, lane);
    }
}

template <int K2, int SD>
__device__ __forceinline__ float4 dot_2tile_hb(uint32_t * sb, const uint8_t * B, int ntA, int kslices, int kt0,
        const uint32_t * sa, const float2 * sgs, int ng, int lane) {
    constexpr int TW = 4 * K2;
    constexpr int PAIRW = 8 * K2;
    const uint32_t * bpA = strip_hb<K2>(B, ntA,     kslices, kt0);
    const uint32_t * bpB = strip_hb<K2>(B, ntA + 1, kslices, kt0);
    const int nrows = ng << 3;
    const int c2 = 2 * (lane & 3);
    const int t0 = lane << 3;
    float fa0 = 0.0f, fa1 = 0.0f, fb0 = 0.0f, fb1 = 0.0f;
    float bsum = 0.0f;
#pragma unroll 1
    for (int g = 0; g < ng; ++g) {
        int ia0 = 0, ia1 = 0, ib0 = 0, ib1 = 0;
#pragma unroll 2
        for (int j = 0; j < 8; ++j) {
            const int kb = (g << 3) + j;
            exl3_int8::cp_async_wait<SD - 2>();
            __syncwarp();
            stage_2tile_hb<K2, SD>(sb, bpA, bpB, kb + SD - 1, nrows, lane);
            const uint32_t * rowp = sb + (kb % SD) * PAIRW;
            uint32_t wA[8], wB[8];
            if constexpr (K2 == 4) {
                ext8w_2(rowp,      t0, wA);
                ext8w_2(rowp + TW, t0, wB);
            } else {
                exl3_int8::ext8w_hb<K2>(rowp,      t0, wA[0], wA[1], wA[2], wA[3], wA[4], wA[5], wA[6], wA[7]);
                exl3_int8::ext8w_hb<K2>(rowp + TW, t0, wB[0], wB[1], wB[2], wB[3], wB[4], wB[5], wB[6], wB[7]);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) { wA[i] *= 0x83DCD12Du; wB[i] *= 0x83DCD12Du; }
            const uint32_t * as_kb = sa + (kb << 4);
            const uint2 as01 = *reinterpret_cast<const uint2 *>(as_kb + c2);
            const uint2 as89 = *reinterpret_cast<const uint2 *>(as_kb + c2 + 8);
            ia0 = exl3_int8::dp4a_us(wA[0], as01.x, ia0); ia0 = exl3_int8::dp4a_us(wA[1], as01.y, ia0);
            ia0 = exl3_int8::dp4a_us(wA[2], as89.x, ia0); ia0 = exl3_int8::dp4a_us(wA[3], as89.y, ia0);
            ia1 = exl3_int8::dp4a_us(wA[4], as01.x, ia1); ia1 = exl3_int8::dp4a_us(wA[5], as01.y, ia1);
            ia1 = exl3_int8::dp4a_us(wA[6], as89.x, ia1); ia1 = exl3_int8::dp4a_us(wA[7], as89.y, ia1);
            ib0 = exl3_int8::dp4a_us(wB[0], as01.x, ib0); ib0 = exl3_int8::dp4a_us(wB[1], as01.y, ib0);
            ib0 = exl3_int8::dp4a_us(wB[2], as89.x, ib0); ib0 = exl3_int8::dp4a_us(wB[3], as89.y, ib0);
            ib1 = exl3_int8::dp4a_us(wB[4], as01.x, ib1); ib1 = exl3_int8::dp4a_us(wB[5], as01.y, ib1);
            ib1 = exl3_int8::dp4a_us(wB[6], as89.x, ib1); ib1 = exl3_int8::dp4a_us(wB[7], as89.y, ib1);
        }
        const float2 gs = sgs[g];
        fa0 += gs.x * float(ia0); fa1 += gs.x * float(ia1);
        fb0 += gs.x * float(ib0); fb1 += gs.x * float(ib1);
        bsum += gs.y;
    }
    fa0 += __shfl_xor_sync(0xffffffffu, fa0, 1); fa0 += __shfl_xor_sync(0xffffffffu, fa0, 2);
    fa1 += __shfl_xor_sync(0xffffffffu, fa1, 1); fa1 += __shfl_xor_sync(0xffffffffu, fa1, 2);
    fb0 += __shfl_xor_sync(0xffffffffu, fb0, 1); fb0 += __shfl_xor_sync(0xffffffffu, fb0, 2);
    fb1 += __shfl_xor_sync(0xffffffffu, fb1, 1); fb1 += __shfl_xor_sync(0xffffffffu, fb1, 2);
    return make_float4(fa0 + bsum, fa1 + bsum, fb0 + bsum, fb1 + bsum);
}

template <int SD>
__device__ __noinline__ void prime_2tile_rare(int k2, uint32_t * sb, const uint8_t * B, int ntA, int kslices, int kt0, int nrows, int lane) {
    switch (k2) {
        case 2:  prime_2tile_hb<2,  SD>(sb, B, ntA, kslices, kt0, nrows, lane); break;
        case 14: prime_2tile_hb<14, SD>(sb, B, ntA, kslices, kt0, nrows, lane); break;
        case 16: prime_2tile_hb<16, SD>(sb, B, ntA, kslices, kt0, nrows, lane); break;
        default: break;
    }
}

template <int SD>
__device__ __noinline__ float4 dot_2tile_rare(int k2, uint32_t * sb, const uint8_t * B, int ntA, int kslices, int kt0,
        const uint32_t * sa, const float2 * sgs, int ng, int lane) {
    switch (k2) {
        case 2:  return dot_2tile_hb<2,  SD>(sb, B, ntA, kslices, kt0, sa, sgs, ng, lane);
        case 14: return dot_2tile_hb<14, SD>(sb, B, ntA, kslices, kt0, sa, sgs, ng, lane);
        case 16: return dot_2tile_hb<16, SD>(sb, B, ntA, kslices, kt0, sa, sgs, ng, lane);
        default: return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
}

template <int K2>
__device__ __forceinline__ void stage_group_2tile_hb(uint32_t * slot, const uint32_t * bpA, const uint32_t * bpB, int g, int ng, int lane) {
    constexpr int GW = 32 * K2; // words per tile per 128-group
    constexpr int GC = 8 * K2;  // 16B chunks per tile per 128-group
    if (g < ng) {
        const uint32_t * srcA = bpA + size_t(g) * GW;
        const uint32_t * srcB = bpB + size_t(g) * GW;
#pragma unroll
        for (int c = lane; c < 2 * GC; c += 32) {
            const uint32_t * src = (c < GC) ? (srcA + c * 4) : (srcB + (c - GC) * 4);
            exl3_int8::cp_async16(slot + c * 4, src);
        }
    }
    exl3_int8::cp_async_commit();
}

template <int K2>
__device__ __forceinline__ void prime_group_2tile_hb(uint32_t * sb, const uint8_t * B, int ntA, int kslices, int kt0, int ng, int lane) {
    const uint32_t * bpA = strip_hb<K2>(B, ntA,     kslices, kt0);
    const uint32_t * bpB = strip_hb<K2>(B, ntA + 1, kslices, kt0);
    stage_group_2tile_hb<K2>(sb, bpA, bpB, 0, ng, lane);
}

template <int K2>
__device__ __forceinline__ float4 dot_group_2tile_hb(uint32_t * sb, const uint8_t * B, int ntA, int kslices, int kt0,
        const uint32_t * sa, const float2 * sgs, int ng, int lane) {
    constexpr int TW    = 4 * K2;
    constexpr int GW    = 32 * K2;
    constexpr int SLOTW = 64 * K2;
    const uint32_t * bpA = strip_hb<K2>(B, ntA,     kslices, kt0);
    const uint32_t * bpB = strip_hb<K2>(B, ntA + 1, kslices, kt0);
    const int c2 = 2 * (lane & 3);
    const int t0 = lane << 3;
    float fa0 = 0.0f, fa1 = 0.0f, fb0 = 0.0f, fb1 = 0.0f;
    float bsum = 0.0f;
#pragma unroll 1
    for (int g = 0; g < ng; ++g) {
        exl3_int8::cp_async_wait<0>();
        __syncwarp();
        if (g + 1 < ng) {
            stage_group_2tile_hb<K2>(sb + ((g + 1) & 1) * SLOTW, bpA, bpB, g + 1, ng, lane);
        }
        const uint32_t * grpA = sb + (g & 1) * SLOTW;
        const uint32_t * grpB = grpA + GW;
        int ia0 = 0, ia1 = 0, ib0 = 0, ib1 = 0;
#pragma unroll 2
        for (int j = 0; j < 8; ++j) {
            const int kb = (g << 3) + j;
            uint32_t wA[8], wB[8];
            if constexpr (K2 == 4) {
                ext8w_2(grpA + j * TW, t0, wA);
                ext8w_2(grpB + j * TW, t0, wB);
            } else {
                exl3_int8::ext8w_hb<K2>(grpA + j * TW, t0, wA[0], wA[1], wA[2], wA[3], wA[4], wA[5], wA[6], wA[7]);
                exl3_int8::ext8w_hb<K2>(grpB + j * TW, t0, wB[0], wB[1], wB[2], wB[3], wB[4], wB[5], wB[6], wB[7]);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) { wA[i] *= 0x83DCD12Du; wB[i] *= 0x83DCD12Du; }
            const uint32_t * as_kb = sa + (kb << 4);
            const uint2 as01 = *reinterpret_cast<const uint2 *>(as_kb + c2);
            const uint2 as89 = *reinterpret_cast<const uint2 *>(as_kb + c2 + 8);
            ia0 = exl3_int8::dp4a_us(wA[0], as01.x, ia0); ia0 = exl3_int8::dp4a_us(wA[1], as01.y, ia0);
            ia0 = exl3_int8::dp4a_us(wA[2], as89.x, ia0); ia0 = exl3_int8::dp4a_us(wA[3], as89.y, ia0);
            ia1 = exl3_int8::dp4a_us(wA[4], as01.x, ia1); ia1 = exl3_int8::dp4a_us(wA[5], as01.y, ia1);
            ia1 = exl3_int8::dp4a_us(wA[6], as89.x, ia1); ia1 = exl3_int8::dp4a_us(wA[7], as89.y, ia1);
            ib0 = exl3_int8::dp4a_us(wB[0], as01.x, ib0); ib0 = exl3_int8::dp4a_us(wB[1], as01.y, ib0);
            ib0 = exl3_int8::dp4a_us(wB[2], as89.x, ib0); ib0 = exl3_int8::dp4a_us(wB[3], as89.y, ib0);
            ib1 = exl3_int8::dp4a_us(wB[4], as01.x, ib1); ib1 = exl3_int8::dp4a_us(wB[5], as01.y, ib1);
            ib1 = exl3_int8::dp4a_us(wB[6], as89.x, ib1); ib1 = exl3_int8::dp4a_us(wB[7], as89.y, ib1);
        }
        const float2 gs = sgs[g];
        fa0 += gs.x * float(ia0); fa1 += gs.x * float(ia1);
        fb0 += gs.x * float(ib0); fb1 += gs.x * float(ib1);
        bsum += gs.y;
    }
    fa0 += __shfl_xor_sync(0xffffffffu, fa0, 1); fa0 += __shfl_xor_sync(0xffffffffu, fa0, 2);
    fa1 += __shfl_xor_sync(0xffffffffu, fa1, 1); fa1 += __shfl_xor_sync(0xffffffffu, fa1, 2);
    fb0 += __shfl_xor_sync(0xffffffffu, fb0, 1); fb0 += __shfl_xor_sync(0xffffffffu, fb0, 2);
    fb1 += __shfl_xor_sync(0xffffffffu, fb1, 1); fb1 += __shfl_xor_sync(0xffffffffu, fb1, 2);
    return make_float4(fa0 + bsum, fa1 + bsum, fb0 + bsum, fb1 + bsum);
}

template <int SD>
__device__ __noinline__ void prime_2tile_rare_low(int k2, uint32_t * sb, const uint8_t * B, int ntA, int kslices, int kt0, int nrows, int lane) {
    switch (k2) {
        case 2:  prime_2tile_hb<2,  SD>(sb, B, ntA, kslices, kt0, nrows, lane); break;
        case 10: prime_2tile_hb<10, SD>(sb, B, ntA, kslices, kt0, nrows, lane); break;
        case 12: prime_2tile_hb<12, SD>(sb, B, ntA, kslices, kt0, nrows, lane); break;
        case 14: prime_2tile_hb<14, SD>(sb, B, ntA, kslices, kt0, nrows, lane); break;
        case 16: prime_2tile_hb<16, SD>(sb, B, ntA, kslices, kt0, nrows, lane); break;
        default: break;
    }
}

template <int SD>
__device__ __noinline__ float4 dot_2tile_rare_low(int k2, uint32_t * sb, const uint8_t * B, int ntA, int kslices, int kt0,
        const uint32_t * sa, const float2 * sgs, int ng, int lane) {
    switch (k2) {
        case 2:  return dot_2tile_hb<2,  SD>(sb, B, ntA, kslices, kt0, sa, sgs, ng, lane);
        case 10: return dot_2tile_hb<10, SD>(sb, B, ntA, kslices, kt0, sa, sgs, ng, lane);
        case 12: return dot_2tile_hb<12, SD>(sb, B, ntA, kslices, kt0, sa, sgs, ng, lane);
        case 14: return dot_2tile_hb<14, SD>(sb, B, ntA, kslices, kt0, sa, sgs, ng, lane);
        case 16: return dot_2tile_hb<16, SD>(sb, B, ntA, kslices, kt0, sa, sgs, ng, lane);
        default: return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
}

template <int SD, bool LOW_K2 = false>
__device__ __forceinline__ void prime_2tile_mix(int k2, uint32_t * sb, const uint8_t * B, int ntA, int kslices, int kt0, int nrows, int lane) {
    if constexpr (LOW_K2) {
        // Inline k2 in {3, 4, 5, 6, 7, 8} (covers 100% of 1.5..4.0-bpw KFC routed experts, zero __noinline__ ABI calls).
        // For k2 in {5..8} when SD >= 4 (512 words/warp allocated), 8 * 8 * k2 <= 512 so we get SD=8 prefetch for free.
        constexpr int SD_HI = (SD >= 4) ? 8 : SD;
        switch (k2) {
            case 3:
                if constexpr (SD >= 3) prime_group_2tile_hb<3>(sb, B, ntA, kslices, kt0, nrows >> 3, lane);
                else                   prime_2tile_hb<3, SD>(sb, B, ntA, kslices, kt0, nrows, lane);
                break;
            case 4:
                if constexpr (SD >= 4) prime_group_2tile_hb<4>(sb, B, ntA, kslices, kt0, nrows >> 3, lane);
                else                   prime_2tile_hb<4, SD>(sb, B, ntA, kslices, kt0, nrows, lane);
                break;
            case 5:  prime_2tile_hb<5, SD_HI>(sb, B, ntA, kslices, kt0, nrows, lane); break;
            case 6:  prime_2tile_hb<6, SD_HI>(sb, B, ntA, kslices, kt0, nrows, lane); break;
            case 7:  prime_2tile_hb<7, SD_HI>(sb, B, ntA, kslices, kt0, nrows, lane); break;
            case 8:  prime_2tile_hb<8, SD_HI>(sb, B, ntA, kslices, kt0, nrows, lane); break;
            default: prime_2tile_rare_low<SD>(k2, sb, B, ntA, kslices, kt0, nrows, lane); break;
        }
    } else {
        switch (k2) {
            case 3:
                if constexpr (SD >= 3) prime_group_2tile_hb<3>(sb, B, ntA, kslices, kt0, nrows >> 3, lane);
                else                   prime_2tile_hb<3, SD>(sb, B, ntA, kslices, kt0, nrows, lane);
                break;
            case 4:
                if constexpr (SD >= 4) prime_group_2tile_hb<4>(sb, B, ntA, kslices, kt0, nrows >> 3, lane);
                else                   prime_2tile_hb<4, SD>(sb, B, ntA, kslices, kt0, nrows, lane);
                break;
            case 5:  prime_2tile_hb<5,  SD>(sb, B, ntA, kslices, kt0, nrows, lane); break;
            case 6:  prime_2tile_hb<6,  SD>(sb, B, ntA, kslices, kt0, nrows, lane); break;
            case 7:  prime_2tile_hb<7,  SD>(sb, B, ntA, kslices, kt0, nrows, lane); break;
            case 8:  prime_2tile_hb<8,  SD>(sb, B, ntA, kslices, kt0, nrows, lane); break;
            case 10: prime_2tile_hb<10, SD>(sb, B, ntA, kslices, kt0, nrows, lane); break;
            case 12: prime_2tile_hb<12, SD>(sb, B, ntA, kslices, kt0, nrows, lane); break;
            default: prime_2tile_rare<SD>(k2, sb, B, ntA, kslices, kt0, nrows, lane); break;
        }
    }
}

template <int SD, bool LOW_K2 = false>
__device__ __forceinline__ float4 dot_2tile_mix(int k2, uint32_t * sb, const uint8_t * B, int ntA, int kslices, int kt0,
        const uint32_t * sa, const float2 * sgs, int ng, int lane) {
    if constexpr (LOW_K2) {
        constexpr int SD_HI = (SD >= 4) ? 8 : SD;
        switch (k2) {
            case 3:
                if constexpr (SD >= 3) return dot_group_2tile_hb<3>(sb, B, ntA, kslices, kt0, sa, sgs, ng, lane);
                else                   return dot_2tile_hb<3, SD>(sb, B, ntA, kslices, kt0, sa, sgs, ng, lane);
            case 4:
                if constexpr (SD >= 4) return dot_group_2tile_hb<4>(sb, B, ntA, kslices, kt0, sa, sgs, ng, lane);
                else                   return dot_2tile_hb<4, SD>(sb, B, ntA, kslices, kt0, sa, sgs, ng, lane);
            case 5:  return dot_2tile_hb<5, SD_HI>(sb, B, ntA, kslices, kt0, sa, sgs, ng, lane);
            case 6:  return dot_2tile_hb<6, SD_HI>(sb, B, ntA, kslices, kt0, sa, sgs, ng, lane);
            case 7:  return dot_2tile_hb<7, SD_HI>(sb, B, ntA, kslices, kt0, sa, sgs, ng, lane);
            case 8:  return dot_2tile_hb<8, SD_HI>(sb, B, ntA, kslices, kt0, sa, sgs, ng, lane);
            default: return dot_2tile_rare_low<SD>(k2, sb, B, ntA, kslices, kt0, sa, sgs, ng, lane);
        }
    } else {
        switch (k2) {
            case 3:
                if constexpr (SD >= 3) return dot_group_2tile_hb<3>(sb, B, ntA, kslices, kt0, sa, sgs, ng, lane);
                else                   return dot_2tile_hb<3, SD>(sb, B, ntA, kslices, kt0, sa, sgs, ng, lane);
            case 4:
                if constexpr (SD >= 4) return dot_group_2tile_hb<4>(sb, B, ntA, kslices, kt0, sa, sgs, ng, lane);
                else                   return dot_2tile_hb<4, SD>(sb, B, ntA, kslices, kt0, sa, sgs, ng, lane);
            case 5:  return dot_2tile_hb<5,  SD>(sb, B, ntA, kslices, kt0, sa, sgs, ng, lane);
            case 6:  return dot_2tile_hb<6,  SD>(sb, B, ntA, kslices, kt0, sa, sgs, ng, lane);
            case 7:  return dot_2tile_hb<7,  SD>(sb, B, ntA, kslices, kt0, sa, sgs, ng, lane);
            case 8:  return dot_2tile_hb<8,  SD>(sb, B, ntA, kslices, kt0, sa, sgs, ng, lane);
            case 10: return dot_2tile_hb<10, SD>(sb, B, ntA, kslices, kt0, sa, sgs, ng, lane);
            case 12: return dot_2tile_hb<12, SD>(sb, B, ntA, kslices, kt0, sa, sgs, ng, lane);
            default: return dot_2tile_rare<SD>(k2, sb, B, ntA, kslices, kt0, sa, sgs, ng, lane);
        }
    }
}
#endif

// Non-persistent Stage 1 for n_tok == 1 EXL3_MIX (+ optional shared expert):
// Grid (NB1, KW1_GU, P * 2), 128 threads (4 warps x 2 tiles = 128 cols).
// Block (0,0,0) computes sh_gate_w . x once into xs2[P*NB1].x so moe_mix_down_r skips 16x recompute.
template <int SD = 4, int NG_GU = 4>
__global__ void __launch_bounds__(128, 8) moe_mix_gu_c_kernel(const args a) {
#if !defined(GGML_USE_HIP) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    __shared__ __align__(16) uint32_t sh_stage[4 * SD * 128];
    __shared__ __align__(16) uint32_t sa[NG_GU * 128];
    __shared__ float2 sgs[NG_GU];
    __shared__ bool   sh_last;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb1  = int(blockIdx.x);
    const int wk   = int(blockIdx.y);
    const int pm   = int(blockIdx.z);
    const int P    = a.pairs;
    const int pair = pm >> 1;
    const int mat  = pm & 1;

    const int k1 = a.k1, n1 = a.n1;
    const int NB1 = n1 / 128, KW1 = k1 / 128 / NG_GU;
    const int n_sh = a.sh_k2 ? 1 : 0;
    const bool shared = (pair < n_sh);
    const int expert = shared ? 0 : a.ids[pair - n_sh];

    if (expert >= 0) {
        const proj & p = a.m[shared ? 1 : 0][mat];
        const uint8_t * B;
        int k2;
        if (shared) {
            B  = p.B;
            k2 = a.sh_k2;
        } else {
            const uint64_t entry = reinterpret_cast<const uint64_t *>(p.B + sizeof(ggml_exl3_mix_header))[expert];
            B  = p.B + (entry >> 8);
            k2 = int(entry & 0xFFu);
        }
        const int kslices = k1 / 16;
        const int ntA = nb1 * 8 + warp * 2;
        const int kt0 = wk * NG_GU * 8;
        uint32_t * sb = sh_stage + warp * (SD * 128);

        prime_2tile_mix<SD>(k2, sb, B, ntA, kslices, kt0, NG_GU * 8, lane);

        if (warp < NG_GU) {
            const int col = (wk * NG_GU + warp) * 128 + lane * 4;
            const float4 xv = *reinterpret_cast<const float4 *>(a.x + col);
            const float4 s  = ld_half4(p.suh + size_t(expert) * k1 + col);
            float v0 = xv.x * s.x, v1 = xv.y * s.y, v2 = xv.z * s.z, v3 = xv.w * s.w;
            exl3_had::had128(v0, v1, v2, v3, lane);
            const float2 gs = quant_group_lin(v0, v1, v2, v3, lane, sa + warp * 128);
            if (lane == 0) sgs[warp] = gs;
        }
        __syncthreads();

        const float4 f = dot_2tile_mix<SD>(k2, sb, B, ntA, kslices, kt0, sa, sgs, NG_GU, lane);
        if (!(lane & 3)) {
            const int cA = ntA * 16 + (lane >> 2);
            float * dst = a.part1 + ((size_t(pair) * 2 + mat) * KW1 + wk) * n1;
            dst[cA]      = f.x; dst[cA + 8]  = f.y;
            dst[cA + 16] = f.z; dst[cA + 24] = f.w;
        }
    }

    // Compute scalar shared-expert sigmoid gate once in block (0,0,0) so moe_mix_down_r skips 16x recompute.
    if (n_sh && a.sh_gate_w != nullptr && nb1 == 0 && wk == 0 && pm == 0) {
        __syncthreads();
        float * sh_red = reinterpret_cast<float *>(sh_stage);
        const int ncols2 = k1 / 2;
        const float2 * x2 = reinterpret_cast<const float2 *>(a.x);
        float sumf = 0.0f;
        for (int col2 = threadIdx.x; col2 < ncols2; col2 += 128) {
            float2 tw;
            if (a.sh_gate_bf16) {
                tw = __bfloat1622float2(reinterpret_cast<const nv_bfloat162 *>(a.sh_gate_w)[col2]);
            } else {
                tw = reinterpret_cast<const float2 *>(a.sh_gate_w)[col2];
            }
            float2 tx = x2[col2];
            if (a.sh_gate_round_x_bf16) {
                tx = make_float2(__bfloat162float(__float2bfloat16(tx.x)),
                                 __bfloat162float(__float2bfloat16(tx.y)));
            }
            sumf = fmaf(tw.x, tx.x, sumf);
            sumf = fmaf(tw.y, tx.y, sumf);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sumf += __shfl_xor_sync(0xffffffffu, sumf, o);
        if (lane == 0) sh_red[warp] = sumf;
        __syncthreads();
        if (warp == 0) {
            float v = lane < 4 ? sh_red[lane] : 0.0f;
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            if (lane == 0) a.xs2[size_t(P) * NB1].x = 1.0f / (1.0f + expf(-v));
        }
    }

    __threadfence();
    __syncthreads();
    const int ctr_idx = pair * NB1 + nb1;
    if (threadIdx.x == 0) {
        sh_last = atomicAdd(a.sync + ctr_idx, 1) == 2 * KW1 - 1;
    }
    __syncthreads();
    if (!sh_last) return;
    __threadfence();
    if (threadIdx.x == 0) a.sync[ctr_idx] = 0;

    if (expert >= 0 && warp == 0) {
        const int c = nb1 * 128 + lane * 4;
        float h[2][4];
#pragma unroll
        for (int m = 0; m < 2; ++m) {
            const float * p = a.part1 + (size_t(pair) * 2 + m) * KW1 * n1 + c;
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int k = 0; k < KW1; ++k) {
                const float4 q = __ldcg(reinterpret_cast<const float4 *>(p + size_t(k) * n1));
                acc.x += q.x; acc.y += q.y; acc.z += q.z; acc.w += q.w;
            }
            exl3_had::had128(acc.x, acc.y, acc.z, acc.w, lane);
            const float4 sv = ld_half4(a.m[shared ? 1 : 0][m].svh + size_t(expert) * n1 + c);
            h[m][0] = acc.x * exl3_had::SCALE * sv.x; h[m][1] = acc.y * exl3_had::SCALE * sv.y;
            h[m][2] = acc.z * exl3_had::SCALE * sv.z; h[m][3] = acc.w * exl3_had::SCALE * sv.w;
        }
        const float4 sd = ld_half4(a.m[shared ? 1 : 0][2].suh + size_t(expert) * n1 + c);
        const float sdv[4] = { sd.x, sd.y, sd.z, sd.w };
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float g = h[0][i], up = h[1][i];
            v[i] = (a.limit > 0.0f ? ggml_cuda_op_swiglu_clamp_single(g, up, a.limit) :
                                     ggml_cuda_op_silu_single(g) * up) * sdv[i];
        }
        exl3_had::had128(v[0], v[1], v[2], v[3], lane);
        const float2 gs = quant_group_lin(v[0], v[1], v[2], v[3], lane, a.xq2 + (size_t(pair) * NB1 + nb1) * 128);
        if (lane == 0) a.xs2[size_t(pair) * NB1 + nb1] = gs;
    }
#else
    GGML_UNUSED(a);
    NO_DEVICE_CODE;
#endif
}

// Non-persistent Stage 2 for n_tok == 1 EXL3_MIX (+ optional gated shared expert + DSV4_HC_POST):
// Grid (NB2, KW2_2S, P), 128 threads (4 warps x 2 tiles = 128 cols).
template <int SD = 3, int NG_D = 2, bool LOW_K2 = false>
__global__ void __launch_bounds__(128, 8) moe_mix_down_r_kernel(const args a) {
#if !defined(GGML_USE_HIP) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    __shared__ __align__(16) uint32_t sh_stage[4 * SD * 128];
    __shared__ __align__(16) uint32_t sa[NG_D * 128];
    __shared__ float2 sgs[NG_D];
    __shared__ float  s_pv[4];
    __shared__ float  sh_sq[4];
    __shared__ float  sh_inv_rms;
    __shared__ bool   sh_last;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb2  = int(blockIdx.x);
    const int wk   = int(blockIdx.y);
    const int pair = int(blockIdx.z);

    const int k1 = a.k1, n1 = a.n1, P = a.pairs;
    const int NB1 = n1 / 128;
    const int NB2 = k1 / 128;
    const int KW2 = (NB1 + NG_D - 1) / NG_D;
    const int ng  = min(NG_D, NB1 - wk * NG_D);
    const int n_sh = a.sh_k2 ? 1 : 0;
    const bool multi_tok = (a.n_tok > 1);
    const int tok  = multi_tok ? (pair / a.n_used) : 0;
    const int slot = multi_tok ? (pair - tok * a.n_used) : (pair - n_sh);
    const bool shared = !multi_tok && (pair < n_sh);
    const int expert = shared ? 0 : a.ids[size_t(tok) * a.ids_nb1 + slot];

    if (expert >= 0) {
        const proj & p = a.m[shared ? 1 : 0][2];
        const uint8_t * B;
        int k2;
        if (shared) {
            B  = p.B;
            k2 = a.sh_k2;
        } else if (a.down_k2 > 0) {
            B  = p.B + size_t(expert) * p.s;
            k2 = a.down_k2;
        } else {
            const uint64_t entry = reinterpret_cast<const uint64_t *>(p.B + sizeof(ggml_exl3_mix_header))[expert];
            B  = p.B + (entry >> 8);
            k2 = int(entry & 0xFFu);
        }
        const int kslices = n1 / 16;
        const int ntA = nb2 * 8 + warp * 2;
        const int kt0 = wk * NG_D * 8;
        uint32_t * sb = sh_stage + warp * (SD * 128);

        prime_2tile_mix<SD, LOW_K2>(k2, sb, B, ntA, kslices, kt0, ng * 8, lane);

        const uint32_t * xsrc = a.xq2 + (size_t(pair) * NB1 + wk * NG_D) * 128;
        for (int i = threadIdx.x * 4; i < ng * 128; i += 4 * 128) {
            *reinterpret_cast<uint4 *>(sa + i) = *reinterpret_cast<const uint4 *>(xsrc + i);
        }
        if (threadIdx.x < ng) {
            sgs[threadIdx.x] = a.xs2[size_t(pair) * NB1 + wk * NG_D + threadIdx.x];
        }
        __syncthreads();

        const float4 f = dot_2tile_mix<SD, LOW_K2>(k2, sb, B, ntA, kslices, kt0, sa, sgs, ng, lane);
        if (!(lane & 3)) {
            const int cA = ntA * 16 + (lane >> 2);
            float * dst = a.part2 + (size_t(pair) * KW2 + wk) * k1;
            dst[cA]      = f.x; dst[cA + 8]  = f.y;
            dst[cA + 16] = f.z; dst[cA + 24] = f.w;
        }
    }

    const int P_tok     = multi_tok ? a.n_used : P;
    const int pair_base = multi_tok ? (tok * a.n_used) : 0;
    const int sync_idx  = multi_tok ? (tok * NB2 + nb2) : nb2;

    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        sh_last = atomicAdd(a.sync + sync_idx, 1) == P_tok * KW2 - 1;
    }
    __syncthreads();
    if (!sh_last) return;
    __threadfence();
    if (threadIdx.x == 0) a.sync[sync_idx] = 0;

    float * sh_red = reinterpret_cast<float *>(sh_stage);

    if (a.hc_res != nullptr && threadIdx.x < 4) {
        const float pv_raw = a.hc_inj[int64_t(threadIdx.x) * a.hc_inj_sp0];
        const float scaled = __fmaf_rn(a.hc_inj_scale, pv_raw, 0.0f);
        s_pv[threadIdx.x] = __fmaf_rn(2.0f, 1.0f / (1.0f + expf(-scaled)), 0.0f);
    }

    const float sh_g = (n_sh && a.sh_gate_w) ? a.xs2[size_t(P) * NB1].x : 1.0f;
    const int c = nb2 * 128 + lane * 4;
    float4 wo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int sl = warp; sl < P_tok; sl += 4) {
        const bool is_sh = !multi_tok && (sl < n_sh);
        const int ex = is_sh ? 0 : a.ids[size_t(tok) * a.ids_nb1 + (sl - n_sh)];
        if (ex < 0) continue;
        const int pr = pair_base + sl;
        const float * pp = a.part2 + size_t(pr) * KW2 * k1 + c;
        float4 acc = __ldcg(reinterpret_cast<const float4 *>(pp));
#pragma unroll 4
        for (int w = 1; w < KW2; ++w) {
            const float4 q = __ldcg(reinterpret_cast<const float4 *>(pp + size_t(w) * k1));
            acc.x += q.x; acc.y += q.y; acc.z += q.z; acc.w += q.w;
        }
        exl3_had::had128(acc.x, acc.y, acc.z, acc.w, lane);
        const float4 sv = ld_half4(a.m[is_sh ? 1 : 0][2].svh + size_t(ex) * k1 + c);
        const float wt = (is_sh ? sh_g : a.w[size_t(tok) * a.w_nb1 + (sl - n_sh)]) * exl3_had::SCALE;
        wo.x += acc.x * sv.x * wt; wo.y += acc.y * sv.y * wt;
        wo.z += acc.z * sv.z * wt; wo.w += acc.w * sv.w * wt;
    }
    *reinterpret_cast<float4 *>(sh_red + warp * 128 + lane * 4) = wo;
    __syncthreads();
    const int col = nb2 * 128 + threadIdx.x;
    const float o = sh_red[threadIdx.x] + sh_red[128 + threadIdx.x]
                  + sh_red[256 + threadIdx.x] + sh_red[384 + threadIdx.x];
    if (a.hc_res != nullptr) {
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const size_t idx = size_t(h) * k1 + col;
            a.out[idx] = __fadd_rn(__fmul_rn(o, s_pv[h]), a.hc_res[idx]);
        }
    } else {
        float * tok_out = a.out + size_t(tok) * k1;
        tok_out[col] = o;
        if (a.routed_norm_w != nullptr) {
            float sq = warp_reduce_sum(o * o);
            if (lane == 0) {
                sh_sq[warp] = sq;
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                const float blk_sq = (sh_sq[0] + sh_sq[1]) + (sh_sq[2] + sh_sq[3]);
                atomicAdd(a.rms_sq + tok, blk_sq);
                __threadfence();
                const unsigned int nb2_m1 = (unsigned int) (NB2 - 1);
                sh_last = (atomicInc(a.rms_cnt + tok, nb2_m1) == nb2_m1);
                if (sh_last) {
                    const float tot_sq = __ldcg(a.rms_sq + tok);
                    a.rms_sq[tok] = 0.0f;
                    sh_inv_rms = rsqrtf(tot_sq / (float) k1 + a.routed_norm_eps);
                }
            }
            __syncthreads();
            if (sh_last) {
                const float inv_rms = sh_inv_rms;
                const int n_vec4 = k1 >> 2;
                float4 * out4 = reinterpret_cast<float4 *>(tok_out);
                const float4 * nw4 = reinterpret_cast<const float4 *>(a.routed_norm_w);
                for (int vi = threadIdx.x; vi < n_vec4; vi += 128) {
                    const float4 v  = __ldcg(out4 + vi);
                    const float4 nw = nw4[vi];
                    out4[vi] = make_float4(v.x * inv_rms * nw.x, v.y * inv_rms * nw.y,
                                           v.z * inv_rms * nw.z, v.w * inv_rms * nw.w);
                }
            }
        }
    }
#else
    GGML_UNUSED(a);
    NO_DEVICE_CODE;
#endif
}

// Non-persistent single-pass Stage 1 for n_tok == 1 non-gated EXL3/EXL3_MIX MoE (relu_clamp^2):
// Grid (NB1, 1, P), 128 threads (4 warps x 2 tiles = 128 output cols).
// Each CTA computes the full k1 dot product (k1 <= MAX_NG1 * 128) without partial buffers or atomics,
// then applies had128 + svh + (relu(limit*tanh(x/limit)))^2 + down.suh + had128 + int8 quant directly into xq2/xs2.
template <int SD = 4, int MAX_NG1 = 8>
__global__ void __launch_bounds__(128, 8) moe_mix_up_relu_sqr_kernel(const args a) {
#if !defined(GGML_USE_HIP) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    __shared__ __align__(16) uint32_t sh_stage[4 * SD * 128];
    __shared__ __align__(16) uint32_t sa[MAX_NG1 * 128];
    __shared__ float2 sgs[MAX_NG1];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    // Grid (P, NB1, 1): interleave all P (token, expert) pairs across wave 1 so high-bpw experts never straggle.
    const int pair = int(blockIdx.x);
    const int nb1  = int(blockIdx.y);
    const bool multi_tok = (a.n_tok > 1);
    const int tok  = multi_tok ? (pair / a.n_used) : 0;
    const int slot = multi_tok ? (pair - tok * a.n_used) : pair;
    const int expert = a.ids[size_t(tok) * a.ids_nb1 + slot];
    if (expert < 0) return;

    const int k1  = a.k1;
    const int n1  = a.n1;
    const int NB1 = n1 / 128;
    const int ng1 = k1 / 128;

    const proj & p = a.m[0][1];
    const uint8_t * B;
    int k2;
    if (a.up_k2 > 0) {
        B  = p.B + size_t(expert) * p.s;
        k2 = a.up_k2;
    } else {
        const uint64_t entry = reinterpret_cast<const uint64_t *>(p.B + sizeof(ggml_exl3_mix_header))[expert];
        B  = p.B + (entry >> 8);
        k2 = int(entry & 0xFFu);
    }

    const int kslices = k1 / 16;
    const int ntA = nb1 * 8 + warp * 2;
    uint32_t * sb = sh_stage + warp * (SD * 128);

    prime_2tile_mix<SD, true>(k2, sb, B, ntA, kslices, 0, ng1 * 8, lane);

    const float * x_tok = a.x + size_t(tok) * a.x_nb1;
    for (int g = warp; g < ng1; g += 4) {
        const int col = g * 128 + lane * 4;
        const float4 xv = *reinterpret_cast<const float4 *>(x_tok + col);
        const float4 s  = ld_half4(p.suh + size_t(expert) * k1 + col);
        float v0 = xv.x * s.x, v1 = xv.y * s.y, v2 = xv.z * s.z, v3 = xv.w * s.w;
        exl3_had::had128(v0, v1, v2, v3, lane);
        const float2 gs = quant_group_lin(v0, v1, v2, v3, lane, sa + g * 128);
        if (lane == 0) sgs[g] = gs;
    }
    __syncthreads();

    const float4 f = dot_2tile_mix<SD, true>(k2, sb, B, ntA, kslices, 0, sa, sgs, ng1, lane);
    __syncthreads();

    float * sh_out = reinterpret_cast<float *>(sh_stage);
    if (!(lane & 3)) {
        const int lc = warp * 32 + (lane >> 2);
        sh_out[lc]      = f.x;
        sh_out[lc + 8]  = f.y;
        sh_out[lc + 16] = f.z;
        sh_out[lc + 24] = f.w;
    }
    __syncthreads();

    if (warp == 0) {
        const int c = nb1 * 128 + lane * 4;
        float4 acc = *reinterpret_cast<const float4 *>(sh_out + lane * 4);
        exl3_had::had128(acc.x, acc.y, acc.z, acc.w, lane);
        const float4 sv = ld_half4(p.svh + size_t(expert) * n1 + c);
        const float4 sd = ld_half4(a.m[0][2].suh + size_t(expert) * n1 + c);
        const float h[4] = {
            acc.x * exl3_had::SCALE * sv.x, acc.y * exl3_had::SCALE * sv.y,
            acc.z * exl3_had::SCALE * sv.z, acc.w * exl3_had::SCALE * sv.w,
        };
        const float sdv[4] = { sd.x, sd.y, sd.z, sd.w };
        const float inv_limit = a.limit > 0.0f ? (1.0f / a.limit) : 0.0f;
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float y = h[i];
            if (a.limit > 0.0f) {
                y = a.limit * tanhf(y * inv_limit);
            }
            y = y > 0.0f ? (y * y) : 0.0f;
            v[i] = y * sdv[i];
        }
        exl3_had::had128(v[0], v[1], v[2], v[3], lane);
        const float2 gs = quant_group_lin(v[0], v[1], v[2], v[3], lane, a.xq2 + (size_t(pair) * NB1 + nb1) * 128);
        if (lane == 0) a.xs2[size_t(pair) * NB1 + nb1] = gs;
    }
#else
    GGML_UNUSED(a);
    NO_DEVICE_CODE;
#endif
}

} // namespace exl3_moe_fused
