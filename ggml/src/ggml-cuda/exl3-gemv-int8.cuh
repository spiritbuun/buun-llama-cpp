#pragma once

// EXL3 int8-activation decode gemv (4 bpw, m <= 4), after exllamav3's exl3_gemv_int8 (MIT).
//
// The mul1 codebook value is affine in the byte sum of (window * 0x83DCD12D):
//   v = k_inv * (1024 + bytesum) + bias
// so with activations quantized to int8, dp4a(window * M, splat(a), acc) accumulates a * bytesum
// exactly in int32 and
//   y[n] = q * (k_inv * acc[n] + (1024 * k_inv + bias) * sum(a))
// In residual mode the int8 rounding error (|r| <= q/2) is quantized with scale q2 = q / 254 and
// accumulated by a second dp4a sharing the decoded windows (~15-16 bit activation precision).
//
// Quantization is per k-slice: every block quantizes its own k range of the Hadamard-transformed
// activations (F16 xh from the fp16 path's input kernel) while staging the byte splats, so the
// scale tracks the local magnitude (this is what keeps plain int8 at fp16 parity).  Each block
// writes its float partial y_inner for its 256 columns; the last k-split block per column group
// sums the partials in slice order (bitwise deterministic), applies the output Hadamard and svh.
//
// gemv_int8_kernel grid (n/256, ksplit), 256 threads: warp = 2 adjacent n tiles, lane = uint2 of
// its tile word pair, two-row register prefetch, splats read from smem as uint4.

#include "exl3-dq.cuh"
#include "exl3-had.cuh"
#include "exl3-gemv.cuh"
#include "mmvf.cuh"
#include "unary.cuh"

namespace exl3_int8 {

constexpr int THREADS = 256;
constexpr int COLS    = 256;   // columns per block: 8 warps x 2 tiles
constexpr int MAX_M   = 8;     // covers speculative verify batches (draft-max 3 default, up to 7)

__device__ __forceinline__ void cp_async16(void * smem, const void * glob) {
#if !defined(GGML_USE_HIP) && __CUDA_ARCH__ >= 800
    const unsigned s = unsigned(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(glob));
#else
    // Volta/Turing use synchronous copies into the same warp-private ring.
    // The consumer's __syncwarp() orders these stores before cross-lane reads.
    *static_cast<uint4 *>(smem) = *static_cast<const uint4 *>(glob);
#endif
}
__device__ __forceinline__ void cp_async_commit() {
#if !defined(GGML_USE_HIP) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}
template <int N>
__device__ __forceinline__ void cp_async_wait() {
#if !defined(GGML_USE_HIP) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
#endif
}

// pair-row staging depth (rows in flight per warp) for the smem unit (K >= 5, i.e., K2 >= 10)
constexpr int STAGE_D = 4;
// The SM86 multi-row head favors two warp-private stages; the scalar decoder
// retains its independently tuned four-stage pipeline.
constexpr int HEAD_STAGE_D = 2;
__host__ __device__ constexpr bool stage_smem_hb(int k2) { return k2 >= 10; }
__host__ __device__ constexpr int stage_bytes_hb(int k2) { return stage_smem_hb(k2) ? 8 * STAGE_D * 8 * k2 * 4 : 0; }
__host__ __device__ constexpr bool stage_smem(int bits) { return stage_smem_hb(bits * 2); }
__host__ __device__ constexpr int stage_bytes(int bits) { return stage_bytes_hb(bits * 2); }

// Shared by the device specialization and host allocation: compact storage
// must never be selected for a row count that still uses the scalar executor.
__host__ __device__ constexpr bool sm86_matrix_shape(int bits, int cb, int m, bool residual, bool grouped) {
    return cb == 2 && !grouped && (
            (bits >= 2 && bits <= 4 &&
             (m == 3 || m == 4 || m == 8 || (bits == 4 && (m == 5 || m == 6 || m == 7 || (m == 13 && !residual)))) &&
             !(bits == 4 && m == 3 && !residual)) ||
            (bits == 6 && residual && m >= 3 && m <= 8));
}

__host__ __device__ constexpr int head_stage_bytes(int bits) {
    return bits == 6 ? 8 * HEAD_STAGE_D * 16 * bits * 4 : 0;
}

// Reuse the same transform/quantization implementation when a large head can
// amortize one preparation launch across its output columns. No decoded weights
// are retained, and each original K slice keeps its scales and sum order.
enum class input_mode { inline_quantize, prepare, consume };

__device__ __forceinline__ float dot2(half2 w, half2 x) {
    const float2 wf = __half22float2(w), xf = __half22float2(x);
    return wf.x * xf.x + wf.y * xf.y;
}

__device__ __forceinline__ int dp4a_us(uint32_t a, uint32_t b, int c) {
#if defined(GGML_USE_HIP) && (defined(RDNA3) || defined(RDNA4))
    return __builtin_amdgcn_sudot4(false, int(a), true, int(b), c, false);
#elif !defined(GGML_USE_HIP) && __CUDA_ARCH__ >= 610
    int d;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
#else
    // Match unsigned weight bytes, signed activation bytes and wrapping sum.
    uint32_t sum = uint32_t(c);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        sum += uint32_t(int((a >> (8*i)) & 255u) * int(int8_t(b >> (8*i))));
    }
    return int32_t(sum);
#endif
}

// 4 bpw: 8 windows for run t0..t0+7 from words (a = previous, b = this)
__device__ __forceinline__ void extract8_4bits(uint32_t a, uint32_t b, uint32_t & w0, uint32_t & w1,
        uint32_t & w2, uint32_t & w3, uint32_t & w4, uint32_t & w5, uint32_t & w6, uint32_t & w7) {
    uint32_t s;
    EXL3_FSHF_IMM(s, b, a, 20);
    w7 = b & 0xffff;
    EXL3_BFE16_IMM(w6, b, 4);
    EXL3_BFE16_IMM(w5, b, 8);
    EXL3_BFE16_IMM(w4, b, 12);
    EXL3_BFE16_IMM(w3, b, 16);
    w2 = s & 0xffff;
    EXL3_BFE16_IMM(w1, s, 4);
    EXL3_BFE16_IMM(w0, s, 8);
}

// Generic K: 8 windows for run t0..t0+7 straight from the tile words (pointer extraction, the
// index math of exl3_dq.cuh's dq8 paths).  Windows wrap around the 256*bits-bit tile stream.
template <int bits>
__device__ __forceinline__ int wrap_idx(int i) {
    constexpr int words = bits * 8;
    return i >= words ? i - words : i;
}

template <int bits>
__device__ __forceinline__ void ext4w(const uint32_t * ptr, int t0, uint32_t & w0, uint32_t & w1, uint32_t & w2, uint32_t & w3) {
    const int b0 = (t0 + 257) * bits - 16;
    const int b2 = b0 + 3 * bits + 16;
    const int i0 = b0 / 32;
    const int i2 = (b2 - 1) / 32;
    const int s2 = (i2 + 1) * 32 - b2;
    const uint32_t a = ptr[wrap_idx<bits>(i0)];
    const uint32_t b = ptr[wrap_idx<bits>(i2)];
    w3 = exl3::fshift(b, a, s2) & 0xffff;
    w2 = exl3::fshift(b, a, s2 + bits) & 0xffff;
    w1 = exl3::fshift(b, a, s2 + bits * 2) & 0xffff;
    w0 = exl3::fshift(b, a, s2 + bits * 3) & 0xffff;
}

template <int bits>
__device__ __forceinline__ void ext2w(const uint32_t * ptr, int t0, uint32_t & w0, uint32_t & w1) {
    const int b0 = (t0 + 257) * bits - 16;
    const int b2 = b0 + bits + 16;
    const int i0 = b0 / 32;
    const int i2 = (b2 - 1) / 32;
    const int s2 = (i2 + 1) * 32 - b2;
    const uint32_t a = ptr[wrap_idx<bits>(i0)];
    const uint32_t b = ptr[wrap_idx<bits>(i2)];
    w1 = exl3::fshift(b, a, s2) & 0xffff;
    w0 = exl3::fshift(b, a, s2 + bits) & 0xffff;
}

template <int bits>
__device__ __forceinline__ void ext8w(const uint32_t * ptr, int t0, uint32_t & w0, uint32_t & w1, uint32_t & w2, uint32_t & w3,
        uint32_t & w4, uint32_t & w5, uint32_t & w6, uint32_t & w7) {
    if constexpr (bits == 1) {
        const uint32_t i1 = t0 >> 5;
        const uint32_t i0 = (i1 + 7) & 7;
        const uint32_t a = ptr[i0];
        uint32_t b = ptr[i1];
        b = exl3::fshift(b, a, ((~t0) & 24));
        w7 = b & 0xffff;
        EXL3_BFE16_IMM(w6, b, 1); EXL3_BFE16_IMM(w5, b, 2); EXL3_BFE16_IMM(w4, b, 3); EXL3_BFE16_IMM(w3, b, 4);
        EXL3_BFE16_IMM(w2, b, 5); EXL3_BFE16_IMM(w1, b, 6); EXL3_BFE16_IMM(w0, b, 7);
    } else if constexpr (bits == 2) {
        const uint32_t i1 = t0 >> 4;
        const uint32_t i0 = (i1 + 15) & 15;
        const uint32_t a = ptr[i0];
        uint32_t b = ptr[i1];
        b = exl3::fshift(b, a, ((~t0) & 8) << 1);
        w7 = b & 0xffff;
        EXL3_BFE16_IMM(w6, b, 2); EXL3_BFE16_IMM(w5, b, 4); EXL3_BFE16_IMM(w4, b, 6); EXL3_BFE16_IMM(w3, b, 8);
        EXL3_BFE16_IMM(w2, b, 10); EXL3_BFE16_IMM(w1, b, 12); EXL3_BFE16_IMM(w0, b, 14);
    } else if constexpr (bits == 3) {
        const int b1 = (t0 + 257) * bits;
        const int b0 = b1 - 16;
        const int b2 = b1 + bits * 7;
        const int i0 = b0 / 32;
        const int i2 = (b2 - 1) / 32;
        const int s2 = (i2 + 1) * 32 - b2;
        const uint32_t a = ptr[wrap_idx<bits>(i0)];
        const uint32_t b = ptr[wrap_idx<bits>(i2)];
        w7 = exl3::fshift(b, a, s2);
        w6 = w7 >> bits; w5 = w6 >> bits; w4 = w5 >> bits;
        w3 = exl3::fshift(b, a, s2 + bits * 4);
        w2 = w3 >> bits; w1 = w2 >> bits; w0 = w1 >> bits;
        w7 &= 0xffff; w6 &= 0xffff; w5 &= 0xffff; w4 &= 0xffff;
        w3 &= 0xffff; w2 &= 0xffff; w1 &= 0xffff; w0 &= 0xffff;
    } else if constexpr (bits == 4) {
        const uint32_t i1 = t0 >> 3;
        const uint32_t i0 = (i1 + 31) & 31;
        extract8_4bits(ptr[i0], ptr[i1], w0, w1, w2, w3, w4, w5, w6, w7);
    } else if constexpr (bits == 7) {
        ext2w<bits>(ptr, t0,     w0, w1);
        ext2w<bits>(ptr, t0 + 2, w2, w3);
        ext2w<bits>(ptr, t0 + 4, w4, w5);
        ext2w<bits>(ptr, t0 + 6, w6, w7);
    } else {  // 5, 6, 8
        ext4w<bits>(ptr, t0,     w0, w1, w2, w3);
        ext4w<bits>(ptr, t0 + 4, w4, w5, w6, w7);
    }
}

// Half-integer mul1 (MASK = 0xAAAA): K = 2.5 (K2 = 5, 20 words/tile) and K = 3.5 (K2 = 7, 28 words/tile).
// For even t, 4 consecutive windows span 2*K2 - (K2/2) + 16 <= 27 bits (always within 2 adjacent uint32s).
template <int K2>
__device__ __forceinline__ void ext4w_half(const uint32_t * ptr, int t,
        uint32_t & w0, uint32_t & w1, uint32_t & w2, uint32_t & w3) {
    constexpr int KA = K2 / 2;
    constexpr int KB = KA + 1;
    constexpr int NW = 4 * K2;
    constexpr int R  = 32 * NW;
    const int b0 = R + (t >> 1) * K2 + KA - 16;
    const int b2 = R + (t >> 1) * K2 + 2 * K2;
    const int i0 = b0 / 32;
    const int i2 = (b2 - 1) / 32;
    const int s2 = (i2 + 1) * 32 - b2;
    const uint32_t a = ptr[i0 >= NW ? i0 - NW : i0];
    const uint32_t b = ptr[i2 >= NW ? i2 - NW : i2];
    const uint32_t p = __funnelshift_r(b, a, s2);
    if constexpr (K2 == 5) {
        // KA = 2, KB = 3 -> offsets 0, 3, 5, 8 (0 and 8 are byte-aligned PRMT)
        w3 = __byte_perm(p, 0, 0x4410);
        EXL3_BFE16_IMM(w2, p, 3);
        EXL3_BFE16_IMM(w1, p, 5);
        w0 = __byte_perm(p, 0, 0x4421);
    } else if constexpr (K2 == 7) {
        // KA = 3, KB = 4 -> offsets 0, 4, 7, 11
        w3 = __byte_perm(p, 0, 0x4410);
        EXL3_BFE16_IMM(w2, p, 4);
        EXL3_BFE16_IMM(w1, p, 7);
        EXL3_BFE16_IMM(w0, p, 11);
    } else {
        w3 = p & 0xffffu;
        w2 = (p >> KB) & 0xffffu;
        w1 = (p >> (KB + KA)) & 0xffffu;
        w0 = (p >> (KB + KA + KB)) & 0xffffu;
    }
}

template <int K2>
__device__ __forceinline__ void ext8w_hb(const uint32_t * ptr, int t0, uint32_t & w0, uint32_t & w1, uint32_t & w2, uint32_t & w3,
        uint32_t & w4, uint32_t & w5, uint32_t & w6, uint32_t & w7) {
    if constexpr ((K2 & 1) == 0) {
        ext8w<K2 / 2>(ptr, t0, w0, w1, w2, w3, w4, w5, w6, w7);
    } else if constexpr (K2 == 3) {
        // K = 1.5 (KA = 1, KB = 2, NW = 12 words = 384 bits): 8 consecutive 16-bit windows span 27 bits <= 32,
        // so all 8 extract from a single funnel shift of 2 words instead of two ext4w_half calls.
        const int base = 384 + (t0 >> 1) * 3;
        const int b0 = base - 15;
        const int b2 = base + 12;
        const int i0 = b0 >> 5;
        const int i2 = (b2 - 1) >> 5;
        const int s2 = ((i2 + 1) << 5) - b2;
        const uint32_t a = ptr[i0 >= 12 ? i0 - 12 : i0];
        const uint32_t b = ptr[i2 >= 12 ? i2 - 12 : i2];
        const uint32_t p = __funnelshift_r(b, a, s2);
        const uint32_t q3 = p >> 3;
        w7 = __byte_perm(p,  0, 0x4410);
        EXL3_BFE16_IMM(w6, p, 2);
        w5 = __byte_perm(q3, 0, 0x4410);
        EXL3_BFE16_IMM(w4, p, 5);
        EXL3_BFE16_IMM(w3, p, 6);
        w2 = __byte_perm(p,  0, 0x4421);
        EXL3_BFE16_IMM(w1, p, 9);
        w0 = __byte_perm(q3, 0, 0x4421);
    } else {
        ext4w_half<K2>(ptr, t0,     w0, w1, w2, w3);
        ext4w_half<K2>(ptr, t0 + 4, w4, w5, w6, w7);
    }
}

template <int K2>
__device__ __forceinline__ void regs_half_windows(
        uint32_t a0, uint32_t b0, int s0,
        uint32_t a1, uint32_t b1, int s1,
        uint32_t * w) {
    constexpr int KA = K2 / 2;
    constexpr int KB = KA + 1;
    const uint32_t p0 = exl3::fshift(b0, a0, s0);
    w[3] = p0 & 0xffffu;
    w[2] = (p0 >> KB) & 0xffffu;
    w[1] = (p0 >> (KB + KA)) & 0xffffu;
    w[0] = (p0 >> (KB + KA + KB)) & 0xffffu;
    const uint32_t p1 = exl3::fshift(b1, a1, s1);
    w[7] = p1 & 0xffffu;
    w[6] = (p1 >> KB) & 0xffffu;
    w[5] = (p1 >> (KB + KA)) & 0xffffu;
    w[4] = (p1 >> (KB + KA + KB)) & 0xffffu;
}

// Register forms (exl3-gemv.cuh's dq8_regs_2bits / dq8_regs_3bits without the decode): the eight
// windows of run t0..t0+7 from the two lane-selected words.
__device__ __forceinline__ void regs2_windows(uint32_t a, uint32_t b, int t_offset, uint32_t * w) {
    b = exl3::fshift(b, a, ((~t_offset) & 8) << 1);
    w[7] = b & 0xffff;
    EXL3_BFE16_IMM(w[6], b, 2); EXL3_BFE16_IMM(w[5], b, 4); EXL3_BFE16_IMM(w[4], b, 6); EXL3_BFE16_IMM(w[3], b, 8);
    EXL3_BFE16_IMM(w[2], b, 10); EXL3_BFE16_IMM(w[1], b, 12); EXL3_BFE16_IMM(w[0], b, 14);
}

__device__ __forceinline__ void regs3_windows(uint32_t a, uint32_t b, int s2, uint32_t * w) {
    w[7] = exl3::fshift(b, a, s2);
    w[6] = w[7] >> 3; w[5] = w[6] >> 3; w[4] = w[5] >> 3;
    w[3] = exl3::fshift(b, a, s2 + 12);
    w[2] = w[3] >> 3; w[1] = w[2] >> 3; w[0] = w[1] >> 3;
#pragma unroll
    for (int j = 0; j < 8; ++j) w[j] &= 0xffff;
}

// K = 5, 6, 8: ext4w with the two words fetched by lane shuffle instead of pointer (word q of the
// tile lives in lane q/2, component q%2 of the uint2 each lane loaded).  K = 7 uses ext2w groups.
template <int bits>
__device__ __forceinline__ uint32_t shfl_word(uint2 r, int q) {
    const uint32_t x = __shfl_sync(0xffffffffu, r.x, q >> 1);
    const uint32_t y = __shfl_sync(0xffffffffu, r.y, q >> 1);
    return (q & 1) ? y : x;
}

template <int bits>
__device__ __forceinline__ void regsw4(uint2 r, int t0, uint32_t & w0, uint32_t & w1, uint32_t & w2, uint32_t & w3) {
    const int b0 = (t0 + 257) * bits - 16;
    const int b2 = b0 + 3 * bits + 16;
    const int i0 = b0 / 32;
    const int i2 = (b2 - 1) / 32;
    const int s2 = (i2 + 1) * 32 - b2;
    const uint32_t a = shfl_word<bits>(r, wrap_idx<bits>(i0));
    const uint32_t b = shfl_word<bits>(r, wrap_idx<bits>(i2));
    w3 = exl3::fshift(b, a, s2) & 0xffff;
    w2 = exl3::fshift(b, a, s2 + bits) & 0xffff;
    w1 = exl3::fshift(b, a, s2 + bits * 2) & 0xffff;
    w0 = exl3::fshift(b, a, s2 + bits * 3) & 0xffff;
}

template <int bits>
__device__ __forceinline__ void regsw2(uint2 r, int t0, uint32_t & w0, uint32_t & w1) {
    const int b0 = (t0 + 257) * bits - 16;
    const int b2 = b0 + bits + 16;
    const int i0 = b0 / 32;
    const int i2 = (b2 - 1) / 32;
    const int s2 = (i2 + 1) * 32 - b2;
    const uint32_t a = shfl_word<bits>(r, wrap_idx<bits>(i0));
    const uint32_t b = shfl_word<bits>(r, wrap_idx<bits>(i2));
    w1 = exl3::fshift(b, a, s2) & 0xffff;
    w0 = exl3::fshift(b, a, s2 + bits) & 0xffff;
}

template <int bits>
__device__ __forceinline__ void regsw_windows(uint2 r, int t0, uint32_t * w) {
    if constexpr (bits == 7) {
        regsw2<bits>(r, t0,     w[0], w[1]);
        regsw2<bits>(r, t0 + 2, w[2], w[3]);
        regsw2<bits>(r, t0 + 4, w[4], w[5]);
        regsw2<bits>(r, t0 + 6, w[6], w[7]);
    } else {
        regsw4<bits>(r, t0,     w[0], w[1], w[2], w[3]);
        regsw4<bits>(r, t0 + 4, w[4], w[5], w[6], w[7]);
    }
}

// ---- gemv ------------------------------------------------------------------------------------

// B: n-tile-major tile stream; x: [M][k] F32 activations, suh: [k] F16 input signs; y: [M][n] F32;
// partials: [ksplit][M][n] F32 (fully overwritten); counters: n/256 ints, zero at rest.
// Routing descriptor for the grouped (MoE) launch: block z = (token, expert slot) pair.
struct grouped_args {
    const int32_t * ids = nullptr; // [n_expert_used, n_tokens], row stride ids_nb1 (elements)
    int    ids_nb1;
    int    n_expert_used;
    int    ne11;                // activation rows per token (1 = broadcast, or n_expert_used)
    size_t x_nb1, x_nb2;        // activation strides (elements)
    size_t expert_stride;       // bytes between expert weight blocks
    const void * const * table = nullptr; // moe-cache route: per-expert weight base (VRAM slot or mapped host)
    int32_t * route_log = nullptr;        // moe-cache route log: [0] = pairs, [1 + pair] = expert
    int id_lo   = 0;            // expert window: the bank holds experts [id_lo, id_lo + n_local) of the ids' space
    int n_local = 0;            // 0 = no window
};

// Core tile-accumulation helper parameterized by half-bits K2 = 2*K (2,4,5,6,7,8,10,12,14,16).
// Shared by uniform-K gemv_int8_kernel and mixed-K MoE gemv_int8_mix_kernel (zero warp divergence).
template <int K2, int cb, int M, bool RESID>
__device__ __forceinline__ void gemv_int8_accum(
        const uint8_t * __restrict__ B,
        const uint32_t * __restrict__ sh_as,
        const half * __restrict__ sh_xh,
        uint32_t * __restrict__ sh_stage,
        const float * __restrict__ sh_q,
        const int * __restrict__ sh_s,
        float * __restrict__ partials,
        int n, int kslices, int kb0, int nrows, int nrows_max,
        int warp, int lane, int lq, float k_inv, float cbias) {
    constexpr int TWORDS   = 4 * K2;
    constexpr bool WIDE    = (K2 == 8);       // K = 4: uint2-per-lane block pair
    constexpr bool INT8    = (cb == 2);
    constexpr int NACC     = (RESID ? 2 : 1) * M;
    constexpr bool HALF_REG = (K2 == 5 || K2 == 7);
    constexpr bool REG     = (K2 == 4 || K2 == 6 || HALF_REG);
    constexpr bool STAGE   = stage_smem_hb(K2);
    constexpr bool REGW    = (K2 >= 10) && !STAGE;

    const uint32_t * B32 = reinterpret_cast<const uint32_t *>(B);
    const int n_tiles = n / 16;

    if constexpr (WIDE) {
        const int nt = blockIdx.x * 16 + warp * 2 + (lane >> 4);
        const bool active = nt < n_tiles;
        const uint32_t * bp = B32 + (size_t(nt) * kslices + kb0) * TWORDS + 2 * lq;
        const int c2 = (lane & 1) ? 4 : 0;
        const int shfl_src = (lane & 16) | ((lane + 15) & 15);

        int acc0[NACC], acc1[NACC];
        float facc0[M], facc1[M];
#pragma unroll
        for (int p = 0; p < NACC; ++p) { acc0[p] = 0; acc1[p] = 0; }
#pragma unroll
        for (int r = 0; r < M; ++r) { facc0[r] = 0.0f; facc1[r] = 0.0f; }

        uint2 r0 = (active && nrows > 0) ? exl3::load_streaming(reinterpret_cast<const uint2 *>(bp)) : make_uint2(0, 0);
        uint2 r1 = (active && nrows > 1) ? exl3::load_streaming(reinterpret_cast<const uint2 *>(bp + TWORDS)) : make_uint2(0, 0);
        for (int kb = 0; kb < (active ? nrows : 0); ++kb) {
            uint2 r2 = make_uint2(0, 0);
            if (kb + 2 < nrows) r2 = exl3::load_streaming(reinterpret_cast<const uint2 *>(bp + size_t(kb + 2) * TWORDS));
            const uint32_t prev = __shfl_sync(0xffffffffu, r0.y, shfl_src);
            uint32_t w0, w1, w2, w3, w4, w5, w6, w7, v0, v1, v2, v3, v4, v5, v6, v7;
            extract8_4bits(prev, r0.x, w0, w1, w2, w3, w4, w5, w6, w7);
            extract8_4bits(r0.x, r0.y, v0, v1, v2, v3, v4, v5, v6, v7);
            if constexpr (!INT8) {
#pragma unroll
                for (int r = 0; r < M; ++r) {
                    const half * xr = sh_xh + size_t(r) * nrows_max * 16 + (kb << 4) + c2;
                    const half2 x01 = *reinterpret_cast<const half2 *>(xr);
                    const half2 x89 = *reinterpret_cast<const half2 *>(xr + 8);
                    const half2 x23 = *reinterpret_cast<const half2 *>(xr + 2);
                    const half2 xab = *reinterpret_cast<const half2 *>(xr + 10);
                    facc0[r] += dot2(exl3_gemv::exl3_decode_pair<cb>(w0, w1), x01) + dot2(exl3_gemv::exl3_decode_pair<cb>(w2, w3), x89)
                              + dot2(exl3_gemv::exl3_decode_pair<cb>(v0, v1), x23) + dot2(exl3_gemv::exl3_decode_pair<cb>(v2, v3), xab);
                    facc1[r] += dot2(exl3_gemv::exl3_decode_pair<cb>(w4, w5), x01) + dot2(exl3_gemv::exl3_decode_pair<cb>(w6, w7), x89)
                              + dot2(exl3_gemv::exl3_decode_pair<cb>(v4, v5), x23) + dot2(exl3_gemv::exl3_decode_pair<cb>(v6, v7), xab);
                }
                r0 = r1;
                r1 = r2;
                continue;
            }
            w0 *= 0x83DCD12Du; w1 *= 0x83DCD12Du; w2 *= 0x83DCD12Du; w3 *= 0x83DCD12Du;
            w4 *= 0x83DCD12Du; w5 *= 0x83DCD12Du; w6 *= 0x83DCD12Du; w7 *= 0x83DCD12Du;
            v0 *= 0x83DCD12Du; v1 *= 0x83DCD12Du; v2 *= 0x83DCD12Du; v3 *= 0x83DCD12Du;
            v4 *= 0x83DCD12Du; v5 *= 0x83DCD12Du; v6 *= 0x83DCD12Du; v7 *= 0x83DCD12Du;
#pragma unroll
            for (int p = 0; p < NACC; ++p) {
                const uint32_t * as = sh_as + p * nrows_max * 16 + (kb << 4);
                const uint4 as0 = *reinterpret_cast<const uint4 *>(as + c2);
                const uint4 as8 = *reinterpret_cast<const uint4 *>(as + c2 + 8);
                int i0 = acc0[p], i1 = acc1[p];
                i0 = dp4a_us(w0, as0.x, i0); i0 = dp4a_us(w1, as0.y, i0); i0 = dp4a_us(w2, as8.x, i0); i0 = dp4a_us(w3, as8.y, i0);
                i1 = dp4a_us(w4, as0.x, i1); i1 = dp4a_us(w5, as0.y, i1); i1 = dp4a_us(w6, as8.x, i1); i1 = dp4a_us(w7, as8.y, i1);
                i0 = dp4a_us(v0, as0.z, i0); i0 = dp4a_us(v1, as0.w, i0); i0 = dp4a_us(v2, as8.z, i0); i0 = dp4a_us(v3, as8.w, i0);
                i1 = dp4a_us(v4, as0.z, i1); i1 = dp4a_us(v5, as0.w, i1); i1 = dp4a_us(v6, as8.z, i1); i1 = dp4a_us(v7, as8.w, i1);
                acc0[p] = i0; acc1[p] = i1;
            }
            r0 = r1;
            r1 = r2;
        }

#pragma unroll
        for (int p = 0; p < NACC; ++p) {
            acc0[p] += __shfl_xor_sync(0xffffffffu, acc0[p], 1);
            acc1[p] += __shfl_xor_sync(0xffffffffu, acc1[p], 1);
        }
#pragma unroll
        for (int r = 0; r < M; ++r) {
            facc0[r] += __shfl_xor_sync(0xffffffffu, facc0[r], 1);
            facc1[r] += __shfl_xor_sync(0xffffffffu, facc1[r], 1);
        }
        if (active && !(lane & 1)) {
            const int n0 = nt * 16 + (lq >> 1);
#pragma unroll
            for (int r = 0; r < M; ++r) {
                const int p0 = RESID ? 2 * r : r;
                float o0, o1;
                if constexpr (INT8) {
                    o0 = sh_q[p0] * (k_inv * float(acc0[p0]) + cbias * float(sh_s[p0]));
                    o1 = sh_q[p0] * (k_inv * float(acc1[p0]) + cbias * float(sh_s[p0]));
                    if constexpr (RESID) {
                        o0 += sh_q[p0 + 1] * (k_inv * float(acc0[p0 + 1]) + cbias * float(sh_s[p0 + 1]));
                        o1 += sh_q[p0 + 1] * (k_inv * float(acc1[p0 + 1]) + cbias * float(sh_s[p0 + 1]));
                    }
                } else {
                    o0 = facc0[r];
                    o1 = facc1[r];
                }
                float * part = partials + (size_t(blockIdx.y) * M + r) * n;
                part[n0]     = o0;
                part[n0 + 8] = o1;
            }
        }
    } else {
        const int ntA = blockIdx.x * 16 + warp * 2;
        const bool active = ntA < n_tiles;
        const uint32_t * bpA = B32 + (size_t(ntA) * kslices + kb0) * TWORDS;
        const uint32_t * bpB = B32 + (size_t(ntA + 1) * kslices + kb0) * TWORDS;
        const int c2 = 2 * (lane & 3);
        const int t0 = lane << 3;
        [[maybe_unused]] int x_src_a = 0, x_src_b = 0, x_s2 = 0;
        [[maybe_unused]] int x_src_a1 = 0, x_src_b1 = 0, x_s1 = 0;
        if constexpr (K2 == 4) {
            const int i1 = lane >> 1;
            x_src_b = i1;
            x_src_a = (i1 + 15) & 15;
        } else if constexpr (K2 == 6) {
            const int b1 = (t0 + 257) * 3;
            const int b2 = b1 + 21;
            const int i0 = (b1 - 16) / 32;
            const int i2 = (b2 - 1) / 32;
            x_s2 = (i2 + 1) * 32 - b2;
            x_src_a = i0 % 24;
            x_src_b = i2 % 24;
        } else if constexpr (HALF_REG) {
            constexpr int KA = K2 / 2;
            constexpr int NW = 4 * K2;
            constexpr int R  = 32 * NW;
            const int b0_0 = R + (t0 >> 1) * K2 + KA - 16;
            const int b2_0 = R + (t0 >> 1) * K2 + 2 * K2;
            const int i0_0 = b0_0 / 32, i2_0 = (b2_0 - 1) / 32;
            x_s2    = (i2_0 + 1) * 32 - b2_0;
            x_src_a = i0_0 >= NW ? i0_0 - NW : i0_0;
            x_src_b = i2_0 >= NW ? i2_0 - NW : i2_0;

            const int t1   = t0 + 4;
            const int b0_1 = R + (t1 >> 1) * K2 + KA - 16;
            const int b2_1 = R + (t1 >> 1) * K2 + 2 * K2;
            const int i0_1 = b0_1 / 32, i2_1 = (b2_1 - 1) / 32;
            x_s1     = (i2_1 + 1) * 32 - b2_1;
            x_src_a1 = i0_1 >= NW ? i0_1 - NW : i0_1;
            x_src_b1 = i2_1 >= NW ? i2_1 - NW : i2_1;
        }
        auto load_row = [&](int kb, uint32_t & wa, uint32_t & wb) {
            if constexpr (K2 == 4) {
                wa = exl3::load_streaming((lane < 16 ? bpA : bpB) + size_t(kb) * TWORDS + (lane & 15));
                wb = 0;
            } else if constexpr (K2 == 6 || HALF_REG) {
                wa = lane < TWORDS ? exl3::load_streaming(bpA + size_t(kb) * TWORDS + lane) : 0u;
                wb = lane < TWORDS ? exl3::load_streaming(bpB + size_t(kb) * TWORDS + lane) : 0u;
            } else {
                wa = 0; wb = 0;
            }
        };
        constexpr int RING = 4;
        [[maybe_unused]] uint32_t pa[RING], pb[RING];
        if constexpr (REG) {
#pragma unroll
            for (int d = 0; d < RING; ++d) { pa[d] = 0; pb[d] = 0; if (active && d < nrows) load_row(d, pa[d], pb[d]); }
        }
        auto load_row2 = [&](int kb, uint2 & wa, uint2 & wb) {
            if (lane < TWORDS / 2) {
                wa = exl3::load_streaming(reinterpret_cast<const uint2 *>(bpA + size_t(kb) * TWORDS + 2 * lane));
                wb = exl3::load_streaming(reinterpret_cast<const uint2 *>(bpB + size_t(kb) * TWORDS + 2 * lane));
            } else {
                wa = make_uint2(0, 0); wb = make_uint2(0, 0);
            }
        };
        [[maybe_unused]] uint2 qa0 = make_uint2(0, 0), qb0 = qa0, qa1 = qa0, qb1 = qa0;
        if constexpr (REGW) {
            if (active && nrows > 0) load_row2(0, qa0, qb0);
            if (active && nrows > 1) load_row2(1, qa1, qb1);
        }
        constexpr int PAIRW = 2 * TWORDS;
        [[maybe_unused]] uint32_t * sb = sh_stage + warp * (STAGE_D * PAIRW);
        auto stage_row = [&](int kb) {
            if constexpr (STAGE) {
                constexpr int CHUNKS = PAIRW / 4;
                if (active && kb < nrows && lane < CHUNKS) {
                    const uint32_t * src = lane < TWORDS / 4 ? bpA + size_t(kb) * TWORDS + 4 * lane
                                                             : bpB + size_t(kb) * TWORDS + 4 * (lane - TWORDS / 4);
                    cp_async16(sb + (kb % STAGE_D) * PAIRW + 4 * lane, src);
                }
                cp_async_commit();
            }
        };
        if constexpr (STAGE) {
#pragma unroll
            for (int r = 0; r < STAGE_D - 1; ++r) stage_row(r);
        }

        int ia0[NACC], ia1[NACC], ib0[NACC], ib1[NACC];
        float fa0[M], fa1[M], fb0[M], fb1[M];
#pragma unroll
        for (int p = 0; p < NACC; ++p) { ia0[p] = 0; ia1[p] = 0; ib0[p] = 0; ib1[p] = 0; }
#pragma unroll
        for (int r = 0; r < M; ++r) { fa0[r] = 0.0f; fa1[r] = 0.0f; fb0[r] = 0.0f; fb1[r] = 0.0f; }
        for (int kb0i = 0; kb0i < (active ? nrows : 0); kb0i += (REG ? RING : 1)) {
#pragma unroll
        for (int d = 0; d < (REG ? RING : 1); ++d) {
            const int kb = kb0i + d;
            if (kb >= nrows) break;
            uint32_t wA[8], wB[8];
            if constexpr (REG) {
                const uint32_t ca = pa[d], cb_w = pb[d];
                if (kb + RING < nrows) load_row(kb + RING, pa[d], pb[d]);
                if constexpr (K2 == 4) {
                    regs2_windows(__shfl_sync(0xffffffffu, ca, x_src_a), __shfl_sync(0xffffffffu, ca, x_src_b), t0, wA);
                    regs2_windows(__shfl_sync(0xffffffffu, ca, 16 + x_src_a), __shfl_sync(0xffffffffu, ca, 16 + x_src_b), t0, wB);
                } else if constexpr (K2 == 6) {
                    regs3_windows(__shfl_sync(0xffffffffu, ca, x_src_a), __shfl_sync(0xffffffffu, ca, x_src_b), x_s2, wA);
                    regs3_windows(__shfl_sync(0xffffffffu, cb_w, x_src_a), __shfl_sync(0xffffffffu, cb_w, x_src_b), x_s2, wB);
                } else {
                    regs_half_windows<K2>(
                        __shfl_sync(0xffffffffu, ca, x_src_a),  __shfl_sync(0xffffffffu, ca, x_src_b),  x_s2,
                        __shfl_sync(0xffffffffu, ca, x_src_a1), __shfl_sync(0xffffffffu, ca, x_src_b1), x_s1, wA);
                    regs_half_windows<K2>(
                        __shfl_sync(0xffffffffu, cb_w, x_src_a),  __shfl_sync(0xffffffffu, cb_w, x_src_b),  x_s2,
                        __shfl_sync(0xffffffffu, cb_w, x_src_a1), __shfl_sync(0xffffffffu, cb_w, x_src_b1), x_s1, wB);
                }
            } else if constexpr (STAGE) {
                cp_async_wait<STAGE_D - 2>();
                __syncwarp();
                stage_row(kb + STAGE_D - 1);
                const uint32_t * rowp = sb + (kb % STAGE_D) * PAIRW;
                ext8w_hb<K2>(rowp, t0, wA[0], wA[1], wA[2], wA[3], wA[4], wA[5], wA[6], wA[7]);
                ext8w_hb<K2>(rowp + TWORDS, t0, wB[0], wB[1], wB[2], wB[3], wB[4], wB[5], wB[6], wB[7]);
            } else if constexpr (REGW) {
                const uint2 ca = qa0, cb_w = qb0;
                qa0 = qa1; qb0 = qb1;
                if (kb + 2 < nrows) load_row2(kb + 2, qa1, qb1);
                regsw_windows<K2 / 2>(ca, t0, wA);
                regsw_windows<K2 / 2>(cb_w, t0, wB);
            } else {
                ext8w_hb<K2>(bpA + size_t(kb) * TWORDS, t0, wA[0], wA[1], wA[2], wA[3], wA[4], wA[5], wA[6], wA[7]);
                ext8w_hb<K2>(bpB + size_t(kb) * TWORDS, t0, wB[0], wB[1], wB[2], wB[3], wB[4], wB[5], wB[6], wB[7]);
            }
            if constexpr (!INT8) {
#pragma unroll
                for (int r = 0; r < M; ++r) {
                    const half * xr = sh_xh + size_t(r) * nrows_max * 16 + (kb << 4) + c2;
                    const half2 x01 = *reinterpret_cast<const half2 *>(xr);
                    const half2 x89 = *reinterpret_cast<const half2 *>(xr + 8);
                    fa0[r] += dot2(exl3_gemv::exl3_decode_pair<cb>(wA[0], wA[1]), x01) + dot2(exl3_gemv::exl3_decode_pair<cb>(wA[2], wA[3]), x89);
                    fa1[r] += dot2(exl3_gemv::exl3_decode_pair<cb>(wA[4], wA[5]), x01) + dot2(exl3_gemv::exl3_decode_pair<cb>(wA[6], wA[7]), x89);
                    fb0[r] += dot2(exl3_gemv::exl3_decode_pair<cb>(wB[0], wB[1]), x01) + dot2(exl3_gemv::exl3_decode_pair<cb>(wB[2], wB[3]), x89);
                    fb1[r] += dot2(exl3_gemv::exl3_decode_pair<cb>(wB[4], wB[5]), x01) + dot2(exl3_gemv::exl3_decode_pair<cb>(wB[6], wB[7]), x89);
                }
                continue;
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) { wA[j] *= 0x83DCD12Du; wB[j] *= 0x83DCD12Du; }
            const uint32_t * as_kb = sh_as + (kb << 4);
#pragma unroll
            for (int p = 0; p < NACC; ++p) {
                const uint32_t * as = as_kb + p * nrows_max * 16;
                const uint2 as01 = *reinterpret_cast<const uint2 *>(as + c2);
                const uint2 as89 = *reinterpret_cast<const uint2 *>(as + c2 + 8);
                int a0 = ia0[p], a1 = ia1[p], b0 = ib0[p], b1 = ib1[p];
                a0 = dp4a_us(wA[0], as01.x, a0); a0 = dp4a_us(wA[1], as01.y, a0); a0 = dp4a_us(wA[2], as89.x, a0); a0 = dp4a_us(wA[3], as89.y, a0);
                a1 = dp4a_us(wA[4], as01.x, a1); a1 = dp4a_us(wA[5], as01.y, a1); a1 = dp4a_us(wA[6], as89.x, a1); a1 = dp4a_us(wA[7], as89.y, a1);
                b0 = dp4a_us(wB[0], as01.x, b0); b0 = dp4a_us(wB[1], as01.y, b0); b0 = dp4a_us(wB[2], as89.x, b0); b0 = dp4a_us(wB[3], as89.y, b0);
                b1 = dp4a_us(wB[4], as01.x, b1); b1 = dp4a_us(wB[5], as01.y, b1); b1 = dp4a_us(wB[6], as89.x, b1); b1 = dp4a_us(wB[7], as89.y, b1);
                ia0[p] = a0; ia1[p] = a1; ib0[p] = b0; ib1[p] = b1;
            }
        }
        }
#pragma unroll
        for (int p = 0; p < NACC; ++p) {
            ia0[p] += __shfl_xor_sync(0xffffffffu, ia0[p], 1); ia0[p] += __shfl_xor_sync(0xffffffffu, ia0[p], 2);
            ia1[p] += __shfl_xor_sync(0xffffffffu, ia1[p], 1); ia1[p] += __shfl_xor_sync(0xffffffffu, ia1[p], 2);
            ib0[p] += __shfl_xor_sync(0xffffffffu, ib0[p], 1); ib0[p] += __shfl_xor_sync(0xffffffffu, ib0[p], 2);
            ib1[p] += __shfl_xor_sync(0xffffffffu, ib1[p], 1); ib1[p] += __shfl_xor_sync(0xffffffffu, ib1[p], 2);
        }
#pragma unroll
        for (int r = 0; r < M; ++r) {
            fa0[r] += __shfl_xor_sync(0xffffffffu, fa0[r], 1); fa0[r] += __shfl_xor_sync(0xffffffffu, fa0[r], 2);
            fa1[r] += __shfl_xor_sync(0xffffffffu, fa1[r], 1); fa1[r] += __shfl_xor_sync(0xffffffffu, fa1[r], 2);
            fb0[r] += __shfl_xor_sync(0xffffffffu, fb0[r], 1); fb0[r] += __shfl_xor_sync(0xffffffffu, fb0[r], 2);
            fb1[r] += __shfl_xor_sync(0xffffffffu, fb1[r], 1); fb1[r] += __shfl_xor_sync(0xffffffffu, fb1[r], 2);
        }
        if (active && !(lane & 3)) {
            const int cA = ntA * 16 + (lane >> 2);
            const int cB = cA + 16;
#pragma unroll
            for (int r = 0; r < M; ++r) {
                const int p0 = RESID ? 2 * r : r;
                auto fold = [&](int a, int p) { return sh_q[p] * (k_inv * float(a) + cbias * float(sh_s[p])); };
                float oa0, oa1, ob0, ob1;
                if constexpr (INT8) {
                    oa0 = fold(ia0[p0], p0); oa1 = fold(ia1[p0], p0); ob0 = fold(ib0[p0], p0); ob1 = fold(ib1[p0], p0);
                    if constexpr (RESID) {
                        oa0 += fold(ia0[p0 + 1], p0 + 1); oa1 += fold(ia1[p0 + 1], p0 + 1);
                        ob0 += fold(ib0[p0 + 1], p0 + 1); ob1 += fold(ib1[p0 + 1], p0 + 1);
                    }
                } else {
                    oa0 = fa0[r]; oa1 = fa1[r]; ob0 = fb0[r]; ob1 = fb1[r];
                }
                float * part = partials + (size_t(blockIdx.y) * M + r) * n;
                part[cA] = oa0; part[cA + 8] = oa1;
                part[cB] = ob0; part[cB + 8] = ob1;
            }
        }
    }
}

// cb == 2 (mul1): int8 activations, dp4a; other codebooks: F16 activations, decoded weights, fp32 FMA.
// Independent second projection for a paired dense launch. Each projection keeps
// its own input signs, scales, K-slices and ordered partial reduction.
struct bundle_args {
    const uint8_t * weights;
    const half * suh;
    const half * svh;
    float * output;
    float * partials;
    int * counters;
    int n, nrows, ksplit, first_blocks, second_blocks;
};

constexpr int EXL3_MULTI_MAX = 6;

// N-way single-token dense projection bundle with independent input vectors and optional trailing sigmoid on last slot.
struct multi_args {
    const uint8_t * weights[EXL3_MULTI_MAX];
    const float   * x[EXL3_MULTI_MAX];
    const half    * suh[EXL3_MULTI_MAX];
    const half    * svh[EXL3_MULTI_MAX];
    float         * output[EXL3_MULTI_MAX];
    float         * partials[EXL3_MULTI_MAX];
    int           * counters[EXL3_MULTI_MAX];
    int             k[EXL3_MULTI_MAX];
    int             n[EXL3_MULTI_MAX];
    int             nrows[EXL3_MULTI_MAX];
    int             ksplit[EXL3_MULTI_MAX];
    int             block_end[EXL3_MULTI_MAX];
    float           relu_clamp[EXL3_MULTI_MAX];
    uint8_t         bits[EXL3_MULTI_MAX];
    int             n_proj;
    bool            sigmoid_last;
};

// Clamped SwiGLU or elementwise MUL applied while loading the input: x holds the gate/a, up holds up/b.
// add (optional): [M][n] rows added to the output; y may alias it.
// sc (optional): fused T==1 static short_conv (+ optional residual ADD) epilogue when sc.dst != nullptr.
struct glu_args {
    const float * up;
    float limit;
    const float * add;
    bool mul_in;
    ggml_cuda_mmvf_short_conv_epilogue sc;
};

template <int bits, int cb, int M, bool RESID, bool GROUPED, bool BUNDLE = false, input_mode INPUT = input_mode::inline_quantize, bool GLU = false, bool MULTI = false>
__global__ void __launch_bounds__(THREADS) gemv_int8_kernel(const uint8_t * B,
        const float * x, const half * suh, const half * svh, float * y,
        float * partials, int * counters, int k, int n, int nrows_max, grouped_args ga, bundle_args bundle = {}, uint8_t * prepared = nullptr,
        glu_args glu = {}, multi_args multi = {}) {
    static_assert(!GLU || (INPUT == input_mode::inline_quantize && !GROUPED && !BUNDLE && !MULTI));
    static_assert(!MULTI || (M == 1 && INPUT == input_mode::inline_quantize && !GROUPED && !BUNDLE && !GLU));
    ggml_cuda_pdl_lc();
    int column_block = blockIdx.x, k_block = blockIdx.y, k_blocks = gridDim.y;
    bool apply_sigmoid = false;
    if constexpr (MULTI) {
        const int flat = blockIdx.x;
        int index = flat;
        // Compile-time constant slot indexing keeps multi_args in CONSTANT[0] (zero local stack spills).
        if (flat < multi.block_end[0]) {
            B = multi.weights[0]; x = multi.x[0]; suh = multi.suh[0]; svh = multi.svh[0];
            y = multi.output[0]; partials = multi.partials[0]; counters = multi.counters[0];
            n = multi.n[0]; nrows_max = multi.nrows[0]; k_blocks = multi.ksplit[0];
            apply_sigmoid = multi.sigmoid_last && (multi.n_proj == 1);
        } else if (flat < multi.block_end[1]) {
            index = flat - multi.block_end[0];
            B = multi.weights[1]; x = multi.x[1]; suh = multi.suh[1]; svh = multi.svh[1];
            y = multi.output[1]; partials = multi.partials[1]; counters = multi.counters[1];
            n = multi.n[1]; nrows_max = multi.nrows[1]; k_blocks = multi.ksplit[1];
            apply_sigmoid = multi.sigmoid_last && (multi.n_proj == 2);
        } else if (flat < multi.block_end[2]) {
            index = flat - multi.block_end[1];
            B = multi.weights[2]; x = multi.x[2]; suh = multi.suh[2]; svh = multi.svh[2];
            y = multi.output[2]; partials = multi.partials[2]; counters = multi.counters[2];
            n = multi.n[2]; nrows_max = multi.nrows[2]; k_blocks = multi.ksplit[2];
            apply_sigmoid = multi.sigmoid_last && (multi.n_proj == 3);
        } else if (flat < multi.block_end[3]) {
            index = flat - multi.block_end[2];
            B = multi.weights[3]; x = multi.x[3]; suh = multi.suh[3]; svh = multi.svh[3];
            y = multi.output[3]; partials = multi.partials[3]; counters = multi.counters[3];
            n = multi.n[3]; nrows_max = multi.nrows[3]; k_blocks = multi.ksplit[3];
            apply_sigmoid = multi.sigmoid_last && (multi.n_proj == 4);
        } else if (flat < multi.block_end[4]) {
            index = flat - multi.block_end[3];
            B = multi.weights[4]; x = multi.x[4]; suh = multi.suh[4]; svh = multi.svh[4];
            y = multi.output[4]; partials = multi.partials[4]; counters = multi.counters[4];
            n = multi.n[4]; nrows_max = multi.nrows[4]; k_blocks = multi.ksplit[4];
            apply_sigmoid = multi.sigmoid_last && (multi.n_proj == 5);
        } else {
            index = flat - multi.block_end[4];
            B = multi.weights[5]; x = multi.x[5]; suh = multi.suh[5]; svh = multi.svh[5];
            y = multi.output[5]; partials = multi.partials[5]; counters = multi.counters[5];
            n = multi.n[5]; nrows_max = multi.nrows[5]; k_blocks = multi.ksplit[5];
            apply_sigmoid = multi.sigmoid_last && (multi.n_proj == 6);
        }
        const int columns = (n + COLS - 1) / COLS;
        column_block = index % columns;
        k_block = index / columns;
    } else if constexpr (BUNDLE) {
        static_assert(!GROUPED);
        // Alternate independent projection blocks; append any unmatched tail.
        const int paired = min(bundle.first_blocks, bundle.second_blocks);
        const int flat = blockIdx.x;
        const bool second = flat < 2 * paired ? (flat & 1) : bundle.second_blocks > bundle.first_blocks;
        const int index = flat < 2 * paired ? flat / 2 : flat - paired;
        if (second) {
            B = bundle.weights; suh = bundle.suh; svh = bundle.svh;
            y = bundle.output; partials = bundle.partials; counters = bundle.counters;
            n = bundle.n; nrows_max = bundle.nrows; k_blocks = bundle.ksplit;
        } else {
            k_blocks = bundle.first_blocks / ((n + COLS - 1) / COLS);
        }
        const int columns = (n + COLS - 1) / COLS;
        column_block = index % columns;
        k_block = index / columns;
    }
    // Visit adjacent K slices first for dense single-row SM86 decode. Keep the
    // same slice boundaries/scales and ordered reduction; only CTA order changes.
#if !defined(GGML_USE_HIP) && __CUDA_ARCH__ == 860
    if constexpr (M == 1 && !GROUPED && !BUNDLE && !MULTI) {
        const int linear_block = blockIdx.y * gridDim.x + blockIdx.x;
        column_block = linear_block / gridDim.y;
        k_block = linear_block % gridDim.y;
    }
#endif
    constexpr int TWORDS = 8 * bits;
    constexpr bool WIDE = bits == 4;   // uint2-per-lane block pair; other K use pointer extraction
    constexpr bool INT8 = cb == 2;
    static_assert(INT8 || !RESID, "residual pass is an int8-mode feature");
    constexpr int NACC = (RESID ? 2 : 1) * M;
#if defined(GGML_USE_HIP) && defined(RDNA4)
    // Measured dense mul1 crossover: retain vector dots for one/two rows.
    // Other row counts/precisions and grouped MoE retain their existing executor.
    constexpr bool WMMA = INT8 && !GROUPED && bits >= 2 && bits <= 4 && (M == 3 || M == 4 || M == 8);
#elif !defined(GGML_USE_HIP) && __CUDA_ARCH__ == 750
    // Turing uses four smaller integer MMAs. Keep vector dots for the
    // unmeasured formats/rows and for small plain-int8 verification batches.
    constexpr bool WMMA = INT8 && !GROUPED && bits == 4 && (M == 8 || (RESID && M == 4));
#elif !defined(GGML_USE_HIP) && __CUDA_ARCH__ == 860
    // SM86: matrix cores help dense verify batches; plain K4 M3 favors vector dots.
    // K6 residual batches cover the vocabulary head without dropping its correction.
    constexpr bool WMMA = sm86_matrix_shape(bits, cb, M, RESID, GROUPED);
#else
    constexpr bool WMMA = false;
#endif
    if constexpr (GROUPED) {
        ggml_cuda_pdl_sync();
        // this block's (token, expert slot) pair selects the expert's weights, scales and rows
        const int pair = blockIdx.z;
        const int t = pair / ga.n_expert_used, e = pair - t * ga.n_expert_used;
        // without an id list, slot e is plane e
        int expert = ga.ids ? ga.ids[size_t(t) * ga.ids_nb1 + e] - ga.id_lo : e;
        if (ga.n_local != 0 && expert >= ga.n_local) expert = -1;
        if (ga.route_log && blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) {
            ga.route_log[1 + pair] = expert;
            if (pair == 0) ga.route_log[0] = gridDim.z;
        }
        // Negative expert IDs (masked / expert-parallel foreign slots) must produce exact 0.0f
        // even on non-windowed executions with uninitialized scratch output storage.
        if (expert < 0) {
            if (k_block == 0) {
                float * yp = y + size_t(pair) * n;
                const int col0 = column_block * COLS;
                for (int c = threadIdx.x; c < COLS; c += THREADS) {
                    if (col0 + c < n) {
                        yp[col0 + c] = 0.0f;
                    }
                }
            }
            return;
        }
        B = ga.table ? static_cast<const uint8_t *>(ga.table[expert]) : B + size_t(expert) * ga.expert_stride;
        // a host-computed expert (moe-cpu-share): the weighted reduction reads its rows from the host
        if (!B) return;
        svh += size_t(expert) * n;
        suh += size_t(expert) * k;
        x   += size_t(t) * ga.x_nb2 + (ga.ne11 == 1 ? 0 : size_t(e % ga.ne11) * ga.x_nb1);
        y   += size_t(pair) * n;
        partials += size_t(pair) * k_blocks * M * n;
        counters += size_t(pair) * gridDim.x;
    }
#if !defined(GGML_USE_HIP) && __CUDA_ARCH__ == 860
    constexpr bool COMPACT = WMMA && M >= 3 && M <= 8;
#else
    constexpr bool COMPACT = false;
#endif
    extern __shared__ uint32_t sh_as[];
    half * sh_xh = reinterpret_cast<half *>(reinterpret_cast<uint8_t *>(sh_as) + size_t(NACC) * nrows_max * 16 * (COMPACT ? 1 : 4));
    uint32_t * sh_stage = reinterpret_cast<uint32_t *>(sh_xh +
            (INPUT == input_mode::consume ? 0 : size_t(M) * nrows_max * 16));
    __shared__ float sh_y[M][COLS];
    __shared__ float sh_redf[THREADS / 32][M];
    __shared__ int   sh_redi[THREADS / 32][NACC];
    __shared__ float sh_q[NACC];
    __shared__ int   sh_s[NACC];
    __shared__ int   sh_last;

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, lq = lane & 15;
    const int kslices = k / 16;
    const int kb0   = k_block * nrows_max;
    const int nrows = min(nrows_max, kslices - kb0);
    const int kn    = nrows * 16;
    constexpr int HEADER_BYTES = 2 * NACC * sizeof(uint32_t);
    if constexpr (INPUT != input_mode::inline_quantize) {
        static_assert(M >= 3 && M <= 8 && bits == 6 && RESID && !GROUPED && !BUNDLE);
        prepared += size_t(k_block) * (HEADER_BYTES + NACC * nrows_max * 16);
    }
    const uint32_t * B32 = reinterpret_cast<const uint32_t *>(B);
    const int n_tiles = n / 16;
#if !defined(GGML_USE_HIP)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    constexpr bool PREFETCH_K8 = (bits == 8);
#else
    constexpr bool PREFETCH_K8 = false;
#endif
    // Start the weight stream into L2 before the input transform: each warp owns two
    // tiles whose k range is contiguous (128 B per K4 slice), one line per half-warp lane.
    // Measured on dense single-row decode only; MoE/bundle fills would evict each other.
    if constexpr ((WIDE || PREFETCH_K8) && !WMMA && M == 1 && !GROUPED && !BUNDLE) {
        const int nt = column_block * 16 + warp * 2 + (lane >> 4);
        if (nt < n_tiles) {
            const uint32_t * tile = B32 + (size_t(nt) * kslices + kb0) * TWORDS;
            for (int kb = lq; kb < nrows; kb += 16) {
                asm volatile("prefetch.global.L2 [%0];" :: "l"(tile + size_t(kb) * TWORDS));
            }
        }
    }
#endif
    if constexpr (!GROUPED) {
        ggml_cuda_pdl_sync();
    }

    // input transform of this block's own k range (128-aligned: nrows % 8 == 0): xh = had128(x * suh) / sqrt(128),
    // F16 in smem, with the per-slice max |xh| per row
    if constexpr (INPUT != input_mode::consume) {
        float amax[M];
#pragma unroll
        for (int r = 0; r < M; ++r) amax[r] = 0.0f;
        for (int b = warp; b < (kn / 128) * M; b += THREADS / 32) {
            const int r   = b / (kn / 128);
            const int col = kb0 * 16 + (b - r * (kn / 128)) * 128 + lane * 4;
            float4 xv = *reinterpret_cast<const float4 *>(x + size_t(r) * k + col);
            if constexpr (GLU) {
                const float4 uv = *reinterpret_cast<const float4 *>(glu.up + size_t(r) * k + col);
                if (glu.mul_in) {
                    xv.x *= uv.x;
                    xv.y *= uv.y;
                    xv.z *= uv.z;
                    xv.w *= uv.w;
                } else {
                    xv.x = ggml_cuda_op_swiglu_clamp_single(xv.x, uv.x, glu.limit);
                    xv.y = ggml_cuda_op_swiglu_clamp_single(xv.y, uv.y, glu.limit);
                    xv.z = ggml_cuda_op_swiglu_clamp_single(xv.z, uv.z, glu.limit);
                    xv.w = ggml_cuda_op_swiglu_clamp_single(xv.w, uv.w, glu.limit);
                }
            }
            const half2 s01 = *reinterpret_cast<const half2 *>(suh + col);
            const half2 s23 = *reinterpret_cast<const half2 *>(suh + col + 2);
            float v0 = xv.x * __low2float(s01);
            float v1 = xv.y * __high2float(s01);
            float v2 = xv.z * __low2float(s23);
            float v3 = xv.w * __high2float(s23);
            exl3_had::had128(v0, v1, v2, v3, lane);
            const half2 h01 = __floats2half2_rn(v0 * exl3_had::SCALE, v1 * exl3_had::SCALE);
            const half2 h23 = __floats2half2_rn(v2 * exl3_had::SCALE, v3 * exl3_had::SCALE);
            half * dst = sh_xh + size_t(r) * nrows_max * 16 + (col - kb0 * 16);
            *reinterpret_cast<half2 *>(dst)     = h01;
            *reinterpret_cast<half2 *>(dst + 2) = h23;
            amax[r] = fmaxf(amax[r], fmaxf(fmaxf(fabsf(__low2float(h01)), fabsf(__high2float(h01))),
                                           fmaxf(fabsf(__low2float(h23)), fabsf(__high2float(h23)))));
        }
#pragma unroll
        for (int r = 0; r < M; ++r) {
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax[r] = fmaxf(amax[r], __shfl_xor_sync(0xffffffffu, amax[r], o));
            if (lane == 0) sh_redf[warp][r] = amax[r];
        }
        __syncthreads();
        if (threadIdx.x < NACC) {
            const int r = RESID ? threadIdx.x >> 1 : threadIdx.x;
            float mx = 0.0f;
            for (int w = 0; w < THREADS / 32; ++w) mx = fmaxf(mx, sh_redf[w][r]);
            const float q = fmaxf(mx, 1e-30f) / 127.0f;
            sh_q[threadIdx.x] = (RESID && (threadIdx.x & 1)) ? q / 254.0f : q;
        }
        __syncthreads();
    }
    auto splat_index = [&](int p, int i) {
#if !defined(GGML_USE_HIP) && __CUDA_ARCH__ == 860
        // Spread MMA activation planes across banks without padding the allocation.
        if constexpr (WMMA) i ^= (p & 7) * 4;
#endif
        return p * nrows_max * 16 + i;
    };
    auto store_splat = [&](int p, int i, int v) {
        if constexpr (COMPACT) reinterpret_cast<uint8_t *>(sh_as)[splat_index(p, i)] = uint8_t(int8_t(v));
        else sh_as[splat_index(p, i)] = uint32_t(uint8_t(int8_t(v))) * 0x01010101u;
    };
    auto load_splat = [&](int p, int i) {
        if constexpr (COMPACT) return uint32_t(reinterpret_cast<uint8_t *>(sh_as)[splat_index(p, i)]) * 0x01010101u;
        else return sh_as[splat_index(p, i)];
    };
    // quantize inline while staging the splats; exact int sums per plane
    if constexpr (INT8 && INPUT != input_mode::consume) {
        int sum[NACC];
#pragma unroll
        for (int p = 0; p < NACC; ++p) sum[p] = 0;
        for (int i = threadIdx.x; i < kn; i += THREADS) {
#pragma unroll
            for (int r = 0; r < M; ++r) {
                const int p0 = RESID ? 2 * r : r;
                const float a  = __half2float(sh_xh[size_t(r) * nrows_max * 16 + i]);
                const float q  = sh_q[p0];
                int v = __float2int_rn(a / q);
                v = max(-127, min(127, v));
                store_splat(p0, i, v);
                sum[p0] += v;
                if constexpr (RESID) {
                    const float rr = a - q * float(v);
                    int v2 = __float2int_rn(rr / sh_q[p0 + 1]);
                    v2 = max(-127, min(127, v2));
                    store_splat(p0 + 1, i, v2);
                    sum[p0 + 1] += v2;
                }
            }
        }
#pragma unroll
        for (int p = 0; p < NACC; ++p) {
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum[p] += __shfl_xor_sync(0xffffffffu, sum[p], o);
            if (lane == 0) sh_redi[warp][p] = sum[p];
        }
        __syncthreads();
        if (threadIdx.x < NACC) {
            int t = 0;
            for (int w = 0; w < THREADS / 32; ++w) t += sh_redi[w][threadIdx.x];
            sh_s[threadIdx.x] = t;
        }
        __syncthreads();
    }

    if constexpr (INPUT == input_mode::prepare) {
        for (int i = threadIdx.x; i < NACC * nrows_max * 4; i += THREADS) {
            reinterpret_cast<uint32_t *>(prepared + HEADER_BYTES)[i] = i % (nrows_max * 4) < kn / 4 ? sh_as[i] : 0;
        }
        if (threadIdx.x < NACC) {
            reinterpret_cast<uint32_t *>(prepared)[threadIdx.x] = __float_as_uint(sh_q[threadIdx.x]);
            reinterpret_cast<uint32_t *>(prepared)[NACC + threadIdx.x] = uint32_t(sh_s[threadIdx.x]);
        }
        return;
    }
    if constexpr (INPUT == input_mode::consume) {
        for (int i = threadIdx.x; i < NACC * nrows_max * 4; i += THREADS) {
            sh_as[i] = reinterpret_cast<const uint32_t *>(prepared + HEADER_BYTES)[i];
        }
        if (threadIdx.x < NACC) {
            sh_q[threadIdx.x] = __uint_as_float(reinterpret_cast<uint32_t *>(prepared)[threadIdx.x]);
            sh_s[threadIdx.x] = int(reinterpret_cast<uint32_t *>(prepared)[NACC + threadIdx.x]);
        }
        __syncthreads();
    }

    const float k_inv = __half2float(__ushort_as_half(0x1eee));
    const float bias  = __half2float(__ushort_as_half(0xc931));
    const float cbias = 1024.0f * k_inv + bias;

    if constexpr (WMMA) {
        static_assert(bits >= 2 && bits <= 6 && NACC <= 16);
        const int nt = column_block * 16 + warp * 2;
#if defined(GGML_USE_HIP) && defined(RDNA4)
        using i2 = int __attribute__((ext_vector_type(2)));
        using i8 = int __attribute__((ext_vector_type(8)));
        i8 acc[2] = {};
#elif !defined(GGML_USE_HIP) && (__CUDA_ARCH__ == 860 || __CUDA_ARCH__ == 750)
        constexpr int PLANES = (NACC + 7) / 8;
        int acc[2][PLANES][4] = {};
#endif
        // Each lane loads one packed word per tile (two for K6). Prefetch four K tiles, then
        // shuffle word pairs and extract nearby windows together for the matrix core.
        constexpr int RING = 4;
#if !defined(GGML_USE_HIP) && __CUDA_ARCH__ == 860
        constexpr bool WSTAGE = bits == 6 && M >= 3 && M <= 8;
#else
        constexpr bool WSTAGE = false;
#endif
        constexpr int PAIRW = 2 * TWORDS;
        uint32_t * warp_stage = sh_stage + warp * HEAD_STAGE_D * PAIRW;
        auto stage_weights = [&](int kb) {
            if constexpr (WSTAGE) {
                const int tile = lane / (TWORDS / 4);
                if (lane < PAIRW / 4 && kb < nrows && nt + tile < n_tiles) {
                    const auto * src = B32 + (size_t(nt + tile) * kslices + kb0 + kb) * TWORDS + (lane % (TWORDS / 4)) * 4;
                    cp_async16(warp_stage + (kb % HEAD_STAGE_D) * PAIRW + lane * 4, src);
                }
                cp_async_commit();
            }
        };
        if constexpr (WSTAGE) {
#pragma unroll
            for (int i = 0; i < HEAD_STAGE_D - 1; ++i) stage_weights(i);
        }
        uint32_t words[2][RING] = {};
        uint32_t words_hi[2][RING] = {};
        auto load_word = [&](int tile, int kb, int extra = 0) {
            return nt + tile < n_tiles && lane + extra < TWORDS && kb < nrows
                ? exl3::load_streaming(B32 + (size_t(nt + tile) * kslices + kb0 + kb) * TWORDS + lane + extra) : 0u;
        };
#pragma unroll
        for (int tile = 0; tile < 2; ++tile) {
#pragma unroll
            for (int d = 0; d < RING; ++d) {
                if constexpr (!WSTAGE) {
                    words[tile][d] = load_word(tile, d);
                    if constexpr (bits > 4) words_hi[tile][d] = load_word(tile, d, 32);
                }
            }
        }
        for (int base = 0; base < nrows; base += RING) {
#pragma unroll
            for (int drow = 0; drow < RING; ++drow) {
                const int kb = base + drow;
                if (kb >= nrows) break;
                if constexpr (WSTAGE) {
                    cp_async_wait<HEAD_STAGE_D - 2>();
                    __syncwarp();
                    stage_weights(kb + HEAD_STAGE_D - 1);
                }
#if defined(GGML_USE_HIP) && defined(RDNA4)
                i2 decoded[2][4];
#pragma unroll
                for (int tile = 0; tile < 2; ++tile) {
                    const uint32_t current = words[tile][drow];
                    words[tile][drow] = load_word(tile, kb + RING);
#pragma unroll
                    for (int g = 0; g < 2; ++g) {
                        // RDNA4 fragment: four consecutive trellis windows per group.
                        const int t = (lq % 8) * 32 + (lane / 16) * 8 + (lq / 8) * 4 + g * 16;
                        const int end = (t + 257 + 3) * bits;
                        const int first = (end - 3 * bits - 16) / 32, last = (end - 1) / 32;
                        const uint32_t lo = __shfl_sync(0xffffffffu, current, last % TWORDS);
                        const uint32_t hi = __shfl_sync(0xffffffffu, current, first % TWORDS);
#pragma unroll
                        for (int s = 0; s < 4; ++s) {
                            const uint32_t w = exl3::fshift(lo, hi, (last + 1) * 32 - end + (3 - s) * bits) & 65535u;
                            decoded[tile][g + 2 * (s / 2)][s & 1] = int(w * 0x83DCD12Du);
                        }
                    }
                }
#pragma unroll
                for (int j0 = 0; j0 < 16; j0 += 4) {
                    i2 b;
#pragma unroll
                    for (int l = 0; l < 2; ++l) {
                        const int j = j0 + 2 * (lane / 16) + l;
                        b[l] = lq < NACC ? int(sh_as[lq * nrows_max * 16 + kb * 16 + j]) : 0;
                    }
#pragma unroll
                    for (int tile = 0; tile < 2; ++tile) {
                        const i2 a = decoded[tile][j0 / 4];
                        // Unsigned product bytes times signed activation splats:
                        // the same integer dot as dp4a_us, including residual planes.
                        acc[tile] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(false, a, true, b, acc[tile], false);
                    }
                }
#elif !defined(GGML_USE_HIP) && (__CUDA_ARCH__ == 860 || __CUDA_ARCH__ == 750)
                uint32_t current[2];
                uint32_t current_hi[2] = {};
                uint32_t operands[2][PLANES][2];
#pragma unroll
                for (int half = 0; half < 2; ++half) {
#pragma unroll
                    for (int plane = 0; plane < PLANES; ++plane) {
                        const int p = plane * 8 + lane / 4;
                        const int j = half * 8 + lane % 4;
                        if constexpr (M <= 8) {
                            operands[half][plane][0] = p < NACC ? load_splat(p, kb * 16 + j) : 0;
                            operands[half][plane][1] = p < NACC ? load_splat(p, kb * 16 + j + 4) : 0;
                        }
                    }
                }
#pragma unroll
                for (int tile = 0; tile < 2; ++tile) {
                    if constexpr (!WSTAGE) {
                        current[tile] = words[tile][drow];
                        words[tile][drow] = load_word(tile, kb + RING);
                        if constexpr (bits > 4) {
                            current_hi[tile] = words_hi[tile][drow];
                            words_hi[tile][drow] = load_word(tile, kb + RING, 32);
                        }
                    }
                }
#pragma unroll
                for (int tile = 0; tile < 2; ++tile) {
                    uint32_t decoded[2][4];
#pragma unroll
                    for (int g = 0; g < 2; ++g) {
                        // Ampere fragment: four stride-two windows per group.
                        const int t = (lane / 4) * 32 + ((lane % 4) / 2) * 8 + (lane & 1) + g * 16;
                        if constexpr (bits > 4) {
                            // Four stride-two K6 windows can span three packed words.
                            // Decode pairs so each funnel shift covers adjacent words.
#pragma unroll
                            for (int pair = 0; pair < 2; ++pair) {
                                const int end = (t + 257 + 4 * pair + 2) * bits;
                                const int first = (end - 2 * bits - 16) / 32, last = (end - 1) / 32;
                                const int ilo = last % TWORDS, ihi = first % TWORDS;
                                uint32_t lo, hi;
                                if constexpr (WSTAGE) {
                                    const uint32_t * row = warp_stage + (kb % HEAD_STAGE_D) * PAIRW + tile * TWORDS;
                                    lo = nt + tile < n_tiles ? row[ilo] : 0;
                                    hi = nt + tile < n_tiles ? row[ihi] : 0;
                                } else {
                                    const uint32_t lo0 = __shfl_sync(0xffffffffu, current[tile], ilo & 31);
                                    const uint32_t hi0 = __shfl_sync(0xffffffffu, current[tile], ihi & 31);
                                    const uint32_t lo1 = __shfl_sync(0xffffffffu, current_hi[tile], ilo & 31);
                                    const uint32_t hi1 = __shfl_sync(0xffffffffu, current_hi[tile], ihi & 31);
                                    lo = ilo < 32 ? lo0 : lo1; hi = ihi < 32 ? hi0 : hi1;
                                }
#pragma unroll
                                for (int s = 0; s < 2; ++s) {
                                    const uint32_t w = exl3::fshift(lo, hi, (last + 1) * 32 - end + (2 - 2 * s) * bits) & 65535u;
                                    decoded[s][2 * g + pair] = w * 0x83DCD12Du;
                                }
                            }
                        } else {
                            const int end = (t + 257 + 6) * bits;
                            const int first = (end - 6 * bits - 16) / 32, last = (end - 1) / 32;
                            const uint32_t lo = __shfl_sync(0xffffffffu, current[tile], last % TWORDS);
                            const uint32_t hi = __shfl_sync(0xffffffffu, current[tile], first % TWORDS);
#pragma unroll
                            for (int s = 0; s < 4; ++s) {
                                const uint32_t w = exl3::fshift(lo, hi, (last + 1) * 32 - end + (6 - 2 * s) * bits) & 65535u;
                                decoded[s & 1][2 * g + s / 2] = w * 0x83DCD12Du;
                            }
                        }
                    }
#pragma unroll
                    for (int j0 = 0; j0 < 16; j0 += 8) {
                        const uint32_t * a = decoded[j0 / 8];
#pragma unroll
                        for (int plane = 0; plane < PLANES; ++plane) {
                            const int p = plane * 8 + lane / 4;
                            const int j = j0 + lane % 4;
                            const uint32_t b0 = M <= 8 ? operands[j0 / 8][plane][0] : (p < NACC ? load_splat(p, kb * 16 + j) : 0);
                            const uint32_t b1 = M <= 8 ? operands[j0 / 8][plane][1] : (p < NACC ? load_splat(p, kb * 16 + j + 4) : 0);
                            int * d = acc[tile][plane];
#if __CUDA_ARCH__ == 750
                            // Same integer dot and accumulator layout as m16n8k32;
                            // Turing's native instruction covers eight rows / K16.
                            asm("mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
                                : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(b0));
                            asm("mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
                                : "+r"(d[2]), "+r"(d[3]) : "r"(a[1]), "r"(b0));
                            asm("mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
                                : "+r"(d[0]), "+r"(d[1]) : "r"(a[2]), "r"(b1));
                            asm("mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
                                : "+r"(d[2]), "+r"(d[3]) : "r"(a[3]), "r"(b1));
#else
                            asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                                : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
                        }
                    }
                }
#endif
            }
        }
        if constexpr (WSTAGE) {
            cp_async_wait<0>();
            __syncwarp();
        }
#if defined(GGML_USE_HIP) && defined(RDNA4)
#pragma unroll
        for (int tile = 0; tile < 2; ++tile) {
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                // RDNA4 accumulator layout: lane%16 is the activation plane;
                // 8*(lane/16)+l is the output column within this 16-column tile.
                int second = 0;
                if constexpr (RESID) second = __shfl_down_sync(0xffffffffu, acc[tile][l], 1);
                if (nt + tile < n_tiles && lq < NACC && (!RESID || !(lq & 1))) {
                    // Move the integer residual before folding; shuffling rounded
                    // residual floats here would change the original rounding order.
                    float v = sh_q[lq] * (k_inv * float(acc[tile][l]) + cbias * float(sh_s[lq]));
                    if constexpr (RESID) v += sh_q[lq + 1] * (k_inv * float(second) + cbias * float(sh_s[lq + 1]));
                    const int r = RESID ? lq / 2 : lq;
                    partials[(size_t(k_block) * M + r) * n + (nt + tile) * 16 + 8 * (lane / 16) + l] = v;
                }
            }
        }
#elif !defined(GGML_USE_HIP) && (__CUDA_ARCH__ == 860 || __CUDA_ARCH__ == 750)
#pragma unroll
        for (int tile = 0; tile < 2; ++tile) {
#pragma unroll
            for (int plane = 0; plane < PLANES; ++plane) {
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    // MMA C layout: adjacent registers are adjacent activation planes.
                    // In residual mode even registers own the primary/residual pair.
                    const int p = plane * 8 + (lane % 4) * 2 + l % 2;
                    const int c = lane / 4 + (l / 2) * 8;
                    if (nt + tile < n_tiles && p < NACC && (!RESID || !(l & 1))) {
                        float v = sh_q[p] * (k_inv * float(acc[tile][plane][l]) + cbias * float(sh_s[p]));
                        if constexpr (RESID) v += sh_q[p + 1] * (k_inv * float(acc[tile][plane][l + 1]) + cbias * float(sh_s[p + 1]));
                        const int r = RESID ? p / 2 : p;
                        partials[(size_t(k_block) * M + r) * n + (nt + tile) * 16 + c] = v;
                    }
                }
            }
        }
#endif
    } else if constexpr (WIDE) {
        const int nt = column_block * 16 + warp * 2 + (lane >> 4);
        const bool active = nt < n_tiles;   // partial last block: warps beyond n idle (whole warp)
        const uint32_t * bp = B32 + (size_t(nt) * kslices + kb0) * TWORDS + 2 * lq;
        const int c2 = (lane & 1) ? 4 : 0;
        const int shfl_src = (lane & 16) | ((lane + 15) & 15);

        int acc0[NACC], acc1[NACC];
        float facc0[M], facc1[M];
#pragma unroll
        for (int p = 0; p < NACC; ++p) { acc0[p] = 0; acc1[p] = 0; }
#pragma unroll
        for (int r = 0; r < M; ++r) { facc0[r] = 0.0f; facc1[r] = 0.0f; }

        uint2 r0 = (active && nrows > 0) ? exl3::load_streaming(reinterpret_cast<const uint2 *>(bp)) : make_uint2(0, 0);
        uint2 r1 = (active && nrows > 1) ? exl3::load_streaming(reinterpret_cast<const uint2 *>(bp + TWORDS)) : make_uint2(0, 0);
        for (int kb = 0; kb < (active ? nrows : 0); ++kb) {
            uint2 r2 = make_uint2(0, 0);
            if (kb + 2 < nrows) r2 = exl3::load_streaming(reinterpret_cast<const uint2 *>(bp + size_t(kb + 2) * TWORDS));
            const uint32_t prev = __shfl_sync(0xffffffffu, r0.y, shfl_src);
            uint32_t w0, w1, w2, w3, w4, w5, w6, w7, v0, v1, v2, v3, v4, v5, v6, v7;
            extract8_4bits(prev, r0.x, w0, w1, w2, w3, w4, w5, w6, w7);   // run t = 8*(2m)
            extract8_4bits(r0.x, r0.y, v0, v1, v2, v3, v4, v5, v6, v7);   // run t = 8*(2m+1)
            if constexpr (!INT8) {
                // rows c2+{0,1,8,9} for the w run, c2+{2,3,10,11} for the v run
#pragma unroll
                for (int r = 0; r < M; ++r) {
                    const half * xr = sh_xh + size_t(r) * nrows_max * 16 + (kb << 4) + c2;
                    const half2 x01 = *reinterpret_cast<const half2 *>(xr);
                    const half2 x89 = *reinterpret_cast<const half2 *>(xr + 8);
                    const half2 x23 = *reinterpret_cast<const half2 *>(xr + 2);
                    const half2 xab = *reinterpret_cast<const half2 *>(xr + 10);
                    facc0[r] += dot2(exl3_gemv::exl3_decode_pair<cb>(w0, w1), x01) + dot2(exl3_gemv::exl3_decode_pair<cb>(w2, w3), x89)
                              + dot2(exl3_gemv::exl3_decode_pair<cb>(v0, v1), x23) + dot2(exl3_gemv::exl3_decode_pair<cb>(v2, v3), xab);
                    facc1[r] += dot2(exl3_gemv::exl3_decode_pair<cb>(w4, w5), x01) + dot2(exl3_gemv::exl3_decode_pair<cb>(w6, w7), x89)
                              + dot2(exl3_gemv::exl3_decode_pair<cb>(v4, v5), x23) + dot2(exl3_gemv::exl3_decode_pair<cb>(v6, v7), xab);
                }
                r0 = r1;
                r1 = r2;
                continue;
            }
            w0 *= 0x83DCD12Du; w1 *= 0x83DCD12Du; w2 *= 0x83DCD12Du; w3 *= 0x83DCD12Du;
            w4 *= 0x83DCD12Du; w5 *= 0x83DCD12Du; w6 *= 0x83DCD12Du; w7 *= 0x83DCD12Du;
            v0 *= 0x83DCD12Du; v1 *= 0x83DCD12Du; v2 *= 0x83DCD12Du; v3 *= 0x83DCD12Du;
            v4 *= 0x83DCD12Du; v5 *= 0x83DCD12Du; v6 *= 0x83DCD12Du; v7 *= 0x83DCD12Du;
#pragma unroll
            for (int p = 0; p < NACC; ++p) {
                const uint32_t * as = sh_as + p * nrows_max * 16 + (kb << 4);
                const uint4 as0 = *reinterpret_cast<const uint4 *>(as + c2);
                const uint4 as8 = *reinterpret_cast<const uint4 *>(as + c2 + 8);
                int i0 = acc0[p], i1 = acc1[p];
                i0 = dp4a_us(w0, as0.x, i0); i0 = dp4a_us(w1, as0.y, i0); i0 = dp4a_us(w2, as8.x, i0); i0 = dp4a_us(w3, as8.y, i0);
                i1 = dp4a_us(w4, as0.x, i1); i1 = dp4a_us(w5, as0.y, i1); i1 = dp4a_us(w6, as8.x, i1); i1 = dp4a_us(w7, as8.y, i1);
                i0 = dp4a_us(v0, as0.z, i0); i0 = dp4a_us(v1, as0.w, i0); i0 = dp4a_us(v2, as8.z, i0); i0 = dp4a_us(v3, as8.w, i0);
                i1 = dp4a_us(v4, as0.z, i1); i1 = dp4a_us(v5, as0.w, i1); i1 = dp4a_us(v6, as8.z, i1); i1 = dp4a_us(v7, as8.w, i1);
                acc0[p] = i0; acc1[p] = i1;
            }
            r0 = r1;
            r1 = r2;
        }

        // lanes l, l^1 hold the same two columns; fold the affine codebook terms with this slice's scales
#pragma unroll
        for (int p = 0; p < NACC; ++p) {
            acc0[p] += __shfl_xor_sync(0xffffffffu, acc0[p], 1);
            acc1[p] += __shfl_xor_sync(0xffffffffu, acc1[p], 1);
        }
#pragma unroll
        for (int r = 0; r < M; ++r) {
            facc0[r] += __shfl_xor_sync(0xffffffffu, facc0[r], 1);
            facc1[r] += __shfl_xor_sync(0xffffffffu, facc1[r], 1);
        }
        if (active && !(lane & 1)) {
            const int n0 = nt * 16 + (lq >> 1);
#pragma unroll
            for (int r = 0; r < M; ++r) {
                const int p0 = RESID ? 2 * r : r;
                float o0, o1;
                if constexpr (INT8) {
                    o0 = sh_q[p0] * (k_inv * float(acc0[p0]) + cbias * float(sh_s[p0]));
                    o1 = sh_q[p0] * (k_inv * float(acc1[p0]) + cbias * float(sh_s[p0]));
                    if constexpr (RESID) {
                        o0 += sh_q[p0 + 1] * (k_inv * float(acc0[p0 + 1]) + cbias * float(sh_s[p0 + 1]));
                        o1 += sh_q[p0 + 1] * (k_inv * float(acc1[p0 + 1]) + cbias * float(sh_s[p0 + 1]));
                    }
                } else {
                    o0 = facc0[r];
                    o1 = facc1[r];
                }
                float * part = partials + (size_t(k_block) * M + r) * n;
                part[n0]     = o0;
                part[n0 + 8] = o1;
            }
        }
    } else {
        // pair unit: lane = standard lane t0 = 8*lane for both tiles of the pair; four lanes share
        // each column.  K = 2/3 stream one word per lane per tile through a two-row register ring
        // and resolve the windows with lane shuffles; other K read the windows by pointer (L1).
        constexpr bool REG   = bits == 2 || bits == 3;
        constexpr bool STAGE = stage_smem(bits);         // cp.async pair rows into warp-private smem
        constexpr bool REGW  = bits >= 5 && !STAGE;      // two words per lane per tile
        const int ntA = column_block * 16 + warp * 2;
        const bool active = ntA < n_tiles;   // partial last block: idle warps skip loads and stores
        const uint32_t * bpA = B32 + (size_t(ntA) * kslices + kb0) * TWORDS;
        const uint32_t * bpB = B32 + (size_t(ntA + 1) * kslices + kb0) * TWORDS;
        const int c2 = 2 * (lane & 3);
        const int t0 = lane << 3;
        [[maybe_unused]] int x_src_a = 0, x_src_b = 0, x_s2 = 0;
        if constexpr (bits == 2) {
            const int i1 = lane >> 1;
            x_src_b = i1;
            x_src_a = (i1 + 15) & 15;
        }
        if constexpr (bits == 3) {
            const int b1 = (t0 + 257) * 3;
            const int b2 = b1 + 21;
            const int i0 = (b1 - 16) / 32;
            const int i2 = (b2 - 1) / 32;
            x_s2 = (i2 + 1) * 32 - b2;
            x_src_a = i0 % 24;
            x_src_b = i2 % 24;
        }
        // K = 2: one word per lane covers both tiles (lanes 0..15 tile A, 16..31 tile B);
        // K = 3: lanes 0..23 load word `lane` of tile A and of tile B
        auto load_row = [&](int kb, uint32_t & wa, uint32_t & wb) {
            if constexpr (bits == 2) {
                wa = exl3::load_streaming((lane < 16 ? bpA : bpB) + size_t(kb) * TWORDS + (lane & 15));
                wb = 0;
            } else if constexpr (bits == 3) {
                wa = lane < 24 ? exl3::load_streaming(bpA + size_t(kb) * TWORDS + lane) : 0u;
                wb = lane < 24 ? exl3::load_streaming(bpB + size_t(kb) * TWORDS + lane) : 0u;
            } else {
                wa = 0; wb = 0;
            }
        };
        constexpr int RING = 4;   // rows in flight per lane for the K = 2/3 unit
        [[maybe_unused]] uint32_t pa[RING], pb[RING];
        if constexpr (REG) {
#pragma unroll
            for (int d = 0; d < RING; ++d) { pa[d] = 0; pb[d] = 0; if (active && d < nrows) load_row(d, pa[d], pb[d]); }
        }
        auto load_row2 = [&](int kb, uint2 & wa, uint2 & wb) {
            if (lane < TWORDS / 2) {
                wa = exl3::load_streaming(reinterpret_cast<const uint2 *>(bpA + size_t(kb) * TWORDS + 2 * lane));
                wb = exl3::load_streaming(reinterpret_cast<const uint2 *>(bpB + size_t(kb) * TWORDS + 2 * lane));
            } else {
                wa = make_uint2(0, 0); wb = make_uint2(0, 0);
            }
        };
        [[maybe_unused]] uint2 qa0 = make_uint2(0, 0), qb0 = qa0, qa1 = qa0, qb1 = qa0;
        if constexpr (REGW) {
            if (active && nrows > 0) load_row2(0, qa0, qb0);
            if (active && nrows > 1) load_row2(1, qa1, qb1);
        }
        // smem unit: pair row = [TWORDS words tile A][TWORDS words tile B], 16-byte cp.async chunks
        constexpr int PAIRW = 2 * TWORDS;
        [[maybe_unused]] uint32_t * sb = sh_stage + warp * (STAGE_D * PAIRW);
        auto stage_row = [&](int kb) {
            if constexpr (STAGE) {
                constexpr int CHUNKS = PAIRW / 4;
                if (active && kb < nrows && lane < CHUNKS) {
                    const uint32_t * src = lane < TWORDS / 4 ? bpA + size_t(kb) * TWORDS + 4 * lane
                                                             : bpB + size_t(kb) * TWORDS + 4 * (lane - TWORDS / 4);
                    cp_async16(sb + (kb % STAGE_D) * PAIRW + 4 * lane, src);
                }
                cp_async_commit();
            }
        };
        if constexpr (STAGE) {
#pragma unroll
            for (int r = 0; r < STAGE_D - 1; ++r) stage_row(r);
        }

        int ia0[NACC], ia1[NACC], ib0[NACC], ib1[NACC];
        float fa0[M], fa1[M], fb0[M], fb1[M];
#pragma unroll
        for (int p = 0; p < NACC; ++p) { ia0[p] = 0; ia1[p] = 0; ib0[p] = 0; ib1[p] = 0; }
#pragma unroll
        for (int r = 0; r < M; ++r) { fa0[r] = 0.0f; fa1[r] = 0.0f; fb0[r] = 0.0f; fb1[r] = 0.0f; }
        for (int kb0i = 0; kb0i < (active ? nrows : 0); kb0i += (REG ? RING : 1)) {
#pragma unroll
        for (int d = 0; d < (REG ? RING : 1); ++d) {
            const int kb = kb0i + d;
            if (kb >= nrows) break;
            uint32_t wA[8], wB[8];
            if constexpr (REG) {
                const uint32_t ca = pa[d], word_b = pb[d];
                if (kb + RING < nrows) load_row(kb + RING, pa[d], pb[d]);
                if constexpr (bits == 2) {
                    regs2_windows(__shfl_sync(0xffffffffu, ca, x_src_a), __shfl_sync(0xffffffffu, ca, x_src_b), t0, wA);
                    regs2_windows(__shfl_sync(0xffffffffu, ca, 16 + x_src_a), __shfl_sync(0xffffffffu, ca, 16 + x_src_b), t0, wB);
                } else {
                    regs3_windows(__shfl_sync(0xffffffffu, ca, x_src_a), __shfl_sync(0xffffffffu, ca, x_src_b), x_s2, wA);
                    regs3_windows(__shfl_sync(0xffffffffu, word_b, x_src_a), __shfl_sync(0xffffffffu, word_b, x_src_b), x_s2, wB);
                }
            } else if constexpr (STAGE) {
                cp_async_wait<STAGE_D - 2>();
                __syncwarp();   // also orders last iteration's smem reads before the overwrite
                stage_row(kb + STAGE_D - 1);
                const uint32_t * rowp = sb + (kb % STAGE_D) * PAIRW;
                ext8w<bits>(rowp, t0, wA[0], wA[1], wA[2], wA[3], wA[4], wA[5], wA[6], wA[7]);
                ext8w<bits>(rowp + TWORDS, t0, wB[0], wB[1], wB[2], wB[3], wB[4], wB[5], wB[6], wB[7]);
            } else if constexpr (REGW) {
                const uint2 ca = qa0, word_b = qb0;
                qa0 = qa1; qb0 = qb1;
                if (kb + 2 < nrows) load_row2(kb + 2, qa1, qb1);
                regsw_windows<bits>(ca, t0, wA);
                regsw_windows<bits>(word_b, t0, wB);
            } else {
                ext8w<bits>(bpA + size_t(kb) * TWORDS, t0, wA[0], wA[1], wA[2], wA[3], wA[4], wA[5], wA[6], wA[7]);
                ext8w<bits>(bpB + size_t(kb) * TWORDS, t0, wB[0], wB[1], wB[2], wB[3], wB[4], wB[5], wB[6], wB[7]);
            }
            if constexpr (!INT8) {
                // rows c2+{0,1,8,9}: the same windows for tile A (cols cA, cA+8) and tile B
#pragma unroll
                for (int r = 0; r < M; ++r) {
                    const half * xr = sh_xh + size_t(r) * nrows_max * 16 + (kb << 4) + c2;
                    const half2 x01 = *reinterpret_cast<const half2 *>(xr);
                    const half2 x89 = *reinterpret_cast<const half2 *>(xr + 8);
                    fa0[r] += dot2(exl3_gemv::exl3_decode_pair<cb>(wA[0], wA[1]), x01) + dot2(exl3_gemv::exl3_decode_pair<cb>(wA[2], wA[3]), x89);
                    fa1[r] += dot2(exl3_gemv::exl3_decode_pair<cb>(wA[4], wA[5]), x01) + dot2(exl3_gemv::exl3_decode_pair<cb>(wA[6], wA[7]), x89);
                    fb0[r] += dot2(exl3_gemv::exl3_decode_pair<cb>(wB[0], wB[1]), x01) + dot2(exl3_gemv::exl3_decode_pair<cb>(wB[2], wB[3]), x89);
                    fb1[r] += dot2(exl3_gemv::exl3_decode_pair<cb>(wB[4], wB[5]), x01) + dot2(exl3_gemv::exl3_decode_pair<cb>(wB[6], wB[7]), x89);
                }
                continue;
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) { wA[j] *= 0x83DCD12Du; wB[j] *= 0x83DCD12Du; }
            const uint32_t * as_kb = sh_as + (kb << 4);
#pragma unroll
            for (int p = 0; p < NACC; ++p) {
                const uint32_t * as = as_kb + p * nrows_max * 16;
                const uint2 as01 = *reinterpret_cast<const uint2 *>(as + c2);
                const uint2 as89 = *reinterpret_cast<const uint2 *>(as + c2 + 8);
                int a0 = ia0[p], a1 = ia1[p], b0 = ib0[p], b1 = ib1[p];
                a0 = dp4a_us(wA[0], as01.x, a0); a0 = dp4a_us(wA[1], as01.y, a0); a0 = dp4a_us(wA[2], as89.x, a0); a0 = dp4a_us(wA[3], as89.y, a0);
                a1 = dp4a_us(wA[4], as01.x, a1); a1 = dp4a_us(wA[5], as01.y, a1); a1 = dp4a_us(wA[6], as89.x, a1); a1 = dp4a_us(wA[7], as89.y, a1);
                b0 = dp4a_us(wB[0], as01.x, b0); b0 = dp4a_us(wB[1], as01.y, b0); b0 = dp4a_us(wB[2], as89.x, b0); b0 = dp4a_us(wB[3], as89.y, b0);
                b1 = dp4a_us(wB[4], as01.x, b1); b1 = dp4a_us(wB[5], as01.y, b1); b1 = dp4a_us(wB[6], as89.x, b1); b1 = dp4a_us(wB[7], as89.y, b1);
                ia0[p] = a0; ia1[p] = a1; ib0[p] = b0; ib1[p] = b1;
            }
        }
        }
        // lanes with equal lane/4 share the same columns (col lane/4 and +8 of each tile)
#pragma unroll
        for (int p = 0; p < NACC; ++p) {
            ia0[p] += __shfl_xor_sync(0xffffffffu, ia0[p], 1); ia0[p] += __shfl_xor_sync(0xffffffffu, ia0[p], 2);
            ia1[p] += __shfl_xor_sync(0xffffffffu, ia1[p], 1); ia1[p] += __shfl_xor_sync(0xffffffffu, ia1[p], 2);
            ib0[p] += __shfl_xor_sync(0xffffffffu, ib0[p], 1); ib0[p] += __shfl_xor_sync(0xffffffffu, ib0[p], 2);
            ib1[p] += __shfl_xor_sync(0xffffffffu, ib1[p], 1); ib1[p] += __shfl_xor_sync(0xffffffffu, ib1[p], 2);
        }
#pragma unroll
        for (int r = 0; r < M; ++r) {
            fa0[r] += __shfl_xor_sync(0xffffffffu, fa0[r], 1); fa0[r] += __shfl_xor_sync(0xffffffffu, fa0[r], 2);
            fa1[r] += __shfl_xor_sync(0xffffffffu, fa1[r], 1); fa1[r] += __shfl_xor_sync(0xffffffffu, fa1[r], 2);
            fb0[r] += __shfl_xor_sync(0xffffffffu, fb0[r], 1); fb0[r] += __shfl_xor_sync(0xffffffffu, fb0[r], 2);
            fb1[r] += __shfl_xor_sync(0xffffffffu, fb1[r], 1); fb1[r] += __shfl_xor_sync(0xffffffffu, fb1[r], 2);
        }
        if (active && !(lane & 3)) {
            const int cA = ntA * 16 + (lane >> 2);
            const int cB = cA + 16;
#pragma unroll
            for (int r = 0; r < M; ++r) {
                const int p0 = RESID ? 2 * r : r;
                auto fold = [&](int a, int p) { return sh_q[p] * (k_inv * float(a) + cbias * float(sh_s[p])); };
                float oa0, oa1, ob0, ob1;
                if constexpr (INT8) {
                    oa0 = fold(ia0[p0], p0); oa1 = fold(ia1[p0], p0); ob0 = fold(ib0[p0], p0); ob1 = fold(ib1[p0], p0);
                    if constexpr (RESID) {
                        oa0 += fold(ia0[p0 + 1], p0 + 1); oa1 += fold(ia1[p0 + 1], p0 + 1);
                        ob0 += fold(ib0[p0 + 1], p0 + 1); ob1 += fold(ib1[p0 + 1], p0 + 1);
                    }
                } else {
                    oa0 = fa0[r]; oa1 = fa1[r]; ob0 = fb0[r]; ob1 = fb1[r];
                }
                float * part = partials + (size_t(k_block) * M + r) * n;
                part[cA] = oa0; part[cA + 8] = oa1;
                part[cB] = ob0; part[cB + 8] = ob1;
            }
        }
    }

    // last k-split block for these 256 columns reduces the partials in slice order
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        sh_last = atomicAdd(counters + column_block, 1) == int(k_blocks) - 1;
    }
    __syncthreads();
    if (!sh_last) return;
    __threadfence();

    const int col = column_block * COLS + threadIdx.x;
#pragma unroll
    for (int r = 0; r < M; ++r) {
        float v = 0.0f;
        if (col < n) {
            for (int sl = 0; sl < int(k_blocks); ++sl) {
#if defined(GGML_USE_HIP)
                // Read other blocks' published partials through an agent-scope load.
                v += __hip_atomic_load(partials + (size_t(sl) * M + r) * n + col,
                                       __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
                v += __ldcg(partials + (size_t(sl) * M + r) * n + col);
#endif
            }
        }
        sh_y[r][threadIdx.x] = v;
    }
    if (threadIdx.x == 0) counters[column_block] = 0;
    __syncthreads();
    // output Hadamard: 2 x 128-blocks per row, one warp each
    for (int b = warp; b < 2 * M; b += THREADS / 32) {
        const int r = b >> 1;
        const int c = (b & 1) * 128 + lane * 4;
        if (column_block * COLS + (b & 1) * 128 >= n) continue;   // partial block: second 128-half absent
        float v0 = sh_y[r][c], v1 = sh_y[r][c + 1], v2 = sh_y[r][c + 2], v3 = sh_y[r][c + 3];
        exl3_had::had128(v0, v1, v2, v3, lane);
        const int gc = column_block * COLS + c;
        const half2 s01 = *reinterpret_cast<const half2 *>(svh + gc);
        const half2 s23 = *reinterpret_cast<const half2 *>(svh + gc + 2);
        float4 o;
        o.x = v0 * exl3_had::SCALE * __low2float(s01);
        o.y = v1 * exl3_had::SCALE * __high2float(s01);
        o.z = v2 * exl3_had::SCALE * __low2float(s23);
        o.w = v3 * exl3_had::SCALE * __high2float(s23);
        if constexpr (MULTI) {
            if (apply_sigmoid) {
                o.x = ggml_cuda_op_sigmoid_single(o.x);
                o.y = ggml_cuda_op_sigmoid_single(o.y);
                o.z = ggml_cuda_op_sigmoid_single(o.z);
                o.w = ggml_cuda_op_sigmoid_single(o.w);
            }
        }
        if constexpr (GLU) {
            if (glu.sc.dst) {
                const float vals[4] = { o.x, o.y, o.z, o.w };
                const int K  = glu.sc.K;
                const int K1 = K - 1;
#pragma unroll
                for (int ci = 0; ci < 4; ++ci) {
                    const int row = gc + ci;
                    const float s = vals[ci];
                    const float * pc = glu.sc.past + int64_t(row) * glu.sc.past_s1;
                    const float * wc = glu.sc.w + int64_t(row) * K;
                    float xbuf[8];
#pragma unroll
                    for (int ki = 0; ki < 7; ++ki) {
                        if (ki < K1) {
                            xbuf[ki] = pc[ki];
                        }
                    }
                    xbuf[K1] = s;
                    float ys = 0.0f;
#pragma unroll
                    for (int ki = 0; ki < 8; ++ki) {
                        if (ki < K) {
                            ys += xbuf[ki] * wc[ki];
                        }
                    }
                    float ov = glu.sc.scale * __fadd_rn(s, ys) + glu.sc.bias;
                    if (glu.sc.res) {
                        ov = __fadd_rn(glu.sc.res[row], ov);
                    }
                    glu.sc.dst[row] = ov;
                    float * st = glu.sc.state + int64_t(row) * glu.sc.state_ch_s;
#pragma unroll
                    for (int ki = 0; ki < 7; ++ki) {
                        if (ki < K1) {
                            st[ki] = xbuf[ki + 1];
                        }
                    }
                }
                continue;
            }
            if (glu.add) {
                // explicit adds: no FMA contraction, matching a separate ADD
                const float4 a = *reinterpret_cast<const float4 *>(glu.add + size_t(r) * n + gc);
                o.x = __fadd_rn(a.x, o.x);
                o.y = __fadd_rn(a.y, o.y);
                o.z = __fadd_rn(a.z, o.z);
                o.w = __fadd_rn(a.w, o.w);
            }
        }
        *reinterpret_cast<float4 *>(y + size_t(r) * n + gc) = o;
    }
}

// Standalone mul1 half-integer (K=2.5/3.5, K2=5/7) and per-expert mixed-K (EXL3_MIX) kernel.
// Reuses gemv_int8_accum<K2, 2, M, RESID> while leaving the integer-K gemv_int8_kernel untouched.
template <int K2, int M, bool RESID, bool GROUPED, bool MIXED = false>
__global__ void __launch_bounds__(THREADS) gemv_int8_hb_kernel(const uint8_t * __restrict__ B,
        const float * __restrict__ x, const half * __restrict__ suh, const half * __restrict__ svh, float * __restrict__ y,
        float * __restrict__ partials, int * __restrict__ counters, int k, int n, int nrows_max, grouped_args ga) {
    static_assert(!MIXED || GROUPED, "MIXED mode requires grouped mul1");
    ggml_cuda_pdl_lc();
    constexpr int NACC = (RESID ? 2 : 1) * M;
    [[maybe_unused]] int dyn_k2 = K2;
    if constexpr (GROUPED) {
        ggml_cuda_pdl_sync();
        const int pair = blockIdx.z;
        const int t = pair / ga.n_expert_used, e = pair - t * ga.n_expert_used;
        int expert = ga.ids ? ga.ids[size_t(t) * ga.ids_nb1 + e] - ga.id_lo : e;
        if (ga.n_local != 0 && expert >= ga.n_local) expert = -1;
        if (expert < 0) {
            if (blockIdx.y == 0) {
                float * yp = y + size_t(pair) * n;
                const int col0 = blockIdx.x * COLS;
                for (int c = threadIdx.x; c < COLS; c += THREADS) {
                    if (col0 + c < n) {
                        yp[col0 + c] = 0.0f;
                    }
                }
            }
            return;
        }
        if constexpr (MIXED) {
            const uint64_t * entries = reinterpret_cast<const uint64_t *>(B + sizeof(ggml_exl3_mix_header));
            const uint64_t entry = entries[expert];
            B     += (entry >> 8);
            dyn_k2 = int(entry & 0xFFu);
        } else {
            B += size_t(expert) * ga.expert_stride;
        }
        svh += size_t(expert) * n;
        suh += size_t(expert) * k;
        x   += size_t(t) * ga.x_nb2 + (ga.ne11 == 1 ? 0 : size_t(e % ga.ne11) * ga.x_nb1);
        y   += size_t(pair) * n;
        partials += size_t(pair) * gridDim.y * M * n;
        counters += size_t(pair) * gridDim.x;
    } else {
        ggml_cuda_pdl_sync();
    }
    extern __shared__ uint32_t sh_as[];
    half     * sh_xh    = reinterpret_cast<half *>(sh_as + size_t(NACC) * nrows_max * 16);
    uint32_t * sh_stage = reinterpret_cast<uint32_t *>(sh_xh + size_t(M) * nrows_max * 16);
    __shared__ float sh_y[M][COLS];
    __shared__ float sh_redf[THREADS / 32][M];
    __shared__ int   sh_redi[THREADS / 32][NACC];
    __shared__ float sh_q[NACC];
    __shared__ int   sh_s[NACC];
    __shared__ int   sh_last;

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, lq = lane & 15;
    const int kslices = k / 16;
    const int kb0   = blockIdx.y * nrows_max;
    const int nrows = min(nrows_max, kslices - kb0);
    const int kn    = nrows * 16;

    float amax[M];
#pragma unroll
    for (int r = 0; r < M; ++r) amax[r] = 0.0f;
    for (int b = warp; b < (kn / 128) * M; b += THREADS / 32) {
        const int r   = b / (kn / 128);
        const int col = kb0 * 16 + (b - r * (kn / 128)) * 128 + lane * 4;
        const float4 xv = *reinterpret_cast<const float4 *>(x + size_t(r) * k + col);
        const half2 s01 = *reinterpret_cast<const half2 *>(suh + col);
        const half2 s23 = *reinterpret_cast<const half2 *>(suh + col + 2);
        float v0 = xv.x * __low2float(s01);
        float v1 = xv.y * __high2float(s01);
        float v2 = xv.z * __low2float(s23);
        float v3 = xv.w * __high2float(s23);
        exl3_had::had128(v0, v1, v2, v3, lane);
        const half2 h01 = __floats2half2_rn(v0 * exl3_had::SCALE, v1 * exl3_had::SCALE);
        const half2 h23 = __floats2half2_rn(v2 * exl3_had::SCALE, v3 * exl3_had::SCALE);
        half * dst = sh_xh + size_t(r) * nrows_max * 16 + (col - kb0 * 16);
        *reinterpret_cast<half2 *>(dst)     = h01;
        *reinterpret_cast<half2 *>(dst + 2) = h23;
        amax[r] = fmaxf(amax[r], fmaxf(fmaxf(fabsf(__low2float(h01)), fabsf(__high2float(h01))),
                                       fmaxf(fabsf(__low2float(h23)), fabsf(__high2float(h23)))));
    }
#pragma unroll
    for (int r = 0; r < M; ++r) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax[r] = fmaxf(amax[r], __shfl_xor_sync(0xffffffffu, amax[r], o));
        if (lane == 0) sh_redf[warp][r] = amax[r];
    }
    __syncthreads();
    if (threadIdx.x < NACC) {
        const int r = RESID ? threadIdx.x >> 1 : threadIdx.x;
        float mx = 0.0f;
        for (int w = 0; w < THREADS / 32; ++w) mx = fmaxf(mx, sh_redf[w][r]);
        const float q = fmaxf(mx, 1e-30f) / 127.0f;
        sh_q[threadIdx.x] = (RESID && (threadIdx.x & 1)) ? q / 254.0f : q;
    }
    __syncthreads();

    int sum[NACC];
#pragma unroll
    for (int p = 0; p < NACC; ++p) sum[p] = 0;
    for (int i = threadIdx.x; i < kn; i += THREADS) {
#pragma unroll
        for (int r = 0; r < M; ++r) {
            const int p0 = RESID ? 2 * r : r;
            const float a = __half2float(sh_xh[size_t(r) * nrows_max * 16 + i]);
            const float q = sh_q[p0];
            int v = __float2int_rn(a / q);
            v = max(-127, min(127, v));
            sh_as[p0 * nrows_max * 16 + i] = uint32_t(uint8_t(int8_t(v))) * 0x01010101u;
            sum[p0] += v;
            if constexpr (RESID) {
                const float rr = a - q * float(v);
                int v2 = __float2int_rn(rr / sh_q[p0 + 1]);
                v2 = max(-127, min(127, v2));
                sh_as[(p0 + 1) * nrows_max * 16 + i] = uint32_t(uint8_t(int8_t(v2))) * 0x01010101u;
                sum[p0 + 1] += v2;
            }
        }
    }
#pragma unroll
    for (int p = 0; p < NACC; ++p) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum[p] += __shfl_xor_sync(0xffffffffu, sum[p], o);
        if (lane == 0) sh_redi[warp][p] = sum[p];
    }
    __syncthreads();
    if (threadIdx.x < NACC) {
        int t = 0;
        for (int w = 0; w < THREADS / 32; ++w) t += sh_redi[w][threadIdx.x];
        sh_s[threadIdx.x] = t;
    }
    __syncthreads();

    const float k_inv = __half2float(__ushort_as_half(0x1eee));
    const float bias  = __half2float(__ushort_as_half(0xc931));
    const float cbias = 1024.0f * k_inv + bias;

    if constexpr (MIXED) {
        switch (dyn_k2) {
            case 2:  gemv_int8_accum<2,  2, M, RESID>(B, sh_as, sh_xh, sh_stage, sh_q, sh_s, partials, n, kslices, kb0, nrows, nrows_max, warp, lane, lq, k_inv, cbias); break;
            case 3:  gemv_int8_accum<3,  2, M, RESID>(B, sh_as, sh_xh, sh_stage, sh_q, sh_s, partials, n, kslices, kb0, nrows, nrows_max, warp, lane, lq, k_inv, cbias); break;
            case 4:  gemv_int8_accum<4,  2, M, RESID>(B, sh_as, sh_xh, sh_stage, sh_q, sh_s, partials, n, kslices, kb0, nrows, nrows_max, warp, lane, lq, k_inv, cbias); break;
            case 5:  gemv_int8_accum<5,  2, M, RESID>(B, sh_as, sh_xh, sh_stage, sh_q, sh_s, partials, n, kslices, kb0, nrows, nrows_max, warp, lane, lq, k_inv, cbias); break;
            case 6:  gemv_int8_accum<6,  2, M, RESID>(B, sh_as, sh_xh, sh_stage, sh_q, sh_s, partials, n, kslices, kb0, nrows, nrows_max, warp, lane, lq, k_inv, cbias); break;
            case 7:  gemv_int8_accum<7,  2, M, RESID>(B, sh_as, sh_xh, sh_stage, sh_q, sh_s, partials, n, kslices, kb0, nrows, nrows_max, warp, lane, lq, k_inv, cbias); break;
            case 8:  gemv_int8_accum<8,  2, M, RESID>(B, sh_as, sh_xh, sh_stage, sh_q, sh_s, partials, n, kslices, kb0, nrows, nrows_max, warp, lane, lq, k_inv, cbias); break;
            case 10: gemv_int8_accum<10, 2, M, RESID>(B, sh_as, sh_xh, sh_stage, sh_q, sh_s, partials, n, kslices, kb0, nrows, nrows_max, warp, lane, lq, k_inv, cbias); break;
            case 12: gemv_int8_accum<12, 2, M, RESID>(B, sh_as, sh_xh, sh_stage, sh_q, sh_s, partials, n, kslices, kb0, nrows, nrows_max, warp, lane, lq, k_inv, cbias); break;
            case 14: gemv_int8_accum<14, 2, M, RESID>(B, sh_as, sh_xh, sh_stage, sh_q, sh_s, partials, n, kslices, kb0, nrows, nrows_max, warp, lane, lq, k_inv, cbias); break;
            case 16: gemv_int8_accum<16, 2, M, RESID>(B, sh_as, sh_xh, sh_stage, sh_q, sh_s, partials, n, kslices, kb0, nrows, nrows_max, warp, lane, lq, k_inv, cbias); break;
        }
    } else {
        gemv_int8_accum<K2, 2, M, RESID>(B, sh_as, sh_xh, sh_stage, sh_q, sh_s, partials, n, kslices, kb0, nrows, nrows_max, warp, lane, lq, k_inv, cbias);
    }

    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        sh_last = atomicAdd(counters + blockIdx.x, 1) == int(gridDim.y) - 1;
    }
    __syncthreads();
    if (!sh_last) return;
    __threadfence();

    const int col = blockIdx.x * COLS + threadIdx.x;
#pragma unroll
    for (int r = 0; r < M; ++r) {
        float v = 0.0f;
        if (col < n) {
            for (int sl = 0; sl < int(gridDim.y); ++sl) {
#if defined(GGML_USE_HIP)
                v += __hip_atomic_load(partials + (size_t(sl) * M + r) * n + col,
                                       __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
                v += __ldcg(partials + (size_t(sl) * M + r) * n + col);
#endif
            }
        }
        sh_y[r][threadIdx.x] = v;
    }
    if (threadIdx.x == 0) counters[blockIdx.x] = 0;
    __syncthreads();
    for (int b = warp; b < 2 * M; b += THREADS / 32) {
        const int r = b >> 1;
        const int c = (b & 1) * 128 + lane * 4;
        if (blockIdx.x * COLS + (b & 1) * 128 >= n) continue;
        float v0 = sh_y[r][c], v1 = sh_y[r][c + 1], v2 = sh_y[r][c + 2], v3 = sh_y[r][c + 3];
        exl3_had::had128(v0, v1, v2, v3, lane);
        const int gc = blockIdx.x * COLS + c;
        const half2 s01 = *reinterpret_cast<const half2 *>(svh + gc);
        const half2 s23 = *reinterpret_cast<const half2 *>(svh + gc + 2);
        float4 o;
        o.x = v0 * exl3_had::SCALE * __low2float(s01);
        o.y = v1 * exl3_had::SCALE * __high2float(s01);
        o.z = v2 * exl3_had::SCALE * __low2float(s23);
        o.w = v3 * exl3_had::SCALE * __high2float(s23);
        *reinterpret_cast<float4 *>(y + size_t(r) * n + gc) = o;
    }
}

struct moe_situ_k4_args {
    const uint8_t * B_gate;
    const uint8_t * B_up;
    const half    * suh_gate;
    const half    * svh_gate;
    const half    * suh_up;
    const half    * svh_up;
    const float   * x;
    float         * y;
    float         * partials_g;
    float         * partials_u;
    int           * counters;
    grouped_args    ga;
    size_t          expert_stride_up;
    int             k;
    int             n;
    int             nrows_max;
    float           situ_s[4];
    float           situ_b[4];
};

// Non-persistent fused EXL3 4-bit (cb=2, plain int8) MoE gate + up + Inkling-2 SITU for T == 1 decode.
// Loads x once into L1/registers per (column_block, k_block, pair), runs gate and up 4-bit dp4a loops,
// shares a single k-split reduction barrier, and applies exact SITU in the output Hadamard epilogue.
__global__ void __launch_bounds__(THREADS) exl3_moe_gate_up_situ_k4_kernel(const moe_situ_k4_args a) {
    ggml_cuda_pdl_lc();

    constexpr int bits   = 4;
    constexpr int TWORDS = 8 * bits; // 32

    const int column_block = blockIdx.x;
    const int k_block      = blockIdx.y;
    const int k_blocks     = gridDim.y;
    const int pair         = blockIdx.z;
    const int warp         = threadIdx.x >> 5;
    const int lane         = threadIdx.x & 31;
    const int lq           = lane & 15;

    const int kslices = a.k / 16;
    const int n_tiles = a.n / 16;
    const int kb0     = k_block * a.nrows_max;
    const int nrows   = min(a.nrows_max, kslices - kb0);
    const int kn      = nrows * 16;

    extern __shared__ uint32_t sh_as[];
    half * sh_xh = reinterpret_cast<half *>(reinterpret_cast<uint8_t *>(sh_as) + size_t(a.nrows_max) * 16 * 4);
    __shared__ float sh_y[2][COLS];
    __shared__ float sh_redf[THREADS / 32];
    __shared__ int   sh_redi[THREADS / 32];
    __shared__ float sh_q;
    __shared__ int   sh_s;
    __shared__ int   sh_last;

    ggml_cuda_pdl_sync();

    const int e      = pair;
    const int expert = a.ga.ids[e];
    float * part_g   = a.partials_g + size_t(pair) * k_blocks * a.n;
    float * part_u   = a.partials_u + size_t(pair) * k_blocks * a.n;
    int   * cnt_ptr  = a.counters   + size_t(pair) * gridDim.x + column_block;
    float * y_out    = a.y          + size_t(pair) * a.n;

    const float k_inv = __half2float(__ushort_as_half(0x1eee));
    const float bias  = __half2float(__ushort_as_half(0xc931));
    const float cbias = 1024.0f * k_inv + bias;

    const int nt       = column_block * 16 + warp * 2 + (lane >> 4);
    const bool active  = nt < n_tiles;
    const int c2       = (lane & 1) ? 4 : 0;
    const int shfl_src = (lane & 16) | ((lane + 15) & 15);

    auto run_proj = [&](const uint8_t * B_base, size_t exp_stride, const half * suh_base, float * part_base) {
        if (expert < 0) {
            if (active && !(lane & 1)) {
                const int n0 = nt * 16 + (lq >> 1);
                float * p = part_base + size_t(k_block) * a.n;
                p[n0]     = 0.0f;
                p[n0 + 8] = 0.0f;
            }
            return;
        }
        const uint32_t * B32 = reinterpret_cast<const uint32_t *>(B_base + size_t(expert) * exp_stride);
        const half     * suh = suh_base + size_t(expert) * a.k;
        const float    * xp  = a.x + (a.ga.ne11 == 1 ? 0 : size_t(e % a.ga.ne11) * a.ga.x_nb1);

        float amax = 0.0f;
        for (int b = warp; b < kn / 128; b += THREADS / 32) {
            const int col = kb0 * 16 + b * 128 + lane * 4;
            const float4 xv = *reinterpret_cast<const float4 *>(xp + col);
            const half2 s01 = *reinterpret_cast<const half2 *>(suh + col);
            const half2 s23 = *reinterpret_cast<const half2 *>(suh + col + 2);
            float v0 = xv.x * __low2float(s01);
            float v1 = xv.y * __high2float(s01);
            float v2 = xv.z * __low2float(s23);
            float v3 = xv.w * __high2float(s23);
            exl3_had::had128(v0, v1, v2, v3, lane);
            const half2 h01 = __floats2half2_rn(v0 * exl3_had::SCALE, v1 * exl3_had::SCALE);
            const half2 h23 = __floats2half2_rn(v2 * exl3_had::SCALE, v3 * exl3_had::SCALE);
            half * dst_h = sh_xh + (col - kb0 * 16);
            *reinterpret_cast<half2 *>(dst_h)     = h01;
            *reinterpret_cast<half2 *>(dst_h + 2) = h23;
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(__low2float(h01)), fabsf(__high2float(h01))),
                                     fmaxf(fabsf(__low2float(h23)), fabsf(__high2float(h23)))));
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        if (lane == 0) sh_redf[warp] = amax;
        __syncthreads();
        if (threadIdx.x == 0) {
            float mx = 0.0f;
#pragma unroll
            for (int w = 0; w < THREADS / 32; ++w) mx = fmaxf(mx, sh_redf[w]);
            sh_q = fmaxf(mx, 1e-30f) / 127.0f;
        }
        __syncthreads();

        int sum = 0;
        const float q = sh_q;
        for (int i = threadIdx.x; i < kn; i += THREADS) {
            const float av = __half2float(sh_xh[i]);
            int v = __float2int_rn(av / q);
            v = max(-127, min(127, v));
            sh_as[i] = uint32_t(uint8_t(int8_t(v))) * 0x01010101u;
            sum += v;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        if (lane == 0) sh_redi[warp] = sum;
        __syncthreads();
        if (threadIdx.x == 0) {
            int t = 0;
#pragma unroll
            for (int w = 0; w < THREADS / 32; ++w) t += sh_redi[w];
            sh_s = t;
        }
        __syncthreads();

        const uint32_t * bp = B32 + (size_t(nt) * kslices + kb0) * TWORDS + 2 * lq;
        int acc0 = 0, acc1 = 0;
        uint2 r0 = (active && nrows > 0) ? exl3::load_streaming(reinterpret_cast<const uint2 *>(bp)) : make_uint2(0, 0);
        uint2 r1 = (active && nrows > 1) ? exl3::load_streaming(reinterpret_cast<const uint2 *>(bp + TWORDS)) : make_uint2(0, 0);
        for (int kb = 0; kb < (active ? nrows : 0); ++kb) {
            uint2 r2 = make_uint2(0, 0);
            if (kb + 2 < nrows) r2 = exl3::load_streaming(reinterpret_cast<const uint2 *>(bp + size_t(kb + 2) * TWORDS));
            const uint32_t prev = __shfl_sync(0xffffffffu, r0.y, shfl_src);
            uint32_t w0, w1, w2, w3, w4, w5, w6, w7, v0, v1, v2, v3, v4, v5, v6, v7;
            extract8_4bits(prev, r0.x, w0, w1, w2, w3, w4, w5, w6, w7);
            extract8_4bits(r0.x, r0.y, v0, v1, v2, v3, v4, v5, v6, v7);
            w0 *= 0x83DCD12Du; w1 *= 0x83DCD12Du; w2 *= 0x83DCD12Du; w3 *= 0x83DCD12Du;
            w4 *= 0x83DCD12Du; w5 *= 0x83DCD12Du; w6 *= 0x83DCD12Du; w7 *= 0x83DCD12Du;
            v0 *= 0x83DCD12Du; v1 *= 0x83DCD12Du; v2 *= 0x83DCD12Du; v3 *= 0x83DCD12Du;
            v4 *= 0x83DCD12Du; v5 *= 0x83DCD12Du; v6 *= 0x83DCD12Du; v7 *= 0x83DCD12Du;
            const uint32_t * as = sh_as + (kb << 4);
            const uint4 as0 = *reinterpret_cast<const uint4 *>(as + c2);
            const uint4 as8 = *reinterpret_cast<const uint4 *>(as + c2 + 8);
            acc0 = dp4a_us(w0, as0.x, acc0); acc0 = dp4a_us(w1, as0.y, acc0); acc0 = dp4a_us(w2, as8.x, acc0); acc0 = dp4a_us(w3, as8.y, acc0);
            acc1 = dp4a_us(w4, as0.x, acc1); acc1 = dp4a_us(w5, as0.y, acc1); acc1 = dp4a_us(w6, as8.x, acc1); acc1 = dp4a_us(w7, as8.y, acc1);
            acc0 = dp4a_us(v0, as0.z, acc0); acc0 = dp4a_us(v1, as0.w, acc0); acc0 = dp4a_us(v2, as8.z, acc0); acc0 = dp4a_us(v3, as8.w, acc0);
            acc1 = dp4a_us(v4, as0.z, acc1); acc1 = dp4a_us(v5, as0.w, acc1); acc1 = dp4a_us(v6, as8.z, acc1); acc1 = dp4a_us(v7, as8.w, acc1);
            r0 = r1;
            r1 = r2;
        }
        acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
        acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1);
        if (active && !(lane & 1)) {
            const int n0 = nt * 16 + (lq >> 1);
            const float o0 = q * (k_inv * float(acc0) + cbias * float(sh_s));
            const float o1 = q * (k_inv * float(acc1) + cbias * float(sh_s));
            float * p = part_base + size_t(k_block) * a.n;
            p[n0]     = o0;
            p[n0 + 8] = o1;
        }
        __syncthreads();
    };

    run_proj(a.B_gate, a.ga.expert_stride, a.suh_gate, part_g);
    run_proj(a.B_up,   a.expert_stride_up, a.suh_up,   part_u);

    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        sh_last = atomicAdd(cnt_ptr, 1) == int(k_blocks) - 1;
    }
    __syncthreads();
    if (!sh_last) return;
    __threadfence();

    const int col = column_block * COLS + threadIdx.x;
    float vg = 0.0f, vu = 0.0f;
    if (col < a.n) {
        for (int sl = 0; sl < int(k_blocks); ++sl) {
#if defined(GGML_USE_HIP)
            vg += __hip_atomic_load(part_g + size_t(sl) * a.n + col, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            vu += __hip_atomic_load(part_u + size_t(sl) * a.n + col, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
            vg += __ldcg(part_g + size_t(sl) * a.n + col);
            vu += __ldcg(part_u + size_t(sl) * a.n + col);
#endif
        }
    }
    sh_y[0][threadIdx.x] = vg;
    sh_y[1][threadIdx.x] = vu;
    if (threadIdx.x == 0) *cnt_ptr = 0;
    __syncthreads();

    if (warp < 2) {
        const int b = warp;
        if (column_block * COLS + b * 128 < a.n) {
            const int c  = b * 128 + lane * 4;
            const int gc = column_block * COLS + c;
            auto situ = [&](float g, float u) {
                const float act = a.situ_s[1] * tanhf(a.situ_s[0] * g + a.situ_b[0]) + a.situ_b[1];
                const float sig = 1.0f / (1.0f + expf(-g));
                const float lin = a.situ_s[3] * tanhf(a.situ_s[2] * u + a.situ_b[2]) + a.situ_b[3];
                return __fmul_rn(__fmul_rn(act, sig), lin);
            };
            if (expert < 0) {
                const float z = situ(0.0f, 0.0f);
                *reinterpret_cast<float4 *>(y_out + gc) = make_float4(z, z, z, z);
            } else {
                float g0 = sh_y[0][c], g1 = sh_y[0][c + 1], g2 = sh_y[0][c + 2], g3 = sh_y[0][c + 3];
                float u0 = sh_y[1][c], u1 = sh_y[1][c + 1], u2 = sh_y[1][c + 2], u3 = sh_y[1][c + 3];
                exl3_had::had128(g0, g1, g2, g3, lane);
                exl3_had::had128(u0, u1, u2, u3, lane);
                const half * svh_g = a.svh_gate + size_t(expert) * a.n + gc;
                const half * svh_u = a.svh_up   + size_t(expert) * a.n + gc;
                const half2 sg01 = *reinterpret_cast<const half2 *>(svh_g);
                const half2 sg23 = *reinterpret_cast<const half2 *>(svh_g + 2);
                const half2 su01 = *reinterpret_cast<const half2 *>(svh_u);
                const half2 su23 = *reinterpret_cast<const half2 *>(svh_u + 2);
                g0 = g0 * exl3_had::SCALE * __low2float(sg01);
                g1 = g1 * exl3_had::SCALE * __high2float(sg01);
                g2 = g2 * exl3_had::SCALE * __low2float(sg23);
                g3 = g3 * exl3_had::SCALE * __high2float(sg23);
                u0 = u0 * exl3_had::SCALE * __low2float(su01);
                u1 = u1 * exl3_had::SCALE * __high2float(su01);
                u2 = u2 * exl3_had::SCALE * __low2float(su23);
                u3 = u3 * exl3_had::SCALE * __high2float(su23);
                *reinterpret_cast<float4 *>(y_out + gc) = make_float4(situ(g0, u0), situ(g1, u1), situ(g2, u2), situ(g3, u3));
            }
        }
    }
}

// Non-persistent 2-stage fused EXL3 4-bit (cb=2, plain int8) down_exps + weighted expert combine + static short_conv.
// Stage 1: k-split reduction per (pair, column_block) -> L2-hot expert_out[pair][col].
// Stage 2: 8-way atomic completion per column_block -> deterministic 0..n_expert_used-1 combine + short_conv [+ res].
template <bool has_scale_table, bool has_scale_flat, bool has_res>
__global__ void __launch_bounds__(THREADS) exl3_moe_down_reduce_short_conv_k4_kernel(
        const uint8_t * B_base, const float * x_base, const half * suh_base, const half * svh_base,
        float * partials_base, float * expert_out, int * k_counters, int * e_counters,
        const int k, const int n, const int nrows_max, const grouped_args ga,
        const ggml_cuda_moe_reduce_short_conv_args a) {
    ggml_cuda_pdl_lc();

    constexpr int bits   = 4;
    constexpr int TWORDS = 8 * bits;
    constexpr int M      = GGML_CUDA_SHORT_CONV_MAX_K;

    const int column_block = blockIdx.x;
    const int k_block      = blockIdx.y;
    const int k_blocks     = gridDim.y;
    const int pair         = blockIdx.z;
    const int warp         = threadIdx.x >> 5;
    const int lane         = threadIdx.x & 31;
    const int lq           = lane & 15;

    const int kslices = k / 16;
    const int n_tiles = n / 16;
    const int kb0     = k_block * nrows_max;
    const int nrows   = min(nrows_max, kslices - kb0);
    const int kn      = nrows * 16;

    extern __shared__ uint32_t sh_as[];
    half * sh_xh = reinterpret_cast<half *>(reinterpret_cast<uint8_t *>(sh_as) + size_t(nrows_max) * 16 * 4);
    __shared__ float sh_y[COLS];
    __shared__ float sh_redf[THREADS / 32];
    __shared__ int   sh_redi[THREADS / 32];
    __shared__ float sh_q;
    __shared__ int   sh_s;
    __shared__ int   sh_last;

    ggml_cuda_pdl_sync();

    const int expert   = ga.ids[pair];
    float * part_base  = partials_base + size_t(pair) * k_blocks * n;
    int   * k_cnt_ptr  = k_counters + size_t(pair) * gridDim.x + column_block;
    const int nt       = column_block * 16 + warp * 2 + (lane >> 4);
    const bool active  = nt < n_tiles;
    const int c2       = (lane & 1) ? 4 : 0;
    const int shfl_src = (lane & 16) | ((lane + 15) & 15);

    if (expert < 0) {
        if (active && !(lane & 1)) {
            const int n0 = nt * 16 + (lq >> 1);
            float * p = part_base + size_t(k_block) * n;
            p[n0]     = 0.0f;
            p[n0 + 8] = 0.0f;
        }
    } else {
        const uint32_t * B32 = reinterpret_cast<const uint32_t *>(B_base + size_t(expert) * ga.expert_stride);
        const half     * suh = suh_base + size_t(expert) * k;
        const float    * xp  = x_base + (ga.ne11 == 1 ? 0 : size_t(pair % ga.ne11) * ga.x_nb1);

        float amax = 0.0f;
        for (int b = warp; b < kn / 128; b += THREADS / 32) {
            const int col = kb0 * 16 + b * 128 + lane * 4;
            const float4 xv = *reinterpret_cast<const float4 *>(xp + col);
            const half2 s01 = *reinterpret_cast<const half2 *>(suh + col);
            const half2 s23 = *reinterpret_cast<const half2 *>(suh + col + 2);
            float v0 = xv.x * __low2float(s01);
            float v1 = xv.y * __high2float(s01);
            float v2 = xv.z * __low2float(s23);
            float v3 = xv.w * __high2float(s23);
            exl3_had::had128(v0, v1, v2, v3, lane);
            const half2 h01 = __floats2half2_rn(v0 * exl3_had::SCALE, v1 * exl3_had::SCALE);
            const half2 h23 = __floats2half2_rn(v2 * exl3_had::SCALE, v3 * exl3_had::SCALE);
            half * dst_h = sh_xh + (col - kb0 * 16);
            *reinterpret_cast<half2 *>(dst_h)     = h01;
            *reinterpret_cast<half2 *>(dst_h + 2) = h23;
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(__low2float(h01)), fabsf(__high2float(h01))),
                                     fmaxf(fabsf(__low2float(h23)), fabsf(__high2float(h23)))));
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        if (lane == 0) sh_redf[warp] = amax;
        __syncthreads();
        if (threadIdx.x == 0) {
            float mx = 0.0f;
#pragma unroll
            for (int w = 0; w < THREADS / 32; ++w) mx = fmaxf(mx, sh_redf[w]);
            sh_q = fmaxf(mx, 1e-30f) / 127.0f;
        }
        __syncthreads();

        int sum = 0;
        const float q = sh_q;
        for (int i = threadIdx.x; i < kn; i += THREADS) {
            const float av = __half2float(sh_xh[i]);
            int v = __float2int_rn(av / q);
            v = max(-127, min(127, v));
            sh_as[i] = uint32_t(uint8_t(int8_t(v))) * 0x01010101u;
            sum += v;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        if (lane == 0) sh_redi[warp] = sum;
        __syncthreads();
        if (threadIdx.x == 0) {
            int t = 0;
#pragma unroll
            for (int w = 0; w < THREADS / 32; ++w) t += sh_redi[w];
            sh_s = t;
        }
        __syncthreads();

        const float k_inv = __half2float(__ushort_as_half(0x1eee));
        const float bias  = __half2float(__ushort_as_half(0xc931));
        const float cbias = 1024.0f * k_inv + bias;

        const uint32_t * bp = B32 + (size_t(nt) * kslices + kb0) * TWORDS + 2 * lq;
        int acc0 = 0, acc1 = 0;
        uint2 r0 = (active && nrows > 0) ? exl3::load_streaming(reinterpret_cast<const uint2 *>(bp)) : make_uint2(0, 0);
        uint2 r1 = (active && nrows > 1) ? exl3::load_streaming(reinterpret_cast<const uint2 *>(bp + TWORDS)) : make_uint2(0, 0);
        for (int kb = 0; kb < (active ? nrows : 0); ++kb) {
            uint2 r2 = make_uint2(0, 0);
            if (kb + 2 < nrows) r2 = exl3::load_streaming(reinterpret_cast<const uint2 *>(bp + size_t(kb + 2) * TWORDS));
            const uint32_t prev = __shfl_sync(0xffffffffu, r0.y, shfl_src);
            uint32_t w0, w1, w2, w3, w4, w5, w6, w7, v0, v1, v2, v3, v4, v5, v6, v7;
            extract8_4bits(prev, r0.x, w0, w1, w2, w3, w4, w5, w6, w7);
            extract8_4bits(r0.x, r0.y, v0, v1, v2, v3, v4, v5, v6, v7);
            w0 *= 0x83DCD12Du; w1 *= 0x83DCD12Du; w2 *= 0x83DCD12Du; w3 *= 0x83DCD12Du;
            w4 *= 0x83DCD12Du; w5 *= 0x83DCD12Du; w6 *= 0x83DCD12Du; w7 *= 0x83DCD12Du;
            v0 *= 0x83DCD12Du; v1 *= 0x83DCD12Du; v2 *= 0x83DCD12Du; v3 *= 0x83DCD12Du;
            v4 *= 0x83DCD12Du; v5 *= 0x83DCD12Du; v6 *= 0x83DCD12Du; v7 *= 0x83DCD12Du;
            const uint32_t * as = sh_as + (kb << 4);
            const uint4 as0 = *reinterpret_cast<const uint4 *>(as + c2);
            const uint4 as8 = *reinterpret_cast<const uint4 *>(as + c2 + 8);
            acc0 = dp4a_us(w0, as0.x, acc0); acc0 = dp4a_us(w1, as0.y, acc0); acc0 = dp4a_us(w2, as8.x, acc0); acc0 = dp4a_us(w3, as8.y, acc0);
            acc1 = dp4a_us(w4, as0.x, acc1); acc1 = dp4a_us(w5, as0.y, acc1); acc1 = dp4a_us(w6, as8.x, acc1); acc1 = dp4a_us(w7, as8.y, acc1);
            acc0 = dp4a_us(v0, as0.z, acc0); acc0 = dp4a_us(v1, as0.w, acc0); acc0 = dp4a_us(v2, as8.z, acc0); acc0 = dp4a_us(v3, as8.w, acc0);
            acc1 = dp4a_us(v4, as0.z, acc1); acc1 = dp4a_us(v5, as0.w, acc1); acc1 = dp4a_us(v6, as8.z, acc1); acc1 = dp4a_us(v7, as8.w, acc1);
            r0 = r1;
            r1 = r2;
        }
        acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
        acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1);
        if (active && !(lane & 1)) {
            const int n0 = nt * 16 + (lq >> 1);
            const float o0 = q * (k_inv * float(acc0) + cbias * float(sh_s));
            const float o1 = q * (k_inv * float(acc1) + cbias * float(sh_s));
            float * p = part_base + size_t(k_block) * n;
            p[n0]     = o0;
            p[n0 + 8] = o1;
        }
    }

    // Stage 1: finish k-split for (pair, column_block) and publish expert_out[pair][col].
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        sh_last = atomicAdd(k_cnt_ptr, 1) == int(k_blocks) - 1;
    }
    __syncthreads();
    if (!sh_last) return;
    __threadfence();

    const int col = column_block * COLS + threadIdx.x;
    float v = 0.0f;
    if (col < n) {
        for (int sl = 0; sl < int(k_blocks); ++sl) {
#if defined(GGML_USE_HIP)
            v += __hip_atomic_load(part_base + size_t(sl) * n + col, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
            v += __ldcg(part_base + size_t(sl) * n + col);
#endif
        }
    }
    sh_y[threadIdx.x] = v;
    if (threadIdx.x == 0) *k_cnt_ptr = 0;
    __syncthreads();

    if (warp < 2) {
        const int b = warp;
        if (column_block * COLS + b * 128 < n) {
            const int c  = b * 128 + lane * 4;
            const int gc = column_block * COLS + c;
            if (expert < 0) {
                *reinterpret_cast<float4 *>(expert_out + size_t(pair) * n + gc) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            } else {
                float v0 = sh_y[c], v1 = sh_y[c + 1], v2 = sh_y[c + 2], v3 = sh_y[c + 3];
                exl3_had::had128(v0, v1, v2, v3, lane);
                const half * svh = svh_base + size_t(expert) * n + gc;
                const half2 s01 = *reinterpret_cast<const half2 *>(svh);
                const half2 s23 = *reinterpret_cast<const half2 *>(svh + 2);
                *reinterpret_cast<float4 *>(expert_out + size_t(pair) * n + gc) = make_float4(
                    v0 * exl3_had::SCALE * __low2float(s01),
                    v1 * exl3_had::SCALE * __high2float(s01),
                    v2 * exl3_had::SCALE * __low2float(s23),
                    v3 * exl3_had::SCALE * __high2float(s23));
            }
        }
    }

    // Stage 2: 8-way expert completion for column_block -> deterministic combine + short_conv [+ res].
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        sh_last = atomicAdd(e_counters + column_block, 1) == a.n_expert_used - 1;
    }
    __syncthreads();
    if (!sh_last) return;
    __threadfence();
    if (threadIdx.x == 0) {
        e_counters[column_block] = 0;
    }

    if (col < n) {
        float cur_val = 0.0f;
        for (int e = 0; e < a.n_expert_used; ++e) {
            float sc = 1.0f;
            if constexpr (has_scale_table) {
                const int32_t sid = a.ids[e];
                sc = sid >= 0 ? a.scale_table[sid] : 0.0f;
            } else if constexpr (has_scale_flat) {
                sc = a.expert_scale[e];
            }
#if defined(GGML_USE_HIP)
            const float ev = __hip_atomic_load(expert_out + size_t(e) * n + col, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
            const float ev = __ldcg(expert_out + size_t(e) * n + col);
#endif
            const float term = __fmul_rn(__fmul_rn(ev, sc), a.weights[e]);
            cur_val = e == 0 ? term : __fadd_rn(cur_val, term);
        }

        const int K = a.sc.K;
        float w_c[M];
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const int j = m - (M - K);
            w_c[m] = j < 0 ? 0.0f : a.sc.w[int64_t(col) * K + j];
        }

        const float * pc = a.sc.past + int64_t(col) * a.sc.past_s1;
        float xv[M];
#pragma unroll
        for (int m = 0; m < M - 1; ++m) {
            const int j = m - (M - K);
            xv[m] = j < 0 ? 0.0f : pc[j];
        }
        xv[M - 1] = cur_val;

        float ys = 0.0f;
#pragma unroll
        for (int m = 0; m < M; ++m) {
            ys += xv[m] * w_c[m];
        }

        float ov = a.sc.scale * __fadd_rn(xv[M - 1], ys) + a.sc.bias;
        if constexpr (has_res) {
            ov = __fadd_rn(a.sc.res[col], ov);
        }
        a.sc.dst[col] = ov;

        float * st = a.sc.state + int64_t(col) * a.sc.state_ch_s;
#pragma unroll
        for (int m = 0; m < M - 1; ++m) {
            if (m >= M - K) {
                st[m - (M - K)] = xv[m + 1];
            }
        }
    }
}

struct hc_post_args {
    const float * res;
    const float * inj;
    float       * out;
    int64_t       sp0;
    float         scale;
};

struct nc_hc3_args {
    const float  * mix;
    const float  * w_write;
    const float  * streams_in;
    float        * streams_out; // nullptr if streams dead after read
    const float  * r_w;
    const float  * norm_w;
    float        * read_dst;
    float        * rms_sq;      // 1 float, zero at rest
    unsigned int * done_cnt;    // 1 uint, zero at rest
    float          eps;
};

#if !defined(GGML_USE_HIP) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void nc_hc3_epilogue(
        float o0, float o1, float o2, float o3,
        int warp, int lane, int col_block, int n,
        const nc_hc3_args & hc) {
    __shared__ float sh_inv;
    __shared__ bool  sh_hc_last;

    if (warp == 0) {
        const float m00 = hc.mix[0], m01 = hc.mix[1], m02 = hc.mix[2];
        const float m10 = hc.mix[3], m11 = hc.mix[4], m12 = hc.mix[5];
        const float m20 = hc.mix[6], m21 = hc.mix[7], m22 = hc.mix[8];
        const float w0  = hc.w_write[0], w1 = hc.w_write[1], w2 = hc.w_write[2];
        const float r0  = hc.r_w[0],     r1 = hc.r_w[1],     r2 = hc.r_w[2];

        const int vi = col_block * 32 + lane;
        const float4 * si4 = reinterpret_cast<const float4 *>(hc.streams_in);
        const float4 a = si4[vi * 3 + 0];
        const float4 b = si4[vi * 3 + 1];
        const float4 c = si4[vi * 3 + 2];

        const float y00 = fmaf(m00, a.x, fmaf(m01, a.y, fmaf(m02, a.z, w0 * o0)));
        const float y10 = fmaf(m10, a.x, fmaf(m11, a.y, fmaf(m12, a.z, w1 * o0)));
        const float y20 = fmaf(m20, a.x, fmaf(m21, a.y, fmaf(m22, a.z, w2 * o0)));

        const float y01 = fmaf(m00, a.w, fmaf(m01, b.x, fmaf(m02, b.y, w0 * o1)));
        const float y11 = fmaf(m10, a.w, fmaf(m11, b.x, fmaf(m12, b.y, w1 * o1)));
        const float y21 = fmaf(m20, a.w, fmaf(m21, b.x, fmaf(m22, b.y, w2 * o1)));

        const float y02 = fmaf(m00, b.z, fmaf(m01, b.w, fmaf(m02, c.x, w0 * o2)));
        const float y12 = fmaf(m10, b.z, fmaf(m11, b.w, fmaf(m12, c.x, w1 * o2)));
        const float y22 = fmaf(m20, b.z, fmaf(m21, b.w, fmaf(m22, c.x, w2 * o2)));

        const float y03 = fmaf(m00, c.y, fmaf(m01, c.z, fmaf(m02, c.w, w0 * o3)));
        const float y13 = fmaf(m10, c.y, fmaf(m11, c.z, fmaf(m12, c.w, w1 * o3)));
        const float y23 = fmaf(m20, c.y, fmaf(m21, c.z, fmaf(m22, c.w, w2 * o3)));

        if (hc.streams_out != nullptr) {
            float4 * so4 = reinterpret_cast<float4 *>(hc.streams_out);
            so4[vi * 3 + 0] = make_float4(y00, y10, y20, y01);
            so4[vi * 3 + 1] = make_float4(y11, y21, y02, y12);
            so4[vi * 3 + 2] = make_float4(y22, y03, y13, y23);
        }

        const float v0 = fmaf(r0, y00, fmaf(r1, y10, r2 * y20));
        const float v1 = fmaf(r0, y01, fmaf(r1, y11, r2 * y21));
        const float v2 = fmaf(r0, y02, fmaf(r1, y12, r2 * y22));
        const float v3 = fmaf(r0, y03, fmaf(r1, y13, r2 * y23));
        reinterpret_cast<float4 *>(hc.read_dst)[vi] = make_float4(v0, v1, v2, v3);
        float sq = fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, v3 * v3)));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);

        if (lane == 0) {
            atomicAdd(hc.rms_sq, sq);
            __threadfence();
            const unsigned int nb_m1 = (unsigned int) (n / 128 - 1);
            const bool last = (atomicInc(hc.done_cnt, nb_m1) == nb_m1);
            sh_hc_last = last;
            if (last) {
                const float tot0 = __ldcg(hc.rms_sq);
                *hc.rms_sq = 0.0f;
                sh_inv = rsqrtf(tot0 / float(n) + hc.eps);
            }
        }
    }
    __syncthreads();
    if (!sh_hc_last) {
        return;
    }

    const int n_vec4 = n >> 2;
    const float inv1 = sh_inv;
    float4 * d4 = reinterpret_cast<float4 *>(hc.read_dst);
    const float4 * nw4 = reinterpret_cast<const float4 *>(hc.norm_w);
    for (int vi = threadIdx.x; vi < n_vec4; vi += 128) {
        const float4 v  = __ldcg(d4 + vi);
        const float4 nw = nw4[vi];
        d4[vi] = make_float4(v.x * inv1 * nw.x, v.y * inv1 * nw.y, v.z * inv1 * nw.z, v.w * inv1 * nw.w);
    }
}
#endif

// Narrow-CTA (128 threads, 4 warps x 2 tiles = 128 cols) M=1 dense GEMV body for half-bits K2 in {5,6,7,10,12}
// (K=2.5, 3, 3.5, 5, 6; mul1, non-residual): doubles colblocks (halving ksplit & partial-reduction traffic on N=2048..19968),
// overlaps initial weight cp.async prefetch with 1-barrier per-group Hadamard+INT8 quantization, and skips partials/atomics when ksplit==1.
template <int K2, int SD = 4, bool MULTI = false, bool HC_POST = false, bool HC3 = false>
__device__ __forceinline__ void gemv_int8_128_m1_body(
        const uint8_t * __restrict__ B, const float * __restrict__ x,
        const half * __restrict__ suh, const half * __restrict__ svh,
        float * __restrict__ y, float * __restrict__ partials, int * __restrict__ counters,
        int k, int n, int nrows, int col_block, int k_block, int k_blocks,
        bool apply_sigmoid, hc_post_args hp, nc_hc3_args hc3 = {}) {
#if !defined(GGML_USE_HIP) && __CUDA_ARCH__ >= 800
    constexpr int TWORDS = 4 * K2;
    constexpr int PAIRW  = 2 * TWORDS;
    constexpr int CHUNKS = PAIRW / 4;
    constexpr bool REG_K4 = (K2 == 8); // 4 bpw: zero-smem __ldcs reg ring (RING=2 for MULTI keeps 48 regs / 10 blk/SM; RING=4 for single-proj GDP wo)
    constexpr int  K4_RING = MULTI ? 2 : 4;
    static_assert(SD >= 2 && (TWORDS % 4) == 0 && CHUNKS <= 32, "invalid narrow gemv stage config");

    extern __shared__ uint32_t smem[];
    uint32_t * sh_stage = smem;
    uint32_t * sh_as    = REG_K4 ? smem : (smem + 4 * SD * PAIRW);
    __shared__ float2 sh_gs[32];
    __shared__ float  sh_y[128];
    __shared__ bool   sh_last;

    const int warp      = threadIdx.x >> 5;
    const int lane      = threadIdx.x & 31;
    const int kslices   = k / 16;
    const int kb0       = k_block * nrows;
    const int nrows_eff = min(nrows, kslices - kb0);
    const int ng        = nrows_eff >> 3;

    const int ntA = col_block * 8 + warp * 2;
    const uint32_t * B32 = reinterpret_cast<const uint32_t *>(B);
    const uint32_t * bpA = B32 + (size_t(ntA)     * kslices + kb0) * TWORDS;
    const uint32_t * bpB = B32 + (size_t(ntA + 1) * kslices + kb0) * TWORDS;
    uint32_t * sb = sh_stage + warp * (SD * PAIRW);

    [[maybe_unused]] uint32_t pa[K4_RING], pb[K4_RING];
    auto stage_row = [&](int kb) {
        if constexpr (!REG_K4) {
            if (kb < nrows_eff && lane < CHUNKS) {
                const uint32_t * src = lane < TWORDS / 4 ? bpA + size_t(kb) * TWORDS + 4 * lane
                                                         : bpB + size_t(kb) * TWORDS + 4 * (lane - TWORDS / 4);
                cp_async16(sb + (kb % SD) * PAIRW + 4 * lane, src);
            }
            cp_async_commit();
        }
    };
    if constexpr (REG_K4) {
#pragma unroll
        for (int d = 0; d < K4_RING; ++d) {
            pa[d] = d < nrows_eff ? exl3::load_streaming(bpA + size_t(d) * 32 + lane) : 0u;
            pb[d] = d < nrows_eff ? exl3::load_streaming(bpB + size_t(d) * 32 + lane) : 0u;
        }
    } else {
#pragma unroll
        for (int r = 0; r < SD - 1; ++r) stage_row(r);
    }

    const float k_inv = __half2float(__ushort_as_half(0x1eee));
    const float bias  = __half2float(__ushort_as_half(0xc931));
    const float cbias = 1024.0f * k_inv + bias;
    for (int g = warp; g < ng; g += 4) {
        const int col = (kb0 + g * 8) * 16 + lane * 4;
        const float4 xv = *reinterpret_cast<const float4 *>(x + col);
        const half2 s01 = *reinterpret_cast<const half2 *>(suh + col);
        const half2 s23 = *reinterpret_cast<const half2 *>(suh + col + 2);
        float v0 = xv.x * __low2float(s01);
        float v1 = xv.y * __high2float(s01);
        float v2 = xv.z * __low2float(s23);
        float v3 = xv.w * __high2float(s23);
        exl3_had::had128(v0, v1, v2, v3, lane);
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
        *reinterpret_cast<uint4 *>(sh_as + g * 128 + lane * 4) = make_uint4(
            uint32_t(uint8_t(int8_t(q0))) * 0x01010101u,
            uint32_t(uint8_t(int8_t(q1))) * 0x01010101u,
            uint32_t(uint8_t(int8_t(q2))) * 0x01010101u,
            uint32_t(uint8_t(int8_t(q3))) * 0x01010101u);
        if (lane == 0) sh_gs[g] = make_float2(q * k_inv, q * cbias * float(s));
    }
    __syncthreads();

    const int c2 = 2 * (lane & 3);
    const int t0 = lane << 3;
    const int prev_lane = (lane + 31) & 31;
    float fa0 = 0.0f, fa1 = 0.0f, fb0 = 0.0f, fb1 = 0.0f;
    float bsum = 0.0f;
    for (int g = 0; g < ng; ++g) {
        int ia0 = 0, ia1 = 0, ib0 = 0, ib1 = 0;
        if constexpr (REG_K4) {
#pragma unroll K4_RING
            for (int j = 0; j < 8; ++j) {
                const int kb = (g << 3) + j;
                const int sl = j & (K4_RING - 1);
                const uint32_t ra = pa[sl];
                const uint32_t rb = pb[sl];
                if (kb + K4_RING < nrows_eff) {
                    pa[sl] = exl3::load_streaming(bpA + size_t(kb + K4_RING) * 32 + lane);
                    pb[sl] = exl3::load_streaming(bpB + size_t(kb + K4_RING) * 32 + lane);
                }
                const uint32_t prevA = __shfl_sync(0xffffffffu, ra, prev_lane);
                const uint32_t prevB = __shfl_sync(0xffffffffu, rb, prev_lane);
                uint32_t wA[8], wB[8];
                extract8_4bits(prevA, ra, wA[0], wA[1], wA[2], wA[3], wA[4], wA[5], wA[6], wA[7]);
                extract8_4bits(prevB, rb, wB[0], wB[1], wB[2], wB[3], wB[4], wB[5], wB[6], wB[7]);
#pragma unroll
                for (int i = 0; i < 8; ++i) { wA[i] *= 0x83DCD12Du; wB[i] *= 0x83DCD12Du; }
                const uint32_t * as_kb = sh_as + (kb << 4);
                const uint2 as01 = *reinterpret_cast<const uint2 *>(as_kb + c2);
                const uint2 as89 = *reinterpret_cast<const uint2 *>(as_kb + c2 + 8);
                ia0 = dp4a_us(wA[0], as01.x, ia0); ia0 = dp4a_us(wA[1], as01.y, ia0);
                ia0 = dp4a_us(wA[2], as89.x, ia0); ia0 = dp4a_us(wA[3], as89.y, ia0);
                ia1 = dp4a_us(wA[4], as01.x, ia1); ia1 = dp4a_us(wA[5], as01.y, ia1);
                ia1 = dp4a_us(wA[6], as89.x, ia1); ia1 = dp4a_us(wA[7], as89.y, ia1);
                ib0 = dp4a_us(wB[0], as01.x, ib0); ib0 = dp4a_us(wB[1], as01.y, ib0);
                ib0 = dp4a_us(wB[2], as89.x, ib0); ib0 = dp4a_us(wB[3], as89.y, ib0);
                ib1 = dp4a_us(wB[4], as01.x, ib1); ib1 = dp4a_us(wB[5], as01.y, ib1);
                ib1 = dp4a_us(wB[6], as89.x, ib1); ib1 = dp4a_us(wB[7], as89.y, ib1);
            }
        } else {
#pragma unroll 2
            for (int j = 0; j < 8; ++j) {
                const int kb = g * 8 + j;
                cp_async_wait<SD - 2>();
                __syncwarp();
                stage_row(kb + SD - 1);
                const uint32_t * rowp = sb + (kb % SD) * PAIRW;
                uint32_t wA[8], wB[8];
                ext8w_hb<K2>(rowp, t0, wA[0], wA[1], wA[2], wA[3], wA[4], wA[5], wA[6], wA[7]);
                ext8w_hb<K2>(rowp + TWORDS, t0, wB[0], wB[1], wB[2], wB[3], wB[4], wB[5], wB[6], wB[7]);
#pragma unroll
                for (int i = 0; i < 8; ++i) { wA[i] *= 0x83DCD12Du; wB[i] *= 0x83DCD12Du; }
                const uint32_t * as_kb = sh_as + (kb << 4);
                const uint2 as01 = *reinterpret_cast<const uint2 *>(as_kb + c2);
                const uint2 as89 = *reinterpret_cast<const uint2 *>(as_kb + c2 + 8);
                ia0 = dp4a_us(wA[0], as01.x, ia0); ia0 = dp4a_us(wA[1], as01.y, ia0);
                ia0 = dp4a_us(wA[2], as89.x, ia0); ia0 = dp4a_us(wA[3], as89.y, ia0);
                ia1 = dp4a_us(wA[4], as01.x, ia1); ia1 = dp4a_us(wA[5], as01.y, ia1);
                ia1 = dp4a_us(wA[6], as89.x, ia1); ia1 = dp4a_us(wA[7], as89.y, ia1);
                ib0 = dp4a_us(wB[0], as01.x, ib0); ib0 = dp4a_us(wB[1], as01.y, ib0);
                ib0 = dp4a_us(wB[2], as89.x, ib0); ib0 = dp4a_us(wB[3], as89.y, ib0);
                ib1 = dp4a_us(wB[4], as01.x, ib1); ib1 = dp4a_us(wB[5], as01.y, ib1);
                ib1 = dp4a_us(wB[6], as89.x, ib1); ib1 = dp4a_us(wB[7], as89.y, ib1);
            }
        }
        const float2 gs = sh_gs[g];
        fa0 += gs.x * float(ia0); fa1 += gs.x * float(ia1);
        fb0 += gs.x * float(ib0); fb1 += gs.x * float(ib1);
        bsum += gs.y;
    }

    fa0 += __shfl_xor_sync(0xffffffffu, fa0, 1); fa0 += __shfl_xor_sync(0xffffffffu, fa0, 2);
    fa1 += __shfl_xor_sync(0xffffffffu, fa1, 1); fa1 += __shfl_xor_sync(0xffffffffu, fa1, 2);
    fb0 += __shfl_xor_sync(0xffffffffu, fb0, 1); fb0 += __shfl_xor_sync(0xffffffffu, fb0, 2);
    fb1 += __shfl_xor_sync(0xffffffffu, fb1, 1); fb1 += __shfl_xor_sync(0xffffffffu, fb1, 2);
    fa0 += bsum; fa1 += bsum; fb0 += bsum; fb1 += bsum;

    if (k_blocks == 1) {
        if (!(lane & 3)) {
            const int lc = warp * 32 + (lane >> 2);
            sh_y[lc]      = fa0; sh_y[lc + 8]  = fa1;
            sh_y[lc + 16] = fb0; sh_y[lc + 24] = fb1;
        }
        __syncthreads();
    } else {
        if (!(lane & 3)) {
            const int cA = ntA * 16 + (lane >> 2);
            float * part = partials + size_t(k_block) * n;
            part[cA]      = fa0; part[cA + 8]  = fa1;
            part[cA + 16] = fb0; part[cA + 24] = fb1;
        }
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) {
            sh_last = atomicAdd(counters + col_block, 1) == k_blocks - 1;
        }
        __syncthreads();
        if (!sh_last) return;
        __threadfence();

        const int col = col_block * 128 + threadIdx.x;
        float v = 0.0f;
        for (int sl = 0; sl < k_blocks; ++sl) {
            v += __ldcg(partials + size_t(sl) * n + col);
        }
        sh_y[threadIdx.x] = v;
        if (threadIdx.x == 0) counters[col_block] = 0;
        __syncthreads();
    }

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    if (warp == 0) {
        const int c = lane * 4;
        float v0 = sh_y[c], v1 = sh_y[c + 1], v2 = sh_y[c + 2], v3 = sh_y[c + 3];
        exl3_had::had128(v0, v1, v2, v3, lane);
        const int gc = col_block * 128 + c;
        const half2 s01 = *reinterpret_cast<const half2 *>(svh + gc);
        const half2 s23 = *reinterpret_cast<const half2 *>(svh + gc + 2);
        o0 = v0 * exl3_had::SCALE * __low2float(s01);
        o1 = v1 * exl3_had::SCALE * __high2float(s01);
        o2 = v2 * exl3_had::SCALE * __low2float(s23);
        o3 = v3 * exl3_had::SCALE * __high2float(s23);
        if constexpr (MULTI) {
            if (apply_sigmoid) {
                o0 = 1.0f / (1.0f + expf(-o0));
                o1 = 1.0f / (1.0f + expf(-o1));
                o2 = 1.0f / (1.0f + expf(-o2));
                o3 = 1.0f / (1.0f + expf(-o3));
            }
        }
        if constexpr (HC_POST) {
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                const float pv_raw = hp.inj[int64_t(h) * hp.sp0];
                const float pvh = __fmaf_rn(2.0f, 1.0f / (1.0f + expf(-__fmaf_rn(hp.scale, pv_raw, 0.0f))), 0.0f);
                const size_t idx = size_t(h) * n + gc;
                const float4 rv = *reinterpret_cast<const float4 *>(hp.res + idx);
                *reinterpret_cast<float4 *>(hp.out + idx) = make_float4(
                    __fadd_rn(__fmul_rn(o0, pvh), rv.x),
                    __fadd_rn(__fmul_rn(o1, pvh), rv.y),
                    __fadd_rn(__fmul_rn(o2, pvh), rv.z),
                    __fadd_rn(__fmul_rn(o3, pvh), rv.w));
            }
        } else if constexpr (!HC3) {
            *reinterpret_cast<float4 *>(y + gc) = make_float4(o0, o1, o2, o3);
        }
    }
    if constexpr (HC3) {
        nc_hc3_epilogue(o0, o1, o2, o3, warp, lane, col_block, n, hc3);
    }
#else
    GGML_UNUSED_VARS(B, x, suh, svh, y, partials, counters, k, n, nrows, col_block, k_block, k_blocks, apply_sigmoid, hp, hc3);
    NO_DEVICE_CODE;
#endif
}

template <int K2, int SD = 4, bool MULTI = false, bool HC_POST = false, bool HC3 = false>
__global__ void __launch_bounds__(128, 8) gemv_int8_128_m1_kernel(
        const uint8_t * __restrict__ B, const float * __restrict__ x,
        const half * __restrict__ suh, const half * __restrict__ svh,
        float * __restrict__ y, float * __restrict__ partials, int * __restrict__ counters,
        int k, int n, int nrows, multi_args ma = {}, hc_post_args hp = {}, nc_hc3_args hc3 = {}) {
#if !defined(GGML_USE_HIP) && __CUDA_ARCH__ >= 800
    int col_block, k_block, k_blocks;
    bool apply_sigmoid = false;
    if constexpr (MULTI) {
        const int bid = int(blockIdx.x);
        int p = 0;
        while (p + 1 < ma.n_proj && bid >= ma.block_end[p]) ++p;
        const int local = bid - (p > 0 ? ma.block_end[p - 1] : 0);
        B        = ma.weights[p];
        x        = ma.x[p];
        suh      = ma.suh[p];
        svh      = ma.svh[p];
        y        = ma.output[p];
        partials = ma.partials[p];
        counters = ma.counters[p];
        n        = ma.n[p];
        nrows    = ma.nrows[p];
        k_blocks = ma.ksplit[p];
        col_block = local / k_blocks;
        k_block   = local - col_block * k_blocks;
        apply_sigmoid = ma.sigmoid_last && (p == ma.n_proj - 1);
    } else {
        col_block = int(blockIdx.x);
        k_block   = int(blockIdx.y);
        k_blocks  = int(gridDim.y);
    }
    gemv_int8_128_m1_body<K2, SD, MULTI, HC_POST, HC3>(
        B, x, suh, svh, y, partials, counters, k, n, nrows, col_block, k_block, k_blocks, apply_sigmoid, hp, hc3);
#else
    GGML_UNUSED_VARS(B, x, suh, svh, y, partials, counters, k, n, nrows, ma, hp, hc3);
    NO_DEVICE_CODE;
#endif
}

// Mixed-K (K=5 and K=6) M=1 multi-projection dense GEMV kernel: single shared body (no duplicate
// SMEM or register spills) where each CTA handles one projection p uniformly with its own bitwidth.
template <int SD = 4, bool HC3 = false>
__global__ void __launch_bounds__(128, 8) gemv_int8_128_m1_mix56_kernel(
        int k, multi_args ma, nc_hc3_args hc3 = {}) {
#if !defined(GGML_USE_HIP) && __CUDA_ARCH__ >= 800
    extern __shared__ uint32_t smem[];
    __shared__ float2 sh_gs[32];
    __shared__ float  sh_y[128];
    __shared__ bool   sh_last;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int bid  = int(blockIdx.x);
    int p = 0;
    while (p + 1 < ma.n_proj && bid >= ma.block_end[p]) ++p;
    const int local    = bid - (p > 0 ? ma.block_end[p - 1] : 0);
    const uint8_t * B        = ma.weights[p];
    const float   * x        = ma.x[p];
    const half    * suh      = ma.suh[p];
    const half    * svh      = ma.svh[p];
    float         * y        = ma.output[p];
    float         * partials = ma.partials[p];
    int           * counters = ma.counters[p];
    const int       kp       = ma.k[p];
    const int       n        = ma.n[p];
    const int       nrows    = ma.nrows[p];
    const int       k_blocks = ma.ksplit[p];
    const float     rc_lim   = ma.relu_clamp[p];
    const bool      is5      = (ma.bits[p] == 5);
    const int       col_block = local / k_blocks;
    const int       k_block   = local - col_block * k_blocks;
    const bool      apply_sigmoid = ma.sigmoid_last && (p == ma.n_proj - 1);

    const int twords  = is5 ? 40 : 48;
    const int pairw   = twords * 2;
    const int chunks  = pairw >> 2;
    const int hchunks = twords >> 2;

    uint32_t * sh_stage = smem;
    uint32_t * sh_as    = smem + 4 * SD * 96; // sized for max PAIRW=96 (bits=6)

    const int kslices   = kp / 16;
    const int kb0       = k_block * nrows;
    const int nrows_eff = min(nrows, kslices - kb0);
    const int ng        = nrows_eff >> 3;

    const int ntA = col_block * 8 + warp * 2;
    const uint32_t * B32 = reinterpret_cast<const uint32_t *>(B);
    const uint32_t * bpA = B32 + (size_t(ntA)     * kslices + kb0) * twords;
    const uint32_t * bpB = B32 + (size_t(ntA + 1) * kslices + kb0) * twords;
    uint32_t * sb = sh_stage + warp * (SD * pairw);

    auto stage_row = [&](int kb) {
        if (kb < nrows_eff && lane < chunks) {
            const uint32_t * src = lane < hchunks ? bpA + size_t(kb) * twords + 4 * lane
                                                  : bpB + size_t(kb) * twords + 4 * (lane - hchunks);
            cp_async16(sb + (kb % SD) * pairw + 4 * lane, src);
        }
        cp_async_commit();
    };
#pragma unroll
    for (int r = 0; r < SD - 1; ++r) stage_row(r);

    const float k_inv = __half2float(__ushort_as_half(0x1eee));
    const float bias  = __half2float(__ushort_as_half(0xc931));
    const float cbias = 1024.0f * k_inv + bias;
    const float inv_rc = rc_lim > 0.0f ? (1.0f / rc_lim) : 0.0f;
    for (int g = warp; g < ng; g += 4) {
        const int col = (kb0 + g * 8) * 16 + lane * 4;
        float4 xv = *reinterpret_cast<const float4 *>(x + col);
        if (rc_lim > 0.0f) {
            auto rcs = [&](float v) {
                float y = rc_lim * tanhf(v * inv_rc);
                return y > 0.0f ? (y * y) : 0.0f;
            };
            xv.x = rcs(xv.x);
            xv.y = rcs(xv.y);
            xv.z = rcs(xv.z);
            xv.w = rcs(xv.w);
        }
        const half2 s01 = *reinterpret_cast<const half2 *>(suh + col);
        const half2 s23 = *reinterpret_cast<const half2 *>(suh + col + 2);
        float v0 = xv.x * __low2float(s01);
        float v1 = xv.y * __high2float(s01);
        float v2 = xv.z * __low2float(s23);
        float v3 = xv.w * __high2float(s23);
        exl3_had::had128(v0, v1, v2, v3, lane);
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
        *reinterpret_cast<uint4 *>(sh_as + g * 128 + lane * 4) = make_uint4(
            uint32_t(uint8_t(int8_t(q0))) * 0x01010101u,
            uint32_t(uint8_t(int8_t(q1))) * 0x01010101u,
            uint32_t(uint8_t(int8_t(q2))) * 0x01010101u,
            uint32_t(uint8_t(int8_t(q3))) * 0x01010101u);
        if (lane == 0) sh_gs[g] = make_float2(q * k_inv, q * cbias * float(s));
    }
    __syncthreads();

    const int c2 = 2 * (lane & 3);
    const int t0 = lane << 3;
    float fa0 = 0.0f, fa1 = 0.0f, fb0 = 0.0f, fb1 = 0.0f;
    float bsum = 0.0f;
    for (int g = 0; g < ng; ++g) {
        int ia0 = 0, ia1 = 0, ib0 = 0, ib1 = 0;
#pragma unroll 2
        for (int j = 0; j < 8; ++j) {
            const int kb = g * 8 + j;
            cp_async_wait<SD - 2>();
            __syncwarp();
            stage_row(kb + SD - 1);
            const uint32_t * rowp = sb + (kb % SD) * pairw;
            uint32_t wA[8], wB[8];
            if (is5) {
                ext8w<5>(rowp, t0, wA[0], wA[1], wA[2], wA[3], wA[4], wA[5], wA[6], wA[7]);
                ext8w<5>(rowp + 40, t0, wB[0], wB[1], wB[2], wB[3], wB[4], wB[5], wB[6], wB[7]);
            } else {
                ext8w<6>(rowp, t0, wA[0], wA[1], wA[2], wA[3], wA[4], wA[5], wA[6], wA[7]);
                ext8w<6>(rowp + 48, t0, wB[0], wB[1], wB[2], wB[3], wB[4], wB[5], wB[6], wB[7]);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) { wA[i] *= 0x83DCD12Du; wB[i] *= 0x83DCD12Du; }
            const uint32_t * as_kb = sh_as + (kb << 4);
            const uint2 as01 = *reinterpret_cast<const uint2 *>(as_kb + c2);
            const uint2 as89 = *reinterpret_cast<const uint2 *>(as_kb + c2 + 8);
            ia0 = dp4a_us(wA[0], as01.x, ia0); ia0 = dp4a_us(wA[1], as01.y, ia0);
            ia0 = dp4a_us(wA[2], as89.x, ia0); ia0 = dp4a_us(wA[3], as89.y, ia0);
            ia1 = dp4a_us(wA[4], as01.x, ia1); ia1 = dp4a_us(wA[5], as01.y, ia1);
            ia1 = dp4a_us(wA[6], as89.x, ia1); ia1 = dp4a_us(wA[7], as89.y, ia1);
            ib0 = dp4a_us(wB[0], as01.x, ib0); ib0 = dp4a_us(wB[1], as01.y, ib0);
            ib0 = dp4a_us(wB[2], as89.x, ib0); ib0 = dp4a_us(wB[3], as89.y, ib0);
            ib1 = dp4a_us(wB[4], as01.x, ib1); ib1 = dp4a_us(wB[5], as01.y, ib1);
            ib1 = dp4a_us(wB[6], as89.x, ib1); ib1 = dp4a_us(wB[7], as89.y, ib1);
        }
        const float2 gs = sh_gs[g];
        fa0 += gs.x * float(ia0); fa1 += gs.x * float(ia1);
        fb0 += gs.x * float(ib0); fb1 += gs.x * float(ib1);
        bsum += gs.y;
    }

    fa0 += __shfl_xor_sync(0xffffffffu, fa0, 1); fa0 += __shfl_xor_sync(0xffffffffu, fa0, 2);
    fa1 += __shfl_xor_sync(0xffffffffu, fa1, 1); fa1 += __shfl_xor_sync(0xffffffffu, fa1, 2);
    fb0 += __shfl_xor_sync(0xffffffffu, fb0, 1); fb0 += __shfl_xor_sync(0xffffffffu, fb0, 2);
    fb1 += __shfl_xor_sync(0xffffffffu, fb1, 1); fb1 += __shfl_xor_sync(0xffffffffu, fb1, 2);
    fa0 += bsum; fa1 += bsum; fb0 += bsum; fb1 += bsum;

    if (k_blocks == 1) {
        if (!(lane & 3)) {
            const int lc = warp * 32 + (lane >> 2);
            sh_y[lc]      = fa0; sh_y[lc + 8]  = fa1;
            sh_y[lc + 16] = fb0; sh_y[lc + 24] = fb1;
        }
        __syncthreads();
    } else {
        if (!(lane & 3)) {
            const int cA = ntA * 16 + (lane >> 2);
            float * part = partials + size_t(k_block) * n;
            part[cA]      = fa0; part[cA + 8]  = fa1;
            part[cA + 16] = fb0; part[cA + 24] = fb1;
        }
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) {
            sh_last = atomicAdd(counters + col_block, 1) == k_blocks - 1;
        }
        __syncthreads();
        if (!sh_last) return;
        __threadfence();

        const int col = col_block * 128 + threadIdx.x;
        float v = 0.0f;
        for (int sl = 0; sl < k_blocks; ++sl) {
            v += __ldcg(partials + size_t(sl) * n + col);
        }
        sh_y[threadIdx.x] = v;
        if (threadIdx.x == 0) counters[col_block] = 0;
        __syncthreads();
    }

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    if (warp == 0) {
        const int c = lane * 4;
        float v0 = sh_y[c], v1 = sh_y[c + 1], v2 = sh_y[c + 2], v3 = sh_y[c + 3];
        exl3_had::had128(v0, v1, v2, v3, lane);
        const int gc = col_block * 128 + c;
        const half2 s01 = *reinterpret_cast<const half2 *>(svh + gc);
        const half2 s23 = *reinterpret_cast<const half2 *>(svh + gc + 2);
        o0 = v0 * exl3_had::SCALE * __low2float(s01);
        o1 = v1 * exl3_had::SCALE * __high2float(s01);
        o2 = v2 * exl3_had::SCALE * __low2float(s23);
        o3 = v3 * exl3_had::SCALE * __high2float(s23);
        if (apply_sigmoid) {
            o0 = 1.0f / (1.0f + expf(-o0));
            o1 = 1.0f / (1.0f + expf(-o1));
            o2 = 1.0f / (1.0f + expf(-o2));
            o3 = 1.0f / (1.0f + expf(-o3));
        }
        if constexpr (!HC3) {
            *reinterpret_cast<float4 *>(y + gc) = make_float4(o0, o1, o2, o3);
        }
    }
    if constexpr (HC3) {
        nc_hc3_epilogue(o0, o1, o2, o3, warp, lane, col_block, n, hc3);
    }
#else
    GGML_UNUSED_VARS(k, ma, hc3);
    NO_DEVICE_CODE;
#endif
}

// Multi-token (M = 2..8) narrow-128 EXL3 int8 decode/verify kernel (128 threads, COLS=128).
// M = 2 uses scalar dp4a; M = 3..8 uses Ampere+ INT8 Tensor Core mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32:
// loads & decodes each weight tile ONCE and computes up to 8 tokens in 2 MMA instructions/tile,
// with transposed 32-bit SMEM activations (1 LDS.32/slice, 0 bank conflicts) and 8 float accumulators total.
template <int K2, int M, int SD = 4, bool MULTI = false>
__global__ void __launch_bounds__(128, 8) gemv_int8_128_mt_kernel(
        const uint8_t * __restrict__ B, const float * __restrict__ x,
        const half * __restrict__ suh, const half * __restrict__ svh,
        float * __restrict__ y, float * __restrict__ partials, int * __restrict__ counters,
        int k, int n, int nrows, multi_args ma = {}) {
#if !defined(GGML_USE_HIP) && __CUDA_ARCH__ >= 800
    static_assert(M >= 2 && M <= 8 && (K2 == 8 || K2 == 10 || K2 == 12), "gemv_int8_128_mt_kernel config");
    constexpr int BITS   = K2 / 2;
    constexpr int TWORDS = 4 * K2;
    constexpr int PAIRW  = 2 * TWORDS;
    constexpr int CHUNKS = PAIRW / 4;
    constexpr bool REG_K4 = (K2 == 8);
    constexpr int  K4_RING = 4;
    static_assert(SD >= 2 && (TWORDS % 4) == 0 && CHUNKS <= 32, "invalid narrow mt gemv stage config");

    int col_block, k_block, k_blocks;
    bool apply_sigmoid = false;
    if constexpr (MULTI) {
        const int bid = int(blockIdx.x);
        int p = 0;
        while (p + 1 < ma.n_proj && bid >= ma.block_end[p]) ++p;
        const int local = bid - (p > 0 ? ma.block_end[p - 1] : 0);
        B        = ma.weights[p];
        x        = ma.x[p];
        suh      = ma.suh[p];
        svh      = ma.svh[p];
        y        = ma.output[p];
        partials = ma.partials[p];
        counters = ma.counters[p];
        n        = ma.n[p];
        nrows    = ma.nrows[p];
        k_blocks = ma.ksplit[p];
        col_block = local / k_blocks;
        k_block   = local - col_block * k_blocks;
        apply_sigmoid = ma.sigmoid_last && (p == ma.n_proj - 1);
    } else {
        col_block = int(blockIdx.x);
        k_block   = int(blockIdx.y);
        k_blocks  = int(gridDim.y);
    }

    extern __shared__ uint32_t smem[];
    constexpr bool USE_MMA = (M >= 3);
    uint32_t * sh_stage = smem;
    uint32_t * sh_as    = REG_K4 ? smem : (smem + 4 * SD * PAIRW);
    __shared__ float2 sh_gs[M * 32];
    __shared__ float  sh_y[M][128];
    __shared__ bool   sh_last;

    const int warp      = threadIdx.x >> 5;
    const int lane      = threadIdx.x & 31;
    const int kslices   = k / 16;
    const int kb0       = k_block * nrows;
    const int nrows_eff = min(nrows, kslices - kb0);
    const int ng        = nrows_eff >> 3;

    const int ntA = col_block * 8 + warp * 2;
    const uint32_t * B32 = reinterpret_cast<const uint32_t *>(B);
    const uint32_t * bpA = B32 + (size_t(ntA)     * kslices + kb0) * TWORDS;
    const uint32_t * bpB = B32 + (size_t(ntA + 1) * kslices + kb0) * TWORDS;
    uint32_t * sb = sh_stage + warp * (SD * PAIRW);

    [[maybe_unused]] uint32_t pa[K4_RING], pb[K4_RING];
    auto stage_row = [&](int kb) {
        if constexpr (!REG_K4) {
            if (kb < nrows_eff && lane < CHUNKS) {
                const uint32_t * src = lane < TWORDS / 4 ? bpA + size_t(kb) * TWORDS + 4 * lane
                                                         : bpB + size_t(kb) * TWORDS + 4 * (lane - TWORDS / 4);
                cp_async16(sb + (kb % SD) * PAIRW + 4 * lane, src);
            }
            cp_async_commit();
        }
    };
    if constexpr (REG_K4) {
#pragma unroll
        for (int d = 0; d < K4_RING; ++d) {
            pa[d] = d < nrows_eff ? exl3::load_streaming(bpA + size_t(d) * 32 + lane) : 0u;
            pb[d] = d < nrows_eff ? exl3::load_streaming(bpB + size_t(d) * 32 + lane) : 0u;
        }
    } else {
#pragma unroll
        for (int r = 0; r < SD - 1; ++r) stage_row(r);
    }

    const float k_inv = __half2float(__ushort_as_half(0x1eee));
    const float bias  = __half2float(__ushort_as_half(0xc931));
    const float cbias = 1024.0f * k_inv + bias;
    const int total_gm = ng * M;
    const int as_stride_u32 = nrows * 4 + 4;
    for (int gm = warp; gm < total_gm; gm += 4) {
        const int m   = gm / ng;
        const int g   = gm - m * ng;
        const int col = (kb0 + g * 8) * 16 + lane * 4;
        const float4 xv = *reinterpret_cast<const float4 *>(x + size_t(m) * k + col);
        const half2 s01 = *reinterpret_cast<const half2 *>(suh + col);
        const half2 s23 = *reinterpret_cast<const half2 *>(suh + col + 2);
        float v0 = xv.x * __low2float(s01);
        float v1 = xv.y * __high2float(s01);
        float v2 = xv.z * __low2float(s23);
        float v3 = xv.w * __high2float(s23);
        exl3_had::had128(v0, v1, v2, v3, lane);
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
        if constexpr (USE_MMA) {
            const uint32_t pack4 =
                (uint32_t(uint8_t(int8_t(q0)))) |
                (uint32_t(uint8_t(int8_t(q1))) << 8) |
                (uint32_t(uint8_t(int8_t(q2))) << 16) |
                (uint32_t(uint8_t(int8_t(q3))) << 24);
            const int ql  = lane & ~3;
            const int bsh = (lane & 3) * 8;
            const uint32_t r0 = __shfl_sync(0xffffffffu, pack4, ql + 0);
            const uint32_t r1 = __shfl_sync(0xffffffffu, pack4, ql + 1);
            const uint32_t r2 = __shfl_sync(0xffffffffu, pack4, ql + 2);
            const uint32_t r3 = __shfl_sync(0xffffffffu, pack4, ql + 3);
            const uint32_t t4 = ((r0 >> bsh) & 0xFFu)
                              | (((r1 >> bsh) & 0xFFu) << 8)
                              | (((r2 >> bsh) & 0xFFu) << 16)
                              | (((r3 >> bsh) & 0xFFu) << 24);
            sh_as[m * as_stride_u32 + g * 32 + lane] = t4;
        } else {
            *reinterpret_cast<uint4 *>(sh_as + (size_t(m) * nrows + g * 8) * 16 + lane * 4) = make_uint4(
                uint32_t(uint8_t(int8_t(q0))) * 0x01010101u,
                uint32_t(uint8_t(int8_t(q1))) * 0x01010101u,
                uint32_t(uint8_t(int8_t(q2))) * 0x01010101u,
                uint32_t(uint8_t(int8_t(q3))) * 0x01010101u);
        }
        if (lane == 0) sh_gs[m * 32 + g] = make_float2(q * k_inv, q * cbias * float(s));
    }
    __syncthreads();

    if constexpr (!USE_MMA) {
        const int c2 = 2 * (lane & 3);
        const int t0 = lane << 3;
        const int prev_lane = (lane + 31) & 31;
        float fa0[M], fa1[M], fb0[M], fb1[M], bsum[M];
#pragma unroll
        for (int m = 0; m < M; ++m) {
            fa0[m] = 0.0f; fa1[m] = 0.0f; fb0[m] = 0.0f; fb1[m] = 0.0f; bsum[m] = 0.0f;
        }
        for (int g = 0; g < ng; ++g) {
            int ia0[M], ia1[M], ib0[M], ib1[M];
#pragma unroll
            for (int m = 0; m < M; ++m) { ia0[m] = 0; ia1[m] = 0; ib0[m] = 0; ib1[m] = 0; }
            if constexpr (REG_K4) {
#pragma unroll K4_RING
                for (int j = 0; j < 8; ++j) {
                    const int kb = (g << 3) + j;
                    const int sl = j & (K4_RING - 1);
                    const uint32_t ra = pa[sl];
                    const uint32_t rb = pb[sl];
                    if (kb + K4_RING < nrows_eff) {
                        pa[sl] = exl3::load_streaming(bpA + size_t(kb + K4_RING) * 32 + lane);
                        pb[sl] = exl3::load_streaming(bpB + size_t(kb + K4_RING) * 32 + lane);
                    }
                    const uint32_t prevA = __shfl_sync(0xffffffffu, ra, prev_lane);
                    const uint32_t prevB = __shfl_sync(0xffffffffu, rb, prev_lane);
                    uint32_t wA[8], wB[8];
                    extract8_4bits(prevA, ra, wA[0], wA[1], wA[2], wA[3], wA[4], wA[5], wA[6], wA[7]);
                    extract8_4bits(prevB, rb, wB[0], wB[1], wB[2], wB[3], wB[4], wB[5], wB[6], wB[7]);
#pragma unroll
                    for (int i = 0; i < 8; ++i) { wA[i] *= 0x83DCD12Du; wB[i] *= 0x83DCD12Du; }
#pragma unroll
                    for (int m = 0; m < M; ++m) {
                        const uint32_t * as_kb = sh_as + (size_t(m) * nrows + kb) * 16;
                        const uint2 as01 = *reinterpret_cast<const uint2 *>(as_kb + c2);
                        const uint2 as89 = *reinterpret_cast<const uint2 *>(as_kb + c2 + 8);
                        ia0[m] = dp4a_us(wA[0], as01.x, ia0[m]); ia0[m] = dp4a_us(wA[1], as01.y, ia0[m]);
                        ia0[m] = dp4a_us(wA[2], as89.x, ia0[m]); ia0[m] = dp4a_us(wA[3], as89.y, ia0[m]);
                        ia1[m] = dp4a_us(wA[4], as01.x, ia1[m]); ia1[m] = dp4a_us(wA[5], as01.y, ia1[m]);
                        ia1[m] = dp4a_us(wA[6], as89.x, ia1[m]); ia1[m] = dp4a_us(wA[7], as89.y, ia1[m]);
                        ib0[m] = dp4a_us(wB[0], as01.x, ib0[m]); ib0[m] = dp4a_us(wB[1], as01.y, ib0[m]);
                        ib0[m] = dp4a_us(wB[2], as89.x, ib0[m]); ib0[m] = dp4a_us(wB[3], as89.y, ib0[m]);
                        ib1[m] = dp4a_us(wB[4], as01.x, ib1[m]); ib1[m] = dp4a_us(wB[5], as01.y, ib1[m]);
                        ib1[m] = dp4a_us(wB[6], as89.x, ib1[m]); ib1[m] = dp4a_us(wB[7], as89.y, ib1[m]);
                    }
                }
            } else {
#pragma unroll 2
                for (int j = 0; j < 8; ++j) {
                    const int kb = (g << 3) + j;
                    cp_async_wait<SD - 2>();
                    __syncwarp();
                    stage_row(kb + SD - 1);
                    const uint32_t * rowp = sb + (kb % SD) * PAIRW;
                    uint32_t wA[8], wB[8];
                    ext8w_hb<K2>(rowp, t0, wA[0], wA[1], wA[2], wA[3], wA[4], wA[5], wA[6], wA[7]);
                    ext8w_hb<K2>(rowp + TWORDS, t0, wB[0], wB[1], wB[2], wB[3], wB[4], wB[5], wB[6], wB[7]);
#pragma unroll
                    for (int i = 0; i < 8; ++i) { wA[i] *= 0x83DCD12Du; wB[i] *= 0x83DCD12Du; }
#pragma unroll
                    for (int m = 0; m < M; ++m) {
                        const uint32_t * as_kb = sh_as + (size_t(m) * nrows + kb) * 16;
                        const uint2 as01 = *reinterpret_cast<const uint2 *>(as_kb + c2);
                        const uint2 as89 = *reinterpret_cast<const uint2 *>(as_kb + c2 + 8);
                        ia0[m] = dp4a_us(wA[0], as01.x, ia0[m]); ia0[m] = dp4a_us(wA[1], as01.y, ia0[m]);
                        ia0[m] = dp4a_us(wA[2], as89.x, ia0[m]); ia0[m] = dp4a_us(wA[3], as89.y, ia0[m]);
                        ia1[m] = dp4a_us(wA[4], as01.x, ia1[m]); ia1[m] = dp4a_us(wA[5], as01.y, ia1[m]);
                        ia1[m] = dp4a_us(wA[6], as89.x, ia1[m]); ia1[m] = dp4a_us(wA[7], as89.y, ia1[m]);
                        ib0[m] = dp4a_us(wB[0], as01.x, ib0[m]); ib0[m] = dp4a_us(wB[1], as01.y, ib0[m]);
                        ib0[m] = dp4a_us(wB[2], as89.x, ib0[m]); ib0[m] = dp4a_us(wB[3], as89.y, ib0[m]);
                        ib1[m] = dp4a_us(wB[4], as01.x, ib1[m]); ib1[m] = dp4a_us(wB[5], as01.y, ib1[m]);
                        ib1[m] = dp4a_us(wB[6], as89.x, ib1[m]); ib1[m] = dp4a_us(wB[7], as89.y, ib1[m]);
                    }
                }
            }
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const float2 gs = sh_gs[m * 32 + g];
                fa0[m] += gs.x * float(ia0[m]); fa1[m] += gs.x * float(ia1[m]);
                fb0[m] += gs.x * float(ib0[m]); fb1[m] += gs.x * float(ib1[m]);
                bsum[m] += gs.y;
            }
        }
#pragma unroll
        for (int m = 0; m < M; ++m) {
            fa0[m] += __shfl_xor_sync(0xffffffffu, fa0[m], 1); fa0[m] += __shfl_xor_sync(0xffffffffu, fa0[m], 2);
            fa1[m] += __shfl_xor_sync(0xffffffffu, fa1[m], 1); fa1[m] += __shfl_xor_sync(0xffffffffu, fa1[m], 2);
            fb0[m] += __shfl_xor_sync(0xffffffffu, fb0[m], 1); fb0[m] += __shfl_xor_sync(0xffffffffu, fb0[m], 2);
            fb1[m] += __shfl_xor_sync(0xffffffffu, fb1[m], 1); fb1[m] += __shfl_xor_sync(0xffffffffu, fb1[m], 2);
            fa0[m] += bsum[m]; fa1[m] += bsum[m]; fb0[m] += bsum[m]; fb1[m] += bsum[m];
        }
        if (k_blocks == 1) {
            if (!(lane & 3)) {
                const int lc = warp * 32 + (lane >> 2);
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    sh_y[m][lc]      = fa0[m]; sh_y[m][lc + 8]  = fa1[m];
                    sh_y[m][lc + 16] = fb0[m]; sh_y[m][lc + 24] = fb1[m];
                }
            }
            __syncthreads();
        } else {
            if (!(lane & 3)) {
                const int cA = ntA * 16 + (lane >> 2);
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    float * part = partials + (size_t(k_block) * M + m) * n;
                    part[cA]      = fa0[m]; part[cA + 8]  = fa1[m];
                    part[cA + 16] = fb0[m]; part[cA + 24] = fb1[m];
                }
            }
            __threadfence();
            __syncthreads();
            if (threadIdx.x == 0) sh_last = atomicAdd(counters + col_block, 1) == k_blocks - 1;
            __syncthreads();
            if (!sh_last) return;
            __threadfence();
            const int col = col_block * 128 + threadIdx.x;
#pragma unroll
            for (int m = 0; m < M; ++m) {
                float v = 0.0f;
                for (int sl = 0; sl < k_blocks; ++sl) v += __ldcg(partials + (size_t(sl) * M + m) * n + col);
                sh_y[m][threadIdx.x] = v;
            }
            if (threadIdx.x == 0) counters[col_block] = 0;
            __syncthreads();
        }
    } else {
    const int mma_p   = lane >> 2; // 0..7 activation plane for B operand
    const int mma_j   = lane & 3;
    const int mma_t0  = (lane >> 2) * 32 + ((lane & 3) >> 1) * 8 + (lane & 1);
    const int p0      = (lane & 3) * 2;
    const int p1      = p0 + 1;

    // Loop-invariant weight extraction metadata (hoisted out of g/j inner loops).
    [[maybe_unused]] int  k4_lo[2], k4_hi[2];
    [[maybe_unused]] bool k4_odd = false;
    [[maybe_unused]] int  idx0[2], idx1[2], idx2[2];
    [[maybe_unused]] int  s0_a[2], s0_b[2], s1_a[2], s1_b[2];
    [[maybe_unused]] bool same_l0[2], same_f1[2], same_l1[2];
    if constexpr (REG_K4) {
        const int q0 = (lane >> 2) * 4 + ((lane & 3) >> 1);
        k4_lo[0] = q0 & 31;
        k4_hi[0] = (q0 + 31) & 31;
        k4_lo[1] = (q0 + 2) & 31;
        k4_hi[1] = (q0 + 1) & 31;
        k4_odd   = (lane & 1) != 0;
    } else {
#pragma unroll
        for (int gg = 0; gg < 2; ++gg) {
            const int t    = mma_t0 + gg * 16;
            const int end0 = (t + 259) * BITS;
            const int f0   = (end0 - 2 * BITS - 16) / 32;
            const int l0   = (end0 - 1) / 32;
            const int sh0  = (l0 + 1) * 32 - end0;
            const int end1 = (t + 263) * BITS;
            const int f1   = (end1 - 2 * BITS - 16) / 32;
            const int l1   = (end1 - 1) / 32;
            const int sh1  = (l1 + 1) * 32 - end1;
            idx0[gg]    = f0 % TWORDS;
            idx1[gg]    = (f0 + 1) % TWORDS;
            idx2[gg]    = (f0 + 2) % TWORDS;
            same_l0[gg] = (l0 == f0);
            same_f1[gg] = (f1 == f0);
            same_l1[gg] = (l1 == f0 + 1);
            s0_a[gg]    = sh0 + 2 * BITS;
            s0_b[gg]    = sh0;
            s1_a[gg]    = sh1 + 2 * BITS;
            s1_b[gg]    = sh1;
        }
    }

    float facc[2][4] = {};
    float bsum0 = 0.0f, bsum1 = 0.0f;

    for (int g = 0; g < ng; ++g) {
        int acc[2][4] = {};
        if constexpr (REG_K4) {
#pragma unroll K4_RING
            for (int j = 0; j < 8; ++j) {
                const int kb = (g << 3) + j;
                const int sl = j & (K4_RING - 1);
                const uint32_t ra = pa[sl];
                const uint32_t rb = pb[sl];
                if (kb + K4_RING < nrows_eff) {
                    pa[sl] = exl3::load_streaming(bpA + size_t(kb + K4_RING) * 32 + lane);
                    pb[sl] = exl3::load_streaming(bpB + size_t(kb + K4_RING) * 32 + lane);
                }
                uint32_t b00 = 0u, b01 = 0u, b10 = 0u, b11 = 0u;
                if (mma_p < M) {
                    const uint32_t q4 = sh_as[mma_p * as_stride_u32 + kb * 4 + mma_j];
                    b00 = __byte_perm(q4, 0u, 0x0000);
                    b01 = __byte_perm(q4, 0u, 0x1111);
                    b10 = __byte_perm(q4, 0u, 0x2222);
                    b11 = __byte_perm(q4, 0u, 0x3333);
                }
#pragma unroll
                for (int tile = 0; tile < 2; ++tile) {
                    const uint32_t cur = (tile == 0) ? ra : rb;
                    uint32_t dec[2][4];
#pragma unroll
                    for (int gg = 0; gg < 2; ++gg) {
                        const uint32_t lo  = __shfl_sync(0xffffffffu, cur, k4_lo[gg]);
                        const uint32_t hi  = __shfl_sync(0xffffffffu, cur, k4_hi[gg]);
                        const uint32_t xlo = k4_odd ? lo : __funnelshift_r(lo, hi, 4);
                        const uint32_t xhi = k4_odd ? hi : (hi >> 4);
                        dec[0][2 * gg + 0] = (__funnelshift_r(xlo, xhi, 24) & 65535u) * 0x83DCD12Du;
                        dec[1][2 * gg + 0] = (xlo >> 16) * 0x83DCD12Du;
                        dec[0][2 * gg + 1] = __byte_perm(xlo, 0u, 0x4421) * 0x83DCD12Du;
                        dec[1][2 * gg + 1] = (xlo & 65535u) * 0x83DCD12Du;
                    }
                    int * d = acc[tile];
                    asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                        : "r"(dec[0][0]), "r"(dec[0][1]), "r"(dec[0][2]), "r"(dec[0][3]), "r"(b00), "r"(b01));
                    asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                        : "r"(dec[1][0]), "r"(dec[1][1]), "r"(dec[1][2]), "r"(dec[1][3]), "r"(b10), "r"(b11));
                }
            }
        } else {
#pragma unroll 2
            for (int j = 0; j < 8; ++j) {
                const int kb = (g << 3) + j;
                cp_async_wait<SD - 2>();
                __syncwarp();
                stage_row(kb + SD - 1);
                const uint32_t * rowp = sb + (kb % SD) * PAIRW;
                uint32_t b00 = 0u, b01 = 0u, b10 = 0u, b11 = 0u;
                if (mma_p < M) {
                    const uint32_t q4 = sh_as[mma_p * as_stride_u32 + kb * 4 + mma_j];
                    b00 = __byte_perm(q4, 0u, 0x0000);
                    b01 = __byte_perm(q4, 0u, 0x1111);
                    b10 = __byte_perm(q4, 0u, 0x2222);
                    b11 = __byte_perm(q4, 0u, 0x3333);
                }
#pragma unroll
                for (int tile = 0; tile < 2; ++tile) {
                    const uint32_t * rtile = rowp + tile * TWORDS;
                    uint32_t dec[2][4];
#pragma unroll
                    for (int gg = 0; gg < 2; ++gg) {
                        const uint32_t w0  = rtile[idx0[gg]];
                        const uint32_t w1  = rtile[idx1[gg]];
                        const uint32_t w2  = rtile[idx2[gg]];
                        const uint32_t lo0 = same_l0[gg] ? w0 : w1;
                        const uint32_t hi1 = same_f1[gg] ? w0 : w1;
                        const uint32_t lo1 = same_l1[gg] ? w1 : w2;
                        dec[0][2 * gg + 0] = (exl3::fshift(lo0, w0,  s0_a[gg]) & 65535u) * 0x83DCD12Du;
                        dec[1][2 * gg + 0] = (exl3::fshift(lo0, w0,  s0_b[gg]) & 65535u) * 0x83DCD12Du;
                        dec[0][2 * gg + 1] = (exl3::fshift(lo1, hi1, s1_a[gg]) & 65535u) * 0x83DCD12Du;
                        dec[1][2 * gg + 1] = (exl3::fshift(lo1, hi1, s1_b[gg]) & 65535u) * 0x83DCD12Du;
                    }
                    int * d = acc[tile];
                    asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                        : "r"(dec[0][0]), "r"(dec[0][1]), "r"(dec[0][2]), "r"(dec[0][3]), "r"(b00), "r"(b01));
                    asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                        : "r"(dec[1][0]), "r"(dec[1][1]), "r"(dec[1][2]), "r"(dec[1][3]), "r"(b10), "r"(b11));
                }
            }
        }
        const float2 gs0 = (p0 < M) ? sh_gs[p0 * 32 + g] : make_float2(0.0f, 0.0f);
        const float2 gs1 = (p1 < M) ? sh_gs[p1 * 32 + g] : make_float2(0.0f, 0.0f);
        facc[0][0] += gs0.x * float(acc[0][0]); facc[0][2] += gs0.x * float(acc[0][2]);
        facc[0][1] += gs1.x * float(acc[0][1]); facc[0][3] += gs1.x * float(acc[0][3]);
        facc[1][0] += gs0.x * float(acc[1][0]); facc[1][2] += gs0.x * float(acc[1][2]);
        facc[1][1] += gs1.x * float(acc[1][1]); facc[1][3] += gs1.x * float(acc[1][3]);
        bsum0 += gs0.y;
        bsum1 += gs1.y;
    }

    const int c_lo = lane >> 2;
    if (k_blocks == 1) {
        const int lc = warp * 32 + c_lo;
        if (p0 < M) {
            sh_y[p0][lc]      = facc[0][0] + bsum0; sh_y[p0][lc + 8]  = facc[0][2] + bsum0;
            sh_y[p0][lc + 16] = facc[1][0] + bsum0; sh_y[p0][lc + 24] = facc[1][2] + bsum0;
        }
        if (p1 < M) {
            sh_y[p1][lc]      = facc[0][1] + bsum1; sh_y[p1][lc + 8]  = facc[0][3] + bsum1;
            sh_y[p1][lc + 16] = facc[1][1] + bsum1; sh_y[p1][lc + 24] = facc[1][3] + bsum1;
        }
        __syncthreads();
    } else {
        const int cA = ntA * 16 + c_lo;
        if (p0 < M) {
            float * part = partials + (size_t(k_block) * M + p0) * n;
            part[cA]      = facc[0][0] + bsum0; part[cA + 8]  = facc[0][2] + bsum0;
            part[cA + 16] = facc[1][0] + bsum0; part[cA + 24] = facc[1][2] + bsum0;
        }
        if (p1 < M) {
            float * part = partials + (size_t(k_block) * M + p1) * n;
            part[cA]      = facc[0][1] + bsum1; part[cA + 8]  = facc[0][3] + bsum1;
            part[cA + 16] = facc[1][1] + bsum1; part[cA + 24] = facc[1][3] + bsum1;
        }
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) {
            sh_last = atomicAdd(counters + col_block, 1) == k_blocks - 1;
        }
        __syncthreads();
        if (!sh_last) return;
        __threadfence();

        const int col = col_block * 128 + threadIdx.x;
#pragma unroll
        for (int m = 0; m < M; ++m) {
            float v = 0.0f;
            for (int sl = 0; sl < k_blocks; ++sl) {
                v += __ldcg(partials + (size_t(sl) * M + m) * n + col);
            }
            sh_y[m][threadIdx.x] = v;
        }
        if (threadIdx.x == 0) counters[col_block] = 0;
        __syncthreads();
    }
    }

    for (int m = warp; m < M; m += 4) {
        const int c = lane * 4;
        float v0 = sh_y[m][c], v1 = sh_y[m][c + 1], v2 = sh_y[m][c + 2], v3 = sh_y[m][c + 3];
        exl3_had::had128(v0, v1, v2, v3, lane);
        const int gc = col_block * 128 + c;
        const half2 s01 = *reinterpret_cast<const half2 *>(svh + gc);
        const half2 s23 = *reinterpret_cast<const half2 *>(svh + gc + 2);
        float o0 = v0 * exl3_had::SCALE * __low2float(s01);
        float o1 = v1 * exl3_had::SCALE * __high2float(s01);
        float o2 = v2 * exl3_had::SCALE * __low2float(s23);
        float o3 = v3 * exl3_had::SCALE * __high2float(s23);
        if constexpr (MULTI) {
            if (apply_sigmoid) {
                o0 = 1.0f / (1.0f + expf(-o0));
                o1 = 1.0f / (1.0f + expf(-o1));
                o2 = 1.0f / (1.0f + expf(-o2));
                o3 = 1.0f / (1.0f + expf(-o3));
            }
        }
        *reinterpret_cast<float4 *>(y + size_t(m) * n + gc) = make_float4(o0, o1, o2, o3);
    }
#else
    GGML_UNUSED_VARS(B, x, suh, svh, y, partials, counters, k, n, nrows, ma);
    NO_DEVICE_CODE;
#endif
}

// Multi-token (M = 2..8) mixed-K (K=5 and K=6) multi-projection dense GEMV kernel with optional
// inline relu_clamp^2 input activation using Ampere+ INT8 Tensor Core mma.sync.aligned.m16n8k32.
template <int M, int SD = 4>
__global__ void __launch_bounds__(128, 8) gemv_int8_128_mt_mix56_kernel(
        int k, multi_args ma) {
#if !defined(GGML_USE_HIP) && __CUDA_ARCH__ >= 800
    static_assert(M >= 2 && M <= 8, "gemv_int8_128_mt_mix56_kernel supports M=2..8");
    extern __shared__ uint32_t smem[];
    __shared__ float2 sh_gs[M * 32];
    __shared__ float  sh_y[M][128];
    __shared__ bool   sh_last;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int bid  = int(blockIdx.x);
    int p = 0;
    while (p + 1 < ma.n_proj && bid >= ma.block_end[p]) ++p;
    const int local    = bid - (p > 0 ? ma.block_end[p - 1] : 0);
    const uint8_t * B        = ma.weights[p];
    const float   * x        = ma.x[p];
    const half    * suh      = ma.suh[p];
    const half    * svh      = ma.svh[p];
    float         * y        = ma.output[p];
    float         * partials = ma.partials[p];
    int           * counters = ma.counters[p];
    const int       kp       = ma.k[p];
    const int       n        = ma.n[p];
    const int       nrows    = ma.nrows[p];
    const int       k_blocks = ma.ksplit[p];
    const float     rc_lim   = ma.relu_clamp[p];
    const bool      is5      = (ma.bits[p] == 5);
    const int       col_block = local / k_blocks;
    const int       k_block   = local - col_block * k_blocks;
    const bool      apply_sigmoid = ma.sigmoid_last && (p == ma.n_proj - 1);

    const int twords  = is5 ? 40 : 48;
    const int pairw   = twords * 2;
    const int chunks  = pairw >> 2;
    const int hchunks = twords >> 2;

    constexpr bool USE_MMA = (M >= 3);
    uint32_t * sh_stage = smem;
    uint32_t * sh_as    = smem + 4 * SD * 96;

    const int kslices   = kp / 16;
    const int kb0       = k_block * nrows;
    const int nrows_eff = min(nrows, kslices - kb0);
    const int ng        = nrows_eff >> 3;

    const int ntA = col_block * 8 + warp * 2;
    const uint32_t * B32 = reinterpret_cast<const uint32_t *>(B);
    const uint32_t * bpA = B32 + (size_t(ntA)     * kslices + kb0) * twords;
    const uint32_t * bpB = B32 + (size_t(ntA + 1) * kslices + kb0) * twords;
    uint32_t * sb = sh_stage + warp * (SD * pairw);

    auto stage_row = [&](int kb) {
        if (kb < nrows_eff && lane < chunks) {
            const uint32_t * src = lane < hchunks ? bpA + size_t(kb) * twords + 4 * lane
                                                  : bpB + size_t(kb) * twords + 4 * (lane - hchunks);
            cp_async16(sb + (kb % SD) * pairw + 4 * lane, src);
        }
        cp_async_commit();
    };
#pragma unroll
    for (int r = 0; r < SD - 1; ++r) stage_row(r);

    const float k_inv  = __half2float(__ushort_as_half(0x1eee));
    const float bias   = __half2float(__ushort_as_half(0xc931));
    const float cbias  = 1024.0f * k_inv + bias;
    const float inv_rc = rc_lim > 0.0f ? (1.0f / rc_lim) : 0.0f;
    const int total_gm = ng * M;
    const int as_stride_u32 = nrows * 4 + 4;
    for (int gm = warp; gm < total_gm; gm += 4) {
        const int m   = gm / ng;
        const int g   = gm - m * ng;
        const int col = (kb0 + g * 8) * 16 + lane * 4;
        float4 xv = *reinterpret_cast<const float4 *>(x + size_t(m) * kp + col);
        if (rc_lim > 0.0f) {
            auto rcs = [&](float v) {
                float u = rc_lim * tanhf(v * inv_rc);
                return u > 0.0f ? (u * u) : 0.0f;
            };
            xv.x = rcs(xv.x);
            xv.y = rcs(xv.y);
            xv.z = rcs(xv.z);
            xv.w = rcs(xv.w);
        }
        const half2 s01 = *reinterpret_cast<const half2 *>(suh + col);
        const half2 s23 = *reinterpret_cast<const half2 *>(suh + col + 2);
        float v0 = xv.x * __low2float(s01);
        float v1 = xv.y * __high2float(s01);
        float v2 = xv.z * __low2float(s23);
        float v3 = xv.w * __high2float(s23);
        exl3_had::had128(v0, v1, v2, v3, lane);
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
        if constexpr (USE_MMA) {
            const uint32_t pack4 =
                (uint32_t(uint8_t(int8_t(q0)))) |
                (uint32_t(uint8_t(int8_t(q1))) << 8) |
                (uint32_t(uint8_t(int8_t(q2))) << 16) |
                (uint32_t(uint8_t(int8_t(q3))) << 24);
            const int ql  = lane & ~3;
            const int bsh = (lane & 3) * 8;
            const uint32_t r0 = __shfl_sync(0xffffffffu, pack4, ql + 0);
            const uint32_t r1 = __shfl_sync(0xffffffffu, pack4, ql + 1);
            const uint32_t r2 = __shfl_sync(0xffffffffu, pack4, ql + 2);
            const uint32_t r3 = __shfl_sync(0xffffffffu, pack4, ql + 3);
            const uint32_t t4 = ((r0 >> bsh) & 0xFFu)
                              | (((r1 >> bsh) & 0xFFu) << 8)
                              | (((r2 >> bsh) & 0xFFu) << 16)
                              | (((r3 >> bsh) & 0xFFu) << 24);
            sh_as[m * as_stride_u32 + g * 32 + lane] = t4;
        } else {
            *reinterpret_cast<uint4 *>(sh_as + (size_t(m) * nrows + g * 8) * 16 + lane * 4) = make_uint4(
                uint32_t(uint8_t(int8_t(q0))) * 0x01010101u,
                uint32_t(uint8_t(int8_t(q1))) * 0x01010101u,
                uint32_t(uint8_t(int8_t(q2))) * 0x01010101u,
                uint32_t(uint8_t(int8_t(q3))) * 0x01010101u);
        }
        if (lane == 0) sh_gs[m * 32 + g] = make_float2(q * k_inv, q * cbias * float(s));
    }
    __syncthreads();

    if constexpr (!USE_MMA) {
        const int c2 = 2 * (lane & 3);
        const int t0 = lane << 3;
        float fa0[M], fa1[M], fb0[M], fb1[M], bsum[M];
#pragma unroll
        for (int m = 0; m < M; ++m) {
            fa0[m] = 0.0f; fa1[m] = 0.0f; fb0[m] = 0.0f; fb1[m] = 0.0f; bsum[m] = 0.0f;
        }
        for (int g = 0; g < ng; ++g) {
            int ia0[M], ia1[M], ib0[M], ib1[M];
#pragma unroll
            for (int m = 0; m < M; ++m) { ia0[m] = 0; ia1[m] = 0; ib0[m] = 0; ib1[m] = 0; }
#pragma unroll 2
            for (int j = 0; j < 8; ++j) {
                const int kb = (g << 3) + j;
                cp_async_wait<SD - 2>();
                __syncwarp();
                stage_row(kb + SD - 1);
                const uint32_t * rowp = sb + (kb % SD) * pairw;
                uint32_t wA[8], wB[8];
                if (is5) {
                    ext8w<5>(rowp, t0, wA[0], wA[1], wA[2], wA[3], wA[4], wA[5], wA[6], wA[7]);
                    ext8w<5>(rowp + 40, t0, wB[0], wB[1], wB[2], wB[3], wB[4], wB[5], wB[6], wB[7]);
                } else {
                    ext8w<6>(rowp, t0, wA[0], wA[1], wA[2], wA[3], wA[4], wA[5], wA[6], wA[7]);
                    ext8w<6>(rowp + 48, t0, wB[0], wB[1], wB[2], wB[3], wB[4], wB[5], wB[6], wB[7]);
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) { wA[i] *= 0x83DCD12Du; wB[i] *= 0x83DCD12Du; }
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    const uint32_t * as_kb = sh_as + (size_t(m) * nrows + kb) * 16;
                    const uint2 as01 = *reinterpret_cast<const uint2 *>(as_kb + c2);
                    const uint2 as89 = *reinterpret_cast<const uint2 *>(as_kb + c2 + 8);
                    ia0[m] = dp4a_us(wA[0], as01.x, ia0[m]); ia0[m] = dp4a_us(wA[1], as01.y, ia0[m]);
                    ia0[m] = dp4a_us(wA[2], as89.x, ia0[m]); ia0[m] = dp4a_us(wA[3], as89.y, ia0[m]);
                    ia1[m] = dp4a_us(wA[4], as01.x, ia1[m]); ia1[m] = dp4a_us(wA[5], as01.y, ia1[m]);
                    ia1[m] = dp4a_us(wA[6], as89.x, ia1[m]); ia1[m] = dp4a_us(wA[7], as89.y, ia1[m]);
                    ib0[m] = dp4a_us(wB[0], as01.x, ib0[m]); ib0[m] = dp4a_us(wB[1], as01.y, ib0[m]);
                    ib0[m] = dp4a_us(wB[2], as89.x, ib0[m]); ib0[m] = dp4a_us(wB[3], as89.y, ib0[m]);
                    ib1[m] = dp4a_us(wB[4], as01.x, ib1[m]); ib1[m] = dp4a_us(wB[5], as01.y, ib1[m]);
                    ib1[m] = dp4a_us(wB[6], as89.x, ib1[m]); ib1[m] = dp4a_us(wB[7], as89.y, ib1[m]);
                }
            }
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const float2 gs = sh_gs[m * 32 + g];
                fa0[m] += gs.x * float(ia0[m]); fa1[m] += gs.x * float(ia1[m]);
                fb0[m] += gs.x * float(ib0[m]); fb1[m] += gs.x * float(ib1[m]);
                bsum[m] += gs.y;
            }
        }
#pragma unroll
        for (int m = 0; m < M; ++m) {
            fa0[m] += __shfl_xor_sync(0xffffffffu, fa0[m], 1); fa0[m] += __shfl_xor_sync(0xffffffffu, fa0[m], 2);
            fa1[m] += __shfl_xor_sync(0xffffffffu, fa1[m], 1); fa1[m] += __shfl_xor_sync(0xffffffffu, fa1[m], 2);
            fb0[m] += __shfl_xor_sync(0xffffffffu, fb0[m], 1); fb0[m] += __shfl_xor_sync(0xffffffffu, fb0[m], 2);
            fb1[m] += __shfl_xor_sync(0xffffffffu, fb1[m], 1); fb1[m] += __shfl_xor_sync(0xffffffffu, fb1[m], 2);
            fa0[m] += bsum[m]; fa1[m] += bsum[m]; fb0[m] += bsum[m]; fb1[m] += bsum[m];
        }
        if (k_blocks == 1) {
            if (!(lane & 3)) {
                const int lc = warp * 32 + (lane >> 2);
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    sh_y[m][lc]      = fa0[m]; sh_y[m][lc + 8]  = fa1[m];
                    sh_y[m][lc + 16] = fb0[m]; sh_y[m][lc + 24] = fb1[m];
                }
            }
            __syncthreads();
        } else {
            if (!(lane & 3)) {
                const int cA = ntA * 16 + (lane >> 2);
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    float * part = partials + (size_t(k_block) * M + m) * n;
                    part[cA]      = fa0[m]; part[cA + 8]  = fa1[m];
                    part[cA + 16] = fb0[m]; part[cA + 24] = fb1[m];
                }
            }
            __threadfence();
            __syncthreads();
            if (threadIdx.x == 0) sh_last = atomicAdd(counters + col_block, 1) == k_blocks - 1;
            __syncthreads();
            if (!sh_last) return;
            __threadfence();
            const int col = col_block * 128 + threadIdx.x;
#pragma unroll
            for (int m = 0; m < M; ++m) {
                float v = 0.0f;
                for (int sl = 0; sl < k_blocks; ++sl) v += __ldcg(partials + (size_t(sl) * M + m) * n + col);
                sh_y[m][threadIdx.x] = v;
            }
            if (threadIdx.x == 0) counters[col_block] = 0;
            __syncthreads();
        }
    } else {
    const int mma_p   = lane >> 2;
    const int mma_j   = lane & 3;
    const int mma_t0  = (lane >> 2) * 32 + ((lane & 3) >> 1) * 8 + (lane & 1);
    const int p0      = (lane & 3) * 2;
    const int p1      = p0 + 1;

    // Precompute 3-word SMEM load indices and shifts once per thread (removes %40/%48 and inner is5 branch).
    const int b_p = is5 ? 5 : 6;
    int idx0[2], idx1[2], idx2[2];
    int s0_a[2], s0_b[2], s1_a[2], s1_b[2];
    bool same_l0[2], same_f1[2], same_l1[2];
#pragma unroll
    for (int gg = 0; gg < 2; ++gg) {
        const int t    = mma_t0 + gg * 16;
        const int end0 = (t + 259) * b_p;
        const int f0   = (end0 - 2 * b_p - 16) / 32;
        const int l0   = (end0 - 1) / 32;
        const int sh0  = (l0 + 1) * 32 - end0;
        const int end1 = (t + 263) * b_p;
        const int f1   = (end1 - 2 * b_p - 16) / 32;
        const int l1   = (end1 - 1) / 32;
        const int sh1  = (l1 + 1) * 32 - end1;
        idx0[gg]    = f0 % twords;
        idx1[gg]    = (f0 + 1) % twords;
        idx2[gg]    = (f0 + 2) % twords;
        same_l0[gg] = (l0 == f0);
        same_f1[gg] = (f1 == f0);
        same_l1[gg] = (l1 == f0 + 1);
        s0_a[gg]    = sh0 + 2 * b_p;
        s0_b[gg]    = sh0;
        s1_a[gg]    = sh1 + 2 * b_p;
        s1_b[gg]    = sh1;
    }

    float facc[2][4] = {};
    float bsum0 = 0.0f, bsum1 = 0.0f;

    for (int g = 0; g < ng; ++g) {
        int acc[2][4] = {};
#pragma unroll 2
        for (int j = 0; j < 8; ++j) {
            const int kb = (g << 3) + j;
            cp_async_wait<SD - 2>();
            __syncwarp();
            stage_row(kb + SD - 1);
            const uint32_t * rowp = sb + (kb % SD) * pairw;
            uint32_t b00 = 0u, b01 = 0u, b10 = 0u, b11 = 0u;
            if (mma_p < M) {
                const uint32_t q4 = sh_as[mma_p * as_stride_u32 + kb * 4 + mma_j];
                b00 = __byte_perm(q4, 0u, 0x0000);
                b01 = __byte_perm(q4, 0u, 0x1111);
                b10 = __byte_perm(q4, 0u, 0x2222);
                b11 = __byte_perm(q4, 0u, 0x3333);
            }
#pragma unroll
            for (int tile = 0; tile < 2; ++tile) {
                const uint32_t * rtile = rowp + tile * twords;
                uint32_t dec[2][4];
#pragma unroll
                for (int gg = 0; gg < 2; ++gg) {
                    const uint32_t w0  = rtile[idx0[gg]];
                    const uint32_t w1  = rtile[idx1[gg]];
                    const uint32_t w2  = rtile[idx2[gg]];
                    const uint32_t lo0 = same_l0[gg] ? w0 : w1;
                    const uint32_t hi1 = same_f1[gg] ? w0 : w1;
                    const uint32_t lo1 = same_l1[gg] ? w1 : w2;
                    dec[0][2 * gg + 0] = (exl3::fshift(lo0, w0,  s0_a[gg]) & 65535u) * 0x83DCD12Du;
                    dec[1][2 * gg + 0] = (exl3::fshift(lo0, w0,  s0_b[gg]) & 65535u) * 0x83DCD12Du;
                    dec[0][2 * gg + 1] = (exl3::fshift(lo1, hi1, s1_a[gg]) & 65535u) * 0x83DCD12Du;
                    dec[1][2 * gg + 1] = (exl3::fshift(lo1, hi1, s1_b[gg]) & 65535u) * 0x83DCD12Du;
                }
                int * d = acc[tile];
                asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                    : "r"(dec[0][0]), "r"(dec[0][1]), "r"(dec[0][2]), "r"(dec[0][3]), "r"(b00), "r"(b01));
                asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                    : "r"(dec[1][0]), "r"(dec[1][1]), "r"(dec[1][2]), "r"(dec[1][3]), "r"(b10), "r"(b11));
            }
        }
        const float2 gs0 = (p0 < M) ? sh_gs[p0 * 32 + g] : make_float2(0.0f, 0.0f);
        const float2 gs1 = (p1 < M) ? sh_gs[p1 * 32 + g] : make_float2(0.0f, 0.0f);
        facc[0][0] += gs0.x * float(acc[0][0]); facc[0][2] += gs0.x * float(acc[0][2]);
        facc[0][1] += gs1.x * float(acc[0][1]); facc[0][3] += gs1.x * float(acc[0][3]);
        facc[1][0] += gs0.x * float(acc[1][0]); facc[1][2] += gs0.x * float(acc[1][2]);
        facc[1][1] += gs1.x * float(acc[1][1]); facc[1][3] += gs1.x * float(acc[1][3]);
        bsum0 += gs0.y;
        bsum1 += gs1.y;
    }

    const int c_lo = lane >> 2;
    if (k_blocks == 1) {
        const int lc = warp * 32 + c_lo;
        if (p0 < M) {
            sh_y[p0][lc]      = facc[0][0] + bsum0; sh_y[p0][lc + 8]  = facc[0][2] + bsum0;
            sh_y[p0][lc + 16] = facc[1][0] + bsum0; sh_y[p0][lc + 24] = facc[1][2] + bsum0;
        }
        if (p1 < M) {
            sh_y[p1][lc]      = facc[0][1] + bsum1; sh_y[p1][lc + 8]  = facc[0][3] + bsum1;
            sh_y[p1][lc + 16] = facc[1][1] + bsum1; sh_y[p1][lc + 24] = facc[1][3] + bsum1;
        }
        __syncthreads();
    } else {
        const int cA = ntA * 16 + c_lo;
        if (p0 < M) {
            float * part = partials + (size_t(k_block) * M + p0) * n;
            part[cA]      = facc[0][0] + bsum0; part[cA + 8]  = facc[0][2] + bsum0;
            part[cA + 16] = facc[1][0] + bsum0; part[cA + 24] = facc[1][2] + bsum0;
        }
        if (p1 < M) {
            float * part = partials + (size_t(k_block) * M + p1) * n;
            part[cA]      = facc[0][1] + bsum1; part[cA + 8]  = facc[0][3] + bsum1;
            part[cA + 16] = facc[1][1] + bsum1; part[cA + 24] = facc[1][3] + bsum1;
        }
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) {
            sh_last = atomicAdd(counters + col_block, 1) == k_blocks - 1;
        }
        __syncthreads();
        if (!sh_last) return;
        __threadfence();

        const int col = col_block * 128 + threadIdx.x;
#pragma unroll
        for (int m = 0; m < M; ++m) {
            float v = 0.0f;
            for (int sl = 0; sl < k_blocks; ++sl) {
                v += __ldcg(partials + (size_t(sl) * M + m) * n + col);
            }
            sh_y[m][threadIdx.x] = v;
        }
        if (threadIdx.x == 0) counters[col_block] = 0;
        __syncthreads();
    }
    }

    for (int m = warp; m < M; m += 4) {
        const int c = lane * 4;
        float v0 = sh_y[m][c], v1 = sh_y[m][c + 1], v2 = sh_y[m][c + 2], v3 = sh_y[m][c + 3];
        exl3_had::had128(v0, v1, v2, v3, lane);
        const int gc = col_block * 128 + c;
        const half2 s01 = *reinterpret_cast<const half2 *>(svh + gc);
        const half2 s23 = *reinterpret_cast<const half2 *>(svh + gc + 2);
        float o0 = v0 * exl3_had::SCALE * __low2float(s01);
        float o1 = v1 * exl3_had::SCALE * __high2float(s01);
        float o2 = v2 * exl3_had::SCALE * __low2float(s23);
        float o3 = v3 * exl3_had::SCALE * __high2float(s23);
        if (apply_sigmoid) {
            o0 = 1.0f / (1.0f + expf(-o0));
            o1 = 1.0f / (1.0f + expf(-o1));
            o2 = 1.0f / (1.0f + expf(-o2));
            o3 = 1.0f / (1.0f + expf(-o3));
        }
        *reinterpret_cast<float4 *>(y + size_t(m) * n + gc) = make_float4(o0, o1, o2, o3);
    }
#else
    GGML_UNUSED_VARS(k, ma);
    NO_DEVICE_CODE;
#endif
}

} // namespace exl3_int8
