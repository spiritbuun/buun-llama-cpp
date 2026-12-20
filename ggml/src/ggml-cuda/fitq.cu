// FITQ 1.0 native CUDA execution (packed t2..t6 + plain8, 2D dense + 3D mixed-code MoE).
// Tile bitstreams and codebooks follow FITQ 1.0 SPEC §5-§7.
#include "fitq.cuh"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

#if !defined(GGML_USE_HIP)

namespace {

// GGML_FITQ_ACT: "f16" = W*A16 (FP16 activations, no INT8 act quant); default ("int8") = W*A8 (INT8 act quant + dp4a decode)
static bool fitq_use_int8_act() {
    static const bool use_i8 = [] {
        const char * e = getenv("GGML_FITQ_ACT");
        if (e && (strcmp(e, "f16") == 0 || strcmp(e, "f32") == 0 || strcmp(e, "0") == 0)) {
            return false;
        }
        return true;
    }();
    return use_i8;
}

constexpr int FITQ_GEMV_MAX_M     = 4;
constexpr int FITQ_MOE_FAST_PAIRS = 64;
constexpr int FITQ_ROT_TILE_CAP   = 8192;

// ---- Device FITQ 1.0 step decoder (1 step t in 0..63 -> 4 packed uint8 values in uint32) ----

template <int WORDS>
__device__ __forceinline__ uint32_t fitq_win32(const uint32_t * __restrict__ w, int e) {
    const int nbits = 32 * WORDS;
    const int b = ((e - 32) % nbits + nbits) % nbits;
    const int i0 = b >> 5;
    const int r  = b & 31;
    return r == 0 ? w[i0] : __funnelshift_l(w[(i0 + 1) % WORDS], w[i0], r);
}

__device__ __forceinline__ uint32_t fitq_syav_val(uint32_t x, int p) {
    const uint32_t k = (p == 0) ? 0x229C08B7u : (p == 1) ? 0x1721C301u : (p == 2) ? 0x1CBE79B1u : 0xEF93FDEDu;
    const uint32_t r1 = x * k;
    return (r1 & 0x87878787u) * 0x11u + r1;
}

__device__ __forceinline__ uint32_t fitq_fq10_k0(int p) {
    return (p == 0) ? 0xA4B0A0D3u : (p == 1) ? 0x56A38BFBu : (p == 2) ? 0x67BC822Du : 0xED744423u;
}
__device__ __forceinline__ uint32_t fitq_fq10_k1(int p) {
    return (p == 0) ? 0xCA260199u : (p == 1) ? 0xE0A3BAE7u : (p == 2) ? 0x30541CA5u : 0x6764AA37u;
}

template <int CODE>
__device__ __forceinline__ uint32_t fitq_decode_step(const uint32_t * __restrict__ w, int t) {
    const int p = t & 3;
    if constexpr (CODE == GGML_FITQ_CODE_T2) {
        return fitq_syav_val(fitq_win32<16>(w, (t + 1) * 8), p);
    } else if constexpr (CODE == GGML_FITQ_CODE_T2P5) {
        return fitq_syav_val(fitq_win32<20>(w, (t + 1) * 10), p);
    } else if constexpr (CODE == GGML_FITQ_CODE_T3) {
        return fitq_syav_val(fitq_win32<24>(w, (t + 1) * 12), p);
    } else if constexpr (CODE == GGML_FITQ_CODE_T3P5) {
        // L=24, kS_c=6, W_C=12, f_bits=2, Q2, SC=1, D=4
        const uint32_t x  = fitq_win32<12>(w, (t + 1) * 6) & 0x00FFFFFFu;
        const uint32_t a  = x * fitq_fq10_k0(p);
        const uint32_t cv = (a & 0x0F0F0F0Fu) + ((a >> 4) & 0x0F0F0F0Fu);
        const uint32_t fv = (w[12 + (t >> 2)] >> (2 * p)) & 0x03030303u;
        return cv + 4u * fv;
    } else if constexpr (CODE == GGML_FITQ_CODE_T4) {
        // L=32, kS_c=8, W_C=16, f_bits=2, Q3, SC=1, D=4
        const uint32_t x  = fitq_win32<16>(w, (t + 1) * 8);
        const uint32_t a  = x * fitq_fq10_k0(p);
        const uint32_t b  = x * fitq_fq10_k1(p);
        const uint32_t cv = (a & 0x0F0F0F0Fu) + ((a >> 4) & 0x0F0F0F0Fu) + (b & 0x0F0F0F0Fu);
        const uint32_t fv = (w[16 + (t >> 2)] >> (2 * p)) & 0x03030303u;
        return cv + 4u * fv;
    } else if constexpr (CODE == GGML_FITQ_CODE_T5) {
        // L=32, kS_c=8, W_C=16, f_bits=3, Q3, SC=4, D=7
        const uint32_t x  = fitq_win32<16>(w, (t + 1) * 8);
        const uint32_t a  = x * fitq_fq10_k0(p);
        const uint32_t b  = x * fitq_fq10_k1(p);
        const uint32_t cv = (a & 0x0F0F0F0Fu) + ((a >> 4) & 0x0F0F0F0Fu) + (b & 0x0F0F0F0Fu);
        const int g = t >> 3, s = t & 7;
        const uint32_t u0 = w[16 + 3 * g];
        const uint32_t u1 = w[16 + 3 * g + 1];
        const uint32_t u2 = (s >= 4) ? w[16 + 3 * g + 2] : 0u;
        uint32_t fv;
        if      (s == 0) fv = u0 & 0x07070707u;
        else if (s == 1) fv = (u0 >> 3) & 0x07070707u;
        else if (s == 2) fv = u1 & 0x07070707u;
        else if (s == 3) fv = (u1 >> 3) & 0x07070707u;
        else if (s == 4) fv = u2 & 0x07070707u;
        else if (s == 5) fv = (u2 >> 3) & 0x07070707u;
        else if (s == 6) fv = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
        else             fv = ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
        return 4u * cv + 7u * fv;
    } else if constexpr (CODE == GGML_FITQ_CODE_T6) {
        // L=32, kS_c=8, W_C=16, f_bits=4, Q3, SC=4, D=3
        const uint32_t x  = fitq_win32<16>(w, (t + 1) * 8);
        const uint32_t a  = x * fitq_fq10_k0(p);
        const uint32_t b  = x * fitq_fq10_k1(p);
        const uint32_t cv = (a & 0x0F0F0F0Fu) + ((a >> 4) & 0x0F0F0F0Fu) + (b & 0x0F0F0F0Fu);
        const uint32_t wf = w[16 + (t >> 1)];
        const uint32_t fv = (t & 1) ? ((wf >> 4) & 0x0F0F0F0Fu) : (wf & 0x0F0F0F0Fu);
        return 4u * cv + 3u * fv;
    } else {
        return 0u;
    }
}

__device__ __forceinline__ void fitq_had128(float & v0, float & v1, float & v2, float & v3, int lane) {
    float a0 = v0 + v1, a1 = v0 - v1;
    float a2 = v2 + v3, a3 = v2 - v3;
    v0 = a0 + a2; v1 = a1 + a3;
    v2 = a0 - a2; v3 = a1 - a3;
#pragma unroll
    for (int mask = 1; mask < 32; mask <<= 1) {
        const float s = (lane & mask) ? -1.0f : 1.0f;
        v0 = __shfl_xor_sync(0xFFFFFFFFu, v0, mask) + s * v0;
        v1 = __shfl_xor_sync(0xFFFFFFFFu, v1, mask) + s * v1;
        v2 = __shfl_xor_sync(0xFFFFFFFFu, v2, mask) + s * v2;
        v3 = __shfl_xor_sync(0xFFFFFFFFu, v3, mask) + s * v3;
    }
}

// Fast block FWHT on sm[0..K-1] for power-of-2 rot_in (uses zero-sync warp-shuffle had128 for stages 0..6).
__device__ __forceinline__ void fitq_fwht_smem(float * sm, int K, int rot_in, int tid, int wid, int lane) {
    if (rot_in <= 1) return;
    int stage = 0;
    if (rot_in >= 128 && (K & 127) == 0) {
        const int n_blks = K >> 7;
        for (int blk = wid; blk < n_blks; blk += 8) {
            float4 * p = reinterpret_cast<float4 *>(sm + blk * 128 + lane * 4);
            float4 v = *p;
            fitq_had128(v.x, v.y, v.z, v.w, lane);
            *p = v;
        }
        __syncthreads();
        stage = 7;
    }
    const int half_pairs = K >> 1;
    for (int stride = 1 << stage; stride < rot_in; stride <<= 1, ++stage) {
        const int mask = stride - 1;
        for (int p = tid; p < half_pairs; p += 256) {
            const int b = ((p >> stage) << (stage + 1)) | (p & mask);
            const float a = sm[b];
            const float c = sm[b + stride];
            sm[b]          = a + c;
            sm[b + stride] = a - c;
        }
        __syncthreads();
    }
}

// ---- Input rotation (+ optional V_COLUMNS gather, sign_in, and INT8 quantization) ----

// One CTA (256 threads) per input row m; dynamic smem = min(K, FITQ_ROT_TILE_CAP) * sizeof(float) (<= 32 KiB).
// Produces EITHER x_f16 (for cuBLAS prefill / W*A16) OR (xq_i8, xamax, xsum) for dp4a decode.
template <bool QUANT_TO_I8, bool WRITE_F16>
__global__ void __launch_bounds__(256) fitq_rot_in_kernel(
        const float * __restrict__ x,
        const uint32_t * __restrict__ sign_in,
        half * __restrict__ x_f16,
        int8_t * __restrict__ xq_i8,
        float * __restrict__ xamax,
        int32_t * __restrict__ xsum,
        int K, int rot_in, int perm_n_kh, int perm_ratio) {
    extern __shared__ float sm[];
    __shared__ float warp_mx[8];
    __shared__ int32_t warp_sm[8];
    __shared__ float row_amax;

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    const int row  = blockIdx.x;
    const float * xr = x + size_t(row) * K;
    const float rscale = (rot_in > 1) ? rsqrtf((float) rot_in) : 1.0f;

    auto load_rot_tile = [&](int base, int tile) {
        for (int c = tid; c < tile; c += 256) {
            const int gc = base + c;
            int src_c = gc;
            if (perm_n_kh > 0) {
                const int h = gc >> 7;
                const int d = gc & 127;
                const int sh = (h % perm_ratio) * perm_n_kh + (h / perm_ratio);
                src_c = (sh << 7) | d;
            }
            float v = xr[src_c];
            if (sign_in && ((sign_in[gc >> 5] >> (gc & 31)) & 1u)) {
                v = -v;
            }
            sm[c] = v;
        }
        __syncthreads();
        fitq_fwht_smem(sm, tile, rot_in, tid, wid, lane);
    };

    if (K <= FITQ_ROT_TILE_CAP) {
        load_rot_tile(0, K);

        if constexpr (QUANT_TO_I8) {
            float m = 0.0f;
            for (int c = tid; c < K; c += 256) {
                m = fmaxf(m, fabsf(sm[c]));
            }
#pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, mask));
            if (lane == 0) warp_mx[wid] = m;
            __syncthreads();
            if (wid == 0) {
                float bm = (lane < 8) ? warp_mx[lane] : 0.0f;
#pragma unroll
                for (int mask = 4; mask > 0; mask >>= 1) bm = fmaxf(bm, __shfl_xor_sync(0xFFFFFFFFu, bm, mask));
                if (lane == 0) row_amax = bm;
            }
            __syncthreads();

            const float am_raw = row_amax;
            const float am = am_raw * rscale;
            const float inv_s = (am_raw > 0.0f) ? (127.0f / am_raw) : 0.0f;
            const float fwd_s = am / 127.0f;
            int32_t ssum = 0;
            for (int c = tid; c < K; c += 256) {
                int q = __float2int_rn(sm[c] * inv_s);
                q = max(-127, min(127, q));
                ssum += q;
                if constexpr (WRITE_F16) {
                    x_f16[size_t(row) * K + c] = __float2half_rn(float(q) * fwd_s);
                } else {
                    xq_i8[size_t(row) * K + c] = int8_t(q);
                }
            }
            if constexpr (!WRITE_F16) {
#pragma unroll
                for (int mask = 16; mask > 0; mask >>= 1) ssum += __shfl_xor_sync(0xFFFFFFFFu, ssum, mask);
                if (lane == 0) warp_sm[wid] = ssum;
                __syncthreads();
                if (wid == 0) {
                    int32_t tot = (lane < 8) ? warp_sm[lane] : 0;
#pragma unroll
                    for (int mask = 4; mask > 0; mask >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, mask);
                    if (lane == 0) {
                        xamax[row] = am;
                        xsum[row]  = tot;
                    }
                }
            }
        } else {
            half * dst = x_f16 + size_t(row) * K;
            for (int c = tid; c < K; c += 256) {
                dst[c] = __float2half_rn(sm[c] * rscale);
            }
        }
        return;
    }

    // Chunked path for K > FITQ_ROT_TILE_CAP (requires rot_in <= FITQ_ROT_TILE_CAP and K % rot_in == 0).
    if constexpr (QUANT_TO_I8) {
        float m = 0.0f;
        for (int base = 0; base < K; base += FITQ_ROT_TILE_CAP) {
            const int tile = min(FITQ_ROT_TILE_CAP, K - base);
            load_rot_tile(base, tile);
            for (int c = tid; c < tile; c += 256) {
                m = fmaxf(m, fabsf(sm[c]));
            }
            __syncthreads();
        }
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, mask));
        if (lane == 0) warp_mx[wid] = m;
        __syncthreads();
        if (wid == 0) {
            float bm = (lane < 8) ? warp_mx[lane] : 0.0f;
#pragma unroll
            for (int mask = 4; mask > 0; mask >>= 1) bm = fmaxf(bm, __shfl_xor_sync(0xFFFFFFFFu, bm, mask));
            if (lane == 0) row_amax = bm;
        }
        __syncthreads();

        const float am_raw = row_amax;
        const float am = am_raw * rscale;
        const float inv_s = (am_raw > 0.0f) ? (127.0f / am_raw) : 0.0f;
        const float fwd_s = am / 127.0f;
        int32_t ssum = 0;
        for (int base = 0; base < K; base += FITQ_ROT_TILE_CAP) {
            const int tile = min(FITQ_ROT_TILE_CAP, K - base);
            load_rot_tile(base, tile);
            for (int c = tid; c < tile; c += 256) {
                int q = __float2int_rn(sm[c] * inv_s);
                q = max(-127, min(127, q));
                ssum += q;
                if constexpr (WRITE_F16) {
                    x_f16[size_t(row) * K + base + c] = __float2half_rn(float(q) * fwd_s);
                } else {
                    xq_i8[size_t(row) * K + base + c] = int8_t(q);
                }
            }
            __syncthreads();
        }
        if constexpr (!WRITE_F16) {
#pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) ssum += __shfl_xor_sync(0xFFFFFFFFu, ssum, mask);
            if (lane == 0) warp_sm[wid] = ssum;
            __syncthreads();
            if (wid == 0) {
                int32_t tot = (lane < 8) ? warp_sm[lane] : 0;
#pragma unroll
                for (int mask = 4; mask > 0; mask >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, mask);
                if (lane == 0) {
                    xamax[row] = am;
                    xsum[row]  = tot;
                }
            }
        }
    } else {
        half * dst = x_f16 + size_t(row) * K;
        for (int base = 0; base < K; base += FITQ_ROT_TILE_CAP) {
            const int tile = min(FITQ_ROT_TILE_CAP, K - base);
            load_rot_tile(base, tile);
            for (int c = tid; c < tile; c += 256) {
                dst[base + c] = __float2half_rn(sm[c] * rscale);
            }
            __syncthreads();
        }
    }
}

// Grouped MoE input rotation + INT8 quantization: 1 CTA per (token, expert slot) pair.
struct fitq_moe_args {
    const int32_t * ids;
    int ids_nb1;
    int n_expert_used;
    int ne11;
    size_t x_nb1;
    size_t x_nb2;
};

__global__ void __launch_bounds__(256) fitq_rot_quant_in_moe_kernel(
        const uint8_t * __restrict__ blob,
        const float * __restrict__ x,
        int8_t * __restrict__ xq_i8,
        float * __restrict__ xamax,
        int32_t * __restrict__ xsum,
        int K, fitq_moe_args ga) {
    extern __shared__ float sm[];
    __shared__ float warp_mx[8];
    __shared__ int32_t warp_sm[8];
    __shared__ float row_amax;

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    const int pair = blockIdx.x;
    const int tok  = pair / ga.n_expert_used;
    const int slot = pair % ga.n_expert_used;
    const int exp  = ga.ids[tok * ga.ids_nb1 + slot];
    if (exp < 0) {
        if (tid == 0) { xamax[pair] = 0.0f; xsum[pair] = 0; }
        return;
    }

    const auto * descs = reinterpret_cast<const ggml_fitq_slice_desc *>(blob + sizeof(ggml_fitq_blob_header));
    const ggml_fitq_slice_desc desc = descs[exp];
    const uint32_t * sign_in = desc.has_sign_in ? reinterpret_cast<const uint32_t *>(blob + desc.off_sign_in) : nullptr;
    const float * xr = x + size_t(tok) * ga.x_nb2 + size_t(slot % ga.ne11) * ga.x_nb1;

    const int rot_in = int(desc.rot_in);
    const float rscale = (rot_in > 1) ? rsqrtf((float) rot_in) : 1.0f;

    auto load_rot_tile = [&](int base, int tile) {
        for (int c = tid; c < tile; c += 256) {
            const int gc = base + c;
            float v = xr[gc];
            if (sign_in && ((sign_in[gc >> 5] >> (gc & 31)) & 1u)) v = -v;
            sm[c] = v;
        }
        __syncthreads();
        fitq_fwht_smem(sm, tile, rot_in, tid, wid, lane);
    };

    float m = 0.0f;
    if (K <= FITQ_ROT_TILE_CAP) {
        load_rot_tile(0, K);
        for (int c = tid; c < K; c += 256) m = fmaxf(m, fabsf(sm[c]));
    } else {
        for (int base = 0; base < K; base += FITQ_ROT_TILE_CAP) {
            const int tile = min(FITQ_ROT_TILE_CAP, K - base);
            load_rot_tile(base, tile);
            for (int c = tid; c < tile; c += 256) m = fmaxf(m, fabsf(sm[c]));
            __syncthreads();
        }
    }
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, mask));
    if (lane == 0) warp_mx[wid] = m;
    __syncthreads();
    if (wid == 0) {
        float bm = (lane < 8) ? warp_mx[lane] : 0.0f;
#pragma unroll
        for (int mask = 4; mask > 0; mask >>= 1) bm = fmaxf(bm, __shfl_xor_sync(0xFFFFFFFFu, bm, mask));
        if (lane == 0) row_amax = bm;
    }
    __syncthreads();

    const float am_raw = row_amax;
    const float am = am_raw * rscale;
    const float inv_s = (am_raw > 0.0f) ? (127.0f / am_raw) : 0.0f;
    int32_t ssum = 0;
    int8_t * dst = xq_i8 + size_t(pair) * K;
    if (K <= FITQ_ROT_TILE_CAP) {
        for (int c = tid; c < K; c += 256) {
            int q = __float2int_rn(sm[c] * inv_s);
            q = max(-127, min(127, q));
            ssum += q;
            dst[c] = int8_t(q);
        }
    } else {
        for (int base = 0; base < K; base += FITQ_ROT_TILE_CAP) {
            const int tile = min(FITQ_ROT_TILE_CAP, K - base);
            load_rot_tile(base, tile);
            for (int c = tid; c < tile; c += 256) {
                int q = __float2int_rn(sm[c] * inv_s);
                q = max(-127, min(127, q));
                ssum += q;
                dst[base + c] = int8_t(q);
            }
            __syncthreads();
        }
    }
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) ssum += __shfl_xor_sync(0xFFFFFFFFu, ssum, mask);
    if (lane == 0) warp_sm[wid] = ssum;
    __syncthreads();
    if (wid == 0) {
        int32_t tot = (lane < 8) ? warp_sm[lane] : 0;
#pragma unroll
        for (int mask = 4; mask > 0; mask >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, mask);
        if (lane == 0) {
            xamax[pair] = am;
            xsum[pair]  = tot;
        }
    }
}

// ---- Output rotation (had128 + out_signs) ----

__global__ void fitq_rot_out_128_kernel(
        float * __restrict__ y,
        const uint32_t * __restrict__ out_signs,
        int N, int rot_out) {
    const int lane = threadIdx.x;
    const int col  = blockIdx.x * 128 + lane * 4;
    if (col >= N) return;
    const size_t base = size_t(blockIdx.y) * N + col;
    float4 v = *reinterpret_cast<float4 *>(y + base);
    if (rot_out == 128) {
        fitq_had128(v.x, v.y, v.z, v.w, lane);
        constexpr float SC = 0.08838834764831845f; // 1 / sqrt(128)
        v.x *= SC; v.y *= SC; v.z *= SC; v.w *= SC;
    }
    if (out_signs) {
        const uint32_t sw = out_signs[col >> 5];
        const int bit = col & 31;
        if ((sw >> (bit + 0)) & 1u) v.x = -v.x;
        if ((sw >> (bit + 1)) & 1u) v.y = -v.y;
        if ((sw >> (bit + 2)) & 1u) v.z = -v.z;
        if ((sw >> (bit + 3)) & 1u) v.w = -v.w;
    }
    *reinterpret_cast<float4 *>(y + base) = v;
}

__global__ void fitq_rot_out_moe_128_kernel(
        const uint8_t * __restrict__ blob,
        float * __restrict__ y,
        const int32_t * __restrict__ ids,
        int ids_nb1, int n_expert_used, int N) {
    const int pair = blockIdx.y;
    const int tok  = pair / n_expert_used;
    const int slot = pair % n_expert_used;
    const int exp  = ids[tok * ids_nb1 + slot];
    if (exp < 0) return;

    const auto * descs = reinterpret_cast<const ggml_fitq_slice_desc *>(blob + sizeof(ggml_fitq_blob_header));
    const ggml_fitq_slice_desc desc = descs[exp];
    if (desc.rot_out == 1 && !desc.has_out_signs) return;

    const int lane = threadIdx.x;
    const int col  = blockIdx.x * 128 + lane * 4;
    if (col >= N) return;
    const size_t base = size_t(pair) * N + col;
    float4 v = *reinterpret_cast<float4 *>(y + base);
    if (desc.rot_out == 128) {
        fitq_had128(v.x, v.y, v.z, v.w, lane);
        constexpr float SC = 0.08838834764831845f;
        v.x *= SC; v.y *= SC; v.z *= SC; v.w *= SC;
    }
    if (desc.has_out_signs) {
        const uint32_t * out_signs = reinterpret_cast<const uint32_t *>(blob + desc.off_out_signs);
        const uint32_t sw = out_signs[col >> 5];
        const int bit = col & 31;
        if ((sw >> (bit + 0)) & 1u) v.x = -v.x;
        if ((sw >> (bit + 1)) & 1u) v.y = -v.y;
        if ((sw >> (bit + 2)) & 1u) v.z = -v.z;
        if ((sw >> (bit + 3)) & 1u) v.w = -v.w;
    }
    *reinterpret_cast<float4 *>(y + base) = v;
}

// ---- Fast W*A8 dp4a Decode GEMV (Dense M<=4 AND Grouped Mixed-Code MoE) ----

// 1 CTA = 1 tile-row (16 output rows) x 4 warps (128 threads) splitting K/16 tiles.
// Each warp loads a 16x16 tile into smem[wid][48], then lane l (0..31) decodes steps 2*l & 2*l+1
// (row tr = l>>1, 8 contiguous cols (l&1)*8 .. +7) and executes 2x dp4a per token m.
template <int CODE, int M>
__global__ void __launch_bounds__(128) fitq_gemv_dense_kernel(
        const uint8_t * __restrict__ streams,
        const half * __restrict__ s_row,
        const int8_t * __restrict__ xq,
        const float * __restrict__ xamax,
        const int32_t * __restrict__ xsum,
        float * __restrict__ y,
        int K, int N, float unit, float centre) {
    __shared__ uint32_t sm_tile[4][48];
    __shared__ int32_t  sm_acc[4][M][16];

    const int nt   = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int tr   = lane >> 1;       // 0..15
    const int half_c = (lane & 1) * 8; // 0 or 8
    const int row  = nt * 16 + tr;
    const int k_tiles = K >> 4;

    int32_t acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0;

    if constexpr (CODE == GGML_FITQ_CODE_PLAIN8) {
        const uint8_t * row_p = streams + size_t(row) * K;
        for (int kt = wid; kt < k_tiles; kt += 4) {
            const int col = kt * 16 + half_c;
            const uint2 w2 = *reinterpret_cast<const uint2 *>(row_p + col);
            const uint32_t q0 = w2.x ^ 0x80808080u;
            const uint32_t q1 = w2.y ^ 0x80808080u;
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const int2 x2 = *reinterpret_cast<const int2 *>(xq + size_t(m) * K + col);
                acc[m] = ggml_cuda_dp4a(int(q0), x2.x, acc[m]);
                acc[m] = ggml_cuda_dp4a(int(q1), x2.y, acc[m]);
            }
        }
    } else {
        constexpr int W = (CODE == GGML_FITQ_CODE_T2) ? 16 : (CODE == GGML_FITQ_CODE_T2P5) ? 20 :
                          (CODE == GGML_FITQ_CODE_T3) ? 24 : (CODE == GGML_FITQ_CODE_T3P5) ? 28 :
                          (CODE == GGML_FITQ_CODE_T4) ? 32 : (CODE == GGML_FITQ_CODE_T5)   ? 40 : 48;
        const uint32_t * base_t = reinterpret_cast<const uint32_t *>(streams) + size_t(nt) * k_tiles * W;
        uint32_t * tw = sm_tile[wid];
        for (int kt = wid; kt < k_tiles; kt += 4) {
            const uint32_t * tp = base_t + size_t(kt) * W;
            if (lane < W) tw[lane] = tp[lane];
            if constexpr (W > 32) {
                if (lane + 32 < W) tw[lane + 32] = tp[lane + 32];
            }
            __syncwarp();
            const uint32_t q0 = fitq_decode_step<CODE>(tw, 2 * lane)     ^ 0x80808080u;
            const uint32_t q1 = fitq_decode_step<CODE>(tw, 2 * lane + 1) ^ 0x80808080u;
            const int col = kt * 16 + half_c;
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const int2 x2 = *reinterpret_cast<const int2 *>(xq + size_t(m) * K + col);
                acc[m] = ggml_cuda_dp4a(int(q0), x2.x, acc[m]);
                acc[m] = ggml_cuda_dp4a(int(q1), x2.y, acc[m]);
            }
        }
    }

#pragma unroll
    for (int m = 0; m < M; ++m) {
        acc[m] += __shfl_xor_sync(0xFFFFFFFFu, acc[m], 1);
        if ((lane & 1) == 0) sm_acc[wid][m][tr] = acc[m];
    }
    __syncthreads();

    if (wid == 0 && lane < 16) {
        const int r = nt * 16 + lane;
        const float sr = __half2float(s_row[r]) * unit;
        const float c_off = 128.0f - centre;
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const int32_t tot = sm_acc[0][m][lane] + sm_acc[1][m][lane] + sm_acc[2][m][lane] + sm_acc[3][m][lane];
            const float val = (float(tot) + c_off * float(xsum[m])) * (xamax[m] / 127.0f) * sr;
            y[size_t(m) * N + r] = val;
        }
    }
}

// Compile-time-specialized packed tile-row dp4a accumulator (8 warps = 256 threads per 16-row tile).
template <int CODE, int M>
__device__ __forceinline__ void fitq_gemv_packed_loop(
        const uint8_t * __restrict__ streams,
        uint32_t * __restrict__ tw,
        const int8_t * __restrict__ xq,
        int nt, int k_tiles, int K, int wid, int lane, int half_c,
        int32_t (&acc)[M]) {
    constexpr int W = (CODE == GGML_FITQ_CODE_T2) ? 16 : (CODE == GGML_FITQ_CODE_T2P5) ? 20 :
                      (CODE == GGML_FITQ_CODE_T3) ? 24 : (CODE == GGML_FITQ_CODE_T3P5) ? 28 :
                      (CODE == GGML_FITQ_CODE_T4) ? 32 : (CODE == GGML_FITQ_CODE_T5)   ? 40 : 48;
    const uint32_t * base_t = reinterpret_cast<const uint32_t *>(streams) + size_t(nt) * k_tiles * W;
    for (int kt = wid; kt < k_tiles; kt += 8) {
        const uint32_t * tp = base_t + size_t(kt) * W;
        if (lane < W) tw[lane] = __ldg(tp + lane);
        if constexpr (W > 32) {
            if (lane + 32 < W) tw[lane + 32] = __ldg(tp + lane + 32);
        }
        __syncwarp();
        const uint32_t q0 = fitq_decode_step<CODE>(tw, 2 * lane)     ^ 0x80808080u;
        const uint32_t q1 = fitq_decode_step<CODE>(tw, 2 * lane + 1) ^ 0x80808080u;
        const int col = kt * 16 + half_c;
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const int2 x2 = *reinterpret_cast<const int2 *>(xq + size_t(m) * K + col);
            acc[m] = ggml_cuda_dp4a(int(q0), x2.x, acc[m]);
            acc[m] = ggml_cuda_dp4a(int(q1), x2.y, acc[m]);
        }
    }
}

template <int M>
__device__ __forceinline__ void fitq_gemv_plain8_loop(
        const uint8_t * __restrict__ streams,
        const int8_t * __restrict__ xq,
        int row, int k_tiles, int K, int wid, int lane, int half_c,
        int32_t (&acc)[M]) {
    const uint8_t * row_p = streams + size_t(row) * K;
    if ((K & 31) == 0) {
        const int k32 = K >> 5;
        const int col_off = (lane & 1) * 16;
        for (int kt = wid; kt < k32; kt += 8) {
            const int col = kt * 32 + col_off;
            const uint4 w4 = __ldg(reinterpret_cast<const uint4 *>(row_p + col));
            const uint32_t q0 = w4.x ^ 0x80808080u;
            const uint32_t q1 = w4.y ^ 0x80808080u;
            const uint32_t q2 = w4.z ^ 0x80808080u;
            const uint32_t q3 = w4.w ^ 0x80808080u;
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const int4 x4 = *reinterpret_cast<const int4 *>(xq + size_t(m) * K + col);
                acc[m] = ggml_cuda_dp4a(int(q0), x4.x, acc[m]);
                acc[m] = ggml_cuda_dp4a(int(q1), x4.y, acc[m]);
                acc[m] = ggml_cuda_dp4a(int(q2), x4.z, acc[m]);
                acc[m] = ggml_cuda_dp4a(int(q3), x4.w, acc[m]);
            }
        }
    } else {
        for (int kt = wid; kt < k_tiles; kt += 8) {
            const int col = kt * 16 + half_c;
            const uint2 w2 = __ldg(reinterpret_cast<const uint2 *>(row_p + col));
            const uint32_t q0 = w2.x ^ 0x80808080u;
            const uint32_t q1 = w2.y ^ 0x80808080u;
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const int2 x2 = *reinterpret_cast<const int2 *>(xq + size_t(m) * K + col);
                acc[m] = ggml_cuda_dp4a(int(q0), x2.x, acc[m]);
                acc[m] = ggml_cuda_dp4a(int(q1), x2.y, acc[m]);
            }
        }
    }
}

template <int M>
__device__ __forceinline__ void fitq_gemv_dispatch_loop(
        uint8_t code, const uint8_t * __restrict__ streams, uint32_t * __restrict__ tw,
        const int8_t * __restrict__ xq, int nt, int row, int k_tiles, int K, int wid, int lane, int half_c,
        int32_t (&acc)[M]) {
    switch (code) {
        case GGML_FITQ_CODE_PLAIN8: fitq_gemv_plain8_loop<M>(streams, xq, row, k_tiles, K, wid, lane, half_c, acc); break;
        case GGML_FITQ_CODE_T2:     fitq_gemv_packed_loop<GGML_FITQ_CODE_T2,   M>(streams, tw, xq, nt, k_tiles, K, wid, lane, half_c, acc); break;
        case GGML_FITQ_CODE_T2P5:   fitq_gemv_packed_loop<GGML_FITQ_CODE_T2P5, M>(streams, tw, xq, nt, k_tiles, K, wid, lane, half_c, acc); break;
        case GGML_FITQ_CODE_T3:     fitq_gemv_packed_loop<GGML_FITQ_CODE_T3,   M>(streams, tw, xq, nt, k_tiles, K, wid, lane, half_c, acc); break;
        case GGML_FITQ_CODE_T3P5:   fitq_gemv_packed_loop<GGML_FITQ_CODE_T3P5, M>(streams, tw, xq, nt, k_tiles, K, wid, lane, half_c, acc); break;
        case GGML_FITQ_CODE_T4:     fitq_gemv_packed_loop<GGML_FITQ_CODE_T4,   M>(streams, tw, xq, nt, k_tiles, K, wid, lane, half_c, acc); break;
        case GGML_FITQ_CODE_T5:     fitq_gemv_packed_loop<GGML_FITQ_CODE_T5,   M>(streams, tw, xq, nt, k_tiles, K, wid, lane, half_c, acc); break;
        case GGML_FITQ_CODE_T6:     fitq_gemv_packed_loop<GGML_FITQ_CODE_T6,   M>(streams, tw, xq, nt, k_tiles, K, wid, lane, half_c, acc); break;
        default: break;
    }
}

// Single-launch grouped mixed-code MoE dp4a GEMV: grid = (N/16, pairs), block = 256 (8 warps).
__global__ void __launch_bounds__(256) fitq_gemv_moe_kernel(
        const uint8_t * __restrict__ blob,
        const int8_t * __restrict__ xq,
        const float * __restrict__ xamax,
        const int32_t * __restrict__ xsum,
        const int32_t * __restrict__ ids,
        float * __restrict__ y,
        int ids_nb1, int n_expert_used, int K, int N) {
    __shared__ uint32_t sm_tile[8][48];
    __shared__ int32_t  sm_acc[8][16];

    const int nt   = blockIdx.x;
    const int pair = blockIdx.y;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const int tok  = pair / n_expert_used;
    const int slot = pair % n_expert_used;
    const int exp  = ids[tok * ids_nb1 + slot];
    if (exp < 0) {
        if (wid == 0 && lane < 16) y[size_t(pair) * N + nt * 16 + lane] = 0.0f;
        return;
    }

    const auto * descs = reinterpret_cast<const ggml_fitq_slice_desc *>(blob + sizeof(ggml_fitq_blob_header));
    const ggml_fitq_slice_desc desc = descs[exp];
    const uint8_t * streams = blob + desc.off_streams;
    const half * s_row      = reinterpret_cast<const half *>(blob + desc.off_s_row);
    const int8_t * xqp      = xq + size_t(pair) * K;

    const int tr = lane >> 1;
    const int half_c = (lane & 1) * 8;
    const int row = nt * 16 + tr;
    const int k_tiles = K >> 4;
    int32_t acc[1] = { 0 };

    fitq_gemv_dispatch_loop<1>(desc.code, streams, sm_tile[wid], xqp, nt, row, k_tiles, K, wid, lane, half_c, acc);

    acc[0] += __shfl_xor_sync(0xFFFFFFFFu, acc[0], 1);
    if ((lane & 1) == 0) sm_acc[wid][tr] = acc[0];
    __syncthreads();

    if (wid == 0 && lane < 16) {
        const int r = nt * 16 + lane;
        int32_t tot = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += sm_acc[w][lane];
        const float sr = __half2float(s_row[r]) * desc.unit;
        const float val = (float(tot) + (128.0f - desc.centre) * float(xsum[pair])) * (xamax[pair] / 127.0f) * sr;
        y[size_t(pair) * N + r] = val;
    }
}

// ---- Reconstruct W_rot[n0..n1, K] -> F16 for cuBLAS Prefill / W*A16 ----

template <int CODE>
__global__ void __launch_bounds__(256) fitq_reconstruct_packed_kernel(
        const uint8_t * __restrict__ streams,
        const half * __restrict__ s_row,
        half * __restrict__ dst,
        int K, int nt0, int nt1, float unit, float centre) {
    constexpr int W = (CODE == GGML_FITQ_CODE_T2) ? 16 : (CODE == GGML_FITQ_CODE_T2P5) ? 20 :
                      (CODE == GGML_FITQ_CODE_T3) ? 24 : (CODE == GGML_FITQ_CODE_T3P5) ? 28 :
                      (CODE == GGML_FITQ_CODE_T4) ? 32 : (CODE == GGML_FITQ_CODE_T5)   ? 40 : 48;
    __shared__ uint32_t sm_tile[8][48];

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const size_t tile = size_t(blockIdx.x) * 8 + wid;
    const int k_tiles = K >> 4;
    const int nt = nt0 + int(tile / k_tiles);
    const int kt = int(tile % k_tiles);
    if (nt >= nt1) return;

    const uint32_t * tp = reinterpret_cast<const uint32_t *>(streams) + (size_t(nt) * k_tiles + kt) * W;
    uint32_t * tw = sm_tile[wid];
    if (lane < W) tw[lane] = tp[lane];
    if constexpr (W > 32) {
        if (lane + 32 < W) tw[lane + 32] = tp[lane + 32];
    }
    __syncwarp();

    const uint32_t q0 = fitq_decode_step<CODE>(tw, 2 * lane);
    const uint32_t q1 = fitq_decode_step<CODE>(tw, 2 * lane + 1);
    const int tr = lane >> 1;
    const int col = kt * 16 + (lane & 1) * 8;
    const float sc = __half2float(s_row[nt * 16 + tr]) * unit;
    half2 * out = reinterpret_cast<half2 *>(dst + size_t((nt - nt0) * 16 + tr) * K + col);
    out[0] = __floats2half2_rn((float( q0        & 0xFFu) - centre) * sc, (float((q0 >>  8) & 0xFFu) - centre) * sc);
    out[1] = __floats2half2_rn((float((q0 >> 16) & 0xFFu) - centre) * sc, (float((q0 >> 24) & 0xFFu) - centre) * sc);
    out[2] = __floats2half2_rn((float( q1        & 0xFFu) - centre) * sc, (float((q1 >>  8) & 0xFFu) - centre) * sc);
    out[3] = __floats2half2_rn((float((q1 >> 16) & 0xFFu) - centre) * sc, (float((q1 >> 24) & 0xFFu) - centre) * sc);
}

__global__ void __launch_bounds__(256) fitq_reconstruct_plain8_kernel(
        const uint8_t * __restrict__ u8,
        const half * __restrict__ s_row,
        half * __restrict__ dst,
        int K, int n0, int rows) {
    const size_t idx4 = size_t(blockIdx.x) * 256 + threadIdx.x;
    const size_t total4 = size_t(rows) * (K >> 2);
    if (idx4 >= total4) return;
    const int r_loc = int(idx4 / (K >> 2));
    const int c4    = int(idx4 % (K >> 2));
    const int r_abs = n0 + r_loc;
    const float sc  = __half2float(s_row[r_abs]);
    const uint32_t q = reinterpret_cast<const uint32_t *>(u8 + size_t(r_abs) * K)[c4];
    half2 * out = reinterpret_cast<half2 *>(dst + size_t(r_loc) * K + c4 * 4);
    out[0] = __floats2half2_rn((float( q        & 0xFFu) - 128.0f) * sc, (float((q >>  8) & 0xFFu) - 128.0f) * sc);
    out[1] = __floats2half2_rn((float((q >> 16) & 0xFFu) - 128.0f) * sc, (float((q >> 24) & 0xFFu) - 128.0f) * sc);
}

static void fitq_reconstruct_launch(
        uint8_t code, const uint8_t * streams, const half * s_row, half * dst,
        int K, int n0, int n1, float unit, float centre, cudaStream_t stream) {
    if (code == GGML_FITQ_CODE_PLAIN8) {
        const int rows = n1 - n0;
        const size_t total4 = size_t(rows) * (K >> 2);
        fitq_reconstruct_plain8_kernel<<<unsigned((total4 + 255) / 256), 256, 0, stream>>>(streams, s_row, dst, K, n0, rows);
        return;
    }
    const size_t tiles = size_t(n1 - n0) / 16 * (K / 16);
    const unsigned grid = unsigned((tiles + 7) / 8);
    switch (code) {
        case GGML_FITQ_CODE_T2:   fitq_reconstruct_packed_kernel<GGML_FITQ_CODE_T2>  <<<grid, 256, 0, stream>>>(streams, s_row, dst, K, n0 / 16, n1 / 16, unit, centre); break;
        case GGML_FITQ_CODE_T2P5: fitq_reconstruct_packed_kernel<GGML_FITQ_CODE_T2P5><<<grid, 256, 0, stream>>>(streams, s_row, dst, K, n0 / 16, n1 / 16, unit, centre); break;
        case GGML_FITQ_CODE_T3:   fitq_reconstruct_packed_kernel<GGML_FITQ_CODE_T3>  <<<grid, 256, 0, stream>>>(streams, s_row, dst, K, n0 / 16, n1 / 16, unit, centre); break;
        case GGML_FITQ_CODE_T3P5: fitq_reconstruct_packed_kernel<GGML_FITQ_CODE_T3P5><<<grid, 256, 0, stream>>>(streams, s_row, dst, K, n0 / 16, n1 / 16, unit, centre); break;
        case GGML_FITQ_CODE_T4:   fitq_reconstruct_packed_kernel<GGML_FITQ_CODE_T4>  <<<grid, 256, 0, stream>>>(streams, s_row, dst, K, n0 / 16, n1 / 16, unit, centre); break;
        case GGML_FITQ_CODE_T5:   fitq_reconstruct_packed_kernel<GGML_FITQ_CODE_T5>  <<<grid, 256, 0, stream>>>(streams, s_row, dst, K, n0 / 16, n1 / 16, unit, centre); break;
        case GGML_FITQ_CODE_T6:   fitq_reconstruct_packed_kernel<GGML_FITQ_CODE_T6>  <<<grid, 256, 0, stream>>>(streams, s_row, dst, K, n0 / 16, n1 / 16, unit, centre); break;
        default: GGML_ABORT("invalid FITQ code %u", code);
    }
}

template <int M>
void fitq_gemv_dense_dispatch_code(
        uint8_t code, const uint8_t * streams, const half * s_row,
        const int8_t * xq, const float * xamax, const int32_t * xsum,
        float * y, int K, int N, float unit, float centre, cudaStream_t stream) {
    const unsigned grid = unsigned(N / 16);
    switch (code) {
        case GGML_FITQ_CODE_T2:     fitq_gemv_dense_kernel<GGML_FITQ_CODE_T2,     M><<<grid, 128, 0, stream>>>(streams, s_row, xq, xamax, xsum, y, K, N, unit, centre); break;
        case GGML_FITQ_CODE_T2P5:   fitq_gemv_dense_kernel<GGML_FITQ_CODE_T2P5,   M><<<grid, 128, 0, stream>>>(streams, s_row, xq, xamax, xsum, y, K, N, unit, centre); break;
        case GGML_FITQ_CODE_T3:     fitq_gemv_dense_kernel<GGML_FITQ_CODE_T3,     M><<<grid, 128, 0, stream>>>(streams, s_row, xq, xamax, xsum, y, K, N, unit, centre); break;
        case GGML_FITQ_CODE_T3P5:   fitq_gemv_dense_kernel<GGML_FITQ_CODE_T3P5,   M><<<grid, 128, 0, stream>>>(streams, s_row, xq, xamax, xsum, y, K, N, unit, centre); break;
        case GGML_FITQ_CODE_T4:     fitq_gemv_dense_kernel<GGML_FITQ_CODE_T4,     M><<<grid, 128, 0, stream>>>(streams, s_row, xq, xamax, xsum, y, K, N, unit, centre); break;
        case GGML_FITQ_CODE_T5:     fitq_gemv_dense_kernel<GGML_FITQ_CODE_T5,     M><<<grid, 128, 0, stream>>>(streams, s_row, xq, xamax, xsum, y, K, N, unit, centre); break;
        case GGML_FITQ_CODE_T6:     fitq_gemv_dense_kernel<GGML_FITQ_CODE_T6,     M><<<grid, 128, 0, stream>>>(streams, s_row, xq, xamax, xsum, y, K, N, unit, centre); break;
        case GGML_FITQ_CODE_PLAIN8: fitq_gemv_dense_kernel<GGML_FITQ_CODE_PLAIN8, M><<<grid, 128, 0, stream>>>(streams, s_row, xq, xamax, xsum, y, K, N, unit, centre); break;
        default: GGML_ABORT("invalid FITQ code %u", code);
    }
}

// Device-driven dense M<=4 input rotation + INT8 quantization (100% CUDA-graph safe, zero host sync)
__global__ void __launch_bounds__(256) fitq_rot_quant_in_dense_dev_kernel(
        const uint8_t * __restrict__ blob,
        const float * __restrict__ x,
        int8_t * __restrict__ xq_i8,
        float * __restrict__ xamax,
        int32_t * __restrict__ xsum,
        int K) {
    extern __shared__ float sm[];
    __shared__ float warp_mx[8];
    __shared__ int32_t warp_sm[8];
    __shared__ float row_amax;

    const auto * hdr  = reinterpret_cast<const ggml_fitq_blob_header *>(blob);
    const auto * desc = reinterpret_cast<const ggml_fitq_slice_desc *>(blob + sizeof(ggml_fitq_blob_header));
    const uint32_t * sign_in = desc->has_sign_in ? reinterpret_cast<const uint32_t *>(blob + desc->off_sign_in) : nullptr;
    const int perm_n_kh  = int(hdr->perm_in_n_kh);
    const int perm_ratio = int(hdr->perm_in_ratio);
    const int rot_in     = int(desc->rot_in);

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    const int row  = blockIdx.x;
    const float * xr = x + size_t(row) * K;

    const float rscale = (rot_in > 1) ? rsqrtf((float) rot_in) : 1.0f;

    auto load_rot_tile = [&](int base, int tile) {
        for (int c = tid; c < tile; c += 256) {
            const int gc = base + c;
            int src_c = gc;
            if (perm_n_kh > 0) {
                const int h = gc >> 7;
                const int d = gc & 127;
                const int sh = (h % perm_ratio) * perm_n_kh + (h / perm_ratio);
                src_c = (sh << 7) | d;
            }
            float v = xr[src_c];
            if (sign_in && ((sign_in[gc >> 5] >> (gc & 31)) & 1u)) v = -v;
            sm[c] = v;
        }
        __syncthreads();
        fitq_fwht_smem(sm, tile, rot_in, tid, wid, lane);
    };

    float m = 0.0f;
    if (K <= FITQ_ROT_TILE_CAP) {
        load_rot_tile(0, K);
        for (int c = tid; c < K; c += 256) m = fmaxf(m, fabsf(sm[c]));
    } else {
        for (int base = 0; base < K; base += FITQ_ROT_TILE_CAP) {
            const int tile = min(FITQ_ROT_TILE_CAP, K - base);
            load_rot_tile(base, tile);
            for (int c = tid; c < tile; c += 256) m = fmaxf(m, fabsf(sm[c]));
            __syncthreads();
        }
    }
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, mask));
    if (lane == 0) warp_mx[wid] = m;
    __syncthreads();
    if (wid == 0) {
        float bm = (lane < 8) ? warp_mx[lane] : 0.0f;
#pragma unroll
        for (int mask = 4; mask > 0; mask >>= 1) bm = fmaxf(bm, __shfl_xor_sync(0xFFFFFFFFu, bm, mask));
        if (lane == 0) row_amax = bm;
    }
    __syncthreads();

    const float am_raw = row_amax;
    const float am = am_raw * rscale;
    const float inv_s = (am_raw > 0.0f) ? (127.0f / am_raw) : 0.0f;
    int32_t ssum = 0;
    int8_t * dst = xq_i8 + size_t(row) * K;
    if (K <= FITQ_ROT_TILE_CAP) {
        for (int c = tid; c < K; c += 256) {
            int q = __float2int_rn(sm[c] * inv_s);
            q = max(-127, min(127, q));
            ssum += q;
            dst[c] = int8_t(q);
        }
    } else {
        for (int base = 0; base < K; base += FITQ_ROT_TILE_CAP) {
            const int tile = min(FITQ_ROT_TILE_CAP, K - base);
            load_rot_tile(base, tile);
            for (int c = tid; c < tile; c += 256) {
                int q = __float2int_rn(sm[c] * inv_s);
                q = max(-127, min(127, q));
                ssum += q;
                dst[base + c] = int8_t(q);
            }
            __syncthreads();
        }
    }
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) ssum += __shfl_xor_sync(0xFFFFFFFFu, ssum, mask);
    if (lane == 0) warp_sm[wid] = ssum;
    __syncthreads();
    if (wid == 0) {
        int32_t tot = (lane < 8) ? warp_sm[lane] : 0;
#pragma unroll
        for (int mask = 4; mask > 0; mask >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, mask);
        if (lane == 0) {
            xamax[row] = am;
            xsum[row]  = tot;
        }
    }
}

template <int M>
__global__ void __launch_bounds__(256) fitq_gemv_dense_dev_kernel(
        const uint8_t * __restrict__ blob,
        const int8_t * __restrict__ xq,
        const float * __restrict__ xamax,
        const int32_t * __restrict__ xsum,
        float * __restrict__ y,
        int K, int N) {
    __shared__ uint32_t sm_tile[8][48];
    __shared__ int32_t  sm_acc[8][M][16];

    const auto * descs = reinterpret_cast<const ggml_fitq_slice_desc *>(blob + sizeof(ggml_fitq_blob_header));
    const ggml_fitq_slice_desc desc = descs[0];
    const uint8_t * streams = blob + desc.off_streams;
    const half * s_row      = reinterpret_cast<const half *>(blob + desc.off_s_row);

    const int nt     = blockIdx.x;
    const int tid    = threadIdx.x;
    const int wid    = tid >> 5;
    const int lane   = tid & 31;
    const int tr     = lane >> 1;
    const int half_c = (lane & 1) * 8;
    const int row    = nt * 16 + tr;
    const int k_tiles = K >> 4;

    int32_t acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0;

    fitq_gemv_dispatch_loop<M>(desc.code, streams, sm_tile[wid], xq, nt, row, k_tiles, K, wid, lane, half_c, acc);

#pragma unroll
    for (int m = 0; m < M; ++m) {
        acc[m] += __shfl_xor_sync(0xFFFFFFFFu, acc[m], 1);
        if ((lane & 1) == 0) sm_acc[wid][m][tr] = acc[m];
    }
    __syncthreads();

    if (wid == 0 && lane < 16) {
        const int r = nt * 16 + lane;
        const float sr = __half2float(s_row[r]) * desc.unit;
        const float c_off = 128.0f - desc.centre;
#pragma unroll
        for (int m = 0; m < M; ++m) {
            int32_t tot = 0;
#pragma unroll
            for (int w = 0; w < 8; ++w) tot += sm_acc[w][m][lane];
            y[size_t(m) * N + r] = (float(tot) + c_off * float(xsum[m])) * (xamax[m] / 127.0f) * sr;
        }
    }
}

__global__ void fitq_rot_out_dense_dev_kernel(
        const uint8_t * __restrict__ blob,
        float * __restrict__ y,
        int N) {
    const auto * desc = reinterpret_cast<const ggml_fitq_slice_desc *>(blob + sizeof(ggml_fitq_blob_header));
    if (desc->rot_out == 1 && !desc->has_out_signs) return;

    const int lane = threadIdx.x;
    const int col  = blockIdx.x * 128 + lane * 4;
    if (col >= N) return;
    const size_t base = size_t(blockIdx.y) * N + col;
    float4 v = *reinterpret_cast<float4 *>(y + base);
    if (desc->rot_out == 128) {
        fitq_had128(v.x, v.y, v.z, v.w, lane);
        constexpr float SC = 0.08838834764831845f;
        v.x *= SC; v.y *= SC; v.z *= SC; v.w *= SC;
    }
    if (desc->has_out_signs) {
        const uint32_t * out_signs = reinterpret_cast<const uint32_t *>(blob + desc->off_out_signs);
        const uint32_t sw = out_signs[col >> 5];
        const int bit = col & 31;
        if ((sw >> (bit + 0)) & 1u) v.x = -v.x;
        if ((sw >> (bit + 1)) & 1u) v.y = -v.y;
        if ((sw >> (bit + 2)) & 1u) v.z = -v.z;
        if ((sw >> (bit + 3)) & 1u) v.w = -v.w;
    }
    *reinterpret_cast<float4 *>(y + base) = v;
}

// Read blob header & slice descriptors (cached per (ptr, nbytes, k, n, n_slices) or freshly read when safe)
struct fitq_host_meta {
    ggml_fitq_blob_header hdr;
    std::vector<ggml_fitq_slice_desc> descs;
};

static fitq_host_meta read_fitq_meta(const ggml_tensor * w, cudaStream_t stream) {
    fitq_host_meta meta;
    CUDA_CHECK(cudaMemcpyAsync(&meta.hdr, w->data, sizeof(meta.hdr), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    GGML_ASSERT(meta.hdr.magic == GGML_FITQ_BLOB_MAGIC && meta.hdr.version == 1);
    meta.descs.resize(meta.hdr.n_slices);
    CUDA_CHECK(cudaMemcpyAsync(meta.descs.data(),
        static_cast<const uint8_t *>(w->data) + sizeof(ggml_fitq_blob_header),
        meta.descs.size() * sizeof(ggml_fitq_slice_desc), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return meta;
}

static void fitq_mul_mat_slice(
        ggml_backend_cuda_context & ctx,
        const uint8_t * blob,
        const ggml_fitq_blob_header & hdr,
        const ggml_fitq_slice_desc & desc,
        const float * x, float * y, int M, cudaStream_t stream) {
    const int K = int(hdr.k);
    const int N = int(hdr.n);
    const uint8_t * streams    = blob + desc.off_streams;
    const half * s_row         = reinterpret_cast<const half *>(blob + desc.off_s_row);
    const uint32_t * sign_in   = desc.has_sign_in   ? reinterpret_cast<const uint32_t *>(blob + desc.off_sign_in)   : nullptr;
    const uint32_t * out_signs = desc.has_out_signs ? reinterpret_cast<const uint32_t *>(blob + desc.off_out_signs) : nullptr;
    const size_t smem_in = size_t(std::min(K, FITQ_ROT_TILE_CAP)) * sizeof(float);
    const bool i8 = fitq_use_int8_act();

    if (i8 && M >= 1 && M <= FITQ_GEMV_MAX_M) {
        ggml_cuda_pool_alloc<int8_t>  xq(ctx.pool(), size_t(M) * K);
        ggml_cuda_pool_alloc<float>   xamax(ctx.pool(), size_t(M));
        ggml_cuda_pool_alloc<int32_t> xsum(ctx.pool(), size_t(M));
        fitq_rot_in_kernel<true, false><<<unsigned(M), 256, smem_in, stream>>>(
            x, sign_in, nullptr, xq.get(), xamax.get(), xsum.get(),
            K, int(desc.rot_in), int(hdr.perm_in_n_kh), int(hdr.perm_in_ratio));
        switch (M) {
            case 1: fitq_gemv_dense_dispatch_code<1>(desc.code, streams, s_row, xq.get(), xamax.get(), xsum.get(), y, K, N, desc.unit, desc.centre, stream); break;
            case 2: fitq_gemv_dense_dispatch_code<2>(desc.code, streams, s_row, xq.get(), xamax.get(), xsum.get(), y, K, N, desc.unit, desc.centre, stream); break;
            case 3: fitq_gemv_dense_dispatch_code<3>(desc.code, streams, s_row, xq.get(), xamax.get(), xsum.get(), y, K, N, desc.unit, desc.centre, stream); break;
            default: fitq_gemv_dense_dispatch_code<4>(desc.code, streams, s_row, xq.get(), xamax.get(), xsum.get(), y, K, N, desc.unit, desc.centre, stream); break;
        }
    } else {
        ggml_cuda_pool_alloc<half> x_f16(ctx.pool(), size_t(M) * K);
        if (i8) {
            fitq_rot_in_kernel<true, true><<<unsigned(M), 256, smem_in, stream>>>(
                x, sign_in, x_f16.get(), nullptr, nullptr, nullptr,
                K, int(desc.rot_in), int(hdr.perm_in_n_kh), int(hdr.perm_in_ratio));
        } else {
            fitq_rot_in_kernel<false, true><<<unsigned(M), 256, smem_in, stream>>>(
                x, sign_in, x_f16.get(), nullptr, nullptr, nullptr,
                K, int(desc.rot_in), int(hdr.perm_in_n_kh), int(hdr.perm_in_ratio));
        }
        constexpr size_t chunk_bytes = size_t(256) << 20;
        const int rows_per_chunk = int(std::max<int64_t>(128, std::min<int64_t>(N, int64_t(chunk_bytes / (size_t(K) * sizeof(half))) / 128 * 128)));
        ggml_cuda_pool_alloc<half> w_f16(ctx.pool(), size_t(rows_per_chunk) * K);
        const float alpha = 1.0f, beta = 0.0f;
        CUBLAS_CHECK(cublasSetStream(ctx.cublas_handle(), stream));
        for (int row0 = 0; row0 < N; row0 += rows_per_chunk) {
            const int rows = std::min(rows_per_chunk, N - row0);
            fitq_reconstruct_launch(desc.code, streams, s_row, w_f16.get(), K, row0, row0 + rows, desc.unit, desc.centre, stream);
            CUBLAS_CHECK(cublasGemmEx(ctx.cublas_handle(), CUBLAS_OP_T, CUBLAS_OP_N, rows, M, K,
                &alpha, w_f16.get(), CUDA_R_16F, K, x_f16.get(), CUDA_R_16F, K,
                &beta, y + row0, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
    }

    if (desc.rot_out > 1 || out_signs != nullptr) {
        fitq_rot_out_128_kernel<<<dim3(unsigned((N + 127) / 128), unsigned(M)), 32, 0, stream>>>(
            y, out_signs, N, int(desc.rot_out));
    }
}

// Helper kernels for batched MoE gather / scatter
__global__ void fitq_gather_f32_kernel(
        const float * __restrict__ src, float * __restrict__ dst,
        const int32_t * __restrict__ idx, int K, int count,
        int ne11, size_t nb1, size_t nb2) {
    const int row = blockIdx.x;
    if (row >= count) return;
    const int src_flat = idx[row];
    const int tok  = src_flat / ne11;
    const int slot = src_flat % ne11;
    const float * sp = src + size_t(tok) * nb2 + size_t(slot) * nb1;
    float * dp = dst + size_t(row) * K;
    for (int c = threadIdx.x; c < K; c += blockDim.x) dp[c] = sp[c];
}

__global__ void fitq_scatter_f32_kernel(
        const float * __restrict__ src, float * __restrict__ dst,
        const int32_t * __restrict__ idx, int N, int count) {
    const int out_row = blockIdx.x;
    if (out_row >= count) return;
    const int src_row = idx[out_row];
    float * dp = dst + size_t(out_row) * N;
    if (src_row < 0) {
        for (int c = threadIdx.x; c < N; c += blockDim.x) dp[c] = 0.0f;
        return;
    }
    const float * sp = src + size_t(src_row) * N;
    for (int c = threadIdx.x; c < N; c += blockDim.x) dp[c] = sp[c];
}

} // namespace

bool ggml_cuda_fitq_supports_mul_mat(const ggml_tensor * dst) {
    const ggml_tensor * w = dst->src[0];
    const ggml_tensor * x = dst->src[1];
    if (!w || !x || w->type != GGML_TYPE_FITQ) return false;
    const int64_t k = w->op_params[0];
    const int64_t n = w->op_params[1];
    return k > 0 && n > 0 && k % 16 == 0 && n % 16 == 0 && k <= 65536 &&
           x->type == GGML_TYPE_F32 && ggml_is_contiguous(x) && x->ne[0] == k &&
           dst->type == GGML_TYPE_F32 && ggml_is_contiguous(dst);
}

bool ggml_cuda_fitq_supports_mul_mat_id(const ggml_tensor * dst) {
    const ggml_tensor * w   = dst->src[0];
    const ggml_tensor * x   = dst->src[1];
    const ggml_tensor * ids = dst->src[2];
    if (!w || !x || !ids || w->type != GGML_TYPE_FITQ) return false;
    const int64_t k = w->op_params[0];
    const int64_t n = w->op_params[1];
    return k > 0 && n > 0 && k % 16 == 0 && n % 16 == 0 && k <= 65536 &&
           x->type == GGML_TYPE_F32 && x->nb[0] == sizeof(float) && x->ne[0] == k &&
           ids->type == GGML_TYPE_I32 && ids->nb[0] == sizeof(int32_t) &&
           dst->type == GGML_TYPE_F32 && ggml_is_contiguous(dst);
}

bool ggml_cuda_fitq_mul_mat_fast(const ggml_tensor * dst) {
    if (!fitq_use_int8_act() || !ggml_cuda_fitq_supports_mul_mat(dst)) return false;
    const ggml_tensor * x = dst->src[1];
    const int64_t m = x->ne[1] * x->ne[2] * x->ne[3];
    return m >= 1 && m <= FITQ_GEMV_MAX_M;
}

bool ggml_cuda_fitq_mul_mat_id_fast(const ggml_tensor * dst) {
    if (!fitq_use_int8_act() || !ggml_cuda_fitq_supports_mul_mat_id(dst)) return false;
    const int64_t pairs = dst->src[2]->ne[0] * dst->src[2]->ne[1];
    return pairs >= 1 && pairs <= FITQ_MOE_FAST_PAIRS;
}

void ggml_cuda_mul_mat_fitq(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(ggml_cuda_fitq_supports_mul_mat(dst));
    cudaStream_t stream = ctx.stream();
    const int K = int(src0->op_params[0]);
    const int N = int(src0->op_params[1]);
    const int M = int(src1->ne[1] * src1->ne[2] * src1->ne[3]);
    const uint8_t * blob = static_cast<const uint8_t *>(src0->data);

    // 100% device-driven W*A8 decode path (zero host sync, CUDA-graph safe even on step 0)
    if (fitq_use_int8_act() && M >= 1 && M <= FITQ_GEMV_MAX_M) {
        ggml_cuda_pool_alloc<int8_t>  xq(ctx.pool(), size_t(M) * K);
        ggml_cuda_pool_alloc<float>   xamax(ctx.pool(), size_t(M));
        ggml_cuda_pool_alloc<int32_t> xsum(ctx.pool(), size_t(M));
        fitq_rot_quant_in_dense_dev_kernel<<<unsigned(M), 256, size_t(std::min(K, FITQ_ROT_TILE_CAP)) * sizeof(float), stream>>>(
            blob, static_cast<const float *>(src1->data), xq.get(), xamax.get(), xsum.get(), K);
        const unsigned grid = unsigned(N / 16);
        switch (M) {
            case 1:  fitq_gemv_dense_dev_kernel<1><<<grid, 256, 0, stream>>>(blob, xq.get(), xamax.get(), xsum.get(), static_cast<float *>(dst->data), K, N); break;
            case 2:  fitq_gemv_dense_dev_kernel<2><<<grid, 256, 0, stream>>>(blob, xq.get(), xamax.get(), xsum.get(), static_cast<float *>(dst->data), K, N); break;
            case 3:  fitq_gemv_dense_dev_kernel<3><<<grid, 256, 0, stream>>>(blob, xq.get(), xamax.get(), xsum.get(), static_cast<float *>(dst->data), K, N); break;
            default: fitq_gemv_dense_dev_kernel<4><<<grid, 256, 0, stream>>>(blob, xq.get(), xamax.get(), xsum.get(), static_cast<float *>(dst->data), K, N); break;
        }
        fitq_rot_out_dense_dev_kernel<<<dim3(unsigned((N + 127) / 128), unsigned(M)), 32, 0, stream>>>(
            blob, static_cast<float *>(dst->data), N);
        return;
    }

    const fitq_host_meta meta = read_fitq_meta(src0, stream);
    GGML_ASSERT(meta.hdr.n_slices == 1);
    fitq_mul_mat_slice(ctx, blob, meta.hdr, meta.descs[0],
        static_cast<const float *>(src1->data), static_cast<float *>(dst->data), M, stream);
}

void ggml_cuda_mul_mat_id_fitq(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(ggml_cuda_fitq_supports_mul_mat_id(dst));
    const ggml_tensor * w   = dst->src[0];
    const ggml_tensor * x   = dst->src[1];
    const ggml_tensor * ids = dst->src[2];
    cudaStream_t stream = ctx.stream();
    const uint8_t * blob = static_cast<const uint8_t *>(w->data);
    const int K = int(w->op_params[0]);
    const int N = int(w->op_params[1]);
    const int n_expert_used = int(ids->ne[0]);
    const int n_tokens      = int(ids->ne[1]);
    const int pairs         = n_expert_used * n_tokens;
    const int ids_nb1       = int(ids->nb[1] / sizeof(int32_t));

    // Fast single-launch W*A8 grouped MoE decode path (CUDA-graph safe, zero host sync!)
    if (ggml_cuda_fitq_mul_mat_id_fast(dst)) {
        fitq_moe_args ga;
        ga.ids           = static_cast<const int32_t *>(ids->data);
        ga.ids_nb1       = ids_nb1;
        ga.n_expert_used = n_expert_used;
        ga.ne11          = int(x->ne[1]);
        ga.x_nb1         = x->nb[1] / sizeof(float);
        ga.x_nb2         = x->nb[2] / sizeof(float);

        ggml_cuda_pool_alloc<int8_t>  xq(ctx.pool(), size_t(pairs) * K);
        ggml_cuda_pool_alloc<float>   xamax(ctx.pool(), size_t(pairs));
        ggml_cuda_pool_alloc<int32_t> xsum(ctx.pool(), size_t(pairs));
        fitq_rot_quant_in_moe_kernel<<<unsigned(pairs), 256, size_t(std::min(K, FITQ_ROT_TILE_CAP)) * sizeof(float), stream>>>(
            blob, static_cast<const float *>(x->data), xq.get(), xamax.get(), xsum.get(), K, ga);

        fitq_gemv_moe_kernel<<<dim3(unsigned(N / 16), unsigned(pairs)), 256, 0, stream>>>(
            blob, xq.get(), xamax.get(), xsum.get(), ga.ids, static_cast<float *>(dst->data),
            ids_nb1, n_expert_used, K, N);

        fitq_rot_out_moe_128_kernel<<<dim3(unsigned((N + 127) / 128), unsigned(pairs)), 32, 0, stream>>>(
            blob, static_cast<float *>(dst->data), ga.ids, ids_nb1, n_expert_used, N);
        return;
    }

    // Batched prefill / W*A16 path: group active tokens by expert, dispatch fitq_mul_mat_slice per expert
    const fitq_host_meta meta = read_fitq_meta(w, stream);
    const int n_experts = int(meta.hdr.n_slices);
    std::vector<char> ids_host(ggml_nbytes(ids));
    CUDA_CHECK(cudaMemcpyAsync(ids_host.data(), ids->data, ggml_nbytes(ids), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<int32_t> counts(n_experts, 0);
    std::vector<int32_t> to_sorted;
    to_sorted.reserve(pairs);
    std::vector<int32_t> from_sorted(pairs, -1);

    for (int e = 0; e < n_experts; ++e) {
        for (int t = 0; t < n_tokens; ++t) {
            for (int s = 0; s < n_expert_used; ++s) {
                const int32_t eid = *reinterpret_cast<const int32_t *>(ids_host.data() + t * ids->nb[1] + s * ids->nb[0]);
                if (eid == e) {
                    from_sorted[t * n_expert_used + s] = int32_t(to_sorted.size());
                    to_sorted.push_back(t * int(x->ne[1]) + (s % int(x->ne[1])));
                    counts[e]++;
                }
            }
        }
    }
    const int active = int(to_sorted.size());
    if (active == 0) {
        CUDA_CHECK(cudaMemsetAsync(dst->data, 0, ggml_nbytes(dst), stream));
        return;
    }

    ggml_cuda_pool_alloc<int32_t> idx_dev(ctx.pool(), size_t(active + pairs));
    CUDA_CHECK(cudaMemcpyAsync(idx_dev.get(), to_sorted.data(), size_t(active) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(idx_dev.get() + active, from_sorted.data(), size_t(pairs) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

    ggml_cuda_pool_alloc<float> x_sorted(ctx.pool(), size_t(active) * K);
    ggml_cuda_pool_alloc<float> y_sorted(ctx.pool(), size_t(active) * N);
    fitq_gather_f32_kernel<<<unsigned(active), 256, 0, stream>>>(
        static_cast<const float *>(x->data), x_sorted.get(), idx_dev.get(),
        K, active, int(x->ne[1]), x->nb[1] / sizeof(float), x->nb[2] / sizeof(float));

    int off = 0;
    for (int e = 0; e < n_experts; ++e) {
        if (counts[e] == 0) continue;
        fitq_mul_mat_slice(ctx, blob, meta.hdr, meta.descs[e],
            x_sorted.get() + size_t(off) * K, y_sorted.get() + size_t(off) * N, counts[e], stream);
        off += counts[e];
    }

    fitq_scatter_f32_kernel<<<unsigned(pairs), 256, 0, stream>>>(
        y_sorted.get(), static_cast<float *>(dst->data), idx_dev.get() + active, N, pairs);
}

#else

bool ggml_cuda_fitq_supports_mul_mat(const ggml_tensor *) { return false; }
bool ggml_cuda_fitq_supports_mul_mat_id(const ggml_tensor *) { return false; }
bool ggml_cuda_fitq_mul_mat_fast(const ggml_tensor *) { return false; }
bool ggml_cuda_fitq_mul_mat_id_fast(const ggml_tensor *) { return false; }
void ggml_cuda_mul_mat_fitq(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, ggml_tensor *) { GGML_ABORT("FITQ is CUDA only"); }
void ggml_cuda_mul_mat_id_fitq(ggml_backend_cuda_context &, ggml_tensor *) { GGML_ABORT("FITQ is CUDA only"); }

#endif
