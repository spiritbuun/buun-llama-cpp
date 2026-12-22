#pragma once
#include <mma.h>

// Compressed-weight GEMM for bounded dense prefill tiles. Decode into shared
// memory, reusing each weight across BM tokens without a full F16 reconstruction.
// The caller owns both Hadamard transforms. F16 inputs/weights and F32 accumulation
// match the cuBLAS path's precision, but not its floating-point reduction order.
// SM86 measurements favor BM=64 for short prompts, BM=128 for longer prompts.
template <int bits, int cb, int BM, int min_blocks>
__global__ void __launch_bounds__(256, min_blocks)
exl3_gemm_kernel(const uint8_t *weights, const half *xh, float *y, int k, int n, int m) {
#if __CUDA_ARCH__ >= 700
    using namespace nvcuda;
    constexpr int BN = 64, BK = BM <= 64 ? 128 : 64, STRIDE = BK + 8;
    static_assert(BM == 32 || BM == 64 || BM == 128);
    constexpr int MV = BM / 32;
    __shared__ __align__(32) half a[BN * STRIDE];
    __shared__ __align__(32) half b[BM * STRIDE];
    // The final K-loop barrier retires all readers of a before the epilogue.
    // Reuse that tile for warp-private output staging, saving 8 KiB per CTA.
    static_assert(sizeof(a) >= 8 * 256 * sizeof(float));
    float *c = reinterpret_cast<float *>(a);
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int n0 = blockIdx.x * BN, m0 = blockIdx.y * BM;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> fb[MV];
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[MV];
#pragma unroll
    for (int v = 0; v < MV; ++v) {
        wmma::fill_fragment(acc[v], 0.f);
    }
    for (int k0 = 0; k0 < k; k0 += BK) {
        for (int tile = warp; tile < (BN / 16) * (BK / 16); tile += 8) {
            const int nt = tile / (BK / 16), kt = tile % (BK / 16);
            const auto *tp = reinterpret_cast<const uint32_t *>(
                weights + (size_t(n0 / 16 + nt) * (k / 16) + (k0 / 16 + kt)) * 32 * bits);
            uint32_t w[8];
            exl3_int8::ext8w<bits>(tp, lane * 8, w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]);
            const int row = (lane & 3) * 2, col = lane / 4;
            half *dst = a + (nt * 16 + col) * STRIDE + kt * 16 + row;
            *reinterpret_cast<half2 *>(dst) = exl3_gemv::exl3_decode_pair<cb>(w[0], w[1]);
            *reinterpret_cast<half2 *>(dst + 8) = exl3_gemv::exl3_decode_pair<cb>(w[2], w[3]);
            *reinterpret_cast<half2 *>(dst + 8 * STRIDE) = exl3_gemv::exl3_decode_pair<cb>(w[4], w[5]);
            *reinterpret_cast<half2 *>(dst + 8 * STRIDE + 8) = exl3_gemv::exl3_decode_pair<cb>(w[6], w[7]);
        }
        for (int i = threadIdx.x; i < BM * BK / 8; i += 256) {
            const int row = i / (BK / 8), col = i % (BK / 8) * 8;
            *reinterpret_cast<uint4 *>(b + row * STRIDE + col) =
                m0 + row < m ? *reinterpret_cast<const uint4 *>(xh + size_t(m0 + row) * k + k0 + col)
                             : make_uint4(0, 0, 0, 0);
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            wmma::load_matrix_sync(fa, a + (warp / 2) * 16 * STRIDE + kk, STRIDE);
#pragma unroll
            for (int v = 0; v < MV; ++v) {
                wmma::load_matrix_sync(fb[v], b + ((warp % 2) * MV + v) * 16 * STRIDE + kk, STRIDE);
            }
#pragma unroll
            for (int v = 0; v < MV; ++v) {
                wmma::mma_sync(acc[v], fa, fb[v], acc[v]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int v = 0; v < MV; ++v) {
        wmma::store_matrix_sync(c + warp * 256, acc[v], 16, wmma::mem_col_major);
        __syncwarp();
        for (int i = lane; i < 256; i += 32) {
            const int row = n0 + (warp / 2) * 16 + i % 16, token = m0 + ((warp % 2) * MV + v) * 16 + i / 16;
            if (row < n && token < m) {
                y[size_t(token) * n + row] = c[warp * 256 + i];
            }
        }
        __syncwarp();
    }
#endif
}

struct exl3_grouped_tile {
    int32_t expert;
    int32_t row0;
    int32_t m_len;
};
static_assert(sizeof(exl3_grouped_tile) == 3 * sizeof(int32_t));

// Grouped MoE prefill variant of exl3_gemm_kernel: processes all active experts'
// sorted token tiles in one launch (zero F16 weight materialization, zero per-expert
// launch overhead). Caller runs grouped Hadamard input/output transforms.
template <int bits, int cb, int BM, int min_blocks>
__global__ void __launch_bounds__(256, min_blocks)
exl3_gemm_grouped_kernel(
        const uint8_t * __restrict__ weights_base, size_t expert_stride_bytes,
        const half * __restrict__ xh_base, float * __restrict__ y_base,
        const exl3_grouped_tile * __restrict__ tasks, int k, int n) {
#if __CUDA_ARCH__ >= 700
    using namespace nvcuda;
    constexpr int BN = 64, BK = BM <= 64 ? 128 : 64, STRIDE = BK + 8;
    static_assert(BM == 32 || BM == 64 || BM == 128);
    constexpr int MV = BM / 32;
    __shared__ __align__(32) half a[BN * STRIDE];
    __shared__ __align__(32) half b[BM * STRIDE];
    static_assert(sizeof(a) >= 8 * 256 * sizeof(float));
    float * c = reinterpret_cast<float *>(a);

    const int n_blocks = n / BN;
    const int task_idx = blockIdx.x / n_blocks;
    const int n0       = (blockIdx.x - task_idx * n_blocks) * BN;
    const exl3_grouped_tile t = tasks[task_idx];
    const uint8_t * weights = weights_base + size_t(t.expert) * expert_stride_bytes;
    const half    * xh      = xh_base + size_t(t.row0) * k;
    float         * y       = y_base  + size_t(t.row0) * n;
    const int m = t.m_len;

    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> fb[MV];
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[MV];
#pragma unroll
    for (int v = 0; v < MV; ++v) {
        wmma::fill_fragment(acc[v], 0.f);
    }
    for (int k0 = 0; k0 < k; k0 += BK) {
        for (int tile = warp; tile < (BN / 16) * (BK / 16); tile += 8) {
            const int nt = tile / (BK / 16), kt = tile % (BK / 16);
            const auto * tp = reinterpret_cast<const uint32_t *>(
                weights + (size_t(n0 / 16 + nt) * (k / 16) + (k0 / 16 + kt)) * 32 * bits);
            uint32_t w[8];
            exl3_int8::ext8w<bits>(tp, lane * 8, w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]);
            const int row = (lane & 3) * 2, col = lane / 4;
            half * dst = a + (nt * 16 + col) * STRIDE + kt * 16 + row;
            *reinterpret_cast<half2 *>(dst)              = exl3_gemv::exl3_decode_pair<cb>(w[0], w[1]);
            *reinterpret_cast<half2 *>(dst + 8)          = exl3_gemv::exl3_decode_pair<cb>(w[2], w[3]);
            *reinterpret_cast<half2 *>(dst + 8 * STRIDE) = exl3_gemv::exl3_decode_pair<cb>(w[4], w[5]);
            *reinterpret_cast<half2 *>(dst + 8 * STRIDE + 8) = exl3_gemv::exl3_decode_pair<cb>(w[6], w[7]);
        }
        for (int i = threadIdx.x; i < BM * BK / 8; i += 256) {
            const int row = i / (BK / 8), col = i % (BK / 8) * 8;
            *reinterpret_cast<uint4 *>(b + row * STRIDE + col) =
                row < m ? *reinterpret_cast<const uint4 *>(xh + size_t(row) * k + k0 + col)
                        : make_uint4(0, 0, 0, 0);
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            wmma::load_matrix_sync(fa, a + (warp / 2) * 16 * STRIDE + kk, STRIDE);
#pragma unroll
            for (int v = 0; v < MV; ++v) {
                wmma::load_matrix_sync(fb[v], b + ((warp % 2) * MV + v) * 16 * STRIDE + kk, STRIDE);
            }
#pragma unroll
            for (int v = 0; v < MV; ++v) {
                wmma::mma_sync(acc[v], fa, fb[v], acc[v]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int v = 0; v < MV; ++v) {
        wmma::store_matrix_sync(c + warp * 256, acc[v], 16, wmma::mem_col_major);
        __syncwarp();
        for (int i = lane; i < 256; i += 32) {
            const int row = n0 + (warp / 2) * 16 + i % 16, token = ((warp % 2) * MV + v) * 16 + i / 16;
            if (row < n && token < m) {
                y[size_t(token) * n + row] = c[warp * 256 + i];
            }
        }
        __syncwarp();
    }
#else
    (void) weights_base; (void) expert_stride_bytes; (void) xh_base; (void) y_base;
    (void) tasks; (void) k; (void) n;
#endif
}

template <int K2, int BN, int BK, int STRIDE>
__device__ __forceinline__ void exl3_mix_decode_tiles(
        const uint8_t * __restrict__ weights, half * __restrict__ a,
        int n0, int k, int k0, int warp, int lane) {
    constexpr size_t tile_bytes = size_t(16) * size_t(K2);
    const int k_tiles = k / 16;
    const int k0_t    = k0 / 16;
    const int n0_t    = n0 / 16;
    const int row     = (lane & 3) * 2;
    const int col     = lane / 4;
#pragma unroll
    for (int tile = warp; tile < (BN / 16) * (BK / 16); tile += 8) {
        const int nt = tile / (BK / 16), kt = tile % (BK / 16);
        const auto * tp = reinterpret_cast<const uint32_t *>(
            weights + (size_t(n0_t + nt) * k_tiles + (k0_t + kt)) * tile_bytes);
        uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
        exl3_int8::ext8w_hb<K2>(tp, lane * 8, w0, w1, w2, w3, w4, w5, w6, w7);
        half * dst = a + (nt * 16 + col) * STRIDE + kt * 16 + row;
        *reinterpret_cast<half2 *>(dst)                  = exl3_gemv::exl3_decode_pair<2>(w0, w1);
        *reinterpret_cast<half2 *>(dst + 8)              = exl3_gemv::exl3_decode_pair<2>(w2, w3);
        *reinterpret_cast<half2 *>(dst + 8 * STRIDE)     = exl3_gemv::exl3_decode_pair<2>(w4, w5);
        *reinterpret_cast<half2 *>(dst + 8 * STRIDE + 8) = exl3_gemv::exl3_decode_pair<2>(w6, w7);
    }
}

__device__ __forceinline__ void exl3_gemm_cp_async16_ca(void * smem, const void * glob) {
#if !defined(GGML_USE_HIP) && __CUDA_ARCH__ >= 800
    const unsigned s = unsigned(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(glob));
#else
    *static_cast<uint4 *>(smem) = *static_cast<const uint4 *>(glob);
#endif
}

// Grouped MoE prefill variant for EXL3_MIX (per-expert mixed half-bit widths K2, mul1 codebook):
// processes all active experts' sorted token tiles in one launch with zero per-expert launches.
template <int BM, int min_blocks, int BK_VAL = (BM <= 64 ? 128 : 64)>
__global__ void __launch_bounds__(256, min_blocks)
exl3_gemm_grouped_mix_kernel(
        const uint8_t * __restrict__ weights_base,
        const half * __restrict__ xh_base, float * __restrict__ y_base,
        const exl3_grouped_tile * __restrict__ tasks, int k, int n) {
#if __CUDA_ARCH__ >= 700
    using namespace nvcuda;
    constexpr int BN = 64, BK = BK_VAL, STRIDE = BK + 8;
    static_assert(BM == 32 || BM == 64 || BM == 128);
    static_assert(BK == 64 || BK == 128);
    constexpr int MV = BM / 32;
    __shared__ __align__(32) half a[BN * STRIDE];
    __shared__ __align__(32) half b[BM * STRIDE];
    static_assert(sizeof(a) >= 8 * 256 * sizeof(float));
    float * c = reinterpret_cast<float *>(a);

    const int n_blocks = n / BN;
    const int task_idx = blockIdx.x / n_blocks;
    const int n0       = (blockIdx.x - task_idx * n_blocks) * BN;
    const exl3_grouped_tile t = tasks[task_idx];
    const uint64_t entry = reinterpret_cast<const uint64_t *>(weights_base + sizeof(ggml_exl3_mix_header))[t.expert];
    const int k2 = int(entry & 0xffu);
    const uint8_t * weights = weights_base + (entry >> 8);
    const half    * xh      = xh_base + size_t(t.row0) * k;
    float         * y       = y_base  + size_t(t.row0) * n;
    const int m = t.m_len;

    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> fb[MV];
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[MV];
#pragma unroll
    for (int v = 0; v < MV; ++v) {
        wmma::fill_fragment(acc[v], 0.f);
    }
    for (int k0 = 0; k0 < k; k0 += BK) {
        for (int i = threadIdx.x; i < BM * BK / 8; i += 256) {
            const int row = i / (BK / 8), col = i % (BK / 8) * 8;
            if (row < m) {
                exl3_gemm_cp_async16_ca(b + row * STRIDE + col, xh + size_t(row) * k + k0 + col);
            } else {
                *reinterpret_cast<uint4 *>(b + row * STRIDE + col) = make_uint4(0, 0, 0, 0);
            }
        }
        exl3_int8::cp_async_commit();
        switch (k2) {
            case 3:  exl3_mix_decode_tiles<3,  BN, BK, STRIDE>(weights, a, n0, k, k0, warp, lane); break;
            case 4:  exl3_mix_decode_tiles<4,  BN, BK, STRIDE>(weights, a, n0, k, k0, warp, lane); break;
            case 5:  exl3_mix_decode_tiles<5,  BN, BK, STRIDE>(weights, a, n0, k, k0, warp, lane); break;
            case 6:  exl3_mix_decode_tiles<6,  BN, BK, STRIDE>(weights, a, n0, k, k0, warp, lane); break;
            case 7:  exl3_mix_decode_tiles<7,  BN, BK, STRIDE>(weights, a, n0, k, k0, warp, lane); break;
            case 8:  exl3_mix_decode_tiles<8,  BN, BK, STRIDE>(weights, a, n0, k, k0, warp, lane); break;
            case 10: exl3_mix_decode_tiles<10, BN, BK, STRIDE>(weights, a, n0, k, k0, warp, lane); break;
            case 12: exl3_mix_decode_tiles<12, BN, BK, STRIDE>(weights, a, n0, k, k0, warp, lane); break;
            case 14: exl3_mix_decode_tiles<14, BN, BK, STRIDE>(weights, a, n0, k, k0, warp, lane); break;
            case 16: exl3_mix_decode_tiles<16, BN, BK, STRIDE>(weights, a, n0, k, k0, warp, lane); break;
            default: exl3_mix_decode_tiles<2,  BN, BK, STRIDE>(weights, a, n0, k, k0, warp, lane); break;
        }
        exl3_int8::cp_async_wait<0>();
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            wmma::load_matrix_sync(fa, a + (warp / 2) * 16 * STRIDE + kk, STRIDE);
#pragma unroll
            for (int v = 0; v < MV; ++v) {
                wmma::load_matrix_sync(fb[v], b + ((warp % 2) * MV + v) * 16 * STRIDE + kk, STRIDE);
            }
#pragma unroll
            for (int v = 0; v < MV; ++v) {
                wmma::mma_sync(acc[v], fa, fb[v], acc[v]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int v = 0; v < MV; ++v) {
        wmma::store_matrix_sync(c + warp * 256, acc[v], 16, wmma::mem_col_major);
        __syncwarp();
        for (int i = lane; i < 256; i += 32) {
            const int row = n0 + (warp / 2) * 16 + i % 16, token = ((warp % 2) * MV + v) * 16 + i / 16;
            if (row < n && token < m) {
                y[size_t(token) * n + row] = c[warp * 256 + i];
            }
        }
        __syncwarp();
    }
#else
    (void) weights_base; (void) xh_base; (void) y_base;
    (void) tasks; (void) k; (void) n;
#endif
}
