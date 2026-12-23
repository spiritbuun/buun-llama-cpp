#pragma once

// EXL3 INT8 Tensor Core prefill for the mul1 codebook (K <= 5, SM80+):
//   1. reconstruct_int8_kernel<K2>: decodes EXL3 n-tile-major mul1 weights directly to
//      row-major [N_slice, K] int8 (half the reconstruct traffic and scratch VRAM of FP16).
//   2. had_in_quant_int8_smem_kernel<GLU_SILU>: single-DRAM-read input Hadamard + per-row
//      symmetric INT8 quantization (with optional fused SwiGLU for ffn_down).
//   3. igemm_had_kernel: 3-stage cp.async SM80+ mma.s8 (INT8 x INT8 -> INT32) GEMM with
//      fused 128-point output Hadamard + svh dequantization epilogue directly to F32.
//
// Follows exllamav3's INT8 prefill architecture (MIT, Copyright (c) 2025 Turboderp):
// exllamav3_ext/{igemm_had.cu, quant/reconstruct.cu, quant/hadamard.cu}.

#if !defined(GGML_USE_HIP)

#include <mutex>
#include "exl3-dq.cuh"
#include "exl3-had.cuh"
#include "exl3-gemv-int8.cuh"

namespace exl3_igemm {

// Exact mul1 codebook is (byte_sum - 510.2683) * K_INV, with K_INV = 1774 / 262144.
// q = (byte_sum - 509) >> 2 maps [0, 1020] -> [-128, 127] with bin center 4*q + 510.5, zero clipping.
static constexpr float RECON_INT8_SCALE_MUL1 = 4.0f * (1774.0f / 262144.0f);

static constexpr size_t HAD_IN_STATIC_SMEM = 256;

__device__ __forceinline__ uint32_t mul1_to_i8_byte(uint32_t w) {
    const uint32_t prod = w * 0x83DCD12Du;
    int s;
#if __CUDA_ARCH__ >= 610
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(s) : "r"(prod), "r"(0x01010101u), "r"(-509));
#else
    s = int((prod & 255u) + ((prod >> 8) & 255u) + ((prod >> 16) & 255u) + (prod >> 24)) - 509;
#endif
    return uint32_t(s >> 2);
}

// Reconstruct a 32 (N) x 128 (K) mul1 block from n-tile-major EXL3 storage directly into
// row-major [N_slice, K] int8_t. Each of 8 warps decodes 2 adjacent n-tiles for k-tile
// (kb * 8 + warp_id), packs 4 contiguous k-bytes via a 1-lane shuffle into bank-conflict-free
// s_out[32][36], and all 256 threads emit one coalesced 16-byte int4 store (full 128B lines).
template <int K2>
__global__ void __launch_bounds__(256) reconstruct_int8_kernel(
        const uint8_t * __restrict__ data,
        int8_t * __restrict__ dst,
        int k,
        int nt0) {
    const int tid     = threadIdx.x;
    const int lane    = tid & 31;
    const int warp_id = tid >> 5;
    const int nb      = blockIdx.x;
    const int kb      = blockIdx.y;
    const int k_tiles = k >> 4;
    const int kt      = kb * 8 + warp_id;

    __shared__ alignas(16) uint32_t s_out[32][36];

    const int col0    = lane >> 2; // 0..7
    const int k_u32_0 = warp_id * 4 + ((lane & 2) >> 1);
    const int k_u32_1 = k_u32_0 + 2;

#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        const int nt = nt0 + nb * 2 + ni;
        const uint32_t * tp = reinterpret_cast<const uint32_t *>(data + (size_t(nt) * k_tiles + kt) * 16 * K2);
        uint32_t w[8];
        exl3_int8::ext8w_hb<K2>(tp, lane << 3, w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]);

        const uint32_t p01 = __byte_perm(mul1_to_i8_byte(w[0]), mul1_to_i8_byte(w[1]), 0x0040u);
        const uint32_t p23 = __byte_perm(mul1_to_i8_byte(w[2]), mul1_to_i8_byte(w[3]), 0x0040u);
        const uint32_t p45 = __byte_perm(mul1_to_i8_byte(w[4]), mul1_to_i8_byte(w[5]), 0x0040u);
        const uint32_t p67 = __byte_perm(mul1_to_i8_byte(w[6]), mul1_to_i8_byte(w[7]), 0x0040u);

        const uint32_t q01 = __shfl_down_sync(0xffffffffu, p01, 1, 32);
        const uint32_t q23 = __shfl_down_sync(0xffffffffu, p23, 1, 32);
        const uint32_t q45 = __shfl_down_sync(0xffffffffu, p45, 1, 32);
        const uint32_t q67 = __shfl_down_sync(0xffffffffu, p67, 1, 32);

        if (!(lane & 1)) {
            const int row_n0 = ni * 16 + col0;
            const int row_n1 = row_n0 + 8;
            s_out[row_n0][k_u32_0] = __byte_perm(p01, q01, 0x5410u);
            s_out[row_n0][k_u32_1] = __byte_perm(p23, q23, 0x5410u);
            s_out[row_n1][k_u32_0] = __byte_perm(p45, q45, 0x5410u);
            s_out[row_n1][k_u32_1] = __byte_perm(p67, q67, 0x5410u);
        }
    }
    __syncthreads();

    const int row_n = tid >> 3; // 0..31
    const int vec_k = tid & 7;  // 0..7 (8 x 16B = 128B per row)
    const int4 val = reinterpret_cast<const int4 *>(s_out[row_n])[vec_k];
    reinterpret_cast<int4 *>(dst)[size_t(nb * 32 + row_n) * (k >> 4) + (kb * 8 + vec_k)] = val;
}

static void reconstruct_int8_rows(
        const uint8_t * data, int k2, int k, int row0, int rows, int8_t * dst, cudaStream_t stream) {
    GGML_ASSERT(k % 128 == 0 && row0 % 32 == 0 && rows % 32 == 0);
    const dim3 grid(rows / 32, k / 128);
    const int nt0 = row0 / 16;
    switch (k2) {
        case 2:  reconstruct_int8_kernel<2> <<<grid, 256, 0, stream>>>(data, dst, k, nt0); break;
        case 3:  reconstruct_int8_kernel<3> <<<grid, 256, 0, stream>>>(data, dst, k, nt0); break;
        case 4:  reconstruct_int8_kernel<4> <<<grid, 256, 0, stream>>>(data, dst, k, nt0); break;
        case 5:  reconstruct_int8_kernel<5> <<<grid, 256, 0, stream>>>(data, dst, k, nt0); break;
        case 6:  reconstruct_int8_kernel<6> <<<grid, 256, 0, stream>>>(data, dst, k, nt0); break;
        case 7:  reconstruct_int8_kernel<7> <<<grid, 256, 0, stream>>>(data, dst, k, nt0); break;
        case 8:  reconstruct_int8_kernel<8> <<<grid, 256, 0, stream>>>(data, dst, k, nt0); break;
        case 10: reconstruct_int8_kernel<10><<<grid, 256, 0, stream>>>(data, dst, k, nt0); break;
        default: GGML_ABORT("EXL3 INT8 reconstruct: unsupported half-bit width %d", k2);
    }
}

// Single-DRAM-read input Hadamard + per-row symmetric INT8 quantization.
// Applies suh + had128 / sqrt(128) first (smoothing outliers before absmax), stages F32 in smem,
// then quantizes to int8_t [-127, 127]. When GLU_SILU is true, computes silu(x) * up inline.
template <bool GLU_SILU>
__global__ void __launch_bounds__(256) had_in_quant_int8_smem_kernel(
        const float * __restrict__ x,
        const float * __restrict__ up,
        const half  * __restrict__ suh,
        int8_t      * __restrict__ xq,
        float       * __restrict__ row_scales,
        int k) {
    extern __shared__ float4 sx4[];
    const int row     = blockIdx.x;
    const int tid     = threadIdx.x;
    const int lane    = tid & 31;
    const int warp_id = tid >> 5;
    const int n_chunks = k >> 7; // k / 128

    const float * x_row  = x + size_t(row) * k;
    const float * up_row = GLU_SILU ? (up + size_t(row) * k) : nullptr;

    float local_amax = 0.0f;
    for (int blk = warp_id; blk < n_chunks; blk += 8) {
        const int col = blk * 128 + lane * 4;
        float4 xv = *reinterpret_cast<const float4 *>(x_row + col);
        if constexpr (GLU_SILU) {
            const float4 uv = *reinterpret_cast<const float4 *>(up_row + col);
            xv.x = (xv.x / (1.0f + __expf(-xv.x))) * uv.x;
            xv.y = (xv.y / (1.0f + __expf(-xv.y))) * uv.y;
            xv.z = (xv.z / (1.0f + __expf(-xv.z))) * uv.z;
            xv.w = (xv.w / (1.0f + __expf(-xv.w))) * uv.w;
        }
        const half2 s01 = *reinterpret_cast<const half2 *>(suh + col);
        const half2 s23 = *reinterpret_cast<const half2 *>(suh + col + 2);
        float v0 = xv.x * __low2float(s01);
        float v1 = xv.y * __high2float(s01);
        float v2 = xv.z * __low2float(s23);
        float v3 = xv.w * __high2float(s23);
        exl3_had::had128(v0, v1, v2, v3, lane);
        v0 *= exl3_had::SCALE;
        v1 *= exl3_had::SCALE;
        v2 *= exl3_had::SCALE;
        v3 *= exl3_had::SCALE;
        sx4[col >> 2] = make_float4(v0, v1, v2, v3);
        const float m01 = fmaxf(fabsf(v0), fabsf(v1));
        const float m23 = fmaxf(fabsf(v2), fabsf(v3));
        local_amax = fmaxf(local_amax, fmaxf(m01, m23));
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_amax = fmaxf(local_amax, __shfl_xor_sync(0xffffffffu, local_amax, off));
    }
    __shared__ float s_amax[8];
    if (lane == 0) {
        s_amax[warp_id] = local_amax;
    }
    __syncthreads();
    __shared__ float s_inv_scale;
    if (tid == 0) {
        float am = s_amax[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            am = fmaxf(am, s_amax[w]);
        }
        row_scales[row] = am * (1.0f / 127.0f);
        s_inv_scale     = (am > 0.0f && isfinite(am)) ? (127.0f / am) : 0.0f;
    }
    __syncthreads();

    const float inv_scale = s_inv_scale;
    uint32_t * xq4 = reinterpret_cast<uint32_t *>(xq + size_t(row) * k);
    const int k4 = k >> 2;
    for (int i = tid; i < k4; i += 256) {
        const float4 v = sx4[i];
        int q0 = __float2int_rn(v.x * inv_scale);
        int q1 = __float2int_rn(v.y * inv_scale);
        int q2 = __float2int_rn(v.z * inv_scale);
        int q3 = __float2int_rn(v.w * inv_scale);
        q0 = max(-127, min(127, q0));
        q1 = max(-127, min(127, q1));
        q2 = max(-127, min(127, q2));
        q3 = max(-127, min(127, q3));
        const uint32_t p01 = __byte_perm(uint32_t(q0), uint32_t(q1), 0x0040u);
        const uint32_t p23 = __byte_perm(uint32_t(q2), uint32_t(q3), 0x0040u);
        xq4[i] = __byte_perm(p01, p23, 0x5410u);
    }
}

// 2-pass fallback when k * sizeof(float) + static smem exceeds device smpbo.
__global__ void __launch_bounds__(256) had_in_quant_int8_2pass_kernel(
        const float * __restrict__ x,
        const half  * __restrict__ suh,
        int8_t      * __restrict__ xq,
        float       * __restrict__ row_scales,
        int k) {
    const int row      = blockIdx.x;
    const int tid      = threadIdx.x;
    const int lane     = tid & 31;
    const int warp_id  = tid >> 5;
    const int n_chunks = k >> 7;
    const float * x_row = x + size_t(row) * k;

    float local_amax = 0.0f;
    for (int blk = warp_id; blk < n_chunks; blk += 8) {
        const int col = blk * 128 + lane * 4;
        const float4 xv = *reinterpret_cast<const float4 *>(x_row + col);
        const half2 s01 = *reinterpret_cast<const half2 *>(suh + col);
        const half2 s23 = *reinterpret_cast<const half2 *>(suh + col + 2);
        float v0 = xv.x * __low2float(s01);
        float v1 = xv.y * __high2float(s01);
        float v2 = xv.z * __low2float(s23);
        float v3 = xv.w * __high2float(s23);
        exl3_had::had128(v0, v1, v2, v3, lane);
        const float m01 = fmaxf(fabsf(v0), fabsf(v1));
        const float m23 = fmaxf(fabsf(v2), fabsf(v3));
        local_amax = fmaxf(local_amax, fmaxf(m01, m23));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_amax = fmaxf(local_amax, __shfl_xor_sync(0xffffffffu, local_amax, off));
    }
    __shared__ float s_amax[8];
    if (lane == 0) {
        s_amax[warp_id] = local_amax;
    }
    __syncthreads();
    __shared__ float s_inv_scale;
    if (tid == 0) {
        float am = s_amax[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            am = fmaxf(am, s_amax[w]);
        }
        const float am_scaled = am * exl3_had::SCALE;
        row_scales[row] = am_scaled * (1.0f / 127.0f);
        s_inv_scale     = (am > 0.0f && isfinite(am)) ? (127.0f / am) : 0.0f;
    }
    __syncthreads();

    const float inv_scale = s_inv_scale;
    uint32_t * xq4 = reinterpret_cast<uint32_t *>(xq + size_t(row) * k);
    for (int blk = warp_id; blk < n_chunks; blk += 8) {
        const int col = blk * 128 + lane * 4;
        const float4 xv = *reinterpret_cast<const float4 *>(x_row + col);
        const half2 s01 = *reinterpret_cast<const half2 *>(suh + col);
        const half2 s23 = *reinterpret_cast<const half2 *>(suh + col + 2);
        float v0 = xv.x * __low2float(s01);
        float v1 = xv.y * __high2float(s01);
        float v2 = xv.z * __low2float(s23);
        float v3 = xv.w * __high2float(s23);
        exl3_had::had128(v0, v1, v2, v3, lane);
        int q0 = max(-127, min(127, __float2int_rn(v0 * inv_scale)));
        int q1 = max(-127, min(127, __float2int_rn(v1 * inv_scale)));
        int q2 = max(-127, min(127, __float2int_rn(v2 * inv_scale)));
        int q3 = max(-127, min(127, __float2int_rn(v3 * inv_scale)));
        const uint32_t p01 = __byte_perm(uint32_t(q0), uint32_t(q1), 0x0040u);
        const uint32_t p23 = __byte_perm(uint32_t(q2), uint32_t(q3), 0x0040u);
        xq4[col >> 2] = __byte_perm(p01, p23, 0x5410u);
    }
}

static bool had_in_quant_smem_fits(int device, int k) {
    const size_t smem_bytes = size_t(k) * sizeof(float);
    const size_t max_smem   = size_t(ggml_cuda_info().devices[device].smpbo);
    return smem_bytes + HAD_IN_STATIC_SMEM <= max_smem;
}

template <bool GLU_SILU>
static void launch_had_in_quant_int8(
        ggml_backend_cuda_context & ctx,
        const float * x, const float * up, const half * suh,
        int8_t * xq, float * row_scales, int k, int m, cudaStream_t stream) {
    const size_t smem_bytes = size_t(k) * sizeof(float);
    if (had_in_quant_smem_fits(ctx.device, k)) {
        const size_t max_smem = size_t(ggml_cuda_info().devices[ctx.device].smpbo);
        if (smem_bytes + HAD_IN_STATIC_SMEM > 48u * 1024u) {
            static std::once_flag attr_once[GGML_CUDA_MAX_DEVICES];
            std::call_once(attr_once[ctx.device], [&]() {
                ggml_cuda_set_max_dynamic_smem(
                    had_in_quant_int8_smem_kernel<GLU_SILU>,
                    int(max_smem - HAD_IN_STATIC_SMEM));
            });
        }
        had_in_quant_int8_smem_kernel<GLU_SILU><<<m, 256, smem_bytes, stream>>>(
            x, up, suh, xq, row_scales, k);
    } else {
        GGML_ASSERT(!GLU_SILU);
        had_in_quant_int8_2pass_kernel<<<m, 256, 0, stream>>>(x, suh, xq, row_scales, k);
    }
}

// ---- SM80+ INT8 Tensor Core GEMM with fused 128-point Hadamard + dequant epilogue ----------

constexpr int BM = 128, BN = 128, BK = 64;
constexpr int WARPS_M = 2, WARPS_N = 4, THREADS = WARPS_M * WARPS_N * 32;
constexpr int WM = BM / WARPS_M, WN = BN / WARPS_N;
constexpr int MT = WM / 16, NT = WN / 8;
constexpr int STAGES = 3;
constexpr int GROUP_M = 8;
constexpr int A_STAGE = BM * BK;
constexpr int B_STAGE = BN * BK;
constexpr int STAGE_STRIDE = A_STAGE + B_STAGE;      // 16384 B
constexpr int SMEM_BYTES   = STAGES * STAGE_STRIDE;  // 49152 B (48 KiB)
constexpr int EP_STRIDE    = 132;                    // 128 + 4 ints (16B aligned, 64 * 132 * 4 = 33792 B <= 48 KiB)

static_assert(SMEM_BYTES == 49152, "expected 48 KiB shared memory");
static_assert(64 * EP_STRIDE * int(sizeof(int32_t)) <= SMEM_BYTES, "epilogue staging exceeds SMEM");

__device__ __forceinline__ uint32_t smem_u32(const void * p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp_async16_u32(uint32_t smem_addr, const void * gmem, bool pred) {
#if __CUDA_ARCH__ >= 800
    const int src_size = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem), "r"(src_size));
#else
    (void) smem_addr; (void) gmem; (void) pred;
#endif
}

__device__ __forceinline__ void cp_async16_u32_unpred(uint32_t smem_addr, const void * gmem) {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(smem_addr), "l"(gmem));
#else
    (void) smem_addr; (void) gmem;
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
#endif
}

__device__ __forceinline__ void ldmatrix_x4_u32(uint32_t * r, uint32_t smem_addr) {
#if __CUDA_ARCH__ >= 750
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_addr));
#else
    (void) r; (void) smem_addr;
#endif
}

__device__ __forceinline__ void mma_s8(int32_t * c, const uint32_t * a, const uint32_t * b) {
#if __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    (void) c; (void) a; (void) b;
#endif
}

// Computes Y[m, row0..row0+N) = (had128(A[m, :] @ B^T) * (row_scales[m] * w_scale_r)) * svh[row0..row0+N)
// A: [M, K] int8 row-major, B: [N, K] int8 row-major, Y: [M, ldy] float32.
// Requires K % 64 == 0, N % 128 == 0; M arbitrary. Zero int32 DRAM scratch buffer.
__global__ void __launch_bounds__(THREADS, 2) igemm_had_f32_kernel(
        const int8_t * __restrict__ A,
        const int8_t * __restrict__ B,
        float        * __restrict__ Y,
        const float  * __restrict__ row_scales,
        const half   * __restrict__ svh,
        const float w_scale_r,
        const int M,
        const int N,
        const int K,
        const int row0,
        const int64_t ldy) {
#if __CUDA_ARCH__ >= 800
    __shared__ __align__(16) int8_t smem[SMEM_BYTES];
    const uint32_t smem_base = smem_u32(smem);

    // L2-friendly grouped tile rasterization
    const int grid_n     = gridDim.x;
    const int grid_m     = gridDim.y;
    const int bid        = blockIdx.y * grid_n + blockIdx.x;
    const int group_size = GROUP_M * grid_n;
    const int group      = bid / group_size;
    const int first_m    = group * GROUP_M;
    const int gm_eff     = min(GROUP_M, grid_m - first_m);
    const int in_group   = bid - group * group_size;
    const int bm         = (first_m + in_group % gm_eff) * BM;
    const int bn         = (in_group / gm_eff) * BN;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp >> 2;
    const int wn   = warp & 3;

    const int r0 = tid >> 2, ch0 = tid & 3;
    const int r1 = r0 + 64;
    const int sw0 = ch0 ^ ((r0 >> 1) & 3);
    const int sw1 = ch0 ^ ((r1 >> 1) & 3);
    const bool pred0 = (bm + r0) < M;
    const bool pred1 = (bm + r1) < M;

    const int8_t * gA0 = A + size_t(pred0 ? (bm + r0) : 0) * K + ch0 * 16;
    const int8_t * gA1 = A + size_t(pred1 ? (bm + r1) : 0) * K + ch0 * 16;
    const int8_t * gB0 = B + size_t(bn + r0) * K + ch0 * 16;
    const int8_t * gB1 = B + size_t(bn + r1) * K + ch0 * 16;

    const uint32_t sA_wr0 = smem_base + r0 * BK + sw0 * 16;
    const uint32_t sA_wr1 = smem_base + r1 * BK + sw1 * 16;
    const uint32_t sB_wr0 = smem_base + A_STAGE + r0 * BK + sw0 * 16;
    const uint32_t sB_wr1 = smem_base + A_STAGE + r1 * BK + sw1 * 16;

    const int lrow   = lane & 15;
    const int lchunk = lane >> 4;
    uint32_t sA_rd[MT][2];
#pragma unroll
    for (int i = 0; i < MT; ++i) {
        const int ra = wm * WM + i * 16 + lrow;
        const int sw = (ra >> 1) & 3;
        sA_rd[i][0] = smem_base + ra * BK + (lchunk ^ sw) * 16;
        sA_rd[i][1] = smem_base + ra * BK + ((2 + lchunk) ^ sw) * 16;
    }
    uint32_t sB_rd[2][2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int rb = wn * WN + j * 16 + lrow;
        const int sw = (rb >> 1) & 3;
        sB_rd[j][0] = smem_base + A_STAGE + rb * BK + (lchunk ^ sw) * 16;
        sB_rd[j][1] = smem_base + A_STAGE + rb * BK + ((2 + lchunk) ^ sw) * 16;
    }

    int32_t acc[MT][NT][4];
#pragma unroll
    for (int i = 0; i < MT; ++i) {
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0;
        }
    }

    const int KT = K / BK;
    auto issue_stage = [&](uint32_t st_off) {
        cp_async16_u32(sA_wr0 + st_off, gA0, pred0);
        cp_async16_u32(sA_wr1 + st_off, gA1, pred1);
        cp_async16_u32_unpred(sB_wr0 + st_off, gB0);
        cp_async16_u32_unpred(sB_wr1 + st_off, gB1);
        gA0 += BK; gA1 += BK; gB0 += BK; gB1 += BK;
    };

    if (0 < KT) issue_stage(0);
    cp_async_commit();
    if (1 < KT) issue_stage(STAGE_STRIDE);
    cp_async_commit();

    uint32_t af[2][4];
    uint32_t bf[2][NT][2];
    auto load_b = [&](int buf, uint32_t st_off, int kk) {
        uint32_t ra[4], rb[4];
        ldmatrix_x4_u32(ra, sB_rd[0][kk] + st_off);
        ldmatrix_x4_u32(rb, sB_rd[1][kk] + st_off);
        bf[buf][0][0] = ra[0]; bf[buf][0][1] = ra[2];
        bf[buf][1][0] = ra[1]; bf[buf][1][1] = ra[3];
        bf[buf][2][0] = rb[0]; bf[buf][2][1] = rb[2];
        bf[buf][3][0] = rb[1]; bf[buf][3][1] = rb[3];
    };

    uint32_t rd_off = 0;
    uint32_t wr_off = 2 * STAGE_STRIDE;

    cp_async_wait<1>();
    __syncthreads();

    for (int kt = 0; kt < KT; ++kt) {
        load_b(0, rd_off, 0);
        ldmatrix_x4_u32(af[0], sA_rd[0][0] + rd_off);
#pragma unroll
        for (int i = 0; i < MT; ++i) {
            if (i + 1 < MT) ldmatrix_x4_u32(af[(i + 1) & 1], sA_rd[i + 1][0] + rd_off);
            else            load_b(1, rd_off, 1);
            const int cur = i & 1;
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                mma_s8(acc[i][j], af[cur], bf[0][j]);
            }
        }

        if (kt + 2 < KT) issue_stage(wr_off);
        cp_async_commit();

        ldmatrix_x4_u32(af[0], sA_rd[0][1] + rd_off);
#pragma unroll
        for (int i = 0; i < MT; ++i) {
            if (i + 1 < MT) ldmatrix_x4_u32(af[(i + 1) & 1], sA_rd[i + 1][1] + rd_off);
            const int cur = i & 1;
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                mma_s8(acc[i][j], af[cur], bf[1][j]);
            }
        }

        rd_off = (rd_off == 2 * STAGE_STRIDE) ? 0 : (rd_off + STAGE_STRIDE);
        wr_off = (wr_off == 2 * STAGE_STRIDE) ? 0 : (wr_off + STAGE_STRIDE);

        if (kt + 1 < KT) {
            cp_async_wait<1>();
            __syncthreads();
        }
    }

    // Drain async copies and repurpose 48 KiB SMEM for the fused 128-point Hadamard + dequant epilogue
    cp_async_wait<0>();
    __syncthreads();

    const int svh_col = row0 + bn + lane * 4;
    const half2 s01 = *reinterpret_cast<const half2 *>(svh + svh_col);
    const half2 s23 = *reinterpret_cast<const half2 *>(svh + svh_col + 2);
    const float sv0 = __low2float(s01);
    const float sv1 = __high2float(s01);
    const float sv2 = __low2float(s23);
    const float sv3 = __high2float(s23);

    int32_t * s_ep = reinterpret_cast<int32_t *>(smem);
    const int g = lane >> 2;
    const int t = lane & 3;

#pragma unroll
    for (int p = 0; p < 2; ++p) {
        if (p > 0) __syncthreads();
        const int i_base = p * 2;

#pragma unroll
        for (int ii = 0; ii < 2; ++ii) {
            const int i = i_base + ii;
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                const int col   = wn * WN + j * 8 + t * 2;
                const int ep_r0 = wm * 32 + ii * 16 + g;
                const int ep_r1 = ep_r0 + 8;
                *reinterpret_cast<int2 *>(s_ep + ep_r0 * EP_STRIDE + col) = make_int2(acc[i][j][0], acc[i][j][1]);
                *reinterpret_cast<int2 *>(s_ep + ep_r1 * EP_STRIDE + col) = make_int2(acc[i][j][2], acc[i][j][3]);
            }
        }
        __syncthreads();

#pragma unroll
        for (int rr = 0; rr < 8; ++rr) {
            const int r       = warp + rr * 8;
            const int local_m = (r < 32) ? (i_base * 16 + r) : (64 + i_base * 16 + (r - 32));
            const int grow    = bm + local_m;
            if (grow >= M) continue;

            const int4 vi = reinterpret_cast<const int4 *>(s_ep + r * EP_STRIDE)[lane];
            float h0 = float(vi.x);
            float h1 = float(vi.y);
            float h2 = float(vi.z);
            float h3 = float(vi.w);
            exl3_had::had128(h0, h1, h2, h3, lane);

            const float sc = row_scales[grow] * w_scale_r;
            float * dst = Y + size_t(grow) * ldy + row0 + bn;
            reinterpret_cast<float4 *>(dst)[lane] = make_float4(
                h0 * sc * sv0, h1 * sc * sv1, h2 * sc * sv2, h3 * sc * sv3);
        }
    }
#else
    (void) A; (void) B; (void) Y; (void) row_scales; (void) svh;
    (void) w_scale_r; (void) M; (void) N; (void) K; (void) row0; (void) ldy;
    __trap();
#endif
}

static void launch_igemm_had_f32(
        int device,
        const int8_t * A, const int8_t * B, float * Y,
        const float * row_scales, const half * svh,
        int M, int N, int K, int row0, int64_t ldy, cudaStream_t stream) {
    GGML_ASSERT(K % 64 == 0 && N % 128 == 0);
    // Request max SMEM carveout (100 KiB on sm_86/89/120) so 2 x 48 KiB CTAs/SM run concurrently.
    static std::once_flag carveout_once[GGML_CUDA_MAX_DEVICES];
    std::call_once(carveout_once[device], [&]() {
        // Trigger lazy module load through ggml_cuda_set_max_dynamic_smem (handles MoE-cache OOM trim).
        ggml_cuda_set_max_dynamic_smem(igemm_had_f32_kernel, 0);
        CUDA_CHECK(cudaFuncSetAttribute(
            igemm_had_f32_kernel,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            cudaSharedmemCarveoutMaxShared));
    });
    const dim3 grid(N / BN, (M + BM - 1) / BM);
    const float w_scale_r = RECON_INT8_SCALE_MUL1 * exl3_had::SCALE;
    igemm_had_f32_kernel<<<grid, THREADS, 0, stream>>>(
        A, B, Y, row_scales, svh, w_scale_r, M, N, K, row0, ldy);
}

} // namespace exl3_igemm

#endif // !defined(GGML_USE_HIP)
