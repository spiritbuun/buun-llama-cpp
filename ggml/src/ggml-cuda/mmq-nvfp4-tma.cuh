#pragma once

// The packed NVFP4 and MMQ activation layouts are unchanged. TMA brings two
// K256 stages into shared memory while the current stage feeds the same K64
// MMA/reduction sequence as the generic whole-K kernel.
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 12080

#include "kernel-params.cuh"

namespace {

static_assert(QK_NVFP4 == 64 && sizeof(block_nvfp4) == 36 && sizeof(block_fp4_mmq) == 144);

struct nvfp4_tma_storage {
    alignas(128) int ids[128];
    alignas(128) int x[2][128 * 36];
    alignas(128) int y[2][128 * 36];
    alignas(16) uint64_t full[2];
};

#ifdef BLACKWELL_MMA_AVAILABLE
static __device__ __forceinline__ unsigned nvfp4_smem(const void * p) {
    return unsigned(__cvta_generic_to_shared(p));
}

static __device__ __forceinline__ void nvfp4_tma_wait(uint64_t * barrier, unsigned phase) {
    asm volatile(
        "{ .reg .pred p; AGAIN%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; "
        "@!p bra AGAIN%=; }" :: "r"(nvfp4_smem(barrier)), "r"(phase) : "memory");
}

static __device__ __forceinline__ void nvfp4_tma_copy(
        int * x, int * y, const CUtensorMap * map, const int * activation,
        int row, int stage, uint64_t * barrier) {
    constexpr int bytes = 128 * 36 * sizeof(int);
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
        :: "r"(nvfp4_smem(barrier)), "r"(2 * bytes) : "memory");
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2, %3}], [%4];"
        :: "r"(nvfp4_smem(x)), "l"(map), "r"(stage * 36), "r"(row),
           "r"(nvfp4_smem(barrier)) : "memory");
    asm volatile(
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
        :: "r"(nvfp4_smem(y)), "l"(activation), "r"(bytes), "r"(nvfp4_smem(barrier)) : "memory");
}

static __device__ __forceinline__ void nvfp4_tma_dot(const int * x, const int * y, float * sum) {
    using TA = tile<16, 8, int>;
    using TB = tile<8, 8, int>;
    using TC = tile<16, 8, float>;
    constexpr int ntiles = 2, nfrags = 4;
    y += (threadIdx.y % ntiles) * 8 * 36;
    const int ia = threadIdx.x / 4 + (threadIdx.x % 2) * 8;
    const int ib = threadIdx.x / 4;
    const int i0 = (threadIdx.y / ntiles) * 32;
    TA A[ntiles][nfrags];
    uint32_t sa[ntiles][nfrags];
#pragma unroll
    for (int n = 0; n < ntiles; ++n) {
#pragma unroll
        for (int f = 0; f < nfrags; ++f) {
#pragma unroll
            for (int l = 0; l < TA::ne; ++l) {
                // Match load_ldmatrix(A)'s four m8n8 matrices, not the
                // accumulator-oriented tile<int>::get_i/get_j mapping.
                const int row = threadIdx.x / 4 + (l % 2) * 8;
                const int col = threadIdx.x % 4 + (l / 2) * 4;
                A[n][f].x[l] = x[(i0 + n * 16 + row) * 36 + f * 9 + 1 + col];
            }
            sa[n][f] = x[(i0 + n * 16 + ia) * 36 + f * 9];
        }
    }
#pragma unroll
    for (int j0 = 0; j0 < 128; j0 += 16) {
        TB B[nfrags];
        uint32_t sb[nfrags];
#pragma unroll
        for (int f = 0; f < nfrags; ++f) {
            load_generic(B[f], y + 4 + j0 * 36 + f * 8, 36);
            sb[f] = y[(j0 + ib) * 36 + f];
        }
#pragma unroll
        for (int n = 0; n < ntiles; ++n) {
#pragma unroll
            for (int f = 0; f < nfrags; ++f) {
                // A fresh MMA accumulator per K64 preserves generic MMQ's
                // rounding; accumulating directly into sum is not equivalent.
                TC C = {};
                mma_block_scaled_fp4<GGML_TYPE_NVFP4>(C, A[n][f], B[f], sa[n][f], sb[f]);
#pragma unroll
                for (int l = 0; l < TC::ne; ++l) {
                    sum[(j0 / 8 + n) * TC::ne + l] += C.x[l];
                }
            }
        }
    }
}
#endif

static __global__ __launch_bounds__(256, 1) void mul_mat_nvfp4_tma(
// MSVC host stubs cannot take the over-aligned descriptor by value.
#if defined(_MSC_VER)
        const CUtensorMap * map,
#elif !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
        const __grid_constant__ CUtensorMap map,
#else
        const CUtensorMap map,
#endif
        const int * activation,
        const float * scale, float * dst, int n, int m, int k) {
#ifdef BLACKWELL_MMA_AVAILABLE
#if defined(_MSC_VER)
    const CUtensorMap * map_ptr = map;
    ggml_cuda_acquire_kernel_params(map_ptr);
#else
    const CUtensorMap * map_ptr = &map;
#endif
    const int mt = (m + 127) / 128, nt = n / 128;
    const int tid = threadIdx.y * 32 + threadIdx.x;
    int it, jt;
    if (m >= 1024) {
        const int group = blockIdx.x / (8 * mt), first = group * 8;
        const int width = min(8, nt - first), within = blockIdx.x - group * 8 * mt;
        it = first + within % width;
        jt = within / width;
    } else {
        it = blockIdx.x / mt;
        jt = blockIdx.x % mt;
    }
    extern __shared__ __align__(128) unsigned char shared[];
    auto & s = *reinterpret_cast<nvfp4_tma_storage *>(shared);
    if (tid < 128) {
        s.ids[tid] = tid;
    }
    if (tid == 0) {
        for (int i = 0; i < 2; ++i) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;"
                :: "r"(nvfp4_smem(s.full + i)) : "memory");
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    const int * y = activation + jt * 128 * 36;
    if (tid == 0) {
        nvfp4_tma_copy(s.x[0], s.y[0], map_ptr, y, it * 128, 0, s.full);
    }
    float sum[64] = {};
    for (int h = 0; h < k / 256; ++h) {
        const int slot = h % 2;
        nvfp4_tma_wait(s.full + slot, (h / 2) & 1);
        if (tid == 0 && h + 1 < k / 256) {
            nvfp4_tma_copy(s.x[slot ^ 1], s.y[slot ^ 1], map_ptr,
                y + size_t(m) * (h + 1) * 36, it * 128, h + 1, s.full + (slot ^ 1));
        }
        nvfp4_tma_dot(s.x[slot], s.y[slot], sum);
        // All consumers finish before this stage can be reused two steps later.
        __syncthreads();
    }
    ggml_cuda_mmq_write_back_mma<GGML_TYPE_NVFP4, 128, false>(sum, s.ids,
        dst + it * 128 + jt * 128 * n, scale + jt * 128, n, n - it * 128 - 1, m - jt * 128 - 1);
#else
    GGML_UNUSED_VARS(map, activation, scale, dst, n, m, k);
    NO_DEVICE_CODE;
#endif
}

} // namespace
#endif

bool ggml_cuda_mmq_nvfp4_tma(ggml_backend_cuda_context & ctx, const mmq_args & a, cudaStream_t stream) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 12080
    const auto & device = ggml_cuda_info().devices[ggml_cuda_get_device()];
    if (device.cc != GGML_CUDA_CC_BLACKWELL || !blackwell_mma_available(device.cc) ||
        device.smpbo < sizeof(nvfp4_tma_storage) ||
        a.ids_dst || a.expert_bounds || !a.y_scale ||
        a.ncols_x % 512 || a.nrows_x % 128 || a.ncols_dst < 128 ||
        a.ncols_y != a.ncols_dst || a.ncols_max != a.ncols_dst || a.nrows_dst != a.nrows_x ||
        a.stride_row_x != a.ncols_x / QK_NVFP4 ||
        a.nchannels_x != 1 || a.nchannels_y != 1 || a.nsamples_x != 1 || a.nsamples_y != 1 ||
        uintptr_t(a.x) % 16 || uintptr_t(a.y) % 16) {
        return false;
    }
    // Dense MMQ allocates J_max extra activation blocks after the final K
    // block. J=128 is selected by the caller, so the unmasked final bulk load
    // stays inside that allocation; writeback masks token tails before scales.
    CUtensorMap map{};
    const uint64_t dims[] = {uint64_t(a.ncols_x / QK_NVFP4 * 9), uint64_t(a.nrows_x)};
    const uint64_t strides[] = {uint64_t(a.ncols_x / QK_NVFP4 * sizeof(block_nvfp4))};
    const uint32_t box[] = {36, 128}, element[] = {1, 1};
    CU_CHECK(cuTensorMapEncodeTiled(&map, CU_TENSOR_MAP_DATA_TYPE_UINT32, 2,
        const_cast<char *>(a.x), dims, strides, box, element,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
        CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
    constexpr size_t bytes = sizeof(nvfp4_tma_storage);
    CUDA_SET_SHARED_MEMORY_LIMIT(mul_mat_nvfp4_tma, bytes);
#if defined(_MSC_VER)
    ggml_cuda_pool_alloc<CUtensorMap> device_map(ctx.pool(ggml_cuda_get_device()), 1);
    CUDA_CHECK(ggml_cuda_upload_kernel_params(map, device_map.get(), stream));
    const auto launch_map = device_map.get();
#else
    GGML_UNUSED(ctx);
    const auto & launch_map = map;
#endif
    mul_mat_nvfp4_tma<<<(a.nrows_x / 128) * ((a.ncols_dst + 127) / 128), dim3(32, 8), bytes, stream>>>(
        launch_map, a.y, a.y_scale, a.dst, int(a.nrows_x), int(a.ncols_dst), int(a.ncols_x));
    CUDA_CHECK(cudaGetLastError());
    return true;
#else
    GGML_UNUSED_VARS(ctx, a, stream);
    return false;
#endif
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 12080
namespace {

template <int J>
struct nvfp4_tma_sparse_storage {
    static constexpr int EP_COLS      = J < 64 ? J : 64;
    static constexpr int EP_COLS_HALF = J < 32 ? J : 32;
    struct ovl_ep_t {
        alignas(128) int   x0_reserved[128 * 36];
        alignas(128) float ep1[EP_COLS_HALF][132];
    };
    alignas(128) int   ids[J];
    alignas(128) float w_comb[J];
    alignas(16)  int   task[4];
    union {
        alignas(128) int      x[2][128 * 36];
        alignas(128) float    ep_f32[EP_COLS][132];
        alignas(128) ovl_ep_t ovl;
    };
    alignas(128) int   y[2][J * 36];
    alignas(16)  uint64_t full[2];
};

struct nvfp4_tma_sparse_n64_storage {
    alignas(128) int   ids[8];
    alignas(128) float w_comb[8];
    alignas(128) int   x[2][64 * 36];
    alignas(128) int   y[2][8 * 36];
    alignas(16)  uint64_t full[2];
};

#ifdef BLACKWELL_MMA_AVAILABLE
static __device__ __forceinline__ void nvfp4_tma_copy_sparse_n64(
        int * x, int * y, const CUtensorMap * map, const int * activation,
        int row, int stage, int y_cols, uint64_t * barrier) {
    constexpr int bytes_x = 64 * 36 * sizeof(int);
    const int bytes_y = y_cols * 36 * sizeof(int);
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
        :: "r"(nvfp4_smem(barrier)), "r"(bytes_x + bytes_y) : "memory");
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2, %3}], [%4];"
        :: "r"(nvfp4_smem(x)), "l"(map), "r"(stage * 36), "r"(row),
           "r"(nvfp4_smem(barrier)) : "memory");
    asm volatile(
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
        :: "r"(nvfp4_smem(y)), "l"(activation), "r"(bytes_y), "r"(nvfp4_smem(barrier)) : "memory");
}

template <int nfrags>
static __device__ __forceinline__ void nvfp4_async_copy_stage_n64(
        int * sx, int * sy,
        const int * gx, const int * gy,
        const int stride_x_i32, const int tid, const int y_cols) {
    // 4 warps (128 threads), each warp owns 16 rows (r_base = threadIdx.y * 16).
    const unsigned sx_base = nvfp4_smem(sx);
    const int lane = threadIdx.x;
    const int r_base = threadIdx.y * 16;
    if constexpr (nfrags == 4) {
        // Even rows (r_base + 0,2,4,...,14) are 16-byte aligned (weights%16==0, row_base even, 36*4=144%16==0).
        // Use 16-byte cp.async.cg.L2::256B for even rows (and all rows when stride_x_i32%4==0).
        if ((stride_x_i32 & 3) == 0) {
            // All 16 rows are 16B aligned: 9 uint4/row; copy 3 rows (27 lanes) per iter (5 iters + 1 row).
            const int r_in3 = lane / 9;
            const int c9    = lane - r_in3 * 9;
#pragma unroll
            for (int rr = 0; rr < 15; rr += 3) {
                if (lane < 27) {
                    const int r = r_base + rr + r_in3;
                    const unsigned dst_addr = sx_base + unsigned((r * 36 + c9 * 4) * sizeof(int));
                    const void * src_ptr = gx + int64_t(r) * stride_x_i32 + c9 * 4;
                    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;" :: "r"(dst_addr), "l"(src_ptr));
                }
            }
            if (lane < 9) {
                const int r = r_base + 15;
                const unsigned dst_addr = sx_base + unsigned((r * 36 + lane * 4) * sizeof(int));
                const void * src_ptr = gx + int64_t(r) * stride_x_i32 + lane * 4;
                asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;" :: "r"(dst_addr), "l"(src_ptr));
            }
        } else {
            // Even rows (8 rows): 16B cp.async.cg.L2::256B (9 uint4/row -> 3 even rows per iter).
            const int r_in3 = lane / 9;
            const int c9    = lane - r_in3 * 9;
            if (lane < 27) {
                const int r0 = r_base + r_in3 * 2;
                const unsigned d0 = sx_base + unsigned((r0 * 36 + c9 * 4) * sizeof(int));
                const void *   s0 = gx + int64_t(r0) * stride_x_i32 + c9 * 4;
                asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;" :: "r"(d0), "l"(s0));
                const int r1 = r_base + 6 + r_in3 * 2;
                const unsigned d1 = sx_base + unsigned((r1 * 36 + c9 * 4) * sizeof(int));
                const void *   s1 = gx + int64_t(r1) * stride_x_i32 + c9 * 4;
                asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;" :: "r"(d1), "l"(s1));
            }
            if (lane < 18) {
                const int r2 = r_base + 12 + (lane >= 9 ? 2 : 0);
                const int c2 = lane >= 9 ? (lane - 9) : lane;
                const unsigned d2 = sx_base + unsigned((r2 * 36 + c2 * 4) * sizeof(int));
                const void *   s2 = gx + int64_t(r2) * stride_x_i32 + c2 * 4;
                asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;" :: "r"(d2), "l"(s2));
            }
            // Odd rows (8 rows): 8B cp.async.ca.L2::256B (16 contiguous 8B chunks per half-warp + 2 tail chunks).
            const int half_w = lane >> 4;
            const int c16    = lane & 15;
#pragma unroll
            for (int rr = 0; rr < 8; rr += 2) {
                const int r = r_base + 1 + (rr + half_w) * 2;
                const unsigned dst_addr = sx_base + unsigned((r * 36 + c16 * 2) * sizeof(int));
                const void * src_ptr = gx + int64_t(r) * stride_x_i32 + c16 * 2;
                asm volatile("cp.async.ca.shared.global.L2::256B [%0], [%1], 8;" :: "r"(dst_addr), "l"(src_ptr));
            }
            if (lane < 16) {
                const int r = r_base + 1 + (lane >> 1) * 2;
                const int c = 16 + (lane & 1);
                const unsigned dst_addr = sx_base + unsigned((r * 36 + c * 2) * sizeof(int));
                const void * src_ptr = gx + int64_t(r) * stride_x_i32 + c * 2;
                asm volatile("cp.async.ca.shared.global.L2::256B [%0], [%1], 8;" :: "r"(dst_addr), "l"(src_ptr));
            }
        }
    } else {
        // nfrags == 2 -> 18 ints (72 B)/row:
        // Even rows (8 rows) are 16B aligned -> 4x 16B cp.async.cg.L2::256B + 1x 8B; odd rows -> 9x 8B cp.async.ca.L2::256B.
        const int r_even = r_base + ((lane >> 2) * 2); // 0,2,...,14 across 32 lanes (4 lanes/row = 4x 16B)
        const int c4     = lane & 3;
        {
            const unsigned dst_addr = sx_base + unsigned((r_even * 36 + c4 * 4) * sizeof(int));
            const void * src_ptr = gx + int64_t(r_even) * stride_x_i32 + c4 * 4;
            asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;" :: "r"(dst_addr), "l"(src_ptr));
        }
        const int qw = lane >> 3;
        const int c8 = lane & 7;
#pragma unroll
        for (int rr = 0; rr < 8; rr += 4) {
            const int r = r_base + 1 + (rr + qw) * 2;
            const unsigned dst_addr = sx_base + unsigned((r * 36 + c8 * 2) * sizeof(int));
            const void * src_ptr = gx + int64_t(r) * stride_x_i32 + c8 * 2;
            asm volatile("cp.async.ca.shared.global.L2::256B [%0], [%1], 8;" :: "r"(dst_addr), "l"(src_ptr));
        }
        if (lane < 16) {
            const int r = r_base + lane;
            const unsigned dst_addr = sx_base + unsigned((r * 36 + 16) * sizeof(int));
            const void * src_ptr = gx + int64_t(r) * stride_x_i32 + 16;
            asm volatile("cp.async.ca.shared.global.L2::256B [%0], [%1], 8;" :: "r"(dst_addr), "l"(src_ptr));
        }
    }
    // Copy y: y_cols rows x 9 uint4 (16B aligned).
    const int total_y_u128 = y_cols * 9;
    const unsigned sy_base = nvfp4_smem(sy);
    if (tid < total_y_u128) {
        const unsigned dst_addr = sy_base + unsigned(tid * 16);
        const void * src_ptr = gy + tid * 4;
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;" :: "r"(dst_addr), "l"(src_ptr));
    }
    asm volatile("cp.async.commit_group;");
}
template <int J>
static __device__ __forceinline__ void nvfp4_tma_copy_sparse(
        int * x, int * y, const CUtensorMap * map, const int * activation,
        int row, int stage, int y_cols, uint64_t * barrier) {
    constexpr int bytes_x = 128 * 36 * sizeof(int);
    const int bytes_y = y_cols * 36 * sizeof(int);
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
        :: "r"(nvfp4_smem(barrier)), "r"(bytes_x + bytes_y) : "memory");
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2, %3}], [%4];"
        :: "r"(nvfp4_smem(x)), "l"(map), "r"(stage * 36), "r"(row),
           "r"(nvfp4_smem(barrier)) : "memory");
    asm volatile(
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
        :: "r"(nvfp4_smem(y)), "l"(activation), "r"(bytes_y), "r"(nvfp4_smem(barrier)) : "memory");
}

template <int J, int nfrags>
static __device__ __forceinline__ void nvfp4_tma_dot_sparse(const int * x, const int * y, const int active_cols, float * sum) {
    using TA = tile<16, 8, int>;
    using TB = tile<8, 8, int>;
    using TC = tile<16, 8, float>;
    const int ia = threadIdx.x / 4 + (threadIdx.x % 2) * 8;
    const int ib = threadIdx.x / 4;
    if constexpr (J == 8) {
        // All 8 warps own 16 distinct output rows each (zero idle half-warps for T <= 8).
        const int i0 = threadIdx.y * 16;
        TA A[nfrags];
        uint32_t sa[nfrags];
#pragma unroll
        for (int f = 0; f < nfrags; ++f) {
#pragma unroll
            for (int l = 0; l < TA::ne; ++l) {
                const int row = threadIdx.x / 4 + (l % 2) * 8;
                const int col = threadIdx.x % 4 + (l / 2) * 4;
                A[f].x[l] = x[(i0 + row) * 36 + f * 9 + 1 + col];
            }
            sa[f] = x[(i0 + ia) * 36 + f * 9];
        }
        TB B[nfrags];
        uint32_t sb[nfrags];
#pragma unroll
        for (int f = 0; f < nfrags; ++f) {
            load_generic(B[f], y + 4 + f * 8, 36);
            sb[f] = y[ib * 36 + f];
        }
        TC C;
#pragma unroll
        for (int l = 0; l < TC::ne; ++l) {
            C.x[l] = sum[l];
        }
#pragma unroll
        for (int f = 0; f < nfrags; ++f) {
            mma_block_scaled_fp4<GGML_TYPE_NVFP4>(C, A[f], B[f], sa[f], sb[f]);
        }
#pragma unroll
        for (int l = 0; l < TC::ne; ++l) {
            sum[l] = C.x[l];
        }
        return;
    }
    constexpr int ntiles = 2;
    y += (threadIdx.y % ntiles) * 8 * 36;
    const int i0 = (threadIdx.y / ntiles) * 32;
    TA A[ntiles][nfrags];
    uint32_t sa[ntiles][nfrags];
#pragma unroll
    for (int n = 0; n < ntiles; ++n) {
#pragma unroll
        for (int f = 0; f < nfrags; ++f) {
#pragma unroll
            for (int l = 0; l < TA::ne; ++l) {
                const int row = threadIdx.x / 4 + (l % 2) * 8;
                const int col = threadIdx.x % 4 + (l / 2) * 4;
                A[n][f].x[l] = x[(i0 + n * 16 + row) * 36 + f * 9 + 1 + col];
            }
            sa[n][f] = x[(i0 + n * 16 + ia) * 36 + f * 9];
        }
    }
#pragma unroll
    for (int j0 = 0; j0 < J; j0 += 16) {
        if (j0 >= active_cols) {
            break;
        }
        TB B[nfrags];
        uint32_t sb[nfrags];
#pragma unroll
        for (int f = 0; f < nfrags; ++f) {
            load_generic(B[f], y + 4 + j0 * 36 + f * 8, 36);
            sb[f] = y[(j0 + ib) * 36 + f];
        }
#pragma unroll
        for (int n = 0; n < ntiles; ++n) {
            TC C;
#pragma unroll
            for (int l = 0; l < TC::ne; ++l) {
                C.x[l] = sum[(j0 / 8 + n) * TC::ne + l];
            }
#pragma unroll
            for (int f = 0; f < nfrags; ++f) {
                mma_block_scaled_fp4<GGML_TYPE_NVFP4>(C, A[n][f], B[f], sa[n][f], sb[f]);
            }
#pragma unroll
            for (int l = 0; l < TC::ne; ++l) {
                sum[(j0 / 8 + n) * TC::ne + l] = C.x[l];
            }
        }
    }
}

template <int J, int nfrags>
static __device__ __forceinline__ void nvfp4_async_copy_stage(
        int * sx, int * sy,
        const int * gx, const int * gy,
        const int stride_x_i32, const int tid, const int y_cols) {
    // Copy x: 128 rows x (nfrags * 9) int32 = 128 * (nfrags * 9 / 2) uint64 (8-byte aligned).
    // Warp-coalesced layout: each of the 8 warps owns 16 rows (threadIdx.y * 16 + rr).
    const unsigned sx_base = nvfp4_smem(sx);
    const int lane = threadIdx.x;
    const int r_base = threadIdx.y * 16;
    if constexpr (nfrags == 4) {
        // 18 uint64/row: 16 contiguous 8B chunks per half-warp (128B L2 sector), plus 2 tail chunks across all 16 rows.
        const int half_w = lane >> 4;
        const int c16    = lane & 15;
#pragma unroll
        for (int rr = 0; rr < 16; rr += 2) {
            const int r = r_base + rr + half_w;
            const unsigned dst_addr = sx_base + unsigned((r * 36 + c16 * 2) * sizeof(int));
            const void * src_ptr = gx + int64_t(r) * stride_x_i32 + c16 * 2;
            asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" :: "r"(dst_addr), "l"(src_ptr));
        }
        {
            const int r = r_base + (lane >> 1);
            const int c = 16 + (lane & 1);
            const unsigned dst_addr = sx_base + unsigned((r * 36 + c * 2) * sizeof(int));
            const void * src_ptr = gx + int64_t(r) * stride_x_i32 + c * 2;
            asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" :: "r"(dst_addr), "l"(src_ptr));
        }
    } else {
        // nfrags == 2 -> 9 uint64/row: 8 contiguous 8B chunks per quarter-warp (64B), plus 1 tail chunk.
        const int qw = lane >> 3;
        const int c8 = lane & 7;
#pragma unroll
        for (int rr = 0; rr < 16; rr += 4) {
            const int r = r_base + rr + qw;
            const unsigned dst_addr = sx_base + unsigned((r * 36 + c8 * 2) * sizeof(int));
            const void * src_ptr = gx + int64_t(r) * stride_x_i32 + c8 * 2;
            asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" :: "r"(dst_addr), "l"(src_ptr));
        }
        if (lane < 16) {
            const int r = r_base + lane;
            const unsigned dst_addr = sx_base + unsigned((r * 36 + 16) * sizeof(int));
            const void * src_ptr = gx + int64_t(r) * stride_x_i32 + 16;
            asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" :: "r"(dst_addr), "l"(src_ptr));
        }
    }
    // Copy y: y_cols rows x 36 int32 = y_cols * 9 uint4 (16-byte aligned).
    const int total_y_u128 = y_cols * 9;
    const unsigned sy_base = nvfp4_smem(sy);
#pragma unroll
    for (int idx = tid; idx < J * 9; idx += 256) {
        if (idx < total_y_u128) {
            const unsigned dst_addr = sy_base + unsigned(idx * 16);
            const void * src_ptr = gy + idx * 4;
            asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;" :: "r"(dst_addr), "l"(src_ptr));
        }
    }
    asm volatile("cp.async.commit_group;");
}

static __device__ __forceinline__ void nvfp4_tma_copy_x_only(
        int * x, const CUtensorMap * map, int row, int stage, uint64_t * barrier) {
    constexpr int bytes_x = 128 * 36 * sizeof(int);
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
        :: "r"(nvfp4_smem(barrier)), "r"(bytes_x) : "memory");
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2, %3}], [%4];"
        :: "r"(nvfp4_smem(x)), "l"(map), "r"(stage * 36), "r"(row),
           "r"(nvfp4_smem(barrier)) : "memory");
}

template <int J, int EP_COLS, bool fused_reduce, bool compact_bf16>
static __device__ __forceinline__ void nvfp4_sparse_epilogue(
        const nvfp4_tma_sparse_storage<J> & s,
        float (*ep_buf)[132],
        const float (&sum)[J == 8 ? 4 : J / 2],
        const float * __restrict__ scale,
        float * __restrict__ dst,
        const int n,
        const int col_base,
        const int it,
        const int active_cols) {
    static_assert(J >= 32 && (J % 16) == 0, "nvfp4_sparse_epilogue requires J >= 32 and J % 16 == 0");
    static_assert(EP_COLS >= 16 && (EP_COLS % 16) == 0, "EP_COLS must be a positive multiple of 16");
    using TC = tile<16, 8, float>;

    const int i0     = (threadIdx.y / 2) * 32;
    const int j_warp = (threadIdx.y % 2) * 8;
    const int warp   = threadIdx.y;
    const int lane   = threadIdx.x;

    // Stage 128 x chunk_cols floats through dead s.x smem (stride 132 -> 0-way bank conflicts
    // on both MMA scatter-store and float4 LDS.128 load) so global writes / reductions are 100% coalesced.
#pragma unroll
    for (int j_chunk = 0; j_chunk < J; j_chunk += EP_COLS) {
        if (j_chunk >= active_cols) {
            break;
        }
        const int chunk_cols = min(EP_COLS, active_cols - j_chunk);
#pragma unroll
        for (int j0 = 0; j0 < EP_COLS; j0 += 16) {
            if (j0 >= chunk_cols) {
                break;
            }
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
                for (int l = 0; l < TC::ne; ++l) {
                    const int j_local = j0 + j_warp + TC::get_j(l);
                    if (j_local < chunk_cols) {
                        const int i = i0 + nt * 16 + TC::get_i(l);
                        const int j_sum = (j_chunk + j0) / 8 + nt;
                        ep_buf[j_local][i] = sum[j_sum * TC::ne + l];
                    }
                }
            }
        }
        __syncthreads();

        for (int j_local = warp; j_local < chunk_cols; j_local += 8) {
            const int j = j_chunk + j_local;
            const float4 v = reinterpret_cast<const float4 *>(ep_buf[j_local])[lane];
            if constexpr (fused_reduce) {
                const float w = s.w_comb[j];
                float * dst_row = dst + int64_t(s.ids[j]) * n + int64_t(it) * 128;
                const float v0 = w * v.x;
                const float v1 = w * v.y;
                const float v2 = w * v.z;
                const float v3 = w * v.w;
#if __CUDA_ARCH__ >= 900
                if ((uintptr_t(dst_row) & 15) == 0) {
                    asm volatile(
                        "red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
                        :: "l"(dst_row + lane * 4), "f"(v0), "f"(v1), "f"(v2), "f"(v3) : "memory");
                } else
#endif
                {
                    atomicAdd(dst_row + lane * 4 + 0, v0);
                    atomicAdd(dst_row + lane * 4 + 1, v1);
                    atomicAdd(dst_row + lane * 4 + 2, v2);
                    atomicAdd(dst_row + lane * 4 + 3, v3);
                }
            } else if constexpr (compact_bf16) {
                const float w = s.w_comb[j];
                nv_bfloat16 * dst_row = reinterpret_cast<nv_bfloat16 *>(dst) + int64_t(col_base + j) * n + int64_t(it) * 128;
                const nv_bfloat162 b0 = __floats2bfloat162_rn(w * v.x, w * v.y);
                const nv_bfloat162 b1 = __floats2bfloat162_rn(w * v.z, w * v.w);
                if ((uintptr_t(dst_row) & 7) == 0) {
                    struct alignas(8) bf16x4_t {
                        nv_bfloat162 lo;
                        nv_bfloat162 hi;
                    };
                    reinterpret_cast<bf16x4_t *>(dst_row)[lane] = {b0, b1};
                } else {
                    dst_row[lane * 4 + 0] = __low2bfloat16(b0);
                    dst_row[lane * 4 + 1] = __high2bfloat16(b0);
                    dst_row[lane * 4 + 2] = __low2bfloat16(b1);
                    dst_row[lane * 4 + 3] = __high2bfloat16(b1);
                }
            } else {
                const float w = scale[col_base + j];
                float * dst_row = dst + int64_t(s.ids[j]) * n + int64_t(it) * 128;
                const float4 out = make_float4(w * v.x, w * v.y, w * v.z, w * v.w);
                if ((uintptr_t(dst_row) & 15) == 0) {
                    reinterpret_cast<float4 *>(dst_row)[lane] = out;
                } else {
                    dst_row[lane * 4 + 0] = out.x;
                    dst_row[lane * 4 + 1] = out.y;
                    dst_row[lane * 4 + 2] = out.z;
                    dst_row[lane * 4 + 3] = out.w;
                }
            }
        }

        if (j_chunk + EP_COLS < active_cols) {
            __syncthreads();
        }
    }
#if __CUDA_ARCH__ >= 900
    // Order generic-proxy epilogue shared-memory writes/reads before the caller's
    // CTA barrier hands s.x / s.ovl.ep1 back to TMA async-proxy bulk copies.
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#endif
}
#endif

template <int J, bool fused_reduce = false, bool compact_bf16 = false, int IT_GROUP = 1>
static __global__ __launch_bounds__(256, J <= 32 ? 2 : 1) void mul_mat_nvfp4_tma_sparse(
#if defined(_MSC_VER)
        const CUtensorMap * map,
#elif !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
        const __grid_constant__ CUtensorMap map,
#else
        const CUtensorMap map,
#endif
        const int * __restrict__ activation,
        const int32_t * __restrict__ ids_dst,
        const int32_t * __restrict__ expert_bounds,
        const float * __restrict__ scale,
        float * __restrict__ dst,
        const unsigned int * __restrict__ tile_prefix,
        unsigned int * __restrict__ work_counter,
        const uint3 nty_fd,
        const int n_experts,
        const int n,
        const int ncols_y,
        const int k,
        const float * __restrict__ scale_table = nullptr,
        const float * __restrict__ expert_scale = nullptr,
        const float * __restrict__ routing_weights = nullptr,
        const int n_expert_used = 1) {
#ifdef BLACKWELL_MMA_AVAILABLE
#if defined(_MSC_VER)
    const CUtensorMap * map_ptr = map;
    ggml_cuda_acquire_kernel_params(map_ptr);
#else
    const CUtensorMap * map_ptr = &map;
#endif
    const int tid = threadIdx.y * 32 + threadIdx.x;
    extern __shared__ __align__(128) unsigned char shared[];
    auto & s = *reinterpret_cast<nvfp4_tma_sparse_storage<J> *>(shared);
    if (tid == 0) {
        for (int i = 0; i < 2; ++i) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;"
                :: "r"(nvfp4_smem(s.full + i)) : "memory");
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();

    const unsigned int total_tasks = tile_prefix[n_experts];
    const int n_stages = k / 256;
    unsigned phase[2] = {0, 0};

    while (true) {
        if (tid == 0) {
            const unsigned int task = atomicAdd(work_counter, 1U);
            s.task[0] = int(task);
            if (task < total_tasks) {
                int lo = 0;
                int hi = n_experts;
                while (lo + 1 < hi) {
                    const int mid = (lo + hi) / 2;
                    if (tile_prefix[mid] <= task) {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                const uint2 div = fast_div_modulo(task - tile_prefix[lo], nty_fd);
                s.task[1] = lo;
                s.task[2] = int(div.x);
                s.task[3] = int(div.y);
            }
        }
        __syncthreads();
        if (unsigned(s.task[0]) >= total_tasks) {
            return;
        }

        const int zt = s.task[1];
        const int jt = s.task[2];
        const int it = s.task[3];

        const int col_low  = expert_bounds[zt + 0];
        const int col_high = expert_bounds[zt + 1];
        const int col_diff = col_high - col_low;
        if (jt * J >= col_diff) {
            __syncthreads();
            continue;
        }

        if (tid < J) {
            const int col = col_low + jt * J + tid;
            if constexpr (fused_reduce) {
                if (col < col_high) {
                    const int slot_idx = ids_dst[col];
                    s.ids[tid] = slot_idx / n_expert_used;
                    const float exp_s = scale_table ? scale_table[zt] : (expert_scale ? expert_scale[slot_idx] : 1.0f);
                    s.w_comb[tid] = scale[col] * exp_s * routing_weights[slot_idx];
                } else {
                    s.ids[tid] = 0;
                    s.w_comb[tid] = 0.0f;
                }
            } else if constexpr (compact_bf16) {
                if (col < col_high) {
                    const float exp_s = scale_table ? scale_table[zt] : (expert_scale ? expert_scale[ids_dst[col]] : 1.0f);
                    s.w_comb[tid] = scale[col] * exp_s;
                } else {
                    s.w_comb[tid] = 0.0f;
                }
            } else {
                s.ids[tid] = col < col_high ? ids_dst[col] : 0;
            }
        }

        const int active_cols = min(J, col_diff - jt * J);
        const int y_cols = (J == 8) ? 8 : min(J, (active_cols + 15) & ~15);
        const int * y_base = activation + int64_t(col_low + jt * J) * 36;

        if constexpr (IT_GROUP > 1) {
            static_assert(J >= 32, "IT_GROUP > 1 requires J >= 32");
            static_assert(sizeof(s.ovl) <= sizeof(s.x), "ovl epilogue must fit inside s.x");
            static_assert(offsetof(typename nvfp4_tma_sparse_storage<J>::ovl_ep_t, ep1) == sizeof(s.x[0]),
                          "ovl.ep1 must start at s.x[1] so s.x[0] TMA never aliases epilogue staging");
            // K == 512 (n_stages == 2): keep both activation halves resident in s.y[0..1]
            // across IT_GROUP consecutive 128-row output tiles and overlap next tile's x[0] TMA
            // fetch with the current tile's x[1]-staged epilogue.
            const int it_base = it * IT_GROUP;
            if (tid == 0) {
                nvfp4_tma_copy_sparse<J>(s.x[0], s.y[0], map_ptr, y_base, zt * n + it_base * 128, 0, y_cols, s.full + 0);
            }
            for (int it_sub = 0; it_sub < IT_GROUP; ++it_sub) {
                const int it_cur = it_base + it_sub;
                const int row_base = zt * n + it_cur * 128;
                float sum[J == 8 ? 4 : J / 2] = {};

                // Stage h = 0: consume s.x[0] + s.y[0], prefetch s.x[1] (+ s.y[1] on it_sub == 0).
                nvfp4_tma_wait(s.full + 0, phase[0]);
                phase[0] ^= 1U;
                if (tid == 0) {
                    if (it_sub == 0) {
                        nvfp4_tma_copy_sparse<J>(s.x[1], s.y[1], map_ptr,
                            y_base + int64_t(ncols_y) * 36, row_base, 1, y_cols, s.full + 1);
                    } else {
                        nvfp4_tma_copy_x_only(s.x[1], map_ptr, row_base, 1, s.full + 1);
                    }
                }
                nvfp4_tma_dot_sparse<J, 4>(s.x[0], s.y[0], active_cols, sum);
                __syncthreads();

                // Stage h = 1: consume s.x[1] + s.y[1], prefetch next it_sub's s.x[0] (overlapped with epilogue!).
                nvfp4_tma_wait(s.full + 1, phase[1]);
                phase[1] ^= 1U;
                if (tid == 0 && it_sub + 1 < IT_GROUP) {
                    nvfp4_tma_copy_x_only(s.x[0], map_ptr, row_base + 128, 0, s.full + 0);
                }
                nvfp4_tma_dot_sparse<J, 4>(s.x[1], s.y[1], active_cols, sum);
                __syncthreads();

                nvfp4_sparse_epilogue<J, nvfp4_tma_sparse_storage<J>::EP_COLS_HALF, fused_reduce, compact_bf16>(
                    s, s.ovl.ep1, sum, scale, dst, n, col_low + jt * J, it_cur, active_cols);
                __syncthreads();
            }
        } else {
            const int row_base = zt * n + it * 128;
            if (tid == 0) {
                nvfp4_tma_copy_sparse<J>(s.x[0], s.y[0], map_ptr, y_base, row_base, 0, y_cols, s.full);
            }

            float sum[J == 8 ? 4 : J / 2] = {};
            for (int h = 0; h < n_stages; ++h) {
                const int slot = h & 1;
                nvfp4_tma_wait(s.full + slot, phase[slot]);
                phase[slot] ^= 1U;
                if (tid == 0 && h + 1 < n_stages) {
                    nvfp4_tma_copy_sparse<J>(s.x[slot ^ 1], s.y[slot ^ 1], map_ptr,
                        y_base + int64_t(ncols_y) * (h + 1) * 36, row_base, h + 1, y_cols, s.full + (slot ^ 1));
                }
                nvfp4_tma_dot_sparse<J, 4>(s.x[slot], s.y[slot], active_cols, sum);
                __syncthreads();
            }

            if constexpr (J == 8) {
                using TC = tile<16, 8, float>;
                const int i0 = threadIdx.y * 16;
                const int j_max = col_diff - jt * 8 - 1;
                if constexpr (fused_reduce) {
#pragma unroll
                    for (int l = 0; l < TC::ne; ++l) {
                        const int j = TC::get_j(l);
                        if (j > j_max) { continue; }
                        const int i = i0 + TC::get_i(l);
                        atomicAdd(dst + int64_t(s.ids[j]) * n + it * 128 + i, s.w_comb[j] * sum[l]);
                    }
                } else if constexpr (compact_bf16) {
                    nv_bfloat16 * dst_b16 = reinterpret_cast<nv_bfloat16 *>(dst);
                    const int col_base = col_low + jt * 8;
#pragma unroll
                    for (int l = 0; l < TC::ne; ++l) {
                        const int j = TC::get_j(l);
                        if (j > j_max) { continue; }
                        const int i = i0 + TC::get_i(l);
                        dst_b16[int64_t(col_base + j) * n + it * 128 + i] = __float2bfloat16(s.w_comb[j] * sum[l]);
                    }
                } else {
                    const float * sc_base = scale + col_low + jt * 8;
#pragma unroll
                    for (int l = 0; l < TC::ne; ++l) {
                        const int j = TC::get_j(l);
                        if (j > j_max) { continue; }
                        const int i = i0 + TC::get_i(l);
                        dst[int64_t(s.ids[j]) * n + it * 128 + i] = sc_base[j] * sum[l];
                    }
                }
            } else {
                static_assert(sizeof(s.ep_f32) <= sizeof(s.x), "epilogue staging must fit inside dead s.x");
                nvfp4_sparse_epilogue<J, nvfp4_tma_sparse_storage<J>::EP_COLS, fused_reduce, compact_bf16>(
                    s, s.ep_f32, sum, scale, dst, n, col_low + jt * J, it, active_cols);
            }
            __syncthreads();
        }
    }
#else
    GGML_UNUSED_VARS(map, activation, ids_dst, expert_bounds, scale, dst, tile_prefix, work_counter, nty_fd,
        n_experts, n, ncols_y, k, scale_table, expert_scale, routing_weights, n_expert_used);
    NO_DEVICE_CODE;
#endif
}

template <int J, bool fused_reduce = false, bool compact_bf16 = false>
static __global__ __launch_bounds__(256, J <= 32 ? 2 : 1) void mul_mat_nvfp4_async_sparse(
        const int * __restrict__ weights,
        const int * __restrict__ activation,
        const int32_t * __restrict__ ids_dst,
        const int32_t * __restrict__ expert_bounds,
        const float * __restrict__ scale,
        float * __restrict__ dst,
        const unsigned int * __restrict__ tile_prefix,
        unsigned int * __restrict__ work_counter,
        const uint3 nty_fd,
        const int n_experts,
        const int n,
        const int ncols_y,
        const int k,
        const float * __restrict__ scale_table = nullptr,
        const float * __restrict__ expert_scale = nullptr,
        const float * __restrict__ routing_weights = nullptr,
        const int n_expert_used = 1) {
#ifdef BLACKWELL_MMA_AVAILABLE
    const int tid = threadIdx.y * 32 + threadIdx.x;
    extern __shared__ __align__(128) unsigned char shared[];
    auto & s = *reinterpret_cast<nvfp4_tma_sparse_storage<J> *>(shared);

    const unsigned int total_tasks = tile_prefix[n_experts];
    const int stride_x_i32 = (k / QK_NVFP4) * 9;
    const int n_full = k / 256;
    const bool has_half = (k % 256) == 128;

    while (true) {
        if (tid == 0) {
            const unsigned int task = atomicAdd(work_counter, 1U);
            s.task[0] = int(task);
            if (task < total_tasks) {
                int lo = 0;
                int hi = n_experts;
                while (lo + 1 < hi) {
                    const int mid = (lo + hi) / 2;
                    if (tile_prefix[mid] <= task) {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                const uint2 div = fast_div_modulo(task - tile_prefix[lo], nty_fd);
                s.task[1] = lo;
                s.task[2] = int(div.x);
                s.task[3] = int(div.y);
            }
        }
        __syncthreads();
        if (unsigned(s.task[0]) >= total_tasks) {
            return;
        }

        const int zt = s.task[1];
        const int jt = s.task[2];
        const int it = s.task[3];

        const int col_low  = expert_bounds[zt + 0];
        const int col_high = expert_bounds[zt + 1];
        const int col_diff = col_high - col_low;
        if (jt * J >= col_diff) {
            __syncthreads();
            continue;
        }

        if (tid < J) {
            const int col = col_low + jt * J + tid;
            if constexpr (fused_reduce) {
                if (col < col_high) {
                    const int slot_idx = ids_dst[col];
                    s.ids[tid] = slot_idx / n_expert_used;
                    const float exp_s = scale_table ? scale_table[zt] : (expert_scale ? expert_scale[slot_idx] : 1.0f);
                    s.w_comb[tid] = scale[col] * exp_s * routing_weights[slot_idx];
                } else {
                    s.ids[tid] = 0;
                    s.w_comb[tid] = 0.0f;
                }
            } else if constexpr (compact_bf16) {
                if (col < col_high) {
                    const float exp_s = scale_table ? scale_table[zt] : (expert_scale ? expert_scale[ids_dst[col]] : 1.0f);
                    s.w_comb[tid] = scale[col] * exp_s;
                } else {
                    s.w_comb[tid] = 0.0f;
                }
            } else {
                s.ids[tid] = col < col_high ? ids_dst[col] : 0;
            }
        }

        const int active_cols = min(J, col_diff - jt * J);
        const int y_cols = (J == 8) ? 8 : min(J, (active_cols + 15) & ~15);
        const int64_t row_base = int64_t(zt) * n + int64_t(it) * 128;
        const int * gx_base = weights + row_base * stride_x_i32;
        const int * gy_base = activation + int64_t(col_low + jt * J) * 36;

        float sum[J == 8 ? 4 : J / 2] = {};
        if (n_full > 0) {
            nvfp4_async_copy_stage<J, 4>(s.x[0], s.y[0], gx_base, gy_base, stride_x_i32, tid, y_cols);
            for (int h = 0; h < n_full; ++h) {
                const int slot = h & 1;
                if (h + 1 < n_full) {
                    const int nh = h + 1;
                    nvfp4_async_copy_stage<J, 4>(s.x[slot ^ 1], s.y[slot ^ 1],
                        gx_base + nh * 36, gy_base + int64_t(ncols_y) * nh * 36, stride_x_i32, tid, y_cols);
                    asm volatile("cp.async.wait_group 1;");
                } else if (has_half) {
                    nvfp4_async_copy_stage<J, 2>(s.x[slot ^ 1], s.y[slot ^ 1],
                        gx_base + n_full * 36, gy_base + int64_t(ncols_y) * n_full * 36, stride_x_i32, tid, y_cols);
                    asm volatile("cp.async.wait_group 1;");
                } else {
                    asm volatile("cp.async.wait_group 0;");
                }
                __syncthreads();
                nvfp4_tma_dot_sparse<J, 4>(s.x[slot], s.y[slot], active_cols, sum);
                __syncthreads();
            }
            if (has_half) {
                const int slot = n_full & 1;
                asm volatile("cp.async.wait_group 0;");
                __syncthreads();
                nvfp4_tma_dot_sparse<J, 2>(s.x[slot], s.y[slot], active_cols, sum);
                __syncthreads();
            }
        } else if (has_half) {
            nvfp4_async_copy_stage<J, 2>(s.x[0], s.y[0], gx_base, gy_base, stride_x_i32, tid, y_cols);
            asm volatile("cp.async.wait_group 0;");
            __syncthreads();
            nvfp4_tma_dot_sparse<J, 2>(s.x[0], s.y[0], active_cols, sum);
            __syncthreads();
        }

        if constexpr (J == 8) {
            using TC = tile<16, 8, float>;
            const int i0 = threadIdx.y * 16;
            const int j_max = col_diff - jt * 8 - 1;
            if constexpr (fused_reduce) {
#pragma unroll
                for (int l = 0; l < TC::ne; ++l) {
                    const int j = TC::get_j(l);
                    if (j > j_max) { continue; }
                    const int i = i0 + TC::get_i(l);
                    atomicAdd(dst + int64_t(s.ids[j]) * n + it * 128 + i, s.w_comb[j] * sum[l]);
                }
            } else if constexpr (compact_bf16) {
                nv_bfloat16 * dst_b16 = reinterpret_cast<nv_bfloat16 *>(dst);
                const int col_base = col_low + jt * 8;
#pragma unroll
                for (int l = 0; l < TC::ne; ++l) {
                    const int j = TC::get_j(l);
                    if (j > j_max) { continue; }
                    const int i = i0 + TC::get_i(l);
                    dst_b16[int64_t(col_base + j) * n + it * 128 + i] = __float2bfloat16(s.w_comb[j] * sum[l]);
                }
            } else {
                const float * sc_base = scale + col_low + jt * 8;
#pragma unroll
                for (int l = 0; l < TC::ne; ++l) {
                    const int j = TC::get_j(l);
                    if (j > j_max) { continue; }
                    const int i = i0 + TC::get_i(l);
                    dst[int64_t(s.ids[j]) * n + it * 128 + i] = sc_base[j] * sum[l];
                }
            }
        } else {
            static_assert(sizeof(s.ep_f32) <= sizeof(s.x), "epilogue staging must fit inside dead s.x");
            nvfp4_sparse_epilogue<J, nvfp4_tma_sparse_storage<J>::EP_COLS, fused_reduce, compact_bf16>(
                s, s.ep_f32, sum, scale, dst, n, col_low + jt * J, it, active_cols);
        }
        __syncthreads();
    }
#else
    GGML_UNUSED_VARS(weights, activation, ids_dst, expert_bounds, scale, dst, tile_prefix, work_counter, nty_fd,
        n_experts, n, ncols_y, k, scale_table, expert_scale, routing_weights, n_expert_used);
    NO_DEVICE_CODE;
#endif
}

// Non-persistent N_tile=64, 2-stage TMA sparse NVFP4 MoE kernel for J=8 (T <= 8):
// 4 warps (128 threads), 21 KB smem -> 4 CTAs/SM (752 resident CTAs on 188 SMs),
// zero work_counter contention, 2x finer N-tiles (36/expert vs 18) for minimal wave tail.
template <bool fused_reduce = false, bool compact_bf16 = false>
static __global__ __launch_bounds__(128, 4) void mul_mat_nvfp4_tma_sparse_n64(
#if defined(_MSC_VER)
        const CUtensorMap * map,
#elif !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
        const __grid_constant__ CUtensorMap map,
#else
        const CUtensorMap map,
#endif
        const int * activation,
        const int32_t * ids_dst,
        const int32_t * expert_bounds,
        const int32_t * active_experts,
        const float * scale,
        float * dst,
        const int n,
        const int ncols_y,
        const int k,
        const float * scale_table = nullptr,
        const float * expert_scale = nullptr,
        const float * routing_weights = nullptr,
        const int n_expert_used = 1) {
#ifdef BLACKWELL_MMA_AVAILABLE
#if defined(_MSC_VER)
    const CUtensorMap * map_ptr = map;
    ggml_cuda_acquire_kernel_params(map_ptr);
#else
    const CUtensorMap * map_ptr = &map;
#endif
    const int it = blockIdx.x;
    // active_experts and expert_bounds are already complete before the immediately preceding kernel
    // emits pdl_lc (quantize_mmq_nvfp4 calls pdl_sync before pdl_lc; build_active_experts_kernel is non-PDL).
    const int zt = active_experts ? active_experts[blockIdx.y] : int(blockIdx.y);
    if (zt < 0) {
        return;
    }
    const int col_low  = expert_bounds[zt + 0];
    const int col_high = expert_bounds[zt + 1];
    const int col_diff = col_high - col_low;
    if (col_diff <= 0) {
        return;
    }

    const int tid = threadIdx.y * 32 + threadIdx.x;
    extern __shared__ __align__(128) unsigned char shared[];
    auto & s = *reinterpret_cast<nvfp4_tma_sparse_n64_storage *>(shared);
    if (tid == 0) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;"
                :: "r"(nvfp4_smem(s.full + i)) : "memory");
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();

    const int n_stages = k / 256;
    const int row_base = zt * n + it * 64;
    unsigned phase[2] = {0, 0};

    // Wait for upstream quantize_mmq_nvfp4 / situ_quantize before reading activation/scale.
    ggml_cuda_pdl_sync();

    for (int jt = 0; jt * 8 < col_diff; ++jt) {
        if (tid < 8) {
            const int col = col_low + jt * 8 + tid;
            if constexpr (fused_reduce) {
                if (col < col_high) {
                    const int slot_idx = ids_dst[col];
                    s.ids[tid] = slot_idx / n_expert_used;
                    const float exp_s = scale_table ? scale_table[zt] : (expert_scale ? expert_scale[slot_idx] : 1.0f);
                    s.w_comb[tid] = scale[col] * exp_s * routing_weights[slot_idx];
                } else {
                    s.ids[tid] = 0;
                    s.w_comb[tid] = 0.0f;
                }
            } else if constexpr (compact_bf16) {
                if (col < col_high) {
                    const float exp_s = scale_table ? scale_table[zt] : (expert_scale ? expert_scale[ids_dst[col]] : 1.0f);
                    s.w_comb[tid] = scale[col] * exp_s;
                } else {
                    s.w_comb[tid] = 0.0f;
                }
            } else {
                s.ids[tid] = col < col_high ? ids_dst[col] : 0;
            }
        }

        const int active_cols = min(8, col_diff - jt * 8);
        const int * y_base = activation + int64_t(col_low + jt * 8) * 36;
        if (tid == 0) {
            nvfp4_tma_copy_sparse_n64(s.x[0], s.y[0], map_ptr, y_base, row_base, 0, active_cols, s.full + 0);
        }

        float sum[4] = {};
        for (int h = 0; h < n_stages; ++h) {
            const int slot = h & 1;
            nvfp4_tma_wait(s.full + slot, phase[slot]);
            phase[slot] ^= 1U;
            if (tid == 0 && h + 1 < n_stages) {
                const int nh = h + 1;
                const int nslot = slot ^ 1;
                nvfp4_tma_copy_sparse_n64(s.x[nslot], s.y[nslot], map_ptr,
                    y_base + int64_t(ncols_y) * nh * 36, row_base, nh, active_cols, s.full + nslot);
            }
            nvfp4_tma_dot_sparse<8, 4>(s.x[slot], s.y[slot], active_cols, sum);
            if (h + 1 < n_stages) {
                __syncthreads();
            }
        }

        using TC = tile<16, 8, float>;
        const int i0 = threadIdx.y * 16;
        const int j_max = col_diff - jt * 8 - 1;
        if constexpr (fused_reduce) {
#pragma unroll
            for (int l = 0; l < TC::ne; ++l) {
                const int j = TC::get_j(l);
                if (j > j_max) { continue; }
                const int i = i0 + TC::get_i(l);
                atomicAdd(dst + int64_t(s.ids[j]) * n + it * 64 + i, s.w_comb[j] * sum[l]);
            }
        } else if constexpr (compact_bf16) {
            nv_bfloat16 * dst_b16 = reinterpret_cast<nv_bfloat16 *>(dst);
            const int col_base = col_low + jt * 8;
#pragma unroll
            for (int l = 0; l < TC::ne; ++l) {
                const int j = TC::get_j(l);
                if (j > j_max) { continue; }
                const int i = i0 + TC::get_i(l);
                dst_b16[int64_t(col_base + j) * n + it * 64 + i] = __float2bfloat16(s.w_comb[j] * sum[l]);
            }
        } else {
            const float * sc_base = scale + col_low + jt * 8;
#pragma unroll
            for (int l = 0; l < TC::ne; ++l) {
                const int j = TC::get_j(l);
                if (j > j_max) { continue; }
                const int i = i0 + TC::get_i(l);
                dst[int64_t(s.ids[j]) * n + it * 64 + i] = sc_base[j] * sum[l];
            }
        }
        if ((jt + 1) * 8 < col_diff) {
            __syncthreads();
        }
    }
    // Emit pdl_lc ONLY after writeback (tail wave) so dependent situ_quantize never steals SM slots from waves 1..5!
    if constexpr (compact_bf16) {
        ggml_cuda_pdl_lc();
    }
#else
    GGML_UNUSED_VARS(map, activation, ids_dst, expert_bounds, active_experts, scale, dst, n, ncols_y, k,
        scale_table, expert_scale, routing_weights, n_expert_used);
    NO_DEVICE_CODE;
#endif
}

// Non-persistent N_tile=64, 2-stage cp.async sparse NVFP4 MoE kernel for J=8 (k % 256 == 128, e.g. down k=1152):
// 4 warps (128 threads), 21 KB smem, __launch_bounds__(128, 4) -> 4 CTAs/SM (752 resident CTAs on 188 SMs).
template <bool fused_reduce = false, bool compact_bf16 = false>
static __global__ __launch_bounds__(128, 4) void mul_mat_nvfp4_async_sparse_n64(
        const int * weights,
        const int * activation,
        const int32_t * ids_dst,
        const int32_t * expert_bounds,
        const int32_t * active_experts,
        const float * scale,
        float * dst,
        const int n,
        const int ncols_y,
        const int k,
        const float * scale_table = nullptr,
        const float * expert_scale = nullptr,
        const float * routing_weights = nullptr,
        const int n_expert_used = 1) {
#ifdef BLACKWELL_MMA_AVAILABLE
    const int it = blockIdx.x;
    // active_experts and expert_bounds were written before gate_up and situ_quantize; safe to read before pdl_sync.
    const int zt = active_experts ? active_experts[blockIdx.y] : int(blockIdx.y);
    if (zt < 0) {
        return;
    }
    const int col_low  = expert_bounds[zt + 0];
    const int col_high = expert_bounds[zt + 1];
    const int col_diff = col_high - col_low;
    if (col_diff <= 0) {
        return;
    }

    const int tid = threadIdx.y * 32 + threadIdx.x;
    extern __shared__ __align__(128) unsigned char shared[];
    auto & s = *reinterpret_cast<nvfp4_tma_sparse_n64_storage *>(shared);

    const int stride_x_i32 = (k / QK_NVFP4) * 9;
    const int n_full = k / 256;
    const bool has_half = (k % 256) == 128;
    const int64_t row_base = int64_t(zt) * n + int64_t(it) * 64;
    const int * gx_base = weights + row_base * stride_x_i32;

    // Wait for upstream situ_quantize before reading activation/scale.
    ggml_cuda_pdl_sync();

    for (int jt = 0; jt * 8 < col_diff; ++jt) {
        if (tid < 8) {
            const int col = col_low + jt * 8 + tid;
            if constexpr (fused_reduce) {
                if (col < col_high) {
                    const int slot_idx = ids_dst[col];
                    s.ids[tid] = slot_idx / n_expert_used;
                    const float exp_s = scale_table ? scale_table[zt] : (expert_scale ? expert_scale[slot_idx] : 1.0f);
                    s.w_comb[tid] = scale[col] * exp_s * routing_weights[slot_idx];
                } else {
                    s.ids[tid] = 0;
                    s.w_comb[tid] = 0.0f;
                }
            } else if constexpr (compact_bf16) {
                if (col < col_high) {
                    const float exp_s = scale_table ? scale_table[zt] : (expert_scale ? expert_scale[ids_dst[col]] : 1.0f);
                    s.w_comb[tid] = scale[col] * exp_s;
                } else {
                    s.w_comb[tid] = 0.0f;
                }
            } else {
                s.ids[tid] = col < col_high ? ids_dst[col] : 0;
            }
        }

        const int active_cols = min(8, col_diff - jt * 8);
        const int * gy_base = activation + int64_t(col_low + jt * 8) * 36;

        float sum[4] = {};
        if (n_full > 0) {
            nvfp4_async_copy_stage_n64<4>(s.x[0], s.y[0], gx_base, gy_base, stride_x_i32, tid, active_cols);
            for (int h = 0; h < n_full; ++h) {
                const int slot = h & 1;
                if (h + 1 < n_full) {
                    const int nh = h + 1;
                    nvfp4_async_copy_stage_n64<4>(s.x[slot ^ 1], s.y[slot ^ 1],
                        gx_base + nh * 36, gy_base + int64_t(ncols_y) * nh * 36, stride_x_i32, tid, active_cols);
                    asm volatile("cp.async.wait_group 1;");
                } else if (has_half) {
                    nvfp4_async_copy_stage_n64<2>(s.x[slot ^ 1], s.y[slot ^ 1],
                        gx_base + n_full * 36, gy_base + int64_t(ncols_y) * n_full * 36, stride_x_i32, tid, active_cols);
                    asm volatile("cp.async.wait_group 1;");
                } else {
                    asm volatile("cp.async.wait_group 0;");
                }
                __syncthreads();
                nvfp4_tma_dot_sparse<8, 4>(s.x[slot], s.y[slot], active_cols, sum);
                if (h + 1 < n_full) {
                    __syncthreads();
                }
            }
            if (has_half) {
                const int slot = n_full & 1;
                asm volatile("cp.async.wait_group 0;");
                __syncthreads();
                nvfp4_tma_dot_sparse<8, 2>(s.x[slot], s.y[slot], active_cols, sum);
            }
        } else if (has_half) {
            nvfp4_async_copy_stage_n64<2>(s.x[0], s.y[0], gx_base, gy_base, stride_x_i32, tid, active_cols);
            asm volatile("cp.async.wait_group 0;");
            __syncthreads();
            nvfp4_tma_dot_sparse<8, 2>(s.x[0], s.y[0], active_cols, sum);
        }

        using TC = tile<16, 8, float>;
        const int i0 = threadIdx.y * 16;
        const int j_max = col_diff - jt * 8 - 1;
        if constexpr (fused_reduce) {
#pragma unroll
            for (int l = 0; l < TC::ne; ++l) {
                const int j = TC::get_j(l);
                if (j > j_max) { continue; }
                const int i = i0 + TC::get_i(l);
                atomicAdd(dst + int64_t(s.ids[j]) * n + it * 64 + i, s.w_comb[j] * sum[l]);
            }
        } else if constexpr (compact_bf16) {
            nv_bfloat16 * dst_b16 = reinterpret_cast<nv_bfloat16 *>(dst);
            const int col_base = col_low + jt * 8;
#pragma unroll
            for (int l = 0; l < TC::ne; ++l) {
                const int j = TC::get_j(l);
                if (j > j_max) { continue; }
                const int i = i0 + TC::get_i(l);
                dst_b16[int64_t(col_base + j) * n + it * 64 + i] = __float2bfloat16(s.w_comb[j] * sum[l]);
            }
        } else {
            const float * sc_base = scale + col_low + jt * 8;
#pragma unroll
            for (int l = 0; l < TC::ne; ++l) {
                const int j = TC::get_j(l);
                if (j > j_max) { continue; }
                const int i = i0 + TC::get_i(l);
                dst[int64_t(s.ids[j]) * n + it * 64 + i] = sc_base[j] * sum[l];
            }
        }
        if ((jt + 1) * 8 < col_diff) {
            __syncthreads();
        }
    }
#else
    GGML_UNUSED_VARS(weights, activation, ids_dst, expert_bounds, active_experts, scale, dst, n, ncols_y, k,
        scale_table, expert_scale, routing_weights, n_expert_used);
    NO_DEVICE_CODE;
#endif
}

static __global__ void build_active_experts_kernel(
        const int32_t * __restrict__ expert_bounds,
        int32_t * __restrict__ active_experts,
        const int n_experts,
        const int max_active) {
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ int s_wcnt[4];

    int total = 0;
    for (int base_e = 0; base_e < n_experts; base_e += 128) {
        const int e = base_e + tid;
        const bool act = (e < n_experts) && (expert_bounds[e + 1] > expert_bounds[e]);
        const unsigned mask = __ballot_sync(0xffffffffu, act);
        const int w_off = __popc(mask & ((1u << lane) - 1u));
        if (lane == 0) {
            s_wcnt[warp] = __popc(mask);
        }
        __syncthreads();
        int off = total;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (w < warp) {
                off += s_wcnt[w];
            }
        }
        if (act && (off + w_off) < max_active) {
            active_experts[off + w_off] = e;
        }
        total += s_wcnt[0] + s_wcnt[1] + s_wcnt[2] + s_wcnt[3];
        __syncthreads();
    }
    for (int idx = total + tid; idx < max_active; idx += 128) {
        active_experts[idx] = -1;
    }
}

} // namespace
#endif

template <int J, bool fused_reduce = false, bool compact_bf16 = false, int IT_GROUP = 1>
static bool ggml_cuda_mmq_nvfp4_tma_sparse_impl(
        ggml_backend_cuda_context & ctx,
        const mmq_args & a,
        const unsigned int * tile_prefix,
        unsigned int * work_counter,
        const uint3 nty_fd,
        cudaStream_t stream,
        const float * scale_table = nullptr,
        const float * expert_scale = nullptr,
        const float * routing_weights = nullptr,
        int n_expert_used = 1) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 12080
    static_assert(J == 8 || J == 32 || J == 64 || J == 128, "NVFP4 sparse TMA supports J=8, 32, 64, or 128");
    const auto & device = ggml_cuda_info().devices[ggml_cuda_get_device()];
    if (device.cc != GGML_CUDA_CC_BLACKWELL || !blackwell_mma_available(device.cc) ||
        device.smpbo < sizeof(nvfp4_tma_sparse_storage<J>) ||
        !a.ids_dst || !a.expert_bounds || !a.y_scale ||
        a.ncols_x < 128 || (a.ncols_x % 128) != 0 ||
        a.nrows_x % 128 != 0 || a.nrows_dst != a.nrows_x ||
        a.stride_row_x != a.ncols_x / QK_NVFP4 ||
        a.stride_channel_x != a.nrows_x * a.stride_row_x ||
        a.nchannels_x != a.nchannels_y || a.nsamples_x != 1 || a.nsamples_y != 1 ||
        uintptr_t(a.y) % 16 != 0) {
        return false;
    }

    constexpr size_t bytes = sizeof(nvfp4_tma_sparse_storage<J>);
    if constexpr (J == 8) {
        constexpr size_t bytes64 = sizeof(nvfp4_tma_sparse_n64_storage);
        if (device.smpbo >= bytes64 && (a.nrows_x % 64) == 0 && a.nchannels_y <= 65535) {
            const int32_t * active_experts = reinterpret_cast<const int32_t *>(tile_prefix);
            const int max_active = active_experts ? int(std::min<int64_t>(a.nchannels_y, a.ncols_y)) : int(a.nchannels_y);
            const dim3 grid64(unsigned(a.nrows_x / 64), unsigned(max_active), 1);
            const dim3 block64(32, 4);
            if ((a.ncols_x % 256) == 0 && uintptr_t(a.x) % 16 == 0) {
                CUtensorMap map{};
                const uint64_t dims[]    = {uint64_t(a.ncols_x / QK_NVFP4 * 9), uint64_t(a.nrows_x) * uint64_t(a.nchannels_x)};
                const uint64_t strides[] = {uint64_t(a.ncols_x / QK_NVFP4 * sizeof(block_nvfp4))};
                const uint32_t box[]     = {36, 64}, element[] = {1, 1};
                CU_CHECK(cuTensorMapEncodeTiled(&map, CU_TENSOR_MAP_DATA_TYPE_UINT32, 2,
                    const_cast<char *>(a.x), dims, strides, box, element,
                    CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                    CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
                CUDA_SET_SHARED_MEMORY_LIMIT((mul_mat_nvfp4_tma_sparse_n64<fused_reduce, compact_bf16>), bytes64);
#if defined(_MSC_VER)
                ggml_cuda_pool_alloc<CUtensorMap> device_map(ctx.pool(ggml_cuda_get_device()), 1);
                CUDA_CHECK(ggml_cuda_upload_kernel_params(map, device_map.get(), stream));
                const auto launch_map = device_map.get();
#else
                GGML_UNUSED(ctx);
                const auto & launch_map = map;
#endif
                const ggml_cuda_kernel_launch_params lp64(grid64, block64, bytes64, stream);
                ggml_cuda_kernel_launch(mul_mat_nvfp4_tma_sparse_n64<fused_reduce, compact_bf16>, lp64,
                    launch_map, a.y, a.ids_dst, a.expert_bounds, active_experts, a.y_scale, a.dst,
                    int(a.nrows_x), int(a.ncols_y), int(a.ncols_x),
                    scale_table, expert_scale, routing_weights, n_expert_used);
                CUDA_CHECK(cudaGetLastError());
                return true;
            }
            if constexpr (!compact_bf16) {
                if (uintptr_t(a.x) % 16 == 0) {
                    CUDA_SET_SHARED_MEMORY_LIMIT((mul_mat_nvfp4_async_sparse_n64<fused_reduce>), bytes64);
                    const ggml_cuda_kernel_launch_params lp64(grid64, block64, bytes64, stream);
                    ggml_cuda_kernel_launch(mul_mat_nvfp4_async_sparse_n64<fused_reduce>, lp64,
                        reinterpret_cast<const int *>(a.x), a.y, a.ids_dst, a.expert_bounds, active_experts, a.y_scale, a.dst,
                        int(a.nrows_x), int(a.ncols_y), int(a.ncols_x),
                        scale_table, expert_scale, routing_weights, n_expert_used);
                    CUDA_CHECK(cudaGetLastError());
                    return true;
                }
            }
        }
        // J == 8 receives active_experts[] in tile_prefix (not cumulative tile offsets + work_counter):
        // never fall through to the persistent tile_prefix kernels.
        return false;
    }
    const int blocks = device.nsm * (J <= 32 ? 2 : 1);
    const dim3 grid(blocks);
    const dim3 block(32, 8);
    if constexpr (IT_GROUP > 1) {
        if (a.ncols_x != 512 || (a.nrows_x % (128 * IT_GROUP)) != 0 || J < 32 || uintptr_t(a.x) % 16 != 0) {
            return false;
        }
    }
    if ((a.ncols_x % 256) == 0 && uintptr_t(a.x) % 16 == 0) {
        CUtensorMap map{};
        const uint64_t dims[]    = {uint64_t(a.ncols_x / QK_NVFP4 * 9), uint64_t(a.nrows_x) * uint64_t(a.nchannels_x)};
        const uint64_t strides[] = {uint64_t(a.ncols_x / QK_NVFP4 * sizeof(block_nvfp4))};
        const uint32_t box[]     = {36, 128}, element[] = {1, 1};
        CU_CHECK(cuTensorMapEncodeTiled(&map, CU_TENSOR_MAP_DATA_TYPE_UINT32, 2,
            const_cast<char *>(a.x), dims, strides, box, element,
            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
            CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
        CUDA_SET_SHARED_MEMORY_LIMIT((mul_mat_nvfp4_tma_sparse<J, fused_reduce, compact_bf16, IT_GROUP>), bytes);
#if defined(_MSC_VER)
        ggml_cuda_pool_alloc<CUtensorMap> device_map(ctx.pool(ggml_cuda_get_device()), 1);
        CUDA_CHECK(ggml_cuda_upload_kernel_params(map, device_map.get(), stream));
        const auto launch_map = device_map.get();
#else
        GGML_UNUSED(ctx);
        const auto & launch_map = map;
#endif
        mul_mat_nvfp4_tma_sparse<J, fused_reduce, compact_bf16, IT_GROUP><<<grid, block, bytes, stream>>>(
            launch_map, a.y, a.ids_dst, a.expert_bounds, a.y_scale, a.dst,
            tile_prefix, work_counter, nty_fd, int(a.nchannels_y),
            int(a.nrows_x), int(a.ncols_y), int(a.ncols_x),
            scale_table, expert_scale, routing_weights, n_expert_used);
        CUDA_CHECK(cudaGetLastError());
        return true;
    }

    if constexpr (!compact_bf16 && IT_GROUP == 1) {
        if (uintptr_t(a.x) % 8 == 0) {
            CUDA_SET_SHARED_MEMORY_LIMIT((mul_mat_nvfp4_async_sparse<J, fused_reduce>), bytes);
            mul_mat_nvfp4_async_sparse<J, fused_reduce><<<grid, block, bytes, stream>>>(
                reinterpret_cast<const int *>(a.x), a.y, a.ids_dst, a.expert_bounds, a.y_scale, a.dst,
                tile_prefix, work_counter, nty_fd, int(a.nchannels_y),
                int(a.nrows_x), int(a.ncols_y), int(a.ncols_x),
                scale_table, expert_scale, routing_weights, n_expert_used);
            CUDA_CHECK(cudaGetLastError());
            return true;
        }
    }
    return false;
#else
    GGML_UNUSED_VARS(ctx, a, tile_prefix, work_counter, nty_fd, stream,
        scale_table, expert_scale, routing_weights, n_expert_used);
    return false;
#endif
}

bool ggml_cuda_mmq_nvfp4_tma_sparse(
        ggml_backend_cuda_context & ctx, const mmq_args & args, const int J,
        const unsigned int * tile_prefix, unsigned int * work_counter, const uint3 nty_fd, cudaStream_t stream) {
    if (J == 128) {
        return ggml_cuda_mmq_nvfp4_tma_sparse_impl<128, false, false>(ctx, args, tile_prefix, work_counter, nty_fd, stream);
    }
    if (J == 64) {
        return ggml_cuda_mmq_nvfp4_tma_sparse_impl<64, false, false>(ctx, args, tile_prefix, work_counter, nty_fd, stream);
    }
    if (J == 32) {
        return ggml_cuda_mmq_nvfp4_tma_sparse_impl<32, false, false>(ctx, args, tile_prefix, work_counter, nty_fd, stream);
    }
    if (J == 8) {
        return ggml_cuda_mmq_nvfp4_tma_sparse_impl<8, false, false>(ctx, args, tile_prefix, work_counter, nty_fd, stream);
    }
    return false;
}

static bool ggml_cuda_mmq_nvfp4_tma_sparse_compact_bf16(
        ggml_backend_cuda_context & ctx, const mmq_args & args, const int J,
        const unsigned int * tile_prefix, unsigned int * work_counter, const uint3 nty_fd, cudaStream_t stream,
        const float * scale_table, const float * expert_scale) {
    if (J == 128) {
        return ggml_cuda_mmq_nvfp4_tma_sparse_impl<128, false, true>(ctx, args, tile_prefix, work_counter, nty_fd, stream,
            scale_table, expert_scale);
    }
    if (J == 64) {
        return ggml_cuda_mmq_nvfp4_tma_sparse_impl<64, false, true>(ctx, args, tile_prefix, work_counter, nty_fd, stream,
            scale_table, expert_scale);
    }
    if (J == 32) {
        return ggml_cuda_mmq_nvfp4_tma_sparse_impl<32, false, true>(ctx, args, tile_prefix, work_counter, nty_fd, stream,
            scale_table, expert_scale);
    }
    if (J == 8) {
        return ggml_cuda_mmq_nvfp4_tma_sparse_impl<8, false, true>(ctx, args, tile_prefix, work_counter, nty_fd, stream,
            scale_table, expert_scale);
    }
    return false;
}

static bool ggml_cuda_mmq_nvfp4_tma_sparse_reduce(
        ggml_backend_cuda_context & ctx, const mmq_args & args, const int J,
        const unsigned int * tile_prefix, unsigned int * work_counter, const uint3 nty_fd, cudaStream_t stream,
        const float * scale_table, const float * expert_scale, const float * routing_weights, const int n_expert_used,
        const int it_group = 1) {
    if (it_group == 4) {
        if (J == 128) {
            return ggml_cuda_mmq_nvfp4_tma_sparse_impl<128, true, false, 4>(ctx, args, tile_prefix, work_counter, nty_fd, stream,
                scale_table, expert_scale, routing_weights, n_expert_used);
        }
        if (J == 64) {
            return ggml_cuda_mmq_nvfp4_tma_sparse_impl<64, true, false, 4>(ctx, args, tile_prefix, work_counter, nty_fd, stream,
                scale_table, expert_scale, routing_weights, n_expert_used);
        }
        if (J == 32) {
            return ggml_cuda_mmq_nvfp4_tma_sparse_impl<32, true, false, 4>(ctx, args, tile_prefix, work_counter, nty_fd, stream,
                scale_table, expert_scale, routing_weights, n_expert_used);
        }
        return false;
    }
    if (it_group != 1) {
        return false;
    }
    if (J == 128) {
        return ggml_cuda_mmq_nvfp4_tma_sparse_impl<128, true, false>(ctx, args, tile_prefix, work_counter, nty_fd, stream,
            scale_table, expert_scale, routing_weights, n_expert_used);
    }
    if (J == 64) {
        return ggml_cuda_mmq_nvfp4_tma_sparse_impl<64, true, false>(ctx, args, tile_prefix, work_counter, nty_fd, stream,
            scale_table, expert_scale, routing_weights, n_expert_used);
    }
    if (J == 32) {
        return ggml_cuda_mmq_nvfp4_tma_sparse_impl<32, true, false>(ctx, args, tile_prefix, work_counter, nty_fd, stream,
            scale_table, expert_scale, routing_weights, n_expert_used);
    }
    if (J == 8) {
        return ggml_cuda_mmq_nvfp4_tma_sparse_impl<8, true, false>(ctx, args, tile_prefix, work_counter, nty_fd, stream,
            scale_table, expert_scale, routing_weights, n_expert_used);
    }
    return false;
}
