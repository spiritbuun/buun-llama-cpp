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
    alignas(128) int   ids[J];
    alignas(128) float w_comb[J];
    alignas(16)  int   task[4];
    alignas(128) int   x[2][128 * 36];
    alignas(128) int   y[2][J * 36];
    alignas(16)  uint64_t full[2];
};

#ifdef BLACKWELL_MMA_AVAILABLE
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
    constexpr int ntiles = 2;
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
#endif

template <int J, bool fused_reduce = false, bool compact_bf16 = false>
static __global__ __launch_bounds__(256, J == 32 ? 2 : 1) void mul_mat_nvfp4_tma_sparse(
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
        const int y_cols = min(J, (active_cols + 15) & ~15);
        const int row_base = zt * n + it * 128;
        const int * y_base = activation + int64_t(col_low + jt * J) * 36;
        if (tid == 0) {
            nvfp4_tma_copy_sparse<J>(s.x[0], s.y[0], map_ptr, y_base, row_base, 0, y_cols, s.full);
        }

        float sum[J / 2] = {};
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

        if constexpr (fused_reduce) {
            using TC = tile<16, 8, float>;
            const int i0 = (threadIdx.y / 2) * 32;
            const int j_warp = (threadIdx.y % 2) * 8;
            const int j_max = col_diff - jt * J - 1;
#pragma unroll
            for (int j0 = 0; j0 < J; j0 += 16) {
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
                    for (int l = 0; l < TC::ne; ++l) {
                        const int j = j0 + j_warp + TC::get_j(l);
                        if (j > j_max) {
                            continue;
                        }
                        const int i = i0 + nt * 16 + TC::get_i(l);
                        atomicAdd(dst + int64_t(s.ids[j]) * n + it * 128 + i,
                                  s.w_comb[j] * sum[(j0 / 8 + nt) * TC::ne + l]);
                    }
                }
            }
        } else if constexpr (compact_bf16) {
            using TC = tile<16, 8, float>;
            nv_bfloat16 * dst_b16 = reinterpret_cast<nv_bfloat16 *>(dst);
            const int i0 = (threadIdx.y / 2) * 32;
            const int j_warp = (threadIdx.y % 2) * 8;
            const int j_max = col_diff - jt * J - 1;
            const int col_base = col_low + jt * J;
#pragma unroll
            for (int j0 = 0; j0 < J; j0 += 16) {
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
                    for (int l = 0; l < TC::ne; ++l) {
                        const int j = j0 + j_warp + TC::get_j(l);
                        if (j > j_max) {
                            continue;
                        }
                        const int i = i0 + nt * 16 + TC::get_i(l);
                        dst_b16[int64_t(col_base + j) * n + it * 128 + i] =
                            __float2bfloat16(s.w_comb[j] * sum[(j0 / 8 + nt) * TC::ne + l]);
                    }
                }
            }
        } else {
            ggml_cuda_mmq_write_back_mma<GGML_TYPE_NVFP4, J, false, GGML_PREC_Q4>(
                sum, s.ids, dst + it * 128, scale + col_low + jt * J, n, n - it * 128 - 1, col_diff - jt * J - 1);
        }
        __syncthreads();
    }
#else
    GGML_UNUSED_VARS(map, activation, ids_dst, expert_bounds, scale, dst, tile_prefix, work_counter, nty_fd,
        n_experts, n, ncols_y, k, scale_table, expert_scale, routing_weights, n_expert_used);
    NO_DEVICE_CODE;
#endif
}

template <int J, bool fused_reduce = false, bool compact_bf16 = false>
static __global__ __launch_bounds__(256, J == 32 ? 2 : 1) void mul_mat_nvfp4_async_sparse(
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
    const int n_stages = n_full + (has_half ? 1 : 0);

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
        const int y_cols = min(J, (active_cols + 15) & ~15);
        const int64_t row_base = int64_t(zt) * n + int64_t(it) * 128;
        const int * gx_base = weights + row_base * stride_x_i32;
        const int * gy_base = activation + int64_t(col_low + jt * J) * 36;

        if (n_full > 0) {
            nvfp4_async_copy_stage<J, 4>(s.x[0], s.y[0], gx_base, gy_base, stride_x_i32, tid, y_cols);
        } else {
            nvfp4_async_copy_stage<J, 2>(s.x[0], s.y[0], gx_base, gy_base, stride_x_i32, tid, y_cols);
        }

        float sum[J / 2] = {};
        for (int h = 0; h < n_stages; ++h) {
            const int slot = h & 1;
            if (h + 1 < n_stages) {
                const int nh = h + 1;
                if (nh < n_full) {
                    nvfp4_async_copy_stage<J, 4>(s.x[slot ^ 1], s.y[slot ^ 1],
                        gx_base + nh * 36, gy_base + int64_t(ncols_y) * nh * 36, stride_x_i32, tid, y_cols);
                } else {
                    nvfp4_async_copy_stage<J, 2>(s.x[slot ^ 1], s.y[slot ^ 1],
                        gx_base + nh * 36, gy_base + int64_t(ncols_y) * nh * 36, stride_x_i32, tid, y_cols);
                }
                asm volatile("cp.async.wait_group 1;");
            } else {
                asm volatile("cp.async.wait_group 0;");
            }
            __syncthreads();
            if (h < n_full) {
                nvfp4_tma_dot_sparse<J, 4>(s.x[slot], s.y[slot], active_cols, sum);
            } else {
                nvfp4_tma_dot_sparse<J, 2>(s.x[slot], s.y[slot], active_cols, sum);
            }
            __syncthreads();
        }

        if constexpr (fused_reduce) {
            using TC = tile<16, 8, float>;
            const int i0 = (threadIdx.y / 2) * 32;
            const int j_warp = (threadIdx.y % 2) * 8;
            const int j_max = col_diff - jt * J - 1;
#pragma unroll
            for (int j0 = 0; j0 < J; j0 += 16) {
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
                    for (int l = 0; l < TC::ne; ++l) {
                        const int j = j0 + j_warp + TC::get_j(l);
                        if (j > j_max) {
                            continue;
                        }
                        const int i = i0 + nt * 16 + TC::get_i(l);
                        atomicAdd(dst + int64_t(s.ids[j]) * n + it * 128 + i,
                                  s.w_comb[j] * sum[(j0 / 8 + nt) * TC::ne + l]);
                    }
                }
            }
        } else if constexpr (compact_bf16) {
            using TC = tile<16, 8, float>;
            nv_bfloat16 * dst_b16 = reinterpret_cast<nv_bfloat16 *>(dst);
            const int i0 = (threadIdx.y / 2) * 32;
            const int j_warp = (threadIdx.y % 2) * 8;
            const int j_max = col_diff - jt * J - 1;
            const int col_base = col_low + jt * J;
#pragma unroll
            for (int j0 = 0; j0 < J; j0 += 16) {
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
                    for (int l = 0; l < TC::ne; ++l) {
                        const int j = j0 + j_warp + TC::get_j(l);
                        if (j > j_max) {
                            continue;
                        }
                        const int i = i0 + nt * 16 + TC::get_i(l);
                        dst_b16[int64_t(col_base + j) * n + it * 128 + i] =
                            __float2bfloat16(s.w_comb[j] * sum[(j0 / 8 + nt) * TC::ne + l]);
                    }
                }
            }
        } else {
            ggml_cuda_mmq_write_back_mma<GGML_TYPE_NVFP4, J, false, GGML_PREC_Q4>(
                sum, s.ids, dst + it * 128, scale + col_low + jt * J, n, n - it * 128 - 1, col_diff - jt * J - 1);
        }
        __syncthreads();
    }
#else
    GGML_UNUSED_VARS(weights, activation, ids_dst, expert_bounds, scale, dst, tile_prefix, work_counter, nty_fd,
        n_experts, n, ncols_y, k, scale_table, expert_scale, routing_weights, n_expert_used);
    NO_DEVICE_CODE;
#endif
}

} // namespace
#endif

template <int J, bool fused_reduce = false, bool compact_bf16 = false>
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
    static_assert(J == 32 || J == 64 || J == 128, "NVFP4 sparse TMA supports J=32, 64, or 128");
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
    const int blocks = device.nsm * (J == 32 ? 2 : 1);
    if ((a.ncols_x % 256) == 0 && uintptr_t(a.x) % 16 == 0) {
        CUtensorMap map{};
        const uint64_t dims[]    = {uint64_t(a.ncols_x / QK_NVFP4 * 9), uint64_t(a.nrows_x) * uint64_t(a.nchannels_x)};
        const uint64_t strides[] = {uint64_t(a.ncols_x / QK_NVFP4 * sizeof(block_nvfp4))};
        const uint32_t box[]     = {36, 128}, element[] = {1, 1};
        CU_CHECK(cuTensorMapEncodeTiled(&map, CU_TENSOR_MAP_DATA_TYPE_UINT32, 2,
            const_cast<char *>(a.x), dims, strides, box, element,
            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
            CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
        CUDA_SET_SHARED_MEMORY_LIMIT((mul_mat_nvfp4_tma_sparse<J, fused_reduce, compact_bf16>), bytes);
#if defined(_MSC_VER)
        ggml_cuda_pool_alloc<CUtensorMap> device_map(ctx.pool(ggml_cuda_get_device()), 1);
        CUDA_CHECK(ggml_cuda_upload_kernel_params(map, device_map.get(), stream));
        const auto launch_map = device_map.get();
#else
        GGML_UNUSED(ctx);
        const auto & launch_map = map;
#endif
        mul_mat_nvfp4_tma_sparse<J, fused_reduce, compact_bf16><<<blocks, dim3(32, 8), bytes, stream>>>(
            launch_map, a.y, a.ids_dst, a.expert_bounds, a.y_scale, a.dst,
            tile_prefix, work_counter, nty_fd, int(a.nchannels_y),
            int(a.nrows_x), int(a.ncols_y), int(a.ncols_x),
            scale_table, expert_scale, routing_weights, n_expert_used);
        CUDA_CHECK(cudaGetLastError());
        return true;
    }

    if constexpr (!compact_bf16) {
        if (uintptr_t(a.x) % 8 == 0) {
            CUDA_SET_SHARED_MEMORY_LIMIT((mul_mat_nvfp4_async_sparse<J, fused_reduce>), bytes);
            mul_mat_nvfp4_async_sparse<J, fused_reduce><<<blocks, dim3(32, 8), bytes, stream>>>(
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
    return false;
}

static bool ggml_cuda_mmq_nvfp4_tma_sparse_reduce(
        ggml_backend_cuda_context & ctx, const mmq_args & args, const int J,
        const unsigned int * tile_prefix, unsigned int * work_counter, const uint3 nty_fd, cudaStream_t stream,
        const float * scale_table, const float * expert_scale, const float * routing_weights, const int n_expert_used) {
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
    return false;
}
