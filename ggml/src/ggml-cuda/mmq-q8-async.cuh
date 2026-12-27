#pragma once

// 2-stage cp.async persistent sparse Q8_0 MoE kernel for Ampere / Ada / Blackwell (SM80+).
// Eliminates unaligned 16-bit global loads (sizeof(block_q8_0) == 34 B) by staging 128-element
// K tiles (4 blocks = 136 B = 17 x 8 B) asynchronously via 8-byte cp.async.ca.shared.global
// while overlapping with INT8 Tensor Core mma.sync.aligned.m16n8k32.

#include "common.cuh"
#include "mma.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
namespace {

constexpr int Q8_ASYNC_K_STAGE      = 128; // 4 x block_q8_0 per row
constexpr int Q8_ASYNC_ROW_BYTES    = 4 * sizeof(block_q8_0); // 136 B = 17 * 8 B
constexpr int Q8_ASYNC_U64_PER_ROW  = Q8_ASYNC_ROW_BYTES / 8; // 17
static_assert(Q8_ASYNC_ROW_BYTES == 136, "Unexpected block_q8_0 size");

template <int J, int I = 128>
struct q8_async_sparse_storage {
    alignas(128) uint8_t x[2][I * Q8_ASYNC_ROW_BYTES]; // 2 x I * 136 B
    alignas(128) int     y[2][J * 36];                 // 2 x J * 144 B
    int ids[J];
    int task[5];
};

static __device__ __forceinline__ unsigned q8_async_smem_u32(const void * p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}

template <int J, int I = 128>
static __device__ __forceinline__ void q8_async_copy_stage(
        uint8_t * sx, int * sy,
        const uint8_t * gx, const int * gy,
        const int64_t stride_x_bytes, const int tid, const int y_cols) {
#if defined(CP_ASYNC_AVAILABLE)
    // Warp-coalesced X copy: each warp owns 16 rows x 17 uint64 (136 B/row).
    // 16 contiguous 8B chunks per half-warp (128B L2 sector), plus 1 tail chunk per row.
    const unsigned sx_base = q8_async_smem_u32(sx);
    const int lane   = threadIdx.x;
    const int r_base = threadIdx.y * 16;
    const int half_w = lane >> 4;
    const int c16    = lane & 15;
#pragma unroll
    for (int rr = 0; rr < 16; rr += 2) {
        const int r = r_base + rr + half_w;
        const unsigned dst_addr = sx_base + unsigned(r * Q8_ASYNC_ROW_BYTES + c16 * 8);
        const void * src_ptr = gx + int64_t(r) * stride_x_bytes + c16 * 8;
        asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" :: "r"(dst_addr), "l"(src_ptr));
    }
    if (lane < 16) {
        const int r = r_base + lane;
        const unsigned dst_addr = sx_base + unsigned(r * Q8_ASYNC_ROW_BYTES + 16 * 8);
        const void * src_ptr = gx + int64_t(r) * stride_x_bytes + 16 * 8;
        asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" :: "r"(dst_addr), "l"(src_ptr));
    }
    // Copy Y: y_cols x 36 int32 = y_cols * 9 16-byte cp.async transfers.
    constexpr int nthreads = (I / 16) * 32;
    const int total_y_u128 = y_cols * 9;
    const unsigned sy_base = q8_async_smem_u32(sy);
#pragma unroll
    for (int idx = tid; idx < J * 9; idx += nthreads) {
        if (idx < total_y_u128) {
            const unsigned dst_addr = sy_base + unsigned(idx * 16);
            const void * src_ptr = gy + idx * 4;
            asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;" :: "r"(dst_addr), "l"(src_ptr));
        }
    }
    asm volatile("cp.async.commit_group;");
#else
    GGML_UNUSED_VARS(sx, sy, gx, gy, stride_x_bytes, tid, y_cols);
#endif
}

template <int kb>
static __device__ __forceinline__ int q8_async_read_smem_i32(const uint8_t * p) {
    if constexpr ((kb & 1) != 0) {
        // kb == 1 (offset 36) and kb == 3 (offset 104) are 4-byte aligned in SMEM.
        return *reinterpret_cast<const int *>(p);
    } else {
        // kb == 0 (offset 2) and kb == 2 (offset 70) are 2-byte aligned in SMEM.
        const uint16_t lo = *reinterpret_cast<const uint16_t *>(p);
        const uint16_t hi = *reinterpret_cast<const uint16_t *>(p + 2);
        return static_cast<int>(uint32_t(lo) | (uint32_t(hi) << 16));
    }
}

template <int J, int kb>
static __device__ __forceinline__ void q8_async_dot_kb(
        const uint8_t * __restrict__ sx,
        const int     * __restrict__ y_qs,
        const float   * __restrict__ y_df,
        const int i0, const int r0, const int r1, const int k0, const int active_cols,
        float * __restrict__ sum) {
#if defined(TURING_MMA_AVAILABLE) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    using namespace ggml_cuda_mma;
    using tile_A = tile<16, 8, int>;
    using tile_B = tile< 8, 8, int>;
    using tile_C = tile<16, 8, int>;

    constexpr int ntx = 2;
    tile_A A[ntx];
    float dA0[ntx], dA1[ntx];

#pragma unroll
    for (int n = 0; n < ntx; ++n) {
        const uint8_t * b0 = sx + (i0 + n * 16 + r0) * Q8_ASYNC_ROW_BYTES + kb * sizeof(block_q8_0);
        const uint8_t * b1 = sx + (i0 + n * 16 + r1) * Q8_ASYNC_ROW_BYTES + kb * sizeof(block_q8_0);
        dA0[n] = __half2float(*reinterpret_cast<const half *>(b0));
        dA1[n] = __half2float(*reinterpret_cast<const half *>(b1));
        A[n].x[0] = q8_async_read_smem_i32<kb>(b0 + 2 + k0 * 4);
        A[n].x[1] = q8_async_read_smem_i32<kb>(b1 + 2 + k0 * 4);
        A[n].x[2] = q8_async_read_smem_i32<kb>(b0 + 2 + (k0 + 4) * 4);
        A[n].x[3] = q8_async_read_smem_i32<kb>(b1 + 2 + (k0 + 4) * 4);
    }

#pragma unroll
    for (int j0 = 0; j0 < J; j0 += 16) {
        if (j0 >= active_cols) {
            break;
        }
        tile_B B;
        load_generic(B, y_qs + j0 * 36 + kb * 8, 36);

        const float dB0 = y_df[(j0 + tile_C::get_j(0)) * 36 + kb];
        const float dB1 = y_df[(j0 + tile_C::get_j(1)) * 36 + kb];

#pragma unroll
        for (int n = 0; n < ntx; ++n) {
            tile_C C;
            mma(C, A[n], B);

            const float s00 = dA0[n] * dB0;
            const float s01 = dA0[n] * dB1;
            const float s10 = dA1[n] * dB0;
            const float s11 = dA1[n] * dB1;
            const int base = (j0 / 8 + n) * 4;
            sum[base + 0] += float(C.x[0]) * s00;
            sum[base + 1] += float(C.x[1]) * s01;
            sum[base + 2] += float(C.x[2]) * s10;
            sum[base + 3] += float(C.x[3]) * s11;
        }
    }
#else
    GGML_UNUSED_VARS(sx, y_qs, y_df, i0, r0, r1, k0, active_cols, sum);
    NO_DEVICE_CODE;
#endif
}

template <int J>
static __device__ __forceinline__ void q8_async_dot_sparse(
        const uint8_t * __restrict__ sx,
        const int     * __restrict__ sy,
        const int active_cols,
        float         * __restrict__ sum) {
    constexpr int ntx = 2;
    const int i0   = (threadIdx.y / ntx) * 32;
    const int lane = threadIdx.x;
    const int r0   = lane >> 2;
    const int r1   = r0 + 8;
    const int k0   = lane & 3;

    const int   * y_warp = sy + (threadIdx.y % ntx) * (8 * 36);
    const int   * y_qs   = y_warp + 4;
    const float * y_df   = reinterpret_cast<const float *>(y_warp);

    q8_async_dot_kb<J, 0>(sx, y_qs, y_df, i0, r0, r1, k0, active_cols, sum);
    q8_async_dot_kb<J, 1>(sx, y_qs, y_df, i0, r0, r1, k0, active_cols, sum);
    q8_async_dot_kb<J, 2>(sx, y_qs, y_df, i0, r0, r1, k0, active_cols, sum);
    q8_async_dot_kb<J, 3>(sx, y_qs, y_df, i0, r0, r1, k0, active_cols, sum);
}

// The accumulators follow q8_async_dot_kb: each warp owns ntx = 2 row subtiles of 16 and
// one 8-column half of every 16-column step, for every J. ggml_cuda_mmq_write_back_mma takes
// its layout from rows_per_warp() instead, which is 16 (one subtile per warp) for J == 32, so
// it would scatter a J == 32 tile to the wrong rows and columns. Write back with this kernel's
// own layout.
template <int J>
static __device__ __forceinline__ void q8_async_write_back(
        const float * __restrict__ sum, const int * __restrict__ ids_dst, float * __restrict__ dst,
        const int stride, const int j_max) {
#if defined(TURING_MMA_AVAILABLE)
    using tile_C = ggml_cuda_mma::tile<16, 8, int>;
    constexpr int ntx = 2;
    const int i0 = (threadIdx.y / ntx) * (ntx * tile_C::I);
#pragma unroll
    for (int j0 = 0; j0 < J; j0 += ntx * tile_C::J) {
#pragma unroll
        for (int n = 0; n < ntx; ++n) {
#pragma unroll
            for (int l = 0; l < tile_C::ne; ++l) {
                const int j = j0 + (threadIdx.y % ntx) * tile_C::J + tile_C::get_j(l);
                if (j > j_max) {
                    continue;
                }
                const int i = i0 + n * tile_C::I + tile_C::get_i(l);
                dst[ids_dst[j] * stride + i] = sum[(j0 / tile_C::J + n) * tile_C::ne + l];
            }
        }
    }
#else
    GGML_UNUSED_VARS(sum, ids_dst, dst, stride, j_max);
    NO_DEVICE_CODE;
#endif
}

template <int J, int I = 128>
static __global__ __launch_bounds__((I / 16) * 32, (J == 32 || I == 64) ? 2 : 1) void mul_mat_q8_0_async_sparse(
        const uint8_t * __restrict__ weights,
        const int     * __restrict__ activation,
        const int32_t * __restrict__ ids_dst,
        const int32_t * __restrict__ expert_bounds,
        float         * __restrict__ dst,
        const unsigned int * __restrict__ tile_prefix,
        unsigned int  * __restrict__ work_counter,
        const uint3 nty_fd,
        const int n_experts,
        const int n,
        const int ncols_y,
        const int k) {
#if defined(CP_ASYNC_AVAILABLE) && defined(TURING_MMA_AVAILABLE) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    static_assert(I == 64 || I == 128, "Q8_0 sparse async supports I=64 or I=128");
    const int tid = threadIdx.y * 32 + threadIdx.x;
    extern __shared__ __align__(128) unsigned char shared[];
    auto & s = *reinterpret_cast<q8_async_sparse_storage<J, I> *>(shared);

    constexpr unsigned int sub_per_128 = 128 / I;
    const unsigned int total_tasks = tile_prefix[n_experts] * sub_per_128;
    const int64_t stride_x_bytes   = int64_t(k / QK8_0) * sizeof(block_q8_0);
    const int n_stages             = k / Q8_ASYNC_K_STAGE;

    while (true) {
        if (tid == 0) {
            const unsigned int task = atomicAdd(work_counter, 1U);
            s.task[0] = int(task);
            if (task < total_tasks) {
                const unsigned int task_128 = task / sub_per_128;
                const int sub_i             = int(task % sub_per_128);
                int lo = 0;
                int hi = n_experts;
                while (lo + 1 < hi) {
                    const int mid = (lo + hi) / 2;
                    if (tile_prefix[mid] <= task_128) {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                const uint2 div = fast_div_modulo(task_128 - tile_prefix[lo], nty_fd);
                s.task[1] = lo;
                s.task[2] = int(div.x);
                s.task[3] = int(div.y) * int(sub_per_128) + sub_i;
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
            s.ids[tid] = col < col_high ? ids_dst[col] : 0;
        }

        const int active_cols = min(J, col_diff - jt * J);
        const int y_cols = min(J, (active_cols + 15) & ~15);
        const int64_t row_base = int64_t(zt) * n + int64_t(it) * I;
        const uint8_t * gx_base = weights + row_base * stride_x_bytes;
        const int     * gy_base = activation + int64_t(col_low + jt * J) * 36;

        q8_async_copy_stage<J, I>(s.x[0], s.y[0], gx_base, gy_base, stride_x_bytes, tid, y_cols);

        float sum[J / 2] = {};
        for (int h = 0; h < n_stages; ++h) {
            const int slot = h & 1;
            if (h + 1 < n_stages) {
                const int nh = h + 1;
                q8_async_copy_stage<J, I>(s.x[slot ^ 1], s.y[slot ^ 1],
                    gx_base + int64_t(nh) * Q8_ASYNC_ROW_BYTES,
                    gy_base + int64_t(ncols_y) * nh * 36,
                    stride_x_bytes, tid, y_cols);
                asm volatile("cp.async.wait_group 1;");
            } else {
                asm volatile("cp.async.wait_group 0;");
            }
            __syncthreads();
            q8_async_dot_sparse<J>(s.x[slot], s.y[slot], active_cols, sum);
            __syncthreads();
        }

        q8_async_write_back<J>(sum, s.ids, dst + it * I, n, col_diff - jt * J - 1);
        __syncthreads();
    }
#else
    GGML_UNUSED_VARS(weights, activation, ids_dst, expert_bounds, dst, tile_prefix, work_counter, nty_fd,
        n_experts, n, ncols_y, k);
    NO_DEVICE_CODE;
#endif
}

} // namespace
#endif

template <int J, int I = 128>
static bool ggml_cuda_mmq_q8_0_async_sparse_impl(
        const mmq_args & a,
        const unsigned int * tile_prefix,
        unsigned int * work_counter,
        const uint3 nty_fd,
        cudaStream_t stream) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    static_assert(J == 32 || J == 64 || J == 128, "Q8_0 sparse async supports J=32, 64, or 128");
    const auto & device = ggml_cuda_info().devices[ggml_cuda_get_device()];
    if (!GGML_CUDA_CC_IS_NVIDIA(device.cc) || device.cc < GGML_CUDA_CC_AMPERE ||
            device.smpbo < sizeof(q8_async_sparse_storage<J, I>) ||
            !a.ids_dst || !a.expert_bounds ||
            a.ncols_x < 128 || (a.ncols_x % 128) != 0 ||
            a.nrows_x % 128 != 0 || a.nrows_dst != a.nrows_x ||
            a.stride_row_x != a.ncols_x / QK8_0 ||
            a.stride_channel_x != a.nrows_x * a.stride_row_x ||
            a.nchannels_x != a.nchannels_y || a.nsamples_x != 1 || a.nsamples_y != 1 ||
            uintptr_t(a.x) % 8 != 0 || uintptr_t(a.y) % 16 != 0) {
        return false;
    }

    constexpr size_t bytes = sizeof(q8_async_sparse_storage<J, I>);
    CUDA_SET_SHARED_MEMORY_LIMIT((mul_mat_q8_0_async_sparse<J, I>), bytes);
    const int blocks = device.nsm * ((J == 32 || I == 64) ? 2 : 1);
    mul_mat_q8_0_async_sparse<J, I><<<blocks, dim3(32, I / 16), bytes, stream>>>(
        reinterpret_cast<const uint8_t *>(a.x), a.y, a.ids_dst, a.expert_bounds, a.dst,
        tile_prefix, work_counter, nty_fd, int(a.nchannels_y),
        int(a.nrows_x), int(a.ncols_y), int(a.ncols_x));
    CUDA_CHECK(cudaGetLastError());
    return true;
#else
    GGML_UNUSED_VARS(a, tile_prefix, work_counter, nty_fd, stream);
    return false;
#endif
}

bool ggml_cuda_mmq_q8_0_async_sparse(
        const mmq_args & args, const int J,
        const unsigned int * tile_prefix, unsigned int * work_counter, const uint3 nty_fd, cudaStream_t stream) {
    if (J == 128) {
        return ggml_cuda_mmq_q8_0_async_sparse_impl<128, 128>(args, tile_prefix, work_counter, nty_fd, stream);
    }
    if (J == 64) {
        return ggml_cuda_mmq_q8_0_async_sparse_impl<64, 128>(args, tile_prefix, work_counter, nty_fd, stream);
    }
    if (J == 32) {
        return ggml_cuda_mmq_q8_0_async_sparse_impl<32, 128>(args, tile_prefix, work_counter, nty_fd, stream);
    }
    return false;
}
