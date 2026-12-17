#include "argsort.cuh"
#include "lightning-indexer.cuh"
#include "top-k.cuh"

#ifdef GGML_CUDA_USE_CUB
#    include <cub/cub.cuh>
// DeviceTopK has a race condition before CCCL 3.4.3.
// https://github.com/NVIDIA/cccl/pull/10627
#    if (CCCL_MAJOR_VERSION > 3 || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION > 4) || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION == 4 && CCCL_PATCH_VERSION >= 3))
#        define CUB_TOP_K_AVAILABLE
#        include <cuda/iterator>
using namespace cub;
#    endif  // CCCL >= 3.4.3
#endif      // GGML_CUDA_USE_CUB

#if defined(GGML_CUDA_USE_CUB) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
namespace {
// 2-stage parallel block top-K for small k (<= 64) and wide rows (e.g., 248K vocab logits
// in speculative decoding). Packs (ordered_float_desc, ~index) into uint64_t so every
// element has a strictly unique key matching exact stable (value desc, index asc) order,
// avoiding full-vocab segmented radix sort while reading src only once.
__device__ __forceinline__ uint32_t block_top_k_ordered(float v) {
    uint32_t b = __float_as_uint(v);
    if (!(b & 0x7fffffffU)) {
        b = 0; // normalize -0.0f to +0.0f
    }
    return b ^ ((b >> 31) ? 0xffffffffU : 0x80000000U);
}

__device__ __forceinline__ uint64_t block_top_k_pack(float v, int idx) {
    return (uint64_t(block_top_k_ordered(v)) << 32) | uint32_t(~idx);
}

// Fast iterative block-max top-K (k <= 32, 256 threads) avoiding cub::BlockRadixSort overhead
// and its large shared-memory footprint; exact because ~idx makes every non-zero uint64_t key unique.
template <int ITEMS_PER_THREAD>
__device__ __forceinline__ void block_top_k_select_max(
        uint64_t (&loc)[ITEMS_PER_THREAD],
        uint64_t * s_wmax,
        uint64_t * out_top,
        int k) {
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    for (int r = 0; r < k; ++r) {
        uint64_t best_v = loc[0];
        int      best_j = 0;
#pragma unroll
        for (int j = 1; j < ITEMS_PER_THREAD; ++j) {
            if (loc[j] > best_v) {
                best_v = loc[j];
                best_j = j;
            }
        }
        uint64_t wmax = best_v;
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            const uint64_t other = __shfl_xor_sync(0xffffffffU, wmax, off);
            if (other > wmax) {
                wmax = other;
            }
        }
        if (lane == 0) {
            s_wmax[warp] = wmax;
        }
        __syncthreads();
        if (warp == 0) {
            uint64_t gmax = (lane < 8) ? s_wmax[lane] : 0ULL;
#pragma unroll
            for (int off = 4; off >= 1; off >>= 1) {
                const uint64_t other = __shfl_xor_sync(0xffffffffU, gmax, off);
                if (other > gmax) {
                    gmax = other;
                }
            }
            if (lane == 0) {
                s_wmax[0] = gmax;
                if (out_top) {
                    out_top[r] = gmax;
                }
            }
        }
        __syncthreads();
        const uint64_t gmax = s_wmax[0];
        if (best_v == gmax && gmax != 0ULL) {
            loc[best_j] = 0ULL;
        }
        __syncthreads();
    }
}

// Fast vectorized float4 + iterative block-max Stage 1 for small k (<= 32): zero BlockRadixSort,
// 128-bit coalesced loads, 32-bit ordered-float pre-filter, ~8.5 KB smem for high SM occupancy.
static __global__ void block_top_k_stage1_fast(
        const float * __restrict__ src,
        uint64_t * __restrict__ tmp_pairs,
        int ncols,
        int k,
        int bpr) {
    constexpr int BLOCK_SIZE  = 256;
    constexpr int CHUNK_ELEMS = 1024;
    constexpr int K_MAX       = 32;

    __shared__ uint64_t s_top[K_MAX];
    __shared__ uint64_t s_cand[CHUNK_ELEMS + K_MAX];
    __shared__ uint64_t s_wmax[8];
    __shared__ int      s_cnt;
    __shared__ uint64_t s_thresh;

    ggml_cuda_pdl_sync();
    ggml_cuda_pdl_lc();

    const int tid       = threadIdx.x;
    const int lane      = tid & 31;
    const int row_block = blockIdx.x;
    const int row       = blockIdx.y;

    if (tid < K_MAX) {
        s_top[tid] = 0ULL;
    }
    if (tid == 0) {
        s_cnt    = 0;
        s_thresh = 0ULL;
    }
    __syncthreads();

    const float * row_src       = src + size_t(row) * ncols;
    const int64_t chunk_raw     = (int64_t(ncols) + bpr - 1) / bpr;
    const int64_t chunk_per_blk = (chunk_raw + 3) & ~int64_t(3);
    const int64_t slice_begin   = int64_t(row_block) * chunk_per_blk;
    const int64_t slice_end     = min(int64_t(ncols), slice_begin + chunk_per_blk);
    const bool    vec4_ok       = (((uintptr_t) row_src & 15) == 0);

    // Fast register-only scan: keep each thread's top-2 values (m1 >= m2) plus 3rd-largest m3
    // with zero atomics and zero barriers across the entire slice, then select top-k from 2*256=512
    // entries. If any thread has m3 > s_top[k - 1] (rare, <1% of CTAs), fall through to an exact
    // thresholded rescan over the L1-hot slice.
    uint64_t m1 = 0ULL;
    uint64_t m2 = 0ULL;
    uint64_t m3 = 0ULL;
    auto push_reg = [&](bool in_b, float v, int idx) {
        if (!in_b) {
            return;
        }
        const uint64_t p = (uint64_t(block_top_k_ordered(v)) << 32) | uint32_t(~idx);
        if (p > m1) {
            m3 = m2;
            m2 = m1;
            m1 = p;
        } else if (p > m2) {
            m3 = m2;
            m2 = p;
        } else if (p > m3) {
            m3 = p;
        }
    };
    for (int64_t base = slice_begin; base < slice_end; base += CHUNK_ELEMS) {
        const int64_t c4 = base + int64_t(tid) * 4;
        if (vec4_ok && c4 + 3 < slice_end) {
            const float4 v4 = *reinterpret_cast<const float4 *>(row_src + c4);
            push_reg(true, v4.x, int(c4 + 0));
            push_reg(true, v4.y, int(c4 + 1));
            push_reg(true, v4.z, int(c4 + 2));
            push_reg(true, v4.w, int(c4 + 3));
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int64_t c = c4 + j;
                if (c < slice_end) {
                    push_reg(true, row_src[c], int(c));
                }
            }
        }
    }
    uint64_t reg_loc[2] = { m1, m2 };
    block_top_k_select_max<2>(reg_loc, s_wmax, s_top, k);
    uint64_t thresh = s_top[k - 1];
    if (__syncthreads_or(m3 > thresh)) {
        uint32_t thresh_hi = uint32_t(thresh >> 32);

        auto emit_if = [&](bool in_b, float v, int idx) {
            const uint32_t ord = in_b ? block_top_k_ordered(v) : 0U;
            uint64_t p = 0ULL;
            bool keep = false;
            if (in_b && m3 > thresh && ord >= thresh_hi) {
                p = (uint64_t(ord) << 32) | uint32_t(~idx);
                keep = (p > thresh) && (p < m2);
            }
            const unsigned mask = __ballot_sync(0xffffffffU, keep);
            if (mask != 0U) {
                int w_base = 0;
                if (lane == 0) {
                    w_base = atomicAdd(&s_cnt, __popc(mask));
                }
                w_base = __shfl_sync(0xffffffffU, w_base, 0);
                if (keep) {
                    const int rank = __popc(mask & ((1U << lane) - 1U));
                    s_cand[w_base + rank] = p;
                }
            }
        };

        for (int64_t base = slice_begin; base < slice_end; base += CHUNK_ELEMS) {
            const int64_t c4 = base + int64_t(tid) * 4;
            float vals[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            bool  inb[4]  = { false, false, false, false };
            if (vec4_ok && c4 + 3 < slice_end) {
                const float4 v4 = *reinterpret_cast<const float4 *>(row_src + c4);
                vals[0] = v4.x; vals[1] = v4.y; vals[2] = v4.z; vals[3] = v4.w;
                inb[0] = inb[1] = inb[2] = inb[3] = true;
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int64_t c = c4 + j;
                    if (c < slice_end) {
                        vals[j] = row_src[c];
                        inb[j]  = true;
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                // m1 and m2 are already represented in s_top; only emit strictly smaller values > thresh
                // (or let duplicates be deduplicated? No: reset s_top before full rescan if triggered!)
                emit_if(inb[j], vals[j], int(c4 + j));
            }
            __syncthreads();

            const int cnt = s_cnt;
            __syncthreads();
            if (cnt > 0) {
                if (cnt <= 32) {
                    if (tid == 0) {
                        for (int idx = 0; idx < cnt; ++idx) {
                            const uint64_t p = s_cand[idx];
                            // Avoid inserting duplicates already present in s_top
                            bool dup = false;
                            for (int d = 0; d < k; ++d) {
                                if (s_top[d] == p) { dup = true; break; }
                            }
                            if (!dup && p > s_top[k - 1]) {
                                int pos = k - 1;
                                while (pos > 0 && p > s_top[pos - 1]) {
                                    s_top[pos] = s_top[pos - 1];
                                    --pos;
                                }
                                s_top[pos] = p;
                            }
                        }
                        s_thresh = s_top[k - 1];
                        s_cnt    = 0;
                    }
                    __syncthreads();
                    thresh    = s_thresh;
                    thresh_hi = uint32_t(thresh >> 32);
                } else {
                    // Only emit values strictly below m2 into s_cand so s_top has zero duplicates!
                    if (tid < k) {
                        s_cand[cnt + tid] = s_top[tid];
                    }
                    __syncthreads();
                    const int total = cnt + k;
                    uint64_t loc[5];
#pragma unroll
                    for (int j = 0; j < 5; ++j) {
                        const int pos = tid + j * BLOCK_SIZE;
                        loc[j] = (pos < total) ? s_cand[pos] : 0ULL;
                    }
                    block_top_k_select_max<5>(loc, s_wmax, s_top, k);
                    if (tid == 0) {
                        s_thresh = s_top[k - 1];
                        s_cnt    = 0;
                    }
                    __syncthreads();
                    thresh    = s_thresh;
                    thresh_hi = uint32_t(thresh >> 32);
                }
            }
        }
    }

    if (tid < k) {
        tmp_pairs[(size_t(row) * bpr + row_block) * k + tid] = s_top[tid];
    }
}

static __global__ void block_top_k_stage2_fast(
        const uint64_t * __restrict__ tmp_pairs,
        int * __restrict__ dst,
        int k,
        int bpr) {
    constexpr int BLOCK_SIZE = 256;
    __shared__ uint64_t s_top[32];
    __shared__ uint64_t s_wmax[8];

    ggml_cuda_pdl_sync();
    ggml_cuda_pdl_lc();

    const int tid   = threadIdx.x;
    const int row   = blockIdx.x;
    const int total = bpr * k;
    const uint64_t * row_tmp = tmp_pairs + size_t(row) * total;

    if (total <= BLOCK_SIZE) {
        uint64_t loc[1];
        loc[0] = (tid < total) ? row_tmp[tid] : 0ULL;
        block_top_k_select_max<1>(loc, s_wmax, s_top, k);
    } else {
        uint64_t loc[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int pos = tid + j * BLOCK_SIZE;
            loc[j] = (pos < total) ? row_tmp[pos] : 0ULL;
        }
        block_top_k_select_max<4>(loc, s_wmax, s_top, k);
    }
    if (tid < k) {
        dst[size_t(row) * k + tid] = int(~uint32_t(s_top[tid] & 0xffffffffULL));
    }
}

static __global__ void block_top_k_stage1(
        const float * __restrict__ src,
        uint64_t * __restrict__ tmp_pairs,
        int ncols,
        int k,
        int bpr) {
    constexpr int BLOCK_SIZE  = 256;
    constexpr int CHUNK_ELEMS = 512;
    constexpr int K_MAX       = 64;
    constexpr int SORT_ITEMS  = 3; // 256 * 3 = 768 >= CHUNK_ELEMS + K_MAX (576)
    using BlockSort = cub::BlockRadixSort<uint64_t, BLOCK_SIZE, SORT_ITEMS>;

    __shared__ uint64_t s_top[K_MAX];
    __shared__ uint64_t s_cand[CHUNK_ELEMS];
    __shared__ int      s_cnt;
    __shared__ uint64_t s_thresh;
    __shared__ typename BlockSort::TempStorage sort_tmp;

    const int tid       = threadIdx.x;
    const int lane      = tid & 31;
    const int row_block = blockIdx.x;
    const int row       = blockIdx.y;

    if (tid < K_MAX) {
        s_top[tid] = 0ULL;
    }
    if (tid == 0) {
        s_cnt    = 0;
        s_thresh = 0ULL;
    }
    __syncthreads();

    const float * row_src       = src + size_t(row) * ncols;
    const int64_t chunk_per_blk = (int64_t(ncols) + bpr - 1) / bpr;
    const int64_t slice_begin   = int64_t(row_block) * chunk_per_blk;
    const int64_t slice_end     = min(int64_t(ncols), slice_begin + chunk_per_blk);

    uint64_t thresh = 0ULL;

    for (int64_t base = slice_begin; base < slice_end; base += CHUNK_ELEMS) {
        for (int s = 0; s < 2; ++s) {
            const int64_t c = base + s * BLOCK_SIZE + tid;
            const uint64_t p = (c < slice_end) ? block_top_k_pack(row_src[c], int(c)) : 0ULL;
            const bool keep = (p > thresh);
            const unsigned mask = __ballot_sync(0xffffffffU, keep);
            if (mask != 0U) {
                int w_base = 0;
                if (lane == 0) {
                    w_base = atomicAdd(&s_cnt, __popc(mask));
                }
                w_base = __shfl_sync(0xffffffffU, w_base, 0);
                if (keep) {
                    const int rank = __popc(mask & ((1U << lane) - 1U));
                    s_cand[w_base + rank] = p;
                }
            }
        }
        __syncthreads();

        const int cnt = s_cnt;
        __syncthreads();
        if (cnt > 0) {
            if (cnt <= 32) {
                if (tid == 0) {
                    for (int idx = 0; idx < cnt; ++idx) {
                        const uint64_t p = s_cand[idx];
                        if (p > s_top[k - 1]) {
                            int pos = k - 1;
                            while (pos > 0 && p > s_top[pos - 1]) {
                                s_top[pos] = s_top[pos - 1];
                                --pos;
                            }
                            s_top[pos] = p;
                        }
                    }
                    s_thresh = s_top[k - 1];
                    s_cnt    = 0;
                }
                __syncthreads();
                thresh = s_thresh;
            } else {
                const int total = cnt + k;
                uint64_t keys[SORT_ITEMS];
#pragma unroll
                for (int j = 0; j < SORT_ITEMS; ++j) {
                    const int pos = tid * SORT_ITEMS + j;
                    if (pos < cnt) {
                        keys[j] = s_cand[pos];
                    } else if (pos < total) {
                        keys[j] = s_top[pos - cnt];
                    } else {
                        keys[j] = 0ULL;
                    }
                }
                __syncthreads();
                BlockSort(sort_tmp).SortDescending(keys);
#pragma unroll
                for (int j = 0; j < SORT_ITEMS; ++j) {
                    const int pos = tid * SORT_ITEMS + j;
                    if (pos < k) {
                        s_top[pos] = keys[j];
                    }
                }
                __syncthreads();
                if (tid == 0) {
                    s_thresh = s_top[k - 1];
                    s_cnt    = 0;
                }
                __syncthreads();
                thresh = s_thresh;
            }
        }
    }

    if (tid < k) {
        tmp_pairs[(size_t(row) * bpr + row_block) * k + tid] = s_top[tid];
    }
}

static __global__ void block_top_k_stage2(
        const uint64_t * __restrict__ tmp_pairs,
        int * __restrict__ dst,
        int k,
        int bpr) {
    constexpr int BLOCK_SIZE = 256;
    constexpr int SORT_ITEMS = 4; // 256 * 4 = 1024 >= bpr * k
    using BlockSort = cub::BlockRadixSort<uint64_t, BLOCK_SIZE, SORT_ITEMS>;

    __shared__ typename BlockSort::TempStorage sort_tmp;

    const int tid   = threadIdx.x;
    const int row   = blockIdx.x;
    const int total = bpr * k;
    const uint64_t * row_tmp = tmp_pairs + size_t(row) * total;
    int * row_dst = dst + size_t(row) * k;

    uint64_t keys[SORT_ITEMS];
#pragma unroll
    for (int j = 0; j < SORT_ITEMS; ++j) {
        const int pos = tid * SORT_ITEMS + j;
        keys[j] = (pos < total) ? row_tmp[pos] : 0ULL;
    }
    BlockSort(sort_tmp).SortDescending(keys);
#pragma unroll
    for (int j = 0; j < SORT_ITEMS; ++j) {
        const int pos = tid * SORT_ITEMS + j;
        if (pos < k) {
            row_dst[pos] = int(~uint32_t(keys[j] & 0xffffffffULL));
        }
    }
}

static bool block_top_k_wins(int64_t ncols, int64_t nrows, int64_t k) {
    return ncols > 4096 && ncols <= INT_MAX && nrows >= 1 && nrows <= 64 && k >= 1 && k <= 64 && k <= ncols;
}

static void block_top_k_launch(
        ggml_cuda_pool & pool,
        const float * src,
        int * dst,
        int ncols,
        int nrows,
        int k,
        cudaStream_t stream) {
    int bpr = 1024 / k;
    if (bpr > 64) {
        bpr = 64;
    }
    if (k <= 32 && nrows >= 4 && ncols <= 65536) {
        // Fit Stage 1 into ~1 SM wave (instead of 5+ waves of tiny 512-elem slices)
        // and shrink Stage 2 to <= 256 elements (single-register reduction).
        const int wave_bpr = std::max(4, std::min(16, (82 + nrows - 1) / nrows));
        if (bpr > wave_bpr) {
            bpr = wave_bpr;
        }
    }
    const int max_bpr = std::max(1, (ncols + 511) / 512);
    if (bpr > max_bpr) {
        bpr = max_bpr;
    }
    ggml_cuda_pool_alloc<uint64_t> tmp_alloc(pool, size_t(nrows) * bpr * k);
    if (k <= 32) {
        const ggml_cuda_kernel_launch_params p1(dim3(bpr, nrows), dim3(256), 0, stream);
        const ggml_cuda_kernel_launch_params p2(dim3(nrows), dim3(256), 0, stream);
        ggml_cuda_kernel_launch(block_top_k_stage1_fast, p1, src, tmp_alloc.get(), ncols, k, bpr);
        ggml_cuda_kernel_launch(block_top_k_stage2_fast, p2, tmp_alloc.get(), dst, k, bpr);
    } else {
        block_top_k_stage1<<<dim3(bpr, nrows), 256, 0, stream>>>(src, tmp_alloc.get(), ncols, k, bpr);
        block_top_k_stage2<<<dim3(nrows), 256, 0, stream>>>(tmp_alloc.get(), dst, k, bpr);
    }
}

// Keep score keys in registers across radix passes, then write the k survivors unordered.
constexpr int register_top_k_threads=1024;
static __device__ __forceinline__ uint32_t register_top_k_ordered(uint32_t b) {
    // CUB treats signed zeros as equivalent. Otherwise preserve radix bit order.
    if (!(b & 0x7fffffffU)) b=0;
    return b ^ ((b >> 31) ? 0xffffffffU : 0x80000000U);
}

template <int NTHREADS>
static __device__ __forceinline__ int register_top_k_block_excl_sum(int val, int * warp_sums, int & total_out) {
    constexpr int NWARPS = NTHREADS / 32;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    int x = val;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, off);
        if (lane >= off) { x += y; }
    }
    if (lane == 31) {
        warp_sums[warp] = x;
    }
    __syncthreads();
    if (warp == 0) {
        int wv = (lane < NWARPS) ? warp_sums[lane] : 0;
#pragma unroll
        for (int off = 1; off < NWARPS; off <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, wv, off);
            if (lane >= off) { wv += y; }
        }
        if (lane < NWARPS) {
            warp_sums[lane] = wv;
        }
    }
    __syncthreads();
    total_out = warp_sums[NWARPS - 1];
    const int warp_off = (warp > 0) ? warp_sums[warp - 1] : 0;
    return warp_off + x - val;
}

// Coalesced zero-stack register radix top-k select for n > 4096 with -INFINITY fast-path.
template<int items>
static __global__ __launch_bounds__(register_top_k_threads, 1)
void register_top_k_select(const float * __restrict__ values, int * __restrict__ dst, int n, int k) {
    constexpr uint32_t k_neg_inf = 0x007fffffU; // register_top_k_ordered(__float_as_uint(-INFINITY))
    __shared__ unsigned hist[32][256];
    __shared__ int warp_sums[32];
    __shared__ uint32_t prefix;
    __shared__ int rank;

    const int t = threadIdx.x;
    const int row = blockIdx.x;
    const float * row_vals = values + (size_t) row * n;

    uint32_t keys[items];
    int n_gt_ninf = 0;
    int n_eq_ninf = 0;
#pragma unroll
    for (int j = 0; j < items; ++j) {
        const int i = j * register_top_k_threads + t;
        if (i < n) {
            const uint32_t key = register_top_k_ordered(__float_as_uint(row_vals[i]));
            keys[j] = key;
            n_gt_ninf += (key > k_neg_inf);
            n_eq_ninf += (key == k_neg_inf);
        } else {
            keys[j] = 0u;
        }
    }

    int total_gt = 0;
    int bg = register_top_k_block_excl_sum<register_top_k_threads>(n_gt_ninf, warp_sums, total_gt);
    __syncthreads();

    if (total_gt <= k) {
        int total_eq = 0;
        int be = register_top_k_block_excl_sum<register_top_k_threads>(n_eq_ninf, warp_sums, total_eq);
        __syncthreads();
        if (total_gt + total_eq >= k) {
#pragma unroll
            for (int j = 0; j < items; ++j) {
                const int i = j * register_top_k_threads + t;
                if (i >= n) { continue; }
                int pos = -1;
                if (keys[j] > k_neg_inf) { pos = bg++; }
                else if (keys[j] == k_neg_inf) { pos = total_gt + be++; }
                if (pos >= 0 && pos < k) { dst[(size_t) row * k + pos] = i; }
            }
            return;
        }
    }

    const bool skip_ninf = (total_gt > k);
    if (!t) {
        prefix = 0u;
        rank = k;
    }
    uint32_t mask = 0u;
    __syncthreads();

    const int warp = t >> 5;
    for (int shift = 24; shift >= 0; shift -= 8) {
#pragma unroll
        for (int h = 0; h < 8; ++h) {
            hist[h * 4 + (t >> 8)][t & 255] = 0u;
        }
        __syncthreads();
        const uint32_t pre = prefix;
#pragma unroll
        for (int j = 0; j < items; ++j) {
            const int i = j * register_top_k_threads + t;
            if (i < n && (!skip_ninf || keys[j] > k_neg_inf) && (keys[j] & mask) == pre) {
                atomicAdd(&hist[warp][(keys[j] >> shift) & 255u], 1u);
            }
        }
        __syncthreads();
        int count = 0;
        if (t < 256) {
#pragma unroll
            for (int w = 0; w < 32; ++w) {
                count += (int) hist[w][255 - t];
            }
        }
        const int need = rank;
        int dummy_total = 0;
        const int above = register_top_k_block_excl_sum<register_top_k_threads>(count, warp_sums, dummy_total);
        if (t < 256 && above < need && above + count >= need) {
            prefix = pre | (uint32_t(255 - t) << shift);
            rank = need - above;
        }
        mask |= 0xffU << shift;
        __syncthreads();
    }

    int ng = 0, ne = 0;
    const uint32_t final_pre = prefix;
#pragma unroll
    for (int j = 0; j < items; ++j) {
        const int i = j * register_top_k_threads + t;
        if (i < n) {
            ng += (keys[j] > final_pre);
            ne += (keys[j] == final_pre);
        }
    }
    int total = 0, dummy_ne = 0;
    bg = register_top_k_block_excl_sum<register_top_k_threads>(ng, warp_sums, total);
    __syncthreads();
    int be = register_top_k_block_excl_sum<register_top_k_threads>(ne, warp_sums, dummy_ne);
#pragma unroll
    for (int j = 0; j < items; ++j) {
        const int i = j * register_top_k_threads + t;
        if (i >= n) { continue; }
        int pos = -1;
        if (keys[j] > final_pre) { pos = bg++; }
        else if (keys[j] == final_pre) { pos = total + be++; }
        if (pos >= 0 && pos < k) { dst[(size_t) row * k + pos] = i; }
    }
}

// 256-thread (8-warp, 8KB SMEM) coalesced register radix top-k select (n<=4096) with -INFINITY fast-path.
template <int items>
static __global__ __launch_bounds__(256)
void register_top_k_select_256(const float * __restrict__ values, int * __restrict__ dst, int n, int k) {
    constexpr uint32_t k_neg_inf = 0x007fffffU;
    const int t   = threadIdx.x;
    const int row = blockIdx.x;
    if (k >= n) {
#pragma unroll
        for (int j = 0; j < items; ++j) {
            const int idx = j * 256 + t;
            if (idx < n) {
                dst[(size_t) row * k + idx] = idx;
            }
        }
        return;
    }

    __shared__ unsigned hist[8][256];
    __shared__ int warp_sums[8];
    __shared__ uint32_t prefix;
    __shared__ int rank;

    const float * row_vals = values + (size_t) row * n;
    uint32_t keys[items];
    int n_gt_ninf = 0;
    int n_eq_ninf = 0;
#pragma unroll
    for (int j = 0; j < items; ++j) {
        const int idx = j * 256 + t;
        if (idx < n) {
            const uint32_t key = register_top_k_ordered(__float_as_uint(row_vals[idx]));
            keys[j] = key;
            n_gt_ninf += (key > k_neg_inf);
            n_eq_ninf += (key == k_neg_inf);
        } else {
            keys[j] = 0u;
        }
    }

    int total_gt = 0;
    int bg = register_top_k_block_excl_sum<256>(n_gt_ninf, warp_sums, total_gt);
    __syncthreads();
    if (total_gt <= k) {
        int total_eq = 0;
        int be = register_top_k_block_excl_sum<256>(n_eq_ninf, warp_sums, total_eq);
        __syncthreads();
        if (total_gt + total_eq >= k) {
#pragma unroll
            for (int j = 0; j < items; ++j) {
                const int i = j * 256 + t;
                if (i >= n) continue;
                int pos = -1;
                if (keys[j] > k_neg_inf) pos = bg++;
                else if (keys[j] == k_neg_inf) pos = total_gt + be++;
                if (pos >= 0 && pos < k) dst[(size_t) row * k + pos] = i;
            }
            return;
        }
    }

    const bool skip_ninf = (total_gt > k);
    if (t == 0) {
        prefix = 0u;
        rank   = k;
    }
    __syncthreads();

    const int warp = t >> 5;
    uint32_t mask = 0u;
    for (int shift = 24; shift >= 0; shift -= 8) {
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            hist[w][t] = 0u;
        }
        __syncthreads();
        const uint32_t pre = prefix;
#pragma unroll
        for (int j = 0; j < items; ++j) {
            const int i = j * 256 + t;
            if (i < n && (!skip_ninf || keys[j] > k_neg_inf) && (keys[j] & mask) == pre) {
                atomicAdd(&hist[warp][(keys[j] >> shift) & 255u], 1u);
            }
        }
        __syncthreads();
        int count = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            count += (int) hist[w][255 - t];
        }
        const int need = rank;
        int dummy_total = 0;
        const int above = register_top_k_block_excl_sum<256>(count, warp_sums, dummy_total);
        if (above < need && above + count >= need) {
            prefix = pre | (uint32_t(255 - t) << shift);
            rank   = need - above;
        }
        mask |= 0xffu << shift;
        __syncthreads();
    }

    int ng = 0, ne = 0;
    const uint32_t final_pre = prefix;
#pragma unroll
    for (int j = 0; j < items; ++j) {
        const int i = j * 256 + t;
        if (i < n) {
            ng += (keys[j] > final_pre);
            ne += (keys[j] == final_pre);
        }
    }
    int total = 0, dummy_ne = 0;
    bg = register_top_k_block_excl_sum<256>(ng, warp_sums, total);
    __syncthreads();
    int be = register_top_k_block_excl_sum<256>(ne, warp_sums, dummy_ne);
#pragma unroll
    for (int j = 0; j < items; ++j) {
        const int i = j * 256 + t;
        if (i >= n) continue;
        int pos = -1;
        if (keys[j] > final_pre) pos = bg++;
        else if (keys[j] == final_pre) pos = total + be++;
        if (pos >= 0 && pos < k) dst[(size_t) row * k + pos] = i;
    }
}

// Sparse active-tile top-k select consuming live 64-pool tiles built by lightning_indexer_kernel_tile_sparse.
static __global__ __launch_bounds__(256)
void register_top_k_select_sparse(
        const float * __restrict__ values,
        int * __restrict__ dst,
        int n, int k,
        const int32_t * __restrict__ live_tile_ids,
        const int32_t * __restrict__ live_tile_cnt,
        int64_t n_tiles_stride,
        int64_t m_repeat) {
    constexpr uint32_t k_neg_inf   = 0x007fffffU;
    constexpr int      COMPACT_MAX = 2048;

    __shared__ uint32_t s_keys[COMPACT_MAX];
    __shared__ int32_t  s_idxs[COMPACT_MAX];
    __shared__ unsigned hist[8][256];
    __shared__ int      warp_sums[8];
    __shared__ uint32_t prefix;
    __shared__ int      rank;

    const int t    = threadIdx.x;
    const int warp = t >> 5;
    const int row  = blockIdx.x;
    const int s    = (int) (row / m_repeat);

    const float   * __restrict__ row_vals = values + (size_t) row * n;
    const int32_t * __restrict__ my_tiles = live_tile_ids + (size_t) s * n_tiles_stride;
    const int n_live_tiles = live_tile_cnt[s];
    const int total_cand   = n_live_tiles << 6;

    // Pass 1: Compact strictly finite entries (> -INFINITY) into SMEM in strictly increasing col order.
    int n_gt = 0;
    for (int base = 0; base < total_cand; base += 256) {
        const int ci = base + t;
        int col = n;
        uint32_t key = 0u;
        int is_gt = 0;
        if (ci < total_cand) {
            col = (my_tiles[ci >> 6] << 6) + (ci & 63);
            if (col < n) {
                key   = register_top_k_ordered(__float_as_uint(row_vals[col]));
                is_gt = (key > k_neg_inf) ? 1 : 0;
            }
        }
        int chunk_gt = 0;
        const int pos_in_chunk = register_top_k_block_excl_sum<256>(is_gt, warp_sums, chunk_gt);
        if (is_gt) {
            const int dst_p = n_gt + pos_in_chunk;
            if (dst_p < COMPACT_MAX) {
                s_keys[dst_p] = key;
                s_idxs[dst_p] = col;
            }
        }
        n_gt += chunk_gt;
        __syncthreads();
    }

    int * __restrict__ dst_row = dst + (size_t) row * k;

    // Fast Path 1: All live pools fit in top-k -> emit directly, pad unused slots with -1.
    if (n_gt <= k && n_gt <= COMPACT_MAX) {
        for (int p = t; p < k; p += 256) {
            dst_row[p] = (p < n_gt) ? s_idxs[p] : -1;
        }
        return;
    }

    if (!t) {
        prefix = 0u;
        rank   = k;
    }
    uint32_t mask = 0u;
    __syncthreads();

    // Fast Path 2: All live pools fit in SMEM (<= 2048 pools) -> 100%-SMEM 4-pass MSB radix select.
    if (n_gt <= COMPACT_MAX) {
        for (int shift = 24; shift >= 0; shift -= 8) {
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                hist[w][t] = 0u;
            }
            __syncthreads();
            const uint32_t pre = prefix;
            for (int j = t; j < n_gt; j += 256) {
                const uint32_t kv = s_keys[j];
                if ((kv & mask) == pre) {
                    atomicAdd(&hist[warp][(kv >> shift) & 255u], 1u);
                }
            }
            __syncthreads();
            int count = 0;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                count += (int) hist[w][255 - t];
            }
            const int need = rank;
            int dummy_total = 0;
            const int above = register_top_k_block_excl_sum<256>(count, warp_sums, dummy_total);
            if (above < need && above + count >= need) {
                prefix = pre | (uint32_t(255 - t) << shift);
                rank   = need - above;
            }
            mask |= 0xffu << shift;
            __syncthreads();
        }

        const uint32_t final_pre = prefix;
        int my_ng = 0;
        for (int j = t; j < n_gt; j += 256) {
            my_ng += (s_keys[j] > final_pre) ? 1 : 0;
        }
        int total_gt = 0;
        (void) register_top_k_block_excl_sum<256>(my_ng, warp_sums, total_gt);
        __syncthreads();

        int run_gt = 0;
        int run_eq = 0;
        for (int base = 0; base < n_gt; base += 256) {
            const int j    = base + t;
            const int is_g = (j < n_gt && s_keys[j] >  final_pre) ? 1 : 0;
            const int is_e = (j < n_gt && s_keys[j] == final_pre) ? 1 : 0;
            int cg = 0, ce = 0;
            const int pg = register_top_k_block_excl_sum<256>(is_g, warp_sums, cg);
            __syncthreads();
            const int pe = register_top_k_block_excl_sum<256>(is_e, warp_sums, ce);
            int pos = -1;
            if (is_g)      { pos = run_gt + pg; }
            else if (is_e) { pos = total_gt + run_eq + pe; }
            if (pos >= 0 && pos < k) {
                dst_row[pos] = s_idxs[j];
            }
            run_gt += cg;
            run_eq += ce;
            __syncthreads();
        }
        return;
    }

    // Fallback Path 3: > 2048 live pools -> live-tile streaming radix select (0 stack).
    for (int shift = 24; shift >= 0; shift -= 8) {
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            hist[w][t] = 0u;
        }
        __syncthreads();
        const uint32_t pre = prefix;
        for (int ci = t; ci < total_cand; ci += 256) {
            const int col = (my_tiles[ci >> 6] << 6) + (ci & 63);
            if (col < n) {
                const uint32_t kv = register_top_k_ordered(__float_as_uint(row_vals[col]));
                if (kv > k_neg_inf && (kv & mask) == pre) {
                    atomicAdd(&hist[warp][(kv >> shift) & 255u], 1u);
                }
            }
        }
        __syncthreads();
        int count = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            count += (int) hist[w][255 - t];
        }
        const int need = rank;
        int dummy_total = 0;
        const int above = register_top_k_block_excl_sum<256>(count, warp_sums, dummy_total);
        if (above < need && above + count >= need) {
            prefix = pre | (uint32_t(255 - t) << shift);
            rank   = need - above;
        }
        mask |= 0xffu << shift;
        __syncthreads();
    }

    const uint32_t final_pre = prefix;
    int my_ng = 0;
    for (int ci = t; ci < total_cand; ci += 256) {
        const int col = (my_tiles[ci >> 6] << 6) + (ci & 63);
        if (col < n) {
            const uint32_t kv = register_top_k_ordered(__float_as_uint(row_vals[col]));
            my_ng += (kv > final_pre) ? 1 : 0;
        }
    }
    int total_gt = 0;
    (void) register_top_k_block_excl_sum<256>(my_ng, warp_sums, total_gt);
    __syncthreads();

    int run_gt = 0;
    int run_eq = 0;
    for (int base = 0; base < total_cand; base += 256) {
        const int ci = base + t;
        int col = n;
        int is_g = 0, is_e = 0;
        if (ci < total_cand) {
            col = (my_tiles[ci >> 6] << 6) + (ci & 63);
            if (col < n) {
                const uint32_t kv = register_top_k_ordered(__float_as_uint(row_vals[col]));
                if (kv > k_neg_inf) {
                    is_g = (kv >  final_pre) ? 1 : 0;
                    is_e = (kv == final_pre) ? 1 : 0;
                }
            }
        }
        int cg = 0, ce = 0;
        const int pg = register_top_k_block_excl_sum<256>(is_g, warp_sums, cg);
        __syncthreads();
        const int pe = register_top_k_block_excl_sum<256>(is_e, warp_sums, ce);
        int pos = -1;
        if (is_g)      { pos = run_gt + pg; }
        else if (is_e) { pos = total_gt + run_eq + pe; }
        if (pos >= 0 && pos < k) {
            dst_row[pos] = col;
        }
        run_gt += cg;
        run_eq += ce;
        __syncthreads();
    }
}

static bool register_top_k_256_enabled() {
    static const bool enabled = []() {
        const char * e = std::getenv("GGML_CUDA_NO_TOPK_256");
        return !(e != nullptr && std::atoi(e) != 0);
    }();
    return enabled;
}

static void register_top_k_launch(const float * values,int * dst,int n,int rows,int k,cudaStream_t stream) {
    if (register_top_k_256_enabled() && n <= 4096) {
        if      (n <=  256) register_top_k_select_256< 1><<<rows, 256, 0, stream>>>(values, dst, n, k);
        else if (n <=  512) register_top_k_select_256< 2><<<rows, 256, 0, stream>>>(values, dst, n, k);
        else if (n <= 1024) register_top_k_select_256< 4><<<rows, 256, 0, stream>>>(values, dst, n, k);
        else if (n <= 2048) register_top_k_select_256< 8><<<rows, 256, 0, stream>>>(values, dst, n, k);
        else                register_top_k_select_256<16><<<rows, 256, 0, stream>>>(values, dst, n, k);
        return;
    }
    if(n<=8192)register_top_k_select<8><<<rows,register_top_k_threads,0,stream>>>(values,dst,n,k);
    else if(n<=16384)register_top_k_select<16><<<rows,register_top_k_threads,0,stream>>>(values,dst,n,k);
    else if(n<=32768)register_top_k_select<32><<<rows,register_top_k_threads,0,stream>>>(values,dst,n,k);
    else if(n<=40960)register_top_k_select<40><<<rows,register_top_k_threads,0,stream>>>(values,dst,n,k);
    else GGML_ABORT("register top-k shape exceeds dispatch bound");
}

// One block per row: from four rows up this beats a DeviceTopK launch chain per row (25x on
// 4352-row prefill), while a lone decode row leaves the device idle and stays on DeviceTopK.
// Without a race-free DeviceTopK (CCCL < 3.4.3) the fallback is a full segmented argsort, which loses at any row count.
static bool register_top_k_wins(int64_t columns, int64_t rows, int64_t k) {
#ifdef CUB_TOP_K_AVAILABLE
    const int64_t min_rows = 4;
#else
    const int64_t min_rows = 1;
#endif
    const int64_t min_cols = register_top_k_256_enabled() ? 1 : 1025;
    return columns >= min_cols && columns <= 40960 && rows >= min_rows && rows <= 8192 && k >= 1 && k <= 4096 && k <= columns;
}

} // namespace
#endif

static constexpr int stable_top_k_chunk = 4096;

static __global__ void stable_top_k_collect_ties(
        const float * src,
        const int * dst,
        int * tie_ids,
        int * tie_counts,
        int ncols,
        int k,
        int n_chunks) {
    const int work = blockIdx.x;
    const int row = work / n_chunks;
    const int chunk = work - row * n_chunks;
    const float * row_src = src + row * ncols;
    const int * row_dst = dst + row * k;
    const int lane = threadIdx.x;

    float threshold = FLT_MAX;
    if (lane == 0) {
        for (int i = 0; i < k; ++i) {
            threshold = min(threshold, row_src[row_dst[i]]);
        }
    }
    threshold = __shfl_sync(0xffffffffULL, threshold, 0);

    const int begin = chunk * stable_top_k_chunk;
    const int end = min(begin + stable_top_k_chunk, ncols);
    int stored = 0;
    int * out = tie_ids + (size_t) work * k;
    for (int base = begin; base < end; base += warpSize) {
        const int id = base + lane;
        const unsigned long long mask = __ballot_sync(0xffffffffULL,
                id < end && row_src[id] == threshold);
        const int n_match = __popcll(mask);
        const int rank = __popcll(mask & ((1ULL << lane) - 1ULL));
        if ((mask & (1ULL << lane)) && stored + rank < k) {
            out[stored + rank] = id;
        }
        stored += n_match;
    }
    if (lane == 0) {
        tie_counts[work] = min(stored, k);
    }
}

static __global__ void stable_top_k_finalize(
        const float * src,
        int * dst,
        const int * tie_ids,
        const int * tie_counts,
        int ncols,
        int k,
        int n_chunks) {
    const int row = blockIdx.x;
    const float * row_src = src + row * ncols;
    int * row_dst = dst + row * k;
    __shared__ int ids[64];

    if (threadIdx.x == 0) {
        float threshold = FLT_MAX;
        for (int i = 0; i < k; ++i) {
            threshold = min(threshold, row_src[row_dst[i]]);
        }

        int n_ids = 0;
        for (int i = 0; i < k; ++i) {
            const int id = row_dst[i];
            if (row_src[id] > threshold) {
                ids[n_ids++] = id;
            }
        }
        for (int chunk = 0; chunk < n_chunks && n_ids < k; ++chunk) {
            const int work = row * n_chunks + chunk;
            const int n_ties = tie_counts[work];
            const int * chunk_ids = tie_ids + (size_t) work * k;
            for (int i = 0; i < n_ties && n_ids < k; ++i) {
                ids[n_ids++] = chunk_ids[i];
            }
        }

        for (int i = 1; i < k; ++i) {
            const int id = ids[i];
            const float value = row_src[id];
            int j = i - 1;
            while (j >= 0) {
                const int prev_id = ids[j];
                const float prev = row_src[prev_id];
                if (prev > value || (prev == value && prev_id < id)) {
                    break;
                }
                ids[j + 1] = prev_id;
                --j;
            }
            ids[j + 1] = id;
        }
        for (int i = 0; i < k; ++i) {
            row_dst[i] = ids[i];
        }
    }
}

#ifdef CUB_TOP_K_AVAILABLE

static void top_k_cub(ggml_cuda_pool & pool,
                      const float *    src,
                      int *            dst,
                      const int        ncols,
                      const int        k,
                      cudaStream_t     stream) {
    auto requirements = cuda::execution::require(cuda::execution::determinism::not_guaranteed,
                                                 cuda::execution::output_ordering::unsorted);
    auto stream_env   = cuda::stream_ref{ stream };
    auto env          = cuda::std::execution::env{ stream_env, requirements };

    auto indexes_in = cuda::make_counting_iterator(0);
    size_t temp_storage_bytes = 0;
    CUDA_CHECK(DeviceTopK::MaxPairs(nullptr, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst, ncols,
                         k, env));

    ggml_cuda_pool_alloc<uint8_t> temp_storage_alloc(pool, temp_storage_bytes);
    void *                        d_temp_storage = temp_storage_alloc.get();

    CUDA_CHECK(DeviceTopK::MaxPairs(d_temp_storage, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst,
                         ncols, k, env));
}

#elif defined(GGML_CUDA_USE_CUB)  // CUB_TOP_K_AVAILABLE

static int next_power_of_2(int x) {
    int n = 1;
    while (n < x) {
        n *= 2;
    }
    return n;
}

#endif                            // CUB_TOP_K_AVAILABLE

#if defined(CUB_TOP_K_AVAILABLE) || (!defined(GGML_CUDA_USE_CUB) && defined(GGML_USE_HIP))

static __device__ __forceinline__ uint32_t top_k_float_to_ordered(float value) {
    const uint32_t bits = __float_as_uint(value);
    const uint32_t mask = (uint32_t) (-(int32_t) (bits >> 31)) | 0x80000000U;
    return bits ^ mask;
}

struct top_k_radix_state {
    uint32_t prefix;
    uint32_t prefix_mask;
    int rank;
    int greater_count;
    int equal_count;
};

static __global__ void top_k_radix_init(top_k_radix_state * states, int nrows, int k) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < nrows) {
        states[row] = {0, 0, k, 0, 0};
    }
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_histogram(
        const float * __restrict__ src,
        const top_k_radix_state * __restrict__ states,
        int * __restrict__ block_histograms,
        int ncols,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int tid = threadIdx.x;
    const float * row_src = src + (size_t) row * ncols;
    __shared__ int histogram[NBINS];

    histogram[tid] = 0;
    __syncthreads();

    const top_k_radix_state state = states[row];
    for (int col = row_block * BLOCK_SIZE + tid;
         col < ncols;
         col += blocks_per_row * BLOCK_SIZE) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if ((key & state.prefix_mask) == state.prefix) {
            atomicAdd(&histogram[(key >> shift) & (NBINS - 1)], 1);
        }
    }
    __syncthreads();

    const size_t histogram_offset =
        ((size_t) row * blocks_per_row + row_block) * NBINS;
    block_histograms[histogram_offset + tid] = histogram[tid];
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_select(
        const int * __restrict__ block_histograms,
        top_k_radix_state * __restrict__ states,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ int histogram[NBINS];

    int count = 0;
    for (int row_block = 0; row_block < blocks_per_row; ++row_block) {
        const size_t offset = ((size_t) row * blocks_per_row + row_block) * NBINS;
        count += block_histograms[offset + tid];
    }
    histogram[tid] = count;
    __syncthreads();

    if (tid == 0) {
        top_k_radix_state state = states[row];
        int bin = NBINS - 1;
        while (bin > 0 && histogram[bin] < state.rank) {
            state.rank -= histogram[bin--];
        }
        state.prefix |= (uint32_t) bin << shift;
        state.prefix_mask |= (uint32_t) (NBINS - 1) << shift;
        states[row] = state;
    }
}

static __global__ void top_k_radix_reset_counters(top_k_radix_state * states, int nrows) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < nrows) {
        states[row].greater_count = 0;
        states[row].equal_count = 0;
    }
}

template<int BLOCK_SIZE>
static __global__ void top_k_radix_gather(
        const float * __restrict__ src,
        int * __restrict__ dst,
        top_k_radix_state * __restrict__ states,
        int ncols,
        int k,
        int blocks_per_row) {
    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int tid = threadIdx.x;
    const float * row_src = src + (size_t) row * ncols;
    int * row_dst = dst + (size_t) row * k;
    top_k_radix_state * state = &states[row];

    for (int col = row_block * BLOCK_SIZE + tid;
         col < ncols;
         col += blocks_per_row * BLOCK_SIZE) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if (key > state->prefix) {
            const int pos = atomicAdd(&state->greater_count, 1);
            row_dst[pos] = col;
        } else if (key == state->prefix) {
            const int pos = atomicAdd(&state->equal_count, 1);
            if (pos < state->rank) {
                row_dst[k - state->rank + pos] = col;
            }
        }
    }
}

static void top_k_radix_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int nrows, int k, cudaStream_t stream) {
    constexpr int BLOCK_SIZE = 256;
    constexpr int RADIX_BITS = 8;
    constexpr int NBINS = 1 << RADIX_BITS;
    const int blocks_per_row = std::min((ncols + 1023) / 1024, 64);

    ggml_cuda_pool_alloc<top_k_radix_state> states_alloc(pool, nrows);
    ggml_cuda_pool_alloc<int> histograms_alloc(pool, (size_t) nrows * blocks_per_row * NBINS);
    top_k_radix_state * states = states_alloc.get();
    int * histograms = histograms_alloc.get();

    top_k_radix_init<<<(nrows + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0, stream>>>(states, nrows, k);

    const dim3 row_grid(blocks_per_row * nrows);
    for (int shift = 32 - RADIX_BITS; shift >= 0; shift -= RADIX_BITS) {
        top_k_radix_histogram<BLOCK_SIZE, RADIX_BITS>
            <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                src, states, histograms, ncols, blocks_per_row, shift);
        top_k_radix_select<BLOCK_SIZE, RADIX_BITS>
            <<<nrows, BLOCK_SIZE, 0, stream>>>(histograms, states, blocks_per_row, shift);
    }

    top_k_radix_reset_counters
        <<<(nrows + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0, stream>>>(states, nrows);
    top_k_radix_gather<BLOCK_SIZE>
        <<<row_grid, BLOCK_SIZE, 0, stream>>>(
            src, dst, states, ncols, k, blocks_per_row);
}

#endif // Batched radix selection: CUDA with DeviceTopK, or HIP without CUB.

#if defined(GGML_USE_HIP)
// hipMemcpy2DAsync can reject valid VMM-backed graph suballocations. Pack the
// selected prefix of each sorted row directly, without changing its ordering.
static __global__ void top_k_copy_indices(const int * src, int * dst, int64_t ncols, int64_t k, int64_t count) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        dst[i] = src[(i / k) * ncols + i % k];
    }
}
#endif

void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0   = dst->src[0];
    const float *       src0_d = (const float *) src0->data;
    int *               dst_d  = (int *) dst->data;
    cudaStream_t        stream = ctx.stream();

    // are these asserts truly necessary?
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(src0));

    const int64_t    ncols = src0->ne[0];
    const int64_t    nrows = ggml_nrows(src0);
    const int64_t    k     = dst->ne[0];
    const bool       stable = ggml_top_k_is_stable(dst);
    ggml_cuda_pool & pool  = ctx.pool();
    GGML_ASSERT(!stable || k <= 64);
#if defined(GGML_CUDA_USE_CUB) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    // When lightning_indexer_kernel_tile_sparse populated per-sequence live-tile metadata
    // for this score buffer, read ONLY the live 64-pool tiles.
    if (!stable) {
        ggml_cuda_idx_sparse_view sv;
        if (ggml_cuda_lookup_idx_sparse_meta(ctx, src0->data, ncols, nrows, sv)) {
            register_top_k_select_sparse<<<(unsigned) nrows, 256, 0, stream>>>(
                src0_d, dst_d, (int) ncols, (int) k,
                sv.live_tile_ids, sv.live_tile_cnt, sv.n_tiles, sv.m_repeat);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }
    // For wide vocabularies with small batch (e.g. 32K..248K DFlash2 draft heads, nrows<=16),
    // multi-CTA block_top_k fills all SMs (~7 us) vs single-CTA-per-row register_top_k (~55 us).
    if (ncols >= 16384 && nrows <= 16 && k <= 32 && block_top_k_wins(ncols, nrows, k)) {
        block_top_k_launch(pool, src0_d, dst_d, (int) ncols, (int) nrows, (int) k, stream);
        return;
    }
    if (!stable && register_top_k_wins(ncols, nrows, k)) {
        register_top_k_launch(src0_d, dst_d, ncols, nrows, k, stream);
        return;
    }
    if (block_top_k_wins(ncols, nrows, k)) {
        block_top_k_launch(pool, src0_d, dst_d, (int) ncols, (int) nrows, (int) k, stream);
        return;
    }
#endif
#ifdef CUB_TOP_K_AVAILABLE
    // TODO: Switch to `DeviceSegmentedTopK` for multi-row TopK once implemented
    // https://github.com/NVIDIA/cccl/issues/6391
    // TODO: investigate if there exists a point where parallelized argsort is faster than sequential top-k
    // SM86 speculative batches amortize radix passes across rows. Bound their
    // per-row workspace; keep DeviceTopK for tiny batches and bulk prefill.
    if (ggml_cuda_info().devices[ctx.device].cc == 860 && nrows >= 7 && nrows <= 32 && ncols >= 65536 && k <= 64) {
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
    } else {
        for (int i = 0; i < nrows; i++) {
            top_k_cub(pool, src0_d + i * ncols, dst_d + i * k, ncols, k, stream);
        }
    }
#elif defined(GGML_CUDA_USE_CUB)  // CUB_TOP_K_AVAILABLE
    // Fall back to argsort + copy
    const int    ncols_pad      = next_power_of_2(ncols);
    const size_t shared_mem     = ncols_pad * sizeof(int);
    const size_t max_shared_mem = ggml_cuda_info().devices[ggml_cuda_get_device()].smpb;
    const bool   use_bitonic    = shared_mem <= max_shared_mem && ncols <= 1024;
    const int    chunk_nrows    = argsort_f32_i32_cuda_cub_chunk_nrows(src0->nb[1], nrows);

    ggml_cuda_pool_alloc<int> temp_dst_alloc(pool, ncols * chunk_nrows);
    int *                     tmp_dst = temp_dst_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        int iter_nrows = std::min((int64_t) chunk_nrows, nrows - i);

        if (use_bitonic) {
            argsort_f32_i32_cuda_bitonic(src0_d, tmp_dst, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
        } else {
            argsort_f32_i32_cuda_cub(pool, src0_d, tmp_dst, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
        }
        CUDA_CHECK(cudaMemcpy2DAsync(dst_d, k * sizeof(int), tmp_dst, ncols * sizeof(int), k * sizeof(int), iter_nrows,
                                     cudaMemcpyDeviceToDevice, stream));

        src0_d += ncols * iter_nrows;
        dst_d  += k     * iter_nrows;
    }
#else                             // GGML_CUDA_USE_CUB
#if defined(GGML_USE_HIP)
    if (ncols > 1024) {
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
    } else {
#endif // defined(GGML_USE_HIP)
        ggml_cuda_pool_alloc<int> temp_dst_alloc(pool, ncols * nrows);
        int *                     tmp_dst = temp_dst_alloc.get();
        argsort_f32_i32_cuda_bitonic(src0_d, tmp_dst, ncols, nrows, GGML_SORT_ORDER_DESC, stream);
#if defined(GGML_USE_HIP)
        top_k_copy_indices<<<(k * nrows + 255) / 256, 256, 0, stream>>>(tmp_dst, dst_d, ncols, k, k * nrows);
#else
        CUDA_CHECK(cudaMemcpy2DAsync(dst_d, k * sizeof(int), tmp_dst, ncols * sizeof(int), k * sizeof(int), nrows,
                                     cudaMemcpyDeviceToDevice, stream));
#endif
#if defined(GGML_USE_HIP)
    }
#endif // defined(GGML_USE_HIP)
#endif
    if (stable) {
        const int n_chunks = (ncols + stable_top_k_chunk - 1) / stable_top_k_chunk;
        const size_t n_work = (size_t) nrows * n_chunks;
        ggml_cuda_pool_alloc<int> tie_ids_alloc(pool, n_work * k);
        ggml_cuda_pool_alloc<int> tie_counts_alloc(pool, n_work);
        stable_top_k_collect_ties<<<n_work, WARP_SIZE, 0, stream>>>(
                (const float *) src0->data, (const int *) dst->data,
                tie_ids_alloc.get(), tie_counts_alloc.get(), ncols, k, n_chunks);
        stable_top_k_finalize<<<nrows, 1, 0, stream>>>(
                (const float *) src0->data, (int *) dst->data,
                tie_ids_alloc.get(), tie_counts_alloc.get(), ncols, k, n_chunks);
    }
}
