#include "common.cuh"
#include "mmid.cuh"

#if defined(GGML_CUDA_USE_CUB) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include <cub/cub.cuh>

static __global__ void mm_ids_radix_prepare(
        const int32_t * ids, int32_t * keys, int32_t * slots,
        int pairs, int used, int stride, int experts) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= pairs) {
        return;
    }
    const int expert = ids[(i/used)*stride + i%used];
    keys[i] = expert >= 0 && expert < experts ? expert : experts;
    slots[i] = i;
}

static __global__ void mm_ids_radix_finish(
        const int32_t * keys, const int32_t * slots,
        int32_t * src, int32_t * dst, int32_t * bounds,
        int pairs, int experts, int used, int channels, int source_stride, bool inverse) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i <= experts) {
        int lo = 0, hi = pairs;
        while (lo < hi) {
            const int mid = lo + (hi - lo)/2;
            if (keys[mid] < i) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        bounds[i] = lo;
    }
    if (i < pairs) {
        if (keys[i] < experts) {
            const int slot = slots[i];
            dst[i] = slot;
            if (inverse) {
                src[slot] = i;
            } else {
                src[i] = (slot/used)*source_stride + (slot%used)%channels;
            }
        } else if (!inverse) {
            src[i] = 0;
        }
    }
}
#endif

// To reduce shared memory use, store "it" and "iex_used" with 22/10 bits each.
struct mm_ids_helper_store {
    uint32_t data;

    __device__ mm_ids_helper_store(const uint32_t it, const uint32_t iex_used) {
        data = (it & 0x003FFFFF) | (iex_used << 22);
    }

    __device__ uint32_t it() const {
        return data & 0x003FFFFF;
    }

    __device__ uint32_t iex_used() const {
        return data >> 22;
    }
};
static_assert(sizeof(mm_ids_helper_store) == 4, "unexpected size for mm_ids_helper_store");

// the generic path passes 0, which needs no padding since it never groups lanes by token
template <int n> struct mm_ids_pow2 { static constexpr int value = 2*mm_ids_pow2<(n + 1)/2>::value; };
template <>      struct mm_ids_pow2<1> { static constexpr int value = 1; };
template <>      struct mm_ids_pow2<0> { static constexpr int value = 1; };

// Helper function for mul_mat_id, converts ids to a more convenient format.
// ids_src1 describes how to permute the flattened column indices of src1 in order to get a compact src1 tensor sorted by expert.
// ids_dst describes the same mapping but for the dst tensor.
// The upper and lower bounds for the ith expert in the compact src1 tensor are stored in expert_bounds[i:i+1].
template <int n_expert_used_template>
__launch_bounds__(ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mm_ids_helper(
        const int32_t * __restrict__ ids, int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, int32_t * __restrict__ expert_bounds,
        const int n_tokens, const int n_expert_used_var, const int nchannels_y, const int si1, const int sis1, const bool write_inverse, const bool use_smem) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const int n_expert_used = n_expert_used_template == 0 ? n_expert_used_var : n_expert_used_template;
    const int expert = blockIdx.x;

    extern __shared__ char data_mm_ids_helper[];
    mm_ids_helper_store * store = (mm_ids_helper_store *) data_mm_ids_helper;

    const unsigned long long lane_lt_mask = (1ULL << threadIdx.x) - 1ULL;
    auto warp_ballot = [](bool pred) -> unsigned long long {
#if defined(GGML_USE_HIP)
        return (unsigned long long) __ballot_sync(~0ULL, pred);
#else
        return (unsigned long long) __ballot_sync(0xFFFFFFFFU, pred);
#endif
    };

    int nex_prev   = 0; // Number of columns for experts with a lower index (counting every slot, incl. duplicates).
    int it_compact = 0; // Running index for the compact slice of this expert (counting every slot, incl. duplicates).

    if constexpr (n_expert_used_template == 0) {
        // Generic implementation: count and store every matching (it, iex) slot.
        for (int it = 0; it < n_tokens; ++it) {
            for (int iex0 = 0; iex0 < n_expert_used; iex0 += warp_size) {
                const int iex = iex0 + threadIdx.x;
                int expert_used = iex < n_expert_used ? ids[it*si1 + iex] : INT_MAX;
                if (iex < n_expert_used && (expert_used < 0 || expert_used >= (int) gridDim.x)) {
                    if (write_inverse && expert == 0) {
                        ids_src1[it*n_expert_used + iex] = -1;
                    }
                    expert_used = INT_MAX; // masked / expert-parallel window: routed elsewhere, never matches
                }
                nex_prev += expert_used < expert;
                const bool match = (expert_used == expert);
                const unsigned long long mask = warp_ballot(match);
                if (use_smem && match) {
                    const int rank = __popcll(mask & lane_lt_mask);
                    store[it_compact + rank] = mm_ids_helper_store(it, iex);
                }
                it_compact += __popcll(mask);
            }
        }
    } else {
        // Specialized path: a warp holds a whole number of token slots, padded to a power of 2.
        constexpr int neu_padded = mm_ids_pow2<n_expert_used_template>::value;
        static_assert(neu_padded <= warp_size && warp_size % neu_padded == 0, "bad n_expert_used");
        for (int it0 = 0; it0 < n_tokens; it0 += warp_size/neu_padded) {
            const int it  = it0 + threadIdx.x / neu_padded;
            const int iex = threadIdx.x % neu_padded;
            const bool valid_slot = (neu_padded == n_expert_used || iex < n_expert_used) && it < n_tokens;
            int expert_used = valid_slot ? ids[it*si1 + iex] : INT_MAX;
            if (valid_slot && (expert_used < 0 || expert_used >= (int) gridDim.x)) {
                if (write_inverse && expert == 0) {
                    ids_src1[it*n_expert_used + iex] = -1;
                }
                expert_used = INT_MAX; // masked / expert-parallel window: routed elsewhere, never matches
            }
            nex_prev += expert_used < expert;
            const bool match = (expert_used == expert);
            const unsigned long long mask = warp_ballot(match);
            if (use_smem && match) {
                const int rank = __popcll(mask & lane_lt_mask);
                store[it_compact + rank] = mm_ids_helper_store(it, iex);
            }
            it_compact += __popcll(mask);
        }
    }
    nex_prev = warp_reduce_sum<warp_size>(nex_prev);
    ggml_cuda_syncwarp();

    if (use_smem) {
        for (int itc = threadIdx.x; itc < it_compact; itc += warp_size) {
            const mm_ids_helper_store store_it = store[itc];
            const int it       = store_it.it();
            const int iex_used = store_it.iex_used();
            ids_dst[nex_prev + itc] = it*n_expert_used + iex_used;
            // ids_src1 holds the forward map, or the inverse map (token slot -> compact row) for quant dedup
            if (write_inverse) {
                ids_src1[it*n_expert_used + iex_used] = nex_prev + itc;
            } else {
                ids_src1[nex_prev + itc] = it*sis1 + iex_used % nchannels_y;
            }
        }
    } else if (it_compact > 0) {
        // Large-batch fallback when n_tokens * n_expert_used * 4 exceeds smpbo: 2nd pass writes directly.
        int it_out = 0;
        if constexpr (n_expert_used_template == 0) {
            for (int it = 0; it < n_tokens; ++it) {
                for (int iex0 = 0; iex0 < n_expert_used; iex0 += warp_size) {
                    const int iex = iex0 + threadIdx.x;
                    int expert_used = iex < n_expert_used ? ids[it*si1 + iex] : INT_MAX;
                    const bool match = (expert_used == expert);
                    const unsigned long long mask = warp_ballot(match);
                    if (match) {
                        const int itc = it_out + __popcll(mask & lane_lt_mask);
                        ids_dst[nex_prev + itc] = it*n_expert_used + iex;
                        if (write_inverse) {
                            ids_src1[it*n_expert_used + iex] = nex_prev + itc;
                        } else {
                            ids_src1[nex_prev + itc] = it*sis1 + iex % nchannels_y;
                        }
                    }
                    it_out += __popcll(mask);
                }
            }
        } else {
            constexpr int neu_padded = mm_ids_pow2<n_expert_used_template>::value;
            for (int it0 = 0; it0 < n_tokens; it0 += warp_size/neu_padded) {
                const int it  = it0 + threadIdx.x / neu_padded;
                const int iex = threadIdx.x % neu_padded;
                int expert_used = (neu_padded == n_expert_used || iex < n_expert_used) && it < n_tokens ?
                    ids[it*si1 + iex] : INT_MAX;
                const bool match = (expert_used == expert);
                const unsigned long long mask = warp_ballot(match);
                if (match) {
                    const int itc = it_out + __popcll(mask & lane_lt_mask);
                    ids_dst[nex_prev + itc] = it*n_expert_used + iex;
                    if (write_inverse) {
                        ids_src1[it*n_expert_used + iex] = nex_prev + itc;
                    } else {
                        ids_src1[nex_prev + itc] = it*sis1 + iex % nchannels_y;
                    }
                }
                it_out += __popcll(mask);
            }
        }
    }

    if (threadIdx.x != 0) {
        return;
    }

    expert_bounds[expert] = nex_prev;

    if (expert < static_cast<int>(gridDim.x) - 1) {
        return;
    }

    expert_bounds[gridDim.x] = nex_prev + it_compact;
}

template <int n_expert_used_template>
static void launch_mm_ids_helper(
        const int32_t * __restrict__ ids, int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, int32_t * __restrict__ expert_bounds,
        const int n_experts, const int n_tokens, const int n_expert_used_var, const int nchannels_y, const int si1, const int sis1, const bool write_inverse, cudaStream_t stream) {
    GGML_ASSERT(n_tokens          < (1 << 22) && "too few bits in mm_ids_helper_store");
    GGML_ASSERT(n_expert_used_var < (1 << 10) && "too few bits in mm_ids_helper_store");

    const int id = ggml_cuda_get_device();
    const int warp_size = ggml_cuda_info().devices[id].warp_size;
    const size_t smpbo = ggml_cuda_info().devices[id].smpbo;
    CUDA_SET_SHARED_MEMORY_LIMIT(mm_ids_helper<n_expert_used_template>, smpbo);

    const dim3 num_blocks(n_experts, 1, 1);
    const dim3 block_size(warp_size, 1, 1);
    const size_t max_store_bytes = size_t(n_tokens) * size_t(n_expert_used_var) * sizeof(mm_ids_helper_store);
    const bool use_smem = max_store_bytes <= smpbo;
    const size_t nbytes_shared = use_smem ? max_store_bytes : 0;
    // When write_inverse is true, mm_ids_helper writes every slot directly (-1 for masked/OOB slots in block 0),
    // avoiding a cudaMemsetAsync stall before every MoE layer. For the forward map, zero the unused tail so
    // activation quantizers that walk all n_tokens*n_expert_used rows gather a valid row.
    if (!write_inverse) {
        CUDA_CHECK(cudaMemsetAsync(ids_src1, 0, (size_t) n_tokens*n_expert_used_var*sizeof(int32_t), stream));
    }
    mm_ids_helper<n_expert_used_template><<<num_blocks, block_size, nbytes_shared, stream>>>(
        ids, ids_src1, ids_dst, expert_bounds, n_tokens, n_expert_used_var, nchannels_y, si1, sis1, write_inverse, use_smem);
}

void ggml_cuda_launch_mm_ids_helper(
        const int32_t * __restrict__ ids, int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, int32_t * __restrict__ expert_bounds,
        const int n_experts, const int n_tokens, const int n_expert_used, const int nchannels_y, const int si1, const int sis1, const bool write_inverse, cudaStream_t stream) {
    switch (n_expert_used) {
        case  2:
            launch_mm_ids_helper< 2>(ids, ids_src1, ids_dst, expert_bounds, n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, write_inverse, stream);
            break;
        case  4:
            launch_mm_ids_helper< 4>(ids, ids_src1, ids_dst, expert_bounds, n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, write_inverse, stream);
            break;
        case  6:
            launch_mm_ids_helper< 6>(ids, ids_src1, ids_dst, expert_bounds, n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, write_inverse, stream);
            break;
        case  8:
            launch_mm_ids_helper< 8>(ids, ids_src1, ids_dst, expert_bounds, n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, write_inverse, stream);
            break;
        case 10:
            launch_mm_ids_helper<10>(ids, ids_src1, ids_dst, expert_bounds, n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, write_inverse, stream);
            break;
        case 16:
            launch_mm_ids_helper<16>(ids, ids_src1, ids_dst, expert_bounds, n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, write_inverse, stream);
            break;
        case 32:
            launch_mm_ids_helper<32>(ids, ids_src1, ids_dst, expert_bounds, n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, write_inverse, stream);
            break;
        default:
            launch_mm_ids_helper< 0>(ids, ids_src1, ids_dst, expert_bounds, n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, write_inverse, stream);
            break;
    }
}

static __global__ void mm_ids_hist_blocks(
        const int32_t * __restrict__ ids,
        int32_t * __restrict__ block_counts,
        const int pairs,
        const int n_experts,
        const int n_expert_used,
        const int si1) {
    extern __shared__ int32_t s_cnt[];
    const int tid = threadIdx.x;
    for (int e = tid; e < n_experts; e += blockDim.x) {
        s_cnt[e] = 0;
    }
    __syncthreads();

    const int nblocks = gridDim.x;
    const int chunk   = (pairs + nblocks - 1) / nblocks;
    const int start   = blockIdx.x * chunk;
    const int stop    = min(pairs, start + chunk);

    for (int idx = start + tid; idx < stop; idx += blockDim.x) {
        const int it  = idx / n_expert_used;
        const int iex = idx % n_expert_used;
        const int e   = ids[it * si1 + iex];
        if (e >= 0 && e < n_experts) {
            atomicAdd(&s_cnt[e], 1);
        }
    }
    __syncthreads();

    int32_t * dst = block_counts + blockIdx.x * n_experts;
    for (int e = tid; e < n_experts; e += blockDim.x) {
        dst[e] = s_cnt[e];
    }
}

static __global__ void mm_ids_prefix_blocks(
        int32_t * __restrict__ block_counts,
        int32_t * __restrict__ expert_bounds,
        const int nblocks,
        const int n_experts) {
    extern __shared__ int32_t s_tot[];
    const int tid = threadIdx.x;

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    // Register-buffered single-read / single-write prefix pass for nblocks <= 16, n_experts <= 256.
    if (nblocks <= 16 && n_experts <= 256 && blockDim.x == 256) {
        int32_t local_off[16];
        int32_t sum = 0;
        if (tid < n_experts) {
            for (int b = 0; b < nblocks; ++b) {
                local_off[b] = sum;
                sum += block_counts[b * n_experts + tid];
            }
        }
        const int lane = tid & 31;
        const int warp = tid >> 5;
        int32_t v = sum;
        const int32_t orig = sum;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int32_t up = __shfl_up_sync(0xffffffff, v, off);
            if (lane >= off) {
                v += up;
            }
        }
        __shared__ int32_t s_warp[8];
        if (lane == 31) {
            s_warp[warp] = v;
        }
        __syncthreads();
        int32_t warp_off = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < warp) {
                warp_off += s_warp[w];
            }
        }
        const int32_t base = v - orig + warp_off;
        if (tid < n_experts) {
            expert_bounds[tid] = base;
            for (int b = 0; b < nblocks; ++b) {
                block_counts[b * n_experts + tid] = base + local_off[b];
            }
        }
        if (tid == n_experts - 1) {
            expert_bounds[n_experts] = v + warp_off;
        }
        return;
    }
#endif

    for (int e = tid; e < n_experts; e += blockDim.x) {
        int32_t sum = 0;
        for (int b = 0; b < nblocks; ++b) {
            const int32_t c = block_counts[b * n_experts + e];
            block_counts[b * n_experts + e] = sum;
            sum += c;
        }
        s_tot[e] = sum;
    }
    __syncthreads();

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (n_experts <= 256 && blockDim.x == 256) {
        const int lane = tid & 31;
        const int warp = tid >> 5;
        int32_t v = tid < n_experts ? s_tot[tid] : 0;
        const int32_t orig = v;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int32_t up = __shfl_up_sync(0xffffffff, v, off);
            if (lane >= off) {
                v += up;
            }
        }
        __shared__ int32_t s_warp[8];
        if (lane == 31) {
            s_warp[warp] = v;
        }
        __syncthreads();
        int32_t warp_off = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < warp) {
                warp_off += s_warp[w];
            }
        }
        if (tid < n_experts) {
            expert_bounds[tid] = v - orig + warp_off;
        }
        if (tid == n_experts - 1) {
            expert_bounds[n_experts] = v + warp_off;
        }
    } else
#endif
    if (tid == 0) {
        int32_t running = 0;
        for (int e = 0; e < n_experts; ++e) {
            expert_bounds[e] = running;
            running += s_tot[e];
        }
        expert_bounds[n_experts] = running;
    }
    __syncthreads();

    for (int e = tid; e < n_experts; e += blockDim.x) {
        const int32_t base = expert_bounds[e];
        for (int b = 0; b < nblocks; ++b) {
            block_counts[b * n_experts + e] += base;
        }
    }
}

static __global__ void mm_ids_scatter_blocks(
        const int32_t * __restrict__ ids,
        const int32_t * __restrict__ block_offsets,
        const int32_t * __restrict__ expert_bounds,
        int32_t * __restrict__ ids_src1,
        int32_t * __restrict__ ids_dst,
        const int pairs,
        const int n_experts,
        const int n_expert_used,
        const int nchannels_y,
        const int si1,
        const int sis1,
        const bool write_inverse) {
    extern __shared__ int32_t s_off[];
    const int tid = threadIdx.x;
    const int32_t * src_off = block_offsets + blockIdx.x * n_experts;
    for (int e = tid; e < n_experts; e += blockDim.x) {
        s_off[e] = src_off[e];
    }
    __syncthreads();

    const int nblocks = gridDim.x;
    const int chunk   = (pairs + nblocks - 1) / nblocks;
    const int start   = blockIdx.x * chunk;
    const int stop    = min(pairs, start + chunk);

    for (int idx = start + tid; idx < stop; idx += blockDim.x) {
        const int it  = idx / n_expert_used;
        const int iex = idx % n_expert_used;
        const int e   = ids[it * si1 + iex];
        if (e >= 0 && e < n_experts) {
            const int32_t pos = atomicAdd(&s_off[e], 1);
            ids_dst[pos] = idx;
            if (write_inverse) {
                ids_src1[idx] = pos;
            } else {
                ids_src1[pos] = it * sis1 + iex % nchannels_y;
            }
        } else if (write_inverse) {
            ids_src1[idx] = -1;
        }
    }

    if (!write_inverse) {
        const int32_t valid_total = expert_bounds[n_experts];
        for (int idx = valid_total + blockIdx.x * blockDim.x + tid; idx < pairs; idx += gridDim.x * blockDim.x) {
            ids_src1[idx] = 0;
        }
    }
}

void ggml_cuda_launch_mm_ids_helper(
        ggml_cuda_pool & pool,
        const int32_t * ids, int32_t * ids_src1, int32_t * ids_dst, int32_t * expert_bounds,
        int n_experts, int n_tokens, int n_expert_used, int nchannels_y, int si1, int sis1, bool write_inverse, cudaStream_t stream) {
    const int pairs = n_tokens * n_expert_used;
    if (n_experts >= 32 && n_experts <= 1024 && pairs >= 1024) {
        const int nblocks = std::min(16, (pairs + 1023) / 1024);
        const size_t smem = size_t(n_experts) * sizeof(int32_t);
        ggml_cuda_pool_alloc<int32_t> block_counts(pool, size_t(nblocks) * size_t(n_experts));
        mm_ids_hist_blocks<<<nblocks, 256, smem, stream>>>(
            ids, block_counts.get(), pairs, n_experts, n_expert_used, si1);
        mm_ids_prefix_blocks<<<1, 256, smem, stream>>>(
            block_counts.get(), expert_bounds, nblocks, n_experts);
        mm_ids_scatter_blocks<<<nblocks, 256, smem, stream>>>(
            ids, block_counts.get(), expert_bounds, ids_src1, ids_dst,
            pairs, n_experts, n_expert_used, nchannels_y, si1, sis1, write_inverse);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
#if defined(GGML_CUDA_USE_CUB) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    // Long 512-expert batches otherwise scan every route once per expert.
    // Stable radix sorting preserves token/slot order within each expert.
    // Short batches keep the faster scan; this first admission is measured SM86.
    if (ggml_cuda_info().devices[ggml_cuda_get_device()].cc == 860 &&
            n_experts == 512 && n_expert_used == 10 && n_tokens >= 2048 && n_tokens <= 8192 &&
            (nchannels_y == 1 || nchannels_y == n_expert_used)) {
        const int pairs = n_tokens*n_expert_used;
        ggml_cuda_pool_alloc<int32_t> keys_in(pool, pairs), keys_out(pool, pairs);
        ggml_cuda_pool_alloc<int32_t> slots_in(pool, pairs), slots_out(pool, pairs);
        size_t scratch_bytes = 0;
        // Ten bits include the invalid-route sentinel 512 after valid experts.
        CUDA_CHECK(cub::DeviceRadixSort::SortPairs(nullptr, scratch_bytes,
                keys_in.get(), keys_out.get(), slots_in.get(), slots_out.get(), pairs, 0, 10, stream));
        ggml_cuda_pool_alloc<char> scratch(pool, scratch_bytes);
        mm_ids_radix_prepare<<<(pairs + 255)/256, 256, 0, stream>>>(
                ids, keys_in.get(), slots_in.get(), pairs, n_expert_used, si1, n_experts);
        CUDA_CHECK(cub::DeviceRadixSort::SortPairs(scratch.get(), scratch_bytes,
                keys_in.get(), keys_out.get(), slots_in.get(), slots_out.get(), pairs, 0, 10, stream));
        if (write_inverse) {
            CUDA_CHECK(cudaMemsetAsync(ids_src1, 0xff, size_t(pairs)*sizeof(int32_t), stream));
        }
        mm_ids_radix_finish<<<(pairs + 255)/256, 256, 0, stream>>>(
                keys_out.get(), slots_out.get(), ids_src1, ids_dst, expert_bounds,
                pairs, n_experts, n_expert_used, nchannels_y, sis1, write_inverse);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
#else
    GGML_UNUSED(pool);
#endif
    ggml_cuda_launch_mm_ids_helper(ids, ids_src1, ids_dst, expert_bounds,
            n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, write_inverse, stream);
}
