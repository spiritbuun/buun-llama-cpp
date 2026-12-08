#include "allreduce-oneshot.cuh"
#include "gated_delta_net.cuh"

#if defined(__linux__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <sched.h>
#include <thread>

#include <cctype>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>

// Pinned host memory layout:
//   one slice block per rank, [n_slots][max_bytes], bound to the NUMA node of that rank's GPU (a rank writes
//   its slice locally; every rank reads all slices, half of them across the socket interconnect)
//   flag block: [n_slots + 1][n_ranks][3] x 128 bytes (published / done / chunk reduced)
static constexpr int    GGML_CUDA_AR1_MAX_RANKS = GGML_CUDA_MAX_DEVICES;
static constexpr int    GGML_CUDA_AR1_SLOTS     = 4;
static constexpr int    GGML_CUDA_AR1_F4_SLOTS  = 8;
static_assert((GGML_CUDA_AR1_F4_SLOTS & (GGML_CUDA_AR1_F4_SLOTS - 1)) == 0, "GGML_CUDA_AR1_F4_SLOTS must be a power of 2");
static constexpr size_t GGML_CUDA_AR1_LINE      = 128;

static constexpr int AR1_PF_MAX   = 4;
static constexpr int AR1_PF_NODES = 8;
struct ar1_prefetch {
    const char * p[AR1_PF_MAX];
    int64_t      bytes[AR1_PF_MAX];
};

struct ar1_hc_post_args {
    const float * res;
    const float * inj;
    float       * dst;
    int64_t       sp0;
    int64_t       sp1;
    int           from_inject;
    float         inject_scale;
};

enum ar1_epi_kind {
    AR1_EPI_NONE = 0,
    AR1_EPI_HC_POST,
    AR1_EPI_HC_NORM,
    AR1_EPI_DF2_CONV_NORM,
};

struct ar1_rank_epilogue_plan {
    ar1_epi_kind        kind             = AR1_EPI_NONE;
    const ggml_tensor * matched_post     = nullptr;
    const ggml_tensor * matched_mix      = nullptr;
    bool                matched_mix_bf16 = false;
    ar1_hc_post_args    hp               = {};
    int                 post_n_embd      = 0;
    int                 post_nt          = 0;
    const ggml_tensor * matched_df2_conv = nullptr;
    const ggml_tensor * matched_df2_add  = nullptr;
    const ggml_tensor * matched_df2_rms  = nullptr;
    const ggml_tensor * matched_df2_mul  = nullptr;
    const ggml_tensor * df2_residual     = nullptr;
    const ggml_tensor * df2_gamma        = nullptr;
    int                 df2_write_add    = 1;
    int                 df2_needs_bar    = 0;
    int                 df2_nt           = 0;
    int32_t             df2_group_size   = 0;
};

// Per-rank immutable collective plan frozen during prepare_rank (before the cross-rank barrier)
// and consumed verbatim by allreduce_rank so post-barrier graph mutations or fast peers advancing
// to subsequent subgraphs can never alter the agreed protocol or operands.
struct ar1_prepared_plan {
    bool                   valid         = false;
    const ggml_tensor    * boundary      = nullptr;
    void                 * boundary_ptr  = nullptr;
    bool                   is_topk       = false;
    int                    active        = 0;
    int                    n4            = 0;
    int                    n             = 0;
    int                    scatter       = 0;
    int                    multi_block   = 0;
    int                    ll            = 0;
    bool                   use_p2p_2r    = false;
    bool                   use_p2p_nr    = false;
    bool                   use_f4_p2p    = false;
    int                    ar1_f4_mode   = 0;
    ar1_epi_kind           agreed_kind   = AR1_EPI_NONE;
    ar1_rank_epilogue_plan epi           = {};
    ar1_prefetch           pf            = {};
    // Frozen GET_ROWS top-k merge operands
    int                    topk_k        = 0;
    int                    topk_nrows    = 0;
    int32_t                topk_offset   = 0;
    int32_t              * topk_cands    = nullptr;
    // Frozen HC_NORM operands
    const float          * hc_mix_gamma  = nullptr;
    float                  hc_mix_eps    = 0.0f;
    // Frozen DF2 operands
    const float          * df2_proj      = nullptr;
    const void           * df2_base      = nullptr;
    ggml_type              df2_base_type = GGML_TYPE_F32;
    const float          * df2_res_ptr   = nullptr;
    const float          * df2_gam_ptr   = nullptr;
    float                * df2_add_ptr   = nullptr;
    float                * df2_mul_ptr   = nullptr;
    int32_t                df2_side      = 0;
    int32_t                df2_block_sz  = 0;
    float                  df2_eps       = 0.0f;
};

struct ggml_cuda_ar_oneshot {
    int    n_ranks = 0;
    int    devices[GGML_CUDA_AR1_MAX_RANKS] = {};
    size_t max_bytes = 0;

    void * host_base = nullptr;   // flag block: cudaHostAlloc(Mapped | Portable)
    size_t data_bytes = 0;        // 0: the flags start at host_base (slices live in their own blocks)
    size_t flag_bytes = 0;

    // per-rank slice blocks and their device-visible pointers on every device: dev_slices[device][rank]
    // Layout per rank: [GGML_CUDA_AR1_SLOTS] Host SB slices + [1] Host MB slice, followed at
    // host_ll_offset by [GGML_CUDA_AR1_SLOTS] dedicated Host LL slices (disjoint from SB/MB so
    // raw SB F32 payloads can never impersonate an LL quiet-NaN tag).
    void * host_slices[GGML_CUDA_AR1_MAX_RANKS] = {};
    char * dev_stage[GGML_CUDA_AR1_MAX_RANKS] = {};      // per-rank device staging for the BF16 large-message payload
    bool   slice_mmapped[GGML_CUDA_AR1_MAX_RANKS] = {};   // mmap+mbind+cudaHostRegister (else cudaHostAlloc)
    size_t slice_bytes    = 0;
    size_t host_ll_bytes  = 0;
    size_t host_ll_offset = 0;
    char * dev_slices[GGML_CUDA_AR1_MAX_RANKS][GGML_CUDA_AR1_MAX_RANKS] = {};

    // device-visible pointers to the flag block, per rank (mapped memory may map differently per device)
    char * dev_base[GGML_CUDA_AR1_MAX_RANKS] = {};
    // device-side per-rank state (70 uint32_t, all uint64 slots even-indexed & 8B-aligned):
    //   [0..1]   uint64 dedicated Host SB launch counter (token x AR1_MB_BLOCKS)
    //   [2..3]   uint64 dedicated Host MB launch counter (independent of LL/SB!)
    //   [4..5]   uint64 current large MB token
    //   [6..7]   uint64 previous large MB token (0 = none)
    //   [8..15]  uint64[4] last Host SB token per small slot
    //   [16..19] uint32[4] Host LL dirty line count per small slot
    //   [20..23] uint32[4] Host LL scrubbed half-epoch per small slot
    //   [24..25] uint32[2] MB phase-2 / phase-3 arrival counters
    //   [26..27] uint64 dedicated P2P LL launch counter (token x AR1_MB_BLOCKS)
    //   [28..31] uint32[4] P2P LL dirty line count per small slot
    //   [32..35] uint32[4] P2P LL scrubbed half-epoch per small slot
    //   [36..67] uint64[16] P2P LL DF2 CTA barrier (full 64-bit generation)
    //   [68..69] uint64 dedicated Host LL launch counter (token x AR1_MB_BLOCKS)
    static constexpr size_t DEV_STATE_WORDS = 70;
    uint32_t * dev_state[GGML_CUDA_AR1_MAX_RANKS] = {};

    bool       all_ampere  = false; // true iff every participating rank has >= sm_80 hardware AND compiled Ampere kernel code
    bool       mb_resident = false; // true iff all ranks map to distinct physical GPUs that can co-reside AR1_MB_BLOCKS of AR1_THREADS
    int        ll_max_resident_ctas     = 0; // min across ranks of resident 192-thread CTAs for 8-block LL kernels
    int        hc_f4_max_resident_ctas  = 0; // min across ranks of resident 256-thread CTAs for HC_NORM F4 kernels
    int        hc_ll_max_resident_ctas  = 0; // min across ranks of resident 256-thread CTAs for HC_NORM LL kernels
    int        df2_f4_max_resident_ctas = 0; // min across ranks of resident 256-thread CTAs for DF2 F4 kernels
    int        df2_ll_max_resident_ctas = 0; // min across ranks of resident 256-thread CTAs for DF2 LL kernels
    ar1_prepared_plan prepared[GGML_CUDA_AR1_MAX_RANKS] = {}; // frozen by prepare_rank, consumed by prepared v5 submit or cleared by cancel_rank

    // direct P2P VRAM push-to-peer buffers for LL decode AllReduce (allocated when full P2P mesh is available)
    bool       use_p2p      = false;
    size_t     p2p_ll_bytes = 0;
    char     * p2p_recv[GGML_CUDA_AR1_MAX_RANKS]    = {};
    void     * p2p_xn_16[GGML_CUDA_AR1_MAX_RANKS]   = {}; // persistent 256 KiB FP16/BF16 RMSNorm output for fused AR+HC_POST+NORM
    float    * p2p_rs[GGML_CUDA_AR1_MAX_RANKS]      = {}; // persistent 256 B inv-RMS output for fused AR+HC_POST+NORM
    // Pure float4 P2P push + per-token single-flag sync (2-rank NVLink/P2P fast path: 0% tag overhead, 0 SMEM transpose)
    char     * p2p_f4_recv[GGML_CUDA_AR1_MAX_RANKS] = {}; // [2 halves: hc_norm + df2] x 8 slots x 16 tok x 2048 f32 = 2 MiB/GPU
    uint64_t * p2p_f4_flag[GGML_CUDA_AR1_MAX_RANKS] = {}; // 32 uint64s: [0..15] hc_norm flags, [16..31] df2 flags
    uint64_t * p2p_f4_seq[GGML_CUDA_AR1_MAX_RANKS]  = {}; // 96 uint64s: [0..63] hc_norm (t*4+h), [64] df2 LCM counter, [65..80] df2 CTA barrier
};
// flags live in mapped host memory (128B per flag line): 64-bit unsigned system-scope acquire/release
// so dormant 0 flags never wrap past a 32-bit half-range even after >2^31 small collectives.
static __device__ __forceinline__ uint64_t ar1_load_flag(const uint64_t * p) {
#if __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    unsigned long long v;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return (uint64_t) v;
#else
    NO_DEVICE_CODE;
    return 0ULL;
#endif
}
static __device__ __forceinline__ void ar1_store_flag(uint64_t * p, uint64_t v) {
#if __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(p), "l"((unsigned long long) v) : "memory");
    __threadfence_system();
#else
    NO_DEVICE_CODE;
#endif
}

// flag address of (slot, rank, which) inside the host block: 0 = slice published, 1 = done reading, 2 = own
// chunk reduced (scatter mode)
static constexpr int AR1_FLAGS_PER_RANK = 3;
static __device__ __forceinline__ uint64_t * ar1_flag(char * base, size_t data_bytes, int n_ranks, uint32_t slot, int rank, int which) {
    return (uint64_t *) (base + data_bytes + ((size_t) (slot * (uint32_t) n_ranks + (uint32_t) rank) * AR1_FLAGS_PER_RANK + (size_t) which) * GGML_CUDA_AR1_LINE);
}
// Wait for the peer before using its slice. Full 64-bit unsigned monotonic generation comparison.
static __device__ __forceinline__ void ar1_spin(const uint64_t * f, uint64_t value) {
#if __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    while (ar1_load_flag(f) < value) {
        __nanosleep(100);
    }
#else
    NO_DEVICE_CODE;
#endif
}

// the slice blocks as this device sees them
struct ar1_bases {
    char * p[GGML_CUDA_AR1_MAX_RANKS];
};
static __device__ __forceinline__ float4 * ar1_slice(const ar1_bases & b, size_t max_bytes, uint32_t slot, int rank) {
    return (float4 *) (b.p[rank] + (size_t) slot * max_bytes);
}

// One block per rank: the token comes from an in-kernel atomic on the rank's device counter, the block
// grid-strides over the slice (no per-thread arrays, so the kernel needs no local memory and records into a
// CUDA graph at any size), only thread 0 polls the peer flags, and the peer slices are read with
// cache-volatile vector loads.
static constexpr int AR1_THREADS = 1024;
// blocks of the multi-block kernel; both kernels advance the launch counter by this much per launch so their
// tokens (and slots) stay consistent when small and large reduces alternate
static constexpr int AR1_MB_BLOCKS = 32;

// 64-bit unsigned launch counter stored at an 8-byte aligned pair in dev_state:
// immune to 32-bit sign/wrap overflow so generation tokens and ring slots stay non-negative and monotonic.
static __device__ __forceinline__ uint64_t ar1_next_token64(uint32_t * counter_pair, uint32_t inc) {
    const unsigned long long old = atomicAdd(reinterpret_cast<unsigned long long *>(counter_pair), (unsigned long long) inc);
    return (uint64_t) (old / (unsigned long long) AR1_MB_BLOCKS) + 1ULL;
}
static __device__ __forceinline__ uint64_t ar1_next_mb_token64(uint32_t * counter_pair) {
    const unsigned long long old = atomicAdd(reinterpret_cast<unsigned long long *>(counter_pair), 1ULL);
    return (uint64_t) old + 1ULL;
}
static __device__ __forceinline__ uint64_t * ar1_state_u64(uint32_t * state, int word_idx) {
    return reinterpret_cast<uint64_t *>(state + word_idx);
}
static __device__ __forceinline__ void ar1_st_line(float4 * p, float4 v);

// Scrub untouched tail lines in the guaranteed-idle slot (slot ^ 2) once per 2^21 half-epoch so a
// wide message's old 22-bit quiet-NaN tail tag can NEVER match when the tag wraps 2^22 collectives later.
// Thread 0 snapshots the decision and dirty count into shared memory across an unconditional CTA barrier
// so all warps observe the exact same branch even when n_dirty == 0.
static __device__ __forceinline__ void ar1_ll_scrub_idle_host(
        uint32_t * dirty_lines, uint32_t * scrub_epoch,
        const ar1_bases & bases, size_t host_ll_bytes, int rank,
        uint32_t slot, uint64_t token, uint32_t my_nl, int tid, int nthreads) {
#if __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    __shared__ uint32_t s_need_scrub;
    __shared__ uint32_t s_n_dirty;
    const uint32_t half_epoch = (uint32_t) (token >> 21);
    const uint32_t s_idle     = slot ^ 2u;
    if (tid == 0) {
        const uint32_t need = (scrub_epoch[s_idle] != half_epoch) ? 1u : 0u;
        s_need_scrub = need;
        s_n_dirty    = need ? dirty_lines[s_idle] : 0u;
    }
    __syncthreads();
    if (s_need_scrub) {
        const uint32_t n_dirty = s_n_dirty;
        if (n_dirty > 0u) {
            float4 * idle_slice = ar1_slice(bases, host_ll_bytes, s_idle, rank);
            const float4 zero_line = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (uint32_t l = (uint32_t) tid; l < n_dirty; l += (uint32_t) nthreads) {
                ar1_st_line(idle_slice + l, zero_line);
            }
            __syncthreads();
            if (tid == 0) {
                __threadfence_system();
            }
        }
        if (tid == 0) {
            dirty_lines[s_idle] = 0u;
            scrub_epoch[s_idle] = half_epoch;
        }
        __syncthreads();
    }
    if (tid == 0 && my_nl > dirty_lines[slot]) {
        dirty_lines[slot] = my_nl;
    }
#else
    GGML_UNUSED_VARS(dirty_lines, scrub_epoch, bases, host_ll_bytes, rank, slot, token, my_nl, tid, nthreads);
#endif
}

static __global__ void __launch_bounds__(AR1_THREADS)
k_ar1_allreduce(float4 * __restrict__ dst, char * base, const ar1_bases bases, uint32_t * state,
        const size_t data_bytes, const size_t max_bytes,
        const int n_ranks, const int rank, const int n4, const int active,
        const int scatter) {
    __shared__ uint64_t s_token;
    if (threadIdx.x == 0) {
        s_token = ar1_next_token64(&state[0], (uint32_t) AR1_MB_BLOCKS);
    }
    __syncthreads();
    const uint64_t token = s_token;
    const uint32_t slot  = (uint32_t) (token % (uint64_t) GGML_CUDA_AR1_SLOTS);

    // slot reuse: every peer must have finished reading the launch that used this slot last time.
    if (threadIdx.x == 0) {
        uint64_t * slot_last = ar1_state_u64(state, 8 + 2 * (int) slot);
        const uint64_t need = *slot_last;
        *slot_last = token;
        for (int r = 0; need != 0ULL && r < n_ranks; r++) {
            if (r == rank) continue;
            const uint64_t * f = ar1_flag(base, data_bytes, n_ranks, slot, r, 1);
            ar1_spin(f, need);
        }
    }
    __syncthreads();

    // phase 1: publish own slice (zeros for an inactive shard)
    float4 * mine = ar1_slice(bases, max_bytes, slot, rank);
    for (int i = threadIdx.x; i < n4; i += AR1_THREADS) {
        mine[i] = active ? dst[i] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        ar1_store_flag(ar1_flag(base, data_bytes, n_ranks, slot, rank, 0), token);
        // phase 2: wait for every peer's slice
        for (int r = 0; r < n_ranks; r++) {
            if (r == rank) continue;
            const uint64_t * f = ar1_flag(base, data_bytes, n_ranks, slot, r, 0);
            ar1_spin(f, token);
        }
        __threadfence();
    }
    __syncthreads();

    if (scatter) {
        // reduce-scatter / all-gather through the same slices: rank r sums chunk r of every slice and writes
        // the result in place into its own slice (position r is read by nobody else), then everyone gathers
        // the reduced chunks. Host reads per rank: 2 x message instead of n_ranks x message.
        const int q  = (n4 + n_ranks - 1) / n_ranks;
        const int c0 = rank * q;
        const int c1 = min(c0 + q, n4);
        for (int i = c0 + threadIdx.x; i < c1; i += AR1_THREADS) {
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int r = 0; r < n_ranks; r++) {
                const float4 o = __ldcv(ar1_slice(bases, max_bytes, slot, r) + i);
                acc.x += o.x; acc.y += o.y; acc.z += o.z; acc.w += o.w;
            }
            mine[i] = acc;
        }
        __threadfence_system();
        __syncthreads();
        if (threadIdx.x == 0) {
            ar1_store_flag(ar1_flag(base, data_bytes, n_ranks, slot, rank, 2), token);
            for (int r = 0; r < n_ranks; r++) {
                if (r == rank) continue;
                const uint64_t * f = ar1_flag(base, data_bytes, n_ranks, slot, r, 2);
                ar1_spin(f, token);
            }
            __threadfence();
        }
        __syncthreads();
        for (int i = threadIdx.x; i < n4; i += AR1_THREADS) {
            dst[i] = __ldcv(ar1_slice(bases, max_bytes, slot, i / q) + i);
        }
    } else {
        // phase 3: sum all slices (own included, re-read from the published copy) into dst
        for (int i = threadIdx.x; i < n4; i += AR1_THREADS) {
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int r = 0; r < n_ranks; r++) {
                const float4 o = __ldcv(ar1_slice(bases, max_bytes, slot, r) + i);
                acc.x += o.x; acc.y += o.y; acc.z += o.z; acc.w += o.w;
            }
            dst[i] = acc;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        ar1_store_flag(ar1_flag(base, data_bytes, n_ranks, slot, rank, 1), token);
    }
}

// Decode-sized messages: LL lines. Every 16-byte line carries three floats and a tag derived from the token,
// written with one system-scope vector store and read with one vector load, so a reader that sees the tag
// sees the data: no fences or flags on the critical path, one host round trip per peer. A rank never runs
// more than one reduce ahead of a peer (it cannot finish reduce k before every peer published k, which a peer
// does only after finishing k - 1), so the GGML_CUDA_AR1_SLOTS slots never collide and no done flags are
// needed. The tag is a quiet NaN with the token as payload, so stale data of the slot's previous user (an
// earlier tag, or floats of the flag-based kernel) cannot match.
static constexpr int AR1_LL_BLOCKS    = 8;
static constexpr int AR1_LL_THREADS   = 192;
static constexpr int AR1_LL_MAX_RANKS = 8;
static_assert(AR1_MB_BLOCKS % AR1_LL_BLOCKS == 0, "the LL kernel advances the launch counter by AR1_MB_BLOCKS");

static __device__ __forceinline__ void ar1_st_line(float4 * p, float4 v) {
    asm volatile("st.relaxed.sys.global.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}
static __device__ __forceinline__ float4 ar1_ld_line(const float4 * p) {
    float4 v;
    asm volatile("ld.relaxed.sys.global.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p) : "memory");
    return v;
}

// the device weights read by the first AR1_PF_NODES nodes of `next`, up to the first one that exceeds `budget`
// (a larger weight streams through L2 and would evict the rest before use)
static ar1_prefetch ar1_prefetch_plan(const ggml_cgraph * next, size_t budget) {
    ar1_prefetch pf = {};
    if (next == nullptr) {
        return pf;
    }
    int n = 0;
    for (int i = 0; i < next->n_nodes && i < AR1_PF_NODES && n < AR1_PF_MAX; i++) {
        for (int s = 0; s < GGML_MAX_SRC && n < AR1_PF_MAX; s++) {
            const ggml_tensor * w = next->nodes[i]->src[s];
            if (w == nullptr || w->buffer == nullptr || ggml_backend_buffer_is_host(w->buffer) ||
                    ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
                    std::find(pf.p, pf.p + n, (const char *) w->data) != pf.p + n) {
                continue;
            }
            const size_t bytes = ggml_nbytes(w);
            if (bytes > budget) {
                return pf;
            }
            budget -= bytes;
            pf.p[n]     = (const char *) w->data;
            pf.bytes[n] = (int64_t) bytes;
            n++;
        }
    }
    return pf;
}

static __device__ __forceinline__ float4 * ar1_p2p_slot_slice(
        char * rank_buf, size_t slice_bytes, int n_ranks, uint32_t slot, int sender) {
    return (float4 *) (rank_buf + ((size_t) slot * (size_t) n_ranks + (size_t) sender) * slice_bytes);
}

// Scrub untouched tail lines in the idle P2P slot (slot ^ 2) once per 2^21 half-epoch BEFORE CTA 0
// publishes line 0 of `token` (guarantees no peer can finish `token` or enter `token + 2` before scrub).
// Thread 0 snapshots the decision and dirty count across an unconditional barrier so all warps converge.
static __device__ __forceinline__ void ar1_ll_scrub_idle_p2p_2rank(
        uint32_t * dirty_lines, uint32_t * scrub_epoch,
        char * my_recv_base, char * peer_recv_base, size_t slice_bytes,
        int rank, uint32_t slot, uint64_t token, uint32_t my_nl, int tid, int nthreads) {
#if __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    __shared__ uint32_t s_need_scrub;
    __shared__ uint32_t s_n_dirty;
    const uint32_t half_epoch = (uint32_t) (token >> 21);
    const uint32_t s_idle     = slot ^ 2u;
    if (tid == 0) {
        const uint32_t need = (scrub_epoch[s_idle] != half_epoch) ? 1u : 0u;
        s_need_scrub = need;
        s_n_dirty    = need ? dirty_lines[s_idle] : 0u;
    }
    __syncthreads();
    if (s_need_scrub) {
        const uint32_t n_dirty = s_n_dirty;
        if (n_dirty > 0u) {
            float4 * peer_idle = (float4 *) (peer_recv_base + ((size_t) s_idle * 2u + (size_t) rank) * slice_bytes);
            float4 * loc_idle  = (float4 *) (my_recv_base   + ((size_t) s_idle * 2u + (size_t) rank) * slice_bytes);
            const float4 zero_line = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (uint32_t l = (uint32_t) tid; l < n_dirty; l += (uint32_t) nthreads) {
                ar1_st_line(peer_idle + l, zero_line);
                ar1_st_line(loc_idle  + l, zero_line);
            }
            __syncthreads();
            if (tid == 0) {
                __threadfence_system();
            }
        }
        if (tid == 0) {
            dirty_lines[s_idle] = 0u;
            scrub_epoch[s_idle] = half_epoch;
        }
        __syncthreads();
    }
    if (tid == 0 && my_nl > dirty_lines[slot]) {
        dirty_lines[slot] = my_nl;
    }
#else
    GGML_UNUSED_VARS(dirty_lines, scrub_epoch, my_recv_base, peer_recv_base, slice_bytes, rank, slot, token, my_nl, tid, nthreads);
#endif
}

static __device__ __forceinline__ void ar1_ll_scrub_idle_p2p_nrank(
        uint32_t * dirty_lines, uint32_t * scrub_epoch,
        const ar1_bases & p2p, size_t slice_bytes, int n_ranks, int rank,
        uint32_t slot, uint64_t token, uint32_t my_nl, int tid, int nthreads) {
#if __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    __shared__ uint32_t s_need_scrub;
    __shared__ uint32_t s_n_dirty;
    const uint32_t half_epoch = (uint32_t) (token >> 21);
    const uint32_t s_idle     = slot ^ 2u;
    if (tid == 0) {
        const uint32_t need = (scrub_epoch[s_idle] != half_epoch) ? 1u : 0u;
        s_need_scrub = need;
        s_n_dirty    = need ? dirty_lines[s_idle] : 0u;
    }
    __syncthreads();
    if (s_need_scrub) {
        const uint32_t n_dirty = s_n_dirty;
        if (n_dirty > 0u) {
            const float4 zero_line = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (uint32_t l = (uint32_t) tid; l < n_dirty; l += (uint32_t) nthreads) {
#pragma unroll
                for (int r = 0; r < AR1_LL_MAX_RANKS; ++r) {
                    if (r < n_ranks && r != rank) {
                        ar1_st_line(ar1_p2p_slot_slice(p2p.p[r], slice_bytes, n_ranks, s_idle, rank) + l, zero_line);
                    }
                }
            }
            __syncthreads();
            if (tid == 0) {
                __threadfence_system();
            }
        }
        if (tid == 0) {
            dirty_lines[s_idle] = 0u;
            scrub_epoch[s_idle] = half_epoch;
        }
        __syncthreads();
    }
    if (tid == 0 && my_nl > dirty_lines[slot]) {
        dirty_lines[slot] = my_nl;
    }
#else
    GGML_UNUSED_VARS(dirty_lines, scrub_epoch, p2p, slice_bytes, n_ranks, rank, slot, token, my_nl, tid, nthreads);
#endif
}

static __device__ __forceinline__ float ar1_hc_post_pv(const ar1_hc_post_args & hp, int h, int t) {
    float pv = hp.inj[(int64_t) h * hp.sp0 + (int64_t) t * hp.sp1];
    if (hp.from_inject) {
        const float scaled = __fmaf_rn(hp.inject_scale, pv, 0.0f);
        pv = __fmaf_rn(2.0f, 1.0f / (1.0f + expf(-scaled)), 0.0f);
    }
    return pv;
}

// Zero-fence 2-rank P2P LL AllReduce fused with leading identity-comb DSV4_HC_POST.
// Eliminates standalone dsv4_hc_post_vec4_f32 kernel launch and global re-read of reduced x.
static __global__ void __launch_bounds__(AR1_LL_THREADS)
k_ar1_ll_p2p_2rank_hc_post(float * __restrict__ dst, uint32_t * state,
        char * my_recv_base, char * peer_recv_base,
        const size_t slice_bytes, const int rank, const int n_embd, const int nt_tok, const int active,
        const ar1_prefetch pf, const ar1_hc_post_args hp) {
#if __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    __shared__ uint64_t s_token;
    __shared__ float    s_pv[16][4];
    if (threadIdx.x == 0) {
        s_token = ar1_next_token64(&state[26], (uint32_t) (AR1_MB_BLOCKS / AR1_LL_BLOCKS));
    }
    if ((int) threadIdx.x < nt_tok * 4) {
        const int t = (int) threadIdx.x >> 2;
        const int h = (int) threadIdx.x & 3;
        s_pv[t][h] = ar1_hc_post_pv(hp, h, t);
    }
    __syncthreads();
    const uint64_t token = s_token;
    const uint32_t slot  = (uint32_t) (token % (uint64_t) GGML_CUDA_AR1_SLOTS);
    const float tag = __uint_as_float(0x7FC00000u | ((uint32_t) token & 0x3FFFFFu));
    const int   n   = n_embd * nt_tok;
    const int   nl  = (n + 2) / 3;
    if (blockIdx.x == 0) {
        ar1_ll_scrub_idle_p2p_2rank(&state[28], &state[32], my_recv_base, peer_recv_base, slice_bytes,
            rank, slot, token, (uint32_t) nl, (int) threadIdx.x, AR1_LL_THREADS);
    }
    const int   t0  = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    const int   nt  = (int) gridDim.x * (int) blockDim.x;

    float4 * peer_dst     = (float4 *) (peer_recv_base + ((size_t) slot * 2 + (size_t) rank) * slice_bytes);
    const float4 * my_src = (const float4 *) (my_recv_base + ((size_t) slot * 2 + (size_t) (1 - rank)) * slice_bytes);

    auto apply_post = [&](const int idx, const float r) {
        dst[idx] = r;
        const int t = (nt_tok == 1) ? 0 : (idx / n_embd);
        const int c = (nt_tok == 1) ? idx : (idx - t * n_embd);
        const int64_t base_off = (int64_t) t * (4 * n_embd) + c;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const int64_t off = base_off + (int64_t) h * n_embd;
            hp.dst[off] = __fadd_rn(__fmul_rn(r, s_pv[t][h]), hp.res[off]);
        }
    };

    // Fast coalesced float4 path for single-token decode (T=1, n_embd=2048, nl=683 <= nt=1536):
    // stages dst and reduced values through 2.3 KiB SMEM so all global dst / hp.res / hp.dst
    // accesses are 100% coalesced float4 transactions, and preloads all 4 hp.res streams while
    // the NVLink P2P lines are in flight.
    if (nt_tok == 1 && (n_embd & 3) == 0 && nl <= nt &&
            (((uintptr_t) dst & 15) == 0) &&
            (((uintptr_t) hp.res & 15) == 0) &&
            (((uintptr_t) hp.dst & 15) == 0)) {
        alignas(16) __shared__ float s_buf[AR1_LL_THREADS * 3]; // 192 * 3 = 576 floats = 144 float4s
        const int tid     = (int) threadIdx.x;
        const int n4      = n_embd >> 2;
        const int c4_base = (int) blockIdx.x * (AR1_LL_THREADS * 3 / 4); // b * 144
        const int c4      = c4_base + tid;
        const bool has_c4 = (tid < (AR1_LL_THREADS * 3 / 4)) && (c4 < n4);

        if (has_c4) {
            const float4 v4 = active ? reinterpret_cast<const float4 *>(dst)[c4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            reinterpret_cast<float4 *>(s_buf)[tid] = v4;
        }
        __syncthreads();

        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f;
        if (t0 < nl) {
            c0 = s_buf[3 * tid + 0];
            c1 = s_buf[3 * tid + 1];
            c2 = s_buf[3 * tid + 2];
            ar1_st_line(peer_dst + t0, make_float4(c0, c1, c2, tag));
        }

#pragma unroll
        for (int j = 0; j < AR1_PF_MAX; j++) {
            ggml_cuda_prefetch_l2(pf.p[j], pf.bytes[j]);
        }

        // Preload all 4 residual streams while peer NVLink writes are in flight.
        float4 rv0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 rv1 = rv0, rv2 = rv0, rv3 = rv0;
        if (has_c4) {
            const float4 * res4 = reinterpret_cast<const float4 *>(hp.res);
            rv0 = res4[0 * n4 + c4];
            rv1 = res4[1 * n4 + c4];
            rv2 = res4[2 * n4 + c4];
            rv3 = res4[3 * n4 + c4];
        }

        if (t0 < nl) {
            float4 o = ar1_ld_line(my_src + t0);
            while (__float_as_int(o.w) != __float_as_int(tag)) {
                __nanosleep(10);
                o = ar1_ld_line(my_src + t0);
            }
            s_buf[3 * tid + 0] = (rank == 0) ? (c0 + o.x) : (o.x + c0);
            s_buf[3 * tid + 1] = (rank == 0) ? (c1 + o.y) : (o.y + c1);
            s_buf[3 * tid + 2] = (rank == 0) ? (c2 + o.z) : (o.z + c2);
        }
        __syncthreads();

        if (has_c4) {
            const float4 r4 = reinterpret_cast<const float4 *>(s_buf)[tid];
            asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
                :: "l"(reinterpret_cast<float4 *>(dst) + c4), "f"(r4.x), "f"(r4.y), "f"(r4.z), "f"(r4.w) : "memory");
            float4 * hp_dst4 = reinterpret_cast<float4 *>(hp.dst);
            const float pv0 = s_pv[0][0];
            const float pv1 = s_pv[0][1];
            const float pv2 = s_pv[0][2];
            const float pv3 = s_pv[0][3];
            hp_dst4[0 * n4 + c4] = make_float4(__fadd_rn(__fmul_rn(r4.x, pv0), rv0.x), __fadd_rn(__fmul_rn(r4.y, pv0), rv0.y), __fadd_rn(__fmul_rn(r4.z, pv0), rv0.z), __fadd_rn(__fmul_rn(r4.w, pv0), rv0.w));
            hp_dst4[1 * n4 + c4] = make_float4(__fadd_rn(__fmul_rn(r4.x, pv1), rv1.x), __fadd_rn(__fmul_rn(r4.y, pv1), rv1.y), __fadd_rn(__fmul_rn(r4.z, pv1), rv1.z), __fadd_rn(__fmul_rn(r4.w, pv1), rv1.w));
            hp_dst4[2 * n4 + c4] = make_float4(__fadd_rn(__fmul_rn(r4.x, pv2), rv2.x), __fadd_rn(__fmul_rn(r4.y, pv2), rv2.y), __fadd_rn(__fmul_rn(r4.z, pv2), rv2.z), __fadd_rn(__fmul_rn(r4.w, pv2), rv2.w));
            hp_dst4[3 * n4 + c4] = make_float4(__fadd_rn(__fmul_rn(r4.x, pv3), rv3.x), __fadd_rn(__fmul_rn(r4.y, pv3), rv3.y), __fadd_rn(__fmul_rn(r4.z, pv3), rv3.z), __fadd_rn(__fmul_rn(r4.w, pv3), rv3.w));
        }
        return;
    }

    // Coalesced float4 SMEM staging for multi-token verify (2 <= nt_tok <= 16, nl <= 4 * nt, e.g. DF2 b=8).
    if (nt_tok > 1 && nt_tok <= 16 && (n_embd & 3) == 0 && nl <= 4 * nt &&
            (((uintptr_t) dst & 15) == 0) &&
            (((uintptr_t) hp.res & 15) == 0) &&
            (((uintptr_t) hp.dst & 15) == 0)) {
        alignas(16) __shared__ float s_buf[AR1_LL_THREADS * 3]; // 576 floats = 144 float4s
        const int tid    = (int) threadIdx.x;
        const int n4     = n_embd >> 2;
        const int tot_c4 = n4 * nt_tok;
        constexpr int c4_per_cta = AR1_LL_THREADS * 3 / 4; // 144
        const int c4_stride      = (int) gridDim.x * c4_per_cta; // 8 * 144 = 1152

        float c0[4], c1[4], c2[4];
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int c4 = it * c4_stride + (int) blockIdx.x * c4_per_cta + tid;
            if (tid < c4_per_cta && c4 < tot_c4) {
                const float4 v4 = active ? reinterpret_cast<const float4 *>(dst)[c4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                reinterpret_cast<float4 *>(s_buf)[tid] = v4;
            }
            __syncthreads();
            const int l = t0 + it * nt;
            if (l < nl) {
                c0[it] = s_buf[3 * tid + 0];
                c1[it] = s_buf[3 * tid + 1];
                c2[it] = s_buf[3 * tid + 2];
                ar1_st_line(peer_dst + l, make_float4(c0[it], c1[it], c2[it], tag));
            }
            __syncthreads();
        }
#pragma unroll
        for (int j = 0; j < AR1_PF_MAX; j++) {
            ggml_cuda_prefetch_l2(pf.p[j], pf.bytes[j]);
        }
        const float4 * res4    = reinterpret_cast<const float4 *>(hp.res);
        float4       * hp_dst4 = reinterpret_cast<float4 *>(hp.dst);
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int l = t0 + it * nt;
            if (l < nl) {
                float4 o = ar1_ld_line(my_src + l);
                while (__float_as_int(o.w) != __float_as_int(tag)) {
                    __nanosleep(10);
                    o = ar1_ld_line(my_src + l);
                }
                s_buf[3 * tid + 0] = (rank == 0) ? (c0[it] + o.x) : (o.x + c0[it]);
                s_buf[3 * tid + 1] = (rank == 0) ? (c1[it] + o.y) : (o.y + c1[it]);
                s_buf[3 * tid + 2] = (rank == 0) ? (c2[it] + o.z) : (o.z + c2[it]);
            }
            __syncthreads();
            const int c4 = it * c4_stride + (int) blockIdx.x * c4_per_cta + tid;
            if (tid < c4_per_cta && c4 < tot_c4) {
                const float4 r4 = reinterpret_cast<const float4 *>(s_buf)[tid];
                asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
                    :: "l"(reinterpret_cast<float4 *>(dst) + c4), "f"(r4.x), "f"(r4.y), "f"(r4.z), "f"(r4.w) : "memory");
                const int t    = c4 / n4;
                const int col4 = c4 - t * n4;
                const int64_t base4 = (int64_t) t * (4 * n4) + col4;
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    const float pv = s_pv[t][h];
                    const float4 rv = res4[base4 + (int64_t) h * n4];
                    hp_dst4[base4 + (int64_t) h * n4] = make_float4(
                        __fadd_rn(__fmul_rn(r4.x, pv), rv.x),
                        __fadd_rn(__fmul_rn(r4.y, pv), rv.y),
                        __fadd_rn(__fmul_rn(r4.z, pv), rv.z),
                        __fadd_rn(__fmul_rn(r4.w, pv), rv.w));
                }
            }
            __syncthreads();
        }
        return;
    }

    if (nl <= 4 * nt) {
        float c0[4], c1[4], c2[4];
        int n_cached = 0;
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int l = t0 + it * nt;
            if (l < nl) {
                const float v0 = (active && 3 * l + 0 < n) ? dst[3 * l + 0] : 0.0f;
                const float v1 = (active && 3 * l + 1 < n) ? dst[3 * l + 1] : 0.0f;
                const float v2 = (active && 3 * l + 2 < n) ? dst[3 * l + 2] : 0.0f;
                c0[it] = v0; c1[it] = v1; c2[it] = v2;
                ar1_st_line(peer_dst + l, make_float4(v0, v1, v2, tag));
                ++n_cached;
            }
        }
#pragma unroll
        for (int j = 0; j < AR1_PF_MAX; j++) {
            ggml_cuda_prefetch_l2(pf.p[j], pf.bytes[j]);
        }
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            if (it < n_cached) {
                const int l = t0 + it * nt;
                float4 o = ar1_ld_line(my_src + l);
                while (__float_as_int(o.w) != __float_as_int(tag)) {
                    __nanosleep(10);
                    o = ar1_ld_line(my_src + l);
                }
                const float r0 = (rank == 0) ? (c0[it] + o.x) : (o.x + c0[it]);
                const float r1 = (rank == 0) ? (c1[it] + o.y) : (o.y + c1[it]);
                const float r2 = (rank == 0) ? (c2[it] + o.z) : (o.z + c2[it]);
                if (3 * l + 0 < n) apply_post(3 * l + 0, r0);
                if (3 * l + 1 < n) apply_post(3 * l + 1, r1);
                if (3 * l + 2 < n) apply_post(3 * l + 2, r2);
            }
        }
    } else {
        for (int l = t0; l < nl; l += nt) {
            const float v0 = (active && 3 * l + 0 < n) ? dst[3 * l + 0] : 0.0f;
            const float v1 = (active && 3 * l + 1 < n) ? dst[3 * l + 1] : 0.0f;
            const float v2 = (active && 3 * l + 2 < n) ? dst[3 * l + 2] : 0.0f;
            ar1_st_line(peer_dst + l, make_float4(v0, v1, v2, tag));
        }
#pragma unroll
        for (int j = 0; j < AR1_PF_MAX; j++) {
            ggml_cuda_prefetch_l2(pf.p[j], pf.bytes[j]);
        }
        for (int l = t0; l < nl; l += nt) {
            float4 o = ar1_ld_line(my_src + l);
            while (__float_as_int(o.w) != __float_as_int(tag)) {
                __nanosleep(10);
                o = ar1_ld_line(my_src + l);
            }
            const float v0 = (active && 3 * l + 0 < n) ? dst[3 * l + 0] : 0.0f;
            const float v1 = (active && 3 * l + 1 < n) ? dst[3 * l + 1] : 0.0f;
            const float v2 = (active && 3 * l + 2 < n) ? dst[3 * l + 2] : 0.0f;
            if (3 * l + 0 < n) apply_post(3 * l + 0, (rank == 0) ? (v0 + o.x) : (o.x + v0));
            if (3 * l + 1 < n) apply_post(3 * l + 1, (rank == 0) ? (v1 + o.y) : (o.y + v1));
            if (3 * l + 2 < n) apply_post(3 * l + 2, (rank == 0) ? (v2 + o.z) : (o.z + v2));
        }
    }
#else
    GGML_UNUSED_VARS(dst, state, my_recv_base, peer_recv_base, slice_bytes, rank, n_embd, nt_tok, active, pf, hp);
    NO_DEVICE_CODE;
#endif
}

static __device__ __forceinline__ void ar1_st_rel_sys(uint64_t * p, uint64_t v) {
#if __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(p), "l"((unsigned long long) v) : "memory");
#else
    GGML_UNUSED_VARS(p, v);
    NO_DEVICE_CODE;
#endif
}

static __device__ __forceinline__ uint64_t ar1_ld_acq_sys(const uint64_t * p) {
#if __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    unsigned long long v;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return (uint64_t) v;
#else
    GGML_UNUSED(p);
    NO_DEVICE_CODE;
    return 0ULL;
#endif
}

static __device__ __forceinline__ float4 ar1_ld_cg_f4(const float4 * p) {
#if __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    float4 v;
    asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
    return v;
#else
    GGML_UNUSED(p);
    NO_DEVICE_CODE;
    return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#endif
}

// Pure float4 P2P push + per-token single-flag sync + fused HC_POST + HC_MIX RMSNorm into FP16/BF16.
// Eliminates 33% LL tag bandwidth overhead, s_ar[2048] SMEM transpose, and per-line volatile polling,
// and overlaps local res4/gamma4 DRAM loads with NVLink transit. Bit-exact with k_ar1_ll_p2p_2rank_hc_norm.
template <bool OutBF16>
static __global__ void __launch_bounds__(256)
k_ar1_f4_p2p_2rank_hc_norm(
        const float * __restrict__ dst,
        char * my_f4_base, char * peer_f4_base,
        uint64_t * my_flag, uint64_t * peer_flag,
        uint64_t * seq_base,
        const int rank, const int active,
        const ar1_prefetch pf,
        const ar1_hc_post_args hp,
        const float * __restrict__ gamma,
        void * __restrict__ xn_16_ptr,
        float * __restrict__ rs_ptr,
        const float eps) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    constexpr int N_EMBD = 2048;
    constexpr int HC     = 4;
    constexpr int HC_DIM = HC * N_EMBD;

    const int tid  = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int t    = (int) blockIdx.x;
    const int h    = (int) blockIdx.y;

    __shared__ uint64_t s_seq;
    __shared__ float    s_pv;
    __shared__ float    s_sq[8];

    if (tid == 0) {
        const uint64_t seq = seq_base[t * 4 + h] + 1ULL;
        seq_base[t * 4 + h] = seq;
        s_seq = seq;
        s_pv  = ar1_hc_post_pv(hp, h, t);
    }
    __syncthreads();
    const uint64_t seq  = s_seq;
    const int      slot = (int) (seq & (uint64_t) (GGML_CUDA_AR1_F4_SLOTS - 1));

    const float4 * dst4 = reinterpret_cast<const float4 *>(dst + (size_t) t * N_EMBD);
    const float4 v0 = active ? dst4[tid]       : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float4 v1 = active ? dst4[tid + 256] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    if (h == 0) {
        float4 * peer4 = reinterpret_cast<float4 *>(peer_f4_base + ((size_t) slot * 16 + (size_t) t) * (N_EMBD * sizeof(float)));
        peer4[tid]       = v0;
        peer4[tid + 256] = v1;
        __syncthreads();
        if (tid == 0) {
            __threadfence_system();
            ar1_st_rel_sys(peer_flag + t, seq);
        }
#pragma unroll
        for (int j = 0; j < AR1_PF_MAX; j++) {
            ggml_cuda_prefetch_l2(pf.p[j], pf.bytes[j]);
        }
    }

    // Overlap local residual + gamma DRAM loads while peer's 8 KiB travels over NVLink.
    auto ld_f4 = [](const float * p) -> float4 {
        if ((((uintptr_t) p) & 15U) == 0U) {
            return *reinterpret_cast<const float4 *>(p);
        }
        return make_float4(p[0], p[1], p[2], p[3]);
    };
    auto st_f4 = [](float * p, float4 v) {
        if ((((uintptr_t) p) & 15U) == 0U) {
            *reinterpret_cast<float4 *>(p) = v;
        } else {
            p[0] = v.x; p[1] = v.y; p[2] = v.z; p[3] = v.w;
        }
    };
    const int64_t tok_h_off = (int64_t) t * HC_DIM + (int64_t) h * N_EMBD;
    const float * res_p  = hp.res + tok_h_off;
    float       * pdst_p = hp.dst + tok_h_off;
    const float * g_p    = gamma + (int64_t) h * N_EMBD;
    uint2       * out    = reinterpret_cast<uint2 *>(reinterpret_cast<uint16_t *>(xn_16_ptr) + tok_h_off);

    const float4 rv0 = ld_f4(res_p + tid * 4);
    const float4 rv1 = ld_f4(res_p + (tid + 256) * 4);
    const float4 ga0 = ld_f4(g_p + tid * 4);
    const float4 ga1 = ld_f4(g_p + (tid + 256) * 4);

    if (tid == 0) {
        while (ar1_ld_acq_sys(my_flag + t) < seq) {
        }
    }
    __syncthreads();

    const float4 * my4 = reinterpret_cast<const float4 *>(my_f4_base + ((size_t) slot * 16 + (size_t) t) * (N_EMBD * sizeof(float)));
    const float4 o0 = ar1_ld_cg_f4(my4 + tid);
    const float4 o1 = ar1_ld_cg_f4(my4 + tid + 256);

    const float4 b0 = (rank == 0)
        ? make_float4(v0.x + o0.x, v0.y + o0.y, v0.z + o0.z, v0.w + o0.w)
        : make_float4(o0.x + v0.x, o0.y + v0.y, o0.z + v0.z, o0.w + v0.w);
    const float4 b1 = (rank == 0)
        ? make_float4(v1.x + o1.x, v1.y + o1.y, v1.z + o1.z, v1.w + o1.w)
        : make_float4(o1.x + v1.x, o1.y + v1.y, o1.z + v1.z, o1.w + v1.w);

    const float pv = s_pv;
    const float4 a0 = make_float4(
        __fadd_rn(__fmul_rn(b0.x, pv), rv0.x), __fadd_rn(__fmul_rn(b0.y, pv), rv0.y),
        __fadd_rn(__fmul_rn(b0.z, pv), rv0.z), __fadd_rn(__fmul_rn(b0.w, pv), rv0.w));
    const float4 a1 = make_float4(
        __fadd_rn(__fmul_rn(b1.x, pv), rv1.x), __fadd_rn(__fmul_rn(b1.y, pv), rv1.y),
        __fadd_rn(__fmul_rn(b1.z, pv), rv1.z), __fadd_rn(__fmul_rn(b1.w, pv), rv1.w));
    st_f4(pdst_p + tid * 4, a0);
    st_f4(pdst_p + (tid + 256) * 4, a1);

    float sq = a0.x * a0.x + a0.y * a0.y + a0.z * a0.z + a0.w * a0.w +
               a1.x * a1.x + a1.y * a1.y + a1.z * a1.z + a1.w * a1.w;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    }
    if (lane == 0) {
        s_sq[warp] = sq;
    }
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? s_sq[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            tot += __shfl_xor_sync(0xFFFFFFFFu, tot, off);
        }
        if (lane == 0) {
            const float inv = rsqrtf(tot / (float) N_EMBD + eps);
            s_sq[0] = inv;
            rs_ptr[t * HC + h] = inv;
        }
    }
    __syncthreads();
    const float s = s_sq[0];

    auto pack4 = [s](const float4 & a, const float4 & g) -> uint2 {
        uint2 u;
        if constexpr (OutBF16) {
            const nv_bfloat162 h0 = __floats2bfloat162_rn(s * a.x * g.x, s * a.y * g.y);
            const nv_bfloat162 h1 = __floats2bfloat162_rn(s * a.z * g.z, s * a.w * g.w);
            u.x = *reinterpret_cast<const uint32_t *>(&h0);
            u.y = *reinterpret_cast<const uint32_t *>(&h1);
        } else {
            const __half2 h0 = __floats2half2_rn(s * a.x * g.x, s * a.y * g.y);
            const __half2 h1 = __floats2half2_rn(s * a.z * g.z, s * a.w * g.w);
            u.x = *reinterpret_cast<const uint32_t *>(&h0);
            u.y = *reinterpret_cast<const uint32_t *>(&h1);
        }
        return u;
    };
    out[tid]       = pack4(a0, ga0);
    out[tid + 256] = pack4(a1, ga1);
#else
    GGML_UNUSED_VARS(dst, my_f4_base, peer_f4_base, my_flag, peer_flag, seq_base, rank, active,
        pf, hp, gamma, xn_16_ptr, rs_ptr, eps);
    NO_DEVICE_CODE;
#endif
}

static __device__ __forceinline__ float4 ar1_ld_f4_maybe_unaligned(const float * p) {
    if ((((uintptr_t) p) & 15U) == 0U) {
        return *reinterpret_cast<const float4 *>(p);
    }
    return make_float4(p[0], p[1], p[2], p[3]);
}

static __device__ __forceinline__ void ar1_st_f4_maybe_unaligned(float * p, float4 v) {
    if ((((uintptr_t) p) & 15U) == 0U) {
        *reinterpret_cast<float4 *>(p) = v;
    } else {
        p[0] = v.x; p[1] = v.y; p[2] = v.z; p[3] = v.w;
    }
}

template <typename BaseT>
static __device__ __forceinline__ float4 ar1_df2_load_base4(const BaseT * p) {
    return make_float4((float) p[0], (float) p[1], (float) p[2], (float) p[3]);
}

template <>
__device__ __forceinline__ float4 ar1_df2_load_base4<nv_bfloat16>(const nv_bfloat16 * p) {
    if ((((uintptr_t) p) & 7U) == 0U) {
        const uint2 u = *reinterpret_cast<const uint2 *>(p);
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162 *>(&u.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162 *>(&u.y));
        return make_float4(f0.x, f0.y, f1.x, f1.y);
    }
    return make_float4(__bfloat162float(p[0]), __bfloat162float(p[1]), __bfloat162float(p[2]), __bfloat162float(p[3]));
}

template <>
__device__ __forceinline__ float4 ar1_df2_load_base4<half>(const half * p) {
    if ((((uintptr_t) p) & 7U) == 0U) {
        const uint2 u = *reinterpret_cast<const uint2 *>(p);
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&u.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&u.y));
        return make_float4(f0.x, f0.y, f1.x, f1.y);
    }
    return make_float4(__half2float(p[0]), __half2float(p[1]), __half2float(p[2]), __half2float(p[3]));
}

// Pure float4 P2P push + per-token single-flag sync + fused DFlash2 conv_finish + ADD + RMS_NORM + MUL(gamma).
// Grid = (nt_tok, 1, 1), block = (256, 1, 1), zero s_cur/s_prev SMEM, 100% vectorized float4 loads/stores.
template <typename BaseT>
static __global__ void __launch_bounds__(256)
k_ar1_f4_p2p_2rank_dflash2_conv_norm(
        const float * dst,
        char * my_f4_base, char * peer_f4_base,
        uint64_t * my_flag, uint64_t * peer_flag,
        uint64_t * seq_base,
        const int rank, const int nt_tok, const int active,
        const ar1_prefetch pf,
        const float * projected,
        const BaseT * __restrict__ base,
        const float * residual,
        const float * __restrict__ gamma,
        float * add_dst,
        float * norm_dst,
        const int64_t n_groups,
        const int32_t side,
        const int32_t group_size,
        const int32_t block_size,
        const float eps,
        const int write_add,
        const int needs_barrier) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    constexpr int N_EMBD = 2048;
    constexpr unsigned long long AR1_DF2_F4_LCM = 720720ULL; // lcm(1..16)

    const int tid  = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int t    = (int) blockIdx.x;

    __shared__ uint64_t s_seq;
    __shared__ float    s_sq[8];
    __shared__ float    s_p[256];

    // Launch-wide 64-bit generation shared by all active token CTAs (valid across width changes
    // like 1 -> 2 and 8 -> 1 -> 8 and across CUDA graph replay without 32-bit wrap).
    if (tid == 0) {
        const unsigned long long inc = AR1_DF2_F4_LCM / (unsigned long long) nt_tok;
        const unsigned long long old = atomicAdd(reinterpret_cast<unsigned long long *>(seq_base), inc);
        s_seq = (uint64_t) (old / AR1_DF2_F4_LCM) + 1ULL;
    }
    const float * p_row = projected + (int64_t) t * (4 * n_groups) + (int64_t) side * 2 * n_groups;
    if (tid < (int) (2 * n_groups)) {
        s_p[tid] = p_row[tid];
    }
    __syncthreads();
    const uint64_t seq  = s_seq;
    const int      slot = (int) (seq & (uint64_t) (GGML_CUDA_AR1_F4_SLOTS - 1));
    const bool has_prev = (t % block_size) != 0;

    const float4 * dst4 = reinterpret_cast<const float4 *>(dst + (size_t) t * N_EMBD);
    const float4 c0 = active ? dst4[tid]       : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float4 c1 = active ? dst4[tid + 256] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    float4 * peer4 = reinterpret_cast<float4 *>(peer_f4_base + ((size_t) slot * 16 + (size_t) t) * (N_EMBD * sizeof(float)));
    peer4[tid]       = c0;
    peer4[tid + 256] = c1;
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        ar1_st_rel_sys(peer_flag + t, seq);
    }
    if (t == 0) {
#pragma unroll
        for (int j = 0; j < AR1_PF_MAX; j++) {
            ggml_cuda_prefetch_l2(pf.p[j], pf.bytes[j]);
        }
    }

    // Overlap local previous-token dst, residual, gamma, and base loads while NVLink is in flight.
    float4 lp0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 lp1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (has_prev && active) {
        const float4 * dst4_prev = dst4 - 512;
        lp0 = dst4_prev[tid];
        lp1 = dst4_prev[tid + 256];
    }
    const int64_t row_off = (int64_t) t * N_EMBD;
    const float4 rv0 = ar1_ld_f4_maybe_unaligned(residual + row_off + tid * 4);
    const float4 rv1 = ar1_ld_f4_maybe_unaligned(residual + row_off + (tid + 256) * 4);
    const float4 ga0 = ar1_ld_f4_maybe_unaligned(gamma + tid * 4);
    const float4 ga1 = ar1_ld_f4_maybe_unaligned(gamma + (tid + 256) * 4);
    const BaseT * b_row = base + (int64_t) side * 2 * N_EMBD;
    const float4 bk00 = ar1_df2_load_base4(b_row + tid * 4);
    const float4 bk01 = ar1_df2_load_base4(b_row + (tid + 256) * 4);
    // Load the second tap unconditionally (matching CPU, standalone, and LL DF2 boundary semantics
    // even when finite base + projected overflows to Inf before multiplying by prev == 0.0f).
    const float4 bk10 = ar1_df2_load_base4(b_row + N_EMBD + tid * 4);
    const float4 bk11 = ar1_df2_load_base4(b_row + N_EMBD + (tid + 256) * 4);

    if (tid == 0) {
        while (ar1_ld_acq_sys(my_flag + t) < seq) {
        }
        if (has_prev) {
            while (ar1_ld_acq_sys(my_flag + (t - 1)) < seq) {
            }
        }
    }
    __syncthreads();

    const float4 * my4_cur = reinterpret_cast<const float4 *>(my_f4_base + ((size_t) slot * 16 + (size_t) t) * (N_EMBD * sizeof(float)));
    const float4 o0 = ar1_ld_cg_f4(my4_cur + tid);
    const float4 o1 = ar1_ld_cg_f4(my4_cur + tid + 256);
    const float4 cur0 = (rank == 0)
        ? make_float4(c0.x + o0.x, c0.y + o0.y, c0.z + o0.z, c0.w + o0.w)
        : make_float4(o0.x + c0.x, o0.y + c0.y, o0.z + c0.z, o0.w + c0.w);
    const float4 cur1 = (rank == 0)
        ? make_float4(c1.x + o1.x, c1.y + o1.y, c1.z + o1.z, c1.w + o1.w)
        : make_float4(o1.x + c1.x, o1.y + c1.y, o1.z + c1.z, o1.w + c1.w);

    float4 prev0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 prev1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (has_prev) {
        const float4 * my4_prev = my4_cur - 512;
        const float4 op0 = ar1_ld_cg_f4(my4_prev + tid);
        const float4 op1 = ar1_ld_cg_f4(my4_prev + tid + 256);
        prev0 = (rank == 0)
            ? make_float4(lp0.x + op0.x, lp0.y + op0.y, lp0.z + op0.z, lp0.w + op0.w)
            : make_float4(op0.x + lp0.x, op0.y + lp0.y, op0.z + lp0.z, op0.w + lp0.w);
        prev1 = (rank == 0)
            ? make_float4(lp1.x + op1.x, lp1.y + op1.y, lp1.z + op1.z, lp1.w + op1.w)
            : make_float4(op1.x + lp1.x, op1.y + lp1.y, op1.z + lp1.z, op1.w + lp1.w);
    }

    // All reads from dst and projected are complete; barrier before writing add_dst/norm_dst if aliased.
    // Dedicated 64-bit barrier slots at seq_base[1..16] avoid colliding with LL's dev_state barrier and never wrap at 2^32.
    if (needs_barrier && nt_tok > 1) {
        if (tid == 0) {
            asm volatile("st.release.gpu.global.u64 [%0], %1;"
                :: "l"(&seq_base[1 + t]), "l"((unsigned long long) seq) : "memory");
        }
        if (tid < nt_tok) {
            unsigned long long v = 0ULL;
            do {
                asm volatile("ld.acquire.gpu.global.u64 %0, [%1];"
                    : "=l"(v) : "l"(&seq_base[1 + tid]) : "memory");
            } while ((uint64_t) v != seq);
        }
        __syncthreads();
    }

    const int gshift = ((group_size & (group_size - 1)) == 0) ? (__ffs(group_size) - 1) : -1;
    const int ch0 = tid * 4;
    const int ch1 = (tid + 256) * 4;
    const int g0  = (gshift >= 0) ? (ch0 >> gshift) : (ch0 / group_size);
    const int g1  = (gshift >= 0) ? (ch1 >> gshift) : (ch1 / group_size);
    const float p00 = s_p[g0];
    const float p10 = s_p[g0 + n_groups];
    const float p01 = s_p[g1];
    const float p11 = s_p[g1 + n_groups];

    const float4 y0 = make_float4(
        __fadd_rn(__fmul_rn(__fadd_rn(bk00.x, p00), cur0.x), __fmul_rn(__fadd_rn(bk10.x, p10), prev0.x)) + rv0.x,
        __fadd_rn(__fmul_rn(__fadd_rn(bk00.y, p00), cur0.y), __fmul_rn(__fadd_rn(bk10.y, p10), prev0.y)) + rv0.y,
        __fadd_rn(__fmul_rn(__fadd_rn(bk00.z, p00), cur0.z), __fmul_rn(__fadd_rn(bk10.z, p10), prev0.z)) + rv0.z,
        __fadd_rn(__fmul_rn(__fadd_rn(bk00.w, p00), cur0.w), __fmul_rn(__fadd_rn(bk10.w, p10), prev0.w)) + rv0.w);
    const float4 y1 = make_float4(
        __fadd_rn(__fmul_rn(__fadd_rn(bk01.x, p01), cur1.x), __fmul_rn(__fadd_rn(bk11.x, p11), prev1.x)) + rv1.x,
        __fadd_rn(__fmul_rn(__fadd_rn(bk01.y, p01), cur1.y), __fmul_rn(__fadd_rn(bk11.y, p11), prev1.y)) + rv1.y,
        __fadd_rn(__fmul_rn(__fadd_rn(bk01.z, p01), cur1.z), __fmul_rn(__fadd_rn(bk11.z, p11), prev1.z)) + rv1.z,
        __fadd_rn(__fmul_rn(__fadd_rn(bk01.w, p01), cur1.w), __fmul_rn(__fadd_rn(bk11.w, p11), prev1.w)) + rv1.w);

    if (write_add) {
        ar1_st_f4_maybe_unaligned(add_dst + row_off + tid * 4, y0);
        ar1_st_f4_maybe_unaligned(add_dst + row_off + (tid + 256) * 4, y1);
    }

    float sq = y0.x * y0.x + y0.y * y0.y + y0.z * y0.z + y0.w * y0.w +
               y1.x * y1.x + y1.y * y1.y + y1.z * y1.z + y1.w * y1.w;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    }
    if (lane == 0) {
        s_sq[warp] = sq;
    }
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? s_sq[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            tot += __shfl_xor_sync(0xFFFFFFFFu, tot, off);
        }
        if (lane == 0) {
            s_sq[0] = rsqrtf(tot / (float) N_EMBD + eps);
        }
    }
    __syncthreads();
    const float inv = s_sq[0];

    ar1_st_f4_maybe_unaligned(norm_dst + row_off + tid * 4,
        make_float4(y0.x * inv * ga0.x, y0.y * inv * ga0.y, y0.z * inv * ga0.z, y0.w * inv * ga0.w));
    ar1_st_f4_maybe_unaligned(norm_dst + row_off + (tid + 256) * 4,
        make_float4(y1.x * inv * ga1.x, y1.y * inv * ga1.y, y1.z * inv * ga1.z, y1.w * inv * ga1.w));
#else
    GGML_UNUSED_VARS(dst, my_f4_base, peer_f4_base, my_flag, peer_flag, seq_base, rank, nt_tok, active,
        pf, projected, base, residual, gamma, add_dst, norm_dst, n_groups, side, group_size, block_size, eps, write_add, needs_barrier);
    NO_DEVICE_CODE;
#endif
}

// Zero-fence 32-CTA (grid=(8, 4)) 2-rank P2P LL AllReduce fused with DSV4_HC_POST + DSV4_HC_MIX RMSNorm
// (n_embd == 2048, 2 <= nt <= 8, dead px after post). 100% bit-exact FP32 LL wire!
template <bool IS_BF16>
static __global__ void __launch_bounds__(256)
k_ar1_ll_p2p_2rank_hc_norm(float * __restrict__ dst, uint32_t * state,
        char * my_recv_base, char * peer_recv_base,
        const size_t slice_bytes, const int rank, const int nt_tok, const int state_inc, const int active,
        const ar1_prefetch pf, const ar1_hc_post_args hp,
        const float * __restrict__ gamma, void * __restrict__ xn_16_ptr, float * __restrict__ rs_ptr,
        const float eps) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    constexpr int N_EMBD = 2048;
    constexpr int NL_TOK = (N_EMBD + 2) / 3; // 683 lines/tok
    constexpr int HC     = 4;
    constexpr int HC_DIM = HC * N_EMBD;

    const int tid = (int) threadIdx.x;
    const int t   = (int) blockIdx.x;
    const int h   = (int) blockIdx.y;

    __shared__ uint64_t s_token;
    __shared__ float    s_pv;
    __shared__ float    s_sq[8];
    __shared__ __align__(16) float s_ar[N_EMBD];

    if (tid == 0) {
        s_token = ar1_next_token64(&state[26], (uint32_t) state_inc);
        if (t < nt_tok) {
            s_pv = ar1_hc_post_pv(hp, h, t);
        }
    }
    __syncthreads();
    const uint64_t token = s_token;
    const uint32_t slot  = (uint32_t) (token % (uint64_t) GGML_CUDA_AR1_SLOTS);
    if (blockIdx.x == 0 && blockIdx.y == 0) {
        ar1_ll_scrub_idle_p2p_2rank(&state[28], &state[32], my_recv_base, peer_recv_base, slice_bytes,
            rank, slot, token, (uint32_t) (nt_tok * NL_TOK), tid, 256);
    }
    if (t >= nt_tok) {
        return;
    }

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float tag = __uint_as_float(0x7FC00000u | ((uint32_t) token & 0x3FFFFFu));
    const float * dst_t = dst + (size_t) t * N_EMBD;
    float4 * peer_tok     = (float4 *) (peer_recv_base + ((size_t) slot * 2 + (size_t) rank) * slice_bytes) + (size_t) t * NL_TOK;
    const float4 * my_tok = (const float4 *) (my_recv_base + ((size_t) slot * 2 + (size_t) (1 - rank)) * slice_bytes) + (size_t) t * NL_TOK;

    float c0[3], c1[3], c2[3];
    const bool push_mine = ((warp & 3) == h);
#pragma unroll
    for (int it = 0; it < 3; ++it) {
        const int l = tid + it * 256;
        if (l < NL_TOK) {
            const float v0 = (active && 3 * l + 0 < N_EMBD) ? dst_t[3 * l + 0] : 0.0f;
            const float v1 = (active && 3 * l + 1 < N_EMBD) ? dst_t[3 * l + 1] : 0.0f;
            const float v2 = (active && 3 * l + 2 < N_EMBD) ? dst_t[3 * l + 2] : 0.0f;
            c0[it] = v0; c1[it] = v1; c2[it] = v2;
            if (push_mine) {
                ar1_st_line(peer_tok + l, make_float4(v0, v1, v2, tag));
            }
        }
    }
    if (h == 0) {
#pragma unroll
        for (int j = 0; j < AR1_PF_MAX; j++) {
            ggml_cuda_prefetch_l2(pf.p[j], pf.bytes[j]);
        }
    }

    // Overlap local residual + gamma DRAM loads while peer writes travel over NVLink.
    const int64_t tok_h_off = (int64_t) t * HC_DIM + (int64_t) h * N_EMBD;
    const float * res_p  = hp.res + tok_h_off;
    float       * pdst_p = hp.dst + tok_h_off;
    const float * g_p    = gamma + (int64_t) h * N_EMBD;
    uint2       * out    = reinterpret_cast<uint2 *>(reinterpret_cast<uint16_t *>(xn_16_ptr) + tok_h_off);
    const float4 rv0 = ar1_ld_f4_maybe_unaligned(res_p + tid * 4);
    const float4 rv1 = ar1_ld_f4_maybe_unaligned(res_p + (tid + 256) * 4);
    const float4 ga0 = ar1_ld_f4_maybe_unaligned(g_p + tid * 4);
    const float4 ga1 = ar1_ld_f4_maybe_unaligned(g_p + (tid + 256) * 4);

#pragma unroll
    for (int it = 0; it < 3; ++it) {
        const int l = tid + it * 256;
        if (l < NL_TOK) {
            float4 o = ar1_ld_line(my_tok + l);
            while (__float_as_int(o.w) != __float_as_int(tag)) {
                __nanosleep(10);
                o = ar1_ld_line(my_tok + l);
            }
            const float r0 = (rank == 0) ? (c0[it] + o.x) : (o.x + c0[it]);
            const float r1 = (rank == 0) ? (c1[it] + o.y) : (o.y + c1[it]);
            const float r2 = (rank == 0) ? (c2[it] + o.z) : (o.z + c2[it]);
            if (3 * l + 0 < N_EMBD) { s_ar[3 * l + 0] = r0; }
            if (3 * l + 1 < N_EMBD) { s_ar[3 * l + 1] = r1; }
            if (3 * l + 2 < N_EMBD) { s_ar[3 * l + 2] = r2; }
        }
    }
    __syncthreads();

    const float4 * s_ar4 = reinterpret_cast<const float4 *>(s_ar);
    const float4 b0 = s_ar4[tid];
    const float4 b1 = s_ar4[tid + 256];

    const float pv = s_pv;
    const float4 a0 = make_float4(
        __fadd_rn(__fmul_rn(b0.x, pv), rv0.x), __fadd_rn(__fmul_rn(b0.y, pv), rv0.y),
        __fadd_rn(__fmul_rn(b0.z, pv), rv0.z), __fadd_rn(__fmul_rn(b0.w, pv), rv0.w));
    const float4 a1 = make_float4(
        __fadd_rn(__fmul_rn(b1.x, pv), rv1.x), __fadd_rn(__fmul_rn(b1.y, pv), rv1.y),
        __fadd_rn(__fmul_rn(b1.z, pv), rv1.z), __fadd_rn(__fmul_rn(b1.w, pv), rv1.w));
    ar1_st_f4_maybe_unaligned(pdst_p + tid * 4, a0);
    ar1_st_f4_maybe_unaligned(pdst_p + (tid + 256) * 4, a1);

    float sq = a0.x * a0.x + a0.y * a0.y + a0.z * a0.z + a0.w * a0.w +
               a1.x * a1.x + a1.y * a1.y + a1.z * a1.z + a1.w * a1.w;
    sq = warp_reduce_sum(sq);
    if (lane == 0) { s_sq[warp] = sq; }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_sq[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) {
            const float s = rsqrtf(v * (1.0f / (float) N_EMBD) + eps);
            s_sq[0] = s;
            rs_ptr[t * HC + h] = s;
        }
    }
    __syncthreads();
    const float s = s_sq[0];
    auto pack4 = [&](const float4 & a, const float4 & g) -> uint2 {
        uint2 u;
        if constexpr (IS_BF16) {
            const nv_bfloat162 h0 = __floats2bfloat162_rn(s * a.x * g.x, s * a.y * g.y);
            const nv_bfloat162 h1 = __floats2bfloat162_rn(s * a.z * g.z, s * a.w * g.w);
            u.x = *reinterpret_cast<const uint32_t *>(&h0);
            u.y = *reinterpret_cast<const uint32_t *>(&h1);
        } else {
            const __half2 h0 = __floats2half2_rn(s * a.x * g.x, s * a.y * g.y);
            const __half2 h1 = __floats2half2_rn(s * a.z * g.z, s * a.w * g.w);
            u.x = *reinterpret_cast<const uint32_t *>(&h0);
            u.y = *reinterpret_cast<const uint32_t *>(&h1);
        }
        return u;
    };
    out[tid]       = pack4(a0, ga0);
    out[tid + 256] = pack4(a1, ga1);
#else
    GGML_UNUSED_VARS(dst, state, my_recv_base, peer_recv_base, slice_bytes, rank, nt_tok, state_inc, active,
        pf, hp, gamma, xn_16_ptr, rs_ptr, eps);
    NO_DEVICE_CODE;
#endif
}

template <typename BaseT>
static __device__ __forceinline__ float ar1_df2_base_to_f32(BaseT v) {
    return (float) v;
}

template <>
__device__ __forceinline__ float ar1_df2_base_to_f32<nv_bfloat16>(nv_bfloat16 v) {
    return __bfloat162float(v);
}

// Fused 2-rank P2P LL AllReduce + DFlash2 conv_finish + residual ADD + RMS_NORM + MUL(gamma).
// Grid = (8, 1, 1), block = (256, 1, 1): 1 CTA per token t in [0..nt_tok-1] (n_embd == 2048).
// Each CTA writes its local slice to BOTH peer_recv[slot*2+rank][t] and the unused local half
// my_recv[slot*2+rank][t], so CTA t+1 can read local[t] + peer[t] from my_recv with zero race
// even if norm_dst aliases dst! 100% bit-exact with standalone AR + dflash2_conv_add_rms_mul_f32.
template <typename BaseT>
static __global__ void __launch_bounds__(256)
k_ar1_ll_p2p_2rank_dflash2_conv_norm(
        float * dst, uint32_t * state,
        char * my_recv_base, char * peer_recv_base,
        const size_t slice_bytes, const int rank, const int nt_tok, const int state_inc, const int active,
        const ar1_prefetch pf,
        const float * projected,
        const BaseT * __restrict__ base,
        const float * residual,
        const float * __restrict__ gamma,
        float * add_dst,
        float * norm_dst,
        const int64_t n_groups,
        const int32_t side,
        const int32_t group_size,
        const int32_t block_size,
        const float eps,
        const int write_add,
        const int needs_barrier) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    constexpr int N_EMBD = 2048;
    constexpr int NL_TOK = (N_EMBD + 2) / 3; // 683 lines/tok

    const int tid  = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int t    = (int) blockIdx.x;

    __shared__ uint64_t s_token;
    __shared__ float    s_sq[8];
    __shared__ float    s_p[256];
    __shared__ __align__(16) float s_cur[N_EMBD];
    __shared__ __align__(16) float s_prev[N_EMBD];

    if (tid == 0) {
        s_token = ar1_next_token64(&state[26], (uint32_t) state_inc);
    }
    __syncthreads();
    const uint64_t token   = s_token;
    const uint32_t token32 = (uint32_t) token;
    const uint32_t slot    = (uint32_t) (token % (uint64_t) GGML_CUDA_AR1_SLOTS);
    if (t == 0) {
        ar1_ll_scrub_idle_p2p_2rank(&state[28], &state[32], my_recv_base, peer_recv_base, slice_bytes,
            rank, slot, token, (uint32_t) (nt_tok * NL_TOK), tid, 256);
    }
    if (t >= nt_tok) {
        return;
    }

    const float * p_row = projected + (int64_t) t * (4 * n_groups) + (int64_t) side * 2 * n_groups;
    if (tid < (int) (2 * n_groups)) {
        s_p[tid] = p_row[tid];
    }

    const float tag = __uint_as_float(0x7FC00000u | (token32 & 0x3FFFFFu));
    const float * dst_t = dst + (size_t) t * N_EMBD;
    float4 * peer_send = (float4 *) (peer_recv_base + ((size_t) slot * 2 + (size_t) rank) * slice_bytes) + (size_t) t * NL_TOK;
    float4 * my_loc_w  = (float4 *) (my_recv_base   + ((size_t) slot * 2 + (size_t) rank) * slice_bytes) + (size_t) t * NL_TOK;
    const float4 * my_peer_cur  = (const float4 *) (my_recv_base + ((size_t) slot * 2 + (size_t) (1 - rank)) * slice_bytes) + (size_t) t * NL_TOK;
    const bool has_prev = (t % block_size) != 0;
    const float4 * my_peer_prev = has_prev ? (my_peer_cur - NL_TOK) : nullptr;
    const float4 * my_loc_prev  = has_prev ? (my_loc_w    - NL_TOK) : nullptr;

    float c0[3], c1[3], c2[3];
#pragma unroll
    for (int it = 0; it < 3; ++it) {
        const int l = tid + it * 256;
        if (l < NL_TOK) {
            const float v0 = (active && 3 * l + 0 < N_EMBD) ? dst_t[3 * l + 0] : 0.0f;
            const float v1 = (active && 3 * l + 1 < N_EMBD) ? dst_t[3 * l + 1] : 0.0f;
            const float v2 = (active && 3 * l + 2 < N_EMBD) ? dst_t[3 * l + 2] : 0.0f;
            c0[it] = v0; c1[it] = v1; c2[it] = v2;
            const float4 line = make_float4(v0, v1, v2, tag);
            ar1_st_line(peer_send + l, line);
            if (t + 1 < nt_tok && ((t + 1) % block_size) != 0) {
                ar1_st_line(my_loc_w + l, line);
            }
        }
    }
    if (t == 0) {
#pragma unroll
        for (int j = 0; j < AR1_PF_MAX; j++) {
            ggml_cuda_prefetch_l2(pf.p[j], pf.bytes[j]);
        }
    }

#pragma unroll
    for (int it = 0; it < 3; ++it) {
        const int l = tid + it * 256;
        if (l < NL_TOK) {
            float4 o = ar1_ld_line(my_peer_cur + l);
            while (__float_as_int(o.w) != __float_as_int(tag)) {
                __nanosleep(10);
                o = ar1_ld_line(my_peer_cur + l);
            }
            const float r0 = (rank == 0) ? (c0[it] + o.x) : (o.x + c0[it]);
            const float r1 = (rank == 0) ? (c1[it] + o.y) : (o.y + c1[it]);
            const float r2 = (rank == 0) ? (c2[it] + o.z) : (o.z + c2[it]);
            if (3 * l + 0 < N_EMBD) { s_cur[3 * l + 0] = r0; }
            if (3 * l + 1 < N_EMBD) { s_cur[3 * l + 1] = r1; }
            if (3 * l + 2 < N_EMBD) { s_cur[3 * l + 2] = r2; }

            if (has_prev) {
                float4 lp = ar1_ld_line(my_loc_prev + l);
                while (__float_as_int(lp.w) != __float_as_int(tag)) {
                    __nanosleep(10);
                    lp = ar1_ld_line(my_loc_prev + l);
                }
                float4 op = ar1_ld_line(my_peer_prev + l);
                while (__float_as_int(op.w) != __float_as_int(tag)) {
                    __nanosleep(10);
                    op = ar1_ld_line(my_peer_prev + l);
                }
                const float p0 = (rank == 0) ? (lp.x + op.x) : (op.x + lp.x);
                const float p1 = (rank == 0) ? (lp.y + op.y) : (op.y + lp.y);
                const float p2 = (rank == 0) ? (lp.z + op.z) : (op.z + lp.z);
                if (3 * l + 0 < N_EMBD) { s_prev[3 * l + 0] = p0; }
                if (3 * l + 1 < N_EMBD) { s_prev[3 * l + 1] = p1; }
                if (3 * l + 2 < N_EMBD) { s_prev[3 * l + 2] = p2; }
            }
        }
    }
    __syncthreads();

    if (needs_barrier && nt_tok > 1) {
        uint64_t * ll_df2_bar = ar1_state_u64(state, 36);
        if (tid == 0) {
            asm volatile("st.release.gpu.global.u64 [%0], %1;"
                :: "l"(&ll_df2_bar[t]), "l"((unsigned long long) token) : "memory");
        }
        if (tid < nt_tok) {
            unsigned long long v = 0ULL;
            do {
                asm volatile("ld.acquire.gpu.global.u64 %0, [%1];"
                    : "=l"(v) : "l"(&ll_df2_bar[tid]) : "memory");
            } while ((uint64_t) v != token);
        }
        __syncthreads();
    }

    const int64_t row_off = (int64_t) t * N_EMBD;
    const BaseT * b_row   = base + (int64_t) side * 2 * N_EMBD;
    const float * r_row   = residual + row_off;
    float       * a_row   = add_dst  + row_off;
    float       * n_row   = norm_dst + row_off;

    const int gshift = ((group_size & (group_size - 1)) == 0) ? (__ffs(group_size) - 1) : -1;
    float y_reg[8];
    float sq = 0.0f;
#pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int ch    = it * 256 + tid;
        const int group = (gshift >= 0) ? (ch >> gshift) : (ch / group_size);
        const float k0   = __fadd_rn(ar1_df2_base_to_f32(b_row[ch]), s_p[group]);
        const float k1   = __fadd_rn(ar1_df2_base_to_f32(b_row[ch + N_EMBD]), s_p[group + n_groups]);
        const float prev = has_prev ? s_prev[ch] : 0.0f;
        const float cv   = __fadd_rn(__fmul_rn(k0, s_cur[ch]), __fmul_rn(k1, prev));
        const float y    = cv + r_row[ch];
        if (write_add) {
            a_row[ch] = y;
        }
        y_reg[it]        = y;
        sq              += y * y;
    }
    sq = warp_reduce_sum(sq);
    if (lane == 0) { s_sq[warp] = sq; }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_sq[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) { s_sq[0] = rsqrtf(v * (1.0f / (float) N_EMBD) + eps); }
    }
    __syncthreads();
    const float scale = s_sq[0];
#pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int ch = it * 256 + tid;
        n_row[ch] = y_reg[it] * scale * gamma[ch];
    }
#else
    GGML_UNUSED_VARS(dst, state, my_recv_base, peer_recv_base, slice_bytes, rank, nt_tok, state_inc, active,
        pf, projected, base, residual, gamma, add_dst, norm_dst, n_groups, side, group_size, block_size, eps,
        write_add, needs_barrier);
    NO_DEVICE_CODE;
#endif
}

// Fast 2-rank direct P2P VRAM push-to-peer LL AllReduce:
// Uses zero-fence 16-byte tagged lines (3 floats + quiet-NaN token tag) directly into peer VRAM,
// hardcoded 2-rank pointers (0 bytes local stack spill vs 128B for generic ar1_bases), and
// register-cached local values (<= 64 KiB) so Phase 2 never re-reads dst from DRAM/L2.
// Accumulates in strict rank order (rank 0 + rank 1) for 100% bit-exact FP32 parity.
static __global__ void __launch_bounds__(AR1_LL_THREADS)
k_ar1_ll_p2p_2rank(float * __restrict__ dst, uint32_t * state,
        char * my_recv_base, char * peer_recv_base,
        const size_t slice_bytes, const int rank, const int n, const int active,
        const ar1_prefetch pf) {
#if __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    __shared__ uint64_t s_token;
    if (threadIdx.x == 0) {
        s_token = ar1_next_token64(&state[26], (uint32_t) (AR1_MB_BLOCKS / AR1_LL_BLOCKS));
    }
    __syncthreads();
    const uint64_t token = s_token;
    const uint32_t slot  = (uint32_t) (token % (uint64_t) GGML_CUDA_AR1_SLOTS);
    const float tag = __uint_as_float(0x7FC00000u | ((uint32_t) token & 0x3FFFFFu));
    const int   nl  = (n + 2) / 3;
    if (blockIdx.x == 0) {
        ar1_ll_scrub_idle_p2p_2rank(&state[28], &state[32], my_recv_base, peer_recv_base, slice_bytes,
            rank, slot, token, (uint32_t) nl, (int) threadIdx.x, AR1_LL_THREADS);
    }
    const int   t0  = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    const int   nt  = (int) gridDim.x * (int) blockDim.x;

    float4 * peer_dst     = (float4 *) (peer_recv_base + ((size_t) slot * 2 + (size_t) rank) * slice_bytes);
    const float4 * my_src = (const float4 *) (my_recv_base + ((size_t) slot * 2 + (size_t) (1 - rank)) * slice_bytes);

    if (nl <= 4 * nt) {
        float c0[4], c1[4], c2[4];
        int n_cached = 0;
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int l = t0 + it * nt;
            if (l < nl) {
                const float v0 = (active && 3 * l + 0 < n) ? dst[3 * l + 0] : 0.0f;
                const float v1 = (active && 3 * l + 1 < n) ? dst[3 * l + 1] : 0.0f;
                const float v2 = (active && 3 * l + 2 < n) ? dst[3 * l + 2] : 0.0f;
                c0[it] = v0; c1[it] = v1; c2[it] = v2;
                ar1_st_line(peer_dst + l, make_float4(v0, v1, v2, tag));
                ++n_cached;
            }
        }
#pragma unroll
        for (int j = 0; j < AR1_PF_MAX; j++) {
            ggml_cuda_prefetch_l2(pf.p[j], pf.bytes[j]);
        }
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            if (it < n_cached) {
                const int l = t0 + it * nt;
                float4 o = ar1_ld_line(my_src + l);
                while (__float_as_int(o.w) != __float_as_int(tag)) {
                    __nanosleep(10);
                    o = ar1_ld_line(my_src + l);
                }
                const float r0 = (rank == 0) ? (c0[it] + o.x) : (o.x + c0[it]);
                const float r1 = (rank == 0) ? (c1[it] + o.y) : (o.y + c1[it]);
                const float r2 = (rank == 0) ? (c2[it] + o.z) : (o.z + c2[it]);
                if (3 * l + 0 < n) dst[3 * l + 0] = r0;
                if (3 * l + 1 < n) dst[3 * l + 1] = r1;
                if (3 * l + 2 < n) dst[3 * l + 2] = r2;
            }
        }
    } else {
        for (int l = t0; l < nl; l += nt) {
            const float v0 = (active && 3 * l + 0 < n) ? dst[3 * l + 0] : 0.0f;
            const float v1 = (active && 3 * l + 1 < n) ? dst[3 * l + 1] : 0.0f;
            const float v2 = (active && 3 * l + 2 < n) ? dst[3 * l + 2] : 0.0f;
            ar1_st_line(peer_dst + l, make_float4(v0, v1, v2, tag));
        }
#pragma unroll
        for (int j = 0; j < AR1_PF_MAX; j++) {
            ggml_cuda_prefetch_l2(pf.p[j], pf.bytes[j]);
        }
        for (int l = t0; l < nl; l += nt) {
            float4 o = ar1_ld_line(my_src + l);
            while (__float_as_int(o.w) != __float_as_int(tag)) {
                __nanosleep(10);
                o = ar1_ld_line(my_src + l);
            }
            const float v0 = (active && 3 * l + 0 < n) ? dst[3 * l + 0] : 0.0f;
            const float v1 = (active && 3 * l + 1 < n) ? dst[3 * l + 1] : 0.0f;
            const float v2 = (active && 3 * l + 2 < n) ? dst[3 * l + 2] : 0.0f;
            if (3 * l + 0 < n) dst[3 * l + 0] = (rank == 0) ? (v0 + o.x) : (o.x + v0);
            if (3 * l + 1 < n) dst[3 * l + 1] = (rank == 0) ? (v1 + o.y) : (o.y + v1);
            if (3 * l + 2 < n) dst[3 * l + 2] = (rank == 0) ? (v2 + o.z) : (o.z + v2);
        }
    }
#else
    GGML_UNUSED_VARS(dst, state, my_recv_base, peer_recv_base, slice_bytes, rank, n, active, pf);
    NO_DEVICE_CODE;
#endif
}

// Direct P2P VRAM push-to-peer LL AllReduce: each rank pushes 16-byte tagged lines (3 floats + NaN tag)
// directly into every peer's local VRAM via NVLink/PCIe P2P posted writes, then polls its own local VRAM
// and sums in strict rank order (0..n_ranks-1) for 100% bit-exact FP32 results across all ranks.
static __global__ void __launch_bounds__(AR1_LL_THREADS)
k_ar1_ll_p2p(float * __restrict__ dst, uint32_t * state, const ar1_bases p2p, const size_t slice_bytes,
        const int n_ranks, const int rank, const int n, const int active, const ar1_prefetch pf) {
#if __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    __shared__ uint64_t s_token;
    if (threadIdx.x == 0) {
        s_token = ar1_next_token64(&state[26], (uint32_t) (AR1_MB_BLOCKS / AR1_LL_BLOCKS));
    }
    __syncthreads();
    const uint64_t token = s_token;
    const uint32_t slot  = (uint32_t) (token % (uint64_t) GGML_CUDA_AR1_SLOTS);
    const float tag = __uint_as_float(0x7FC00000u | ((uint32_t) token & 0x3FFFFFu));
    const int   nl  = (n + 2) / 3;
    if (blockIdx.x == 0) {
        ar1_ll_scrub_idle_p2p_nrank(&state[28], &state[32], p2p, slice_bytes, n_ranks,
            rank, slot, token, (uint32_t) nl, (int) threadIdx.x, AR1_LL_THREADS);
    }
    const int   t0  = blockIdx.x * blockDim.x + threadIdx.x;
    const int   nt  = gridDim.x * blockDim.x;

    // Phase 1: push own slice directly into each peer's local VRAM buffer
    for (int l = t0; l < nl; l += nt) {
        const float v0 = (active && 3 * l + 0 < n) ? dst[3 * l + 0] : 0.0f;
        const float v1 = (active && 3 * l + 1 < n) ? dst[3 * l + 1] : 0.0f;
        const float v2 = (active && 3 * l + 2 < n) ? dst[3 * l + 2] : 0.0f;
        const float4 line = make_float4(v0, v1, v2, tag);
#pragma unroll
        for (int r = 0; r < AR1_LL_MAX_RANKS; r++) {
            if (r < n_ranks && r != rank) {
                ar1_st_line(ar1_p2p_slot_slice(p2p.p[r], slice_bytes, n_ranks, slot, rank) + l, line);
            }
        }
    }

    // Overlap next-subgraph L2 weight prefetch while peer writes travel over NVLink/P2P
#pragma unroll
    for (int j = 0; j < AR1_PF_MAX; j++) {
        ggml_cuda_prefetch_l2(pf.p[j], pf.bytes[j]);
    }

    // Phase 2: poll local VRAM receive slots and accumulate in strict rank order
    char * my_buf = p2p.p[rank];
    for (int l = t0; l < nl; l += nt) {
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;
#pragma unroll
        for (int r = 0; r < AR1_LL_MAX_RANKS; r++) {
            if (r == rank) {
                if (active) {
                    if (3 * l + 0 < n) acc0 += dst[3 * l + 0];
                    if (3 * l + 1 < n) acc1 += dst[3 * l + 1];
                    if (3 * l + 2 < n) acc2 += dst[3 * l + 2];
                }
            } else if (r < n_ranks) {
                const float4 * src = ar1_p2p_slot_slice(my_buf, slice_bytes, n_ranks, slot, r) + l;
                float4 o = ar1_ld_line(src);
                while (__float_as_int(o.w) != __float_as_int(tag)) {
                    __nanosleep(10);
                    o = ar1_ld_line(src);
                }
                acc0 += o.x;
                acc1 += o.y;
                acc2 += o.z;
            }
        }
        if (3 * l + 0 < n) dst[3 * l + 0] = acc0;
        if (3 * l + 1 < n) dst[3 * l + 1] = acc1;
        if (3 * l + 2 < n) dst[3 * l + 2] = acc2;
    }
#else
    GGML_UNUSED_VARS(dst, state, p2p, slice_bytes, n_ranks, rank, n, active, pf);
    NO_DEVICE_CODE;
#endif
}

// 2-rank P2P LL merge for vocab-sharded TOP_K + GET_ROWS (top_k <= 16).
// Each rank pushes its local (val, global_idx) pairs (16 bytes/entry with inline tag) to peer VRAM,
// polls its own receive buffer, merges 2 * top_k <= 32 candidates per row via 1-warp register bitonic
// sort with deterministic (val desc, global_idx asc) tie-breaking, and writes the global top-K
// values and indices back in place to `unary` and `cands`.
static __global__ void __launch_bounds__(256)
k_ar1_ll_p2p_2rank_topk_merge(
        float   * __restrict__ unary,
        int32_t * __restrict__ cands,
        uint32_t * state,
        char    * my_recv_base,
        char    * peer_recv_base,
        const size_t slice_bytes,
        const int rank,
        const int32_t rank_offset,
        const int top_k,
        const int nrows,
        const ar1_prefetch pf) {
#if __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    const int tid  = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ uint64_t s_token;
    if (tid == 0) {
        s_token = ar1_next_token64(&state[26], (uint32_t) AR1_MB_BLOCKS);
    }
    __syncthreads();
    const uint64_t token = s_token;
    const uint32_t slot  = (uint32_t) (token % (uint64_t) GGML_CUDA_AR1_SLOTS);
    const float tag = __uint_as_float(0x7FC00000u | ((uint32_t) token & 0x3FFFFFu));

    float4       * peer_lines = (float4 *)       (peer_recv_base + ((size_t) slot * 2 + (size_t) rank) * slice_bytes);
    const float4 * my_lines   = (const float4 *) (my_recv_base   + ((size_t) slot * 2 + (size_t) (1 - rank)) * slice_bytes);

    const int total = nrows * top_k;
    ar1_ll_scrub_idle_p2p_2rank(&state[28], &state[32], my_recv_base, peer_recv_base, slice_bytes,
        rank, slot, token, (uint32_t) total, tid, 256);
    for (int idx = tid; idx < total; idx += 256) {
        float v = unary[idx];
        if (isnan(v)) {
            v = -INFINITY;
        }
        const int32_t g = cands[idx] + rank_offset;
        ar1_st_line(peer_lines + idx, make_float4(v, __int_as_float(g), 0.0f, tag));
    }
    // Barrier before any warp merges and overwrites unary/cands in-place so warps still
    // publishing rows via the flat-thread loop never read merged values or double-add rank_offset.
    __syncthreads();

#pragma unroll
    for (int j = 0; j < AR1_PF_MAX; j++) {
        ggml_cuda_prefetch_l2(pf.p[j], pf.bytes[j]);
    }

    auto beats = [] __device__ (float va, int32_t ga, float vb, int32_t gb) -> bool {
        if (va != vb) {
            return va > vb;
        }
        return ga < gb;
    };

    for (int row = warp; row < nrows; row += 8) {
        float   my_v = -INFINITY;
        int32_t my_g = 0x7FFFFFFF;
        if (lane < top_k) {
            my_v = unary[row * top_k + lane];
            if (isnan(my_v)) {
                my_v = -INFINITY;
            }
            my_g = cands[row * top_k + lane] + rank_offset;
        } else if (lane < 2 * top_k) {
            const int idx = row * top_k + (lane - top_k);
            float4 o = ar1_ld_line(my_lines + idx);
            while (__float_as_int(o.w) != __float_as_int(tag)) {
                __nanosleep(10);
                o = ar1_ld_line(my_lines + idx);
            }
            my_v = o.x;
            my_g = __float_as_int(o.y);
        }

        // 32-lane Batcher bitonic sort descending by (my_v, -my_g) -> lanes 0..top_k-1 hold global top-K.
#pragma unroll
        for (int k = 2; k <= 32; k <<= 1) {
            const bool dir = ((lane & k) == 0);
#pragma unroll
            for (int j = k >> 1; j > 0; j >>= 1) {
                const float   ov = __shfl_xor_sync(0xFFFFFFFFu, my_v, j);
                const int32_t og = __shfl_xor_sync(0xFFFFFFFFu, my_g, j);
                const bool lo = ((lane & j) == 0);
                const bool want_max = (lo == dir);
                const bool take_other = want_max ? beats(ov, og, my_v, my_g) : beats(my_v, my_g, ov, og);
                if (take_other) {
                    my_v = ov;
                    my_g = og;
                }
            }
        }

        if (lane < top_k) {
            unary[row * top_k + lane] = my_v;
            cands[row * top_k + lane] = my_g;
        }
    }
#else
    GGML_UNUSED_VARS(unary, cands, state, my_recv_base, peer_recv_base, slice_bytes, rank, rank_offset, top_k, nrows, pf);
    NO_DEVICE_CODE;
#endif
}

// grid-strided over lines: a thread owns the floats of its lines, so it publishes, reduces and overwrites them
// without any barrier
static __global__ void __launch_bounds__(AR1_LL_THREADS)
k_ar1_ll(float * __restrict__ dst, uint32_t * state, const ar1_bases bases, const size_t host_ll_bytes,
        const int n_ranks, const int rank, const int n, const int active, const ar1_prefetch pf, const int lean) {
#if __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    __shared__ uint64_t s_token;
    if (threadIdx.x == 0) {
        s_token = ar1_next_token64(&state[68], (uint32_t) (AR1_MB_BLOCKS / AR1_LL_BLOCKS));
    }
    __syncthreads();
    const uint64_t token = s_token;
    const uint32_t slot  = (uint32_t) (token % (uint64_t) GGML_CUDA_AR1_SLOTS);
    const float tag = __uint_as_float(0x7FC00000u | ((uint32_t) token & 0x3FFFFFu));
    const int   nl  = (n + 2) / 3;
    if (blockIdx.x == 0) {
        ar1_ll_scrub_idle_host(&state[16], &state[20], bases, host_ll_bytes, rank, slot, token, (uint32_t) nl, (int) threadIdx.x, AR1_LL_THREADS);
    }
    const int   t0  = blockIdx.x * blockDim.x + threadIdx.x;
    const int   nt  = gridDim.x * blockDim.x;

    float4 * mine = ar1_slice(bases, host_ll_bytes, slot, rank);
    for (int l = t0; l < nl; l += nt) {
        float v[3];
        for (int k = 0; k < 3; k++) {
            v[k] = active && 3 * l + k < n ? dst[3 * l + k] : 0.0f;
        }
        ar1_st_line(mine + l, make_float4(v[0], v[1], v[2], tag));
    }
    // after publishing, so the prefetches do not delay the peers
#pragma unroll
    for (int j = 0; j < AR1_PF_MAX; j++) {
        ggml_cuda_prefetch_l2(pf.p[j], pf.bytes[j]);
    }
    // warp-uniform trip count, so the lean wait below can use warp votes
    const int lane = threadIdx.x % WARP_SIZE;
    for (int b = t0 - lane; b < nl; b += nt) {
        const int  l     = b + lane;
        const bool valid = l < nl;
        float4 o[AR1_LL_MAX_RANKS];
#pragma unroll
        for (int r = 0; r < AR1_LL_MAX_RANKS; r++) {
            if (valid && r < n_ranks && r != rank) {
                o[r] = ar1_ld_line(ar1_slice(bases, host_ll_bytes, slot, r) + l);
            }
        }
        // sum in rank order from zero, like the flag-based kernel, so every rank gets bit-identical results
        float acc[3] = { 0.0f, 0.0f, 0.0f };
#pragma unroll
        for (int r = 0; r < AR1_LL_MAX_RANKS; r++) {
            if (r == rank) {
                for (int k = 0; k < 3; k++) {
                    acc[k] += active && valid && 3 * l + k < n ? dst[3 * l + k] : 0.0f;
                }
            } else if (r < n_ranks) {
                const float4 * src = ar1_slice(bases, host_ll_bytes, slot, r) + l;
                if (lean) {
                    // EXP: one waiting lane per warp polls and the rest reload once its line is in. A peer's warp
                    // publishes these 32 lines with one coalesced store, so they land together; every lane polling
                    // instead keeps ~12 GB/s of host reads in flight per waiting device, which starves the host
                    // reads of a device staging expert copies (2 pollers: 62 -> 92 us per 1.4 MiB matrix).
                    bool ready = !valid || __float_as_int(o[r].w) == __float_as_int(tag);
                    for (unsigned pending; (pending = __ballot_sync(0xffffffff, !ready)) != 0; ) {
                        const int leader = __ffs(pending) - 1;
                        if (lane == leader) {
                            do {
                                __nanosleep(20);
                                o[r] = ar1_ld_line(src);
                            } while (__float_as_int(o[r].w) != __float_as_int(tag));
                        }
                        __syncwarp();
                        if (!ready && lane != leader) {
                            o[r] = ar1_ld_line(src);
                        }
                        ready = !valid || __float_as_int(o[r].w) == __float_as_int(tag);
                    }
                } else if (valid) {
                    while (__float_as_int(o[r].w) != __float_as_int(tag)) {
                        __nanosleep(20);
                        o[r] = ar1_ld_line(src);
                    }
                }
                if (valid) {
                    acc[0] += o[r].x; acc[1] += o[r].y; acc[2] += o[r].z;
                }
            }
        }
        for (int k = 0; valid && k < 3 && 3 * l + k < n; k++) {
            dst[3 * l + k] = acc[k];
        }
    }
#else
    GGML_UNUSED_VARS(dst, state, bases, host_ll_bytes, n_ranks, rank, n, active, pf, lean);
    NO_DEVICE_CODE;
#endif
}

// Multi-megabyte messages (prompt processing). GPU-initiated stores to mapped host memory run at ~3 GB/s
// while kernel loads reach ~18 GB/s and a copy-engine memcpy runs at PCIe rate, so the slice is published
// with a D2H memcpy issued by the host between two kernels (stream-ordered, capturable):
//   k_ar1_mb_begin  (1 block)  token; wait until every peer is done with the previous large message
//   cudaMemcpyAsync D2H        dst -> own slice in the dedicated large-message slot (zeros if inactive)
//   k_ar1_mb_reduce (16 blocks) publish, wait peers, reduce-scatter chunk `rank` in place, publish, wait,
//                              gather; the last block of a phase (per-launch device counter) sets the flag
// Large messages use their own slot (index GGML_CUDA_AR1_SLOTS) so they never share memory with the small
// pipelined ones, and the host cannot know a token under graph replay, so there is exactly one such slot:
// consecutive large reduces are serialized by the begin kernel's wait. All blocks must be co-resident.
static constexpr uint32_t AR1_MB_SLOT = (uint32_t) GGML_CUDA_AR1_SLOTS;

static __global__ void k_ar1_mb_begin(char * base, uint32_t * state, const size_t data_bytes,
        const int n_ranks, const int rank) {
    if (threadIdx.x != 0) {
        return;
    }
    const uint64_t token = ar1_next_mb_token64(&state[2]);
    *ar1_state_u64(state, 4) = token;
    const uint64_t prev = *ar1_state_u64(state, 6); // previous large-message token (0 = none)
    *ar1_state_u64(state, 6) = token;
    if (prev != 0ULL) {
        for (int r = 0; r < n_ranks; r++) {
            if (r == rank) continue;
            ar1_spin(ar1_flag(base, data_bytes, n_ranks, AR1_MB_SLOT, r, 1), prev);
        }
    }
}

// BF16 payload variant (GGML_CUDA_AR1_BF16=1): the shard is converted to BF16 on the device, published as
// half the bytes, reduce-scattered with F32 accumulation into a BF16 chunk, and gathered back to F32.
// Halves the host reads and the memcpy of every multi-MB reduce at the cost of BF16 rounding of the
// summands (what the NCCL path did for large tensors).
static __device__ __forceinline__ float4 ar1_bf16x4_to_f32(uint2 v) {
    return make_float4(__bfloat162float(__ushort_as_bfloat16((unsigned short) (v.x & 0xFFFF))),
                       __bfloat162float(__ushort_as_bfloat16((unsigned short) (v.x >> 16))),
                       __bfloat162float(__ushort_as_bfloat16((unsigned short) (v.y & 0xFFFF))),
                       __bfloat162float(__ushort_as_bfloat16((unsigned short) (v.y >> 16))));
}
static __device__ __forceinline__ uint2 ar1_f32_to_bf16x4(float4 v) {
    uint2 r;
    r.x = (unsigned int) __bfloat16_as_ushort(__float2bfloat16_rn(v.x)) | ((unsigned int) __bfloat16_as_ushort(__float2bfloat16_rn(v.y)) << 16);
    r.y = (unsigned int) __bfloat16_as_ushort(__float2bfloat16_rn(v.z)) | ((unsigned int) __bfloat16_as_ushort(__float2bfloat16_rn(v.w)) << 16);
    return r;
}
static __global__ void k_ar1_f32_to_bf16(const float4 * __restrict__ src, uint2 * __restrict__ dst, const int n4) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        dst[i] = ar1_f32_to_bf16x4(src[i]);
    }
}

static __global__ void __launch_bounds__(AR1_THREADS)
k_ar1_mb_reduce_bf16(float4 * __restrict__ dst, char * base, const ar1_bases bases, uint32_t * state,
        const size_t data_bytes, const size_t max_bytes,
        const int n_ranks, const int rank, const int n4) {
    const uint64_t token = *ar1_state_u64(state, 4);
    const uint32_t slot  = AR1_MB_SLOT;
    const int nb    = gridDim.x;
    const int b     = blockIdx.x;

    if (threadIdx.x == 0) {
        if (b == 0) {
            ar1_store_flag(ar1_flag(base, data_bytes, n_ranks, slot, rank, 0), token);
        }
        for (int r = 0; r < n_ranks; r++) {
            ar1_spin(ar1_flag(base, data_bytes, n_ranks, slot, r, 0), token);
        }
        __threadfence();
    }
    __syncthreads();

    uint2 * mine = (uint2 *) ar1_slice(bases, max_bytes, slot, rank);
    const int q  = (n4 + n_ranks - 1) / n_ranks;
    const int c0 = rank * q;
    const int c1 = min(c0 + q, n4);
    for (int i = c0 + b * AR1_THREADS + threadIdx.x; i < c1; i += nb * AR1_THREADS) {
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int r = 0; r < n_ranks; r++) {
            const float4 o = ar1_bf16x4_to_f32(__ldcv((const uint2 *) ar1_slice(bases, max_bytes, slot, r) + i));
            acc.x += o.x; acc.y += o.y; acc.z += o.z; acc.w += o.w;
        }
        mine[i] = ar1_f32_to_bf16x4(acc);
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        if (atomicAdd(&state[24], 1u) % (uint32_t) nb == (uint32_t) (nb - 1)) {
            ar1_store_flag(ar1_flag(base, data_bytes, n_ranks, slot, rank, 2), token);
        }
        for (int r = 0; r < n_ranks; r++) {
            ar1_spin(ar1_flag(base, data_bytes, n_ranks, slot, r, 2), token);
        }
        __threadfence();
    }
    __syncthreads();

    for (int i = b * AR1_THREADS + threadIdx.x; i < n4; i += nb * AR1_THREADS) {
        dst[i] = ar1_bf16x4_to_f32(__ldcv((const uint2 *) ar1_slice(bases, max_bytes, slot, i / q) + i));
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        if (atomicAdd(&state[25], 1u) % (uint32_t) nb == (uint32_t) (nb - 1)) {
            ar1_store_flag(ar1_flag(base, data_bytes, n_ranks, slot, rank, 1), token);
        }
    }
}

static __global__ void __launch_bounds__(AR1_THREADS)
k_ar1_mb_reduce(float4 * __restrict__ dst, char * base, const ar1_bases bases, uint32_t * state,
        const size_t data_bytes, const size_t max_bytes,
        const int n_ranks, const int rank, const int n4) {
    const uint64_t token = *ar1_state_u64(state, 4);
    const uint32_t slot  = AR1_MB_SLOT;
    const int nb    = gridDim.x;
    const int b     = blockIdx.x;

    // the memcpy that published this rank's slice completed before this kernel started (stream order)
    if (threadIdx.x == 0) {
        if (b == 0) {
            ar1_store_flag(ar1_flag(base, data_bytes, n_ranks, slot, rank, 0), token);
        }
        for (int r = 0; r < n_ranks; r++) {
            ar1_spin(ar1_flag(base, data_bytes, n_ranks, slot, r, 0), token);
        }
        __threadfence();
    }
    __syncthreads();

    // reduce this block's part of chunk `rank` in place (position `rank` of the own slice is read by nobody else)
    float4 * mine = ar1_slice(bases, max_bytes, slot, rank);
    const int q  = (n4 + n_ranks - 1) / n_ranks;
    const int c0 = rank * q;
    const int c1 = min(c0 + q, n4);
    for (int i = c0 + b * AR1_THREADS + threadIdx.x; i < c1; i += nb * AR1_THREADS) {
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int r = 0; r < n_ranks; r++) {
            const float4 o = __ldcv(ar1_slice(bases, max_bytes, slot, r) + i);
            acc.x += o.x; acc.y += o.y; acc.z += o.z; acc.w += o.w;
        }
        mine[i] = acc;
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        // per-launch counter: every launch adds exactly nb, so the block that brings the count to a multiple
        // of nb is this launch's last
        if (atomicAdd(&state[24], 1u) % (uint32_t) nb == (uint32_t) (nb - 1)) {
            ar1_store_flag(ar1_flag(base, data_bytes, n_ranks, slot, rank, 2), token);
        }
        for (int r = 0; r < n_ranks; r++) {
            ar1_spin(ar1_flag(base, data_bytes, n_ranks, slot, r, 2), token);
        }
        __threadfence();
    }
    __syncthreads();

    // gather the reduced chunks, this block's range
    for (int i = b * AR1_THREADS + threadIdx.x; i < n4; i += nb * AR1_THREADS) {
        dst[i] = __ldcv(ar1_slice(bases, max_bytes, slot, i / q) + i);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        if (atomicAdd(&state[25], 1u) % (uint32_t) nb == (uint32_t) (nb - 1)) {
            ar1_store_flag(ar1_flag(base, data_bytes, n_ranks, slot, rank, 1), token);
        }
    }
}

// First-touch placement: fault the pages in from a thread pinned to the CPUs of `node` (sysfs cpulist), so the
// default local-allocation policy puts them on that node. Returns false if the node's CPUs cannot be used.
static bool ar1_first_touch_on_node(void * p, size_t bytes, int node) {
    char path[128];
    snprintf(path, sizeof(path), "/sys/devices/system/node/node%d/cpulist", node);
    FILE * f = fopen(path, "r");
    if (f == nullptr) {
        return false;
    }
    char list[1024] = {};
    const bool got = fgets(list, sizeof(list), f) != nullptr;
    fclose(f);
    if (!got) {
        return false;
    }
    cpu_set_t set;
    CPU_ZERO(&set);
    int n_cpus = 0;
    for (char * tok = strtok(list, ",\n"); tok != nullptr; tok = strtok(nullptr, ",\n")) {
        int a = 0, b = 0;
        if (sscanf(tok, "%d-%d", &a, &b) == 2) {
            for (int c = a; c <= b && c < CPU_SETSIZE; c++) { CPU_SET(c, &set); n_cpus++; }
        } else if (sscanf(tok, "%d", &a) == 1 && a < CPU_SETSIZE) {
            CPU_SET(a, &set); n_cpus++;
        }
    }
    if (n_cpus == 0) {
        return false;
    }
    bool ok = false;
    std::thread([&]() {
        if (sched_setaffinity(0, sizeof(set), &set) != 0) {
            return;
        }
        memset(p, 0, bytes);
        ok = true;
    }).join();
    return ok;
}

// NUMA node of a CUDA device via sysfs (-1 when unknown or NUMA-less)
static int ar1_gpu_numa_node(int device) {
    char bus_id[32] = {};
    if (cudaDeviceGetPCIBusId(bus_id, sizeof(bus_id), ggml_cuda_info().devices[device].physical_device) != cudaSuccess) {
        (void) cudaGetLastError();
        return -1;
    }
    for (char * c = bus_id; *c; c++) {
        *c = (char) tolower((unsigned char) *c);
    }
    char path[128];
    snprintf(path, sizeof(path), "/sys/bus/pci/devices/%s/numa_node", bus_id);
    FILE * f = fopen(path, "r");
    if (f == nullptr) {
        return -1;
    }
    int node = -1;
    if (fscanf(f, "%d", &node) != 1) {
        node = -1;
    }
    fclose(f);
    return node;
}

static bool ar1_parse_strict_size(const char * s, size_t & out) {
    if (s == nullptr || !isdigit((unsigned char) *s)) {
        return false;
    }
    errno = 0;
    char * end = nullptr;
    const unsigned long long val = strtoull(s, &end, 10);
    if (errno == ERANGE || end == s || *end != '\0' ||
            val > (unsigned long long) std::numeric_limits<size_t>::max()) {
        return false;
    }
    out = (size_t) val;
    return true;
}

static size_t ar1_parse_env_size(const char * name, size_t default_val) {
    const char * s = getenv(name);
    if (s == nullptr) {
        return default_val;
    }
    size_t val = 0;
    if (!ar1_parse_strict_size(s, val)) {
        GGML_LOG_WARN("%s: ignoring invalid %s='%s', using %zu\n", __func__, name, s, default_val);
        return default_val;
    }
    return val;
}

static bool ar1_add_checked(size_t a, size_t b, size_t & out) {
    if (a > std::numeric_limits<size_t>::max() - b) {
        return false;
    }
    out = a + b;
    return true;
}

static bool ar1_mul_checked(size_t a, size_t b, size_t & out) {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a) {
        return false;
    }
    out = a * b;
    return true;
}

static bool ar1_round_up_checked(size_t v, size_t align, size_t & out) {
    if (align == 0) {
        return false;
    }
    size_t tmp = 0;
    if (!ar1_add_checked(v, align - 1, tmp)) {
        return false;
    }
    out = (tmp / align) * align;
    return true;
}

// Maximum tensor byte size admitted by oneshot kernels so signed int counts n = nbytes/4,
// n4 = nbytes/16, and 3 * ((n + 2) / 3) never overflow int32_t.
static constexpr size_t AR1_MAX_SUPPORTED_BYTES = ((size_t) (INT_MAX - 3) / 16) * 16;

static size_t ar1_ll_max_bytes() {
    static const size_t ll_max = ar1_parse_env_size("GGML_CUDA_AR1_LL", (size_t) 1024 * 1024);
    return ll_max;
}

template <typename KernelT>
static bool ar1_kernel_compiled_arch_at_least(int cc, int min_arch, KernelT kernel) {
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < min_arch) {
        return false;
    }
#ifdef __CUDA_ARCH_LIST__
    if (ggml_cuda_highest_compiled_arch(cc) < min_arch) {
        return false;
    }
#endif
    // Verify the actual loaded kernel's compiled PTX virtual architecture (fails closed even on
    // builds without __CUDA_ARCH_LIST__, e.g. compute_75 PTX JITed on sm_86 hardware).
    cudaFuncAttributes attr = {};
    if (cudaFuncGetAttributes(&attr, kernel) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return attr.ptxVersion > 0 && attr.ptxVersion * 10 >= min_arch;
}

ggml_cuda_ar_oneshot * ggml_cuda_ar_oneshot_init(const int * devices, size_t n_devices, size_t max_bytes) {
    if (n_devices < 2 || n_devices > (size_t) GGML_CUDA_AR1_MAX_RANKS) {
        return nullptr;
    }
    if (max_bytes == 0 || max_bytes > AR1_MAX_SUPPORTED_BYTES) {
        GGML_LOG_WARN("%s: declining unsupported max_bytes=%zu (supported 1..%zu)\n",
                      __func__, max_bytes, AR1_MAX_SUPPORTED_BYTES);
        return nullptr;
    }
    // Oneshot kernels spin on peer publication flags/tags; decline completely if any two logical
    // ranks map to the same physical GPU so the communicator uses its non-spinning fallback
    // (avoids SM oversubscription deadlock on both multiblock and single-block paths).
    for (size_t i = 0; i < n_devices; i++) {
        const int pi = ggml_cuda_info().devices[devices[i]].physical_device;
        for (size_t j = i + 1; j < n_devices; j++) {
            if (pi == ggml_cuda_info().devices[devices[j]].physical_device) {
                return nullptr;
            }
        }
    }
    for (size_t i = 0; i < n_devices; i++) {
        ggml_cuda_set_device(devices[i]);
        const int cc = ggml_cuda_info().devices[devices[i]].cc;
        if (!ar1_kernel_compiled_arch_at_least(cc, GGML_CUDA_CC_VOLTA, k_ar1_allreduce)) {
            return nullptr; // __nanosleep / Volta+ PTX
        }
    }
    const long page_l = sysconf(_SC_PAGESIZE);
    if (page_l <= 0) {
        return nullptr;
    }
    const size_t page = (size_t) page_l;

    // Validate all slot/pitch/page arithmetic with overflow checking BEFORE any allocation.
    size_t aligned_max = 0;
    if (!ar1_round_up_checked(max_bytes, 16, aligned_max) || aligned_max > AR1_MAX_SUPPORTED_BYTES) {
        return nullptr;
    }
    const size_t ll_cap_msg   = std::min(aligned_max, ar1_ll_max_bytes());
    const size_t ll_raw_bytes = (ll_cap_msg > 0) ? (((ll_cap_msg / 4) + 2) / 3) * 16 : 0;
    size_t ll_aligned = 0;
    if (!ar1_round_up_checked(ll_raw_bytes, GGML_CUDA_AR1_LINE, ll_aligned)) {
        return nullptr;
    }
    const size_t host_ll_bytes = std::min(aligned_max, ll_aligned);

    size_t sb_mb_bytes = 0, host_ll_offset = 0, host_ll_total = 0, raw_slice_bytes = 0, slice_bytes = 0;
    if (!ar1_mul_checked((size_t) (GGML_CUDA_AR1_SLOTS + 1), aligned_max, sb_mb_bytes) ||
            !ar1_round_up_checked(sb_mb_bytes, GGML_CUDA_AR1_LINE, host_ll_offset) ||
            !ar1_mul_checked((size_t) GGML_CUDA_AR1_SLOTS, host_ll_bytes, host_ll_total) ||
            !ar1_add_checked(host_ll_offset, host_ll_total, raw_slice_bytes) ||
            !ar1_round_up_checked(raw_slice_bytes, page, slice_bytes)) {
        return nullptr;
    }

    auto * st = new ggml_cuda_ar_oneshot{};
    st->n_ranks        = (int) n_devices;
    st->max_bytes      = aligned_max;
    st->host_ll_bytes  = host_ll_bytes;
    st->host_ll_offset = host_ll_offset;
    st->slice_bytes    = slice_bytes;
    st->all_ampere     = true;
    st->mb_resident    = true;
    st->ll_max_resident_ctas     = INT_MAX;
    st->hc_f4_max_resident_ctas  = INT_MAX;
    st->hc_ll_max_resident_ctas  = INT_MAX;
    st->df2_f4_max_resident_ctas = INT_MAX;
    st->df2_ll_max_resident_ctas = INT_MAX;
    for (size_t i = 0; i < n_devices; i++) {
        st->devices[i] = devices[i];
    }
    st->data_bytes = 0;
    st->flag_bytes = (size_t) (GGML_CUDA_AR1_SLOTS + 1) * n_devices * AR1_FLAGS_PER_RANK * GGML_CUDA_AR1_LINE;
    if (cudaHostAlloc(&st->host_base, st->flag_bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        (void) cudaGetLastError();
        delete st;
        return nullptr;
    }
    memset(st->host_base, 0, st->flag_bytes);
    // one slice block per rank on the NUMA node of its GPU (GGML_CUDA_AR1_NUMA=0 keeps plain pinned allocations).
    // Reserve dedicated Host LL slots after the SB+MB region so raw SB F32 payloads never share bytes with LL tags.
    static const bool numa_slices = getenv("GGML_CUDA_AR1_NUMA") == nullptr || atoi(getenv("GGML_CUDA_AR1_NUMA")) != 0;
    for (size_t r = 0; r < n_devices; r++) {
        const int node = numa_slices ? ar1_gpu_numa_node(devices[r]) : -1;
        void * p = nullptr;
        if (node >= 0) {
            p = mmap(nullptr, st->slice_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (p != MAP_FAILED) {
                unsigned long mask[16] = {};
                mask[node / 64] = 1UL << (node % 64);
                long ok = syscall(SYS_mbind, p, st->slice_bytes, /*MPOL_BIND*/ 2, mask, sizeof(mask) * 8, 0);
                const int mbind_errno = errno;
                if (ok == 0) {
                    memset(p, 0, st->slice_bytes); // first touch on the bound node
                } else {
                    // mbind can be denied (containers): fall back to first-touch from a thread pinned to the node's CPUs
                    ok = ar1_first_touch_on_node(p, st->slice_bytes, node) ? 0 : -1;
                }
                cudaError_t reg = cudaSuccess;
                if (ok == 0) {
                    reg = cudaHostRegister(p, st->slice_bytes, cudaHostRegisterMapped | cudaHostRegisterPortable);
                }
                if (ok != 0 || reg != cudaSuccess) {
                    GGML_LOG_WARN("%s: rank %zu: NUMA placement unavailable (mbind: %s, first-touch: failed, cudaHostRegister: %s); using plain pinned memory\n",
                                  __func__, r, strerror(mbind_errno), reg != cudaSuccess ? cudaGetErrorString(reg) : "ok");
                    (void) cudaGetLastError();
                    munmap(p, st->slice_bytes);
                    p = nullptr;
                } else {
                    st->slice_mmapped[r] = true;
                }
            } else {
                p = nullptr;
            }
        }
        if (p == nullptr) {
            if (cudaHostAlloc(&p, st->slice_bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
                (void) cudaGetLastError();
                ggml_cuda_ar_oneshot_free(st);
                return nullptr;
            }
            memset(p, 0, st->slice_bytes);
        }
        st->host_slices[r] = p;
        if (numa_slices) {
            GGML_LOG_INFO("%s: rank %zu slice block on NUMA node %d (%s)\n", __func__, r, node, st->slice_mmapped[r] ? "bound" : "unbound");
        }
    }
    bool have_staging = true;
    for (size_t i = 0; i < n_devices; i++) {
        ggml_cuda_set_device(devices[i]);
        void * dptr = nullptr;
        if (cudaHostGetDevicePointer(&dptr, st->host_base, 0) != cudaSuccess ||
                cudaMalloc(&st->dev_state[i], ggml_cuda_ar_oneshot::DEV_STATE_WORDS * sizeof(uint32_t)) != cudaSuccess ||
                cudaMemset(st->dev_state[i], 0, ggml_cuda_ar_oneshot::DEV_STATE_WORDS * sizeof(uint32_t)) != cudaSuccess) {
            (void) cudaGetLastError();
            ggml_cuda_ar_oneshot_free(st);
            return nullptr;
        }
        const int cc  = ggml_cuda_info().devices[devices[i]].cc;
        const int nsm = ggml_cuda_info().devices[devices[i]].nsm;
        {
            // Multi-CTA LL kernels (AR1_LL_BLOCKS = 8 CTAs x 192 threads) spin on matching peer CTAs;
            // verify full-grid CTA co-residency on every distinct physical GPU or fall back to 1-CTA SB.
            int ll_h = 0, ll_p2p_nr = 0, ll_p2p_2r = 0, ll_hc_post = 0;
            if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&ll_h,       k_ar1_ll,                   AR1_LL_THREADS, 0) != cudaSuccess ||
                    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&ll_p2p_nr,  k_ar1_ll_p2p,               AR1_LL_THREADS, 0) != cudaSuccess ||
                    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&ll_p2p_2r,  k_ar1_ll_p2p_2rank,         AR1_LL_THREADS, 0) != cudaSuccess ||
                    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&ll_hc_post, k_ar1_ll_p2p_2rank_hc_post, AR1_LL_THREADS, 0) != cudaSuccess) {
                (void) cudaGetLastError();
                st->ll_max_resident_ctas = 0;
            } else {
                const int min_ll_blk = std::min(std::min(ll_h, ll_p2p_nr), std::min(ll_p2p_2r, ll_hc_post));
                st->ll_max_resident_ctas = std::min(st->ll_max_resident_ctas, nsm * min_ll_blk);
            }
        }
        if (st->all_ampere) {
            if (!ar1_kernel_compiled_arch_at_least(cc, GGML_CUDA_CC_AMPERE, k_ar1_ll_p2p_2rank_hc_norm<true>) ||
                    !ar1_kernel_compiled_arch_at_least(cc, GGML_CUDA_CC_AMPERE, k_ar1_ll_p2p_2rank_dflash2_conv_norm<float>)) {
                st->all_ampere = false;
                st->hc_f4_max_resident_ctas  = 0;
                st->hc_ll_max_resident_ctas  = 0;
                st->df2_f4_max_resident_ctas = 0;
                st->df2_ll_max_resident_ctas = 0;
            } else {
                int hc_f4_f16 = 0, hc_f4_bf16 = 0, hc_ll_f16 = 0, hc_ll_bf16 = 0;
                if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&hc_f4_f16,  k_ar1_f4_p2p_2rank_hc_norm<false>, 256, 0) != cudaSuccess ||
                        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&hc_f4_bf16, k_ar1_f4_p2p_2rank_hc_norm<true>,  256, 0) != cudaSuccess) {
                    (void) cudaGetLastError();
                    st->hc_f4_max_resident_ctas = 0;
                } else {
                    st->hc_f4_max_resident_ctas = std::min(st->hc_f4_max_resident_ctas, nsm * std::min(hc_f4_f16, hc_f4_bf16));
                }
                if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&hc_ll_f16,  k_ar1_ll_p2p_2rank_hc_norm<false>, 256, 0) != cudaSuccess ||
                        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&hc_ll_bf16, k_ar1_ll_p2p_2rank_hc_norm<true>,  256, 0) != cudaSuccess) {
                    (void) cudaGetLastError();
                    st->hc_ll_max_resident_ctas = 0;
                } else {
                    st->hc_ll_max_resident_ctas = std::min(st->hc_ll_max_resident_ctas, nsm * std::min(hc_ll_f16, hc_ll_bf16));
                }

                int f4_f16 = 0, f4_bf16 = 0, f4_f32 = 0;
                int ll_f16 = 0, ll_bf16 = 0, ll_f32 = 0;
                if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&f4_f16,  k_ar1_f4_p2p_2rank_dflash2_conv_norm<half>,        256, 0) != cudaSuccess ||
                        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&f4_bf16, k_ar1_f4_p2p_2rank_dflash2_conv_norm<nv_bfloat16>, 256, 0) != cudaSuccess ||
                        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&f4_f32,  k_ar1_f4_p2p_2rank_dflash2_conv_norm<float>,       256, 0) != cudaSuccess) {
                    (void) cudaGetLastError();
                    st->df2_f4_max_resident_ctas = 0;
                } else {
                    const int min_f4 = std::min(f4_f16, std::min(f4_bf16, f4_f32));
                    st->df2_f4_max_resident_ctas = std::min(st->df2_f4_max_resident_ctas, nsm * min_f4);
                }
                if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&ll_f16,  k_ar1_ll_p2p_2rank_dflash2_conv_norm<half>,        256, 0) != cudaSuccess ||
                        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&ll_bf16, k_ar1_ll_p2p_2rank_dflash2_conv_norm<nv_bfloat16>, 256, 0) != cudaSuccess ||
                        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&ll_f32,  k_ar1_ll_p2p_2rank_dflash2_conv_norm<float>,       256, 0) != cudaSuccess) {
                    (void) cudaGetLastError();
                    st->df2_ll_max_resident_ctas = 0;
                } else {
                    const int min_ll = std::min(ll_f16, std::min(ll_bf16, ll_f32));
                    st->df2_ll_max_resident_ctas = std::min(st->df2_ll_max_resident_ctas, nsm * min_ll);
                }
            }
        }
        if (st->mb_resident) {
            int max_blks_f32 = 0, max_blks_bf16 = 0;
            if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blks_f32, k_ar1_mb_reduce, AR1_THREADS, 0) != cudaSuccess ||
                    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blks_bf16, k_ar1_mb_reduce_bf16, AR1_THREADS, 0) != cudaSuccess) {
                (void) cudaGetLastError();
                st->mb_resident = false;
            } else if (nsm * std::min(max_blks_f32, max_blks_bf16) < AR1_MB_BLOCKS) {
                st->mb_resident = false;
            }
        }
        st->dev_base[i] = (char *) dptr;
        // BF16 staging for the large-message payload (optional: the F32 path is used without it)
        if (cudaMalloc((void **) &st->dev_stage[i], st->max_bytes / 2) != cudaSuccess) {
            (void) cudaGetLastError();
            st->dev_stage[i] = nullptr;
            have_staging = false;
        }
        for (size_t r = 0; r < n_devices; r++) {
            void * sptr = nullptr;
            if (cudaHostGetDevicePointer(&sptr, st->host_slices[r], 0) != cudaSuccess) {
                (void) cudaGetLastError();
                ggml_cuda_ar_oneshot_free(st);
                return nullptr;
            }
            st->dev_slices[i][r] = (char *) sptr;
        }
    }
    // Every rank must publish and read the same payload format. If any staging
    // allocation failed, release the others and use F32 on the whole communicator.
    if (!have_staging) {
        for (size_t i = 0; i < n_devices; i++) {
            if (st->dev_stage[i] != nullptr) {
                ggml_cuda_set_device(devices[i]);
                (void) cudaFree(st->dev_stage[i]);
                st->dev_stage[i] = nullptr;
            }
        }
    }
    // Enable direct P2P VRAM push-to-peer LL path when all participating physical GPUs support full-mesh P2P
    // (e.g., NVLink NV4/NV12 or P2P PCIe). Opt-out with GGML_CUDA_AR1_P2P=0.
    static const bool enable_p2p = getenv("GGML_CUDA_AR1_P2P") == nullptr || atoi(getenv("GGML_CUDA_AR1_P2P")) != 0;
    if (enable_p2p && n_devices >= 2 && n_devices <= (size_t) AR1_LL_MAX_RANKS) {
        bool all_p2p = true;
        for (size_t i = 0; i < n_devices && all_p2p; i++) {
            const int pi = ggml_cuda_info().devices[devices[i]].physical_device;
            for (size_t j = 0; j < n_devices && all_p2p; j++) {
                if (i == j) continue;
                const int pj = ggml_cuda_info().devices[devices[j]].physical_device;
                int can = 0;
                if (pi == pj || cudaDeviceCanAccessPeer(&can, pi, pj) != cudaSuccess || !can) {
                    (void) cudaGetLastError();
                    all_p2p = false;
                }
            }
        }
        if (all_p2p) {
            bool enabled_ok = true;
            for (size_t i = 0; i < n_devices && enabled_ok; i++) {
                ggml_cuda_set_device(devices[i]);
                for (size_t j = 0; j < n_devices && enabled_ok; j++) {
                    if (i == j) continue;
                    const int pj = ggml_cuda_info().devices[devices[j]].physical_device;
                    cudaError_t pe = cudaDeviceEnablePeerAccess(pj, 0);
                    if (pe != cudaSuccess && pe != cudaErrorPeerAccessAlreadyEnabled) {
                        (void) cudaGetLastError();
                        enabled_ok = false;
                    } else if (pe == cudaErrorPeerAccessAlreadyEnabled) {
                        (void) cudaGetLastError();
                    }
                }
            }
            if (enabled_ok) {
                const size_t p2p_slice = std::min(st->max_bytes, (size_t) 512 * 1024);
                const size_t total_per_dev = (size_t) GGML_CUDA_AR1_SLOTS * n_devices * p2p_slice;
                const size_t xn16_bytes = (size_t) 16 * 4 * 2048 * sizeof(uint16_t);
                const size_t rs_bytes   = (size_t) 16 * 4 * sizeof(float);
                bool alloc_ok = true;
                for (size_t i = 0; i < n_devices; i++) {
                    ggml_cuda_set_device(devices[i]);
                    if (cudaMalloc((void **) &st->p2p_recv[i], total_per_dev) != cudaSuccess ||
                            cudaMemset(st->p2p_recv[i], 0, total_per_dev) != cudaSuccess) {
                        (void) cudaGetLastError();
                        alloc_ok = false;
                        break;
                    }
                    if (n_devices == 2) {
                        if (cudaMalloc(&st->p2p_xn_16[i], xn16_bytes) != cudaSuccess ||
                                cudaMalloc((void **) &st->p2p_rs[i], rs_bytes) != cudaSuccess) {
                            (void) cudaGetLastError();
                            if (st->p2p_xn_16[i] != nullptr) { (void) cudaFree(st->p2p_xn_16[i]); st->p2p_xn_16[i] = nullptr; }
                            if (st->p2p_rs[i] != nullptr)    { (void) cudaFree(st->p2p_rs[i]);    st->p2p_rs[i]    = nullptr; }
                        }
                        const size_t f4_recv_bytes = (size_t) 2 * GGML_CUDA_AR1_F4_SLOTS * 16 * 2048 * sizeof(float);
                        if (cudaMalloc((void **) &st->p2p_f4_recv[i], f4_recv_bytes) != cudaSuccess ||
                                cudaMemset(st->p2p_f4_recv[i], 0, f4_recv_bytes) != cudaSuccess ||
                                cudaMalloc((void **) &st->p2p_f4_flag[i], 32 * sizeof(uint64_t)) != cudaSuccess ||
                                cudaMemset(st->p2p_f4_flag[i], 0, 32 * sizeof(uint64_t)) != cudaSuccess ||
                                cudaMalloc((void **) &st->p2p_f4_seq[i],  96 * sizeof(uint64_t)) != cudaSuccess ||
                                cudaMemset(st->p2p_f4_seq[i],  0, 96 * sizeof(uint64_t)) != cudaSuccess) {
                            (void) cudaGetLastError();
                            if (st->p2p_f4_recv[i] != nullptr) { (void) cudaFree(st->p2p_f4_recv[i]); st->p2p_f4_recv[i] = nullptr; }
                            if (st->p2p_f4_flag[i] != nullptr) { (void) cudaFree(st->p2p_f4_flag[i]); st->p2p_f4_flag[i] = nullptr; }
                            if (st->p2p_f4_seq[i]  != nullptr) { (void) cudaFree(st->p2p_f4_seq[i]);  st->p2p_f4_seq[i]  = nullptr; }
                        }
                    }
                }
                if (alloc_ok) {
                    st->use_p2p      = true;
                    st->p2p_ll_bytes = p2p_slice;
                    GGML_LOG_INFO("%s: enabled direct P2P VRAM push-to-peer LL AllReduce for %zu devices (%zu KiB/slice, %.2f MiB/GPU)\n",
                        __func__, n_devices, p2p_slice / 1024, total_per_dev / (1024.0 * 1024.0));
                } else {
                    for (size_t i = 0; i < n_devices; i++) {
                        ggml_cuda_set_device(devices[i]);
                        if (st->p2p_recv[i] != nullptr) {
                            (void) cudaFree(st->p2p_recv[i]);
                            st->p2p_recv[i] = nullptr;
                        }
                        if (st->p2p_xn_16[i] != nullptr) {
                            (void) cudaFree(st->p2p_xn_16[i]);
                            st->p2p_xn_16[i] = nullptr;
                        }
                        if (st->p2p_rs[i] != nullptr) {
                            (void) cudaFree(st->p2p_rs[i]);
                            st->p2p_rs[i] = nullptr;
                        }
                        if (st->p2p_f4_recv[i] != nullptr) {
                            (void) cudaFree(st->p2p_f4_recv[i]);
                            st->p2p_f4_recv[i] = nullptr;
                        }
                        if (st->p2p_f4_flag[i] != nullptr) {
                            (void) cudaFree(st->p2p_f4_flag[i]);
                            st->p2p_f4_flag[i] = nullptr;
                        }
                        if (st->p2p_f4_seq[i] != nullptr) {
                            (void) cudaFree(st->p2p_f4_seq[i]);
                            st->p2p_f4_seq[i] = nullptr;
                        }
                    }
                }
            }
        }
    }
    GGML_LOG_INFO("%s: one-shot host-memory AllReduce for %zu devices, up to %zu bytes per tensor\n", __func__, n_devices, st->max_bytes);
    return st;
}

void ggml_cuda_ar_oneshot_free(ggml_cuda_ar_oneshot * st) {
    if (st == nullptr) {
        return;
    }
    for (int i = 0; i < st->n_ranks; i++) {
        if (st->dev_state[i] != nullptr) {
            ggml_cuda_set_device(st->devices[i]);
            (void) cudaFree(st->dev_state[i]);
        }
        if (st->dev_stage[i] != nullptr) {
            ggml_cuda_set_device(st->devices[i]);
            (void) cudaFree(st->dev_stage[i]);
        }
        if (st->p2p_recv[i] != nullptr) {
            ggml_cuda_set_device(st->devices[i]);
            (void) cudaFree(st->p2p_recv[i]);
        }
        if (st->p2p_xn_16[i] != nullptr) {
            ggml_cuda_set_device(st->devices[i]);
            (void) cudaFree(st->p2p_xn_16[i]);
        }
        if (st->p2p_rs[i] != nullptr) {
            ggml_cuda_set_device(st->devices[i]);
            (void) cudaFree(st->p2p_rs[i]);
        }
        if (st->p2p_f4_recv[i] != nullptr) {
            ggml_cuda_set_device(st->devices[i]);
            (void) cudaFree(st->p2p_f4_recv[i]);
        }
        if (st->p2p_f4_flag[i] != nullptr) {
            ggml_cuda_set_device(st->devices[i]);
            (void) cudaFree(st->p2p_f4_flag[i]);
        }
        if (st->p2p_f4_seq[i] != nullptr) {
            ggml_cuda_set_device(st->devices[i]);
            (void) cudaFree(st->p2p_f4_seq[i]);
        }
    }
    for (int r = 0; r < st->n_ranks; r++) {
        if (st->host_slices[r] == nullptr) {
            continue;
        }
        if (st->slice_mmapped[r]) {
            (void) cudaHostUnregister(st->host_slices[r]);
            munmap(st->host_slices[r], st->slice_bytes);
        } else {
            (void) cudaFreeHost(st->host_slices[r]);
        }
    }
    if (st->host_base != nullptr) {
        (void) cudaFreeHost(st->host_base);
    }
    delete st;
}

static bool ar1_is_topk_merge_tensor(const ggml_tensor * t) {
    return t != nullptr && t->op == GGML_OP_GET_ROWS && t->type == GGML_TYPE_F32 &&
        t->ne[0] == 1 && ggml_is_contiguous(t) &&
        t->src[0] != nullptr && t->src[0]->type == GGML_TYPE_F32 && t->src[0]->ne[0] == 1 &&
        t->src[1] != nullptr && t->src[1]->op == GGML_OP_TOP_K &&
        t->src[1]->type == GGML_TYPE_I32 && ggml_is_contiguous(t->src[1]) &&
        t->ne[1] == t->src[1]->ne[0] && t->ne[2] == t->src[1]->ne[1] && t->ne[3] == t->src[1]->ne[2] &&
        t->ne[1] >= 1 && t->ne[1] <= 16 && t->ne[2] * t->ne[3] >= 1;
}

bool ggml_cuda_ar_oneshot_eligible(const ggml_cuda_ar_oneshot * st, ggml_tensor ** tensors) {
    if (st == nullptr || tensors[0] == nullptr || tensors[0]->type != GGML_TYPE_F32) {
        return false;
    }
    if (tensors[0]->op == GGML_OP_GET_ROWS) {
        if (!st->use_p2p || st->n_ranks != 2) {
            return false;
        }
        if (!ar1_is_topk_merge_tensor(tensors[0]) || !ar1_is_topk_merge_tensor(tensors[1])) {
            return false;
        }
        if (tensors[0]->ne[1] != tensors[1]->ne[1] ||
                tensors[0]->ne[2] * tensors[0]->ne[3] != tensors[1]->ne[2] * tensors[1]->ne[3]) {
            return false;
        }
        const int64_t nrows = tensors[0]->ne[2] * tensors[0]->ne[3];
        if (nrows < 1 || nrows > (int64_t) (INT_MAX / 16)) {
            return false;
        }
        const size_t total_lines = (size_t) tensors[0]->ne[1] * (size_t) nrows;
        return total_lines <= st->p2p_ll_bytes / 16;
    }
    const size_t nbytes = ggml_nbytes(tensors[0]);
    if (nbytes == 0 || nbytes > st->max_bytes || nbytes > AR1_MAX_SUPPORTED_BYTES || nbytes % 16 != 0) {
        return false;
    }
    for (int i = 0; i < st->n_ranks; i++) {
        if (tensors[i] == nullptr || tensors[i]->type != GGML_TYPE_F32 || ggml_nbytes(tensors[i]) != nbytes ||
                !ggml_is_contiguously_allocated(tensors[i]) || ((uintptr_t) tensors[i]->data & 0xF) != 0) {
            return false;
        }
    }
    return true;
}

static bool ar1_use_f4_mode_enabled(const ggml_cuda_ar_oneshot * st, int & ar1_f4_mode_out) {
    static const int ar1_f4_mode = []() {
        const char * e = getenv("GGML_CUDA_AR1_F4");
        return e ? atoi(e) : 0; // 0: f4 on T==1 only, 1: f4 on all T<=16, -1: disable f4
    }();
    ar1_f4_mode_out = ar1_f4_mode;
    return st->all_ampere && ar1_f4_mode >= 0 &&
           st->p2p_f4_recv[0] != nullptr && st->p2p_f4_recv[1] != nullptr &&
           st->p2p_f4_flag[0] != nullptr && st->p2p_f4_flag[1] != nullptr &&
           st->p2p_f4_seq[0]  != nullptr && st->p2p_f4_seq[1]  != nullptr;
}

static ar1_epi_kind ar1_negotiate_2rank_epilogue(
        const ggml_cuda_ar_oneshot * st,
        ggml_tensor ** tensors,
        int rank,
        const ggml_cgraph * const * next_all,
        const ggml_cgraph * const * cur_all,
        ar1_rank_epilogue_plan & my_plan_out) {
    my_plan_out = {};
    static const bool fuse_hc = getenv("GGML_CUDA_AR1_FUSE_HC") == nullptr || atoi(getenv("GGML_CUDA_AR1_FUSE_HC")) != 0;
    if (!fuse_hc || next_all == nullptr || next_all[0] == nullptr || next_all[1] == nullptr) {
        return AR1_EPI_NONE;
    }
    auto ar1_is_view = [](const ggml_tensor * t) -> bool {
        return t == nullptr || ggml_is_empty(t) ||
            t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE ||
            t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE ||
            (t->op == GGML_OP_NONE && t->view_src != nullptr);
    };
    auto ar1_next_non_view = [&](const ggml_cgraph * cg, int start) -> int {
        int idx = start;
        while (idx < cg->n_nodes && ar1_is_view(cg->nodes[idx])) {
            ++idx;
        }
        return idx;
    };
    auto ar1_ranges_overlap = [](const ggml_tensor * a, const ggml_tensor * b) -> bool {
        const uintptr_t a_lo = (uintptr_t) a->data;
        const uintptr_t a_hi = a_lo + ggml_nbytes(a);
        const uintptr_t b_lo = (uintptr_t) b->data;
        const uintptr_t b_hi = b_lo + ggml_nbytes(b);
        return a_lo < b_hi && b_lo < a_hi;
    };
    auto whole_graph_use_count = [](const ggml_cgraph * cur_r, const ggml_cgraph * next_r, const ggml_tensor * t) -> int {
        if (t == nullptr) {
            return -1;
        }
        if (next_r != nullptr && next_r->use_counts != nullptr) {
            const size_t pos = ggml_hash_find(&next_r->visited_hash_set, t);
            if (pos != GGML_HASHSET_FULL && ggml_bitset_get(next_r->visited_hash_set.used, pos)) {
                return next_r->use_counts[pos];
            }
        }
        if (cur_r != nullptr && cur_r->use_counts != nullptr) {
            const size_t pos = ggml_hash_find(&cur_r->visited_hash_set, t);
            if (pos != GGML_HASHSET_FULL && ggml_bitset_get(cur_r->visited_hash_set.used, pos)) {
                return cur_r->use_counts[pos];
            }
        }
        return -1;
    };
    auto sole_chain_to_boundary = [&](const ggml_cgraph * cur_r, const ggml_cgraph * next_r,
                                      const ggml_tensor * leaf, const ggml_tensor * boundary) -> bool {
        if (leaf == nullptr || boundary == nullptr || boundary->view_src != nullptr) {
            return false;
        }
        const ggml_tensor * t = leaf;
        for (int hop = 0; hop < 8 && t != nullptr; ++hop) {
            if ((t->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
                return false;
            }
            if (whole_graph_use_count(cur_r, next_r, t) != 1) {
                return false;
            }
            if (t == boundary) {
                return true;
            }
            if (!ar1_is_view(t) || t->view_src == nullptr || t->src[0] == nullptr) {
                return false;
            }
            t = t->src[0];
        }
        return false;
    };
    auto match_rank_epilogue = [&](int r, const ggml_tensor * tensor_r,
                                   const ggml_cgraph * cur_r, const ggml_cgraph * next_r) -> ar1_rank_epilogue_plan {
        ar1_rank_epilogue_plan p;
        if (tensor_r == nullptr || next_r == nullptr || next_r->n_nodes <= 0) {
            return p;
        }
        const int post_idx = ar1_next_non_view(next_r, 0);
        const ggml_tensor * post = (post_idx < next_r->n_nodes) ? next_r->nodes[post_idx] : nullptr;
        if (post != nullptr && post->op == GGML_OP_DSV4_HC_POST &&
                (post->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 &&
                post->src[0] != nullptr && post->src[1] != nullptr &&
                post->src[2] != nullptr && post->src[3] == nullptr &&
                post->type == GGML_TYPE_F32 && ggml_is_contiguous(post)) {
            const ggml_tensor * px   = post->src[0];
            const ggml_tensor * pres = post->src[1];
            const ggml_tensor * pinj = post->src[2];
            const int64_t ne0 = px->ne[0];
            const int64_t ne1 = px->ne[1];
            if (px->type == GGML_TYPE_F32 && pres->type == GGML_TYPE_F32 && pinj->type == GGML_TYPE_F32 &&
                    ggml_is_contiguous(px) && ggml_is_contiguous(pres) &&
                    px->data == tensor_r->data && ggml_nbytes(px) == ggml_nbytes(tensor_r) &&
                    ne0 > 0 && (ne0 % 4) == 0 && ne1 >= 1 && ne1 <= 16 &&
                    px->ne[2] == 1 && px->ne[3] == 1 &&
                    post->ne[0] == ne0 && post->ne[1] == 4 && post->ne[2] == ne1 && post->ne[3] == 1 &&
                    pres->ne[0] == ne0 && pres->ne[1] == 4 && pres->ne[2] == ne1 && pres->ne[3] == 1 &&
                    pinj->ne[0] == 4 && pinj->ne[1] == ne1 && pinj->ne[2] == 1 && pinj->ne[3] == 1 &&
                    (pinj->nb[0] % sizeof(float)) == 0 && (pinj->nb[1] % sizeof(float)) == 0 &&
                    (((uintptr_t) px->data & 15) == 0) &&
                    (post->data == pres->data || !ar1_ranges_overlap(post, pres)) &&
                    !ar1_ranges_overlap(post, px) && !ar1_ranges_overlap(post, pinj) &&
                    !ar1_ranges_overlap(pinj, tensor_r) && !ar1_ranges_overlap(pres, tensor_r)) {
                p.matched_post    = post;
                p.post_n_embd     = (int) ne0;
                p.post_nt         = (int) ne1;
                p.hp.res          = (const float *) pres->data;
                p.hp.inj          = (const float *) pinj->data;
                p.hp.dst          = (float *) post->data;
                p.hp.sp0          = (int64_t) (pinj->nb[0] / sizeof(float));
                p.hp.sp1          = (int64_t) (pinj->nb[1] / sizeof(float));
                p.hp.from_inject  = ggml_get_op_params_i32(post, 0) != 0 ? 1 : 0;
                p.hp.inject_scale = ggml_get_op_params_f32(post, 1);
                p.kind            = AR1_EPI_HC_POST;

                // Ampere-only fused AR + hc_post + 32-CTA hc_mix RMSNorm on T in [2..8], n_embd == 2048.
                if (st->all_ampere && p.post_nt >= 2) {
                    const int mix_idx = ar1_next_non_view(next_r, post_idx + 1);
                    const ggml_tensor * mix = (mix_idx < next_r->n_nodes) ? next_r->nodes[mix_idx] : nullptr;
                    if (mix != nullptr && mix->op == GGML_OP_DSV4_HC_MIX &&
                            (mix->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 &&
                            mix->src[2] != nullptr &&
                            (mix->src[2]->type == GGML_TYPE_F8_E4M3 || mix->src[2]->type == GGML_TYPE_BF16)) {
                        bool px_dead_after_post = sole_chain_to_boundary(cur_r, next_r, px, tensor_r);
                        if (px_dead_after_post) {
                            auto ar1_aliases_px = [&](const ggml_tensor * t) -> bool {
                                while (t != nullptr) {
                                    if (t == px || t == tensor_r) {
                                        return true;
                                    }
                                    t = t->view_src;
                                }
                                return false;
                            };
                            for (int k = post_idx + 1; k < next_r->n_nodes; ++k) {
                                const ggml_tensor * kn = next_r->nodes[k];
                                for (int s = 0; s < GGML_MAX_SRC; ++s) {
                                    if (ar1_aliases_px(kn->src[s])) {
                                        px_dead_after_post = false;
                                        break;
                                    }
                                }
                                if (!px_dead_after_post) { break; }
                            }
                        }
                        const bool norm_ok = px_dead_after_post &&
                            p.post_n_embd == 2048 && p.post_nt <= 8 &&
                            st->p2p_xn_16[r] != nullptr && st->p2p_rs[r] != nullptr &&
                            mix->src[0] != nullptr && mix->src[0]->data == post->data &&
                            mix->src[1] != nullptr && mix->src[1]->type == GGML_TYPE_F32 &&
                            ggml_is_contiguous(mix->src[1]) &&
                            mix->src[1]->ne[0] == 2048 && mix->src[1]->ne[1] == 4 &&
                            !ar1_ranges_overlap(mix->src[1], tensor_r) &&
                            !ar1_ranges_overlap(mix->src[1], post);
                        if (norm_ok) {
                            p.matched_mix      = mix;
                            p.matched_mix_bf16 = (mix->src[2]->type == GGML_TYPE_BF16);
                            p.kind             = AR1_EPI_HC_NORM;
                        } else {
                            p.matched_post = nullptr;
                            p.kind         = AR1_EPI_NONE;
                        }
                    }
                }
            }
        }

        // Ampere-only fused AR + DFlash2 conv_finish + ADD + RMS_NORM + MUL(gamma).
        if (st->all_ampere && p.matched_post == nullptr && next_r->n_nodes >= 4) {
            const int c_idx = ar1_next_non_view(next_r, 0);
            const ggml_tensor * conv = (c_idx < next_r->n_nodes) ? next_r->nodes[c_idx] : nullptr;
            if (conv != nullptr && conv->op == GGML_OP_DFLASH2_CONV &&
                    (conv->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 &&
                    (conv->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                    conv->src[0] != nullptr && conv->src[1] != nullptr && conv->src[2] != nullptr &&
                    conv->type == GGML_TYPE_F32 && ggml_is_contiguous(conv) &&
                    conv->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(conv->src[0]) &&
                    conv->src[0]->data == tensor_r->data &&
                    ggml_nbytes(conv->src[0]) == ggml_nbytes(tensor_r) &&
                    conv->ne[0] == 2048 && conv->ne[1] >= 1 && conv->ne[1] <= 8 &&
                    conv->ne[2] == 1 && conv->ne[3] == 1 &&
                    ggml_get_op_params_i32(conv, 1) >= 16 &&
                    (conv->src[2]->type == GGML_TYPE_F16 || conv->src[2]->type == GGML_TYPE_BF16 || conv->src[2]->type == GGML_TYPE_F32)) {
                const int a_idx = ar1_next_non_view(next_r, c_idx + 1);
                const int r_idx = (a_idx < next_r->n_nodes) ? ar1_next_non_view(next_r, a_idx + 1) : next_r->n_nodes;
                const int m_idx = (r_idx < next_r->n_nodes) ? ar1_next_non_view(next_r, r_idx + 1) : next_r->n_nodes;
                if (m_idx < next_r->n_nodes) {
                    const ggml_tensor * add = next_r->nodes[a_idx];
                    const ggml_tensor * rms = next_r->nodes[r_idx];
                    const ggml_tensor * mul = next_r->nodes[m_idx];
                    if (add->op == GGML_OP_ADD && rms->op == GGML_OP_RMS_NORM && mul->op == GGML_OP_MUL &&
                            (add->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 &&
                            (rms->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 &&
                            (mul->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 &&
                            (rms->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                            (add->src[0] == conv || add->src[1] == conv) &&
                            rms->src[0] == add &&
                            (mul->src[0] == rms || mul->src[1] == rms)) {
                        const ggml_tensor * res = (add->src[0] == conv) ? add->src[1] : add->src[0];
                        const ggml_tensor * gam = (mul->src[0] == rms)  ? mul->src[1] : mul->src[0];
                        bool dead_ok = sole_chain_to_boundary(cur_r, next_r, conv->src[0], tensor_r) &&
                                       whole_graph_use_count(cur_r, next_r, conv) == 1 &&
                                       whole_graph_use_count(cur_r, next_r, rms) == 1;
                        bool add_dead_in_graph = ((add->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) &&
                                                 whole_graph_use_count(cur_r, next_r, add) == 1;
                        auto aliases_any = [&](const ggml_tensor * t, const ggml_tensor * target) -> bool {
                            while (t != nullptr) {
                                if (t == target) { return true; }
                                t = t->view_src;
                            }
                            return false;
                        };
                        for (int k = c_idx + 1; k < next_r->n_nodes && dead_ok; ++k) {
                            const ggml_tensor * kn = next_r->nodes[k];
                            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                                if (aliases_any(kn->src[s], tensor_r) || aliases_any(kn->src[s], conv->src[0])) {
                                    dead_ok = false; break;
                                }
                                if (k != a_idx && aliases_any(kn->src[s], conv)) {
                                    dead_ok = false; break;
                                }
                                if (k != m_idx && aliases_any(kn->src[s], rms)) {
                                    dead_ok = false; break;
                                }
                                if (k != r_idx && aliases_any(kn->src[s], add)) {
                                    add_dead_in_graph = false;
                                }
                            }
                        }
                        // Reject rms_norm_inplace(add) when add is observable (output or later consumer),
                        // because the fused kernel writes raw sum to add rather than normalized values.
                        const bool rms_inplace_ok = !ar1_ranges_overlap(rms, add);
                        const bool add_aliased_to_mul = (add->data == mul->data && add_dead_in_graph);
                        const bool am_ok = !ar1_ranges_overlap(add, mul) || add_aliased_to_mul;
                        if (dead_ok && rms_inplace_ok && am_ok && res != nullptr && gam != nullptr &&
                                add->type == GGML_TYPE_F32 && res->type == GGML_TYPE_F32 &&
                                gam->type == GGML_TYPE_F32 && mul->type == GGML_TYPE_F32 &&
                                ggml_is_contiguous(res) && ggml_is_contiguous(add) &&
                                ggml_is_contiguous(gam) && ggml_is_contiguous(mul) &&
                                ggml_are_same_shape(conv, res) && ggml_are_same_shape(conv, add) &&
                                ggml_are_same_shape(conv, mul) &&
                                gam->ne[0] == 2048 && gam->ne[1] == 1 && gam->ne[2] == 1 && gam->ne[3] == 1 &&
                                !ar1_ranges_overlap(conv->src[1], tensor_r) &&
                                !ar1_ranges_overlap(conv->src[2], tensor_r) &&
                                !ar1_ranges_overlap(res, tensor_r) &&
                                !ar1_ranges_overlap(gam, tensor_r) &&
                                !ar1_ranges_overlap(add, conv->src[2]) &&
                                !ar1_ranges_overlap(add, gam) &&
                                (add->data == res->data || !ar1_ranges_overlap(add, res)) &&
                                !ar1_ranges_overlap(mul, conv->src[2]) &&
                                !ar1_ranges_overlap(mul, gam) &&
                                (mul->data == res->data || !ar1_ranges_overlap(mul, res))) {
                            p.kind             = AR1_EPI_DF2_CONV_NORM;
                            p.matched_df2_conv = conv;
                            p.matched_df2_add  = add;
                            p.matched_df2_rms  = rms;
                            p.matched_df2_mul  = mul;
                            p.df2_residual     = res;
                            p.df2_gamma        = gam;
                            p.df2_write_add    = add_aliased_to_mul ? 0 : 1;
                            p.df2_needs_bar    = (ar1_ranges_overlap(add, tensor_r) ||
                                                  ar1_ranges_overlap(mul, tensor_r) ||
                                                  ar1_ranges_overlap(add, conv->src[1]) ||
                                                  ar1_ranges_overlap(mul, conv->src[1])) ? 1 : 0;
                            p.df2_nt           = (int) conv->ne[1];
                            p.df2_group_size   = ggml_get_op_params_i32(conv, 1);
                        }
                    }
                }
            }
        }
        return p;
    };

    int ar1_f4_mode = 0;
    const bool use_f4_p2p = ar1_use_f4_mode_enabled(st, ar1_f4_mode);
    // Fused HC_NORM and DF2_CONV_NORM LL kernels pitch by 683 x 16B packets PER TOKEN
    // (not flat ceil(n/3) x 16B), so verify per-token padded footprint fits p2p_ll_bytes.
    constexpr size_t AR1_LL_2048_TOK_BYTES = (size_t) ((2048 + 2) / 3) * 16;

    const ggml_cgraph * cur0 = (cur_all != nullptr) ? cur_all[0] : nullptr;
    const ggml_cgraph * cur1 = (cur_all != nullptr) ? cur_all[1] : nullptr;
    const ar1_rank_epilogue_plan plan0 = match_rank_epilogue(0, tensors[0], cur0, next_all[0]);
    const ar1_rank_epilogue_plan plan1 = match_rank_epilogue(1, tensors[1], cur1, next_all[1]);
    my_plan_out = (rank == 0) ? plan0 : plan1;
    if (st->all_ampere && plan0.kind == AR1_EPI_HC_NORM && plan1.kind == AR1_EPI_HC_NORM &&
            plan0.post_nt == plan1.post_nt) {
        const bool hc_uses_f4 = use_f4_p2p &&
            (ar1_f4_mode > 0 ? (plan0.post_nt >= 1 && plan0.post_nt <= 16) : (plan0.post_nt == 1));
        if (hc_uses_f4) {
            if (st->hc_f4_max_resident_ctas >= 4 * plan0.post_nt) {
                return AR1_EPI_HC_NORM;
            }
        } else if ((size_t) plan0.post_nt * AR1_LL_2048_TOK_BYTES <= st->p2p_ll_bytes) {
            if (st->hc_ll_max_resident_ctas >= 32) {
                return AR1_EPI_HC_NORM;
            }
        }
        return (st->ll_max_resident_ctas >= AR1_LL_BLOCKS) ? AR1_EPI_HC_POST : AR1_EPI_NONE;
    }
    if (plan0.matched_post != nullptr && plan1.matched_post != nullptr &&
            plan0.post_n_embd == plan1.post_n_embd && plan0.post_nt == plan1.post_nt) {
        return (st->ll_max_resident_ctas >= AR1_LL_BLOCKS) ? AR1_EPI_HC_POST : AR1_EPI_NONE;
    }
    if (st->all_ampere && plan0.kind == AR1_EPI_DF2_CONV_NORM && plan1.kind == AR1_EPI_DF2_CONV_NORM &&
            plan0.df2_nt == plan1.df2_nt && plan0.df2_group_size == plan1.df2_group_size) {
        const bool df2_uses_f4 = use_f4_p2p &&
            (ar1_f4_mode > 0 ? (plan0.df2_nt >= 1 && plan0.df2_nt <= 16) : (plan0.df2_nt == 1)) &&
            (plan0.df2_group_size % 4) == 0;
        // Both disjoint and aliased multi-token DF2 kernels wait on peer/predecessor token CTAs
        // (and LL DF2 launches an 8-CTA grid with CTA-0 scrub + predecessor polling); symmetrically
        // require full-grid CTA co-residency on every rank before admitting the epilogue.
        if (df2_uses_f4) {
            if (st->df2_f4_max_resident_ctas >= plan0.df2_nt) {
                return AR1_EPI_DF2_CONV_NORM;
            }
        } else if ((size_t) plan0.df2_nt * AR1_LL_2048_TOK_BYTES <= st->p2p_ll_bytes) {
            if (st->df2_ll_max_resident_ctas >= 8) {
                return AR1_EPI_DF2_CONV_NORM;
            }
        }
    }
    return AR1_EPI_NONE;
}

static ar1_prepared_plan ar1_build_rank_plan(
        const ggml_cuda_ar_oneshot * st,
        ggml_tensor ** tensors,
        int rank,
        const ggml_cgraph * next,
        const ggml_cgraph * const * next_all,
        const ggml_cgraph * const * cur_all) {
    ar1_prepared_plan plan = {};
    plan.boundary     = tensors[rank];
    plan.boundary_ptr = tensors[rank]->data;
    plan.is_topk      = (tensors[0] != nullptr && tensors[0]->op == GGML_OP_GET_ROWS);

    static const bool prefetch = getenv("GGML_CUDA_AR1_PREFETCH") == nullptr || atoi(getenv("GGML_CUDA_AR1_PREFETCH")) != 0;
    if (plan.is_topk) {
        plan.pf          = ar1_prefetch_plan(prefetch ? next : nullptr, ggml_cuda_info().devices[st->devices[rank]].l2_size / 2);
        plan.topk_k      = (int) tensors[rank]->ne[1];
        plan.topk_nrows  = (int) (tensors[rank]->ne[2] * tensors[rank]->ne[3]);
        plan.topk_offset = (rank == 0) ? 0 : (int32_t) tensors[0]->src[0]->ne[1];
        plan.topk_cands  = (int32_t *) tensors[rank]->src[1]->data;
        plan.valid       = true;
        return plan;
    }

    plan.active = (tensors[rank]->flags & GGML_TENSOR_FLAG_COMPUTE) != 0;
    const size_t msg_bytes = ggml_nbytes(tensors[0]);
    GGML_ASSERT(msg_bytes <= AR1_MAX_SUPPORTED_BYTES && msg_bytes % 16 == 0);
    plan.n4     = (int) (msg_bytes / 16);
    plan.n      = plan.n4 * 4;
    // reduce-scatter mode from this message size on (GGML_CUDA_AR1_SCATTER=<bytes>, 0 = never)
    static const size_t scatter_from = ar1_parse_env_size("GGML_CUDA_AR1_SCATTER", (size_t) 32 * 1024);
    plan.scatter = scatter_from != 0 && msg_bytes >= scatter_from && plan.n4 >= st->n_ranks;
    // multi-block large-message path requires distinct physical devices with proven 32-CTA co-residency
    static const size_t mb_from = ar1_parse_env_size("GGML_CUDA_AR1_MB_FROM", (size_t) 1024 * 1024);
    plan.multi_block = st->mb_resident && msg_bytes > mb_from && plan.n4 >= st->n_ranks * AR1_MB_BLOCKS;

    const size_t ll_need     = (size_t) ((plan.n + 2) / 3) * 16;
    const bool   ll_8cta_ok  = (st->ll_max_resident_ctas >= AR1_LL_BLOCKS);
    const bool   can_p2p_2r  = st->use_p2p && st->n_ranks == 2 && ll_need <= st->p2p_ll_bytes;
    const bool   can_p2p_nr  = st->use_p2p && !can_p2p_2r && ll_need <= st->p2p_ll_bytes && ll_8cta_ok;
    const bool   can_host_ll = ll_need <= st->host_ll_bytes && ll_8cta_ok;
    plan.ll = !plan.multi_block && msg_bytes <= ar1_ll_max_bytes() &&
              st->n_ranks <= AR1_LL_MAX_RANKS && (can_p2p_2r || can_p2p_nr || can_host_ll);
    if (plan.ll) {
        plan.pf         = ar1_prefetch_plan(prefetch ? next : nullptr, ggml_cuda_info().devices[st->devices[rank]].l2_size / 2);
        plan.use_p2p_2r = can_p2p_2r;
        plan.use_p2p_nr = can_p2p_nr;
        if (plan.use_p2p_2r) {
            plan.agreed_kind = ar1_negotiate_2rank_epilogue(st, tensors, rank, next_all, cur_all, plan.epi);
            if (plan.agreed_kind == AR1_EPI_NONE && !ll_8cta_ok) {
                // Multi-CTA LL fallback (k_ar1_ll_p2p_2rank / k_ar1_ll) cannot co-reside all 8 CTAs;
                // decline LL completely so both ranks take the 1-CTA-per-GPU Host SB fallback.
                plan.ll          = 0;
                plan.use_p2p_2r  = false;
                plan.use_p2p_nr  = false;
            } else {
                plan.use_f4_p2p  = ar1_use_f4_mode_enabled(st, plan.ar1_f4_mode);
                if (plan.agreed_kind == AR1_EPI_HC_NORM) {
                    plan.hc_mix_gamma = (const float *) plan.epi.matched_mix->src[1]->data;
                    plan.hc_mix_eps   = ggml_get_op_params_f32(plan.epi.matched_mix, 0);
                } else if (plan.agreed_kind == AR1_EPI_DF2_CONV_NORM) {
                    plan.df2_proj      = (const float *) plan.epi.matched_df2_conv->src[1]->data;
                    plan.df2_base      = plan.epi.matched_df2_conv->src[2]->data;
                    plan.df2_base_type = plan.epi.matched_df2_conv->src[2]->type;
                    plan.df2_res_ptr   = (const float *) plan.epi.df2_residual->data;
                    plan.df2_gam_ptr   = (const float *) plan.epi.df2_gamma->data;
                    plan.df2_add_ptr   = (float *) plan.epi.matched_df2_add->data;
                    plan.df2_mul_ptr   = (float *) plan.epi.matched_df2_mul->data;
                    plan.df2_side      = ggml_get_op_params_i32(plan.epi.matched_df2_conv, 0);
                    plan.df2_block_sz  = ggml_get_op_params_i32(plan.epi.matched_df2_conv, 2);
                    memcpy(&plan.df2_eps, plan.epi.matched_df2_rms->op_params, sizeof(float));
                }
            }
        }
    }
    plan.valid = true;
    return plan;
}

static void ar1_materialize_rank_plan(
        const ggml_cuda_ar_oneshot * st,
        int rank,
        const ar1_prepared_plan & plan,
        cudaStream_t stream) {
    ggml_cuda_gdn_deferred_materialize_node(st->devices[rank], plan.boundary, stream);
    if (!plan.is_topk && plan.ll && plan.use_p2p_2r) {
        if (plan.agreed_kind == AR1_EPI_HC_NORM) {
            ggml_cuda_gdn_deferred_materialize_node(st->devices[rank], plan.epi.matched_post, stream);
            ggml_cuda_gdn_deferred_materialize_node(st->devices[rank], plan.epi.matched_mix, stream);
        } else if (plan.agreed_kind == AR1_EPI_HC_POST) {
            ggml_cuda_gdn_deferred_materialize_node(st->devices[rank], plan.epi.matched_post, stream);
        } else if (plan.agreed_kind == AR1_EPI_DF2_CONV_NORM) {
            ggml_cuda_gdn_deferred_materialize_node(st->devices[rank], plan.epi.matched_df2_conv, stream);
            ggml_cuda_gdn_deferred_materialize_node(st->devices[rank], plan.epi.matched_df2_add, stream);
            ggml_cuda_gdn_deferred_materialize_node(st->devices[rank], plan.epi.matched_df2_rms, stream);
            ggml_cuda_gdn_deferred_materialize_node(st->devices[rank], plan.epi.matched_df2_mul, stream);
        }
    }
}

bool ggml_cuda_ar_oneshot_prepare_rank(ggml_cuda_ar_oneshot * st, ggml_backend_t backend, ggml_tensor ** tensors, int rank,
        const ggml_cgraph * next, const ggml_cgraph * const * next_all, const ggml_cgraph * const * cur_all) {
    if (st == nullptr || rank < 0 || rank >= st->n_ranks) {
        return true;
    }
    st->prepared[rank] = {};
    if (!ggml_cuda_ar_oneshot_eligible(st, tensors)) {
        return true;
    }
    try {
        auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backend->context);
        GGML_ASSERT(cuda_ctx->device == st->devices[rank]);
        ggml_cuda_set_device(st->devices[rank]);
        cudaStream_t stream = cuda_ctx->stream();

        ar1_prepared_plan plan = ar1_build_rank_plan(st, tensors, rank, next, next_all, cur_all);
        ar1_materialize_rank_plan(st, rank, plan, stream);
        st->prepared[rank] = plan;
        return true;
    } catch (const std::bad_alloc &) {
        st->prepared[rank] = {};
        return false;
    }
}

void ggml_cuda_ar_oneshot_cancel_rank(ggml_cuda_ar_oneshot * st, int rank) {
    if (st != nullptr && rank >= 0 && rank < st->n_ranks) {
        st->prepared[rank] = {};
    }
}

// Every rank's launches go to that rank's own stream. When `consume_prepared` is true (v5 path),
// submission pops and uses the immutable per-phase plan frozen by prepare_rank before the cross-rank
// barrier without re-reading next_all/cur_all. Direct / legacy v2 callers pass `consume_prepared = false`
// so they never consume an abandoned staged plan from a mismatched caller.
bool ggml_cuda_ar_oneshot_allreduce_rank(ggml_cuda_ar_oneshot * st, ggml_backend_t backend, ggml_tensor ** tensors, int rank,
        const ggml_cgraph * next, const ggml_cgraph * const * next_all, const ggml_cgraph * const * cur_all,
        bool consume_prepared) {
    ar1_prepared_plan plan = {};
    bool have_frozen = false;
    if (consume_prepared) {
        plan = st->prepared[rank];
        st->prepared[rank] = {};
        have_frozen = plan.valid &&
            plan.boundary == tensors[rank] &&
            plan.boundary_ptr == tensors[rank]->data &&
            plan.is_topk == (tensors[0] != nullptr && tensors[0]->op == GGML_OP_GET_ROWS);
    }

    const int i = rank;
    auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backend->context);
    GGML_ASSERT(cuda_ctx->device == st->devices[i]);
    ggml_cuda_set_device(st->devices[i]);
    cudaStream_t stream = cuda_ctx->stream();
    auto * ar1_hc_state = ggml_cuda_ar1_fused_hc_get(*cuda_ctx);
    *ar1_hc_state = {};

    if (!have_frozen) {
        plan = ar1_build_rank_plan(st, tensors, i, next, next_all, cur_all);
        ar1_materialize_rank_plan(st, i, plan, stream);
    }

    if (plan.is_topk) {
        k_ar1_ll_p2p_2rank_topk_merge<<<1, 256, 0, stream>>>(
            (float *) plan.boundary_ptr,
            plan.topk_cands,
            st->dev_state[i],
            st->p2p_recv[i],
            st->p2p_recv[1 - i],
            st->p2p_ll_bytes,
            i, plan.topk_offset, plan.topk_k, plan.topk_nrows, plan.pf);
        CUDA_CHECK(cudaGetLastError());
        return true;
    }

    ar1_bases bases = {};
    for (int r = 0; r < st->n_ranks; r++) {
        bases.p[r] = st->dev_slices[i][r];
    }

    if (plan.multi_block) {
        // BF16 payload by default (GGML_CUDA_AR1_BF16=0 keeps F32): halves the host traffic of every
        // multi-MB reduce; the NCCL path rounded these tensors to BF16 as well
        static const bool bf16 = getenv("GGML_CUDA_AR1_BF16") == nullptr || atoi(getenv("GGML_CUDA_AR1_BF16")) != 0;
        k_ar1_mb_begin<<<1, 32, 0, stream>>>(st->dev_base[i], st->dev_state[i], st->data_bytes, st->n_ranks, i);
        // host address of the own slice (UVA resolves the direction); the memset uses the device alias
        char * slice_host = (char *) st->host_slices[i] + (size_t) AR1_MB_SLOT * st->max_bytes;
        char * slice_dev  = st->dev_slices[i][i] + (size_t) AR1_MB_SLOT * st->max_bytes;
        if (bf16 && st->dev_stage[i] != nullptr) {
            if (plan.active) {
                k_ar1_f32_to_bf16<<<(plan.n4 + 255) / 256, 256, 0, stream>>>((const float4 *) plan.boundary_ptr, (uint2 *) st->dev_stage[i], plan.n4);
                CUDA_CHECK(cudaMemcpyAsync(slice_host, st->dev_stage[i], (size_t) plan.n4 * 8, cudaMemcpyDefault, stream));
            } else {
                CUDA_CHECK(cudaMemsetAsync(slice_dev, 0, (size_t) plan.n4 * 8, stream));
            }
            k_ar1_mb_reduce_bf16<<<AR1_MB_BLOCKS, AR1_THREADS, 0, stream>>>(
                (float4 *) plan.boundary_ptr, st->dev_base[i], bases, st->dev_state[i],
                st->data_bytes, st->max_bytes, st->n_ranks, i, plan.n4);
        } else {
            if (plan.active) {
                CUDA_CHECK(cudaMemcpyAsync(slice_host, plan.boundary_ptr, (size_t) plan.n4 * 16, cudaMemcpyDefault, stream));
            } else {
                CUDA_CHECK(cudaMemsetAsync(slice_dev, 0, (size_t) plan.n4 * 16, stream));
            }
            k_ar1_mb_reduce<<<AR1_MB_BLOCKS, AR1_THREADS, 0, stream>>>(
                (float4 *) plan.boundary_ptr, st->dev_base[i], bases, st->dev_state[i],
                st->data_bytes, st->max_bytes, st->n_ranks, i, plan.n4);
        }
    } else if (plan.ll) {
        if (plan.use_p2p_2r) {
            const ar1_rank_epilogue_plan & my_plan = plan.epi;
            if (plan.agreed_kind == AR1_EPI_HC_NORM) {
                GGML_ASSERT(cuda_ctx->curr_stream_no == 0);
                const bool use_f4_hc = plan.use_f4_p2p &&
                    (plan.ar1_f4_mode > 0 ? (my_plan.post_nt >= 1 && my_plan.post_nt <= 16) : (my_plan.post_nt == 1));
                if (use_f4_hc) {
                    const dim3 grid_hc((unsigned) my_plan.post_nt, 4, 1);
                    if (my_plan.matched_mix_bf16) {
                        k_ar1_f4_p2p_2rank_hc_norm<true><<<grid_hc, 256, 0, stream>>>(
                            (const float *) plan.boundary_ptr,
                            st->p2p_f4_recv[i], st->p2p_f4_recv[1 - i],
                            st->p2p_f4_flag[i], st->p2p_f4_flag[1 - i],
                            st->p2p_f4_seq[i], i, plan.active, plan.pf,
                            my_plan.hp, plan.hc_mix_gamma,
                            st->p2p_xn_16[i], st->p2p_rs[i], plan.hc_mix_eps);
                    } else {
                        k_ar1_f4_p2p_2rank_hc_norm<false><<<grid_hc, 256, 0, stream>>>(
                            (const float *) plan.boundary_ptr,
                            st->p2p_f4_recv[i], st->p2p_f4_recv[1 - i],
                            st->p2p_f4_flag[i], st->p2p_f4_flag[1 - i],
                            st->p2p_f4_seq[i], i, plan.active, plan.pf,
                            my_plan.hp, plan.hc_mix_gamma,
                            st->p2p_xn_16[i], st->p2p_rs[i], plan.hc_mix_eps);
                    }
                } else {
                    const dim3 grid_hc(8, 4, 1);
                    const int state_inc = AR1_MB_BLOCKS / 32;
                    if (my_plan.matched_mix_bf16) {
                        k_ar1_ll_p2p_2rank_hc_norm<true><<<grid_hc, 256, 0, stream>>>(
                            (float *) plan.boundary_ptr, st->dev_state[i],
                            st->p2p_recv[i], st->p2p_recv[1 - i],
                            st->p2p_ll_bytes, i, my_plan.post_nt, state_inc, plan.active,
                            plan.pf, my_plan.hp, plan.hc_mix_gamma,
                            st->p2p_xn_16[i], st->p2p_rs[i], plan.hc_mix_eps);
                    } else {
                        k_ar1_ll_p2p_2rank_hc_norm<false><<<grid_hc, 256, 0, stream>>>(
                            (float *) plan.boundary_ptr, st->dev_state[i],
                            st->p2p_recv[i], st->p2p_recv[1 - i],
                            st->p2p_ll_bytes, i, my_plan.post_nt, state_inc, plan.active,
                            plan.pf, my_plan.hp, plan.hc_mix_gamma,
                            st->p2p_xn_16[i], st->p2p_rs[i], plan.hc_mix_eps);
                    }
                }
                ar1_hc_state->hc_post = my_plan.matched_post;
                ar1_hc_state->hc_mix  = my_plan.matched_mix;
                ar1_hc_state->xn_16   = st->p2p_xn_16[i];
                ar1_hc_state->rs      = st->p2p_rs[i];
                ar1_hc_state->is_bf16 = my_plan.matched_mix_bf16;
            } else if (plan.agreed_kind == AR1_EPI_HC_POST) {
                k_ar1_ll_p2p_2rank_hc_post<<<AR1_LL_BLOCKS, AR1_LL_THREADS, 0, stream>>>(
                    (float *) plan.boundary_ptr, st->dev_state[i],
                    st->p2p_recv[i], st->p2p_recv[1 - i],
                    st->p2p_ll_bytes, i, my_plan.post_n_embd, my_plan.post_nt, plan.active, plan.pf, my_plan.hp);
                ar1_hc_state->hc_post = my_plan.matched_post;
            } else if (plan.agreed_kind == AR1_EPI_DF2_CONV_NORM) {
                const int nt_df2         = my_plan.df2_nt;
                const int32_t group_size = my_plan.df2_group_size;
                const int64_t n_groups   = 2048 / group_size;
                const bool use_f4_df2 = plan.use_f4_p2p &&
                    (plan.ar1_f4_mode > 0 ? (nt_df2 >= 1 && nt_df2 <= 16) : (nt_df2 == 1)) &&
                    (group_size % 4) == 0;
                if (use_f4_df2) {
                    const size_t df2_f4_off = (size_t) GGML_CUDA_AR1_F4_SLOTS * 16 * 2048 * sizeof(float);
                    char * my_df2   = st->p2p_f4_recv[i]     + df2_f4_off;
                    char * peer_df2 = st->p2p_f4_recv[1 - i] + df2_f4_off;
                    if (plan.df2_base_type == GGML_TYPE_F16) {
                        k_ar1_f4_p2p_2rank_dflash2_conv_norm<half><<<(unsigned) nt_df2, 256, 0, stream>>>(
                            (const float *) plan.boundary_ptr,
                            my_df2, peer_df2,
                            st->p2p_f4_flag[i] + 16, st->p2p_f4_flag[1 - i] + 16,
                            st->p2p_f4_seq[i] + 64, i, nt_df2, plan.active, plan.pf,
                            plan.df2_proj, (const half *) plan.df2_base,
                            plan.df2_res_ptr, plan.df2_gam_ptr, plan.df2_add_ptr, plan.df2_mul_ptr,
                            n_groups, plan.df2_side, group_size, plan.df2_block_sz, plan.df2_eps,
                            my_plan.df2_write_add, my_plan.df2_needs_bar);
                    } else if (plan.df2_base_type == GGML_TYPE_BF16) {
                        k_ar1_f4_p2p_2rank_dflash2_conv_norm<nv_bfloat16><<<(unsigned) nt_df2, 256, 0, stream>>>(
                            (const float *) plan.boundary_ptr,
                            my_df2, peer_df2,
                            st->p2p_f4_flag[i] + 16, st->p2p_f4_flag[1 - i] + 16,
                            st->p2p_f4_seq[i] + 64, i, nt_df2, plan.active, plan.pf,
                            plan.df2_proj, (const nv_bfloat16 *) plan.df2_base,
                            plan.df2_res_ptr, plan.df2_gam_ptr, plan.df2_add_ptr, plan.df2_mul_ptr,
                            n_groups, plan.df2_side, group_size, plan.df2_block_sz, plan.df2_eps,
                            my_plan.df2_write_add, my_plan.df2_needs_bar);
                    } else {
                        k_ar1_f4_p2p_2rank_dflash2_conv_norm<float><<<(unsigned) nt_df2, 256, 0, stream>>>(
                            (const float *) plan.boundary_ptr,
                            my_df2, peer_df2,
                            st->p2p_f4_flag[i] + 16, st->p2p_f4_flag[1 - i] + 16,
                            st->p2p_f4_seq[i] + 64, i, nt_df2, plan.active, plan.pf,
                            plan.df2_proj, (const float *) plan.df2_base,
                            plan.df2_res_ptr, plan.df2_gam_ptr, plan.df2_add_ptr, plan.df2_mul_ptr,
                            n_groups, plan.df2_side, group_size, plan.df2_block_sz, plan.df2_eps,
                            my_plan.df2_write_add, my_plan.df2_needs_bar);
                    }
                } else {
                    const int state_inc = AR1_MB_BLOCKS / 8;
                    if (plan.df2_base_type == GGML_TYPE_F16) {
                        k_ar1_ll_p2p_2rank_dflash2_conv_norm<half><<<8, 256, 0, stream>>>(
                            (float *) plan.boundary_ptr, st->dev_state[i],
                            st->p2p_recv[i], st->p2p_recv[1 - i],
                            st->p2p_ll_bytes, i, nt_df2, state_inc, plan.active, plan.pf,
                            plan.df2_proj, (const half *) plan.df2_base,
                            plan.df2_res_ptr, plan.df2_gam_ptr, plan.df2_add_ptr, plan.df2_mul_ptr,
                            n_groups, plan.df2_side, group_size, plan.df2_block_sz, plan.df2_eps,
                            my_plan.df2_write_add, my_plan.df2_needs_bar);
                    } else if (plan.df2_base_type == GGML_TYPE_BF16) {
                        k_ar1_ll_p2p_2rank_dflash2_conv_norm<nv_bfloat16><<<8, 256, 0, stream>>>(
                            (float *) plan.boundary_ptr, st->dev_state[i],
                            st->p2p_recv[i], st->p2p_recv[1 - i],
                            st->p2p_ll_bytes, i, nt_df2, state_inc, plan.active, plan.pf,
                            plan.df2_proj, (const nv_bfloat16 *) plan.df2_base,
                            plan.df2_res_ptr, plan.df2_gam_ptr, plan.df2_add_ptr, plan.df2_mul_ptr,
                            n_groups, plan.df2_side, group_size, plan.df2_block_sz, plan.df2_eps,
                            my_plan.df2_write_add, my_plan.df2_needs_bar);
                    } else {
                        k_ar1_ll_p2p_2rank_dflash2_conv_norm<float><<<8, 256, 0, stream>>>(
                            (float *) plan.boundary_ptr, st->dev_state[i],
                            st->p2p_recv[i], st->p2p_recv[1 - i],
                            st->p2p_ll_bytes, i, nt_df2, state_inc, plan.active, plan.pf,
                            plan.df2_proj, (const float *) plan.df2_base,
                            plan.df2_res_ptr, plan.df2_gam_ptr, plan.df2_add_ptr, plan.df2_mul_ptr,
                            n_groups, plan.df2_side, group_size, plan.df2_block_sz, plan.df2_eps,
                            my_plan.df2_write_add, my_plan.df2_needs_bar);
                    }
                }
                ar1_hc_state->df2_conv = my_plan.matched_df2_conv;
                ar1_hc_state->df2_add  = my_plan.matched_df2_add;
                ar1_hc_state->df2_rms  = my_plan.matched_df2_rms;
                ar1_hc_state->df2_mul  = my_plan.matched_df2_mul;
            } else {
                k_ar1_ll_p2p_2rank<<<AR1_LL_BLOCKS, AR1_LL_THREADS, 0, stream>>>(
                    (float *) plan.boundary_ptr, st->dev_state[i],
                    st->p2p_recv[i], st->p2p_recv[1 - i],
                    st->p2p_ll_bytes, i, plan.n, plan.active, plan.pf);
            }
        } else if (plan.use_p2p_nr) {
            ar1_bases p2p = {};
            for (int r = 0; r < st->n_ranks; r++) {
                p2p.p[r] = st->p2p_recv[r];
            }
            k_ar1_ll_p2p<<<AR1_LL_BLOCKS, AR1_LL_THREADS, 0, stream>>>(
                (float *) plan.boundary_ptr, st->dev_state[i], p2p, st->p2p_ll_bytes, st->n_ranks, i, plan.n, plan.active, plan.pf);
        } else {
            // Dedicated Host LL region (offset by st->host_ll_offset) with independent 64-bit counter
            // so raw Host SB F32 payloads can never impersonate an LL quiet-NaN tag.
            ar1_bases ll_bases = {};
            for (int r = 0; r < st->n_ranks; r++) {
                ll_bases.p[r] = st->dev_slices[i][r] + st->host_ll_offset;
            }
            // EXP GGML_CUDA_AR1_LEAN_POLL=1: one polling lane per warp while waiting for a peer
            static const int lean = getenv("GGML_CUDA_AR1_LEAN_POLL") != nullptr && atoi(getenv("GGML_CUDA_AR1_LEAN_POLL")) != 0;
            k_ar1_ll<<<AR1_LL_BLOCKS, AR1_LL_THREADS, 0, stream>>>(
                (float *) plan.boundary_ptr, st->dev_state[i], ll_bases, st->host_ll_bytes, st->n_ranks, i, plan.n, plan.active, plan.pf, lean);
        }
    } else {
        k_ar1_allreduce<<<1, AR1_THREADS, 0, stream>>>(
            (float4 *) plan.boundary_ptr, st->dev_base[i], bases, st->dev_state[i],
            st->data_bytes, st->max_bytes, st->n_ranks, i, plan.n4, plan.active, plan.scatter);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

bool ggml_cuda_ar_oneshot_allreduce(ggml_cuda_ar_oneshot * st, ggml_backend_t * backends, ggml_tensor ** tensors) {
    for (int i = 0; i < st->n_ranks; i++) {
        ggml_cuda_ar_oneshot_allreduce_rank(st, backends[i], tensors, i, nullptr);
    }
    return true;
}

#else

// This implementation requires CUDA PTX and Linux NUMA allocation APIs.
// Leave the communicator's existing collective fallback in use elsewhere.
ggml_cuda_ar_oneshot * ggml_cuda_ar_oneshot_init(const int *, size_t, size_t) { return nullptr; }
void ggml_cuda_ar_oneshot_free(ggml_cuda_ar_oneshot *) {}
bool ggml_cuda_ar_oneshot_eligible(const ggml_cuda_ar_oneshot *, ggml_tensor **) { return false; }
bool ggml_cuda_ar_oneshot_allreduce(ggml_cuda_ar_oneshot *, ggml_backend_t *, ggml_tensor **) { return false; }
bool ggml_cuda_ar_oneshot_prepare_rank(ggml_cuda_ar_oneshot *, ggml_backend_t, ggml_tensor **, int, const ggml_cgraph *, const ggml_cgraph * const *, const ggml_cgraph * const *) { return true; }
void ggml_cuda_ar_oneshot_cancel_rank(ggml_cuda_ar_oneshot *, int) {}
bool ggml_cuda_ar_oneshot_allreduce_rank(ggml_cuda_ar_oneshot *, ggml_backend_t, ggml_tensor **, int, const ggml_cgraph *, const ggml_cgraph * const *, const ggml_cgraph * const *, bool) { return false; }

#endif
