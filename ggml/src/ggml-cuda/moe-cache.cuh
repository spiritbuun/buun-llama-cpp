#pragma once

// MoE expert cache registration entry point, called from ggml_backend_cuda_reg().
// Populates ggml_moe_cache (see ggml-backend-moe-cache.h).

#include <limits.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

void ggml_moe_cache_register(const void * owner);

// Surrender the device's cache VRAM under allocator pressure, at least needed bytes when
// whole cache chunks can cover them, else all of it; returns bytes freed.
size_t ggml_moe_cache_trim(int device, size_t needed);

#ifdef __cplusplus
}

#include <climits>
#include <cstdint>

// Routed ids one routed launch logs: a larger op is not routed.
static constexpr int moe_cache_route_log_max = 512;

// Integer environment value in [min_value, max_value]; anything else is logged and ignored.
bool moe_cache_env_i64(const char * name, int64_t min_value, int64_t max_value, int64_t & value);

// Device-routed MUL_MAT_ID: table[e] points at expert e's bytes (VRAM cache slot
// or device-accessible host memory); kernels log the routed experts to log.
// EXL3 routes also carry VRAM copies of the op's host-resident src[3]/src[4] scales.
// Tiered routes stream from a mapped file: table[e] is null or a RAM tier copy until
// ggml_moe_tier_resolve runs before the launch (moe-tier.cuh).
struct ggml_moe_tier_route;

// EXP landing slots: free cache slots a routed launch stages its host-resident experts into,
// so the staged copy is the cache fill. Mapped host memory: kernels take slots in stream order
// and record what landed, the host commits and refills the list between evaluations.
static constexpr int moe_cache_land_max = 256;
// Each pool sizes its own reserve between these, from how many offers its evaluations take:
// a pool that drains every offer doubles it, one that leaves offers unused shrinks it slowly.
static constexpr int moe_cache_land_default_min = 8;
static constexpr int moe_cache_land_default = 64;
// Demand counts publish to the landing gate saturated here, so value + 1 still fits a byte.
static constexpr int moe_cache_value_max = 254;
struct ggml_moe_cache_land {
    int32_t count;                              // slots taken since the host last reset it
    int32_t n;                                  // slots offered
    char * slot[moe_cache_land_max];
    const void * const * table[moe_cache_land_max]; // the route table the landed expert belongs to
    int32_t expert[moe_cache_land_max];     // -1 while a prefetch has not landed
    int32_t fetched;                            // prefetch copies started
    int32_t fetch_hits;                         // prefetched experts a launch then read
    int32_t floor;                              // a miss lands only when its value + 1 exceeds this
    int32_t gated;                              // staged misses the floor kept out
    int32_t promoted;                           // EXP stat: CPU-share misses the gate sent to the bus to land
    // EXP census, reset by each commit: routed pairs, pairs on host-resident experts, distinct host
    // experts per launch, those past the stage slots (read in place), and copies to scratch with no offer left
    int32_t pairs;
    int32_t miss_pairs;
    int32_t staged;
    int32_t unstaged;
    int32_t scratch;
};

#if defined(__CUDACC__) || defined(__HIPCC__)
#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#endif
// The demand count a miss must exceed to land through this record; INT_MAX (nothing beats it)
// while the record offers no slots.
static __device__ __forceinline__ int ggml_moe_cache_land_floor(const ggml_moe_cache_land * land, const uint8_t * value) {
    return land && value && land->n > 0 ? land->floor : INT_MAX;
}

// The landing gate: a miss with this value lands past that floor.
static __device__ __forceinline__ bool ggml_moe_cache_land_wanted(int value, int floor) {
    return value + 1 > floor;
}

// n 16-byte words, this thread's share of a copy spread over the grid's x dimension:
// four independent loads in flight per thread.
static __device__ __forceinline__ void ggml_moe_cache_copy_words(const int4 * s, int4 * d, size_t n) {
    const size_t step = size_t(gridDim.x) * blockDim.x;
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += 4 * step) {
        int4 v[4];
#pragma unroll
        for (int j = 0; j < 4; j++) {
            if (i + j * step < n) {
                v[j] = s[i + j * step];
            }
        }
#pragma unroll
        for (int j = 0; j < 4; j++) {
            if (i + j * step < n) {
                d[i + j * step] = v[j];
            }
        }
    }
}
#endif

// The other expert matrices of a route's layer (up/gate/down): an expert lands whole when any of
// its matrices is wanted more than the resident that matrix's slot would evict.
struct ggml_moe_cache_land_peers {
    const uint8_t * value[2] = {nullptr, nullptr};
    const ggml_moe_cache_land * land[2] = {nullptr, nullptr};
};

struct ggml_moe_cache_route_table {
    const void * const * table = nullptr;
    int32_t * log = nullptr;
    const void * scales[2] = {nullptr, nullptr};
    int n_expert = 0;
    size_t expert_size = 0;
    ggml_moe_tier_route * tier = nullptr;
    // device view of an untiered route's host expert bytes (tiered: null, the tier arena holds them)
    const char * host_lo = nullptr;
    const char * host_hi = nullptr;
    ggml_moe_cache_land * land = nullptr; // device view, null until the route's pool offers slots
    const uint8_t * value = nullptr;      // device view: per expert, the miss count it has built while not resident
    ggml_moe_cache_land_peers peers;
    const void * down = nullptr;          // up and gate of a plain triple: the host base of the layer's down matrix
};

// False when the host expert tensor at host_base is not device-routed.
bool ggml_moe_cache_route_find(const void * host_base, ggml_moe_cache_route_table & route);

// Changes with each evaluation and each repoint of this device's tables: a copy of a table taken
// before a change may hold a slot since refilled.
uint64_t ggml_moe_cache_route_epoch(void);

// CUDA buffers this thread allocates inside the scope are VMM mappings that the
// cache can alias (cuMemRetainAllocationHandle). No-op without VMM.
void ggml_cuda_compute_vmm_scope(bool enter);

// Mapped size of such a buffer, 0 for any other buffer.
size_t ggml_cuda_compute_vmm_size(struct ggml_backend_buffer * buffer);

// Those buffers are built from allocations of this size (the last may be shorter), since
// cuMemMap maps only whole allocations and each cache pool aliases its own range of chunks.
static constexpr size_t ggml_cuda_compute_vmm_chunk = 64ull << 20;
#endif
