#include "moe-tier.cuh"

#if defined(GGML_USE_MUSA) || defined(GGML_USE_HIP) || !defined(__linux__)

void ggml_moe_tier_resolve(const ggml_moe_cache_route_table &, const ggml_moe_cache_route_table *,
        const ggml_tensor *, const ggml_tensor *, cudaStream_t, int) {
}

void ggml_moe_tier_scan_graph(const ggml_cgraph *, int) {
}

void ggml_moe_tier_forget(const void *, size_t) {
}

bool ggml_moe_tier_enabled() {
    return false;
}

void ggml_moe_tier_set_default(bool) {
}

ggml_moe_tier * ggml_moe_tier_create(int, int, cudaStream_t) {
    return nullptr;
}

void ggml_moe_tier_free(ggml_moe_tier *) {
}

void ggml_moe_tier_log_stats(const ggml_moe_tier *, int) {
}

ggml_moe_tier_route * ggml_moe_tier_route_add(ggml_moe_tier *, const void *, int64_t, const ggml_moe_tier_layout &, const void **, int) {
    return nullptr;
}

void ggml_moe_tier_route_link(ggml_moe_tier_route *, int) {
}

const void * ggml_moe_tier_pin(ggml_moe_tier_route *, int32_t) {
    return nullptr;
}

void ggml_moe_tier_unpin(ggml_moe_tier_route *, int32_t) {
}

void ggml_moe_tier_set_vram(ggml_moe_tier_route *, int32_t, bool) {
}

void ggml_moe_tier_set_shapes(ggml_moe_tier *, const ggml_moe_tier_shape *, int) {
}

bool ggml_moe_tier_in_ram(const ggml_moe_tier_route *, int32_t) {
    return true;
}

int ggml_moe_tier_save(ggml_moe_tier_route *, int32_t, const void *, ggml_moe_tier_route *, int32_t) {
    return -1;
}

void ggml_moe_tier_save_join(ggml_moe_tier *) {
}

int ggml_moe_tier_frozen_pct(ggml_moe_tier *) {
    return -1;
}

void ggml_moe_tier_route_land(ggml_moe_tier_route *, ggml_moe_cache_land *) {
}

void ggml_moe_tier_join(int, cudaStream_t) {
}

void ggml_moe_tier_arena(const ggml_moe_tier_route *, const char ** lo, const char ** hi) {
    *lo = nullptr;
    *hi = nullptr;
}

void ggml_moe_tier_layout_get(const ggml_moe_tier_route *, ggml_moe_tier_layout & layout) {
    layout = {};
}

void ggml_moe_tier_prefill(ggml_moe_tier_route *, uint32_t *, bool, char *, cudaStream_t) {
}

#else

#include "ggml-moe-store.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <vector>

#include <sys/mman.h>

static constexpr int       moe_tier_box_max      = 2*moe_cache_route_log_max; // the x and gate routes
static constexpr int       moe_tier_routes_max   = 1 << 16; // box keys hold the id above a 16-bit expert
static constexpr int       moe_tier_classes_max  = 4;
static constexpr int       moe_tier_chunk_bits   = 16; // a slot's index: chunk << bits | its place in the chunk
static constexpr size_t    moe_tier_piece_bytes  = 1u << 20;
static constexpr int       moe_tier_readers      = 16;
static constexpr long long moe_tier_wait_cycles  = 60000000000LL; // ~30 s: a read that never lands
static constexpr int       moe_tier_hint_max     = 128;  // experts a decode batch routes per layer
static constexpr int       moe_tier_hint_experts = 1024; // routers wider than this are not hinted
static constexpr int       moe_tier_hint_rows    = 16;   // tokens of a hinted batch (speculative verify)

// Posted by resolve kernels, read by the tier thread; seq is odd while keys change.
struct moe_tier_box {
    uint32_t seq;
    uint32_t n;
    uint32_t hint_from; // keys from here on are the next layer's predicted experts
    uint32_t keys[moe_tier_box_max]; // route << 16 | expert
};

struct moe_tier_slot {
    ggml_moe_tier * tier = nullptr;
    int index = -1;
    int32_t route = -1;
    int32_t expert = -1;
    int pins = 0;
    bool loading = false;
    bool ref = false;
    bool keep = false; // a saved copy: a second chance that its expert's VRAM copy doesn't void
    bool hinted = false; // read for a hint and not demanded since
    bool backfill = false; // read by moe_tier_backfill, counted apart from demand loads
    std::chrono::steady_clock::time_point queued; // for the demand latency stat
};

struct ggml_moe_tier_route {
    ggml_moe_tier * tier = nullptr;
    int id = 0;
    const void ** table = nullptr;
    int64_t n_expert = 0;
    size_t expert_size = 0;
    size_t expert_stride = 0; // between experts in the file
    size_t seg_stride = 0; // an expert is n_seg runs of expert_size / n_seg bytes, seg_stride apart in the file
    uint32_t n_seg = 1;
    int file = -1;
    uint64_t offset = 0;
    // mapped: written by the tier, read by resolve kernels through d_ram
    const void ** ram = nullptr;
    const void ** d_ram = nullptr;
    std::vector<int32_t> slot; // resident or loading slot per expert, else -1
    std::unique_ptr<std::atomic<bool>[]> vram; // an eviction hint, written by the cache
    int group = -1; // routes of one group read the same ids
    int cls = -1; // the class of slots its experts take
    std::atomic<ggml_moe_cache_land *> land{nullptr}; // EXP: device view of the pool's landing offer

    ~ggml_moe_tier_route() {
        if (ram) {
            cudaFreeHost(ram);
        }
    }
};

static uint32_t moe_tier_key(int route, int32_t expert) {
    return (uint32_t) route << 16 | (uint32_t) expert;
}

enum moe_tier_stage_state {
    MOE_TIER_STAGE_FREE,
    MOE_TIER_STAGE_READING,
    MOE_TIER_STAGE_READY,
    MOE_TIER_STAGE_FAILED,
    MOE_TIER_STAGE_COPYING, // its bytes stay valid until copied fires
};

// A prefill ring entry: an expert read from the store on its way to a launch.
struct moe_tier_stage {
    ggml_moe_tier * tier = nullptr;
    uint32_t key = 0; // route << 16 | expert
    moe_tier_stage_state state = MOE_TIER_STAGE_FREE;
    char * buffer = nullptr;
    const char * data = nullptr;
    cudaEvent_t copied = nullptr;
};

// The arena slots of one size, in the arena chunks the class owns. Its own slot numbers (hands,
// n_ready) run over its chunks in order; moe_tier_class_slot maps them to slot indexes.
struct moe_tier_class {
    size_t slot_bytes = 0;
    int chunk_slots = 0;
    std::vector<int> chunks; // the last may be partly registered
    int n_ready = 0;
    std::vector<int> free_slots[2]; // by node: [1] the far one (GGML_CUDA_MOE_TIER_NUMA=3)
    int hand = 0;
    int vram_hand = 0; // the backfill's: next slot it checks for a VRAM-resident copy
    int n_pinned = 0; // slots with pins, kept clear of what a resolve may need
    size_t n_expert = 0; // of its routes: slots past one each would never fill
    std::unordered_map<int, size_t> layer_experts; // of its routes by layer, -1 unknown
    size_t set_max = 0; // the most of its experts a resolve demands: one layer's
    size_t vram_slots = 0; // copies the device's cache pools hold: their experts need no RAM slot
    size_t target = SIZE_MAX; // slots the grower pins at most, set by moe_tier_retarget
};

struct ggml_moe_tier {
    int device = -1;
    cudaStream_t stream = nullptr;

    size_t budget = 0;
    size_t claimed = 0; // of g_moe_tier_claimed
    size_t n_expert = 0; // of the routes
    moe_tier_class classes[moe_tier_classes_max];
    int n_classes = 0;

    // Reserved whole at the first resolve so table entries in it are recognizable: chunks
    // ggml_moe_tier_chunk_bytes apart, each pinned as the class it went to grows into it.
    char * arena = nullptr;
    size_t reserved = 0;
    size_t pin_limit = 0; // bytes the arena pins at most
    size_t pinned = 0;
    std::vector<std::unique_ptr<moe_tier_slot[]>> chunk_slots; // sized at the first resolve
    std::vector<int> chunk_class; // -1 while unused
    int next_chunk[2] = {}; // by node, the next unused chunk from it
    std::vector<std::pair<char *, size_t>> registered;
    // moe_tier_backfill's: the next expert it checks, its reads in flight
    int backfill_route = 0;
    int32_t backfill_expert = 0;
    std::atomic<int> backfill_inflight{0};
    std::chrono::steady_clock::time_point backfill_rest{};

    std::vector<std::unique_ptr<ggml_moe_tier_route>> routes;
    std::unordered_map<uint64_t, int> files; // store handle per mapped file
    ggml_moe_store * store = nullptr;

    std::unordered_map<int, std::vector<ggml_moe_tier_route *>> groups;
    int hinted = -1; // the last group resolved: only its first launch may hint

    moe_tier_box * box = nullptr;
    moe_tier_box * d_box = nullptr;
    uint32_t * d_seq = nullptr;
    float * d_scores = nullptr;   // [moe_tier_hint_rows][moe_tier_hint_experts]
    int32_t * d_hint = nullptr;   // [moe_tier_hint_max]

    // EXP prefetch: a hint's experts copy from RAM into landing slots on side
    struct moe_tier_fetch_jobs * d_jobs = nullptr;
    cudaStream_t side = nullptr;
    cudaEvent_t fork_event = nullptr;
    cudaEvent_t join_event = nullptr;
    int fetching = -1; // the group whose launch forked the pending prefetch
    cudaEvent_t sib_event[4] = {};
    int sib_route[4] = {-1, -1, -1, -1}; // route id whose experts sib_event lands
    int sib_group = -1;
    cudaStream_t save_stream = nullptr; // EXP: ggml_moe_tier_save's copies

    // Prefill ring, taken in order: large launches read experts outside RAM from the
    // store through it rather than through the arena, which keeps the decode set.
    char * ring = nullptr;
    size_t stage_bytes = 0;
    std::vector<moe_tier_stage> stages;
    std::unordered_map<uint32_t, int> staged; // key -> stage
    int stage_hand = 0;
    std::mutex ring_mu;
    std::condition_variable ring_cv; // a ring stage or an arena load landed

    std::mutex mu;
    std::atomic<bool> stopping{false};
    std::atomic<bool> retry{false};
    std::thread thread;
    std::thread grower;
    std::condition_variable grow_cv; // a route added, or stopping
    std::mutex grow_mu; // one thread pins slots at a time

    std::atomic<long long> loads{0};
    std::atomic<long long> load_failures{0};
    std::atomic<long long> evictions{0};
    std::atomic<long long> backfills{0}; // experts the backfill read
    std::atomic<long long> saves{0}; // EXP: VRAM-only experts copied in by ggml_moe_tier_save
    std::atomic<long long> save_failures{0};
    std::atomic<long long> sets{0};
    std::atomic<long long> miss_sets{0};
    std::atomic<long long> load_us{0};
    std::atomic<long long> load_bytes{0};
    std::atomic<long long> hint_loads{0};
    std::atomic<long long> hint_used{0}; // hinted slots a demand then found
    std::atomic<long long> promoted{0}; // speculative reads a demand found still loading
    std::atomic<long long> prefill_ram{0};   // prefill experts copied from the arena
    std::atomic<long long> prefill_admits{0}; // prefill reads into free arena slots
    std::atomic<long long> prefill_reads{0}; // prefill experts read into the ring
    std::atomic<long long> prefill_ahead{0}; // of them, read before their launch asked
    std::atomic<long long> prefill_us{0};
};

struct moe_tier_resolve_route {
    const void ** table;
    const void * const * ram;
    int64_t n_expert;
    uint32_t id;
};

static constexpr int moe_tier_resolve_routes = 8;

struct moe_tier_resolve_args {
    moe_tier_resolve_route routes[moe_tier_resolve_routes];
    int n_routes;
    int n_wait; // the first n_wait routes are read by the launch; the rest are prefetched
    int n_hinted; // routes from here on take their ids from hint
    const int32_t * hint;
    int n_hint;
    const int32_t * ids;
    int id_lo; // ids and hints name experts of the whole bank; the routes hold those from id_lo on
    int n_used;
    int n_rows;
    int64_t stride;
    const char * arena_lo;
    const char * arena_hi;
    moe_tier_box * box;
    uint32_t * seq;
};

// Table entries that are null or in the arena are re-read from ram[], which the tier
// nulls before reusing a slot: a resolve posts its keys before reading ram[], and the
// tier re-reads the box after nulling, so one of the two always sees the other.
static __global__ void moe_tier_resolve_kernel(const moe_tier_resolve_args a) {
    __shared__ uint32_t keys[moe_tier_box_max];
    __shared__ uint8_t  which[moe_tier_box_max];
    __shared__ int n;
    __shared__ int hint_from;
    if (threadIdx.x == 0) {
        n = 0;
        hint_from = moe_tier_box_max;
    }
    __syncthreads();
    for (int r = 0; r < a.n_routes; r++) {
        const bool hinted = r >= a.n_hinted;
        if (r == a.n_hinted) {
            if (threadIdx.x == 0) {
                hint_from = n;
            }
            __syncthreads();
        }
        const int n_ids = hinted ? a.n_hint : a.n_used * a.n_rows;
        for (int i = threadIdx.x; i < n_ids; i += blockDim.x) {
            const int32_t expert = (hinted ? a.hint[i] : a.ids[(i / a.n_used) * a.stride + i % a.n_used]) - a.id_lo;
            if (expert < 0 || expert >= a.routes[r].n_expert) {
                continue;
            }
            const char * p = (const char *) a.routes[r].table[expert];
            if (p && (p < a.arena_lo || p >= a.arena_hi)) {
                continue;
            }
            const int k = atomicAdd(&n, 1);
            if (k < moe_tier_box_max) {
                keys[k] = a.routes[r].id << 16 | (uint32_t) expert;
                which[k] = (uint8_t) r;
            }
        }
        // read routes take the box first; prefetches fill what is left
        __syncthreads();
    }
    const int count = min(n, moe_tier_box_max);
    if (count == 0) {
        return;
    }
    if (threadIdx.x == 0) {
        volatile moe_tier_box * box = a.box;
        const uint32_t seq = ++*a.seq;
        box->seq = 2*seq - 1;
        __threadfence_system();
        for (int i = 0; i < count; i++) {
            box->keys[i] = keys[i];
        }
        box->n = count;
        box->hint_from = min(hint_from, count);
        __threadfence_system();
        box->seq = 2*seq;
        __threadfence_system();
    }
    __syncthreads();
    for (int i = threadIdx.x; i < count; i += blockDim.x) {
        if (which[i] >= a.n_wait) {
            continue;
        }
        const moe_tier_resolve_route & route = a.routes[which[i]];
        const int32_t expert = keys[i] & 0xffff;
        const void * const volatile * ram = route.ram;
        const void * p;
        const long long start = clock64();
        while (!(p = ram[expert])) {
#if __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
            __nanosleep(2000);
#endif
            if (clock64() - start > moe_tier_wait_cycles) {
                printf("moe tier: expert %d of route %u was never read\n", expert, route.id);
                __trap();
            }
        }
        route.table[expert] = p;
    }
}

static void moe_tier_start(ggml_moe_tier * tier);

static bool moe_tier_env_on(const char * name) {
    int64_t value = 1;
    moe_cache_env_i64(name, 0, 1, value);
    return value != 0;
}

static bool moe_tier_siblings_enabled() {
    static const bool enabled = moe_tier_env_on("GGML_CUDA_MOE_TIER_SIBLINGS");
    return enabled;
}

static bool moe_tier_prefill_enabled() {
    static const bool enabled = moe_tier_env_on("GGML_CUDA_MOE_TIER_PREFILL");
    return enabled;
}

static bool moe_tier_hint_enabled() {
    static const bool enabled = moe_tier_env_on("GGML_CUDA_MOE_TIER_HINT");
    return enabled;
}

// A hint, prefill or backfill read that a set demands while it is still queued moves up to demand
// priority; else it waits behind every demand read queued after it.
static bool moe_tier_promote_enabled() {
    static const bool enabled = moe_tier_env_on("GGML_CUDA_MOE_TIER_PROMOTE");
    return enabled;
}

// A layer's router as the graph runs it.
struct moe_tier_router {
    const char * weight = nullptr;
    ggml_type type = GGML_TYPE_F32;
    int n_embd = 0;
    int n_expert = 0;
    size_t nb1 = 0;
    const float * bias = nullptr; // selection bias over sigmoid scores, else softmax order
};

static std::mutex g_moe_tier_router_mu;
static std::unordered_map<uint64_t, moe_tier_router> g_moe_tier_routers; // device << 32 | layer
static std::unordered_map<int, std::array<const void *, 3>> g_moe_tier_scanned; // per device: the last graph

static uint64_t moe_tier_router_key(int device, int layer) {
    return (uint64_t) device << 32 | (uint32_t) layer;
}

// The layer whose tensor this is, when its name is exactly blk.<layer>.<suffix> and it lives
// in a plain CUDA buffer, whose free drops it again.
static bool moe_tier_layer_tensor(const ggml_tensor * t, const char * suffix, int & layer) {
    int end = 0;
    return t && t->buffer && ggml_backend_buffer_is_cuda(t->buffer) &&
        sscanf(t->name, "blk.%d.%n", &layer, &end) == 1 && end > 0 && strcmp(t->name + end, suffix) == 0;
}

// Routers only change with the graph, so a replayed graph is not rescanned.
void ggml_moe_tier_scan_graph(const ggml_cgraph * cgraph, int device) {
    if (!moe_tier_hint_enabled() || cgraph->n_nodes == 0) {
        return;
    }
    const std::array<const void *, 3> shape = {
        (const void *) (intptr_t) cgraph->n_nodes, cgraph->nodes[0], cgraph->nodes[cgraph->n_nodes - 1]};
    std::lock_guard<std::mutex> lock(g_moe_tier_router_mu);
    auto scanned = g_moe_tier_scanned.find(device);
    if (scanned != g_moe_tier_scanned.end() && scanned->second == shape) {
        return;
    }
    g_moe_tier_scanned[device] = shape;
    for (int i = 0; i < cgraph->n_nodes; i++) {
        const ggml_tensor * node = cgraph->nodes[i];
        int layer;
        if (node->op == GGML_OP_MUL_MAT && moe_tier_layer_tensor(node->src[0], "ffn_gate_inp.weight", layer)) {
            const ggml_tensor * w = node->src[0];
            if ((w->type != GGML_TYPE_F32 && w->type != GGML_TYPE_F16 && w->type != GGML_TYPE_BF16) ||
                w->nb[0] != ggml_type_size(w->type)) {
                continue;
            }
            moe_tier_router & router = g_moe_tier_routers[moe_tier_router_key(device, layer)];
            router.weight = (const char *) w->data;
            router.type = w->type;
            router.n_embd = (int) w->ne[0];
            router.n_expert = (int) w->ne[1];
            router.nb1 = w->nb[1];
        } else if (node->op == GGML_OP_ADD && moe_tier_layer_tensor(node->src[1], "exp_probs_b.bias", layer) &&
            node->src[1]->type == GGML_TYPE_F32) {
            g_moe_tier_routers[moe_tier_router_key(device, layer)].bias = (const float *) node->src[1]->data;
        }
    }
}

void ggml_moe_tier_forget(const void * base, size_t size) {
    const char * lo = (const char *) base;
    const char * hi = lo + size;
    auto inside = [&](const void * p) { return (const char *) p >= lo && (const char *) p < hi; };
    std::lock_guard<std::mutex> lock(g_moe_tier_router_mu);
    bool forgot = false;
    for (auto it = g_moe_tier_routers.begin(); it != g_moe_tier_routers.end();) {
        if (inside(it->second.weight) || inside(it->second.bias)) {
            it = g_moe_tier_routers.erase(it);
            forgot = true;
        } else {
            ++it;
        }
    }
    // a graph of the same shape may now run other routers
    if (forgot) {
        g_moe_tier_scanned.clear();
    }
}

struct moe_tier_hint_args {
    moe_tier_router router;
    const float * x;
    int64_t x_stride; // floats between rows
    float * scores;
    int32_t * hint;
    int k;
};

static __device__ __forceinline__ float moe_tier_hint_load(const char * row, ggml_type type, int i) {
    switch (type) {
        case GGML_TYPE_F16:  return __half2float(((const half *) row)[i]);
        case GGML_TYPE_BF16: return __bfloat162float(((const nv_bfloat16 *) row)[i]);
        default:             return ((const float *) row)[i];
    }
}

// One warp per router row, grid (router rows, tokens).
static __global__ void moe_tier_hint_scores(const moe_tier_hint_args a) {
    const moe_tier_router & router = a.router;
    const int e = blockIdx.x * (blockDim.x / WARP_SIZE) + threadIdx.x / WARP_SIZE;
    if (e >= router.n_expert) {
        return;
    }
    const char * row = router.weight + (size_t) e * router.nb1;
    const float * x = a.x + blockIdx.y * a.x_stride;
    float sum = 0.0f;
    for (int i = threadIdx.x % WARP_SIZE; i < router.n_embd; i += WARP_SIZE) {
        sum += moe_tier_hint_load(row, router.type, i) * x[i];
    }
    sum = warp_reduce_sum(sum);
    if (threadIdx.x % WARP_SIZE == 0) {
        a.scores[blockIdx.y * router.n_expert + e] = router.bias ? 1.0f / (1.0f + expf(-sum)) + router.bias[e] : sum;
    }
}

// One warp per token: its k best scores, by repeated argmax.
static __global__ void moe_tier_hint_top(const moe_tier_hint_args a) {
    __shared__ float scores[moe_tier_hint_experts];
    const int n_expert = a.router.n_expert;
    const int lane = threadIdx.x;
    for (int e = lane; e < n_expert; e += WARP_SIZE) {
        scores[e] = a.scores[blockIdx.x * n_expert + e];
    }
    __syncwarp();
    for (int k = 0; k < a.k; k++) {
        float best = -INFINITY;
        int index = n_expert;
        for (int e = lane; e < n_expert; e += WARP_SIZE) {
            if (scores[e] > best) {
                best = scores[e];
                index = e;
            }
        }
#pragma unroll
        for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
            const float other = __shfl_xor_sync(0xffffffff, best, offset);
            const int other_index = __shfl_xor_sync(0xffffffff, index, offset);
            if (other > best || (other == best && other_index < index)) {
                best = other;
                index = other_index;
            }
        }
        if (lane == 0) {
            const bool found = index < n_expert;
            a.hint[blockIdx.x * a.k + k] = found ? index : -1;
            if (found) {
                scores[index] = -INFINITY;
            }
        }
        __syncwarp();
    }
}

static constexpr int moe_tier_fetch_max = 64;
static constexpr int moe_tier_sib_max = 4; // sibling prefetch launches of one layer

struct moe_tier_fetch_jobs {
    const int4 * src[moe_tier_fetch_max];
    int4 * dst[moe_tier_fetch_max];
    const void * const * ram[moe_tier_fetch_max]; // the entry src was read from
    int32_t * landed[moe_tier_fetch_max];         // the landing record's expert
    int32_t expert[moe_tier_fetch_max];
    size_t size[moe_tier_fetch_max];
};

struct moe_tier_fetch_route {
    const void * const * table;
    const void * const * ram;
    ggml_moe_cache_land * land;
    size_t expert_size;
    int n_expert;
};

struct moe_tier_fetch_args {
    moe_tier_fetch_route routes[moe_tier_resolve_routes];
    int n_routes;
    const int32_t * hint;
    int n_hint;
    const char * arena_lo;
    const char * arena_hi;
    moe_tier_fetch_jobs * jobs;
};

// One block, on the routing stream: gives each hinted expert that is in RAM and not in
// VRAM a landing slot. Its record stays unbound (-1) until the copy is known good.
static __global__ void moe_tier_fetch_plan(const moe_tier_fetch_args a) {
    __shared__ const void * cand[moe_tier_fetch_max];
    __shared__ int count[moe_tier_resolve_routes];
    __shared__ int offered[moe_tier_resolve_routes];
    const int n = min(a.n_routes * a.n_hint, moe_tier_fetch_max);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const moe_tier_fetch_route & route = a.routes[i / a.n_hint];
        const int32_t e = a.hint[i % a.n_hint];
        const void * q = nullptr;
        if (e >= 0 && e < route.n_expert) {
            const char * p = (const char *) route.table[e];
            if (!p || (p >= a.arena_lo && p < a.arena_hi)) {
                q = ((const void * const volatile *) route.ram)[e];
            }
        }
        cand[i] = q;
    }
    for (int r = threadIdx.x; r < a.n_routes; r += blockDim.x) {
        count[r] = a.routes[r].land->count;
        offered[r] = a.routes[r].land->n;
    }
    for (int i = threadIdx.x; i < moe_tier_fetch_max; i += blockDim.x) {
        a.jobs->src[i] = nullptr;
    }
    __syncthreads();
    if (threadIdx.x != 0) {
        return;
    }
    int n_jobs = 0;
    for (int r = 0; r < a.n_routes; r++) {
        const moe_tier_fetch_route & route = a.routes[r];
        ggml_moe_cache_land * land = route.land;
        // routes of one pool share its offer
        int first = r;
        for (int j = 0; j < r; j++) {
            if (a.routes[j].land == land) {
                first = j;
                break;
            }
        }
        int taken = count[first];
        const int start = taken;
        for (int h = 0; h < a.n_hint && taken < offered[first]; h++) {
            const int i = r * a.n_hint + h;
            if (i >= n || !cand[i]) {
                continue;
            }
            const int32_t e = a.hint[h];
            bool dup = false;
            for (int g = 0; g < h; g++) {
                dup = dup || a.hint[g] == e;
            }
            if (dup) {
                continue;
            }
            const int j = n_jobs++;
            land->table[taken] = route.table;
            land->expert[taken] = -1;
            a.jobs->dst[j] = (int4 *) land->slot[taken];
            a.jobs->ram[j] = route.ram + e;
            a.jobs->landed[j] = &land->expert[taken];
            a.jobs->expert[j] = e;
            a.jobs->size[j] = route.expert_size;
            a.jobs->src[j] = (const int4 *) cand[i];
            taken++;
        }
        if (taken != start) {
            count[first] = taken;
            land->count = taken;
            land->fetched += taken - start;
        }
    }
}

// grid (blocks per expert, jobs)
static __global__ void moe_tier_fetch_copy(const moe_tier_fetch_jobs * jobs) {
    const int4 * s = jobs->src[blockIdx.y];
    if (s) {
        ggml_moe_cache_copy_words(s, jobs->dst[blockIdx.y], jobs->size[blockIdx.y] / sizeof(int4));
    }
}

// The tier nulls ram[] before it reuses a slot: a copy whose entry still names its
// source read bytes nothing had overwritten, and binds its record.
static __global__ void moe_tier_fetch_finish(const moe_tier_fetch_jobs * jobs) {
    const int i = threadIdx.x;
    if (i >= moe_tier_fetch_max || !jobs->src[i]) {
        return;
    }
    if (*(const void * const volatile *) jobs->ram[i] == (const void *) jobs->src[i]) {
        *jobs->landed[i] = jobs->expert[i];
    }
}

static bool moe_tier_sibfetch_enabled() {
    static const bool enabled = [] {
        int64_t value = 0;
        moe_cache_env_i64("GGML_CUDA_MOE_SIBFETCH", 0, 1, value);
        return value != 0;
    }();
    return enabled;
}

static bool moe_tier_fetch_enabled() {
    static const bool enabled = [] {
        int64_t value = 0;
        moe_cache_env_i64("GGML_CUDA_MOE_PREFETCH", 0, 1, value);
        return value != 0;
    }();
    return enabled;
}

static std::mutex g_moe_tier_device_mu;
static std::vector<ggml_moe_tier *> g_moe_tiers;

static void moe_tier_fetch_join(ggml_moe_tier * tier, cudaStream_t stream) {
    if (tier->fetching < 0) {
        return;
    }
    CUDA_CHECK(cudaStreamWaitEvent(stream, tier->join_event, 0));
    tier->fetching = -1;
    for (int & id : tier->sib_route) {
        id = -1;
    }
}

static void moe_tier_side_create(ggml_moe_tier * tier) {
    if (tier->side) {
        return;
    }
    CUDA_CHECK(cudaStreamCreateWithFlags(&tier->side, cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreateWithFlags(&tier->fork_event, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&tier->join_event, cudaEventDisableTiming));
    for (cudaEvent_t & event : tier->sib_event) {
        CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
    }
}

// EXP: the layer's first launch knows the ids its other matrices will read. Their misses
// copy into landing slots on the side stream, one launch per matrix in graph order, while
// the routing stream runs the first matrix; each later launch waits for its own copy only.
static void moe_tier_sibfetch(ggml_moe_tier * tier, int group, const ggml_moe_tier_route * self,
        const ggml_moe_tier_route * self2, const ggml_tensor * ids, cudaStream_t stream) {
    if (!moe_tier_sibfetch_enabled() || !tier->d_jobs || group < 0 || tier->sib_group == group) {
        return;
    }
    tier->sib_group = group;
    const int64_t n_hint = ids->ne[0] * ids->ne[1];
    if (n_hint > moe_tier_fetch_max || (ids->ne[1] > 1 && ids->nb[1] != ids->ne[0] * sizeof(int32_t))) {
        return;
    }
    moe_tier_fetch_jobs * jobs[moe_tier_sib_max];
    int ids_route[moe_tier_sib_max];
    int n = 0;
    for (const ggml_moe_tier_route * route : tier->groups[group]) {
        ggml_moe_cache_land * land = route->land.load(std::memory_order_relaxed);
        if (route == self || route == self2 || !land || route->expert_size % sizeof(int4) != 0 || n == moe_tier_sib_max) {
            continue;
        }
        moe_tier_fetch_args a = {};
        a.routes[0] = {route->table, route->d_ram, land, route->expert_size, (int) route->n_expert};
        a.n_routes = 1;
        a.hint = (const int32_t *) ids->data;
        a.n_hint = (int) n_hint;
        a.arena_lo = tier->arena;
        a.arena_hi = tier->arena + tier->reserved;
        a.jobs = tier->d_jobs + 1 + n;
        moe_tier_fetch_plan<<<1, 64, 0, stream>>>(a);
        jobs[n] = a.jobs;
        ids_route[n] = route->id;
        n++;
    }
    if (n == 0) {
        return;
    }
    moe_tier_side_create(tier);
    CUDA_CHECK(cudaEventRecord(tier->fork_event, stream));
    CUDA_CHECK(cudaStreamWaitEvent(tier->side, tier->fork_event, 0));
    for (int s = 0; s < n; s++) {
        moe_tier_fetch_copy<<<dim3(64, moe_tier_fetch_max), 256, 0, tier->side>>>(jobs[s]);
        moe_tier_fetch_finish<<<1, moe_tier_fetch_max, 0, tier->side>>>(jobs[s]);
        CUDA_CHECK(cudaEventRecord(tier->sib_event[s], tier->side));
        tier->sib_route[s] = ids_route[s];
    }
    CUDA_CHECK(cudaEventRecord(tier->join_event, tier->side));
    CUDA_CHECK(cudaGetLastError());
    tier->fetching = group;
}

void ggml_moe_tier_join(int device, cudaStream_t stream) {
    if (!moe_tier_fetch_enabled() && !moe_tier_sibfetch_enabled()) {
        return;
    }
    // a device has a tier per cache session: join only the one whose routes run on this stream
    std::lock_guard<std::mutex> lock(g_moe_tier_device_mu);
    for (ggml_moe_tier * tier : g_moe_tiers) {
        if (tier->device == device && tier->stream == stream) {
            moe_tier_fetch_join(tier, stream);
        }
    }
}

// After the resolve that posted hinted's experts: copies those RAM holds into landing
// slots on the side stream, while the routing stream runs the rest of the layer.
static void moe_tier_fetch(ggml_moe_tier * tier, int group, int hinted, int n_hint, cudaStream_t stream) {
    if (!moe_tier_fetch_enabled() || !tier->d_jobs) {
        return;
    }
    moe_tier_fetch_args a = {};
    for (const ggml_moe_tier_route * route : tier->groups[hinted]) {
        ggml_moe_cache_land * land = route->land.load(std::memory_order_relaxed);
        if (land && route->expert_size % sizeof(int4) == 0 && a.n_routes < moe_tier_resolve_routes) {
            a.routes[a.n_routes++] = {route->table, route->d_ram, land, route->expert_size, (int) route->n_expert};
        }
    }
    if (a.n_routes == 0) {
        return;
    }
    moe_tier_side_create(tier);
    a.hint = tier->d_hint;
    a.n_hint = n_hint;
    a.arena_lo = tier->arena;
    a.arena_hi = tier->arena + tier->reserved;
    a.jobs = tier->d_jobs;
    moe_tier_fetch_plan<<<1, 64, 0, stream>>>(a);
    CUDA_CHECK(cudaEventRecord(tier->fork_event, stream));
    CUDA_CHECK(cudaStreamWaitEvent(tier->side, tier->fork_event, 0));
    moe_tier_fetch_copy<<<dim3(64, moe_tier_fetch_max), 256, 0, tier->side>>>(tier->d_jobs);
    moe_tier_fetch_finish<<<1, moe_tier_fetch_max, 0, tier->side>>>(tier->d_jobs);
    CUDA_CHECK(cudaEventRecord(tier->join_event, tier->side));
    CUDA_CHECK(cudaGetLastError());
    tier->fetching = group;
}

// At decode (or a speculative verify batch), the first resolve of a layer predicts the next
// layer's experts by running that layer's router on this layer's input, per token. Returns
// the hinted group, else -1; n_hint gets the predictions' count.
static int moe_tier_hint(ggml_moe_tier * tier, int group, const ggml_tensor * input, const ggml_tensor * ids,
        cudaStream_t stream, int & n_hint) {
    if (!moe_tier_hint_enabled() || group < 0 || group == tier->hinted) {
        return -1;
    }
    // the layer's later launches (down) skip; the next layer, hinted or not, resets
    tier->hinted = group;
    const int64_t n_rows = ids->ne[1];
    if (!input || input->type != GGML_TYPE_F32 || input->nb[0] != sizeof(float) ||
        n_rows > moe_tier_hint_rows || ids->ne[0] * n_rows > moe_tier_hint_max ||
        (n_rows > 1 && (input->ne[2] != n_rows || input->ne[3] != 1 || input->nb[2] % sizeof(float) != 0)) ||
        tier->groups.find(group + 1) == tier->groups.end()) {
        return -1;
    }
    moe_tier_router router;
    {
        std::lock_guard<std::mutex> lock(g_moe_tier_router_mu);
        auto it = g_moe_tier_routers.find(moe_tier_router_key(tier->device, group + 1));
        if (it == g_moe_tier_routers.end()) {
            return -1;
        }
        router = it->second;
    }
    if (!router.weight || router.n_embd != input->ne[0] || router.n_expert > moe_tier_hint_experts) {
        return -1;
    }
    moe_tier_hint_args a;
    a.router = router;
    a.x = (const float *) input->data;
    a.x_stride = input->nb[2] / sizeof(float);
    a.scores = tier->d_scores;
    a.hint = tier->d_hint;
    a.k = (int) ids->ne[0];
    const int rows_per_block = 8;
    const dim3 grid((router.n_expert + rows_per_block - 1) / rows_per_block, (unsigned) n_rows);
    moe_tier_hint_scores<<<grid, rows_per_block*WARP_SIZE, 0, stream>>>(a);
    moe_tier_hint_top<<<(unsigned) n_rows, WARP_SIZE, 0, stream>>>(a);
    n_hint = a.k * (int) n_rows;
    return group + 1;
}

void ggml_moe_tier_resolve(const ggml_moe_cache_route_table & x, const ggml_moe_cache_route_table * gate,
        const ggml_tensor * ids, const ggml_tensor * input, cudaStream_t stream, int id_lo) {
    moe_tier_resolve_args a = {};
    ggml_moe_tier * tier = nullptr;
    auto add = [&](const ggml_moe_tier_route & route) {
        for (int r = 0; r < a.n_routes; r++) {
            if (a.routes[r].id == (uint32_t) route.id) {
                return;
            }
        }
        if (a.n_routes < moe_tier_resolve_routes) {
            a.routes[a.n_routes++] = {route.table, route.d_ram, route.n_expert, (uint32_t) route.id};
        }
    };
    for (const ggml_moe_cache_route_table * table : {&x, gate}) {
        if (!table || !table->tier) {
            continue;
        }
        const ggml_moe_tier_route & route = *table->tier;
        GGML_ASSERT(!tier || tier == route.tier);
        tier = route.tier;
        add(route);
    }
    if (!tier) {
        return;
    }
    a.n_wait = a.n_routes;
    // the other matrices of the layer: their misses read while this launch waits
    const int group = x.tier ? x.tier->group : gate->tier->group;
    if (tier->fetching != group) {
        // this layer's launches may read what the last layer's prefetch landed
        moe_tier_fetch_join(tier, stream);
    }
    for (const ggml_moe_cache_route_table * table : {&x, gate}) {
        for (int s = 0; table && table->tier && s < moe_tier_sib_max; s++) {
            if (tier->sib_route[s] == table->tier->id) {
                CUDA_CHECK(cudaStreamWaitEvent(stream, tier->sib_event[s], 0));
                tier->sib_route[s] = -1;
            }
        }
    }
    if (moe_tier_siblings_enabled() && group >= 0) {
        for (const ggml_moe_tier_route * route : tier->groups[group]) {
            add(*route);
        }
    }
    a.n_hinted = a.n_routes;
    if (moe_tier_sibfetch_enabled()) {
        // the sibling prefetch copies from RAM right after this resolve
        a.n_wait = a.n_routes;
    }
    int n_hint = 0;
    const int hinted = moe_tier_hint(tier, group, input, ids, stream, n_hint);
    if (hinted >= 0) {
        a.hint = tier->d_hint;
        a.n_hint = n_hint;
        for (const ggml_moe_tier_route * route : tier->groups[hinted]) {
            add(*route);
        }
    }
    // the box orders resolves and their kernels on one stream
    GGML_ASSERT(stream == tier->stream && "moe tier: routed kernels must run on the routing stream");
    GGML_ASSERT(ids->type == GGML_TYPE_I32 && ids->nb[0] == sizeof(int32_t));
    if (!tier->arena) {
        moe_tier_start(tier);
    }
    a.ids = (const int32_t *) ids->data;
    a.id_lo = id_lo;
    a.n_used = (int) ids->ne[0];
    a.n_rows = (int) ids->ne[1];
    a.stride = ids->nb[1] / sizeof(int32_t);
    a.arena_lo = tier->arena;
    a.arena_hi = tier->arena + tier->reserved;
    a.box = tier->d_box;
    a.seq = tier->d_seq;
    moe_tier_resolve_kernel<<<1, 256, 0, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
    if (hinted >= 0 && id_lo == 0) {
        moe_tier_fetch(tier, group, hinted, a.n_hint, stream);
    }
    if (id_lo == 0) {
        moe_tier_sibfetch(tier, group, x.tier, gate ? gate->tier : nullptr, ids, stream);
    }
}

static std::atomic<bool> g_moe_tier_default{false};

// GGML_CUDA_MOE_TIER when set, null otherwise.
static const char * moe_tier_env() {
    static const char * const value = [] {
        const char * env = getenv("GGML_CUDA_MOE_TIER");
        return env && *env ? env : nullptr;
    }();
    return value;
}

bool ggml_moe_tier_enabled() {
    const char * value = moe_tier_env();
    if (!value) {
        return g_moe_tier_default.load(std::memory_order_relaxed);
    }
    return strcmp(value, "off") != 0 && strcmp(value, "0") != 0;
}

void ggml_moe_tier_set_default(bool enabled) {
    g_moe_tier_default.store(enabled, std::memory_order_relaxed);
}

// auto budgets claimed by live tiers, so tiers do not each spend the same headroom, out of
// the headroom when the first of them started
static std::mutex g_moe_tier_claim_mu;
static size_t g_moe_tier_claimed = 0;
static size_t g_moe_tier_pool = 0;

// Host memory free to pin now, less the margin left for everything else. The margin also has to
// hold the page cache of tables the model reads through mmap: pinned too tight, those refault on
// every token.
static size_t moe_tier_headroom() {
    static const size_t margin = [] {
        int64_t margin_mb = 16384;
        moe_cache_env_i64("GGML_CUDA_MOE_TIER_MARGIN_MB", 0, 1 << 30, margin_mb);
        return (size_t) margin_mb << 20;
    }();
    const size_t room = ggml_moe_store_host_room();
    return room != SIZE_MAX && room > margin ? room - margin : 0;
}

static bool moe_tier_auto() {
    const char * value = moe_tier_env();
    return !value || strcmp(value, "auto") == 0;
}

// An auto budget is claimed until ggml_moe_tier_free returns it.
static size_t moe_tier_budget(int n_share, size_t & claimed) {
    if (!moe_tier_auto()) {
        return (size_t) strtoull(moe_tier_env(), nullptr, 10) << 20;
    }
    std::lock_guard<std::mutex> lock(g_moe_tier_claim_mu);
    if (g_moe_tier_claimed == 0) {
        g_moe_tier_pool = moe_tier_headroom();
    }
    const size_t left = g_moe_tier_pool > g_moe_tier_claimed ? g_moe_tier_pool - g_moe_tier_claimed : 0;
    claimed = std::min(left, g_moe_tier_pool / (size_t) n_share);
    g_moe_tier_claimed += claimed;
    return claimed;
}

// The most a tier may pin: an auto budget grows past its claim by need (moe_tier_retarget), up to
// the whole pool, so a session that starts after the pool is claimed still gets its share.
static size_t moe_tier_capacity(const ggml_moe_tier * tier) {
    if (!moe_tier_auto()) {
        return tier->budget;
    }
    std::lock_guard<std::mutex> lock(g_moe_tier_claim_mu);
    return std::max(tier->budget, g_moe_tier_pool);
}

static int moe_tier_numa_mode() {
    static const int mode = getenv("GGML_CUDA_MOE_TIER_NUMA") ? atoi(getenv("GGML_CUDA_MOE_TIER_NUMA")) : 0;
    return mode;
}

static int moe_tier_far_pct() {
    static const int pct = moe_tier_numa_mode() != 3 ? 0 : getenv("GGML_CUDA_MOE_TIER_FAR_PCT") ?
        std::clamp(atoi(getenv("GGML_CUDA_MOE_TIER_FAR_PCT")), 0, 100) : 50;
    return pct;
}

static bool moe_tier_backfill_enabled() {
    static const bool on = [] {
        const bool on = moe_tier_env_on("GGML_CUDA_MOE_TIER_BACKFILL");
        if (on) {
            GGML_LOG_INFO("moe tier: experts in neither RAM nor VRAM are read while the tier is idle\n");
        }
        return on;
    }();
    return on;
}

static moe_tier_slot & moe_tier_slot_at(const ggml_moe_tier * tier, int index) {
    return tier->chunk_slots[index >> moe_tier_chunk_bits][index & ((1 << moe_tier_chunk_bits) - 1)];
}

static moe_tier_class & moe_tier_class_of(ggml_moe_tier * tier, int index) {
    return tier->classes[tier->chunk_class[index >> moe_tier_chunk_bits]];
}

static char * moe_tier_slot_base(const ggml_moe_tier * tier, int index) {
    const int chunk = index >> moe_tier_chunk_bits;
    return tier->arena + (size_t) chunk * ggml_moe_tier_chunk_bytes +
        (size_t) (index & ((1 << moe_tier_chunk_bits) - 1)) * tier->classes[tier->chunk_class[chunk]].slot_bytes;
}

// The index of the class's slot i.
static int moe_tier_class_slot(const moe_tier_class & cls, int i) {
    return cls.chunks[i / cls.chunk_slots] << moe_tier_chunk_bits | i % cls.chunk_slots;
}

// The slots a resolve's demanded set may take: its x, gate and sibling routes read one layer's experts
// (next-layer hints get slots only while some are left).
static int moe_tier_class_set(const moe_tier_class & cls) {
    return (int) std::min<size_t>(moe_tier_box_max, cls.set_max);
}

// A resolve must always find slots outside its own set.
static int moe_tier_class_min(const moe_tier_class & cls) {
    return moe_tier_class_set(cls) + 64;
}

static bool moe_tier_chunk_far(int chunk) {
    return ggml_moe_tier_chunk_far(chunk, moe_tier_far_pct());
}

static bool moe_tier_slot_far(int index) {
    return moe_tier_chunk_far(index >> moe_tier_chunk_bits);
}

// Mode 3: the node an expert's slots come from, the same for every route of its layer, so the
// host can compute a far expert from far memory alone.
static bool moe_tier_want_far(const ggml_moe_tier_route & route, int32_t expert) {
    const int pct = moe_tier_far_pct();
    if (pct == 0) {
        return false;
    }
    uint32_t h = (uint32_t) expert*0x9e3779b1u ^ (uint32_t) (route.group + 1)*0x85ebca6bu;
    h ^= h >> 16;
    h *= 0x7feb352du;
    h ^= h >> 15;
    return (int) (h % 100) < pct;
}

// Pins the rest of the arena in the background, a chunk at a time, while the
// host still has room: the budget is a snapshot from before the first prompt.
// Pins no more slots of a class than its routes have experts, waiting for later routes.
// EXP GGML_CUDA_MOE_TIER_NUMA=1: device d's arena pages come from NUMA node d % nodes. Pinning a page
// faults it in on the node of the calling thread, so the registering threads run on that node's cpus.
// Devices that read their host experts from different nodes do not share one node's memory bandwidth
// (measured, 2 sockets, 4 devices on one: 2 devices 41 vs 31 GB/s in total, 4 devices 53 vs 35).
// =2: only the first half of every slot comes from that node, the second half from the next one, so
// the device and the peer that copies the second half of a split miss (exl3 peer lane) read different nodes.
// =3: whole chunks from node 0 or node 1 (moe_tier_chunk_far): the CPU share computes the experts on
// node 1 from node 1's memory while the GPUs copy the rest from node 0's (no shared controller).
#ifdef __linux__
#include <sched.h>
static bool moe_tier_numa_pin(int index, cpu_set_t * old) {
    if (moe_tier_numa_mode() == 0) {
        return false;
    }
    static const std::vector<std::string> lists = [] {
        std::vector<std::string> lists;
        for (int node = 0; node < 64; node++) {
            char path[96], buf[1024] = "";
            snprintf(path, sizeof(path), "/sys/devices/system/node/node%d/cpulist", node);
            FILE * f = fopen(path, "r");
            if (!f) {
                break;
            }
            const bool ok = fgets(buf, sizeof(buf), f) != nullptr;
            fclose(f);
            if (ok) {
                lists.push_back(buf);
            }
        }
        return lists;
    }();
    if (lists.size() < 2) {
        return false;
    }
    cpu_set_t set;
    CPU_ZERO(&set);
    const char * c = lists[index % lists.size()].c_str();
    while (*c >= '0' && *c <= '9') {
        char * end;
        long lo = strtol(c, &end, 10), hi = lo;
        if (*end == '-') {
            hi = strtol(end + 1, &end, 10);
        }
        for (long i = lo; i <= hi && i < CPU_SETSIZE; i++) {
            CPU_SET(i, &set);
        }
        c = *end == ',' ? end + 1 : end;
    }
    if (old) {
        sched_getaffinity(0, sizeof(*old), old);
    }
    return sched_setaffinity(0, sizeof(set), &set) == 0;
}

// Faults in count slots from base before they are pinned: halves from two nodes in mode 2, all from
// the chunk's node in mode 3.
static void moe_tier_numa_place(const ggml_moe_tier * tier, char * base, size_t slot_bytes, int count, bool far) {
    const int mode = moe_tier_numa_mode();
    if (mode != 2 && mode != 3) {
        return;
    }
    const size_t half = mode == 3 ? 0 : (slot_bytes / 2 + 4095) & ~(size_t) 4095;
    for (int side = 0; side < 2; side++) {
        if (mode == 3 && far != (side == 1)) {
            continue;
        }
        if (!moe_tier_numa_pin(mode == 3 ? side : tier->device + side, nullptr)) {
            return;
        }
        for (int i = 0; i < count; i++) {
            volatile char * slot = base + (size_t) i * slot_bytes;
            const size_t end = side == 1 || mode == 3 ? slot_bytes : half;
            for (size_t at = side == 0 ? 0 : half; at < end; at += 4096) {
                slot[at] = 0;
            }
        }
    }
    moe_tier_numa_pin(tier->device, nullptr);
}
#endif

// Pins up to count more slots of class c: the rest of its last chunk, else a new chunk from the node
// the class's chunks alternate to (mode 3). The slots pinned: 0 once the arena or the host is full.
static int moe_tier_grow_class(ggml_moe_tier * tier, int c, int count, bool check_headroom) {
    std::lock_guard<std::mutex> grow_lock(tier->grow_mu);
    moe_tier_class & cls = tier->classes[c];
    int chunk;
    int from;
    {
        std::lock_guard<std::mutex> lock(tier->mu);
        count = (int) std::min((size_t) count, (tier->pin_limit - tier->pinned) / cls.slot_bytes);
        from = cls.n_ready % cls.chunk_slots;
        if (count <= 0) {
            return 0;
        }
        if (from == 0) {
            const int n_chunks = (int) tier->chunk_class.size();
            const bool want = ggml_moe_tier_chunk_far((long long) cls.chunks.size(), moe_tier_far_pct());
            chunk = -1;
            // the other node's chunks once the wanted node's run out
            for (const bool far : {want, !want}) {
                int & next = tier->next_chunk[far];
                while (next < n_chunks && (moe_tier_chunk_far(next) != far || tier->chunk_class[next] >= 0)) {
                    next++;
                }
                if (next < n_chunks) {
                    chunk = next++;
                    break;
                }
            }
            if (chunk < 0) {
                return 0;
            }
            tier->chunk_class[chunk] = c;
        } else {
            chunk = cls.chunks.back();
        }
        count = std::min(count, cls.chunk_slots - from);
    }
    char * base = tier->arena + (size_t) chunk * ggml_moe_tier_chunk_bytes + (size_t) from * cls.slot_bytes;
    const size_t bytes = (size_t) count * cls.slot_bytes;
    // a new chunk left unpinned goes back to its node
    auto unclaim = [&] {
        if (from == 0) {
            std::lock_guard<std::mutex> lock(tier->mu);
            tier->chunk_class[chunk] = -1;
            int & next = tier->next_chunk[moe_tier_chunk_far(chunk)];
            next = std::min(next, chunk);
        }
        return 0;
    };
    if (check_headroom && moe_tier_headroom() < bytes) {
        GGML_LOG_INFO("moe tier: device %d: RAM arena stops at %.1f GiB: host headroom\n", tier->device,
                (double) tier->pinned / (1ull << 30));
        return unclaim();
    }
#ifdef __linux__
    moe_tier_numa_place(tier, base, cls.slot_bytes, count, moe_tier_chunk_far(chunk));
#endif
    std::unique_ptr<moe_tier_slot[]> slots;
    if (from == 0) {
        slots.reset(new moe_tier_slot[cls.chunk_slots]);
        for (int i = 0; i < cls.chunk_slots; i++) {
            slots[i].tier = tier;
            slots[i].index = chunk << moe_tier_chunk_bits | i;
        }
    }
    cudaError_t error = cudaHostRegister(base, bytes, cudaHostRegisterMapped | cudaHostRegisterPortable);
    void * device = nullptr;
    if (error == cudaSuccess) {
        error = cudaHostGetDevicePointer(&device, base, 0);
        // resolve kernels test table entries against the host range
        if (error != cudaSuccess || device != base) {
            cudaHostUnregister(base);
            error = error != cudaSuccess ? error : cudaErrorNotSupported;
        }
    }
    if (error != cudaSuccess) {
        (void) cudaGetLastError();
        GGML_LOG_WARN("moe tier: device %d: RAM arena stops at %.1f GiB: %s\n", tier->device,
                (double) tier->pinned / (1ull << 30), cudaGetErrorString(error));
        return unclaim();
    }
    std::lock_guard<std::mutex> lock(tier->mu);
    if (from == 0) {
        tier->chunk_slots[chunk] = std::move(slots);
        cls.chunks.push_back(chunk);
    }
    tier->registered.push_back({base, bytes});
    for (int i = from + count - 1; i >= from; i--) {
        cls.free_slots[moe_tier_chunk_far(chunk)].push_back(chunk << moe_tier_chunk_bits | i);
    }
    cls.n_ready += count;
    tier->pinned += bytes;
    return count;
}

// Called under tier->mu. The class the grower pins slots for next, the one furthest below its cap in
// bytes, and the slots it lacks; -1 while every class has its cap or the arena its limit.
static int moe_tier_grow_pick(const ggml_moe_tier * tier, int & count) {
    int pick = -1;
    size_t most = 0;
    for (int c = 0; c < tier->n_classes; c++) {
        const moe_tier_class & cls = tier->classes[c];
        if (cls.n_expert == 0 || tier->pinned + cls.slot_bytes > tier->pin_limit) {
            continue;
        }
        const size_t cap = std::max(std::min(cls.n_expert, cls.target), (size_t) moe_tier_class_min(cls));
        if (cap > (size_t) cls.n_ready && (cap - cls.n_ready)*cls.slot_bytes > most) {
            most = (cap - cls.n_ready)*cls.slot_bytes;
            pick = c;
            count = (int) std::min<size_t>(cap - cls.n_ready, 1 << 30);
        }
    }
    return pick;
}

// Pins class c up to the slots a resolve needs once a layer of it holds set experts; false when it cannot.
static bool moe_tier_grow_min(ggml_moe_tier * tier, int c, size_t set) {
#ifdef __linux__
    cpu_set_t old;
    const bool pinned = moe_tier_numa_pin(tier->device, &old);
#endif
    bool ok = true;
    for (;;) {
        int count;
        {
            std::lock_guard<std::mutex> lock(tier->mu);
            const moe_tier_class & cls = tier->classes[c];
            count = (int) std::min<size_t>(moe_tier_box_max, std::max(cls.set_max, set)) + 64 - cls.n_ready;
        }
        if (count <= 0 || moe_tier_grow_class(tier, c, count, false) == 0) {
            ok = count <= 0;
            break;
        }
    }
#ifdef __linux__
    if (pinned) {
        sched_setaffinity(0, sizeof(old), &old);
    }
#endif
    return ok;
}

static void moe_tier_grow(ggml_moe_tier * tier) {
    ggml_cuda_set_device(tier->device);
#ifdef __linux__
    moe_tier_numa_pin(tier->device, nullptr);
#endif
    for (;;) {
        int c = -1;
        int count = 0;
        {
            std::unique_lock<std::mutex> lock(tier->mu);
            tier->grow_cv.wait(lock, [&] {
                c = moe_tier_grow_pick(tier, count);
                return tier->stopping.load() || c >= 0;
            });
        }
        if (tier->stopping.load() || moe_tier_grow_class(tier, c, count, true) == 0) {
            break;
        }
    }
}

static void moe_tier_sort_unique(std::vector<uint32_t> & keys) {
    std::sort(keys.begin(), keys.end());
    keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
}

// set gets every posted key, hints those of them that are next-layer predictions.
static bool moe_tier_read_set(const ggml_moe_tier * tier, uint32_t & seq, std::vector<uint32_t> & set,
        std::vector<uint32_t> & hints) {
    const volatile moe_tier_box * box = tier->box;
    seq = box->seq;
    if (seq & 1) {
        return false;
    }
    std::atomic_thread_fence(std::memory_order_acquire);
    const uint32_t n = std::min((uint32_t) box->n, (uint32_t) moe_tier_box_max);
    const uint32_t hint_from = std::min((uint32_t) box->hint_from, n);
    set.resize(n);
    for (size_t i = 0; i < set.size(); i++) {
        set[i] = box->keys[i];
    }
    std::atomic_thread_fence(std::memory_order_acquire);
    if (box->seq != seq) {
        return false;
    }
    hints.assign(set.begin() + hint_from, set.end());
    moe_tier_sort_unique(set);
    moe_tier_sort_unique(hints);
    return true;
}

static void moe_tier_publish(ggml_moe_tier_route & route, int32_t expert, const void * value) {
    *(const void * volatile *) &route.ram[expert] = value;
}

static uint64_t moe_tier_expert_offset(const ggml_moe_tier_route & route, int32_t expert) {
    return route.offset + (uint64_t) expert * route.expert_stride;
}

// Called under tier->mu. The slot's expert starts where its direct read places it.
static const void * moe_tier_slot_data(const ggml_moe_tier * tier, int index) {
    const moe_tier_slot & slot = moe_tier_slot_at(tier, index);
    const uint64_t offset = moe_tier_expert_offset(*tier->routes[slot.route], slot.expert);
    return moe_tier_slot_base(tier, index) + (offset & (GGML_MOE_STORE_ALIGN - 1));
}

static void moe_tier_slot_assign(ggml_moe_tier * tier, int index, int32_t route, int32_t expert, bool loading) {
    moe_tier_slot & slot = moe_tier_slot_at(tier, index);
    slot.route = route;
    slot.expert = expert;
    slot.loading = loading;
    slot.keep = false;
    tier->routes[route]->slot[expert] = index;
}

static void moe_tier_slot_release(ggml_moe_tier * tier, int index) {
    moe_tier_slot & slot = moe_tier_slot_at(tier, index);
    tier->routes[slot.route]->slot[slot.expert] = -1;
    slot.route = -1;
    moe_tier_class_of(tier, index).free_slots[moe_tier_slot_far(index)].push_back(index);
}

static void moe_tier_loaded(void * user, bool ok) {
    moe_tier_slot & slot = *(moe_tier_slot *) user;
    ggml_moe_tier * tier = slot.tier;
    const int index = slot.index;
    const auto now = std::chrono::steady_clock::now();
    {
        std::lock_guard<std::mutex> lock(tier->mu);
        ggml_moe_tier_route & route = *tier->routes[slot.route];
        slot.loading = false;
        const bool backfill = slot.backfill;
        slot.backfill = false;
        tier->backfill_inflight -= backfill;
        if (ok) {
            moe_tier_publish(route, slot.expert, moe_tier_slot_data(tier, index));
            if (backfill) {
                tier->backfills++;
            } else {
                tier->loads++;
                tier->load_bytes += (long long) route.expert_size;
                tier->load_us += std::chrono::duration_cast<std::chrono::microseconds>(now - slot.queued).count();
            }
        } else {
            moe_tier_slot_release(tier, index);
            tier->load_failures++;
            tier->retry = true;
        }
    }
    // a prefill may wait on it
    tier->ring_cv.notify_all();
}

struct moe_tier_victim {
    int slot;
    int32_t route;
    int32_t expert;
};

struct moe_tier_read {
    int file;
    uint64_t offset;
    size_t size;
    int slot;
    int priority;
    size_t seg_stride;
    uint32_t n_seg;
};

static moe_tier_read moe_tier_read_of(const ggml_moe_tier_route & route, int32_t expert, int slot, int priority) {
    return {route.file, moe_tier_expert_offset(route, expert), route.expert_size, slot, priority, route.seg_stride, route.n_seg};
}

// Starts reads into their slots; outside tier->mu, since a rejected read completes inside the call.
static void moe_tier_issue(ggml_moe_tier * tier, const std::vector<moe_tier_read> & reads) {
    const auto now = std::chrono::steady_clock::now();
    for (const moe_tier_read & read : reads) {
        moe_tier_slot & slot = moe_tier_slot_at(tier, read.slot);
        slot.queued = now;
        ggml_moe_store_read_strided(tier->store, read.file, read.offset, read.size / read.n_seg, read.seg_stride, read.n_seg,
                moe_tier_slot_base(tier, read.slot), read.priority, moe_tier_loaded, &slot);
    }
}

// Called under tier->mu.
// A free slot of the class on the wanted node, else on the other.
static int moe_tier_free_slot(moe_tier_class & cls, bool far) {
    std::vector<int> & list = cls.free_slots[far].empty() ? cls.free_slots[!far] : cls.free_slots[far];
    if (list.empty()) {
        return -1;
    }
    const int index = list.back();
    list.pop_back();
    return index;
}

// Called under tier->mu. A prefill read takes a free slot, so prompts fill the arena,
// but never evicts: it lands unreferenced, and CLOCK takes it before the decode set.
static bool moe_tier_admit(ggml_moe_tier * tier, ggml_moe_tier_route & route, int32_t expert,
        std::vector<moe_tier_read> & reads) {
    const int index = moe_tier_free_slot(tier->classes[route.cls], moe_tier_want_far(route, expert));
    if (index < 0) {
        return false;
    }
    moe_tier_slot_assign(tier, index, route.id, expert, true);
    moe_tier_slot_at(tier, index).ref = false;
    moe_tier_slot_at(tier, index).hinted = false;
    reads.push_back(moe_tier_read_of(route, expert, index, GGML_MOE_STORE_PREFILL));
    return true;
}

// Called under tier->mu. A slot no eviction may take while set is posted.
static bool moe_tier_held(const moe_tier_slot & slot, const std::vector<uint32_t> & set) {
    return slot.route < 0 || slot.loading || slot.pins > 0 ||
        std::binary_search(set.begin(), set.end(), moe_tier_key(slot.route, slot.expert));
}

// Called under tier->mu, once key's table entry is nulled: true when a set posted since seq names
// key. A resolve that posts after the fence reads the null; one that posted before it is in the box.
static bool moe_tier_named_since(const ggml_moe_tier * tier, uint32_t seq, std::vector<uint32_t> & set,
        std::vector<uint32_t> & hints, uint32_t key) {
    std::atomic_thread_fence(std::memory_order_seq_cst);
    uint32_t posted;
    while (!moe_tier_read_set(tier, posted, set, hints)) {
    }
    return posted != seq && std::binary_search(set.begin(), set.end(), key);
}

// Called under tier->mu. A free slot of the class, or one taken by CLOCK from an expert outside
// set: VRAM-resident experts first, then any not referenced since the hand passed.
// A hint takes only what CLOCK would, without spending other slots' second chance.
// Mode 3: when CLOCK's victim is on the other node, a cold slot on the wanted node a little
// past it, found without moving the hand or spending a second chance: CLOCK's victim stays next.
static int moe_tier_take_slot(ggml_moe_tier * tier, moe_tier_class & cls, const std::vector<uint32_t> & set, bool hint,
        bool far, std::vector<moe_tier_victim> & victims) {
    const int free_index = moe_tier_free_slot(cls, far);
    if (free_index >= 0) {
        return free_index;
    }
    auto evict = [&](int index) {
        moe_tier_slot & slot = moe_tier_slot_at(tier, index);
        ggml_moe_tier_route & route = *tier->routes[slot.route];
        moe_tier_publish(route, slot.expert, nullptr);
        route.slot[slot.expert] = -1;
        victims.push_back({index, slot.route, slot.expert});
        tier->evictions++;
        return index;
    };
    auto held = [&](const moe_tier_slot & slot) {
        return moe_tier_held(slot, set);
    };
    // VRAM-resident experts are cold whatever their ref bit, but not their keep bit
    auto cold = [&](const moe_tier_slot & slot) {
        return !slot.keep && (!slot.ref || tier->routes[slot.route]->vram[slot.expert].load(std::memory_order_relaxed));
    };
    for (int step = 0; step < 3*cls.n_ready; step++) {
        const int i = cls.hand;
        cls.hand = (cls.hand + 1) % cls.n_ready;
        const int index = moe_tier_class_slot(cls, i);
        moe_tier_slot & slot = moe_tier_slot_at(tier, index);
        if (held(slot)) {
            continue;
        }
        if (!cold(slot)) {
            if (!hint) {
                // a kept copy gets one more pass, as a ref, for its expert's VRAM copy to go
                slot.ref = slot.keep;
                slot.keep = false;
            }
            continue;
        }
        if (moe_tier_far_pct() > 0 && moe_tier_slot_far(index) != far) {
            for (int k = 0, j = cls.hand; k < 64; k++, j = (j + 1) % cls.n_ready) {
                const int other = moe_tier_class_slot(cls, j);
                const moe_tier_slot & near = moe_tier_slot_at(tier, other);
                if (moe_tier_slot_far(other) == far && !held(near) && cold(near)) {
                    cls.hand = i;
                    return evict(other);
                }
            }
        }
        return evict(index);
    }
    return -1;
}

// Gives every key of the posted set a resident or loading slot, hints last and only
// while slots last, then starts the reads.
static void moe_tier_serve(ggml_moe_tier * tier, uint32_t seq, std::vector<uint32_t> & set,
        std::vector<uint32_t> & hints) {
    std::vector<std::pair<int, bool>> loading; // slot, hinted
    std::vector<moe_tier_victim> victims;
    std::vector<moe_tier_read> reads;
    std::vector<int> promote; // speculative reads in flight that the set demands
    long long hint_reads = 0;
    {
        std::lock_guard<std::mutex> lock(tier->mu);
        // false only when the key's class has no slot left; a mispredicted hint gets no second
        // chance from CLOCK, a demand marks it
        bool full[moe_tier_classes_max];
        auto place = [&](uint32_t key, bool hint) {
            const int32_t route_id = (int32_t) (key >> 16);
            const int32_t expert = (int32_t) (key & 0xffff);
            if (route_id >= (int) tier->routes.size() || expert >= tier->routes[route_id]->n_expert) {
                return true;
            }
            ggml_moe_tier_route & route = *tier->routes[route_id];
            if (route.slot[expert] >= 0) {
                moe_tier_slot & slot = moe_tier_slot_at(tier, route.slot[expert]);
                if (!hint) {
                    if (slot.loading && !slot.ref) {
                        promote.push_back(route.slot[expert]);
                    }
                    slot.ref = true;
                    tier->hint_used += slot.hinted ? 1 : 0;
                    slot.hinted = false;
                }
                return true;
            }
            if (full[route.cls]) {
                return false;
            }
            const int index = moe_tier_take_slot(tier, tier->classes[route.cls], set, hint, moe_tier_want_far(route, expert), victims);
            if (index < 0) {
                full[route.cls] = true;
                return false;
            }
            moe_tier_slot_assign(tier, index, route_id, expert, true);
            moe_tier_slot_at(tier, index).ref = !hint;
            moe_tier_slot_at(tier, index).hinted = hint;
            loading.push_back({index, hint});
            return true;
        };
        for (;;) {
            victims.clear();
            std::fill(full, full + moe_tier_classes_max, false);
            bool short_of_slots = false;
            for (const uint32_t key : set) {
                if (!std::binary_search(hints.begin(), hints.end(), key) && !place(key, false)) {
                    short_of_slots = true;
                }
            }
            if (!short_of_slots) {
                for (const uint32_t key : hints) {
                    place(key, true);
                }
            }
            tier->retry = short_of_slots;
            if (victims.empty()) {
                break;
            }
            // A resolve that posts after this fence reads the nulled entries; one that
            // posted before it is in the box now. Hand back victims the newer set names.
            std::atomic_thread_fence(std::memory_order_seq_cst);
            uint32_t now;
            while (!moe_tier_read_set(tier, now, set, hints)) {
            }
            if (now == seq) {
                break;
            }
            seq = now;
            for (const moe_tier_victim & victim : victims) {
                if (!std::binary_search(set.begin(), set.end(),
                        moe_tier_key(victim.route, victim.expert))) {
                    continue;
                }
                const moe_tier_slot & slot = moe_tier_slot_at(tier, victim.slot);
                tier->routes[slot.route]->slot[slot.expert] = -1;
                loading.erase(std::find_if(loading.begin(), loading.end(),
                        [&](const std::pair<int, bool> & load) { return load.first == victim.slot; }));
                moe_tier_slot_assign(tier, victim.slot, victim.route, victim.expert, false);
                moe_tier_slot_at(tier, victim.slot).hinted = false;
                moe_tier_publish(*tier->routes[victim.route], victim.expert, moe_tier_slot_data(tier, victim.slot));
                tier->evictions--;
            }
        }
        // routes may grow once the lock drops
        for (const auto & [index, hint] : loading) {
            const moe_tier_slot & slot = moe_tier_slot_at(tier, index);
            const ggml_moe_tier_route & route = *tier->routes[slot.route];
            reads.push_back(moe_tier_read_of(route, slot.expert, index, hint ? GGML_MOE_STORE_HINT : GGML_MOE_STORE_DEMAND));
            hint_reads += hint;
        }
    }
    tier->sets++;
    tier->miss_sets += (long long) reads.size() > hint_reads;
    tier->hint_loads += hint_reads;
    tier->promoted += (long long) promote.size();
    if (moe_tier_promote_enabled()) {
        for (const int index : promote) {
            ggml_moe_store_promote(tier->store, &moe_tier_slot_at(tier, index), GGML_MOE_STORE_DEMAND);
        }
    }
    moe_tier_issue(tier, reads);
}

// While no set arrives, an expert in neither RAM nor VRAM reads into
// a free slot or into one holding a VRAM-resident expert's copy. The cache evicts only experts with a
// RAM copy, so once RAM and VRAM cover every expert the copies left are the ones its evictions need,
// and decode stops waiting on the store. A copy goes the way serve's victims go: nulled, then handed
// back if a set posted before the fence names it. GGML_CUDA_MOE_TIER_BACKFILL=0 turns it off.
static void moe_tier_backfill(ggml_moe_tier * tier, std::vector<uint32_t> & set, std::vector<uint32_t> & hints) {
    constexpr int inflight_max = 2;
    const auto now = std::chrono::steady_clock::now();
    uint32_t seq;
    if (now < tier->backfill_rest || tier->backfill_inflight.load() >= inflight_max ||
        !moe_tier_read_set(tier, seq, set, hints)) {
        return;
    }
    std::vector<moe_tier_read> reads;
    {
        std::lock_guard<std::mutex> lock(tier->mu);
        ggml_moe_tier_route * route = nullptr;
        int32_t expert = -1;
        // one pass over every route's experts, plus a step per route change
        for (size_t k = 0; k < tier->n_expert + tier->routes.size() && !route; k++) {
            if (tier->backfill_route >= (int) tier->routes.size()) {
                tier->backfill_route = 0;
                tier->backfill_expert = 0;
            }
            ggml_moe_tier_route & r = *tier->routes[tier->backfill_route];
            if (tier->backfill_expert >= r.n_expert) {
                tier->backfill_route++;
                tier->backfill_expert = 0;
                continue;
            }
            const int32_t e = tier->backfill_expert++;
            if (r.slot[e] < 0 && !r.vram[e].load(std::memory_order_relaxed)) {
                route = &r;
                expert = e;
            }
        }
        if (!route) {
            tier->backfill_rest = now + std::chrono::seconds(2);
            return;
        }
        const bool far = moe_tier_want_far(*route, expert);
        moe_tier_class & cls = tier->classes[route->cls];
        int index = moe_tier_free_slot(cls, far);
        moe_tier_victim victim = {-1, -1, -1};
        if (index < 0) {
            for (int k = 0; k < cls.n_ready && index < 0; k++) {
                const int i = moe_tier_class_slot(cls, cls.vram_hand);
                cls.vram_hand = (cls.vram_hand + 1) % cls.n_ready;
                const moe_tier_slot & slot = moe_tier_slot_at(tier, i);
                if (!moe_tier_held(slot, set) && !slot.keep && tier->routes[slot.route]->vram[slot.expert].load(std::memory_order_relaxed) &&
                        (moe_tier_far_pct() == 0 || moe_tier_slot_far(i) == far)) {
                    index = i;
                }
            }
            if (index < 0) {
                tier->backfill_expert--; // this expert again, once copies free up
                tier->backfill_rest = now + std::chrono::milliseconds(100);
                return;
            }
            const moe_tier_slot & slot = moe_tier_slot_at(tier, index);
            victim = {index, slot.route, slot.expert};
            moe_tier_publish(*tier->routes[slot.route], slot.expert, nullptr);
            tier->routes[slot.route]->slot[slot.expert] = -1;
        }
        moe_tier_slot_assign(tier, index, route->id, expert, true);
        if (victim.slot >= 0) {
            if (moe_tier_named_since(tier, seq, set, hints, moe_tier_key(victim.route, victim.expert))) {
                route->slot[expert] = -1;
                moe_tier_slot_assign(tier, index, victim.route, victim.expert, false);
                moe_tier_publish(*tier->routes[victim.route], victim.expert, moe_tier_slot_data(tier, index));
                tier->backfill_expert--;
                return;
            }
        }
        moe_tier_slot & slot = moe_tier_slot_at(tier, index);
        slot.ref = false;
        slot.hinted = false;
        slot.backfill = true;
        tier->backfill_inflight++;
        reads.push_back(moe_tier_read_of(*route, expert, index, GGML_MOE_STORE_SEED));
    }
    moe_tier_issue(tier, reads);
}

// Polls the box: spins while sets arrive, then backs off to sleeps.
static void moe_tier_thread(ggml_moe_tier * tier) {
    using clock = std::chrono::steady_clock;
    std::vector<uint32_t> set;
    std::vector<uint32_t> hints;
    uint32_t seen = 0;
    clock::time_point active = clock::now();
    while (!tier->stopping.load()) {
        const uint32_t seq = ((const volatile moe_tier_box *) tier->box)->seq;
        if (seq != seen || tier->retry.load()) {
            const bool fresh = seq != seen;
            uint32_t consistent;
            if (moe_tier_read_set(tier, consistent, set, hints)) {
                seen = consistent;
                moe_tier_serve(tier, consistent, set, hints);
                active = clock::now();
            }
            if (!fresh) {
                // a retry: slots free only as reads land and pins drop
                std::this_thread::sleep_for(std::chrono::microseconds(20));
            }
            continue;
        }
        const auto idle = clock::now() - active;
        if (moe_tier_backfill_enabled() && idle > std::chrono::microseconds(500)) {
            moe_tier_backfill(tier, set, hints);
        }
        if (idle > std::chrono::seconds(1)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        } else if (idle > std::chrono::milliseconds(100)) {
            std::this_thread::sleep_for(std::chrono::microseconds(500));
        } else if (idle > std::chrono::microseconds(200)) {
            std::this_thread::sleep_for(std::chrono::microseconds(20));
        }
    }
}

void ggml_moe_tier_free(ggml_moe_tier * tier) {
    if (!tier) {
        return;
    }
    // its callbacks take tier->mu
    ggml_moe_tier_save_join(tier);
    if (tier->save_stream) {
        cudaStreamDestroy(tier->save_stream);
    }
    {
        std::lock_guard<std::mutex> lock(tier->mu);
        tier->stopping = true;
    }
    tier->grow_cv.notify_all();
    if (tier->thread.joinable()) {
        tier->thread.join();
    }
    if (tier->grower.joinable()) {
        tier->grower.join();
    }
    // reads still in flight land in the arena and the ring
    ggml_moe_store_free(tier->store);
    for (const moe_tier_stage & stage : tier->stages) {
        cudaEventDestroy(stage.copied);
    }
    if (tier->ring) {
        cudaFreeHost(tier->ring);
    }
    for (const auto & range : tier->registered) {
        cudaHostUnregister(range.first);
    }
    if (tier->arena) {
        munmap(tier->arena, tier->reserved);
    }
    tier->routes.clear();
    if (tier->box) {
        cudaFreeHost(tier->box);
    }
    if (tier->d_seq) {
        cudaFree(tier->d_seq);
    }
    if (tier->d_scores) {
        cudaFree(tier->d_scores);
    }
    if (tier->d_hint) {
        cudaFree(tier->d_hint);
    }
    if (tier->d_jobs) {
        cudaFree(tier->d_jobs);
    }
    if (tier->side) {
        cudaStreamDestroy(tier->side);
        cudaEventDestroy(tier->fork_event);
        cudaEventDestroy(tier->join_event);
        for (cudaEvent_t event : tier->sib_event) {
            cudaEventDestroy(event);
        }
    }
    {
        std::lock_guard<std::mutex> lock(g_moe_tier_device_mu);
        g_moe_tiers.erase(std::remove(g_moe_tiers.begin(), g_moe_tiers.end(), tier), g_moe_tiers.end());
    }
    (void) cudaGetLastError();
    {
        std::lock_guard<std::mutex> lock(g_moe_tier_claim_mu);
        g_moe_tier_claimed -= tier->claimed;
    }
    delete tier;
}

// Room for any expert of expert_size bytes wherever its direct read starts.
static size_t moe_tier_slot_bytes(size_t expert_size) {
    return ggml_moe_store_span(GGML_MOE_STORE_ALIGN - 1, expert_size);
}

// Called under tier->mu. The class whose slots hold experts of slot_bytes, made when no class fits
// one without wasting an eighth of each slot; -1 when no class can hold them.
static int moe_tier_class_for(ggml_moe_tier * tier, size_t slot_bytes) {
    if (slot_bytes > ggml_moe_tier_chunk_bytes / 4) {
        return -1;
    }
    int fit = -1;
    for (int c = 0; c < tier->n_classes; c++) {
        const size_t have = tier->classes[c].slot_bytes;
        if (have >= slot_bytes && (fit < 0 || have < tier->classes[fit].slot_bytes)) {
            fit = c;
        }
    }
    if ((fit >= 0 && tier->classes[fit].slot_bytes <= slot_bytes + slot_bytes / 7) || tier->n_classes == moe_tier_classes_max) {
        return fit;
    }
    moe_tier_class & cls = tier->classes[tier->n_classes];
    cls.slot_bytes = slot_bytes;
    cls.chunk_slots = (int) std::min<size_t>(1 << moe_tier_chunk_bits, ggml_moe_tier_chunk_bytes / slot_bytes);
    return tier->n_classes++;
}

// Splits the live tiers' budgets by need, each class's experts beyond what its device's cache pools
// hold, in bytes: auto budgets share one pool across tiers, a fixed budget splits only over its
// tier's classes. Expert ranges weighted by free VRAM leave unequal needs: an equal split left one
// arena slack while another evicted and reread its experts from disk.
static void moe_tier_retarget() {
    const bool pooled = moe_tier_auto();
    std::lock_guard<std::mutex> device_lock(g_moe_tier_device_mu);
    std::vector<std::pair<ggml_moe_tier *, long double>> needs;
    size_t pool = 0;
    long double total = 0.0;
    // a class's need, or with none in the tier its experts, so a fixed budget still pins its share
    auto need_of = [](const moe_tier_class & cls, bool any) {
        return (long double) (any ? cls.n_expert - std::min(cls.vram_slots, cls.n_expert) : cls.n_expert) * cls.slot_bytes;
    };
    for (ggml_moe_tier * tier : g_moe_tiers) {
        std::lock_guard<std::mutex> lock(tier->mu);
        long double need = 0.0;
        for (int c = 0; c < tier->n_classes; c++) {
            need += need_of(tier->classes[c], true);
        }
        needs.push_back({tier, need});
        pool += tier->budget;
        total += need;
    }
    for (const auto & [tier, need] : needs) {
        std::lock_guard<std::mutex> lock(tier->mu);
        const long double share = !pooled ? (long double) tier->budget : total > 0.0 ? pool * (need / total) : 0.0;
        long double weight = 0.0;
        for (int c = 0; c < tier->n_classes; c++) {
            weight += need_of(tier->classes[c], need > 0.0);
        }
        for (int c = 0; c < tier->n_classes; c++) {
            moe_tier_class & cls = tier->classes[c];
            const long double share_c = weight > 0.0 ? share * (need_of(cls, need > 0.0) / weight) : 0.0;
            cls.target = std::min(cls.n_expert, (size_t) (share_c / cls.slot_bytes));
        }
        tier->grow_cv.notify_all();
    }
}

ggml_moe_tier * ggml_moe_tier_create(int device, int n_share, cudaStream_t stream) {
    if (!ggml_moe_tier_enabled()) {
        return nullptr;
    }
    auto tier = new ggml_moe_tier;
    tier->device = device;
    tier->stream = stream;
    tier->budget = moe_tier_budget(n_share, tier->claimed);

    ggml_cuda_set_device(device);
    cudaError_t error = cudaHostAlloc((void **) &tier->box, sizeof(moe_tier_box), cudaHostAllocMapped | cudaHostAllocPortable);
    if (error == cudaSuccess) {
        memset(tier->box, 0, sizeof(moe_tier_box));
        error = cudaHostGetDevicePointer((void **) &tier->d_box, tier->box, 0);
    }
    if (error == cudaSuccess) {
        error = cudaMalloc((void **) &tier->d_seq, sizeof(uint32_t));
    }
    if (error == cudaSuccess) {
        error = cudaMemset(tier->d_seq, 0, sizeof(uint32_t));
    }
    if (error == cudaSuccess) {
        error = cudaMalloc((void **) &tier->d_scores, moe_tier_hint_rows * moe_tier_hint_experts * sizeof(float));
    }
    if (error == cudaSuccess) {
        error = cudaMalloc((void **) &tier->d_hint, moe_tier_hint_max * sizeof(int32_t));
    }
    if (error == cudaSuccess) {
        error = cudaMalloc((void **) &tier->d_jobs, (1 + moe_tier_sib_max) * sizeof(moe_tier_fetch_jobs));
    }
    if (error == cudaSuccess) {
        error = cudaMemset(tier->d_jobs, 0, (1 + moe_tier_sib_max) * sizeof(moe_tier_fetch_jobs));
    }
    int64_t readers = moe_tier_readers;
    moe_cache_env_i64("GGML_CUDA_MOE_TIER_READERS", 1, 256, readers);
    tier->store = error == cudaSuccess ? ggml_moe_store_init((int) readers, moe_tier_piece_bytes) : nullptr;
    if (!tier->store) {
        (void) cudaGetLastError();
        GGML_LOG_WARN("moe tier: device %d: setup failed; tier off\n", device);
        ggml_moe_tier_free(tier);
        return nullptr;
    }
    {
        std::lock_guard<std::mutex> lock(g_moe_tier_device_mu);
        g_moe_tiers.push_back(tier);
    }
    return tier;
}

// Pins the prefill ring out of the budget; without one, prefill copies stay the caller's.
static void moe_tier_ring_init(ggml_moe_tier * tier) {
    if (!moe_tier_prefill_enabled()) {
        return;
    }
    int64_t ring_mb = 1024;
    moe_cache_env_i64("GGML_CUDA_MOE_TIER_RING_MB", 0, 1 << 20, ring_mb);
    // the arena keeps at least three quarters of the budget, and its minimum slots; a stage holds
    // the largest expert
    size_t arena_min = 0;
    {
        std::lock_guard<std::mutex> lock(tier->mu);
        for (int c = 0; c < tier->n_classes; c++) {
            const moe_tier_class & cls = tier->classes[c];
            arena_min += (size_t) moe_tier_class_min(cls) * cls.slot_bytes;
            tier->stage_bytes = std::max(tier->stage_bytes, cls.slot_bytes);
        }
    }
    const size_t spare = tier->budget > arena_min ? tier->budget - arena_min : 0;
    const size_t n_stages = tier->stage_bytes ? std::min({(size_t) ring_mb << 20, tier->budget / 4, spare}) / tier->stage_bytes : 0;
    if (n_stages < 8) {
        return;
    }
    const size_t bytes = n_stages * tier->stage_bytes;
    if (cudaHostAlloc((void **) &tier->ring, bytes, cudaHostAllocPortable) != cudaSuccess) {
        (void) cudaGetLastError();
        tier->ring = nullptr;
        GGML_LOG_WARN("moe tier: device %d: cannot pin the prefill ring\n", tier->device);
        return;
    }
    {
        std::lock_guard<std::mutex> lock(tier->mu); // moe_tier_retarget reads it
        tier->budget -= bytes;
    }
    tier->stages.resize(n_stages);
    for (size_t i = 0; i < n_stages; i++) {
        moe_tier_stage & stage = tier->stages[i];
        stage.tier = tier;
        stage.buffer = tier->ring + i * tier->stage_bytes;
        CUDA_CHECK(cudaEventCreateWithFlags(&stage.copied, cudaEventDisableTiming));
    }
}

// Reserves the arena and pins the minimum of every class with routes so far.
static void moe_tier_start(ggml_moe_tier * tier) {
    moe_tier_ring_init(tier);
    size_t reserve = moe_tier_capacity(tier);
    // chunks for the pins at most: each class fills three quarters of a chunk but its last, and
    // mode 3 may leave a chunk per class on the other node
    size_t fill = ggml_moe_tier_chunk_bytes / 4 * 3;
    {
        std::lock_guard<std::mutex> lock(tier->mu);
        for (int c = 0; c < tier->n_classes; c++) {
            fill = std::min(fill, (size_t) tier->classes[c].chunk_slots * tier->classes[c].slot_bytes);
        }
    }
    auto reserve_chunks = [&](size_t bytes) {
        const size_t n_chunks = bytes / fill + 1 + 2*moe_tier_classes_max;
        void * arena = mmap(nullptr, n_chunks * ggml_moe_tier_chunk_bytes, PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        return std::make_pair(arena, n_chunks);
    };
    auto [arena, n_chunks] = reserve_chunks(reserve);
    if (arena == MAP_FAILED && reserve > tier->budget) {
        reserve = tier->budget;
        std::tie(arena, n_chunks) = reserve_chunks(reserve);
    }
    if (arena == MAP_FAILED || n_chunks > (size_t) INT_MAX >> moe_tier_chunk_bits) {
        GGML_ABORT("moe tier: device %d: cannot reserve the RAM arena; run with GGML_CUDA_MOE_TIER=off", tier->device);
    }
    {
        std::lock_guard<std::mutex> lock(tier->mu);
        tier->reserved = n_chunks * ggml_moe_tier_chunk_bytes;
        tier->pin_limit = reserve;
        tier->chunk_slots.resize(n_chunks);
        tier->chunk_class.assign(n_chunks, -1);
        tier->arena = (char *) arena;
    }
#ifdef __linux__
    if (moe_tier_numa_mode() >= 2) {
        // a huge page would put both halves of a slot, or two chunks' slots, on one node
        madvise(arena, tier->reserved, MADV_NOHUGEPAGE);
    }
#endif
    // a resolve must always find slots outside its own set
    int n_classes;
    {
        std::lock_guard<std::mutex> lock(tier->mu);
        n_classes = tier->n_classes;
    }
    for (int c = 0; c < n_classes; c++) {
        if (tier->classes[c].n_expert > 0 && !moe_tier_grow_min(tier, c, 0)) {
            GGML_ABORT("moe tier: device %d: cannot pin the RAM arena; run with GGML_CUDA_MOE_TIER=off", tier->device);
        }
    }
#ifdef __linux__
    cpu_set_t old;
    if (moe_tier_numa_pin(tier->device, &old)) {
        sched_setaffinity(0, sizeof(old), &old);
        if (moe_tier_numa_mode() == 3) {
            GGML_LOG_INFO("moe tier: device %d: whole arena chunks from NUMA node 0 or 1, %d%% of them from node 1\n",
                    tier->device, moe_tier_far_pct());
        } else {
            GGML_LOG_INFO("moe tier: device %d: arena pages from its own NUMA node%s\n", tier->device,
                    moe_tier_numa_mode() == 2 ? ", second half of each slot from the next" : "");
        }
    }
#endif
    // the ring left the budget
    moe_tier_retarget();
    tier->thread = std::thread(moe_tier_thread, tier);
    tier->grower = std::thread(moe_tier_grow, tier);
    GGML_LOG_INFO("moe tier: device %d: %.1f GiB RAM arena budget (%.1f GiB pinned at most), %d slot sizes\n", tier->device,
            (double) tier->budget / (1ull << 30), (double) reserve / (1ull << 30), n_classes);
}

void ggml_moe_tier_log_stats(const ggml_moe_tier * tier, int device) {
    if (!tier) {
        return;
    }
    std::lock_guard<std::mutex> lock(const_cast<std::mutex &>(tier->mu));
    int n_ready = 0;
    long long target = 0;
    size_t vram = 0;
    int n_pinned = 0;
    for (int c = 0; c < tier->n_classes; c++) {
        const moe_tier_class & cls = tier->classes[c];
        GGML_LOG_INFO("moe tier: device %d: %.2f MiB slots: %d pinned (target %lld of %zu experts, %zu in VRAM)\n", device,
                (double) cls.slot_bytes / (1 << 20), cls.n_ready, cls.target == SIZE_MAX ? -1ll : (long long) cls.target,
                cls.n_expert, cls.vram_slots);
        n_ready += cls.n_ready;
        target = target < 0 || cls.target == SIZE_MAX ? -1 : target + (long long) cls.target;
        vram += cls.vram_slots;
        n_pinned += cls.n_pinned;
    }
    const long long loads = tier->loads.load();
    GGML_LOG_INFO("moe tier: device %d: %d slots pinned (target %lld of %zu experts, %zu in VRAM), %lld sets (%lld missed), "
            "%lld loads (%lld hinted, %lld used, %lld promoted, %.1f GiB, %.2f ms avg), %lld evictions, %lld failed\n",
            device, n_ready, target, tier->n_expert, vram,
            tier->sets.load(), tier->miss_sets.load(), loads, tier->hint_loads.load(), tier->hint_used.load(), tier->promoted.load(),
            (double) tier->load_bytes.load() / (1ull << 30), loads ? tier->load_us.load() / 1000.0 / loads : 0.0,
            tier->evictions.load(), tier->load_failures.load());
    // EXP: how many experts the cache marks VRAM-resident, and how many of those still hold a RAM slot
    {
        long long flagged = 0;
        long long copies = 0;
        long long pinned = 0;
        for (const auto & route : tier->routes) {
            for (int64_t e = 0; e < route->n_expert; e++) {
                if (route->vram[e].load(std::memory_order_relaxed)) {
                    flagged++;
                    const int index = route->slot[e];
                    copies += index >= 0;
                    pinned += index >= 0 && moe_tier_slot_at(tier, index).pins > 0;
                }
            }
        }
        GGML_LOG_INFO("moe tier: device %d: %lld experts flagged VRAM-resident, %lld of them in RAM slots (%lld pinned), "
                "%d slots pinned in all, %lld backfilled, %lld saved (%lld failed)\n",
                device, flagged, copies, pinned, n_pinned, tier->backfills.load(),
                tier->saves.load(), tier->save_failures.load());
    }
    if (tier->prefill_us.load()) {
        GGML_LOG_INFO("moe tier: device %d: prefill %lld from RAM (%lld read into it), %lld read through the ring (%lld ahead), %.1f s\n",
                device, tier->prefill_ram.load(), tier->prefill_admits.load(), tier->prefill_reads.load(), tier->prefill_ahead.load(),
                tier->prefill_us.load() / 1e6);
    }
}

ggml_moe_tier_route * ggml_moe_tier_route_add(ggml_moe_tier * tier, const void * host_base,
        int64_t n_expert, const ggml_moe_tier_layout & layout, const void ** table, int layer) {
    char path[64];
    uint64_t file_id = 0;
    uint64_t offset = 0;
    const size_t expert_size = layout.expert_size;
    const size_t slot_bytes = moe_tier_slot_bytes(expert_size);
    const size_t extent = (layout.n_seg - 1) * layout.seg_stride + expert_size / layout.n_seg;
    if (n_expert <= 0 || n_expert > 0x10000 || layout.n_seg == 0 || expert_size % layout.n_seg != 0 ||
        moe_tier_capacity(tier) / slot_bytes < (size_t) std::min<int64_t>(moe_tier_box_max, n_expert) + 64 ||
        !ggml_moe_store_find(host_base, (size_t) (n_expert - 1) * layout.expert_stride + extent, path, sizeof(path), &file_id, &offset)) {
        return nullptr;
    }
    auto route = std::make_unique<ggml_moe_tier_route>();
    route->tier = tier;
    route->table = table;
    route->n_expert = n_expert;
    route->expert_size = expert_size;
    route->expert_stride = layout.expert_stride;
    route->seg_stride = layout.n_seg > 1 ? layout.seg_stride : expert_size;
    route->n_seg = layout.n_seg;
    route->offset = offset;
    route->slot.assign(n_expert, -1);
    route->vram.reset(new std::atomic<bool>[n_expert]());
    if (cudaHostAlloc((void **) &route->ram, n_expert * sizeof(void *), cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        route->ram = nullptr;
        (void) cudaGetLastError();
        return nullptr;
    }
    memset(route->ram, 0, n_expert * sizeof(void *));
    if (cudaHostGetDevicePointer((void **) &route->d_ram, route->ram, 0) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    int cls;
    bool started;
    size_t set = 0;
    {
        std::lock_guard<std::mutex> lock(tier->mu);
        cls = moe_tier_class_for(tier, slot_bytes);
        started = tier->arena != nullptr;
        if (cls >= 0) {
            const auto it = tier->classes[cls].layer_experts.find(layer);
            set = (it == tier->classes[cls].layer_experts.end() ? 0 : it->second) + (size_t) n_expert;
        }
    }
    // once the arena is up, a resolve must find a whole set of the class's slots right away
    if (cls < 0 || (started && !moe_tier_grow_min(tier, cls, set))) {
        return nullptr;
    }
    ggml_moe_tier_route * added = nullptr;
    bool late = false;
    {
        std::lock_guard<std::mutex> lock(tier->mu);
        auto file = tier->files.find(file_id);
        if (file == tier->files.end()) {
            file = tier->files.emplace(file_id, ggml_moe_store_open(tier->store, path)).first;
        }
        if (file->second < 0 || (int) tier->routes.size() >= moe_tier_routes_max) {
            return nullptr;
        }
        route->file = file->second;
        route->id = (int) tier->routes.size();
        route->cls = cls;
        moe_tier_class & c = tier->classes[cls];
        c.n_expert += (size_t) n_expert;
        c.set_max = std::max(c.set_max, c.layer_experts[layer] += (size_t) n_expert);
        tier->n_expert += (size_t) n_expert;
        tier->grow_cv.notify_all();
        tier->routes.push_back(std::move(route));
        added = tier->routes.back().get();
        late = !started && tier->arena;
    }
    // the arena started after the check, its pins counting without this route
    if (late && !moe_tier_grow_min(tier, cls, 0)) {
        GGML_ABORT("moe tier: device %d: cannot pin the RAM arena; run with GGML_CUDA_MOE_TIER=off", tier->device);
    }
    moe_tier_retarget();
    return added;
}

void ggml_moe_tier_set_shapes(ggml_moe_tier * tier, const ggml_moe_tier_shape * shapes, int n_shapes) {
    std::vector<ggml_moe_tier_shape> sorted(shapes, shapes + n_shapes);
    // the largest first: each makes the classes the smaller ones may join
    std::sort(sorted.begin(), sorted.end(), [](const ggml_moe_tier_shape & a, const ggml_moe_tier_shape & b) {
        return a.expert_size > b.expert_size;
    });
    {
        std::lock_guard<std::mutex> lock(tier->mu);
        size_t vram[moe_tier_classes_max] = {};
        for (const ggml_moe_tier_shape & shape : sorted) {
            const int c = moe_tier_class_for(tier, moe_tier_slot_bytes(shape.expert_size));
            if (c >= 0) {
                vram[c] = shape.vram_slots > SIZE_MAX - vram[c] ? SIZE_MAX : vram[c] + shape.vram_slots;
            }
        }
        bool changed = false;
        for (int c = 0; c < tier->n_classes; c++) {
            changed = changed || tier->classes[c].vram_slots != vram[c];
            tier->classes[c].vram_slots = vram[c];
        }
        if (!changed) {
            return;
        }
    }
    moe_tier_retarget();
}

void ggml_moe_tier_route_link(ggml_moe_tier_route * route, int group) {
    ggml_moe_tier * tier = route->tier;
    std::lock_guard<std::mutex> lock(tier->mu);
    route->group = group;
    tier->groups[group].push_back(route);
}

// Called under tier->mu.
static const void * moe_tier_pin_locked(ggml_moe_tier_route * route, int32_t expert) {
    ggml_moe_tier * tier = route->tier;
    const int index = route->slot[expert];
    if (index < 0 || moe_tier_slot_at(tier, index).loading) {
        return nullptr;
    }
    moe_tier_slot & slot = moe_tier_slot_at(tier, index);
    if (slot.pins == 0) {
        // fills may wait behind a resolve, which must still find a whole set of the class's slots
        moe_tier_class & cls = tier->classes[route->cls];
        if (cls.n_pinned + moe_tier_class_set(cls) >= cls.n_ready) {
            return nullptr;
        }
        cls.n_pinned++;
    }
    slot.pins++;
    return moe_tier_slot_data(tier, index);
}

const void * ggml_moe_tier_pin(ggml_moe_tier_route * route, int32_t expert) {
    std::lock_guard<std::mutex> lock(route->tier->mu);
    return moe_tier_pin_locked(route, expert);
}

void ggml_moe_tier_unpin(ggml_moe_tier_route * route, int32_t expert) {
    ggml_moe_tier * tier = route->tier;
    std::lock_guard<std::mutex> lock(tier->mu);
    const int index = route->slot[expert];
    GGML_ASSERT(index >= 0 && moe_tier_slot_at(tier, index).pins > 0);
    if (--moe_tier_slot_at(tier, index).pins == 0) {
        tier->classes[route->cls].n_pinned--;
    }
}

void ggml_moe_tier_set_vram(ggml_moe_tier_route * route, int32_t expert, bool vram) {
    route->vram[expert].store(vram, std::memory_order_relaxed);
}

bool ggml_moe_tier_in_ram(const ggml_moe_tier_route * route, int32_t expert) {
    return ((const void * const volatile *) route->ram)[expert] != nullptr;
}

// A stream callback: no CUDA calls.
static void moe_tier_saved(void * user) {
    moe_tier_slot & slot = *(moe_tier_slot *) user;
    ggml_moe_tier * tier = slot.tier;
    {
        std::lock_guard<std::mutex> lock(tier->mu);
        slot.loading = false;
        moe_tier_publish(*tier->routes[slot.route], slot.expert, moe_tier_slot_data(tier, slot.index));
        tier->saves++;
    }
    // a prefill may wait on it
    tier->ring_cv.notify_all();
}

// The donor's copy goes the way backfill's victims go: nulled, then handed back if a set posted
// before the fence names it.
int ggml_moe_tier_save(ggml_moe_tier_route * route, int32_t expert, const void * src,
        ggml_moe_tier_route * donor, int32_t donor_expert) {
    ggml_moe_tier * tier = route->tier;
    int index;
    int result = 0;
    void * dst;
    {
        std::lock_guard<std::mutex> lock(tier->mu);
        if (route->slot[expert] >= 0) {
            return 0;
        }
        index = moe_tier_free_slot(tier->classes[route->cls], moe_tier_want_far(*route, expert));
        if (index < 0) {
            static thread_local std::vector<uint32_t> set;
            static thread_local std::vector<uint32_t> hints;
            uint32_t seq;
            index = donor->slot[donor_expert];
            // a kept donor would trade one expert leaving VRAM for another; one of another class has
            // slots of another size
            if (index < 0 || donor->cls != route->cls || !donor->vram[donor_expert].load(std::memory_order_relaxed) ||
                    moe_tier_slot_at(tier, index).keep || !moe_tier_read_set(tier, seq, set, hints) ||
                    moe_tier_held(moe_tier_slot_at(tier, index), set)) {
                return -1;
            }
            moe_tier_publish(*donor, donor_expert, nullptr);
            donor->slot[donor_expert] = -1;
            if (moe_tier_named_since(tier, seq, set, hints, moe_tier_key(donor->id, donor_expert))) {
                donor->slot[donor_expert] = index;
                moe_tier_publish(*donor, donor_expert, moe_tier_slot_data(tier, index));
                return -1;
            }
            result = 1;
        }
        moe_tier_slot_assign(tier, index, route->id, expert, true);
        moe_tier_slot & slot = moe_tier_slot_at(tier, index);
        slot.ref = false;
        slot.keep = true;
        slot.hinted = false;
        dst = (void *) moe_tier_slot_data(tier, index);
    }
    // outside tier->mu, which the callback takes
    ggml_cuda_set_device(tier->device);
    if (!tier->save_stream && cudaStreamCreateWithFlags(&tier->save_stream, cudaStreamNonBlocking) != cudaSuccess) {
        tier->save_stream = nullptr;
    }
    const bool issued = tier->save_stream &&
        cudaMemcpyAsync(dst, src, route->expert_size, cudaMemcpyDeviceToHost, tier->save_stream) == cudaSuccess;
    if (!issued || cudaLaunchHostFunc(tier->save_stream, moe_tier_saved, &moe_tier_slot_at(tier, index)) != cudaSuccess) {
        (void) cudaGetLastError();
        if (issued) {
            cudaStreamSynchronize(tier->save_stream);
        }
        std::lock_guard<std::mutex> lock(tier->mu);
        moe_tier_slot_at(tier, index).loading = false;
        moe_tier_slot_release(tier, index);
        tier->save_failures++;
    }
    return result;
}

void ggml_moe_tier_save_join(ggml_moe_tier * tier) {
    if (tier && tier->save_stream) {
        cudaStreamSynchronize(tier->save_stream);
    }
}

int ggml_moe_tier_frozen_pct(ggml_moe_tier * tier) {
    long long flagged = 0;
    long long frozen = 0;
    std::lock_guard<std::mutex> lock(tier->mu);
    for (const auto & route : tier->routes) {
        for (int64_t e = 0; e < route->n_expert; e++) {
            if (route->vram[e].load(std::memory_order_relaxed)) {
                flagged++;
                frozen += route->slot[e] < 0;
            }
        }
    }
    return flagged ? (int) (100 * frozen / flagged) : -1;
}

void ggml_moe_tier_route_land(ggml_moe_tier_route * route, ggml_moe_cache_land * land) {
    route->land.store(land, std::memory_order_relaxed);
}

void ggml_moe_tier_arena(const ggml_moe_tier_route * route, const char ** lo, const char ** hi) {
    *lo = route->tier->arena;
    *hi = route->tier->arena + route->tier->reserved;
}

void ggml_moe_tier_layout_get(const ggml_moe_tier_route * route, ggml_moe_tier_layout & layout) {
    layout = {};
    if (route && route->tier->arena && moe_tier_far_pct() > 0) {
        layout.far_pct = moe_tier_far_pct();
    }
}

static void moe_tier_staged_done(void * user, bool ok) {
    moe_tier_stage & stage = *(moe_tier_stage *) user;
    {
        std::lock_guard<std::mutex> lock(stage.tier->ring_mu);
        stage.state = ok ? MOE_TIER_STAGE_READY : MOE_TIER_STAGE_FAILED;
    }
    stage.tier->ring_cv.notify_all();
}

// Called under ring_mu: the stage at the hand once it can take a new read, else -1.
// Copied and failed stages free; with keep, so do read stages outside it (reads ahead
// of a launch that turned out not to need them). keep: the sorted keys still wanted.
static int moe_tier_ring_take(ggml_moe_tier * tier, const std::vector<uint32_t> * keep) {
    moe_tier_stage & stage = tier->stages[tier->stage_hand];
    switch (stage.state) {
        case MOE_TIER_STAGE_READING:
            return -1;
        case MOE_TIER_STAGE_READY:
            if (!keep || std::binary_search(keep->begin(), keep->end(), stage.key)) {
                return -1;
            }
            break;
        case MOE_TIER_STAGE_COPYING: {
            const cudaError_t status = cudaEventQuery(stage.copied);
            if (status == cudaErrorNotReady) {
                return -1;
            }
            CUDA_CHECK(status);
            break;
        }
        default:
            break;
    }
    if (stage.state != MOE_TIER_STAGE_FREE) {
        tier->staged.erase(stage.key);
        stage.state = MOE_TIER_STAGE_FREE;
    }
    const int index = tier->stage_hand;
    tier->stage_hand = (tier->stage_hand + 1) % (int) tier->stages.size();
    return index;
}

void ggml_moe_tier_prefill(ggml_moe_tier_route * route, uint32_t * want, bool ahead, char * dst, cudaStream_t stream) {
    ggml_moe_tier * tier = route->tier;
    if (!moe_tier_prefill_enabled()) {
        return;
    }
    // a prompt may come before any resolve
    if (!tier->arena) {
        moe_tier_start(tier);
    }
    // a stage holds no expert of a class made after the ring
    if (!tier->ring || moe_tier_slot_bytes(route->expert_size) > tier->stage_bytes) {
        return;
    }
    const auto start = std::chrono::steady_clock::now();
    const size_t size = route->expert_size;
    const auto wanted = [&](int32_t e) { return (want[e / 32] >> (e % 32)) & 1u; };
    const auto copy = [&](int32_t e, const void * src) {
        CUDA_CHECK(cudaMemcpyAsync(dst + (size_t) e * size, src, size, cudaMemcpyHostToDevice, stream));
        want[e / 32] &= ~(1u << (e % 32));
    };

    std::vector<int32_t> pinned;
    std::vector<std::pair<int32_t, const void *>> ready; // pinned, copied once tier->mu is released
    // under tier->mu
    const auto take_ram = [&](int32_t e) {
        const void * ram = moe_tier_pin_locked(route, e);
        if (ram) {
            ready.push_back({e, ram});
        }
        return ram != nullptr;
    };
    const auto copy_ready = [&]() {
        for (const auto & [e, ram] : ready) {
            copy(e, ram);
            pinned.push_back(e);
        }
        ready.clear();
    };
    std::vector<int32_t> filling; // loading into the arena
    std::vector<uint32_t> misses; // for the ring, ascending
    std::vector<moe_tier_read> fills;
    // Read ahead: the experts outside VRAM and RAM of the layer's later routes, which
    // take the same ids, then any of the next layer's, in launch order.
    std::vector<std::pair<ggml_moe_tier_route *, uint32_t>> next;
    std::unique_lock<std::mutex> tier_lock(tier->mu);
    if (ahead && route->group >= 0) {
        for (int group = route->group; group <= route->group + 1; group++) {
            auto found = tier->groups.find(group);
            if (found == tier->groups.end()) {
                continue;
            }
            const auto & routes = found->second;
            auto it = routes.begin();
            if (group == route->group) {
                it = std::find(routes.begin(), routes.end(), route);
                it += it != routes.end();
            }
            for (; it != routes.end(); ++it) {
                ggml_moe_tier_route * r = *it;
                if (moe_tier_slot_bytes(r->expert_size) > tier->stage_bytes) {
                    continue;
                }
                for (int32_t e = 0; e < r->n_expert; e++) {
                    if ((group != route->group || wanted(e)) && r->slot[e] < 0 && !r->vram[e].load(std::memory_order_relaxed)) {
                        next.push_back({r, moe_tier_key(r->id, e)});
                    }
                }
            }
        }
    }
    // Experts in RAM copy from the arena; the rest load into its free slots while it has
    // them, then read through the ring. Reads ahead take free slots after them.
    for (int32_t e = 0; e < route->n_expert; e++) {
        if (!wanted(e)) {
            continue;
        }
        const int index = route->slot[e];
        if (index >= 0 && moe_tier_slot_at(tier, index).loading) {
            filling.push_back(e);
        } else if (!take_ram(e)) {
            if (index < 0 && moe_tier_admit(tier, *route, e, fills)) {
                filling.push_back(e);
            } else {
                misses.push_back(moe_tier_key(route->id, e));
            }
        }
    }
    next.erase(std::remove_if(next.begin(), next.end(), [&](const auto & n) {
        return moe_tier_admit(tier, *n.first, (int32_t) (n.second & 0xffff), fills);
    }), next.end());
    tier_lock.unlock();
    moe_tier_issue(tier, fills);
    copy_ready();

    size_t ahead_next = 0;
    long long reads = 0;
    long long ahead_reads = 0;
    std::unique_lock<std::mutex> lock(tier->ring_mu);
    for (const uint32_t k : misses) {
        ahead_reads += tier->staged.count(k);
    }
    while (!misses.empty() || !filling.empty()) {
        if (!filling.empty()) {
            {
                // ring_mu then tier->mu: no path takes them the other way round
                std::lock_guard<std::mutex> lock_tier(tier->mu);
                filling.erase(std::remove_if(filling.begin(), filling.end(), [&](int32_t e) {
                    const int index = route->slot[e];
                    if (index >= 0 && moe_tier_slot_at(tier, index).loading) {
                        return false;
                    }
                    // a failed or evicted load stays wanted: the caller copies it from the mapping;
                    // one past the pin cap reads through the ring
                    if (!take_ram(e) && index >= 0) {
                        const uint32_t k = moe_tier_key(route->id, e);
                        misses.insert(std::lower_bound(misses.begin(), misses.end(), k), k);
                    }
                    return true;
                }), filling.end());
            }
            copy_ready();
        }
        std::vector<std::pair<moe_tier_stage *, const ggml_moe_tier_route *>> issue;
        // false once the ring is full this pass
        const auto stage_read = [&](uint32_t k, const ggml_moe_tier_route * r, const std::vector<uint32_t> * keep) {
            const int index = moe_tier_ring_take(tier, keep);
            if (index < 0) {
                return false;
            }
            moe_tier_stage & stage = tier->stages[index];
            stage.key = k;
            stage.state = MOE_TIER_STAGE_READING;
            tier->staged[k] = index;
            issue.push_back({&stage, r});
            return true;
        };
        bool issuing = true; // misses get stages in order
        for (size_t i = 0; i < misses.size();) {
            auto found = tier->staged.find(misses[i]);
            if (found == tier->staged.end()) {
                issuing = issuing && stage_read(misses[i], route, &misses);
                reads += issuing;
                i++;
                continue;
            }
            moe_tier_stage & stage = tier->stages[found->second];
            if (stage.state == MOE_TIER_STAGE_READY || stage.state == MOE_TIER_STAGE_COPYING) {
                copy(misses[i] & 0xffff, stage.data);
                CUDA_CHECK(cudaEventRecord(stage.copied, stream));
                stage.state = MOE_TIER_STAGE_COPYING;
            } else if (stage.state == MOE_TIER_STAGE_FAILED) {
                // left wanted: the caller copies it from the mapping
                tier->staged.erase(found);
                stage.state = MOE_TIER_STAGE_FREE;
            } else {
                i++;
                continue;
            }
            misses.erase(misses.begin() + i);
        }
        // reads ahead take only what the ring has spare
        for (; issuing && ahead_next < next.size(); ahead_next++) {
            const auto & [r, k] = next[ahead_next];
            if (!tier->staged.count(k) && !stage_read(k, r, nullptr)) {
                break;
            }
        }
        if (!issue.empty()) {
            // a rejected read completes inside the call, under ring_mu
            lock.unlock();
            for (const auto & [stage, r] : issue) {
                stage->data = (const char *) ggml_moe_store_read_strided(tier->store, r->file, moe_tier_expert_offset(*r, stage->key & 0xffff),
                        r->expert_size / r->n_seg, r->seg_stride, r->n_seg, stage->buffer, GGML_MOE_STORE_PREFILL, moe_tier_staged_done, stage);
            }
            lock.lock();
        } else if (!misses.empty() || !filling.empty()) {
            // landed reads notify; finished copies free stages without notice
            tier->ring_cv.wait_for(lock, std::chrono::microseconds(200));
        }
    }
    lock.unlock();
    CUDA_CHECK(cudaStreamSynchronize(stream));
    for (const int32_t e : pinned) {
        ggml_moe_tier_unpin(route, e);
    }
    tier->prefill_ram += (long long) pinned.size();
    tier->prefill_admits += (long long) fills.size();
    tier->prefill_reads += reads + ahead_reads;
    tier->prefill_ahead += ahead_reads;
    tier->prefill_us += std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start).count();
}

#endif
