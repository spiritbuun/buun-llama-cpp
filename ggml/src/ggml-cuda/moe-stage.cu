#include "moe-stage.cuh"

#if defined(GGML_USE_MUSA)

int ggml_moe_stage_slots(const ggml_moe_cache_route_table &, int64_t) {
    return 0;
}

void ggml_moe_stage(ggml_moe_stage_bufs &, ggml_moe_stage_mat * mats, int n_mats, const ggml_tensor *, int,
        const uint8_t *, cudaStream_t) {
    for (int i = 0; i < n_mats; i++) {
        mats[i].table = mats[i].route ? mats[i].route->table : nullptr;
    }
}

const void * const * ggml_moe_stage_take(const ggml_moe_cache_route_table &, const ggml_tensor *) {
    return nullptr;
}

const volatile float * ggml_moe_stage_cost(int) {
    return nullptr;
}

#else

#include "moe-tier.cuh"

#include <algorithm>
#include <atomic>
#include <mutex>

static __device__ __forceinline__ uint64_t moe_stage_ticks() {
#if defined(GGML_USE_HIP)
    return wall_clock64();
#else
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
#endif
}

// Per launch, at the front of the stage table: the copy's start, its finished blocks and, per
// matrix, the experts it copies.
struct moe_stage_clock {
    unsigned long long t0;
    unsigned int n_blocks;
    int n_copy[ggml_moe_stage_max_mats];
    // the plan's lists, read here by the copy: indexing its by-value arguments with blockIdx would copy
    // them to every thread's stack before the first empty slot can return
    int slots[ggml_moe_stage_max_mats];
    const void * const * list[ggml_moe_stage_max_mats];
};
static constexpr int moe_stage_clock_words = (sizeof(moe_stage_clock) + sizeof(void *) - 1) / sizeof(void *);

struct moe_stage_plan_mat {
    const void * const * table;
    const char * lo;
    const char * hi;
    char * scratch;
    size_t expert_size;
    int n_expert;
    int slots;
    const void ** out; // the launch's table, then slots sources, destinations and byte counts
    ggml_moe_cache_land * land;
    const uint8_t * value;
    ggml_moe_cache_land_peers peers;
    float * y;
    int n_out;
    int block; // the plan block of the matrices that land through land
};

struct moe_stage_plan_args {
    moe_stage_plan_mat m[ggml_moe_stage_max_mats];
    int n_mats;
    const int32_t * ids;
    int n_used;
    int n_rows;
    int64_t stride;
    int id_lo;
    const uint8_t * host_skip;
    moe_stage_clock * clock;
};

struct moe_stage_copy_args {
    int n_mats;
    moe_stage_clock * clock;
    float * cost;
};

void ggml_moe_route_host_range(const ggml_moe_cache_route_table & route, const char ** lo, const char ** hi) {
    *lo = route.host_lo;
    *hi = route.host_hi;
    if (route.tier) {
        ggml_moe_tier_arena(route.tier, lo, hi);
    }
}

static int moe_stage_slots(const ggml_moe_cache_route_table & route, const char * lo, int64_t pairs) {
    static const int slots = [] {
        int64_t value = 16;
        moe_cache_env_i64("GGML_CUDA_MOE_STAGE", 0, 256, value);
        return int(value);
    }();
    // the copy moves 16-byte words: experts at unaligned host addresses are read in place
    if (!lo || uintptr_t(lo) % sizeof(int4) != 0 || route.expert_size % sizeof(int4) != 0) {
        return 0;
    }
    return int(std::min<int64_t>({slots, pairs, route.n_expert}));
}

int ggml_moe_stage_slots(const ggml_moe_cache_route_table & route, int64_t pairs) {
    const char * lo, * hi;
    ggml_moe_route_host_range(route, &lo, &hi);
    return moe_stage_slots(route, lo, pairs);
}

// Per matrix: copies the table to out, then points up to slots distinct selected experts
// that live in host memory [lo, hi) at their destinations and lists their sources after the table
// (null past the last), the destinations and the byte counts after those.
// An expert landed earlier in the evaluation needs no copy; an expert not wanted more than the
// resident its landing slot would evict goes to scratch.
// Expert window (y set): the table holds the experts from id_lo on, and the n_out wide output rows
// of pairs routed outside it are zeroed here, since the launch skips them.
static __device__ __forceinline__ void moe_stage_plan_one(const moe_stage_plan_args & a, const int j) {
    extern __shared__ uint32_t used[];
    __shared__ int n_staged;
    __shared__ int n_landed;
    __shared__ int land_floor;
    __shared__ int peer_floor[2];
    const moe_stage_plan_mat & m = a.m[j];
    const int n_expert = m.n_expert, slots = m.slots, n_pair = a.n_used * a.n_rows;
    ggml_moe_cache_land * land = m.land;
    const void ** out = m.out;
    int32_t * staged = (int32_t *) (used + (n_expert + 31) / 32);
    int32_t * landing = staged + slots; // prior landing index, -1 for a new offer, -2 for scratch
    const auto idx = [&](int pair) { return (pair / a.n_used) * a.stride + pair % a.n_used; };
    const auto id = [&](int pair) { return a.ids[idx(pair)]; };
    if (threadIdx.x == 0) {
        a.clock->slots[j] = slots;
        a.clock->list[j] = out + n_expert;
    }
    for (int pair = 0; m.y && pair < n_pair; pair++) {
        const int32_t e = id(pair) - a.id_lo;
        if (e >= 0 && e < n_expert) {
            continue;
        }
        for (int i = threadIdx.x; i < m.n_out; i += blockDim.x) {
            m.y[size_t(pair) * m.n_out + i] = 0.0f;
        }
    }
    for (int e = threadIdx.x; e < n_expert; e += blockDim.x) {
        out[e] = m.table[e];
    }
    for (int i = threadIdx.x; i < (n_expert + 31) / 32; i += blockDim.x) {
        used[i] = 0;
    }
    if (threadIdx.x == 0) {
        n_staged = 0;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < n_pair; i += blockDim.x) {
        const int32_t e = id(i) - a.id_lo;
        if (e < 0 || e >= n_expert) {
            continue;
        }
        if (a.host_skip && a.host_skip[idx(i)]) {
            out[e] = nullptr; // the host computes it: no copy, the launch skips it
            continue;
        }
        const char * p = (const char *) m.table[e];
        const bool host = p >= m.lo && p < m.hi;
        const uint32_t bit = 1u << (e % 32);
        if (host && !(atomicOr(&used[e / 32], bit) & bit)) {
            const int k = atomicAdd(&n_staged, 1);
            if (k < slots) {
                out[n_expert + k] = p;
                staged[k] = e;
            }
        }
    }
    __syncthreads();
    for (int k = n_staged + threadIdx.x; k < slots; k += blockDim.x) {
        out[n_expert + k] = nullptr;
    }
    if (n_staged == 0) {
        if (threadIdx.x == 0) {
            a.clock->n_copy[j] = 0;
        }
        return;
    }
    const int n = min(n_staged, slots);
    for (int k = threadIdx.x; k < n; k += blockDim.x) {
        landing[k] = -1;
    }
    if (threadIdx.x == 0) {
        n_landed = land ? land->count : 0;
        land_floor = land && m.value ? land->floor : 0;
    } else if (threadIdx.x <= 2) {
        peer_floor[threadIdx.x - 1] = ggml_moe_cache_land_floor(m.peers.land[threadIdx.x - 1], m.peers.value[threadIdx.x - 1]);
    }
    __syncthreads();
    for (int k = threadIdx.x; land_floor > 0 && k < n; k += blockDim.x) {
        const int e = staged[k];
        bool wanted = ggml_moe_cache_land_wanted(m.value[e], land_floor);
        // one decision per expert: a sibling matrix with demand of its own that earned its slot lands this one too
        for (int p = 0; p < 2 && !wanted; ++p) {
            const int v = peer_floor[p] != INT_MAX ? m.peers.value[p][e] : 0;
            wanted = v > 0 && ggml_moe_cache_land_wanted(v, peer_floor[p]);
        }
        if (!wanted) {
            landing[k] = -2;
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < n_landed; i += blockDim.x) {
        if (land->table[i] != m.table) {
            continue;
        }
        const int32_t e = land->expert[i];
        for (int k = 0; k < n; k++) {
            if (staged[k] == e) {
                landing[k] = i;
            }
        }
    }
    __syncthreads();
    if (threadIdx.x != 0) {
        return;
    }
    int taken = n_landed;
    const int offered = land ? land->n : 0;
    int n_copy = n;
    for (int k = 0; k < n; k++) {
        char * d = m.scratch + k * m.expert_size;
        if (landing[k] >= 0) {
            d = land->slot[landing[k]];
            out[n_expert + k] = nullptr;
            n_copy--;
        } else if (taken < offered && landing[k] == -1) {
            d = land->slot[taken];
            land->table[taken] = m.table;
            land->expert[taken] = staged[k];
            taken++;
        }
        out[staged[k]] = d;
        out[n_expert + slots + k] = d;
        out[n_expert + 2 * slots + k] = (const void *) m.expert_size;
    }
    a.clock->n_copy[j] = n_copy;
    if (land && taken != n_landed) {
        land->count = taken;
    }
}

// One block per landing record: the matrices landing through it claim its slots from its count in turn.
static __global__ void moe_stage_plan(const moe_stage_plan_args a) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        a.clock->t0 = ~0ull;
        a.clock->n_blocks = 0;
    }
    for (int j = 0; j < a.n_mats; j++) {
        if (a.m[j].block == int(blockIdx.x)) {
            moe_stage_plan_one(a, j);
            __syncthreads();
        }
    }
}

// grid (blocks per expert, slots, matrices). The last copying block to finish times the copy, the
// bus speed the CPU share balances against.
static __global__ void moe_stage_copy(const moe_stage_copy_args a) {
    const int slots = a.clock->slots[blockIdx.z];
    const void * const * list = a.clock->list[blockIdx.z];
    const int4 * s = int(blockIdx.y) < slots ? (const int4 *) list[blockIdx.y] : nullptr;
    if (!s) {
        return;
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        atomicMin(&a.clock->t0, (unsigned long long) moe_stage_ticks());
    }
    ggml_moe_cache_copy_words(s, (int4 *) list[slots + blockIdx.y], (size_t) list[2 * slots + blockIdx.y] / sizeof(int4));
    __syncthreads();
    if (threadIdx.x != 0) {
        return;
    }
    int n_copy = 0;
    for (int i = 0; i < a.n_mats; i++) {
        n_copy += a.clock->n_copy[i];
    }
    const unsigned int n_blocks = gridDim.x * n_copy;
    __threadfence();
    if (atomicInc(&a.clock->n_blocks, n_blocks - 1) != n_blocks - 1) {
        return;
    }
    size_t bytes = 0;
    for (int i = 0; i < a.n_mats; i++) {
        const void * const * l = a.clock->list[i];
        for (int k = 0; k < a.clock->slots[i]; k++) {
            if (l[k]) {
                bytes += (size_t) l[2 * a.clock->slots[i] + k];
            }
        }
    }
    if (bytes) {
        *a.cost = float(double(moe_stage_ticks() - a.clock->t0) / double(bytes));
    }
}

static std::mutex g_stage_cost_mu;
static std::atomic<float *> g_stage_cost[GGML_CUDA_MAX_DEVICES]; // host view, set once
static float * g_stage_cost_d[GGML_CUDA_MAX_DEVICES];            // device view, set before it

static float * moe_stage_cost_device(int device) {
    if (!g_stage_cost[device].load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lock(g_stage_cost_mu);
        if (!g_stage_cost[device].load(std::memory_order_relaxed)) {
            float * host = nullptr;
            if (cudaHostAlloc((void **) &host, sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
                    cudaHostGetDevicePointer((void **) &g_stage_cost_d[device], host, 0) != cudaSuccess) {
                GGML_ABORT("moe stage: cannot map the copy timer");
            }
            *host = 0.0f;
            g_stage_cost[device].store(host, std::memory_order_release);
        }
    }
    return g_stage_cost_d[device];
}

const volatile float * ggml_moe_stage_cost(int device) {
    return g_stage_cost[device].load(std::memory_order_acquire);
}

// Per device, the matrix staged ahead: its launch table and scratch live in buf.
struct moe_stage_ahead {
    const void * const * route = nullptr; // the matrix's route table
    const void * ids = nullptr;
    const void * const * table = nullptr;
    uint64_t epoch = 0;
    char * buf = nullptr;
    size_t size = 0;
    bool captured = false; // a captured graph may replay into buf
};
static moe_stage_ahead g_ahead[GGML_CUDA_MAX_DEVICES];

static size_t moe_stage_ahead_table_bytes(int64_t n_expert, int slots) {
    return GGML_PAD((n_expert + 3 * size_t(slots)) * sizeof(void *), 256);
}

static size_t moe_stage_ahead_bytes(const moe_stage_plan_mat & p, int slots) {
    return moe_stage_ahead_table_bytes(p.n_expert, slots) + size_t(slots) * p.expert_size;
}

// The buffer takes the matrix's slot cap when that fits beside the launch's own buffers, else just this launch.
// A launch it cannot hold replaces it, unless a captured graph may replay into it: that launch stages nothing ahead.
static bool moe_stage_ahead_fit(moe_stage_ahead & a, const moe_stage_plan_mat & p, int cap, cudaStream_t stream) {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &status) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    const bool capturing = status != cudaStreamCaptureStatusNone;
    const size_t size = moe_stage_ahead_bytes(p, p.slots);
    if (size <= a.size) {
        a.captured |= capturing;
        return true;
    }
    if (capturing || a.captured) {
        return false;
    }
    if (a.buf != nullptr) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaFree(a.buf));
        a = {};
    }
    for (const size_t n : { moe_stage_ahead_bytes(p, cap), size }) {
        char * buf = nullptr;
        if (cudaMalloc((void **) &buf, n) == cudaSuccess) {
            a.buf = buf;
            a.size = n;
            return true;
        }
        (void) cudaGetLastError();
        if (n == size) {
            break;
        }
    }
    return false;
}

const void * const * ggml_moe_stage_take(const ggml_moe_cache_route_table & route, const ggml_tensor * ids) {
    moe_stage_ahead & a = g_ahead[ggml_cuda_get_device()];
    if (!a.table || a.route != route.table) {
        return nullptr;
    }
    const void * const * table = a.table;
    a.table = nullptr;
    // a repoint since the copy was taken may have refilled a slot it holds
    return a.ids == ids->data && a.epoch == ggml_moe_cache_route_epoch() ? table : nullptr;
}

void ggml_moe_stage(ggml_moe_stage_bufs & bufs, ggml_moe_stage_mat * mats, int n_mats, const ggml_tensor * ids,
        int id_lo, const uint8_t * host_skip, cudaStream_t stream) {
    GGML_ASSERT(n_mats > 0 && n_mats <= ggml_moe_stage_max_mats);
    const int64_t pairs = ids->ne[0] * ids->ne[1];
    moe_stage_ahead & ahead = g_ahead[ggml_cuda_get_device()];
    moe_stage_plan_args plan = {};
    moe_stage_copy_args copy = {};
    int staged[ggml_moe_stage_max_mats];
    int j_ahead = -1;
    int ahead_cap = 0;
    size_t n_table = moe_stage_clock_words;
    size_t n_scratch = 0;
    size_t smem = 0;
    int max_slots = 0;
    for (int i = 0; i < n_mats; i++) {
        ggml_moe_stage_mat & m = mats[i];
        if (!m.route) {
            m.table = nullptr;
            continue;
        }
        const ggml_moe_cache_route_table & route = *m.route;
        m.table = route.table;
        const char * lo, * hi;
        ggml_moe_route_host_range(route, &lo, &hi);
        const int slots = moe_stage_slots(route, lo, pairs);
        if (slots <= 0) {
            continue;
        }
        if (m.ahead) {
            if (j_ahead >= 0 || route.tier) {
                continue;
            }
            ahead_cap = moe_stage_slots(route, lo, route.n_expert);
            j_ahead = copy.n_mats;
        } else {
            n_table += route.n_expert + 3 * size_t(slots);
            n_scratch += size_t(slots) * route.expert_size;
        }
        moe_stage_plan_mat & p = plan.m[copy.n_mats];
        p.table = route.table;
        p.lo = lo;
        p.hi = hi;
        p.expert_size = route.expert_size;
        p.n_expert = route.n_expert;
        p.slots = slots;
        p.land = route.land;
        p.value = route.value;
        p.peers = route.peers;
        p.y = m.y;
        p.n_out = m.n_out;
        staged[copy.n_mats++] = i;
        smem = std::max(smem, ((route.n_expert + 31) / 32 + 2 * size_t(slots)) * sizeof(uint32_t));
        max_slots = std::max(max_slots, slots);
    }
    if (copy.n_mats == 0) {
        return;
    }
    bufs.table.alloc(n_table);
    if (n_scratch) {
        bufs.scratch.alloc(n_scratch);
    }
    // staging ahead is optional: it gets only what the launch's own buffers left
    if (j_ahead >= 0 && !moe_stage_ahead_fit(ahead, plan.m[j_ahead], ahead_cap, stream)) {
        copy.n_mats--;
        for (int j = j_ahead; j < copy.n_mats; j++) {
            plan.m[j] = plan.m[j + 1];
            staged[j] = staged[j + 1];
        }
        j_ahead = -1;
        if (copy.n_mats == 0) {
            return;
        }
    }
    const void ** out = bufs.table.get() + moe_stage_clock_words;
    char * scratch = bufs.scratch.get();
    int n_blocks = 0;
    for (int j = 0; j < copy.n_mats; j++) {
        moe_stage_plan_mat & p = plan.m[j];
        p.block = n_blocks;
        for (int i = 0; p.land && i < j; i++) {
            if (plan.m[i].land == p.land) {
                p.block = plan.m[i].block;
                break;
            }
        }
        n_blocks += p.block == n_blocks;
        if (j == j_ahead) {
            p.out = (const void **) ahead.buf;
            p.scratch = ahead.buf + moe_stage_ahead_table_bytes(p.n_expert, p.slots);
        } else {
            p.out = out;
            p.scratch = scratch;
            out += p.n_expert + 3 * size_t(p.slots);
            scratch += size_t(p.slots) * p.expert_size;
        }
        mats[staged[j]].table = p.out;
    }
    plan.n_mats = copy.n_mats;
    plan.ids = static_cast<const int32_t *>(ids->data);
    plan.n_used = int(ids->ne[0]);
    plan.n_rows = int(ids->ne[1]);
    plan.stride = ids->nb[1] / sizeof(int32_t);
    plan.id_lo = id_lo;
    plan.host_skip = host_skip;
    plan.clock = copy.clock = (moe_stage_clock *) bufs.table.get();
    copy.cost = moe_stage_cost_device(ggml_cuda_get_device());
    moe_stage_plan<<<n_blocks, 256, smem, stream>>>(plan);
    moe_stage_copy<<<dim3(64, max_slots, copy.n_mats), 256, 0, stream>>>(copy);
    CUDA_CHECK(cudaGetLastError());
    if (j_ahead >= 0) {
        ahead.route = plan.m[j_ahead].table;
        ahead.ids = ids->data;
        ahead.table = plan.m[j_ahead].out;
        ahead.epoch = ggml_moe_cache_route_epoch();
    }
}

#endif
