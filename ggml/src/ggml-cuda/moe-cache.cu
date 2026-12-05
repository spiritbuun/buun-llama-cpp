// MoE expert cache by leloch (github.com/leloch/llama.cpp, branch moe-cache-v2-pr;
// RFC ggml-org/llama.cpp#24528); soft-mode partial-eviction fit by giveen
// (TheTom/llama-cpp-turboquant#284). MIT.

#include "moe-cache.cuh"

#if defined(GGML_USE_MUSA)

extern "C" size_t ggml_moe_cache_trim(int device, size_t needed) {
    (void) device;
    (void) needed;
    return 0;
}

void ggml_moe_cache_register(const void * owner) {
    (void) owner;
}

bool ggml_moe_cache_route_find(const void * host_base, ggml_moe_cache_route_table & route) {
    (void) host_base;
    (void) route;
    return false;
}

uint64_t ggml_moe_cache_route_epoch(void) {
    return 0;
}

#else

#include "common.cuh"
#include "mmvq.cuh"
#include "moe-cpu-share.cuh"
#include "moe-tier.cuh"
#include "moe-zc-share.cuh"
#include "quantize.cuh"
#include "exl3.cuh"
#include "ggml-backend-impl.h"
#include "ggml-cuda.h"
#include "../ggml-backend-moe-cache.h"
#include "ggml-moe-store.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <functional>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <array>
#include <map>
#include <set>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#if defined(_WIN32)
#  define WIN32_LEAN_AND_MEAN
#  include <windows.h>
#  include <process.h>
#elif defined(__linux__)
#  include <fcntl.h>
#  include <sys/file.h>
#  include <sys/mman.h>
#  include <unistd.h>
#  include <pthread.h>
#  include <sched.h>
#elif defined(__APPLE__)
#  include <fcntl.h>
#  include <sys/file.h>
#  include <unistd.h>
#elif defined(__FreeBSD__) || defined(__NetBSD__) || defined(__OpenBSD__) || defined(__DragonFly__)
#  include <fcntl.h>
#  include <sys/file.h>
#  include <unistd.h>
#endif

#define MOE_CACHE_LOG(...) GGML_LOG_INFO(__VA_ARGS__)

static constexpr int    moe_cache_cc_forced_min               = 700;
static constexpr int    moe_cache_cc_turing                   = 750;
static constexpr int    moe_cache_cc_ampere                   = 800;
static constexpr size_t moe_cache_expert_bytes_ampere_min     = 512u << 10;
static constexpr size_t moe_cache_expert_bytes_turing_min     = 256u << 10;
static constexpr size_t moe_cache_expert_bytes_pre_ampere_min = 1u << 20;
static constexpr int    moe_cache_batch_max                   = 10;
static constexpr int    moe_cache_pool_slots_min              = 64;
static constexpr size_t moe_cache_slab_bytes_auto_min         = 1ull << 30;
static constexpr int    moe_cache_node_rows_max               = 64;
static constexpr int    moe_cache_expert_parallel_max         = 8;
static constexpr int    moe_cache_stream_stage_max            = 4;
static constexpr int    moe_cache_stream_stage_slots_max      = 3 * moe_cache_stream_stage_max;
static constexpr size_t moe_cache_overlap_bytes_per_token     = 8u << 20;

enum class moe_cache_slot_state : uint8_t {
    free,
    copying,
    valid,
    lent, // memory in use by the aliased scheduler compute buffer
};

struct moe_cache_key {
    const void * tensor = nullptr;
    int32_t expert = -1;

    bool operator==(const moe_cache_key & other) const {
        return tensor == other.tensor && expert == other.expert;
    }
};

struct moe_cache_key_hash {
    size_t operator()(const moe_cache_key & key) const {
        uint64_t value = (uint64_t)(uintptr_t)key.tensor;
        value ^= value >> 33;
        value *= 0xff51afd7ed558ccdULL;
        value ^= (uint64_t)(uint32_t)key.expert * 0x9e3779b97f4a7c15ULL;
        value ^= value >> 29;
        return (size_t)value;
    }
};

struct moe_cache_slot {
    moe_cache_key key;
    uint64_t generation = 0;
    int prev = -1;
    int next = -1;
    int readers = 0;
    uint16_t freq = 0; // aged probe count while resident (LFU admission)
    uint32_t landed_seq = 0; // EXP: the commit that landed it (device.commit_seq)
    bool saving = false; // EXP: copying into the RAM tier (moe_cache_tier_save_locked)
    bool saved = false; // EXP stats: its RAM copy came from a save
    // EXP regret stats: the resident's swap (path, margin bin, when), and the expert this slot last evicted
    int8_t swap_path = -1;
    int8_t swap_bin = 0;
    uint64_t swap_at = 0;
    moe_cache_key evicted_key;
    uint16_t evicted_freq = 0;
    // Freed from a routed table: the next fill waits for this event, recorded after the repoint.
    cudaEvent_t wait_event = nullptr;
    moe_cache_slot_state state = moe_cache_slot_state::free;
};

struct moe_cache_pool {
    size_t expert_size = 0;
    int wtype = -1;
    char * slab = nullptr;
    int n_slots = 0;
    bool covers_all_entries = false;

    std::vector<moe_cache_slot> slots;
    std::vector<int> free_slots;
    // Evicted ahead of demand by a drain; refills wait only for that drain's repoint.
    std::vector<int> cooled;
    int cool_used = 0; // full-pool admissions since the last drain
    bool no_victim = false; // this drain's walk found nothing to evict, so its later misses skip it
    std::unordered_map<moe_cache_key, int, moe_cache_key_hash> map;
    int lru_head = -1;
    int lru_tail = -1;
    // Compute-stream scratch remains accounted in the slab, outside the resident LRU.
    int stream_stage_slots[moe_cache_stream_stage_slots_max] = {};
    int n_stream_stage_slots = 0;
    // EXP landing slots offered to routed launches, outside the free list and the LRU.
    ggml_moe_cache_land * land = nullptr;   // mapped host view
    ggml_moe_cache_land * d_land = nullptr; // device view
    int land_slots[moe_cache_land_max] = {};
    int land_want = 0;                      // offers to hold, adapted per evaluation (0 = not yet sized)
    // EXP tier save: landed slots (index, generation), newest last; their RAM copies are the donors
    std::vector<std::pair<int, uint64_t>> donors;

    // Bytes this pool allocated. A VMM slab maps owned_bytes of its own memory and then
    // the scheduler compute buffer from shared_base + shared_offset: slots from first_shared
    // on overlap that buffer, and slots below lent_end are left to it while evaluations use
    // their bytes.
    size_t owned_bytes = 0;
    size_t vmm_size = 0;
    const void * shared_base = nullptr;
    size_t shared_offset = 0;
    int first_shared = INT_MAX;
    int lent_end = 0;
    // Owned chunks a partial trim unmapped; their slots stay lent for good.
    std::vector<bool> retired_chunks;
};

static size_t moe_cache_pool_owned_live(const moe_cache_pool & pool) {
    const size_t retired = (size_t)std::count(pool.retired_chunks.begin(), pool.retired_chunks.end(), true);
    return pool.owned_bytes - retired * ggml_cuda_compute_vmm_chunk;
}

struct moe_cache_shape {
    size_t expert_size = 0;
    int wtype = -1;
    uint64_t n_entries = 0;
    int64_t n_tensors = 0;
    int pool = -1;
    bool finished = false;
};

struct moe_cache_seen_tensor {
    size_t bytes = 0;
    size_t expert_size = 0;
    int wtype = -1;
    int64_t n_expert = 0;
    uint64_t profile_key = 0;
    int registered = -1;
};

struct moe_cache_job {
    int pool = -1;
    int slot = -1;
    uint64_t generation = 0;
    moe_cache_key key;
    const void * source = nullptr;
    size_t bytes = 0;
    // The slot was evicted from a device-routed table: wait until the routed
    // stream has passed the table repoint before overwriting it.
    cudaEvent_t wait_event = nullptr;
    // A warm-start fill: it lands at the LRU head, so real demand evicts it first.
    bool seed = false;
    // source is the expert's RAM tier copy, pinned until the job ends
    ggml_moe_tier_route * tier = nullptr;
};

struct moe_cache_seed {
    int pool = -1;
    moe_cache_key key;
};

// Device-routed expert tensor: table[e] is the expert's cache slot when resident,
// otherwise its device-accessible host bytes. Kernels log routed experts into log.
// Tiered routes have no device-accessible host bytes: entries outside VRAM are
// null or RAM tier copies, filled in by ggml_moe_tier_resolve.
struct moe_cache_route {
    const void * host_base = nullptr;
    const char * device_base = nullptr;
    ggml_moe_tier_route * tier = nullptr;
    const void ** table = nullptr;
    int32_t * log = nullptr;      // mapped host view
    int32_t * d_log = nullptr;    // device view of log
    uint8_t * value = nullptr;    // mapped: demand count of each non-resident expert, for the landing gate
    uint8_t * d_value = nullptr;  // device view of value
    char * d_scales = nullptr;    // VRAM copy of host src[3] then src[4] (EXL3 expert scales)
    int64_t n_expert = 0;
    int64_t ne0 = 0, ne1 = 0;
    size_t expert_size = 0;       // packed, as the device and RAM tier copies hold it
    size_t expert_stride = 0;     // between experts in the host bank
    uint32_t n_seg = 1;           // > 1: each host expert is that many strided runs, read only through the RAM tier
    int wtype = -1;
    uint64_t profile_key = 0;
    int pool_index = -1;
    int layer = -1;               // blk number, grouping the matrices that share one landing decision
    // Logged ids copied out before an evaluation, drained after its launch.
    int32_t snap[2*moe_cache_route_log_max];
    int n_snap = 0;
    bool land_published = false;
};

struct moe_cache_route_update {
    const void ** entry = nullptr;
    const void * value = nullptr;
};

// EXP regret stats (GGML_CUDA_MOE_REGRET=1): what each swap bought and cost over the next
// evaluations. A swap puts a lander in a victim's slot; its margin is lander count - victim count.
// Payoff = hits on the lander, regret = misses on the victim, within each horizon of evaluations.
enum { moe_cache_swap_land, moe_cache_swap_fill, moe_cache_swap_none, moe_cache_swap_paths };
static constexpr int moe_cache_regret_bins = 8; // margin <0, 0, 1, 2, 3, 4..7, >=8, no lander yet
static constexpr int moe_cache_regret_pending = moe_cache_regret_bins - 1;
static constexpr int moe_cache_regret_horizons = 4;
static constexpr uint64_t moe_cache_regret_horizon[moe_cache_regret_horizons] = {4, 16, 64, 256};

struct moe_cache_ghost {
    uint64_t at = 0;
    int8_t path = moe_cache_swap_none;
    int8_t bin = moe_cache_regret_pending;
};

struct moe_cache_regret {
    uint64_t clock = 0; // evaluations committed
    std::unordered_map<moe_cache_key, moe_cache_ghost, moe_cache_key_hash> ghosts;
    long long swaps[moe_cache_swap_paths][moe_cache_regret_bins] = {};
    long long pay[moe_cache_swap_paths][moe_cache_regret_bins][moe_cache_regret_horizons] = {};
    long long miss[moe_cache_swap_paths][moe_cache_regret_bins][moe_cache_regret_horizons] = {};
};

static int moe_cache_regret_bin(int margin) {
    return margin < 0 ? 0 : margin <= 3 ? margin + 1 : margin < 8 ? 5 : 6;
}

struct moe_cache_demand {
    uint16_t count = 0;
    size_t expert_size = 0;
};

struct moe_cache_config {
    bool enabled = true;
    bool automatic = true;
    int min_devices = 1;
    size_t budget_mb = 0;
    size_t reserve_mb = 3072;
    bool reserve_explicit = false;
    size_t minimum_slab_bytes = moe_cache_slab_bytes_auto_min;
    size_t min_expert_bytes = moe_cache_expert_bytes_pre_ampere_min;
    bool min_expert_explicit = false;
    int max_batch = moe_cache_batch_max;
    bool max_batch_explicit = false;
    int inserts_per_plan = 8;
    bool inserts_per_plan_explicit = false;
    int admit_after = 2;
    bool admit_after_explicit = false;
    int readmit_after = 8;
    bool readmit_after_explicit = false;
    // A full pool admits a miss only when its aged frequency beats the LRU
    // victim's; counts halve every lfu_window x slots probes.
    bool lfu = true;
    bool lfu_explicit = false;
    int lfu_window = 10;
    int lfu_cap = 15;
    // a miss evicts only when its count exceeds lfu_margin x the victim's
    int lfu_margin = 1;
    bool lfu_margin_explicit = false;
    // Most slots per pool a drain evicts ahead of demand, so refills need not wait
    // for the evaluation in flight to stop reading the victims.
    int cool = 0;
    // Landing slots per pool for staged misses of RAM-tiered routes; negative picks the default.
    int land = -1;
    // Landing floor: negative = the next refill victim's demand (a miss must be wanted more to land), else fixed.
    int land_floor = -1;
    // Eviction victim: the least-hit of the first victim_sample evictable slots in LRU order
    // (ties go to the least recent); 1 is plain LRU, 0 scans the whole pool.
    int victim_sample = 16;
    bool regret = false; // EXP swap payoff / regret stats
    // Evict only experts the RAM tier still holds, so a victim never comes back from disk.
    bool evict_ram = true;
    // Exclusive tier: per evaluation, the VRAM-only experts among each pool's first tier_save
    // LRU slots copy into the RAM tier, taking recent experts' copies once it is full. Only while
    // at least tier_save_frozen percent of the VRAM residents hold no RAM copy (0: always): below
    // that the eviction walk finds RAM-backed victims and the copies only cost host bandwidth.
    int tier_save = 256;
    int tier_save_frozen = 60;
    // Most fills the worker copies per stream synchronization.
    int fill_batch = 16;
    // Fill every free slot after the pools are built (warm start), not only on demand.
    bool seed = true;
    int queue_max = 128;
    size_t queue_mb = 512;
    int stats_every = 0;
    int max_devices = INT_MAX;
    int min_compute_capability = moe_cache_cc_forced_min;
    bool serial_fill = true;
    bool serial_fill_explicit = false;
    bool force_dedicated_mmv = false;
    int dedicated_down_mmv = -1; // auto, generic (0), or dedicated (1)
    int overlap_cpu_rows = -1;
    bool overlap_cpu_rows_explicit = false;
    int expert_parallel = 0;
    std::string fail_stage;
    std::string profile_path;
};

struct moe_cache_profile_key {
    uint64_t tensor = 0;
    int32_t expert = -1;

    bool operator==(const moe_cache_profile_key & other) const {
        return tensor == other.tensor && expert == other.expert;
    }
};

struct moe_cache_profile_key_hash {
    size_t operator()(const moe_cache_profile_key & key) const {
        uint64_t value = key.tensor ^
            ((uint64_t)(uint32_t)key.expert * UINT64_C(0x9e3779b97f4a7c15));
        value ^= value >> 30;
        value *= UINT64_C(0xbf58476d1ce4e5b9);
        value ^= value >> 27;
        return (size_t)(value ^ (value >> 31));
    }
};

struct moe_cache_session;

struct moe_cache_scratch {
    size_t input = 0;
    size_t q8 = 0;
    size_t out = 0;
};

struct moe_cache_device {
    moe_cache_device(int logical, int physical) : logical(logical), physical(physical) {}

    int logical;
    int physical;
    std::atomic<bool> dead{false};
    std::mutex dispatch_mu;

    std::vector<std::unique_ptr<moe_cache_pool>> pools;
    std::vector<moe_cache_shape> shapes;
    std::unordered_map<const void *, moe_cache_seen_tensor> seen_tensors;
    // Aged probe counts of non-resident experts; residents keep theirs in the slot.
    std::unordered_map<moe_cache_key, moe_cache_demand, moe_cache_key_hash> demand_count;
    std::unique_ptr<moe_cache_regret> regret; // EXP, allocated when GGML_CUDA_MOE_REGRET=1
    uint64_t freq_probes = 0;
    size_t visits_since_new_tensor = 0;
    bool budget_ready = false;
    bool budget_registered = false;
    bool budget_claimed = false;
    size_t automatic_reserve_bytes = 0;
    size_t budget_reserve_bytes = 0;
    size_t budget_cap_bytes = 0;
    size_t budget_limit = 0;
    size_t lend_bytes = 0; // compute buffer the pools alias, outside budget_limit
    size_t coordinator_allocated_bytes = 0;
    size_t allocated_bytes = 0;
    moe_cache_scratch scratch_reserve;

    std::deque<moe_cache_job> queue;
    size_t queued_bytes = 0;
    // this device's fill worker sleeps here, not on session.cv (GGML_CUDA_MOE_DEVICE_CV)
    std::condition_variable cv;
    std::atomic<bool> wake_pending{false};
    // Warm-start fills, hottest first, queued only while no demand fill waits.
    std::deque<moe_cache_seed> seeds;
    bool seed_planned = false;
    bool worker_started = false;
    std::vector<moe_cache_job> inflight; // the worker's current batch
    std::thread worker;

    // Scheduler compute buffer reported by scratch_prepare; scratch_size is its VMM
    // mapped size, 0 when it is not a VMM mapping
    const void * scratch_base = nullptr;
    size_t scratch_size = 0;
    long long scratch_lends = 0;
    long long scratch_lent_slots = 0;
    long long scratch_reclaims = 0;

    cudaStream_t compute_stream = nullptr;
    char * h_input = nullptr;
    char * d_input = nullptr;
    size_t h_input_cap = 0;
    size_t d_input_cap = 0;
    void * d_act_q8 = nullptr;
    size_t act_q8_cap = 0;
    float * d_out = nullptr;
    size_t d_out_cap = 0;
    float * h_out = nullptr;
    size_t h_out_cap = 0;
    // Recorded after an asynchronous output handoff; the consumer stream waits on it.
    cudaEvent_t out_event = nullptr;
    // Dispatch graphs keyed by every pointer and shape their launches bake in.
    struct dispatch_graph {
        cudaGraphExec_t exec;
        bool dedicated_down;
    };
    std::map<std::array<uint64_t, 20>, dispatch_graph> dispatch_graphs;

    // Device-routed expert tensors keyed by host base. Table repoints queue in
    // route_pending and apply in order on route_stream (the routed compute stream).
    std::unordered_map<const void *, std::unique_ptr<moe_cache_route>> routes;
    // Invalidated routes; captured graphs may still hold their tables until destroy.
    std::vector<std::unique_ptr<moe_cache_route>> retired_routes;
    std::vector<moe_cache_route_update> route_pending;
    // Set while a drain holds session.mu: the worker cannot take its refills before
    // the drain's closing flush, so victim repoints batch into that one flush.
    bool route_flush_deferred = false;
    // Set while a landing commit or a drain holds session.mu with route_stream known not to
    // be capturing: victim picks skip the per-call capture query.
    bool route_uncaptured = false;
    cudaStream_t route_stream = nullptr;
    cudaEvent_t route_event = nullptr;
    // RAM tier for routes over file mappings, created with the first one
    ggml_moe_tier * tier = nullptr;
    bool tier_failed = false;
    // Recorded after each cooling drain's flush, round robin: a fill waiting on a
    // reused event waits for a later repoint, which is only slower.
    cudaEvent_t cool_events[4] = {};
    int cool_next = 0;
    long long route_rows = 0;

    // hits and misses count tensor-expert probes; fusion counters count row pairs.
    long long hits = 0;
    long long misses = 0;
    long long inserts = 0;
    long long fills = 0;
    long long fill_failures = 0;
    long long evictions = 0;
    long long landed = 0;
    long long land_dups = 0;
    long long fetched = 0;
    long long fetch_hits = 0;
    long long land_short = 0;
    long long land_gated = 0;   // staged misses the floor kept out of a landing slot
    long long land_promoted = 0; // CPU-share misses the floor sent to the bus to land
    long long land_want_sum = 0; // EXP: per-pool reserve sizes summed over refills (mean = / land_want_n)
    long long land_want_n = 0;
    long long floor_sum = 0;    // landing floors set, for their mean
    long long floor_n = 0;
    long long victim_freq_sum = 0; // victims' counts at eviction, for their mean
    long long evict_steps = 0;
    // EXP tier save stats: VRAM-only head slots seen, those still copying, those left without a donor;
    // donor steps over copies outside RAM, donors refused, donors from the landed stack; evictions of saved copies
    long long save_cand = 0, save_inflight = 0, save_nodonor = 0, donor_notram = 0, donor_refused = 0, donor_landed = 0, evict_saved = 0;
    // the tier save runs (moe_cache_config::tier_save_frozen), as of the last frozen percent read
    bool tier_saving = false;
    int tier_frozen = -1;
    int tier_save_wait = 0; // drains until the next read
    // EXP host time (us) since the last stats line: session.mu wait at enter / leave, landing commit + flush
    // + eager work at enter, the drain at leave and its split (profile seed + observe, of it the seed, lookups,
    // age + cool + flush, tier save); drains that found the routed stream already idle (the drain then delays
    // the next launch) / still busy at their end
    struct {
        long long enter_wait_us = 0, enter_us = 0, commit_us = 0, leave_wait_us = 0, drain_us = 0, n_enter = 0, n_drain = 0;
        long long drain_profile_us = 0, drain_seed_us = 0, drain_lookup_us = 0, drain_tail_us = 0, drain_save_us = 0;
        long long drain_idle_start = 0, drain_busy_end = 0;
        long long commit_sync_us = 0, commit_refill_us = 0, commit_evicts = 0;
        long long victim_calls = 0, victim_walked = 0, victim_us = 0; // eviction victim picks (commit + drain)
    } host;
    // EXP device census (ggml_moe_cache_land) summed over commits; drain lookups of experts the same
    // enter just landed (misses of the snapshotted evaluation, counted as misses, not hits)
    long long census_pairs = 0, census_miss_pairs = 0, census_staged = 0, census_unstaged = 0, census_scratch = 0;
    long long landed_lookups = 0;
    uint32_t commit_seq = 0;
    long long insert_skips = 0;
    long long admission_skips = 0;
    long long dispatch_failures = 0;
    long long collect_failures = 0;
    long long activation_dedup = 0;
    long long overlap_rows = 0;
    long long fused_rows = 0;
    long long fused_candidates = 0;
    long long pair_both = 0;
    long long pair_up_only = 0;
    long long pair_gate_only = 0;
    long long pair_neither = 0;
    long long fused_attempts = 0;
    long long fused_nodes = 0;
    long long full_fused_rows = 0;
    long long full_fused_nodes = 0;
    long long dedicated_down_mmv_dispatches = 0;
    long long nodes = 0;
    long long stream_stage_experts = 0;
    long long collect_calls = 0;
    long long route_drains = 0;
    // Dispatch mutex contention that turned a potential cache hit into a
    // complete CPU fallback (try_to_lock failed). Measured first so a bounded
    // wait or per-device FIFO can be justified with data.
    long long contention_bypasses = 0;
    std::atomic<int> error_logs{0};
};

struct moe_cache_session {
    moe_cache_config config;
    // LRU fill chosen by default: the experts' fit in host memory is checked once, when
    // the pools are first built, and LFU with these admission values restored if not
    bool host_fit_pending = false;
    int lfu_admit_after = 0;
    int lfu_readmit_after = 0;
    std::vector<std::unique_ptr<moe_cache_device>> devices;
    std::unordered_map<int, int> layer_devices;
    std::unordered_map<const void *, int> tensor_devices;
    std::unordered_map<moe_cache_profile_key, uint32_t,
        moe_cache_profile_key_hash> profile_heat;
    uint64_t profile_generation = 0;
    std::unordered_map<uint64_t, std::vector<int32_t>> profile_hot;
    std::unordered_map<uint64_t, std::vector<uint32_t>> observed_heat;
    std::unordered_set<moe_cache_key, moe_cache_key_hash> profile_seeded;
    std::unordered_set<const void *> profile_advised;

    std::mutex mu;
    std::mutex fill_mu;
    std::condition_variable cv;
    std::condition_variable idle_cv;
    std::atomic<bool> stopping{false};
    std::atomic<bool> dormant{false};
    std::atomic<bool> config_announced{false};
    std::atomic<bool> enabled_announced{false};
    std::atomic<bool> batch_bypass_announced{false};
    std::atomic<bool> row_bypass_announced{false};
    bool warmup = false;
    int active_scopes = 0;
    int active_nodes = 0;
    struct active_source {
        size_t bytes = 0;
        int references = 0;
    };
    std::unordered_map<const void *, active_source> active_sources;
};

static moe_cache_device * moe_cache_device_for(const moe_cache_session & session, int logical) {
    for (const auto & device : session.devices) {
        if (device->logical == logical) {
            return device.get();
        }
    }
    return nullptr;
}

struct moe_cache_pin {
    moe_cache_pool * pool = nullptr;
    int slot = -1;
};

struct moe_cache_node {
    moe_cache_session * session = nullptr;
    moe_cache_device * device = nullptr;
    moe_cache_pool * pool = nullptr;
    moe_cache_pool * down_pool = nullptr;
    int pool_index = -1;
    const void * host_base = nullptr;
    const void * host_base2 = nullptr;
    const void * host_base3 = nullptr;
    size_t expert_size = 0;
    int64_t n_in = 0;
    int64_t n_mid = 0;
    int64_t n_out = 0;
    int64_t n_expert = 0;
    int64_t n_tokens = 0;
    int wtype = -1;
    uint64_t profile_keys[3] = {};
    std::unique_lock<std::mutex> dispatch_lock;
    moe_cache_pin pins[3 * moe_cache_node_rows_max];
    int n_pins = 0;
    bool planned = false;
    bool dispatched = false;
    bool deferred_collect = false;
    bool owns_active = true;
    bool composite = false;
    int n_result_rows = 0;
    int row_indices[moe_cache_node_rows_max];
    std::vector<std::unique_ptr<moe_cache_node>> children;
    // Fused operation staged by fused_plan until fused_dispatch.
    bool fused_pending = false;
    int fused_hits = 0;
    int fused_candidates = 0;
    int glu_op = -1;
    float up_min = 0.0f;
    float up_max = 0.0f;
    float gate_min = 0.0f;
    float gate_max = 0.0f;
    int32_t up_slots[moe_cache_node_rows_max];
    int32_t gate_slots[moe_cache_node_rows_max];
    int32_t down_slots[moe_cache_node_rows_max];
    const float * hit_acts[moe_cache_node_rows_max];
    int n_stream_stage_copies = 0;
    const void * stream_stage_sources[moe_cache_stream_stage_slots_max] = {};
    int stream_stage_slots[moe_cache_stream_stage_slots_max] = {};
    // Output handed off by event instead of a host wait; consumer drained at retire.
    bool async_out = false;
    cudaStream_t async_consumer = nullptr;
    // Per-upload completion, independent of later work on the side stream.
    cudaEvent_t async_done = nullptr;
    // tensor-parallel output: each further device's own pull completion
    cudaEvent_t async_done_more[GGML_CUDA_MAX_DEVICES] = {};
    int n_async_done_more = 0;
};

static std::mutex g_registry_mu;
static std::unordered_set<moe_cache_session *> g_sessions;
static std::atomic<int> g_session_count{0};
struct moe_cache_physical_budget {
    int participants = 0;
    int prepared = 0;
    std::multiset<size_t> reserves;
    size_t outstanding_bytes = 0;
    // budget caps of the participants that have not claimed yet
    int pending_capped = 0;
    size_t pending_caps = 0;
};
static std::mutex g_budget_mu;
static std::unordered_map<int, moe_cache_physical_budget> g_physical_budgets;
struct moe_cache_scope_frame {
    moe_cache_session * requested = nullptr;
    moe_cache_session * active = nullptr;
    struct {
        const ggml_tensor * source = nullptr;
        ggml_tensor * destination = nullptr;
        int device = -1;
        uint64_t written = 0;
        moe_cache_node * pending = nullptr;
        bool failed = false;
    } output;
};
static thread_local std::vector<moe_cache_scope_frame> g_session_stack;
static thread_local int g_session_suppressed = 0;
// Retain the entire owner (including composite leases)
// until the scheduler consumes device output. Never detach pins from the node.
static thread_local std::unique_ptr<moe_cache_node> g_pending_output;
static void moe_cache_retire_pending();

// Decode fast paths: on by default on CUDA (NAME=0 disables), opt-in on HIP where they are unmeasured
static bool moe_cache_fast_path_on(const char * name) {
#if defined(GGML_USE_HIP)
    int64_t value = 0;
#else
    int64_t value = 1;
#endif
    moe_cache_env_i64(name, 0, 1, value);
    return value != 0;
}

// hand cached-hit outputs to the consumer by event (any device) instead of a host wait
static bool moe_cache_async_output() {
    static const bool value = moe_cache_fast_path_on("GGML_CUDA_MOE_ASYNC_OUT");
    return value;
}

// async outputs upload on a side stream and the consumer graph waits at its first reader
static bool moe_cache_defer_output() {
    static const bool value = moe_cache_fast_path_on("GGML_CUDA_MOE_DEFER_OUT");
    return value;
}

// expert-parallel composites hand their outputs off by per-device events
static bool moe_cache_multi_async_output() {
    static const bool value = moe_cache_fast_path_on("GGML_CUDA_MOE_MULTI_ASYNC_OUT");
    return value;
}

// off-device hit rows scatter straight into mapped pinned host rows (one kernel, no per-row D2H)
static bool moe_cache_zero_copy_output() {
    static const bool value = moe_cache_fast_path_on("GGML_CUDA_MOE_ZC_OUT");
    return value;
}

// dispatch input upload as a kernel reading pinned host memory; a memcpy node costs
// ~3 us more host time per dispatch graph launch than a kernel node
static bool moe_cache_zero_copy_input() {
    static const bool value = moe_cache_fast_path_on("GGML_CUDA_MOE_ZC_IN");
    return value;
}

static __global__ void moe_cache_input_copy(const uint32_t * source, uint32_t * destination, int n) {
    for (int i = blockIdx.x*blockDim.x + threadIdx.x; i < n; i += gridDim.x*blockDim.x) {
        destination[i] = source[i];
    }
}

// expert-parallel shards rows by device cache budget instead of uniformly
static bool moe_cache_ep_weighted() {
    static const bool value = moe_cache_fast_path_on("GGML_CUDA_MOE_EP_WEIGHTED");
    return value;
}

// The expert-parallel owner of (expert, layer): a fixed hash, optionally weighted by cache budget
static size_t moe_cache_ep_pick(int32_t expert, int layer, size_t n_routes,
        const uint64_t * weights, uint64_t weight_total) {
    const uint64_t key =
        ((uint64_t)(uint32_t)expert + 1) * UINT64_C(0x9e3779b97f4a7c15) ^
        ((uint64_t)(uint32_t)layer + 1) * UINT64_C(0xbf58476d1ce4e5b9);
    if (weight_total == 0) {
        return key % n_routes;
    }
    uint64_t point = key % weight_total;
    size_t pick = 0;
    for (; pick + 1 < n_routes && point >= weights[pick]; ++pick) {
        point -= weights[pick];
    }
    return pick;
}

// replay each hit dispatch's upload + kernel sequence as a cached CUDA graph
static bool moe_cache_dispatch_graph() {
    static const bool value = moe_cache_fast_path_on("GGML_CUDA_MOE_DISPATCH_GRAPH");
    return value;
}

struct moe_cache_upload_side {
    cudaStream_t stream = nullptr;
    cudaEvent_t released = nullptr;
    cudaEvent_t ready = nullptr;
    // Per-upload completion avoids synchronizing later work on the stream.
    cudaEvent_t done[4] = {};
    int next = 0;
};
static moe_cache_upload_side moe_cache_upload_sides[GGML_CUDA_MAX_DEVICES];

static moe_cache_upload_side & moe_cache_upload_side_get(int device) {
    auto & side = moe_cache_upload_sides[device];
    if (!side.stream) {
        CUDA_CHECK(cudaStreamCreateWithFlags(&side.stream, cudaStreamNonBlocking));
        CUDA_CHECK(cudaEventCreateWithFlags(&side.released, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&side.ready, cudaEventDisableTiming));
        for (auto & event : side.done) CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
    }
    return side;
}

static cudaEvent_t moe_cache_upload_side_done(moe_cache_upload_side & side, cudaStream_t stream = nullptr) {
    cudaEvent_t event = side.done[side.next];
    side.next = (side.next + 1) % 4;
    CUDA_CHECK(cudaEventRecord(event, stream ? stream : side.stream));
    return event;
}

// Pinned host attributes of data (mapped = device-visible alias or null), cached for the last pointer.
struct moe_cache_host_attributes {
    bool    pinned = false;
    float * mapped = nullptr;
};

static const moe_cache_host_attributes & moe_cache_host_attributes_get(const void * data) {
    static thread_local const void * last = nullptr;
    static thread_local moe_cache_host_attributes result;
    if (data != last) {
        cudaPointerAttributes attributes{};
        result.pinned = cudaPointerGetAttributes(&attributes, data) == cudaSuccess && attributes.type == cudaMemoryTypeHost;
        result.mapped = result.pinned ? (float *) attributes.devicePointer : nullptr;
        cudaGetLastError();
        last = data;
    }
    return result;
}

static bool moe_cache_host_pinned(const void * data) {
    return moe_cache_host_attributes_get(data).pinned;
}

static float * moe_cache_host_mapped(const void * data) {
    return moe_cache_host_attributes_get(data).mapped;
}
// Frees whole cache chunks when they cover needed, else the device's whole cache.
static size_t moe_cache_trim_session(
        moe_cache_session & session, int physical_device, size_t needed = SIZE_MAX);

static void moe_cache_budget_pending_cap(
        moe_cache_physical_budget & state, size_t cap_bytes, bool add) {
    if (cap_bytes == 0) {
        return;
    }
    if (add) {
        state.pending_capped++;
        state.pending_caps += cap_bytes;
    } else {
        state.pending_capped = std::max(state.pending_capped - 1, 0);
        state.pending_caps = cap_bytes <= state.pending_caps ? state.pending_caps - cap_bytes : 0;
    }
}

static void moe_cache_budget_remove_participant(
        moe_cache_physical_budget & state, const moe_cache_device & device) {
    auto reserve = state.reserves.find(device.budget_reserve_bytes);
    if (reserve != state.reserves.end()) {
        state.reserves.erase(reserve);
    }
    if (!device.budget_claimed) {
        moe_cache_budget_pending_cap(state, device.budget_cap_bytes, false);
    }
    state.participants = std::max(state.participants - 1, 0);
}

static bool moe_cache_budget_register(moe_cache_session & session) {
    std::lock_guard<std::mutex> lock(g_budget_mu);
    std::vector<moe_cache_device *> registered;
    try {
        registered.reserve(session.devices.size());
        for (const auto & device_ptr : session.devices) {
            moe_cache_device & device = *device_ptr;
            moe_cache_physical_budget & state = g_physical_budgets[device.physical];
            const size_t reserve_bytes = ggml_moe_cache_effective_reserve_bytes(
                    session.config.reserve_explicit,
                    session.config.reserve_mb << 20,
                    device.automatic_reserve_bytes);
            state.reserves.insert(reserve_bytes);
            state.participants++;
            device.budget_registered = true;
            device.budget_reserve_bytes = reserve_bytes;
            device.budget_cap_bytes = session.config.budget_mb << 20;
            moe_cache_budget_pending_cap(state, device.budget_cap_bytes, true);
            registered.push_back(&device);
        }
        return true;
    } catch (...) {
        for (moe_cache_device * device : registered) {
            auto found = g_physical_budgets.find(device->physical);
            if (found != g_physical_budgets.end()) {
                moe_cache_budget_remove_participant(found->second, *device);
                if (found->second.participants == 0) {
                    g_physical_budgets.erase(found);
                }
            }
            device->budget_registered = false;
            device->budget_reserve_bytes = 0;
            device->budget_cap_bytes = 0;
        }
        for (auto found = g_physical_budgets.begin();
             found != g_physical_budgets.end();) {
            if (found->second.participants == 0) {
                found = g_physical_budgets.erase(found);
            } else {
                ++found;
            }
        }
        return false;
    }
}

static void moe_cache_budget_allocation(
        moe_cache_device & device, size_t bytes, bool allocated) {
    if (!device.budget_registered || !device.budget_claimed || bytes == 0) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_budget_mu);
    auto found = g_physical_budgets.find(device.physical);
    if (found == g_physical_budgets.end()) {
        return;
    }
    moe_cache_physical_budget & state = found->second;
    if (allocated) {
        const size_t remaining = device.budget_limit > device.coordinator_allocated_bytes
            ? device.budget_limit - device.coordinator_allocated_bytes : 0;
        const size_t tracked = std::min(bytes, remaining);
        device.coordinator_allocated_bytes += tracked;
        state.outstanding_bytes = tracked <= state.outstanding_bytes
            ? state.outstanding_bytes - tracked : 0;
    } else {
        const size_t tracked = std::min(bytes, device.coordinator_allocated_bytes);
        device.coordinator_allocated_bytes -= tracked;
        if (tracked <= SIZE_MAX - state.outstanding_bytes) {
            state.outstanding_bytes += tracked;
        } else {
            state.outstanding_bytes = SIZE_MAX;
        }
    }
}

static void moe_cache_budget_reallocation(
        moe_cache_device & device, size_t old_bytes, size_t new_bytes) {
    if (!device.budget_registered || !device.budget_claimed || old_bytes == new_bytes) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_budget_mu);
    auto found = g_physical_budgets.find(device.physical);
    if (found == g_physical_budgets.end()) {
        return;
    }

    moe_cache_physical_budget & state = found->second;
    const size_t tracked_old = std::min(old_bytes, device.coordinator_allocated_bytes);
    const size_t base = device.coordinator_allocated_bytes - tracked_old;
    const size_t remaining = device.budget_limit > base
        ? device.budget_limit - base : 0;
    const size_t tracked_new = std::min(new_bytes, remaining);
    device.coordinator_allocated_bytes = base + tracked_new;

    if (tracked_new >= tracked_old) {
        const size_t consumed = tracked_new - tracked_old;
        state.outstanding_bytes = consumed <= state.outstanding_bytes
            ? state.outstanding_bytes - consumed : 0;
    } else {
        const size_t released = tracked_old - tracked_new;
        state.outstanding_bytes = released <= SIZE_MAX - state.outstanding_bytes
            ? state.outstanding_bytes + released : SIZE_MAX;
    }
}

static void moe_cache_budget_unregister(moe_cache_device & device) {
    if (!device.budget_registered) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_budget_mu);
    auto found = g_physical_budgets.find(device.physical);
    if (found != g_physical_budgets.end()) {
        moe_cache_physical_budget & state = found->second;
        if (device.budget_claimed) {
            const size_t unallocated = device.budget_limit > device.coordinator_allocated_bytes
                ? device.budget_limit - device.coordinator_allocated_bytes : 0;
            state.outstanding_bytes = unallocated <= state.outstanding_bytes
                ? state.outstanding_bytes - unallocated : 0;
            state.prepared = std::max(state.prepared - 1, 0);
        }
        moe_cache_budget_remove_participant(state, device);
        if (state.participants == 0) {
            g_physical_budgets.erase(found);
        }
    }
    device.budget_registered = false;
    device.budget_claimed = false;
    device.budget_ready = false;
    device.budget_reserve_bytes = 0;
    device.budget_cap_bytes = 0;
    device.budget_limit = 0;
    device.lend_bytes = 0;
    device.coordinator_allocated_bytes = 0;
}

static size_t moe_cache_budget_claim(
        moe_cache_device & device, size_t free_memory, size_t & reserve_bytes) {
    std::lock_guard<std::mutex> lock(g_budget_mu);
    reserve_bytes = 0;
    auto found = g_physical_budgets.find(device.physical);
    if (found == g_physical_budgets.end() || !device.budget_registered) {
        return 0;
    }
    moe_cache_physical_budget & state = found->second;
    reserve_bytes = *state.reserves.rbegin();
    const size_t available_after_reserve = free_memory > reserve_bytes
        ? free_memory - reserve_bytes : 0;
    const size_t unclaimed = available_after_reserve > state.outstanding_bytes
        ? available_after_reserve - state.outstanding_bytes : 0;
    const int remaining_participants = std::max(
            state.participants - state.prepared, 1);
    if (device.budget_cap_bytes > 0 && unclaimed == 0) {
        // a capped peer that finds the memory claimed stays pending, so a peer that
        // re-claims later holds its cap, and it retries on its next prepare
        return 0;
    }
    moe_cache_budget_pending_cap(state, device.budget_cap_bytes, false);
    size_t claim = unclaimed / (size_t)remaining_participants;
    if (device.budget_cap_bytes > 0) {
        claim = std::min(claim, device.budget_cap_bytes);
    } else if (state.pending_capped > 0) {
        // capped peers that have yet to claim keep at most their fair share; the rest is split
        // among the uncapped ones, so a small capped session does not halve a large one
        const size_t held = std::min(state.pending_caps, claim * (size_t)state.pending_capped);
        claim = (unclaimed - held) / (size_t)std::max(remaining_participants - state.pending_capped, 1);
    }
    state.prepared++;
    state.outstanding_bytes += claim;
    device.budget_claimed = true;
    return claim;
}

bool moe_cache_env_i64(
        const char * name, int64_t min_value, int64_t max_value, int64_t & value) {
    const char * text = getenv(name);
    if (!text || !text[0]) {
        return false;
    }

    char * end = nullptr;
    errno = 0;
    const long long parsed = strtoll(text, &end, 10);
    if (errno != 0 || end == text || *end != '\0' || parsed < min_value || parsed > max_value) {
        MOE_CACHE_LOG("[moe-cache] ignoring invalid %s=%s\n", name, text);
        return false;
    }

    value = parsed;
    return true;
}

static int moe_cache_min_compute_capability() {
    // Both modes use the same SM70-capable kernels. Mode changes budgeting and
    // admission policy, not the minimum architecture supported by execution.
    int result = moe_cache_cc_forced_min;
    int64_t value = 0;
    if (moe_cache_env_i64("GGML_CUDA_MOE_CACHE_MIN_CC", 0, 999, value)) {
        result = (int)value;
    }
    return result;
}

static size_t moe_cache_default_min_expert_bytes(int compute_capability) {
    if (compute_capability >= moe_cache_cc_ampere) {
        return moe_cache_expert_bytes_ampere_min;
    }
    // The old 1 MiB floor excluded every APEX expert (412--900 KiB).
    // SM75 serving measurements favor caching these in both split modes.
    if (compute_capability >= moe_cache_cc_turing) {
        return moe_cache_expert_bytes_turing_min;
    }
    return moe_cache_expert_bytes_pre_ampere_min;
}

static void moe_cache_apply_mode_defaults(moe_cache_config & config) {
    config.minimum_slab_bytes = config.automatic
        ? moe_cache_slab_bytes_auto_min : 0;
    if (!config.min_expert_explicit) {
        config.min_expert_bytes = config.automatic
            ? moe_cache_expert_bytes_ampere_min
            : moe_cache_expert_bytes_pre_ampere_min;
    }
    if (!config.max_batch_explicit) {
        config.max_batch = moe_cache_batch_max;
    }
    if (!config.overlap_cpu_rows_explicit) {
        config.overlap_cpu_rows = -1;
    }
}

static moe_cache_config moe_cache_read_config() {
    moe_cache_config config;
    int64_t value = 0;
    bool mode_off = false;
    bool mode_valid = false;

    if (const char * mode = getenv("GGML_CUDA_MOE_CACHE_MODE")) {
        if (strcmp(mode, "auto") == 0) {
            config.automatic = true;
            mode_valid = true;
        } else if (strcmp(mode, "on") == 0) {
            config.automatic = false;
            mode_valid = true;
        } else if (strcmp(mode, "off") == 0) {
            config.enabled = false;
            mode_off = true;
            mode_valid = true;
        } else {
            MOE_CACHE_LOG("[moe-cache] ignoring invalid GGML_CUDA_MOE_CACHE_MODE=%s\n", mode);
        }
    }
    if (moe_cache_env_i64("GGML_CUDA_MOE_CACHE", 0, 1, value)) {
        config.enabled = value != 0 && !mode_off;
    }
    if (moe_cache_env_i64("GGML_CUDA_MOE_CACHE_BUDGET_MB", 1, 1024 * 1024, value)) {
        config.budget_mb = (size_t)value;
        if (!mode_valid) {
            config.automatic = false;
        }
    }
    // tensor parallelism holds runtime scratch (all-reduce buffers, graph instantiation) the fit does
    // not see; raise the reserve if a -sm tensor run fails to allocate after the cache fills
    if (moe_cache_env_i64("GGML_CUDA_MOE_CACHE_RESERVE_MB", 0, 1024 * 1024, value)) {
        config.reserve_mb = (size_t)value;
        config.reserve_explicit = true;
    }
    if (moe_cache_env_i64("GGML_CUDA_MOE_CACHE_MIN_EXPERT_KB", 1, 1024 * 1024, value)) {
        config.min_expert_bytes = (size_t)value << 10;
        config.min_expert_explicit = true;
    }
    if (moe_cache_env_i64(
            "GGML_CUDA_MOE_CACHE_MAX_BATCH", 1, moe_cache_batch_max, value)) {
        config.max_batch = (int)value;
        config.max_batch_explicit = true;
    }
    if (moe_cache_env_i64("GGML_CUDA_MOE_CACHE_INSERTS", 1, 1024, value)) {
        config.inserts_per_plan = (int)value;
        config.inserts_per_plan_explicit = true;
    }
    if (moe_cache_env_i64("GGML_CUDA_MOE_CACHE_ADMIT_AFTER", 1, 255, value)) {
        config.admit_after = (int)value;
        config.admit_after_explicit = true;
    }
    if (moe_cache_env_i64("GGML_CUDA_MOE_CACHE_THROTTLE", 1, 1024, value)) {
        config.readmit_after = (int)value;
        config.readmit_after_explicit = true;
    }
    if (moe_cache_env_i64("GGML_CUDA_MOE_LAND", 0, moe_cache_land_max, value)) {
        config.land = (int)value;
    }
    if (moe_cache_env_i64("GGML_CUDA_MOE_LAND_FLOOR", -1, INT32_MAX, value)) {
        config.land_floor = (int)value;
    }
    if (moe_cache_env_i64("GGML_CUDA_MOE_VICTIM_SAMPLE", 0, INT32_MAX, value)) {
        config.victim_sample = (int)value;
    }
    if (moe_cache_env_i64("GGML_CUDA_MOE_REGRET", 0, 1, value)) {
        config.regret = value != 0;
    }
    if (moe_cache_env_i64("GGML_CUDA_MOE_EVICT_RAM", 0, 1, value)) {
        config.evict_ram = value != 0;
    }
    if (moe_cache_env_i64("GGML_CUDA_MOE_TIER_SAVE", 0, 4096, value)) {
        config.tier_save = (int)value;
    }
    if (moe_cache_env_i64("GGML_CUDA_MOE_TIER_SAVE_FROZEN", 0, 100, value)) {
        config.tier_save_frozen = (int)value;
    }
    if (moe_cache_env_i64("GGML_CUDA_MOE_CACHE_COOL", 0, 4096, value)) {
        config.cool = (int)value;
    }
    if (moe_cache_env_i64("GGML_CUDA_MOE_CACHE_FILL_BATCH", 1, 256, value)) {
        config.fill_batch = (int)value;
    }
    if (moe_cache_env_i64("GGML_CUDA_MOE_CACHE_SEED", 0, 1, value)) {
        config.seed = value != 0;
    }
    if (moe_cache_env_i64("GGML_CUDA_MOE_CACHE_LFU", 0, 1, value)) {
        config.lfu = value != 0;
        config.lfu_explicit = true;
    }
    if (moe_cache_env_i64("GGML_CUDA_MOE_CACHE_LFU_WINDOW", 1, 1000, value)) {
        config.lfu_window = (int)value;
    }
    if (moe_cache_env_i64("GGML_CUDA_MOE_CACHE_LFU_CAP", 2, 65535, value)) {
        config.lfu_cap = (int)value;
    }
    if (moe_cache_env_i64("GGML_CUDA_MOE_CACHE_LFU_MARGIN", 1, 64, value)) {
        config.lfu_margin = (int)value;
        config.lfu_margin_explicit = true;
    }
    if (moe_cache_env_i64("GGML_CUDA_MOE_CACHE_QUEUE", 1, 65536, value)) {
        config.queue_max = (int)value;
    }
    if (moe_cache_env_i64("GGML_CUDA_MOE_CACHE_QUEUE_MB", 1, 1024 * 1024, value)) {
        config.queue_mb = (size_t)value;
    }
    if (moe_cache_env_i64("GGML_CUDA_MOE_CACHE_STATS", 0, INT_MAX, value)) {
        config.stats_every = (int)value;
    }
    if (moe_cache_env_i64("GGML_CUDA_MOE_CACHE_NDEV", 1, INT_MAX, value)) {
        config.max_devices = (int)value;
    }
    if (moe_cache_env_i64("GGML_CUDA_MOE_CACHE_SERIAL_FILL", 0, 1, value)) {
        config.serial_fill = value != 0;
        config.serial_fill_explicit = true;
    }
    if (moe_cache_env_i64("GGML_CUDA_MOE_CACHE_DEDICATED_MMV", 0, 1, value)) {
        config.force_dedicated_mmv = value != 0;
    }
    if (moe_cache_env_i64("GGML_CUDA_MOE_CACHE_DOWN_DEDICATED_MMV", 0, 1, value)) {
        config.dedicated_down_mmv = (int)value;
    }
    if (moe_cache_env_i64("GGML_CUDA_MOE_CACHE_OVERLAP_CPU_ROWS", 0, 8, value)) {
        config.overlap_cpu_rows = (int)value;
        config.overlap_cpu_rows_explicit = true;
    }
    if (moe_cache_env_i64(
            "GGML_CUDA_MOE_CACHE_EXPERT_PARALLEL",
            -1, moe_cache_expert_parallel_max, value)) {
        config.expert_parallel = (int)value;
    }
    moe_cache_apply_mode_defaults(config);
    config.min_compute_capability = moe_cache_min_compute_capability();
    if (const char * fail = getenv("GGML_CUDA_MOE_CACHE_FAIL")) {
        config.fail_stage = fail;
    }

    return config;
}

static size_t moe_cache_recommended_reserve_bytes(size_t total_vram) {
    constexpr size_t MiB = 1024 * 1024;
    constexpr size_t step = 128 * MiB;
    size_t reserve = total_vram / 100 * 3;
    reserve = reserve / step * step;
    reserve = std::max<size_t>(512 * MiB, reserve);
    reserve = std::min<size_t>(3072 * MiB, reserve);
    return std::min(reserve, total_vram / 4);
}

static bool moe_cache_fail(const moe_cache_session & session, const char * stage) {
    const std::string & value = session.config.fail_stage;
    if (value.empty()) {
        return false;
    }
    if (value == "all" || value == stage) {
        return true;
    }

    size_t begin = 0;
    while (begin < value.size()) {
        size_t end = value.find(',', begin);
        if (end == std::string::npos) {
            end = value.size();
        }
        if (value.compare(begin, end - begin, stage) == 0) {
            return true;
        }
        begin = end + 1;
    }
    return false;
}

static bool moe_cache_ranges_overlap(
        const void * lhs, size_t lhs_size, const void * rhs, size_t rhs_size) {
    if (!lhs || !rhs || lhs_size == 0 || rhs_size == 0) {
        return false;
    }
    const uintptr_t l = (uintptr_t)lhs;
    const uintptr_t r = (uintptr_t)rhs;
    return (l <= r ? r - l < lhs_size : l - r < rhs_size);
}

static uint64_t moe_cache_name_hash(const char * text) {
    uint64_t hash = 0xcbf29ce484222325ULL;
    while (*text) {
        hash ^= (unsigned char)*text++;
        hash *= 0x100000001b3ULL;
    }
    return hash;
}

static uint64_t moe_cache_profile_tensor_hash(
        const char * name, size_t expert_size, int wtype, int64_t n_expert) {
    uint64_t hash = moe_cache_name_hash(name);
    const uint64_t fields[] = {
        (uint64_t)expert_size, (uint64_t)(uint32_t)wtype, (uint64_t)n_expert,
    };
    for (uint64_t field : fields) {
        hash ^= field;
        hash *= UINT64_C(0x100000001b3);
    }
    return hash;
}

static uint64_t moe_cache_tensor_profile_key(
        const moe_cache_session & session, const char * name, size_t expert_size, int wtype, int64_t n_expert) {
    return session.config.profile_path.empty() ? 0 :
        moe_cache_profile_tensor_hash(name, expert_size, wtype, n_expert);
}

static uint32_t moe_cache_profile_u32(const unsigned char * data) {
    return uint32_t(data[0]) | uint32_t(data[1]) << 8 |
        uint32_t(data[2]) << 16 | uint32_t(data[3]) << 24;
}

static uint64_t moe_cache_profile_u64(const unsigned char * data) {
    return uint64_t(moe_cache_profile_u32(data)) |
        uint64_t(moe_cache_profile_u32(data + 4)) << 32;
}

static void moe_cache_profile_put_u32(std::vector<unsigned char> & out, uint32_t value) {
    for (int shift = 0; shift < 32; shift += 8) {
        out.push_back((unsigned char)(value >> shift));
    }
}

static void moe_cache_profile_put_u64(std::vector<unsigned char> & out, uint64_t value) {
    moe_cache_profile_put_u32(out, (uint32_t)value);
    moe_cache_profile_put_u32(out, (uint32_t)(value >> 32));
}

static uint64_t moe_cache_profile_checksum(const unsigned char * data, size_t size) {
    uint64_t hash = UINT64_C(0xcbf29ce484222325);
    for (size_t i = 0; i < size; ++i) {
        hash ^= data[i];
        hash *= UINT64_C(0x100000001b3);
    }
    return hash;
}

static void moe_cache_profile_load(moe_cache_session & session, bool announce = true) {
    if (session.config.profile_path.empty()) {
        return;
    }
    std::ifstream input(session.config.profile_path, std::ios::binary | std::ios::ate);
    if (!input) {
        return;
    }
    const std::streamoff end = input.tellg();
    constexpr size_t header_v1_size = 24;
    constexpr size_t header_v2_size = 32;
    constexpr size_t record_size = 16;
    constexpr uint32_t max_records = 1u << 20;
    if (end < (std::streamoff)header_v1_size || end > (std::streamoff)(header_v2_size +
            (size_t)max_records * record_size)) {
        if (announce) {
            MOE_CACHE_LOG("[moe-cache] ignoring invalid expert profile size: %s\n",
                    session.config.profile_path.c_str());
        }
        return;
    }
    std::vector<unsigned char> bytes((size_t)end);
    input.seekg(0);
    if (!input.read((char *)bytes.data(), bytes.size())) {
        return;
    }
    static constexpr unsigned char magic[8] = {'G','G','M','L','M','H','C','1'};
    const uint32_t version = moe_cache_profile_u32(bytes.data() + 8);
    const uint32_t count = moe_cache_profile_u32(bytes.data() + 12);
    const size_t header_size = version == 1 ? header_v1_size :
        version == 2 ? header_v2_size : 0;
    const uint64_t generation = version == 2 && bytes.size() >= header_v2_size
        ? moe_cache_profile_u64(bytes.data() + 16) : 0;
    const uint64_t checksum = header_size != 0 && bytes.size() >= header_size
        ? moe_cache_profile_u64(bytes.data() + (version == 2 ? 24 : 16)) : 0;
    if (memcmp(bytes.data(), magic, sizeof(magic)) != 0 || header_size == 0 ||
            count > max_records || bytes.size() != header_size + (size_t)count * record_size ||
            checksum != moe_cache_profile_checksum(bytes.data() + header_size,
                bytes.size() - header_size)) {
        if (announce) {
            MOE_CACHE_LOG("[moe-cache] ignoring corrupt or incompatible expert profile: %s\n",
                    session.config.profile_path.c_str());
        }
        return;
    }
    try {
        session.profile_generation = generation;
        session.profile_heat.reserve(count);
        const unsigned char * record = bytes.data() + header_size;
        for (uint32_t i = 0; i < count; ++i, record += record_size) {
            const moe_cache_profile_key key{
                moe_cache_profile_u64(record),
                (int32_t)moe_cache_profile_u32(record + 8),
            };
            const uint32_t heat = moe_cache_profile_u32(record + 12);
            if (key.tensor != 0 && key.expert >= 0 && heat > 0) {
                session.profile_heat[key] = heat;
            }
        }
        std::unordered_map<uint64_t, std::vector<std::pair<uint32_t, int32_t>>> ranked;
        for (const auto & item : session.profile_heat) {
            ranked[item.first.tensor].push_back({item.second, item.first.expert});
        }
        session.profile_hot.reserve(ranked.size());
        for (auto & tensor : ranked) {
            std::sort(tensor.second.begin(), tensor.second.end(), [](const auto & a, const auto & b) {
                return a.first > b.first || (a.first == b.first && a.second < b.second);
            });
            std::vector<int32_t> & hot = session.profile_hot[tensor.first];
            hot.reserve(tensor.second.size());
            for (const auto & item : tensor.second) {
                hot.push_back(item.second);
            }
        }
        if (announce) {
            MOE_CACHE_LOG("[moe-cache] loaded %zu expert heat entries from %s\n",
                    session.profile_heat.size(), session.config.profile_path.c_str());
        }
    } catch (...) {
        session.profile_heat.clear();
        session.profile_hot.clear();
        session.profile_generation = 0;
    }
}

static std::mutex g_profile_io_mu;

struct moe_cache_profile_file_lock {
    bool locked = false;
#if defined(_WIN32)
    HANDLE handle = INVALID_HANDLE_VALUE;
#elif defined(__linux__) || defined(__APPLE__) || defined(__FreeBSD__) || defined(__NetBSD__) || defined(__OpenBSD__) || defined(__DragonFly__)
    int fd = -1;
#endif

    explicit moe_cache_profile_file_lock(const std::string & path) {
        const std::string lock_path = path + ".lock";
#if defined(_WIN32)
        handle = CreateFileA(lock_path.c_str(), GENERIC_READ | GENERIC_WRITE,
                FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_ALWAYS,
                FILE_ATTRIBUTE_NORMAL, nullptr);
        if (handle != INVALID_HANDLE_VALUE) {
            OVERLAPPED overlap = {};
            locked = LockFileEx(handle, LOCKFILE_EXCLUSIVE_LOCK, 0,
                    MAXDWORD, MAXDWORD, &overlap) != 0;
        }
#elif defined(__linux__) || defined(__APPLE__) || defined(__FreeBSD__) || defined(__NetBSD__) || defined(__OpenBSD__) || defined(__DragonFly__)
        fd = open(lock_path.c_str(), O_CREAT | O_RDWR, 0600);
        locked = fd >= 0 && flock(fd, LOCK_EX) == 0;
#else
        locked = true;
#endif
    }

    ~moe_cache_profile_file_lock() {
#if defined(_WIN32)
        if (handle != INVALID_HANDLE_VALUE) {
            if (locked) {
                OVERLAPPED overlap = {};
                UnlockFileEx(handle, 0, MAXDWORD, MAXDWORD, &overlap);
            }
            CloseHandle(handle);
        }
#elif defined(__linux__) || defined(__APPLE__) || defined(__FreeBSD__) || defined(__NetBSD__) || defined(__OpenBSD__) || defined(__DragonFly__)
        if (fd >= 0) {
            if (locked) {
                flock(fd, LOCK_UN);
            }
            close(fd);
        }
#endif
    }
};

static void moe_cache_profile_save(moe_cache_session & session) {
    if (session.config.profile_path.empty() || session.observed_heat.empty()) {
        return;
    }
    try {
        std::lock_guard<std::mutex> process_lock(g_profile_io_mu);
        moe_cache_profile_file_lock file_lock(session.config.profile_path);
        if (!file_lock.locked) {
            return;
        }
        moe_cache_session latest;
        latest.config.profile_path = session.config.profile_path;
        moe_cache_profile_load(latest, false);
        auto & merged_heat = latest.profile_heat;
        if (latest.profile_generation == session.profile_generation) {
            for (auto it = merged_heat.begin(); it != merged_heat.end();) {
                it->second /= 2;
                if (it->second == 0) {
                    it = merged_heat.erase(it);
                } else {
                    ++it;
                }
            }
        }
        for (const auto & tensor : session.observed_heat) {
            for (size_t expert = 0; expert < tensor.second.size(); ++expert) {
                const uint32_t observed = tensor.second[expert];
                if (observed == 0 || expert > INT32_MAX) {
                    continue;
                }
                uint32_t & heat = merged_heat[
                    {tensor.first, (int32_t)expert}];
                const uint64_t merged = uint64_t(heat) + observed;
                heat = (uint32_t)std::min<uint64_t>(merged, UINT32_MAX);
            }
        }
        std::vector<std::pair<moe_cache_profile_key, uint32_t>> records(
                merged_heat.begin(), merged_heat.end());
        std::sort(records.begin(), records.end(), [](const auto & a, const auto & b) {
            return a.first.tensor < b.first.tensor ||
                (a.first.tensor == b.first.tensor && a.first.expert < b.first.expert);
        });
        if (records.size() > (1u << 20)) {
            records.resize(1u << 20);
        }
        std::vector<unsigned char> payload;
        payload.reserve(records.size() * 16);
        for (const auto & record : records) {
            moe_cache_profile_put_u64(payload, record.first.tensor);
            moe_cache_profile_put_u32(payload, (uint32_t)record.first.expert);
            moe_cache_profile_put_u32(payload, record.second);
        }
        std::vector<unsigned char> bytes;
        bytes.insert(bytes.end(), {'G','G','M','L','M','H','C','1'});
        moe_cache_profile_put_u32(bytes, 2);
        moe_cache_profile_put_u32(bytes, (uint32_t)records.size());
        moe_cache_profile_put_u64(bytes, latest.profile_generation + 1);
        moe_cache_profile_put_u64(bytes,
                moe_cache_profile_checksum(payload.data(), payload.size()));
        bytes.insert(bytes.end(), payload.begin(), payload.end());

        char suffix[80];
#if defined(_WIN32)
        const long process_id = _getpid();
#elif defined(__linux__) || defined(__APPLE__) || defined(__FreeBSD__) || defined(__NetBSD__) || defined(__OpenBSD__) || defined(__DragonFly__)
        const long process_id = (long)getpid();
#else
        const long process_id = 0;
#endif
        snprintf(suffix, sizeof(suffix), ".tmp-%ld-%p", process_id, (void *)&session);
        const std::string temporary = session.config.profile_path + suffix;
        std::ofstream output(temporary, std::ios::binary | std::ios::trunc);
        if (!output.write((const char *)bytes.data(), bytes.size())) {
            output.close();
            std::remove(temporary.c_str());
            return;
        }
        output.close();
#ifdef _WIN32
        const bool replaced = MoveFileExA(temporary.c_str(),
                session.config.profile_path.c_str(),
                MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != 0;
#else
        const bool replaced = std::rename(
                temporary.c_str(), session.config.profile_path.c_str()) == 0;
#endif
        if (replaced) {
            MOE_CACHE_LOG("[moe-cache] saved %zu expert heat entries to %s\n",
                    records.size(), session.config.profile_path.c_str());
        } else {
            std::remove(temporary.c_str());
        }
    } catch (...) {
        MOE_CACHE_LOG("[moe-cache] could not update expert profile: %s\n",
                session.config.profile_path.c_str());
    }
}

// EXP routing trace (GGML_CUDA_MOE_TRACE=path): one record per looked-up batch, int32 words
// {device, pool, tensor index, layer, n_expert, n, ids[n]}. Tensor indices follow first sight.
// Called under session.mu.
static void moe_cache_trace_locked(const moe_cache_device & device, int pool, const void * tensor,
        int layer, int64_t n_expert, const int32_t * ids, int n) {
    static FILE * out = nullptr;
    static bool tried = false;
    static std::unordered_map<const void *, int32_t> index;
    if (!tried) {
        tried = true;
        const char * path = getenv("GGML_CUDA_MOE_TRACE");
        out = path && *path ? fopen(path, "wb") : nullptr;
    }
    if (!out || n <= 0) {
        return;
    }
    const int32_t id = index.emplace(tensor, (int32_t) index.size()).first->second;
    const int32_t head[6] = {device.physical, pool, id, layer, (int32_t) n_expert, n};
    fwrite(head, sizeof(head), 1, out);
    fwrite(ids, sizeof(int32_t), n, out);
    static uint32_t records = 0;
    if (++records % 4096 == 0) {
        fflush(out); // the server is stopped by a signal
    }
}

static void moe_cache_profile_observe_locked(
        moe_cache_session & session, uint64_t tensor,
        const int32_t * experts, int n_experts, int64_t expert_count) {
    if (tensor == 0 || !experts || n_experts <= 0 || expert_count <= 0 ||
            expert_count > INT32_MAX || session.config.profile_path.empty()) {
        return;
    }
    try {
        std::vector<uint32_t> & heat = session.observed_heat[tensor];
        if (heat.empty()) {
            heat.resize((size_t)expert_count, 0);
        } else if (heat.size() != (size_t)expert_count) {
            return;
        }
        for (int i = 0; i < n_experts; ++i) {
            const int32_t expert = experts[i];
            if (expert >= 0 && expert < expert_count && heat[expert] < UINT32_MAX) {
                heat[expert]++;
            }
        }
    } catch (...) {
        // Profiling must never disable or perturb inference.
    }
}

static const std::vector<int32_t> & moe_cache_profile_hot_experts(
        const moe_cache_session & session, uint64_t tensor) {
    static const std::vector<int32_t> empty;
    const auto found = session.profile_hot.find(tensor);
    return found == session.profile_hot.end() ? empty : found->second;
}

static void moe_cache_profile_advise(
        const void * host_base, size_t expert_size,
        const std::vector<int32_t> & experts, int64_t n_expert) {
#if defined(__linux__)
    const long page_long = sysconf(_SC_PAGESIZE);
    if (!host_base || expert_size == 0 || page_long <= 0) {
        return;
    }
    const uintptr_t page = (uintptr_t)page_long;
    // readahead for the head of the ranking only; the bulk seed reads the rest in order
    for (size_t i = 0; i < std::min<size_t>(experts.size(), 32); i++) {
        const int32_t expert = experts[i];
        if (expert < 0 || expert >= n_expert) {
            continue;
        }
        const uintptr_t first = (uintptr_t)host_base + (size_t)expert * expert_size;
        if (first < (uintptr_t)host_base || expert_size > UINTPTR_MAX - first) {
            continue;
        }
        const uintptr_t begin = first - first % page;
        const uintptr_t end_raw = first + expert_size;
        if (end_raw > UINTPTR_MAX - (page - 1)) {
            continue;
        }
        const uintptr_t end = (end_raw + page - 1) / page * page;
        if (end > begin) {
            (void)madvise((void *)begin, end - begin, MADV_WILLNEED);
        }
    }
#else
    (void)host_base;
    (void)expert_size;
    (void)experts;
    (void)n_expert;
#endif
}

static bool moe_cache_layer_number(const char * name, int & layer) {
    const char * marker = strstr(name, "blk.");
    if (!marker) {
        return false;
    }

    const char * first = marker + 4;
    char * end = nullptr;
    errno = 0;
    const long parsed = strtol(first, &end, 10);
    if (errno != 0 || end == first || parsed < 0 || parsed > INT_MAX) {
        return false;
    }
    if (*end != '.' && *end != '\0') {
        return false;
    }
    layer = (int)parsed;
    return true;
}

static bool moe_cache_tensor_name_supported(const char * name) {
    return strstr(name, "_exps") || strstr(name, "_chexps");
}

static bool moe_cache_type_supported(ggml_type type) {
    if (ggml_type_is_exl3(type)) return true;
    switch (type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q2_0_G128:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q8_0_G128:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
            return true;
        default:
            return false;
    }
}

static void moe_cache_lru_remove(moe_cache_pool & pool, int index) {
    moe_cache_slot & slot = pool.slots[index];
    if (slot.prev >= 0) {
        pool.slots[slot.prev].next = slot.next;
    } else {
        pool.lru_head = slot.next;
    }
    if (slot.next >= 0) {
        pool.slots[slot.next].prev = slot.prev;
    } else {
        pool.lru_tail = slot.prev;
    }
    slot.prev = -1;
    slot.next = -1;
}

static void moe_cache_lru_push_back(moe_cache_pool & pool, int index) {
    moe_cache_slot & slot = pool.slots[index];
    slot.prev = pool.lru_tail;
    slot.next = -1;
    if (pool.lru_tail >= 0) {
        pool.slots[pool.lru_tail].next = index;
    } else {
        pool.lru_head = index;
    }
    pool.lru_tail = index;
}

static void moe_cache_lru_push_front(moe_cache_pool & pool, int index) {
    moe_cache_slot & slot = pool.slots[index];
    slot.prev = -1;
    slot.next = pool.lru_head;
    if (pool.lru_head >= 0) {
        pool.slots[pool.lru_head].prev = index;
    } else {
        pool.lru_tail = index;
    }
    pool.lru_head = index;
}

static void moe_cache_map_erase(moe_cache_pool & pool, int index) {
    moe_cache_slot & slot = pool.slots[index];
    auto it = pool.map.find(slot.key);
    if (it != pool.map.end() && it->second == index) {
        pool.map.erase(it);
    }
}

static void moe_cache_slot_reset(moe_cache_pool & pool, int index, bool add_to_free) {
    moe_cache_slot & slot = pool.slots[index];
    if (slot.state == moe_cache_slot_state::valid) {
        moe_cache_lru_remove(pool, index);
    }
    moe_cache_map_erase(pool, index);
    slot.key = {};
    slot.generation++;
    slot.readers = 0;
    slot.freq = 0;
    slot.saving = false;
    slot.saved = false;
    slot.swap_path = -1;
    slot.wait_event = nullptr;
    slot.state = moe_cache_slot_state::free;
    slot.prev = -1;
    slot.next = -1;
    if (add_to_free) {
        pool.free_slots.push_back(index);
    }
}

static bool moe_cache_cuda_ok(
        moe_cache_device & device, cudaError_t error, const char * operation, bool fatal) {
    if (error == cudaSuccess) {
        return true;
    }

    (void)cudaGetLastError();
    if (device.error_logs.fetch_add(1) < 8) {
        MOE_CACHE_LOG("[moe-cache] CUDA%d %s failed: %s\n",
                device.physical, operation, cudaGetErrorString(error));
    }
    if (fatal && error != cudaErrorMemoryAllocation) {
        device.dead.store(true);
    }
    return false;
}

static bool moe_cache_grow_device(
        moe_cache_device & device, void ** pointer, size_t & capacity,
        size_t required, const char * operation) {
    if (capacity >= required) {
        return true;
    }
    if (required > (std::numeric_limits<size_t>::max() - 256) / 2) {
        return false;
    }

    const size_t requested = required * 2 + 256;
    void * fresh = nullptr;
    cudaError_t error = cudaMalloc(&fresh, requested);
    if (error == cudaErrorMemoryAllocation && *pointer) {
        (void)cudaGetLastError();
        if (!moe_cache_cuda_ok(
                    device, cudaFree(*pointer), "scratch replacement free", true)) {
            return false;
        }
        moe_cache_budget_allocation(device, capacity, false);
        *pointer = nullptr;
        capacity = 0;
        error = cudaMalloc(&fresh, requested);
    }
    if (!moe_cache_cuda_ok(device, error, operation, false)) {
        return false;
    }
    if (*pointer) {
        const size_t old_capacity = capacity;
        if (!moe_cache_cuda_ok(
                    device, cudaFree(*pointer), "scratch replacement free", true)) {
            cudaFree(fresh);
            return false;
        }
        moe_cache_budget_reallocation(device, old_capacity, requested);
    } else {
        moe_cache_budget_allocation(device, requested, true);
    }
    *pointer = fresh;
    capacity = requested;
    return true;
}

static size_t moe_cache_growth_capacity(size_t capacity, size_t required) {
    if (capacity >= required) {
        return capacity;
    }
    if (required > (std::numeric_limits<size_t>::max() - 256) / 2) {
        return 0;
    }
    return required * 2 + 256;
}

static bool moe_cache_scratch_requirements(
        int64_t n_in, int64_t n_out, moe_cache_scratch & result) {
    constexpr size_t max_rows = moe_cache_node_rows_max;
    if (n_in <= 0 || n_out <= 0 ||
        n_in > INT64_MAX - (MATRIX_ROW_PADDING - 1)) {
        return false;
    }
    const int64_t padded_n_in =
        ((n_in + MATRIX_ROW_PADDING - 1) / MATRIX_ROW_PADDING) * MATRIX_ROW_PADDING;
    if ((uint64_t)n_in > SIZE_MAX / (max_rows * sizeof(float)) ||
        (uint64_t)n_out > SIZE_MAX / (max_rows * sizeof(float)) ||
        (uint64_t)(padded_n_in / QK8_1) >
            SIZE_MAX / (max_rows * sizeof(block_q8_1))) {
        return false;
    }

    const size_t ids_bytes = 4 * max_rows * sizeof(int32_t);
    const size_t act_bytes = max_rows * (size_t)n_in * sizeof(float);
    if (ids_bytes > SIZE_MAX - act_bytes) {
        return false;
    }
    const size_t capacities[] = {
        moe_cache_growth_capacity(0, ids_bytes + act_bytes),
        moe_cache_growth_capacity(
                0, max_rows * (size_t)(padded_n_in / QK8_1) * sizeof(block_q8_1)),
        moe_cache_growth_capacity(0, max_rows * (size_t)n_out * sizeof(float)),
    };
    for (size_t capacity : capacities) {
        if (capacity == 0) {
            return false;
        }
    }
    result = {capacities[0], capacities[1], capacities[2]};
    return true;
}

static size_t moe_cache_scratch_total(
        const moe_cache_scratch & current,
        const moe_cache_scratch * additional = nullptr) {
    const size_t capacities[] = {
        additional ? std::max(current.input, additional->input) : current.input,
        additional ? std::max(current.q8, additional->q8) : current.q8,
        additional ? std::max(current.out, additional->out) : current.out,
    };
    size_t total = 0;
    for (size_t capacity : capacities) {
        if (capacity > SIZE_MAX - total) {
            return SIZE_MAX;
        }
        total += capacity;
    }
    return total;
}

static int moe_cache_query_config(
        int automatic, size_t budget_mib, ggml_moe_cache_config * result) {
    if (!result) {
        return 0;
    }

    moe_cache_config config = moe_cache_read_config();
    if (automatic >= 0) {
        config.enabled = true;
        config.automatic = automatic != 0;
        moe_cache_apply_mode_defaults(config);
        config.min_compute_capability =
            moe_cache_min_compute_capability();
    }
    if (budget_mib > 0) {
        config.budget_mb = budget_mib;
    }
    if (!config.enabled || config.budget_mb > (SIZE_MAX >> 20) ||
        config.reserve_mb > (SIZE_MAX >> 20)) {
        return 0;
    }

    result->budget_bytes = config.budget_mb << 20;
    result->reserve_bytes = config.reserve_mb << 20;
    result->reserve_explicit = config.reserve_explicit;
    result->minimum_slab_bytes = config.minimum_slab_bytes;
    result->min_expert_bytes = config.min_expert_bytes;
    result->min_expert_explicit = config.min_expert_explicit;
    result->max_batch = config.max_batch;
    result->min_compute_capability = config.min_compute_capability;
    result->automatic = config.automatic;
    result->min_devices = config.min_devices;
    result->overlap_cpu_rows = config.overlap_cpu_rows;
    result->expert_parallel = config.expert_parallel;
    result->route_mapped = ggml_moe_tier_enabled();
    result->profile_path = nullptr;
    return 1;
}

static int moe_cache_query_device(
        void * opaque, const ggml_moe_cache_config * config,
        ggml_moe_cache_device_caps * result) {
    if (!opaque || !config || !result || !ggml_moe_cache.owner) {
        return 0;
    }

    ggml_backend_dev_t device = (ggml_backend_dev_t)opaque;
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(device);
    if ((const void *)reg != ggml_moe_cache.owner) {
        return 0;
    }

    int logical = -1;
    const size_t count = ggml_backend_reg_dev_count(reg);
    for (size_t index = 0; index < count; index++) {
        if (ggml_backend_reg_dev_get(reg, index) == device) {
            logical = (int)index;
            break;
        }
    }
    const ggml_cuda_device_info & info = ggml_cuda_info();
    if (logical < 0 || logical >= info.device_count) {
        return 0;
    }

    const auto & cuda_device = info.devices[logical];
    if (cuda_device.cc < config->min_compute_capability) {
        return 0;
    }
    result->logical_device = logical;
    result->physical_device = cuda_device.physical_device;
    result->compute_capability = cuda_device.cc;
    result->min_expert_bytes = config->min_expert_explicit
        ? config->min_expert_bytes
        : moe_cache_default_min_expert_bytes(cuda_device.cc);
    result->recommended_reserve_bytes = ggml_moe_cache_effective_reserve_bytes(
            config->reserve_explicit,
            config->reserve_bytes,
            moe_cache_recommended_reserve_bytes(cuda_device.total_vram));
    return 1;
}

static int moe_cache_query_shape(
        int wtype, int64_t n_in, int64_t n_out, int64_t n_expert,
        size_t expert_size,
        ggml_moe_cache_shape_caps * result) {
    if (!result || n_in <= 0 || n_out <= 0 || n_expert <= 0 ||
        (ggml_type_is_exl3((ggml_type)wtype) && (n_in % 128 || n_out % 128)) ||
        !moe_cache_type_supported((ggml_type)wtype)) {
        return 0;
    }

    const size_t row_size = ggml_row_size((ggml_type)wtype, n_in);
    if (row_size == 0 || (uint64_t)n_out > SIZE_MAX / row_size ||
        expert_size != (size_t)n_out * row_size ||
        expert_size > SIZE_MAX / moe_cache_pool_slots_min) {
        return 0;
    }

    moe_cache_scratch scratch;
    if (!moe_cache_scratch_requirements(n_in, n_out, scratch)) {
        return 0;
    }
    const size_t scratch_bytes = moe_cache_scratch_total(scratch);
    const size_t pool_bytes = expert_size * moe_cache_pool_slots_min;
    if (scratch_bytes == SIZE_MAX || pool_bytes > SIZE_MAX - scratch_bytes) {
        return 0;
    }
    result->scratch_bytes = scratch_bytes;
    result->pool_bytes = pool_bytes;
    result->minimum_bytes = scratch_bytes + pool_bytes;
    return 1;
}

static bool moe_cache_grow_host(
        moe_cache_device & device, void ** pointer, size_t & capacity,
        size_t required, const char * operation) {
    if (capacity >= required) {
        return true;
    }
    if (required > (std::numeric_limits<size_t>::max() - 256) / 2) {
        return false;
    }

    const size_t requested = required * 2 + 256;
    void * fresh = nullptr;
    if (!moe_cache_cuda_ok(device, cudaMallocHost(&fresh, requested), operation, false)) {
        return false;
    }
    if (*pointer) {
        cudaFreeHost(*pointer);
    }
    *pointer = fresh;
    capacity = requested;
    return true;
}

static constexpr int moe_cache_route_batch_max = 32;

struct moe_cache_route_batch {
    int n;
    const void ** entry[moe_cache_route_batch_max];
    const void * value[moe_cache_route_batch_max];
};

// One thread keeps updates in queue order: a later repoint of the same entry wins.
static __global__ void moe_cache_route_apply(const moe_cache_route_batch batch) {
    for (int i = 0; i < batch.n; i++) {
        *batch.entry[i] = batch.value[i];
    }
}

static std::mutex g_route_mu;
// one table per device: under tensor split every device routes the same host
// experts through its own table, which another device cannot read
static std::unordered_map<const void *, ggml_moe_cache_route_table> g_routes[GGML_CUDA_MAX_DEVICES];
static std::atomic<uint64_t> g_route_epoch[GGML_CUDA_MAX_DEVICES];

bool ggml_moe_cache_route_find(const void * host_base, ggml_moe_cache_route_table & route) {
    const int device = ggml_cuda_get_device();
    std::lock_guard<std::mutex> lock(g_route_mu);
    auto found = g_routes[device].find(host_base);
    if (found == g_routes[device].end()) {
        return false;
    }
    route = found->second;
    return true;
}

uint64_t ggml_moe_cache_route_epoch(void) {
    return g_route_epoch[ggml_cuda_get_device()].load(std::memory_order_relaxed);
}

static moe_cache_route * moe_cache_route_get(moe_cache_device & device, const void * host_base) {
    if (device.routes.empty()) {
        return nullptr;
    }
    auto found = device.routes.find(host_base);
    return found == device.routes.end() ? nullptr : found->second.get();
}

static ggml_moe_tier_route * moe_cache_tier_route(moe_cache_device & device, const moe_cache_key & key) {
    const moe_cache_route * route = moe_cache_route_get(device, key.tensor);
    return route ? route->tier : nullptr;
}

// Publish an expert's demand count to the landing gate (0 once it is resident or queued).
static void moe_cache_value_set(moe_cache_device & device, const moe_cache_key & key, uint16_t count) {
    moe_cache_route * route = moe_cache_route_get(device, key.tensor);
    if (route && route->value && key.expert >= 0 && key.expert < route->n_expert) {
        route->value[key.expert] = (uint8_t) std::min<int>(count, moe_cache_value_max);
    }
}

// Point each published route of a layer at its siblings' value tables and landing records.
// Runs when the layer's routes or landing records change, so lookups only copy the entry.
static void moe_cache_route_link_peers_locked(moe_cache_device & device, int layer) {
    if (layer < 0) {
        return;
    }
    auto & published = g_routes[device.physical];
    for (auto & a : device.routes) {
        auto entry = published.find(a.first);
        if (a.second->layer != layer || entry == published.end()) {
            continue;
        }
        // only the plain up/gate/down triple: with grouped banks, equal local ids may be different experts
        ggml_moe_cache_land_peers peers;
        int n = 0;
        // the down matrix maps the up/gate output back: the one sibling of transposed shape
        const void * down = nullptr;
        int n_down = 0;
        for (auto & b : device.routes) {
            auto peer = published.find(b.first);
            if (b.first != a.first && b.second->layer == layer && b.second->n_expert == a.second->n_expert &&
                    peer != published.end()) {
                if (n < 2) {
                    peers.value[n] = peer->second.value;
                    peers.land[n] = peer->second.land;
                }
                n++;
                if (b.second->ne0 == a.second->ne1 && b.second->ne1 == a.second->ne0) {
                    down = b.first;
                    n_down++;
                }
            }
        }
        entry->second.peers = n == 2 ? peers : ggml_moe_cache_land_peers{};
        entry->second.down = n == 2 && n_down == 1 ? down : nullptr;
    }
}

static void moe_cache_route_push_locked(
        moe_cache_device & device, const moe_cache_key & key, const void * value) {
    moe_cache_route * route = moe_cache_route_get(device, key.tensor);
    if (route && key.expert >= 0 && key.expert < route->n_expert) {
        device.route_pending.push_back({route->table + key.expert, value});
        if (route->tier) {
            ggml_moe_tier_set_vram(route->tier, key.expert, value != nullptr);
        }
    }
}

// The table entry of an expert outside VRAM: its device-accessible host bytes,
// or null for a tiered route.
static const void * moe_cache_route_host_entry(const moe_cache_route & route, int64_t expert) {
    return route.tier ? nullptr : route.device_base + (size_t)expert * route.expert_size;
}

static bool moe_cache_route_capturing(const moe_cache_device & device) {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(device.route_stream, &status) != cudaSuccess) {
        (void)cudaGetLastError();
        return true;
    }
    return status != cudaStreamCaptureStatusNone;
}

// Called under session.mu. Apply queued repoints on the routed stream, then mark
// route_event so slot refills wait for every kernel launched before the repoint.
static bool moe_cache_route_flush_locked(moe_cache_device & device) {
    if (device.route_pending.empty() || device.route_flush_deferred) {
        return true;
    }
    if (moe_cache_route_capturing(device)) {
        return false;
    }
    ggml_cuda_set_device(device.logical);
    const size_t n_pending = device.route_pending.size();
    for (size_t begin = 0; begin < n_pending; begin += moe_cache_route_batch_max) {
        moe_cache_route_batch batch;
        batch.n = (int)std::min<size_t>(moe_cache_route_batch_max, n_pending - begin);
        for (int i = 0; i < batch.n; i++) {
            batch.entry[i] = device.route_pending[begin + i].entry;
            batch.value[i] = device.route_pending[begin + i].value;
        }
        moe_cache_route_apply<<<1, 1, 0, device.route_stream>>>(batch);
    }
    cudaError_t error = cudaGetLastError();
    if (error == cudaSuccess) {
        error = cudaEventRecord(device.route_event, device.route_stream);
    }
    if (!moe_cache_cuda_ok(device, error, "route update", false)) {
        return false;
    }
    device.route_pending.clear();
    g_route_epoch[device.physical]++;
    return true;
}

// Points every entry of the route's table at its expert in host memory.
static cudaError_t moe_cache_route_upload_host_table(const moe_cache_route & route) {
    std::vector<const void *> host(route.n_expert);
    for (int64_t expert = 0; expert < route.n_expert; expert++) {
        host[expert] = moe_cache_route_host_entry(route, expert);
        if (route.tier) {
            ggml_moe_tier_set_vram(route.tier, (int32_t)expert, false);
        }
    }
    return cudaMemcpy(route.table, host.data(), host.size() * sizeof(void *), cudaMemcpyHostToDevice);
}

// Repoint every table at host memory synchronously, before the slab is released.
static void moe_cache_route_reset_locked(moe_cache_device & device) {
    device.route_pending.clear();
    if (device.routes.empty()) {
        return;
    }
    ggml_cuda_set_device(device.logical);
    for (auto & entry : device.routes) {
        moe_cache_route & route = *entry.second;
        moe_cache_cuda_ok(device, moe_cache_route_upload_host_table(route), "route reset", false);
        route.pool_index = -1;
    }
}

static void moe_cache_route_free(moe_cache_route & route) {
    if (route.table) {
        cudaFree(route.table);
        route.table = nullptr;
    }
    if (route.log) {
        cudaFreeHost(route.log);
        route.log = nullptr;
    }
    if (route.d_scales) {
        cudaFree(route.d_scales);
        route.d_scales = nullptr;
    }
    if (route.value) {
        cudaFreeHost(route.value);
        route.value = nullptr;
    }
}

static void moe_cache_route_destroy(moe_cache_device & device) {
    if (device.routes.empty() && device.retired_routes.empty() && !device.route_event && !device.tier) {
        return;
    }
    ggml_cuda_set_device(device.logical);
    if (device.route_stream) {
        cudaStreamSynchronize(device.route_stream);
    }
    {
        std::lock_guard<std::mutex> lock(g_route_mu);
        for (auto & entry : device.routes) {
            g_routes[device.physical].erase(entry.first);
        }
    }
    for (auto & entry : device.routes) {
        moe_cache_route_free(*entry.second);
    }
    for (auto & route : device.retired_routes) {
        moe_cache_route_free(*route);
    }
    device.routes.clear();
    device.retired_routes.clear();
    device.route_pending.clear();
    if (device.route_event) {
        cudaEventDestroy(device.route_event);
        device.route_event = nullptr;
    }
    for (cudaEvent_t & event : device.cool_events) {
        if (event) {
            cudaEventDestroy(event);
            event = nullptr;
        }
    }
    // the worker has stopped, so no fill still reads the arena
    ggml_moe_tier_free(device.tier);
    device.tier = nullptr;
    device.route_stream = nullptr;
}

static void moe_cache_seed_topup_locked(moe_cache_session & session, moe_cache_device & device);

// Called when a job leaves the queue or the worker, done or not.
static void moe_cache_job_release(const moe_cache_job & job) {
    if (job.tier) {
        ggml_moe_tier_unpin(job.tier, job.key.expert);
    }
}

// The expert's bytes in the host tensor; a tiered job's source is a RAM copy instead.
static const void * moe_cache_job_host(const moe_cache_job & job) {
    return (const char *)job.key.tensor + (size_t)job.key.expert * job.bytes;
}

// Register fill sources by default under LRU; LFU retains its hot set.
static bool moe_cache_register_fill_mode(bool lfu) {
    static const int mode = [] {
        int64_t value = -1;
        moe_cache_env_i64("GGML_CUDA_MOE_CACHE_REGISTER_FILL", 0, 1, value);
        return int(value);
    }();
    return mode >= 0 ? mode == 1 : !lfu;
}

// wake only the workers whose device got new fills, instead of broadcasting session.cv
// to every worker (which then all contend on session.mu); GGML_CUDA_MOE_DEVICE_CV=0 broadcasts
static bool moe_cache_device_cv() {
    static const bool enabled = moe_cache_fast_path_on("GGML_CUDA_MOE_DEVICE_CV");
    return enabled;
}

static void moe_cache_wake_workers(moe_cache_session & session, bool all = false) {
    if (!moe_cache_device_cv()) {
        session.cv.notify_all();
        return;
    }
    for (auto & device : session.devices) {
        if (device->wake_pending.exchange(false) || all) {
            device->cv.notify_one();
        }
    }
}

// GGML_CUDA_MOE_CACHE_WORKER_CPUS=a,b,... pins the fill worker of logical device i to cpu list[i % n]
static void moe_cache_worker_pin(int logical) {
#if defined(__linux__)
    const char * env = getenv("GGML_CUDA_MOE_CACHE_WORKER_CPUS");
    if (!env || !*env) {
        return;
    }
    std::vector<int> cpus;
    for (const char * p = env; *p;) {
        char * end = nullptr;
        const long c = strtol(p, &end, 10);
        if (end == p) {
            break;
        }
        cpus.push_back((int) c);
        p = *end == ',' ? end + 1 : end;
    }
    if (cpus.empty()) {
        return;
    }
    const int cpu = cpus[logical % cpus.size()];
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    const int rv = pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
    MOE_CACHE_LOG("[moe-cache] fill worker %d pinned to cpu %d%s\n", logical, cpu, rv ? " (failed)" : "");
#else
    GGML_UNUSED(logical);
#endif
}

static void moe_cache_worker(moe_cache_session * session, moe_cache_device * device) {
    moe_cache_worker_pin(device->logical);
#if defined(GGML_USE_HIP)
    // Keep ROCm's pageable sources on a bounded pinned buffer: direct transfers
    // can retain pins across the expert arena and exhaust KFD's host allowance.
    char * stage = nullptr;
    size_t stage_capacity = 0;
#endif
    cudaStream_t stream = nullptr;

    std::vector<moe_cache_job> batch;
    std::vector<char *> destinations;
    for (;;) {
        batch.clear();
        destinations.clear();
        {
            std::unique_lock<std::mutex> lock(session->mu);
            if (device->queue.empty()) {
                moe_cache_seed_topup_locked(*session, *device);
            }
            auto & worker_cv = moe_cache_device_cv() ? device->cv : session->cv;
            worker_cv.wait(lock, [&] {
                return session->stopping || device->dead.load() ||
                    !device->queue.empty();
            });
            if ((session->stopping || device->dead.load()) &&
                device->queue.empty()) {
                break;
            }

            // Take the fills whose slots are already free to overwrite, so one
            // fill waiting on an evaluation does not hold up those behind it.
            const size_t limit = (size_t)session->config.fill_batch;
            size_t i = 0;
            for (size_t scanned = 0; scanned < 4 * limit && i < device->queue.size() &&
                    batch.size() < limit; scanned++) {
                const cudaEvent_t event = device->queue[i].wait_event;
                if (event && cudaEventQuery(event) != cudaSuccess) {
                    (void)cudaGetLastError();
                    i++;
                    continue;
                }
                batch.push_back(device->queue[i]);
                device->queue.erase(device->queue.begin() + i);
            }
            if (batch.empty()) {
                batch.push_back(device->queue.front());
                device->queue.pop_front();
            }
            for (const moe_cache_job & job : batch) {
                device->queued_bytes = job.bytes <= device->queued_bytes
                    ? device->queued_bytes - job.bytes : 0;
                char * destination = nullptr;
                if (job.pool >= 0 && job.pool < (int)device->pools.size()) {
                    const moe_cache_pool & pool = *device->pools[job.pool];
                    if (pool.slab && job.slot >= 0 && job.slot < pool.n_slots) {
                        destination = pool.slab + (size_t)job.slot * pool.expert_size;
                    }
                }
                destinations.push_back(destination);
            }
            device->inflight = batch;
        }

        cudaError_t error = cudaSuccess;
        ggml_cuda_set_device(device->logical);

        if (device->dead.load() || moe_cache_fail(*session, "insert")) {
            error = cudaErrorUnknown;
        }
        if (error == cudaSuccess && !stream) {
            int least_priority = 0;
            int greatest_priority = 0;
            error = cudaDeviceGetStreamPriorityRange(
                    &least_priority, &greatest_priority);
            if (error == cudaSuccess) {
                error = cudaStreamCreateWithPriority(
                        &stream, cudaStreamNonBlocking, least_priority);
            } else {
                (void)cudaGetLastError();
                error = cudaStreamCreateWithFlags(
                        &stream, cudaStreamNonBlocking);
            }
        }
#if !defined(GGML_USE_HIP)
        if (moe_cache_register_fill_mode(session->config.lfu) && error == cudaSuccess) {
            for (const moe_cache_job & job : batch) {
                if (!job.tier) {
                    moe_zc_register_fill_source(job.source, job.bytes);
                }
            }
        }
#endif
        {
            std::unique_lock<std::mutex> fill_lock(
                    session->fill_mu, std::defer_lock);
            if (session->config.serial_fill) {
                fill_lock.lock();
            }
            for (size_t i = 0; i < batch.size() && error == cudaSuccess; i++) {
                const moe_cache_job & job = batch[i];
                char * destination = destinations[i];
                if (!destination) {
                    error = cudaErrorInvalidValue;
                    break;
                }
                if (job.wait_event) {
                    error = cudaStreamWaitEvent(stream, job.wait_event, 0);
                    if (error != cudaSuccess) {
                        break;
                    }
                }
#if defined(GGML_USE_HIP)
                if (stage_capacity < job.bytes) {
                    char * fresh = nullptr;
                    if (cudaMallocHost((void **)&fresh, job.bytes) == cudaSuccess) {
                        if (stage) {
                            cudaFreeHost(stage);
                        }
                        stage = fresh;
                        stage_capacity = job.bytes;
                    } else {
                        (void)cudaGetLastError();
                    }
                }
                if (stage && stage_capacity >= job.bytes) {
                    memcpy(stage, job.source, job.bytes);
                    error = cudaMemcpyAsync(
                            destination, stage, job.bytes, cudaMemcpyHostToDevice, stream);
                    if (error == cudaSuccess) {
                        error = cudaStreamSynchronize(stream);
                    }
                } else {
                    error = cudaMemcpy(destination, job.source, job.bytes, cudaMemcpyHostToDevice);
                }
#else
                // Source invalidation waits until this stream finishes. Registered
                // sources can DMA directly; pageable sources use the runtime's
                // staging, without an additional application bounce buffer.
                error = moe_zc_memcpy_h2d_async(destination, job.source, job.bytes, stream);
#endif
            }
            const cudaError_t sync_error = stream ? cudaStreamSynchronize(stream) : cudaSuccess;
            if (error == cudaSuccess) {
                error = sync_error;
            }
        }

        {
            std::lock_guard<std::mutex> lock(session->mu);
            device->inflight.clear();
            for (size_t i = 0; i < batch.size(); i++) {
                const moe_cache_job & job = batch[i];
                moe_cache_job_release(job);
                if (job.pool < 0 || job.pool >= (int)device->pools.size()) {
                    continue;
                }
                moe_cache_pool & pool = *device->pools[job.pool];
                if (job.slot < 0 || job.slot >= pool.n_slots) {
                    continue;
                }
                moe_cache_slot & slot = pool.slots[job.slot];
                if (slot.state == moe_cache_slot_state::copying &&
                    slot.generation == job.generation && slot.key == job.key) {
                    if (error == cudaSuccess) {
                        slot.state = moe_cache_slot_state::valid;
                        // seeds complete hottest first, so the coldest guess ends at the head
                        if (job.seed) {
                            moe_cache_lru_push_front(pool, job.slot);
                        } else {
                            moe_cache_lru_push_back(pool, job.slot);
                        }
                        device->demand_count.erase(job.key);
                        device->fills++;
                        moe_cache_route_push_locked(*device, job.key, destinations[i]);
                    } else {
                        moe_cache_slot_reset(pool, job.slot, true);
                        device->fill_failures++;
                    }
                }
            }
            session->idle_cv.notify_all();
        }

        if (error != cudaSuccess) {
            moe_cache_cuda_ok(*device, error, "expert fill", true);
            moe_cache_trim_session(*session, device->physical);
        }
    }

    if (stream) {
        cudaStreamSynchronize(stream);
        cudaStreamDestroy(stream);
    }
#if defined(GGML_USE_HIP)
    if (stage) {
        cudaFreeHost(stage);
    }
#endif
}

static bool moe_cache_start_worker(
        moe_cache_session & session, moe_cache_device & device) {
    if (device.worker_started) {
        return true;
    }
    try {
        device.worker = std::thread(moe_cache_worker, &session, &device);
        device.worker_started = true;
        return true;
    } catch (...) {
        device.dead.store(true);
        MOE_CACHE_LOG("[moe-cache] CUDA%d failed to start fill worker\n", device.physical);
        return false;
    }
}

static int moe_cache_find_pool(
        const moe_cache_device & device, size_t expert_size, int wtype) {
    for (int index = 0; index < (int)device.pools.size(); index++) {
        const moe_cache_pool & pool = *device.pools[index];
        if (pool.expert_size == expert_size && pool.wtype == wtype) {
            return index;
        }
    }
    return -1;
}

#if defined(GGML_USE_VMM) && !defined(GGML_USE_HIP)
static size_t moe_cache_lend_size(const moe_cache_device & device);
#endif

static bool moe_cache_free_memory(moe_cache_device & device, size_t * free_memory) {
    size_t total_memory = 0;
    // Use the same physical VRAM accounting as model fitting on HIP, where
    // hipMemGetInfo can overcharge small VMM mappings.
    return moe_cache_cuda_ok(device,
            ggml_cuda_device_memory_info(device.logical, free_memory, &total_memory),
            "memory query", false);
}

static bool moe_cache_prepare_budget(moe_cache_device & device) {
    if (device.budget_ready) {
        return device.budget_limit > 0;
    }
    device.budget_ready = true;

    size_t free_memory = 0;
    if (!moe_cache_free_memory(device, &free_memory)) {
        device.dead.store(true);
        return false;
    }

#if defined(GGML_USE_VMM) && !defined(GGML_USE_HIP)
    device.lend_bytes = moe_cache_lend_size(device);
#endif
    size_t reserve_bytes = 0;
    const size_t available = moe_cache_budget_claim(
            device, free_memory, reserve_bytes);
    device.budget_limit = available;
    if (device.budget_cap_bytes > 0 && device.budget_registered && !device.budget_claimed) {
        device.budget_ready = false;
        return false;
    }

    if (device.budget_cap_bytes > 0) {
        MOE_CACHE_LOG("[moe-cache] CUDA%d capacity: cap=%zu MiB granted=%zu MiB free=%zu MiB reserve=%zu MiB\n",
                device.physical, device.budget_cap_bytes >> 20, available >> 20,
                free_memory >> 20, reserve_bytes >> 20);
    } else {
        MOE_CACHE_LOG("[moe-cache] CUDA%d capacity: policy=free-minus-reserve granted=%zu MiB free=%zu MiB reserve=%zu MiB\n",
                device.physical, available >> 20, free_memory >> 20,
                reserve_bytes >> 20);
    }
    return available > 0;
}

// retired flags the whole owned chunks of a VMM slab that a partial trim already unmapped
static void moe_cache_free_slab(char * slab, size_t vmm_size, const std::vector<bool> & retired = {}) {
#if defined(GGML_USE_VMM) && !defined(GGML_USE_HIP)
    if (vmm_size) {
        cudaDeviceSynchronize();
        // unmap each run of mapped chunks: a range may not span an unmapped hole
        size_t begin = 0;
        for (size_t chunk = 0; chunk < retired.size(); chunk++) {
            if (retired[chunk]) {
                const size_t end = chunk * ggml_cuda_compute_vmm_chunk;
                if (end > begin) cuMemUnmap((CUdeviceptr)slab + begin, end - begin);
                begin = end + ggml_cuda_compute_vmm_chunk;
            }
        }
        if (vmm_size > begin) cuMemUnmap((CUdeviceptr)slab + begin, vmm_size - begin);
        cuMemAddressFree((CUdeviceptr)slab, vmm_size);
        return;
    }
#endif
    GGML_UNUSED(vmm_size);
    GGML_UNUSED(retired);
    cudaFree(slab);
}

#if defined(GGML_USE_VMM) && !defined(GGML_USE_HIP)
// Map owned bytes (rounded down to the VMM granularity) of new memory followed by bytes
// [offset, offset + lend) of the scheduler compute buffer at device.scratch_base, which
// ggml_cuda_compute_vmm_scope allocated as a VMM mapping, so slots past the owned bytes
// alias that buffer. offset is a multiple of ggml_cuda_compute_vmm_chunk and lend is too,
// unless it runs to the end of the buffer: each chunk is a separate allocation, mapped whole.
// The owned bytes are such chunks too, so a partial trim can release some of them.
// Lending cache slots to prefill scratch follows Strata (github.com/Niko1221/Strata, MIT).
static char * moe_cache_map_shared_slab(const moe_cache_device & device, size_t offset, size_t lend,
        size_t & owned, size_t & vmm_size) {
    // Round down: a pool past its budget leaves no room for any node, so every
    // node that plans through moe_cache_begin would bypass the cache.
    const size_t granularity = ggml_cuda_info().devices[device.logical].vmm_granularity;
    owned -= owned % granularity;
    const size_t size = owned + lend;
    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device.physical;
    CUmemAccessDesc access = {};
    access.location = prop.location;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    CUdeviceptr addr = 0;
    if (!owned || cuMemAddressReserve(&addr, size, 0, 0, 0) != CUDA_SUCCESS) {
        (void)cudaGetLastError();
        return nullptr;
    }
    char * shared = lend ? const_cast<char *>(static_cast<const char *>(device.scratch_base)) + offset : nullptr;
    size_t mapped = 0;
    while (mapped < size) {
        const bool own = mapped < owned;
        const size_t len = std::min(ggml_cuda_compute_vmm_chunk, (own ? owned : size) - mapped);
        CUmemGenericAllocationHandle handle;
        const CUresult result = own ? cuMemCreate(&handle, len, &prop, 0) :
            cuMemRetainAllocationHandle(&handle, shared + (mapped - owned));
        if (result != CUDA_SUCCESS) {
            break;
        }
        const bool chunk_mapped = cuMemMap(addr + mapped, len, 0, handle, 0) == CUDA_SUCCESS;
        cuMemRelease(handle);
        if (!chunk_mapped) {
            break;
        }
        mapped += len;
    }
    char * slab = nullptr;
    if (mapped == size && cuMemSetAccess(addr, size, &access, 1) == CUDA_SUCCESS) {
        slab = (char *)addr;
        vmm_size = size;
    } else {
        if (mapped) cuMemUnmap(addr, mapped);
        cuMemAddressFree(addr, size);
    }
    (void)cudaGetLastError();
    return slab;
}

// Bytes of the compute buffer the pools will alias, or 0 when nothing is lent.
static size_t moe_cache_lend_size(const moe_cache_device & device) {
    static const bool enabled = [] {
        const char * env = getenv("GGML_CUDA_MOE_CACHE_LEND_BUDGET");
        return !env || atoi(env) != 0;
    }();
    // only a VMM mapping can be aliased; a cudaMalloc fallback lends nothing
    return enabled && device.pools.empty() ? device.scratch_size : 0;
}
#endif

static bool moe_cache_allocate_pool(
        moe_cache_session & session, moe_cache_device & device,
        moe_cache_shape & shape, size_t budget, size_t lend_offset, size_t lend) {
    if (shape.expert_size == 0 || shape.n_tensors <= 0 || shape.n_entries == 0) {
        return false;
    }
    shape.finished = true;

    size_t slots_by_budget = budget / shape.expert_size;
    size_t slot_count = std::min<size_t>(
            slots_by_budget,
            (size_t)std::min<uint64_t>(shape.n_entries, INT_MAX));
    slot_count = std::min(slot_count,
            ggml_moe_cache_max_pool_slots(shape.wtype, shape.expert_size));
    if (slot_count < moe_cache_pool_slots_min) {
        return false;
    }

    ggml_cuda_set_device(device.logical);
    char * slab = nullptr;
    cudaError_t error = cudaSuccess;
    size_t allocated = slot_count * shape.expert_size;
    size_t vmm_size = 0;
    int first_shared = INT_MAX;
#if defined(GGML_USE_VMM) && !defined(GGML_USE_HIP)
    // The pool also caches in its range of the compute buffer while evaluations leave it unused.
    // A pool that borrows nothing is still mapped in chunks: only a mapped slab can surrender
    // part of itself under allocator pressure, anything else loses the whole device cache.
    if (ggml_cuda_info().devices[device.logical].vmm && !moe_cache_fail(session, "slab")) {
        const bool borrow = lend && device.scratch_base && (uint64_t)slot_count < shape.n_entries;
        slab = moe_cache_map_shared_slab(device, lend_offset, borrow ? lend : 0, allocated, vmm_size);
        const size_t mapped_slots = std::min({vmm_size / shape.expert_size,
                (size_t)std::min<uint64_t>(shape.n_entries, INT_MAX),
                ggml_moe_cache_max_pool_slots(shape.wtype, shape.expert_size)});
        if (slab && mapped_slots < moe_cache_pool_slots_min) {
            // rounding down to the VMM granularity cut the pool below its minimum: allocate it whole
            moe_cache_free_slab(slab, vmm_size);
            slab = nullptr;
            vmm_size = 0;
        } else if (slab) {
            if (borrow) first_shared = (int)(allocated / shape.expert_size);
            slot_count = mapped_slots;
        }
    }
#endif
    while (!slab && slot_count >= moe_cache_pool_slots_min) {
        if (moe_cache_fail(session, "slab")) {
            error = cudaErrorMemoryAllocation;
        } else {
            error = cudaMalloc((void **)&slab, slot_count * shape.expert_size);
        }
        if (error == cudaSuccess) {
            break;
        }
        (void)cudaGetLastError();
        slot_count /= 2;
    }
    if (error != cudaSuccess || !slab || slot_count < moe_cache_pool_slots_min) {
        MOE_CACHE_LOG("[moe-cache] CUDA%d skipped %zu KiB expert pool: allocation failed\n",
                device.physical, shape.expert_size >> 10);
        return false;
    }
    if (!vmm_size) {
        allocated = slot_count * shape.expert_size;
    }
    moe_cache_budget_allocation(device, allocated, true);

    std::unique_ptr<moe_cache_pool> pool(new (std::nothrow) moe_cache_pool());
    if (!pool) {
        moe_cache_free_slab(slab, vmm_size);
        moe_cache_budget_allocation(device, allocated, false);
        return false;
    }
    try {
        pool->expert_size = shape.expert_size;
        pool->wtype = shape.wtype;
        pool->slab = slab;
        pool->n_slots = (int)slot_count;
        pool->covers_all_entries = (uint64_t)std::min<size_t>(slot_count, first_shared) >= shape.n_entries;
        pool->owned_bytes = allocated;
        pool->vmm_size = vmm_size;
        pool->slots.resize(slot_count);
        pool->free_slots.reserve(slot_count);
        pool->map.reserve(slot_count);
        // Shared slots start lent; the next scratch_prepare returns what evaluations leave unused.
        if (vmm_size) {
            // only whole chunks can be trimmed
            pool->retired_chunks.assign(allocated / ggml_cuda_compute_vmm_chunk, false);
        }
        if (first_shared < (int)slot_count) {
            pool->shared_base = device.scratch_base;
            pool->shared_offset = lend_offset;
            pool->first_shared = first_shared;
            pool->lent_end = (int)slot_count;
            for (int index = first_shared; index < (int)slot_count; index++) {
                pool->slots[index].state = moe_cache_slot_state::lent;
            }
        }
        for (int index = std::min<int>((int)slot_count, first_shared) - 1; index >= 0; index--) {
            pool->free_slots.push_back(index);
        }
        device.pools.push_back(std::move(pool));
    } catch (...) {
        moe_cache_free_slab(slab, vmm_size);
        moe_cache_budget_allocation(device, allocated, false);
        return false;
    }

    shape.pool = (int)device.pools.size() - 1;
    device.allocated_bytes += allocated;

    if (!moe_cache_start_worker(session, device)) {
        moe_cache_free_slab(device.pools.back()->slab, vmm_size);
        moe_cache_budget_allocation(device, allocated, false);
        device.pools.back()->slab = nullptr;
        device.pools.pop_back();
        device.allocated_bytes -= allocated;
        shape.pool = -1;
        return false;
    }

    MOE_CACHE_LOG("[moe-cache] CUDA%d pool[%d]: type=%s expert=%zu KiB slots=%zu entries=%llu coverage=%s total=%zu MiB borrowed=%zu MiB\n",
            device.physical, shape.pool, ggml_type_name((ggml_type)shape.wtype),
            shape.expert_size >> 10, slot_count,
            (unsigned long long)shape.n_entries,
            device.pools.back()->covers_all_entries ? "complete" : "partial",
            allocated >> 20, vmm_size ? (vmm_size - allocated) >> 20 : 0);
    bool expected = false;
    if (session.enabled_announced.compare_exchange_strong(expected, true)) {
        MOE_CACHE_LOG("[moe-cache] enabled: first pool allocated on CUDA%d\n", device.physical);
    }

    return true;
}

// True when the bytes are a read-only file mapping (page cache), not pinned host memory.
static bool moe_cache_source_mapped(const void * data, size_t size) {
    return ggml_moe_store_find(data, size, nullptr, 0, nullptr, nullptr);
}

// LRU refills from registered, locked page cache only pay when the mapped experts fit in
// host memory; otherwise the locked pages crowd out the rest and every miss reads the
// drive, so the LFU hot set (which registers nothing) is kept instead, with a wider
// admission margin: every eviction then also costs a drive read to refill. The default
// margin of 4 was measured with 209 GiB of experts over 166 GiB of room; 8 kept stale
// experts too long. Only routed experts are counted: host-resident dense weights share
// the page cache too, so a partial offload errs toward LRU.
static void moe_cache_check_host_fit_locked(moe_cache_session & session) {
    if (!session.host_fit_pending) {
        return;
    }
    session.host_fit_pending = false;
    // expert parallelism censuses each routed tensor on every device
    std::unordered_set<const void *> counted;
    size_t mapped = 0;
    for (const auto & device : session.devices) {
        for (const auto & tensor : device->seen_tensors) {
            if (counted.insert(tensor.first).second && moe_cache_source_mapped(tensor.first, tensor.second.bytes)) {
                mapped += tensor.second.bytes;
            }
        }
    }
    const size_t room = ggml_moe_store_host_room();
    if (mapped <= room) {
        return;
    }
    session.config.lfu = true;
    session.config.admit_after = session.lfu_admit_after;
    session.config.readmit_after = session.lfu_readmit_after;
    if (!session.config.lfu_margin_explicit) {
        session.config.lfu_margin = 4;
    }
    GGML_LOG_WARN("[moe-cache] %zu GiB of mapped experts exceed %zu GiB of host memory: "
            "LFU hot set kept, fill sources unregistered\n", mapped >> 30, room >> 30);
    // announce the policy now in effect
    session.config_announced.store(false);
}

// The RAM tier sizes its slots by the census's expert sizes, and keeps no slots for the experts
// the device's pools can hold (their owned slots).
static void moe_cache_tier_vram_locked(const moe_cache_device & device) {
    if (!device.tier) {
        return;
    }
    std::vector<ggml_moe_tier_shape> shapes;
    for (const moe_cache_shape & shape : device.shapes) {
        shapes.push_back({shape.expert_size, !shape.finished && shape.n_tensors > 0 ? SIZE_MAX : 0});
    }
    for (const auto & pool : device.pools) {
        shapes.push_back({pool->expert_size, (size_t)std::min(pool->n_slots, pool->first_shared)});
    }
    ggml_moe_tier_set_shapes(device.tier, shapes.data(), (int)shapes.size());
}

static void moe_cache_build_pending(
        moe_cache_session & session, moe_cache_device & device) {
    moe_cache_check_host_fit_locked(session);
    if (!moe_cache_prepare_budget(device)) {
        if (!device.budget_ready) {
            return; // capped session still pending, retry on a later build
        }
        for (moe_cache_shape & shape : device.shapes) {
            if (shape.n_tensors > 0) {
                shape.finished = true;
            }
        }
        moe_cache_tier_vram_locked(device);
        return;
    }

    const size_t scratch_reserve =
        moe_cache_scratch_total(device.scratch_reserve);
    const size_t slab_limit =
        scratch_reserve < device.budget_limit
            ? device.budget_limit - scratch_reserve : 0;
    size_t remaining = slab_limit > device.allocated_bytes
        ? slab_limit - device.allocated_bytes : 0;
    if (remaining == 0) {
        for (moe_cache_shape & shape : device.shapes) {
            if (!shape.finished && shape.n_tensors > 0) {
                shape.finished = true;
            }
        }
        moe_cache_tier_vram_locked(device);
        return;
    }

    // Every pool also aliases its weighted share of the compute buffer, so every expert
    // tensor of a layer keeps the same coverage; a routed expert hits only when its up,
    // gate and down are all resident.
    size_t lend = 0;
    size_t lend_offset = 0;
#if defined(GGML_USE_VMM) && !defined(GGML_USE_HIP)
    lend = device.pools.empty() ? device.lend_bytes : 0;
#endif

    std::vector<moe_cache_shape *> pending;
    long double total_weight = 0.0;
    size_t minimum_remaining = 0;
    for (moe_cache_shape & shape : device.shapes) {
        if (!shape.finished && shape.n_tensors > 0) {
            pending.push_back(&shape);
            total_weight +=
                (long double)shape.expert_size * (long double)shape.n_tensors;
            const size_t minimum = shape.expert_size * moe_cache_pool_slots_min;
            minimum_remaining = minimum <= SIZE_MAX - minimum_remaining
                ? minimum_remaining + minimum : SIZE_MAX;
        }
    }
    std::sort(pending.begin(), pending.end(), [](const auto * lhs, const auto * rhs) {
        const long double lhs_weight =
            (long double)lhs->expert_size * (long double)lhs->n_tensors;
        const long double rhs_weight =
            (long double)rhs->expert_size * (long double)rhs->n_tensors;
        return lhs_weight > rhs_weight;
    });

    auto weighted_share = [](size_t available, long double weight, long double total) {
        if (available == 0 || weight <= 0.0 || total <= 0.0) {
            return (size_t)0;
        }
        const long double value = (long double)available * weight / total;
        return value >= (long double)available ? available : (size_t)value;
    };
    // the lent bytes are not owned: every pool's minimum must fit without them
    const bool complete_pools = minimum_remaining <= remaining;
    for (moe_cache_shape * shape : pending) {
        const long double weight =
            (long double)shape->expert_size * (long double)shape->n_tensors;
        const size_t minimum = shape->expert_size * moe_cache_pool_slots_min;
        size_t share = weighted_share(remaining, weight, total_weight);
        if (complete_pools) {
            const size_t extra = remaining - minimum_remaining;
            const size_t bonus = weighted_share(extra, weight, total_weight);
            share = minimum + bonus;
        } else if (share < minimum && remaining >= minimum) {
            share = minimum;
        }
        // whole chunks of the compute buffer; the last pool takes the rest
        size_t lend_share = weighted_share(lend, weight, total_weight);
        if (lend_share < lend) {
            lend_share -= lend_share % ggml_cuda_compute_vmm_chunk;
        }
        const size_t before = device.allocated_bytes;
        moe_cache_allocate_pool(session, device, *shape, share, lend_offset, lend_share);
        lend_offset += lend_share;
        lend -= lend_share;
        const size_t consumed = device.allocated_bytes - before;
        remaining = consumed <= remaining ? remaining - consumed : 0;
        total_weight -= weight;
        if (complete_pools) {
            minimum_remaining -= minimum;
        }
    }
    moe_cache_tier_vram_locked(device);
}

// Adds a tensor to the device's shape census; returns false when it was already counted.
static bool moe_cache_census_tensor(
        moe_cache_device & device, int pool, const void * host_base, size_t tensor_size,
        size_t expert_size, int wtype, int64_t n_expert, uint64_t profile_key) {
    if (device.seen_tensors.find(host_base) != device.seen_tensors.end()) {
        return false;
    }
    moe_cache_shape * shape = nullptr;
    for (moe_cache_shape & candidate : device.shapes) {
        if (candidate.expert_size == expert_size && candidate.wtype == wtype) {
            shape = &candidate;
            break;
        }
    }
    if (!shape) {
        device.shapes.push_back({expert_size, wtype, 0, 0, pool, false});
        shape = &device.shapes.back();
    }
    device.seen_tensors.emplace(
            host_base, moe_cache_seen_tensor{tensor_size, expert_size, wtype, n_expert, profile_key});
    if (shape->n_tensors == 0 && shape->pool < 0) {
        shape->finished = false;
    }
    const uint64_t entries = (uint64_t)n_expert;
    shape->n_entries = entries <= UINT64_MAX - shape->n_entries
        ? shape->n_entries + entries : UINT64_MAX;
    shape->n_tensors++;
    device.visits_since_new_tensor = 0;
    if (pool >= 0) {
        // borrowed slots past first_shared are not permanent capacity
        moe_cache_pool & owner = *device.pools[pool];
        owner.covers_all_entries = (uint64_t)(std::min(owner.n_slots, owner.first_shared) -
                owner.n_stream_stage_slots) >= shape->n_entries;
    }
    return true;
}

static int moe_cache_discover_pool(
        moe_cache_session & session, moe_cache_device & device,
        const void * host_base, size_t tensor_size, size_t expert_size,
        int wtype, int64_t n_expert, uint64_t profile_key) {
    const int pool = moe_cache_find_pool(device, expert_size, wtype);
    if (pool >= 0 && !device.pools[pool]->covers_all_entries) {
        return pool;
    }
    if (pool >= 0 && device.seen_tensors.find(host_base) != device.seen_tensors.end()) {
        return pool;
    }

    if (!moe_cache_census_tensor(device, pool, host_base, tensor_size, expert_size, wtype, n_expert, profile_key) &&
        device.visits_since_new_tensor < SIZE_MAX) {
        device.visits_since_new_tensor++;
    }
    if (pool >= 0) {
        return pool;
    }

    // Warmup only takes the census; pools are built at the first real evaluation.
    if (session.warmup || device.visits_since_new_tensor < device.seen_tensors.size()) {
        return -1;
    }

    moe_cache_build_pending(session, device);
    return moe_cache_find_pool(device, expert_size, wtype);
}

static void moe_cache_log_stats(moe_cache_device & device) {
    size_t used = 0;
    size_t slots = 0;
    for (const auto & pool_ptr : device.pools) {
        const moe_cache_pool & pool = *pool_ptr;
        const size_t lent = (size_t)std::count_if(pool.slots.begin(), pool.slots.end(),
                [](const moe_cache_slot & slot) { return slot.state == moe_cache_slot_state::lent; });
        slots += pool.n_slots - lent;
        used += pool.n_slots - lent - pool.free_slots.size();
    }
    const long long total = device.hits + device.misses;
    MOE_CACHE_LOG("[moe-cache] CUDA%d hits=%lld/%lld (%.1f%%) used=%zu/%zu enqueued=%lld filled=%lld fill-fail=%lld evictions=%lld skips=%lld admission=%lld queue=%zu jobs/%zu MiB dispatch-fail=%lld collect-fail=%lld act-dedup=%lld cpu-overlap=%lld fusion=%lld/%lld pairs=%lld/%lld/%lld/%lld fusion-attempts=%lld fusion-nodes=%lld full-fusion=%lld/%lld down-mmv-dedicated=%lld bypass=%lld\n",
            device.physical, device.hits, total,
            total ? 100.0 * (double)device.hits / (double)total : 0.0,
            used, slots, device.inserts, device.fills, device.fill_failures,
            device.evictions, device.insert_skips,
            device.admission_skips, device.queue.size(), device.queued_bytes >> 20,
            device.dispatch_failures, device.collect_failures,
            device.activation_dedup, device.overlap_rows,
            device.fused_rows, device.fused_candidates,
            device.pair_both, device.pair_up_only,
            device.pair_gate_only, device.pair_neither,
            device.fused_attempts,
            device.fused_nodes,
            device.full_fused_rows, device.full_fused_nodes,
            device.dedicated_down_mmv_dispatches,
            device.contention_bypasses);
    int current = 0;
    size_t free_bytes = 0;
    if (cudaGetDevice(&current) == cudaSuccess && moe_cache_free_memory(device, &free_bytes)) {
        MOE_CACHE_LOG("[moe-cache] CUDA%d device free=%zu MiB cache=%zu MiB\n",
                device.physical, free_bytes >> 20, device.allocated_bytes >> 20);
        cudaSetDevice(current);
    }
    if (device.scratch_lends) {
        MOE_CACHE_LOG("[moe-cache] CUDA%d scratch lends=%lld slots=%lld reclaims=%lld\n",
                device.physical, device.scratch_lends, device.scratch_lent_slots, device.scratch_reclaims);
    }
    if (device.stream_stage_experts) {
        MOE_CACHE_LOG("[moe-cache] CUDA%d stream-stage-experts=%lld\n", device.physical, device.stream_stage_experts);
    }
    if (device.route_rows) {
        MOE_CACHE_LOG("[moe-cache] CUDA%d device-routed tensors=%zu rows=%lld landed=%lld land-dups=%lld land-gated=%lld land-promoted=%lld reserve=%.1f floor=%.2f fetched=%lld fetch-hits=%lld land-short=%lld evict-steps=%lld victim-freq=%.2f\n",
                device.physical, device.routes.size(), device.route_rows, device.landed, device.land_dups, device.land_gated, device.land_promoted,
                device.land_want_n ? (double) device.land_want_sum / device.land_want_n : 0.0,
                device.floor_n ? (double) device.floor_sum / device.floor_n : 0.0, device.fetched, device.fetch_hits, device.land_short,
                device.evict_steps, device.evictions ? (double) device.victim_freq_sum / device.evictions : 0.0);
        if (device.tier_frozen >= 0) {
            MOE_CACHE_LOG("[moe-cache] CUDA%d tier-save %s (frozen %d%%) cand=%lld inflight=%lld nodonor=%lld donor-notram=%lld donor-refused=%lld donor-landed=%lld evict-saved=%lld of %lld\n",
                    device.physical, device.tier_saving ? "on" : "off", device.tier_frozen, device.save_cand, device.save_inflight,
                    device.save_nodonor, device.donor_notram, device.donor_refused, device.donor_landed, device.evict_saved, device.evictions);
        }
        MOE_CACHE_LOG("[moe-cache] CUDA%d device-census pairs=%lld miss-pairs=%lld (hit %.1f%%) staged=%lld unstaged=%lld scratch=%lld landed-lookups=%lld\n",
                device.physical, device.census_pairs, device.census_miss_pairs,
                device.census_pairs ? 100.0 * (1.0 - (double) device.census_miss_pairs / device.census_pairs) : 0.0,
                device.census_staged, device.census_unstaged, device.census_scratch, device.landed_lookups);
        const auto & h = device.host;
        const double ne = (double) std::max(h.n_enter, 1LL), nd = (double) std::max(h.n_drain, 1LL);
        MOE_CACHE_LOG("[moe-cache] CUDA%d host-us/eval (window) enters=%lld enter-wait=%.1f enter=%.1f commit=%.1f (sync %.1f refill %.1f evicts %.1f) victims=%.1f (walked %.1f/call, %.1f us) drains=%lld leave-wait=%.1f drain=%.1f (profile %.1f seed %.1f lookup %.1f tail %.1f save %.1f) idle-at-start=%.1f%% busy-at-end=%.1f%%\n",
                device.physical, h.n_enter, h.enter_wait_us / ne, h.enter_us / ne, h.commit_us / ne,
                h.commit_sync_us / ne, h.commit_refill_us / ne, h.commit_evicts / ne,
                h.victim_calls / ne, (double) h.victim_walked / std::max(h.victim_calls, 1LL), h.victim_us / ne, h.n_drain, h.leave_wait_us / nd, h.drain_us / nd, h.drain_profile_us / nd,
                h.drain_seed_us / nd, h.drain_lookup_us / nd, h.drain_tail_us / nd, h.drain_save_us / nd,
                100.0 * h.drain_idle_start / nd, 100.0 * h.drain_busy_end / nd);
        device.host = {};
    }
    if (device.regret) {
        // per margin bin: swaps, then lander hits / victim misses within 4/16/64/256 evaluations
        static const char * const path_name[moe_cache_swap_paths] = {"land", "fill", "none"};
        static const char * const bin_name[moe_cache_regret_bins] = {"<0", "0", "1", "2", "3", "4-7", "8+", "pend"};
        const moe_cache_regret & regret = *device.regret;
        for (int p = 0; p < moe_cache_swap_paths; p++) {
            std::string line;
            for (int b = 0; b < moe_cache_regret_bins; b++) {
                const long long * pay = regret.pay[p][b];
                const long long * miss = regret.miss[p][b];
                if (!regret.swaps[p][b] && !miss[moe_cache_regret_horizons - 1]) {
                    continue;
                }
                char buf[256];
                snprintf(buf, sizeof(buf), " m%s n=%lld pay=%lld/%lld/%lld/%lld miss=%lld/%lld/%lld/%lld",
                        bin_name[b], regret.swaps[p][b], pay[0], pay[1], pay[2], pay[3], miss[0], miss[1], miss[2], miss[3]);
                line += buf;
            }
            if (!line.empty()) {
                MOE_CACHE_LOG("[moe-cache] CUDA%d regret %s evals=%llu ghosts=%zu%s\n", device.physical, path_name[p],
                        (unsigned long long) regret.clock, regret.ghosts.size(), line.c_str());
            }
        }
    }
    ggml_moe_tier_log_stats(device.tier, device.physical);
}

static void moe_cache_log_configuration(moe_cache_session & session) {
    bool expected = false;
    if (!session.config_announced.compare_exchange_strong(expected, true)) {
        return;
    }

    const std::string budget = session.config.budget_mb > 0
        ? std::to_string(session.config.budget_mb) + " MiB cap"
        : "free-minus-reserve";
    const std::string overlap_cpu_rows = session.config.overlap_cpu_rows < 0
        ? "auto" : std::to_string(session.config.overlap_cpu_rows);
    const std::string replace = session.config.lfu
        ? "lfu-x" + std::to_string(session.config.lfu_window) +
            (session.config.lfu_margin > 1 ? "-margin" + std::to_string(session.config.lfu_margin) : "")
        : std::to_string(session.config.readmit_after) + "-replace";
    const std::string admission = session.config.admit_after_explicit
        ? std::to_string(session.config.admit_after) + "-fixed/" + replace
        : "1-complete/" + std::to_string(session.config.admit_after) + "-partial/" + replace;
    MOE_CACHE_LOG("[moe-cache] configured: mode=%s devices=%zu budget=%s reserve=%zu MiB min-slab=%zu MiB min-expert=%zu KiB max-batch=%d inserts=%d admit=%s cpu-overlap=%s fills=%s expert-parallel=%d down-mmv=%s\n",
            session.config.automatic ? "auto" : "on",
            session.devices.size(), budget.c_str(),
            session.config.reserve_mb,
            session.config.minimum_slab_bytes >> 20,
            session.config.min_expert_bytes >> 10,
            session.config.max_batch,
            session.config.inserts_per_plan,
            admission.c_str(),
            overlap_cpu_rows.c_str(),
            session.config.serial_fill ? "serial" : "parallel",
            session.config.expert_parallel,
            session.config.dedicated_down_mmv < 0 ? "auto" :
            session.config.dedicated_down_mmv ? "dedicated" : "generic");
}

static void * moe_cache_session_create(
        void * const * backends, int n_backends,
        const ggml_moe_cache_config * supplied_config) {
    try {
        moe_cache_config config = moe_cache_read_config();
        if (supplied_config) {
            constexpr size_t MiB = 1024 * 1024;
            if (supplied_config->budget_bytes % MiB != 0 ||
                supplied_config->reserve_bytes % MiB != 0 ||
                supplied_config->minimum_slab_bytes % MiB != 0 ||
                supplied_config->min_expert_bytes == 0 ||
                supplied_config->min_expert_explicit < 0 ||
                supplied_config->min_expert_explicit > 1 ||
                supplied_config->reserve_explicit < 0 ||
                supplied_config->reserve_explicit > 1 ||
                supplied_config->max_batch < 1 ||
                supplied_config->max_batch > moe_cache_batch_max ||
                supplied_config->automatic < 0 ||
                supplied_config->automatic > 1 ||
                supplied_config->min_devices < 1 ||
                supplied_config->min_compute_capability < 0 ||
                supplied_config->min_compute_capability > 999 ||
                supplied_config->overlap_cpu_rows < -1 ||
                supplied_config->overlap_cpu_rows > 8 ||
                supplied_config->expert_parallel < -1 ||
                supplied_config->expert_parallel > moe_cache_expert_parallel_max ||
                supplied_config->max_devices < 0) {
                return nullptr;
            }
            config.enabled = true;
            config.automatic = supplied_config->automatic != 0;
            config.min_devices = supplied_config->min_devices;
            config.budget_mb = supplied_config->budget_bytes / MiB;
            config.reserve_mb = supplied_config->reserve_bytes / MiB;
            config.reserve_explicit = supplied_config->reserve_explicit;
            config.minimum_slab_bytes = supplied_config->minimum_slab_bytes;
            config.min_expert_bytes = supplied_config->min_expert_bytes;
            config.min_expert_explicit = supplied_config->min_expert_explicit;
            config.max_batch = supplied_config->max_batch;
            config.min_compute_capability = supplied_config->min_compute_capability;
            config.overlap_cpu_rows = supplied_config->overlap_cpu_rows;
            config.expert_parallel = supplied_config->expert_parallel;
            if (supplied_config->max_devices > 0) {
                config.max_devices = std::min(config.max_devices, supplied_config->max_devices);
            }
            config.profile_path = supplied_config->profile_path
                ? supplied_config->profile_path : "";
        }
        if (!config.enabled) {
            return nullptr;
        }

        std::unique_ptr<moe_cache_session> session(new (std::nothrow) moe_cache_session());
        if (!session) {
            return nullptr;
        }
        session->config = std::move(config);

        std::unordered_set<int> seen_devices;
        const ggml_cuda_device_info & info = ggml_cuda_info();
        const ggml_backend_dev_t preferred = supplied_config ? supplied_config->preferred_device : nullptr;
        int preferred_logical = -1;
        const auto add_backend = [&](ggml_backend_t backend) {
            if (!backend || !ggml_backend_is_cuda(backend)) {
                return;
            }
            ggml_backend_cuda_context * context =
                (ggml_backend_cuda_context *)backend->context;
            const int logical = context->device;
            if (logical < 0 || logical >= info.device_count) {
                return;
            }
            const int physical = info.devices[logical].physical_device;
            if (!seen_devices.insert(physical).second) {
                return;
            }

            ggml_cuda_set_device(logical);
            const int capability = info.devices[logical].cc;
            if (capability < session->config.min_compute_capability) {
                MOE_CACHE_LOG("[moe-cache] CUDA%d skipped: compute capability %d is below %d\n",
                        physical, capability,
                        session->config.min_compute_capability);
                return;
            }

            session->devices.emplace_back(new moe_cache_device(logical, physical));
            session->devices.back()->automatic_reserve_bytes =
                moe_cache_recommended_reserve_bytes(info.devices[logical].total_vram);
            if (preferred && ggml_backend_get_device(backend) == preferred) {
                preferred_logical = logical;
            }
        };
        for (int index = 0; index < n_backends; index++) {
            ggml_backend_t backend = (ggml_backend_t)backends[index];
            if (ggml_backend_is_meta(backend)) {
                const size_t n_simple = ggml_backend_meta_n_backends(backend);
                for (size_t i = 0; i < n_simple; ++i) {
                    add_backend(ggml_backend_meta_simple_backend(backend, i));
                }
            } else {
                add_backend(backend);
            }
        }
        if ((int) session->devices.size() > session->config.max_devices) {
            // Keep the preferred device, then those with the most free memory beyond their
            // reserve, in scheduler order; one that cannot report its free memory sorts last.
            std::vector<size_t> free_memory(session->devices.size(), 0);
            std::vector<int> order(session->devices.size());
            for (size_t index = 0; index < order.size(); ++index) {
                moe_cache_device & device = *session->devices[index];
                const size_t reserve_bytes = ggml_moe_cache_effective_reserve_bytes(
                        session->config.reserve_explicit,
                        session->config.reserve_mb << 20,
                        device.automatic_reserve_bytes);
                size_t free_bytes = 0;
                if (moe_cache_free_memory(device, &free_bytes) &&
                    free_bytes > reserve_bytes) {
                    free_memory[index] = free_bytes - reserve_bytes;
                }
                if (device.logical == preferred_logical) {
                    free_memory[index] = SIZE_MAX;
                }
                order[index] = (int) index;
            }
            std::stable_sort(order.begin(), order.end(),
                    [&](int a, int b) { return free_memory[a] > free_memory[b]; });
            order.resize(session->config.max_devices);
            std::sort(order.begin(), order.end());
            std::vector<std::unique_ptr<moe_cache_device>> kept;
            for (int index : order) {
                kept.push_back(std::move(session->devices[index]));
            }
            session->devices = std::move(kept);
        }
        size_t default_min_expert_bytes = 0;
        int minimum_capability = INT_MAX;
        for (const auto & device_ptr : session->devices) {
            const int capability = info.devices[device_ptr->logical].cc;
            default_min_expert_bytes = std::max(
                    default_min_expert_bytes,
                    moe_cache_default_min_expert_bytes(capability));
            minimum_capability = std::min(minimum_capability, capability);
        }

        if ((int) session->devices.size() < session->config.min_devices) {
            return nullptr;
        }
        if (!session->config.reserve_explicit) {
            size_t reserve_bytes = 0;
            for (const auto & device_ptr : session->devices) {
                reserve_bytes = std::max(reserve_bytes,
                        device_ptr->automatic_reserve_bytes);
            }
            // Configuration logging reports the largest automatic reserve;
            // budget registration retains each device's own value.
            session->config.reserve_mb = reserve_bytes >> 20;
        }
        if (!session->config.min_expert_explicit) {
            session->config.min_expert_bytes = default_min_expert_bytes;
        }
        if (!session->config.serial_fill_explicit) {
            session->config.serial_fill =
                session->devices.size() < 2 || minimum_capability < moe_cache_cc_ampere;
        }
        // Expert fanout measured a loss on two and three devices, a gain from four.
        if (session->config.expert_parallel < 0) {
            session->config.expert_parallel = session->devices.size() >= 4
                ? (int)std::min<size_t>(moe_cache_expert_parallel_max, session->devices.size()) : 0;
        }
        // Registered fill sources make a fill a direct DMA, cheap enough that LRU with
        // immediate admission and readmission beats the LFU hot-set policy.
        bool lru_fill = false;
#if defined(__linux__) && !defined(GGML_USE_HIP)
        lru_fill = !session->config.lfu_explicit && !session->config.admit_after_explicit &&
            !session->config.readmit_after_explicit;
#endif
        if (session->config.expert_parallel > 0) {
            // Expert-parallel verification probes more routed rows per node and
            // consumes complete up/gate/down bundles. Admit enough rows to warm a
            // bundle promptly, then require sustained demand before displacing a
            // resident bundle. Serial cache policy keeps its established defaults.
            if (!session->config.inserts_per_plan_explicit) {
                session->config.inserts_per_plan = 16;
            }
            if (!session->config.readmit_after_explicit) {
                session->config.readmit_after = 40;
            }
        }
        if (lru_fill) {
            session->lfu_admit_after = session->config.admit_after;
            session->lfu_readmit_after = session->config.readmit_after;
            session->host_fit_pending = true;
            session->config.lfu = false;
            session->config.admit_after = 1;
            session->config.readmit_after = 1;
        }
        if (!moe_cache_budget_register(*session)) {
            return nullptr;
        }
        moe_cache_profile_load(*session);

        moe_cache_session * result = session.get();
        try {
            std::lock_guard<std::mutex> lock(g_registry_mu);
            g_sessions.insert(result);
            g_session_count.fetch_add(1, std::memory_order_release);
        } catch (...) {
            for (const auto & device_ptr : session->devices) {
                moe_cache_budget_unregister(*device_ptr);
            }
            throw;
        }
        session.release();
        return result;
    } catch (...) {
        MOE_CACHE_LOG("[moe-cache] failed to create cache session\n");
        return nullptr;
    }
}

static void moe_cache_cancel_queue_locked(
        moe_cache_device & device, const void * base, size_t size, bool all) {
    for (auto it = device.queue.begin(); it != device.queue.end();) {
        if (all || moe_cache_ranges_overlap(moe_cache_job_host(*it), it->bytes, base, size)) {
            device.queued_bytes = it->bytes <= device.queued_bytes
                ? device.queued_bytes - it->bytes : 0;
            moe_cache_job_release(*it);
            if (it->pool >= 0 && it->pool < (int)device.pools.size()) {
                moe_cache_pool & pool = *device.pools[it->pool];
                if (it->slot >= 0 && it->slot < pool.n_slots) {
                    moe_cache_slot & slot = pool.slots[it->slot];
                    if (slot.state == moe_cache_slot_state::copying &&
                        slot.generation == it->generation && slot.key == it->key) {
                        moe_cache_slot_reset(pool, it->slot, true);
                    }
                }
            }
            it = device.queue.erase(it);
        } else {
            ++it;
        }
    }
    device.seeds.erase(std::remove_if(device.seeds.begin(), device.seeds.end(),
            [&](const moe_cache_seed & seed) {
                if (all || seed.pool >= (int)device.pools.size()) {
                    return true;
                }
                const size_t expert_size = device.pools[seed.pool]->expert_size;
                return moe_cache_ranges_overlap((const char *)seed.key.tensor +
                        (size_t)seed.key.expert * expert_size, expert_size, base, size);
            }), device.seeds.end());
}

static void moe_cache_free_device(moe_cache_device & device) {
    ggml_cuda_set_device(device.logical);
    if (device.compute_stream) {
        cudaStreamSynchronize(device.compute_stream);
    }
    for (auto & pool_ptr : device.pools) {
        if (pool_ptr->land) {
            cudaFreeHost(pool_ptr->land);
            pool_ptr->land = nullptr;
        }
        if (pool_ptr->slab) {
            moe_cache_free_slab(pool_ptr->slab, pool_ptr->vmm_size, pool_ptr->retired_chunks);
            moe_cache_budget_allocation(device, moe_cache_pool_owned_live(*pool_ptr), false);
            pool_ptr->slab = nullptr;
        }
    }
    if (device.d_input) {
        cudaFree(device.d_input);
        moe_cache_budget_allocation(device, device.d_input_cap, false);
        device.d_input = nullptr;
    }
    if (device.d_act_q8) {
        cudaFree(device.d_act_q8);
        moe_cache_budget_allocation(device, device.act_q8_cap, false);
        device.d_act_q8 = nullptr;
    }
    if (device.d_out) {
        cudaFree(device.d_out);
        moe_cache_budget_allocation(device, device.d_out_cap, false);
        device.d_out = nullptr;
    }
    if (device.h_input) {
        cudaFreeHost(device.h_input);
        device.h_input = nullptr;
    }
    if (device.h_out) {
        cudaFreeHost(device.h_out);
        device.h_out = nullptr;
    }
    if (device.out_event) {
        cudaEventDestroy(device.out_event);
        device.out_event = nullptr;
    }
    for (auto & graph : device.dispatch_graphs) {
        cudaGraphExecDestroy(graph.second.exec);
    }
    device.dispatch_graphs.clear();
    if (device.compute_stream) {
        cudaStreamDestroy(device.compute_stream);
        device.compute_stream = nullptr;
    }
    device.pools.clear();
    device.allocated_bytes = 0;
    device.d_input_cap = 0;
    device.act_q8_cap = 0;
    device.d_out_cap = 0;
    device.h_input_cap = 0;
    device.h_out_cap = 0;
}

static void moe_cache_session_destroy(void * opaque) {
    moe_cache_retire_pending();
    moe_cache_session * session = (moe_cache_session *)opaque;
    if (!session) {
        return;
    }

    {
        std::unique_lock<std::mutex> lock(session->mu);
        session->stopping = true;
        for (auto & device_ptr : session->devices) {
            moe_cache_cancel_queue_locked(*device_ptr, nullptr, 0, true);
        }
        moe_cache_wake_workers(*session, true);
        session->idle_cv.wait(lock, [&] {
            return session->active_scopes == 0 && session->active_nodes == 0;
        });
    }

    for (auto & device_ptr : session->devices) {
        if (device_ptr->worker_started && device_ptr->worker.joinable()) {
            device_ptr->worker.join();
        }
    }
    {
        std::lock_guard<std::mutex> registry_lock(g_registry_mu);
        if (g_sessions.erase(session) > 0) {
            g_session_count.fetch_sub(1, std::memory_order_release);
        }
    }

    for (auto & device_ptr : session->devices) {
        if (device_ptr->nodes > 0 || device_ptr->route_rows > 0 || device_ptr->dispatch_failures > 0 ||
            device_ptr->collect_failures > 0) {
            moe_cache_log_stats(*device_ptr);
        }
    }
    moe_cache_profile_save(*session);

    for (auto & device_ptr : session->devices) {
        std::unique_lock<std::mutex> dispatch_lock(device_ptr->dispatch_mu);
        moe_cache_route_destroy(*device_ptr);
        moe_cache_free_device(*device_ptr);
        moe_cache_budget_unregister(*device_ptr);
    }

    delete session;
}

struct moe_cache_pp_copy_refs {
    uint32_t packed[512]; // destination expert in high16, resident slot in low16
};

static __global__ void moe_cache_pp_gather(
        const uint4 * slab, uint4 * destination, size_t vectors_per_expert,
        moe_cache_pp_copy_refs refs) {
    const uint32_t ref = refs.packed[blockIdx.y];
    const uint4 * src = slab + size_t(ref & 65535u) * vectors_per_expert;
    uint4 * dst = destination + size_t(ref >> 16) * vectors_per_expert;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
            i < vectors_per_expert; i += size_t(gridDim.x) * blockDim.x) dst[i] = src[i];
}

static int moe_cache_prefill_copy(void * opaque, void * backend_opaque,
        const ggml_tensor * source, ggml_tensor * destination, const uint32_t * selected, size_t n_words) {
    if (!opaque) return false;
    auto backend = (ggml_backend_t) backend_opaque;
    if (!backend || !ggml_backend_is_cuda(backend) ||
            !moe_cache_type_supported(source->type) || destination->type != source->type ||
            !source->buffer || !ggml_backend_buffer_is_host(source->buffer) ||
            !ggml_is_contiguous(source) || !ggml_is_contiguous(destination) ||
            !ggml_are_same_shape(source, destination) || source->ne[3] != 1 ||
            source->ne[2] > 512 || source->ne[2] < 1 || !selected ||
            n_words < size_t((source->ne[2] + 31) / 32)) return false;
    auto * ctx = (ggml_backend_cuda_context *) backend->context;
    // Pools contain unmodified host bytes. The scheduler's compute destination
    // also uses canonical bytes, unlike immutable backend-repacked weights.
    const auto buffer = destination->view_src ? destination->view_src->buffer : destination->buffer;
    if (!buffer || buffer->buft != ggml_backend_cuda_buffer_type(ctx->device) ||
            ggml_backend_buffer_get_usage(buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE) return false;
    const size_t expert_size = source->nb[2];
    if (!expert_size || expert_size % sizeof(uint4) || uintptr_t(destination->data) % alignof(uint4)) return false;

    auto & session = *(moe_cache_session *) opaque;
    std::unique_lock<std::mutex> lock(session.mu);
    if (session.stopping || session.dormant || session.active_scopes == 0) return false;
    moe_cache_device * local = moe_cache_device_for(session, ctx->device);
    if (!local || local->dead) return false;
    auto & device = *local;
    // a tiered route's misses come from the RAM tier and the store, not the mapping
    const moe_cache_route * route = device.tier ? moe_cache_route_get(device, source->data) : nullptr;
    if (route && route->expert_size != expert_size) return false; // a slice of the source's bank
    ggml_moe_tier_route * tier_route = route ? route->tier : nullptr;
    const int pool_index = moe_cache_find_pool(device, expert_size, source->type);
    const moe_cache_pool * pool = pool_index >= 0 && device.pools[pool_index]->slab ? device.pools[pool_index].get() : nullptr;
    if (!pool && !tier_route) return false;

    const int n_expert = source->ne[2];
    const auto used = [&](int e) { return (selected[e / 32] >> (e % 32)) & 1u; };
    bool resident[512] = {};
    moe_cache_pp_copy_refs refs = {};
    int hits = 0;
    for (int e = 0; pool && e < n_expert; ++e) {
        if (!used(e)) continue;
        const auto found = pool->map.find({source->data, e});
        if (found != pool->map.end() && pool->slots[found->second].state == moe_cache_slot_state::valid) {
            if (found->second > 65535) return false;
            resident[e] = true;
            refs.packed[hits++] = (uint32_t(e) << 16) | uint32_t(found->second);
        }
    }
    if (!hits && !tier_route) return false;

    ggml_cuda_set_device(ctx->device);
    if (hits) {
        const size_t vectors = expert_size / sizeof(uint4);
        const unsigned blocks = std::min<size_t>(32, (vectors + 255) / 256);
        moe_cache_pp_gather<<<dim3(blocks, hits), 256, 0, ctx->stream()>>>(
            (const uint4 *) pool->slab, (uint4 *) destination->data, vectors, refs);
        CUDA_CHECK(cudaGetLastError());
    }
    if (tier_route) {
        // the gather reads the pool; the tier's reads take long, so drop it first
        if (hits) CUDA_CHECK(cudaStreamSynchronize(ctx->stream()));
        lock.unlock();
        uint32_t want[512 / 32] = {};
        int n_used = 0;
        for (int e = 0; e < n_expert; ++e) {
            n_used += used(e);
            if (used(e) && !resident[e]) want[e / 32] |= 1u << (e % 32);
        }
        // reading ahead pays off once a launch takes most of the experts
        ggml_moe_tier_prefill(tier_route, want, 4*n_used >= 3*n_expert, (char *) destination->data, ctx->stream());
        // what the tier copied is in place; the copy below takes the rest from the mapping
        for (int e = 0; e < n_expert; ++e) {
            if (used(e) && !resident[e]) resident[e] = !((want[e / 32] >> (e % 32)) & 1u);
        }
    }
    for (int e = 0; e < n_expert;) {
        if (!used(e)) { ++e; continue; }
        int end = e + 1;
        while (end < n_expert && used(end) && resident[end] == resident[e]) ++end;
        // Preserve the ordinary copy's 512B pad only at selected-run boundaries.
        // A cache/host transition inside a selected run does not need padding.
        const size_t padding = end < n_expert && !used(end) ? std::min<size_t>(expert_size, 512) : 0;
        const size_t offset = size_t(resident[e] ? end : e) * expert_size;
        const size_t bytes = (resident[e] ? 0 : size_t(end - e) * expert_size) + padding;
        if (bytes) {
            CUDA_CHECK(moe_zc_memcpy_h2d_async((char *) destination->data + offset,
                (const char *) source->data + offset, bytes, ctx->stream()));
        }
        e = end;
    }
    // Keep cached sources valid until the gather finishes. No admission, LRU
    // changes, additional resident allocation, or altered matmul arithmetic.
    CUDA_CHECK(cudaStreamSynchronize(ctx->stream()));
    return true;
}

#if !defined(GGML_USE_HIP)
static int moe_cache_prefetch_supported(void * backend_opaque, const ggml_tensor * source) {
    // GGML_CUDA_MOE_PREFETCH_MAX_MIB lifts the 1 GiB per-tensor lookahead cap
    static const size_t max_bytes = [] {
        int64_t mib = 1024;
        moe_cache_env_i64("GGML_CUDA_MOE_PREFETCH_MAX_MIB", 1, 1024 * 1024, mib);
        return size_t(mib) << 20;
    }();
    auto backend = (ggml_backend_t) backend_opaque;
    // an expert window (a whole-expert view) streams like the full tensor
    if (!backend || !ggml_backend_is_cuda(backend) || !source ||
            (source->view_src && (source->view_offs % source->nb[2] || !ggml_is_contiguous(source->view_src))) ||
            !moe_cache_type_supported(source->type) || !source->buffer ||
            source->buffer->buft != ggml_backend_cuda_host_buffer_type() ||
            ggml_backend_buffer_get_usage(source->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
            (source->flags & GGML_TENSOR_FLAG_INPUT) || !ggml_is_contiguous(source) ||
            source->ne[2] < 1 || source->ne[2] > 512 || source->ne[3] != 1 ||
            source->nb[2] % sizeof(uint4) || ggml_nbytes(source) > max_bytes) return 0;
    auto * ctx = (ggml_backend_cuda_context *) backend->context;
    return !ctx->external_capture;
}

struct moe_cache_prefetch_job {
    moe_cache_session * session;
    const void * source;
    int device;
    cudaStream_t stream = nullptr;
    cudaEvent_t ordered = nullptr; // the device's earlier work, which the copy waits for
    cudaEvent_t done = nullptr;    // the uploads, which the device's next lookahead queues behind
    bool leased = false;
    bool drained = false;
    bool success = false;
};

// a few lookaheads per device: expert-parallel stages stream into every device at once, and
// deeper lookahead keeps a device's link busy across short splits
static constexpr int MOE_CACHE_PREFETCH_SLOTS = 4;
static thread_local moe_cache_prefetch_job * g_prefetch_jobs[GGML_CUDA_MAX_DEVICES][MOE_CACHE_PREFETCH_SLOTS] = {};
static thread_local moe_cache_prefetch_job * g_prefetch_last[GGML_CUDA_MAX_DEVICES] = {};

static bool moe_cache_prefetch_drain(moe_cache_prefetch_job * job) {
    if (job->drained) return job->success;
    ggml_cuda_set_device(job->device);
    const bool ok = cudaStreamSynchronize(job->stream) == cudaSuccess;
    if (!ok) (void) cudaGetLastError();
    if (job->leased) {
        std::lock_guard<std::mutex> lock(job->session->mu);
        auto source = job->session->active_sources.find(job->source);
        GGML_ASSERT(source != job->session->active_sources.end() && source->second.references > 0);
        if (--source->second.references == 0) job->session->active_sources.erase(source);
        job->session->active_nodes--;
        job->session->idle_cv.notify_all();
        job->leased = false;
    }
    job->drained = true;
    job->success = ok;
    return ok;
}

static int moe_cache_prefetch_end(void * opaque) {
    std::unique_ptr<moe_cache_prefetch_job> job((moe_cache_prefetch_job *) opaque);
    if (!job) return 0;
    bool ok = moe_cache_prefetch_drain(job.get());
    ok = (cudaStreamDestroy(job->stream) == cudaSuccess) && ok;
    if (job->ordered) ok = (cudaEventDestroy(job->ordered) == cudaSuccess) && ok;
    if (job->done) ok = (cudaEventDestroy(job->done) == cudaSuccess) && ok;
    if (!ok) (void) cudaGetLastError();
    for (auto & slot : g_prefetch_jobs[job->device]) {
        if (slot == job.get()) slot = nullptr;
    }
    if (g_prefetch_last[job->device] == job.get()) g_prefetch_last[job->device] = nullptr;
    return ok;
}

static void * moe_cache_prefetch_begin(void * opaque, void * backend_opaque,
        const ggml_tensor * source, ggml_tensor * destination,
        const uint32_t * selected, size_t selected_words) {
    if (!opaque || !moe_cache_prefetch_supported(backend_opaque, source) ||
            !destination || !ggml_are_same_layout(source, destination) ||
            !destination->buffer || destination->view_src || !destination->data ||
            uintptr_t(destination->data) % alignof(uint4) ||
            ggml_backend_buffer_get_usage(destination->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE) return nullptr;
    if (selected && selected_words < size_t((source->ne[2] + 31) / 32)) return nullptr;
    const auto used = [&](int e) { return !selected || ((selected[e / 32] >> (e % 32)) & 1u); };
    auto * ctx = (ggml_backend_cuda_context *) ((ggml_backend_t) backend_opaque)->context;
    if (destination->buffer->buft != ggml_backend_cuda_buffer_type(ctx->device)) return nullptr;
    auto * free_slot = std::find(std::begin(g_prefetch_jobs[ctx->device]), std::end(g_prefetch_jobs[ctx->device]), nullptr);
    if (free_slot == std::end(g_prefetch_jobs[ctx->device])) return nullptr;
    ggml_cuda_set_device(ctx->device);
    cudaPointerAttributes attributes = {};
    if (cudaPointerGetAttributes(&attributes, source->data) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    if (attributes.type != cudaMemoryTypeHost) return nullptr;
    auto & session = *(moe_cache_session *) opaque;
    std::unique_ptr<moe_cache_prefetch_job> job(new (std::nothrow)
            moe_cache_prefetch_job{&session, source->data, ctx->device});
    if (!job) return nullptr;
    if (cudaStreamCreateWithFlags(&job->stream, cudaStreamNonBlocking) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    // The destination lifetime begins at the current split, so earlier splits
    // may still have used this allocation: the copy stream waits for them on the
    // device. Current-split compute is submitted after begin returns.
    if (cudaEventCreateWithFlags(&job->ordered, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventRecord(job->ordered, ctx->stream()) != cudaSuccess ||
            cudaStreamWaitEvent(job->stream, job->ordered, 0) != cudaSuccess) {
        (void) cudaGetLastError();
        moe_cache_prefetch_end(job.release());
        return nullptr;
    }
    bool resident[512] = {};
    bool ready = false;
    bool gathered = false;
    {
        std::lock_guard<std::mutex> lock(session.mu);
        moe_cache_device * local = moe_cache_device_for(session, ctx->device);
        if (!session.stopping && !session.dormant && session.active_scopes > 0 && local) {
            try {
                auto & lease = session.active_sources[source->data];
                lease.bytes = std::max(lease.bytes, ggml_nbytes(source));
                lease.references++;
                session.active_nodes++;
                job->leased = true;
                auto & device = *local;
                const int pool_id = moe_cache_find_pool(device, source->nb[2], source->type);
                if (!device.dead && pool_id >= 0 && device.pools[pool_id]->slab) {
                    const auto & pool = *device.pools[pool_id];
                    moe_cache_pp_copy_refs refs = {};
                    int hits = 0;
                    for (int e = 0; e < source->ne[2]; ++e) {
                        if (!used(e)) continue;
                        const auto found = pool.map.find({source->data, e});
                        if (found != pool.map.end() && found->second <= 65535 &&
                                pool.slots[found->second].state == moe_cache_slot_state::valid) {
                            resident[e] = true;
                            refs.packed[hits++] = (uint32_t(e) << 16) | uint32_t(found->second);
                        }
                    }
                    if (hits) {
                        const size_t vectors = source->nb[2] / sizeof(uint4);
                        const unsigned blocks = std::min<size_t>(32, (vectors + 255) / 256);
                        moe_cache_pp_gather<<<dim3(blocks, hits), 256, 0, job->stream>>>(
                                (const uint4 *) pool.slab, (uint4 *) destination->data, vectors, refs);
                        ready = cudaGetLastError() == cudaSuccess;
                        gathered = true;
                    } else ready = true;
                } else ready = true;
            } catch (const std::bad_alloc &) {
                ready = false;
            }
        }
        // Finish resident reads while the pool is protected. The long host DMA
        // below needs only the source lease; allocator trim can free the pool
        // during current-split compute without waiting on our dispatch lock.
        if (gathered) ready = (cudaStreamSynchronize(job->stream) == cudaSuccess) && ready;
    }
    // uploads share the device's link: finish the earlier lookahead first, it is consumed first
    moe_cache_prefetch_job * last = g_prefetch_last[job->device];
    if (ready && last && !last->drained) {
        ready = cudaStreamWaitEvent(job->stream, last->done, 0) == cudaSuccess;
    }
    for (int e = 0; ready && e < source->ne[2];) {
        if (!used(e)) { ++e; continue; }
        int end = e + 1;
        while (end < source->ne[2] && used(end) && resident[end] == resident[e]) ++end;
        const size_t padding = end < source->ne[2] && !used(end) ? std::min<size_t>(source->nb[2], 512) : 0;
        const size_t offset = size_t(resident[e] ? end : e) * source->nb[2];
        const size_t bytes = (resident[e] ? 0 : size_t(end - e) * source->nb[2]) + padding;
        if (bytes) {
            ready = moe_zc_memcpy_h2d_async((char *) destination->data + offset,
                    (const char *) source->data + offset, bytes, job->stream) == cudaSuccess;
        }
        e = end;
    }
    ready = ready && cudaEventCreateWithFlags(&job->done, cudaEventDisableTiming) == cudaSuccess &&
            cudaEventRecord(job->done, job->stream) == cudaSuccess;
    if (!ready) {
        (void) cudaGetLastError();
        moe_cache_prefetch_end(job.release());
        return nullptr;
    }
    *free_slot = job.get();
    g_prefetch_last[job->device] = job.get();
    return job.release();
}
#endif

static int moe_cache_output_supported(void * backend_opaque, const ggml_tensor * source) {
#if defined(GGML_USE_HIP)
    GGML_UNUSED_VARS(backend_opaque, source);
    return 0;
#else
    auto backend = (ggml_backend_t) backend_opaque;
    if (backend && ggml_backend_is_meta(backend)) {
        // tensor parallel: the rows leave through host rows and are uploaded to every device
        for (size_t j = 0; j < ggml_backend_meta_n_backends(backend); ++j) {
            if (!moe_cache_output_supported(ggml_backend_meta_simple_backend(backend, j), source)) return 0;
        }
        return moe_cache_async_output();
    }
    if (!backend || !ggml_backend_is_cuda(backend) || !source ||
            source->op != GGML_OP_MUL_MAT_ID || source->type != GGML_TYPE_F32 ||
            source->view_src || !ggml_is_contiguous(source) || source->ne[0] < 1 ||
            ggml_nrows(source) < 1 || ggml_nrows(source) > 64) return 0;
    const auto * ctx = (ggml_backend_cuda_context *) backend->context;
    const auto & info = ggml_cuda_info();
    if (ctx->external_capture) return 0;
    if (!moe_cache_async_output()) return info.device_count == 1 && info.devices[ctx->device].cc == 860;
    for (int device = 0; device < info.device_count; ++device) {
        if (info.devices[device].cc != 860) return 0;
    }
    return 1;
#endif
}

static moe_cache_scope_frame * moe_cache_output_frame(void * session) {
    if (!session || g_session_suppressed || g_session_stack.empty() ||
            g_session_stack.back().active != session) return nullptr;
    return &g_session_stack.back();
}

static int moe_cache_output_bind(void * session, void * backend_opaque,
        const ggml_tensor * source, ggml_tensor * destination) {
    moe_cache_retire_pending();
    auto * frame = moe_cache_output_frame(session);
    if (!frame) return 0;
    GGML_ASSERT(frame->output.written == 0);
    frame->output = {};
    if (!moe_cache_output_supported(backend_opaque, source) ||
            !source->buffer || !ggml_backend_buffer_is_host(source->buffer) ||
            !destination || destination->view_src || !ggml_are_same_layout(source, destination) ||
            !destination->buffer || ggml_backend_buffer_get_usage(destination->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE) return 0;
    auto backend = (ggml_backend_t) backend_opaque;
    if (ggml_backend_is_meta(backend)) {
        // a mirrored destination only: every device holds all rows, pulled from the mapped host rows
        if (!moe_cache_host_mapped(source->data) || source->nb[1] % sizeof(uint32_t)) return 0;
        for (size_t j = 0; j < ggml_backend_meta_n_backends(backend); ++j) {
            auto * ctx = (ggml_backend_cuda_context *) ggml_backend_meta_simple_backend(backend, j)->context;
            const ggml_tensor * simple = ggml_backend_meta_buffer_simple_tensor(destination, j);
            if (!simple || simple->view_src || !ggml_are_same_layout(source, simple) || !simple->buffer ||
                    simple->buffer->buft != ggml_backend_cuda_buffer_type(ctx->device)) return 0;
        }
        frame->output.source = source;
        frame->output.destination = destination;
        frame->output.device = -1; // no device is local: every hit lands in host rows
        return 1;
    }
    auto * ctx = (ggml_backend_cuda_context *) backend->context;
    if (destination->buffer->buft != ggml_backend_cuda_buffer_type(ctx->device)) return 0;
    frame->output.source = source;
    frame->output.destination = destination;
    frame->output.device = ctx->device;
    return 1;
}

static int moe_cache_output_copy(void * session, void * backend_opaque,
        const ggml_tensor * source, ggml_tensor * destination) {
    auto * frame = moe_cache_output_frame(session);
    // An event handoff stays pending (pins held) until the next retire point.
    moe_cache_node * async = frame && frame->output.source == source && frame->output.destination == destination &&
        frame->output.pending && frame->output.pending->async_out ? frame->output.pending : nullptr;
    if (!async) moe_cache_retire_pending();
    if (!frame) return 0;
    if (frame->output.source != source || frame->output.destination != destination) {
        // Once hits bypass host storage, their matching copy must consume them.
        GGML_ASSERT(frame->output.written == 0);
        return 0;
    }
    const bool failed = frame->output.failed;
    const uint64_t written = frame->output.written;
    frame->output = {};
    if (failed) return -1;
    if (!written && !async) return 0;
    auto backend = (ggml_backend_t) backend_opaque;
    if (ggml_backend_is_meta(backend)) {
        // every row is in mapped host rows (no device is local). The hits join once on the first device's
        // side stream; each device stream waits for that join and pulls all rows, and retirement waits on
        // each pull's own event. The scheduler synchronized the consumer before this copy.
        GGML_ASSERT(!written);
        const size_t n = ggml_backend_meta_n_backends(backend);
        auto * first = (ggml_backend_cuda_context *) ggml_backend_meta_simple_backend(backend, 0)->context;
        ggml_cuda_set_device(first->device); // the side is created on the current device
        auto & join = moe_cache_upload_side_get(first->device);
        if (async->composite) {
            for (const auto & child : async->children) {
                CUDA_CHECK(cudaStreamWaitEvent(join.stream, child->device->out_event, 0));
            }
        } else {
            CUDA_CHECK(cudaStreamWaitEvent(join.stream, async->device->out_event, 0));
        }
        CUDA_CHECK(cudaEventRecord(join.released, join.stream));
        const auto * mapped = (const uint32_t *) moe_cache_host_mapped(source->data);
        const int words = int(ggml_nbytes(source)/sizeof(uint32_t));
        for (size_t j = 0; j < n; ++j) {
            auto * ctx = (ggml_backend_cuda_context *) ggml_backend_meta_simple_backend(backend, j)->context;
            ggml_cuda_set_device(ctx->device);
            cudaStream_t stream = ctx->stream();
            CUDA_CHECK(cudaStreamWaitEvent(stream, join.released, 0));
            moe_cache_input_copy<<<std::min(64, (words + 255)/256), 256, 0, stream>>>(
                    mapped, (uint32_t *) ggml_backend_meta_buffer_simple_tensor(destination, j)->data, words);
            CUDA_CHECK(cudaGetLastError());
            cudaEvent_t done = moe_cache_upload_side_done(moe_cache_upload_side_get(ctx->device), stream);
            if (j == 0) {
                async->async_done = done;
            } else {
                async->async_done_more[async->n_async_done_more++] = done;
            }
        }
        return 1;
    }
    auto * ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(ctx->device);
    // Deferred: upload on a side stream and let the consumer graph wait at the first reader, so
    // the nodes before it (the shared expert) overlap the cached-hit kernels and the upload.
    const bool defer = async && moe_cache_defer_output();
    cudaStream_t stream = ctx->stream();
    moe_cache_upload_side * side = nullptr;
    if (defer) {
        side = &moe_cache_upload_side_get(ctx->device);
        // the consumer stream has released the destination (the scheduler waited for it)
        CUDA_CHECK(cudaEventRecord(side->released, ctx->stream()));
        CUDA_CHECK(cudaStreamWaitEvent(side->stream, side->released, 0));
        stream = side->stream;
    }
    if (async && async->composite) {
        for (const auto & child : async->children) {
            CUDA_CHECK(cudaStreamWaitEvent(stream, child->device->out_event, 0));
        }
        async->async_consumer = stream;
    } else if (async) {
        CUDA_CHECK(cudaStreamWaitEvent(stream, async->device->out_event, 0));
        async->async_consumer = stream;
    }
    const int rows = ggml_nrows(source);
    for (int row = 0; row < rows;) {
        if (written & (UINT64_C(1) << row)) { ++row; continue; }
        int end = row + 1;
        while (end < rows && !(written & (UINT64_C(1) << end))) ++end;
        const size_t offset = size_t(row)*source->nb[1];
        CUDA_CHECK(moe_zc_memcpy_h2d_async((char *) destination->data + offset,
                (const char *) source->data + offset, size_t(end - row)*source->nb[1], stream));
        row = end;
    }
    if (defer) {
        CUDA_CHECK(cudaEventRecord(side->ready, stream));
        async->async_consumer = nullptr;
        async->async_done = moe_cache_upload_side_done(*side);
        ctx->deferred_input = destination;
        ctx->deferred_input_event = side->ready;
    }
    return 1;
}

static void moe_cache_route_snapshot_locked(moe_cache_device & device);
static void moe_cache_land_commit_locked(const moe_cache_session & session, moe_cache_device & device);
static void moe_cache_route_drain_locked(moe_cache_session & session, moe_cache_device & device);
static void moe_cache_seed_plan_locked(const moe_cache_session & session, moe_cache_device & device);

// Called under session.mu before an outermost evaluation outside warmup. An earlier
// graph put every expert tensor in the census, so the pools need not wait for
// another round of visits, and a warm start fills them behind demand.
static void moe_cache_build_eager_locked(moe_cache_session & session, moe_cache_device & device) {
    if (std::any_of(device.shapes.begin(), device.shapes.end(), [](const moe_cache_shape & shape) {
            return !shape.finished && shape.n_tensors > 0; })) {
        moe_cache_build_pending(session, device);
    }
    moe_cache_seed_plan_locked(session, device);
    // A worker already asleep waits on the queue, not the seeds, so top up here.
    if (!device.seeds.empty() && device.queue.empty()) {
        moe_cache_seed_topup_locked(session, device);
    }
    if (!device.queue.empty() && moe_cache_start_worker(session, device)) {
        device.wake_pending.store(true, std::memory_order_relaxed);
        moe_cache_wake_workers(session);
    }
}

static void moe_cache_session_enter(void * opaque) {
    moe_cache_retire_pending();
    if (g_session_suppressed > 0) {
        g_session_suppressed++;
        return;
    }

    moe_cache_session * session = (moe_cache_session *)opaque;
    if (!session || session->dormant.load()) {
        if (g_session_stack.empty()) {
            return;
        }
        try {
            g_session_stack.push_back({session, nullptr, {}});
        } catch (...) {
            g_session_suppressed++;
        }
        return;
    }
    const int64_t t_wait = ggml_time_us();
    std::lock_guard<std::mutex> lock(session->mu);
    const int64_t t_locked = ggml_time_us();
    if (session->dormant.load()) {
        if (g_session_stack.empty()) {
            return;
        }
        try {
            g_session_stack.push_back({session, nullptr, {}});
        } catch (...) {
            g_session_suppressed++;
        }
        return;
    }
    if (session->stopping) {
        if (g_session_stack.empty()) {
            return;
        }
        try {
            g_session_stack.push_back({session, nullptr, {}});
        } catch (...) {
            g_session_suppressed++;
        }
        return;
    }
    try {
        g_session_stack.push_back({session, session, {}});
    } catch (...) {
        g_session_suppressed++;
        return;
    }
    session->active_scopes++;
    if (g_session_stack.size() == 1) {
        for (auto & device : session->devices) {
            if (!device->dead.load()) {
                const int64_t t0 = ggml_time_us();
                moe_cache_route_snapshot_locked(*device);
                moe_cache_land_commit_locked(*session, *device);
                const int64_t t1 = ggml_time_us();
                // Fills finished since the last drain reach this evaluation.
                moe_cache_route_flush_locked(*device);
                g_route_epoch[device->physical]++;
                if (!session->warmup) {
                    moe_cache_build_eager_locked(*session, *device);
                }
                device->host.enter_wait_us += t_locked - t_wait;
                device->host.commit_us += t1 - t0;
                device->host.enter_us += ggml_time_us() - t0;
                device->host.n_enter++;
            }
        }
    }
}

static void moe_cache_session_warmup(void * opaque, int warmup) {
    moe_cache_session * session = (moe_cache_session *)opaque;
    std::lock_guard<std::mutex> lock(session->mu);
    session->warmup = warmup != 0;
}

static void moe_cache_session_leave(void * opaque) {
    moe_cache_retire_pending();
    if (g_session_suppressed > 0) {
        g_session_suppressed--;
        return;
    }
    moe_cache_session * expected = (moe_cache_session *)opaque;
    auto found = std::find_if(
            g_session_stack.rbegin(), g_session_stack.rend(),
            [expected](const moe_cache_scope_frame & frame) {
                return frame.requested == expected;
            });
    if (found == g_session_stack.rend()) {
        return;
    }
    moe_cache_session * active = found->active;
    g_session_stack.erase(std::next(found).base());
    if (active) {
        const int64_t t_wait = ggml_time_us();
        std::lock_guard<std::mutex> lock(active->mu);
        const int64_t t_locked = ggml_time_us();
        // The outermost scope snapshotted the routes at enter; its evaluation
        // is in flight, so this bookkeeping overlaps GPU work.
        if (g_session_stack.empty()) {
            for (auto & device : active->devices) {
                if (!device->dead.load()) {
                    const bool timed = device->route_stream != nullptr;
                    const int64_t t0 = ggml_time_us();
                    device->host.drain_idle_start += timed && cudaStreamQuery(device->route_stream) == cudaSuccess;
                    moe_cache_route_drain_locked(*active, *device);
                    device->host.drain_busy_end += timed && cudaStreamQuery(device->route_stream) != cudaSuccess;
                    device->host.leave_wait_us += t_locked - t_wait;
                    device->host.drain_us += ggml_time_us() - t0;
                    device->host.n_drain++;
                }
            }
        }
        if (active->active_scopes > 0) {
            active->active_scopes--;
        }
        active->idle_cv.notify_all();
    }
}

static void * moe_cache_begin(
        const char * name, const void * host_base, size_t expert_size,
        int64_t n_in, int64_t n_out, int wtype, int64_t n_expert,
        int64_t n_tokens, int64_t n_rows) {
    moe_cache_retire_pending();
    if (g_session_suppressed > 0 || g_session_stack.empty()) {
        return nullptr;
    }
    moe_cache_session * session = g_session_stack.back().active;
    if (!session || session->stopping || session->dormant) {
        return nullptr;
    }
    // Expert-parallel mode owns discovery and admission through the complete
    // up/gate/down path. Letting the single-device fallback see these nodes would
    // allocate a pool after the first tensor is revisited, before all layer shapes
    // have been counted, and permanently strand most of that device's capacity.
    if (session->config.expert_parallel && session->devices.size() >= 2) {
        return nullptr;
    }
    moe_cache_log_configuration(*session);
    if (!name || !host_base ||
        !moe_cache_tensor_name_supported(name) || n_tokens < 1 ||
        expert_size < ggml_moe_cache_effective_min_expert_bytes(wtype,
            session->config.min_expert_explicit, session->config.min_expert_bytes) ||
        n_in <= 0 || n_out <= 0 || n_expert <= 0 ||
        !moe_cache_type_supported((ggml_type)wtype)) {
        return nullptr;
    }
    if (n_rows < n_tokens || n_rows % n_tokens != 0) {
        return nullptr;
    }
    if (n_tokens > session->config.max_batch) {
        bool expected = false;
        if (session->batch_bypass_announced.compare_exchange_strong(expected, true)) {
            MOE_CACHE_LOG("[moe-cache] bypassing %lld-token node above max-batch=%d; prompt batches normally use the CPU path, while larger decode or speculative batches will not use the cache\n",
                    (long long)n_tokens, session->config.max_batch);
        }
        return nullptr;
    }
    if (n_rows > moe_cache_node_rows_max) {
        bool expected = false;
        if (session->row_bypass_announced.compare_exchange_strong(expected, true)) {
            MOE_CACHE_LOG("[moe-cache] bypassing %lld-row node above row limit=%d; the stock CPU path remains active\n",
                    (long long)n_rows, moe_cache_node_rows_max);
        }
        return nullptr;
    }

    const size_t row_size = ggml_row_size((ggml_type)wtype, n_in);
    if (row_size == 0 || (uint64_t)n_out > SIZE_MAX / row_size ||
        expert_size != (size_t)n_out * row_size ||
        (uint64_t)n_expert > SIZE_MAX / expert_size ||
        expert_size > SIZE_MAX / moe_cache_pool_slots_min) {
        return nullptr;
    }
    const size_t tensor_size = (size_t)n_expert * expert_size;
    moe_cache_scratch scratch_requirements;
    if (!moe_cache_scratch_requirements(
            n_in, n_out, scratch_requirements)) {
        return nullptr;
    }
    int layer = -1;
    const bool has_layer = moe_cache_layer_number(name, layer);
    const uint64_t profile_key = moe_cache_tensor_profile_key(*session, name, expert_size, wtype, n_expert);

    moe_cache_device * selected = nullptr;
    int pool_index = -1;
    moe_cache_pool * pool = nullptr;
    {
        std::unique_lock<std::mutex> lock(session->mu);
        if (session->stopping) {
            return nullptr;
        }

        int budget_devices = 0;
        int slab_devices = 0;
        int eligible_devices = 0;
        int pending_devices = 0;
        const size_t minimum_pool = expert_size * moe_cache_pool_slots_min;
        for (const auto & device_ptr : session->devices) {
            moe_cache_device & candidate = *device_ptr;
            if (candidate.dead.load() ||
                !moe_cache_prepare_budget(candidate)) {
                pending_devices += !candidate.dead.load() && !candidate.budget_ready;
                continue;
            }
            budget_devices++;
            const size_t reserved = moe_cache_scratch_total(
                    candidate.scratch_reserve, &scratch_requirements);
            const size_t slab_limit =
                candidate.budget_limit > reserved
                    ? candidate.budget_limit - reserved : 0;
            if (slab_limit >= session->config.minimum_slab_bytes) {
                slab_devices++;
            }
            if (slab_limit >= minimum_pool &&
                slab_limit >= session->config.minimum_slab_bytes) {
                eligible_devices++;
            }
        }
        if (pending_devices > 0 && budget_devices < session->config.min_devices) {
            return nullptr; // a capped device is still waiting for its claim
        }
        if (budget_devices < session->config.min_devices ||
            (session->config.automatic &&
             slab_devices < session->config.min_devices)) {
            if (session->config.automatic &&
                slab_devices < session->config.min_devices) {
                MOE_CACHE_LOG("[moe-cache] session dormant: only %d/%d devices satisfy the %zu MiB automatic slab floor\n",
                        slab_devices, session->config.min_devices,
                        session->config.minimum_slab_bytes >> 20);
            }
            session->dormant.store(true);
            lock.unlock();
            for (const auto & device_ptr : session->devices) {
                moe_cache_trim_session(*session, device_ptr->physical);
            }
            return nullptr;
        }
        if (session->config.automatic &&
            eligible_devices < session->config.min_devices) {
            return nullptr;
        }

        auto route_weight = [&](moe_cache_device & candidate) -> size_t {
            if (candidate.dead.load() || !candidate.budget_ready) {
                return 0;
            }
            const size_t reserved = moe_cache_scratch_total(
                    candidate.scratch_reserve, &scratch_requirements);
            const size_t slab_limit =
                candidate.budget_limit > reserved
                    ? candidate.budget_limit - reserved : 0;
            if (candidate.allocated_bytes > slab_limit ||
                slab_limit < session->config.minimum_slab_bytes) {
                return 0;
            }
            // the lent compute buffer caches too, between evaluations
            if (moe_cache_find_pool(candidate, expert_size, wtype) >= 0) {
                return slab_limit + candidate.lend_bytes;
            }
            const size_t available = slab_limit - candidate.allocated_bytes;
            return available >= minimum_pool ? available + candidate.lend_bytes : 0;
        };

        bool tensor_override = !has_layer;
        auto find_routed_device = [&](int physical) -> moe_cache_device * {
            for (const auto & device_ptr : session->devices) {
                if (device_ptr->physical == physical) {
                    return device_ptr.get();
                }
            }
            return nullptr;
        };

        auto tensor_route = session->tensor_devices.find(host_base);
        if (tensor_route != session->tensor_devices.end()) {
            selected = find_routed_device(tensor_route->second);
            if (!selected || selected->dead.load() ||
                route_weight(*selected) == 0) {
                session->tensor_devices.erase(tensor_route);
                selected = nullptr;
            } else {
                tensor_override = true;
            }
        }

        if (!selected && has_layer) {
            auto layer_route = session->layer_devices.find(layer);
            if (layer_route != session->layer_devices.end()) {
                selected = find_routed_device(layer_route->second);
                if (!selected || selected->dead.load()) {
                    session->layer_devices.erase(layer);
                    selected = nullptr;
                } else if (route_weight(*selected) == 0) {
                    selected = nullptr;
                    tensor_override = true;
                }
            }
        }

        uint64_t total_weight = 0;
        if (!selected) {
            for (const auto & device_ptr : session->devices) {
                const size_t weight = route_weight(*device_ptr);
                if (weight > UINT64_MAX - total_weight) {
                    total_weight = UINT64_MAX;
                } else {
                    total_weight += weight;
                }
            }
        }
        if (!selected && total_weight == 0) {
            return nullptr;
        }

        if (!selected && has_layer && !tensor_override) {
            long double best_score = -1.0;
            for (const auto & device_ptr : session->devices) {
                moe_cache_device & candidate = *device_ptr;
                const size_t weight = route_weight(candidate);
                if (weight == 0) {
                    continue;
                }
                size_t assigned = 0;
                for (const auto & route : session->layer_devices) {
                    assigned += route.second == candidate.physical;
                }
                const long double score =
                    (long double)weight / (long double)(assigned + 1);
                if (!selected || score > best_score) {
                    selected = &candidate;
                    best_score = score;
                }
            }
            if (selected) {
                try {
                    session->layer_devices.emplace(layer, selected->physical);
                } catch (...) {
                    return nullptr;
                }
            }
        }

        const uint64_t hash = has_layer
            ? ((uint64_t)(uint32_t)layer + 1) * 0x9e3779b97f4a7c15ULL
            : moe_cache_name_hash(name);
        if (!selected) {
            const uint64_t target = hash % total_weight;
            uint64_t cumulative = 0;
            for (const auto & device_ptr : session->devices) {
                moe_cache_device & candidate = *device_ptr;
                const size_t weight = route_weight(candidate);
                if (weight == 0) {
                    continue;
                }
                cumulative = weight > UINT64_MAX - cumulative
                    ? UINT64_MAX : cumulative + weight;
                if (target < cumulative) {
                    selected = &candidate;
                    break;
                }
            }
            if (!selected) {
                return nullptr;
            }
            try {
                if (tensor_override) {
                    session->tensor_devices.emplace(host_base, selected->physical);
                } else {
                    session->layer_devices.emplace(layer, selected->physical);
                }
            } catch (...) {
                return nullptr;
            }
        }

        const size_t selected_scratch = moe_cache_scratch_total(
                selected->scratch_reserve, &scratch_requirements);
        if (selected_scratch >= selected->budget_limit ||
            minimum_pool > selected->budget_limit - selected_scratch) {
            return nullptr;
        }
        selected->scratch_reserve.input = std::max(
                selected->scratch_reserve.input, scratch_requirements.input);
        selected->scratch_reserve.q8 = std::max(
                selected->scratch_reserve.q8, scratch_requirements.q8);
        selected->scratch_reserve.out = std::max(
                selected->scratch_reserve.out, scratch_requirements.out);

        try {
            pool_index = moe_cache_discover_pool(
                    *session, *selected, host_base, tensor_size, expert_size, wtype, n_expert,
                    profile_key);
        } catch (...) {
            MOE_CACHE_LOG("[moe-cache] disabled one node after host allocation failure\n");
            return nullptr;
        }
        if (pool_index < 0 || pool_index >= (int)selected->pools.size() ||
            !selected->pools[pool_index]->slab) {
            return nullptr;
        }
        pool = selected->pools[pool_index].get();
        moe_cache_session::active_source * source = nullptr;
        try {
            source = &session->active_sources[host_base];
        } catch (...) {
            return nullptr;
        }
        source->bytes = std::max(source->bytes, tensor_size);
        source->references++;
        session->active_nodes++;
    }

    moe_cache_device & device = *selected;
    std::unique_lock<std::mutex> dispatch_lock;
    try {
        dispatch_lock = std::unique_lock<std::mutex>(
                device.dispatch_mu, std::try_to_lock);
    } catch (...) {
        device.contention_bypasses++;
        std::lock_guard<std::mutex> lock(session->mu);
        auto source = session->active_sources.find(host_base);
        if (source != session->active_sources.end() && --source->second.references == 0) {
            session->active_sources.erase(source);
        }
        session->active_nodes--;
        session->idle_cv.notify_all();
        return nullptr;
    }
    if (!dispatch_lock.owns_lock()) {
        device.contention_bypasses++;
    }
    if (!dispatch_lock.owns_lock() || device.dead.load()) {
        std::lock_guard<std::mutex> lock(session->mu);
        auto source = session->active_sources.find(host_base);
        if (source != session->active_sources.end() && --source->second.references == 0) {
            session->active_sources.erase(source);
        }
        session->active_nodes--;
        session->idle_cv.notify_all();
        return nullptr;
    }

    std::unique_ptr<moe_cache_node> node(new (std::nothrow) moe_cache_node());
    if (!node) {
        std::lock_guard<std::mutex> lock(session->mu);
        auto source = session->active_sources.find(host_base);
        if (source != session->active_sources.end() && --source->second.references == 0) {
            session->active_sources.erase(source);
        }
        session->active_nodes--;
        session->idle_cv.notify_all();
        return nullptr;
    }
    node->session = session;
    node->device = &device;
    node->pool = pool;
    node->pool_index = pool_index;
    node->host_base = host_base;
    node->expert_size = expert_size;
    node->n_in = n_in;
    node->n_mid = n_out;
    node->n_out = n_out;
    node->n_expert = n_expert;
    node->n_tokens = n_tokens;
    node->wtype = wtype;
    node->profile_keys[0] = profile_key;
    node->dispatch_lock = std::move(dispatch_lock);
    return node.release();
}

static bool moe_cache_sm86_pq2_projection(const moe_cache_node & node) {
    // Qualified on Mooney's separate expert projections, including MTP verify.
    // Do not alter other codecs, fused FFNs or unmeasured GPU architectures.
    return node.wtype == GGML_TYPE_Q2_0_G128 && node.n_tokens >= 1 && node.n_tokens <= 6 &&
        node.n_mid == node.n_out &&
        ((node.n_in == 2560 && node.n_out == 640) ||
         (node.n_in == 640 && node.n_out == 2560)) &&
        ggml_cuda_info().devices[node.device->logical].cc == 860;
}

static int moe_cache_overlap_rows(const moe_cache_node & node, int n_ids) {
    const int configured = node.session->config.overlap_cpu_rows;
    if (configured >= 0) {
        return std::min(configured, std::max(0, n_ids - 1));
    }
    // EXL3 trellis decoding and the qualified PQ2 projections can make the
    // CPU share slower than the GPU's whole share. Explicit counts still win.
    if (ggml_type_is_exl3((ggml_type)node.wtype) || moe_cache_sm86_pq2_projection(node)) {
        return 0;
    }
    if (n_ids <= 1 || node.n_tokens <= 0 || n_ids % node.n_tokens != 0) {
        return 0;
    }

    const int n_tokens = (int) node.n_tokens;
    const int top_k = n_ids / n_tokens;
    // Bound CPU work by expert bytes, token count, and one quarter of the node.
    const size_t work_budget = moe_cache_overlap_bytes_per_token * (size_t) n_tokens;
    int rows = (int) std::min<size_t>(work_budget / node.expert_size, INT_MAX);
    rows = std::max(rows, 1);
    if (top_k >= 8) {
        rows = std::max(rows, 2);
    }

    rows = std::min(rows, std::max(1, n_ids / 4));
    rows = std::min(rows, std::max(2, n_tokens));
    return std::min(rows, n_ids - 1);
}

// EXP regret stats hooks; all are no-ops unless GGML_CUDA_MOE_REGRET=1.
static void moe_cache_regret_evicted(moe_cache_device & device, moe_cache_slot & slot,
        const moe_cache_key & victim, uint16_t victim_freq) {
    if (!device.regret) {
        return;
    }
    slot.evicted_key = victim;
    slot.evicted_freq = victim_freq;
    try {
        device.regret->ghosts[victim] = {device.regret->clock, moe_cache_swap_none, moe_cache_regret_pending};
    } catch (...) {
    }
}

// A lander takes a slot: a swap when the slot evicted someone for it.
static void moe_cache_regret_swap(moe_cache_device & device, moe_cache_slot & slot, int path, int lander_freq) {
    if (!device.regret || slot.evicted_key.expert < 0) {
        return;
    }
    moe_cache_regret & regret = *device.regret;
    const int bin = moe_cache_regret_bin(lander_freq - slot.evicted_freq);
    slot.swap_path = (int8_t)path;
    slot.swap_bin = (int8_t)bin;
    slot.swap_at = regret.clock;
    regret.swaps[path][bin]++;
    auto ghost = regret.ghosts.find(slot.evicted_key);
    if (ghost != regret.ghosts.end() && ghost->second.path == moe_cache_swap_none) {
        ghost->second.path = (int8_t)path;
        ghost->second.bin = (int8_t)bin;
    }
    slot.evicted_key = {};
}

// Counts an event dt evaluations after its swap into every horizon it falls inside; events of
// the swap's own evaluation are skipped (a lander's own access drains after its commit).
static bool moe_cache_regret_count(long long (&counts)[moe_cache_regret_horizons], uint64_t dt) {
    if (dt == 0) {
        return true;
    }
    for (int h = 0; h < moe_cache_regret_horizons; h++) {
        if (dt <= moe_cache_regret_horizon[h]) {
            counts[h]++;
        }
    }
    return dt <= moe_cache_regret_horizon[moe_cache_regret_horizons - 1];
}

static void moe_cache_regret_hit(moe_cache_device & device, moe_cache_slot & slot) {
    if (!device.regret || slot.swap_path < 0) {
        return;
    }
    moe_cache_regret & regret = *device.regret;
    if (!moe_cache_regret_count(regret.pay[slot.swap_path][slot.swap_bin], regret.clock - slot.swap_at)) {
        slot.swap_path = -1;
    }
}

static void moe_cache_regret_miss(moe_cache_device & device, const moe_cache_key & key) {
    if (!device.regret) {
        return;
    }
    moe_cache_regret & regret = *device.regret;
    auto ghost = regret.ghosts.find(key);
    if (ghost == regret.ghosts.end()) {
        return;
    }
    const moe_cache_ghost & g = ghost->second;
    if (!moe_cache_regret_count(regret.miss[g.path][g.bin], regret.clock - g.at)) {
        regret.ghosts.erase(ghost);
    }
}

// Once per evaluation: advance the clock, drop ghosts past the longest horizon now and then.
static void moe_cache_regret_tick(moe_cache_device & device) {
    if (!device.regret) {
        return;
    }
    moe_cache_regret & regret = *device.regret;
    regret.clock++;
    const uint64_t horizon = moe_cache_regret_horizon[moe_cache_regret_horizons - 1];
    if (regret.clock % horizon == 0) {
        for (auto it = regret.ghosts.begin(); it != regret.ghosts.end();) {
            it = regret.clock - it->second.at > horizon ? regret.ghosts.erase(it) : std::next(it);
        }
    }
}

// The slot the next eviction takes, or -1: the least-hit of the first victim_sample evictable
// slots in LRU order. Slots that cannot go for now rotate to the tail, but one saving into
// the RAM tier keeps its place, as do those in reach of the next save (the first tier_save),
// and once that reach is passed, the least-hit found so far goes.
static int moe_cache_lru_victim_locked(
        const moe_cache_session & session, moe_cache_device & device, moe_cache_pool & pool, int index_end) {
    // A routed victim's table entry must leave the slot before it is refilled,
    // which cannot be ordered into a stream that is being captured.
    const bool route_blocked = !device.routes.empty() && !device.route_uncaptured && moe_cache_route_capturing(device);
    // EXP: a tiered victim without a RAM copy would come back from disk
    const auto disk_only = [&](const moe_cache_key & key) {
        if (!session.config.evict_ram) {
            return false;
        }
        const ggml_moe_tier_route * route = moe_cache_tier_route(device, key);
        return route && !ggml_moe_tier_in_ram(route, key.expert);
    };
    const int sample = session.config.victim_sample > 0 ? session.config.victim_sample : INT_MAX;
    const int reach = session.config.evict_ram && device.tier_saving ? session.config.tier_save : 0;
    const int64_t t0 = ggml_time_us();
    device.host.victim_calls++;
    int best = -1;
    int seen = 0;
    int candidate = pool.lru_head;
    int last = pool.lru_tail;
    for (int walked = 0; candidate >= 0 && seen < sample && !(best >= 0 && reach > 0 && walked >= reach); walked++) {
        device.host.victim_walked++;
        const int next = candidate == last ? -1 : pool.slots[candidate].next;
        const bool later = candidate >= index_end || disk_only(pool.slots[candidate].key);
        // the save passes over slots from first_shared on
        const bool savable = walked < reach && candidate < index_end && candidate < pool.first_shared;
        if (later && !pool.slots[candidate].saving && !savable) {
            // cannot go for now: out of the way of later walks
            moe_cache_lru_remove(pool, candidate);
            moe_cache_lru_push_back(pool, candidate);
            device.evict_steps++;
        } else if (!later && pool.slots[candidate].readers == 0 &&
                !(route_blocked && moe_cache_route_get(device, pool.slots[candidate].key.tensor))) {
            if (best < 0 || pool.slots[candidate].freq < pool.slots[best].freq) {
                best = candidate;
                if (pool.slots[best].freq == 0) {
                    break; // nothing is less hit
                }
            }
            seen++;
        }
        candidate = next;
    }
    device.host.victim_us += ggml_time_us() - t0;
    return best;
}

// Evicts the least recently used slot no kernel holds and queues its table repoint.
// Returns the reset slot (on no list), -1 when none can go, or -2 when an LFU contest
// keeps the victim. A routed victim's fill must wait for wait_event.
static int moe_cache_evict_lru_locked(
        const moe_cache_session & session, moe_cache_device & device, moe_cache_pool & pool,
        bool contest, uint16_t freq, cudaEvent_t & wait_event, int index_end = INT_MAX) {
    const int candidate = moe_cache_lru_victim_locked(session, device, pool, index_end);
    if (candidate < 0) {
        return -1;
    }
    const uint16_t victim_freq = pool.slots[candidate].freq;
    if (contest && session.config.lfu_margin * victim_freq >= freq) {
        return -2;
    }
    const moe_cache_key victim = pool.slots[candidate].key;
    wait_event = nullptr;
    if (const moe_cache_route * route = moe_cache_route_get(device, victim.tensor)) {
        try {
            moe_cache_route_push_locked(device, victim, moe_cache_route_host_entry(*route, victim.expert));
        } catch (...) {
            return -1;
        }
        if (!moe_cache_route_flush_locked(device)) {
            device.route_pending.pop_back();
            return -1;
        }
        wait_event = device.route_event;
    }
    device.evict_saved += pool.slots[candidate].saved;
    moe_cache_slot_reset(pool, candidate, false);
    moe_cache_regret_evicted(device, pool.slots[candidate], victim, victim_freq);
    device.evictions++;
    device.victim_freq_sum += victim_freq;
    // under the LFU contest an evicted expert keeps its count as demand; otherwise it restarts
    // from zero, like any other miss, and its published value stays 0 until it misses again
    if (session.config.lfu && victim_freq > 0) {
        try {
            device.demand_count[victim] = {victim_freq, pool.expert_size};
            moe_cache_value_set(device, victim, victim_freq);
        } catch (...) {
        }
    }
    return candidate;
}

static bool moe_cache_enqueue_locked(
        moe_cache_session & session, moe_cache_device & device,
        moe_cache_pool & pool, int pool_index, const void * host_base,
        int32_t expert, size_t expert_size, int & inserts_left,
        bool & wake_worker, bool allow_eviction, uint16_t freq, bool contest, bool seed = false, bool drain = false) {
    const moe_cache_key key{host_base, expert};
    const size_t queue_limit = session.config.queue_mb << 20;
    if (inserts_left <= 0 || (int)device.queue.size() >= session.config.queue_max ||
        expert_size > queue_limit - std::min(queue_limit, device.queued_bytes)) {
        device.insert_skips++;
        return false;
    }
    // a slice of a wider bank fills only from its packed RAM tier copy
    const moe_cache_route * route = device.tier ? moe_cache_route_get(device, host_base) : nullptr;
    if (route && route->n_seg > 1 && !ggml_moe_tier_in_ram(route->tier, expert)) {
        device.insert_skips++;
        return false;
    }

    int slot_index = -1;
    cudaEvent_t wait_event = nullptr;
    if (!pool.free_slots.empty()) {
        slot_index = pool.free_slots.back();
        pool.free_slots.pop_back();
        wait_event = pool.slots[slot_index].wait_event;
    } else if (allow_eviction && !pool.cooled.empty()) {
        slot_index = pool.cooled.back();
        pool.cooled.pop_back();
        wait_event = pool.slots[slot_index].wait_event;
        pool.cool_used++;
    } else if (allow_eviction) {
        // a drain makes no resident evictable (saves publish later): a failed walk is not repeated
        slot_index = drain && pool.no_victim ? -1 : moe_cache_evict_lru_locked(session, device, pool, contest, freq, wait_event);
        if (slot_index < 0) {
            pool.no_victim = drain && slot_index == -1;
            (slot_index == -2 ? device.admission_skips : device.insert_skips)++;
            return false;
        }
        pool.cool_used++;
    } else {
        return false;
    }
    const void * copy = route && route->tier ? ggml_moe_tier_pin(route->tier, expert) : nullptr;
    if (!copy && route && route->n_seg > 1) {
        // evicted from RAM since the check: the slot goes back free, behind the same reader wait
        pool.slots[slot_index].wait_event = wait_event;
        pool.free_slots.push_back(slot_index);
        device.insert_skips++;
        return false;
    }

    moe_cache_slot & slot = pool.slots[slot_index];
    slot.key = key;
    slot.generation++;
    slot.readers = 0;
    slot.freq = freq;
    slot.state = moe_cache_slot_state::copying;
    moe_cache_regret_swap(device, slot, moe_cache_swap_fill, freq);
    const auto fail = [&]() {
        if (copy) {
            ggml_moe_tier_unpin(route->tier, expert);
        }
        moe_cache_slot_reset(pool, slot_index, true);
        device.insert_skips++;
        return false;
    };
    try {
        if (!pool.map.emplace(key, slot_index).second) {
            return fail();
        }
        // a resident RAM tier copy fills without faulting the mapping in
        const void * source = copy ? copy :
            (const char *)host_base + (size_t)expert * (route ? route->expert_stride : expert_size);
        device.queue.push_back({
                pool_index, slot_index, slot.generation,
                key, source, expert_size, wait_event, seed});
        device.queued_bytes += expert_size;
        if (copy) {
            device.queue.back().tier = route->tier;
        }
    } catch (...) {
        return fail();
    }
    device.inserts++;
    inserts_left--;
    wake_worker = true;
    device.wake_pending.store(true, std::memory_order_relaxed);
    return true;
}

static int moe_cache_lookup_or_queue_locked(
        moe_cache_session & session, moe_cache_device & device,
        moe_cache_pool & pool, int pool_index, const void * host_base,
        int32_t expert, size_t expert_size, int & inserts_left,
        bool & wake_worker, bool drain = false) {
    const moe_cache_key key{host_base, expert};
    auto found = pool.map.find(key);
    device.freq_probes++;
    // A small cap bounds how long stale history can outscore new demand. The landing
    // floor compares these counts even when LRU fill turns the LFU contest off, so they
    // are capped then too, but never below what LRU admission waits for.
    const int admit_cap = session.config.lfu ? 0 : std::max(session.config.admit_after, session.config.readmit_after);
    const uint16_t freq_cap = (uint16_t)std::min(std::max(session.config.lfu_cap, admit_cap), 65535);
    if (found != pool.map.end()) {
        moe_cache_slot & slot = pool.slots[found->second];
        if (slot.freq < freq_cap) {
            slot.freq++;
        }
        if (slot.state != moe_cache_slot_state::valid) {
            return -1;
        }
        moe_cache_regret_hit(device, slot);
        return found->second;
    }
    moe_cache_regret_miss(device, key);

    moe_cache_demand * demand = nullptr;
    try {
        demand = &device.demand_count[key];
    } catch (...) {
        device.insert_skips++;
        return -1;
    }
    demand->expert_size = expert_size;
    if (demand->count < freq_cap) {
        demand->count++;
    }
    const uint16_t count = demand->count;
    const int initial_admit_after =
        pool.covers_all_entries && !session.config.admit_after_explicit
            ? 1 : session.config.admit_after;
    const bool contest = session.config.lfu && pool.free_slots.empty();
    const int admit_after = pool.free_slots.empty() && !contest
        ? std::max(initial_admit_after, session.config.readmit_after)
        : initial_admit_after;
    if (count < admit_after) {
        device.admission_skips++;
        moe_cache_value_set(device, key, count);
        return -1;
    }
    // The slot carries the count from here; enqueue may rehash demand_count.
    const bool queued = moe_cache_enqueue_locked(
            session, device, pool, pool_index, host_base, expert,
            expert_size, inserts_left, wake_worker, true, count, contest, false, drain);
    moe_cache_value_set(device, key, queued ? 0 : count);
    if (queued && session.config.lfu) {
        device.demand_count.erase(key);
    }
    return -1;
}

// Count aging (runs with or without the LFU contest, since the landing gate compares these
// counts too): halve every count once per lfu_window x slots probes, so recent demand
// outweighs history and a workload shift turns the resident set over.
static void moe_cache_freq_age_locked(const moe_cache_session & session, moe_cache_device & device) {
    size_t slots = 0;
    for (const auto & pool : device.pools) {
        slots += pool->n_slots;
    }
    if (device.freq_probes < (uint64_t)session.config.lfu_window * std::max<size_t>(slots, 1)) {
        return;
    }
    device.freq_probes = 0;
    for (auto & pool : device.pools) {
        for (auto & slot : pool->slots) {
            slot.freq >>= 1;
        }
    }
    for (auto it = device.demand_count.begin(); it != device.demand_count.end();) {
        it->second.count >>= 1;
        it = it->second.count ? std::next(it) : device.demand_count.erase(it);
    }
    for (auto & entry : device.routes) {
        if (uint8_t * value = entry.second->value) {
            for (int64_t e = 0; e < entry.second->n_expert; e++) {
                value[e] >>= 1;
            }
        }
    }
}

static bool moe_cache_source_registered(moe_cache_device & device, const void * base) {
    auto found = device.seen_tensors.find(base);
    if (found != device.seen_tensors.end() && found->second.registered >= 0)
        return found->second.registered != 0;
    // Partial pools stop extending the census; absence there does not imply a
    // pageable source (including a source rediscovered after invalidation).
    cudaPointerAttributes attributes = {};
    const cudaError_t error = cudaPointerGetAttributes(&attributes, base);
    const bool registered = error == cudaSuccess && attributes.type == cudaMemoryTypeHost;
    if (error != cudaSuccess) (void)cudaGetLastError();
    if (found != device.seen_tensors.end()) found->second.registered = registered;
    return registered;
}

static void moe_cache_profile_seed_locked(
        moe_cache_session & session, moe_cache_device & device,
        moe_cache_pool & pool, int pool_index, const void * host_base,
        uint64_t tensor_profile, size_t expert_size, int64_t n_expert,
        bool & wake_worker) {
    if (tensor_profile == 0 || session.profile_heat.empty()) {
        return;
    }
    try {
        if (!session.profile_seeded.insert({host_base, device.physical}).second) {
            return;
        }
    } catch (...) {
        return;
    }
    const std::vector<int32_t> & hot = moe_cache_profile_hot_experts(
            session, tensor_profile);
    const moe_cache_route * route = moe_cache_route_get(device, host_base);
    if (!route || !route->tier) {
        // a tiered route reads its experts from the store with direct I/O, never through the mapping
        moe_cache_profile_advise(host_base, expert_size, hot, n_expert);
    }
    if (session.config.seed && moe_cache_source_registered(device, host_base)) {
        return; // the warm start fills every free slot from the whole ranking
    }
    int inserts_left = std::min(session.config.inserts_per_plan, 8);
    for (int32_t expert : hot) {
        if (expert < 0 || expert >= n_expert) {
            continue;
        }
        if (inserts_left <= 0) {
            break;
        }
        if (pool.map.find({host_base, expert}) == pool.map.end()) {
            (void) moe_cache_enqueue_locked(
                    session, device, pool, pool_index, host_base, expert,
                    expert_size, inserts_left, wake_worker, false, 0, false);
        }
    }
}

// Called under session.mu once the device has pools: plans a warm start for every
// free slot from registered sources. Profiled experts go first by heat; the rest
// spread evenly across tensors. Mapped sources keep the small
// profile seed: bulk reads would fault the cold tail through the page cache.
static void moe_cache_seed_plan_locked(const moe_cache_session & session, moe_cache_device & device) {
    if (device.seed_planned || device.pools.empty() || !session.config.seed) {
        return;
    }
    device.seed_planned = true;
    struct candidate {
        uint32_t heat;
        int pool;
        moe_cache_key key;
    };
    std::vector<candidate> candidates;
    const bool profiled = !session.profile_heat.empty();
    ggml_cuda_set_device(device.logical);
    for (const auto & seen : device.seen_tensors) {
        const int pool = moe_cache_find_pool(device, seen.second.expert_size, seen.second.wtype);
        if (pool < 0 || !device.pools[pool]->slab || !moe_cache_source_registered(device, seen.first)) {
            continue;
        }
        for (int64_t expert = 0; expert < seen.second.n_expert; expert++) {
            uint32_t heat = 0;
            if (profiled) {
                const auto it = session.profile_heat.find({seen.second.profile_key, (int32_t)expert});
                heat = it != session.profile_heat.end() ? it->second : 0;
            }
            candidates.push_back({heat, pool, {seen.first, (int32_t)expert}});
        }
    }
    // Equal heat keeps one expert's up, gate and down together: it hits only with all three.
    std::sort(candidates.begin(), candidates.end(), [](const candidate & a, const candidate & b) {
        if (a.heat != b.heat) {
            return a.heat > b.heat;
        }
        if (a.key.expert != b.key.expert) {
            return a.key.expert < b.key.expert;
        }
        return std::less<const void *>()(a.key.tensor, b.key.tensor);
    });
    std::vector<size_t> room(device.pools.size());
    for (size_t pool = 0; pool < device.pools.size(); pool++) {
        room[pool] = device.pools[pool]->free_slots.size();
    }
    for (const candidate & c : candidates) {
        if (room[c.pool] > 0) {
            room[c.pool]--;
            device.seeds.push_back({c.pool, c.key});
        }
    }
    if (!device.seeds.empty()) {
        MOE_CACHE_LOG("[moe-cache] CUDA%d warm start: seeding %zu slots from %s\n",
                device.physical, device.seeds.size(), profiled ? "the heat profile" : "an even spread");
    }
}

// Called under session.mu by the fill worker when no demand fill waits: queues the
// next seeds. Seeds take free slots only and never evict.
static void moe_cache_seed_topup_locked(moe_cache_session & session, moe_cache_device & device) {
    int inserts_left = session.config.fill_batch;
    bool wake_worker = false;
    while (inserts_left > 0 && !device.seeds.empty()) {
        const moe_cache_seed seed = device.seeds.front();
        if (seed.pool < (int)device.pools.size()) {
            moe_cache_pool & pool = *device.pools[seed.pool];
            // A full queue keeps the seed for the next top-up.
            if (pool.slab && !pool.free_slots.empty() && !pool.map.count(seed.key) &&
                !moe_cache_enqueue_locked(
                    session, device, pool, seed.pool, seed.key.tensor, seed.key.expert,
                    pool.expert_size, inserts_left, wake_worker, false, 0, false, true)) {
                break;
            }
        }
        device.seeds.pop_front();
    }
}

// Called under session.mu before an evaluation, while the routed stream is idle:
// move the ids the previous evaluation logged out of the mapped logs, so the
// bookkeeping can run after this evaluation is launched.
static void moe_cache_route_snapshot_locked(moe_cache_device & device) {
    for (auto & entry : device.routes) {
        moe_cache_route & route = *entry.second;
        const int n = std::min({route.log[0], moe_cache_route_log_max,
                2*moe_cache_route_log_max - route.n_snap});
        if (n > 0) {
            std::copy(route.log + 1, route.log + 1 + n, route.snap + route.n_snap);
            route.n_snap += n;
        }
        route.log[0] = 0;
    }
}

// EXP exclusive tier: once the RAM tier is full, a VRAM resident without a RAM copy never leaves,
// as it would come back from disk. The VRAM-only experts among the pool's first tier_save LRU slots
// copy into the tier instead, each taking the RAM slot of a recent landing's copy (else one from
// the LRU tail), which then lives in VRAM alone until it ages to the LRU head itself.
static void moe_cache_tier_save_locked(const moe_cache_session & session, moe_cache_device & device, moe_cache_pool & pool) {
    // tail donors come from past the last slot the walk saves, at most tail_steps of them
    int last = pool.lru_head;
    for (int k = 1; k < session.config.tier_save && last >= 0 && pool.slots[last].next >= 0; k++) {
        last = pool.slots[last].next;
    }
    int tail = pool.lru_tail == last ? -1 : pool.lru_tail;
    int tail_steps = 4*session.config.tier_save + 64;
    bool stacked = false;
    const auto next_donor = [&]() {
        while (!pool.donors.empty()) {
            const auto [d, generation] = pool.donors.back();
            pool.donors.pop_back();
            if (d < (int)pool.slots.size() && pool.slots[d].generation == generation &&
                    pool.slots[d].state == moe_cache_slot_state::valid) {
                device.donor_landed++;
                stacked = true;
                return d;
            }
        }
        stacked = false;
        const int d = tail;
        if (d >= 0) {
            tail = pool.slots[d].prev == last || --tail_steps <= 0 ? -1 : pool.slots[d].prev;
        }
        return d;
    };
    int donor = next_donor();
    for (int index = pool.lru_head; index >= 0; index = index == last ? -1 : pool.slots[index].next) {
        moe_cache_slot & slot = pool.slots[index];
        ggml_moe_tier_route * route = moe_cache_tier_route(device, slot.key);
        if (index >= pool.first_shared || !route || ggml_moe_tier_in_ram(route, slot.key.expert)) {
            slot.saving = false;
            continue;
        }
        device.save_cand++;
        device.save_inflight += slot.saving;
        // out of donors: a copy in flight keeps its mark, the rest wait for the next pass
        if (donor < 0) {
            device.save_nodonor += !slot.saving;
            continue;
        }
        int result = -1;
        while (result < 0 && donor >= 0) {
            moe_cache_slot & d = pool.slots[donor];
            ggml_moe_tier_route * donor_route = moe_cache_tier_route(device, d.key);
            const bool in_ram = donor_route && ggml_moe_tier_in_ram(donor_route, d.key.expert);
            result = in_ram
                ? ggml_moe_tier_save(route, slot.key.expert, pool.slab + (size_t)index * pool.expert_size, donor_route, d.key.expert)
                : -1;
            device.donor_notram += !in_ram;
            device.donor_refused += in_ram && result < 0;
            if (result > 0) {
                d.saving = false;
                d.saved = false;
            }
            if (result != 0) {
                donor = next_donor();
            }
        }
        slot.saving = result >= 0;
        slot.saved = slot.saved || result >= 0;
    }
    // an unused landing goes back (into the room its pop left)
    if (donor >= 0 && stacked) {
        pool.donors.emplace_back(donor, pool.slots[donor].generation);
    }
}

// EXP. Called under session.mu before an evaluation, while the routed stream is idle:
// experts the previous evaluation staged into landing slots become residents, and each
// pool's landing list is refilled from free slots, then from the LRU tail. The repoints
// stay queued for the caller's flush, which runs ahead of this evaluation's kernels.
static void moe_cache_land_commit_locked(const moe_cache_session & session, moe_cache_device & device) {
    if (device.routes.empty() || moe_cache_route_capturing(device)) {
        return;
    }
    if (session.config.regret && !device.regret) {
        try {
            device.regret = std::make_unique<moe_cache_regret>();
        } catch (...) {
        }
    }
    moe_cache_regret_tick(device);
    int land_max = session.config.land;
    int land_min = land_max; // an explicit size is fixed
    if (land_max < 0) {
        // only tiered routes stage misses into landing slots
        const bool tiered = std::any_of(device.routes.begin(), device.routes.end(),
            [](const auto & entry) { return entry.second->tier != nullptr; });
        land_max = tiered ? moe_cache_land_default : 0;
        land_min = std::min(land_max, moe_cache_land_default_min);
    }
    if (land_max <= 0) {
        return;
    }
    // a prefill enters while the previous ubatch's plans may still be claiming slots from the records
    const int64_t t_sync = ggml_time_us();
    if (device.route_stream) {
        cudaStreamSynchronize(device.route_stream);
    }
    device.host.commit_sync_us += ggml_time_us() - t_sync;
    device.commit_seq++;
    device.route_flush_deferred = true;
    device.route_uncaptured = true;
    for (auto & pool_ptr : device.pools) {
        moe_cache_pool & pool = *pool_ptr;
        if (!pool.slab) {
            continue;
        }
        if (!pool.land) {
            ggml_cuda_set_device(device.logical);
            cudaError_t error = cudaHostAlloc((void **)&pool.land, sizeof(ggml_moe_cache_land), cudaHostAllocMapped);
            if (error == cudaSuccess) {
                memset(pool.land, 0, sizeof(ggml_moe_cache_land));
                error = cudaHostGetDevicePointer((void **)&pool.d_land, pool.land, 0);
            }
            if (error != cudaSuccess) {
                (void)cudaGetLastError();
                if (pool.land) {
                    cudaFreeHost(pool.land);
                    pool.land = nullptr;
                }
                continue;
            }
        }
        ggml_moe_cache_land & land = *pool.land;
        const int taken = std::min(land.count, land.n);
        for (int i = 0; i < taken; i++) {
            const int index = pool.land_slots[i];
            moe_cache_route * route = nullptr;
            for (auto & entry : device.routes) {
                if (entry.second->table == land.table[i]) {
                    route = entry.second.get();
                    break;
                }
            }
            moe_cache_slot & slot = pool.slots[index];
            const moe_cache_key key{route ? route->host_base : nullptr, land.expert[i]};
            bool bound = false;
            if (route && key.expert >= 0 && key.expert < route->n_expert && !pool.map.count(key)) {
                try {
                    pool.map.emplace(key, index);
                    moe_cache_route_push_locked(device, key, pool.slab + (size_t)index * pool.expert_size);
                    bound = true;
                } catch (...) {
                    pool.map.erase(key);
                }
            }
            if (!bound) {
                // a fill already holds the expert
                slot.state = moe_cache_slot_state::free;
                slot.evicted_key = {};
                pool.free_slots.push_back(index);
                device.land_dups++;
                continue;
            }
            // the landed expert keeps the demand that earned it the slot
            uint16_t freq = 1;
            auto demand = device.demand_count.find(key);
            if (demand != device.demand_count.end()) {
                freq = std::max<uint16_t>(demand->second.count, 1);
                device.demand_count.erase(demand);
            }
            moe_cache_value_set(device, key, 0);
            moe_cache_regret_swap(device, slot, moe_cache_swap_land, freq);
            slot.key = key;
            slot.generation++;
            slot.freq = freq;
            slot.landed_seq = device.commit_seq;
            slot.state = moe_cache_slot_state::valid;
            moe_cache_lru_push_back(pool, index);
            device.landed++;
            if (device.tier_saving) {
                if (pool.donors.size() >= 2048) {
                    pool.donors.erase(pool.donors.begin(), pool.donors.begin() + 1024);
                }
                try {
                    pool.donors.emplace_back(index, slot.generation);
                } catch (...) {
                }
            }
        }
        // a pool whose evaluation took every offer wants twice as many; one that left offers
        // unused gives back an eighth of the excess per evaluation
        int & want = pool.land_want;
        if (want == 0) {
            want = land_min;
        } else if (land.n > 0 && taken >= land.n) {
            want = std::min(want * 2, land_max);
        } else {
            want = std::max(land_min, want - std::max(1, (want - taken) / 8));
        }
        device.land_want_sum += want;
        device.land_want_n++;
        // unused offers move to the front; those beyond the reserve go back to the free list
        int n = 0;
        for (int i = taken; i < land.n; i++) {
            if (n < want) {
                pool.land_slots[n] = pool.land_slots[i];
                land.slot[n] = land.slot[i];
                n++;
            } else {
                pool.slots[pool.land_slots[i]].state = moe_cache_slot_state::free;
                pool.slots[pool.land_slots[i]].evicted_key = {};
                pool.free_slots.push_back(pool.land_slots[i]);
            }
        }
        bool short_of_victims = false;
        const int64_t t_refill = ggml_time_us();
        while (n < want) {
            int index = -1;
            for (size_t f = pool.free_slots.size(); f-- > 0;) {
                if (pool.free_slots[f] < pool.first_shared) {
                    index = pool.free_slots[f];
                    pool.free_slots.erase(pool.free_slots.begin() + f);
                    break;
                }
            }
            if (index < 0) {
                cudaEvent_t wait_event = nullptr;
                index = moe_cache_evict_lru_locked(session, device, pool, false, 0, wait_event, pool.first_shared);
                device.host.commit_evicts++;
                if (index < 0) {
                    device.land_short++;
                    short_of_victims = true;
                    break;
                }
            }
            moe_cache_slot & slot = pool.slots[index];
            slot.wait_event = nullptr;
            slot.state = moe_cache_slot_state::copying;
            pool.land_slots[n] = index;
            land.slot[n] = pool.slab + (size_t)index * pool.expert_size;
            n++;
        }
        land.n = n;
        land.count = 0;
        // a miss lands only when it is wanted more than the resident the next refill would evict
        // (a landing is a hit already paid for: no disk-tier margin)
        land.floor = session.config.land_floor;
        if (land.floor < 0) {
            land.floor = 0;
            if (std::none_of(pool.free_slots.begin(), pool.free_slots.end(),
                    [&](int f) { return f < pool.first_shared; })) {
                // a refill that just found no victim walked the same slots
                const int victim = short_of_victims ? -1 : moe_cache_lru_victim_locked(session, device, pool, pool.first_shared);
                // nothing evictable: the next refill costs no resident; a resident above the published
                // range keeps out every value (value + 1 <= moe_cache_value_max + 1)
                land.floor = victim < 0 ? 0 : std::min<int>(pool.slots[victim].freq, moe_cache_value_max + 1);
            }
        }
        device.host.commit_refill_us += ggml_time_us() - t_refill;
        if (land.floor != INT32_MAX) {
            device.floor_sum += land.floor;
            device.floor_n++;
        }
        device.fetched += land.fetched;
        device.fetch_hits += land.fetch_hits;
        device.land_gated += land.gated;
        device.land_promoted += land.promoted;
        device.census_pairs += land.pairs;
        device.census_miss_pairs += land.miss_pairs;
        device.census_staged += land.staged;
        device.census_unstaged += land.unstaged;
        device.census_scratch += land.scratch;
        land.pairs = land.miss_pairs = land.staged = land.unstaged = land.scratch = 0;
        land.gated = 0;
        land.promoted = 0;
        land.fetched = 0;
        land.fetch_hits = 0;
    }
    device.route_flush_deferred = false;
    device.route_uncaptured = false;
    for (auto & entry : device.routes) {
        moe_cache_route & route = *entry.second;
        if (route.land_published || route.pool_index < 0 || !device.pools[route.pool_index]->d_land) {
            continue;
        }
        std::lock_guard<std::mutex> lock(g_route_mu);
        auto found = g_routes[device.physical].find(route.host_base);
        if (found != g_routes[device.physical].end()) {
            found->second.land = device.pools[route.pool_index]->d_land;
            if (route.tier) {
                ggml_moe_tier_route_land(route.tier, found->second.land);
            }
            route.land_published = true;
            moe_cache_route_link_peers_locked(device, route.layer);
        }
    }
}

// Called in a drain before its closing flush: evict each pool's LRU tail ahead of
// demand, as many slots as its full-pool admissions took since the last drain.
// Returns the event the closing flush must record when a routed slot was cooled.
static cudaEvent_t moe_cache_cool_locked(const moe_cache_session & session, moe_cache_device & device) {
    if (session.config.cool <= 0) {
        return nullptr;
    }
    cudaEvent_t & event = device.cool_events[device.cool_next];
    if (!event && !moe_cache_cuda_ok(device, cudaEventCreateWithFlags(
            &event, cudaEventDisableTiming), "cool event", false)) {
        event = nullptr;
        return nullptr;
    }
    bool routed = false;
    for (auto & entry : device.pools) {
        moe_cache_pool & pool = *entry;
        const int target = std::min(pool.cool_used, session.config.cool);
        pool.cool_used = 0;
        if (!pool.slab || (int)pool.cooled.size() >= target) {
            continue;
        }
        try {
            pool.cooled.reserve(target);
        } catch (...) {
            continue;
        }
        while ((int)pool.cooled.size() < target) {
            cudaEvent_t wait_event = nullptr;
            const int index = moe_cache_evict_lru_locked(session, device, pool, false, 0, wait_event);
            if (index < 0) {
                break;
            }
            pool.slots[index].wait_event = wait_event ? event : nullptr;
            routed |= wait_event != nullptr;
            pool.cooled.push_back(index);
        }
    }
    return routed ? event : nullptr;
}

// Called under session.mu after an evaluation is launched. Feed the snapshotted
// experts into the same admission, LRU, and heat bookkeeping the CPU path uses,
// then publish finished fills to the tables (applied after the launched work).
static void moe_cache_route_drain_locked(moe_cache_session & session, moe_cache_device & device) {
    if (device.routes.empty() || device.dead.load() ||
        !moe_cache_prepare_budget(device)) {
        return;
    }
    bool wake_worker = false;
    const long long evictions_before = device.evictions;
    device.route_flush_deferred = true;
    device.route_uncaptured = !moe_cache_route_capturing(device);
    for (auto & pool : device.pools) {
        pool->no_victim = false;
    }
    for (auto & entry : device.routes) {
        moe_cache_route & route = *entry.second;
        const int n = route.n_snap;
        if (n <= 0) {
            continue;
        }
        route.n_snap = 0;
        const int32_t * ids = route.snap;
        device.route_rows += n;

        if (route.pool_index < 0) {
            int pool_index = -1;
            try {
                pool_index = moe_cache_discover_pool(session, device, route.host_base,
                        (size_t)route.n_expert * route.expert_size, route.expert_size,
                        route.wtype, route.n_expert, route.profile_key);
            } catch (...) {
                pool_index = -1;
            }
            if (pool_index < 0 || pool_index >= (int)device.pools.size() ||
                !device.pools[pool_index]->slab) {
                device.misses += n;
                continue;
            }
            route.pool_index = pool_index;
            // Shared pools may already hold this tensor's experts.
            const moe_cache_pool & pool = *device.pools[pool_index];
            for (const auto & mapped : pool.map) {
                if (mapped.first.tensor == route.host_base &&
                    pool.slots[mapped.second].state == moe_cache_slot_state::valid) {
                    moe_cache_route_push_locked(device, mapped.first,
                            pool.slab + (size_t)mapped.second * pool.expert_size);
                }
            }
        }

        moe_cache_pool & pool = *device.pools[route.pool_index];
        const int64_t t_profile = ggml_time_us();
        moe_cache_profile_seed_locked(session, device, pool, route.pool_index,
                route.host_base, route.profile_key, route.expert_size,
                route.n_expert, wake_worker);
        device.host.drain_seed_us += ggml_time_us() - t_profile;
        moe_cache_profile_observe_locked(session, route.profile_key, ids, n, route.n_expert);
        moe_cache_trace_locked(device, route.pool_index, route.host_base, route.layer, route.n_expert, ids, n);
        const int64_t t_lookup = ggml_time_us();
        device.host.drain_profile_us += t_lookup - t_profile;
        int inserts_left = session.config.inserts_per_plan;
        for (int index = 0; index < n; index++) {
            const int32_t expert = ids[index];
            if (expert < 0 || expert >= route.n_expert) {
                continue;
            }
            const int slot_index = moe_cache_lookup_or_queue_locked(
                    session, device, pool, route.pool_index, route.host_base,
                    expert, route.expert_size, inserts_left, wake_worker, true);
            if (slot_index < 0) {
                device.misses++;
                continue;
            }
            moe_cache_lru_remove(pool, slot_index);
            moe_cache_lru_push_back(pool, slot_index);
            if (pool.slots[slot_index].landed_seq == device.commit_seq) {
                // landed from this very snapshot's miss: the evaluation read it from host memory
                device.landed_lookups++;
                device.misses++;
            } else {
                device.hits++;
            }
        }
        device.host.drain_lookup_us += ggml_time_us() - t_lookup;
    }
    const int64_t t_tail = ggml_time_us();
    moe_cache_freq_age_locked(session, device);
    cudaEvent_t cool_event = moe_cache_cool_locked(session, device);
    device.route_flush_deferred = false;
    device.route_uncaptured = false;
    if (!moe_cache_route_flush_locked(device) && evictions_before != device.evictions) {
        // refills of evicted slots are queued: repoint every table synchronously first
        moe_cache_route_reset_locked(device);
        cudaStreamSynchronize(device.route_stream);
    } else if (cool_event) {
        if (cudaEventRecord(cool_event, device.route_stream) == cudaSuccess) {
            device.cool_next = (device.cool_next + 1) % (int)std::size(device.cool_events);
        } else {
            // the cooled slots' event still holds an older repoint
            (void)cudaGetLastError();
            cudaStreamSynchronize(device.route_stream);
        }
    }
    device.host.drain_tail_us += ggml_time_us() - t_tail;
    // after the lookups' LRU moves, while the evaluation runs: the refill at the next enter passes over
    // the slots saving instead of rotating them
    if (session.config.tier_save > 0 && session.config.evict_ram && device.tier && !moe_cache_route_capturing(device)) {
        const int64_t t_save = ggml_time_us();
        // a save trades a RAM copy between two VRAM residents, so it leaves the frozen share as it is
        if (--device.tier_save_wait <= 0) {
            device.tier_save_wait = 64;
            device.tier_frozen = ggml_moe_tier_frozen_pct(device.tier);
            const bool saving = session.config.tier_save_frozen == 0 || device.tier_frozen >= session.config.tier_save_frozen;
            if (device.tier_saving && !saving) {
                for (auto & pool : device.pools) {
                    pool->donors.clear();
                    for (auto & slot : pool->slots) {
                        slot.saving = false;
                    }
                }
            }
            device.tier_saving = saving;
        }
        if (device.tier_saving) {
            for (auto & pool : device.pools) {
                if (pool->slab) {
                    moe_cache_tier_save_locked(session, device, *pool);
                }
            }
        }
        device.host.drain_save_us += ggml_time_us() - t_save;
    }
    if (session.config.stats_every > 0 && ++device.route_drains % session.config.stats_every == 0) {
        moe_cache_log_stats(device);
    }
    if (wake_worker && moe_cache_start_worker(session, device)) {
        moe_cache_wake_workers(session);
    }
}

static bool moe_cache_route_register(
        moe_cache_session & session, moe_cache_device & device,
        cudaStream_t stream, const ggml_tensor * op, const ggml_moe_tier_span & layout) {
    const ggml_tensor * weights = op->src[0];
    ggml_cuda_set_device(device.logical);
    // a file mapping is not device-accessible: its experts reach kernels through the RAM tier
    const bool tiered = weights->buffer->buft != ggml_backend_cuda_host_buffer_type();
    cudaPointerAttributes attributes = {};
    if (!tiered && (cudaPointerGetAttributes(&attributes, weights->data) != cudaSuccess ||
        !attributes.devicePointer)) {
        (void)cudaGetLastError();
        return false;
    }
    if (!device.route_event) {
        if (!moe_cache_cuda_ok(device, cudaEventCreateWithFlags(
                &device.route_event, cudaEventDisableTiming), "route event", false)) {
            device.route_event = nullptr;
            return false;
        }
        device.route_stream = stream;
    }
    if (device.route_stream != stream) {
        return false;
    }
    if (tiered && !device.tier && !device.tier_failed) {
        device.tier = ggml_moe_tier_create(device.logical, (int) session.devices.size(), stream);
        device.tier_failed = !device.tier;
    }
    if (tiered && !device.tier) {
        return false;
    }

    auto route = std::make_unique<moe_cache_route>();
    route->host_base = weights->data;
    route->device_base = (const char *)attributes.devicePointer;
    route->n_expert = weights->ne[2];
    route->ne0 = weights->ne[0];
    route->ne1 = weights->ne[1];
    route->expert_size = layout.expert_size;
    route->expert_stride = layout.expert_stride;
    route->n_seg = layout.n_seg;
    route->wtype = weights->type;
    route->profile_key = moe_cache_tensor_profile_key(session, weights->name, route->expert_size, route->wtype, route->n_expert);

    const bool layered = moe_cache_layer_number(weights->name, route->layer);
    cudaError_t error = cudaMalloc((void **)&route->table, route->n_expert * sizeof(void *));
    if (error == cudaSuccess && tiered) {
        route->tier = ggml_moe_tier_route_add(device.tier, route->host_base, route->n_expert,
                layout, route->table, layered ? route->layer : -1);
        error = route->tier ? cudaSuccess : cudaErrorInvalidValue;
        moe_cache_tier_vram_locked(device);
    }
    if (error == cudaSuccess) {
        error = moe_cache_route_upload_host_table(*route);
    }
    if (error == cudaSuccess) {
        error = cudaHostAlloc((void **)&route->log,
                (1 + moe_cache_route_log_max) * sizeof(int32_t), cudaHostAllocMapped);
    }
    if (error == cudaSuccess) {
        route->log[0] = 0;
        error = cudaHostGetDevicePointer((void **)&route->d_log, route->log, 0);
    }
    if (error == cudaSuccess) {
        error = cudaHostAlloc((void **)&route->value, route->n_expert, cudaHostAllocMapped);
    }
    if (error == cudaSuccess) {
        memset(route->value, 0, route->n_expert);
        error = cudaHostGetDevicePointer((void **)&route->d_value, route->value, 0);
    }
    // expert scales (src[3]/src[4]) are read once per block: host-resident ones would cross PCIe every launch
    // (a slice of the bank's scales is packed: the kernel steps them by the slice's own size)
    const ggml_tensor * svh = op->src[3], * suh = op->src[4];
    const auto packed = [](const ggml_tensor * t) { return ggml_row_size(t->type, t->ne[0]) * ggml_nrows(t); };
    const auto upload = [](char * dst, const ggml_tensor * t) {
        const size_t row = ggml_row_size(t->type, t->ne[0]);
        return cudaMemcpy2D(dst, row, t->data, t->nb[1], row, ggml_nrows(t), cudaMemcpyHostToDevice);
    };
    if (error == cudaSuccess && svh && suh &&
        ggml_backend_buffer_is_host(svh->buffer) && ggml_backend_buffer_is_host(suh->buffer)) {
        error = cudaMalloc((void **)&route->d_scales, packed(svh) + packed(suh));
        if (error == cudaSuccess) {
            error = upload(route->d_scales, svh);
        }
        if (error == cudaSuccess) {
            error = upload(route->d_scales + packed(svh), suh);
        }
    }
    if (!moe_cache_cuda_ok(device, error, "route setup", false)) {
        moe_cache_route_free(*route);
        return false;
    }
    bool claimed;
    {
        // weights another session routes on this device stay its own
        std::lock_guard<std::mutex> lock(g_route_mu);
        ggml_moe_cache_route_table entry;
        entry.table = route->table;
        entry.log = route->d_log;
        entry.value = route->d_value;
        entry.n_expert = int(route->n_expert);
        entry.expert_size = route->expert_size;
        entry.tier = route->tier;
        entry.host_lo = (const char *) moe_cache_route_host_entry(*route, 0);
        entry.host_hi = (const char *) moe_cache_route_host_entry(*route, route->n_expert);
        if (route->d_scales) {
            entry.scales[0] = route->d_scales;
            entry.scales[1] = route->d_scales + packed(svh);
        }
        claimed = g_routes[device.physical].emplace(route->host_base, entry).second;
    }
    if (!claimed) {
        // freed outside g_route_mu: cudaFree may wait on a replay whose reduction needs the share's lock
        moe_cache_route_free(*route);
        return false;
    }
    if (layered && route->tier) {
        ggml_moe_tier_route_link(route->tier, route->layer);
    }
    if (!route->tier) {
        ggml_moe_cpu_share_note(weights, &session);
    }
    const int layer = route->layer;
    device.routes.emplace(route->host_base, std::move(route));
    std::lock_guard<std::mutex> lock(g_route_mu);
    moe_cache_route_link_peers_locked(device, layer);
    return true;
}

// Where a routed tensor's experts lie in its host bank. A slice of a wider bank (a tensor-split
// shard) keeps the bank's strides; every copy of an expert, in VRAM or the RAM tier, is packed.
static bool moe_cache_route_layout(const ggml_tensor * weights, ggml_moe_tier_span & layout) {
    const size_t row = ggml_row_size(weights->type, weights->ne[0]);
    layout = {row * weights->ne[1], weights->nb[2], row * weights->ne[1], 1};
    if (weights->nb[1] == row) {
        return weights->nb[2] >= layout.expert_size;
    }
    // EXL3 packs 16-row tiles: a slice of its input axis keeps one run per tile row
    if (!ggml_type_is_exl3(weights->type) || weights->ne[1] % 16 != 0 || weights->nb[1] < row) {
        return false;
    }
    layout.n_seg = (uint32_t) (weights->ne[1] / 16);
    layout.seg_stride = 16 * weights->nb[1];
    return weights->nb[2] >= layout.n_seg * layout.seg_stride;
}

// Pinned host experts route directly; a file mapping's route through the RAM tier, as must a slice.
static bool moe_cache_route_source_supported(const ggml_tensor * weights, const ggml_moe_tier_span & layout) {
    if (weights->buffer->buft == ggml_backend_cuda_host_buffer_type()) {
        return layout.expert_stride == layout.expert_size;
    }
    const size_t extent = (size_t) (weights->ne[2] - 1) * layout.expert_stride +
        (layout.n_seg - 1) * layout.seg_stride + layout.expert_size / layout.n_seg;
    return ggml_moe_tier_enabled() && ggml_backend_buffer_is_host(weights->buffer) &&
        moe_cache_source_mapped(weights->data, extent);
}

static int moe_cache_route_mapped_default(int enable) {
    ggml_moe_tier_set_default(enable != 0);
    return ggml_moe_tier_enabled();
}

// The decision depends only on the op's shape and the session, never on which
// experts are resident, so the scheduler's assignment stays valid across graphs.
static int moe_cache_route_supported_device(void * opaque, void * backend_opaque, const ggml_tensor * op, bool meta);

// Tensor split: every device routes its own part of the host expert bank (a range of the experts, as a
// windowed op, or a slice of each). All devices must route, since a device that cannot has no fallback.
static int moe_cache_route_supported_meta(moe_cache_session * session, ggml_backend_t backend, const ggml_tensor * op) {
    static const bool enabled = [] {
        const char * value = getenv("GGML_CUDA_MOE_ROUTE_META");
        return !value || atoi(value) != 0;
    }();
    const size_t n_devs = ggml_backend_meta_n_backends(backend);
    const ggml_tensor * weights = op ? op->src[0] : nullptr;
    if (!enabled || !op || op->op != GGML_OP_MUL_MAT_ID || !weights || !weights->buffer || weights->view_src ||
        ggml_backend_buffer_is_meta(weights->buffer) || !ggml_type_is_exl3(weights->type) ||
        ggml_mmid_window_n_local(op) != 0 || n_devs < 2 || weights->ne[2] < (int64_t) n_devs) {
        return 0;
    }
    for (int i = 3; i <= 4; i++) {
        // expert scales in a meta buffer follow the model's slice split, not the expert ranges
        if (op->src[i] && ggml_backend_buffer_is_meta(op->src[i]->buffer)) {
            static std::atomic<bool> warned{false};
            if (!warned.exchange(true)) {
                GGML_LOG_WARN("%s: %s has device-resident expert scales; not routed\n", __func__, weights->name);
            }
            return 0;
        }
    }
    for (size_t j = 0; j < n_devs; j++) {
        ggml_tensor shard_op = *op;
        ggml_backend_meta_host_expert_op(ggml_backend_get_device(backend), op, n_devs, j, &shard_op);
        if (!moe_cache_route_supported_device(session, ggml_backend_meta_simple_backend(backend, j), &shard_op, true)) {
            if (j > 0) {
                GGML_LOG_WARN("%s: device %zu refused %s after %zu devices routed it\n", __func__, j, weights->name, j);
            }
            return 0;
        }
    }
    return 1;
}

static int moe_cache_route_supported(void * opaque, void * backend_opaque, const ggml_tensor * op) {
    auto backend = (ggml_backend_t) backend_opaque;
    if (opaque && backend && ggml_backend_is_meta(backend)) {
        return moe_cache_route_supported_meta((moe_cache_session *) opaque, backend, op);
    }
    return moe_cache_route_supported_device(opaque, backend_opaque, op, false);
}

static int moe_cache_route_supported_device(void * opaque, void * backend_opaque, const ggml_tensor * op, bool meta) {
    static const bool enabled = [] {
        const char * value = getenv("GGML_CUDA_MOE_ROUTE");
        return !value || atoi(value) != 0;
    }();
    auto session = (moe_cache_session *) opaque;
    auto backend = (ggml_backend_t) backend_opaque;
    // expert-parallel sessions place experts across devices through the fused CPU-side path
    if (!enabled || !session || session->dormant.load() || session->stopping ||
        (!meta && session->config.expert_parallel && session->devices.size() >= 2) ||
        !backend || !ggml_backend_is_cuda(backend) ||
        !op || op->op != GGML_OP_MUL_MAT_ID) {
        return 0;
    }
    auto * ctx = (ggml_backend_cuda_context *) backend->context;
    moe_cache_device * owner = moe_cache_device_for(*session, ctx->device);
    if (!owner) {
        return 0;
    }
    moe_cache_device & device = *owner;
    const ggml_tensor * weights = op->src[0];
    const ggml_tensor * ids = op->src[2];
    ggml_moe_tier_span layout = {};
    if (ctx->external_capture || device.dead.load() ||
        !weights || weights->view_src || !weights->data || !weights->buffer ||
        ggml_backend_buffer_get_usage(weights->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
        weights->nb[0] != ggml_type_size(weights->type) || weights->ne[3] != 1 ||
        !moe_cache_tensor_name_supported(weights->name) ||
        !moe_cache_type_supported(weights->type) ||
        !moe_cache_route_layout(weights, layout) ||
        layout.expert_size < ggml_moe_cache_effective_min_expert_bytes(weights->type,
            session->config.min_expert_explicit, session->config.min_expert_bytes) ||
        op->src[1]->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32 ||
        !moe_cache_route_source_supported(weights, layout)) {
        return 0;
    }
    // Only MMVQ and the grouped EXL3 kernel read the table, and both read an expert per (token,
    // expert) pair: short batches route while that reads no more than offloading the whole tensor
    // would copy, and MMVQ batches up to its mmid cap always route. A windowed op (mixed-precision
    // group) only stages its in-window experts, so small batches route even when pairs > ne[2].
    const int cc = ggml_cuda_info().devices[ctx->device].cc;
    const int64_t n_tokens = op->ne[2];
    const int64_t pairs = ids->ne[0] * ids->ne[1];
    const bool bounded = pairs <= weights->ne[2];
    const bool exl3_bounded = bounded ||
        (ggml_mmid_window_n_local(op) != 0 && n_tokens <= MMVQ_MAX_BATCH_SIZE);
    const bool routable = pairs <= moe_cache_route_log_max &&
        (ggml_type_is_exl3(weights->type) ? exl3_bounded && ggml_cuda_exl3_mul_mat_id_fast(op) :
            ggml_cuda_mul_mat_id_direct_layout(op) && (bounded || ggml_cuda_mul_mat_id_uses_mmvq(op, cc))) &&
        ggml_backend_supports_op(backend, op);
    std::lock_guard<std::mutex> lock(session->mu);
    if (session->stopping || device.dead.load()) {
        return 0;
    }
    if (moe_cache_route_get(device, weights->data)) {
        return routable ? 1 : 0;
    }
    try {
        // Census before the batch-shape gate: warmup and prompt graphs route only their last
        // layer, so a census taken from routed ids alone would size the pool for one layer.
        const size_t expert_size = layout.expert_size;
        moe_cache_census_tensor(device, moe_cache_find_pool(device, expert_size, weights->type),
                weights->data, expert_size * weights->ne[2], expert_size, weights->type, weights->ne[2],
                moe_cache_tensor_profile_key(*session, weights->name, expert_size, weights->type, weights->ne[2]));
        if (!routable) {
            return 0;
        }
        return moe_cache_route_register(*session, device, ctx->stream(), op, layout) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static int moe_cache_plan(
        void * opaque, const int32_t * ids, int n_ids, int32_t * slot_indices) {
    moe_cache_node * node = (moe_cache_node *)opaque;
    if (!node || !ids || !slot_indices || n_ids < 0 ||
        n_ids > moe_cache_node_rows_max || node->planned) {
        return 0;
    }
    node->planned = true;
    for (int index = 0; index < n_ids; index++) {
        slot_indices[index] = -1;
    }

    moe_cache_session & session = *node->session;
    moe_cache_device & device = *node->device;
    moe_cache_pool & pool = *node->pool;
    int hits = 0;
    int inserts_left = session.config.inserts_per_plan;
    bool wake_worker = false;

    std::unique_lock<std::mutex> lock(session.mu);
    if (session.stopping) {
        return 0;
    }
    moe_cache_profile_seed_locked(
            session, device, pool, node->pool_index, node->host_base,
            node->profile_keys[0], node->expert_size, node->n_expert,
            wake_worker);
    moe_cache_profile_observe_locked(
            session, node->profile_keys[0], ids, n_ids, node->n_expert);
    moe_cache_trace_locked(device, node->pool_index, node->host_base, -1, node->n_expert, ids, n_ids);
    for (int index = 0; index < n_ids; index++) {
        const int32_t expert = ids[index];
        if (expert < 0 || expert >= node->n_expert || device.dead.load()) {
            continue;
        }
        const int slot_index = moe_cache_lookup_or_queue_locked(
                session, device, pool, node->pool_index,
                node->host_base, expert, node->expert_size,
                inserts_left, wake_worker);
        if (slot_index < 0) {
            device.misses++;
            continue;
        }

        moe_cache_slot & slot = pool.slots[slot_index];
        slot.readers++;
        moe_cache_lru_remove(pool, slot_index);
        moe_cache_lru_push_back(pool, slot_index);
        node->pins[node->n_pins++] = {&pool, slot_index};
        slot_indices[index] = slot_index;
        device.hits++;
        hits++;
    }
    moe_cache_freq_age_locked(session, device);
    if (hits == n_ids) {
        int rows = moe_cache_overlap_rows(*node, n_ids);
        for (int index = n_ids - 1; index >= 0 && rows > 0; index--) {
            if (slot_indices[index] < 0 || node->n_pins <= 0) {
                continue;
            }
            const moe_cache_pin & pin = node->pins[node->n_pins - 1];
            if (pin.slot != slot_indices[index]) {
                continue;
            }
            moe_cache_slot & slot = pin.pool->slots[pin.slot];
            if (slot.readers > 0) {
                slot.readers--;
            }
            node->n_pins--;
            slot_indices[index] = -1;
            hits--;
            rows--;
            device.overlap_rows++;
        }
    }
    device.nodes++;
    lock.unlock();
    if (wake_worker) {
        moe_cache_wake_workers(session);
    }
    return hits;
}

static int moe_cache_dispatch_internal(
        void * opaque, int wtype, int64_t n_in, int64_t n_out, int n_hits,
        const int32_t * slot_indices, const float * const * act_rows,
        moe_cache_pool * gate_pool, const int32_t * gate_slot_indices,
        moe_cache_pool * down_pool, const int32_t * down_slot_indices,
        int glu_op, float up_min, float up_max,
        float gate_min, float gate_max) {
    moe_cache_node * node = (moe_cache_node *)opaque;
    const bool fused = gate_pool != nullptr;
    const bool full = down_pool != nullptr;
    const bool exl3 = ggml_type_is_exl3((ggml_type)wtype);
    if (!node || !node->planned || node->dispatched || n_hits <= 0 ||
        (exl3 && (fused || n_in % 128 || n_out % 128)) ||
        n_hits > moe_cache_node_rows_max ||
        n_hits * (full ? 3 : fused ? 2 : 1) != node->n_pins ||
        !slot_indices || !act_rows ||
        (fused && (!gate_slot_indices ||
                   gate_pool->wtype != wtype ||
                   gate_pool->expert_size != node->expert_size ||
                   glu_op != GGML_GLU_OP_SWIGLU ||
                   std::isnan(up_min) || std::isnan(up_max) ||
                   std::isnan(gate_min) || std::isnan(gate_max) ||
                   up_min > up_max || gate_min > gate_max)) ||
        (full && (!down_slot_indices || node->down_pool != down_pool ||
                  !moe_cache_type_supported((ggml_type)down_pool->wtype) ||
                  down_pool->expert_size == 0)) ||
        wtype != node->wtype || n_in != node->n_in || n_out != node->n_mid ||
        n_in > INT_MAX || n_out > INT_MAX || node->n_out > INT_MAX ||
        n_in > INT64_MAX - (MATRIX_ROW_PADDING - 1) ||
        (full && n_out > INT64_MAX - (MATRIX_ROW_PADDING - 1))) {
        return 0;
    }

    moe_cache_session & session = *node->session;
    moe_cache_device & device = *node->device;
    moe_cache_pool & pool = *node->pool;
    if (device.dead.load() || moe_cache_fail(session, "dispatch")) {
        std::lock_guard<std::mutex> lock(session.mu);
        device.dispatch_failures++;
        return 0;
    }

    ggml_cuda_set_device(device.logical);
    if (!device.compute_stream) {
        if (!moe_cache_cuda_ok(device,
                    cudaStreamCreateWithFlags(&device.compute_stream, cudaStreamNonBlocking),
                    "compute stream creation", true)) {
            std::lock_guard<std::mutex> lock(session.mu);
            device.dispatch_failures++;
            return 0;
        }
    }

    const float * unique_act_rows[moe_cache_node_rows_max];
    int32_t activation_indices[moe_cache_node_rows_max];
    int activation_rows = 0;
    for (int index = 0; index < n_hits; index++) {
        if (slot_indices[index] < 0 || slot_indices[index] >= pool.n_slots ||
            (fused && (gate_slot_indices[index] < 0 ||
                       gate_slot_indices[index] >= gate_pool->n_slots)) ||
            (full && (down_slot_indices[index] < 0 ||
                      down_slot_indices[index] >= down_pool->n_slots)) ||
            !act_rows[index]) {
            return 0;
        }
        int activation = 0;
        while (activation < activation_rows &&
               unique_act_rows[activation] != act_rows[index]) {
            activation++;
        }
        if (activation == activation_rows) {
            unique_act_rows[activation_rows++] = act_rows[index];
        }
        activation_indices[index] = activation;
    }
    bool modulo_activation = true;
    for (int index = 0; index < n_hits; index++) {
        modulo_activation &= activation_indices[index] == index % activation_rows;
    }

    const int64_t padded_n_in =
        ((n_in + MATRIX_ROW_PADDING - 1) / MATRIX_ROW_PADDING) * MATRIX_ROW_PADDING;
    const int64_t padded_n_mid = full
        ? ((n_out + MATRIX_ROW_PADDING - 1) / MATRIX_ROW_PADDING) * MATRIX_ROW_PADDING
        : 0;
    const size_t type_size = ggml_type_size((ggml_type)wtype);
    const size_t down_type_size = full
        ? ggml_type_size((ggml_type)down_pool->wtype) : type_size;
    if (type_size == 0 || node->expert_size % type_size != 0 ||
        ggml_row_size((ggml_type)wtype, n_in) % type_size != 0 ||
        node->expert_size / type_size > INT_MAX ||
        ggml_row_size((ggml_type)wtype, n_in) / type_size > INT_MAX ||
        padded_n_in / QK8_1 > INT_MAX ||
        (uint64_t)activation_rows * (padded_n_in / QK8_1) > INT_MAX ||
        (uint64_t)n_out * n_hits > INT_MAX ||
        (size_t)pool.n_slots > ggml_moe_cache_max_pool_slots(wtype, node->expert_size) ||
        (full && (padded_n_mid / QK8_1 > INT_MAX ||
                  (uint64_t)n_hits * (padded_n_mid / QK8_1) > INT_MAX ||
                  (uint64_t)node->n_out * n_hits > INT_MAX ||
                  down_type_size == 0 ||
                  down_pool->expert_size % down_type_size != 0 ||
                  ggml_row_size((ggml_type)down_pool->wtype, n_out) !=
                      down_pool->expert_size / (size_t)node->n_out ||
                  (uint64_t)(down_pool->expert_size / down_type_size) *
                      down_pool->n_slots > INT_MAX))) {
        return 0;
    }

    if (n_in > INT64_MAX / activation_rows ||
        (uint64_t)n_in * activation_rows > SIZE_MAX / sizeof(float) ||
        n_out > INT64_MAX / n_hits ||
        (uint64_t)n_out * n_hits > SIZE_MAX / sizeof(float) ||
        (full && (node->n_out > INT64_MAX / n_hits ||
                  (uint64_t)node->n_out * n_hits > SIZE_MAX / sizeof(float) ||
                  (uint64_t)n_hits * (padded_n_mid / QK8_1) >
                      SIZE_MAX / sizeof(block_q8_1))) ||
        (uint64_t)activation_rows * (padded_n_in / QK8_1) >
            SIZE_MAX / sizeof(block_q8_1)) {
        return 0;
    }
    const bool use_activation_map =
        session.config.force_dedicated_mmv || !modulo_activation;
    const size_t id_arrays = 1 + (fused ? 1 : 0) + (full ? 1 : 0) +
        (use_activation_map ? 1 : 0);
    const size_t ids_bytes = (size_t)n_hits * sizeof(int32_t) * id_arrays;
    const size_t act_bytes = (size_t)activation_rows * n_in * sizeof(float);
    if (ids_bytes > SIZE_MAX - act_bytes) {
        return 0;
    }
    const size_t input_bytes = ids_bytes + act_bytes;
    size_t q8_bytes =
        (size_t)activation_rows * (padded_n_in / QK8_1) * sizeof(block_q8_1);
    if (full) {
        q8_bytes = std::max(q8_bytes,
                (size_t)n_hits * (padded_n_mid / QK8_1) * sizeof(block_q8_1));
    }
    const size_t final_bytes = (size_t)n_hits * node->n_out * sizeof(float);
    const size_t out_bytes = std::max(
            (size_t)n_hits * n_out * sizeof(float), final_bytes);

    const size_t desired_caps[] = {
        moe_cache_growth_capacity(device.d_input_cap, input_bytes),
        moe_cache_growth_capacity(device.act_q8_cap, q8_bytes),
        moe_cache_growth_capacity(device.d_out_cap, out_bytes),
    };
    size_t scratch_bytes = 0;
    for (size_t capacity : desired_caps) {
        if (capacity == 0 || capacity > SIZE_MAX - scratch_bytes) {
            std::lock_guard<std::mutex> lock(session.mu);
            device.dispatch_failures++;
            return 0;
        }
        scratch_bytes += capacity;
    }
    {
        std::lock_guard<std::mutex> lock(session.mu);
        if (scratch_bytes > device.budget_limit ||
            device.allocated_bytes > device.budget_limit - scratch_bytes) {
            device.dispatch_failures++;
            return 0;
        }
    }

    if (!moe_cache_grow_host(device, (void **)&device.h_input, device.h_input_cap,
                             input_bytes, "input host allocation") ||
        !moe_cache_grow_device(device, (void **)&device.d_input, device.d_input_cap,
                               input_bytes, "input device allocation") ||
        !moe_cache_grow_device(device, &device.d_act_q8, device.act_q8_cap,
                               q8_bytes, "q8 activation allocation") ||
        !moe_cache_grow_device(device, (void **)&device.d_out, device.d_out_cap,
                               out_bytes, "output device allocation") ||
        !moe_cache_grow_host(device, (void **)&device.h_out, device.h_out_cap,
                             final_bytes, "output host allocation")) {
        std::lock_guard<std::mutex> lock(session.mu);
        device.dispatch_failures++;
        device.dead.store(true);
        return 0;
    }

    int32_t * h_ids = (int32_t *)device.h_input;
    float * h_act = (float *)(device.h_input + ids_bytes);
    int32_t * d_ids = (int32_t *)device.d_input;
    float * d_act = (float *)(device.d_input + ids_bytes);
    for (int index = 0; index < n_hits; index++) {
        h_ids[index] = slot_indices[index];
        if (fused) {
            h_ids[n_hits + index] = gate_slot_indices[index];
        }
        if (full) {
            h_ids[2 * n_hits + index] = down_slot_indices[index];
        }
        if (use_activation_map) {
            h_ids[(full ? 3 : fused ? 2 : 1) * n_hits + index] =
                activation_indices[index];
        }
    }
    for (int index = 0; index < activation_rows; index++) {
        memcpy(h_act + (size_t)index * n_in,
               unique_act_rows[index], n_in * sizeof(float));
    }

    (void)cudaGetLastError();
    bool ok = true;
    for (int i = 0; i < node->n_stream_stage_copies && ok; ++i) {
        ok = moe_cache_cuda_ok(device, moe_zc_memcpy_h2d_async(
                pool.slab + (size_t)node->stream_stage_slots[i]*pool.expert_size,
                node->stream_stage_sources[i], pool.expert_size, device.compute_stream),
                "stream expert staging", true);
    }
    // This short down projection underutilizes the generic channel
    // kernel. Keep its resident rows on the cache's warp-per-row path.
    const bool dedicated = !fused && moe_cache_sm86_pq2_projection(*node) && n_in == 640 &&
        session.config.dedicated_down_mmv != 0;
    // The short Q2 down projection benefits from the dedicated MMV on
    // SM86 and consumer Blackwell. Leave unmeasured shapes and architectures alone.
    const int down_cc = ggml_cuda_info().devices[device.logical].cc;
    const bool dedicated_down = full && (session.config.dedicated_down_mmv >= 0
        ? session.config.dedicated_down_mmv != 0
        : (down_cc == 860 || down_cc == GGML_CUDA_CC_BLACKWELL) &&
          ggml_type_is_q2_0((ggml_type) down_pool->wtype) && n_out == 640 && node->n_out == 2560);
    ggml_cuda_moe_cache_mmv_path down_mmv_path =
        ggml_cuda_moe_cache_mmv_path::generic;
    auto enqueue = [&]() {
        bool ok;
        if (moe_cache_zero_copy_input() && input_bytes % sizeof(uint32_t) == 0) {
            const int n = int(input_bytes/sizeof(uint32_t));
            moe_cache_input_copy<<<std::min(64, (n + 255)/256), 256, 0, device.compute_stream>>>(
                    (const uint32_t *) device.h_input, (uint32_t *) device.d_input, n);
            ok = moe_cache_cuda_ok(device, cudaPeekAtLastError(), "input upload", true);
        } else {
            ok = moe_cache_cuda_ok(device, cudaMemcpyAsync(
                    device.d_input, device.h_input, input_bytes,
                    cudaMemcpyHostToDevice, device.compute_stream), "input upload", true);
        }
        if (!ok) return false;
        if (!exl3) {
            quantize_row_q8_1_cuda(
                    d_act, nullptr, device.d_act_q8, (ggml_type)wtype,
                    n_in, n_in, (int64_t)activation_rows * n_in,
                    (int64_t)activation_rows * n_in, padded_n_in,
                    activation_rows, 1, 1, device.compute_stream);
            ok = moe_cache_cuda_ok(
                    device, cudaPeekAtLastError(), "activation quantization", true);
        }
        if (!ok) return false;
        if (exl3) {
            ggml_cuda_exl3_cache_mmv(pool.slab, (ggml_type)wtype, d_act, d_ids,
                use_activation_map ? d_ids+n_hits : nullptr, device.d_out,
                int(n_in), int(n_out), pool.expert_size, n_hits, activation_rows, device.compute_stream);
        } else if (fused) {
            ggml_cuda_moe_cache_mmv_fused(
                    pool.slab, gate_pool->slab, (ggml_type)wtype,
                    (const char *)device.d_act_q8,
                    d_ids, d_ids + n_hits,
                    use_activation_map ? d_ids + (full ? 3 : 2) * n_hits : nullptr,
                    device.d_out, n_in, n_out,
                    (int64_t)pool.expert_size, n_hits, activation_rows,
                    up_min, up_max, gate_min, gate_max,
                    device.compute_stream);
        } else {
            (void)ggml_cuda_moe_cache_mmv(
                    pool.slab, (ggml_type)wtype,
                    (const char *)device.d_act_q8, d_ids,
                    use_activation_map ? d_ids + n_hits : nullptr,
                    device.d_out, n_in, n_out, pool.n_slots,
                    (int64_t)pool.expert_size, n_hits, activation_rows,
                    dedicated, device.compute_stream);
        }
        ok = moe_cache_cuda_ok(
                device, cudaPeekAtLastError(), "expert matvec launch", true);
        if (!ok || !full) return ok;
        quantize_row_q8_1_cuda(
                device.d_out, nullptr, device.d_act_q8, (ggml_type)wtype,
                n_out, n_out, (int64_t)n_hits * n_out,
                (int64_t)n_hits * n_out, padded_n_mid,
                n_hits, 1, 1, device.compute_stream);
        ok = moe_cache_cuda_ok(
                device, cudaPeekAtLastError(), "intermediate activation quantization", true);
        if (!ok) return false;
        down_mmv_path = ggml_cuda_moe_cache_mmv(
                down_pool->slab, (ggml_type)down_pool->wtype,
                (const char *)device.d_act_q8, d_ids + 2 * n_hits,
                nullptr, device.d_out, n_out, node->n_out,
                down_pool->n_slots, (int64_t)down_pool->expert_size,
                n_hits, n_hits, dedicated_down,
                device.compute_stream);
        ok = moe_cache_cuda_ok(
                device, cudaPeekAtLastError(), "down expert matvec launch", true);
        return ok;
    };

    if (ok && moe_cache_dispatch_graph() && node->n_stream_stage_copies == 0 && !exl3) {
        const std::array<uint64_t, 20> key = {
            (uint64_t)(uintptr_t)pool.slab,
            (uint64_t)(uintptr_t)(fused ? gate_pool->slab : nullptr),
            (uint64_t)(uintptr_t)(full ? down_pool->slab : nullptr),
            (uint64_t)(uintptr_t)device.h_input, (uint64_t)(uintptr_t)device.d_input,
            (uint64_t)(uintptr_t)device.d_act_q8, (uint64_t)(uintptr_t)device.d_out,
            (uint64_t)wtype, (uint64_t)(full ? down_pool->wtype : -1),
            (uint64_t)n_in, (uint64_t)n_out, (uint64_t)node->n_out,
            (uint64_t)n_hits, (uint64_t)activation_rows,
            (uint64_t)(use_activation_map | fused << 1 | full << 2 |
                       dedicated << 3 | dedicated_down << 4),
            (uint64_t)pool.expert_size, (uint64_t)(full ? down_pool->expert_size : 0),
            (uint64_t)pool.n_slots << 32 | (uint64_t)(full ? down_pool->n_slots : 0),
            (uint64_t)fp32_to_bits(up_min) << 32 | fp32_to_bits(up_max),
            (uint64_t)fp32_to_bits(gate_min) << 32 | fp32_to_bits(gate_max),
        };
        auto it = device.dispatch_graphs.find(key);
        if (it == device.dispatch_graphs.end()) {
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            ok = moe_cache_cuda_ok(device, cudaStreamBeginCapture(device.compute_stream,
                        cudaStreamCaptureModeThreadLocal), "dispatch graph capture", true);
            if (ok) {
                const bool enqueued = enqueue();
                ok = moe_cache_cuda_ok(device, cudaStreamEndCapture(device.compute_stream, &graph),
                        "dispatch graph capture end", true) && enqueued;
            }
            ok = ok && moe_cache_cuda_ok(device, cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0),
                    "dispatch graph instantiate", true);
            if (graph) {
                cudaGraphDestroy(graph);
            }
            if (ok) {
                it = device.dispatch_graphs.emplace(key, moe_cache_device::dispatch_graph{
                        exec, down_mmv_path == ggml_cuda_moe_cache_mmv_path::dedicated}).first;
            }
        }
        if (ok) {
            ok = moe_cache_cuda_ok(device, cudaGraphLaunch(it->second.exec, device.compute_stream),
                    "dispatch graph launch", true);
            down_mmv_path = it->second.dedicated_down
                ? ggml_cuda_moe_cache_mmv_path::dedicated : ggml_cuda_moe_cache_mmv_path::generic;
        }
    } else if (ok) {
        ok = enqueue();
    }

    if (!ok) {
        cudaStreamSynchronize(device.compute_stream);
        std::lock_guard<std::mutex> lock(session.mu);
        device.dispatch_failures++;
        return 0;
    }

    device.activation_dedup += n_hits - activation_rows;
    if (full && down_mmv_path == ggml_cuda_moe_cache_mmv_path::dedicated) {
        device.dedicated_down_mmv_dispatches++;
    }
    node->dispatched = true;
    return 1;
}

static int moe_cache_dispatch(
        void * opaque, int wtype, int64_t n_in, int64_t n_out, int n_hits,
        const int32_t * slot_indices, const float * const * act_rows) {
    return moe_cache_dispatch_internal(
            opaque, wtype, n_in, n_out, n_hits,
            slot_indices, act_rows, nullptr, nullptr, nullptr, nullptr, -1,
            0.0f, 0.0f, 0.0f, 0.0f);
}

static bool moe_cache_collect_preflight(
        const moe_cache_node & node, int n_hits,
        float * const * dst_rows, int64_t n_out,
        const int * row_indices, int n_dst_rows) {
    const int pins_per_hit = node.host_base3 ? 3 : node.host_base2 ? 2 : 1;
    if (node.composite || !node.dispatched || n_hits <= 0 ||
        n_hits > moe_cache_node_rows_max ||
        n_hits * pins_per_hit != node.n_pins ||
        !dst_rows || n_out != node.n_out) {
        return false;
    }
    for (int row = 0; row < n_hits; row++) {
        const int dst = row_indices ? row_indices[row] : row;
        if (dst < 0 || (row_indices && dst >= n_dst_rows) || !dst_rows[dst]) {
            return false;
        }
    }
    return true;
}

static bool moe_cache_collect_enqueue(moe_cache_node & node, int n_hits) {
    moe_cache_session & session = *node.session;
    moe_cache_device & device = *node.device;

    bool ok = !device.dead.load() && !moe_cache_fail(session, "collect");
    if (ok) {
        // CUDA memory copies may use a stream owned by a non-current device.
        // finish() selects the device before synchronizing that stream.
        const size_t bytes =
            (size_t)n_hits * node.n_out * sizeof(float);
        ok = moe_cache_cuda_ok(device, cudaMemcpyAsync(
                device.h_out, device.d_out, bytes,
                cudaMemcpyDeviceToHost, device.compute_stream),
                "output download", true);
    }
    return ok;
}

static bool moe_cache_collect_finish(moe_cache_node & node, bool ok) {
    moe_cache_session & session = *node.session;
    moe_cache_device & device = *node.device;
    ggml_cuda_set_device(device.logical);

    if (ok) {
        ok = moe_cache_cuda_ok(
                device, cudaStreamSynchronize(device.compute_stream),
                "output synchronization", true);
    } else {
        cudaStreamSynchronize(device.compute_stream);
    }
    node.dispatched = false;

    {
        std::lock_guard<std::mutex> lock(session.mu);
        if (!ok) {
            device.collect_failures++;
        }
        device.collect_calls++;
        if (session.config.stats_every > 0 &&
            device.collect_calls % session.config.stats_every == 0) {
            moe_cache_log_stats(device);
        }
    }
    return ok;
}

static void moe_cache_collect_scatter(
        const moe_cache_node & node, int n_hits, float * const * dst_rows,
        const int * row_indices) {
    for (int row = 0; row < n_hits; row++) {
        const int dst = row_indices ? row_indices[row] : row;
        memcpy(dst_rows[dst],
               node.device->h_out + (size_t)row * node.n_out,
               node.n_out * sizeof(float));
    }
}

struct moe_cache_device_rows { int rows[64]; };

static __global__ void moe_cache_output_scatter(const float * source, float * destination,
        int64_t columns, moe_cache_device_rows map) {
    const int row = blockIdx.y;
    for (int64_t col = int64_t(blockIdx.x)*blockDim.x + threadIdx.x;
            col < columns; col += int64_t(gridDim.x)*blockDim.x) {
        destination[int64_t(map.rows[row])*columns + col] = source[int64_t(row)*columns + col];
    }
}

// expert-parallel rows land in mapped host rows off-device and in the destination on its own
// device; null when they must download row by row
static float * moe_cache_async_target(const moe_cache_scope_frame & frame, const moe_cache_device & device) {
    if (frame.output.device != device.logical) {
        return moe_cache_zero_copy_output() ? moe_cache_host_mapped(frame.output.source->data) : nullptr;
    }
    return (float *) frame.output.destination->data;
}

static bool moe_cache_record_output_event(moe_cache_device & device) {
    if (!device.out_event && !moe_cache_cuda_ok(device,
            cudaEventCreateWithFlags(&device.out_event, cudaEventDisableTiming), "output event", true)) {
        return false;
    }
    return moe_cache_cuda_ok(device, cudaEventRecord(device.out_event, device.compute_stream),
            "output event record", true);
}

// every child row maps to a distinct row of the bound output, so the children can hand off by event
static bool moe_cache_async_eligible(const moe_cache_node & node, const moe_cache_scope_frame * frame,
        int n_hits, float * const * dst_rows, int64_t n_out) {
    const ggml_tensor * source = frame ? frame->output.source : nullptr;
    if (!source || !moe_cache_async_output() || !moe_cache_multi_async_output() || n_hits > 64 ||
            frame->output.written || source->ne[0] != n_out) {
        return false;
    }
    const uintptr_t base = (uintptr_t) source->data;
    const size_t row_bytes = n_out*sizeof(float);
    const bool pinned = moe_cache_host_pinned(source->data);
    uint64_t seen = 0;
    bool eligible = true;
    for (const auto & child : node.children) {
        eligible &= child->host_base3 && (pinned || frame->output.device == child->device->logical);
        for (int i = 0; eligible && i < child->n_result_rows; ++i) {
            const uintptr_t address = (uintptr_t) dst_rows[child->row_indices[i]];
            eligible = address >= base && address - base < ggml_nbytes(source) &&
                (address - base) % row_bytes == 0 &&
                !(seen & (UINT64_C(1) << ((address - base)/row_bytes)));
            seen |= eligible ? UINT64_C(1) << ((address - base)/row_bytes) : 0;
        }
    }
    return eligible;
}

static int moe_cache_collect(
        void * opaque, int n_hits, float * const * dst_rows, int64_t n_out) {
    moe_cache_node * node = (moe_cache_node *)opaque;
    if (node && node->composite) {
        if (!node->dispatched || n_hits != node->n_result_rows ||
            !dst_rows || n_out != node->n_out) {
            return 0;
        }

        // Queue every device's result download before waiting for any one of
        // them. The expert-parallel launches are concurrent, so serializing
        // copy+wait per child needlessly puts the later downloads behind the
        // first device's completion.
        if (node->children.size() > moe_cache_expert_parallel_max) {
            return 0;
        }
        bool child_ok[moe_cache_expert_parallel_max] = {};
        for (size_t index = 0; index < node->children.size(); index++) {
            moe_cache_node * child = node->children[index].get();
            if (!child || !moe_cache_collect_preflight(
                    *child, child->n_result_rows, dst_rows, n_out,
                    child->row_indices, n_hits)) {
                node->dispatched = false;
                return 0;
            }
        }

        // The single-device staging planner also wraps its one child in a
        // composite. Preserve its physical-to-logical row map while reusing
        // the ordinary collector's device-output handoff and failure handling.
        auto * frame = moe_cache_output_frame(node->session);
        if (node->children.size() == 1 && n_hits <= 64 && frame && frame->output.source) {
            auto * child = node->children.front().get();
            float * mapped[64];
            for (int i = 0; i < child->n_result_rows; ++i) mapped[i] = dst_rows[child->row_indices[i]];
            const int ok = moe_cache_collect(child, child->n_result_rows, mapped, n_out);
            node->deferred_collect = child->deferred_collect;
            node->dispatched = false;
            return ok;
        }

        // expert-parallel children hand off by event like the one-device path: same-device
        // rows scatter into the destination, the others download into pinned host rows that the
        // consumer uploads after waiting on every child's event.
        if (moe_cache_async_eligible(*node, frame, n_hits, dst_rows, n_out)) {
            const uintptr_t base = (uintptr_t) frame->output.source->data;
            const size_t row_bytes = n_out*sizeof(float);
            uint64_t written = 0;
            bool ok = !moe_cache_fail(*node->session, "collect");
            for (const auto & child : node->children) {
                auto & device = *child->device;
                ggml_cuda_set_device(device.logical);
                ok = ok && !device.dead.load();
                const bool local = frame->output.device == device.logical;
                float * target = ok ? moe_cache_async_target(*frame, device) : nullptr;
                if (target) {
                    moe_cache_device_rows map{};
                    for (int i = 0; i < child->n_result_rows; ++i) {
                        map.rows[i] = ((uintptr_t) dst_rows[child->row_indices[i]] - base)/row_bytes;
                        written |= local ? UINT64_C(1) << map.rows[i] : 0;
                    }
                    const dim3 grid(std::min<int64_t>(32, (n_out + 255)/256), child->n_result_rows);
                    moe_cache_output_scatter<<<grid, 256, 0, device.compute_stream>>>(
                            device.d_out, target, n_out, map);
                    ok = moe_cache_cuda_ok(device, cudaPeekAtLastError(), "output scatter", true);
                } else if (ok) {
                    for (int i = 0; ok && i < child->n_result_rows; ++i) {
                        ok = moe_cache_cuda_ok(device, cudaMemcpyAsync(dst_rows[child->row_indices[i]],
                                device.d_out + i*n_out, row_bytes, cudaMemcpyDeviceToHost,
                                device.compute_stream), "output row download", true);
                    }
                }
                ok = ok && moe_cache_record_output_event(device);
            }
            if (!ok) {
                for (const auto & child : node->children) {
                    moe_cache_collect_finish(*child, false);
                }
                node->dispatched = false;
                return 0;
            }
            GGML_ASSERT(!g_pending_output && !frame->output.pending);
            node->async_out = true;
            node->deferred_collect = true;
            frame->output.pending = node;
            frame->output.written = written;
            return 1;
        }

        for (size_t index = 0; index < node->children.size(); index++) {
            child_ok[index] = moe_cache_collect_enqueue(
                    *node->children[index],
                    node->children[index]->n_result_rows);
        }
        bool ok = true;
        for (size_t index = 0; index < node->children.size(); index++) {
            child_ok[index] = moe_cache_collect_finish(
                    *node->children[index], child_ok[index]);
            ok = ok && child_ok[index];
        }
        if (ok) {
            for (const auto & child : node->children) {
                moe_cache_collect_scatter(
                        *child, child->n_result_rows,
                        dst_rows, child->row_indices);
            }
        }
        node->dispatched = false;
        return ok ? 1 : 0;
    }
    if (!node || !moe_cache_collect_preflight(
            *node, n_hits, dst_rows, n_out, nullptr, n_hits)) {
        return 0;
    }
    auto * frame = moe_cache_output_frame(node->session);
    const bool single_projection = frame && frame->output.source && !node->host_base2 &&
        frame->output.source->src[0] && frame->output.source->src[0]->data == node->host_base;
    const bool same_device = frame && frame->output.device == node->device->logical;
    // Off-device hits download straight into the host rows; that is asynchronous only when pinned.
    const bool cross_device = frame && frame->output.source && !same_device && moe_cache_async_output() &&
        moe_cache_host_pinned(frame->output.source->data);
    if (frame && frame->output.source && (node->host_base3 || single_projection) && n_hits <= 64 &&
            (same_device || cross_device) && !frame->output.written &&
            frame->output.source->ne[0] == n_out) {
        const auto * source = frame->output.source;
        const uintptr_t base = (uintptr_t) source->data;
        const size_t row_bytes = n_out*sizeof(float);
        moe_cache_device_rows map{};
        uint64_t written = 0;
        bool eligible = true;
        for (int row = 0; row < n_hits; ++row) {
            const uintptr_t address = (uintptr_t) dst_rows[row];
            if (address < base || address - base >= ggml_nbytes(source) || (address - base) % row_bytes) {
                eligible = false;
                break;
            }
            const int index = (address - base)/row_bytes;
            if (written & (UINT64_C(1) << index)) { eligible = false; break; }
            map.rows[row] = index;
            written |= UINT64_C(1) << index;
        }
        if (eligible) {
            auto & device = *node->device;
            ggml_cuda_set_device(device.logical);
            bool ok = !device.dead.load() && !moe_cache_fail(*node->session, "collect");
            float * target = ok ? moe_cache_async_target(*frame, device) : nullptr;
            if (ok && (same_device || target)) {
                const dim3 grid(std::min<int64_t>(32, (n_out + 255)/256), n_hits);
                moe_cache_output_scatter<<<grid, 256, 0, device.compute_stream>>>(device.d_out, target, n_out, map);
                ok = moe_cache_cuda_ok(device, cudaPeekAtLastError(),
                        cross_device ? "output host scatter" : "output device scatter", true);
                if (cross_device) written = 0;
            } else if (ok && cross_device) {
                for (int row = 0; ok && row < n_hits; ++row) {
                    ok = moe_cache_cuda_ok(device, cudaMemcpyAsync(dst_rows[row], device.d_out + row*n_out,
                            row_bytes, cudaMemcpyDeviceToHost, device.compute_stream), "output row download", true);
                }
                // These rows arrive through the ordinary host upload, after the event.
                written = 0;
            }
            if (ok && moe_cache_async_output()) {
                ok = moe_cache_record_output_event(device);
                node->async_out = ok;
            }
            if (ok) {
                // CPU hit rows are intentionally absent. Retain ownership and
                // delay the same synchronization until output_copy, before any
                // consumer runs. The ordinary host-output route is unchanged.
                GGML_ASSERT(!g_pending_output && !frame->output.pending);
                node->deferred_collect = true;
                frame->output.pending = node;
            } else {
                ok = moe_cache_collect_finish(*node, false);
            }
            if (ok) frame->output.written = written;
            return ok ? 1 : 0;
        }
    }
    bool ok = moe_cache_collect_enqueue(*node, n_hits);
    ok = moe_cache_collect_finish(*node, ok);
    if (ok) {
        moe_cache_collect_scatter(*node, n_hits, dst_rows, nullptr);
    }
    return ok ? 1 : 0;
}

static void moe_cache_end(void * opaque) {
    std::unique_ptr<moe_cache_node> node((moe_cache_node *)opaque);
    if (!node) {
        return;
    }
    if (node->deferred_collect) {
        GGML_ASSERT(!g_pending_output);
        g_pending_output = std::move(node);
        return;
    }

    if (node->composite) {
        for (auto & child : node->children) {
            moe_cache_end(child.release());
        }
        node->children.clear();
        node->dispatched = false;
    } else if (node->dispatched) {
        ggml_cuda_set_device(node->device->logical);
        moe_cache_cuda_ok(
                *node->device, cudaStreamSynchronize(node->device->compute_stream),
                "end synchronization", true);
        node->dispatched = false;
    }

    moe_cache_session & session = *node->session;
    const bool trim = node->device && node->device->dead.load();
    {
        std::lock_guard<std::mutex> lock(session.mu);
        for (int index = 0; index < node->n_pins; index++) {
            const moe_cache_pin & pin = node->pins[index];
            if (pin.pool && pin.slot >= 0 && pin.slot < pin.pool->n_slots) {
                moe_cache_slot & slot = pin.pool->slots[pin.slot];
                if (slot.readers > 0) {
                    slot.readers--;
                }
            }
        }
        if (node->owns_active) {
            for (const void * base : {
                    node->host_base, node->host_base2, node->host_base3}) {
                if (!base) {
                    continue;
                }
                auto source = session.active_sources.find(base);
                if (source != session.active_sources.end() &&
                    --source->second.references == 0) {
                    session.active_sources.erase(source);
                }
            }
            session.active_nodes--;
            session.idle_cv.notify_all();
        }
    }
    if (trim && node->dispatch_lock.owns_lock()) {
        node->dispatch_lock.unlock();
        moe_cache_trim_session(session, node->device->physical);
    }
}

static void moe_cache_retire_pending() {
    if (!g_pending_output) return;
    auto owner = std::move(g_pending_output);
    // The one-device composite owns source leases; its child owns slot pins
    // and the dispatch lock. Keep both alive until the stream is finished.
    // A multi-device composite hands off itself.
    auto * producer = owner->composite && owner->children.size() == 1
        ? owner->children.front().get() : owner.get();
    GGML_ASSERT(producer->deferred_collect && producer->dispatched);
    if (producer->async_done) {
        CUDA_CHECK(cudaEventSynchronize(producer->async_done));
        for (int i = 0; i < producer->n_async_done_more; ++i) {
            CUDA_CHECK(cudaEventSynchronize(producer->async_done_more[i]));
        }
        producer->n_async_done_more = 0;
    } else if (producer->async_consumer) {
        // The consumer may still be uploading host rows the next evaluation reuses.
        CUDA_CHECK(cudaStreamSynchronize(producer->async_consumer));
    }
    bool ok = !moe_cache_fail(*producer->session, "collect-retire");
    if (producer->composite) {
        for (const auto & child : producer->children) {
            ok = moe_cache_collect_finish(*child, ok) && ok;
        }
        producer->dispatched = false;
    } else {
        ok = moe_cache_collect_finish(*producer, ok);
    }
    bool found = false;
    for (auto & frame : g_session_stack) {
        if (frame.output.pending == producer) {
            frame.output.pending = nullptr;
            frame.output.failed = !ok;
            found = true;
        }
    }
    // A consumed handoff already left its frame; a late failure aborts in collect_finish.
    GGML_ASSERT(found || producer->async_consumer || producer->async_done);
    producer->async_out = false;
    producer->async_consumer = nullptr;
    producer->async_done = nullptr;
    producer->deferred_collect = false;
    owner->deferred_collect = false;
    moe_cache_end(owner.release());
}

// Called under session.mu and the device dispatch lock. Retire a few unpinned
// resident slots once; they remain accounted in the slab but are never LRU keys.
static bool moe_cache_stream_stage_reserve(moe_cache_device & device, moe_cache_pool & pool, int count) {
    if (pool.covers_all_entries || count > moe_cache_stream_stage_slots_max || pool.n_slots < 2*count) return false;
    while (pool.n_stream_stage_slots < count) {
        // Staging outlives scratch_prepare, so it never uses a slot the compute buffer can take back.
        int slot = -1;
        for (size_t i = pool.free_slots.size(); i-- > 0;) {
            if (pool.free_slots[i] < pool.first_shared) {
                slot = pool.free_slots[i];
                pool.free_slots[i] = pool.free_slots.back();
                pool.free_slots.pop_back();
                break;
            }
        }
        if (slot < 0) {
            slot = pool.lru_head;
            while (slot >= 0 && (pool.slots[slot].readers != 0 || slot >= pool.first_shared ||
                    moe_cache_route_get(device, pool.slots[slot].key.tensor))) slot = pool.slots[slot].next;
            if (slot < 0) return false;
            moe_cache_slot_reset(pool, slot, false);
            device.evictions++;
        }
        pool.stream_stage_slots[pool.n_stream_stage_slots++] = slot;
    }
    return true;
}

static bool moe_cache_stream_stage_source(moe_cache_device & device, const void * base) {
#if !defined(GGML_USE_HIP)
    return moe_cache_source_registered(device, base);
#else
    (void)device; (void)base;
    return false;
#endif
}

static void * moe_cache_fused_plan_expert_parallel(
        moe_cache_session & session,
        const ggml_moe_cache_tensor_desc * up,
        const ggml_moe_cache_tensor_desc * gate,
        const ggml_moe_cache_tensor_desc * down,
        int layer, int glu_op, float up_min, float up_max,
        float gate_min, float gate_max,
        const int32_t * ids, int n_ids, int64_t n_tokens,
        const float * const * act_rows, uint64_t * hit_mask, int stage_experts = 0) {
    if (!down || session.devices.empty()) {
        return nullptr;
    }

    const size_t up_tensor_size = (size_t)up->n_expert * up->expert_size;
    const size_t down_tensor_size = (size_t)down->n_expert * down->expert_size;
    moe_cache_scratch up_scratch;
    moe_cache_scratch down_scratch;
    const bool profile_enabled = !session.config.profile_path.empty();
    const uint64_t profile_keys[3] = {
        profile_enabled ? moe_cache_profile_tensor_hash(
            up->name, up->expert_size, up->type, up->n_expert) : 0,
        profile_enabled ? moe_cache_profile_tensor_hash(
            gate->name, gate->expert_size, gate->type, gate->n_expert) : 0,
        profile_enabled ? moe_cache_profile_tensor_hash(
            down->name, down->expert_size, down->type, down->n_expert) : 0,
    };
    bool advise[3] = {};
    if (!session.profile_heat.empty()) {
        try {
            std::lock_guard<std::mutex> lock(session.mu);
            advise[0] = session.profile_advised.insert(up->data).second;
            advise[1] = session.profile_advised.insert(gate->data).second;
            advise[2] = session.profile_advised.insert(down->data).second;
        } catch (...) {
            advise[0] = advise[1] = advise[2] = false;
        }
    }
    if (advise[0]) {
        moe_cache_profile_advise(up->data, up->expert_size,
                moe_cache_profile_hot_experts(session, profile_keys[0]), up->n_expert);
    }
    if (advise[1]) {
        moe_cache_profile_advise(gate->data, gate->expert_size,
                moe_cache_profile_hot_experts(session, profile_keys[1]), gate->n_expert);
    }
    if (advise[2]) {
        moe_cache_profile_advise(down->data, down->expert_size,
                moe_cache_profile_hot_experts(session, profile_keys[2]), down->n_expert);
    }
    if (!moe_cache_scratch_requirements(up->n_in, up->n_out, up_scratch) ||
        !moe_cache_scratch_requirements(down->n_in, down->n_out, down_scratch)) {
        return nullptr;
    }

    struct route {
        moe_cache_device * device = nullptr;
        moe_cache_pool * pair_pool = nullptr;
        moe_cache_pool * down_pool = nullptr;
        int pair_pool_index = -1;
        int down_pool_index = -1;
        int rows[moe_cache_node_rows_max];
        int n_rows = 0;
        int n_hits = 0;
        int n_stage_rows = 0;
        int up_slots[moe_cache_node_rows_max];
        int gate_slots[moe_cache_node_rows_max];
        int down_slots[moe_cache_node_rows_max];
        const float * acts[moe_cache_node_rows_max];
        moe_cache_pin pins[3 * moe_cache_node_rows_max];
        int n_pins = 0;
        int n_stage_copies = 0;
        const void * stage_sources[moe_cache_stream_stage_slots_max] = {};
        int stage_slots[moe_cache_stream_stage_slots_max] = {};
        std::unique_lock<std::mutex> dispatch_lock;
        moe_cache_node * child = nullptr;
    };
    std::vector<route> routes;
    try {
        routes.reserve(session.devices.size());
    } catch (...) {
        return nullptr;
    }

    // Every participating device sees every tensor shape, but actual expert rows are
    // deterministically sharded below. This gives each device a correctly-sized slice
    // of every layer without replicating hot rows across all devices.
    {
        std::lock_guard<std::mutex> lock(session.mu);
        for (const auto & device_ptr : session.devices) {
            moe_cache_device & device = *device_ptr;
            if (device.dead.load() || !moe_cache_prepare_budget(device)) {
                continue;
            }
            device.scratch_reserve.input = std::max(
                    device.scratch_reserve.input,
                    std::max(up_scratch.input, down_scratch.input));
            device.scratch_reserve.q8 = std::max(
                    device.scratch_reserve.q8,
                    std::max(up_scratch.q8, down_scratch.q8));
            device.scratch_reserve.out = std::max(
                    device.scratch_reserve.out,
                    std::max(up_scratch.out, down_scratch.out));

            int up_pool = -1;
            int down_pool = -1;
            try {
                up_pool = moe_cache_discover_pool(
                        session, device, up->data, up_tensor_size,
                        up->expert_size, up->type, up->n_expert, profile_keys[0]);
                (void)moe_cache_discover_pool(
                        session, device, gate->data, up_tensor_size,
                        gate->expert_size, gate->type, gate->n_expert, profile_keys[1]);
                down_pool = moe_cache_discover_pool(
                        session, device, down->data, down_tensor_size,
                        down->expert_size, down->type, down->n_expert, profile_keys[2]);
            } catch (...) {
                device.insert_skips++;
                continue;
            }
            if (up_pool < 0 || down_pool < 0 ||
                up_pool >= (int)device.pools.size() ||
                down_pool >= (int)device.pools.size()) {
                continue;
            }
            routes.emplace_back();
            route & result = routes.back();
            result.device = &device;
            result.pair_pool = device.pools[up_pool].get();
            result.down_pool = device.pools[down_pool].get();
            result.pair_pool_index = up_pool;
            result.down_pool_index = down_pool;
        }
    }
    if (routes.empty()) {
        return nullptr;
    }

    const size_t fanout = std::min<size_t>(
            (size_t)std::max(session.config.expert_parallel, 1), routes.size());
    if (fanout < routes.size()) {
        std::vector<route> selected;
        try {
            selected.reserve(fanout);
            const size_t first = ((size_t)layer * fanout) % routes.size();
            for (size_t index = 0; index < fanout; index++) {
                selected.push_back(std::move(routes[(first + index) % routes.size()]));
            }
        } catch (...) {
            return nullptr;
        }
        routes = std::move(selected);
    }

    uint64_t weights[moe_cache_expert_parallel_max] = {};
    uint64_t weight_total = 0;
    if (moe_cache_ep_weighted() && routes.size() <= moe_cache_expert_parallel_max) {
        for (size_t index = 0; index < routes.size(); index++) {
            // the compute-buffer bytes a device's pools alias are cache capacity too
            weights[index] = (routes[index].device->budget_limit + routes[index].device->lend_bytes) >> 20;
            weight_total += weights[index];
        }
    }
    for (int row = 0; row < n_ids; row++) {
        if (ids[row] < 0 || ids[row] >= up->n_expert) {
            return nullptr;
        }
        route & selected = routes[moe_cache_ep_pick(ids[row], layer, routes.size(), weights, weight_total)];
        selected.rows[selected.n_rows++] = row;
    }

    // Lock all selected devices in physical-device order. The launches remain
    // asynchronous; holding these locks only prevents another graph from reusing a
    // device's shared scratch buffers until collect completes.
    for (route & current : routes) {
        if (current.n_rows == 0) {
            continue;
        }
        try {
            current.dispatch_lock = std::unique_lock<std::mutex>(
                    current.device->dispatch_mu, std::try_to_lock);
        } catch (...) {
            current.device->contention_bypasses++;
            return nullptr;
        }
        if (!current.dispatch_lock.owns_lock()) {
            current.device->contention_bypasses++;
            return nullptr;
        }
    }

    const void * source_bases[] = {up->data, gate->data, down->data};
    const size_t source_bytes[] = {
        up_tensor_size, up_tensor_size, down_tensor_size};
    bool active_node = false;
    {
        std::lock_guard<std::mutex> lock(session.mu);
        bool source_acquired[3] = {};
        auto acquire_source = [&](int index) {
            try {
                moe_cache_session::active_source & source =
                    session.active_sources[source_bases[index]];
                source.bytes = std::max(source.bytes, source_bytes[index]);
                source.references++;
                source_acquired[index] = true;
                return true;
            } catch (...) {
                return false;
            }
        };
        if (!acquire_source(0) || !acquire_source(1) || !acquire_source(2)) {
            for (int index = 0; index < 3; index++) {
                if (!source_acquired[index]) {
                    continue;
                }
                auto found = session.active_sources.find(source_bases[index]);
                if (found != session.active_sources.end() &&
                    --found->second.references == 0) {
                    session.active_sources.erase(found);
                }
            }
            return nullptr;
        }
        session.active_nodes++;
        active_node = true;
    }
    auto release_active = [&] {
        if (!active_node) {
            return;
        }
        std::lock_guard<std::mutex> lock(session.mu);
        for (const void * base : source_bases) {
            auto found = session.active_sources.find(base);
            if (found != session.active_sources.end() &&
                --found->second.references == 0) {
                session.active_sources.erase(found);
            }
        }
        session.active_nodes--;
        session.idle_cv.notify_all();
        active_node = false;
    };

    bool wake_worker = false;
    uint64_t mask = 0;
    {
        std::lock_guard<std::mutex> lock(session.mu);
        for (uint64_t profile_key : profile_keys) {
            moe_cache_profile_observe_locked(
                    session, profile_key, ids, n_ids, up->n_expert);
        }
        for (route & current : routes) {
            // The single-device staging route replaces the ordinary fused plan,
            // including its profile-driven prefetch. Keep EP placement unchanged.
            if (session.devices.size() == 1 && !session.profile_heat.empty()) {
                moe_cache_profile_seed_locked(
                        session, *current.device, *current.pair_pool, current.pair_pool_index,
                        up->data, profile_keys[0], up->expert_size, up->n_expert, wake_worker);
                moe_cache_profile_seed_locked(
                        session, *current.device, *current.pair_pool, current.pair_pool_index,
                        gate->data, profile_keys[1], gate->expert_size, gate->n_expert, wake_worker);
                moe_cache_profile_seed_locked(
                        session, *current.device, *current.down_pool, current.down_pool_index,
                        down->data, profile_keys[2], down->expert_size, down->n_expert, wake_worker);
            }
            int inserts_left = session.config.inserts_per_plan;
            for (int local = 0; local < current.n_rows; local++) {
                const int row = current.rows[local];
                const int32_t expert = ids[row];
                const int up_slot = moe_cache_lookup_or_queue_locked(
                        session, *current.device, *current.pair_pool,
                        current.pair_pool_index, up->data, expert,
                        up->expert_size, inserts_left, wake_worker);
                const int gate_slot = moe_cache_lookup_or_queue_locked(
                        session, *current.device, *current.pair_pool,
                        current.pair_pool_index, gate->data, expert,
                        gate->expert_size, inserts_left, wake_worker);
                const int down_slot = moe_cache_lookup_or_queue_locked(
                        session, *current.device, *current.down_pool,
                        current.down_pool_index, down->data, expert,
                        down->expert_size, inserts_left, wake_worker);
                current.device->misses += up_slot < 0;
                current.device->misses += gate_slot < 0;
                current.device->misses += down_slot < 0;
                if (up_slot < 0 || gate_slot < 0 || down_slot < 0) {
                    continue;
                }
                const int hit = current.n_hits++;
                current.rows[hit] = row;
                current.up_slots[hit] = up_slot;
                current.gate_slots[hit] = gate_slot;
                current.down_slots[hit] = down_slot;
                current.acts[hit] = act_rows[row];
                for (const moe_cache_pin pin : {
                        moe_cache_pin{current.pair_pool, up_slot},
                        moe_cache_pin{current.pair_pool, gate_slot},
                        moe_cache_pin{current.down_pool, down_slot}}) {
                    moe_cache_slot & slot = pin.pool->slots[pin.slot];
                    slot.readers++;
                    moe_cache_lru_remove(*pin.pool, pin.slot);
                    moe_cache_lru_push_back(*pin.pool, pin.slot);
                    current.pins[current.n_pins++] = pin;
                }
                mask |= UINT64_C(1) << row;
            }
            if (stage_experts > 0 && routes.size() == 1 && n_tokens >= 2 && n_tokens <= MMVQ_MAX_BATCH_SIZE &&
                current.pair_pool == current.down_pool && ggml_type_is_q2_0((ggml_type) up->type) &&
                down->type == up->type && up->expert_size == down->expert_size && up->expert_size <= 512*1024 &&
                !current.pair_pool->covers_all_entries &&
                moe_cache_stream_stage_source(*current.device, up->data) &&
                moe_cache_stream_stage_source(*current.device, gate->data) &&
                moe_cache_stream_stage_source(*current.device, down->data)) {
                for (int staged = 0; staged < stage_experts; ++staged) {
                    int best = -1, best_rows = 1;
                    for (int r = 0; r < n_ids; ++r) {
                        if (mask & (UINT64_C(1) << r)) continue;
                        int count = 0;
                        for (int j = 0; j < n_ids; ++j)
                            count += ids[j] == ids[r] && !(mask & (UINT64_C(1) << j));
                        if (count > best_rows) {best = ids[r]; best_rows = count;}
                    }
                    if (best < 0 || !moe_cache_stream_stage_reserve(
                            *current.device, *current.pair_pool, 3*(staged+1))) break;
                    const int * slots = current.pair_pool->stream_stage_slots + 3*staged;
                    const void * bases[] = {up->data, gate->data, down->data};
                    for (int k = 0; k < 3; ++k) {
                        const int copy = current.n_stage_copies++;
                        current.stage_sources[copy] = (const char *)bases[k] + (size_t)best*up->expert_size;
                        current.stage_slots[copy] = slots[k];
                    }
                    for (int r = 0; r < n_ids; ++r) {
                        if (ids[r] != best || (mask & (UINT64_C(1) << r))) continue;
                        const int hit = current.n_hits++;
                        current.n_stage_rows++;
                        current.rows[hit] = r;
                        current.up_slots[hit] = slots[0];
                        current.gate_slots[hit] = slots[1];
                        current.down_slots[hit] = slots[2];
                        current.acts[hit] = act_rows[r];
                        for (int k = 0; k < 3; ++k) {
                            current.pair_pool->slots[slots[k]].readers++;
                            current.pins[current.n_pins++] = {current.pair_pool, slots[k]};
                        }
                        mask |= UINT64_C(1) << r;
                    }
                    current.device->stream_stage_experts++;
                }
            }
            // Every lookup above bumps a hit's frequency, so without aging the
            // resident set saturates and never loses an LFU contest.
            moe_cache_freq_age_locked(session, *current.device);
        }
    }
    if (wake_worker) {
        moe_cache_wake_workers(session);
    }
    if (mask == 0) {
        release_active();
        return nullptr;
    }
    int total_hits = 0;
    for (const route & current : routes) {
        total_hits += current.n_hits;
    }
    auto release_route_pins = [&] {
        std::lock_guard<std::mutex> lock(session.mu);
        for (route & current : routes) {
            for (int index = 0; index < current.n_pins; index++) {
                const moe_cache_pin & pin = current.pins[index];
                moe_cache_slot & slot = pin.pool->slots[pin.slot];
                GGML_ASSERT(slot.readers > 0);
                slot.readers--;
            }
            current.n_pins = 0;
        }
    };

    std::unique_ptr<moe_cache_node> root(new (std::nothrow) moe_cache_node());
    if (!root) {
        release_route_pins();
        release_active();
        return nullptr;
    }
    root->session = &session;
    root->host_base = up->data;
    root->host_base2 = gate->data;
    root->host_base3 = down->data;
    root->n_out = down->n_out;
    root->n_result_rows = total_hits;
    root->composite = true;
    root->planned = true;
    std::copy(std::begin(profile_keys), std::end(profile_keys), root->profile_keys);
    active_node = false;

    size_t n_children = 0;
    for (const route & current : routes) {
        n_children += current.n_hits > 0;
    }
    try {
        root->children.reserve(n_children);
    } catch (...) {
        release_route_pins();
        moe_cache_end(root.release());
        return nullptr;
    }
    int hit_ranks[moe_cache_node_rows_max];
    int hit_rank = 0;
    for (int row = 0; row < n_ids; row++) {
        hit_ranks[row] = mask & (UINT64_C(1) << row) ? hit_rank++ : -1;
    }
    for (route & current : routes) {
        if (current.n_hits == 0) {
            continue;
        }
        std::unique_ptr<moe_cache_node> child(new (std::nothrow) moe_cache_node());
        if (!child) {
            release_route_pins();
            moe_cache_end(root.release());
            return nullptr;
        }
        child->session = &session;
        child->device = current.device;
        child->pool = current.pair_pool;
        child->down_pool = current.down_pool;
        child->pool_index = current.pair_pool_index;
        child->host_base = up->data;
        child->host_base2 = gate->data;
        child->host_base3 = down->data;
        child->expert_size = up->expert_size;
        child->n_in = up->n_in;
        child->n_mid = up->n_out;
        child->n_out = down->n_out;
        child->n_expert = up->n_expert;
        child->n_tokens = n_tokens;
        child->wtype = up->type;
        std::copy(std::begin(profile_keys), std::end(profile_keys), child->profile_keys);
        child->planned = true;
        child->owns_active = false;
        child->n_result_rows = current.n_hits;
        child->fused_pending = true;
        child->fused_hits = current.n_hits;
        child->fused_candidates = current.n_rows;
        child->glu_op = glu_op;
        child->up_min = up_min;
        child->up_max = up_max;
        child->gate_min = gate_min;
        child->gate_max = gate_max;
        child->dispatch_lock = std::move(current.dispatch_lock);
        child->n_stream_stage_copies = current.n_stage_copies;
        for (int i = 0; i < current.n_stage_copies; ++i) {
            child->stream_stage_sources[i] = current.stage_sources[i];
            child->stream_stage_slots[i] = current.stage_slots[i];
        }
        for (int local = 0; local < current.n_hits; local++) {
            child->row_indices[local] = hit_ranks[current.rows[local]];
            child->up_slots[local] = current.up_slots[local];
            child->gate_slots[local] = current.gate_slots[local];
            child->down_slots[local] = current.down_slots[local];
            child->hit_acts[local] = current.acts[local];
        }
        current.child = child.get();
        root->children.push_back(std::move(child));
    }

    {
        std::lock_guard<std::mutex> lock(session.mu);
        for (route & current : routes) {
            if (current.n_hits == 0) {
                continue;
            }
            moe_cache_node * child = current.child;
            GGML_ASSERT(current.n_pins == 3 * current.n_hits);
            for (int index = 0; index < current.n_pins; index++) {
                child->pins[child->n_pins++] = current.pins[index];
            }
            current.n_pins = 0;
            // Staged misses execute on the GPU but are not resident cache hits.
            current.device->hits += 3 * (current.n_hits - current.n_stage_rows);
            current.device->nodes++;
            current.device->fused_attempts++;
        }
    }

    root->fused_pending = true;
    *hit_mask = mask;
    return root.release();
}

static void * moe_cache_fused_plan(
        const ggml_moe_cache_tensor_desc * up,
        const ggml_moe_cache_tensor_desc * gate,
        const ggml_moe_cache_tensor_desc * down,
        int glu_op, float up_min, float up_max,
        float gate_min, float gate_max,
        const int32_t * ids, int n_ids, int64_t n_tokens,
        const float * const * act_rows, uint64_t * hit_mask) {
    moe_cache_retire_pending();
    if (hit_mask) {
        *hit_mask = 0;
    }
    if (g_session_suppressed > 0 || g_session_stack.empty() ||
        !up || !gate || !ids || !act_rows || !hit_mask ||
        !up->name || !gate->name || !up->data || !gate->data ||
        up->data == gate->data ||
        !moe_cache_tensor_name_supported(up->name) ||
        !moe_cache_tensor_name_supported(gate->name) ||
        glu_op != GGML_GLU_OP_SWIGLU ||
        std::isnan(up_min) || std::isnan(up_max) ||
        std::isnan(gate_min) || std::isnan(gate_max) ||
        up_min > up_max || gate_min > gate_max ||
        n_ids < 1 || n_ids > moe_cache_node_rows_max ||
        n_tokens < 1 || n_tokens > n_ids || n_ids % n_tokens != 0 ||
        up->expert_size != gate->expert_size ||
        up->n_in != gate->n_in || up->n_out != gate->n_out ||
        up->n_expert != gate->n_expert || up->type != gate->type ||
        up->n_in <= 0 || up->n_out <= 0 ||
        up->n_expert <= 0 ||
        up->type == GGML_TYPE_NVFP4 ||
        ggml_type_is_exl3((ggml_type)up->type) ||
        !moe_cache_type_supported((ggml_type)up->type)) {
        return nullptr;
    }
    if (down && (!down->name || !down->data ||
                 down->data == up->data || down->data == gate->data ||
                 !moe_cache_tensor_name_supported(down->name) ||
                 down->n_in != up->n_out || down->n_out != up->n_in ||
                 down->n_expert != up->n_expert ||
                 !moe_cache_type_supported((ggml_type)down->type) ||
                 ggml_type_is_exl3((ggml_type)down->type) ||
                 down->expert_size == 0 ||
                 (uint64_t)down->n_expert > SIZE_MAX / down->expert_size ||
                 ggml_row_size((ggml_type)down->type, down->n_in) == 0 ||
                 (uint64_t)down->n_out >
                     SIZE_MAX / ggml_row_size((ggml_type)down->type, down->n_in) ||
                 down->expert_size != (size_t)down->n_out *
                     ggml_row_size((ggml_type)down->type, down->n_in))) {
        return nullptr;
    }
    for (int index = 0; index < n_ids; index++) {
        if (!act_rows[index]) {
            return nullptr;
        }
    }

    moe_cache_session * session = g_session_stack.back().active;
    if (!session || session->stopping || session->dormant) {
        return nullptr;
    }
    const bool expert_parallel = session->config.expert_parallel &&
        session->devices.size() >= 2;
    if (expert_parallel && !down) {
        return nullptr;
    }
    moe_cache_log_configuration(*session);
    if (up->expert_size < ggml_moe_cache_effective_min_expert_bytes(up->type,
            session->config.min_expert_explicit, session->config.min_expert_bytes)) {
        return nullptr;
    }
    if (n_tokens > session->config.max_batch) {
        bool expected = false;
        if (session->batch_bypass_announced.compare_exchange_strong(expected, true)) {
            MOE_CACHE_LOG("[moe-cache] bypassing %lld-token fused node above max-batch=%d; increase the limit only when decode or speculative batches benefit on this hardware\n",
                    (long long)n_tokens, session->config.max_batch);
        }
        return nullptr;
    }

    const size_t row_size = ggml_row_size((ggml_type)up->type, up->n_in);
    if (row_size == 0 || (uint64_t)up->n_out > SIZE_MAX / row_size ||
        up->expert_size != (size_t)up->n_out * row_size ||
        (uint64_t)up->n_expert > SIZE_MAX / up->expert_size) {
        return nullptr;
    }
    const size_t tensor_size = (size_t)up->n_expert * up->expert_size;
    const size_t down_tensor_size = down
        ? (size_t)down->n_expert * down->expert_size : 0;

    int up_layer = -1;
    int gate_layer = -1;
    int down_layer = -1;
    if (!moe_cache_layer_number(up->name, up_layer) ||
        !moe_cache_layer_number(gate->name, gate_layer) ||
        up_layer != gate_layer ||
        (down && (!moe_cache_layer_number(down->name, down_layer) ||
                  down_layer != up_layer))) {
        return nullptr;
    }

    bool stream_stage = false;
#if !defined(GGML_USE_HIP)
    // Small speculative Q2 batches on consumer Ampere and Blackwell use the
    // same full-FFN planner for resident and transient experts, without changing
    // the existing multi-device routing or larger prompt-processing batches.
    stream_stage = down && session->devices.size() == 1 && n_tokens <= MMVQ_MAX_BATCH_SIZE &&
        ggml_type_is_q2_0((ggml_type) up->type) && down->type == up->type &&
        up->expert_size == down->expert_size && up->expert_size <= 512*1024 &&
        (ggml_cuda_info().devices[session->devices.front()->logical].cc == 860 ||
         ggml_cuda_info().devices[session->devices.front()->logical].cc == GGML_CUDA_CC_BLACKWELL);
#endif
    if (down && (expert_parallel || stream_stage)) {
        if (!expert_parallel) {
            std::lock_guard<std::mutex> lock(session->mu);
            const auto & device = *session->devices.front();
            const int up_index = moe_cache_find_pool(device, up->expert_size, up->type);
            const int down_index = moe_cache_find_pool(device, down->expert_size, down->type);
            if (up_index < 0 || down_index < 0 ||
                !device.pools[up_index]->slab || !device.pools[down_index]->slab) return nullptr;
        }
        return moe_cache_fused_plan_expert_parallel(
                *session, up, gate, down, up_layer, glu_op,
                up_min, up_max, gate_min, gate_max,
                ids, n_ids, n_tokens, act_rows, hit_mask, stream_stage ? moe_cache_stream_stage_max : 0);
    }

    const bool profile_enabled = !session->config.profile_path.empty();
    const uint64_t profile_keys[3] = {
        profile_enabled ? moe_cache_profile_tensor_hash(
            up->name, up->expert_size, up->type, up->n_expert) : 0,
        profile_enabled ? moe_cache_profile_tensor_hash(
            gate->name, gate->expert_size, gate->type, gate->n_expert) : 0,
        profile_enabled && down ? moe_cache_profile_tensor_hash(
            down->name, down->expert_size, down->type, down->n_expert) : 0,
    };

    std::unique_ptr<moe_cache_node> node(new (std::nothrow) moe_cache_node());
    if (!node) {
        return nullptr;
    }

    moe_cache_device * selected = nullptr;
    moe_cache_pool * pool = nullptr;
    moe_cache_pool * down_pool = nullptr;
    int pool_index = -1;
    int down_pool_index = -1;
    {
        std::lock_guard<std::mutex> lock(session->mu);
        if (session->stopping || session->dormant) {
            return nullptr;
        }

        auto route_for = [&](const void * tensor) {
            const auto tensor_route = session->tensor_devices.find(tensor);
            if (tensor_route != session->tensor_devices.end()) {
                return tensor_route->second;
            }
            const auto layer_route = session->layer_devices.find(up_layer);
            return layer_route != session->layer_devices.end()
                ? layer_route->second : -1;
        };
        const int up_device = route_for(up->data);
        const int gate_device = route_for(gate->data);
        const int down_device = down ? route_for(down->data) : up_device;
        if (up_device < 0 || up_device != gate_device ||
            up_device != down_device) {
            return nullptr;
        }
        for (const auto & device_ptr : session->devices) {
            if (device_ptr->physical == up_device) {
                selected = device_ptr.get();
                break;
            }
        }
        if (!selected || selected->dead.load()) {
            return nullptr;
        }
        pool_index = moe_cache_find_pool(
                *selected, up->expert_size, up->type);
        if (pool_index < 0 || pool_index >= (int)selected->pools.size()) {
            return nullptr;
        }
        pool = selected->pools[pool_index].get();
        if (!pool || !pool->slab) {
            return nullptr;
        }
        if (down) {
            down_pool_index = moe_cache_find_pool(
                    *selected, down->expert_size, down->type);
            if (down_pool_index < 0 ||
                down_pool_index >= (int)selected->pools.size()) {
                return nullptr;
            }
            down_pool = selected->pools[down_pool_index].get();
            if (!down_pool || !down_pool->slab) {
                return nullptr;
            }
        }

        auto acquire_source = [&](const void * base, size_t bytes) {
            try {
                moe_cache_session::active_source & source =
                    session->active_sources[base];
                source.bytes = std::max(source.bytes, bytes);
                source.references++;
                return true;
            } catch (...) {
                return false;
            }
        };
        if (!acquire_source(up->data, tensor_size)) {
            return nullptr;
        }
        if (!acquire_source(gate->data, tensor_size)) {
            auto source = session->active_sources.find(up->data);
            if (source != session->active_sources.end() &&
                --source->second.references == 0) {
                session->active_sources.erase(source);
            }
            return nullptr;
        }
        if (down && !acquire_source(down->data, down_tensor_size)) {
            for (const void * base : {up->data, gate->data}) {
                auto source = session->active_sources.find(base);
                if (source != session->active_sources.end() &&
                    --source->second.references == 0) {
                    session->active_sources.erase(source);
                }
            }
            return nullptr;
        }
        session->active_nodes++;
    }

    auto release_active = [&] {
        std::lock_guard<std::mutex> lock(session->mu);
        for (const void * base : {up->data, gate->data,
                                  down ? down->data : nullptr}) {
            if (!base) {
                continue;
            }
            auto source = session->active_sources.find(base);
            if (source != session->active_sources.end() &&
                --source->second.references == 0) {
                session->active_sources.erase(source);
            }
        }
        session->active_nodes--;
        session->idle_cv.notify_all();
    };

    std::unique_lock<std::mutex> dispatch_lock;
    try {
        dispatch_lock = std::unique_lock<std::mutex>(
                selected->dispatch_mu, std::try_to_lock);
    } catch (...) {
        selected->contention_bypasses++;
        release_active();
        return nullptr;
    }
    if (!dispatch_lock.owns_lock()) {
        selected->contention_bypasses++;
    }
    if (!dispatch_lock.owns_lock() || selected->dead.load()) {
        release_active();
        return nullptr;
    }

    node->session = session;
    node->device = selected;
    node->pool = pool;
    node->down_pool = down_pool;
    node->pool_index = pool_index;
    node->host_base = up->data;
    node->host_base2 = gate->data;
    node->host_base3 = down ? down->data : nullptr;
    node->expert_size = up->expert_size;
    node->n_in = up->n_in;
    node->n_mid = up->n_out;
    node->n_out = down ? down->n_out : up->n_out;
    node->n_expert = up->n_expert;
    node->n_tokens = n_tokens;
    node->wtype = up->type;
    std::copy(std::begin(profile_keys), std::end(profile_keys), node->profile_keys);
    node->dispatch_lock = std::move(dispatch_lock);
    node->planned = true;

    int32_t * up_slots = node->up_slots;
    int32_t * gate_slots = node->gate_slots;
    int32_t * down_slots = node->down_slots;
    int32_t resident_up[moe_cache_node_rows_max];
    int32_t resident_gate[moe_cache_node_rows_max];
    int32_t resident_down[moe_cache_node_rows_max];
    const float ** hit_acts = node->hit_acts;
    uint64_t mask = 0;
    int hits = 0;
    int inserts_left = session->config.inserts_per_plan;
    bool wake_worker = false;
    {
        std::unique_lock<std::mutex> lock(session->mu);
        if (!session->stopping && !selected->dead.load()) {
            moe_cache_profile_seed_locked(
                    *session, *selected, *pool, pool_index, up->data,
                    node->profile_keys[0], up->expert_size, up->n_expert,
                    wake_worker);
            moe_cache_profile_seed_locked(
                    *session, *selected, *pool, pool_index, gate->data,
                    node->profile_keys[1], gate->expert_size, gate->n_expert,
                    wake_worker);
            if (down) {
                moe_cache_profile_seed_locked(
                        *session, *selected, *down_pool, down_pool_index, down->data,
                        node->profile_keys[2], down->expert_size, down->n_expert,
                        wake_worker);
            }
            moe_cache_profile_observe_locked(
                    *session, node->profile_keys[0], ids, n_ids, up->n_expert);
            moe_cache_profile_observe_locked(
                    *session, node->profile_keys[1], ids, n_ids, up->n_expert);
            if (down) {
                moe_cache_profile_observe_locked(
                        *session, node->profile_keys[2], ids, n_ids, up->n_expert);
            }
            for (int index = 0; index < n_ids; index++) {
                resident_up[index] = -1;
                resident_gate[index] = -1;
                resident_down[index] = -1;
                const int32_t expert = ids[index];
                if (expert < 0 || expert >= up->n_expert) {
                    continue;
                }
                const auto up_found = pool->map.find({up->data, expert});
                const auto gate_found = pool->map.find({gate->data, expert});
                const auto down_found = down
                    ? down_pool->map.find({down->data, expert})
                    : pool->map.end();
                if (up_found != pool->map.end() &&
                    pool->slots[up_found->second].state == moe_cache_slot_state::valid) {
                    resident_up[index] = up_found->second;
                }
                if (gate_found != pool->map.end() &&
                    pool->slots[gate_found->second].state == moe_cache_slot_state::valid) {
                    resident_gate[index] = gate_found->second;
                }
                if (down && down_found != down_pool->map.end() &&
                    down_pool->slots[down_found->second].state == moe_cache_slot_state::valid) {
                    resident_down[index] = down_found->second;
                }
                if (resident_up[index] >= 0 && resident_gate[index] >= 0 &&
                    (!down || resident_down[index] >= 0)) {
                    if (!down) {
                        selected->pair_both++;
                    }
                } else if (resident_up[index] >= 0) {
                    if (!down) {
                        selected->pair_up_only++;
                    }
                } else if (resident_gate[index] >= 0) {
                    if (!down) {
                        selected->pair_gate_only++;
                    }
                } else {
                    if (!down) {
                        selected->pair_neither++;
                    }
                }
            }

            // A full node takes the rows resident in all three tensors; the CPU
            // computes the remaining rows through down and collect() fills only
            // the hit rows, so one missing expert no longer splits the FFN.
            for (int index = 0; index < n_ids; index++) {
                if (resident_up[index] < 0 || resident_gate[index] < 0 ||
                    (down && resident_down[index] < 0)) {
                    continue;
                }
                moe_cache_slot & up_slot = pool->slots[resident_up[index]];
                moe_cache_slot & gate_slot = pool->slots[resident_gate[index]];
                up_slot.readers++;
                gate_slot.readers++;
                moe_cache_lru_remove(*pool, resident_up[index]);
                moe_cache_lru_push_back(*pool, resident_up[index]);
                moe_cache_lru_remove(*pool, resident_gate[index]);
                moe_cache_lru_push_back(*pool, resident_gate[index]);
                node->pins[node->n_pins++] = {pool, resident_up[index]};
                node->pins[node->n_pins++] = {pool, resident_gate[index]};
                up_slots[hits] = resident_up[index];
                gate_slots[hits] = resident_gate[index];
                if (down) {
                    moe_cache_slot & down_slot = down_pool->slots[resident_down[index]];
                    down_slot.readers++;
                    moe_cache_lru_remove(*down_pool, resident_down[index]);
                    moe_cache_lru_push_back(*down_pool, resident_down[index]);
                    node->pins[node->n_pins++] = {down_pool, resident_down[index]};
                    down_slots[hits] = resident_down[index];
                    selected->hits++;
                }
                hit_acts[hits] = act_rows[index];
                mask |= UINT64_C(1) << index;
                selected->hits += 2;
                hits++;
            }

            for (int index = 0; index < n_ids && hits > 0; index++) {
                if (mask & (UINT64_C(1) << index)) {
                    continue;
                }
                const int32_t expert = ids[index];
                if (expert < 0 || expert >= up->n_expert) {
                    selected->misses += 2;
                    continue;
                }

                const int up_slot = moe_cache_lookup_or_queue_locked(
                        *session, *selected, *pool, pool_index,
                        up->data, expert, up->expert_size,
                        inserts_left, wake_worker);
                if (up_slot >= 0) {
                    moe_cache_slot & slot = pool->slots[up_slot];
                    slot.readers++;
                    moe_cache_lru_remove(*pool, up_slot);
                    moe_cache_lru_push_back(*pool, up_slot);
                    selected->hits++;
                } else {
                    selected->misses++;
                }

                const int gate_slot = moe_cache_lookup_or_queue_locked(
                        *session, *selected, *pool, pool_index,
                        gate->data, expert, gate->expert_size,
                        inserts_left, wake_worker);
                if (gate_slot >= 0) {
                    moe_cache_slot & slot = pool->slots[gate_slot];
                    slot.readers++;
                    moe_cache_lru_remove(*pool, gate_slot);
                    moe_cache_lru_push_back(*pool, gate_slot);
                    selected->hits++;
                } else {
                    selected->misses++;
                }

                if (down) {
                    const int down_slot = moe_cache_lookup_or_queue_locked(
                            *session, *selected, *down_pool, down_pool_index,
                            down->data, expert, down->expert_size,
                            inserts_left, wake_worker);
                    if (down_slot >= 0) {
                        moe_cache_lru_remove(*down_pool, down_slot);
                        moe_cache_lru_push_back(*down_pool, down_slot);
                        selected->hits++;
                    } else {
                        selected->misses++;
                    }
                }

                if (up_slot >= 0) {
                    pool->slots[up_slot].readers--;
                }
                if (gate_slot >= 0) {
                    pool->slots[gate_slot].readers--;
                }
            }
            if (hits > 0) {
                selected->nodes++;
                selected->fused_attempts++;
            }
        }
    }
    if (wake_worker) {
        moe_cache_wake_workers(*session);
    }

    if (hits == 0) {
        moe_cache_end(node.release());
        return nullptr;
    }

    node->fused_pending = true;
    node->fused_hits = hits;
    node->fused_candidates = n_ids;
    node->glu_op = glu_op;
    node->up_min = up_min;
    node->up_max = up_max;
    node->gate_min = gate_min;
    node->gate_max = gate_max;
    *hit_mask = mask;
    return node.release();
}

static int moe_cache_fused_dispatch(void * opaque) {
    moe_cache_node * node = (moe_cache_node *)opaque;
    if (!node->fused_pending) {
        return node->dispatched;
    }
    node->fused_pending = false;
    if (node->composite) {
        // Keep successful children alive on failure: end() drains them before
        // releasing their pins, and collect() must not publish a partial result.
        for (const auto & child : node->children) {
            if (child != node->children.front() &&
                    moe_cache_fail(*node->session, "dispatch-after-first")) {
                std::lock_guard<std::mutex> lock(node->session->mu);
                child->device->dispatch_failures++;
                return 0;
            }
            if (!moe_cache_fused_dispatch(child.get())) {
                return 0;
            }
        }
        node->dispatched = true;
        return 1;
    }
    const bool full = node->down_pool != nullptr;
    if (!moe_cache_dispatch_internal(
            node, node->wtype, node->n_in, node->n_mid, node->fused_hits,
            node->up_slots, node->hit_acts, node->pool, node->gate_slots,
            node->down_pool, full ? node->down_slots : nullptr, node->glu_op,
            node->up_min, node->up_max, node->gate_min, node->gate_max)) {
        return 0;
    }

    std::lock_guard<std::mutex> lock(node->session->mu);
    moe_cache_device & device = *node->device;
    device.fused_rows += node->fused_hits;
    device.fused_candidates += node->fused_candidates;
    device.fused_nodes++;
    if (full) {
        device.full_fused_rows += node->fused_hits;
        device.full_fused_nodes++;
    }
    return 1;
}

static void moe_cache_invalidate_session(
        moe_cache_session & session, const void * base, size_t size) {
    std::unique_lock<std::mutex> lock(session.mu);
    session.tensor_devices.erase(base);
    for (auto & device_ptr : session.devices) {
        moe_cache_cancel_queue_locked(*device_ptr, base, size, false);
    }

    session.idle_cv.wait(lock, [&] {
        for (const auto & active : session.active_sources) {
            if (active.second.references > 0 &&
                moe_cache_ranges_overlap(active.first, active.second.bytes, base, size)) {
                return false;
            }
        }
        for (const auto & device_ptr : session.devices) {
            for (const moe_cache_job & job : device_ptr->inflight) {
                if (moe_cache_ranges_overlap(moe_cache_job_host(job), job.bytes, base, size)) {
                    return false;
                }
            }
        }
        return true;
    });

    for (auto & device_ptr : session.devices) {
        moe_cache_cancel_queue_locked(*device_ptr, base, size, false);
        moe_cache_device & device = *device_ptr;
        for (auto it = device.routes.begin(); it != device.routes.end();) {
            moe_cache_route & route = *it->second;
            if (moe_cache_ranges_overlap(route.host_base,
                    (size_t)route.n_expert * route.expert_size, base, size)) {
                const int layer = route.layer;
                device.retired_routes.push_back(std::move(it->second));
                std::lock_guard<std::mutex> route_lock(g_route_mu);
                g_routes[device.physical].erase(it->first);
                it = device.routes.erase(it);
                moe_cache_route_link_peers_locked(device, layer);
            } else {
                ++it;
            }
        }
        // EXP: no save may still read a slot reset below
        ggml_moe_tier_save_join(device.tier);
        for (auto & pool_ptr : device.pools) {
            moe_cache_pool & pool = *pool_ptr;
            for (int index = 0; index < pool.n_slots; index++) {
                moe_cache_slot & slot = pool.slots[index];
                const void * source = slot.key.expert >= 0
                    ? (const char *)slot.key.tensor +
                        (size_t)slot.key.expert * pool.expert_size
                    : nullptr;
                if (slot.state != moe_cache_slot_state::free &&
                    moe_cache_ranges_overlap(source, pool.expert_size, base, size)) {
                    moe_cache_slot_reset(pool, index, true);
                }
            }
        }
        for (auto it = device.seen_tensors.begin(); it != device.seen_tensors.end();) {
            if (moe_cache_ranges_overlap(it->first, it->second.bytes, base, size)) {
                session.tensor_devices.erase(it->first);
                for (moe_cache_shape & shape : device.shapes) {
                    if (shape.expert_size == it->second.expert_size &&
                        shape.wtype == it->second.wtype) {
                        const uint64_t entries = (uint64_t)it->second.n_expert;
                        shape.n_entries = entries <= shape.n_entries
                            ? shape.n_entries - entries : 0;
                        shape.n_tensors = std::max<int64_t>(shape.n_tensors - 1, 0);
                        if (shape.pool >= 0 && shape.pool < (int)device.pools.size()) {
                            const moe_cache_pool & pool = *device.pools[shape.pool];
                            device.pools[shape.pool]->covers_all_entries =
                                (uint64_t)(std::min(pool.n_slots, pool.first_shared) -
                                    pool.n_stream_stage_slots) >= shape.n_entries;
                        }
                        if (shape.n_tensors == 0 && shape.pool < 0) {
                            shape.finished = false;
                        }
                        break;
                    }
                }
                it = device.seen_tensors.erase(it);
                device.visits_since_new_tensor = 0;
            } else {
                ++it;
            }
        }
        for (auto it = device.demand_count.begin(); it != device.demand_count.end();) {
            const void * source = it->first.expert >= 0
                ? (const char *)it->first.tensor +
                    (size_t)it->first.expert * it->second.expert_size
                : nullptr;
            if (moe_cache_ranges_overlap(
                    source, it->second.expert_size, base, size)) {
                it = device.demand_count.erase(it);
            } else {
                ++it;
            }
        }
    }
}

static void moe_cache_invalidate(const void * base, size_t size) {
    moe_cache_retire_pending();
    if (!base || size == 0 ||
        g_session_count.load(std::memory_order_acquire) == 0) {
        return;
    }
    std::lock_guard<std::mutex> registry_lock(g_registry_mu);
    for (moe_cache_session * session : g_sessions) {
        moe_cache_invalidate_session(*session, base, size);
    }
}

static void moe_cache_slots_take_locked(
        moe_cache_session & session, std::unique_lock<std::mutex> & lock, moe_cache_device & device,
        int pool_index, int first, int last);

#if defined(GGML_USE_VMM) && !defined(GGML_USE_HIP)
static bool moe_cache_slots_busy(const moe_cache_pool & pool, int first, int last) {
    return std::any_of(pool.slots.begin() + first, pool.slots.begin() + last,
                [](const moe_cache_slot & slot) { return slot.readers != 0; }) ||
           (pool.land && std::any_of(pool.land_slots, pool.land_slots + pool.land->n,
                [&](int index) { return index >= first && index < last; })) ||
           std::any_of(pool.stream_stage_slots, pool.stream_stage_slots + pool.n_stream_stage_slots,
                [&](int index) { return index >= first && index < last; });
}

// Called under dispatch_mu and session.mu. Unmaps whole owned chunks of the device's VMM
// slabs until needed bytes are free, one chunk from the top of each pool per pass so that
// every pool loses coverage alike; returns the bytes freed. Skips chunks whose slots a
// planned node reads or the stream stage holds.
static size_t moe_cache_trim_chunks_locked(
        moe_cache_session & session, std::unique_lock<std::mutex> & lock, moe_cache_device & device,
        size_t needed) {
    constexpr size_t chunk_size = ggml_cuda_compute_vmm_chunk;
    std::vector<std::pair<char *, int>> taken; // slab, chunk
    size_t freed = 0;
    for (bool progress = true; freed < needed && progress;) {
        progress = false;
        for (int pool_index = 0; pool_index < (int)device.pools.size() && freed < needed; pool_index++) {
            moe_cache_pool & pool = *device.pools[pool_index];
            for (int chunk = (int)pool.retired_chunks.size() - 1; chunk >= 0; chunk--) {
                const int first = (int)(chunk * chunk_size / pool.expert_size);
                const int last = (int)(((chunk + 1) * chunk_size + pool.expert_size - 1) / pool.expert_size);
                if (pool.retired_chunks[chunk] || last > pool.first_shared ||
                        moe_cache_slots_busy(pool, first, last)) {
                    continue;
                }
                moe_cache_slots_take_locked(session, lock, device, pool_index, first, last);
                pool.retired_chunks[chunk] = true;
                taken.emplace_back(pool.slab, chunk);
                freed += chunk_size;
                progress = true;
                break;
            }
        }
    }
    if (taken.empty()) {
        return 0;
    }
    // Earlier kernels of this evaluation and cache copies may still read the slots.
    ggml_cuda_set_device(device.logical);
    cudaDeviceSynchronize();
    for (const auto & [slab, chunk] : taken) {
        cuMemUnmap((CUdeviceptr)slab + (size_t)chunk * chunk_size, chunk_size);
    }
    (void)cudaGetLastError();
    device.allocated_bytes -= freed;
    moe_cache_budget_allocation(device, freed, false);
    MOE_CACHE_LOG("[moe-cache] CUDA%d trimmed %zu MiB of cache chunks under allocator pressure\n",
            device.physical, freed >> 20);
    return freed;
}
#endif

static size_t moe_cache_trim_session(
        moe_cache_session & session, int physical_device, size_t needed) {
    moe_cache_retire_pending();
    moe_cache_device * selected = nullptr;
    for (auto & device_ptr : session.devices) {
        if (device_ptr->physical == physical_device) {
            selected = device_ptr.get();
            break;
        }
    }
    if (!selected) {
        return 0;
    }

    std::unique_lock<std::mutex> dispatch_lock(selected->dispatch_mu);
    std::unique_lock<std::mutex> lock(session.mu);
    size_t freed = 0;
#if defined(GGML_USE_VMM) && !defined(GGML_USE_HIP)
    if (needed != SIZE_MAX && !selected->dead.load()) {
        // Free headroom beyond every request: kernels loaded lazily and per-op scratch allocated after this
        // point need device memory too, and an exact-fit trim leaves them failing at launch.
        constexpr size_t trim_headroom = 4 * ggml_cuda_compute_vmm_chunk;
        freed = moe_cache_trim_chunks_locked(session, lock, *selected, needed + trim_headroom);
        if (freed >= needed) {
            return freed;
        }
    }
#else
    GGML_UNUSED(needed);
#endif
    selected->dead.store(true);
    moe_cache_cancel_queue_locked(*selected, nullptr, 0, true);
    moe_cache_wake_workers(session, true);
    session.idle_cv.wait(lock, [&] {
        return selected->inflight.empty();
    });

    for (const auto & pool_ptr : selected->pools) {
        if (pool_ptr->slab) {
            freed += moe_cache_pool_owned_live(*pool_ptr);
        }
    }
    freed += selected->d_out_cap + selected->d_input_cap +
             selected->act_q8_cap;
    moe_cache_route_reset_locked(*selected);
    lock.unlock();
    moe_cache_free_device(*selected);
    moe_cache_budget_unregister(*selected);

    if (freed > 0) {
        MOE_CACHE_LOG("[moe-cache] CUDA%d trimmed %zu MiB after a cache failure or allocator pressure\n",
                physical_device, freed >> 20);
    }
    return freed;
}

extern "C" size_t ggml_moe_cache_trim(int device, size_t needed) {
    // Drain before the registry mutex: an invalidator may hold it while waiting
    // for this node's retained source lease. Also avoid reacquiring dispatch_mu.
    moe_cache_retire_pending();
#if !defined(GGML_USE_HIP)
    // An invalidator can hold g_registry_mu while waiting for this thread's
    // source lease. Drain lookahead before taking that mutex during allocation
    // pressure, otherwise trim and lease release could wait for each other.
    for (auto & jobs : g_prefetch_jobs) {
        for (moe_cache_prefetch_job * job : jobs) {
            if (job) moe_cache_prefetch_drain(job);
        }
    }
#endif
    if (g_session_count.load(std::memory_order_acquire) == 0) {
        return 0;
    }
    const ggml_cuda_device_info & info = ggml_cuda_info();
    if (device < 0 || device >= info.device_count) {
        return 0;
    }
    const int physical_device = info.devices[device].physical_device;
    size_t freed = 0;
    std::lock_guard<std::mutex> registry_lock(g_registry_mu);
    // needed 0 still frees the trim's headroom once
    for (moe_cache_session * session : g_sessions) {
        if (freed > 0 && freed >= needed) {
            break;
        }
        freed += moe_cache_trim_session(*session, physical_device, needed - freed);
    }
    return freed;
}

static void moe_cache_scratch_alloc_scope(void * opaque, int enter) {
    if (opaque) {
        ggml_cuda_compute_vmm_scope(enter != 0);
    }
}

// Called under dispatch_mu and session.mu. Evicts slots [first, last) and marks them lent;
// the caller synchronizes before their memory is reused.
static void moe_cache_slots_take_locked(
        moe_cache_session & session, std::unique_lock<std::mutex> & lock, moe_cache_device & device,
        int pool_index, int first, int last) {
    moe_cache_pool & pool = *device.pools[pool_index];
    for (auto it = device.queue.begin(); it != device.queue.end();) {
        if (it->pool == pool_index && it->slot >= first && it->slot < last) {
            device.queued_bytes = it->bytes <= device.queued_bytes ? device.queued_bytes - it->bytes : 0;
            moe_cache_job_release(*it);
            moe_cache_slot_reset(pool, it->slot, false);
            it = device.queue.erase(it);
        } else {
            ++it;
        }
    }
    session.idle_cv.wait(lock, [&] {
        for (const moe_cache_job & job : device.inflight) {
            if (job.pool == pool_index && job.slot >= first && job.slot < last) {
                return false;
            }
        }
        return true;
    });
    // EXP: no save may still read a slot taken below
    ggml_moe_tier_save_join(device.tier);
    for (int index = first; index < last; index++) {
        moe_cache_slot & slot = pool.slots[index];
        GGML_ASSERT(slot.readers == 0);
        if (slot.state == moe_cache_slot_state::valid) {
            if (const moe_cache_route * route = moe_cache_route_get(device, slot.key.tensor)) {
                moe_cache_route_push_locked(device, slot.key, moe_cache_route_host_entry(*route, slot.key.expert));
            }
        }
        if (slot.state != moe_cache_slot_state::free || slot.key.expert >= 0) {
            moe_cache_slot_reset(pool, index, false);
        }
        slot.state = moe_cache_slot_state::lent;
    }
    pool.free_slots.erase(std::remove_if(pool.free_slots.begin(), pool.free_slots.end(),
            [&](int index) { return index >= first && index < last; }), pool.free_slots.end());
    pool.cooled.erase(std::remove_if(pool.cooled.begin(), pool.cooled.end(),
            [&](int index) { return index >= first && index < last; }), pool.cooled.end());
    if (!moe_cache_route_flush_locked(device)) {
        moe_cache_route_reset_locked(device);
    }
}

// Called under dispatch_mu and session.mu. Gives slots [first, last) to the compute buffer.
static void moe_cache_scratch_lend_locked(
        moe_cache_session & session, std::unique_lock<std::mutex> & lock, moe_cache_device & device,
        ggml_backend_t backend, int pool_index, int first, int last) {
    moe_cache_slots_take_locked(session, lock, device, pool_index, first, last);
    moe_cache_pool & pool = *device.pools[pool_index];
    // Earlier evaluations and cache kernels may still read the slots.
    ggml_backend_synchronize(backend);
    if (device.compute_stream) {
        cudaStreamSynchronize(device.compute_stream);
    }
    if (device.route_stream) {
        cudaStreamSynchronize(device.route_stream);
    }
    pool.lent_end = last;
    device.scratch_lends++;
    device.scratch_lent_slots += last - first;
}

// Called under dispatch_mu and session.mu. Returns slots [first, lent_end) to the cache.
static void moe_cache_scratch_reclaim_locked(
        moe_cache_device & device, ggml_backend_t backend, moe_cache_pool & pool, int first) {
    // The previous evaluation may still be writing them.
    ggml_backend_synchronize(backend);
    for (int index = pool.lent_end - 1; index >= first; index--) {
        pool.slots[index].state = moe_cache_slot_state::free;
        pool.free_slots.push_back(index);
    }
    pool.lent_end = first;
    device.scratch_reclaims++;
}

static void moe_cache_scratch_prepare(void * opaque, void * backend_opaque, ggml_backend_buffer_t buffer, size_t high_water) {
    auto session = (moe_cache_session *) opaque;
    auto backend = (ggml_backend_t) backend_opaque;
    if (!session || session->dormant.load() || !backend || !ggml_backend_is_cuda(backend) || !buffer) {
        return;
    }
    auto * ctx = (ggml_backend_cuda_context *) backend->context;
    moe_cache_device * selected = moe_cache_device_for(*session, ctx->device);
    if (!selected) {
        return;
    }
    moe_cache_device & device = *selected;
    const void * base = ggml_backend_buffer_get_base(buffer);

    std::unique_lock<std::mutex> dispatch_lock(device.dispatch_mu);
    std::unique_lock<std::mutex> lock(session->mu);
    if (session->stopping || device.dead.load()) {
        return;
    }
    if (device.scratch_base != base) {
        // A replaced compute buffer no longer shares the slab's memory: the slab keeps it alone.
        for (auto & pool_ptr : device.pools) {
            moe_cache_pool & pool = *pool_ptr;
            if (pool.shared_base) {
                moe_cache_scratch_reclaim_locked(device, backend, pool, std::min(pool.first_shared, pool.n_slots));
                pool.shared_base = nullptr;
                pool.first_shared = INT_MAX;
            }
        }
        device.scratch_base = base;
        device.scratch_size = ggml_cuda_compute_vmm_size(buffer);
    }

    for (int pool_index = 0; pool_index < (int)device.pools.size(); pool_index++) {
        moe_cache_pool & pool = *device.pools[pool_index];
        if (pool.shared_base != base) {
            continue;
        }
        // slots aliasing compute buffer bytes below high_water are the evaluation's
        const size_t used = high_water > pool.shared_offset ? high_water - pool.shared_offset : 0;
        const size_t needed = used ? (pool.owned_bytes + used + pool.expert_size - 1) / pool.expert_size : 0;
        const int target = (int)std::min<size_t>(pool.n_slots, std::max<size_t>(needed, pool.first_shared));
        if (target > pool.lent_end) {
            moe_cache_scratch_lend_locked(*session, lock, device, backend, pool_index,
                    std::max(pool.lent_end, pool.first_shared), target);
        } else if (target < pool.lent_end) {
            moe_cache_scratch_reclaim_locked(device, backend, pool, target);
        }
    }
}

void ggml_moe_cache_register(const void * owner) {
    if (ggml_moe_cache.owner && ggml_moe_cache.owner != owner) {
        return;
    }
    ggml_moe_cache.owner = owner;
    ggml_moe_cache.query_config = moe_cache_query_config;
    ggml_moe_cache.query_device = moe_cache_query_device;
    ggml_moe_cache.query_shape = moe_cache_query_shape;
    ggml_moe_cache.session_create = moe_cache_session_create;
    ggml_moe_cache.session_destroy = moe_cache_session_destroy;
    ggml_moe_cache.session_enter = moe_cache_session_enter;
    ggml_moe_cache.session_leave = moe_cache_session_leave;
    ggml_moe_cache.session_warmup = moe_cache_session_warmup;
    ggml_moe_cache.prefill_copy = moe_cache_prefill_copy;
    ggml_moe_cache.output_supported = moe_cache_output_supported;
    ggml_moe_cache.output_bind = moe_cache_output_bind;
    ggml_moe_cache.output_copy = moe_cache_output_copy;
#if !defined(GGML_USE_HIP)
    ggml_moe_cache.prefetch_supported = moe_cache_prefetch_supported;
    ggml_moe_cache.prefetch_begin = moe_cache_prefetch_begin;
    ggml_moe_cache.prefetch_end = moe_cache_prefetch_end;
#endif
    ggml_moe_cache.begin = moe_cache_begin;
    ggml_moe_cache.plan = moe_cache_plan;
    ggml_moe_cache.dispatch = moe_cache_dispatch;
    ggml_moe_cache.collect = moe_cache_collect;
    ggml_moe_cache.end = moe_cache_end;
    ggml_moe_cache.fused_plan = moe_cache_fused_plan;
    ggml_moe_cache.fused_dispatch = moe_cache_fused_dispatch;
    ggml_moe_cache.invalidate = moe_cache_invalidate;
    ggml_moe_cache.route_supported = moe_cache_route_supported;
    ggml_moe_cache.route_mapped_default = moe_cache_route_mapped_default;
    ggml_moe_cache.scratch_alloc_scope = moe_cache_scratch_alloc_scope;
    ggml_moe_cache.scratch_prepare = moe_cache_scratch_prepare;
}

#endif
