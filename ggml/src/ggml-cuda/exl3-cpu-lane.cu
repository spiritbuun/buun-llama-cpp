#include "exl3-cpu-lane.cuh"

#if defined(GGML_USE_MUSA)

exl3_lane_args ggml_cuda_exl3_lane_begin(int, ggml_type, int, int, size_t) {
    return {};
}

int32_t * ggml_cuda_exl3_miss_census(int) {
    return nullptr;
}

void ggml_cuda_exl3_lane_fetch(const exl3_lane_args &, float *, int, cudaStream_t, size_t) {
}

void ggml_cuda_exl3_lane_wait_tail(int, cudaStream_t) {
}

void ggml_cuda_exl3_lane_join(cudaStream_t) {
}

#else

#include "../ggml-backend-moe-cache.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <sched.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define LANE_PAUSE() _mm_pause()
#else
#define LANE_PAUSE() std::this_thread::yield()
#endif

// Cycles the fetch waits on the host before giving up (~10 s at 2 GHz).
static constexpr long long lane_done_timeout_cycles = 20000000000ll;
static constexpr int lane_max_slices = 8;
static constexpr int lane_max_blocks = exl3_lane_max_dim / 128;

// EXP: a timed-out wait leaves what it saw in the box's padding for the host monitor to print.
static __device__ void lane_timeout_note(const exl3_lane_box * box, uint32_t ticket, uint32_t where) {
    volatile uint32_t * pad = const_cast<volatile uint32_t *>(box->pad0);
    pad[1] = ticket;
    pad[2] = box->done;
    pad[3] = box->seq;
    __threadfence_system();
    pad[0] = where;
    __threadfence_system();
}

// Meet-land, grid (64, max_jobs): completes a met job's landing slot with the blocks the host computed,
// [cpu_low, n_block), from the expert's host bytes.
static __global__ void exl3_lane_tail(const exl3_lane_state * st, const exl3_lane_box * box, size_t expert_size, int n_block) {
    const int j = blockIdx.y;
    if (j >= st->n_job || !st->meet[j] || !st->tail[j]) {
        return;
    }
    const size_t block_n = expert_size / n_block / sizeof(int4);
    const int4 * s = (const int4 *) box->w[j];
    int4 * d = (int4 *) st->tail[j];
    const size_t lo = size_t(box->cpu_low[j]) * block_n, n = size_t(n_block) * block_n;
    const size_t step = size_t(gridDim.x) * blockDim.x;
    for (size_t i = lo + blockIdx.x * blockDim.x + threadIdx.x; i < n; i += 4 * step) {
        int4 v[4];
#pragma unroll
        for (int k = 0; k < 4; k++) {
            if (i + k * step < n) {
                v[k] = s[i + k * step];
            }
        }
#pragma unroll
        for (int k = 0; k < 4; k++) {
            if (i + k * step < n) {
                d[i + k * step] = v[k];
            }
        }
    }
}

static __global__ void exl3_lane_fetch(const exl3_lane_state * st, const exl3_lane_box * box, const float * y_host, float * y, int n) {
    const int j = blockIdx.y;
    if (j >= st->n_job) {
        return;
    }
    __shared__ int block0;
    if (threadIdx.x == 0) {
        const uint32_t ticket = st->ticket;
        const long long t0 = clock64();
        while (*(const volatile uint32_t *) &box->done != ticket) {
            if (clock64() - t0 > lane_done_timeout_cycles) {
                lane_timeout_note(box, ticket, 1);
                __trap(); // host workers stopped answering
            }
        }
        __threadfence_system();
        // a met job: the host owns the blocks from where it stopped
        block0 = st->meet[j] ? box->cpu_low[j] : st->block0[j];
    }
    __syncthreads();
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= n || col < block0 * 128) {
        return;
    }
    const float * host_value = y_host + size_t(j) * exl3_lane_max_dim + col;
#if defined(GGML_USE_HIP)
    y[size_t(st->pair[j]) * n + col] = *reinterpret_cast<const volatile float *>(host_value);
#else
    y[size_t(st->pair[j]) * n + col] = __ldcv(host_value);
#endif
}

// Peer lane: a launch without jobs still waits for its peer, which keeps the tickets in step.
static __global__ void exl3_lane_wait(const exl3_lane_state * st, const exl3_lane_box * box) {
    const uint32_t ticket = st->ticket;
    const long long t0 = clock64();
    while (*(const volatile uint32_t *) &box->done != ticket) {
        if (clock64() - t0 > lane_done_timeout_cycles) {
            lane_timeout_note(box, ticket, 2);
            __trap(); // the peer stopped answering
        }
    }
}

static bool lane_peer_mode() {
    static const bool on = getenv("GGML_EXL3_PEER_LANE") != nullptr && atoi(getenv("GGML_EXL3_PEER_LANE")) != 0;
    return on;
}

struct lane_dev {
    exl3_lane_box * box = nullptr;   // host view
    exl3_lane_box * d_box = nullptr; // device view
    char * in = nullptr;
    char * d_in = nullptr;
    float * y = nullptr;
    float * d_y = nullptr;
    exl3_lane_state * st = nullptr;
    bool failed = false;
    std::atomic<cudaStream_t> stream{nullptr}; // EXP diagnostics: the stream of the device's launches
    std::atomic<int> active{0};                // EXP diagnostics: host threads between lane_begin and lane_fetch
    cudaStream_t side = nullptr;               // meet-land: copies the host's blocks into landing slots
    cudaEvent_t fetched = nullptr;
    cudaEvent_t tail = nullptr;                // recorded after the device's last side copy
    bool tail_captured = false;                // tail was recorded inside a capture (a graph node)
    bool tail_open = false;                    // a captured side copy the capturing stream has not joined
};

struct lane_job {
    ggml_type type;
    const void * w;
    const float * x;
    const ggml_fp16_t * suh;
    const ggml_fp16_t * svh;
    float * y;
    int k, n, block0, blocks, slices, unit0;
    int rows;
    float q[2];
    int32_t sum[2];
    std::vector<float> work;
    std::vector<int32_t> splat;
    std::vector<int32_t> raw; // per (block, slice): rows * 128
    std::atomic<int> pending[lane_max_blocks];
    // meet mode: units walk the blocks from the back; each block is decided once, in order, so
    // the host's share is always a tail [cpu_low, blocks)
    bool meet;
    volatile int32_t * cpu_low;
    const volatile int32_t * gpu_next;
    std::atomic<int> decision[lane_max_blocks]; // 0 open, 1 host, 2 bus, 3 being decided
};

struct lane_host {
    std::mutex mu;
    lane_dev devs[GGML_CUDA_MAX_DEVICES];
    std::atomic<exl3_lane_box *> boxes[GGML_CUDA_MAX_DEVICES];
    bool started = false;
    int n_threads = 0;

    // The running batch, published through gen. Each phase hands out units tagged with the
    // batch (gen << 32 | unit), so a worker that wakes late never touches a newer batch.
    std::atomic<uint32_t> gen{0};
    std::atomic<uint64_t> next[2];
    std::atomic<uint64_t> done[2];
    int n_unit[2] = {};
    int n_job = 0;
    lane_job jobs[GGML_CUDA_MAX_DEVICES * exl3_lane_max_jobs];
    std::mutex wake_mu;
    std::condition_variable wake_cv;
    std::atomic<int> sleepers{0};
    // EXP diagnostics: where the leader is (0 idle, 1 phase work, 2 waiting on units) and batches done
    std::atomic<int> leader_state{0};
    std::atomic<uint64_t> leader_batches{0};
    int group = 0;
};

static int lane_env_int(const char * name, int fallback) {
    const char * value = getenv(name);
    return value ? atoi(value) : fallback;
}

// EXP GGML_EXL3_CPU_LANE_GROUPS=G: device d uses lane group d % G, each with its own leader and workers, so
// one device's batch never queues behind another's (a single group serializes the devices' launches).
// Never destroyed: detached workers may still wait on a group's condvar at exit.
static lane_host & lane_of(int device) {
    static const int groups = std::clamp(lane_env_int("GGML_EXL3_CPU_LANE_GROUPS", 1), 1, GGML_CUDA_MAX_DEVICES);
    static lane_host * const * hosts = [] {
        lane_host ** v = new lane_host *[GGML_CUDA_MAX_DEVICES];
        for (int i = 0; i < GGML_CUDA_MAX_DEVICES; ++i) {
            v[i] = new lane_host;
            v[i]->group = i;
        }
        return v;
    }();
    return *hosts[lane_peer_mode() ? 0 : device % groups];
}

// EXP GGML_EXL3_CPU_LANE_CPUS=<cpulist>, e.g. 12-23: lane thread tid runs on the tid-th cpu of the list (wraps).
// Keeps the lane's DRAM reads off the memory controllers that feed the devices' copies.
static void lane_pin(int tid) {
#if defined(__linux__)
    static const std::vector<int> cpus = [] {
        std::vector<int> cpus;
        const char * c = getenv("GGML_EXL3_CPU_LANE_CPUS");
        while (c && *c >= '0' && *c <= '9') {
            char * end;
            long lo = strtol(c, &end, 10), hi = lo;
            if (*end == '-') {
                hi = strtol(end + 1, &end, 10);
            }
            for (long i = lo; i <= hi && i < CPU_SETSIZE; i++) {
                cpus.push_back((int) i);
            }
            c = *end == ',' ? end + 1 : end;
        }
        return cpus;
    }();
    if (cpus.empty()) {
        return;
    }
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpus[tid % cpus.size()], &set);
    sched_setaffinity(0, sizeof(set), &set);
#else
    (void) tid;
#endif
}

// Share of a split matrix's output blocks the host computes; 0 = lane off.
static float lane_host_fraction() {
    static const float frac = [] {
        const char * value = getenv("GGML_EXL3_CPU_LANE");
        return value ? std::clamp((float) atof(value), 0.0f, 1.0f) : 0.0f;
    }();
    return frac;
}

// Meet mode: whether the host computes block b of the job. The first unit to reach b decides,
// after b + 1 is decided: the host takes b only if it took b + 1 and the copy has not reached b.
// cpu_low is lowered before the decision is published, so it falls in order. A copy that read
// it stale copies blocks the host also computes, which the fetch overwrites.
static bool lane_meet_claim(lane_job & j, int b) {
    std::atomic<int> & dec = j.decision[b];
    int v = 0;
    if (dec.compare_exchange_strong(v, 3, std::memory_order_acq_rel)) {
        bool host = true;
        if (b + 1 < j.blocks) {
            int next;
            while ((next = j.decision[b + 1].load(std::memory_order_acquire)) == 0 || next == 3) {
                LANE_PAUSE();
            }
            host = next == 1;
        }
        host = host && *j.gpu_next <= b;
        if (host) {
            *j.cpu_low = b;
            std::atomic_thread_fence(std::memory_order_seq_cst);
        }
        dec.store(host ? 1 : 2, std::memory_order_release);
        return host;
    }
    while ((v = dec.load(std::memory_order_acquire)) == 3) {
        LANE_PAUSE();
    }
    return v == 1;
}

static void lane_unit(lane_host & h, int phase, int u) {
    const ggml_moe_cache_exl3_int8_api & api = ggml_moe_cache_exl3_int8;
    if (phase == 0) {
        lane_job & j = h.jobs[u];
        j.work.resize(j.k);
        j.splat.resize(2 * (size_t) j.k);
        j.raw.resize((size_t) j.blocks * j.slices * 2 * 128);
        j.rows = api.prepare(j.x, j.suh, j.k, j.work.data(), j.splat.data(), j.q, j.sum);
        for (int b = j.block0; b < j.blocks; ++b) {
            j.pending[b].store(j.slices, std::memory_order_relaxed);
            j.decision[b].store(0, std::memory_order_relaxed);
        }
        return;
    }
    int ji = 0;
    while (ji + 1 < h.n_job && h.jobs[ji + 1].unit0 <= u) {
        ji++;
    }
    lane_job & j = h.jobs[ji];
    const int local = u - j.unit0;
    const int block = j.meet ? j.blocks - 1 - local / j.slices : j.block0 + local / j.slices, slice = local % j.slices;
    if (j.meet && !lane_meet_claim(j, block)) {
        return;
    }
    const int64_t tiles = j.k / 16;
    const size_t stride = (size_t) j.rows * 128;
    int32_t * first = j.raw.data() + (size_t) block * j.slices * 2 * 128;
    api.dot(j.type, j.w, j.k, j.rows, j.splat.data(), block, tiles * slice / j.slices, tiles * (slice + 1) / j.slices,
        first + slice * stride);
    if (j.pending[block].fetch_sub(1, std::memory_order_acq_rel) != 1) {
        return;
    }
    // integer sums: the slices of k add exactly
    for (int s = 1; s < j.slices; ++s) {
        for (size_t i = 0; i < stride; ++i) {
            first[i] += first[s * stride + i];
        }
    }
    api.finish(first, j.rows, j.q, j.sum, j.svh + block * 128, j.y + block * 128);
}

// Runs units of batch gen until none are left; returns false once gen is stale.
static bool lane_work(lane_host & h, uint32_t gen) {
    const uint64_t tag = (uint64_t) gen << 32;
    for (int phase = 0; phase < 2; ++phase) {
        if (phase > 0) {
            for (uint64_t d; (d = h.done[0].load(std::memory_order_acquire)) != tag + h.n_unit[0]; ) {
                if ((d >> 32) != gen) {
                    return false;
                }
                LANE_PAUSE();
            }
        }
        for (uint64_t v = h.next[phase].load(std::memory_order_acquire); ; ) {
            if ((v >> 32) != gen) {
                return false;
            }
            if ((int) (uint32_t) v >= h.n_unit[phase]) {
                break;
            }
            if (h.next[phase].compare_exchange_weak(v, v + 1, std::memory_order_acq_rel)) {
                lane_unit(h, phase, (int) (uint32_t) v);
                h.done[phase].fetch_add(1, std::memory_order_release);
                v = h.next[phase].load(std::memory_order_acquire);
            }
        }
    }
    return true;
}

static void lane_leader(lane_host & h) {
    lane_pin(h.group * h.n_threads);
    uint32_t seen[GGML_CUDA_MAX_DEVICES] = {};
    exl3_lane_box * rung[GGML_CUDA_MAX_DEVICES];
    const bool stats = getenv("GGML_EXL3_CPU_LANE_STATS") != nullptr;
    uint64_t n_batch = 0, n_jobs = 0, n_blocks = 0, n_meet = 0, meet_blocks = 0, meet_host = 0;
    double busy_us = 0.0;
    auto quiet = std::chrono::steady_clock::now();
    for (uint32_t spins = 0, gen = 0; ; ++spins) {
        int n_rung = 0;
        int n_job = 0;
        int blocks = 0;
        for (int d = 0; d < GGML_CUDA_MAX_DEVICES; ++d) {
            exl3_lane_box * box = h.boxes[d].load(std::memory_order_acquire);
            if (!box || box->seq == seen[d]) {
                continue;
            }
            seen[d] = box->seq;
            std::atomic_thread_fence(std::memory_order_acquire);
            rung[n_rung++] = box;
            const lane_dev & dev = h.devs[d];
            for (int i = 0; i < box->n_job; ++i) {
                lane_job & j = h.jobs[n_job++];
                const char * in = dev.in + (size_t) i * exl3_lane_in_bytes;
                j.type = (ggml_type) box->type;
                j.w = box->w[i];
                j.x = (const float *) in;
                j.suh = (const ggml_fp16_t *) (in + (size_t) exl3_lane_max_dim * 4);
                j.svh = (const ggml_fp16_t *) (in + (size_t) exl3_lane_max_dim * 6);
                j.y = dev.y + (size_t) i * exl3_lane_max_dim;
                j.k = box->k;
                j.n = box->n;
                j.block0 = box->block0[i];
                j.blocks = box->n / 128;
                j.meet = box->meet[i] != 0;
                j.cpu_low = &box->cpu_low[i];
                j.gpu_next = &box->gpu_next[i];
                blocks += j.blocks - j.block0;
            }
        }
        if (n_rung == 0) {
            if ((spins & 1023) == 0 && std::chrono::steady_clock::now() - quiet > std::chrono::milliseconds(20)) {
                std::this_thread::sleep_for(std::chrono::microseconds(20));
            } else {
                LANE_PAUSE();
            }
            continue;
        }
        const auto t0 = std::chrono::steady_clock::now();
        // about three units per thread, so a slow thread costs little
        const int slices = std::clamp((3 * h.n_threads + blocks - 1) / std::max(blocks, 1), 1, lane_max_slices);
        int units = 0;
        static const int meet_slices = std::clamp(lane_env_int("GGML_EXL3_CPU_LANE_MEET_SLICES", 4), 1, lane_max_slices);
        for (int i = 0; i < n_job; ++i) {
            // a met block's latency decides how far the host gets before the copy reaches it
            h.jobs[i].slices = h.jobs[i].meet ? meet_slices : slices;
            h.jobs[i].unit0 = units;
            units += (h.jobs[i].blocks - h.jobs[i].block0) * h.jobs[i].slices;
        }
        h.n_job = n_job;
        h.n_unit[0] = n_job;
        h.n_unit[1] = units;
        gen++;
        const uint64_t tag = (uint64_t) gen << 32;
        for (int phase = 0; phase < 2; ++phase) {
            h.done[phase].store(tag, std::memory_order_relaxed);
            h.next[phase].store(tag, std::memory_order_release);
        }
        h.gen.store(gen);
        if (h.sleepers.load() > 0) {
            std::lock_guard<std::mutex> lock(h.wake_mu);
            h.wake_cv.notify_all();
        }
        h.leader_state.store(1, std::memory_order_relaxed);
        lane_work(h, gen);
        h.leader_state.store(2, std::memory_order_relaxed);
        while (h.done[1].load(std::memory_order_acquire) != tag + units) {
            LANE_PAUSE();
        }
        // close the batch before the next one rewrites jobs and n_unit: a worker still holding
        // tag + units would otherwise see the new, larger n_unit, claim a unit and count it twice
        for (int phase = 0; phase < 2; ++phase) {
            h.next[phase].store(tag | 0x7fffffff, std::memory_order_release);
        }
        h.leader_state.store(0, std::memory_order_relaxed);
        h.leader_batches.fetch_add(1, std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_release);
        for (int i = 0; i < n_rung; ++i) {
            // each device waits on its own ticket, read back from the box it rang
            rung[i]->done = rung[i]->seq;
        }
        quiet = std::chrono::steady_clock::now();
        if (stats) {
            n_batch++;
            n_jobs += n_job;
            n_blocks += blocks;
            busy_us += std::chrono::duration<double, std::micro>(quiet - t0).count();
            for (int i = 0; i < n_job; ++i) {
                if (h.jobs[i].meet) {
                    n_meet++;
                    meet_blocks += h.jobs[i].blocks;
                    meet_host += h.jobs[i].blocks - *h.jobs[i].cpu_low;
                }
            }
            if ((n_batch & 8191) == 0) {
                fprintf(stderr, "exl3 cpu lane: batches=%llu jobs/batch=%.2f blocks/batch=%.1f us/batch=%.1f"
                    " met jobs=%llu host share=%.3f\n",
                    (unsigned long long) n_batch, (double) n_jobs / n_batch, (double) n_blocks / n_batch, busy_us / n_batch,
                    (unsigned long long) n_meet, meet_blocks ? (double) meet_host / meet_blocks : 0.0);
            }
        }
    }
}

// EXP: prints the lane's state when a device wait timed out or a box stayed unanswered for 2 s.
static void lane_monitor(lane_host & h) {
#if defined(__linux__)
    cpu_set_t set;
    if (sched_getaffinity(0, sizeof(set), &set) == 0) {
        fprintf(stderr, "exl3 cpu lane monitor: lane threads may run on %d cpus\n", CPU_COUNT(&set));
    }
#endif
    uint32_t stuck_seq[GGML_CUDA_MAX_DEVICES] = {};
    int stuck_ms[GGML_CUDA_MAX_DEVICES] = {};
    bool noted[GGML_CUDA_MAX_DEVICES] = {};
    for (;;) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        for (int d = 0; d < GGML_CUDA_MAX_DEVICES; ++d) {
            exl3_lane_box * box = h.boxes[d].load(std::memory_order_acquire);
            if (!box) {
                continue;
            }
            const uint32_t seq = box->seq, done = box->done, where = ((volatile uint32_t *) box->pad0)[0];
            const bool open = seq != done;
            stuck_ms[d] = open && seq == stuck_seq[d] ? stuck_ms[d] + 100 : 0;
            stuck_seq[d] = seq;
            if ((where != 0 && !noted[d]) || stuck_ms[d] == 2000) {
                noted[d] = noted[d] || where != 0;
                const uint32_t gen = h.gen.load();
                const uint64_t n0 = h.next[0].load(), d0 = h.done[0].load(), n1 = h.next[1].load(), d1 = h.done[1].load();
                fprintf(stderr, "exl3 cpu lane STALL dev %d: seq=%u done=%u n_job=%d | device note where=%u ticket=%u saw done=%u seq=%u"
                    " | leader state=%d batches=%llu gen=%u next0=%u:%u done0=%u:%u units0=%d next1=%u:%u done1=%u:%u units1=%d sleepers=%d\n",
                    d, seq, done, box->n_job, where, ((volatile uint32_t *) box->pad0)[1], ((volatile uint32_t *) box->pad0)[2],
                    ((volatile uint32_t *) box->pad0)[3], h.leader_state.load(), (unsigned long long) h.leader_batches.load(), gen,
                    (uint32_t) (n0 >> 32), (uint32_t) n0, (uint32_t) (d0 >> 32), (uint32_t) d0, h.n_unit[0],
                    (uint32_t) (n1 >> 32), (uint32_t) n1, (uint32_t) (d1 >> 32), (uint32_t) d1, h.n_unit[1], h.sleepers.load());
            }
        }
    }
}

// Spins a while after a batch (launches come in bursts), then sleeps until the leader wakes it.
static void lane_worker(lane_host & h, int spin_us, int tid) {
    lane_pin(h.group * h.n_threads + tid);
    uint32_t seen = 0;
    for (;;) {
        const auto t0 = std::chrono::steady_clock::now();
        for (uint32_t spins = 0; h.gen.load() == seen; ++spins) {
            if ((spins & 255) == 0 && std::chrono::steady_clock::now() - t0 > std::chrono::microseconds(spin_us)) {
                std::unique_lock<std::mutex> lock(h.wake_mu);
                h.sleepers++;
                h.wake_cv.wait(lock, [&] { return h.gen.load() != seen; });
                h.sleepers--;
                break;
            }
            LANE_PAUSE();
        }
        seen = h.gen.load();
        lane_work(h, seen);
    }
}

// Called with h.mu held, on the device of the launch.
static bool lane_dev_init(lane_host & h, int device) {
    lane_dev & d = h.devs[device];
    if (d.box || d.failed) {
        return d.box != nullptr;
    }
    const size_t header = GGML_PAD(sizeof(exl3_lane_box), 256);
    const size_t in_bytes = (size_t) exl3_lane_max_jobs * exl3_lane_in_bytes;
    const size_t bytes = header + in_bytes + (size_t) exl3_lane_max_jobs * exl3_lane_max_dim * sizeof(float);
    char * host = nullptr;
    char * dev = nullptr;
    if (cudaHostAlloc((void **) &host, bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
        cudaHostGetDevicePointer((void **) &dev, host, 0) != cudaSuccess ||
        cudaMalloc((void **) &d.st, sizeof(exl3_lane_state)) != cudaSuccess ||
        cudaMemset(d.st, 0, sizeof(exl3_lane_state)) != cudaSuccess) {
        (void) cudaGetLastError();
        d.failed = true;
        GGML_LOG_WARN("%s: exl3 cpu lane disabled on device %d: allocation failed\n", __func__, device);
        return false;
    }
    memset(host, 0, bytes);
    d.d_box = (exl3_lane_box *) dev;
    d.in = host + header;
    d.d_in = dev + header;
    d.y = (float *) (host + header + in_bytes);
    d.d_y = (float *) (dev + header + in_bytes);
    d.box = (exl3_lane_box *) host;
    h.boxes[device].store(d.box, std::memory_order_release);
    if (!h.started && !lane_peer_mode()) {
        h.started = true;
        h.n_threads = std::max(1, lane_env_int("GGML_EXL3_CPU_LANE_THREADS", 12));
        const int spin_us = lane_env_int("GGML_EXL3_CPU_LANE_SPIN_US", 2000);
        std::thread(lane_leader, std::ref(h)).detach();
        std::thread(lane_monitor, std::ref(h)).detach();
        for (int tid = 1; tid < h.n_threads; ++tid) {
            std::thread(lane_worker, std::ref(h), spin_us, tid).detach();
        }
        GGML_LOG_INFO("%s: exl3 cpu lane: host computes %.0f%% of a missed matrix's output blocks, %d threads\n",
            __func__, 100.0f * lane_host_fraction(), h.n_threads);
    }
    return true;
}

exl3_lane_args ggml_cuda_exl3_lane_begin(int device, ggml_type type, int k, int n, size_t expert_size) {
    static const int land_every = lane_env_int("GGML_EXL3_CPU_LANE_LAND", 0);
    // EXP GGML_EXL3_CPU_LANE_DEVICES=<bitmask>: only these devices use the lane (with MOE_TIER_NUMA=1, a device
    // whose arena sits on another node than the copying devices' arenas)
    static const int dev_mask = lane_env_int("GGML_EXL3_CPU_LANE_DEVICES", -1);
    const ggml_moe_cache_exl3_int8_api & api = ggml_moe_cache_exl3_int8;
    const bool peer = lane_peer_mode() && ggml_cuda_info().device_count > 1;
    if (lane_host_fraction() <= 0.0f || !(dev_mask >> device & 1) || (!peer && (!api.supports || !api.supports(type))) ||
        k > exl3_lane_max_dim || n > exl3_lane_max_dim || k % 128 || n % 128 || expert_size % (n / 128)) {
        return {};
    }
    lane_host & h = lane_of(device);
    lane_dev & d = h.devs[device];
    {
        std::lock_guard<std::mutex> lock(h.mu);
        if (peer && !d.box && !d.failed) {
            // every device's mailbox exists before the first launch looks for its peer's
            bool ok = true;
            for (int i = 0; i < ggml_cuda_info().device_count; ++i) {
                ggml_cuda_set_device(i);
                ok = lane_dev_init(h, i) && ok;
            }
            ggml_cuda_set_device(device);
            if (ok) {
                GGML_LOG_INFO("%s: exl3 peer lane: the next device takes %.0f%% of a missed matrix's output blocks\n",
                    __func__, 100.0f * lane_host_fraction());
            }
            for (int i = 0; !ok && i < ggml_cuda_info().device_count; ++i) {
                h.devs[i].failed = true;
            }
        }
        if (d.failed || !lane_dev_init(h, device)) {
            return {};
        }
    }
    if (d.active.fetch_add(1) != 0) {
        static std::atomic<int> warned{0};
        if (warned.fetch_add(1) < 4) {
            fprintf(stderr, "exl3 cpu lane DIAG: device %d has two launches in flight on the host at once\n", device);
        }
    }
    exl3_lane_args lane;
    lane.box = d.d_box;
    lane.st = d.st;
    lane.in = d.d_in;
    lane.y = d.d_y;
    lane.k = k;
    lane.type = type;
    lane.link_num = (int) lroundf(256.0f * (1.0f - lane_host_fraction()));
    lane.land_every = land_every;
    static const bool meet = lane_env_int("GGML_EXL3_CPU_LANE_MEET", 0) != 0;
    static const int meet_ctas = std::clamp(lane_env_int("GGML_EXL3_CPU_LANE_MEET_CTAS", 64), 1, 64);
    lane.meet = meet && !peer;
    lane.meet_ctas = meet_ctas;
    static const int meet_land = std::max(lane_env_int("GGML_EXL3_CPU_LANE_MEET_LAND", 0), 0);
    lane.meet_land = lane.meet ? meet_land : 0;
    if (peer) {
        // this device serves the one before it
        const int n_dev = ggml_cuda_info().device_count;
        const lane_dev & p = h.devs[(device + n_dev - 1) % n_dev];
        lane.always = true;
        lane.peer_box = p.d_box;
        lane.peer_in = p.d_in;
        lane.peer_y = p.d_y;
    }
    return lane;
}

// Pairs the launches of the devices by their order and reports, per launch, the staged misses of
// each device, their sum and their max: a layer waits for its slowest device, so sum(max) is what the
// bus costs today and sum(total)/devices what it would cost with the misses spread evenly.
static void census_report(int32_t ** rings) {
    uint32_t at = 0;
    uint64_t n = 0, total = 0, worst = 0, hist[2][6] = {};
    for (auto last = std::chrono::steady_clock::now(); ; std::this_thread::sleep_for(std::chrono::milliseconds(5))) {
        int n_dev = 0;
        uint32_t ready = UINT32_MAX;
        int32_t * live[GGML_CUDA_MAX_DEVICES];
        for (int d = 0; d < GGML_CUDA_MAX_DEVICES; ++d) {
            if (rings[d]) {
                live[n_dev++] = rings[d];
                ready = std::min(ready, (uint32_t) *(volatile int32_t *) rings[d]);
            }
        }
        for (; n_dev > 1 && (int32_t) (ready - at) > 0; ++at) {
            int sum = 0, top = 0;
            for (int d = 0; d < n_dev; ++d) {
                const int v = live[d][1 + (at & (exl3_census_ring - 1))];
                sum += v;
                top = std::max(top, v);
                if (d < 2) {
                    hist[d][std::min(v, 5)]++;
                }
            }
            n++;
            total += sum;
            worst += top;
        }
        if (n > 0 && std::chrono::steady_clock::now() - last > std::chrono::seconds(60)) {
            last = std::chrono::steady_clock::now();
            fprintf(stderr, "exl3 miss census: launches=%llu devices=%d misses/launch total=%.3f max=%.3f even=%.3f"
                " dev0 hist=%llu/%llu/%llu/%llu/%llu/%llu dev1 hist=%llu/%llu/%llu/%llu/%llu/%llu\n",
                (unsigned long long) n, n_dev, (double) total / n, (double) worst / n, (double) total / n / n_dev,
                (unsigned long long) hist[0][0], (unsigned long long) hist[0][1], (unsigned long long) hist[0][2],
                (unsigned long long) hist[0][3], (unsigned long long) hist[0][4], (unsigned long long) hist[0][5],
                (unsigned long long) hist[1][0], (unsigned long long) hist[1][1], (unsigned long long) hist[1][2],
                (unsigned long long) hist[1][3], (unsigned long long) hist[1][4], (unsigned long long) hist[1][5]);
        }
    }
}

int32_t * ggml_cuda_exl3_miss_census(int device) {
    static const bool on = getenv("GGML_EXL3_MISS_CENSUS") != nullptr;
    if (!on) {
        return nullptr;
    }
    static std::mutex mu;
    static int32_t * rings[GGML_CUDA_MAX_DEVICES] = {};
    static bool started = false;
    std::lock_guard<std::mutex> lock(mu);
    if (!rings[device]) {
        int32_t * ring = nullptr;
        const size_t bytes = (size_t) (1 + exl3_census_ring) * sizeof(int32_t);
        if (cudaHostAlloc((void **) &ring, bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
            (void) cudaGetLastError();
            return nullptr;
        }
        memset(ring, 0, bytes);
        rings[device] = ring;
        if (!started) {
            started = true;
            std::thread(census_report, rings).detach();
        }
    }
    return rings[device];
}

static bool lane_capturing(cudaStream_t stream) {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(stream, &status));
    return status != cudaStreamCaptureStatusNone;
}

// A captured stream can only wait on a tail recorded in the same capture, an eager one on an eager tail.
// Across the boundary there is nothing to wait for: an eager tail runs before the graph is launched
// (stream order), and a captured one is joined inside its graph.
void ggml_cuda_exl3_lane_wait_tail(int device, cudaStream_t stream) {
    lane_dev & d = lane_of(device).devs[device];
    if (!d.tail || lane_capturing(stream) != d.tail_captured) {
        return;
    }
    if (d.tail_captured && !d.tail_open) {
        return;
    }
    CUDA_CHECK(cudaStreamWaitEvent(stream, d.tail, 0));
    d.tail_open = false;
}

void ggml_cuda_exl3_lane_join(cudaStream_t stream) {
    int device = 0;
    cudaGetDevice(&device);
    lane_dev & d = lane_of(device).devs[device];
    if (d.tail && d.tail_captured && d.tail_open) {
        CUDA_CHECK(cudaStreamWaitEvent(stream, d.tail, 0));
        d.tail_open = false;
    }
}

void ggml_cuda_exl3_lane_fetch(const exl3_lane_args & lane, float * y, int n, cudaStream_t stream, size_t expert_size) {
    if (!lane.box) {
        return;
    }
    int device = 0;
    cudaGetDevice(&device);
    {
        lane_dev & d = lane_of(device).devs[device];
        cudaStream_t prev = d.stream.exchange(stream);
        if (prev && prev != stream) {
            static std::atomic<int> warned{0};
            if (warned.fetch_add(1) < 4) {
                fprintf(stderr, "exl3 cpu lane DIAG: device %d lane launches on two streams (%p then %p)\n",
                    device, (void *) prev, (void *) stream);
            }
        }
        d.active.fetch_sub(1);
    }
    if (lane.always) {
        exl3_lane_wait<<<1, 1, 0, stream>>>(lane.st, lane.box);
    }
    exl3_lane_fetch<<<dim3((n + 255) / 256, exl3_lane_max_jobs), 256, 0, stream>>>(lane.st, lane.box, lane.y, y, n);
    CUDA_CHECK(cudaGetLastError());
    if (lane.meet_land > 0) {
        lane_dev & d = lane_of(device).devs[device];
        if (!d.side) {
            int lo = 0, hi = 0;
            CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&lo, &hi));
            CUDA_CHECK(cudaStreamCreateWithPriority(&d.side, cudaStreamNonBlocking, lo));
            CUDA_CHECK(cudaEventCreateWithFlags(&d.fetched, cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&d.tail, cudaEventDisableTiming));
        }
        CUDA_CHECK(cudaEventRecord(d.fetched, stream));
        CUDA_CHECK(cudaStreamWaitEvent(d.side, d.fetched, 0));
        exl3_lane_tail<<<dim3(64, exl3_lane_max_jobs), 256, 0, d.side>>>(lane.st, lane.box, expert_size, n / 128);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(d.tail, d.side));
        d.tail_captured = lane_capturing(stream);
        d.tail_open = d.tail_captured;
    }
}

#endif
