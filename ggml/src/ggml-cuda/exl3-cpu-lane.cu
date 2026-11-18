#include "exl3-cpu-lane.cuh"

#if defined(GGML_USE_MUSA)

exl3_lane_args ggml_cuda_exl3_lane_begin(int, ggml_type, int, int, size_t) {
    return {};
}

int32_t * ggml_cuda_exl3_miss_census(int) {
    return nullptr;
}

void ggml_cuda_exl3_lane_fetch(const exl3_lane_args &, float *, int, cudaStream_t) {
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

static __global__ void exl3_lane_fetch(const exl3_lane_state * st, const exl3_lane_box * box, const float * y_host, float * y, int n) {
    const int j = blockIdx.y;
    if (j >= st->n_job) {
        return;
    }
    if (threadIdx.x == 0) {
        const uint32_t ticket = st->ticket;
        const long long t0 = clock64();
        while (*(const volatile uint32_t *) &box->done != ticket) {
            if (clock64() - t0 > lane_done_timeout_cycles) {
                __trap(); // host workers stopped answering
            }
        }
        __threadfence_system();
    }
    __syncthreads();
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= n || col < st->block0[j] * 128) {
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
};

// Never destroyed: detached workers may still wait on its condvar at exit.
static lane_host & g_lane = *new lane_host;

static int lane_env_int(const char * name, int fallback) {
    const char * value = getenv(name);
    return value ? atoi(value) : fallback;
}

// Share of a split matrix's output blocks the host computes; 0 = lane off.
static float lane_host_fraction() {
    static const float frac = [] {
        const char * value = getenv("GGML_EXL3_CPU_LANE");
        return value ? std::clamp((float) atof(value), 0.0f, 1.0f) : 0.0f;
    }();
    return frac;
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
        }
        return;
    }
    int ji = 0;
    while (ji + 1 < h.n_job && h.jobs[ji + 1].unit0 <= u) {
        ji++;
    }
    lane_job & j = h.jobs[ji];
    const int local = u - j.unit0;
    const int block = j.block0 + local / j.slices, slice = local % j.slices;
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
    uint32_t seen[GGML_CUDA_MAX_DEVICES] = {};
    exl3_lane_box * rung[GGML_CUDA_MAX_DEVICES];
    const bool stats = getenv("GGML_EXL3_CPU_LANE_STATS") != nullptr;
    uint64_t n_batch = 0, n_jobs = 0, n_blocks = 0;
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
        for (int i = 0; i < n_job; ++i) {
            h.jobs[i].slices = slices;
            h.jobs[i].unit0 = units;
            units += (h.jobs[i].blocks - h.jobs[i].block0) * slices;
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
        lane_work(h, gen);
        while (h.done[1].load(std::memory_order_acquire) != tag + units) {
            LANE_PAUSE();
        }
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
            if ((n_batch & 8191) == 0) {
                fprintf(stderr, "exl3 cpu lane: batches=%llu jobs/batch=%.2f blocks/batch=%.1f us/batch=%.1f\n",
                    (unsigned long long) n_batch, (double) n_jobs / n_batch, (double) n_blocks / n_batch, busy_us / n_batch);
            }
        }
    }
}

// Spins a while after a batch (launches come in bursts), then sleeps until the leader wakes it.
static void lane_worker(lane_host & h, int spin_us) {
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
    const uint32_t zero[3] = {};
    if (cudaHostAlloc((void **) &host, bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
        cudaHostGetDevicePointer((void **) &dev, host, 0) != cudaSuccess ||
        cudaMalloc((void **) &d.st, sizeof(exl3_lane_state)) != cudaSuccess ||
        cudaMemcpy(d.st, zero, sizeof(zero), cudaMemcpyHostToDevice) != cudaSuccess) {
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
        for (int tid = 1; tid < h.n_threads; ++tid) {
            std::thread(lane_worker, std::ref(h), spin_us).detach();
        }
        GGML_LOG_INFO("%s: exl3 cpu lane: host computes %.0f%% of a missed matrix's output blocks, %d threads\n",
            __func__, 100.0f * lane_host_fraction(), h.n_threads);
    }
    return true;
}

exl3_lane_args ggml_cuda_exl3_lane_begin(int device, ggml_type type, int k, int n, size_t expert_size) {
    static const int land_every = lane_env_int("GGML_EXL3_CPU_LANE_LAND", 0);
    const ggml_moe_cache_exl3_int8_api & api = ggml_moe_cache_exl3_int8;
    const bool peer = lane_peer_mode() && ggml_cuda_info().device_count > 1;
    if (lane_host_fraction() <= 0.0f || (!peer && (!api.supports || !api.supports(type))) ||
        k > exl3_lane_max_dim || n > exl3_lane_max_dim || k % 128 || n % 128 || expert_size % (n / 128)) {
        return {};
    }
    lane_host & h = g_lane;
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
    exl3_lane_args lane;
    lane.box = d.d_box;
    lane.st = d.st;
    lane.in = d.d_in;
    lane.y = d.d_y;
    lane.k = k;
    lane.type = type;
    lane.link_num = (int) lroundf(256.0f * (1.0f - lane_host_fraction()));
    lane.land_every = land_every;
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

void ggml_cuda_exl3_lane_fetch(const exl3_lane_args & lane, float * y, int n, cudaStream_t stream) {
    if (!lane.box) {
        return;
    }
    if (lane.always) {
        exl3_lane_wait<<<1, 1, 0, stream>>>(lane.st, lane.box);
    }
    exl3_lane_fetch<<<dim3((n + 255) / 256, exl3_lane_max_jobs), 256, 0, stream>>>(lane.st, lane.box, lane.y, y, n);
    CUDA_CHECK(cudaGetLastError());
}

#endif
