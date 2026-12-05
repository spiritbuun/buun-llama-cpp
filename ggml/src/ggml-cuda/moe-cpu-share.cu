#include "moe-cpu-share.cuh"
#include "moe-weighted-reduction.cuh"

#if defined(GGML_USE_MUSA)

void ggml_moe_cpu_share_note(const ggml_tensor *, const void *) {}

ggml_moe_cpu_share_args ggml_moe_cpu_share_begin(const ggml_tensor *, const ggml_tensor *, const ggml_tensor *,
        const ggml_tensor *, const ggml_cuda_mm_fusion_args_host *, cudaStream_t) {
    return {};
}

ggml_moe_cpu_share_args ggml_moe_cpu_share_down(const ggml_tensor *, const ggml_tensor *, const ggml_tensor *) {
    return {};
}

bool ggml_moe_cpu_share_hoist(int64_t) {
    return false;
}

ggml_moe_cpu_share_args ggml_moe_cpu_share_merge(const ggml_tensor *) {
    return {};
}

bool ggml_moe_cpu_share_merge_pending(const ggml_tensor *) {
    return false;
}

void ggml_moe_cpu_share_exl3_prepare_capture(const ggml_cgraph *) {}

void ggml_moe_cpu_share_exl3_arm(const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, float) {}

const uint8_t * ggml_moe_cpu_share_exl3_launch(const ggml_tensor *, const ggml_moe_cache_route_table &, cudaStream_t, int, int) {
    return nullptr;
}

#else

#include "moe-cache.cuh"
#include "moe-stage.cuh"
#include "moe-tier.cuh"
#include "ggml-cpu.h"
#include "../ggml-backend-moe-cache.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(__linux__)
#include <sched.h>
#include <unistd.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define SHARE_PAUSE() _mm_pause()
#else
#define SHARE_PAUSE() std::this_thread::yield()
#endif

static constexpr int share_max_entries = 64;   // routed (token, expert) pairs per layer
static constexpr int share_max_tokens  = 16;   // routed batches pass the mmid cap (drafter blocks)
static constexpr int share_max_experts = 16;   // host experts per layer
static constexpr int share_max_routes  = 8192; // ids index space: row stride * tokens
static constexpr int share_max_layers  = 512;
// Each device's tickets stay in their own residue class, so devices that take turns on the
// one mailbox never repeat each other's ticket.
static constexpr uint32_t share_ticket_step = GGML_CUDA_MAX_DEVICES;
static_assert((share_ticket_step & (share_ticket_step - 1)) == 0, "ticket step must divide 2^32");

// Mapped host memory. The GPU writes the job then seq; the host writes y then done.
struct share_mailbox {
    volatile uint32_t seq;
    uint32_t pad0[31];
    volatile uint32_t done;
    uint32_t pad1[31];
    volatile int16_t host_num[GGML_TYPE_COUNT]; // host-set: host share of a layer's misses by up type, in 1/256
    int32_t layer;
    int32_t n_tok;
    int32_t n_expert;
    int32_t n_entry;
    float glu_limit; // zero for plain SwiGLU, positive for SWIGLU_CLAMP
    int32_t expert[share_max_experts];
    int32_t entry_expert[share_max_entries]; // index into expert
    int32_t entry_tok[share_max_entries];
    const void * w[3][share_max_experts];    // [up, gate, down]: each host expert's weights, as the routes resolved them
};

// Device memory, written by the doorbell and read by the matvecs.
struct share_state {
    uint32_t ticket;
    uint8_t skip[share_max_routes];
    uint32_t n_rings; // layers with misses
};

struct share_tensor {
    const char * host = nullptr;
    size_t nb1 = 0;
    size_t nb2 = 0;
    int64_t ne0 = 0;
    int64_t ne1 = 0;
    ggml_type type = GGML_TYPE_COUNT;
    // EXL3: host scale rows, [expert][ne0] input signs and [expert][ne1] output signs; weights come from the mailbox
    const ggml_fp16_t * suh = nullptr;
    const ggml_fp16_t * svh = nullptr;
};

struct share_layer {
    share_tensor up;
    share_tensor gate;
    share_tensor down;
    // the session whose block this is, and one of its routed tensors to tell whether it still lives
    const void * owner = nullptr;
    const char * owner_host = nullptr;
    bool exl3 = false;
};

struct share_doorbell_args {
    const int32_t * ids;
    int n_k;
    int n_tok;
    int ids_stride;
    const float * x;
    int64_t x_stride;
    int n_embd;
    const void * const * table[3];
    const char * base[3];
    size_t span[3];
    int layer;
    int up_type;
    bool probe;            // the share is balanced, not pinned
    int min_score;         // matrices of an expert in RAM for the host to take it
    int id_lo;             // expert window: the tables hold experts [id_lo, id_lo + n_local), 0 = all
    int n_local;
    // landing gate per matrix: an expert with a matrix wanted more than the resident its slot would evict
    // goes to the bus, whose copy lands that matrix
    const uint8_t * value[3];
    ggml_moe_cache_land * land[3];
    float glu_limit;
    share_mailbox * mb;
    float * mb_x;
    share_state * st;
};

static __device__ __forceinline__ bool share_is_host(const void * const * table, const char * base, size_t span, int expert) {
    return (size_t)((const char *) table[expert] - base) < span;
}

static __global__ void share_doorbell(const share_doorbell_args a) {
    __shared__ int s_expert[share_max_entries];
    __shared__ int s_score[share_max_entries];
    __shared__ int s_pick[share_max_entries];
    __shared__ bool s_promote[share_max_entries];
    __shared__ int s_floor[3];
    __shared__ int s_n_entry;

    const int n = a.n_k*a.n_tok;
    const int r = threadIdx.x;
    if (r < 3) {
        s_floor[r] = ggml_moe_cache_land_floor(a.land[r], a.value[r]);
    }
    __syncthreads();
    int score = 0;
    if (r < n) {
        int expert = a.ids[r % a.n_k + (r / a.n_k)*a.ids_stride] - a.id_lo;
        if (a.n_local != 0 && (expert < 0 || expert >= a.n_local)) {
            expert = -1; // another device's
        }
        // a missing matrix wanted more than the resident its slot would evict sends the expert to the bus,
        // whose copy lands it; the value loads are bus reads, issued in parallel
        bool promote = false;
        for (int i = 0; i < 3 && expert >= 0; ++i) {
            if (share_is_host(a.table[i], a.base[i], a.span[i], expert)) {
                score++;
                if (!promote && s_floor[i] != INT_MAX && ggml_moe_cache_land_wanted(a.value[i][expert], s_floor[i])) {
                    promote = true;
                }
            }
        }
        s_expert[r] = expert;
        s_score[r] = score;
        s_promote[r] = promote;
    }
    if (!__syncthreads_or(score)) {
        // all hits, the common case once the cache is warm
        if (r < n) {
            const int route = r % a.n_k + (r / a.n_k)*a.ids_stride;
            a.st->skip[route] = 0;
        }
        return;
    }

    // The previous job is finished: its weighted reduction waited for the host.
    if (threadIdx.x == 0) {
        share_mailbox * mb = a.mb;
        share_state * st = a.st;
        const int host_num = mb->host_num[a.up_type]; // a bus read, issued before the dedup to overlap it
        int miss_expert[share_max_entries];
        int miss_score[share_max_entries];
        int n_miss = 0;
        for (int i = 0; i < n; ++i) {
            if (!s_score[i]) {
                continue;
            }
            bool seen = false;
            for (int j = 0; j < n_miss && !seen; ++j) {
                seen = miss_expert[j] == s_expert[i];
            }
            if (!seen) {
                miss_expert[n_miss] = s_expert[i];
                miss_score[n_miss] = s_promote[i] ? 0 : s_score[i];
                n_miss++;
            }
        }
        // The host takes the experts with the most bytes on the bus first.
        int n_host = min((n_miss*host_num + 128) >> 8, share_max_experts);
        // A side that gets no misses is never measured again, so now and then it gets one.
        if (a.probe && (++st->n_rings & 63) == 0) {
            if (n_host == 0) {
                n_host = 1;
            } else if (n_host == n_miss) {
                n_host--;
            }
        }
        int picked[share_max_experts];
        int n_pick = 0;
        for (int score = 3; score >= a.min_score && n_pick < n_host; --score) {
            for (int j = 0; j < n_miss && n_pick < n_host; ++j) {
                if (miss_score[j] == score) {
                    mb->expert[n_pick] = miss_expert[j];
                    for (int i = 0; i < 3; ++i) {
                        mb->w[i][n_pick] = a.table[i][miss_expert[j]];
                    }
                    picked[n_pick++] = miss_expert[j];
                }
            }
        }
        int n_entry = 0;
        for (int i = 0; i < n; ++i) {
            int pick = -1;
            for (int j = 0; j < n_pick; ++j) {
                if (picked[j] == s_expert[i]) {
                    pick = j;
                }
            }
            s_pick[i] = pick < 0 ? -1 : n_entry;
            if (pick >= 0) {
                mb->entry_expert[n_entry] = pick;
                mb->entry_tok[n_entry] = i / a.n_k;
                n_entry++;
            }
        }
        if (n_entry) {
            st->ticket += share_ticket_step;
            mb->layer = a.layer;
            mb->n_tok = a.n_tok;
            mb->n_expert = n_pick;
            mb->n_entry = n_entry;
            mb->glu_limit = a.glu_limit;
        }
        s_n_entry = n_entry;
    }
    __syncthreads();

    if (r < n) {
        const int route = r % a.n_k + (r / a.n_k)*a.ids_stride;
        a.st->skip[route] = s_pick[r] + 1;
    }
    if (!s_n_entry) {
        return;
    }
    for (int i = threadIdx.x; i < a.n_tok*a.n_embd; i += blockDim.x) {
        a.mb_x[i] = a.x[(i / a.n_embd)*a.x_stride + i % a.n_embd];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        a.mb->seq = a.st->ticket;
    }
}

// Per-device state: devices of a layer split take turns on the host share, one layer at a time.
struct share_dev {
    share_state * st = nullptr;
    bool said = false; // logged its first doorbell
};

struct share_host {
    std::mutex mu;
    std::unordered_map<const void *, std::pair<int, share_tensor>> tensors; // host base -> (layer, tensor)
    share_layer layers[share_max_layers];

    share_mailbox * mb = nullptr;   // host view
    share_mailbox * d_mb = nullptr; // device view
    float * x = nullptr;
    float * y = nullptr;
    float * d_x = nullptr;
    float * d_y = nullptr;
    share_dev devs[GGML_CUDA_MAX_DEVICES];
    int n_embd = 0;
    int n_threads = 0;

    double ns_per_tick = 1.0; // of the GPU timer
    // leader-only: measured ns per byte of the routed launches' stage copy and of a host job by up type, 0 = unknown
    double bus_cost = 0.0;
    double host_cost[GGML_TYPE_COUNT] = {};

    // launch-time pairing of a layer's gate/up and down
    const void * pending_ids = nullptr;
    int pending_device = -1;
    int pending_layer = -1;
    int pending_ids_stride = 0;
    // launch-time pairing of a layer's down and the weighted reduction that merges it
    const void * merge_experts = nullptr;

    // The running job, published by the leader through job. Each phase hands out chunks
    // tagged with the job (job << 32 | chunk), so a worker that wakes late takes fewer
    // chunks and never touches a newer job's state.
    std::atomic<uint32_t> job{0};
    std::atomic<uint64_t> next[4];
    std::atomic<uint64_t> done[4];
    int n_chunk[4] = {};
    std::mutex wake_mu;
    std::condition_variable wake_cv;
    std::atomic<int> sleepers{0};
    // EXL3 flow: per host expert, the chunks of phases 0..2 done (phase 0 counts its entries' chunks)
    std::atomic<int> flow_done[3][share_max_experts];
    int device = 0;
    share_layer cur;
    const ggml_type_traits_cpu * t_up = nullptr;
    const ggml_type_traits_cpu * t_down = nullptr;
    int n_tok = 0;
    int n_expert = 0;
    int n_entry = 0;
    float glu_limit = 0.0f;
    int expert[share_max_experts];
    int entry_tok[share_max_entries];
    std::vector<int> expert_entries[share_max_experts];
    size_t xq_row = 0;
    size_t hq_row = 0;
    std::vector<char> xq;
    std::vector<float> gu;   // [entry][2][n_ff]
    std::vector<char> hq;

    // EXL3 jobs: weights per [matrix][host expert], host expert per entry, and per (entry, matrix)
    // the int8 activation the kernel's prepare made
    const void * w[3][share_max_experts];
    int entry_expert[share_max_entries];
    struct exl3_act {
        int rows;
        float q[2];
        int32_t sum[2];
    } act[share_max_entries][3];
    size_t splat_row = 0;
    std::vector<int32_t> splat; // [entry][matrix][2 * splat_row / 2]

    // EXL3 arming: the layer graph evaluation matched, consumed by its launches
    const ggml_tensor * armed_up = nullptr;
    const ggml_tensor * armed_gate = nullptr;
    const ggml_tensor * armed_down = nullptr;
    float armed_limit = 0.0f;
    bool armed_rung = false;
};

// One per device, so devices that evaluate their graphs concurrently (-sm tensor) each own a
// mailbox, launch-time pairing and host threads. Never destroyed: detached workers may still
// wait on a condvar at exit, and destroying a waited-on condvar blocks forever in glibc.
static std::atomic<share_host *> g_share[GGML_CUDA_MAX_DEVICES];

static share_host & share_get() {
    const int device = ggml_cuda_get_device();
    share_host * h = g_share[device].load(std::memory_order_acquire);
    if (!h) {
        share_host * fresh = new share_host;
        h = g_share[device].compare_exchange_strong(h, fresh) ? fresh : (delete fresh, h);
    }
    return *h;
}

// Fraction of a layer's routed misses the GPU streams itself: GGML_CUDA_MOE_CPU_SHARE pins it,
// else it starts at 0.4 and the leader balances it by measured speeds; -1 when the share is off
// (a fraction of 1 or more).
static bool share_pinned() {
    static const bool pinned = getenv("GGML_CUDA_MOE_CPU_SHARE") != nullptr;
    return pinned;
}

static float share_gpu_fraction() {
    static const float frac = [] {
        const char * value = getenv("GGML_CUDA_MOE_CPU_SHARE");
        const float f = value ? fmaxf((float) atof(value), 0.0f) : 0.4f;
        return f >= 1.0f ? -1.0f : f;
    }();
    return frac;
}

static constexpr int64_t share_up_chunk = 64;    // up/gate rows per chunk
static constexpr int64_t share_down_chunk = 256; // down rows per chunk

// Rows [row, row + n) of host expert ei's matrix t, through the CPU row kernel, up to
// 4 entries at a time: dst(entry) returns the entry's output row and act(entry) its activation.
template <typename D, typename A>
static void share_rows(share_host & h, const share_tensor & t, int ei, int64_t row, int64_t n, D dst, A act) {
    const std::vector<int> & entries = h.expert_entries[ei];
    for (size_t first = 0; first < entries.size(); first += 4) {
        const int nr = (int) std::min<size_t>(4, entries.size() - first);
        float * out[4];
        const void * in[4];
        for (int r = 0; r < nr; ++r) {
            out[r] = dst(entries[first + r]) + row;
            in[r] = act(entries[first + r]);
        }
        ggml_moe_cache_cpu_rows(t.type, (int) t.ne0, out,
            t.host + h.expert[ei]*t.nb2 + row*t.nb1, t.nb1, n, in, nr);
    }
}

static void share_chunk(share_host & h, int phase, int c) {
    const share_layer & l = h.cur;
    const int64_t n_ff = l.up.ne1;
    if (phase == 0) {
        // up then gate, per expert, share_up_chunk rows at a time
        const int per = (int) ((n_ff + share_up_chunk - 1)/share_up_chunk);
        const bool gate = c >= h.n_expert*per;
        const int ei = (c % (h.n_expert*per))/per;
        const int64_t row = (c % per)*share_up_chunk;
        share_rows(h, gate ? l.gate : l.up, ei, row, std::min(share_up_chunk, n_ff - row),
            [&](int j) { return h.gu.data() + (size_t) j*2*n_ff + (gate ? n_ff : 0); },
            [&](int j) { return (const void *) (h.xq.data() + h.entry_tok[j]*h.xq_row); });
    } else if (phase == 1) {
        float * gu = h.gu.data() + (size_t) c*2*n_ff;
        // SWIGLU_CLAMP clamps the gate BEFORE SiLU, not its result.
        const float lim = h.glu_limit > 0.0f ? h.glu_limit : INFINITY;
        for (int64_t i = 0; i < n_ff; ++i) {
            const float g = std::min(gu[n_ff + i], lim);
            gu[i] = std::clamp(gu[i], -lim, lim) * (g/(1.0f + expf(-g)));
        }
        ggml_moe_cache_cpu_traits(h.t_down->vec_dot_type)->from_float(gu, h.hq.data() + c*h.hq_row, n_ff);
    } else {
        const int64_t n_embd = l.down.ne1;
        const int per = (int) ((n_embd + share_down_chunk - 1)/share_down_chunk);
        const int64_t row = (c % per)*share_down_chunk;
        share_rows(h, l.down, c/per, row, std::min(share_down_chunk, n_embd - row),
            [&](int j) { return h.y + (size_t) j*n_embd; },
            [&](int j) { return (const void *) (h.hq.data() + j*h.hq_row); });
    }
}

static constexpr int share_exl3_block = 128; // output columns per EXL3 chunk (one Hadamard block)

// EXL3 job: 0 prepares each entry's (routed pair's) activation for up and gate, 1 runs one output
// block of up or gate for every entry of one host expert, 2 applies each entry's GLU and prepares
// it for down, 3 runs one output block of down for every entry of one host expert.
static void share_chunk_exl3(share_host & h, int phase, int c) {
    const share_layer & l = h.cur;
    const ggml_moe_cache_exl3_int8_api & api = ggml_moe_cache_exl3_int8;
    const int64_t n_embd = l.up.ne0;
    const int64_t n_ff = l.up.ne1;
    const int nb_ff = (int) (n_ff / share_exl3_block);
    const int nb_embd = (int) (n_embd / share_exl3_block);
    static thread_local std::vector<float> work;
    const auto splat = [&](int j, int m) { return h.splat.data() + ((size_t) j*3 + m)*h.splat_row; };
    const auto prepare = [&](int j, int m, const float * x, const share_tensor & t) {
        work.resize(t.ne0);
        share_host::exl3_act & a = h.act[j][m];
        const int e = h.expert[h.entry_expert[j]];
        a.rows = api.prepare(x, t.suh + (size_t) e*t.ne0, t.ne0, work.data(), splat(j, m), a.q, a.sum);
    };
    // block b of matrix m for every entry of host expert ei: entries share one weight decode, up
    // to four activation rows (an entry is one or two) per kernel call
    const auto block = [&](int ei, int m, int b, const share_tensor & t, float * out, int64_t out_row) {
        const std::vector<int> & entries = h.expert_entries[ei];
        const int e = h.expert[ei];
        int32_t raw[4 * share_exl3_block];
        const int32_t * xs[4];
        int group[4];
        for (size_t i = 0; i < entries.size(); ) {
            int nx = 0, ng = 0;
            for (; i < entries.size() && nx + h.act[entries[i]][m].rows <= 4; ++i) {
                const int j = entries[i];
                for (int r = 0; r < h.act[j][m].rows; ++r) {
                    xs[nx++] = splat(j, m) + r*t.ne0;
                }
                group[ng++] = j;
            }
            api.dot_rows(t.type, h.w[m][ei], t.ne0, nx, xs, b, 0, t.ne0/16, raw);
            for (int g = 0, at = 0; g < ng; at += h.act[group[g]][m].rows, ++g) {
                const share_host::exl3_act & a = h.act[group[g]][m];
                api.finish(raw + at*share_exl3_block, a.rows, a.q, a.sum, t.svh + (size_t) e*t.ne1 + b*share_exl3_block,
                    out + (size_t) group[g]*out_row + b*share_exl3_block);
            }
        }
    };
    if (phase == 0) {
        const int j = c/2, m = c%2;
        prepare(j, m, h.x + (size_t) h.entry_tok[j]*n_embd, m ? l.gate : l.up);
    } else if (phase == 1) {
        const int ei = c/(2*nb_ff), m = (c/nb_ff)%2;
        block(ei, m, c%nb_ff, m ? l.gate : l.up, h.gu.data() + (m ? n_ff : 0), 2*n_ff);
    } else if (phase == 2) {
        float * gu = h.gu.data() + (size_t) c*2*n_ff;
        // SWIGLU_CLAMP clamps the gate BEFORE SiLU, not its result.
        const float lim = h.glu_limit > 0.0f ? h.glu_limit : INFINITY;
        for (int64_t i = 0; i < n_ff; ++i) {
            const float g = std::min(gu[n_ff + i], lim);
            gu[i] = std::clamp(gu[i], -lim, lim) * (g/(1.0f + expf(-g)));
        }
        prepare(c, 2, gu, l.down);
    } else {
        block(c/nb_embd, 2, c%nb_embd, l.down, h.y, n_embd);
    }
}

static constexpr int share_phases = 4;

// Host expert of EXL3 chunk c of phase, and how many of its phase - 1 chunks the chunk reads.
static int share_flow_expert(const share_host & h, int phase, int c, int * need) {
    const int nb_ff = (int) (h.cur.up.ne1/share_exl3_block);
    const int nb_embd = (int) (h.cur.up.ne0/share_exl3_block);
    const int ei = phase == 0 ? h.entry_expert[c/2] : phase == 1 ? c/(2*nb_ff) : phase == 2 ? h.entry_expert[c] : c/nb_embd;
    const int n = (int) h.expert_entries[ei].size();
    *need = phase == 1 ? 2*n : phase == 2 ? 2*nb_ff : n;
    return ei;
}

// EXL3 job as one run of chunks in phase order, each waiting only for the chunks of its own host
// expert it reads, not for the whole previous phase: every chunk it waits for was claimed before it,
// so the job always ends.
static bool share_work_flow(share_host & h, uint32_t gen) {
    for (uint64_t v = h.next[0].load(std::memory_order_acquire); ; ) {
        if ((v >> 32) != gen) {
            return false;
        }
        int c = (int) (uint32_t) v;
        int phase = 0;
        while (phase < share_phases && c >= h.n_chunk[phase]) {
            c -= h.n_chunk[phase++];
        }
        if (phase == share_phases) {
            return true;
        }
        if (!h.next[0].compare_exchange_weak(v, v + 1, std::memory_order_acq_rel)) {
            continue;
        }
        int need;
        const int ei = share_flow_expert(h, phase, c, &need);
        if (phase > 0) {
            while (h.flow_done[phase - 1][ei].load(std::memory_order_acquire) < need) {
                SHARE_PAUSE();
            }
        }
        share_chunk_exl3(h, phase, c);
        if (phase < share_phases - 1) {
            h.flow_done[phase][ei].fetch_add(1, std::memory_order_release);
        } else {
            h.done[phase].fetch_add(1, std::memory_order_release);
        }
        v = h.next[0].load(std::memory_order_acquire);
    }
}

// Runs chunks of job gen until none are left; returns false once gen is stale.
static bool share_work(share_host & h, uint32_t gen) {
    if (h.cur.exl3) {
        return share_work_flow(h, gen);
    }
    const uint64_t tag = (uint64_t) gen << 32;
    for (int phase = 0; phase < share_phases; ++phase) {
        if (phase > 0) {
            for (uint64_t d; (d = h.done[phase - 1].load(std::memory_order_acquire)) != tag + h.n_chunk[phase - 1]; ) {
                if ((d >> 32) != gen) {
                    return false;
                }
                SHARE_PAUSE();
            }
        }
        for (uint64_t v = h.next[phase].load(std::memory_order_acquire); ; ) {
            if ((v >> 32) != gen) {
                return false;
            }
            if ((int) (uint32_t) v >= h.n_chunk[phase]) {
                break;
            }
            if (h.next[phase].compare_exchange_weak(v, v + 1, std::memory_order_acq_rel)) {
                share_chunk(h, phase, (int) (uint32_t) v);
                h.done[phase].fetch_add(1, std::memory_order_release);
                v = h.next[phase].load(std::memory_order_acquire);
            }
        }
    }
    return true;
}

// Spins while jobs arrive; backs off to short sleeps after a quiet period.
template <typename F>
static void share_wait(F ready) {
    auto quiet = std::chrono::steady_clock::now();
    for (uint32_t spins = 0; !ready(); ++spins) {
        if ((spins & 1023) == 0 && std::chrono::steady_clock::now() - quiet > std::chrono::milliseconds(20)) {
            std::this_thread::sleep_for(std::chrono::microseconds(20));
        } else {
            SHARE_PAUSE();
        }
    }
}

// Nanoseconds per byte of a pinned host-to-device copy, or zero if unavailable.
static double share_measure_bus() {
    const size_t bytes = 64u << 20;
    void * src = nullptr;
    void * dst = nullptr;
    double cost = 0.0;
    if (cudaMallocHost(&src, bytes) == cudaSuccess && cudaMalloc(&dst, bytes) == cudaSuccess) {
        double best = 0.0;
        for (int i = 0; i < 3; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            if (cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                best = 0.0;
                break;
            }
            const double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
            best = best > 0.0 ? std::min(best, ns) : ns;
        }
        cost = best/bytes;
    }
    (void) cudaGetLastError();
    cudaFree(dst);
    cudaFreeHost(src);
    return cost;
}

// After a host job of ns: gives the host the share of each up type's misses that finishes with
// the bus, cost_bus/(cost_bus + cost_host) of them, from the measured ns per byte of each.
// The speed of the host's kernels differs by type far more than the bus does.
static void share_balance(share_host & h, double ns) {
    const auto ema = [](double & cost, double sample) {
        cost = cost > 0.0 ? cost + (sample - cost)/8 : sample;
    };
    ema(h.host_cost[h.cur.up.type], ns/(h.n_expert*(double) (h.cur.up.nb2 + h.cur.gate.nb2 + h.cur.down.nb2)));
    // the routed launches' stage copies time the bus; the devices' last ones are averaged
    double stage_cost = 0.0;
    int n_cost = 0;
    for (int device = 0; device < ggml_cuda_info().device_count; ++device) {
        const volatile float * cost = ggml_moe_stage_cost(device);
        if (cost && *cost > 0.0f) {
            stage_cost += *cost;
            n_cost++;
        }
    }
    if (n_cost) {
        ema(h.bus_cost, stage_cost/n_cost*h.ns_per_tick);
    }
    if (h.bus_cost <= 0.0) {
        return;
    }
    for (int t = 0; t < GGML_TYPE_COUNT; ++t) {
        if (h.host_cost[t] > 0.0) {
            h.mb->host_num[t] = (int16_t) lround(256.0*h.bus_cost/(h.bus_cost + h.host_cost[t]));
        }
    }
}

static void share_pin(const share_host & h, int idx);

static void share_leader(share_host & h) {
    share_pin(h, 0);
    uint32_t seen = 0;
    for (;;) {
        share_wait([&] { return h.mb->seq != seen; });
        const auto t0 = std::chrono::steady_clock::now();
        seen = h.mb->seq;
        std::atomic_thread_fence(std::memory_order_acquire);

        {
            std::lock_guard<std::mutex> lock(h.mu);
            h.cur = h.layers[h.mb->layer];
        }
        h.n_tok = h.mb->n_tok;
        h.n_expert = h.mb->n_expert;
        h.n_entry = h.mb->n_entry;
        h.glu_limit = h.mb->glu_limit;
        for (int i = 0; i < h.n_expert; ++i) {
            h.expert[i] = h.mb->expert[i];
            h.expert_entries[i].clear();
        }
        for (int j = 0; j < h.n_entry; ++j) {
            h.entry_tok[j] = h.mb->entry_tok[j];
            h.entry_expert[j] = h.mb->entry_expert[j];
            h.expert_entries[h.mb->entry_expert[j]].push_back(j);
        }
        const int64_t n_embd = h.cur.up.ne0;
        const int64_t n_ff = h.cur.up.ne1;
        h.gu.resize((size_t) h.n_entry*2*n_ff);
        if (h.cur.exl3) {
            for (int i = 0; i < 3; ++i) {
                for (int e = 0; e < h.n_expert; ++e) {
                    h.w[i][e] = h.mb->w[i][e];
                }
            }
            h.splat_row = 2*(size_t) std::max(n_embd, n_ff);
            h.splat.resize((size_t) h.n_entry*3*h.splat_row);
            h.n_chunk[0] = 2*h.n_entry;
            h.n_chunk[1] = h.n_expert*2*(int) (n_ff/share_exl3_block);
            h.n_chunk[2] = h.n_entry;
            h.n_chunk[3] = h.n_expert*(int) (n_embd/share_exl3_block);
            for (auto & phase : h.flow_done) {
                for (int e = 0; e < h.n_expert; ++e) {
                    phase[e].store(0, std::memory_order_relaxed);
                }
            }
        } else {
            h.t_up = ggml_moe_cache_cpu_traits(h.cur.up.type);
            h.t_down = ggml_moe_cache_cpu_traits(h.cur.down.type);
            const ggml_type_traits_cpu * t_xq = ggml_moe_cache_cpu_traits(h.t_up->vec_dot_type);
            h.xq_row = ggml_row_size(h.t_up->vec_dot_type, n_embd);
            h.hq_row = ggml_row_size(h.t_down->vec_dot_type, n_ff);
            h.xq.resize(h.n_tok*h.xq_row);
            h.hq.resize(h.n_entry*h.hq_row);
            for (int t = 0; t < h.n_tok; ++t) {
                t_xq->from_float(h.x + t*n_embd, h.xq.data() + t*h.xq_row, n_embd);
            }
            const int up_per = (int) ((n_ff + share_up_chunk - 1)/share_up_chunk);
            const int down_per = (int) ((h.cur.down.ne1 + share_down_chunk - 1)/share_down_chunk);
            h.n_chunk[0] = 2*h.n_expert*up_per;
            h.n_chunk[1] = h.n_entry;
            h.n_chunk[2] = h.n_expert*down_per;
            h.n_chunk[3] = 0;
        }
        const uint64_t tag = (uint64_t) seen << 32;
        for (int phase = 0; phase < share_phases; ++phase) {
            h.done[phase].store(tag, std::memory_order_relaxed);
            h.next[phase].store(tag, std::memory_order_release);
        }
        h.job.store(seen);
        if (h.sleepers.load() > 0) {
            std::lock_guard<std::mutex> lock(h.wake_mu);
            h.wake_cv.notify_all();
        }
        share_work(h, seen);
        while (h.done[share_phases - 1].load(std::memory_order_acquire) != tag + h.n_chunk[share_phases - 1]) {
            SHARE_PAUSE();
        }
        std::atomic_thread_fence(std::memory_order_release);
        h.mb->done = seen;
        if (!share_pinned()) {
            const double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
            share_balance(h, ns);
        }
    }
}

#if defined(__linux__)
// The first hyperthread of each allowed core on a NUMA node.
static std::vector<int> share_node_cores(int node, const cpu_set_t & allowed) {
    std::vector<int> cores;
    char path[96];
    snprintf(path, sizeof(path), "/sys/devices/system/node/node%d/cpulist", node);
    FILE * f = fopen(path, "r");
    if (!f) {
        return cores;
    }
    int lo, hi;
    while (fscanf(f, "%d", &lo) == 1) {
        hi = lo;
        if (fscanf(f, "-%d", &hi) != 1) {
            hi = lo;
        }
        for (int c = lo; c <= hi; ++c) {
            snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", c);
            FILE * t = fopen(path, "r");
            int first = c;
            if (t) {
                if (fscanf(t, "%d", &first) != 1) {
                    first = c;
                }
                fclose(t);
            }
            if (first == c && c >= 0 && c < CPU_SETSIZE && CPU_ISSET(c, &allowed)) {
                cores.push_back(c);
            }
        }
        if (fgetc(f) != ',') {
            break;
        }
    }
    fclose(f);
    return cores;
}
#endif

// Pins each worker to a separate physical core on its device's NUMA node.
static void share_pin(const share_host & h, int idx) {
#if defined(__linux__)
    static const bool pin = [] {
        int64_t mode = 1;
        moe_cache_env_i64("GGML_CUDA_MOE_SHARE_PIN", 0, 1, mode);
        return mode != 0;
    }();
    cpu_set_t allowed;
    if (!pin || sched_getaffinity(0, sizeof(allowed), &allowed) != 0) {
        return;
    }
    int n_nodes = 0;
    for (char path[96]; snprintf(path, sizeof(path), "/sys/devices/system/node/node%d", n_nodes), access(path, F_OK) == 0; ) {
        n_nodes++;
    }
    n_nodes = std::max(n_nodes, 1);
    const std::vector<int> cores = share_node_cores(h.device % n_nodes, allowed);
    const int index = (h.device / n_nodes)*h.n_threads + idx;
    if (index >= (int) cores.size()) {
        return;
    }
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cores[index], &set);
    if (sched_setaffinity(0, sizeof(set), &set) == 0) {
        // the CPU backend's pinned workers and main thread move off it
        ggml_cpu_reserve_core(cores[index]);
        GGML_LOG_DEBUG("%s: moe cpu share: thread on cpu %d\n", __func__, cores[index]);
    }
#else
    (void) h;
    (void) idx;
#endif
}

// Spin across tokens and sleep between requests.
static constexpr int share_spin_us = 100000;
static void share_worker(share_host & h, int idx) {
    share_pin(h, idx);
    uint32_t seen = 0;
    for (;;) {
        const auto t0 = std::chrono::steady_clock::now();
        for (uint32_t spins = 0; h.job.load() == seen; ++spins) {
            if ((spins & 255) == 0 && std::chrono::steady_clock::now() - t0 > std::chrono::microseconds(share_spin_us)) {
                std::unique_lock<std::mutex> lock(h.wake_mu);
                h.sleepers++;
                h.wake_cv.wait(lock, [&] { return h.job.load() != seen; });
                h.sleepers--;
                break;
            }
            SHARE_PAUSE();
        }
        seen = h.job.load();
        share_work(h, seen);
    }
}

// Called with h.mu held, outside any graph capture (route registration).
static bool share_init(share_host & h, int n_embd) {
    if (h.mb) {
        return n_embd <= h.n_embd;
    }
    const size_t header = GGML_PAD(sizeof(share_mailbox), 256);
    const size_t bytes = header + (size_t)(share_max_tokens + share_max_entries)*n_embd*sizeof(float);
    char * host = nullptr;
    char * device = nullptr;
    // portable: under unified addressing every device sees the mailbox at the same address
    if (cudaHostAlloc((void **) &host, bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
        cudaHostGetDevicePointer((void **) &device, host, 0) != cudaSuccess) {
        (void) cudaGetLastError();
        GGML_LOG_WARN("%s: moe cpu share disabled: mailbox allocation failed\n", __func__);
        return false;
    }
    memset(host, 0, bytes);
    h.mb = (share_mailbox *) host;
    h.d_mb = (share_mailbox *) device;
    h.x = (float *)(host + header);
    h.d_x = (float *)(device + header);
    h.y = h.x + (size_t) share_max_tokens*n_embd;
    h.d_y = h.d_x + (size_t) share_max_tokens*n_embd;
    h.n_embd = n_embd;
    for (int t = 0; t < GGML_TYPE_COUNT; ++t) {
        h.mb->host_num[t] = (int16_t) lroundf((1.0f - share_gpu_fraction())*256.0f);
    }
#if defined(GGML_USE_HIP)
    int khz = 0;
    if (cudaDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, ggml_cuda_get_device()) == cudaSuccess && khz > 0) {
        h.ns_per_tick = 1e6/khz;
    }
#endif

    const char * threads = getenv("GGML_CUDA_MOE_CPU_SHARE_THREADS");
    // a quarter of the cores (6..32), never more than half: past that the jobs stop getting faster
    const unsigned hw = std::max(std::thread::hardware_concurrency(), 2u);
    const int n_devices = std::max(1, ggml_cuda_info().device_count);
    // the count is for the whole host: each device's share takes its part. The workers spin through
    // a token, so they must fit the cpu budget beside a thread per device, the main thread and the
    // CPU backend's team (2): past a cgroup quota the whole process stalls for the rest of the period
    const int fit = std::max(1, ggml_cpu_budget() - n_devices - 3);
    const int want = threads ? std::max(1, atoi(threads)) : (int) std::min(hw/2, std::clamp(hw/4, 6u, 32u));
    const int n_total = std::min(want, fit);
    if (n_total < want) {
        GGML_LOG_INFO("%s: moe cpu share: %d host threads, not %d: the process may keep %d cpus busy\n",
            __func__, n_total, want, ggml_cpu_budget());
    }
    h.n_threads = std::max(1, n_total/n_devices);
    h.device = ggml_cuda_get_device();
    if (!share_pinned()) {
        // a seed until the routed launches' stage copies time the bus
        h.bus_cost = share_measure_bus();
    }
    std::thread(share_leader, std::ref(h)).detach();
    for (int tid = 1; tid < h.n_threads; ++tid) {
        std::thread(share_worker, std::ref(h), tid).detach();
    }
    GGML_LOG_INFO("%s: moe cpu share: device %d: GPU keeps %.0f%% of routed misses%s, %d host threads, bus %.3f ns/B\n",
        __func__, ggml_cuda_get_device(), 100.0f*share_gpu_fraction(), share_pinned() ? "" : " until it measures host and bus speed", h.n_threads, h.bus_cost);
    return true;
}

// Called with h.mu held, outside any graph capture, on the device whose route is registered.
static bool share_dev_init(share_host & h) {
    const int id = ggml_cuda_get_device();
    share_dev & d = h.devs[id];
    if (d.st) {
        return true;
    }
    const uint32_t ticket = (uint32_t) id;
    if (cudaMalloc((void **) &d.st, sizeof(share_state)) != cudaSuccess ||
        cudaMemset(d.st, 0, sizeof(share_state)) != cudaSuccess ||
        cudaMemcpy(&d.st->ticket, &ticket, sizeof(ticket), cudaMemcpyHostToDevice) != cudaSuccess) {
        (void) cudaGetLastError();
        cudaFree(d.st);
        d.st = nullptr;
        GGML_LOG_WARN("%s: moe cpu share disabled on device %d: state allocation failed\n", __func__, id);
        return false;
    }
    return true;
}

// The mailbox and this device's share state are allocated.
static bool share_ready(const share_host & h, int device) {
    return h.mb && h.devs[device].st;
}

// Called with h.mu held, outside any graph capture.
static bool share_bring_up(share_host & h, int n_embd) {
    return share_init(h, n_embd) && share_dev_init(h);
}

void ggml_moe_cpu_share_note(const ggml_tensor * weights, const void * owner) {
    int layer = -1;
    if (ggml_type_is_exl3(weights->type) || share_gpu_fraction() < 0.0f || !ggml_moe_cache_cpu_traits || !ggml_moe_cache_cpu_rows ||
        sscanf(weights->name, "blk.%d.", &layer) != 1 || layer < 0 || layer >= share_max_layers) {
        return;
    }
    share_tensor t;
    t.host = (const char *) weights->data;
    t.nb1 = weights->nb[1];
    t.nb2 = weights->nb[2];
    t.ne0 = weights->ne[0];
    t.ne1 = weights->ne[1];
    t.type = weights->type;

    share_host & h = share_get();
    std::lock_guard<std::mutex> lock(h.mu);
    // layers are keyed by block index: while one session routes a block, another session's
    // tensors of the same index stay out of the share
    share_layer & l = h.layers[layer];
    ggml_moe_cache_route_table live;
    if (l.owner != owner) {
        if (l.owner && ggml_moe_cache_route_find(l.owner_host, live)) {
            return;
        }
        for (auto it = h.tensors.begin(); it != h.tensors.end();) {
            it = it->second.first == layer ? h.tensors.erase(it) : std::next(it);
        }
        l = {};
        l.owner = owner;
        l.owner_host = t.host;
    }
    h.tensors[weights->data] = { layer, t };
    if (strstr(weights->name, "ffn_down_exps") && share_bring_up(h, (int) weights->ne[1])) {
        l.down = t;
    }
}

static bool share_traits_ok(ggml_type type, int64_t n) {
    const ggml_type_traits_cpu * t = ggml_moe_cache_cpu_traits(type);
    if (!t || !t->vec_dot || t->nrows != 1 || n % ggml_blck_size(type)) {
        return false;
    }
    const ggml_type_traits_cpu * q = ggml_moe_cache_cpu_traits(t->vec_dot_type);
    return q && q->from_float && n % ggml_blck_size(t->vec_dot_type) == 0;
}

// The doorbell's view of matrix i (up, gate, down) of the layer, as its route resolved it.
static void share_set_route(share_doorbell_args & a, int i, const ggml_moe_cache_route_table & route) {
    const char * hi;
    a.table[i] = route.table;
    ggml_moe_route_host_range(route, &a.base[i], &hi);
    a.span[i] = a.base[i] && hi > a.base[i] ? (size_t) (hi - a.base[i]) : 0;
    a.value[i] = route.value;
    a.land[i] = route.land;
}

// Whether a routed layer's launch shape fits the doorbell and the weighted reduction that merges the host's rows.
static bool share_shape_ok(const ggml_tensor * ids, const ggml_tensor * x) {
    const int64_t n_k = ids->ne[0], n_tok = ids->ne[1], ids_stride = ids->nb[1]/sizeof(int32_t);
    return n_k >= 2 && n_k <= MOE_WEIGHTED_REDUCTION_MAX_EXPERTS && x->type == GGML_TYPE_F32 && x->ne[1] == 1 &&
        n_tok <= share_max_tokens && n_k*n_tok <= share_max_entries && (n_tok - 1)*ids_stride + n_k <= share_max_routes &&
        ids->nb[0] == sizeof(int32_t);
}

// Rings the doorbell of layer l (routes: up, gate, down) on this device: the host takes some of its misses,
// and the layer's launches skip them. The GGUF host reads its own tensors, so it can take any missing expert;
// the EXL3 host reads the experts through the tables and needs all three matrices in RAM.
static const uint8_t * share_ring(share_host & h, int layer, const share_layer & l, const ggml_moe_cache_route_table * routes,
        const ggml_tensor * ids, const ggml_tensor * x, float glu_limit, int id_lo, int n_local, cudaStream_t stream) {
    // the next doorbell relies on the previous shared layer's merge having waited for the host
    GGML_ASSERT(!h.pending_ids && "moe cpu share: a shared layer never ran its down");
    GGML_ASSERT(!h.merge_experts && "moe cpu share: a shared down was never merged");
    const int device = ggml_cuda_get_device();
    share_dev & d = h.devs[device];
    share_doorbell_args a;
    a.ids = (const int32_t *) ids->data;
    a.n_k = (int) ids->ne[0];
    a.n_tok = (int) ids->ne[1];
    a.ids_stride = (int) (ids->nb[1]/sizeof(int32_t));
    a.x = (const float *) x->data;
    a.x_stride = x->nb[2]/sizeof(float);
    a.n_embd = h.n_embd;
    for (int i = 0; i < 3; ++i) {
        share_set_route(a, i, routes[i]);
    }
    a.layer = layer;
    a.up_type = l.up.type;
    a.probe = !share_pinned();
    a.min_score = l.exl3 ? 3 : 1;
    a.id_lo = id_lo;
    a.n_local = n_local;
    // the activation's limit travels with the GPU job, so captured graphs replay their own
    a.glu_limit = glu_limit;
    a.mb = h.d_mb;
    a.mb_x = h.d_x;
    a.st = d.st;
    share_doorbell<<<1, 256, 0, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());

    if (!d.said) {
        d.said = true;
        GGML_LOG_INFO("%s: moe cpu share: device %d hosts %s misses of experts %d-%d from layer %d\n",
            __func__, device, l.exl3 ? "exl3" : ggml_type_name(l.up.type), id_lo, id_lo + routes[0].n_expert - 1, layer);
    }
    h.pending_ids = ids->data;
    h.pending_device = device;
    h.pending_layer = layer;
    h.pending_ids_stride = a.ids_stride;
    return d.st->skip;
}

// The shared layer's down launch: its experts' rows merge with the host's in the weighted reduction.
static const uint8_t * share_down(share_host & h, const ggml_tensor * ids, const ggml_tensor * dst) {
    GGML_ASSERT(ids->data == h.pending_ids && "moe cpu share: down routed by different ids");
    h.pending_ids = nullptr;
    h.merge_experts = dst->data;
    return h.devs[h.pending_device].st->skip;
}

ggml_moe_cpu_share_args ggml_moe_cpu_share_begin(
        const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * ids,
        const ggml_tensor * x, const ggml_cuda_mm_fusion_args_host * fusion, cudaStream_t stream) {
    share_host & h = share_get();
    if (share_gpu_fraction() < 0.0f || !share_ready(h, ggml_cuda_get_device())) {
        return {};
    }
    if (!share_shape_ok(ids, x) || x->ne[0] != up->ne[0] ||
        !fusion || fusion->gate != gate || fusion->x_bias || fusion->gate_bias || fusion->x_scale ||
        fusion->gate_scale || fusion->residual ||
        !((fusion->glu_op == GGML_GLU_OP_SWIGLU && fusion->glu_limit == 0.0f) ||
          (fusion->glu_op == GGML_GLU_OP_SWIGLU_CLAMP && fusion->glu_limit > 0.0f && std::isfinite(fusion->glu_limit)))) {
        return {};
    }

    int layer;
    share_layer l;
    {
        std::lock_guard<std::mutex> lock(h.mu);
        auto found_up = h.tensors.find(up->data);
        auto found_gate = h.tensors.find(gate->data);
        if (found_up == h.tensors.end() || found_gate == h.tensors.end() ||
            found_up->second.first != found_gate->second.first) {
            return {};
        }
        layer = found_up->second.first;
        share_layer & reg = h.layers[layer];
        if (!reg.down.host) {
            return {};
        }
        // the host job reads the fused op's own operands, recorded before its doorbell rings
        reg.up = found_up->second.second;
        reg.gate = found_gate->second.second;
        l = reg;
    }
    ggml_moe_cache_route_table routes[3];
    if (l.up.ne0 != h.n_embd || l.down.ne1 != h.n_embd || l.gate.ne0 != l.up.ne0 ||
        l.gate.ne1 != l.up.ne1 || l.down.ne0 != l.up.ne1 || l.up.ne1 % 4 ||
        !share_traits_ok(l.up.type, l.up.ne0) || !share_traits_ok(l.gate.type, l.gate.ne0) ||
        !share_traits_ok(l.down.type, l.down.ne0) ||
        ggml_moe_cache_cpu_traits(l.up.type)->vec_dot_type != ggml_moe_cache_cpu_traits(l.gate.type)->vec_dot_type ||
        !ggml_moe_cache_route_find(l.up.host, routes[0]) ||
        !ggml_moe_cache_route_find(l.gate.host, routes[1]) ||
        !ggml_moe_cache_route_find(l.down.host, routes[2])) {
        return {};
    }
    ggml_moe_cpu_share_args args;
    args.skip = share_ring(h, layer, l, routes, ids, x, fusion->glu_limit, 0, 0, stream);
    return args;
}

ggml_moe_cpu_share_args ggml_moe_cpu_share_down(const ggml_tensor * down, const ggml_tensor * ids, const ggml_tensor * dst) {
    share_host & h = share_get();
    if (!h.pending_ids) {
        return {};
    }
    {
        std::lock_guard<std::mutex> lock(h.mu);
        if (h.layers[h.pending_layer].down.host != down->data) {
            return {};
        }
    }
    ggml_moe_cpu_share_args args;
    args.skip = share_down(h, ids, dst);
    return args;
}

bool ggml_moe_cpu_share_hoist(int64_t n_tok) {
    static const bool off = getenv("GGML_CUDA_MOE_SHARE_HOIST") && atoi(getenv("GGML_CUDA_MOE_SHARE_HOIST")) == 0;
    return !off && share_gpu_fraction() >= 0.0f && n_tok <= share_max_tokens;
}

static bool share_merge_ready(const share_host & h, const ggml_tensor * experts) {
    return h.merge_experts && experts->data == h.merge_experts;
}

bool ggml_moe_cpu_share_merge_pending(const ggml_tensor * experts) {
    const share_host & h = share_get();
    // a shared layer whose down has yet to launch, or whose down output has yet to merge
    return (h.pending_ids && experts->src[2] && experts->src[2]->data == h.pending_ids) ||
        share_merge_ready(h, experts);
}

ggml_moe_cpu_share_args ggml_moe_cpu_share_merge(const ggml_tensor * experts) {
    share_host & h = share_get();
    if (!share_merge_ready(h, experts)) {
        return {};
    }
    h.merge_experts = nullptr;
    const share_dev & d = h.devs[h.pending_device];
    ggml_moe_cpu_share_args args;
    args.skip = d.st->skip;
    args.ids_stride = h.pending_ids_stride;
    args.y = h.d_y;
    args.done = (const uint32_t *) &h.d_mb->done;
    args.ticket = &d.st->ticket;
    return args;
}

static bool share_exl3_enabled(int n_devices) {
    static const int override_mode = [] {
        int64_t mode = -1;
        moe_cache_env_i64("GGML_CUDA_MOE_CPU_SHARE_EXL3", 0, 1, mode);
        return (int) mode;
    }();
    return override_mode < 0 ? n_devices == 1 : override_mode != 0;
}

void ggml_moe_cpu_share_exl3_arm(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * down, float glu_limit) {
    share_host & h = share_get();
    if (share_gpu_fraction() < 0.0f) {
        return;
    }
    h.armed_up = up;
    h.armed_gate = gate;
    h.armed_down = down;
    h.armed_limit = glu_limit;
    h.armed_rung = false;
}

// The EXL3 share_tensor of a routed launch's weights, with its host scale rows.
static bool share_exl3_tensor(const ggml_tensor * dst, share_tensor & t) {
    const ggml_tensor * w = dst->src[0], * svh = dst->src[3], * suh = dst->src[4];
    const ggml_moe_cache_exl3_int8_api & api = ggml_moe_cache_exl3_int8;
    if (!api.supports || !api.supports(w->type, w->ne[0]) || !suh || !svh || !suh->buffer || !svh->buffer ||
        !ggml_backend_buffer_is_host(suh->buffer) || !ggml_backend_buffer_is_host(svh->buffer) ||
        w->ne[0] % share_exl3_block || w->ne[1] % share_exl3_block) {
        return false;
    }
    t.host = (const char *) w->data;
    t.nb2 = w->nb[2];
    t.ne0 = w->ne[0];
    t.ne1 = w->ne[1];
    t.type = w->type;
    t.suh = (const ggml_fp16_t *) suh->data;
    t.svh = (const ggml_fp16_t *) svh->data;
    return true;
}

void ggml_moe_cpu_share_exl3_prepare_capture(const ggml_cgraph * cgraph) {
    if (share_gpu_fraction() < 0.0f) {
        return;
    }
    share_host & h = share_get();
    std::lock_guard<std::mutex> lock(h.mu);
    if (share_ready(h, ggml_cuda_get_device())) {
        return;
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * glu = cgraph->nodes[i];
        if (glu->op != GGML_OP_GLU || !glu->src[1]) {
            continue;
        }
        // The doorbell holds the shared input to gate and up, not the down projection's input.
        const ggml_tensor * gate = glu->src[0], * up = glu->src[1];
        if (gate->op != GGML_OP_MUL_MAT_ID || up->op != GGML_OP_MUL_MAT_ID ||
                gate->src[1] != up->src[1] || gate->src[2] != up->src[2] ||
                !ggml_type_is_exl3(gate->src[0]->type) || !ggml_type_is_exl3(up->src[0]->type) ||
                up->src[0]->ne[0] != up->src[1]->ne[0] || up->src[2]->ne[1] > 8 ||
                !share_shape_ok(up->src[2], up->src[1])) {
            continue;
        }
        ggml_moe_cache_route_table route;
        share_tensor t;
        if (ggml_moe_cache_route_find(up->src[0]->data, route) && share_exl3_enabled(route.n_devices) && share_exl3_tensor(up, t)) {
            share_bring_up(h, (int) t.ne0);
            return;
        }
    }
}

const uint8_t * ggml_moe_cpu_share_exl3_launch(const ggml_tensor * dst, const ggml_moe_cache_route_table & route, cudaStream_t stream,
        int id_lo, int n_local) {
    share_host & h = share_get();
    if (!h.armed_up || (dst != h.armed_up && dst != h.armed_gate && dst != h.armed_down)) {
        return nullptr;
    }
    const int device = ggml_cuda_get_device();
    if (dst == h.armed_down) {
        const bool rung = h.armed_rung;
        h.armed_up = h.armed_gate = h.armed_down = nullptr;
        h.armed_rung = false;
        return rung ? share_down(h, dst->src[2], dst) : nullptr;
    }
    if (h.armed_rung) {
        return h.pending_device == device ? h.devs[device].st->skip : nullptr;
    }
    if (!share_exl3_enabled(route.n_devices)) {
        h.armed_up = h.armed_gate = h.armed_down = nullptr;
        return nullptr;
    }

    // the first of up and gate to launch rings the doorbell for the layer
    const ggml_tensor * up = h.armed_up, * gate = h.armed_gate, * down = h.armed_down;
    const ggml_tensor * ids = dst->src[2], * x = dst->src[1];
    int layer = -1;
    share_layer l;
    l.exl3 = true;
    if (!share_shape_ok(ids, x) || up->src[1] != gate->src[1] || up->src[2] != ids || gate->src[2] != ids || down->src[2] != ids ||
        sscanf(up->src[0]->name, "blk.%d.", &layer) != 1 || layer < 0 || layer >= share_max_layers ||
        !share_exl3_tensor(up, l.up) || !share_exl3_tensor(gate, l.gate) || !share_exl3_tensor(down, l.down) ||
        l.gate.ne0 != l.up.ne0 || l.gate.ne1 != l.up.ne1 || l.down.ne0 != l.up.ne1 || l.down.ne1 != l.up.ne0) {
        h.armed_up = h.armed_gate = h.armed_down = nullptr;
        return nullptr;
    }
    ggml_moe_cache_route_table routes[3];
    const ggml_tensor * mats[3] = { up, gate, down };
    for (int i = 0; i < 3; ++i) {
        if (mats[i] == dst) {
            routes[i] = route;
        } else if (!ggml_moe_cache_route_find(mats[i]->src[0]->data, routes[i])) {
            h.armed_up = h.armed_gate = h.armed_down = nullptr;
            return nullptr;
        }
    }
    {
        std::lock_guard<std::mutex> lock(h.mu);
        if (!share_ready(h, device)) {
            cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(stream, &status) != cudaSuccess || status != cudaStreamCaptureStatusNone) {
                (void) cudaGetLastError();
                h.armed_up = h.armed_gate = h.armed_down = nullptr;
                return nullptr;
            }
        }
        if (!share_bring_up(h, (int) l.up.ne0) || l.up.ne0 != h.n_embd) {
            h.armed_up = h.armed_gate = h.armed_down = nullptr;
            return nullptr;
        }
        h.layers[layer] = l;
    }
    // the other two matrices' experts in RAM before the host reads them (their own launches resolve again)
    const int self = dst == up ? 0 : 1;
    ggml_moe_tier_resolve(routes[1 - self], &routes[2], ids, x, stream, id_lo);
    h.armed_rung = true;
    return share_ring(h, layer, l, routes, ids, x, h.armed_limit, id_lo, n_local, stream);
}

#endif
