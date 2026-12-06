// Microbench: whole routed EXL3 expert (up + gate -> SwiGLU -> down) on the CPU int8 kernel,
// cold from DRAM, the way a host miss lane runs it: per-call experts on a spinning pool, four
// phases (prepare / up+gate blocks / finish+GLU+down prepare / down blocks).
// usage: bench-exl3-cpu-expert [n_embd=5120] [n_ff=2304] [bits=3] [mb=2048] [slices=1,2] [per=1,4] [threads=1,6,8,12,16,23]
// env (linux): BENCH_MEM_NODE=n first-touches the slab on node n; BENCH_CPU_NODES=01 pins thread i to node digit i%len
#include "ggml.h"
#include "ggml-cpu.h"

#include "../ggml/src/ggml-cpu/exl3.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifdef __linux__
#include <sched.h>
#endif

using clk = std::chrono::steady_clock;

static std::vector<int> parse_list(const char * s) {
    std::vector<int> v;
    std::stringstream ss(s);
    for (std::string t; std::getline(ss, t, ',');) v.push_back(atoi(t.c_str()));
    return v;
}

// the i-th CPU of a NUMA node's cpulist, wrapping
static void pin_to_node(int node, int i) {
#ifdef __linux__
    char path[64];
    snprintf(path, sizeof(path), "/sys/devices/system/node/node%d/cpulist", node);
    FILE * f = fopen(path, "r");
    if (!f) return;
    std::vector<int> cpus;
    for (int a, b; fscanf(f, "%d", &a) == 1;) {
        b = a;
        if (fscanf(f, "-%d", &b) != 1) b = a;
        for (int c = a; c <= b; ++c) cpus.push_back(c);
        if (fgetc(f) != ',') break;
    }
    fclose(f);
    if (cpus.empty()) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpus[i % cpus.size()], &set);
    sched_setaffinity(0, sizeof(set), &set);
#else
    (void) node; (void) i;
#endif
}

static void pin_thread(int i) {
    const char * nodes = getenv("BENCH_CPU_NODES");
    if (!nodes || !*nodes) return;
    const int n = (int) strlen(nodes);
    pin_to_node(nodes[i % n] - '0', i / n);
}

struct spin_pool {
    std::vector<std::thread> workers;
    std::atomic<uint64_t> epoch{0};
    std::atomic<int> next{0}, left{0};
    std::atomic<bool> stop{false};
    int jobs = 0;
    void (*fn)(void *, int) = nullptr;
    void * arg = nullptr;

    void drain() {
        for (int j; (j = next.fetch_add(1)) < jobs;) {
            fn(arg, j);
            left.fetch_sub(1);
        }
    }
    explicit spin_pool(int threads) {
        pin_thread(0);
        for (int i = 1; i < threads; ++i) workers.emplace_back([this, i] {
            pin_thread(i);
            for (uint64_t seen = 0; !stop.load();) {
                const uint64_t now = epoch.load();
                if (now == seen) continue;
                seen = now;
                drain();
            }
        });
    }
    ~spin_pool() {
        stop = true;
        for (auto & t : workers) t.join();
    }
    template <typename F> void run(int n, F & f) {
        fn = [](void * a, int j) { (*static_cast<F *>(a))(j); };
        arg = &f; jobs = n;
        left = n;
        next = 0;
        epoch.fetch_add(1);
        drain();
        while (left.load() > 0) {}
    }
};

struct act {
    std::vector<float> work;
    std::vector<int32_t> splat;
    float q[2];
    int32_t sum[2];
    int rows;
};

int main(int argc, char ** argv) {
    const int64_t E = argc > 1 ? atoi(argv[1]) : 5120;
    const int64_t FF = argc > 2 ? atoi(argv[2]) : 2304;
    const int bits = argc > 3 ? atoi(argv[3]) : 3;
    const int mb = argc > 4 ? atoi(argv[4]) : 2048;
    const std::vector<int> slice_list = parse_list(argc > 5 ? argv[5] : "1,2");
    const std::vector<int> per_list = parse_list(argc > 6 ? argv[6] : "1,4");
    const std::vector<int> thread_list = parse_list(argc > 7 ? argv[7] : "1,6,8,12,16,23");
    const ggml_type type = ggml_exl3_type(bits, 2);
    GGML_ASSERT(ggml_cpu_exl3_int8_supports(type, E) && ggml_cpu_exl3_int8_supports(type, FF));
    ggml_cpu_init();

    const int GB = (int) (FF/128), DB = (int) (E/128);
    const size_t m_bytes = (size_t) E*FF*bits/8;
    const size_t e_bytes = 3*m_bytes;
    const int ne = std::max<int>(8, (int) ((size_t) mb*1000000/e_bytes));
    printf("expert %lld -> %lld -> %lld bits=%d: %.2f MB, %d cold experts (%.0f MB)\n",
           (long long) E, (long long) FF, (long long) E, bits, e_bytes/1e6, ne, ne*e_bytes/1e6);

    // weights: one slab, expert-major (up, gate, down); random words are valid trellis encodings
    if (getenv("BENCH_MEM_NODE")) {
        pin_to_node(atoi(getenv("BENCH_MEM_NODE")), 0);
    }
    std::vector<uint8_t> slab(ne*e_bytes);
    uint32_t rng = 12345;
    for (size_t i = 0; i < slab.size(); i += 4) {
        rng = rng*1664525u + 1013904223u;
        memcpy(&slab[i], &rng, std::min<size_t>(4, slab.size() - i));
    }
    std::vector<ggml_fp16_t> suh_e(E), suh_f(FF), svh_e(E), svh_f(FF);
    for (int64_t i = 0; i < E; ++i) { suh_e[i] = ggml_fp32_to_fp16(i%3 ? 1.f : -1.f); svh_e[i] = ggml_fp32_to_fp16(0.125f); }
    for (int64_t i = 0; i < FF; ++i) { suh_f[i] = ggml_fp32_to_fp16(i%5 ? 1.f : -1.f); svh_f[i] = ggml_fp32_to_fp16(0.125f); }
    std::vector<float> x(E);
    for (auto & v : x) { rng = rng*1664525u + 1013904223u; v = float(rng >> 8)/16777216.0f - 0.5f; }

    const int max_per = *std::max_element(per_list.begin(), per_list.end());
    const int max_s = *std::max_element(slice_list.begin(), slice_list.end());
    std::vector<act> acts(max_per*3);
    for (int i = 0; i < max_per*3; ++i) {
        acts[i].work.resize(std::max(E, FF));
        acts[i].splat.resize(2*std::max(E, FF));
    }
    std::vector<int32_t> raw_gu((size_t) max_per*2*GB*max_s*2*128);
    std::vector<int32_t> raw_d((size_t) max_per*DB*max_s*2*128);
    std::vector<float> gu((size_t) max_per*2*FF), y((size_t) max_per*E);
    std::vector<std::atomic<int>> pend((size_t) max_per*(2*GB + DB));

    for (int T : thread_list) {
        spin_pool pool(T);
        for (int S : slice_list) {
            for (int per : per_list) {
                int e0 = 0;
                double ph[4] = {};
                auto W = [&](int e, int m) { return slab.data() + (size_t) (e0 + e)*e_bytes + (size_t) m*m_bytes; };
                // phase 0: prepare x for up and gate of each expert
                auto p0 = [&](int j) {
                    act & a = acts[j];
                    a.rows = ggml_cpu_exl3_int8_prepare(x.data(), suh_e.data(), E, a.work.data(), a.splat.data(), a.q, a.sum);
                };
                // phase 1: (expert, matrix, block, slice) dot; the last slice of a block finishes it
                auto p1 = [&](int j) {
                    const int s = j % S, b = j/S % GB, m = j/S/GB % 2, e = j/S/GB/2;
                    act & a = acts[e*2 + m];
                    const int64_t kt = E/16;
                    int32_t * base = raw_gu.data() + ((size_t) ((e*2 + m)*GB + b)*max_s)*2*128;
                    ggml_cpu_exl3_int8_dot(type, W(e, m), E, a.rows, a.splat.data(), b, kt*s/S, kt*(s + 1)/S, base + (size_t) s*2*128);
                    if (pend[(e*2 + m)*GB + b].fetch_sub(1) != 1) return;
                    for (int t = 1; t < S; ++t)
                        for (int i = 0; i < a.rows*128; ++i) base[i] += base[t*2*128 + i];
                    ggml_cpu_exl3_int8_finish(base, a.rows, a.q, a.sum, svh_f.data() + b*128, gu.data() + (size_t) (e*2 + m)*FF + b*128);
                };
                // phase 2: SwiGLU + down prepare, one job an expert (prepare needs the whole row)
                auto p2 = [&](int e) {
                    float * up = gu.data() + (size_t) e*2*FF, * gt = up + FF;
                    for (int64_t i = 0; i < FF; ++i) up[i] *= gt[i]/(1.0f + expf(-gt[i]));
                    act & a = acts[max_per*2 + e];
                    a.rows = ggml_cpu_exl3_int8_prepare(up, suh_f.data(), FF, a.work.data(), a.splat.data(), a.q, a.sum);
                };
                // phase 3: down (expert, block, slice)
                auto p3 = [&](int j) {
                    const int s = j % S, b = j/S % DB, e = j/S/DB;
                    act & a = acts[max_per*2 + e];
                    const int64_t kt = FF/16;
                    int32_t * base = raw_d.data() + ((size_t) (e*DB + b)*max_s)*2*128;
                    ggml_cpu_exl3_int8_dot(type, W(e, 2), FF, a.rows, a.splat.data(), b, kt*s/S, kt*(s + 1)/S, base + (size_t) s*2*128);
                    if (pend[per*2*GB + e*DB + b].fetch_sub(1) != 1) return;
                    for (int t = 1; t < S; ++t)
                        for (int i = 0; i < a.rows*128; ++i) base[i] += base[t*2*128 + i];
                    ggml_cpu_exl3_int8_finish(base, a.rows, a.q, a.sum, svh_e.data() + b*128, y.data() + (size_t) e*E + b*128);
                };
                auto call = [&](bool timed) {
                    for (int i = 0; i < per*(2*GB + DB); ++i) pend[i] = S;
                    // gate/up pending counters are indexed (e*2+m)*GB+b, down after per*2*GB
                    auto t0 = clk::now();
                    pool.run(per*2, p0);
                    auto t1 = clk::now();
                    pool.run(per*2*GB*S, p1);
                    auto t2 = clk::now();
                    pool.run(per, p2);
                    auto t3 = clk::now();
                    pool.run(per*DB*S, p3);
                    auto t4 = clk::now();
                    if (timed) {
                        ph[0] += std::chrono::duration<double, std::micro>(t1 - t0).count();
                        ph[1] += std::chrono::duration<double, std::micro>(t2 - t1).count();
                        ph[2] += std::chrono::duration<double, std::micro>(t3 - t2).count();
                        ph[3] += std::chrono::duration<double, std::micro>(t4 - t3).count();
                    }
                };
                e0 = 0;
                call(false);
                double best = 1e30;
                int calls = 0;
                for (int pass = 0; pass < 3; ++pass) {
                    const auto t0 = clk::now();
                    for (e0 = 0; e0 + per <= ne; e0 += per) { call(true); ++calls; }
                    best = std::min(best, std::chrono::duration<double>(clk::now() - t0).count());
                }
                const int done = ne/per*per;
                printf("T%2d slices=%d per=%d: %.3f ms an expert, trellis %.1f GB/s | per call phases %.0f %.0f %.0f %.0f us\n",
                       T, S, per, best/done*1e3, done*e_bytes/1e9/best,
                       ph[0]/calls, ph[1]/calls, ph[2]/calls, ph[3]/calls);
                fflush(stdout);
            }
        }
    }
    return 0;
}
