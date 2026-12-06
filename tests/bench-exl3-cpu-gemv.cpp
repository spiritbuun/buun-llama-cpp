// Microbench: CPU EXL3 MUL_MAT_ID cost per expert matrix at decode shapes.
// usage: bench-exl3-cpu-gemv [bits=3] [cb=2] [experts=64] [iters=200]
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include "../ggml/src/ggml-cpu/exl3.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <thread>
#include <cstdio>
#include <cstdlib>
#include <vector>

// Spinning workers sharing a job counter, as a host miss lane would run them.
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
        for (int i = 1; i < threads; ++i) workers.emplace_back([this] {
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
    void run(int n, void (*f)(void *, int), void * a) {
        fn = f; arg = a; jobs = n;
        left = n;
        next = 0;
        epoch.fetch_add(1);
        drain();
        while (left.load() > 0) {}
    }
};

struct int8_job {
    ggml_type type;
    const uint8_t * w;
    const ggml_fp16_t * svh;
    int64_t k, n;
    int rows, slices;
    const int32_t * splat;
    const float * q;
    const int32_t * sum;
    int32_t * raw; // per (block, slice): rows*128
    float * out;
    std::atomic<int> * pending; // slices left per block
};

static void int8_run(void * arg, int job) {
    auto & j = *static_cast<int8_job *>(arg);
    const int block = job / j.slices, slice = job % j.slices;
    const int64_t tiles = j.k/16;
    int32_t * raw = j.raw + (size_t(block)*j.slices + slice)*j.rows*128;
    ggml_cpu_exl3_int8_dot(j.type, j.w, j.k, j.rows, j.splat, block, tiles*slice/j.slices, tiles*(slice+1)/j.slices, raw);
    if (j.pending[block].fetch_sub(1) != 1) return;
    int32_t * first = j.raw + size_t(block)*j.slices*j.rows*128;
    for (int s = 1; s < j.slices; ++s)
        for (int i = 0; i < j.rows*128; ++i) first[i] += first[s*j.rows*128 + i];
    ggml_cpu_exl3_int8_finish(first, j.rows, j.q, j.sum, j.svh + block*128, j.out + block*128);
}

static void bench(ggml_backend_t backend, int bits, int cb, int k, int n, int experts, int iters) {
    auto * ctx = ggml_init({4*1024*1024, nullptr, true});
    auto * w = ggml_new_tensor_3d(ctx, ggml_exl3_type(bits, cb), k, n, experts);
    auto * suh = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, k, experts);
    auto * svh = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n, experts);
    auto * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, 1, 1);
    constexpr int max_rows = 6;
    ggml_tensor * ids[max_rows + 1] = {};
    ggml_cgraph * graphs[max_rows + 1] = {};
    ggml_tensor * outs[max_rows + 1] = {};
    for (int m = 1; m <= max_rows; ++m) {
        ids[m] = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, m, 1);
        outs[m] = ggml_mul_mat_id(ctx, w, x, ids[m]);
        outs[m]->src[3] = svh;
        outs[m]->src[4] = suh;
        ggml_mul_mat_id_set_expert_window(outs[m], 0, experts);
        graphs[m] = ggml_new_graph(ctx);
        ggml_build_forward_expand(graphs[m], outs[m]);
    }
    auto * buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buffer);
    unsigned rng = 1234567;
    auto next = [&]() { rng = rng*1664525u + 1013904223u; return rng; };
    {
        std::vector<uint8_t> packed(ggml_nbytes(w));
        for (auto & v : packed) v = next() >> 24;
        ggml_backend_tensor_set(w, packed.data(), 0, packed.size());
        std::vector<ggml_fp16_t> sg(k*experts), sc(n*experts);
        for (size_t i = 0; i < sg.size(); ++i) sg[i] = ggml_fp32_to_fp16(i%3 ? 1 : -1);
        for (size_t i = 0; i < sc.size(); ++i) sc[i] = ggml_fp32_to_fp16(0.125f);
        ggml_backend_tensor_set(suh, sg.data(), 0, ggml_nbytes(suh));
        ggml_backend_tensor_set(svh, sc.data(), 0, ggml_nbytes(svh));
        std::vector<float> input(k);
        for (auto & v : input) v = float(next() >> 8)/16777216.0f - 0.5f;
        ggml_backend_tensor_set(x, input.data(), 0, ggml_nbytes(x));
    }
    printf("shape k=%d n=%d bits=%d cb=%d experts=%d matrix=%.0f KiB\n", k, n, bits, cb, experts, w->nb[2]/1024.0);
    for (int threads : {1, 2, 4, 6, 8, 12, 16, 23}) {
        ggml_backend_cpu_set_n_threads(backend, threads);
        for (int m : {1, 2, 4, 6}) {
            double best = 1e30, total = 0;
            for (int it = -8; it < iters; ++it) {
                int32_t route[max_rows];
                // distinct experts per call, rotating so matrices arrive cache-cold
                const int base = next() % experts;
                for (int i = 0; i < m; ++i) route[i] = (base + i*7) % experts;
                ggml_backend_tensor_set(ids[m], route, 0, ggml_nbytes(ids[m]));
                const auto t0 = std::chrono::steady_clock::now();
                GGML_ASSERT(ggml_backend_graph_compute(backend, graphs[m]) == GGML_STATUS_SUCCESS);
                const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
                if (it < 0) continue;
                total += us;
                if (us < best) best = us;
            }
            printf("  threads=%2d rows=%d mean=%8.1f us  min=%8.1f us  mean/matrix=%7.1f us\n",
                   threads, m, total/iters, best, total/iters/m);
        }
    }
    if (ggml_cpu_exl3_int8_supports(w->type, k)) {
        std::vector<float> work(k), out(n), in(k);
        std::vector<int32_t> splat(2*k);
        ggml_backend_tensor_get(x, in.data(), 0, ggml_nbytes(x));
        const int blocks = n/128;
        for (int threads : {1, 2, 4, 8, 12, 16, 20, 23}) {
            spin_pool pool(threads);
            const int slices = threads == 1 ? 1 : std::max(1, (3*threads + blocks - 1)/blocks);
            std::vector<int32_t> raw(size_t(blocks)*slices*2*128);
            std::vector<std::atomic<int>> pending(blocks);
            double total = 0, best = 1e30, prep = 0, worst = 0;
            int rows = 0;
            for (int it = -8; it < iters; ++it) {
                const int32_t e = next() % experts;
                const auto t0 = std::chrono::steady_clock::now();
                float q[2];
                int32_t sum[2];
                rows = ggml_cpu_exl3_int8_prepare(in.data(), static_cast<const ggml_fp16_t *>(suh->data) + size_t(e)*k,
                                                  k, work.data(), splat.data(), q, sum);
                const auto t1 = std::chrono::steady_clock::now();
                for (auto & p : pending) p = slices;
                int8_job job = {w->type, static_cast<const uint8_t *>(w->data) + size_t(e)*w->nb[2],
                                static_cast<const ggml_fp16_t *>(svh->data) + size_t(e)*n, k, n, rows, slices,
                                splat.data(), q, sum, raw.data(), out.data(), pending.data()};
                pool.run(blocks*slices, int8_run, &job);
                const auto t2 = std::chrono::steady_clock::now();
                if (it < 0) continue;
                const double us = std::chrono::duration<double, std::micro>(t2 - t0).count();
                total += us;
                prep += std::chrono::duration<double, std::micro>(t1 - t0).count();
                if (us < best) best = us;
                if (it < 4) {
                    ggml_backend_tensor_set(ids[1], &e, 0, sizeof(e));
                    GGML_ASSERT(ggml_backend_graph_compute(backend, graphs[1]) == GGML_STATUS_SUCCESS);
                    const float * ref = static_cast<const float *>(outs[1]->data);
                    double err = 0, mag = 0;
                    for (int i = 0; i < n; ++i) { err += double(out[i]-ref[i])*(out[i]-ref[i]); mag += double(ref[i])*ref[i]; }
                    worst = std::max(worst, std::sqrt(err/std::max(mag, 1e-30)));
                }
            }
            printf("  int8 threads=%2d slices=%d rows=%d mean=%8.1f us  min=%8.1f us  prepare=%5.1f us  rel-rms vs f32=%.4f\n",
                   threads, slices, rows, total/iters, best, prep/iters, worst);
        }
    }
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
}

int main(int argc, char ** argv) {
    const int bits = argc > 1 ? atoi(argv[1]) : 3;
    const int cb = argc > 2 ? atoi(argv[2]) : 2;
    const int experts = argc > 3 ? atoi(argv[3]) : 64;
    const int iters = argc > 4 ? atoi(argv[4]) : 200;
    auto * backend = ggml_backend_cpu_init();
    bench(backend, bits, cb, 5120, 2304, experts, iters);
    bench(backend, bits, cb, 2304, 5120, experts, iters);
    ggml_backend_free(backend);
    return 0;
}
