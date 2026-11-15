// Microbench: CPU EXL3 MUL_MAT_ID cost per expert matrix at decode shapes.
// usage: bench-exl3-cpu-gemv [bits=3] [cb=2] [experts=64] [iters=200]
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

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
