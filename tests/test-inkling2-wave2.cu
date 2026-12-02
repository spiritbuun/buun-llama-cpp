// Targeted CUDA tests for Inkling-2 Wave-2 fusion safety, scheduling boundaries,
// role-specific aliasing, disabled-node handling, partial-warp NVFP4, q_self_overlap,
// and KV direct-store hook gating.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-cuda/common.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#define TEST_CUDA_CHECK(call)                                                                     \
    do {                                                                                          \
        cudaError_t _err = (call);                                                                \
        if (_err != cudaSuccess) {                                                                \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_err)); \
            exit(1);                                                                              \
        }                                                                                         \
    } while (0)

static __global__ void busy_wait_cycles_kernel(unsigned long long cycles, volatile unsigned long long * sink) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        const unsigned long long start = clock64();
        unsigned long long cur = start;
        while ((cur - start) < cycles) {
            cur = clock64();
        }
        *sink = cur;
    }
}

static void fill_f32(std::vector<float> & v, uint32_t seed, float scale = 0.5f) {
    uint32_t s = seed;
    for (float & x : v) {
        s = s * 1664525u + 1013904223u;
        x = (float(int32_t(s >> 8)) / float(1 << 23) - 0.5f) * 2.0f * scale;
    }
}

static void set_tensor_f32(ggml_tensor * t, const std::vector<float> & src) {
    const int64_t n = ggml_nelements(t);
    GGML_ASSERT((int64_t) src.size() == n);
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(t, src.data(), 0, ggml_nbytes(t));
    } else if (t->type == GGML_TYPE_BF16) {
        std::vector<ggml_bf16_t> tmp(n);
        ggml_fp32_to_bf16_row(src.data(), tmp.data(), n);
        ggml_backend_tensor_set(t, tmp.data(), 0, ggml_nbytes(t));
    } else if (t->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> tmp(n);
        ggml_fp32_to_fp16_row(src.data(), tmp.data(), n);
        ggml_backend_tensor_set(t, tmp.data(), 0, ggml_nbytes(t));
    } else {
        std::vector<uint8_t> tmp(ggml_nbytes(t));
        const int64_t nrows = ggml_nrows(t);
        const int64_t ncols = t->ne[0];
        ggml_quantize_chunk(t->type, src.data(), tmp.data(), 0, nrows, ncols, nullptr);
        ggml_backend_tensor_set(t, tmp.data(), 0, ggml_nbytes(t));
    }
}

static std::vector<float> get_tensor_f32(const ggml_tensor * t) {
    const int64_t n = ggml_nelements(t);
    std::vector<float> out(n);
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(t, out.data(), 0, ggml_nbytes(t));
    } else if (t->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> tmp(n);
        ggml_backend_tensor_get(t, tmp.data(), 0, ggml_nbytes(t));
        ggml_fp16_to_fp32_row(tmp.data(), out.data(), n);
    } else {
        GGML_ABORT("unsupported readout type");
    }
    return out;
}

static bool check_close(const char * label, const std::vector<float> & a, const std::vector<float> & b, float atol, float rtol = 2e-2f) {
    if (a.size() != b.size()) {
        fprintf(stderr, "FAIL [%s]: size mismatch %zu vs %zu\n", label, a.size(), b.size());
        return false;
    }
    float max_err = 0.0f;
    size_t max_idx = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            fprintf(stderr, "FAIL [%s]: non-finite at %zu: gpu=%g ref=%g\n", label, i, a[i], b[i]);
            return false;
        }
        const float err = fabsf(a[i] - b[i]);
        const float lim = atol + rtol * fabsf(b[i]);
        if (err > max_err) {
            max_err = err;
            max_idx = i;
        }
        if (err > lim) {
            fprintf(stderr, "FAIL [%s]: mismatch at %zu: gpu=%g ref=%g err=%g lim=%g\n",
                    label, i, a[i], b[i], err, lim);
            return false;
        }
    }
    printf("  PASS [%s]: %zu elems, max_err=%.3e (at %zu)\n", label, a.size(), max_err, max_idx);
    return true;
}

// ----------------------------------------------------------------------------
// 1. Finding 1: deferred view of `past` placed INSIDE a matchable wo+short_conv
//    candidate (after MUL_MAT `wo`, before CONCAT). The matcher must NOT cross
//    the deferred view; the upload wait must precede CONCAT.
// ----------------------------------------------------------------------------
static bool test_deferred_view_wo_sc(ggml_backend_t cuda, ggml_backend_t cpu, bool with_deferred) {
    const char * tag = with_deferred ? "deferred_view_wo_sc" : "deferred_view_wo_sc_ctrl";
    printf("[%s]\n", tag);
    const int64_t K_in = 512, C = 512, K_conv = 4;

    std::vector<float> h_wo(K_in * C), h_a(K_in), h_b(K_in), h_past((K_conv - 1) * C), h_cw(K_conv * C), h_res(C);
    fill_f32(h_wo, 101, 0.3f);
    fill_f32(h_a,  102, 0.5f);
    fill_f32(h_b,  103, 0.5f);
    fill_f32(h_past, 104, 1.5f);
    fill_f32(h_cw, 105, 0.4f);
    fill_f32(h_res, 106, 0.5f);
    std::vector<float> h_poison((K_conv - 1) * C, -999.0f);
    std::vector<float> h_zeros((K_conv - 1) * C, 0.0f);

    auto run = [&](ggml_backend_t be, bool use_deferred, std::vector<float> & out_v, std::vector<float> & st_v) {
        ggml_init_params ip = { 64 * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * wo    = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, K_in, C);
        ggml_tensor * a     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K_in, 1);
        ggml_tensor * b     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K_in, 1);
        ggml_tensor * past0 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (K_conv - 1) * C, 1);
        ggml_tensor * state = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (K_conv - 1) * C, 1);
        ggml_tensor * cw    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K_conv, C);
        ggml_tensor * res   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C, 1);

        ggml_tensor * mm        = ggml_mul_mat(ctx, wo, ggml_mul(ctx, a, b));
        ggml_tensor * past_view = ggml_view_3d(ctx, past0, K_conv - 1, C, 1, (K_conv - 1) * sizeof(float), (K_conv - 1) * C * sizeof(float), 0);
        ggml_tensor * x         = ggml_concat(ctx, past_view, ggml_transpose(ctx, ggml_reshape_3d(ctx, mm, C, 1, 1)), 0);
        ggml_tensor * tail      = ggml_view_3d(ctx, x, K_conv - 1, C, 1, x->nb[1], x->nb[2], sizeof(float));
        ggml_tensor * cell      = ggml_view_2d(ctx, state, (K_conv - 1) * C, 1, state->nb[1], 0);
        ggml_tensor * cpy       = ggml_cpy(ctx, tail, cell);
        ggml_tensor * conv      = ggml_reshape_2d(ctx, ggml_ssm_conv(ctx, x, cw), C, 1);
        ggml_tensor * sc        = ggml_scale(ctx, ggml_add(ctx, mm, conv), 0.5f);
        ggml_tensor * out       = ggml_add(ctx, res, sc);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        // Place past_view AFTER mm (wo) and BEFORE concat!
        ggml_build_forward_expand(gf, mm);
        ggml_build_forward_expand(gf, past_view);
        ggml_build_forward_expand(gf, cpy);
        ggml_build_forward_expand(gf, out);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        set_tensor_f32(wo, h_wo);
        set_tensor_f32(a, h_a);
        set_tensor_f32(b, h_b);
        set_tensor_f32(cw, h_cw);
        set_tensor_f32(res, h_res);
        set_tensor_f32(state, h_zeros);

        cudaStream_t side = nullptr;
        cudaEvent_t ready = nullptr;
        unsigned long long * d_sink = nullptr;
        float * h_pinned = nullptr;
        if (use_deferred) {
            set_tensor_f32(past0, h_poison);
            ggml_backend_synchronize(be);
            TEST_CUDA_CHECK(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
            TEST_CUDA_CHECK(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
            TEST_CUDA_CHECK(cudaMalloc(&d_sink, sizeof(unsigned long long)));
            TEST_CUDA_CHECK(cudaMallocHost(&h_pinned, h_past.size() * sizeof(float)));
            memcpy(h_pinned, h_past.data(), h_past.size() * sizeof(float));
            // ~20ms GPU delay on side stream before uploading real past values
            busy_wait_cycles_kernel<<<1, 1, 0, side>>>(40000000ULL, d_sink);
            TEST_CUDA_CHECK(cudaMemcpyAsync(past0->data, h_pinned, h_past.size() * sizeof(float), cudaMemcpyHostToDevice, side));
            TEST_CUDA_CHECK(cudaEventRecord(ready, side));
            auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(be->context);
            cuda_ctx->deferred_input = past0;
            cuda_ctx->deferred_input_event = ready;
        } else {
            set_tensor_f32(past0, h_past);
        }

        ggml_status st = ggml_backend_graph_compute(be, gf);
        GGML_ASSERT(st == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(be);
        out_v = get_tensor_f32(out);
        st_v  = get_tensor_f32(state);

        if (use_deferred) {
            auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(be->context);
            TEST_CUDA_CHECK(cudaStreamSynchronize(side));
            cuda_ctx->stream_context().reset();
#ifdef USE_CUDA_GRAPH
            cuda_ctx->cuda_graphs.clear();
#endif
            TEST_CUDA_CHECK(cudaFreeHost(h_pinned));
            TEST_CUDA_CHECK(cudaFree(d_sink));
            TEST_CUDA_CHECK(cudaEventDestroy(ready));
            TEST_CUDA_CHECK(cudaStreamDestroy(side));
        }
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    };

    std::vector<float> ref_out, ref_st, gpu_out, gpu_st;
    run(cpu,  false,         ref_out, ref_st);
    run(cuda, with_deferred, gpu_out, gpu_st);
    char l1[64], l2[64];
    snprintf(l1, sizeof(l1), "%s.out", tag);
    snprintf(l2, sizeof(l2), "%s.state", tag);
    return check_close(l1, gpu_out, ref_out, 5e-2f) &&
           check_close(l2, gpu_st,  ref_st,  5e-2f);
}

// ----------------------------------------------------------------------------
// 2. Finding 2: two concurrent sibling branches reading a deferred upload.
//    Tests both eager evaluation and CUDA-graph capture + replay against serial CPU.
// ----------------------------------------------------------------------------
static bool test_deferred_concurrent_siblings(ggml_backend_t cuda, ggml_backend_t cpu) {
    printf("[test_deferred_concurrent_siblings]\n");
    const int64_t N = 1024;
    std::vector<float> h_x0(N), h_c1(N), h_c2(N), h_def(N), h_poison(N, -999.0f);
    fill_f32(h_x0,  201, 0.5f);
    fill_f32(h_c1,  202, 0.5f);
    fill_f32(h_c2,  203, 0.5f);
    fill_f32(h_def, 204, 1.5f);

    auto build_and_run_cpu = [&](std::vector<float> & ref_b1, std::vector<float> & ref_b2, std::vector<float> & ref_out) {
        ggml_init_params ip = { 16 * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * x0  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, N);
        ggml_tensor * c1  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, N);
        ggml_tensor * c2  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, N);
        ggml_tensor * def = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, N);
        ggml_tensor * root = ggml_scale(ctx, x0, 1.1f);
        ggml_tensor * b1   = ggml_scale(ctx, ggml_mul(ctx, ggml_add(ctx, root, c1), def), 0.75f);
        ggml_tensor * b2   = ggml_scale(ctx, ggml_add(ctx, ggml_mul(ctx, root, c2), def), 1.25f);
        ggml_tensor * out  = ggml_add(ctx, b1, b2);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);
        set_tensor_f32(x0, h_x0);
        set_tensor_f32(c1, h_c1);
        set_tensor_f32(c2, h_c2);
        set_tensor_f32(def, h_def);
        GGML_ASSERT(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS);
        ref_b1  = get_tensor_f32(b1);
        ref_b2  = get_tensor_f32(b2);
        ref_out = get_tensor_f32(out);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    };

    std::vector<float> ref_b1, ref_b2, ref_out;
    build_and_run_cpu(ref_b1, ref_b2, ref_out);

    ggml_init_params ip = { 16 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * x0  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, N);
    ggml_tensor * c1  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, N);
    ggml_tensor * c2  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, N);
    ggml_tensor * def = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, N);
    ggml_tensor * root = ggml_scale(ctx, x0, 1.1f);
    ggml_tensor * b1a  = ggml_add(ctx, root, c1);
    ggml_tensor * b1b  = ggml_mul(ctx, b1a, def);
    ggml_tensor * b1   = ggml_scale(ctx, b1b, 0.75f);
    ggml_tensor * b2a  = ggml_mul(ctx, root, c2);
    ggml_tensor * b2b  = ggml_add(ctx, b2a, def);
    ggml_tensor * b2   = ggml_scale(ctx, b2b, 1.25f);
    ggml_tensor * out  = ggml_add(ctx, b1, b2);
    ggml_set_output(b1);
    ggml_set_output(b2);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
    set_tensor_f32(x0, h_x0);
    set_tensor_f32(c1, h_c1);
    set_tensor_f32(c2, h_c2);

    cudaStream_t side = nullptr;
    cudaEvent_t ready = nullptr;
    unsigned long long * d_sink = nullptr;
    float * h_pinned = nullptr;
    TEST_CUDA_CHECK(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
    TEST_CUDA_CHECK(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
    TEST_CUDA_CHECK(cudaMalloc(&d_sink, sizeof(unsigned long long)));
    TEST_CUDA_CHECK(cudaMallocHost(&h_pinned, N * sizeof(float)));
    memcpy(h_pinned, h_def.data(), N * sizeof(float));

    auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(cuda->context);
    // Arm the 2-stream concurrent plan ONCE before the deferred runs so we also verify
    // that deferred suppression keeps the valid plan intact for a later ordinary run.
    {
        ggml_cuda_stream_context & sctx = cuda_ctx->stream_context();
        sctx.reset();
        ggml_cuda_concurrent_event ev(2);
        ev.join_node = out;
        ev.stream_mapping[b1a] = 1; ev.stream_mapping[b1b] = 1; ev.stream_mapping[b1] = 1;
        ev.stream_mapping[b2a] = 2; ev.stream_mapping[b2b] = 2; ev.stream_mapping[b2] = 2;
        ev.original_order = { b1a, b1b, b1, b2a, b2b, b2 };
        GGML_ASSERT(ev.is_valid());
        sctx.concurrent_events.emplace(root, std::move(ev));
    }

    bool ok = true;
    // Run 4 deferred iterations (eager warmup, CUDA graph capture, CUDA graph replay),
    // then 1 ordinary non-deferred iteration verifying the stored concurrent plan survived.
    for (int iter = 0; iter < 5 && ok; ++iter) {
        const bool is_deferred = (iter < 4);
        GGML_ASSERT(cuda_ctx->stream_context().concurrent_events.size() == 1);

        if (is_deferred) {
            // Poison `def` on device, then schedule a delayed side-stream upload of the real values
            set_tensor_f32(def, h_poison);
            ggml_backend_synchronize(cuda);
            busy_wait_cycles_kernel<<<1, 1, 0, side>>>(30000000ULL, d_sink);
            TEST_CUDA_CHECK(cudaMemcpyAsync(def->data, h_pinned, N * sizeof(float), cudaMemcpyHostToDevice, side));
            TEST_CUDA_CHECK(cudaEventRecord(ready, side));
            cuda_ctx->deferred_input = def;
            cuda_ctx->deferred_input_event = ready;
        } else {
            set_tensor_f32(def, h_def);
            cuda_ctx->deferred_input = nullptr;
            cuda_ctx->deferred_input_event = nullptr;
        }

        GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(cuda);
        if (is_deferred) {
            TEST_CUDA_CHECK(cudaStreamSynchronize(side));
        }

        char lbl[64];
        snprintf(lbl, sizeof(lbl), "deferred_siblings.iter%d%s.b1", iter, is_deferred ? "_def" : "_ord");
        ok &= check_close(lbl, get_tensor_f32(b1), ref_b1, 1e-4f);
        snprintf(lbl, sizeof(lbl), "deferred_siblings.iter%d%s.b2", iter, is_deferred ? "_def" : "_ord");
        ok &= check_close(lbl, get_tensor_f32(b2), ref_b2, 1e-4f);
        snprintf(lbl, sizeof(lbl), "deferred_siblings.iter%d%s.out", iter, is_deferred ? "_def" : "_ord");
        ok &= check_close(lbl, get_tensor_f32(out), ref_out, 1e-4f);
    }

    cuda_ctx->stream_context().reset();
#ifdef USE_CUDA_GRAPH
    cuda_ctx->cuda_graphs.clear();
#endif
    TEST_CUDA_CHECK(cudaFreeHost(h_pinned));
    TEST_CUDA_CHECK(cudaFree(d_sink));
    TEST_CUDA_CHECK(cudaEventDestroy(ready));
    TEST_CUDA_CHECK(cudaStreamDestroy(side));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ok;
}

#ifdef USE_CUDA_GRAPH
static bool cuda_graphs_runtime_enabled(int device) {
    if (getenv("GGML_CUDA_DISABLE_GRAPHS") != nullptr) {
        return false;
    }
    cudaDeviceProp prop = {};
    TEST_CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    const int cc = prop.major * 100 + prop.minor * 10;
    if (cc < GGML_CUDA_CC_VOLTA && getenv("GGML_CUDA_FORCE_GRAPHS") == nullptr) {
        return false;
    }
    return true;
}
#endif

// ----------------------------------------------------------------------------
// 2b. R3 Finding 3 + R4 Finding 2: Captured replay must track the exact
//     deferred wait position and event, and respect runtime graph eligibility.
//     Exercises:
//       - warmup (B, ready1) -> capture (B, ready1) -> true replay (B, ready1)
//       - same-position / different-event recapture (B, ready2)
//       - B-to-A recapture (A, ready1) -> true replay (A, ready1)
// ----------------------------------------------------------------------------
static bool test_deferred_replay_b_to_a(ggml_backend_t cuda, ggml_backend_t cpu) {
    printf("[test_deferred_replay_b_to_a]\n");
    const int64_t N = 1024;
    std::vector<float> h_x0(N), h_poison(N, -999.0f);
    fill_f32(h_x0, 250, 0.5f);

    ggml_init_params ip = { 16 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * x0    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, N);
    ggml_tensor * in_a  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, N);
    ggml_tensor * in_b  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, N);
    ggml_tensor * s0    = ggml_scale(ctx, x0, 1.25f);
    ggml_tensor * out_a = ggml_add(ctx, s0, in_a);     // early consumer (reads A)
    ggml_tensor * mid1  = ggml_scale(ctx, out_a, 0.5f);
    ggml_tensor * mid2  = ggml_scale(ctx, mid1, 1.5f);
    ggml_tensor * out_b = ggml_mul(ctx, mid2, in_b);   // late consumer (reads B)
    ggml_set_output(out_a);
    ggml_set_output(out_b);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out_b);

    int pos_a = -1, pos_b = -1;
    for (int i = 0; i < gf->n_nodes; ++i) {
        if (gf->nodes[i] == out_a) { pos_a = i; }
        if (gf->nodes[i] == out_b) { pos_b = i; }
    }
    GGML_ASSERT(pos_a >= 0 && pos_b > pos_a);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
    set_tensor_f32(x0, h_x0);

    cudaStream_t side = nullptr;
    cudaEvent_t ready1 = nullptr, ready2 = nullptr;
    unsigned long long * d_sink = nullptr;
    float * h_pinned = nullptr;
    TEST_CUDA_CHECK(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
    TEST_CUDA_CHECK(cudaEventCreateWithFlags(&ready1, cudaEventDisableTiming));
    TEST_CUDA_CHECK(cudaEventCreateWithFlags(&ready2, cudaEventDisableTiming));
    TEST_CUDA_CHECK(cudaMalloc(&d_sink, sizeof(unsigned long long)));
    TEST_CUDA_CHECK(cudaMallocHost(&h_pinned, N * sizeof(float)));

    auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(cuda->context);
#ifdef USE_CUDA_GRAPH
    cuda_ctx->cuda_graphs.clear();
    const bool expect_graphs = cuda_graphs_runtime_enabled(cuda_ctx->device);
#endif

    // iter 0: warmup (B, ready1)
    // iter 1: capture (B, ready1)                    -> capture_count == 1, pos_b, ready1
    // iter 2: true replay (B, ready1, new values)    -> capture_count == 1 (no recapture!)
    // iter 3: same-pos / diff-event (B, ready2)      -> capture_count == 2, pos_b, ready2
    // iter 4: diff-pos / SAME-event (A, ready2)      -> capture_count == 3, pos_a, ready2
    // iter 5: true replay (A, ready2, new values)    -> capture_count == 3 (no recapture!)
    bool ok = true;
    for (int iter = 0; iter < 6 && ok; ++iter) {
        const bool defer_a = (iter >= 4);
        cudaEvent_t ev = (iter >= 3) ? ready2 : ready1;
        std::vector<float> h_a(N), h_b(N);
        fill_f32(h_a, 260 + iter * 10, 1.0f);
        fill_f32(h_b, 265 + iter * 10, 1.0f);

        std::vector<float> ref_a(N), ref_b(N);
        for (int64_t j = 0; j < N; ++j) {
            ref_a[j] = h_x0[j] * 1.25f + h_a[j];
            ref_b[j] = (ref_a[j] * 0.5f * 1.5f) * h_b[j];
        }

        if (defer_a) {
            set_tensor_f32(in_b, h_b);
            set_tensor_f32(in_a, h_poison);
            ggml_backend_synchronize(cuda);
            memcpy(h_pinned, h_a.data(), N * sizeof(float));
            busy_wait_cycles_kernel<<<1, 1, 0, side>>>(30000000ULL, d_sink);
            TEST_CUDA_CHECK(cudaMemcpyAsync(in_a->data, h_pinned, N * sizeof(float), cudaMemcpyHostToDevice, side));
            TEST_CUDA_CHECK(cudaEventRecord(ev, side));
            cuda_ctx->deferred_input = in_a;
            cuda_ctx->deferred_input_event = ev;
        } else {
            set_tensor_f32(in_a, h_a);
            set_tensor_f32(in_b, h_poison);
            ggml_backend_synchronize(cuda);
            memcpy(h_pinned, h_b.data(), N * sizeof(float));
            busy_wait_cycles_kernel<<<1, 1, 0, side>>>(30000000ULL, d_sink);
            TEST_CUDA_CHECK(cudaMemcpyAsync(in_b->data, h_pinned, N * sizeof(float), cudaMemcpyHostToDevice, side));
            TEST_CUDA_CHECK(cudaEventRecord(ev, side));
            cuda_ctx->deferred_input = in_b;
            cuda_ctx->deferred_input_event = ev;
        }

        GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(cuda);
        TEST_CUDA_CHECK(cudaStreamSynchronize(side));

#ifdef USE_CUDA_GRAPH
        if (expect_graphs) {
            if (iter == 1) {
                GGML_ASSERT(cuda_ctx->cuda_graphs.size() == 1);
                ggml_cuda_graph * g = cuda_ctx->cuda_graphs.begin()->second.get();
                GGML_ASSERT(g != nullptr && g->instance != nullptr);
                GGML_ASSERT(g->capture_count == 1);
                GGML_ASSERT(g->deferred_input_at == pos_b && g->deferred_input_event == ready1);
            } else if (iter == 2) {
                ggml_cuda_graph * g = cuda_ctx->cuda_graphs.begin()->second.get();
                GGML_ASSERT(g != nullptr && g->instance != nullptr);
                GGML_ASSERT(g->capture_count == 1);
                GGML_ASSERT(g->deferred_input_at == pos_b && g->deferred_input_event == ready1);
            } else if (iter == 3) {
                ggml_cuda_graph * g = cuda_ctx->cuda_graphs.begin()->second.get();
                GGML_ASSERT(g != nullptr && g->instance != nullptr);
                GGML_ASSERT(g->capture_count == 2);
                GGML_ASSERT(g->deferred_input_at == pos_b && g->deferred_input_event == ready2);
            } else if (iter == 4) {
                ggml_cuda_graph * g = cuda_ctx->cuda_graphs.begin()->second.get();
                GGML_ASSERT(g != nullptr && g->instance != nullptr);
                GGML_ASSERT(g->capture_count == 3);
                GGML_ASSERT(g->deferred_input_at == pos_a && g->deferred_input_event == ready2);
            } else if (iter == 5) {
                ggml_cuda_graph * g = cuda_ctx->cuda_graphs.begin()->second.get();
                GGML_ASSERT(g != nullptr && g->instance != nullptr);
                GGML_ASSERT(g->capture_count == 3);
                GGML_ASSERT(g->deferred_input_at == pos_a && g->deferred_input_event == ready2);
            }
        } else {
            for (const auto & kv : cuda_ctx->cuda_graphs) {
                GGML_ASSERT(kv.second->instance == nullptr && kv.second->capture_count == 0);
            }
        }
#endif

        char lbl[64];
        snprintf(lbl, sizeof(lbl), "deferred_b_to_a.iter%d_%c.out_a", iter, defer_a ? 'A' : 'B');
        ok &= check_close(lbl, get_tensor_f32(out_a), ref_a, 1e-4f);
        snprintf(lbl, sizeof(lbl), "deferred_b_to_a.iter%d_%c.out_b", iter, defer_a ? 'A' : 'B');
        ok &= check_close(lbl, get_tensor_f32(out_b), ref_b, 1e-4f);
    }

#ifdef USE_CUDA_GRAPH
    cuda_ctx->cuda_graphs.clear();
#endif
    TEST_CUDA_CHECK(cudaFreeHost(h_pinned));
    TEST_CUDA_CHECK(cudaFree(d_sink));
    TEST_CUDA_CHECK(cudaEventDestroy(ready1));
    TEST_CUDA_CHECK(cudaEventDestroy(ready2));
    TEST_CUDA_CHECK(cudaStreamDestroy(side));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    GGML_UNUSED(cpu);
    return ok;
}

// ----------------------------------------------------------------------------
// 2b2. R4 Finding 1: Failed recapture (ggml_cuda_pool_alloc_failure) must
//      invalidate the entire cache entry (including prior executable and any
//      head segments) and restore temporary GGML_TENSOR_FLAG_OUTPUT barriers.
//      Retrying ordinarily with distinct output buffers must write the new
//      outputs while leaving the previous output buffers completely untouched.
// ----------------------------------------------------------------------------
struct failing_cuda_pool : public ggml_cuda_pool {
    std::unique_ptr<ggml_cuda_pool> inner;
    bool fail_allocs = false;
    int  failed_count = 0;
    ggml_backend_cuda_context * expire_ctx = nullptr;

    explicit failing_cuda_pool(std::unique_ptr<ggml_cuda_pool> p) : inner(std::move(p)) {}

    void * alloc(size_t size, size_t * actual_size) override {
#ifdef USE_CUDA_GRAPH
        if (expire_ctx != nullptr) {
            // Simulate >10s host pause / sweep expiry mid-capture without sleeping.
            expire_ctx->last_graph_eviction_sweep = 0;
            for (auto & kv : expire_ctx->cuda_graphs) {
                kv.second->last_used_time = 0;
            }
        }
#endif
        if (fail_allocs) {
            ++failed_count;
            if (actual_size) {
                *actual_size = 0;
            }
            return nullptr;
        }
        return inner->alloc(size, actual_size);
    }
    void free(void * ptr, size_t size) override {
        inner->free(ptr, size);
    }
};

static bool test_failed_recapture_retry(ggml_backend_t cuda, ggml_backend_t cpu, bool large_for_segments) {
    const char * tag = large_for_segments ? "failed_recapture_retry_seg" : "failed_recapture_retry";
    printf("[%s]\n", tag);
    // N_tok=160 > ggml_cuda_graph_max_tokens (128) with gf->pipelined=true exercises the
    // immediate pipelined-prefill recapture path (changed addresses recapture on the spot).
    const int64_t K_in = 256, R = 64, N_tok = 160;
    const int n_pad_ops = large_for_segments ? 1020 : 4;

    std::vector<float> h_w(K_in * R), h_x1(K_in * N_tok), h_x2(K_in * N_tok), h_def1(K_in * N_tok), h_def2(K_in * N_tok);
    fill_f32(h_w,    310, 0.3f);
    fill_f32(h_x1,   311, 0.5f);
    fill_f32(h_x2,   312, 0.7f);
    fill_f32(h_def1, 313, 0.5f);
    fill_f32(h_def2, 314, 0.9f);
    std::vector<float> h_sentinel(R * N_tok, 77.0f);

    // Build a graph: s0 = scale(x, 1.1) -> cur = add(s0, def_in) -> [n_pad_ops x scale(1.0)] -> out = mul_mat(q4k_w, cur)
    // Q4_K mul_mat allocates q8_1 from cuda_ctx->pool() right at the end (after segment 0 when n_pad_ops=1020).
    auto build_graph_ctx = [&](ggml_backend_t be, ggml_context *& ctx, ggml_cgraph *& gf, ggml_backend_buffer_t & buf,
                               ggml_tensor *& w, ggml_tensor *& x, ggml_tensor *& def_in,
                               ggml_tensor *& s0, ggml_tensor *& out) {
        ggml_init_params ip = { 64 * 1024 * 1024, nullptr, true };
        ctx = ggml_init(ip);
        w      = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, K_in, R);
        x      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K_in, N_tok);
        def_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K_in, N_tok);
        s0     = ggml_scale(ctx, x, 1.1f);
        ggml_tensor * cur = ggml_add(ctx, s0, def_in);
        for (int p = 0; p < n_pad_ops; ++p) {
            cur = ggml_scale(ctx, cur, 1.0f);
        }
        out = ggml_mul_mat(ctx, w, cur);
        gf  = ggml_new_graph_custom(ctx, n_pad_ops + 64, false);
        gf->pipelined = true;
        ggml_build_forward_expand(gf, out);
        buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    };

    // CPU references for run 1 (x1, def1) and run 2 (x2, def2)
    std::vector<float> ref1, ref2;
    {
        ggml_context * rctx = nullptr; ggml_cgraph * rgf = nullptr; ggml_backend_buffer_t rbuf = nullptr;
        ggml_tensor * rw = nullptr, * rx = nullptr, * rd = nullptr, * rs0 = nullptr, * rout = nullptr;
        build_graph_ctx(cpu, rctx, rgf, rbuf, rw, rx, rd, rs0, rout);
        set_tensor_f32(rw, h_w);
        set_tensor_f32(rx, h_x1); set_tensor_f32(rd, h_def1);
        GGML_ASSERT(ggml_backend_graph_compute(cpu, rgf) == GGML_STATUS_SUCCESS);
        ref1 = get_tensor_f32(rout);
        set_tensor_f32(rx, h_x2); set_tensor_f32(rd, h_def2);
        GGML_ASSERT(ggml_backend_graph_compute(cpu, rgf) == GGML_STATUS_SUCCESS);
        ref2 = get_tensor_f32(rout);
        ggml_backend_buffer_free(rbuf);
        ggml_free(rctx);
    }

    ggml_context * ctx = nullptr;
    ggml_cgraph  * gf  = nullptr;
    ggml_backend_buffer_t buf1 = nullptr;
    ggml_tensor * w = nullptr, * x = nullptr, * def_in = nullptr, * s0 = nullptr, * out = nullptr;
    build_graph_ctx(cuda, ctx, gf, buf1, w, x, def_in, s0, out);

    // Allocate distinct second device buffers for x, def_in, out so gf keeps the EXACT SAME
    // graph_key (same gf->nodes[0]) while changing tensor data pointers to force replacement!
    void * d_x1 = x->data, * d_def1 = def_in->data, * d_out1 = out->data;
    void * d_x2 = nullptr, * d_def2 = nullptr, * d_out2 = nullptr;
    TEST_CUDA_CHECK(cudaMalloc(&d_x2,   ggml_nbytes(x)));
    TEST_CUDA_CHECK(cudaMalloc(&d_def2, ggml_nbytes(def_in)));
    TEST_CUDA_CHECK(cudaMalloc(&d_out2, ggml_nbytes(out)));

    set_tensor_f32(w, h_w);
    set_tensor_f32(x, h_x1);
    set_tensor_f32(def_in, h_def1);

    auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(cuda->context);
#ifdef USE_CUDA_GRAPH
    cuda_ctx->cuda_graphs.clear();
    const bool expect_graphs = cuda_graphs_runtime_enabled(cuda_ctx->device);
#endif

    // Ensure the real pool is created, then wrap it with our deterministic failing_cuda_pool.
    (void) cuda_ctx->pool();
    auto wrapper = std::make_unique<failing_cuda_pool>(std::move(cuda_ctx->pools[cuda_ctx->device][0]));
    failing_cuda_pool * fp = wrapper.get();
    cuda_ctx->pools[cuda_ctx->device][0] = std::move(wrapper);

    cudaStream_t side = nullptr;
    cudaEvent_t ready = nullptr;
    TEST_CUDA_CHECK(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
    TEST_CUDA_CHECK(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));

    // Step 1: Seed a valid deferred pipelined-prefill capture on gf using buf1 (d_out1).
    TEST_CUDA_CHECK(cudaEventRecord(ready, side));
    cuda_ctx->deferred_input = def_in;
    cuda_ctx->deferred_input_event = ready;
    GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(cuda);
    const std::vector<float> saved_out1 = get_tensor_f32(out);
    bool ok = check_close("failed_recap.seed_out1", saved_out1, ref1, 1e-1f);
#ifdef USE_CUDA_GRAPH
    if (expect_graphs) {
        GGML_ASSERT(cuda_ctx->cuda_graphs.size() == 1);
        ggml_cuda_graph * g = cuda_ctx->cuda_graphs.begin()->second.get();
        GGML_ASSERT(g != nullptr && g->instance != nullptr && g->capture_count == 1);
        if (large_for_segments && getenv("GGML_CUDA_GRAPH_SEGMENTS") && atoi(getenv("GGML_CUDA_GRAPH_SEGMENTS")) > 1) {
            GGML_ASSERT(!g->head.empty());
        }
    }
#endif

    // Step 2: Switch gf's tensor data pointers to distinct buffers (d_x2, d_def2, d_out2)
    // keeping the EXACT SAME graph_key, and force pool allocation failure during replacement!
    x->data      = d_x2;
    def_in->data = d_def2;
    out->data    = d_out2;
    set_tensor_f32(x, h_x2);
    set_tensor_f32(def_in, h_def2);
    set_tensor_f32(out, h_sentinel);

    GGML_ASSERT((s0->flags & GGML_TENSOR_FLAG_OUTPUT) == 0);
    fp->fail_allocs = true;
    TEST_CUDA_CHECK(cudaEventRecord(ready, side));
    cuda_ctx->deferred_input = def_in;
    cuda_ctx->deferred_input_event = ready;
    const ggml_status fail_st = ggml_backend_graph_compute(cuda, gf);
    fp->fail_allocs = false;
    GGML_ASSERT(fail_st == GGML_STATUS_ALLOC_FAILED);
    GGML_ASSERT(fp->failed_count > 0);
    // Temporary barrier flag MUST be restored even on exception!
    GGML_ASSERT((s0->flags & GGML_TENSOR_FLAG_OUTPUT) == 0);
    // Deferred input pointer MUST be cleared!
    GGML_ASSERT(cuda_ctx->deferred_input == nullptr);
#ifdef USE_CUDA_GRAPH
    if (expect_graphs) {
        // Failed recapture MUST have invalidated the entire cache entry!
        GGML_ASSERT(cuda_ctx->cuda_graphs.empty());
    }
#endif

    // Step 3: Retry ordinarily (non-deferred) on gf with d_out2 — MUST NOT replay d_out1's stale executable!
    // Must write exact ref2 into d_out2 while leaving d_out1 byte-for-byte unchanged!
    GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(cuda);

    const std::vector<float> after_out2 = get_tensor_f32(out);
    std::vector<float> after_out1(R * N_tok);
    TEST_CUDA_CHECK(cudaMemcpy(after_out1.data(), d_out1, ggml_nbytes(out), cudaMemcpyDeviceToHost));
    char l1[64], l2[64];
    snprintf(l1, sizeof(l1), "%s.out2_written", tag);
    snprintf(l2, sizeof(l2), "%s.out1_unchanged", tag);
    ok &= check_close(l1, after_out2, ref2, 1e-1f);
    ok &= check_close(l2, after_out1, saved_out1, 0.0f, 0.0f);

    // Restore original pointers and pool before cleanup (move inner out to a local first
    // so destroying the wrapper never races with moving from fp->inner).
    x->data      = d_x1;
    def_in->data = d_def1;
    out->data    = d_out1;
    {
        auto restored = std::move(fp->inner);
        cuda_ctx->pools[cuda_ctx->device][0] = std::move(restored);
    }
#ifdef USE_CUDA_GRAPH
    cuda_ctx->cuda_graphs.clear();
#endif
    TEST_CUDA_CHECK(cudaFree(d_out2));
    TEST_CUDA_CHECK(cudaFree(d_def2));
    TEST_CUDA_CHECK(cudaFree(d_x2));
    TEST_CUDA_CHECK(cudaEventDestroy(ready));
    TEST_CUDA_CHECK(cudaStreamDestroy(side));
    ggml_backend_buffer_free(buf1);
    ggml_free(ctx);
    return ok;
}

// ----------------------------------------------------------------------------
// 2b3. R5 Finding 1: Active graph entry must NOT be evicted during recording
//      when its timestamp and sweep deadline pass the 10s expiry window.
//      Verifies recorded head segments survive, committed metadata/count
//      describe the live executable, and the next identical call replays.
// ----------------------------------------------------------------------------
static bool test_active_graph_expiry_during_capture(ggml_backend_t cuda, ggml_backend_t cpu) {
    printf("[test_active_graph_expiry_during_capture]\n");
    const int64_t K_in = 256, R = 64, N_tok = 160;
    const int n_pad_ops = 1020; // >= 1000 nodes so GGML_CUDA_GRAPH_SEGMENTS=2 records head segments

    std::vector<float> h_w(K_in * R), h_x(K_in * N_tok), h_def(K_in * N_tok);
    fill_f32(h_w,   330, 0.3f);
    fill_f32(h_x,   331, 0.5f);
    fill_f32(h_def, 332, 0.6f);

    auto build = [&](ggml_backend_t be, ggml_context *& ctx, ggml_cgraph *& gf, ggml_backend_buffer_t & buf,
                     ggml_tensor *& w, ggml_tensor *& x, ggml_tensor *& def_in, ggml_tensor *& out) {
        ggml_init_params ip = { 64 * 1024 * 1024, nullptr, true };
        ctx    = ggml_init(ip);
        w      = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, K_in, R);
        x      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K_in, N_tok);
        def_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K_in, N_tok);
        ggml_tensor * cur = ggml_add(ctx, ggml_scale(ctx, x, 1.1f), def_in);
        // Place a pool-allocating op in the first segment AND one at the end so expire_ctx fires mid-capture
        ggml_tensor * mid_mm = ggml_mul_mat(ctx, w, cur);
        ggml_set_output(mid_mm);
        for (int p = 0; p < n_pad_ops; ++p) {
            cur = ggml_scale(ctx, cur, 1.0f);
        }
        out = ggml_mul_mat(ctx, w, cur);
        gf  = ggml_new_graph_custom(ctx, n_pad_ops + 64, false);
        gf->pipelined = true;
        ggml_build_forward_expand(gf, mid_mm);
        ggml_build_forward_expand(gf, out);
        buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    };

    std::vector<float> ref_out;
    {
        ggml_context * rctx = nullptr; ggml_cgraph * rgf = nullptr; ggml_backend_buffer_t rbuf = nullptr;
        ggml_tensor * rw = nullptr, * rx = nullptr, * rd = nullptr, * rout = nullptr;
        build(cpu, rctx, rgf, rbuf, rw, rx, rd, rout);
        set_tensor_f32(rw, h_w); set_tensor_f32(rx, h_x); set_tensor_f32(rd, h_def);
        GGML_ASSERT(ggml_backend_graph_compute(cpu, rgf) == GGML_STATUS_SUCCESS);
        ref_out = get_tensor_f32(rout);
        ggml_backend_buffer_free(rbuf);
        ggml_free(rctx);
    }

    ggml_context * ctx = nullptr; ggml_cgraph * gf = nullptr; ggml_backend_buffer_t buf = nullptr;
    ggml_tensor * w = nullptr, * x = nullptr, * def_in = nullptr, * out = nullptr;
    build(cuda, ctx, gf, buf, w, x, def_in, out);
    set_tensor_f32(w, h_w); set_tensor_f32(x, h_x); set_tensor_f32(def_in, h_def);

    int expected_pos = -1;
    for (int i = 0; i < gf->n_nodes; ++i) {
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (gf->nodes[i]->src[s] == def_in) {
                expected_pos = i;
                break;
            }
        }
        if (expected_pos >= 0) { break; }
    }
    GGML_ASSERT(expected_pos >= 0);

    auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(cuda->context);
#ifdef USE_CUDA_GRAPH
    cuda_ctx->cuda_graphs.clear();
    const bool expect_graphs = cuda_graphs_runtime_enabled(cuda_ctx->device);
#endif
    (void) cuda_ctx->pool();
    auto wrapper = std::make_unique<failing_cuda_pool>(std::move(cuda_ctx->pools[cuda_ctx->device][0]));
    failing_cuda_pool * fp = wrapper.get();
    fp->expire_ctx = cuda_ctx; // force timestamp + sweep past 10s expiry during capture!
    cuda_ctx->pools[cuda_ctx->device][0] = std::move(wrapper);

    cudaStream_t side = nullptr;
    cudaEvent_t ready = nullptr;
    TEST_CUDA_CHECK(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
    TEST_CUDA_CHECK(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));

    // Call 1: deferred capture with mid-capture expiry triggered by pool alloc
    TEST_CUDA_CHECK(cudaEventRecord(ready, side));
    cuda_ctx->deferred_input = def_in;
    cuda_ctx->deferred_input_event = ready;
    GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(cuda);

    bool ok = check_close("active_expiry.capture_out", get_tensor_f32(out), ref_out, 1e-1f);
#ifdef USE_CUDA_GRAPH
    ggml_cuda_graph * captured_ptr = nullptr;
    if (expect_graphs) {
        GGML_ASSERT(cuda_ctx->cuda_graphs.size() == 1);
        captured_ptr = cuda_ctx->cuda_graphs.begin()->second.get();
        GGML_ASSERT(captured_ptr != nullptr && captured_ptr->instance != nullptr);
        GGML_ASSERT(captured_ptr->capture_count == 1);
        GGML_ASSERT(captured_ptr->deferred_input_at == expected_pos);
        GGML_ASSERT(captured_ptr->deferred_input_event == ready);
        if (getenv("GGML_CUDA_GRAPH_SEGMENTS") && atoi(getenv("GGML_CUDA_GRAPH_SEGMENTS")) > 1) {
            GGML_ASSERT(!captured_ptr->head.empty());
        }
    }
#endif

    // Call 2: even if entry timestamp is stale again, lookup must NOT evict active graph_key and must REPLAY!
    fp->expire_ctx = nullptr;
#ifdef USE_CUDA_GRAPH
    if (expect_graphs) {
        cuda_ctx->last_graph_eviction_sweep = 0;
        captured_ptr->last_used_time = 0;
    }
#endif
    TEST_CUDA_CHECK(cudaEventRecord(ready, side));
    cuda_ctx->deferred_input = def_in;
    cuda_ctx->deferred_input_event = ready;
    GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(cuda);

    ok &= check_close("active_expiry.replay_out", get_tensor_f32(out), ref_out, 1e-1f);
#ifdef USE_CUDA_GRAPH
    if (expect_graphs) {
        GGML_ASSERT(cuda_ctx->cuda_graphs.size() == 1);
        ggml_cuda_graph * g = cuda_ctx->cuda_graphs.begin()->second.get();
        GGML_ASSERT(g == captured_ptr && g->capture_count == 1);
    }
#endif

    {
        auto restored = std::move(fp->inner);
        cuda_ctx->pools[cuda_ctx->device][0] = std::move(restored);
    }
#ifdef USE_CUDA_GRAPH
    cuda_ctx->cuda_graphs.clear();
#endif
    TEST_CUDA_CHECK(cudaEventDestroy(ready));
    TEST_CUDA_CHECK(cudaStreamDestroy(side));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ok;
}

// ----------------------------------------------------------------------------
// 2b4. R5 Finding 2: Pool allocation failure on a concurrent sibling stream
//      during ordinary recapture (after a deferred capture preserved the valid
//      concurrent plan). Must restore curr_stream_no=0, terminate capture on
//      the origin stream with NO participant left capturing, invalidate cache,
//      and allow a clean retry into distinct outputs.
// ----------------------------------------------------------------------------
static bool test_concurrent_sibling_alloc_failure(ggml_backend_t cuda, ggml_backend_t cpu) {
    printf("[test_concurrent_sibling_alloc_failure]\n");
    const int64_t K_in = 256, R = 64, N_tok = 160;

    std::vector<float> h_w(K_in * R), h_x1(K_in * N_tok), h_x2(K_in * N_tok), h_def(K_in * N_tok);
    std::vector<float> h_b1(R * N_tok);
    fill_f32(h_w,   340, 0.3f);
    fill_f32(h_x1,  341, 0.5f);
    fill_f32(h_x2,  342, 0.8f);
    fill_f32(h_def, 343, 0.5f);
    fill_f32(h_b1,  344, 0.4f);
    std::vector<float> h_sentinel(R * N_tok, 88.0f);

    auto build = [&](ggml_backend_t be, ggml_context *& ctx, ggml_cgraph *& gf, ggml_backend_buffer_t & buf,
                     ggml_tensor *& w, ggml_tensor *& x, ggml_tensor *& def_in, ggml_tensor *& b1_bias,
                     ggml_tensor *& root, ggml_tensor *& b1_mm, ggml_tensor *& b1_out,
                     ggml_tensor *& b2_sc, ggml_tensor *& b2_mm, ggml_tensor *& out) {
        ggml_init_params ip = { 64 * 1024 * 1024, nullptr, true };
        ctx     = ggml_init(ip);
        w       = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, K_in, R);
        x       = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K_in, N_tok);
        def_in  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K_in, N_tok);
        b1_bias = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, R, N_tok);
        root    = ggml_add(ctx, ggml_scale(ctx, x, 1.0f), def_in);
        // Branch 1 (stream 1): Q4_K mul_mat + add
        b1_mm   = ggml_mul_mat(ctx, w, root);
        b1_out  = ggml_add(ctx, b1_mm, b1_bias);
        // Branch 2 (stream 2): scale + Q4_K mul_mat (allocates from stream 2 pool!)
        b2_sc   = ggml_scale(ctx, root, 0.75f);
        b2_mm   = ggml_mul_mat(ctx, w, b2_sc);
        // Join:
        out     = ggml_add(ctx, b1_out, b2_mm);
        gf      = ggml_new_graph(ctx);
        gf->pipelined = true;
        ggml_build_forward_expand(gf, out);
        buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    };

    std::vector<float> ref1, ref2;
    {
        ggml_context * rctx = nullptr; ggml_cgraph * rgf = nullptr; ggml_backend_buffer_t rbuf = nullptr;
        ggml_tensor * rw, * rx, * rd, * rb1, * rroot, * rb1m, * rb1o, * rb2s, * rb2m, * rout;
        build(cpu, rctx, rgf, rbuf, rw, rx, rd, rb1, rroot, rb1m, rb1o, rb2s, rb2m, rout);
        set_tensor_f32(rw, h_w); set_tensor_f32(rd, h_def); set_tensor_f32(rb1, h_b1);
        set_tensor_f32(rx, h_x1);
        GGML_ASSERT(ggml_backend_graph_compute(cpu, rgf) == GGML_STATUS_SUCCESS);
        ref1 = get_tensor_f32(rout);
        set_tensor_f32(rx, h_x2);
        GGML_ASSERT(ggml_backend_graph_compute(cpu, rgf) == GGML_STATUS_SUCCESS);
        ref2 = get_tensor_f32(rout);
        ggml_backend_buffer_free(rbuf);
        ggml_free(rctx);
    }

    ggml_context * ctx = nullptr; ggml_cgraph * gf = nullptr; ggml_backend_buffer_t buf = nullptr;
    ggml_tensor * w, * x, * def_in, * b1_bias, * root, * b1_mm, * b1_out, * b2_sc, * b2_mm, * out;
    build(cuda, ctx, gf, buf, w, x, def_in, b1_bias, root, b1_mm, b1_out, b2_sc, b2_mm, out);

    void * d_x1 = x->data, * d_out1 = out->data;
    void * d_x2 = nullptr, * d_out2 = nullptr;
    TEST_CUDA_CHECK(cudaMalloc(&d_x2,   ggml_nbytes(x)));
    TEST_CUDA_CHECK(cudaMalloc(&d_out2, ggml_nbytes(out)));

    set_tensor_f32(w, h_w); set_tensor_f32(x, h_x1); set_tensor_f32(def_in, h_def); set_tensor_f32(b1_bias, h_b1);

    auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(cuda->context);
#ifdef USE_CUDA_GRAPH
    cuda_ctx->cuda_graphs.clear();
    const bool expect_graphs = cuda_graphs_runtime_enabled(cuda_ctx->device);
#endif

    // Arm a valid 2-stream concurrent plan on root -> {stream1: b1_mm, b1_out; stream2: b2_sc, b2_mm} -> out.
    {
        ggml_cuda_stream_context & sctx = cuda_ctx->stream_context();
        sctx.reset();
        ggml_cuda_concurrent_event ev(2);
        ev.join_node = out;
        ev.stream_mapping[b1_mm]  = 1;
        ev.stream_mapping[b1_out] = 1;
        ev.stream_mapping[b2_sc]  = 2;
        ev.stream_mapping[b2_mm]  = 2;
        ev.original_order = { b1_mm, b1_out, b2_sc, b2_mm };
        GGML_ASSERT(ev.is_valid());
        sctx.concurrent_events.emplace(root, std::move(ev));
    }

    // Wrap sibling stream 2's pool so we can inject pool failure on stream 2 BEFORE join!
    cuda_ctx->curr_stream_no = 2;
    (void) cuda_ctx->pool();
    auto wrapper2 = std::make_unique<failing_cuda_pool>(std::move(cuda_ctx->pools[cuda_ctx->device][2]));
    failing_cuda_pool * fp2 = wrapper2.get();
    cuda_ctx->pools[cuda_ctx->device][2] = std::move(wrapper2);
    cuda_ctx->curr_stream_no = 0;

    cudaStream_t side = nullptr;
    cudaEvent_t ready = nullptr;
    TEST_CUDA_CHECK(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
    TEST_CUDA_CHECK(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));

    // Step 1: Seed deferred capture (runs on stream 0, preserves valid concurrent plan).
    TEST_CUDA_CHECK(cudaEventRecord(ready, side));
    cuda_ctx->deferred_input = def_in;
    cuda_ctx->deferred_input_event = ready;
    GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(cuda);
    const std::vector<float> saved_out1 = get_tensor_f32(out);
    bool ok = check_close("sib_alloc_fail.seed_out1", saved_out1, ref1, 1e-1f);
    GGML_ASSERT(cuda_ctx->stream_context().concurrent_events.size() == 1);

    // Step 2: Switch to ordinary (non-deferred) with distinct buffers (d_x2, d_out2) and inject
    // pool failure on sibling stream 2 BEFORE join!
    x->data   = d_x2;
    out->data = d_out2;
    set_tensor_f32(x, h_x2);
    set_tensor_f32(out, h_sentinel);
    fp2->fail_allocs = true;
    const ggml_status fail_st = ggml_backend_graph_compute(cuda, gf);
    fp2->fail_allocs = false;

    GGML_ASSERT(fail_st == GGML_STATUS_ALLOC_FAILED);
    GGML_ASSERT(fp2->failed_count > 0);
    // Stream 0 MUST be current after unwind!
    GGML_ASSERT(cuda_ctx->curr_stream_no == 0);
    // NO participant stream (0, 1, 2) may still be capturing!
    for (int s = 0; s <= 2; ++s) {
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusInvalidated;
        TEST_CUDA_CHECK(cudaStreamIsCapturing(cuda_ctx->stream(cuda_ctx->device, s), &cap_st));
        GGML_ASSERT(cap_st == cudaStreamCaptureStatusNone);
    }
#ifdef USE_CUDA_GRAPH
    if (expect_graphs) {
        GGML_ASSERT(cuda_ctx->cuda_graphs.empty());
    }
#endif

    // Step 3: Retry ordinarily with d_out2 -> must succeed, write exact ref2, and leave d_out1 untouched!
    GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(cuda);

    const std::vector<float> after_out2 = get_tensor_f32(out);
    std::vector<float> after_out1(R * N_tok);
    TEST_CUDA_CHECK(cudaMemcpy(after_out1.data(), d_out1, ggml_nbytes(out), cudaMemcpyDeviceToHost));
    ok &= check_close("sib_alloc_fail.out2_written",   after_out2, ref2,       1e-1f);
    ok &= check_close("sib_alloc_fail.out1_unchanged", after_out1, saved_out1, 0.0f, 0.0f);

    // Clean teardown
    x->data   = d_x1;
    out->data = d_out1;
    cuda_ctx->stream_context().reset();
    {
        auto restored2 = std::move(fp2->inner);
        cuda_ctx->pools[cuda_ctx->device][2] = std::move(restored2);
    }
#ifdef USE_CUDA_GRAPH
    cuda_ctx->cuda_graphs.clear();
#endif
    TEST_CUDA_CHECK(cudaFree(d_out2));
    TEST_CUDA_CHECK(cudaFree(d_x2));
    TEST_CUDA_CHECK(cudaEventDestroy(ready));
    TEST_CUDA_CHECK(cudaStreamDestroy(side));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ok;
}

// ----------------------------------------------------------------------------
// 2c. R3 Finding 1: K=2 prefill SSM_CONV on partial 8-token tiles (T=33, T=39)
//     and full-tile control (T=40) with sx in its OWN exact-size CUDA buffer
//     so any tail over-read crosses the allocation boundary under memcheck.
// ----------------------------------------------------------------------------
static bool test_ssm_conv_k2_prefill(ggml_backend_t cuda, ggml_backend_t cpu) {
    printf("[test_ssm_conv_k2_prefill]\n");
    const int64_t C = 128, K = 2;
    bool ok = true;
    for (int64_t T : { int64_t(33), int64_t(39), int64_t(40) }) {
        std::vector<float> h_sx((K - 1 + T) * C), h_c(K * C);
        fill_f32(h_sx, 280 + (uint32_t) T, 0.5f);
        fill_f32(h_c,  290 + (uint32_t) T, 0.5f);

        auto run = [&](ggml_backend_t be, bool exact_cuda_sx, std::vector<float> & out_v) {
            ggml_init_params ip = { 16 * 1024 * 1024, nullptr, true };
            ggml_context * ctx = ggml_init(ip);
            ggml_tensor * sx  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K - 1 + T, C, 1);
            ggml_tensor * c   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, C);
            ggml_tensor * out = ggml_ssm_conv(ctx, sx, c);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, out);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
            void * exact_sx_dev = nullptr;
            void * orig_sx_data = sx->data;
            if (exact_cuda_sx) {
                // Allocate sx at the exact logical byte size via cudaMalloc so any
                // over-read beyond sx immediately faults under compute-sanitizer memcheck.
                TEST_CUDA_CHECK(cudaMalloc(&exact_sx_dev, ggml_nbytes(sx)));
                sx->data = exact_sx_dev;
            }
            set_tensor_f32(sx, h_sx);
            set_tensor_f32(c, h_c);
            GGML_ASSERT(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(be);
            out_v = get_tensor_f32(out);
            if (exact_cuda_sx) {
                sx->data = orig_sx_data;
                TEST_CUDA_CHECK(cudaFree(exact_sx_dev));
            }
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
        };

        std::vector<float> ref_v, gpu_v;
        run(cpu,  false, ref_v);
        run(cuda, true,  gpu_v);
        char lbl[64];
        snprintf(lbl, sizeof(lbl), "ssm_conv_k2_T%lld", (long long) T);
        ok &= check_close(lbl, gpu_v, ref_v, 1e-4f);
    }
    return ok;
}

// ----------------------------------------------------------------------------
// 2d. R3 Adjacent: standalone short_conv where cc itself (shape [K, C, 1]) is
//     passed as conv filter ggml_ssm_conv(ctx, cc, cc). Must refuse standalone
//     short_conv fusion; paired with identical external-filter positive control.
// ----------------------------------------------------------------------------
static bool test_short_conv_cc_as_filter(ggml_backend_t cuda, ggml_backend_t cpu, bool use_cc_as_w) {
    const char * tag = use_cc_as_w ? "short_conv_cc_as_filter" : "short_conv_cc_as_filter_ctrl";
    printf("[%s]\n", tag);
    const int64_t C = 128, K = 4;
    std::vector<float> h_cur(C), h_past((K - 1) * C), h_cw(K * C), h_z((K - 1) * C, 0.0f);
    fill_f32(h_cur,  350, 0.5f);
    fill_f32(h_past, 351, 0.5f);
    fill_f32(h_cw,   352, 0.4f);

    auto run = [&](ggml_backend_t be, std::vector<float> & out_v, std::vector<float> & st_v) {
        ggml_init_params ip = { 16 * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * cur   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C, 1);
        ggml_tensor * past  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K - 1, C, 1);
        ggml_tensor * state = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (K - 1) * C, 1);
        ggml_tensor * ext_w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, C);
        ggml_tensor * cc    = ggml_concat(ctx, past, ggml_transpose(ctx, ggml_reshape_3d(ctx, cur, C, 1, 1)), 0);
        ggml_tensor * tail  = ggml_view_3d(ctx, cc, K - 1, C, 1, cc->nb[1], cc->nb[2], sizeof(float));
        ggml_tensor * cell  = ggml_view_2d(ctx, state, (K - 1) * C, 1, state->nb[1], 0);
        ggml_tensor * cpy   = ggml_cpy(ctx, tail, cell);
        ggml_tensor * conv  = ggml_reshape_2d(ctx, ggml_ssm_conv(ctx, cc, use_cc_as_w ? cc : ext_w), C, 1);
        ggml_tensor * out   = ggml_scale(ctx, ggml_add(ctx, cur, conv), 0.5f);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, cpy);
        ggml_build_forward_expand(gf, out);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        set_tensor_f32(cur, h_cur);
        set_tensor_f32(past, h_past);
        set_tensor_f32(state, h_z);
        set_tensor_f32(ext_w, h_cw);
        GGML_ASSERT(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(be);
        out_v = get_tensor_f32(out);
        st_v  = get_tensor_f32(state);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    };

    std::vector<float> ref_out, ref_st, gpu_out, gpu_st;
    run(cpu,  ref_out, ref_st);
    run(cuda, gpu_out, gpu_st);
    char l1[64], l2[64];
    snprintf(l1, sizeof(l1), "%s.out", tag);
    snprintf(l2, sizeof(l2), "%s.state", tag);
    return check_close(l1, gpu_out, ref_out, 1e-4f) && check_close(l2, gpu_st, ref_st, 1e-4f);
}

// ----------------------------------------------------------------------------
// 3. Finding 3B: Two-CTA NVFP4 down+reduce+short_conv (K_conv=2, C=n_used=8)
//    where a single [1, 8, 1] F32 tensor is BOTH routing weights and past
//    (with cell pointing to its storage). Must refuse fusion!
//    Paired with a non-conflicting in-place past==cell positive control.
// ----------------------------------------------------------------------------
static bool test_nvfp4_probs_eq_past(ggml_backend_t cuda, ggml_backend_t cpu, bool alias_probs_past) {
    const char * tag = alias_probs_past ? "nvfp4_probs_eq_past" : "nvfp4_past_inplace_ok";
    printf("[%s]\n", tag);
    const int64_t K_in = 256, C = 8, E = 8, U = 8, K_conv = 2;

    std::vector<float> h_wdn(K_in * C * E), h_xdn(K_in * U), h_wts(U), h_past((K_conv - 1) * C), h_cw(K_conv * C);
    fill_f32(h_wdn,  301, 0.4f);
    fill_f32(h_xdn,  302, 0.5f);
    fill_f32(h_wts,  303, 0.8f);
    fill_f32(h_past, 304, 0.7f);
    fill_f32(h_cw,   305, 0.4f);
    std::vector<int32_t> h_ids = { 0, 1, 2, 3, 4, 5, 6, 7 };

    auto run = [&](ggml_backend_t be, std::vector<float> & out_v, std::vector<float> & st_v) {
        ggml_init_params ip = { 32 * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * w_dn = ggml_new_tensor_3d(ctx, GGML_TYPE_NVFP4, K_in, C, E);
        ggml_tensor * x_dn = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K_in, U, 1);
        ggml_tensor * ids  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, U, 1);
        ggml_tensor * shared_past = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K_conv - 1, C, 1); // [1, 8, 1]
        ggml_tensor * wts  = alias_probs_past ? shared_past : ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, U, 1);
        ggml_tensor * cw   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K_conv, C);

        ggml_tensor * dn   = ggml_mul_mat_id(ctx, w_dn, x_dn, ids);
        ggml_tensor * prod = ggml_mul(ctx, dn, wts);
        ggml_tensor * sum  = ggml_view_2d(ctx, prod, C, 1, prod->nb[2], 0);
        for (int64_t u = 1; u < U; ++u) {
            sum = ggml_add(ctx, sum, ggml_view_2d(ctx, prod, C, 1, prod->nb[2], u * prod->nb[1]));
        }
        ggml_tensor * x    = ggml_concat(ctx, shared_past, ggml_transpose(ctx, ggml_reshape_3d(ctx, sum, C, 1, 1)), 0);
        ggml_tensor * tail = ggml_view_3d(ctx, x, K_conv - 1, C, 1, x->nb[1], x->nb[2], sizeof(float));
        ggml_tensor * cell = ggml_view_2d(ctx, shared_past, (K_conv - 1) * C, 1, (K_conv - 1) * C * sizeof(float), 0);
        ggml_tensor * cpy  = ggml_cpy(ctx, tail, cell);
        ggml_tensor * conv = ggml_reshape_2d(ctx, ggml_ssm_conv(ctx, x, cw), C, 1);
        ggml_tensor * out  = ggml_scale(ctx, ggml_add(ctx, sum, conv), 0.75f);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, cpy);
        ggml_build_forward_expand(gf, out);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        set_tensor_f32(w_dn, h_wdn);
        set_tensor_f32(x_dn, h_xdn);
        ggml_backend_tensor_set(ids, h_ids.data(), 0, ggml_nbytes(ids));
        set_tensor_f32(shared_past, alias_probs_past ? h_wts : h_past);
        if (!alias_probs_past) {
            set_tensor_f32(wts, h_wts);
        }
        set_tensor_f32(cw, h_cw);

        GGML_ASSERT(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(be);
        out_v = get_tensor_f32(out);
        st_v  = get_tensor_f32(shared_past);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    };

    std::vector<float> ref_out, ref_st, gpu_out, gpu_st;
    run(cpu,  ref_out, ref_st);
    run(cuda, gpu_out, gpu_st);
    char l1[64], l2[64];
    snprintf(l1, sizeof(l1), "%s.out", tag);
    snprintf(l2, sizeof(l2), "%s.state", tag);
    return check_close(l1, gpu_out, ref_out, 5e-2f) && check_close(l2, gpu_st, ref_st, 5e-2f);
}

// ----------------------------------------------------------------------------
// 4. Finding 4: grouped MMVF/MMVQ must NOT execute non-COMPUTE MMs or
//    ordered-but-disabled in-place sigmoids (ggml_build_forward_order).
// ----------------------------------------------------------------------------
static bool test_disabled_mm_and_sigmoid(ggml_backend_t cuda, ggml_backend_t cpu) {
    printf("[test_disabled_mm_and_sigmoid]\n");
    const int64_t K_in = 256, R = 64;
    std::vector<float> h_x(K_in), h_w0(K_in * R), h_w1(K_in * R), h_sentinel(R, 42.0f);
    fill_f32(h_x,  401, 0.5f);
    fill_f32(h_w0, 402, 0.4f);
    fill_f32(h_w1, 403, 0.4f);

    bool ok = true;
    for (ggml_type wt : { GGML_TYPE_BF16, GGML_TYPE_Q4_K }) {
        const char * wname = wt == GGML_TYPE_BF16 ? "bf16" : "q4k";

        // Subcase A: 2 enabled MMs followed by an order-only (disabled) in-place sigmoid of the 2nd.
        auto run_sig = [&](ggml_backend_t be, std::vector<float> & v0, std::vector<float> & v1) {
            ggml_init_params ip = { 32 * 1024 * 1024, nullptr, true };
            ggml_context * ctx = ggml_init(ip);
            ggml_tensor * x  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K_in, 1);
            ggml_tensor * w0 = ggml_new_tensor_2d(ctx, wt, K_in, R);
            ggml_tensor * w1 = ggml_new_tensor_2d(ctx, wt, K_in, R);
            ggml_tensor * y0 = ggml_mul_mat(ctx, w0, x);
            ggml_tensor * y1 = ggml_mul_mat(ctx, w1, x);
            ggml_tensor * sg = ggml_sigmoid_inplace(ctx, y1);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, y0);
            ggml_build_forward_expand(gf, y1);
            // Add in-place sigmoid to graph order WITHOUT GGML_TENSOR_FLAG_COMPUTE
            ggml_build_forward_order(gf, sg);
            GGML_ASSERT((y0->flags & GGML_TENSOR_FLAG_COMPUTE) != 0);
            GGML_ASSERT((y1->flags & GGML_TENSOR_FLAG_COMPUTE) != 0);
            GGML_ASSERT((sg->flags & GGML_TENSOR_FLAG_COMPUTE) == 0);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
            set_tensor_f32(x, h_x);
            set_tensor_f32(w0, h_w0);
            set_tensor_f32(w1, h_w1);
            GGML_ASSERT(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(be);
            v0 = get_tensor_f32(y0);
            v1 = get_tensor_f32(y1);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
        };
        std::vector<float> r0, r1, g0, g1;
        run_sig(cpu, r0, r1);
        run_sig(cuda, g0, g1);
        char lbl[64];
        snprintf(lbl, sizeof(lbl), "disabled_sig_%s.y0", wname);
        ok &= check_close(lbl, g0, r0, 5e-2f);
        snprintf(lbl, sizeof(lbl), "disabled_sig_%s.y1_linear", wname);
        ok &= check_close(lbl, g1, r1, 5e-2f);

        // Subcase B: 1 enabled MM + 1 order-only (disabled) MM initialized to 42.0f.
        {
            ggml_init_params ip = { 32 * 1024 * 1024, nullptr, true };
            ggml_context * ctx = ggml_init(ip);
            ggml_tensor * x  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K_in, 1);
            ggml_tensor * w0 = ggml_new_tensor_2d(ctx, wt, K_in, R);
            ggml_tensor * w1 = ggml_new_tensor_2d(ctx, wt, K_in, R);
            ggml_tensor * y0 = ggml_mul_mat(ctx, w0, x);
            ggml_tensor * y1 = ggml_mul_mat(ctx, w1, x);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, y0);
            ggml_build_forward_order(gf, y1);
            GGML_ASSERT((y0->flags & GGML_TENSOR_FLAG_COMPUTE) != 0);
            GGML_ASSERT((y1->flags & GGML_TENSOR_FLAG_COMPUTE) == 0);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
            set_tensor_f32(x, h_x);
            set_tensor_f32(w0, h_w0);
            set_tensor_f32(w1, h_w1);
            set_tensor_f32(y1, h_sentinel);
            GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(cuda);
            snprintf(lbl, sizeof(lbl), "disabled_mm_%s.y0", wname);
            ok &= check_close(lbl, get_tensor_f32(y0), r0, 5e-2f);
            snprintf(lbl, sizeof(lbl), "disabled_mm_%s.y1_untouched", wname);
            ok &= check_close(lbl, get_tensor_f32(y1), h_sentinel, 0.0f, 0.0f);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
        }
    }
    return ok;
}

// ----------------------------------------------------------------------------
// 5. Follow-up 2A: Specific Finding-5 test: C=U=K_conv=4 where `dn` itself
//    (shape [4, 4, 1], NO intervening reshape!) is passed as conv filter `cw`.
//    Paired with identical positive control using external `cw`.
// ----------------------------------------------------------------------------
static bool test_nvfp4_dn_as_filter(ggml_backend_t cuda, ggml_backend_t cpu, bool use_dn_as_cw) {
    const char * tag = use_dn_as_cw ? "nvfp4_dn_as_filter" : "nvfp4_dn_as_filter_ctrl";
    printf("[%s]\n", tag);
    const int64_t K_in = 256, C = 4, E = 8, U = 4, K_conv = 4;

    std::vector<float> h_wdn(K_in * C * E), h_xdn(K_in * U), h_wts(U), h_past((K_conv - 1) * C), h_cw(K_conv * C), h_z((K_conv - 1) * C, 0.0f);
    fill_f32(h_wdn,  501, 0.4f);
    fill_f32(h_xdn,  502, 0.5f);
    fill_f32(h_wts,  503, 0.5f);
    fill_f32(h_past, 504, 0.5f);
    fill_f32(h_cw,   505, 0.4f);
    std::vector<int32_t> h_ids = { 0, 2, 5, 7 };

    auto run = [&](ggml_backend_t be, std::vector<float> & out_v, std::vector<float> & st_v) {
        ggml_init_params ip = { 32 * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * w_dn  = ggml_new_tensor_3d(ctx, GGML_TYPE_NVFP4, K_in, C, E);
        ggml_tensor * x_dn  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K_in, U, 1);
        ggml_tensor * ids   = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, U, 1);
        ggml_tensor * wts   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, U, 1);
        ggml_tensor * past  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K_conv - 1, C, 1);
        ggml_tensor * state = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (K_conv - 1) * C, 1);
        ggml_tensor * ext_w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K_conv, C);

        ggml_tensor * dn    = ggml_mul_mat_id(ctx, w_dn, x_dn, ids); // [4, 4, 1] == [K_conv, C, 1]
        ggml_tensor * prod  = ggml_mul(ctx, dn, wts);
        ggml_tensor * sum   = ggml_view_2d(ctx, prod, C, 1, prod->nb[2], 0);
        for (int64_t u = 1; u < U; ++u) {
            sum = ggml_add(ctx, sum, ggml_view_2d(ctx, prod, C, 1, prod->nb[2], u * prod->nb[1]));
        }
        ggml_tensor * x     = ggml_concat(ctx, past, ggml_transpose(ctx, ggml_reshape_3d(ctx, sum, C, 1, 1)), 0);
        ggml_tensor * tail  = ggml_view_3d(ctx, x, K_conv - 1, C, 1, x->nb[1], x->nb[2], sizeof(float));
        ggml_tensor * cell  = ggml_view_2d(ctx, state, (K_conv - 1) * C, 1, state->nb[1], 0);
        ggml_tensor * cpy   = ggml_cpy(ctx, tail, cell);
        // NO intervening reshape: SSM_CONV directly follows CPY, reading `dn` itself as filter!
        ggml_tensor * cw    = use_dn_as_cw ? dn : ext_w;
        ggml_tensor * conv  = ggml_reshape_2d(ctx, ggml_ssm_conv(ctx, x, cw), C, 1);
        ggml_tensor * out   = ggml_scale(ctx, ggml_add(ctx, sum, conv), 0.75f);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, cpy);
        ggml_build_forward_expand(gf, out);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        set_tensor_f32(w_dn, h_wdn);
        set_tensor_f32(x_dn, h_xdn);
        ggml_backend_tensor_set(ids, h_ids.data(), 0, ggml_nbytes(ids));
        set_tensor_f32(wts, h_wts);
        set_tensor_f32(past, h_past);
        set_tensor_f32(state, h_z);
        set_tensor_f32(ext_w, h_cw);

        GGML_ASSERT(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(be);
        out_v = get_tensor_f32(out);
        st_v  = get_tensor_f32(state);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    };

    std::vector<float> ref_out, ref_st, gpu_out, gpu_st;
    run(cpu,  ref_out, ref_st);
    run(cuda, gpu_out, gpu_st);
    char l1[64], l2[64];
    snprintf(l1, sizeof(l1), "%s.out", tag);
    snprintf(l2, sizeof(l2), "%s.state", tag);
    return check_close(l1, gpu_out, ref_out, 5e-2f) && check_close(l2, gpu_st, ref_st, 5e-2f);
}

// ----------------------------------------------------------------------------
// 6. Follow-up 1B: Partial-warp NVFP4 down+reduce+short_conv (C % 4 == 1, 2, 3)
// ----------------------------------------------------------------------------
static bool test_nvfp4_partial_warp(ggml_backend_t cuda, ggml_backend_t cpu) {
    printf("[test_nvfp4_partial_warp]\n");
    const int64_t K_in = 256, E = 8, U = 8, K_conv = 4;
    bool ok = true;
    for (int64_t C : { int64_t(5), int64_t(6), int64_t(7), int64_t(129), int64_t(130), int64_t(131) }) {
        std::vector<float> h_wdn(K_in * C * E), h_xdn(K_in * U), h_wts(U), h_past((K_conv - 1) * C), h_cw(K_conv * C), h_z((K_conv - 1) * C, 0.0f);
        fill_f32(h_wdn,  600 + (uint32_t) C, 0.4f);
        fill_f32(h_xdn,  700 + (uint32_t) C, 0.5f);
        fill_f32(h_wts,  800 + (uint32_t) C, 0.5f);
        fill_f32(h_past, 900 + (uint32_t) C, 0.5f);
        fill_f32(h_cw,  1000 + (uint32_t) C, 0.4f);
        std::vector<int32_t> h_ids = { 0, 1, 2, 3, 4, 5, 6, 7 };

        auto run = [&](ggml_backend_t be, std::vector<float> & out_v, std::vector<float> & st_v) {
            ggml_init_params ip = { 32 * 1024 * 1024, nullptr, true };
            ggml_context * ctx = ggml_init(ip);
            ggml_tensor * w_dn  = ggml_new_tensor_3d(ctx, GGML_TYPE_NVFP4, K_in, C, E);
            ggml_tensor * x_dn  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K_in, U, 1);
            ggml_tensor * ids   = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, U, 1);
            ggml_tensor * wts   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, U, 1);
            ggml_tensor * past  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K_conv - 1, C, 1);
            ggml_tensor * state = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (K_conv - 1) * C, 1);
            ggml_tensor * cw    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K_conv, C);

            ggml_tensor * dn    = ggml_mul_mat_id(ctx, w_dn, x_dn, ids);
            ggml_tensor * prod  = ggml_mul(ctx, dn, wts);
            ggml_tensor * sum   = ggml_view_2d(ctx, prod, C, 1, prod->nb[2], 0);
            for (int64_t u = 1; u < U; ++u) {
                sum = ggml_add(ctx, sum, ggml_view_2d(ctx, prod, C, 1, prod->nb[2], u * prod->nb[1]));
            }
            ggml_tensor * x     = ggml_concat(ctx, past, ggml_transpose(ctx, ggml_reshape_3d(ctx, sum, C, 1, 1)), 0);
            ggml_tensor * tail  = ggml_view_3d(ctx, x, K_conv - 1, C, 1, x->nb[1], x->nb[2], sizeof(float));
            ggml_tensor * cell  = ggml_view_2d(ctx, state, (K_conv - 1) * C, 1, state->nb[1], 0);
            ggml_tensor * cpy   = ggml_cpy(ctx, tail, cell);
            ggml_tensor * conv  = ggml_reshape_2d(ctx, ggml_ssm_conv(ctx, x, cw), C, 1);
            ggml_tensor * out   = ggml_scale(ctx, ggml_add(ctx, sum, conv), 0.75f);

            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, cpy);
            ggml_build_forward_expand(gf, out);

            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
            set_tensor_f32(w_dn, h_wdn);
            set_tensor_f32(x_dn, h_xdn);
            ggml_backend_tensor_set(ids, h_ids.data(), 0, ggml_nbytes(ids));
            set_tensor_f32(wts, h_wts);
            set_tensor_f32(past, h_past);
            set_tensor_f32(state, h_z);
            set_tensor_f32(cw, h_cw);

            GGML_ASSERT(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(be);
            out_v = get_tensor_f32(out);
            st_v  = get_tensor_f32(state);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
        };

        std::vector<float> ref_out, ref_st, gpu_out, gpu_st;
        run(cpu,  ref_out, ref_st);
        run(cuda, gpu_out, gpu_st);
        char l1[64], l2[64];
        snprintf(l1, sizeof(l1), "nvfp4_partial_C%lld.out", (long long) C);
        snprintf(l2, sizeof(l2), "nvfp4_partial_C%lld.state", (long long) C);
        ok &= check_close(l1, gpu_out, ref_out, 5e-2f) && check_close(l2, gpu_st, ref_st, 5e-2f);
    }
    return ok;
}

// ----------------------------------------------------------------------------
// 7. Follow-up 1A: 4-way pre_attn with partial Q overlap (q_overlap=true)
// ----------------------------------------------------------------------------
static bool test_pre_attn_q_overlap(ggml_backend_t cuda, ggml_backend_t cpu) {
    printf("[test_pre_attn_q_overlap]\n");
    const int64_t D = 128, H_q = 6, H_kv = 2, D_rel = 16, n_ext = 8, K_conv = 4, n_ctx = 8;
    const int64_t C_kv = D * H_kv;

    std::vector<float> h_qbuf(D * (H_q + 1)), h_qw(D), h_qf(1, 1.3f);
    std::vector<float> h_rin(D_rel * H_q), h_rw(D_rel * n_ext), h_sinks(H_q);
    std::vector<float> h_kin(C_kv), h_kp((K_conv - 1) * C_kv), h_kcw(K_conv * C_kv);
    std::vector<float> h_vin(C_kv), h_vp((K_conv - 1) * C_kv), h_vcw(K_conv * C_kv);
    std::vector<float> h_z_st((K_conv - 1) * C_kv, 0.0f), h_z_kv(C_kv * n_ctx, 0.0f);
    fill_f32(h_qbuf, 1101, 0.6f); fill_f32(h_qw, 1102, 0.5f);
    fill_f32(h_rin, 1103, 0.5f);  fill_f32(h_rw, 1104, 0.4f); fill_f32(h_sinks, 1105, 0.3f);
    fill_f32(h_kin, 1106, 0.5f);  fill_f32(h_kp, 1107, 0.5f); fill_f32(h_kcw, 1108, 0.4f);
    fill_f32(h_vin, 1109, 0.5f);  fill_f32(h_vp, 1110, 0.5f); fill_f32(h_vcw, 1111, 0.4f);
    int64_t idx_val = 3;

    auto run = [&](ggml_backend_t be, bool force_overlap,
                   std::vector<float> & qv, std::vector<float> & rv,
                   std::vector<float> & kst, std::vector<float> & kkv,
                   std::vector<float> & vst, std::vector<float> & vkv) {
        ggml_init_params ip = { 64 * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * q_buf  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, H_q + 1, 1);
        ggml_tensor * q_in   = ggml_view_3d(ctx, q_buf, D, H_q, 1, D * sizeof(float), D * H_q * sizeof(float), 0);
        ggml_tensor * q_w    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D);
        ggml_tensor * q_f    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
        ggml_tensor * r_in   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D_rel, H_q, 1);
        ggml_tensor * r_w    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D_rel, n_ext);
        ggml_tensor * sinks  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, H_q, 1);
        ggml_tensor * k_in   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C_kv, 1);
        ggml_tensor * k_past = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K_conv - 1, C_kv, 1);
        ggml_tensor * k_st   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (K_conv - 1) * C_kv, 1);
        ggml_tensor * k_cw   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K_conv, C_kv);
        ggml_tensor * k_kv   = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, C_kv, n_ctx);
        ggml_tensor * v_in   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C_kv, 1);
        ggml_tensor * v_past = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K_conv - 1, C_kv, 1);
        ggml_tensor * v_st   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (K_conv - 1) * C_kv, 1);
        ggml_tensor * v_cw   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K_conv, C_kv);
        ggml_tensor * v_kv   = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, C_kv, n_ctx);
        ggml_tensor * idxs   = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, 1);

        ggml_tensor * q_out  = ggml_mul(ctx, ggml_scale(ctx, ggml_l2_norm(ctx, ggml_mul(ctx, q_in, q_w), 1e-6f), 4.0f), q_f);
        ggml_tensor * r_clip = ggml_scale(ctx, ggml_l2_norm(ctx, r_in, 1e-6f), 4.0f);
        ggml_tensor * r_out  = ggml_sub(ctx, ggml_mul_mat(ctx, ggml_pad(ctx, r_w, 0, 1, 0, 0), r_clip), sinks);

        ggml_tensor * kx     = ggml_concat(ctx, k_past, ggml_transpose(ctx, ggml_reshape_3d(ctx, k_in, C_kv, 1, 1)), 0);
        ggml_tensor * k_cpy  = ggml_cpy(ctx, ggml_view_3d(ctx, kx, K_conv - 1, C_kv, 1, kx->nb[1], kx->nb[2], sizeof(float)),
                                             ggml_view_2d(ctx, k_st, (K_conv - 1) * C_kv, 1, k_st->nb[1], 0));
        ggml_tensor * k_sc   = ggml_scale(ctx, ggml_add(ctx, k_in, ggml_reshape_2d(ctx, ggml_ssm_conv(ctx, kx, k_cw), C_kv, 1)), 0.5f);
        ggml_tensor * k_norm = ggml_scale(ctx, ggml_l2_norm(ctx, ggml_reshape_3d(ctx, k_sc, D, H_kv, 1), 1e-6f), 4.0f);
        ggml_tensor * k_set  = ggml_set_rows(ctx, k_kv, ggml_view_2d(ctx, k_norm, C_kv, 1, C_kv * sizeof(float), 0), idxs);

        ggml_tensor * vx     = ggml_concat(ctx, v_past, ggml_transpose(ctx, ggml_reshape_3d(ctx, v_in, C_kv, 1, 1)), 0);
        ggml_tensor * v_cpy  = ggml_cpy(ctx, ggml_view_3d(ctx, vx, K_conv - 1, C_kv, 1, vx->nb[1], vx->nb[2], sizeof(float)),
                                             ggml_view_2d(ctx, v_st, (K_conv - 1) * C_kv, 1, v_st->nb[1], 0));
        ggml_tensor * v_sc   = ggml_scale(ctx, ggml_add(ctx, v_in, ggml_reshape_2d(ctx, ggml_ssm_conv(ctx, vx, v_cw), C_kv, 1)), 0.5f);
        ggml_tensor * v_norm = ggml_rms_norm(ctx, ggml_reshape_3d(ctx, v_sc, D, H_kv, 1), 1e-6f);
        ggml_tensor * v_set  = ggml_set_rows(ctx, v_kv, ggml_view_2d(ctx, v_norm, C_kv, 1, C_kv * sizeof(float), 0), idxs);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, q_out);
        ggml_build_forward_expand(gf, r_clip);
        ggml_build_forward_expand(gf, r_out);
        ggml_build_forward_expand(gf, k_cpy);
        ggml_build_forward_expand(gf, k_set);
        ggml_build_forward_expand(gf, v_cpy);
        ggml_build_forward_expand(gf, v_set);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        if (force_overlap) {
            // Place q_out shifted by +1 head (D floats) inside q_buf so q_out partially overlaps q_in!
            q_out->buffer = q_buf->buffer;
            q_out->data   = (char *) q_buf->data + (size_t) D * sizeof(float);
        }
        set_tensor_f32(q_buf, h_qbuf);
        set_tensor_f32(q_w, h_qw);
        set_tensor_f32(q_f, h_qf);
        set_tensor_f32(r_in, h_rin);
        set_tensor_f32(r_w, h_rw);
        set_tensor_f32(sinks, h_sinks);
        set_tensor_f32(k_in, h_kin);
        set_tensor_f32(k_past, h_kp);
        set_tensor_f32(k_st, h_z_st);
        set_tensor_f32(k_cw, h_kcw);
        set_tensor_f32(k_kv, h_z_kv);
        set_tensor_f32(v_in, h_vin);
        set_tensor_f32(v_past, h_vp);
        set_tensor_f32(v_st, h_z_st);
        set_tensor_f32(v_cw, h_vcw);
        set_tensor_f32(v_kv, h_z_kv);
        ggml_backend_tensor_set(idxs, &idx_val, 0, sizeof(idx_val));

        GGML_ASSERT(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(be);
        qv  = get_tensor_f32(q_out);
        rv  = get_tensor_f32(r_out);
        kst = get_tensor_f32(k_st);
        kkv = get_tensor_f32(k_kv);
        vst = get_tensor_f32(v_st);
        vkv = get_tensor_f32(v_kv);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    };

    std::vector<float> rq, rr, rks, rkk, rvs, rvk;
    std::vector<float> gq, gr, gks, gkk, gvs, gvk;
    run(cpu,  false, rq, rr, rks, rkk, rvs, rvk);
    run(cuda, true,  gq, gr, gks, gkk, gvs, gvk);
    return check_close("pre_attn_q_overlap.q",    gq,  rq,  2e-3f) &&
           check_close("pre_attn_q_overlap.r",    gr,  rr,  2e-3f) &&
           check_close("pre_attn_q_overlap.k_st", gks, rks, 2e-3f) &&
           check_close("pre_attn_q_overlap.k_kv", gkk, rkk, 5e-3f) &&
           check_close("pre_attn_q_overlap.v_st", gvs, rvs, 2e-3f) &&
           check_close("pre_attn_q_overlap.v_kv", gvk, rvk, 5e-3f);
}

// ----------------------------------------------------------------------------
// 8. Follow-up 1C: Named K/V cache destinations ("cache_k_l0", "cache_v_l0")
//    under TURBO_RAGGED_SCHEDULE and TURBO_CERT_DUMP.
//    Dumps raw F16 KV bytes to file when --dump-kv <prefix> is given so a driver
//    can compare normal vs GGML_CUDA_DISABLE_FUSION=1 bit-for-bit, or inspects
//    TURBO_CERT_DUMP output directly.
// ----------------------------------------------------------------------------
static bool test_kv_hooks(ggml_backend_t cuda, ggml_backend_t cpu, const std::string & dump_prefix) {
    printf("[test_kv_hooks]\n");
    const int64_t D = 128, H_q = 4, H_kv = 2, D_rel = 16, n_ext = 8, K_conv = 4, n_ctx = 8;
    const int64_t C_kv = D * H_kv;

    std::vector<float> h_qin(D * H_q), h_qw(D), h_qf(1, 1.3f);
    std::vector<float> h_rin(D_rel * H_q), h_rw(D_rel * n_ext), h_sinks(H_q);
    std::vector<float> h_kin(C_kv), h_kp((K_conv - 1) * C_kv), h_kcw(K_conv * C_kv);
    std::vector<float> h_vin(C_kv), h_vp((K_conv - 1) * C_kv), h_vcw(K_conv * C_kv);
    std::vector<float> h_z_st((K_conv - 1) * C_kv, 0.0f), h_z_kv(C_kv * n_ctx, 0.0f);
    fill_f32(h_qin, 1201, 0.6f); fill_f32(h_qw, 1202, 0.5f);
    fill_f32(h_rin, 1203, 0.5f); fill_f32(h_rw, 1204, 0.4f); fill_f32(h_sinks, 1205, 0.3f);
    fill_f32(h_kin, 1206, 0.5f); fill_f32(h_kp, 1207, 0.5f); fill_f32(h_kcw, 1208, 0.4f);
    fill_f32(h_vin, 1209, 0.5f); fill_f32(h_vp, 1210, 0.5f); fill_f32(h_vcw, 1211, 0.4f);
    int64_t idx_val = 2;

    ggml_init_params ip = { 64 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * q_in   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, H_q, 1);
    ggml_tensor * q_w    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D);
    ggml_tensor * q_f    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    ggml_tensor * r_in   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D_rel, H_q, 1);
    ggml_tensor * r_w    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D_rel, n_ext);
    ggml_tensor * sinks  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, H_q, 1);
    ggml_tensor * k_in   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C_kv, 1);
    ggml_tensor * k_past = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K_conv - 1, C_kv, 1);
    ggml_tensor * k_st   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (K_conv - 1) * C_kv, 1);
    ggml_tensor * k_cw   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K_conv, C_kv);
    ggml_tensor * k_kv   = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, C_kv, n_ctx);
    ggml_tensor * v_in   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C_kv, 1);
    ggml_tensor * v_past = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K_conv - 1, C_kv, 1);
    ggml_tensor * v_st   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (K_conv - 1) * C_kv, 1);
    ggml_tensor * v_cw   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K_conv, C_kv);
    ggml_tensor * v_kv   = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, C_kv, n_ctx);
    ggml_tensor * idxs   = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, 1);

    ggml_tensor * q_out  = ggml_mul(ctx, ggml_scale(ctx, ggml_l2_norm(ctx, ggml_mul(ctx, q_in, q_w), 1e-6f), 4.0f), q_f);
    ggml_tensor * r_clip = ggml_scale(ctx, ggml_l2_norm(ctx, r_in, 1e-6f), 4.0f);
    ggml_tensor * r_out  = ggml_sub(ctx, ggml_mul_mat(ctx, ggml_pad(ctx, r_w, 0, 1, 0, 0), r_clip), sinks);

    ggml_tensor * kx     = ggml_concat(ctx, k_past, ggml_transpose(ctx, ggml_reshape_3d(ctx, k_in, C_kv, 1, 1)), 0);
    ggml_tensor * k_cpy  = ggml_cpy(ctx, ggml_view_3d(ctx, kx, K_conv - 1, C_kv, 1, kx->nb[1], kx->nb[2], sizeof(float)),
                                         ggml_view_2d(ctx, k_st, (K_conv - 1) * C_kv, 1, k_st->nb[1], 0));
    ggml_tensor * k_sc   = ggml_scale(ctx, ggml_add(ctx, k_in, ggml_reshape_2d(ctx, ggml_ssm_conv(ctx, kx, k_cw), C_kv, 1)), 0.5f);
    ggml_tensor * k_norm = ggml_scale(ctx, ggml_l2_norm(ctx, ggml_reshape_3d(ctx, k_sc, D, H_kv, 1), 1e-6f), 4.0f);
    ggml_tensor * k_set  = ggml_set_rows(ctx, k_kv, ggml_view_2d(ctx, k_norm, C_kv, 1, C_kv * sizeof(float), 0), idxs);
    ggml_set_name(k_set, "cache_k_l0");

    ggml_tensor * vx     = ggml_concat(ctx, v_past, ggml_transpose(ctx, ggml_reshape_3d(ctx, v_in, C_kv, 1, 1)), 0);
    ggml_tensor * v_cpy  = ggml_cpy(ctx, ggml_view_3d(ctx, vx, K_conv - 1, C_kv, 1, vx->nb[1], vx->nb[2], sizeof(float)),
                                         ggml_view_2d(ctx, v_st, (K_conv - 1) * C_kv, 1, v_st->nb[1], 0));
    ggml_tensor * v_sc   = ggml_scale(ctx, ggml_add(ctx, v_in, ggml_reshape_2d(ctx, ggml_ssm_conv(ctx, vx, v_cw), C_kv, 1)), 0.5f);
    ggml_tensor * v_norm = ggml_rms_norm(ctx, ggml_reshape_3d(ctx, v_sc, D, H_kv, 1), 1e-6f);
    ggml_tensor * v_set  = ggml_set_rows(ctx, v_kv, ggml_view_2d(ctx, v_norm, C_kv, 1, C_kv * sizeof(float), 0), idxs);
    ggml_set_name(v_set, "cache_v_l0");

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, q_out);
    ggml_build_forward_expand(gf, r_clip);
    ggml_build_forward_expand(gf, r_out);
    ggml_build_forward_expand(gf, k_cpy);
    ggml_build_forward_expand(gf, k_set);
    ggml_build_forward_expand(gf, v_cpy);
    ggml_build_forward_expand(gf, v_set);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
    set_tensor_f32(q_in, h_qin); set_tensor_f32(q_w, h_qw); set_tensor_f32(q_f, h_qf);
    set_tensor_f32(r_in, h_rin); set_tensor_f32(r_w, h_rw); set_tensor_f32(sinks, h_sinks);
    set_tensor_f32(k_in, h_kin); set_tensor_f32(k_past, h_kp); set_tensor_f32(k_st, h_z_st); set_tensor_f32(k_cw, h_kcw); set_tensor_f32(k_kv, h_z_kv);
    set_tensor_f32(v_in, h_vin); set_tensor_f32(v_past, h_vp); set_tensor_f32(v_st, h_z_st); set_tensor_f32(v_cw, h_vcw); set_tensor_f32(v_kv, h_z_kv);
    ggml_backend_tensor_set(idxs, &idx_val, 0, sizeof(idx_val));

    GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(cuda);

    std::vector<uint8_t> k_bytes(ggml_nbytes(k_kv)), v_bytes(ggml_nbytes(v_kv));
    ggml_backend_tensor_get(k_kv, k_bytes.data(), 0, k_bytes.size());
    ggml_backend_tensor_get(v_kv, v_bytes.data(), 0, v_bytes.size());
    std::vector<float> gpu_k = get_tensor_f32(k_kv);
    std::vector<float> gpu_v = get_tensor_f32(v_kv);

    bool ok = true;
    if (!dump_prefix.empty()) {
        std::ofstream fk(dump_prefix + "_k.bin", std::ios::binary);
        fk.write(reinterpret_cast<const char *>(k_bytes.data()), k_bytes.size());
        std::ofstream fv(dump_prefix + "_v.bin", std::ios::binary);
        fv.write(reinterpret_cast<const char *>(v_bytes.data()), v_bytes.size());
        if (!fk.good() || !fv.good()) {
            fprintf(stderr, "FAIL [kv_hooks]: failed writing dump files at prefix '%s'\n", dump_prefix.c_str());
            ok = false;
        }
    }

    // Run CPU reference for plain FP16 KV comparison
    std::vector<uint8_t> ref_k_bytes, ref_v_bytes;
    std::vector<float> ref_k, ref_v;
    {
        ggml_init_params rip = { 64 * 1024 * 1024, nullptr, true };
        ggml_context * rctx = ggml_init(rip);
        ggml_tensor * rk_in   = ggml_new_tensor_2d(rctx, GGML_TYPE_F32, C_kv, 1);
        ggml_tensor * rk_past = ggml_new_tensor_3d(rctx, GGML_TYPE_F32, K_conv - 1, C_kv, 1);
        ggml_tensor * rk_cw   = ggml_new_tensor_2d(rctx, GGML_TYPE_F32, K_conv, C_kv);
        ggml_tensor * rk_kv   = ggml_new_tensor_2d(rctx, GGML_TYPE_F16, C_kv, n_ctx);
        ggml_tensor * rv_in   = ggml_new_tensor_2d(rctx, GGML_TYPE_F32, C_kv, 1);
        ggml_tensor * rv_past = ggml_new_tensor_3d(rctx, GGML_TYPE_F32, K_conv - 1, C_kv, 1);
        ggml_tensor * rv_cw   = ggml_new_tensor_2d(rctx, GGML_TYPE_F32, K_conv, C_kv);
        ggml_tensor * rv_kv   = ggml_new_tensor_2d(rctx, GGML_TYPE_F16, C_kv, n_ctx);
        ggml_tensor * ridxs   = ggml_new_tensor_1d(rctx, GGML_TYPE_I64, 1);
        ggml_tensor * rkx     = ggml_concat(rctx, rk_past, ggml_transpose(rctx, ggml_reshape_3d(rctx, rk_in, C_kv, 1, 1)), 0);
        ggml_tensor * rk_sc   = ggml_scale(rctx, ggml_add(rctx, rk_in, ggml_reshape_2d(rctx, ggml_ssm_conv(rctx, rkx, rk_cw), C_kv, 1)), 0.5f);
        ggml_tensor * rk_norm = ggml_scale(rctx, ggml_l2_norm(rctx, ggml_reshape_3d(rctx, rk_sc, D, H_kv, 1), 1e-6f), 4.0f);
        ggml_tensor * rk_set  = ggml_set_rows(rctx, rk_kv, ggml_view_2d(rctx, rk_norm, C_kv, 1, C_kv * sizeof(float), 0), ridxs);
        ggml_tensor * rvx     = ggml_concat(rctx, rv_past, ggml_transpose(rctx, ggml_reshape_3d(rctx, rv_in, C_kv, 1, 1)), 0);
        ggml_tensor * rv_sc   = ggml_scale(rctx, ggml_add(rctx, rv_in, ggml_reshape_2d(rctx, ggml_ssm_conv(rctx, rvx, rv_cw), C_kv, 1)), 0.5f);
        ggml_tensor * rv_norm = ggml_rms_norm(rctx, ggml_reshape_3d(rctx, rv_sc, D, H_kv, 1), 1e-6f);
        ggml_tensor * rv_set  = ggml_set_rows(rctx, rv_kv, ggml_view_2d(rctx, rv_norm, C_kv, 1, C_kv * sizeof(float), 0), ridxs);
        ggml_cgraph * rgf = ggml_new_graph(rctx);
        ggml_build_forward_expand(rgf, rk_set);
        ggml_build_forward_expand(rgf, rv_set);
        ggml_backend_buffer_t rbuf = ggml_backend_alloc_ctx_tensors(rctx, cpu);
        set_tensor_f32(rk_in, h_kin); set_tensor_f32(rk_past, h_kp); set_tensor_f32(rk_cw, h_kcw); set_tensor_f32(rk_kv, h_z_kv);
        set_tensor_f32(rv_in, h_vin); set_tensor_f32(rv_past, h_vp); set_tensor_f32(rv_cw, h_vcw); set_tensor_f32(rv_kv, h_z_kv);
        ggml_backend_tensor_set(ridxs, &idx_val, 0, sizeof(idx_val));
        GGML_ASSERT(ggml_backend_graph_compute(cpu, rgf) == GGML_STATUS_SUCCESS);
        ref_k_bytes.resize(ggml_nbytes(rk_kv));
        ref_v_bytes.resize(ggml_nbytes(rv_kv));
        ggml_backend_tensor_get(rk_kv, ref_k_bytes.data(), 0, ref_k_bytes.size());
        ggml_backend_tensor_get(rv_kv, ref_v_bytes.data(), 0, ref_v_bytes.size());
        ref_k = get_tensor_f32(rk_kv);
        ref_v = get_tensor_f32(rv_kv);
        ggml_backend_buffer_free(rbuf);
        ggml_free(rctx);
    }

    const char * cert_env   = getenv("TURBO_CERT_DUMP");
    const char * ragged_env = getenv("TURBO_RAGGED_SCHEDULE");
    if (cert_env && cert_env[0]) {
        const std::string kp = std::string(cert_env) + "/k_l000_w256.f32";
        const std::string vp = std::string(cert_env) + "/v_l000_w256.f32";
        const bool k_ok = std::filesystem::exists(kp) && std::filesystem::file_size(kp) == (size_t) C_kv * sizeof(float);
        const bool v_ok = std::filesystem::exists(vp) && std::filesystem::file_size(vp) == (size_t) C_kv * sizeof(float);
        if (!k_ok || !v_ok) {
            fprintf(stderr, "FAIL [kv_hooks.cert_dump]: missing/wrong-size cert files (%s, %s)\n", kp.c_str(), vp.c_str());
            ok = false;
        } else {
            printf("  PASS [kv_hooks.cert_dump]: wrote %s and %s (%zu bytes each)\n",
                   kp.c_str(), vp.c_str(), (size_t) C_kv * sizeof(float));
        }
    }
    if (ragged_env && ragged_env[0]) {
        if (k_bytes == ref_k_bytes || v_bytes == ref_v_bytes) {
            fprintf(stderr, "FAIL [kv_hooks.ragged]: stored KV matched plain FP16 despite TURBO_RAGGED_SCHEDULE=%s\n", ragged_env);
            ok = false;
        } else {
            printf("  PASS [kv_hooks.ragged]: nontrivial ragged quantization confirmed (differs from plain FP16)\n");
        }
    } else {
        ok &= check_close("kv_hooks.plain_k", gpu_k, ref_k, 5e-3f);
        ok &= check_close("kv_hooks.plain_v", gpu_v, ref_v, 5e-3f);
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ok;
}

int main(int argc, char ** argv) {
    std::string only_case;
    std::string dump_prefix;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--case") == 0 && i + 1 < argc) {
            only_case = argv[++i];
        } else if (strcmp(argv[i], "--dump-kv") == 0 && i + 1 < argc) {
            dump_prefix = argv[++i];
        }
    }

    ggml_backend_load_all();
    ggml_backend_dev_t gpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!gpu_dev || strncmp(ggml_backend_dev_name(gpu_dev), "CUDA", 4) != 0) {
        printf("No CUDA devices found; skipping.\n");
        return 77;
    }

    ggml_backend_t cuda = ggml_backend_dev_init(gpu_dev, nullptr);
    ggml_backend_t cpu  = ggml_backend_dev_init(cpu_dev, nullptr);
    GGML_ASSERT(cuda != nullptr && cpu != nullptr);

    int ran = 0;
    auto want = [&](const char * name) {
        if (only_case.empty() || only_case == name) {
            ++ran;
            return true;
        }
        return false;
    };

    bool ok = true;
    if (want("deferred_view_wo_sc"))          ok &= test_deferred_view_wo_sc(cuda, cpu, true);
    if (want("deferred_view_wo_sc_ctrl"))     ok &= test_deferred_view_wo_sc(cuda, cpu, false);
    if (want("deferred_concurrent_siblings")) ok &= test_deferred_concurrent_siblings(cuda, cpu);
    if (want("deferred_replay_b_to_a"))       ok &= test_deferred_replay_b_to_a(cuda, cpu);
    if (want("failed_recapture_retry"))       ok &= test_failed_recapture_retry(cuda, cpu, false);
    if (want("failed_recapture_retry_seg"))   ok &= test_failed_recapture_retry(cuda, cpu, true);
    if (want("active_graph_expiry"))          ok &= test_active_graph_expiry_during_capture(cuda, cpu);
    if (want("concurrent_sibling_alloc_fail")) ok &= test_concurrent_sibling_alloc_failure(cuda, cpu);
    if (want("ssm_conv_k2_prefill"))          ok &= test_ssm_conv_k2_prefill(cuda, cpu);
    if (want("short_conv_cc_as_filter"))      ok &= test_short_conv_cc_as_filter(cuda, cpu, true);
    if (want("short_conv_cc_as_filter_ctrl")) ok &= test_short_conv_cc_as_filter(cuda, cpu, false);
    if (want("nvfp4_probs_eq_past"))          ok &= test_nvfp4_probs_eq_past(cuda, cpu, true);
    if (want("nvfp4_past_inplace_ok"))        ok &= test_nvfp4_probs_eq_past(cuda, cpu, false);
    if (want("disabled_mm_and_sigmoid"))      ok &= test_disabled_mm_and_sigmoid(cuda, cpu);
    if (want("nvfp4_dn_as_filter"))           ok &= test_nvfp4_dn_as_filter(cuda, cpu, true);
    if (want("nvfp4_dn_as_filter_ctrl"))      ok &= test_nvfp4_dn_as_filter(cuda, cpu, false);
    if (want("nvfp4_partial_warp"))           ok &= test_nvfp4_partial_warp(cuda, cpu);
    if (want("pre_attn_q_overlap"))           ok &= test_pre_attn_q_overlap(cuda, cpu);
    if (want("kv_hooks"))                     ok &= test_kv_hooks(cuda, cpu, dump_prefix);

    ggml_backend_free(cpu);
    ggml_backend_free(cuda);

    if (ran == 0) {
        fprintf(stderr, "ERROR: unknown --case '%s'\n", only_case.c_str());
        return 1;
    }

    printf("%s\n", ok ? "ALL PASS" : "FAILED");
    return ok ? 0 : 1;
}
