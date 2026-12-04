// Targeted CUDA regression tests for Inkling-2 Wave-4 review findings (#1-#20):
//   1. Out-of-bounds batched BF16 activation read on permuted [256,32,2,2] F32 activation
//   2. Captured graphs retain stale/freed packed BF16 weights (sync, eager-observed epoch, async)
//   3. Deferred relative-bias staging freed under live captured graph after staging growth
//   4. First-use packed BF16 weights + FP16 loop_ctrl weights racing across sibling streams
//   5. Cross-stream CPY overwrite of X not invalidating converted BF16 activation cache on stream 0
//   6. Capture-time null Humming/Marlin input fallback on larger K
//   7. Rel-bias 4-corner Toeplitz false positive with swapped interior key slots (slots 7 & 8)
//   8. Cached mask min/max bounds stale after in-place mask overwrite moving visible key across tiles
//   9. Misaligned +4-byte views on Q, K/V/mask (K=72), and gate_mul in FLASH_ATTN_EXT
//  11. FP16 value accumulator overflow in unsplit indexed attention (D=128, T=2, K=1024, V=1024)
//  12. Packed BF16 activation retention feeding GGML_PREC_F32 BF16 MUL_MAT (SIGMOID*X and RMS_NORM*W)
//  13. Grouped BF16 projection output rounding (1 + 1/256 -> 1.00390625, not 1.0) and GGML_PREC_F32
//  14. FP16 loop_ctrl weight packing overflow (w_down = 65536.0f -> finite, no inf/NaN)
//  15. Grouped BF16 split kernel grid.y > 65535 (T=65536)
//  16. Direct SITU -> NVFP4 down masked row (ID=-1) zeroing + order-only down node not executed
//  17. Feature-strided permuted [K,U,T] activation into NVFP4 down + weighted reduction + short_conv
//  18. Full NVFP4 gate_up+SITU+down prefill and down/reduce honoring GGML_PREC_Q8
//  19. Foreign-row zeroing with 64 routed slots (U=4, T=16) and slot 32 = -1
//  20. RPC opcode stability: GGML_OP_UNARY == 95, KQ_MASK_POS & HOST_FEED appended after GLU

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"
#include "ggml-cuda/common.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
    GGML_ASSERT(t->type == GGML_TYPE_F32);
    ggml_backend_tensor_get(t, out.data(), 0, ggml_nbytes(t));
    return out;
}

static bool check_close(const char * label, const std::vector<float> & a, const std::vector<float> & b,
        float atol, float rtol = 2e-2f) {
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
        const float tol = atol + rtol * fabsf(b[i]);
        if (err > tol && err > max_err) {
            max_err = err;
            max_idx = i;
        }
    }
    if (max_err > 0.0f) {
        fprintf(stderr, "FAIL [%s]: max_err=%g at idx=%zu (gpu=%g ref=%g, atol=%g rtol=%g)\n",
                label, max_err, max_idx, a[max_idx], b[max_idx], atol, rtol);
        return false;
    }
    printf("  PASS [%s]\n", label);
    return true;
}

static ggml_tensor * build_situ(ggml_context * ctx, ggml_tensor * gu) {
    const int64_t n_ff = gu->ne[0] / 2;
    ggml_tensor * g     = ggml_view_3d(ctx, gu, n_ff, gu->ne[1], gu->ne[2], gu->nb[1], gu->nb[2], 0);
    ggml_tensor * g_act = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, g, 0.25f)), 4.0f);
    ggml_tensor * g_sig = ggml_sigmoid(ctx, g_act);
    ggml_tensor * g_mul = ggml_mul(ctx, g_act, g_sig);
    ggml_tensor * u     = ggml_view_3d(ctx, gu, n_ff, gu->ne[1], gu->ne[2], gu->nb[1], gu->nb[2], n_ff * sizeof(float));
    ggml_tensor * u_act = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, u, 0.25f)), 4.0f);
    return ggml_mul(ctx, g_mul, u_act);
}

// ----------------------------------------------------------------------------
// #1: Permuted contiguously-allocated F32 activation into BF16 MUL_MAT
// ----------------------------------------------------------------------------
static bool test_01_bf16_permuted_act(ggml_backend_t cuda, ggml_backend_t cpu) {
    printf("[01_bf16_permuted_act]\n");
    const int64_t K = 256, N = 128, T = 32, B2 = 2, B3 = 2;
    std::vector<float> hw(K * N * B2 * B3), hx(K * T * B2 * B3);
    fill_f32(hw, 101, 0.4f);
    fill_f32(hx, 102, 0.4f);

    auto run = [&](ggml_backend_t be) {
        ggml_context * ctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
        ggml_tensor * w  = ggml_new_tensor_4d(ctx, GGML_TYPE_BF16, K, N, B2, B3);
        ggml_tensor * x0 = ggml_new_tensor_4d(ctx, GGML_TYPE_F32,  K, T, B2, B3);
        ggml_tensor * xp = ggml_permute(ctx, x0, 0, 1, 3, 2); // axes 2 and 3 exchanged
        ggml_tensor * y  = ggml_mul_mat(ctx, w, xp);
        ggml_set_output(y);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, y);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        set_tensor_f32(w, hw);
        set_tensor_f32(x0, hx);
        GGML_ASSERT(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(be);
        auto out = get_tensor_f32(y);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return out;
    };

    return check_close("01_bf16_permuted_act", run(cuda), run(cpu), 5e-2f, 2e-2f);
}

// ----------------------------------------------------------------------------
// #2: Captured graphs & stale/freed packed BF16 weights (sync, eager epoch, async)
// ----------------------------------------------------------------------------
static bool test_02_captured_weight_pack_invalidate(ggml_backend_dev_t gpu_dev, ggml_backend_t cpu) {
    printf("[02_captured_weight_pack_invalidate]\n");
    ggml_backend_t cuda = ggml_backend_dev_init(gpu_dev, nullptr);
    GGML_ASSERT(cuda != nullptr);

    const int64_t K = 256, N = 128, T = 64;
    std::vector<float> hw0(K * N), hw1_a(K * N), hw1_b(K * N), hw1_c(K * N), hx(K * T);
    fill_f32(hw0,   201, 0.3f);
    fill_f32(hw1_a, 202, 0.3f);
    fill_f32(hw1_b, 203, 0.3f);
    fill_f32(hw1_c, 204, 0.3f);
    fill_f32(hx,    205, 0.4f);

    auto run_cpu = [&](const std::vector<float> & w1_vals) {
        ggml_context * ctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
        ggml_tensor * w0 = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, K, N);
        ggml_tensor * w1 = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, K, N);
        ggml_tensor * x  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  K, T);
        ggml_tensor * y0 = ggml_mul_mat(ctx, w0, x);
        ggml_tensor * y1 = ggml_mul_mat(ctx, w1, x);
        ggml_tensor * out = ggml_add(ctx, y0, y1);
        ggml_set_output(out);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);
        set_tensor_f32(w0, hw0); set_tensor_f32(w1, w1_vals); set_tensor_f32(x, hx);
        GGML_ASSERT(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS);
        auto res = get_tensor_f32(out);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return res;
    };

    // Persistent weights in a WEIGHTS-usage buffer so try_fuse_mm_multi packs them.
    ggml_context * wctx = ggml_init({ 4 * 1024 * 1024, nullptr, true });
    ggml_tensor * w0 = ggml_new_tensor_2d(wctx, GGML_TYPE_BF16, K, N);
    ggml_tensor * w1 = ggml_new_tensor_2d(wctx, GGML_TYPE_BF16, K, N);
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, cuda);
    ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    set_tensor_f32(w0, hw0);
    set_tensor_f32(w1, hw1_a);

    ggml_context * gctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
    ggml_tensor * x   = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, K, T);
    ggml_tensor * y0  = ggml_mul_mat(gctx, w0, x);
    ggml_tensor * y1  = ggml_mul_mat(gctx, w1, x);
    ggml_tensor * out = ggml_add(gctx, y0, y1);
    ggml_set_output(out);
    ggml_cgraph * gf = ggml_new_graph(gctx);
    ggml_build_forward_expand(gf, out);
    ggml_backend_buffer_t gbuf = ggml_backend_alloc_ctx_tensors(gctx, cuda);
    set_tensor_f32(x, hx);

    // Warm + capture into CUDA graph.
    for (int r = 0; r < 5; ++r) {
        GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
    }
    ggml_backend_synchronize(cuda);
    bool ok = true;
    ok &= check_close("02a_initial_captured", get_tensor_f32(out), run_cpu(hw1_a), 5e-2f, 2e-2f);

    // Part A: Update w1 in place (sync) and replay the SAME graph immediately.
    set_tensor_f32(w1, hw1_b);
    GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(cuda);
    ok &= check_close("02b_sync_update_replay", get_tensor_f32(out), run_cpu(hw1_b), 5e-2f, 2e-2f);

    // Re-capture with hw1_b, then update w1 -> hw1_c, run a DIFFERENT eager graph first (clears weight caches),
    // then replay gf (must not dereference freed pack and must match hw1_c).
    for (int r = 0; r < 5; ++r) {
        GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
    }
    set_tensor_f32(w1, hw1_c);
    {
        ggml_context * ectx = ggml_init({ 4 * 1024 * 1024, nullptr, true });
        ggml_tensor * ex = ggml_new_tensor_2d(ectx, GGML_TYPE_F32, K, 4);
        ggml_tensor * ey = ggml_scale(ectx, ex, 2.0f);
        ggml_set_output(ey);
        ggml_cgraph * egf = ggml_new_graph(ectx);
        ggml_build_forward_expand(egf, ey);
        ggml_backend_buffer_t ebuf = ggml_backend_alloc_ctx_tensors(ectx, cuda);
        std::vector<float> hex(K * 4, 1.0f);
        set_tensor_f32(ex, hex);
        GGML_ASSERT(ggml_backend_graph_compute(cuda, egf) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(cuda);
        ggml_backend_buffer_free(ebuf);
        ggml_free(ectx);
    }
    GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(cuda);
    ok &= check_close("02c_eager_epoch_then_replay", get_tensor_f32(out), run_cpu(hw1_c), 5e-2f, 2e-2f);

    // Part C: Re-capture, then overwrite w1 via ggml_backend_tensor_set_async + sync, replay graph.
    for (int r = 0; r < 5; ++r) {
        GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
    }
    std::vector<ggml_bf16_t> w1_a_bf16(K * N);
    ggml_fp32_to_bf16_row(hw1_a.data(), w1_a_bf16.data(), K * N);
    ggml_backend_tensor_set_async(cuda, w1, w1_a_bf16.data(), 0, ggml_nbytes(w1));
    ggml_backend_synchronize(cuda);
    GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(cuda);
    ok &= check_close("02d_async_update_replay", get_tensor_f32(out), run_cpu(hw1_a), 5e-2f, 2e-2f);

    ggml_backend_buffer_free(gbuf);
    ggml_free(gctx);
    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
    ggml_backend_free(cuda);
    return ok;
}

// ----------------------------------------------------------------------------
// #3: Deferred relative-bias staging freed under live captured graph after growth
// ----------------------------------------------------------------------------
static bool test_03_rel_bias_staging_growth(ggml_backend_dev_t gpu_dev, ggml_backend_t cpu) {
    printf("[03_rel_bias_staging_growth]\n");
    ggml_backend_t cuda = ggml_backend_dev_init(gpu_dev, nullptr);
    GGML_ASSERT(cuda != nullptr);

    const int64_t D = 128, NH = 4, NKV = 2, N_EXT = 64, K = 64;
    const float scale = 1.0f / sqrtf(float(D));

    auto make_and_run_cpu = [&](int64_t T,
            const std::vector<float> & hQ, const std::vector<float> & hK, const std::vector<float> & hV,
            const std::vector<float> & hM, const std::vector<float> & hW, const std::vector<float> & hR,
            const std::vector<float> & hS, const std::vector<int32_t> & hIdx) {
        ggml_context * ctx = ggml_init({ 32 * 1024 * 1024, nullptr, true });
        ggml_tensor * Q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, T, NH, 1);
        ggml_tensor * Kt = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, K, NKV, 1);
        ggml_tensor * Vt = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, K, NKV, 1);
        ggml_tensor * M  = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, K, T, 1, 1);
        ggml_tensor * W  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 16, N_EXT);
        ggml_tensor * R  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 16, NH, T);
        ggml_tensor * S  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, NH, T);
        ggml_tensor * Bidx = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, K, T);
        ggml_tensor * pad  = ggml_pad_ext(ctx, W, 0, 0, 0, 1, 0, 0, 0, 0);
        ggml_tensor * mm   = ggml_mul_mat(ctx, pad, R);
        ggml_tensor * sub  = ggml_sub(ctx, mm, S);
        ggml_tensor * fa   = ggml_flash_attn_ext(ctx, Q, Kt, Vt, M, scale, 0.0f, 0.0f);
        ggml_flash_attn_ext_set_bias(fa, sub, Bidx);
        ggml_set_output(fa);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, fa);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);
        set_tensor_f32(Q, hQ); set_tensor_f32(Kt, hK); set_tensor_f32(Vt, hV);
        set_tensor_f32(M, hM); set_tensor_f32(W, hW); set_tensor_f32(R, hR); set_tensor_f32(S, hS);
        ggml_backend_tensor_set(Bidx, hIdx.data(), 0, ggml_nbytes(Bidx));
        GGML_ASSERT(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS);
        auto out = get_tensor_f32(fa);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return out;
    };

    auto build_clobber_graph = [&](int64_t T, uint32_t seed,
            ggml_context * & ctx, ggml_cgraph * & gf, ggml_backend_buffer_t & buf,
            ggml_tensor * & fa_out, std::vector<float> & ref_out) {
        std::vector<float> hQ(D * T * NH), hK(D * K * NKV), hV(D * K * NKV);
        std::vector<float> hM(K * T, 0.0f), hW(16 * N_EXT), hR(16 * NH * T), hS(NH * T);
        std::vector<float> hR_clob(16 * NH * T, 99.0f), hS_clob(NH * T, 99.0f);
        std::vector<int32_t> hIdx(K * T);
        fill_f32(hQ, seed + 1, 0.25f); fill_f32(hK, seed + 2, 0.25f); fill_f32(hV, seed + 3, 0.25f);
        fill_f32(hW, seed + 4, 0.20f); fill_f32(hR, seed + 5, 0.25f); fill_f32(hS, seed + 6, 0.15f);
        for (int64_t q = 0; q < T; ++q) {
            for (int64_t k = 0; k < K; ++k) {
                const int64_t d = (T - 1 + q) - k;
                hIdx[q * K + k] = (d >= 0 && d < N_EXT) ? int32_t(d) : int32_t(N_EXT);
            }
        }
        ref_out = make_and_run_cpu(T, hQ, hK, hV, hM, hW, hR, hS, hIdx);

        ctx = ggml_init({ 32 * 1024 * 1024, nullptr, true });
        ggml_tensor * Q    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, T, NH, 1);
        ggml_tensor * Kt   = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, K, NKV, 1);
        ggml_tensor * Vt   = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, K, NKV, 1);
        ggml_tensor * M    = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, K, T, 1, 1);
        ggml_tensor * W    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 16, N_EXT);
        ggml_tensor * R_in = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 16, NH, T);
        ggml_tensor * S_in = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, NH, T);
        ggml_tensor * R    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 16, NH, T);
        ggml_tensor * S    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, NH, T);
        ggml_tensor * R_cl = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 16, NH, T);
        ggml_tensor * S_cl = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, NH, T);
        ggml_tensor * Bidx = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, K, T);

        // Reload R and S from R_in/S_in on each replay so clobbering below is repeatable!
        ggml_tensor * r_init = ggml_cpy(ctx, R_in, R);
        ggml_tensor * s_init = ggml_cpy(ctx, S_in, S);
        ggml_tensor * pad    = ggml_pad_ext(ctx, W, 0, 0, 0, 1, 0, 0, 0, 0);
        ggml_tensor * mm     = ggml_mul_mat(ctx, pad, r_init);
        ggml_tensor * sub    = ggml_sub(ctx, mm, s_init);
        // Intervening overwrites of R and S BEFORE fa -> forces deferred rel_bias_staging!
        ggml_tensor * cpy_r  = ggml_cpy(ctx, R_cl, R);
        ggml_tensor * cpy_s  = ggml_cpy(ctx, S_cl, S);
        ggml_tensor * fa     = ggml_flash_attn_ext(ctx, Q, Kt, Vt, M, scale, 0.0f, 0.0f);
        ggml_flash_attn_ext_set_bias(fa, sub, Bidx);
        ggml_set_output(fa);
        fa_out = fa;

        gf = ggml_new_graph(ctx);
        // Order: r_init, s_init, pad, mm, sub, cpy_r, cpy_s, fa
        ggml_build_forward_expand(gf, sub);
        ggml_build_forward_expand(gf, cpy_r);
        ggml_build_forward_expand(gf, cpy_s);
        ggml_build_forward_expand(gf, fa);

        buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
        set_tensor_f32(Q, hQ); set_tensor_f32(Kt, hK); set_tensor_f32(Vt, hV);
        set_tensor_f32(M, hM); set_tensor_f32(W, hW);
        set_tensor_f32(R_in, hR); set_tensor_f32(S_in, hS);
        set_tensor_f32(R_cl, hR_clob); set_tensor_f32(S_cl, hS_clob);
        ggml_backend_tensor_set(Bidx, hIdx.data(), 0, ggml_nbytes(Bidx));
    };

    // 1. Capture small graph (T=2).
    ggml_context * ctx_s = nullptr; ggml_cgraph * gf_s = nullptr; ggml_backend_buffer_t buf_s = nullptr;
    ggml_tensor * fa_s = nullptr; std::vector<float> ref_s;
    build_clobber_graph(2, 300, ctx_s, gf_s, buf_s, fa_s, ref_s);
    for (int r = 0; r < 5; ++r) {
        GGML_ASSERT(ggml_backend_graph_compute(cuda, gf_s) == GGML_STATUS_SUCCESS);
    }
    ggml_backend_synchronize(cuda);
    bool ok = true;
    ok &= check_close("03a_small_captured", get_tensor_f32(fa_s), ref_s, 3e-2f, 2e-2f);

    // 2. Run a much larger eager graph (T=128) on the SAME context to force staging buffer growth!
    ggml_context * ctx_l = nullptr; ggml_cgraph * gf_l = nullptr; ggml_backend_buffer_t buf_l = nullptr;
    ggml_tensor * fa_l = nullptr; std::vector<float> ref_l;
    build_clobber_graph(128, 350, ctx_l, gf_l, buf_l, fa_l, ref_l);
    GGML_ASSERT(ggml_backend_graph_compute(cuda, gf_l) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(cuda);
    ok &= check_close("03b_large_eager_grow", get_tensor_f32(fa_l), ref_l, 3e-2f, 2e-2f);

    // 3. Replay the FIRST captured small graph — must NOT dereference freed staging memory!
    GGML_ASSERT(ggml_backend_graph_compute(cuda, gf_s) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(cuda);
    ok &= check_close("03c_small_replay_after_grow", get_tensor_f32(fa_s), ref_s, 3e-2f, 2e-2f);

    ggml_backend_buffer_free(buf_l); ggml_free(ctx_l);
    ggml_backend_buffer_free(buf_s); ggml_free(ctx_s);
    ggml_backend_free(cuda);
    return ok;
}

// ----------------------------------------------------------------------------
// #4: First-use packed BF16 weights racing across sibling streams
// ----------------------------------------------------------------------------
static bool test_04_sibling_stream_packed_weights(ggml_backend_dev_t gpu_dev, ggml_backend_t cpu) {
    printf("[04_sibling_stream_packed_weights]\n");
    const int64_t K = 256, N = 256, T = 64;
    std::vector<float> hw0(K * N), hw1(K * N), hx1(K * T), hx2(K * T);
    fill_f32(hw0, 401, 0.3f); fill_f32(hw1, 402, 0.3f);
    fill_f32(hx1, 403, 0.4f); fill_f32(hx2, 404, 0.4f);

    // CPU reference
    std::vector<float> ref;
    {
        ggml_context * ctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
        ggml_tensor * w0 = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, K, N);
        ggml_tensor * w1 = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, K, N);
        ggml_tensor * x1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  K, T);
        ggml_tensor * x2 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  K, T);
        ggml_tensor * a  = ggml_add(ctx, ggml_mul_mat(ctx, w0, x1), ggml_mul_mat(ctx, w1, x1));
        ggml_tensor * b  = ggml_add(ctx, ggml_mul_mat(ctx, w0, x2), ggml_mul_mat(ctx, w1, x2));
        ggml_tensor * j  = ggml_add(ctx, a, b);
        ggml_set_output(j);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, j);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);
        set_tensor_f32(w0, hw0); set_tensor_f32(w1, hw1);
        set_tensor_f32(x1, hx1); set_tensor_f32(x2, hx2);
        GGML_ASSERT(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS);
        ref = get_tensor_f32(j);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }

    bool ok = true;
    for (int iter = 0; iter < 3; ++iter) {
        ggml_backend_t cuda = ggml_backend_dev_init(gpu_dev, nullptr);
        ggml_backend_cuda_context * cctx = (ggml_backend_cuda_context *) cuda->context;

        ggml_context * wctx = ggml_init({ 4 * 1024 * 1024, nullptr, true });
        ggml_tensor * w0 = ggml_new_tensor_2d(wctx, GGML_TYPE_BF16, K, N);
        ggml_tensor * w1 = ggml_new_tensor_2d(wctx, GGML_TYPE_BF16, K, N);
        ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, cuda);
        ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        set_tensor_f32(w0, hw0); set_tensor_f32(w1, hw1);

        ggml_context * ctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
        ggml_tensor * r_in = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4);
        ggml_tensor * root = ggml_scale(ctx, r_in, 1.0f);
        ggml_tensor * x1   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, T);
        ggml_tensor * x2   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, T);
        ggml_tensor * m1a  = ggml_mul_mat(ctx, w0, x1);
        ggml_tensor * m1b  = ggml_mul_mat(ctx, w1, x1);
        ggml_tensor * a    = ggml_add(ctx, m1a, m1b);
        ggml_tensor * m2a  = ggml_mul_mat(ctx, w0, x2);
        ggml_tensor * m2b  = ggml_mul_mat(ctx, w1, x2);
        ggml_tensor * b    = ggml_add(ctx, m2a, m2b);
        ggml_tensor * join = ggml_add(ctx, a, b);
        ggml_set_output(join);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, root);
        const int br1_start = gf->n_nodes;
        ggml_build_forward_expand(gf, a);
        const int br1_end = gf->n_nodes;
        ggml_build_forward_expand(gf, b);
        const int br2_end = gf->n_nodes;
        ggml_build_forward_expand(gf, join);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
        std::vector<float> hroot(4, 1.0f);
        set_tensor_f32(r_in, hroot); set_tensor_f32(x1, hx1); set_tensor_f32(x2, hx2);

        // Schedule branch 1 on sibling stream 1 (producer of packed weights) and branch 2 on sibling stream 2 (consumer).
        {
            ggml_cuda_stream_context & sctx = cctx->stream_context();
            sctx.reset();
            ggml_cuda_concurrent_event ev(2);
            ev.join_node = join;
            for (int idx = br1_start; idx < br1_end; ++idx) {
                ev.stream_mapping[gf->nodes[idx]] = 1;
                ev.original_order.push_back(gf->nodes[idx]);
            }
            for (int idx = br1_end; idx < br2_end; ++idx) {
                ev.stream_mapping[gf->nodes[idx]] = 2;
                ev.original_order.push_back(gf->nodes[idx]);
            }
            GGML_ASSERT(ev.is_valid());
            sctx.concurrent_events.emplace(root, std::move(ev));
        }

        GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(cuda);
        char lbl[64];
        snprintf(lbl, sizeof(lbl), "04_sibling_packed_bf16_iter%d", iter);
        ok &= check_close(lbl, get_tensor_f32(join), ref, 6e-2f, 2e-2f);

        ggml_backend_buffer_free(buf); ggml_free(ctx);
        ggml_backend_buffer_free(wbuf); ggml_free(wctx);
        ggml_backend_free(cuda);
    }
    return ok;
}

// ----------------------------------------------------------------------------
// #5: Cross-stream CPY overwrite must invalidate BF16 activation cache on stream 0
// ----------------------------------------------------------------------------
static bool test_05_cross_stream_bf16_act_invalidate(ggml_backend_dev_t gpu_dev, ggml_backend_t cpu) {
    printf("[05_cross_stream_bf16_act_invalidate]\n");
    const int64_t K = 256, N = 128, T = 32;
    std::vector<float> hw0(K * N), hw1(K * N), hx_old(K * T), hx_new(K * T);
    fill_f32(hw0,    501, 0.3f);
    fill_f32(hw1,    502, 0.3f);
    fill_f32(hx_old, 503, 0.4f);
    fill_f32(hx_new, 504, 0.4f);

    // CPU reference: y1 = W1 @ x_new
    std::vector<float> ref_y1;
    {
        ggml_context * ctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
        ggml_tensor * w1 = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, K, N);
        ggml_tensor * x  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  K, T);
        ggml_tensor * y1 = ggml_mul_mat(ctx, w1, x);
        ggml_set_output(y1);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, y1);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);
        set_tensor_f32(w1, hw1); set_tensor_f32(x, hx_new);
        GGML_ASSERT(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS);
        ref_y1 = get_tensor_f32(y1);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }

    ggml_backend_t cuda = ggml_backend_dev_init(gpu_dev, nullptr);
    ggml_backend_cuda_context * cctx = (ggml_backend_cuda_context *) cuda->context;

    ggml_context * ctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
    ggml_tensor * w0    = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, K, N);
    ggml_tensor * w1    = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, K, N);
    ggml_tensor * x     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  K, T);
    ggml_tensor * x_new = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  K, T);
    ggml_tensor * d_in  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  N, T);

    // Stream 0: y0 = W0 @ x (warms humming_inputs[0] with BF16(x_old)!)
    ggml_tensor * y0     = ggml_mul_mat(ctx, w0, x);
    // Fork after y0: stream 1 overwrites x via cpy(x_new, x); stream 2 scales d_in.
    ggml_tensor * cpy_x  = ggml_cpy(ctx, x_new, x);
    ggml_tensor * br2    = ggml_scale(ctx, d_in, 1.0f);
    // Join on stream 0: join depends on y0 and br2; y1 runs after join on stream 0 reading x!
    ggml_tensor * join   = ggml_add(ctx, y0, br2);
    ggml_tensor * y1     = ggml_mul_mat(ctx, w1, x);
    ggml_set_output(join);
    ggml_set_output(y1);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y0);
    const int br1_start = gf->n_nodes;
    ggml_build_forward_expand(gf, cpy_x);
    const int br1_end = gf->n_nodes;
    ggml_build_forward_expand(gf, br2);
    const int br2_end = gf->n_nodes;
    ggml_build_forward_expand(gf, join);
    ggml_build_forward_expand(gf, y1);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
    set_tensor_f32(w0, hw0); set_tensor_f32(w1, hw1);
    set_tensor_f32(x, hx_old); set_tensor_f32(x_new, hx_new);
    std::vector<float> hd(N * T, 0.0f);
    set_tensor_f32(d_in, hd);

    {
        ggml_cuda_stream_context & sctx = cctx->stream_context();
        sctx.reset();
        ggml_cuda_concurrent_event ev(2);
        ev.join_node = join;
        for (int idx = br1_start; idx < br1_end; ++idx) {
            ev.stream_mapping[gf->nodes[idx]] = 1;
            ev.original_order.push_back(gf->nodes[idx]);
        }
        for (int idx = br1_end; idx < br2_end; ++idx) {
            ev.stream_mapping[gf->nodes[idx]] = 2;
            ev.original_order.push_back(gf->nodes[idx]);
        }
        GGML_ASSERT(ev.is_valid());
        sctx.concurrent_events.emplace(y0, std::move(ev));
    }

    GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(cuda);
    bool ok = check_close("05_cross_stream_bf16_act_invalidate", get_tensor_f32(y1), ref_y1, 5e-2f, 2e-2f);

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(cuda);
    return ok;
}

// ----------------------------------------------------------------------------
// #6: Capture-time larger-K BF16/repacked projection must not pass null input
// ----------------------------------------------------------------------------
static bool test_06_humming_capture_null_fallback(ggml_backend_dev_t gpu_dev, ggml_backend_t cpu) {
    printf("[06_humming_capture_null_fallback]\n");
    ggml_backend_t cuda = ggml_backend_dev_init(gpu_dev, nullptr);
    ggml_backend_cuda_context * cctx = (ggml_backend_cuda_context *) cuda->context;

    const int64_t K1 = 256, K2 = 4096, N = 256, T = 4;
    std::vector<float> hw1(K1 * N), hx1(K1 * T), hw2(K2 * N), hx2(K2 * T);
    fill_f32(hw1, 601, 0.3f); fill_f32(hx1, 602, 0.3f);
    fill_f32(hw2, 603, 0.2f); fill_f32(hx2, 604, 0.2f);

    // CPU ref for K2
    std::vector<float> ref2;
    {
        ggml_context * ctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
        ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, K2, N);
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  K2, T);
        ggml_tensor * y = ggml_mul_mat(ctx, w, x);
        ggml_set_output(y);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, y);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);
        set_tensor_f32(w, hw2); set_tensor_f32(x, hx2);
        GGML_ASSERT(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS);
        ref2 = get_tensor_f32(y);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }

    // 1. Warm with smaller K1 (allocates small humming_inputs buffer on stream 0).
    {
        ggml_context * ctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
        ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, K1, N);
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  K1, T);
        ggml_tensor * y = ggml_mul_mat(ctx, w, x);
        ggml_set_output(y);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, y);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
        set_tensor_f32(w, hw1); set_tensor_f32(x, hx1);
        GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(cuda);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }

    // 2. Capture with much larger K2 on the same stream -> must fall back cleanly instead of null input!
    ggml_context * ctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
    ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, K2, N);
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  K2, T);
    ggml_tensor * y = ggml_mul_mat(ctx, w, x);
    ggml_set_output(y);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
    set_tensor_f32(w, hw2); set_tensor_f32(x, hx2);

    cudaGraph_t cg = nullptr;
    cudaGraphExec_t cge = nullptr;
    TEST_CUDA_CHECK(cudaStreamBeginCapture(cctx->stream(), cudaStreamCaptureModeRelaxed));
    cctx->external_capture = true;
    GGML_ASSERT(ggml_backend_graph_compute_async(cuda, gf) == GGML_STATUS_SUCCESS);
    cctx->external_capture = false;
    TEST_CUDA_CHECK(cudaStreamEndCapture(cctx->stream(), &cg));
    TEST_CUDA_CHECK(cudaGraphInstantiate(&cge, cg, nullptr, nullptr, 0));
    TEST_CUDA_CHECK(cudaGraphLaunch(cge, cctx->stream()));
    ggml_backend_synchronize(cuda);
    bool ok = check_close("06_humming_capture_larger_k", get_tensor_f32(y), ref2, 1e-1f, 2e-2f);

    TEST_CUDA_CHECK(cudaGraphExecDestroy(cge));
    TEST_CUDA_CHECK(cudaGraphDestroy(cg));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(cuda);
    return ok;
}

// ----------------------------------------------------------------------------
// #7: On-the-fly indexed rel-bias attention with swapped interior key slots 7 & 8
// ----------------------------------------------------------------------------
static bool test_07_rel_bias_swapped_interior(ggml_backend_t cuda, ggml_backend_t cpu) {
    printf("[07_rel_bias_swapped_interior]\n");
    const int64_t D = 128, T = 16, K = 64, NH = 4, NKV = 2, N_EXT = 64;
    const float scale = 1.0f / sqrtf(float(D));

    std::vector<float> hQ(D * T * NH), hK(D * K * NKV), hV(D * K * NKV);
    std::vector<float> hM(K * T, 0.0f), hW(16 * N_EXT), hR(16 * NH * T), hS(NH * T);
    fill_f32(hQ, 701, 0.25f); fill_f32(hK, 702, 0.25f); fill_f32(hV, 703, 0.5f);
    fill_f32(hW, 704, 0.5f);  fill_f32(hR, 705, 0.5f);  fill_f32(hS, 706, 0.2f);
    // Emphasize difference between bins 32 and 33 so a wrong index cannot hide in noise.
    for (int i = 0; i < 16; ++i) {
        hW[32 * 16 + i] =  2.0f;
        hW[33 * 16 + i] = -2.0f;
    }

    // Q positions 40..55, K positions 0..63 with slots 7 and 8 EXCHANGED!
    // Four corners of the 16x32 block (q=40..55, k=0..31) are identical to monotonic 0..31,
    // while interior slots 7 and 8 are swapped!
    std::vector<int32_t> k_pos(K);
    for (int64_t k = 0; k < K; ++k) k_pos[k] = int32_t(k);
    std::swap(k_pos[7], k_pos[8]);

    std::vector<int32_t> hIdx(K * T);
    for (int64_t q = 0; q < T; ++q) {
        const int32_t qp = 40 + int32_t(q);
        for (int64_t k = 0; k < K; ++k) {
            const int32_t d = qp - k_pos[k];
            hIdx[q * K + k] = (d >= 0 && d < N_EXT) ? d : int32_t(N_EXT);
            hM[q * K + k]   = (k_pos[k] <= qp) ? 0.0f : -INFINITY;
        }
    }

    auto run = [&](ggml_backend_t be) {
        ggml_context * ctx = ggml_init({ 32 * 1024 * 1024, nullptr, true });
        ggml_tensor * Q    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, T, NH, 1);
        ggml_tensor * Kt   = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, K, NKV, 1);
        ggml_tensor * Vt   = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, K, NKV, 1);
        ggml_tensor * M    = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, K, T, 1, 1);
        ggml_tensor * W    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 16, N_EXT);
        ggml_tensor * R    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 16, NH, T);
        ggml_tensor * S    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, NH, T);
        ggml_tensor * Bidx = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, K, T);
        ggml_tensor * pad  = ggml_pad_ext(ctx, W, 0, 0, 0, 1, 0, 0, 0, 0);
        ggml_tensor * mm   = ggml_mul_mat(ctx, pad, R);
        ggml_tensor * sub  = ggml_sub(ctx, mm, S);
        ggml_tensor * fa   = ggml_flash_attn_ext(ctx, Q, Kt, Vt, M, scale, 0.0f, 0.0f);
        ggml_flash_attn_ext_set_bias(fa, sub, Bidx);
        ggml_set_output(fa);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, fa);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        set_tensor_f32(Q, hQ); set_tensor_f32(Kt, hK); set_tensor_f32(Vt, hV);
        set_tensor_f32(M, hM); set_tensor_f32(W, hW); set_tensor_f32(R, hR); set_tensor_f32(S, hS);
        ggml_backend_tensor_set(Bidx, hIdx.data(), 0, ggml_nbytes(Bidx));
        GGML_ASSERT(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(be);
        auto out = get_tensor_f32(fa);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return out;
    };

    return check_close("07_rel_bias_swapped_interior", run(cuda), run(cpu), 3e-2f, 2e-2f);
}

// ----------------------------------------------------------------------------
// #8: Cached mask min/max bounds stale after in-place leaf mask overwrite
// ----------------------------------------------------------------------------
static bool test_08_mask_minmax_cache_invalidate(ggml_backend_t cuda, ggml_backend_t cpu) {
    printf("[08_mask_minmax_cache_invalidate]\n");
    const int64_t D = 128, T = 2, K = 128, NH = 4, NKV = 2, N_EXT = 128;
    const float scale = 1.0f / sqrtf(float(D));

    std::vector<float> hQ(D * T * NH), hK(D * K * NKV), hV(D * K * NKV);
    std::vector<float> hW(16 * N_EXT), hR(16 * NH * T), hS(NH * T);
    fill_f32(hQ, 801, 0.25f); fill_f32(hK, 802, 0.25f); fill_f32(hV, 803, 0.5f);
    fill_f32(hW, 804, 0.2f);  fill_f32(hR, 805, 0.2f);  fill_f32(hS, 806, 0.1f);
    // Make tile 0 and tile 1 V values unmistakably distinct.
    for (int64_t h = 0; h < NKV; ++h) {
        for (int64_t k = 0; k < K; ++k) {
            for (int64_t d = 0; d < D; ++d) {
                hV[(h * K + k) * D + d] = (k < 64) ? -3.0f : +5.0f;
            }
        }
    }
    std::vector<float> hM1(K * T, -INFINITY), hM2(K * T, -INFINITY);
    for (int64_t q = 0; q < T; ++q) {
        hM1[q * K + 0]  = 0.0f; // only key 0 (tile 0) visible
        hM2[q * K + 64] = 0.0f; // only key 64 (tile 1) visible
    }
    std::vector<int32_t> hIdx(K * T, 0);

    auto run = [&](ggml_backend_t be) {
        ggml_context * ctx = ggml_init({ 32 * 1024 * 1024, nullptr, true });
        ggml_tensor * Q    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, T, NH, 1);
        ggml_tensor * Kt   = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, K, NKV, 1);
        ggml_tensor * Vt   = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, K, NKV, 1);
        ggml_tensor * M    = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, K, T, 1, 1);
        ggml_tensor * M2   = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, K, T, 1, 1);
        ggml_tensor * W    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 16, N_EXT);
        ggml_tensor * R    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 16, NH, T);
        ggml_tensor * S    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, NH, T);
        ggml_tensor * Bidx = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, K, T);

        ggml_tensor * pad1 = ggml_pad_ext(ctx, W, 0, 0, 0, 1, 0, 0, 0, 0);
        ggml_tensor * sub1 = ggml_sub(ctx, ggml_mul_mat(ctx, pad1, R), S);
        ggml_tensor * fa1  = ggml_flash_attn_ext(ctx, Q, Kt, Vt, M, scale, 0.0f, 0.0f);
        ggml_flash_attn_ext_set_bias(fa1, sub1, Bidx);

        // Overwrite M in place with M2 (moves visible key from tile 0 to tile 1!).
        ggml_tensor * cpy  = ggml_cpy(ctx, M2, M);

        ggml_tensor * pad2 = ggml_pad_ext(ctx, W, 0, 0, 0, 1, 0, 0, 0, 0);
        ggml_tensor * sub2 = ggml_sub(ctx, ggml_mul_mat(ctx, pad2, R), S);
        ggml_tensor * fa2  = ggml_flash_attn_ext(ctx, Q, Kt, Vt, M, scale, 0.0f, 0.0f);
        ggml_flash_attn_ext_set_bias(fa2, sub2, Bidx);
        ggml_set_output(fa1);
        ggml_set_output(fa2);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, fa1);
        ggml_build_forward_expand(gf, cpy);
        ggml_build_forward_expand(gf, fa2);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        set_tensor_f32(Q, hQ); set_tensor_f32(Kt, hK); set_tensor_f32(Vt, hV);
        set_tensor_f32(M, hM1); set_tensor_f32(M2, hM2);
        set_tensor_f32(W, hW); set_tensor_f32(R, hR); set_tensor_f32(S, hS);
        ggml_backend_tensor_set(Bidx, hIdx.data(), 0, ggml_nbytes(Bidx));
        GGML_ASSERT(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(be);
        auto out = get_tensor_f32(fa2);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return out;
    };

    return check_close("08_mask_minmax_cache_invalidate", run(cuda), run(cpu), 3e-2f, 2e-2f);
}

// ----------------------------------------------------------------------------
// #9: Misaligned views on mask (K=72 +2B, K=64 +8B), bias_idxs (K=64 +4B),
//     gate_mul (+4B), and +8B Q view in FLASH_ATTN_EXT
// ----------------------------------------------------------------------------
static bool test_09_fattn_rel_misaligned_views(ggml_backend_t cuda, ggml_backend_t cpu) {
    printf("[09_fattn_rel_misaligned_views]\n");
    const int64_t D = 128, T = 2, NH = 4, NKV = 2, N_EXT = 64;
    const float scale = 1.0f / sqrtf(float(D));
    bool ok = true;

    for (int mode = 0; mode < 5; ++mode) {
        // mode 0: +2B shifted mask (K=72, exercises non-64 tail base alignment guard -> tile fallback)
        // mode 1: +8B shifted mask (K=64, exercises Ampere cp.async 16B mask guard -> tile fallback)
        // mode 2: +4B shifted bias_idxs (K=64, exercises 8B int2 bias_idxs guard -> tile fallback)
        // mode 3: +4B shifted gate_mul with sigmoid*fa and plain mul*fa (K=64 -> unfused fallback)
        // mode 4: +8B shifted Q (K=64, valid for float2 in fattn-mma-f16-rel)
        const int64_t K = (mode == 0) ? 72 : 64;
        const char * lbl =
            mode == 0 ? "09a_shifted_mask2B_k72" :
            mode == 1 ? "09b_shifted_mask8B_k64" :
            mode == 2 ? "09c_shifted_bidx4B_k64" :
            mode == 3 ? "09d_shifted_gate4B_k64" :
                        "09e_shifted_Q8B_k64";

        std::vector<float> hQ(D * T * NH + 4), hK(D * K * NKV), hV(D * K * NKV);
        std::vector<float> hM(K * T + 8, 0.0f), hW(16 * N_EXT), hR(16 * NH * T), hS(NH * T);
        std::vector<float> hG(D * NH * T + 4);
        fill_f32(hQ, 901 + mode, 0.25f); fill_f32(hK, 911 + mode, 0.25f); fill_f32(hV, 921 + mode, 0.25f);
        fill_f32(hW, 931 + mode, 0.20f); fill_f32(hR, 941 + mode, 0.25f); fill_f32(hS, 951 + mode, 0.15f);
        fill_f32(hG, 961 + mode, 0.40f);
        std::vector<int32_t> hIdx(K * T + 4, 0);
        for (int64_t q = 0; q < T; ++q) {
            for (int64_t k = 0; k < K; ++k) {
                hIdx[(mode == 2 ? 1 : 0) + q * K + k] = int32_t((q + k) % N_EXT);
            }
        }

        auto run = [&](ggml_backend_t be) {
            ggml_context * ctx = ggml_init({ 32 * 1024 * 1024, nullptr, true });
            ggml_tensor * Q_raw    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D * T * NH + 4);
            ggml_tensor * Kt       = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, K, NKV, 1);
            ggml_tensor * Vt       = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, K, NKV, 1);
            ggml_tensor * M_raw    = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, K * T + 8);
            ggml_tensor * Bidx_raw = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, K * T + 4);
            ggml_tensor * G_raw    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D * NH * T + 4);

            const size_t q_off    = (mode == 4) ? 8 : 0;
            const size_t m_off    = (mode == 0) ? 2 : ((mode == 1) ? 8 : 0);
            const size_t bidx_off = (mode == 2) ? 4 : 0;
            const size_t g_off    = (mode == 3) ? 4 : 0;

            ggml_tensor * Q    = ggml_view_4d(ctx, Q_raw, D, T, NH, 1, D * 4, D * T * 4, D * T * NH * 4, q_off);
            ggml_tensor * M    = ggml_view_4d(ctx, M_raw, K, T, 1, 1, K * 2, K * T * 2, K * T * 2, m_off);
            ggml_tensor * Bidx = ggml_view_2d(ctx, Bidx_raw, K, T, K * 4, bidx_off);

            ggml_tensor * W    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 16, N_EXT);
            ggml_tensor * R    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 16, NH, T);
            ggml_tensor * S    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, NH, T);
            ggml_tensor * pad  = ggml_pad_ext(ctx, W, 0, 0, 0, 1, 0, 0, 0, 0);
            ggml_tensor * sub  = ggml_sub(ctx, ggml_mul_mat(ctx, pad, R), S);
            ggml_tensor * fa   = ggml_flash_attn_ext(ctx, Q, Kt, Vt, M, scale, 0.0f, 0.0f);
            ggml_flash_attn_ext_set_bias(fa, sub, Bidx);

            ggml_tensor * out = fa;
            if (mode == 3) {
                ggml_tensor * rsh = ggml_reshape_2d(ctx, fa, D * NH, T);
                ggml_tensor * G   = ggml_view_2d(ctx, G_raw, D * NH, T, D * NH * 4, g_off);
                ggml_tensor * sig = ggml_sigmoid(ctx, G);
                out = ggml_mul(ctx, rsh, sig);
            }
            ggml_set_output(out);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, out);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
            set_tensor_f32(Q_raw, hQ); set_tensor_f32(Kt, hK); set_tensor_f32(Vt, hV);
            set_tensor_f32(M_raw, hM); set_tensor_f32(G_raw, hG);
            set_tensor_f32(W, hW); set_tensor_f32(R, hR); set_tensor_f32(S, hS);
            ggml_backend_tensor_set(Bidx_raw, hIdx.data(), 0, ggml_nbytes(Bidx_raw));
            GGML_ASSERT(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(be);
            auto res = get_tensor_f32(out);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return res;
        };

        ok &= check_close(lbl, run(cuda), run(cpu), 3e-2f, 2e-2f);
    }
    return ok;
}

// ----------------------------------------------------------------------------
// #11: Finite values (V=1024, K=1024) must NOT overflow value accumulator
// ----------------------------------------------------------------------------
static bool test_11_fattn_rel_fp16_accum_overflow(ggml_backend_t cuda) {
    printf("[11_fattn_rel_fp16_accum_overflow]\n");
    const int64_t D = 128, T = 2, K = 1024, NH = 4, NKV = 2, N_EXT = 64;
    const float scale = 1.0f / sqrtf(float(D));
    bool ok = true;

    for (bool with_sinks : { false, true }) {
        std::vector<float> hQ(D * T * NH, 0.0f), hK(D * K * NKV, 0.0f), hV(D * K * NKV, 1024.0f);
        std::vector<float> hM(K * T, 0.0f), hW(16 * N_EXT, 0.0f), hR(16 * NH * T, 0.0f), hS(NH * T, 0.0f);
        std::vector<float> hAttnSinks(NH, 0.0f);
        std::vector<int32_t> hIdx(K * T, 0);

        ggml_context * ctx = ggml_init({ 32 * 1024 * 1024, nullptr, true });
        ggml_tensor * Q    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, T, NH, 1);
        ggml_tensor * Kt   = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, K, NKV, 1);
        ggml_tensor * Vt   = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, K, NKV, 1);
        ggml_tensor * M    = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, K, T, 1, 1);
        ggml_tensor * W    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 16, N_EXT);
        ggml_tensor * R    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 16, NH, T);
        ggml_tensor * S    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, NH, T);
        ggml_tensor * Bidx = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, K, T);
        ggml_tensor * as   = with_sinks ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, NH) : nullptr;
        ggml_tensor * pad  = ggml_pad_ext(ctx, W, 0, 0, 0, 1, 0, 0, 0, 0);
        ggml_tensor * sub  = ggml_sub(ctx, ggml_mul_mat(ctx, pad, R), S);
        ggml_tensor * fa   = ggml_flash_attn_ext(ctx, Q, Kt, Vt, M, scale, 0.0f, 0.0f);
        ggml_flash_attn_ext_set_bias(fa, sub, Bidx);
        if (as) ggml_flash_attn_ext_set_sinks(fa, as);
        ggml_set_output(fa);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, fa);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
        set_tensor_f32(Q, hQ); set_tensor_f32(Kt, hK); set_tensor_f32(Vt, hV);
        set_tensor_f32(M, hM); set_tensor_f32(W, hW); set_tensor_f32(R, hR); set_tensor_f32(S, hS);
        if (as) set_tensor_f32(as, hAttnSinks);
        ggml_backend_tensor_set(Bidx, hIdx.data(), 0, ggml_nbytes(Bidx));

        GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(cuda);
        auto got = get_tensor_f32(fa);
        const float expected = with_sinks ? (1024.0f * 1024.0f / 1025.0f) : 1024.0f;
        std::vector<float> ref(got.size(), expected);
        ok &= check_close(with_sinks ? "11b_v1024_k1024_with_sinks" : "11a_v1024_k1024_no_sinks", got, ref, 2.0f, 2e-3f);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    return ok;
}

// ----------------------------------------------------------------------------
// #12: Packed BF16 retention must not feed a GGML_PREC_F32 BF16 MUL_MAT
// ----------------------------------------------------------------------------
static bool test_12_bf16_retain_prec_f32(ggml_backend_t cuda, ggml_backend_t cpu) {
    printf("[12_bf16_retain_prec_f32]\n");
    const int64_t K = 256, N = 128, T = 128;
    std::vector<float> ha(K * T), hb(K * T), hrw(K), hw(K * N);
    fill_f32(ha, 1201, 0.6f); fill_f32(hb, 1202, 0.6f);
    fill_f32(hrw, 1203, 0.8f); fill_f32(hw, 1204, 0.3f);

    // Round weights to BF16->F32 so exact FP64 host reference matches true F32-activation GEMM!
    std::vector<ggml_bf16_t> hw_bf16(K * N);
    std::vector<float> hw_q(K * N);
    ggml_fp32_to_bf16_row(hw.data(), hw_bf16.data(), K * N);
    ggml_bf16_to_fp32_row(hw_bf16.data(), hw_q.data(), K * N);
    bool ok = true;

    for (int kind = 0; kind < 2; ++kind) {
        std::vector<float> hact(K * T);
        if (kind == 0) {
            for (int64_t i = 0; i < K * T; ++i) {
                hact[i] = (1.0f / (1.0f + expf(-ha[i]))) * hb[i];
            }
        } else {
            for (int64_t t = 0; t < T; ++t) {
                double ss = 0.0;
                for (int64_t k = 0; k < K; ++k) ss += double(ha[t * K + k]) * double(ha[t * K + k]);
                const float inv = float(1.0 / sqrt(ss / double(K) + 1e-6));
                for (int64_t k = 0; k < K; ++k) hact[t * K + k] = ha[t * K + k] * inv * hrw[k];
            }
        }
        std::vector<float> exact_f32(N * T, 0.0f);
        for (int64_t t = 0; t < T; ++t) {
            for (int64_t n = 0; n < N; ++n) {
                double acc = 0.0;
                for (int64_t k = 0; k < K; ++k) acc += double(hw_q[n * K + k]) * double(hact[t * K + k]);
                exact_f32[t * N + n] = float(acc);
            }
        }

        ggml_context * ctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
        ggml_tensor * a  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  K, T);
        ggml_tensor * b  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  K, T);
        ggml_tensor * rw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32,  K);
        ggml_tensor * w  = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, K, N);
        ggml_tensor * act = (kind == 0)
            ? ggml_mul(ctx, ggml_sigmoid(ctx, a), b)
            : ggml_mul(ctx, ggml_rms_norm(ctx, a, 1e-6f), rw);
        ggml_tensor * y = ggml_mul_mat(ctx, w, act);
        ggml_prec_set_acc(y, GGML_PREC_F32);
        ggml_set_output(y);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, y);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
        set_tensor_f32(a, ha); set_tensor_f32(b, hb); set_tensor_f32(rw, hrw); set_tensor_f32(w, hw);
        GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(cuda);
        auto got = get_tensor_f32(y);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);

        (void) cpu;
        ok &= check_close(kind == 0 ? "12a_sigmoid_mul_prec_f32" : "12b_rms_norm_mul_prec_f32",
                got, exact_f32, 1e-2f, 5e-4f);
    }
    return ok;
}

// ----------------------------------------------------------------------------
// #13 & #15: Grouped BF16 output rounding (1 + 1/256) + GGML_PREC_F32 + grid.y > 65535
// ----------------------------------------------------------------------------
static bool test_13_15_grouped_bf16_rounding_and_grid(ggml_backend_dev_t gpu_dev) {
    printf("[13_15_grouped_bf16_rounding_and_grid]\n");
    ggml_backend_t cuda = ggml_backend_dev_init(gpu_dev, nullptr);
    bool ok = true;

    // #13: [256, 8] x [256, 64] with weights {1.0, 1/256} and X = ones -> must be 1.00390625, NOT 1.0!
    {
        const int64_t K = 256, N = 8, T = 64;
        std::vector<float> hw0(K * N, 0.0f), hw1(K * N, 0.0f), hx(K * T, 1.0f);
        for (int64_t r = 0; r < N; ++r) {
            hw0[r * K + 0] = 1.0f;
            hw0[r * K + 1] = 1.0f / 256.0f;
            hw1[r * K + 0] = 1.0f;
            hw1[r * K + 2] = 1.0f / 256.0f;
        }
        ggml_context * wctx = ggml_init({ 4 * 1024 * 1024, nullptr, true });
        ggml_tensor * w0 = ggml_new_tensor_2d(wctx, GGML_TYPE_BF16, K, N);
        ggml_tensor * w1 = ggml_new_tensor_2d(wctx, GGML_TYPE_BF16, K, N);
        ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, cuda);
        ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        set_tensor_f32(w0, hw0); set_tensor_f32(w1, hw1);

        ggml_context * ctx = ggml_init({ 8 * 1024 * 1024, nullptr, true });
        ggml_tensor * x  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, T);
        ggml_tensor * y0 = ggml_mul_mat(ctx, w0, x);
        ggml_tensor * y1 = ggml_mul_mat(ctx, w1, x);
        ggml_set_output(y0); ggml_set_output(y1);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, y0);
        ggml_build_forward_expand(gf, y1);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
        set_tensor_f32(x, hx);
        GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(cuda);

        std::vector<float> ref(N * T, 1.0f + 1.0f / 256.0f);
        ok &= check_close("13a_grouped_bf16_f32_out_y0", get_tensor_f32(y0), ref, 1e-6f, 0.0f);
        ok &= check_close("13b_grouped_bf16_f32_out_y1", get_tensor_f32(y1), ref, 1e-6f, 0.0f);
        ggml_backend_buffer_free(buf); ggml_free(ctx);
        ggml_backend_buffer_free(wbuf); ggml_free(wctx);
    }

    // #15: [64, 8] x [64, 65536] -> grid.y would exceed 65535 without token-tile loop!
    {
        const int64_t K = 64, N = 8, T = 65536;
        std::vector<float> hw0(K * N, 0.0f), hw1(K * N, 0.0f), hx(K * T, 0.0f);
        for (int64_t r = 0; r < N; ++r) {
            hw0[r * K + 0] = 1.0f;
            hw1[r * K + 0] = 2.0f;
        }
        for (int64_t t = 0; t < T; ++t) {
            hx[t * K + 0] = float((t % 17) + 1);
        }
        ggml_context * wctx = ggml_init({ 4 * 1024 * 1024, nullptr, true });
        ggml_tensor * w0 = ggml_new_tensor_2d(wctx, GGML_TYPE_BF16, K, N);
        ggml_tensor * w1 = ggml_new_tensor_2d(wctx, GGML_TYPE_BF16, K, N);
        ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, cuda);
        ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        set_tensor_f32(w0, hw0); set_tensor_f32(w1, hw1);

        ggml_context * ctx = ggml_init({ 8 * 1024 * 1024, nullptr, true });
        ggml_tensor * x  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, T);
        ggml_tensor * y0 = ggml_mul_mat(ctx, w0, x);
        ggml_tensor * y1 = ggml_mul_mat(ctx, w1, x);
        ggml_set_output(y0); ggml_set_output(y1);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, y0);
        ggml_build_forward_expand(gf, y1);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
        set_tensor_f32(x, hx);
        GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(cuda);

        auto g0 = get_tensor_f32(y0);
        auto g1 = get_tensor_f32(y1);
        bool pass15 = true;
        for (int64_t t : { int64_t(0), int64_t(65534), int64_t(65535) }) {
            const float exp0 = float((t % 17) + 1);
            const float exp1 = 2.0f * exp0;
            for (int64_t r = 0; r < N; ++r) {
                if (fabsf(g0[t * N + r] - exp0) > 1e-4f || fabsf(g1[t * N + r] - exp1) > 1e-4f) {
                    fprintf(stderr, "FAIL [15_grid_y_65536]: t=%lld r=%lld got=(%g,%g) exp=(%g,%g)\n",
                            (long long) t, (long long) r, g0[t * N + r], g1[t * N + r], exp0, exp1);
                    pass15 = false;
                    break;
                }
            }
        }
        if (pass15) printf("  PASS [15_grid_y_65536]\n");
        ok &= pass15;
        ggml_backend_buffer_free(buf); ggml_free(ctx);
        ggml_backend_buffer_free(wbuf); ggml_free(wctx);
    }

    ggml_backend_free(cuda);
    return ok;
}

// ----------------------------------------------------------------------------
// #14: loop_ctrl prefill with immutable w_down coefficient = 65536.0f (FP16 overflow)
// ----------------------------------------------------------------------------
static bool test_14_loop_ctrl_fp16_overflow(ggml_backend_dev_t gpu_dev, ggml_backend_t cpu) {
    printf("[14_loop_ctrl_fp16_overflow]\n");
    const int64_t N = 128, R = 64, T = 16;
    const float eps = 1e-6f;
    std::vector<float> h_cur(N * T, 1.0f), h_msg(N * T, 1.0f);
    std::vector<float> h_wd(2 * N * R, 0.0f), h_wf(R * N, 0.0f), h_wg(R * N, 0.0f);
    h_wd[0] = 65536.0f; // exceeds FP16 max (65504.0f)!
    h_wf[0] = 0.001f;
    h_wg[0] = 0.001f;

    auto run = [&](ggml_backend_t be, bool weights_usage) {
        ggml_context * wctx = ggml_init({ 4 * 1024 * 1024, nullptr, true });
        ggml_tensor * wd = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, 2 * N, R);
        ggml_tensor * wf = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, R, N);
        ggml_tensor * wg = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, R, N);
        ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, be);
        if (weights_usage) ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        set_tensor_f32(wd, h_wd); set_tensor_f32(wf, h_wf); set_tensor_f32(wg, h_wg);

        ggml_context * ctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
        ggml_tensor * cur  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N, T);
        ggml_tensor * msg  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N, T);
        ggml_tensor * c3   = ggml_reshape_3d(ctx, cur, N, 1, T);
        ggml_tensor * m3   = ggml_reshape_3d(ctx, msg, N, 1, T);
        ggml_tensor * cc   = ggml_concat(ctx, c3, m3, 1);
        ggml_tensor * rn   = ggml_rms_norm(ctx, cc, eps);
        ggml_tensor * rsh  = ggml_reshape_2d(ctx, rn, 2 * N, T);
        ggml_tensor * down = ggml_mul_mat(ctx, wd, rsh);
        ggml_tensor * f    = ggml_tanh(ctx, ggml_mul_mat(ctx, wf, down));
        ggml_tensor * kept = ggml_sub(ctx, cur, ggml_mul(ctx, f, cur));
        ggml_tensor * g    = ggml_tanh(ctx, ggml_mul_mat(ctx, wg, down));
        ggml_tensor * dst  = ggml_add(ctx, kept, ggml_mul(ctx, g, msg));
        ggml_set_output(down);
        ggml_set_output(dst);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, dst);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        set_tensor_f32(cur, h_cur); set_tensor_f32(msg, h_msg);
        GGML_ASSERT(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(be);
        auto res_down = get_tensor_f32(down);
        auto res_dst  = get_tensor_f32(dst);
        ggml_backend_buffer_free(buf); ggml_free(ctx);
        ggml_backend_buffer_free(wbuf); ggml_free(wctx);
        res_down.insert(res_down.end(), res_dst.begin(), res_dst.end());
        return res_down;
    };

    ggml_backend_t cuda = ggml_backend_dev_init(gpu_dev, nullptr);
    auto got = run(cuda, true);
    auto ref = run(cpu,  false);
    ggml_backend_free(cuda);
    return check_close("14_loop_ctrl_fp16_overflow", got, ref, 1e-1f, 1e-3f);
}

// ----------------------------------------------------------------------------
// #16: Direct SITU -> NVFP4 down masked row zeroing + order-only down refusal
// ----------------------------------------------------------------------------
static bool test_16_nvfp4_situ_down_masked_and_order_only(ggml_backend_t cuda) {
    printf("[16_nvfp4_situ_down_masked_and_order_only]\n");
    const int64_t K = 256, N = 256, U = 8, E = 32, T = 64;
    std::vector<float> hw_gu(K * (2 * N) * E), hw_dn(N * K * E), hx(K * 1 * T);
    fill_f32(hw_gu, 1601, 0.3f); fill_f32(hw_dn, 1602, 0.3f); fill_f32(hx, 1603, 0.4f);

    std::vector<int32_t> hids(U * T);
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t u = 0; u < U; ++u) {
            hids[t * U + u] = int32_t((t * 3 + u) % E);
        }
    }
    const int64_t masked_t = 17, masked_u = 5;
    hids[masked_t * U + masked_u] = -1;

    bool ok = true;

    // Part A: direct SITU -> NVFP4 down (no reduce tail), ID=-1 must zero pre-filled destination row!
    for (bool full_gu : { false, true }) {
        ggml_context * ctx = ggml_init({ 64 * 1024 * 1024, nullptr, true });
        ggml_tensor * w_dn = ggml_new_tensor_3d(ctx, GGML_TYPE_NVFP4, N, K, E);
        ggml_tensor * ids  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, U, T);
        ggml_tensor * w_gu = full_gu ? ggml_new_tensor_3d(ctx, GGML_TYPE_NVFP4, K, 2 * N, E) : nullptr;
        ggml_tensor * x    = full_gu ? ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, T)
                                     : ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2 * N, U, T);
        ggml_tensor * gu   = full_gu ? ggml_mul_mat_id(ctx, w_gu, x, ids) : x;
        ggml_tensor * act  = build_situ(ctx, gu);
        ggml_tensor * dn   = ggml_mul_mat_id(ctx, w_dn, act, ids);
        ggml_set_output(dn);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, dn);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
        set_tensor_f32(w_dn, hw_dn);
        ggml_backend_tensor_set(ids, hids.data(), 0, ggml_nbytes(ids));
        if (full_gu) {
            set_tensor_f32(w_gu, hw_gu);
            set_tensor_f32(x, hx);
        } else {
            std::vector<float> hgu(2 * N * U * T);
            fill_f32(hgu, 1604, 0.4f);
            set_tensor_f32(x, hgu);
        }
        // Pre-fill destination with non-zero sentinel!
        std::vector<float> poison(K * U * T, 123.45f);
        set_tensor_f32(dn, poison);

        GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(cuda);
        auto got = get_tensor_f32(dn);
        bool row_zero = true;
        const size_t row_off = size_t((masked_t * U + masked_u) * K);
        for (int64_t c = 0; c < K; ++c) {
            if (got[row_off + c] != 0.0f) {
                fprintf(stderr, "FAIL [%s]: masked row col %lld = %g (expected 0)\n",
                        full_gu ? "16a_full_gu_situ_dn_masked" : "16b_direct_situ_dn_masked",
                        (long long) c, got[row_off + c]);
                row_zero = false;
                break;
            }
        }
        if (row_zero) printf("  PASS [%s]\n", full_gu ? "16a_full_gu_situ_dn_masked" : "16b_direct_situ_dn_masked");
        ok &= row_zero;
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }

    // Part B: order-only down node added via ggml_build_forward_order must NOT be executed/overwritten!
    {
        ggml_context * ctx = ggml_init({ 64 * 1024 * 1024, nullptr, true });
        ggml_tensor * w_dn = ggml_new_tensor_3d(ctx, GGML_TYPE_NVFP4, N, K, E);
        ggml_tensor * ids  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, U, T);
        ggml_tensor * gu   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2 * N, U, T);
        ggml_tensor * act  = build_situ(ctx, gu);
        ggml_tensor * dn   = ggml_mul_mat_id(ctx, w_dn, act, ids);
        ggml_set_output(act);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, act);
        ggml_build_forward_order(gf, dn); // NOT COMPUTE!
        GGML_ASSERT((dn->flags & GGML_TENSOR_FLAG_COMPUTE) == 0);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
        set_tensor_f32(w_dn, hw_dn);
        ggml_backend_tensor_set(ids, hids.data(), 0, ggml_nbytes(ids));
        std::vector<float> hgu(2 * N * U * T);
        fill_f32(hgu, 1605, 0.4f);
        set_tensor_f32(gu, hgu);
        std::vector<float> sentinel(K * U * T, 77.7f);
        set_tensor_f32(dn, sentinel);

        GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(cuda);
        ok &= check_close("16c_order_only_down_untouched", get_tensor_f32(dn), sentinel, 0.0f, 0.0f);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }

    return ok;
}

// ----------------------------------------------------------------------------
// #17: Feature-strided permuted [K, U, T] activation into NVFP4 down + reduce + short_conv
// ----------------------------------------------------------------------------
static bool test_17_nvfp4_down_reduce_strided_act(ggml_backend_t cuda, ggml_backend_t cpu) {
    printf("[17_nvfp4_down_reduce_strided_act]\n");
    const int64_t K = 256, C = 256, U = 4, E = 8, T = 256, K_conv = 4;
    std::vector<float> hw_dn(K * C * E), hx_uk(U * K * T), hwts(U * T), hpast((K_conv - 1) * C), hcw(K_conv * C);
    fill_f32(hw_dn, 1701, 0.3f); fill_f32(hx_uk, 1702, 0.4f);
    fill_f32(hwts,  1703, 0.5f); fill_f32(hpast, 1704, 0.3f); fill_f32(hcw, 1705, 0.3f);
    std::vector<int32_t> hids(U * T);
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t u = 0; u < U; ++u) {
            hids[t * U + u] = int32_t((t + u) % E);
        }
    }

    auto run = [&](ggml_backend_t be, bool make_cont, ggml_prec prec) {
        ggml_context * ctx = ggml_init({ 64 * 1024 * 1024, nullptr, true });
        ggml_tensor * w_dn = ggml_new_tensor_3d(ctx, GGML_TYPE_NVFP4, K, C, E);
        ggml_tensor * x_uk = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, U, K, T); // dense [U, K, T]
        ggml_tensor * x_dn = ggml_permute(ctx, x_uk, 1, 0, 2, 3);             // feature-strided [K, U, T]!
        if (make_cont) x_dn = ggml_cont(ctx, x_dn); // CPU MUL_MAT_ID requires contiguous dim 0
        ggml_tensor * ids  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, U, T);
        ggml_tensor * wts  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, U, T);
        ggml_tensor * past = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K_conv - 1, C, 1);
        ggml_tensor * cw   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K_conv, C);

        ggml_tensor * dn   = ggml_mul_mat_id(ctx, w_dn, x_dn, ids);
        if (prec != GGML_PREC_DEFAULT) ggml_prec_set_src(dn, prec, 1);
        ggml_tensor * prod = ggml_mul(ctx, dn, wts);
        ggml_tensor * sum  = ggml_view_2d(ctx, prod, C, T, prod->nb[2], 0);
        for (int64_t u = 1; u < U; ++u) {
            sum = ggml_add(ctx, sum, ggml_view_2d(ctx, prod, C, T, prod->nb[2], u * prod->nb[1]));
        }
        ggml_tensor * x    = ggml_concat(ctx, past, ggml_transpose(ctx, ggml_reshape_3d(ctx, sum, C, T, 1)), 0);
        ggml_tensor * conv = ggml_reshape_2d(ctx, ggml_ssm_conv(ctx, x, cw), C, T);
        ggml_tensor * out  = ggml_add(ctx, sum, conv);
        ggml_set_output(out);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        set_tensor_f32(w_dn, hw_dn); set_tensor_f32(x_uk, hx_uk);
        ggml_backend_tensor_set(ids, hids.data(), 0, ggml_nbytes(ids));
        set_tensor_f32(wts, hwts); set_tensor_f32(past, hpast); set_tensor_f32(cw, hcw);

        GGML_ASSERT(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(be);
        auto res = get_tensor_f32(out);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return res;
    };

    auto cuda_strided_q4 = run(cuda, false, GGML_PREC_DEFAULT);
    auto cuda_cont_q4    = run(cuda, true,  GGML_PREC_DEFAULT);
    auto cuda_strided_q8 = run(cuda, false, GGML_PREC_Q8);
    auto cpu_ref         = run(cpu,  true,  GGML_PREC_DEFAULT);
    bool ok = true;
    ok &= check_close("17a_nvfp4_strided_q4_vs_cuda_cont", cuda_strided_q4, cuda_cont_q4, 1e-3f, 1e-3f);
    ok &= check_close("17b_nvfp4_strided_q8_vs_cpu",       cuda_strided_q8, cpu_ref,      0.25f, 3e-2f);
    return ok;
}

// ----------------------------------------------------------------------------
// #18: Full NVFP4 fusions must honor GGML_PREC_Q8 activation precision
// ----------------------------------------------------------------------------
static bool test_18_nvfp4_moe_prec_q8(ggml_backend_t cuda) {
    printf("[18_nvfp4_moe_prec_q8]\n");
    const int64_t K = 256, N = 256, U = 4, E = 8, T = 64;
    std::vector<float> hw_gu(K * (2 * N) * E, 0.0f), hw_dn(N * K * E, 0.0f), hx(K * 1 * T, 0.0f);
    // Construct an activation with a large outlier at col 0 and small values at cols 1..15 in each 16-elem group
    // so Q8_1 vs NVFP4 activation quantization differs dramatically!
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t g = 0; g < K / 16; ++g) {
            hx[t * K + g * 16 + 0] = 6.0f;
            for (int i = 1; i < 16; ++i) {
                hx[t * K + g * 16 + i] = 0.23f * ((i % 2 == 0) ? 1.0f : -1.0f);
            }
        }
    }
    fill_f32(hw_gu, 1801, 0.25f);
    fill_f32(hw_dn, 1802, 0.25f);
    std::vector<int32_t> hids(U * T);
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t u = 0; u < U; ++u) {
            hids[t * U + u] = int32_t((t + u) % E);
        }
    }

    auto run_moe = [&](bool force_unfused, ggml_prec prec) {
        ggml_context * ctx = ggml_init({ 64 * 1024 * 1024, nullptr, true });
        ggml_tensor * w_gu = ggml_new_tensor_3d(ctx, GGML_TYPE_NVFP4, K, 2 * N, E);
        ggml_tensor * w_dn = ggml_new_tensor_3d(ctx, GGML_TYPE_NVFP4, N, K, E);
        ggml_tensor * x    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, T);
        ggml_tensor * ids  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, U, T);

        ggml_tensor * gu = ggml_mul_mat_id(ctx, w_gu, x, ids);
        ggml_prec_set_src(gu, prec, 1);
        if (force_unfused) ggml_set_output(gu);
        ggml_tensor * act = build_situ(ctx, gu);
        if (force_unfused) ggml_set_output(act);
        ggml_tensor * dn = ggml_mul_mat_id(ctx, w_dn, act, ids);
        ggml_prec_set_src(dn, prec, 1);
        ggml_set_output(dn);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, dn);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
        set_tensor_f32(w_gu, hw_gu); set_tensor_f32(w_dn, hw_dn);
        set_tensor_f32(x, hx);
        ggml_backend_tensor_set(ids, hids.data(), 0, ggml_nbytes(ids));
        GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(cuda);
        auto res = get_tensor_f32(dn);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return res;
    };

    // With GGML_PREC_Q8, fused graph MUST match unfused Q8 CUDA output tightly!
    auto fused_q8   = run_moe(false, GGML_PREC_Q8);
    auto unfused_q8 = run_moe(true,  GGML_PREC_Q8);
    return check_close("18_nvfp4_moe_prec_q8", fused_q8, unfused_q8, 2e-3f, 2e-3f);
}

// ----------------------------------------------------------------------------
// #19 (CUDA 64-slot foreign row) & #20 (RPC opcode stability)
// ----------------------------------------------------------------------------
static bool test_19_20_foreign_row_and_rpc_opcodes(ggml_backend_t cuda) {
    printf("[19_20_foreign_row_and_rpc_opcodes]\n");
    bool ok = true;

    // #20: RPC compatibility — GGML_OP_UNARY (97) and GGML_OP_GLU (106) must remain unchanged
    // from dfe374b15, with KQ_MASK_POS & HOST_FEED appended after GGML_OP_GLU!
    if (int(GGML_OP_UNARY) != 97 ||
            int(GGML_OP_GLU) != 106 ||
            int(GGML_OP_KQ_MASK_POS) <= int(GGML_OP_GLU) ||
            int(GGML_OP_HOST_FEED) <= int(GGML_OP_GLU) ||
            strcmp(ggml_op_name(GGML_OP_KQ_MASK_POS), "KQ_MASK_POS") != 0 ||
            strcmp(ggml_op_name(GGML_OP_HOST_FEED), "HOST_FEED") != 0) {
        fprintf(stderr, "FAIL [20_rpc_opcodes]: UNARY=%d GLU=%d KQ_MASK_POS=%d(%s) HOST_FEED=%d(%s)\n",
                int(GGML_OP_UNARY), int(GGML_OP_GLU),
                int(GGML_OP_KQ_MASK_POS), ggml_op_name(GGML_OP_KQ_MASK_POS),
                int(GGML_OP_HOST_FEED), ggml_op_name(GGML_OP_HOST_FEED));
        ok = false;
    } else {
        printf("  PASS [20_rpc_opcodes]\n");
    }

    // #19 (CUDA-side 64 routed slots, slot 32 = -1 foreign)
    const int64_t K = 64, N = 64, U = 4, E = 4, T = 16; // U*T = 64 slots
    std::vector<float> hw(K * N * E), hx(K * 1 * T);
    fill_f32(hw, 1901, 0.3f); fill_f32(hx, 1902, 0.3f);
    std::vector<int32_t> hids(U * T, 0);
    hids[32] = -1; // slot 32 (t=8, u=0) foreign!

    ggml_context * ctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
    ggml_tensor * w   = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, K, N, E);
    ggml_tensor * x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, T);
    ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, U, T);
    ggml_tensor * y   = ggml_mul_mat_id(ctx, w, x, ids);
    ggml_set_output(y);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
    set_tensor_f32(w, hw); set_tensor_f32(x, hx);
    ggml_backend_tensor_set(ids, hids.data(), 0, ggml_nbytes(ids));
    std::vector<float> poison(N * U * T, 42.0f);
    set_tensor_f32(y, poison);

    GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(cuda);
    auto got = get_tensor_f32(y);
    bool slot32_zero = true;
    for (int64_t c = 0; c < N; ++c) {
        if (got[32 * N + c] != 0.0f) {
            fprintf(stderr, "FAIL [19_foreign_slot32]: col %lld = %g (expected 0)\n",
                    (long long) c, got[32 * N + c]);
            slot32_zero = false;
            break;
        }
    }
    if (slot32_zero) printf("  PASS [19_foreign_slot32]\n");
    ok &= slot32_zero;
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);

    return ok;
}

// ----------------------------------------------------------------------------
// R2-#7: Split-K misaligned Q sequence pitch (nb[3] = 8 mod 16)
// ----------------------------------------------------------------------------
static bool test_r2_07_splitk_nb3(ggml_backend_t cuda, ggml_backend_t cpu) {
    printf("[r2_07_splitk_nb3]\n");
    const int64_t D = 128, T = 4, NH = 2, NKV = 1, K = 64, NSEQ = 2, NBINS = 64;
    const float scale = 1.0f / sqrtf(float(D));
    const int64_t seq_stride_floats = D * T * NH + 2; // +8 bytes -> nb[3] = 8 mod 16!
    std::vector<float> hQ(seq_stride_floats * NSEQ), hK(D * K * NKV * NSEQ), hV(D * K * NKV * NSEQ);
    std::vector<float> hM(K * T * NSEQ, 0.0f), hB(NBINS * NH * T * NSEQ);
    fill_f32(hQ, 2701, 0.3f); fill_f32(hK, 2702, 0.3f); fill_f32(hV, 2703, 0.4f); fill_f32(hB, 2704, 0.2f);
    std::vector<int32_t> hIdx(K * T * NSEQ);
    for (size_t i = 0; i < hIdx.size(); ++i) hIdx[i] = int32_t(i % NBINS);

    auto run = [&](ggml_backend_t be) {
        ggml_context * ctx = ggml_init({ 32 * 1024 * 1024, nullptr, true });
        ggml_tensor * Q_raw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, seq_stride_floats * NSEQ);
        ggml_tensor * Q     = ggml_view_4d(ctx, Q_raw, D, T, NH, NSEQ, D * 4, D * T * 4, size_t(seq_stride_floats) * 4, 0);
        ggml_tensor * Kt    = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, K, NKV, NSEQ);
        ggml_tensor * Vt    = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, K, NKV, NSEQ);
        ggml_tensor * M     = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, K, T, 1, NSEQ);
        ggml_tensor * B     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, NBINS, NH, T * NSEQ);
        ggml_tensor * Bidx  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, K, T * NSEQ);
        ggml_tensor * fa    = ggml_flash_attn_ext(ctx, Q, Kt, Vt, M, scale, 0.0f, 0.0f);
        ggml_flash_attn_ext_set_bias(fa, B, Bidx);
        ggml_set_output(fa);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, fa);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        set_tensor_f32(Q_raw, hQ); set_tensor_f32(Kt, hK); set_tensor_f32(Vt, hV);
        set_tensor_f32(M, hM); set_tensor_f32(B, hB);
        ggml_backend_tensor_set(Bidx, hIdx.data(), 0, ggml_nbytes(Bidx));
        GGML_ASSERT(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(be);
        auto res = get_tensor_f32(fa);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return res;
    };
    return check_close("r2_07_splitk_nb3", run(cuda), run(cpu), 3e-2f, 2e-2f);
}

// ----------------------------------------------------------------------------
// R2-#8 & R2-#9: Sigmoid-gate matcher with GQA*T > 32 and with deferred rel-bias
// ----------------------------------------------------------------------------
static bool test_r2_08_09_sigmoid_gate(ggml_backend_t cuda, ggml_backend_t cpu) {
    printf("[r2_08_09_sigmoid_gate]\n");
    const int64_t D = 128, K = 64, N_EXT = 64;
    const float scale = 1.0f / sqrtf(float(D));
    bool ok = true;

    // R2-#8: D=128, T=8, GQA=8 (GQA*T = 64 > 32), K=64 -> must NOT hit GGML_ASSERT(!gate_sigmoid)!
    {
        const int64_t T = 8, NH = 8, NKV = 1, NBINS = 64;
        std::vector<float> hQ(D * T * NH), hK(D * K * NKV), hV(D * K * NKV), hM(K * T, 0.0f);
        std::vector<float> hB(NBINS * NH * T), hG(D * NH * T);
        fill_f32(hQ, 2801, 0.25f); fill_f32(hK, 2802, 0.25f); fill_f32(hV, 2803, 0.4f);
        fill_f32(hB, 2804, 0.2f);  fill_f32(hG, 2805, 0.5f);
        std::vector<int32_t> hIdx(K * T);
        for (size_t i = 0; i < hIdx.size(); ++i) hIdx[i] = int32_t(i % NBINS);

        auto run = [&](ggml_backend_t be) {
            ggml_context * ctx = ggml_init({ 32 * 1024 * 1024, nullptr, true });
            ggml_tensor * Q    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, T, NH, 1);
            ggml_tensor * Kt   = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, K, NKV, 1);
            ggml_tensor * Vt   = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, K, NKV, 1);
            ggml_tensor * M    = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, K, T, 1, 1);
            ggml_tensor * B    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, NBINS, NH, T);
            ggml_tensor * Bidx = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, K, T);
            ggml_tensor * G    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D * NH, T);
            ggml_tensor * fa   = ggml_flash_attn_ext(ctx, Q, Kt, Vt, M, scale, 0.0f, 0.0f);
            ggml_flash_attn_ext_set_bias(fa, B, Bidx);
            ggml_tensor * rsh  = ggml_reshape_2d(ctx, fa, D * NH, T);
            ggml_tensor * out  = ggml_mul(ctx, rsh, ggml_sigmoid(ctx, G));
            ggml_set_output(out);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, out);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
            set_tensor_f32(Q, hQ); set_tensor_f32(Kt, hK); set_tensor_f32(Vt, hV);
            set_tensor_f32(M, hM); set_tensor_f32(B, hB); set_tensor_f32(G, hG);
            ggml_backend_tensor_set(Bidx, hIdx.data(), 0, ggml_nbytes(Bidx));
            GGML_ASSERT(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(be);
            auto res = get_tensor_f32(out);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return res;
        };
        ok &= check_close("r2_08_sigmoid_gate_gqa8_t8", run(cuda), run(cpu), 3e-2f, 2e-2f);
    }

    // R2-#9: D=128, T=4, GQA=2, K=64 with deferrable rel-bias producer + sigmoid gate
    {
        const int64_t T = 4, NH = 4, NKV = 2;
        std::vector<float> hQ(D * T * NH), hK(D * K * NKV), hV(D * K * NKV), hM(K * T, 0.0f);
        std::vector<float> hW(16 * N_EXT), hR(16 * NH * T), hS(NH * T), hG(D * NH * T);
        fill_f32(hQ, 2901, 0.25f); fill_f32(hK, 2902, 0.25f); fill_f32(hV, 2903, 0.5f);
        fill_f32(hW, 2904, 0.5f);  fill_f32(hR, 2905, 0.5f);  fill_f32(hS, 2906, 0.2f);
        fill_f32(hG, 2907, 0.5f);
        std::vector<int32_t> hIdx(K * T);
        for (size_t i = 0; i < hIdx.size(); ++i) hIdx[i] = int32_t(i % N_EXT);

        auto run = [&](ggml_backend_t be) {
            ggml_context * ctx = ggml_init({ 32 * 1024 * 1024, nullptr, true });
            ggml_tensor * Q    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, T, NH, 1);
            ggml_tensor * Kt   = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, K, NKV, 1);
            ggml_tensor * Vt   = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, K, NKV, 1);
            ggml_tensor * M    = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, K, T, 1, 1);
            ggml_tensor * W    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 16, N_EXT);
            ggml_tensor * R    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 16, NH, T);
            ggml_tensor * S    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, NH, T);
            ggml_tensor * Bidx = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, K, T);
            ggml_tensor * G    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D * NH, T);
            ggml_tensor * pad  = ggml_pad_ext(ctx, W, 0, 0, 0, 1, 0, 0, 0, 0);
            ggml_tensor * sub  = ggml_sub(ctx, ggml_mul_mat(ctx, pad, R), S);
            ggml_tensor * fa   = ggml_flash_attn_ext(ctx, Q, Kt, Vt, M, scale, 0.0f, 0.0f);
            ggml_flash_attn_ext_set_bias(fa, sub, Bidx);
            ggml_tensor * rsh  = ggml_reshape_2d(ctx, fa, D * NH, T);
            ggml_tensor * out  = ggml_mul(ctx, rsh, ggml_sigmoid(ctx, G));
            ggml_set_output(out);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, out);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
            set_tensor_f32(Q, hQ); set_tensor_f32(Kt, hK); set_tensor_f32(Vt, hV);
            set_tensor_f32(M, hM); set_tensor_f32(W, hW); set_tensor_f32(R, hR);
            set_tensor_f32(S, hS); set_tensor_f32(G, hG);
            ggml_backend_tensor_set(Bidx, hIdx.data(), 0, ggml_nbytes(Bidx));
            // Poison `sub` so reading an unwritten deferred bias fails loudly!
            std::vector<float> poison((N_EXT + 1) * NH * T, 1000.0f);
            set_tensor_f32(sub, poison);
            GGML_ASSERT(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(be);
            auto res = get_tensor_f32(out);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return res;
        };
        ok &= check_close("r2_09_sigmoid_gate_deferred_bias", run(cuda), run(cpu), 3e-2f, 2e-2f);
    }
    return ok;
}

// ----------------------------------------------------------------------------
// R2-#10, #11, #12: Split-K races, FP32 partial range (V=65504), non-split small weight
// ----------------------------------------------------------------------------
static bool test_r2_10_11_12_fattn_range_and_races(ggml_backend_t cuda, ggml_backend_t cpu) {
    printf("[r2_10_11_12_fattn_range_and_races]\n");
    const int64_t D = 128;
    const float scale = 1.0f / sqrtf(float(D));
    bool ok = true;

    // R2-#10: D=128, T=4, K=2048 with fully masked tiles before visible tiles
    {
        const int64_t T = 4, K = 2048, NH = 4, NKV = 2, NBINS = 64;
        std::vector<float> hQ(D * T * NH), hK(D * K * NKV), hV(D * K * NKV);
        std::vector<float> hM(K * T, -INFINITY), hB(NBINS * NH * T, 0.0f);
        fill_f32(hQ, 3001, 0.25f); fill_f32(hK, 3002, 0.25f); fill_f32(hV, 3003, 0.5f);
        for (int64_t q = 0; q < T; ++q) {
            for (int64_t k = 1500; k < K; ++k) hM[q * K + k] = 0.0f;
        }
        std::vector<int32_t> hIdx(K * T, 0);

        auto run = [&](ggml_backend_t be) {
            ggml_context * ctx = ggml_init({ 32 * 1024 * 1024, nullptr, true });
            ggml_tensor * Q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, T, NH, 1);
            ggml_tensor * Kt = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, K, NKV, 1);
            ggml_tensor * Vt = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, K, NKV, 1);
            ggml_tensor * M  = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, K, T, 1, 1);
            ggml_tensor * B  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, NBINS, NH, T);
            ggml_tensor * Bidx = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, K, T);
            ggml_tensor * fa = ggml_flash_attn_ext(ctx, Q, Kt, Vt, M, scale, 0.0f, 0.0f);
            ggml_flash_attn_ext_set_bias(fa, B, Bidx);
            ggml_set_output(fa);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, fa);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
            set_tensor_f32(Q, hQ); set_tensor_f32(Kt, hK); set_tensor_f32(Vt, hV);
            set_tensor_f32(M, hM); set_tensor_f32(B, hB);
            ggml_backend_tensor_set(Bidx, hIdx.data(), 0, ggml_nbytes(Bidx));
            GGML_ASSERT(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(be);
            auto res = get_tensor_f32(fa);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return res;
        };
        ok &= check_close("r2_10_splitk_masked_tile_vote", run(cuda), run(cpu), 3e-2f, 2e-2f);
    }

    // R2-#12a: Split-K two 1-tile splits (K=32, T=2), Q=K=0, V=65504, 1 key score 0, 15 keys score log(0.50025)
    {
        const int64_t T = 2, K = 32, NH = 4, NKV = 2, NBINS = 2;
        std::vector<float> hQ(D * T * NH, 0.0f), hK(D * K * NKV, 0.0f), hV(D * K * NKV, 65504.0f);
        std::vector<float> hM(K * T, 0.0f), hB(NBINS * NH * T, 0.0f);
        for (int64_t q = 0; q < T; ++q) {
            for (int64_t h = 0; h < NH; ++h) {
                hB[(q * NH + h) * NBINS + 0] = 0.0f;
                hB[(q * NH + h) * NBINS + 1] = logf(0.50025f);
            }
        }
        std::vector<int32_t> hIdx(K * T, 1);
        for (int64_t q = 0; q < T; ++q) {
            hIdx[q * K + 0]  = 0;
            hIdx[q * K + 16] = 0;
        }
        ggml_context * ctx = ggml_init({ 32 * 1024 * 1024, nullptr, true });
        ggml_tensor * Q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, T, NH, 1);
        ggml_tensor * Kt = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, K, NKV, 1);
        ggml_tensor * Vt = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, K, NKV, 1);
        ggml_tensor * M  = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, K, T, 1, 1);
        ggml_tensor * B  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, NBINS, NH, T);
        ggml_tensor * Bidx = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, K, T);
        ggml_tensor * fa = ggml_flash_attn_ext(ctx, Q, Kt, Vt, M, scale, 0.0f, 0.0f);
        ggml_flash_attn_ext_set_bias(fa, B, Bidx);
        ggml_set_output(fa);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, fa);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
        set_tensor_f32(Q, hQ); set_tensor_f32(Kt, hK); set_tensor_f32(Vt, hV);
        set_tensor_f32(M, hM); set_tensor_f32(B, hB);
        ggml_backend_tensor_set(Bidx, hIdx.data(), 0, ggml_nbytes(Bidx));
        GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(cuda);
        auto got = get_tensor_f32(fa);
        std::vector<float> ref(got.size(), 65504.0f);
        ok &= check_close("r2_12a_splitk_v65504_no_inf", got, ref, 100.0f, 2e-3f);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }

    // R2-#12b: Non-split T=16, K=64: 63 keys score=0 V=0, 1 key score=log(1e-6) V=65504 -> ~0.00104 (not 0!)
    {
        const int64_t T = 16, K = 64, NH = 4, NKV = 2, NBINS = 2;
        std::vector<float> hQ(D * T * NH, 0.0f), hK(D * K * NKV, 0.0f), hV(D * K * NKV, 0.0f);
        for (int64_t h = 0; h < NKV; ++h) {
            for (int64_t d = 0; d < D; ++d) {
                hV[(h * K + 63) * D + d] = 65504.0f;
            }
        }
        std::vector<float> hM(K * T, 0.0f), hB(NBINS * NH * T, 0.0f);
        for (int64_t q = 0; q < T; ++q) {
            for (int64_t h = 0; h < NH; ++h) {
                hB[(q * NH + h) * NBINS + 0] = 0.0f;
                hB[(q * NH + h) * NBINS + 1] = logf(1e-6f);
            }
        }
        std::vector<int32_t> hIdx(K * T, 0);
        for (int64_t q = 0; q < T; ++q) hIdx[q * K + 63] = 1;

        ggml_context * ctx = ggml_init({ 32 * 1024 * 1024, nullptr, true });
        ggml_tensor * Q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, T, NH, 1);
        ggml_tensor * Kt = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, K, NKV, 1);
        ggml_tensor * Vt = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, K, NKV, 1);
        ggml_tensor * M  = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, K, T, 1, 1);
        ggml_tensor * B  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, NBINS, NH, T);
        ggml_tensor * Bidx = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, K, T);
        ggml_tensor * fa = ggml_flash_attn_ext(ctx, Q, Kt, Vt, M, scale, 0.0f, 0.0f);
        ggml_flash_attn_ext_set_bias(fa, B, Bidx);
        ggml_set_output(fa);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, fa);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
        set_tensor_f32(Q, hQ); set_tensor_f32(Kt, hK); set_tensor_f32(Vt, hV);
        set_tensor_f32(M, hM); set_tensor_f32(B, hB);
        ggml_backend_tensor_set(Bidx, hIdx.data(), 0, ggml_nbytes(Bidx));
        GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(cuda);
        auto got = get_tensor_f32(fa);
        const float expected = (1e-6f * 65504.0f) / (63.0f + 1e-6f);
        std::vector<float> ref(got.size(), expected);
        ok &= check_close("r2_12b_nonsplit_small_weight_preserved", got, ref, 1.5e-4f, 5e-2f);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    return ok;
}

// ----------------------------------------------------------------------------
// R2-#14, #15, #17, #19, #20: Softcap, RMS->BF16 router, FP16 underflow, NVFP4 offset8, router cancellation
// ----------------------------------------------------------------------------
static bool test_r2_14_15_17_19_20_projections_and_moe(ggml_backend_dev_t gpu_dev, ggml_backend_t cuda, ggml_backend_t cpu) {
    printf("[r2_14_15_17_19_20_projections_and_moe]\n");
    bool ok = true;

    // R2-#14: BF16 W[512, 32768], T=1, weight row [64, -64, 0..], X=[1+2^-9, 1, 0..], unit softcap
    // Fused softcap must match standalone unfused execution under any GGML_CUDA_CUBLAS_COMPUTE_TYPE.
    {
        const int64_t K = 512, N = 32768;
        std::vector<float> hw(K * N, 0.0f), hx(K, 0.0f);
        hw[0] = 64.0f; hw[1] = -64.0f;
        hx[0] = 1.0f + ldexpf(1.0f, -9); hx[1] = 1.0f;
        auto run_sc = [&](bool force_unfused) {
            ggml_context * ctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
            ggml_tensor * w  = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, K, N);
            ggml_tensor * x  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, 1);
            ggml_tensor * mm = ggml_mul_mat(ctx, w, x);
            if (force_unfused) {
                ggml_set_output(mm);
            }
            ggml_tensor * y = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, mm, 1.0f)), 1.0f);
            ggml_set_output(y);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, y);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
            set_tensor_f32(w, hw); set_tensor_f32(x, hx);
            GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(cuda);
            float v0 = get_tensor_f32(y)[0];
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return v0;
        };
        ok &= check_close("r2_14_lm_head_softcap_prec", { run_sc(false) }, { run_sc(true) }, 1e-5f, 1e-5f);
    }

    // R2-#15: RMS_NORM*W [1024, 4] feeding canonical BF16 [1024, 128] router + topk
    {
        const int64_t K = 1024, E = 128, T = 4, U = 4;
        std::vector<float> hx(K * T), hrw(K), hgate(K * E);
        fill_f32(hx, 3501, 0.5f); fill_f32(hrw, 3502, 0.8f); fill_f32(hgate, 3503, 0.3f);

        auto run = [&](ggml_backend_t be, std::vector<int32_t> & out_ids, std::vector<float> & out_wts) {
            ggml_context * ctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
            ggml_tensor * x  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, T);
            ggml_tensor * rw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, K);
            ggml_tensor * wg = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, K, E);
            ggml_tensor * act = ggml_mul(ctx, ggml_rms_norm(ctx, x, 1e-6f), rw);
            ggml_tensor * lg  = ggml_mul_mat(ctx, wg, act);
            ggml_tensor * pr  = ggml_soft_max(ctx, lg);
            ggml_tensor * idx = ggml_argsort(ctx, pr, GGML_SORT_ORDER_DESC);
            ggml_tensor * top = ggml_view_2d(ctx, idx, U, T, idx->nb[1], 0);
            ggml_tensor * wt  = ggml_get_rows(ctx, ggml_reshape_3d(ctx, pr, 1, E, T), top);
            // Copy top into a contiguous output without setting GGML_TENSOR_FLAG_OUTPUT on view_src (idx),
            // so the router+topk-moe fusion matcher actually sees the canonical model subgraph!
            ggml_tensor * top_out = ggml_cont(ctx, top);
            ggml_set_output(wt); ggml_set_output(top_out);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, wt);
            ggml_build_forward_expand(gf, top_out);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
            set_tensor_f32(x, hx); set_tensor_f32(rw, hrw); set_tensor_f32(wg, hgate);
            set_tensor_f32(act, std::vector<float>(K * T, 1000.0f)); // poison F32 slot to catch reading unwritten skipped F32!
            GGML_ASSERT(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(be);
            out_ids.resize(U * T);
            ggml_backend_tensor_get(top_out, out_ids.data(), 0, U * T * sizeof(int32_t));
            out_wts = get_tensor_f32(wt);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
        };
        std::vector<int32_t> g_ids, c_ids;
        std::vector<float> g_wts, c_wts;
        run(cuda, g_ids, g_wts);
        run(cpu,  c_ids, c_wts);
        ok &= check_close("r2_15_rms_bf16_router_weights", g_wts, c_wts, 1e-2f, 2e-2f);
        if (g_ids != c_ids) {
            fprintf(stderr, "FAIL [r2_15_rms_bf16_router_ids]: top-k expert IDs mismatch\n");
            ok = false;
        } else {
            printf("  PASS [r2_15_rms_bf16_router_ids]\n");
        }
    }

    // R2-#17: loop_ctrl prefill with immutable w_down coefficient = 2^-25 (FP16 underflow)
    // Use cur != msg and wf != wg so f*cur and g*msg cannot cancel if FP16 packing zeroes w_down.
    {
        const int64_t N = 128, R = 64, T = 16;
        std::vector<float> h_cur(N * T, 1.0f), h_msg(N * T, 2.5f);
        std::vector<float> h_wd(2 * N * R, 0.0f), h_wf(R * N, 0.0f), h_wg(R * N, 0.0f);
        h_wd[0] = ldexpf(1.0f, -25); // underflows to 0 in FP16!
        h_wf[0] = ldexpf(1.0f,  25); // amplifies back to O(1) on f only!
        h_wg[0] = 0.0f;

        auto run = [&](ggml_backend_t be, bool w_usage) {
            ggml_context * wctx = ggml_init({ 4 * 1024 * 1024, nullptr, true });
            ggml_tensor * wd = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, 2 * N, R);
            ggml_tensor * wf = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, R, N);
            ggml_tensor * wg = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, R, N);
            ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, be);
            if (w_usage) ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            set_tensor_f32(wd, h_wd); set_tensor_f32(wf, h_wf); set_tensor_f32(wg, h_wg);

            ggml_context * ctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
            ggml_tensor * cur = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N, T);
            ggml_tensor * msg = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N, T);
            ggml_tensor * cc  = ggml_concat(ctx, ggml_reshape_3d(ctx, cur, N, 1, T), ggml_reshape_3d(ctx, msg, N, 1, T), 1);
            ggml_tensor * down = ggml_mul_mat(ctx, wd, ggml_reshape_2d(ctx, ggml_rms_norm(ctx, cc, 1e-6f), 2 * N, T));
            ggml_tensor * f   = ggml_tanh(ctx, ggml_mul_mat(ctx, wf, down));
            ggml_tensor * g   = ggml_tanh(ctx, ggml_mul_mat(ctx, wg, down));
            ggml_tensor * dst = ggml_add(ctx, ggml_sub(ctx, cur, ggml_mul(ctx, f, cur)), ggml_mul(ctx, g, msg));
            ggml_set_output(dst);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, dst);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
            set_tensor_f32(cur, h_cur); set_tensor_f32(msg, h_msg);
            GGML_ASSERT(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(be);
            auto out = get_tensor_f32(dst);
            ggml_backend_buffer_free(buf); ggml_free(ctx);
            ggml_backend_buffer_free(wbuf); ggml_free(wctx);
            return out;
        };
        ggml_backend_t cuda2 = ggml_backend_dev_init(gpu_dev, nullptr);
        ok &= check_close("r2_17_loop_ctrl_fp16_underflow", run(cuda2, true), run(cpu, false), 1e-3f, 1e-3f);
        ggml_backend_free(cuda2);
    }

    // R2-#19: T=4, U=2, E=32, K=N=256 NVFP4 full pipeline with down_w offset by 1 block (72B = 8 mod 16)
    {
        const int64_t K = 256, N = 256, U = 2, E = 32, T = 4;
        std::vector<float> hw_gu(K * (2 * N) * E), hw_dn(N * K * E), hx(K * T);
        fill_f32(hw_gu, 3901, 0.3f); fill_f32(hw_dn, 3902, 0.3f); fill_f32(hx, 3903, 0.4f);
        std::vector<int32_t> hids(U * T);
        for (int64_t t = 0; t < T; ++t) {
            for (int64_t u = 0; u < U; ++u) hids[t * U + u] = int32_t((t * 5 + u * 7) % E);
        }
        auto run = [&](bool shift_dn_8mod16) {
            ggml_context * ctx = ggml_init({ 64 * 1024 * 1024, nullptr, true });
            ggml_tensor * w_gu = ggml_new_tensor_3d(ctx, GGML_TYPE_NVFP4, K, 2 * N, E);
            ggml_tensor * w_dn_raw = ggml_new_tensor_1d(ctx, GGML_TYPE_NVFP4, N * K * E + 128); // +2 NVFP4 blocks (128 elems = 72B = 8 mod 16!)
            // 1 NVFP4 block is 64 elements = 36 bytes (4 mod 16); 2 blocks = 128 elements = 72 bytes (8 mod 16)
            const size_t blk_bytes = ggml_type_size(GGML_TYPE_NVFP4);
            const size_t dn_off = shift_dn_8mod16 ? (2 * blk_bytes) : 0; // 72 bytes = 8 mod 16!
            ggml_tensor * w_dn = shift_dn_8mod16
                ? ggml_view_3d(ctx, w_dn_raw, N, K, E, (N / 64) * blk_bytes, (N / 64) * K * blk_bytes, dn_off)
                : ggml_new_tensor_3d(ctx, GGML_TYPE_NVFP4, N, K, E);
            ggml_tensor * x    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, T);
            ggml_tensor * ids  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, U, T);
            ggml_tensor * gu   = ggml_mul_mat_id(ctx, w_gu, x, ids);
            ggml_tensor * act  = build_situ(ctx, gu);
            ggml_tensor * dn   = ggml_mul_mat_id(ctx, w_dn, act, ids);
            ggml_set_output(dn);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, dn);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
            set_tensor_f32(w_gu, hw_gu);
            if (shift_dn_8mod16) {
                std::vector<uint8_t> qdn(ggml_nbytes(w_dn));
                ggml_quantize_chunk(GGML_TYPE_NVFP4, hw_dn.data(), qdn.data(), 0, K * E, N, nullptr);
                ggml_backend_tensor_set(w_dn_raw, qdn.data(), dn_off, qdn.size());
            } else {
                set_tensor_f32(w_dn, hw_dn);
            }
            set_tensor_f32(x, hx);
            ggml_backend_tensor_set(ids, hids.data(), 0, ggml_nbytes(ids));
            GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(cuda);
            auto out = get_tensor_f32(dn);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return out;
        };
        ok &= check_close("r2_19_nvfp4_down_offset8mod16", run(true), run(false), 1e-3f, 1e-3f);
    }

    // R2-#20: Exact-BF16 router cache preserving F32 4-elem-per-lane catastrophic cancellation tie-break
    {
        const int64_t K = 256, E = 128, T = 5, U = 2;
        std::vector<float> hx(K * T, 0.0f), hw(K * E, 0.0f);
        for (int64_t t = 0; t < T; ++t) {
            hx[t * K + 0] = 1.0f;
            hx[t * K + 4] = ldexpf(1.0f, 30);
            hx[t * K + 5] = -ldexpf(1.0f, 30);
        }
        hw[0 * K + 0] = 1.0f; hw[0 * K + 4] = 1.0f; hw[0 * K + 5] = 1.0f; // expert 0: score = 1.0 in 4-elem lanes
        hw[1 * K + 0] = 0.5f;                                              // expert 1: score = 0.5

        ggml_backend_t cuda2 = ggml_backend_dev_init(gpu_dev, nullptr);
        ggml_context * wctx = ggml_init({ 4 * 1024 * 1024, nullptr, true });
        ggml_tensor * wg = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, K, E);
        ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, cuda2);
        ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        set_tensor_f32(wg, hw);

        ggml_context * ctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
        ggml_tensor * x   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, T);
        ggml_tensor * lg  = ggml_mul_mat(ctx, wg, x);
        ggml_tensor * pr  = ggml_soft_max(ctx, lg);
        ggml_tensor * idx = ggml_argsort(ctx, pr, GGML_SORT_ORDER_DESC);
        ggml_tensor * top = ggml_view_2d(ctx, idx, U, T, idx->nb[1], 0);
        ggml_tensor * wt  = ggml_get_rows(ctx, ggml_reshape_3d(ctx, pr, 1, E, T), top);
        // Copy top into a contiguous output without setting GGML_TENSOR_FLAG_OUTPUT on view_src (idx),
        // so the fused router+topk-moe matcher triggers!
        ggml_tensor * top_out = ggml_cont(ctx, top);
        ggml_set_output(wt); ggml_set_output(top_out);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, wt);
        ggml_build_forward_expand(gf, top_out);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda2);
        set_tensor_f32(x, hx);
        // Run twice so second run hits cached exact-BF16 router weight!
        for (int r = 0; r < 2; ++r) {
            GGML_ASSERT(ggml_backend_graph_compute(cuda2, gf) == GGML_STATUS_SUCCESS);
        }
        ggml_backend_synchronize(cuda2);
        bool win_ok = true;
        std::vector<int32_t> htop(U * T);
        ggml_backend_tensor_get(top_out, htop.data(), 0, U * T * sizeof(int32_t));
        for (int64_t t = 0; t < T; ++t) {
            const int32_t top0 = htop[t * U];
            if (top0 != 0) {
                fprintf(stderr, "FAIL [r2_20_router_bf16_cancellation]: t=%lld top0=%d (expected 0)\n", (long long) t, top0);
                win_ok = false;
                break;
            }
        }
        if (win_ok) printf("  PASS [r2_20_router_bf16_cancellation]\n");
        ok &= win_ok;
        ggml_backend_buffer_free(buf); ggml_free(ctx);
        ggml_backend_buffer_free(wbuf); ggml_free(wctx);
        ggml_backend_free(cuda2);
    }

    return ok;
}

// ----------------------------------------------------------------------------
// R3-#3, #11, #12, #13, #14: Retained BF16 grouped MMVF, T=2 softcap, thin grouped F32, T=1 router, 1e-7 weight
// ----------------------------------------------------------------------------
static bool test_r3_regressions(ggml_backend_dev_t gpu_dev, ggml_backend_t cuda, ggml_backend_t cpu) {
    printf("[r3_regressions]\n");
    bool ok = true;

    // R3-#3: RMS_NORM*W [1024,4] feeding two consecutive immutable BF16 [1024,64] projections (M_total=128 < 256)
    {
        const int64_t K = 1024, M = 64, T = 4;
        std::vector<float> hx(K * T), hrw(K), hw0(K * M), hw1(K * M);
        fill_f32(hx, 4301, 0.5f); fill_f32(hrw, 4302, 0.8f);
        fill_f32(hw0, 4303, 0.3f); fill_f32(hw1, 4304, 0.3f);

        auto run = [&](ggml_backend_t be, bool w_usage) {
            ggml_context * wctx = ggml_init({ 4 * 1024 * 1024, nullptr, true });
            ggml_tensor * w0 = ggml_new_tensor_2d(wctx, GGML_TYPE_BF16, K, M);
            ggml_tensor * w1 = ggml_new_tensor_2d(wctx, GGML_TYPE_BF16, K, M);
            ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, be);
            if (w_usage) ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            set_tensor_f32(w0, hw0); set_tensor_f32(w1, hw1);

            ggml_context * ctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
            ggml_tensor * x   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, T);
            ggml_tensor * rw  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, K);
            ggml_tensor * act = ggml_mul(ctx, ggml_rms_norm(ctx, x, 1e-6f), rw);
            ggml_tensor * y0  = ggml_mul_mat(ctx, w0, act);
            ggml_tensor * y1  = ggml_mul_mat(ctx, w1, act);
            ggml_tensor * out = ggml_add(ctx, y0, y1);
            ggml_set_output(out);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, out);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
            set_tensor_f32(x, hx); set_tensor_f32(rw, hrw);
            set_tensor_f32(act, std::vector<float>(K * T, 1000.0f)); // poison F32 slot!
            GGML_ASSERT(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(be);
            auto res = get_tensor_f32(out);
            ggml_backend_buffer_free(buf); ggml_free(ctx);
            ggml_backend_buffer_free(wbuf); ggml_free(wctx);
            return res;
        };
        ggml_backend_t cuda2 = ggml_backend_dev_init(gpu_dev, nullptr);
        ok &= check_close("r3_03_grouped_bf16_retained_mmvf", run(cuda2, true), run(cpu, false), 5e-2f, 2e-2f);
        ggml_backend_free(cuda2);
    }

    // R3-#11: T=2, K=512, M=32768 BF16 LM-head softcap must match standalone unfused execution
    {
        const int64_t K = 512, N = 32768, T = 2;
        std::vector<float> hw(K * N, 0.0f), hx(K * T, 0.0f);
        hw[0] = 64.0f; hw[1] = -64.0f;
        for (int64_t t = 0; t < T; ++t) {
            hx[t * K + 0] = 1.0f + ldexpf(1.0f, -9);
            hx[t * K + 1] = 1.0f;
        }
        auto run_sc2 = [&](bool force_unfused) {
            ggml_context * ctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
            ggml_tensor * w  = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, K, N);
            ggml_tensor * x  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, T);
            ggml_tensor * mm = ggml_mul_mat(ctx, w, x);
            if (force_unfused) {
                ggml_set_output(mm);
            }
            ggml_tensor * y = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, mm, 1.0f)), 1.0f);
            ggml_set_output(y);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, y);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
            set_tensor_f32(w, hw); set_tensor_f32(x, hx);
            GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(cuda);
            auto got = get_tensor_f32(y);
            std::vector<float> out = { got[0], got[N] };
            ggml_backend_buffer_free(buf); ggml_free(ctx);
            return out;
        };
        ok &= check_close("r3_11_lm_head_softcap_t2", run_sc2(false), run_sc2(true), 1e-5f, 1e-5f);
    }

    // R3-#12: Four immutable BF16 [256,64] projections sharing F32 [256,2] must preserve F32 operand precision
    {
        const int64_t K = 256, M = 64, T = 2;
        std::vector<float> hw(K * M, 0.0f), hx(K * T, 0.0f);
        hw[0] = 1.0f; hw[1] = -1.0f;
        for (int64_t t = 0; t < T; ++t) {
            hx[t * K + 0] = 1.0f + ldexpf(1.0f, -9);
            hx[t * K + 1] = 1.0f;
        }
        ggml_backend_t cuda2 = ggml_backend_dev_init(gpu_dev, nullptr);
        ggml_context * wctx = ggml_init({ 4 * 1024 * 1024, nullptr, true });
        ggml_tensor * ws[4];
        for (int k = 0; k < 4; ++k) ws[k] = ggml_new_tensor_2d(wctx, GGML_TYPE_BF16, K, M);
        ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, cuda2);
        ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        for (int k = 0; k < 4; ++k) set_tensor_f32(ws[k], hw);

        ggml_context * ctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, T);
        ggml_tensor * ys[4];
        for (int k = 0; k < 4; ++k) {
            ys[k] = ggml_mul_mat(ctx, ws[k], x);
            ggml_set_output(ys[k]);
        }
        ggml_cgraph * gf = ggml_new_graph(ctx);
        for (int k = 0; k < 4; ++k) ggml_build_forward_expand(gf, ys[k]);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda2);
        set_tensor_f32(x, hx);
        GGML_ASSERT(ggml_backend_graph_compute(cuda2, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(cuda2);
        auto g0 = get_tensor_f32(ys[0]);
        const float expected = ldexpf(1.0f, -9);
        if (fabsf(g0[0] - expected) > 1e-6f) {
            fprintf(stderr, "FAIL [r3_12_grouped_thin_f32_prec]: g0[0]=%g (expected %g)\n", g0[0], expected);
            ok = false;
        } else {
            printf("  PASS [r3_12_grouped_thin_f32_prec]\n");
        }
        ggml_backend_buffer_free(buf); ggml_free(ctx);
        ggml_backend_buffer_free(wbuf); ggml_free(wctx);
        ggml_backend_free(cuda2);
    }

    // R3-#13: Exact-BF16 router at T=1 must preserve F32 4-elem-per-lane cancellation order
    {
        const int64_t K = 256, E = 128, T = 1, U = 2;
        std::vector<float> hx(K * T, 0.0f), hw(K * E, 0.0f);
        hx[0] = 1.0f; hx[4] = ldexpf(1.0f, 30); hx[5] = -ldexpf(1.0f, 30);
        hw[0 * K + 0] = 1.0f; hw[0 * K + 4] = 1.0f; hw[0 * K + 5] = 1.0f;
        hw[1 * K + 0] = 0.5f;

        ggml_backend_t cuda2 = ggml_backend_dev_init(gpu_dev, nullptr);
        ggml_context * wctx = ggml_init({ 4 * 1024 * 1024, nullptr, true });
        ggml_tensor * wg = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, K, E);
        ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, cuda2);
        ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        set_tensor_f32(wg, hw);

        ggml_context * ctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
        ggml_tensor * x   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, T);
        ggml_tensor * lg  = ggml_mul_mat(ctx, wg, x);
        ggml_tensor * pr  = ggml_soft_max(ctx, lg);
        ggml_tensor * idx = ggml_argsort(ctx, pr, GGML_SORT_ORDER_DESC);
        ggml_tensor * top = ggml_view_2d(ctx, idx, U, T, idx->nb[1], 0);
        ggml_tensor * wt  = ggml_get_rows(ctx, ggml_reshape_3d(ctx, pr, 1, E, T), top);
        ggml_tensor * top_out = ggml_cont(ctx, top);
        ggml_set_output(wt); ggml_set_output(top_out);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, wt);
        ggml_build_forward_expand(gf, top_out);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda2);
        set_tensor_f32(x, hx);
        for (int r = 0; r < 2; ++r) {
            GGML_ASSERT(ggml_backend_graph_compute(cuda2, gf) == GGML_STATUS_SUCCESS);
        }
        ggml_backend_synchronize(cuda2);
        int32_t top0 = -1;
        ggml_backend_tensor_get(top_out, &top0, 0, sizeof(int32_t));
        if (top0 != 0) {
            fprintf(stderr, "FAIL [r3_13_router_t1_cancellation]: top0=%d (expected 0)\n", top0);
            ok = false;
        } else {
            printf("  PASS [r3_13_router_t1_cancellation]\n");
        }
        ggml_backend_buffer_free(buf); ggml_free(ctx);
        ggml_backend_buffer_free(wbuf); ggml_free(wctx);
        ggml_backend_free(cuda2);
    }

    // R3-#14: Non-split D=128, T=16, K=64: 1 key score 0 V=0, 63 keys score log(1e-7) V=65504 -> ~0.413 (not 0!)
    {
        const int64_t D = 128, T = 16, K = 64, NH = 4, NKV = 2, NBINS = 2;
        const float scale = 1.0f / sqrtf(float(D));
        std::vector<float> hQ(D * T * NH, 0.0f), hK(D * K * NKV, 0.0f), hV(D * K * NKV, 65504.0f);
        for (int64_t h = 0; h < NKV; ++h) {
            for (int64_t d = 0; d < D; ++d) hV[(h * K + 0) * D + d] = 0.0f;
        }
        std::vector<float> hM(K * T, 0.0f), hB(NBINS * NH * T, 0.0f);
        for (int64_t q = 0; q < T; ++q) {
            for (int64_t h = 0; h < NH; ++h) {
                hB[(q * NH + h) * NBINS + 0] = 0.0f;
                hB[(q * NH + h) * NBINS + 1] = logf(1e-7f);
            }
        }
        std::vector<int32_t> hIdx(K * T, 1);
        for (int64_t q = 0; q < T; ++q) hIdx[q * K + 0] = 0;

        ggml_context * ctx = ggml_init({ 32 * 1024 * 1024, nullptr, true });
        ggml_tensor * Q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, T, NH, 1);
        ggml_tensor * Kt = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, K, NKV, 1);
        ggml_tensor * Vt = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, K, NKV, 1);
        ggml_tensor * M  = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, K, T, 1, 1);
        ggml_tensor * B  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, NBINS, NH, T);
        ggml_tensor * Bidx = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, K, T);
        ggml_tensor * fa = ggml_flash_attn_ext(ctx, Q, Kt, Vt, M, scale, 0.0f, 0.0f);
        ggml_flash_attn_ext_set_bias(fa, B, Bidx);
        ggml_set_output(fa);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, fa);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
        set_tensor_f32(Q, hQ); set_tensor_f32(Kt, hK); set_tensor_f32(Vt, hV);
        set_tensor_f32(M, hM); set_tensor_f32(B, hB);
        ggml_backend_tensor_set(Bidx, hIdx.data(), 0, ggml_nbytes(Bidx));
        GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(cuda);
        auto got = get_tensor_f32(fa);
        const float expected = (63.0f * 1e-7f * 65504.0f) / (1.0f + 63.0f * 1e-7f);
        std::vector<float> ref(got.size(), expected);
        // FP16 subnormal granularity at 1e-7 (~5.96e-8) rounds 1e-7 to 2 * 2^-24 (~1.19e-7), so allow 25% rel tol while rejecting 0!
        ok &= check_close("r3_14_nonsplit_1e7_weight", got, ref, 0.12f, 0.25f);
        ggml_backend_buffer_free(buf); ggml_free(ctx);
    }

    return ok;
}

// ----------------------------------------------------------------------------
// R4-#6, #9, #10, #11, #12: Long-prefix sink rescale, retained BF16 ADD bias,
// async 2D weight epoch invalidation, M=16384 T=2 softcap, mixed large/thin BF16
// ----------------------------------------------------------------------------
static bool test_r4_regressions(ggml_backend_dev_t gpu_dev, ggml_backend_t cuda, ggml_backend_t cpu) {
    printf("[r4_regressions]\n");
    bool ok = true;

    // R4-#6: Non-split D=128, T=16, K=4096 unmasked keys with logits=-21, V=65504, zero sink -> ~0.2034
    {
        const int64_t D = 128, T = 16, K = 4096, NH = 4, NKV = 2, NBINS = 1;
        const float scale = 1.0f / sqrtf(float(D));
        std::vector<float> hQ(D * T * NH, 0.0f), hK(D * K * NKV, 0.0f), hV(D * K * NKV, 65504.0f);
        std::vector<float> hM(K * T, 0.0f), hB(NBINS * NH * T, -21.0f), hS(NH, 0.0f);
        std::vector<int32_t> hIdx(K * T, 0);

        ggml_context * ctx = ggml_init({ 32 * 1024 * 1024, nullptr, true });
        ggml_tensor * Q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, T, NH, 1);
        ggml_tensor * Kt = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, K, NKV, 1);
        ggml_tensor * Vt = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, K, NKV, 1);
        ggml_tensor * M  = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, K, T, 1, 1);
        ggml_tensor * S  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, NH);
        ggml_tensor * B  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, NBINS, NH, T);
        ggml_tensor * Bidx = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, K, T);
        ggml_tensor * fa = ggml_flash_attn_ext(ctx, Q, Kt, Vt, M, scale, 0.0f, 0.0f);
        ggml_flash_attn_ext_set_sinks(fa, S);
        ggml_flash_attn_ext_set_bias(fa, B, Bidx);
        ggml_set_output(fa);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, fa);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
        set_tensor_f32(Q, hQ); set_tensor_f32(Kt, hK); set_tensor_f32(Vt, hV);
        set_tensor_f32(M, hM); set_tensor_f32(S, hS); set_tensor_f32(B, hB);
        ggml_backend_tensor_set(Bidx, hIdx.data(), 0, ggml_nbytes(Bidx));
        GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(cuda);
        auto got = get_tensor_f32(fa);
        const float mass = 4096.0f * expf(-21.0f);
        const float expected = (mass / (mass + 1.0f)) * 65504.0f;
        std::vector<float> ref(got.size(), expected);
        ok &= check_close("r4_06_nonsplit_sink_long_prefix", got, ref, 1e-2f, 5e-2f);
        ggml_backend_buffer_free(buf); ggml_free(ctx);
    }

    // R4-#9: Single-token SiLU(a)*b width 17408 feeding BF16 projection + same-shape ADD bias
    {
        const int64_t K = 17408, M = 64, T = 1;
        std::vector<float> ha(K * T), hb(K * T), hw(K * M), hbias(M * T);
        fill_f32(ha, 4901, 0.5f); fill_f32(hb, 4902, 0.5f);
        fill_f32(hw, 4903, 0.1f); fill_f32(hbias, 4904, 0.2f);

        auto run = [&](ggml_backend_t be) {
            ggml_context * ctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
            ggml_tensor * a    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, T);
            ggml_tensor * b    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, T);
            ggml_tensor * w    = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, K, M);
            ggml_tensor * bias = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, M, T);
            ggml_tensor * act  = ggml_mul(ctx, ggml_silu(ctx, a), b);
            ggml_tensor * mm   = ggml_mul_mat(ctx, w, act);
            ggml_tensor * out  = ggml_add(ctx, mm, bias);
            ggml_set_output(out);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, out);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
            set_tensor_f32(a, ha); set_tensor_f32(b, hb); set_tensor_f32(w, hw); set_tensor_f32(bias, hbias);
            set_tensor_f32(act, std::vector<float>(K * T, 1000.0f)); // poison F32 slot!
            GGML_ASSERT(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(be);
            auto res = get_tensor_f32(out);
            ggml_backend_buffer_free(buf); ggml_free(ctx);
            return res;
        };
        ok &= check_close("r4_09_silu_mul_bf16_add_bias", run(cuda), run(cpu), 0.25f, 3e-2f);
    }

    // R4-#10: Async 2D WEIGHTS update must invalidate exact-BF16 router pack
    {
        const int64_t K = 256, E = 128, T = 1, U = 2;
        std::vector<float> hx(K * T, 0.0f), hw(K * E, 0.0f);
        hx[0] = 1.0f;
        hw[0 * K + 0] = 2.0f; // initially expert 0 wins
        hw[1 * K + 0] = 1.0f;

        ggml_backend_t cuda2 = ggml_backend_dev_init(gpu_dev, nullptr);
        ggml_context * wctx = ggml_init({ 4 * 1024 * 1024, nullptr, true });
        ggml_tensor * wg = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, K, E);
        ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, cuda2);
        ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        set_tensor_f32(wg, hw);

        ggml_context * ctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
        ggml_tensor * x   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, T);
        ggml_tensor * lg  = ggml_mul_mat(ctx, wg, x);
        ggml_tensor * pr  = ggml_soft_max(ctx, lg);
        ggml_tensor * idx = ggml_argsort(ctx, pr, GGML_SORT_ORDER_DESC);
        ggml_tensor * top = ggml_view_2d(ctx, idx, U, T, idx->nb[1], 0);
        ggml_tensor * wt  = ggml_get_rows(ctx, ggml_reshape_3d(ctx, pr, 1, E, T), top);
        ggml_tensor * top_out = ggml_cont(ctx, top);
        ggml_set_output(wt); ggml_set_output(top_out);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, wt);
        ggml_build_forward_expand(gf, top_out);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda2);
        set_tensor_f32(x, hx);
        // Warm exact-BF16 router pack
        for (int r = 0; r < 2; ++r) {
            GGML_ASSERT(ggml_backend_graph_compute(cuda2, gf) == GGML_STATUS_SUCCESS);
        }
        ggml_backend_synchronize(cuda2);
        int32_t top0_before = -1;
        ggml_backend_tensor_get(top_out, &top0_before, 0, sizeof(int32_t));

        // Update rows 0 and 1 via ggml_backend_tensor_set_2d_async so expert 1 wins!
        std::vector<float> patch(2 * K, 0.0f);
        patch[0 * K + 0] = 0.5f;
        patch[1 * K + 0] = 3.0f;
        ggml_backend_tensor_set_2d_async(cuda2, wg, patch.data(), 0, size_t(K) * sizeof(float), 2, wg->nb[1], size_t(K) * sizeof(float));
        ggml_backend_synchronize(cuda2);
        GGML_ASSERT(ggml_backend_graph_compute(cuda2, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(cuda2);
        int32_t top0_after = -1;
        ggml_backend_tensor_get(top_out, &top0_after, 0, sizeof(int32_t));
        if (top0_before != 0 || top0_after != 1) {
            fprintf(stderr, "FAIL [r4_10_async_2d_weight_epoch]: before=%d after=%d (expected 0, 1)\n", top0_before, top0_after);
            ok = false;
        } else {
            printf("  PASS [r4_10_async_2d_weight_epoch]\n");
        }
        ggml_backend_buffer_free(buf); ggml_free(ctx);
        ggml_backend_buffer_free(wbuf); ggml_free(wctx);
        ggml_backend_free(cuda2);
    }

    // R4-#11: Blackwell BF16 W[1024, 16384], X[1024, 2] softcap matches standalone BF16 MMA (0.0)
    {
        const int64_t K = 1024, N = 16384, T = 2;
        std::vector<float> hw(K * N, 0.0f), hx(K * T, 0.0f);
        hw[0] = 64.0f; hw[1] = -64.0f;
        for (int64_t t = 0; t < T; ++t) {
            hx[t * K + 0] = 1.0f + ldexpf(1.0f, -9);
            hx[t * K + 1] = 1.0f;
        }
        ggml_context * ctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
        ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, K, N);
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, T);
        ggml_tensor * y = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, ggml_mul_mat(ctx, w, x), 1.0f)), 1.0f);
        ggml_set_output(y);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, y);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
        set_tensor_f32(w, hw); set_tensor_f32(x, hx);
        GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(cuda);
        auto got = get_tensor_f32(y);
        if (fabsf(got[0]) > 1e-6f || fabsf(got[N]) > 1e-6f) {
            fprintf(stderr, "FAIL [r4_11_lm_head_softcap_m16384_t2]: got[0]=%g got[N]=%g (expected 0.0)\n", got[0], got[N]);
            ok = false;
        } else {
            printf("  PASS [r4_11_lm_head_softcap_m16384_t2]\n");
        }
        ggml_backend_buffer_free(buf); ggml_free(ctx);
    }

    // R4-#12: Mixed large/thin consecutive immutable BF16 projections M=[256, 64] on Blackwell
    {
        const int64_t K = 256, M0 = 256, M1 = 64, T = 2;
        std::vector<float> hw0(K * M0, 0.0f), hw1(K * M1, 0.0f), hx(K * T, 0.0f);
        hw0[0] = 1.0f; hw0[1] = -1.0f;
        hw1[0] = 1.0f; hw1[1] = -1.0f;
        for (int64_t t = 0; t < T; ++t) {
            hx[t * K + 0] = 1.0f + ldexpf(1.0f, -9);
            hx[t * K + 1] = 1.0f;
        }
        ggml_backend_t cuda2 = ggml_backend_dev_init(gpu_dev, nullptr);
        ggml_context * wctx = ggml_init({ 4 * 1024 * 1024, nullptr, true });
        ggml_tensor * w0 = ggml_new_tensor_2d(wctx, GGML_TYPE_BF16, K, M0);
        ggml_tensor * w1 = ggml_new_tensor_2d(wctx, GGML_TYPE_BF16, K, M1);
        ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, cuda2);
        ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        set_tensor_f32(w0, hw0); set_tensor_f32(w1, hw1);

        ggml_context * ctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
        ggml_tensor * x  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, T);
        ggml_tensor * y0 = ggml_mul_mat(ctx, w0, x);
        ggml_tensor * y1 = ggml_mul_mat(ctx, w1, x);
        ggml_set_output(y0); ggml_set_output(y1);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, y0);
        ggml_build_forward_expand(gf, y1);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda2);
        set_tensor_f32(x, hx);
        GGML_ASSERT(ggml_backend_graph_compute(cuda2, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(cuda2);
        auto g0 = get_tensor_f32(y0);
        auto g1 = get_tensor_f32(y1);
        const float exp1 = ldexpf(1.0f, -9);
        if (fabsf(g0[0]) > 1e-6f || fabsf(g1[0] - exp1) > 1e-6f) {
            fprintf(stderr, "FAIL [r4_12_mixed_large_thin_bf16]: g0[0]=%g (exp 0) g1[0]=%g (exp %g)\n", g0[0], g1[0], exp1);
            ok = false;
        } else {
            printf("  PASS [r4_12_mixed_large_thin_bf16]\n");
        }
        ggml_backend_buffer_free(buf); ggml_free(ctx);
        ggml_backend_buffer_free(wbuf); ggml_free(wctx);
        ggml_backend_free(cuda2);
    }

    // R4-#13 (live -np 4 bug): Unreduced NVFP4 MoE prefill at J==32 for BOTH TMA (K_dn%256==0)
    // and cp.async (K_dn%256==128) paths. Previously mul_mat_nvfp4_{tma,async}_sparse<32,false,false>
    // called ggml_cuda_mmq_write_back_mma (rows_per_warp=16 for J=32) instead of ntx=2 (rows_per_warp=32).
    for (int64_t N : { int64_t(256), int64_t(384) }) {
        const int64_t K = 256, U = 8, E = 32, T = 32; // T>8 && ceil(T*U/E)=8<=20 => J==32
        std::vector<float> hw_gu(K * (2 * N) * E), hw_dn(N * K * E), hx(K * 1 * T);
        fill_f32(hw_gu, 4131 + int(N), 0.25f);
        fill_f32(hw_dn, 4132 + int(N), 0.25f);
        fill_f32(hx,    4133 + int(N), 0.35f);

        std::vector<int32_t> hids(U * T);
        for (int64_t t = 0; t < T; ++t) {
            for (int64_t u = 0; u < U; ++u) {
                hids[t * U + u] = int32_t((t * 5 + u * 3) % E);
            }
        }

        auto run_nvfp4_moe = [&](ggml_backend_t bk, bool force_unfused) {
            ggml_context * ctx = ggml_init({ 64 * 1024 * 1024, nullptr, true });
            ggml_tensor * w_gu = ggml_new_tensor_3d(ctx, GGML_TYPE_NVFP4, K, 2 * N, E);
            ggml_tensor * w_dn = ggml_new_tensor_3d(ctx, GGML_TYPE_NVFP4, N, K, E);
            ggml_tensor * ids  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, U, T);
            ggml_tensor * x    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, T);
            ggml_tensor * gu   = ggml_mul_mat_id(ctx, w_gu, x, ids);
            ggml_tensor * act  = build_situ(ctx, gu);
            if (force_unfused) {
                ggml_set_output(act); // blocks ggml_cuda_try_fuse_gate_up_situ
            }
            ggml_tensor * dn   = ggml_mul_mat_id(ctx, w_dn, act, ids);
            ggml_set_output(dn);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, dn);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, bk);
            set_tensor_f32(w_gu, hw_gu);
            set_tensor_f32(w_dn, hw_dn);
            ggml_backend_tensor_set(ids, hids.data(), 0, ggml_nbytes(ids));
            set_tensor_f32(x, hx);
            GGML_ASSERT(ggml_backend_graph_compute(bk, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(bk);
            auto out = get_tensor_f32(dn);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return out;
        };

        auto got_fused   = run_nvfp4_moe(cuda, false);
        auto got_unfused = run_nvfp4_moe(cuda, true);
        char label[96];
        snprintf(label, sizeof(label), "r4_13_nvfp4_unreduced_j32_%s", (N % 256 == 0) ? "tma" : "async");
        // Compact BF16 intermediate adds ~1e-2 BF16 rounding vs F32 unfused; scrambled J=32 writeback gives >1.0 errors.
        ok &= check_close(label, got_fused, got_unfused, 5e-2f, 5e-2f);
    }

    // R4-#14: Non-contiguous 1D bias view in MUL_MAT + ADD (DSpark ctx_s pattern) must NOT be fused into mmvf/mmvq
    {
        const int64_t K = 256, M = 128, S = 4;
        std::vector<float> hw(K * M), hx(K), hb2d(S * M);
        fill_f32(hw, 4141, 0.3f);
        fill_f32(hx, 4142, 0.5f);
        fill_f32(hb2d, 4143, 2.0f);

        auto run_strided_bias = [&](ggml_backend_t bk) {
            ggml_context * ctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
            ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, K, M);
            ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, 1);
            ggml_tensor * b2d = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S, M);
            ggml_tensor * b_col = ggml_view_2d(ctx, b2d, 1, M, b2d->nb[1], sizeof(float)); // column 1 of [S, M]
            ggml_tensor * b_row = ggml_transpose(ctx, b_col); // shape [M, 1], nb[0] = S*sizeof(float) (non-contiguous!)
            ggml_tensor * mm = ggml_mul_mat(ctx, w, x);
            ggml_tensor * out = ggml_add(ctx, mm, b_row);
            ggml_set_output(out);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, out);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, bk);
            set_tensor_f32(w, hw);
            set_tensor_f32(x, hx);
            set_tensor_f32(b2d, hb2d);
            GGML_ASSERT(ggml_backend_graph_compute(bk, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(bk);
            auto res = get_tensor_f32(out);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return res;
        };

        auto got = run_strided_bias(cuda);
        auto ref = run_strided_bias(cpu);
        ok &= check_close("r4_14_strided_bias_mul_mat_add", got, ref, 1e-2f, 1e-2f);
    }

    return ok;
}

static void set_env_var(const char * name, const char * val) {
#ifdef _WIN32
    _putenv_s(name, val ? val : "");
#else
    if (val) {
        setenv(name, val, 1);
    } else {
        unsetenv(name);
    }
#endif
}

// ----------------------------------------------------------------------------
// R5/R6 regressions: Split-K/one-split/non-split deep-negative sink mass,
// CUBLAS_COMPUTE_TYPE=f32 softcap parity, strided gate bias in GLU fusion,
// shifted-X BF16 grouping parity, and wide BF16 MM+bias parity
// ----------------------------------------------------------------------------
static bool test_r5_regressions(ggml_backend_dev_t gpu_dev, ggml_backend_t cuda, ggml_backend_t cpu) {
    printf("[r5_regressions]\n");
    bool ok = true;

    // R5-#5a (split-K T=4, K=4096, score=-21 -> ~0.2034),
    // R5-#5b (non-split T=16, K=4096, score=-26 -> ~0.00137),
    // R6-#8  (one-split T=2, K=16, score=0, sink=21 -> ~0.000795)
    struct r5_fa_case {
        const char * name;
        int64_t      T;
        int64_t      K;
        float        score;
        float        sink;
        float        atol;
        float        rtol;
    };
    for (const r5_fa_case & tc : {
            r5_fa_case{ "r5_05a_splitk_sink_score_m21",   4,  4096, -21.0f,  0.0f, 5e-3f, 2e-2f },
            r5_fa_case{ "r5_05b_nonsplit_sink_score_m26", 16, 4096, -26.0f,  0.0f, 1e-4f, 5e-2f },
            r5_fa_case{ "r6_08_onesplit_sink_score_m21",  2,    16,   0.0f, 21.0f, 1e-4f, 5e-2f } }) {
        const int64_t D = 128, NH = 1, NKV = 1, NBINS = 1;
        const float scale = 1.0f / sqrtf(float(D));
        std::vector<float> hQ(D * tc.T * NH, 0.0f), hK(D * tc.K * NKV, 0.0f), hV(D * tc.K * NKV, 65504.0f);
        std::vector<float> hM(tc.K * tc.T, 0.0f), hB(NBINS * NH * tc.T, tc.score), hS(NH, tc.sink);
        std::vector<int32_t> hIdx(tc.K * tc.T, 0);

        ggml_context * ctx = ggml_init({ 32 * 1024 * 1024, nullptr, true });
        ggml_tensor * Q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, tc.T, NH, 1);
        ggml_tensor * Kt = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, tc.K, NKV, 1);
        ggml_tensor * Vt = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, tc.K, NKV, 1);
        ggml_tensor * M  = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, tc.K, tc.T, 1, 1);
        ggml_tensor * S  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, NH);
        ggml_tensor * B  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, NBINS, NH, tc.T);
        ggml_tensor * Bidx = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, tc.K, tc.T);
        ggml_tensor * fa = ggml_flash_attn_ext(ctx, Q, Kt, Vt, M, scale, 0.0f, 0.0f);
        ggml_flash_attn_ext_set_sinks(fa, S);
        ggml_flash_attn_ext_set_bias(fa, B, Bidx);
        ggml_set_output(fa);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, fa);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
        set_tensor_f32(Q, hQ); set_tensor_f32(Kt, hK); set_tensor_f32(Vt, hV);
        set_tensor_f32(M, hM); set_tensor_f32(S, hS); set_tensor_f32(B, hB);
        ggml_backend_tensor_set(Bidx, hIdx.data(), 0, ggml_nbytes(Bidx));
        GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(cuda);
        auto got = get_tensor_f32(fa);
        const float mass = float(tc.K) * expf(tc.score - tc.sink);
        const float expected = (mass / (mass + 1.0f)) * 65504.0f;
        std::vector<float> ref(got.size(), expected);
        ok &= check_close(tc.name, got, ref, tc.atol, tc.rtol);
        ggml_backend_buffer_free(buf); ggml_free(ctx);
    }

    // R5-#6: GGML_CUDA_CUBLAS_COMPUTE_TYPE=f32 on M=32768, K=1024, T=1 must NOT round X to BF16 in fused softcap
    {
        const int64_t K = 1024, N = 32768, T = 1;
        std::vector<float> hw(K * N, 0.0f), hx(K * T, 0.0f);
        hw[0] = 64.0f; hw[1] = -64.0f;
        hx[0] = 1.0f + ldexpf(1.0f, -9);
        hx[1] = 1.0f;

        const char * prev_env = getenv("GGML_CUDA_CUBLAS_COMPUTE_TYPE");
        std::string saved_env = prev_env ? prev_env : "";
        set_env_var("GGML_CUDA_CUBLAS_COMPUTE_TYPE", "f32");

        ggml_context * ctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
        ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, K, N);
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, T);
        ggml_tensor * y = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, ggml_mul_mat(ctx, w, x), 1.0f)), 1.0f);
        ggml_set_output(y);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, y);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
        set_tensor_f32(w, hw); set_tensor_f32(x, hx);
        GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(cuda);
        auto got = get_tensor_f32(y);

        set_env_var("GGML_CUDA_CUBLAS_COMPUTE_TYPE", prev_env ? saved_env.c_str() : nullptr);

        const float exp0 = tanhf(64.0f * ldexpf(1.0f, -9));
        if (fabsf(got[0] - exp0) > 1e-4f) {
            fprintf(stderr, "FAIL [r5_06_cublas_compute_f32_softcap]: got[0]=%g (expected %g)\n", got[0], exp0);
            ok = false;
        } else {
            printf("  PASS [r5_06_cublas_compute_f32_softcap]\n");
        }
        ggml_backend_buffer_free(buf); ggml_free(ctx);
    }

    // R5-#7: Strided gate bias (nb[0]=8) in MUL_MAT + ADD + SwiGLU must NOT be fused densely
    // Expand the bias views BEFORE the matmuls so MUL_MAT->ADD->MUL_MAT->ADD->GLU stay consecutive.
    {
        const int64_t K = 256, N = 128;
        std::vector<float> hwg(K * N, 0.0f), hwu(K * N, 0.0f), hx(K, 0.0f);
        std::vector<float> hb_up(N, 1.0f), hb_gate2d(2 * N);
        for (int64_t i = 0; i < N; ++i) {
            hb_gate2d[2 * i + 0] = 0.25f + 0.01f * float(i % 17);
            hb_gate2d[2 * i + 1] = -9.0f; // intervening garbage that dense read would pick up
        }

        auto run_glu = [&](ggml_backend_t bk) {
            ggml_context * ctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
            ggml_tensor * wg = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, K, N);
            ggml_tensor * wu = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, K, N);
            ggml_tensor * x  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, 1);
            ggml_tensor * bu = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N, 1);
            ggml_tensor * bg2 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2, N);
            ggml_tensor * bg_col = ggml_view_2d(ctx, bg2, 1, N, bg2->nb[1], 0);
            ggml_tensor * bg = ggml_transpose(ctx, bg_col); // shape [N, 1], nb[0] = 8
            ggml_tensor * g = ggml_add(ctx, ggml_mul_mat(ctx, wg, x), bg);
            ggml_tensor * u = ggml_add(ctx, ggml_mul_mat(ctx, wu, x), bu);
            ggml_tensor * out = ggml_swiglu_split(ctx, g, u);
            ggml_set_output(out);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, bg); // place VIEW/TRANSPOSE before the 5-op GLU sequence
            ggml_build_forward_expand(gf, out);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, bk);
            set_tensor_f32(wg, hwg); set_tensor_f32(wu, hwu); set_tensor_f32(x, hx);
            set_tensor_f32(bu, hb_up); set_tensor_f32(bg2, hb_gate2d);
            GGML_ASSERT(ggml_backend_graph_compute(bk, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(bk);
            auto res = get_tensor_f32(out);
            ggml_backend_buffer_free(buf); ggml_free(ctx);
            return res;
        };

        auto got = run_glu(cuda);
        auto ref = run_glu(cpu);
        ok &= check_close("r5_07_strided_bias_glu_fusion", got, ref, 1e-4f, 1e-4f);
    }

    // R6-#9: Shifted (8B-not-16B aligned) F32 X feeding two consecutive immutable BF16 projections
    // ([264, 264] and mixed [256, 264]) at T=4 must match standalone execution (no unintended BF16 rounding)
    for (int64_t M0 : { int64_t(264), int64_t(256) }) {
        const int64_t K = 256, M1 = 264, T = 4;
        std::vector<float> hw0(K * M0, 0.0f), hw1(K * M1, 0.0f), hx_pad(K * T + 2, 0.0f);
        hw0[0] = 64.0f; hw0[1] = -64.0f;
        hw1[0] = 64.0f; hw1[1] = -64.0f;
        for (int64_t t = 0; t < T; ++t) {
            hx_pad[2 + t * K + 0] = 1.0f + ldexpf(1.0f, -9);
            hx_pad[2 + t * K + 1] = 1.0f;
        }
        ggml_backend_t cuda2 = ggml_backend_dev_init(gpu_dev, nullptr);
        ggml_context * wctx = ggml_init({ 4 * 1024 * 1024, nullptr, true });
        ggml_tensor * w0 = ggml_new_tensor_2d(wctx, GGML_TYPE_BF16, K, M0);
        ggml_tensor * w1 = ggml_new_tensor_2d(wctx, GGML_TYPE_BF16, K, M1);
        ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, cuda2);
        ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        set_tensor_f32(w0, hw0); set_tensor_f32(w1, hw1);

        auto run_pair = [&](bool separate) {
            ggml_context * ctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
            ggml_tensor * x_base = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, K * T + 2);
            ggml_tensor * x = ggml_view_2d(ctx, x_base, K, T, K * sizeof(float), 2 * sizeof(float)); // 8B, not 16B aligned
            ggml_tensor * y0 = ggml_mul_mat(ctx, w0, x);
            ggml_tensor * y1 = ggml_mul_mat(ctx, w1, x);
            ggml_set_output(y0); ggml_set_output(y1);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda2);
            set_tensor_f32(x_base, hx_pad);
            if (separate) {
                ggml_cgraph * g0 = ggml_new_graph(ctx);
                ggml_build_forward_expand(g0, y0);
                GGML_ASSERT(ggml_backend_graph_compute(cuda2, g0) == GGML_STATUS_SUCCESS);
                ggml_cgraph * g1 = ggml_new_graph(ctx);
                ggml_build_forward_expand(g1, y1);
                GGML_ASSERT(ggml_backend_graph_compute(cuda2, g1) == GGML_STATUS_SUCCESS);
            } else {
                ggml_cgraph * gf = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, x);
                ggml_build_forward_expand(gf, y0);
                ggml_build_forward_expand(gf, y1);
                for (int r = 0; r < 2; ++r) {
                    GGML_ASSERT(ggml_backend_graph_compute(cuda2, gf) == GGML_STATUS_SUCCESS);
                }
            }
            ggml_backend_synchronize(cuda2);
            std::pair<float, float> out{ get_tensor_f32(y0)[0], get_tensor_f32(y1)[0] };
            ggml_backend_buffer_free(buf); ggml_free(ctx);
            return out;
        };

        auto ref_p = run_pair(true);
        auto got_p = run_pair(false);
        char label[96];
        snprintf(label, sizeof(label), "r6_09_shifted_x_bf16_m%lld_m264", (long long) M0);
        ok &= check_close(label, { got_p.first, got_p.second }, { ref_p.first, ref_p.second }, 1e-4f, 1e-4f);
        ggml_backend_buffer_free(wbuf); ggml_free(wctx);
        ggml_backend_free(cuda2);
    }

    // R6-Adj: Wide BF16 MUL_MAT (M=32768, K=1024, T=1, default prec) + F32 ADD bias must match standalone MUL_MAT + ADD
    {
        const int64_t K = 1024, M = 32768, T = 1;
        std::vector<float> hw(K * M, 0.0f), hx(K * T, 0.0f), hb(M * T, 0.5f);
        hw[0] = 64.0f; hw[1] = -64.0f;
        hx[0] = 1.0f + ldexpf(1.0f, -9);
        hx[1] = 1.0f;
        auto run_wide = [&](bool force_unfused) {
            ggml_context * ctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
            ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, K, M);
            ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, T);
            ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, M, T);
            ggml_tensor * mm = ggml_mul_mat(ctx, w, x);
            if (force_unfused) {
                ggml_set_output(mm);
            }
            ggml_tensor * y = ggml_add(ctx, mm, b);
            ggml_set_output(y);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, y);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
            set_tensor_f32(w, hw); set_tensor_f32(x, hx); set_tensor_f32(b, hb);
            GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(cuda);
            float v0 = get_tensor_f32(y)[0];
            ggml_backend_buffer_free(buf); ggml_free(ctx);
            return v0;
        };
        const float got0 = run_wide(false);
        const float ref0 = run_wide(true);
        ok &= check_close("r6_adj_wide_bf16_mm_bias", { got0 }, { ref0 }, 1e-4f, 1e-4f);
    }

    // R7-#7: Consecutive immutable BF16 projections with one 8B-not-16B-aligned weight leaf at T=4
    // must NOT be packed into an aligned BF16 MMA group when standalone declines MMA for that leaf.
    {
        const int64_t K = 256, M = 264, T = 4;
        std::vector<float> hw(K * M, 0.0f), hx(K * T, 0.0f);
        hw[0] = 64.0f; hw[1] = -64.0f;
        for (int64_t t = 0; t < T; ++t) {
            hx[t * K + 0] = 1.0f + ldexpf(1.0f, -9);
            hx[t * K + 1] = 1.0f;
        }
        ggml_backend_t cuda2 = ggml_backend_dev_init(gpu_dev, nullptr);
        ggml_context * wctx = ggml_init({ 4 * 1024 * 1024, nullptr, true });
        ggml_tensor * w0 = ggml_new_tensor_2d(wctx, GGML_TYPE_BF16, K, M);
        ggml_tensor * w1 = ggml_new_tensor_2d(wctx, GGML_TYPE_BF16, K, M);
        const size_t w_bytes = ggml_nbytes(w0);
        // Allocate one WEIGHTS buffer large enough for aligned w0 + 8B-shifted w1 (offset 8 mod 16).
        ggml_backend_buffer_t wbuf = ggml_backend_buft_alloc_buffer(
            ggml_backend_get_default_buffer_type(cuda2), w_bytes * 2 + 256);
        ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        char * base_ptr = static_cast<char *>(ggml_backend_buffer_get_base(wbuf));
        const size_t off0 = (16 - (reinterpret_cast<uintptr_t>(base_ptr) & 15)) & 15;
        const size_t off1 = off0 + ((w_bytes + 15) & ~size_t(15)) + 8; // 8 mod 16!
        GGML_ASSERT(ggml_backend_tensor_alloc(wbuf, w0, base_ptr + off0) == GGML_STATUS_SUCCESS);
        GGML_ASSERT(ggml_backend_tensor_alloc(wbuf, w1, base_ptr + off1) == GGML_STATUS_SUCCESS);
        set_tensor_f32(w0, hw); set_tensor_f32(w1, hw);

        auto run_pair = [&](bool separate) {
            ggml_context * ctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
            ggml_tensor * x  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, T);
            ggml_tensor * y0 = ggml_mul_mat(ctx, w0, x);
            ggml_tensor * y1 = ggml_mul_mat(ctx, w1, x);
            ggml_set_output(y0); ggml_set_output(y1);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda2);
            set_tensor_f32(x, hx);
            if (separate) {
                ggml_cgraph * g0 = ggml_new_graph(ctx);
                ggml_build_forward_expand(g0, y0);
                GGML_ASSERT(ggml_backend_graph_compute(cuda2, g0) == GGML_STATUS_SUCCESS);
                ggml_cgraph * g1 = ggml_new_graph(ctx);
                ggml_build_forward_expand(g1, y1);
                GGML_ASSERT(ggml_backend_graph_compute(cuda2, g1) == GGML_STATUS_SUCCESS);
            } else {
                ggml_cgraph * gf = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, y0);
                ggml_build_forward_expand(gf, y1);
                for (int r = 0; r < 2; ++r) {
                    GGML_ASSERT(ggml_backend_graph_compute(cuda2, gf) == GGML_STATUS_SUCCESS);
                }
            }
            ggml_backend_synchronize(cuda2);
            std::vector<float> out = { get_tensor_f32(y0)[0], get_tensor_f32(y1)[0] };
            ggml_backend_buffer_free(buf); ggml_free(ctx);
            return out;
        };

        auto ref_v = run_pair(true);
        auto got_v = run_pair(false);
        ok &= check_close("r7_07_unaligned_weight_bf16_group", got_v, ref_v, 1e-4f, 1e-4f);
        ggml_backend_buffer_free(wbuf); ggml_free(wctx);
        ggml_backend_free(cuda2);
    }

    // R7-#8: Mixed-precision wide BF16 GLU (M=32768, K=1024, T=1, default prec on gate, GGML_PREC_F32 on up)
    // must match standalone execution (gate uses standalone BF16 policy, not forced F32 MMVF).
    {
        const int64_t K = 1024, M = 32768, T = 1;
        std::vector<float> hwg(K * M, 0.0f), hwu(K * M, 0.0f), hx(K * T, 0.0f);
        hwg[0] = 64.0f; hwg[1] = -64.0f;
        hwu[0] = 1.0f;
        hx[0] = 1.0f + ldexpf(1.0f, -9);
        hx[1] = 1.0f;

        auto run_glu = [&](bool force_unfused) {
            ggml_context * ctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
            ggml_tensor * wg = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, K, M);
            ggml_tensor * wu = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, K, M);
            ggml_tensor * x  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, T);
            ggml_tensor * g  = ggml_mul_mat(ctx, wg, x); // GGML_PREC_DEFAULT
            ggml_tensor * u  = ggml_mul_mat(ctx, wu, x);
            ggml_mul_mat_set_prec(u, GGML_PREC_F32);
            if (force_unfused) {
                ggml_set_output(g);
                ggml_set_output(u);
            }
            ggml_tensor * out = ggml_swiglu_split(ctx, g, u);
            ggml_set_output(out);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, out);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
            set_tensor_f32(wg, hwg); set_tensor_f32(wu, hwu); set_tensor_f32(x, hx);
            GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(cuda);
            float v0 = get_tensor_f32(out)[0];
            ggml_backend_buffer_free(buf); ggml_free(ctx);
            return v0;
        };
        const float got0 = run_glu(false);
        const float ref0 = run_glu(true);
        ok &= check_close("r7_08_mixed_prec_bf16_glu", { got0 }, { ref0 }, 1e-4f, 1e-4f);
    }

    // R8-adj1: Indexed BF16 GLU (MUL_MAT_ID + SWIGLU_SPLIT, K=M=256, T=1, 1 selected expert)
    // must match standalone unfused indexed execution (MMF rounds X to BF16 -> gate 0.0, not 0.125).
    {
        const int64_t K = 256, M = 256, E = 4, T = 1;
        std::vector<float> hwg(K * M * E, 0.0f), hwu(K * M * E, 0.0f), hx(K * T, 0.0f);
        hwg[0] = 64.0f; hwg[1] = -64.0f;
        hwu[0] = 1.0f;
        hx[0] = 1.0f + ldexpf(1.0f, -9);
        hx[1] = 1.0f;
        std::vector<int32_t> hids = { 0 };

        auto run_iglu = [&](bool force_unfused) {
            ggml_context * ctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
            ggml_tensor * wg  = ggml_new_tensor_3d(ctx, GGML_TYPE_BF16, K, M, E);
            ggml_tensor * wu  = ggml_new_tensor_3d(ctx, GGML_TYPE_BF16, K, M, E);
            ggml_tensor * x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, T);
            ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, T);
            ggml_tensor * g   = ggml_mul_mat_id(ctx, wg, x, ids);
            ggml_tensor * u   = ggml_mul_mat_id(ctx, wu, x, ids);
            if (force_unfused) {
                ggml_set_output(g);
                ggml_set_output(u);
            }
            ggml_tensor * out = ggml_swiglu_split(ctx, g, u);
            ggml_set_output(out);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, out);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
            set_tensor_f32(wg, hwg); set_tensor_f32(wu, hwu); set_tensor_f32(x, hx);
            ggml_backend_tensor_set(ids, hids.data(), 0, hids.size() * sizeof(int32_t));
            GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(cuda);
            float v0 = get_tensor_f32(out)[0];
            ggml_backend_buffer_free(buf); ggml_free(ctx);
            return v0;
        };
        const float got0 = run_iglu(false);
        const float ref0 = run_iglu(true);
        ok &= check_close("r8_adj_indexed_bf16_glu", { got0 }, { ref0 }, 1e-4f, 1e-4f);
    }

    // R9-#2: Sorted indexed BF16 GLU (K=258 rejected by direct MMF, falls through to SORTED
    // which gathers X into BF16) must match standalone unfused indexed execution.
    {
        const int64_t K = 258, M = 256, E = 4, T = 1;
        std::vector<float> hwg(K * M * E, 0.0f), hwu(K * M * E, 0.0f), hx(K * T, 0.0f);
        hwg[0] = 64.0f; hwg[1] = -64.0f;
        hwu[0] = 1.0f;
        hx[0] = 1.0f + ldexpf(1.0f, -9);
        hx[1] = 1.0f;
        std::vector<int32_t> hids = { 0 };

        auto run_iglu_sorted = [&](bool force_unfused) {
            ggml_context * ctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
            ggml_tensor * wg  = ggml_new_tensor_3d(ctx, GGML_TYPE_BF16, K, M, E);
            ggml_tensor * wu  = ggml_new_tensor_3d(ctx, GGML_TYPE_BF16, K, M, E);
            ggml_tensor * x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, T);
            ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, T);
            ggml_tensor * g   = ggml_mul_mat_id(ctx, wg, x, ids);
            ggml_tensor * u   = ggml_mul_mat_id(ctx, wu, x, ids);
            if (force_unfused) {
                ggml_set_output(g);
                ggml_set_output(u);
            }
            ggml_tensor * out = ggml_swiglu_split(ctx, g, u);
            ggml_set_output(out);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, out);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
            set_tensor_f32(wg, hwg); set_tensor_f32(wu, hwu); set_tensor_f32(x, hx);
            ggml_backend_tensor_set(ids, hids.data(), 0, hids.size() * sizeof(int32_t));
            GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(cuda);
            float v0 = get_tensor_f32(out)[0];
            ggml_backend_buffer_free(buf); ggml_free(ctx);
            return v0;
        };
        const float got0 = run_iglu_sorted(false);
        const float ref0 = run_iglu_sorted(true);
        ok &= check_close("r9_02_sorted_indexed_bf16_glu", { got0 }, { ref0 }, 1e-4f, 1e-4f);
    }

    return ok;
}

int main(int argc, char ** argv) {
    std::string only_case;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--case") == 0 && i + 1 < argc) {
            only_case = argv[++i];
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
    if (want("01_bf16_permuted"))     ok &= test_01_bf16_permuted_act(cuda, cpu);
    if (want("02_weight_pack_graph")) ok &= test_02_captured_weight_pack_invalidate(gpu_dev, cpu);
    if (want("03_rel_bias_staging"))  ok &= test_03_rel_bias_staging_growth(gpu_dev, cpu);
    if (want("04_sibling_weights"))   ok &= test_04_sibling_stream_packed_weights(gpu_dev, cpu);
    if (want("05_cross_stream_act"))  ok &= test_05_cross_stream_bf16_act_invalidate(gpu_dev, cpu);
    if (want("06_capture_null_fb"))   ok &= test_06_humming_capture_null_fallback(gpu_dev, cpu);
    if (want("07_rel_bias_swapped"))  ok &= test_07_rel_bias_swapped_interior(cuda, cpu);
    if (want("08_mask_minmax_inv"))   ok &= test_08_mask_minmax_cache_invalidate(cuda, cpu);
    if (want("09_fattn_misaligned"))  ok &= test_09_fattn_rel_misaligned_views(cuda, cpu);
    if (want("11_fattn_fp16_ovf"))    ok &= test_11_fattn_rel_fp16_accum_overflow(cuda);
    if (want("12_bf16_retain_f32"))   ok &= test_12_bf16_retain_prec_f32(cuda, cpu);
    if (want("13_15_grouped_bf16"))   ok &= test_13_15_grouped_bf16_rounding_and_grid(gpu_dev);
    if (want("14_loop_ctrl_ovf"))     ok &= test_14_loop_ctrl_fp16_overflow(gpu_dev, cpu);
    if (want("16_nvfp4_masked_ord"))  ok &= test_16_nvfp4_situ_down_masked_and_order_only(cuda);
    if (want("17_nvfp4_strided"))     ok &= test_17_nvfp4_down_reduce_strided_act(cuda, cpu);
    if (want("18_nvfp4_prec_q8"))     ok &= test_18_nvfp4_moe_prec_q8(cuda);
    if (want("19_20_foreign_rpc"))    ok &= test_19_20_foreign_row_and_rpc_opcodes(cuda);
    if (want("r2_07_splitk_nb3"))     ok &= test_r2_07_splitk_nb3(cuda, cpu);
    if (want("r2_08_09_sig_gate"))    ok &= test_r2_08_09_sigmoid_gate(cuda, cpu);
    if (want("r2_10_11_12_fattn"))    ok &= test_r2_10_11_12_fattn_range_and_races(cuda, cpu);
    if (want("r2_14_20_proj_moe"))    ok &= test_r2_14_15_17_19_20_projections_and_moe(gpu_dev, cuda, cpu);
    if (want("r3_regressions"))       ok &= test_r3_regressions(gpu_dev, cuda, cpu);
    if (want("r4_regressions"))       ok &= test_r4_regressions(gpu_dev, cuda, cpu);
    if (want("r5_regressions"))       ok &= test_r5_regressions(gpu_dev, cuda, cpu);

    ggml_backend_free(cpu);
    ggml_backend_free(cuda);

    if (ran == 0) {
        fprintf(stderr, "ERROR: unknown --case '%s'\n", only_case.c_str());
        return 1;
    }

    printf("%s\n", ok ? "ALL PASS" : "FAILED");
    return ok ? 0 : 1;
}
