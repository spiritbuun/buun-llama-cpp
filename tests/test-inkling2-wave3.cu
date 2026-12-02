// Targeted CUDA regression tests for Inkling-2 Wave-3 optimizations:
// 1. rms_norm_mul_bcast_f32_vec4 (aligned, in-place, non-multiple fallback)
// 2. BF16/F16 MoE gate_up+SITU and down+moe_reduce_short_conv
// 3. Mixed-type mmvq_multi + dead-input aliasing + trailing sigmoid
// 4. Quantized mmvq_moe_down_reduce_short_conv (Q5_0, Q5_1, Q8_0, Q4_K)
// 5. EXL3 multi+sigmoid + dead-input staging (exl3_stage_x_f32_vec4) & exl3_mul_in+short_conv
// 6. EXL3 4-bit MoE gate+up+SITU and down+moe_reduce_short_conv (exact parity vs unfused)
// 7. EXL3 4-bit grouped tensor-core MoE prefill (pairs > 2048, uneven expert counts + -1 slots)
// 8. Loop-ctrl split-K=3 single and batch3 (n=2304, rank=64, T=1)
// 9. Parallel prefill moe_reduce_short_conv (Ts=64, S=1/2) and short_conv_kv_d128 (Ts=64, S=1/2, dyn=0/1)

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "test-exl3-gpu-common.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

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

static void fill_exl3_random(ggml_tensor * w, ggml_tensor * svh, ggml_tensor * suh, uint32_t seed) {
    uint32_t rng = seed;
    auto next = [&]() { rng = rng * 1664525u + 1013904223u; return rng; };
    std::vector<uint8_t> wb(ggml_nbytes(w));
    for (auto & v : wb) v = uint8_t(next() >> 24);
    ggml_backend_tensor_set(w, wb.data(), 0, wb.size());

    const int64_t n_svh = ggml_nelements(svh);
    const int64_t n_suh = ggml_nelements(suh);
    std::vector<ggml_fp16_t> h_svh(n_svh), h_suh(n_suh);
    for (int64_t i = 0; i < n_suh; ++i) {
        h_suh[i] = ggml_fp32_to_fp16((i % 3) ? 1.0f : -1.0f);
    }
    for (int64_t i = 0; i < n_svh; ++i) {
        h_svh[i] = ggml_fp32_to_fp16(((i % 7) ? 1.0f : -1.0f) * (0.01f + float(i % 13) * 0.002f));
    }
    ggml_backend_tensor_set(svh, h_svh.data(), 0, ggml_nbytes(svh));
    ggml_backend_tensor_set(suh, h_suh.data(), 0, ggml_nbytes(suh));
}

// ----------------------------------------------------------------------------
// 1. rms_norm_mul_bcast_f32_vec4: aligned (2304), in-place, and non-vec4 (514)
// ----------------------------------------------------------------------------
static bool test_rms_norm_mul_vec4(ggml_backend_t cuda, ggml_backend_t cpu) {
    printf("[rms_norm_mul_vec4]\n");
    bool ok = true;
    struct cfg { int64_t ncols; int64_t nrows; bool inplace; const char * name; };
    const cfg cfgs[] = {
        { 2304, 1, false, "norm_mul_2304x1" },
        { 2304, 8, false, "norm_mul_2304x8" },
        { 512,  4, true,  "norm_mul_512x4_inplace" },
        { 514,  3, false, "norm_mul_514x3_scalar_fallback" },
    };
    for (const auto & c : cfgs) {
        std::vector<float> hx(c.ncols * c.nrows), hw(c.ncols);
        fill_f32(hx, 1001 + uint32_t(c.ncols), 1.0f);
        fill_f32(hw, 1002 + uint32_t(c.nrows), 0.7f);
        auto run = [&](ggml_backend_t be) {
            ggml_context * ctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
            ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.ncols, c.nrows);
            ggml_tensor * w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, c.ncols);
            ggml_tensor * n = c.inplace ? ggml_rms_norm_inplace(ctx, x, 1e-6f) : ggml_rms_norm(ctx, x, 1e-6f);
            ggml_tensor * y = ggml_mul(ctx, n, w);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, y);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
            set_tensor_f32(x, hx);
            set_tensor_f32(w, hw);
            GGML_ASSERT(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(be);
            auto out = get_tensor_f32(y);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return out;
        };
        ok &= check_close(c.name, run(cuda), run(cpu), 1e-4f, 1e-4f);
    }
    return ok;
}

// ----------------------------------------------------------------------------
// 2. BF16 & F16 MoE gate_up+SITU and down_exps+moe_reduce_short_conv
// ----------------------------------------------------------------------------
static bool test_bf16_f16_moe_fusions(ggml_backend_t cuda, ggml_backend_t cpu) {
    printf("[bf16_f16_moe_fusions]\n");
    bool ok = true;
    const int64_t K = 512, N = 256, n_exp = 16, n_used = 8, K_conv = 4;
    const float s0 = 0.8f, b0 = 0.05f, s1 = 1.1f, b1 = 0.1f, s2 = 0.7f, b2 = -0.05f, s3 = 0.9f, b3 = 0.02f;

    std::vector<float> h_wgu(K * (2 * N) * n_exp), h_wd(N * K * n_exp), h_x(K);
    std::vector<float> h_probs(n_used), h_past((K_conv - 1) * K), h_cw(K_conv * K), h_res(K);
    std::vector<int32_t> h_ids = { 1, 3, 5, 7, 9, 11, 13, 15 };
    fill_f32(h_wgu, 2001, 0.2f);
    fill_f32(h_wd,  2002, 0.2f);
    fill_f32(h_x,   2003, 0.5f);
    fill_f32(h_probs, 2004, 0.25f);
    fill_f32(h_past,  2005, 0.5f);
    fill_f32(h_cw,    2006, 0.3f);
    fill_f32(h_res,   2007, 0.5f);

    for (ggml_type wtype : { GGML_TYPE_BF16, GGML_TYPE_F16 }) {
        for (bool past_inplace : { false, true }) {
            for (bool with_res : { true, false }) {
                auto run = [&](ggml_backend_t be, std::vector<float> & out_v, std::vector<float> & st_v) {
                    ggml_context * ctx = ggml_init({ 32 * 1024 * 1024, nullptr, true });
                    ggml_tensor * wgu   = ggml_new_tensor_3d(ctx, wtype, K, 2 * N, n_exp);
                    ggml_tensor * wd    = ggml_new_tensor_3d(ctx, wtype, N, K, n_exp);
                    ggml_tensor * x     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, 1);
                    ggml_tensor * ids   = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, 1);
                    ggml_tensor * probs = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, n_used, 1);
                    ggml_tensor * past0 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (K_conv - 1) * K, 1);
                    ggml_tensor * state = past_inplace ? past0 : ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (K_conv - 1) * K, 1);
                    ggml_tensor * cw    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K_conv, K);
                    ggml_tensor * res   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, 1);

                    // Merged gate_up + Inkling-2 SITU
                    ggml_tensor * gu = ggml_mul_mat_id(ctx, wgu, x, ids);
                    ggml_tensor * gate = ggml_view_3d(ctx, gu, N, n_used, 1, gu->nb[1], gu->nb[2], 0);
                    ggml_tensor * up   = ggml_view_3d(ctx, gu, N, n_used, 1, gu->nb[1], gu->nb[2], N * sizeof(float));
                    ggml_tensor * act  = ggml_scale_bias(ctx, ggml_tanh(ctx, ggml_scale_bias(ctx, gate, s0, b0)), s1, b1);
                    ggml_tensor * sig  = ggml_sigmoid(ctx, gate);
                    ggml_tensor * lin  = ggml_scale_bias(ctx, ggml_tanh(ctx, ggml_scale_bias(ctx, up, s2, b2)), s3, b3);
                    ggml_tensor * hid  = ggml_mul(ctx, ggml_mul(ctx, act, sig), lin);

                    // down_exps + weighted reduction + static short_conv [+ residual]
                    ggml_tensor * dn = ggml_mul_mat_id(ctx, wd, hid, ids);
                    ggml_tensor * weighted = ggml_mul(ctx, dn, probs);
                    ggml_tensor * acc = ggml_view_2d(ctx, weighted, K, 1, weighted->nb[2], 0);
                    for (int e = 1; e < n_used; ++e) {
                        acc = ggml_add(ctx, acc, ggml_view_2d(ctx, weighted, K, 1, weighted->nb[2], e * weighted->nb[1]));
                    }
                    ggml_tensor * pv   = ggml_view_3d(ctx, past0, K_conv - 1, K, 1, (K_conv - 1) * sizeof(float), (K_conv - 1) * K * sizeof(float), 0);
                    ggml_tensor * cat  = ggml_concat(ctx, pv, ggml_transpose(ctx, ggml_reshape_3d(ctx, acc, K, 1, 1)), 0);
                    ggml_tensor * tail = ggml_view_3d(ctx, cat, K_conv - 1, K, 1, cat->nb[1], cat->nb[2], sizeof(float));
                    ggml_tensor * cell = ggml_view_2d(ctx, state, (K_conv - 1) * K, 1, state->nb[1], 0);
                    ggml_tensor * cpy  = ggml_cpy(ctx, tail, cell);
                    ggml_tensor * conv = ggml_reshape_2d(ctx, ggml_ssm_conv(ctx, cat, cw), K, 1);
                    ggml_tensor * sc   = ggml_scale(ctx, ggml_add(ctx, acc, conv), 0.5f);
                    ggml_tensor * out  = with_res ? ggml_add(ctx, res, sc) : sc;

                    ggml_cgraph * gf = ggml_new_graph(ctx);
                    ggml_build_forward_expand(gf, cpy);
                    ggml_build_forward_expand(gf, out);
                    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
                    set_tensor_f32(wgu, h_wgu);
                    set_tensor_f32(wd,  h_wd);
                    set_tensor_f32(x,   h_x);
                    ggml_backend_tensor_set(ids, h_ids.data(), 0, ggml_nbytes(ids));
                    set_tensor_f32(probs, h_probs);
                    set_tensor_f32(past0, h_past);
                    if (!past_inplace) {
                        std::vector<float> z((K_conv - 1) * K, 0.0f);
                        set_tensor_f32(state, z);
                    }
                    set_tensor_f32(cw, h_cw);
                    set_tensor_f32(res, h_res);
                    GGML_ASSERT(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS);
                    ggml_backend_synchronize(be);
                    out_v = get_tensor_f32(out);
                    st_v  = get_tensor_f32(state);
                    ggml_backend_buffer_free(buf);
                    ggml_free(ctx);
                };
                std::vector<float> ro, rs, go, gs;
                run(cpu, ro, rs);
                run(cuda, go, gs);
                char l1[64], l2[64];
                snprintf(l1, sizeof(l1), "%s_moe_ip%d_r%d.out", ggml_type_name(wtype), int(past_inplace), int(with_res));
                snprintf(l2, sizeof(l2), "%s_moe_ip%d_r%d.st",  ggml_type_name(wtype), int(past_inplace), int(with_res));
                ok &= check_close(l1, go, ro, 2e-2f, 2e-2f);
                ok &= check_close(l2, gs, rs, 2e-2f, 2e-2f);
            }
        }
    }
    return ok;
}

// ----------------------------------------------------------------------------
// 3. Mixed-type mmvq_multi + dead-input buffer aliasing + trailing sigmoid
// ----------------------------------------------------------------------------
static bool test_mmvq_multi_mixed_and_alias(ggml_backend_t cuda, ggml_backend_t cpu) {
    printf("[mmvq_multi_mixed_and_alias]\n");
    const int64_t K = 512;
    const ggml_type types[5] = { GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_Q3_K, GGML_TYPE_Q8_0, GGML_TYPE_Q5_0 };
    const int64_t   ns[5]    = { 256, 128, 128, 256, 256 };

    std::vector<float> h_w[5];
    for (int i = 0; i < 5; ++i) {
        h_w[i].resize(K * ns[i]);
        fill_f32(h_w[i], 3000 + i, 0.25f);
    }
    std::vector<float> h_x0(K), h_x1(K), h_x2(K);
    fill_f32(h_x0, 3100, 0.6f);
    fill_f32(h_x1, 3101, 0.6f);
    fill_f32(h_x2, 3102, 0.6f);

    auto run = [&](ggml_backend_t be, bool block_fusion) {
        ggml_context * wctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
        ggml_context * gctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
        ggml_tensor * w[5];
        for (int i = 0; i < 5; ++i) {
            w[i] = ggml_new_tensor_2d(wctx, types[i], K, ns[i]);
        }
        ggml_tensor * x0_in = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, K, 1);
        ggml_tensor * x1_in = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, K, 1);
        ggml_tensor * x2_in = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, K, 1);

        // Make temporary intermediate inputs so ggml_gallocr can recycle dead x1/x2 buffers
        // into later projection outputs in the same multi-mat batch!
        ggml_tensor * t0 = ggml_scale(gctx, x0_in, 1.0f);
        ggml_tensor * t1 = ggml_scale(gctx, x1_in, 1.0f);
        ggml_tensor * t2 = ggml_scale(gctx, x2_in, 1.0f);
        if (block_fusion) {
            ggml_set_output(t0); ggml_set_output(t1); ggml_set_output(t2);
        }

        ggml_tensor * y0 = ggml_mul_mat(gctx, w[0], t1); // t1 dies here -> gallocr may alias t1 with y3/y4!
        ggml_tensor * y1 = ggml_mul_mat(gctx, w[1], t2); // t2 dies here
        ggml_tensor * y2 = ggml_mul_mat(gctx, w[2], t0);
        ggml_tensor * y3 = ggml_mul_mat(gctx, w[3], t0);
        ggml_tensor * m4 = ggml_mul_mat(gctx, w[4], t0);
        if (block_fusion) ggml_set_output(m4);
        ggml_tensor * y4 = ggml_sigmoid(gctx, m4);
        ggml_set_output(y0); ggml_set_output(y1); ggml_set_output(y2);
        ggml_set_output(y3); ggml_set_output(y4);

        ggml_cgraph * gf = ggml_new_graph(gctx);
        ggml_build_forward_expand(gf, y0);
        if (block_fusion) { ggml_tensor * b = ggml_scale(gctx, y0, 1.0f); ggml_set_output(b); ggml_build_forward_expand(gf, b); }
        ggml_build_forward_expand(gf, y1);
        if (block_fusion) { ggml_tensor * b = ggml_scale(gctx, y1, 1.0f); ggml_set_output(b); ggml_build_forward_expand(gf, b); }
        ggml_build_forward_expand(gf, y2);
        if (block_fusion) { ggml_tensor * b = ggml_scale(gctx, y2, 1.0f); ggml_set_output(b); ggml_build_forward_expand(gf, b); }
        ggml_build_forward_expand(gf, y3);
        if (block_fusion) { ggml_tensor * b = ggml_scale(gctx, y3, 1.0f); ggml_set_output(b); ggml_build_forward_expand(gf, b); }
        ggml_build_forward_expand(gf, y4);

        ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, be);
        ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
        GGML_ASSERT(ggml_gallocr_alloc_graph(alloc, gf));

        for (int i = 0; i < 5; ++i) set_tensor_f32(w[i], h_w[i]);
        set_tensor_f32(x0_in, h_x0);
        set_tensor_f32(x1_in, h_x1);
        set_tensor_f32(x2_in, h_x2);

        GGML_ASSERT(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(be);

        std::vector<float> flat;
        for (ggml_tensor * yt : { y0, y1, y2, y3, y4 }) {
            auto v = get_tensor_f32(yt);
            flat.insert(flat.end(), v.begin(), v.end());
        }
        ggml_gallocr_free(alloc);
        ggml_backend_buffer_free(wbuf);
        ggml_free(gctx);
        ggml_free(wctx);
        return flat;
    };

    auto gpu_fused   = run(cuda, false);
    auto gpu_unfused = run(cuda, true);
    auto cpu_ref     = run(cpu,  false);
    return check_close("mmvq_multi_mixed_alias.vs_cpu", gpu_fused, cpu_ref, 6e-2f, 3e-2f) &&
           check_close("mmvq_multi_mixed_alias.vs_unfused", gpu_fused, gpu_unfused, 1e-4f, 1e-4f);
}

// ----------------------------------------------------------------------------
// 4. Quantized mmvq_moe_down_reduce_short_conv (Q5_0, Q5_1, Q8_0, Q4_K)
// ----------------------------------------------------------------------------
static bool test_mmvq_moe_down_sc(ggml_backend_t cuda, ggml_backend_t cpu) {
    printf("[mmvq_moe_down_sc]\n");
    bool ok = true;
    const int64_t K = 256, N = 512, n_exp = 16, n_used = 8, K_conv = 4;
    std::vector<float> h_wd(K * N * n_exp), h_x(K * n_used), h_probs(n_used), h_past((K_conv - 1) * N), h_cw(K_conv * N), h_res(N);
    std::vector<int32_t> h_ids = { 0, 2, 4, 6, 8, 10, 12, 14 };
    fill_f32(h_wd,    4001, 0.25f);
    fill_f32(h_x,     4002, 0.5f);
    fill_f32(h_probs, 4003, 0.25f);
    fill_f32(h_past,  4004, 0.5f);
    fill_f32(h_cw,    4005, 0.3f);
    fill_f32(h_res,   4006, 0.5f);

    for (ggml_type wtype : { GGML_TYPE_Q5_0, GGML_TYPE_Q5_1, GGML_TYPE_Q8_0, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K }) {
        for (bool past_inplace : { false, true }) {
            auto run = [&](ggml_backend_t be, bool block_fusion, std::vector<float> & out_v, std::vector<float> & st_v) {
                ggml_context * ctx = ggml_init({ 32 * 1024 * 1024, nullptr, true });
                ggml_tensor * wd    = ggml_new_tensor_3d(ctx, wtype, K, N, n_exp);
                ggml_tensor * x     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, n_used, 1);
                ggml_tensor * ids   = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, 1);
                ggml_tensor * probs = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, n_used, 1);
                ggml_tensor * past0 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (K_conv - 1) * N, 1);
                ggml_tensor * state = past_inplace ? past0 : ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (K_conv - 1) * N, 1);
                ggml_tensor * cw    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K_conv, N);
                ggml_tensor * res   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N, 1);

                ggml_tensor * dn = ggml_mul_mat_id(ctx, wd, x, ids);
                if (block_fusion) ggml_set_output(dn);
                ggml_tensor * weighted = ggml_mul(ctx, dn, probs);
                ggml_tensor * acc = ggml_view_2d(ctx, weighted, N, 1, weighted->nb[2], 0);
                for (int e = 1; e < n_used; ++e) {
                    acc = ggml_add(ctx, acc, ggml_view_2d(ctx, weighted, N, 1, weighted->nb[2], e * weighted->nb[1]));
                }
                ggml_tensor * pv   = ggml_view_3d(ctx, past0, K_conv - 1, N, 1, (K_conv - 1) * sizeof(float), (K_conv - 1) * N * sizeof(float), 0);
                ggml_tensor * cat  = ggml_concat(ctx, pv, ggml_transpose(ctx, ggml_reshape_3d(ctx, acc, N, 1, 1)), 0);
                ggml_tensor * tail = ggml_view_3d(ctx, cat, K_conv - 1, N, 1, cat->nb[1], cat->nb[2], sizeof(float));
                ggml_tensor * cell = ggml_view_2d(ctx, state, (K_conv - 1) * N, 1, state->nb[1], 0);
                ggml_tensor * cpy  = ggml_cpy(ctx, tail, cell);
                ggml_tensor * conv = ggml_reshape_2d(ctx, ggml_ssm_conv(ctx, cat, cw), N, 1);
                ggml_tensor * sc   = ggml_scale(ctx, ggml_add(ctx, acc, conv), 0.5f);
                ggml_tensor * out  = ggml_add(ctx, res, sc);

                ggml_cgraph * gf = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, cpy);
                ggml_build_forward_expand(gf, out);
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
                set_tensor_f32(wd, h_wd);
                set_tensor_f32(x, h_x);
                ggml_backend_tensor_set(ids, h_ids.data(), 0, ggml_nbytes(ids));
                set_tensor_f32(probs, h_probs);
                set_tensor_f32(past0, h_past);
                if (!past_inplace) {
                    std::vector<float> z((K_conv - 1) * N, 0.0f);
                    set_tensor_f32(state, z);
                }
                set_tensor_f32(cw, h_cw);
                set_tensor_f32(res, h_res);
                GGML_ASSERT(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS);
                ggml_backend_synchronize(be);
                out_v = get_tensor_f32(out);
                st_v  = get_tensor_f32(state);
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
            };
            std::vector<float> ro, rs, go, gs, uo, us;
            run(cpu,  false, ro, rs);
            run(cuda, false, go, gs);
            run(cuda, true,  uo, us);
            char l1[64], l2[64], l3[64];
            snprintf(l1, sizeof(l1), "mmvq_down_sc_%s_ip%d.out", ggml_type_name(wtype), int(past_inplace));
            snprintf(l2, sizeof(l2), "mmvq_down_sc_%s_ip%d.st",  ggml_type_name(wtype), int(past_inplace));
            snprintf(l3, sizeof(l3), "mmvq_down_sc_%s_ip%d.vs_unfused", ggml_type_name(wtype), int(past_inplace));
            ok &= check_close(l1, go, ro, 6e-2f, 3e-2f);
            ok &= check_close(l2, gs, rs, 6e-2f, 3e-2f);
            ok &= check_close(l3, go, uo, 1e-4f, 1e-4f);
        }
    }
    return ok;
}

// ----------------------------------------------------------------------------
// 5. EXL3 multi+sigmoid + dead-input staging AND EXL3 mul_in + short_conv
// ----------------------------------------------------------------------------
static bool test_exl3_dense_fusions(ggml_backend_t cuda) {
    printf("[exl3_dense_fusions]\n");
    if (!exl3_gpu_supported(cuda)) {
        printf("  SKIP [exl3_dense_fusions]: EXL3 unsupported on device\n");
        return true;
    }
    bool ok = true;
    const ggml_type t4 = ggml_exl3_type(4, 2);

    // 5a. 6-way exl3_multi with distinct inputs, gallocr dead-input aliasing, trailing sigmoid
    {
        const int64_t K = 512;
        const int64_t ns[6] = { 256, 256, 512, 512, 256, 512 };
        ggml_context * wctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
        ggml_tensor * w[6], * svh[6], * suh[6];
        for (int i = 0; i < 6; ++i) {
            w[i]   = ggml_new_tensor_2d(wctx, t4, K, ns[i]);
            svh[i] = ggml_new_tensor_1d(wctx, GGML_TYPE_F16, ns[i]);
            suh[i] = ggml_new_tensor_1d(wctx, GGML_TYPE_F16, K);
        }
        ggml_tensor * x_in[3];
        for (int i = 0; i < 3; ++i) x_in[i] = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, K, 1);
        ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, cuda);
        for (int i = 0; i < 6; ++i) fill_exl3_random(w[i], svh[i], suh[i], 5000 + i);
        for (int i = 0; i < 3; ++i) {
            std::vector<float> hx(K);
            fill_f32(hx, 5100 + i, 0.8f);
            set_tensor_f32(x_in[i], hx);
        }

        auto run_multi = [&](bool keep_intermediates) {
            ggml_context * gctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
            ggml_tensor * t0 = ggml_scale(gctx, x_in[0], 1.0f);
            ggml_tensor * t1 = ggml_scale(gctx, x_in[1], 1.0f);
            ggml_tensor * t2 = ggml_scale(gctx, x_in[2], 1.0f);
            if (keep_intermediates) {
                ggml_set_output(t0); ggml_set_output(t1); ggml_set_output(t2);
            }
            ggml_tensor * inp[6] = { t1, t2, t0, t0, t0, t0 };
            ggml_tensor * out[6];
            ggml_cgraph * gf = ggml_new_graph(gctx);
            for (int i = 0; i < 6; ++i) {
                ggml_tensor * mm = ggml_mul_mat(gctx, w[i], inp[i]);
                mm->src[2] = svh[i];
                mm->src[3] = suh[i];
                if (i == 5) {
                    if (keep_intermediates) ggml_set_output(mm); // blocks fusion
                    out[i] = ggml_sigmoid(gctx, mm);
                } else {
                    out[i] = mm;
                }
                ggml_set_output(out[i]);
                if (keep_intermediates && i > 0) {
                    // Break adjacency between MUL_MATs in control graph so exl3_multi cannot fire
                    ggml_tensor * barrier = ggml_scale(gctx, out[i - 1], 1.0f);
                    ggml_set_output(barrier);
                    ggml_build_forward_expand(gf, barrier);
                }
                ggml_build_forward_expand(gf, out[i]);
            }
            ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cuda));
            GGML_ASSERT(ggml_gallocr_alloc_graph(alloc, gf));
            GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(cuda);
            std::vector<float> flat;
            for (int i = 0; i < 6; ++i) {
                auto v = get_tensor_f32(out[i]);
                flat.insert(flat.end(), v.begin(), v.end());
            }
            ggml_gallocr_free(alloc);
            ggml_free(gctx);
            return flat;
        };

        ok &= check_close("exl3_multi_6way_alias", run_multi(false), run_multi(true), 1e-6f, 1e-6f);
        ggml_backend_buffer_free(wbuf);
        ggml_free(wctx);
    }

    // 5b. EXL3 wo(a * b) + static short_conv + ADD(res)
    {
        const int64_t K = 512, C = 512, K_conv = 4;
        ggml_context * wctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
        ggml_tensor * w   = ggml_new_tensor_2d(wctx, t4, K, C);
        ggml_tensor * svh = ggml_new_tensor_1d(wctx, GGML_TYPE_F16, C);
        ggml_tensor * suh = ggml_new_tensor_1d(wctx, GGML_TYPE_F16, K);
        ggml_tensor * a   = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, K, 1);
        ggml_tensor * b   = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, K, 1);
        ggml_tensor * cw  = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, K_conv, C);
        ggml_tensor * res = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, C, 1);
        ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, cuda);
        fill_exl3_random(w, svh, suh, 5200);
        std::vector<float> ha(K), hb(K), hpast((K_conv - 1) * C), hcw(K_conv * C), hres(C);
        fill_f32(ha, 5201, 0.8f); fill_f32(hb, 5202, 0.8f);
        fill_f32(hpast, 5203, 0.6f); fill_f32(hcw, 5204, 0.3f); fill_f32(hres, 5205, 0.5f);
        set_tensor_f32(a, ha); set_tensor_f32(b, hb); set_tensor_f32(cw, hcw); set_tensor_f32(res, hres);

        for (bool past_inplace : { false, true }) {
            auto run_wo = [&](bool block_fusion, std::vector<float> & out_v, std::vector<float> & st_v) {
                ggml_context * gctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
                ggml_tensor * past0 = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, (K_conv - 1) * C, 1);
                ggml_tensor * state = past_inplace ? past0 : ggml_new_tensor_2d(gctx, GGML_TYPE_F32, (K_conv - 1) * C, 1);
                ggml_tensor * prod  = ggml_mul(gctx, a, b);
                if (block_fusion) ggml_set_output(prod);
                ggml_tensor * mm = ggml_mul_mat(gctx, w, prod);
                mm->src[2] = svh;
                mm->src[3] = suh;
                if (block_fusion) ggml_set_output(mm);
                ggml_tensor * pv   = ggml_view_3d(gctx, past0, K_conv - 1, C, 1, (K_conv - 1) * sizeof(float), (K_conv - 1) * C * sizeof(float), 0);
                ggml_tensor * cat  = ggml_concat(gctx, pv, ggml_transpose(gctx, ggml_reshape_3d(gctx, mm, C, 1, 1)), 0);
                ggml_tensor * tail = ggml_view_3d(gctx, cat, K_conv - 1, C, 1, cat->nb[1], cat->nb[2], sizeof(float));
                ggml_tensor * cell = ggml_view_2d(gctx, state, (K_conv - 1) * C, 1, state->nb[1], 0);
                ggml_tensor * cpy  = ggml_cpy(gctx, tail, cell);
                ggml_tensor * conv = ggml_reshape_2d(gctx, ggml_ssm_conv(gctx, cat, cw), C, 1);
                ggml_tensor * sc   = ggml_scale(gctx, ggml_add(gctx, mm, conv), 0.5f);
                ggml_tensor * out  = ggml_add(gctx, res, sc);

                ggml_cgraph * gf = ggml_new_graph(gctx);
                ggml_build_forward_expand(gf, cpy);
                ggml_build_forward_expand(gf, out);
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(gctx, cuda);
                set_tensor_f32(past0, hpast);
                if (!past_inplace) {
                    std::vector<float> z((K_conv - 1) * C, 0.0f);
                    set_tensor_f32(state, z);
                }
                GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
                ggml_backend_synchronize(cuda);
                out_v = get_tensor_f32(out);
                st_v  = get_tensor_f32(state);
                ggml_backend_buffer_free(buf);
                ggml_free(gctx);
            };
            std::vector<float> fo, fs, co, cs;
            run_wo(false, fo, fs);
            run_wo(true,  co, cs);
            char l1[64], l2[64];
            snprintf(l1, sizeof(l1), "exl3_wo_sc_ip%d.out", int(past_inplace));
            snprintf(l2, sizeof(l2), "exl3_wo_sc_ip%d.st",  int(past_inplace));
            ok &= check_close(l1, fo, co, 1e-5f, 1e-5f);
            ok &= check_close(l2, fs, cs, 1e-5f, 1e-5f);
        }
        ggml_backend_buffer_free(wbuf);
        ggml_free(wctx);
    }
    return ok;
}

// ----------------------------------------------------------------------------
// 6. EXL3 4-bit MoE gate+up+SITU and down+moe_reduce_short_conv (exact parity vs unfused)
// ----------------------------------------------------------------------------
static bool test_exl3_moe_decode_fusions(ggml_backend_t cuda) {
    printf("[exl3_moe_decode_fusions]\n");
    if (!exl3_gpu_supported(cuda)) {
        printf("  SKIP [exl3_moe_decode_fusions]: EXL3 unsupported on device\n");
        return true;
    }
    bool ok = true;
    const ggml_type t4 = ggml_exl3_type(4, 2);
    const int64_t K = 512, N = 256, n_exp = 16, n_used = 8, K_conv = 4;
    const float s0 = 0.8f, b0 = 0.05f, s1 = 1.1f, b1 = 0.1f, s2 = 0.7f, b2 = -0.05f, s3 = 0.9f, b3 = 0.02f;

    ggml_context * wctx = ggml_init({ 32 * 1024 * 1024, nullptr, true });
    ggml_tensor * wg    = ggml_new_tensor_3d(wctx, t4, K, N, n_exp);
    ggml_tensor * svhg  = ggml_new_tensor_2d(wctx, GGML_TYPE_F16, N, n_exp);
    ggml_tensor * suhg  = ggml_new_tensor_2d(wctx, GGML_TYPE_F16, K, n_exp);
    ggml_tensor * wu    = ggml_new_tensor_3d(wctx, t4, K, N, n_exp);
    ggml_tensor * svhu  = ggml_new_tensor_2d(wctx, GGML_TYPE_F16, N, n_exp);
    ggml_tensor * suhu  = ggml_new_tensor_2d(wctx, GGML_TYPE_F16, K, n_exp);
    ggml_tensor * wd    = ggml_new_tensor_3d(wctx, t4, N, K, n_exp);
    ggml_tensor * svhd  = ggml_new_tensor_2d(wctx, GGML_TYPE_F16, K, n_exp);
    ggml_tensor * suhd  = ggml_new_tensor_2d(wctx, GGML_TYPE_F16, N, n_exp);
    ggml_tensor * x     = ggml_new_tensor_3d(wctx, GGML_TYPE_F32, K, 1, 1);
    ggml_tensor * ids   = ggml_new_tensor_2d(wctx, GGML_TYPE_I32, n_used, 1);
    ggml_tensor * probs = ggml_new_tensor_3d(wctx, GGML_TYPE_F32, 1, n_used, 1);
    ggml_tensor * cw    = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, K_conv, K);
    ggml_tensor * res   = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, K, 1);
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, cuda);

    fill_exl3_random(wg, svhg, suhg, 6001);
    fill_exl3_random(wu, svhu, suhu, 6002);
    fill_exl3_random(wd, svhd, suhd, 6003);
    std::vector<float> hx(K), hprobs(n_used), hpast((K_conv - 1) * K), hcw(K_conv * K), hres(K);
    std::vector<int32_t> hids = { 0, 1, 3, 5, 8, 10, 12, 15 };
    fill_f32(hx, 6010, 0.7f); fill_f32(hprobs, 6011, 0.3f);
    fill_f32(hpast, 6012, 0.6f); fill_f32(hcw, 6013, 0.3f); fill_f32(hres, 6014, 0.5f);
    set_tensor_f32(x, hx);
    ggml_backend_tensor_set(ids, hids.data(), 0, ggml_nbytes(ids));
    set_tensor_f32(probs, hprobs); set_tensor_f32(cw, hcw); set_tensor_f32(res, hres);

    for (bool past_inplace : { false, true }) {
        auto run_moe = [&](bool block_fusion, std::vector<float> & hid_v, std::vector<float> & out_v, std::vector<float> & st_v) {
            ggml_context * gctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
            ggml_tensor * past0 = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, (K_conv - 1) * K, 1);
            ggml_tensor * state = past_inplace ? past0 : ggml_new_tensor_2d(gctx, GGML_TYPE_F32, (K_conv - 1) * K, 1);

            ggml_tensor * gm = ggml_mul_mat_id(gctx, wg, x, ids);
            gm->src[3] = svhg; gm->src[4] = suhg;
            ggml_tensor * um = ggml_mul_mat_id(gctx, wu, x, ids);
            um->src[3] = svhu; um->src[4] = suhu;
            if (block_fusion) { ggml_set_output(gm); ggml_set_output(um); }
            ggml_tensor * act = ggml_scale_bias(gctx, ggml_tanh(gctx, ggml_scale_bias(gctx, gm, s0, b0)), s1, b1);
            ggml_tensor * sig = ggml_sigmoid(gctx, gm);
            ggml_tensor * lin = ggml_scale_bias(gctx, ggml_tanh(gctx, ggml_scale_bias(gctx, um, s2, b2)), s3, b3);
            ggml_tensor * hid = ggml_mul(gctx, ggml_mul(gctx, act, sig), lin);
            ggml_set_output(hid);

            ggml_tensor * dn = ggml_mul_mat_id(gctx, wd, hid, ids);
            dn->src[3] = svhd; dn->src[4] = suhd;
            if (block_fusion) ggml_set_output(dn);
            ggml_tensor * weighted = ggml_mul(gctx, dn, probs);
            ggml_tensor * acc = ggml_view_2d(gctx, weighted, K, 1, weighted->nb[2], 0);
            for (int e = 1; e < n_used; ++e) {
                acc = ggml_add(gctx, acc, ggml_view_2d(gctx, weighted, K, 1, weighted->nb[2], e * weighted->nb[1]));
            }
            ggml_tensor * pv   = ggml_view_3d(gctx, past0, K_conv - 1, K, 1, (K_conv - 1) * sizeof(float), (K_conv - 1) * K * sizeof(float), 0);
            ggml_tensor * cat  = ggml_concat(gctx, pv, ggml_transpose(gctx, ggml_reshape_3d(gctx, acc, K, 1, 1)), 0);
            ggml_tensor * tail = ggml_view_3d(gctx, cat, K_conv - 1, K, 1, cat->nb[1], cat->nb[2], sizeof(float));
            ggml_tensor * cell = ggml_view_2d(gctx, state, (K_conv - 1) * K, 1, state->nb[1], 0);
            ggml_tensor * cpy  = ggml_cpy(gctx, tail, cell);
            ggml_tensor * conv = ggml_reshape_2d(gctx, ggml_ssm_conv(gctx, cat, cw), K, 1);
            ggml_tensor * sc   = ggml_scale(gctx, ggml_add(gctx, acc, conv), 0.5f);
            ggml_tensor * out  = ggml_add(gctx, res, sc);

            ggml_cgraph * gf = ggml_new_graph(gctx);
            ggml_build_forward_expand(gf, cpy);
            ggml_build_forward_expand(gf, out);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(gctx, cuda);
            set_tensor_f32(past0, hpast);
            if (!past_inplace) {
                std::vector<float> z((K_conv - 1) * K, 0.0f);
                set_tensor_f32(state, z);
            }
            GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(cuda);
            hid_v = get_tensor_f32(hid);
            out_v = get_tensor_f32(out);
            st_v  = get_tensor_f32(state);
            ggml_backend_buffer_free(buf);
            ggml_free(gctx);
        };
        std::vector<float> fh, fo, fs, ch, co, cs;
        run_moe(false, fh, fo, fs);
        run_moe(true,  ch, co, cs);
        char l0[64], l1[64], l2[64];
        snprintf(l0, sizeof(l0), "exl3_moe_situ_ip%d.hid", int(past_inplace));
        snprintf(l1, sizeof(l1), "exl3_moe_down_ip%d.out", int(past_inplace));
        snprintf(l2, sizeof(l2), "exl3_moe_down_ip%d.st",  int(past_inplace));
        ok &= check_close(l0, fh, ch, 1e-6f, 1e-6f);
        ok &= check_close(l1, fo, co, 1e-5f, 1e-5f);
        ok &= check_close(l2, fs, cs, 1e-5f, 1e-5f);
    }

    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
    return ok;
}

// ----------------------------------------------------------------------------
// 7. EXL3 4-bit grouped tensor-core MoE prefill (pairs > 2048, uneven counts + -1 slots)
// ----------------------------------------------------------------------------
static bool test_exl3_grouped_prefill(ggml_backend_t cuda) {
    printf("[exl3_grouped_prefill]\n");
    if (!exl3_gpu_supported(cuda)) {
        printf("  SKIP [exl3_grouped_prefill]: EXL3 unsupported on device\n");
        return true;
    }
    const ggml_type t4 = ggml_exl3_type(4, 2);
    const int64_t K = 256, N = 256, n_exp = 16, n_used = 8, n_tok = 300; // 2400 pairs > EXL3_MOE_PAIRS_MAX(2048)

    ggml_context * wctx = ggml_init({ 32 * 1024 * 1024, nullptr, true });
    ggml_tensor * w   = ggml_new_tensor_3d(wctx, t4, K, N, n_exp);
    ggml_tensor * svh = ggml_new_tensor_2d(wctx, GGML_TYPE_F16, N, n_exp);
    ggml_tensor * suh = ggml_new_tensor_2d(wctx, GGML_TYPE_F16, K, n_exp);
    ggml_tensor * x   = ggml_new_tensor_3d(wctx, GGML_TYPE_F32, K, 1, n_tok);
    ggml_tensor * ids = ggml_new_tensor_2d(wctx, GGML_TYPE_I32, n_used, n_tok);
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, cuda);
    fill_exl3_random(w, svh, suh, 7001);

    std::vector<float> hx(K * n_tok);
    fill_f32(hx, 7002, 0.7f);
    set_tensor_f32(x, hx);

    // Construct skewed expert routing (0, 1, 33, 150, 299, 300 tokens across experts + foreign -1 slots)
    std::vector<int32_t> hids(n_used * n_tok);
    for (int64_t t = 0; t < n_tok; ++t) {
        for (int64_t s = 0; s < n_used; ++s) {
            if (s == 0) hids[t * n_used + s] = 0;                       // 300 tokens -> tests multi-tile BM split
            else if (s == 1) hids[t * n_used + s] = (t < 33) ? 1 : 2;   // 33 and 267 tokens
            else if (s == 2) hids[t * n_used + s] = (t == 0) ? 3 : 4;   // 1 and 299 tokens
            else if (s == 3) hids[t * n_used + s] = (t % 2) ? 5 : 6;    // 150 each
            else if (s == 7 && (t % 5 == 0)) hids[t * n_used + s] = -1; // foreign expert slot
            else hids[t * n_used + s] = int32_t(7 + ((t + s) % 8));     // experts 7..14; expert 15 gets 0 tokens
        }
    }
    ggml_backend_tensor_set(ids, hids.data(), 0, ggml_nbytes(ids));

    // Run grouped prefill via MUL_MAT_ID (2400 pairs)
    std::vector<float> grouped_out;
    {
        ggml_context * gctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
        ggml_tensor * y = ggml_mul_mat_id(gctx, w, x, ids);
        y->src[3] = svh;
        y->src[4] = suh;
        ggml_cgraph * gf = ggml_new_graph(gctx);
        ggml_build_forward_expand(gf, y);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(gctx, cuda);
        GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(cuda);
        grouped_out = get_tensor_f32(y);
        ggml_backend_buffer_free(buf);
        ggml_free(gctx);
    }

    // Reference: run individual dense MUL_MAT per expert on 16 sampled tokens spanning start, middle, and tail
    const int64_t sample_toks[16] = { 0, 1, 2, 5, 15, 31, 32, 33, 63, 64, 127, 128, 199, 255, 298, 299 };
    std::vector<float> ref_slice, grp_slice;
    {
        ggml_context * gctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
        ggml_tensor * x16 = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, K, 16);
        ggml_tensor * y_e[16];
        ggml_cgraph * gf = ggml_new_graph(gctx);
        for (int64_t e = 0; e < n_exp; ++e) {
            ggml_tensor * we = ggml_view_2d(gctx, w, K, N, w->nb[1], e * w->nb[2]);
            ggml_tensor * sv = ggml_view_1d(gctx, svh, N, e * svh->nb[1]);
            ggml_tensor * su = ggml_view_1d(gctx, suh, K, e * suh->nb[1]);
            y_e[e] = ggml_mul_mat(gctx, we, x16);
            y_e[e]->src[2] = sv;
            y_e[e]->src[3] = su;
            ggml_set_output(y_e[e]);
            ggml_build_forward_expand(gf, y_e[e]);
        }
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(gctx, cuda);
        std::vector<float> hx16(16 * K);
        for (int64_t j = 0; j < 16; ++j) {
            memcpy(&hx16[j * K], &hx[sample_toks[j] * K], K * sizeof(float));
        }
        set_tensor_f32(x16, hx16);
        GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(cuda);
        std::vector<std::vector<float>> all_e(n_exp);
        for (int64_t e = 0; e < n_exp; ++e) all_e[e] = get_tensor_f32(y_e[e]);
        for (int64_t j = 0; j < 16; ++j) {
            const int64_t t = sample_toks[j];
            for (int64_t s = 0; s < n_used; ++s) {
                const int32_t e = hids[t * n_used + s];
                if (e < 0) continue; // foreign slot is zeroed by caller window, not MUL_MAT_ID
                const size_t goff = size_t(t * n_used + s) * N;
                grp_slice.insert(grp_slice.end(), grouped_out.begin() + goff, grouped_out.begin() + goff + N);
                ref_slice.insert(ref_slice.end(), all_e[e].begin() + j * N, all_e[e].begin() + (j + 1) * N);
            }
        }
        ggml_backend_buffer_free(buf);
        ggml_free(gctx);
    }

    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
    return check_close("exl3_grouped_prefill_vs_dense_mm", grp_slice, ref_slice, 5e-3f, 5e-3f);
}

// ----------------------------------------------------------------------------
// 8. Loop-ctrl split-K=3 single & batch3 (T=1, n=2304, rank=64)
// ----------------------------------------------------------------------------
static bool test_loop_ctrl_split3(ggml_backend_t cuda, ggml_backend_t cpu) {
    printf("[loop_ctrl_split3]\n");
    const int64_t N = 2304, R = 64;
    std::vector<float> hx(N), hd[3], hu[3], hb[3];
    fill_f32(hx, 8001, 0.8f);
    for (int j = 0; j < 3; ++j) {
        hd[j].resize(N * R); hu[j].resize(R * N); hb[j].resize(N);
        fill_f32(hd[j], 8010 + j, 0.15f);
        fill_f32(hu[j], 8020 + j, 0.15f);
        fill_f32(hb[j], 8030 + j, 0.5f);
    }

    auto run_single = [&](ggml_backend_t be) {
        ggml_context * ctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
        ggml_tensor * x  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N, 1);
        ggml_tensor * wd = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N, R);
        ggml_tensor * wu = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, R, N);
        ggml_tensor * wb = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, N);
        ggml_tensor * g  = ggml_silu(ctx, ggml_mul_mat(ctx, wd, x));
        ggml_tensor * y  = ggml_mul(ctx, x, ggml_add(ctx, ggml_mul_mat(ctx, wu, g), wb));
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, y);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        set_tensor_f32(x, hx); set_tensor_f32(wd, hd[0]); set_tensor_f32(wu, hu[0]); set_tensor_f32(wb, hb[0]);
        GGML_ASSERT(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(be);
        auto out = get_tensor_f32(y);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return out;
    };

    auto run_batch3 = [&](ggml_backend_t be) {
        ggml_context * ctx = ggml_init({ 32 * 1024 * 1024, nullptr, true });
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N, 1);
        ggml_tensor * wd[3], * wu[3], * wb[3], * y[3];
        ggml_cgraph * gf = ggml_new_graph(ctx);
        for (int j = 0; j < 3; ++j) {
            wd[j] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N, R);
            wu[j] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, R, N);
            wb[j] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, N);
            ggml_tensor * g = ggml_silu(ctx, ggml_mul_mat(ctx, wd[j], x));
            y[j] = ggml_mul(ctx, x, ggml_add(ctx, ggml_mul_mat(ctx, wu[j], g), wb[j]));
            ggml_set_output(y[j]);
            ggml_build_forward_expand(gf, y[j]);
        }
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        set_tensor_f32(x, hx);
        for (int j = 0; j < 3; ++j) {
            set_tensor_f32(wd[j], hd[j]); set_tensor_f32(wu[j], hu[j]); set_tensor_f32(wb[j], hb[j]);
        }
        GGML_ASSERT(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(be);
        std::vector<float> flat;
        for (int j = 0; j < 3; ++j) {
            auto v = get_tensor_f32(y[j]);
            flat.insert(flat.end(), v.begin(), v.end());
        }
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return flat;
    };

    bool ok = true;
    ok &= check_close("loop_ctrl_single_split3", run_single(cuda), run_single(cpu), 1e-4f, 1e-4f);
    ok &= check_close("loop_ctrl_batch3_split3", run_batch3(cuda), run_batch3(cpu), 1e-4f, 1e-4f);
    return ok;
}

// ----------------------------------------------------------------------------
// 9. Parallel prefill moe_reduce_short_conv & short_conv_kv_d128 (Ts=64, S=1/2)
// ----------------------------------------------------------------------------
static bool test_prefill_short_conv_parallel(ggml_backend_t cuda, ggml_backend_t cpu) {
    printf("[prefill_short_conv_parallel]\n");
    bool ok = true;
    const int64_t Ts = 64, K_conv = 4;

    // 9a. moe_reduce_short_conv_f32 multi-run prefill (Ts=64, S=1 and S=2, has_res=0/1)
    for (int64_t S : { 1, 2 }) {
        for (bool with_res : { true, false }) {
            const int64_t C = 512, n_used = 8;
            std::vector<float> h_dn(C * n_used * Ts * S), h_pr(n_used * Ts * S);
            std::vector<float> h_past((K_conv - 1) * C * S), h_cw(K_conv * C), h_res(C * Ts * S);
            fill_f32(h_dn, 9001 + uint32_t(S), 0.4f);
            fill_f32(h_pr, 9002 + uint32_t(S), 0.25f);
            fill_f32(h_past, 9003, 0.5f);
            fill_f32(h_cw, 9004, 0.3f);
            fill_f32(h_res, 9005, 0.5f);

            auto run = [&](ggml_backend_t be, std::vector<float> & out_v, std::vector<float> & st_v) {
                ggml_context * ctx = ggml_init({ 32 * 1024 * 1024, nullptr, true });
                ggml_tensor * dn    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, C, n_used, Ts * S);
                ggml_tensor * probs = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, n_used, Ts * S);
                ggml_tensor * past0 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (K_conv - 1) * C, S);
                ggml_tensor * state = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (K_conv - 1) * C, S);
                ggml_tensor * cw    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K_conv, C);
                ggml_tensor * res   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C, Ts * S);

                ggml_tensor * weighted = ggml_mul(ctx, dn, probs);
                ggml_tensor * acc = ggml_view_2d(ctx, weighted, C, Ts * S, weighted->nb[2], 0);
                for (int e = 1; e < n_used; ++e) {
                    acc = ggml_add(ctx, acc, ggml_view_2d(ctx, weighted, C, Ts * S, weighted->nb[2], e * weighted->nb[1]));
                }
                ggml_tensor * pv   = ggml_view_3d(ctx, past0, K_conv - 1, C, S, (K_conv - 1) * sizeof(float), (K_conv - 1) * C * sizeof(float), 0);
                ggml_tensor * cat  = ggml_concat(ctx, pv, ggml_transpose(ctx, ggml_reshape_3d(ctx, acc, C, Ts, S)), 0);
                ggml_tensor * tail = ggml_view_3d(ctx, cat, K_conv - 1, C, S, cat->nb[1], cat->nb[2], Ts * sizeof(float));
                ggml_tensor * cell = ggml_view_2d(ctx, state, (K_conv - 1) * C, S, state->nb[1], 0);
                ggml_tensor * cpy  = ggml_cpy(ctx, tail, cell);
                ggml_tensor * conv = ggml_reshape_2d(ctx, ggml_ssm_conv(ctx, cat, cw), C, Ts * S);
                ggml_tensor * sc   = ggml_scale(ctx, ggml_add(ctx, acc, conv), 0.5f);
                ggml_tensor * out  = with_res ? ggml_add(ctx, res, sc) : sc;

                ggml_cgraph * gf = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, cpy);
                ggml_build_forward_expand(gf, out);
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
                set_tensor_f32(dn, h_dn); set_tensor_f32(probs, h_pr);
                set_tensor_f32(past0, h_past); set_tensor_f32(cw, h_cw); set_tensor_f32(res, h_res);
                std::vector<float> z((K_conv - 1) * C * S, 0.0f);
                set_tensor_f32(state, z);
                GGML_ASSERT(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS);
                ggml_backend_synchronize(be);
                out_v = get_tensor_f32(out);
                st_v  = get_tensor_f32(state);
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
            };
            std::vector<float> ro, rs, go, gs;
            run(cpu, ro, rs);
            run(cuda, go, gs);
            char l1[64], l2[64];
            snprintf(l1, sizeof(l1), "prefill_moe_sc_S%d_r%d.out", int(S), int(with_res));
            snprintf(l2, sizeof(l2), "prefill_moe_sc_S%d_r%d.st",  int(S), int(with_res));
            ok &= check_close(l1, go, ro, 1e-4f, 1e-4f);
            ok &= check_close(l2, gs, rs, 1e-4f, 1e-4f);
        }
    }

    // 9b. short_conv_kv_f32_d128 multi-run prefill (Ts=64, S=1 and S=2, has_dyn=0/1)
    for (int64_t S : { 1, 2 }) {
        for (bool has_dyn : { false, true }) {
            const int64_t H = 8, D = 128, C = H * D;
            std::vector<float> h_cur(C * Ts * S), h_past((K_conv - 1) * C * S), h_cw(K_conv * C);
            std::vector<float> h_nw(D), h_dw(K_conv * C * Ts * S);
            fill_f32(h_cur, 9101 + uint32_t(S), 0.6f);
            fill_f32(h_past, 9102, 0.5f);
            fill_f32(h_cw, 9103, 0.3f);
            fill_f32(h_nw, 9104, 0.8f);
            fill_f32(h_dw, 9105, 0.25f);

            auto run = [&](ggml_backend_t be, std::vector<float> & out_v, std::vector<float> & st_v) {
                ggml_context * ctx = ggml_init({ 32 * 1024 * 1024, nullptr, true });
                ggml_tensor * cur   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C, Ts * S);
                ggml_tensor * past0 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (K_conv - 1) * C, S);
                ggml_tensor * state = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (K_conv - 1) * C, S);
                ggml_tensor * cw    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K_conv, C);
                ggml_tensor * nw    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D);
                ggml_tensor * dw    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K_conv, C, Ts * S);

                ggml_tensor * pv   = ggml_view_3d(ctx, past0, K_conv - 1, C, S, (K_conv - 1) * sizeof(float), (K_conv - 1) * C * sizeof(float), 0);
                ggml_tensor * cat  = ggml_concat(ctx, pv, ggml_transpose(ctx, ggml_reshape_3d(ctx, cur, C, Ts, S)), 0);
                ggml_tensor * tail = ggml_view_3d(ctx, cat, K_conv - 1, C, S, cat->nb[1], cat->nb[2], Ts * sizeof(float));
                ggml_tensor * cell = ggml_view_2d(ctx, state, (K_conv - 1) * C, S, state->nb[1], 0);
                ggml_tensor * cpy  = ggml_cpy(ctx, tail, cell);
                ggml_tensor * conv = ggml_reshape_2d(ctx, ggml_ssm_conv(ctx, cat, cw), C, Ts * S);
                if (has_dyn) {
                    ggml_tensor * w4   = ggml_view_4d(ctx, cat, K_conv, C, Ts, S, cat->nb[1], sizeof(float), cat->nb[2], 0);
                    ggml_tensor * w3   = ggml_reshape_3d(ctx, ggml_cont(ctx, w4), K_conv, C, Ts * S);
                    ggml_tensor * dconv = ggml_reshape_2d(ctx, ggml_sum_rows(ctx, ggml_mul(ctx, w3, dw)), C, Ts * S);
                    conv = ggml_add(ctx, conv, dconv);
                }
                ggml_tensor * sc = ggml_scale(ctx, ggml_add(ctx, cur, conv), 0.5f);
                ggml_tensor * r3 = ggml_reshape_3d(ctx, sc, D, H, Ts * S);
                ggml_tensor * out = ggml_mul(ctx, ggml_rms_norm(ctx, r3, 1e-6f), nw);

                ggml_cgraph * gf = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, cpy);
                ggml_build_forward_expand(gf, out);
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
                set_tensor_f32(cur, h_cur); set_tensor_f32(past0, h_past);
                set_tensor_f32(cw, h_cw); set_tensor_f32(nw, h_nw); set_tensor_f32(dw, h_dw);
                std::vector<float> z((K_conv - 1) * C * S, 0.0f);
                set_tensor_f32(state, z);
                GGML_ASSERT(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS);
                ggml_backend_synchronize(be);
                out_v = get_tensor_f32(out);
                st_v  = get_tensor_f32(state);
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
            };
            std::vector<float> ro, rs, go, gs;
            run(cpu, ro, rs);
            run(cuda, go, gs);
            char l1[64], l2[64];
            snprintf(l1, sizeof(l1), "prefill_kv_sc_S%d_d%d.out", int(S), int(has_dyn));
            snprintf(l2, sizeof(l2), "prefill_kv_sc_S%d_d%d.st",  int(S), int(has_dyn));
            ok &= check_close(l1, go, ro, 1e-4f, 1e-4f);
            ok &= check_close(l2, gs, rs, 1e-4f, 1e-4f);
        }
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
    if (want("rms_norm_mul_vec4"))         ok &= test_rms_norm_mul_vec4(cuda, cpu);
    if (want("bf16_f16_moe_fusions"))      ok &= test_bf16_f16_moe_fusions(cuda, cpu);
    if (want("mmvq_multi_mixed_alias"))    ok &= test_mmvq_multi_mixed_and_alias(cuda, cpu);
    if (want("mmvq_moe_down_sc"))          ok &= test_mmvq_moe_down_sc(cuda, cpu);
    if (want("exl3_dense_fusions"))        ok &= test_exl3_dense_fusions(cuda);
    if (want("exl3_moe_decode_fusions"))   ok &= test_exl3_moe_decode_fusions(cuda);
    if (want("exl3_grouped_prefill"))      ok &= test_exl3_grouped_prefill(cuda);
    if (want("loop_ctrl_split3"))          ok &= test_loop_ctrl_split3(cuda, cpu);
    if (want("prefill_short_conv"))        ok &= test_prefill_short_conv_parallel(cuda, cpu);

    ggml_backend_free(cpu);
    ggml_backend_free(cuda);

    if (ran == 0) {
        fprintf(stderr, "ERROR: unknown --case '%s'\n", only_case.c_str());
        return 1;
    }

    printf("%s\n", ok ? "ALL PASS" : "FAILED");
    return ok ? 0 : 1;
}
