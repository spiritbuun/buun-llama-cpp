// Targeted CUDA regression tests for Inkling-2 Wave-3 optimizations (R2 comprehensive suite):
//  1. rms_norm_mul_bcast_f32: bit-exact parity vs unfused CUDA (incl. Astra's adversarial vector), aligned, in-place, scalar fallback
//  2. BF16/F16 MoE gate_up+SITU and down+moe_reduce_short_conv: exact CUDA-vs-CUDA parity with non-representable F32 inputs, scale_table, ne11=2 repeats
//  3. Mixed-type mmvq_multi + real WEIGHTS buffer + contiguous graph + verified gallocr dead-input aliasing + shifted partial sig/last refusal
//  4. q8_cache transient stack descriptor (FP8 fake-quant) + warm hit invalidation on overwrite
//  5. Quantized mmvq_moe_down_reduce_short_conv (Q5_0, Q5_1, Q8_0, Q3_K, Q4_K, Q6_K) incl. ne11=2 repeats
//  6. EXL3 dense fusions: 6-way exl3_multi with real WEIGHTS buffer + verified dead-input aliasing + differently-sized projections + 1-float-offset view refusal; exl3_mul_in + short_conv
//  7. EXL3 MoE decode fusions + top-8/2-row repeats (gate_up+SITU, down+sc, plain MUL_MAT_ID) + aligned/unaligned pitched row views
//  8. Negative expert IDs & distinct/shared scale_ids: SITU(0,0)!=0 contract (BF16/F16/EXL3) + masked scale_table gather (BF16/F16/Q4_K/EXL3)
//  9. Release-mode host counting sort in ggml_cuda_mul_mat_id: out-of-range positive IDs, negative IDs, duplicate IDs within a row
// 10. EXL3 grouped tensor-core MoE prefill: pairs > 2048 skewed routing (INT8 m_e=1..16 AND FP16 m_e=17..300) vs exact per-expert batch oracle
// 11. Real Inkling-2 loop_ctrl split-K=3 (n=2304, rank=64, T=1): observable gate output, external gate reader, and batch3 (+ post-norm)
// 12. Parallel prefill moe_reduce_short_conv (Ts=64, S=1/2) and REAL short_conv_kv_d128 (K/V SET_ROWS tails, F16/F32 KV, dyn=0/1, rollback kw=4)
// 13. EXL3 counter block init across aborted CUDA graph capture (poisoned buffer on stream 0 + fresh sibling stream 1)

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-backend-moe-cache.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"
#include "ggml-cuda/common.cuh"
#include "ggml-moe-store.h"
#include "test-exl3-gpu-common.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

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

static std::vector<uint8_t> get_tensor_bytes(const ggml_tensor * t) {
    std::vector<uint8_t> out(ggml_nbytes(t));
    ggml_backend_tensor_get(t, out.data(), 0, out.size());
    return out;
}

static bool tensors_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * pa = (const char *) a->data;
    const char * pb = (const char *) b->data;
    return pa < pb + ggml_nbytes(b) && pb < pa + ggml_nbytes(a);
}

static int find_node_idx(const ggml_cgraph * gf, const ggml_tensor * t) {
    for (int i = 0; i < gf->n_nodes; ++i) {
        if (gf->nodes[i] == t) {
            return i;
        }
    }
    return -1;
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

static bool check_bit_exact(const char * label, const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size()) {
        fprintf(stderr, "FAIL [%s]: size mismatch %zu vs %zu\n", label, a.size(), b.size());
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        uint32_t ua = 0, ub = 0;
        memcpy(&ua, &a[i], sizeof(ua));
        memcpy(&ub, &b[i], sizeof(ub));
        if (ua != ub) {
            fprintf(stderr, "FAIL [%s]: bit mismatch at %zu: fused=%g (0x%08x) unfused=%g (0x%08x)\n",
                    label, i, a[i], ua, b[i], ub);
            return false;
        }
    }
    printf("  PASS [%s]: %zu elems, bit-exact (0 ULP)\n", label, a.size());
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
// 1. rms_norm_mul_bcast_f32: bit-exact vs unfused CUDA (incl. Astra's adversarial vector)
// ----------------------------------------------------------------------------
static bool test_rms_norm_mul_vec4(ggml_backend_t cuda, ggml_backend_t cpu) {
    printf("[rms_norm_mul_vec4]\n");
    bool ok = true;
    struct cfg { int64_t ncols; int64_t nrows; bool inplace; bool adversarial; const char * name; };
    const cfg cfgs[] = {
        { 512,  1, false, true,  "norm_mul_512_adversarial" },
        { 2304, 1, false, true,  "norm_mul_2304_adversarial" },
        { 2304, 1, false, false, "norm_mul_2304x1" },
        { 2304, 8, false, false, "norm_mul_2304x8" },
        { 3072, 2, false, false, "norm_mul_3072x2" },
        { 512,  4, true,  false, "norm_mul_512x4_inplace" },
        { 514,  3, false, false, "norm_mul_514x3_scalar_fallback" },
    };
    for (const auto & c : cfgs) {
        std::vector<float> hx(c.ncols * c.nrows), hw(c.ncols);
        if (c.adversarial) {
            for (int64_t r = 0; r < c.nrows; ++r) {
                for (int64_t i = 0; i < c.ncols; ++i) {
                    hx[r * c.ncols + i] = (i == 0) ? 4096.0f : ((i % 20 < 5) ? 1.0f : 0.0f);
                }
            }
            for (int64_t i = 0; i < c.ncols; ++i) {
                hw[i] = 1.0f + 0.001f * float(i % 17);
            }
        } else {
            fill_f32(hx, 1001 + uint32_t(c.ncols), 1.0f);
            fill_f32(hw, 1002 + uint32_t(c.nrows), 0.7f);
        }
        auto run = [&](ggml_backend_t be, bool block_fusion) {
            ggml_context * ctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
            ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.ncols, c.nrows);
            ggml_tensor * w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, c.ncols);
            ggml_tensor * n = c.inplace ? ggml_rms_norm_inplace(ctx, x, 1e-6f) : ggml_rms_norm(ctx, x, 1e-6f);
            if (block_fusion) {
                ggml_set_output(n);
            }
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
        auto gpu_fused   = run(cuda, false);
        auto gpu_unfused = run(cuda, true);
        auto cpu_ref     = run(cpu,  false);
        std::string l_bit = std::string(c.name) + ".vs_unfused_cuda";
        std::string l_cpu = std::string(c.name) + ".vs_cpu";
        ok &= check_bit_exact(l_bit.c_str(), gpu_fused, gpu_unfused);
        ok &= check_close(l_cpu.c_str(), gpu_fused, cpu_ref, 1e-4f, 1e-4f);
    }
    return ok;
}

// ----------------------------------------------------------------------------
// 2. BF16 & F16 MoE gate_up+SITU and down_exps+moe_reduce_short_conv
//    Exact CUDA-vs-CUDA oracles with non-representable F32 inputs, scale_table, and ne11=2 repeats
// ----------------------------------------------------------------------------
static bool test_bf16_f16_moe_fusions(ggml_backend_t cuda, ggml_backend_t cpu) {
    printf("[bf16_f16_moe_fusions]\n");
    bool ok = true;
    const int64_t K = 512, N = 256, n_exp = 16, n_used = 8, K_conv = 4;
    const float s0 = 0.8f, b0 = 0.05f, s1 = 1.1f, b1 = 0.1f, s2 = 0.7f, b2 = -0.05f, s3 = 0.9f, b3 = 0.02f;

    std::vector<float> h_wgu(K * (2 * N) * n_exp), h_wd(N * K * n_exp);
    std::vector<float> h_probs(n_used), h_past((K_conv - 1) * K), h_cw(K_conv * K), h_res(K), h_stbl(n_exp);
    std::vector<int32_t> h_ids = { 1, 3, 5, 7, 9, 11, 13, 15 };
    fill_f32(h_wgu, 2001, 0.2f);
    fill_f32(h_wd,  2002, 0.2f);
    fill_f32(h_probs, 2004, 0.25f);
    fill_f32(h_past,  2005, 0.5f);
    fill_f32(h_cw,    2006, 0.3f);
    fill_f32(h_res,   2007, 0.5f);
    for (int64_t e = 0; e < n_exp; ++e) {
        h_stbl[e] = 0.3712345f + 0.0831337f * float(e);
    }

    for (ggml_type wtype : { GGML_TYPE_BF16, GGML_TYPE_F16 }) {
        for (int64_t ne11 : { 1, 2 }) {
            // Non-representable F32 activations between BF16/F16 values (Finding 7)
            std::vector<float> h_x(K * ne11);
            for (int64_t i = 0; i < K * ne11; ++i) {
                h_x[i] = ((i % 2) ? 1.0f : -1.0f) * (0.1234567f + 0.0013371f * float(i % 97));
            }
            for (bool use_scale_table : { false, true }) {
                for (bool past_inplace : { false, true }) {
                    if (ne11 == 2 && past_inplace) continue; // keep matrix crisp
                    const bool with_res = !past_inplace;
                    auto run = [&](ggml_backend_t be, bool block_fusion,
                            std::vector<float> & hid_v, std::vector<float> & out_v, std::vector<float> & st_v) {
                        ggml_context * wctx = ggml_init({ 32 * 1024 * 1024, nullptr, true });
                        ggml_tensor * wgu = ggml_new_tensor_3d(wctx, wtype, K, 2 * N, n_exp);
                        ggml_tensor * wd  = ggml_new_tensor_3d(wctx, wtype, N, K, n_exp);
                        ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, be);
                        ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                        set_tensor_f32(wgu, h_wgu);
                        set_tensor_f32(wd,  h_wd);

                        ggml_context * ctx = ggml_init({ 32 * 1024 * 1024, nullptr, true });
                        ggml_tensor * x     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, ne11, 1);
                        ggml_tensor * ids   = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, 1);
                        ggml_tensor * probs = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, n_used, 1);
                        ggml_tensor * stbl  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_exp);
                        ggml_tensor * past0 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (K_conv - 1) * K, 1);
                        ggml_tensor * state = past_inplace ? past0 : ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (K_conv - 1) * K, 1);
                        ggml_tensor * cw    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K_conv, K);
                        ggml_tensor * res   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, 1);

                        // Merged gate_up + Inkling-2 SITU
                        ggml_tensor * gu = ggml_mul_mat_id(ctx, wgu, x, ids);
                        if (block_fusion) ggml_set_output(gu);
                        ggml_tensor * gate = ggml_view_3d(ctx, gu, N, n_used, 1, gu->nb[1], gu->nb[2], 0);
                        ggml_tensor * up   = ggml_view_3d(ctx, gu, N, n_used, 1, gu->nb[1], gu->nb[2], N * sizeof(float));
                        ggml_tensor * act  = ggml_scale_bias(ctx, ggml_tanh(ctx, ggml_scale_bias(ctx, gate, s0, b0)), s1, b1);
                        ggml_tensor * sig  = ggml_sigmoid(ctx, gate);
                        ggml_tensor * lin  = ggml_scale_bias(ctx, ggml_tanh(ctx, ggml_scale_bias(ctx, up, s2, b2)), s3, b3);
                        ggml_tensor * hid  = ggml_mul(ctx, ggml_mul(ctx, act, sig), lin);
                        ggml_set_output(hid);

                        // down_exps + optional scale_table + weighted reduction + static short_conv [+ residual]
                        ggml_tensor * dn = ggml_mul_mat_id(ctx, wd, hid, ids);
                        if (block_fusion) ggml_set_output(dn);
                        ggml_tensor * cur = dn;
                        if (use_scale_table) {
                            ggml_tensor * srsh = ggml_reshape_3d(ctx, stbl, 1, n_exp, 1);
                            ggml_tensor * srep = ggml_repeat(ctx, srsh, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, n_exp, 1));
                            ggml_tensor * sget = ggml_get_rows(ctx, srep, ids);
                            cur = ggml_mul(ctx, cur, sget);
                        }
                        ggml_tensor * weighted = ggml_mul(ctx, cur, probs);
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
                        set_tensor_f32(x, h_x);
                        ggml_backend_tensor_set(ids, h_ids.data(), 0, ggml_nbytes(ids));
                        set_tensor_f32(probs, h_probs);
                        set_tensor_f32(stbl,  h_stbl);
                        set_tensor_f32(past0, h_past);
                        if (!past_inplace) {
                            std::vector<float> z((K_conv - 1) * K, 0.0f);
                            set_tensor_f32(state, z);
                        }
                        set_tensor_f32(cw, h_cw);
                        set_tensor_f32(res, h_res);
                        GGML_ASSERT(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS);
                        ggml_backend_synchronize(be);
                        hid_v = get_tensor_f32(hid);
                        out_v = get_tensor_f32(out);
                        st_v  = get_tensor_f32(state);
                        ggml_backend_buffer_free(buf);
                        ggml_free(ctx);
                        ggml_backend_buffer_free(wbuf);
                        ggml_free(wctx);
                    };
                    std::vector<float> fh, fo, fs, uh, uo, us;
                    run(cuda, false, fh, fo, fs);
                    run(cuda, true,  uh, uo, us);
                    char l0[96], l1[96], l2[96];
                    snprintf(l0, sizeof(l0), "%s_moe_r%d_st%d_ip%d.hid_vs_cuda", ggml_type_name(wtype), int(ne11), int(use_scale_table), int(past_inplace));
                    snprintf(l1, sizeof(l1), "%s_moe_r%d_st%d_ip%d.out_vs_cuda", ggml_type_name(wtype), int(ne11), int(use_scale_table), int(past_inplace));
                    snprintf(l2, sizeof(l2), "%s_moe_r%d_st%d_ip%d.st_vs_cuda",  ggml_type_name(wtype), int(ne11), int(use_scale_table), int(past_inplace));
                    // Owner-approved pure-absolute FP32 reduction-order tolerance contract (<= 1e-4, rtol=0):
                    // ne11==1 matches NVIDIA mmf (T-rounded activations, F32 accum; scalar/subwarp vs MMA reduction order);
                    // ne11==2 declines mmvf_moe_gate_up_situ -> hid is bit-exact (0 ULP) vs unfused CUDA!
                    // (down_exps receives hid with ne11==n_used==8, which legitimately fuses via mmvf_moe_down_sc.)
                    if (ne11 == 2) {
                        ok &= check_bit_exact(l0, fh, uh);
                        ok &= check_close(l1, fo, uo, 1e-4f, 0.0f);
                        ok &= check_close(l2, fs, us, 1e-4f, 0.0f);
                    } else {
                        ok &= check_close(l0, fh, uh, 1e-4f, 0.0f);
                        ok &= check_close(l1, fo, uo, 1e-4f, 0.0f);
                        ok &= check_close(l2, fs, us, 1e-4f, 0.0f);
                    }
                    if (ne11 == 1 && !use_scale_table && !past_inplace) {
                        std::vector<float> ch, co, cs;
                        run(cpu, false, ch, co, cs);
                        char lc[96];
                        snprintf(lc, sizeof(lc), "%s_moe.out_vs_cpu", ggml_type_name(wtype));
                        ok &= check_close(lc, fo, co, 2e-2f, 2e-2f);
                    }
                }
            }
        }
    }
    return ok;
}

// ----------------------------------------------------------------------------
// 3. Mixed-type mmvq_multi + real WEIGHTS + contiguous nodes + verified dead-input alias
//    + shifted partial overlap between sig and last refusal
// ----------------------------------------------------------------------------
static bool test_mmvq_multi_mixed_and_alias(ggml_backend_t cuda, ggml_backend_t cpu) {
    printf("[mmvq_multi_mixed_and_alias]\n");
    bool ok = true;
    const int64_t K = 512;
    const ggml_type types[5] = { GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_Q3_K, GGML_TYPE_Q8_0, GGML_TYPE_Q5_0 };
    const int64_t   ns[5]    = { 256, 128, 128, 512, 512 };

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
        ggml_context * ictx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
        ggml_context * gctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
        ggml_tensor * w[5];
        for (int i = 0; i < 5; ++i) {
            w[i] = ggml_new_tensor_2d(wctx, types[i], K, ns[i]);
        }
        ggml_tensor * x0_in = ggml_new_tensor_2d(ictx, GGML_TYPE_F32, K, 1);
        ggml_tensor * x1_in = ggml_new_tensor_2d(ictx, GGML_TYPE_F32, K, 1);
        ggml_tensor * x2_in = ggml_new_tensor_2d(ictx, GGML_TYPE_F32, K, 1);

        // Expand input producers FIRST so the 5 MUL_MATs are strictly contiguous in gf->nodes!
        ggml_tensor * t0 = ggml_scale(gctx, x0_in, 1.0f);
        ggml_tensor * t1 = ggml_scale(gctx, x1_in, 1.0f);
        ggml_tensor * t2 = ggml_scale(gctx, x2_in, 1.0f);
        if (block_fusion) {
            ggml_set_output(t0); ggml_set_output(t1); ggml_set_output(t2);
        }

        ggml_tensor * y0 = ggml_mul_mat(gctx, w[0], t1); // t1 dies here -> gallocr reuses t1 for y3/m4/y4
        ggml_tensor * y1 = ggml_mul_mat(gctx, w[1], t2); // t2 dies here
        ggml_tensor * y2 = ggml_mul_mat(gctx, w[2], t0);
        ggml_tensor * y3 = ggml_mul_mat(gctx, w[3], t0);
        ggml_tensor * m4 = ggml_mul_mat(gctx, w[4], t0);
        if (block_fusion) ggml_set_output(m4);
        ggml_tensor * y4 = ggml_sigmoid(gctx, m4);
        ggml_set_output(y0); ggml_set_output(y1); ggml_set_output(y2);
        ggml_set_output(y3); ggml_set_output(y4);

        ggml_cgraph * gf = ggml_new_graph(gctx);
        ggml_build_forward_expand(gf, t0);
        ggml_build_forward_expand(gf, t1);
        ggml_build_forward_expand(gf, t2);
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
        ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_buffer_t ibuf = ggml_backend_alloc_ctx_tensors(ictx, be);
        ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
        GGML_ASSERT(ggml_gallocr_alloc_graph(alloc, gf));

        if (!block_fusion && be == cuda) {
            const int i0 = find_node_idx(gf, y0);
            const int i1 = find_node_idx(gf, y1);
            const int i2 = find_node_idx(gf, y2);
            const int i3 = find_node_idx(gf, y3);
            const int i4 = find_node_idx(gf, m4);
            const int i5 = find_node_idx(gf, y4);
            GGML_ASSERT(i0 >= 0 && i1 == i0 + 1 && i2 == i0 + 2 && i3 == i0 + 3 && i4 == i0 + 4 && i5 == i0 + 5);
            const bool aliased = tensors_overlap(t1, y2) || tensors_overlap(t1, y3) || tensors_overlap(t1, m4) || tensors_overlap(t1, y4) ||
                                 tensors_overlap(t2, y2) || tensors_overlap(t2, y3) || tensors_overlap(t2, m4) || tensors_overlap(t2, y4);
            GGML_ASSERT(aliased && "expected gallocr dead-input aliasing in mmvq_multi fixture");
        }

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
        ggml_backend_buffer_free(ibuf);
        ggml_backend_buffer_free(wbuf);
        ggml_free(gctx);
        ggml_free(ictx);
        ggml_free(wctx);
        return flat;
    };

    auto gpu_fused   = run(cuda, false);
    auto gpu_unfused = run(cuda, true);
    auto cpu_ref     = run(cpu,  false);
    ok &= check_close("mmvq_multi_mixed_alias.vs_cpu", gpu_fused, cpu_ref, 6e-2f, 3e-2f);
    ok &= check_close("mmvq_multi_mixed_alias.vs_unfused", gpu_fused, gpu_unfused, 1e-4f, 0.0f);

    // 3b. Shifted partial overlap between trailing sigmoid and last output: must refuse fuse_sig cleanly
    {
        auto run_shift = [&](bool force_shifted_overlap, std::vector<float> & m1_out, std::vector<float> & sig_out) {
            ggml_context * wctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
            ggml_context * gctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
            ggml_tensor * w0 = ggml_new_tensor_2d(wctx, GGML_TYPE_Q4_K, K, 256);
            ggml_tensor * w1 = ggml_new_tensor_2d(wctx, GGML_TYPE_Q4_K, K, 256);
            ggml_tensor * x  = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, K, 1);
            ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, cuda);
            ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            set_tensor_f32(w0, h_w[0]);
            std::vector<float> hw1(K * 256);
            fill_f32(hw1, 3099, 0.25f);
            set_tensor_f32(w1, hw1);
            set_tensor_f32(x, h_x0);

            ggml_tensor * m0  = ggml_mul_mat(gctx, w0, x);
            ggml_tensor * m1  = ggml_mul_mat(gctx, w1, x);
            ggml_tensor * sig = ggml_sigmoid(gctx, m1);
            ggml_set_output(m0);
            ggml_set_output(m1);
            ggml_set_output(sig);
            ggml_cgraph * gf = ggml_new_graph(gctx);
            ggml_build_forward_expand(gf, m0);
            ggml_build_forward_expand(gf, m1);
            ggml_build_forward_expand(gf, sig);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(gctx, cuda);
            if (force_shifted_overlap) {
                // Allocate a shared backing buffer where sig->data = (float*)m1->data + 1 (shifted partial overlap)
                float * shared = nullptr;
                TEST_CUDA_CHECK(cudaMalloc(&shared, (256 + 4) * sizeof(float)));
                TEST_CUDA_CHECK(cudaMemset(shared, 0, (256 + 4) * sizeof(float)));
                m1->data  = shared;
                sig->data = shared + 1;
                GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
                ggml_backend_synchronize(cuda);
                m1_out.resize(256);
                sig_out.resize(256);
                TEST_CUDA_CHECK(cudaMemcpy(m1_out.data(),  m1->data,  256 * sizeof(float), cudaMemcpyDeviceToHost));
                TEST_CUDA_CHECK(cudaMemcpy(sig_out.data(), sig->data, 256 * sizeof(float), cudaMemcpyDeviceToHost));
                TEST_CUDA_CHECK(cudaFree(shared));
            } else {
                GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
                ggml_backend_synchronize(cuda);
                m1_out  = get_tensor_f32(m1);
                sig_out = get_tensor_f32(sig);
            }
            ggml_backend_buffer_free(buf);
            ggml_backend_buffer_free(wbuf);
            ggml_free(gctx);
            ggml_free(wctx);
        };
        std::vector<float> sh_m1, sh_sig, ref_m1, ref_sig;
        run_shift(true,  sh_m1,  sh_sig);
        run_shift(false, ref_m1, ref_sig);
        // When sigmoid runs after m1 with shifted partial overlap, sig_out (the later write) must match ref_sig!
        ok &= check_bit_exact("mmvq_multi_shifted_sig_overlap", sh_sig, ref_sig);
    }
    return ok;
}

// ----------------------------------------------------------------------------
// 4. Finding 2: q8_cache transient stack descriptor (FP8 fake-quant) + overwrite invalidation
// ----------------------------------------------------------------------------
static bool test_q8_cache_transient_and_invalidate(ggml_backend_t cuda) {
    printf("[q8_cache_transient_and_invalidate]\n");
    bool ok = true;
    const int64_t K = 512, N = 256;
    std::vector<float> h_w0(K * N), h_w1(K * N), h_w2(K * K), h_w3(K * N), h_x(K), h_x2(K);
    fill_f32(h_w0, 4101, 0.25f);
    fill_f32(h_w1, 4102, 0.25f);
    fill_f32(h_w2, 4103, 0.25f);
    fill_f32(h_w3, 4104, 0.25f);
    fill_f32(h_x,  4105, 0.7f);
    fill_f32(h_x2, 4106, 0.7f);

    // 4a. FP8 static fake-quant (stack-local `rounded` descriptor in ggml-cuda.cu:3284) followed by mmvq_multi
    //     in the same graph eval -> invalidate_overlaps must never touch dead stack memory.
    {
        auto run_fp8_then_multi = [&](bool block_fusion) {
            ggml_context * wctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
            ggml_context * gctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
            ggml_tensor * w_fp8 = ggml_new_tensor_2d(wctx, GGML_TYPE_F8_E4M3, K, N);
            ggml_tensor * s_in  = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, 1);
            ggml_tensor * w_q0  = ggml_new_tensor_2d(wctx, GGML_TYPE_Q4_K, K, N);
            ggml_tensor * w_q1  = ggml_new_tensor_2d(wctx, GGML_TYPE_Q4_K, K, N);
            ggml_tensor * x_fp8 = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, K, 1);
            ggml_tensor * x_q   = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, K, 1);
            ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, cuda);
            ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            set_tensor_f32(w_fp8, h_w0);
            float sc1 = 1.0f;
            ggml_backend_tensor_set(s_in, &sc1, 0, sizeof(float));
            set_tensor_f32(w_q0, h_w0);
            set_tensor_f32(w_q1, h_w1);
            set_tensor_f32(x_fp8, h_x);
            set_tensor_f32(x_q,   h_x2);

            ggml_tensor * y_fp8 = ggml_mul_mat(gctx, w_fp8, x_fp8);
            y_fp8->src[3] = s_in; // triggers static FP8 fake-quant path with stack-local `rounded`
            ggml_set_output(y_fp8);

            ggml_tensor * y0 = ggml_mul_mat(gctx, w_q0, x_q);
            ggml_tensor * y1 = ggml_mul_mat(gctx, w_q1, x_q);
            ggml_set_output(y0);
            ggml_set_output(y1);

            ggml_cgraph * gf = ggml_new_graph(gctx);
            ggml_build_forward_expand(gf, y_fp8);
            ggml_build_forward_expand(gf, y0);
            if (block_fusion) {
                ggml_tensor * br = ggml_scale(gctx, y0, 1.0f);
                ggml_set_output(br);
                ggml_build_forward_expand(gf, br);
            }
            ggml_build_forward_expand(gf, y1);

            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(gctx, cuda);
            GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(cuda);
            auto v0 = get_tensor_f32(y_fp8);
            auto v1 = get_tensor_f32(y0);
            auto v2 = get_tensor_f32(y1);
            v0.insert(v0.end(), v1.begin(), v1.end());
            v0.insert(v0.end(), v2.begin(), v2.end());
            ggml_backend_buffer_free(buf);
            ggml_backend_buffer_free(wbuf);
            ggml_free(gctx);
            ggml_free(wctx);
            return v0;
        };
        ok &= check_bit_exact("q8_cache_transient_fp8_then_multi", run_fp8_then_multi(false), run_fp8_then_multi(true));
    }

    // 4b. Warm q8_cache hit -> overwritten in-place by mmvq_multi -> subsequent MUL_MAT must NOT read stale q8_1!
    {
        auto run_overwrite = [&](bool block_fusion) {
            ggml_context * wctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
            ggml_context * gctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
            ggml_tensor * w0 = ggml_new_tensor_2d(wctx, GGML_TYPE_Q4_K, K, N);
            ggml_tensor * w1 = ggml_new_tensor_2d(wctx, GGML_TYPE_Q4_K, K, N);
            ggml_tensor * w2 = ggml_new_tensor_2d(wctx, GGML_TYPE_Q4_K, K, K); // overwrites x in-place!
            ggml_tensor * w3 = ggml_new_tensor_2d(wctx, GGML_TYPE_Q4_K, K, N);
            ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, cuda);
            ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            set_tensor_f32(w0, h_w0);
            set_tensor_f32(w1, h_w1);
            set_tensor_f32(w2, h_w2);
            set_tensor_f32(w3, h_w3);

            ggml_tensor * x   = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, K, 1);
            ggml_tensor * y0  = ggml_mul_mat(gctx, w0, x); // claims q8_cache slot for x
            ggml_tensor * y1  = ggml_mul_mat(gctx, w1, x); // hits q8_cache (or fused with y2)
            ggml_tensor * y2  = ggml_mul_mat(gctx, w2, x); // output aliased onto x->data -> must invalidate q8_cache!
            ggml_tensor * y3  = ggml_mul_mat(gctx, w3, x); // reads NEW x values!
            ggml_set_output(y0); ggml_set_output(y1); ggml_set_output(y2); ggml_set_output(y3);

            ggml_cgraph * gf = ggml_new_graph(gctx);
            ggml_build_forward_expand(gf, y0);
            // Separate y0 from (y1, y2) so y0 claims q8_cache first, then (y1, y2) runs mmvq_multi with hit+overwrite!
            ggml_tensor * sep0 = ggml_scale(gctx, y0, 1.0f);
            ggml_set_output(sep0);
            ggml_build_forward_expand(gf, sep0);
            ggml_build_forward_expand(gf, y1);
            if (block_fusion) {
                ggml_tensor * sep1 = ggml_scale(gctx, y1, 1.0f);
                ggml_set_output(sep1);
                ggml_build_forward_expand(gf, sep1);
            }
            ggml_build_forward_expand(gf, y2);
            ggml_tensor * sep2 = ggml_scale(gctx, y2, 1.0f);
            ggml_set_output(sep2);
            ggml_build_forward_expand(gf, sep2);
            ggml_build_forward_expand(gf, y3);

            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(gctx, cuda);
            set_tensor_f32(x, h_x);
            if (!block_fusion) {
                // Force y2 to overwrite x in-place (legal for mmvq_multi since src[1] is quantized into q8_1 before writes)
                y2->data = x->data;
            }
            GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(cuda);

            std::vector<float> out;
            if (block_fusion) {
                // Compute exact reference where y3 reads y2 (the overwritten x)
                ggml_tensor * y3_ref = ggml_mul_mat(gctx, w3, y2);
                ggml_cgraph * gf2 = ggml_new_graph(gctx);
                ggml_build_forward_expand(gf2, y3_ref);
                ggml_backend_buffer_t buf2 = ggml_backend_alloc_ctx_tensors(gctx, cuda);
                // Re-populate x and run y2 then y3_ref
                set_tensor_f32(x, h_x);
                GGML_ASSERT(ggml_backend_graph_compute(cuda, gf2) == GGML_STATUS_SUCCESS);
                ggml_backend_synchronize(cuda);
                out = get_tensor_f32(y3_ref);
                ggml_backend_buffer_free(buf2);
            } else {
                out = get_tensor_f32(y3);
            }
            ggml_backend_buffer_free(buf);
            ggml_backend_buffer_free(wbuf);
            ggml_free(gctx);
            ggml_free(wctx);
            return out;
        };
        auto got = run_overwrite(false);
        auto ref = run_overwrite(true);
        ok &= check_bit_exact("q8_cache_warm_hit_invalidated_on_overwrite", got, ref);
    }

    // 4c. Finding 3: Cross-family overwrite — warm q8_cache for x via Q4_K, then grouped EXL3-multi whose last
    //     destination (both raw and redirected sigmoid_dst) overwrites x->data, then Q4_K reading new x!
    if (exl3_gpu_supported(cuda)) {
        const ggml_type t4 = ggml_exl3_type(4, 2);
        for (bool with_sigmoid : { false, true }) {
            auto run_cross = [&](bool alias_overwrite) {
                ggml_context * wctx = ggml_init({ 32 * 1024 * 1024, nullptr, true });
                ggml_context * gctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
                ggml_tensor * w_q0  = ggml_new_tensor_2d(wctx, GGML_TYPE_Q4_K, K, N);
                ggml_tensor * w_q3  = ggml_new_tensor_2d(wctx, GGML_TYPE_Q4_K, K, N);
                ggml_tensor * we0   = ggml_new_tensor_2d(wctx, t4, K, N);
                ggml_tensor * svh0  = ggml_new_tensor_1d(wctx, GGML_TYPE_F16, N);
                ggml_tensor * suh0  = ggml_new_tensor_1d(wctx, GGML_TYPE_F16, K);
                ggml_tensor * we1   = ggml_new_tensor_2d(wctx, t4, K, K); // writes K floats -> overwrites x!
                ggml_tensor * svh1  = ggml_new_tensor_1d(wctx, GGML_TYPE_F16, K);
                ggml_tensor * suh1  = ggml_new_tensor_1d(wctx, GGML_TYPE_F16, K);
                ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, cuda);
                ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                set_tensor_f32(w_q0, h_w0);
                set_tensor_f32(w_q3, h_w3);
                fill_exl3_random(we0, svh0, suh0, 4151);
                fill_exl3_random(we1, svh1, suh1, 4152);

                ggml_tensor * x   = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, K, 1);
                ggml_tensor * yq0 = ggml_mul_mat(gctx, w_q0, x); // warms q8_cache for x
                ggml_tensor * sep = ggml_scale(gctx, yq0, 1.0f);
                ggml_tensor * em0 = ggml_mul_mat(gctx, we0, x); em0->src[2] = svh0; em0->src[3] = suh0;
                ggml_tensor * em1 = ggml_mul_mat(gctx, we1, x); em1->src[2] = svh1; em1->src[3] = suh1;
                ggml_tensor * e_last = with_sigmoid ? ggml_sigmoid(gctx, em1) : em1;
                ggml_tensor * sep2 = ggml_scale(gctx, em0, 1.0f);
                // When alias_overwrite: e_last overwrites x->data in-place, then yq3 reads x (same tensor/data/epoch!)
                // Reference: yq3 reads e_last directly (fresh requantization of the updated activation).
                ggml_tensor * yq3 = ggml_mul_mat(gctx, w_q3, alias_overwrite ? x : e_last);
                ggml_set_output(yq0); ggml_set_output(sep); ggml_set_output(em0);
                ggml_set_output(e_last); ggml_set_output(sep2); ggml_set_output(yq3);

                ggml_cgraph * gf = ggml_new_graph(gctx);
                ggml_build_forward_expand(gf, yq0);
                ggml_build_forward_expand(gf, sep);
                ggml_build_forward_expand(gf, em0);
                ggml_build_forward_expand(gf, e_last);
                ggml_build_forward_expand(gf, sep2);
                ggml_build_forward_expand(gf, yq3);

                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(gctx, cuda);
                set_tensor_f32(x, h_x);
                if (alias_overwrite) {
                    e_last->data = x->data; // EXL3-multi stages x, then writes e_last into x->data!
                }
                GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
                ggml_backend_synchronize(cuda);
                auto out = get_tensor_f32(yq3);
                ggml_backend_buffer_free(buf);
                ggml_backend_buffer_free(wbuf);
                ggml_free(gctx);
                ggml_free(wctx);
                return out;
            };
            const char * lbl = with_sigmoid ? "q8_cache_cross_exl3_multi_sig_overwrite" : "q8_cache_cross_exl3_multi_raw_overwrite";
            ok &= check_bit_exact(lbl, run_cross(true), run_cross(false));
        }
    }

    // 4d. R3 Finding 3: Real in-place short-conv residual add_inplace(x, sc) between two Q4_K projections
    //     from the SAME x descriptor on stream 0 — no fabricated alias!
    {
        const int64_t n_exp = 8, n_used = 8, K_conv = 4;
        std::vector<float> h_wd(K * K * n_exp), h_dnx(K * n_used), h_probs(n_used), h_past((K_conv - 1) * K), h_cw(K_conv * K);
        std::vector<int32_t> h_ids = { 0, 1, 2, 3, 4, 5, 6, 7 };
        fill_f32(h_wd,    4161, 0.2f);
        fill_f32(h_dnx,   4162, 0.4f);
        fill_f32(h_probs, 4163, 0.25f);
        fill_f32(h_past,  4164, 0.5f);
        fill_f32(h_cw,    4165, 0.3f);

        auto run_inplace_sc = [&](bool fused_inplace) {
            ggml_context * wctx = ggml_init({ 32 * 1024 * 1024, nullptr, true });
            ggml_context * gctx = ggml_init({ 32 * 1024 * 1024, nullptr, true });
            ggml_tensor * w0 = ggml_new_tensor_2d(wctx, GGML_TYPE_Q4_K, K, N);
            ggml_tensor * w1 = ggml_new_tensor_2d(wctx, GGML_TYPE_Q4_K, K, N);
            ggml_tensor * wd = ggml_new_tensor_3d(wctx, GGML_TYPE_Q4_K, K, K, n_exp);
            ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, cuda);
            ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            set_tensor_f32(w0, h_w0);
            set_tensor_f32(w1, h_w3);
            set_tensor_f32(wd, h_wd);

            ggml_tensor * x     = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, K, 1);
            ggml_tensor * dnx   = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, K, n_used, 1);
            ggml_tensor * ids   = ggml_new_tensor_2d(gctx, GGML_TYPE_I32, n_used, 1);
            ggml_tensor * probs = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, 1, n_used, 1);
            ggml_tensor * past0 = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, (K_conv - 1) * K, 1);
            ggml_tensor * cw    = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, K_conv, K);

            // Step 1: Warm q8_cache for x on stream 0
            ggml_tensor * y0 = ggml_mul_mat(gctx, w0, x);
            ggml_tensor * s0 = ggml_scale(gctx, y0, 1.0f);
            // Step 2: Matched moe_reduce_short_conv with in-place state (past==cell) AND in-place residual (add_inplace(x, sc))!
            ggml_tensor * dn = ggml_mul_mat_id(gctx, wd, dnx, ids);
            ggml_tensor * weighted = ggml_mul(gctx, dn, probs);
            ggml_tensor * acc = ggml_view_2d(gctx, weighted, K, 1, weighted->nb[2], 0);
            for (int e = 1; e < n_used; ++e) {
                acc = ggml_add(gctx, acc, ggml_view_2d(gctx, weighted, K, 1, weighted->nb[2], e * weighted->nb[1]));
            }
            ggml_tensor * pv   = ggml_view_3d(gctx, past0, K_conv - 1, K, 1, (K_conv - 1) * sizeof(float), (K_conv - 1) * K * sizeof(float), 0);
            ggml_tensor * cat  = ggml_concat(gctx, pv, ggml_transpose(gctx, ggml_reshape_3d(gctx, acc, K, 1, 1)), 0);
            ggml_tensor * tail = ggml_view_3d(gctx, cat, K_conv - 1, K, 1, cat->nb[1], cat->nb[2], sizeof(float));
            ggml_tensor * cell = ggml_view_2d(gctx, past0, (K_conv - 1) * K, 1, past0->nb[1], 0);
            ggml_tensor * cpy  = ggml_cpy(gctx, tail, cell);
            ggml_tensor * conv = ggml_reshape_2d(gctx, ggml_ssm_conv(gctx, cat, cw), K, 1);
            ggml_tensor * sc   = ggml_scale(gctx, ggml_add(gctx, acc, conv), 0.5f);
            // When fused_inplace: add_inplace mutates x in-place, then y1 reads SAME descriptor `x`!
            // Reference: out-of-place add into fresh tensor `x_new`, then y1 reads `x_new` (fresh requantization).
            ggml_tensor * upd  = fused_inplace ? ggml_add_inplace(gctx, x, sc) : ggml_add(gctx, x, sc);
            ggml_tensor * y1   = ggml_mul_mat(gctx, w1, fused_inplace ? x : upd);
            ggml_set_output(y0); ggml_set_output(s0); ggml_set_output(cpy); ggml_set_output(upd); ggml_set_output(y1);

            ggml_cgraph * gf = ggml_new_graph(gctx);
            ggml_build_forward_expand(gf, s0);
            ggml_build_forward_expand(gf, cpy);
            ggml_build_forward_expand(gf, upd);
            ggml_build_forward_expand(gf, y1);

            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(gctx, cuda);
            set_tensor_f32(x, h_x);
            set_tensor_f32(dnx, h_dnx);
            ggml_backend_tensor_set(ids, h_ids.data(), 0, ggml_nbytes(ids));
            set_tensor_f32(probs, h_probs);
            set_tensor_f32(past0, h_past);
            set_tensor_f32(cw, h_cw);
            GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(cuda);
            auto out = get_tensor_f32(y1);
            ggml_backend_buffer_free(buf);
            ggml_backend_buffer_free(wbuf);
            ggml_free(gctx);
            ggml_free(wctx);
            return out;
        };
        ok &= check_bit_exact("q8_cache_inplace_short_conv_resid", run_inplace_sc(true), run_inplace_sc(false));
    }

    // 4e. R3 Finding 3: Direct Blackwell NVFP4 MMID early return overwriting a warmed Q8 buffer on stream 0
    {
        const int64_t n_exp = 4, n_used = 1;
        std::vector<float> h_wnv(K * K * n_exp);
        fill_f32(h_wnv, 4171, 0.25f);
        std::vector<int32_t> h_id0 = { 2 };

        auto run_nvfp4_ovw = [&](bool alias_overwrite) {
            ggml_context * wctx = ggml_init({ 32 * 1024 * 1024, nullptr, true });
            ggml_context * gctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
            ggml_tensor * w0  = ggml_new_tensor_2d(wctx, GGML_TYPE_Q4_K, K, N);
            ggml_tensor * w1  = ggml_new_tensor_2d(wctx, GGML_TYPE_Q4_K, K, N);
            ggml_tensor * wnv = ggml_new_tensor_3d(wctx, GGML_TYPE_NVFP4, K, K, n_exp);
            ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, cuda);
            ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            set_tensor_f32(w0, h_w0);
            set_tensor_f32(w1, h_w3);
            set_tensor_f32(wnv, h_wnv);

            ggml_tensor * x   = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, K, 1);
            ggml_tensor * ids = ggml_new_tensor_2d(gctx, GGML_TYPE_I32, n_used, 1);
            ggml_tensor * y0  = ggml_mul_mat(gctx, w0, x); // warms q8_cache for x
            ggml_tensor * s0  = ggml_scale(gctx, y0, 1.0f);
            ggml_tensor * x3d = ggml_reshape_3d(gctx, x, K, 1, 1);
            ggml_tensor * nv  = ggml_mul_mat_id(gctx, wnv, x3d, ids); // Blackwell direct NVFP4 MMID early return!
            ggml_tensor * nv2 = ggml_reshape_2d(gctx, nv, K, 1);
            ggml_tensor * y1  = ggml_mul_mat(gctx, w1, alias_overwrite ? x : nv2);
            ggml_set_output(y0); ggml_set_output(s0); ggml_set_output(nv); ggml_set_output(y1);

            ggml_cgraph * gf = ggml_new_graph(gctx);
            ggml_build_forward_expand(gf, s0);
            ggml_build_forward_expand(gf, nv);
            ggml_build_forward_expand(gf, y1);

            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(gctx, cuda);
            set_tensor_f32(x, h_x);
            ggml_backend_tensor_set(ids, h_id0.data(), 0, ggml_nbytes(ids));
            if (alias_overwrite) {
                nv->data = x->data; // overlapping dst: Blackwell NVFP4 stages x, writes nv into x->data, returns early!
            }
            GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(cuda);
            auto out = get_tensor_f32(y1);
            ggml_backend_buffer_free(buf);
            ggml_backend_buffer_free(wbuf);
            ggml_free(gctx);
            ggml_free(wctx);
            return out;
        };
        ok &= check_bit_exact("q8_cache_nvfp4_mmid_early_return_overwrite", run_nvfp4_ovw(true), run_nvfp4_ovw(false));
    }
    return ok;
}

// ----------------------------------------------------------------------------
// 5. Quantized mmvq_moe_down_reduce_short_conv (Q5_0, Q5_1, Q8_0, Q3_K, Q4_K, Q6_K) + ne11=2 repeats
// ----------------------------------------------------------------------------
static bool test_mmvq_moe_down_sc(ggml_backend_t cuda, ggml_backend_t cpu) {
    printf("[mmvq_moe_down_sc]\n");
    bool ok = true;
    const int64_t K = 256, N = 512, n_exp = 16, n_used = 8, K_conv = 4;
    std::vector<float> h_wd(K * N * n_exp), h_probs(n_used), h_past((K_conv - 1) * N), h_cw(K_conv * N), h_res(N);
    std::vector<int32_t> h_ids = { 0, 2, 4, 6, 8, 10, 12, 14 };
    fill_f32(h_wd,    4001, 0.25f);
    fill_f32(h_probs, 4003, 0.25f);
    fill_f32(h_past,  4004, 0.5f);
    fill_f32(h_cw,    4005, 0.3f);
    fill_f32(h_res,   4006, 0.5f);

    for (ggml_type wtype : { GGML_TYPE_Q5_0, GGML_TYPE_Q5_1, GGML_TYPE_Q8_0, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K }) {
        for (int64_t ne11 : { n_used, int64_t(2) }) {
            if (ne11 == 2 && wtype != GGML_TYPE_Q4_K && wtype != GGML_TYPE_Q6_K) continue;
            std::vector<float> h_x(K * ne11);
            fill_f32(h_x, 4002 + uint32_t(ne11), 0.5f);
            for (bool past_inplace : { false, true }) {
                if (ne11 == 2 && past_inplace) continue;
                auto run = [&](ggml_backend_t be, bool block_fusion, std::vector<float> & out_v, std::vector<float> & st_v) {
                    ggml_context * wctx = ggml_init({ 32 * 1024 * 1024, nullptr, true });
                    ggml_tensor * wd = ggml_new_tensor_3d(wctx, wtype, K, N, n_exp);
                    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, be);
                    ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                    set_tensor_f32(wd, h_wd);

                    ggml_context * ctx = ggml_init({ 32 * 1024 * 1024, nullptr, true });
                    ggml_tensor * x     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, ne11, 1);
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
                    ggml_backend_buffer_free(wbuf);
                    ggml_free(wctx);
                };
                std::vector<float> ro, rs, go, gs, uo, us;
                run(cuda, false, go, gs);
                run(cuda, true,  uo, us);
                char l3[96], l4[96];
                snprintf(l3, sizeof(l3), "mmvq_down_sc_%s_r%d_ip%d.out_vs_unfused", ggml_type_name(wtype), int(ne11), int(past_inplace));
                snprintf(l4, sizeof(l4), "mmvq_down_sc_%s_r%d_ip%d.st_vs_unfused",  ggml_type_name(wtype), int(ne11), int(past_inplace));
                ok &= check_bit_exact(l3, go, uo);
                ok &= check_bit_exact(l4, gs, us);
                if (ne11 == n_used && !past_inplace) {
                    run(cpu, false, ro, rs);
                    char l1[96];
                    snprintf(l1, sizeof(l1), "mmvq_down_sc_%s.out_vs_cpu", ggml_type_name(wtype));
                    ok &= check_close(l1, go, ro, 6e-2f, 3e-2f);
                }
            }
        }
    }
    return ok;
}

// ----------------------------------------------------------------------------
// 6. EXL3 dense fusions: 6-way multi+sigmoid (real WEIGHTS + verified dead-input alias
//    + differently-sized projections + 1-float-offset refusal) AND mul_in + short_conv
// ----------------------------------------------------------------------------
static bool test_exl3_dense_fusions(ggml_backend_t cuda) {
    printf("[exl3_dense_fusions]\n");
    if (!exl3_gpu_supported(cuda)) {
        printf("  SKIP [exl3_dense_fusions]: EXL3 unsupported on device\n");
        return true;
    }
    bool ok = true;
    const ggml_type t4 = ggml_exl3_type(4, 2);

    // 6a. 6-way exl3_multi with real WEIGHTS buffer, differently-sized outputs, multiple K slices,
    //     contiguous graph nodes, verified gallocr dead-input aliasing, and trailing sigmoid
    {
        const int64_t K = 1024;
        const int64_t ns[6] = { 256, 512, 256, 768, 256, 1024 };
        ggml_context * wctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
        ggml_context * ictx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
        ggml_tensor * w[6], * svh[6], * suh[6];
        for (int i = 0; i < 6; ++i) {
            w[i]   = ggml_new_tensor_2d(wctx, t4, K, ns[i]);
            svh[i] = ggml_new_tensor_1d(wctx, GGML_TYPE_F16, ns[i]);
            suh[i] = ggml_new_tensor_1d(wctx, GGML_TYPE_F16, K);
        }
        ggml_tensor * x_in[3];
        for (int i = 0; i < 3; ++i) x_in[i] = ggml_new_tensor_2d(ictx, GGML_TYPE_F32, K, 1);
        ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, cuda);
        ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_buffer_t ibuf = ggml_backend_alloc_ctx_tensors(ictx, cuda);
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
            ggml_tensor * mms[6], * out[6];
            ggml_cgraph * gf = ggml_new_graph(gctx);
            // Expand producers FIRST so the 6 MUL_MATs are contiguous in gf->nodes!
            ggml_build_forward_expand(gf, t0);
            ggml_build_forward_expand(gf, t1);
            ggml_build_forward_expand(gf, t2);
            for (int i = 0; i < 6; ++i) {
                ggml_tensor * mm = ggml_mul_mat(gctx, w[i], inp[i]);
                mm->src[2] = svh[i];
                mm->src[3] = suh[i];
                mms[i] = mm;
                if (i == 5) {
                    if (keep_intermediates) ggml_set_output(mm);
                    out[i] = ggml_sigmoid(gctx, mm);
                } else {
                    out[i] = mm;
                }
                ggml_set_output(out[i]);
                if (keep_intermediates && i > 0) {
                    ggml_tensor * barrier = ggml_scale(gctx, out[i - 1], 1.0f);
                    ggml_set_output(barrier);
                    ggml_build_forward_expand(gf, barrier);
                }
                ggml_build_forward_expand(gf, out[i]);
            }
            ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cuda));
            GGML_ASSERT(ggml_gallocr_alloc_graph(alloc, gf));
            if (!keep_intermediates) {
                const int b = find_node_idx(gf, mms[0]);
                GGML_ASSERT(b >= 0);
                for (int i = 1; i < 6; ++i) {
                    GGML_ASSERT(find_node_idx(gf, mms[i]) == b + i);
                }
                GGML_ASSERT(find_node_idx(gf, out[5]) == b + 6);
                bool aliased = false;
                for (int i = 2; i < 6; ++i) {
                    aliased |= tensors_overlap(t1, out[i]) || tensors_overlap(t2, out[i]);
                }
                GGML_ASSERT(aliased && "expected gallocr dead-input aliasing in exl3_multi fixture");
            }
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

        ok &= check_bit_exact("exl3_multi_6way_alias", run_multi(false), run_multi(true));

        // 6c. Finding 3: 1-float-offset input view and 1-float-offset output/sigmoid view -> clean fallback!
        {
            auto run_offset = [&](bool block_fusion) {
                ggml_context * gctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
                ggml_tensor * x_pad = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, K + 4);
                ggml_tensor * x_off = ggml_view_2d(gctx, x_pad, K, 1, K * sizeof(float), sizeof(float)); // 4-byte offset!
                ggml_tensor * m0 = ggml_mul_mat(gctx, w[0], x_off);
                m0->src[2] = svh[0]; m0->src[3] = suh[0];
                ggml_tensor * m1 = ggml_mul_mat(gctx, w[1], x_off);
                m1->src[2] = svh[1]; m1->src[3] = suh[1];
                if (block_fusion) ggml_set_output(m1);
                ggml_tensor * s1 = ggml_sigmoid(gctx, m1);
                ggml_set_output(m0); ggml_set_output(s1);

                ggml_cgraph * gf = ggml_new_graph(gctx);
                ggml_build_forward_expand(gf, m0);
                if (block_fusion) {
                    ggml_tensor * br = ggml_scale(gctx, m0, 1.0f);
                    ggml_set_output(br);
                    ggml_build_forward_expand(gf, br);
                }
                ggml_build_forward_expand(gf, s1);
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(gctx, cuda);
                std::vector<float> hxp(K + 4, 0.0f);
                fill_f32(hxp, 5199, 0.8f);
                set_tensor_f32(x_pad, hxp);
                // Also force 1-float offset on s1->data in the non-blocked path to verify output alignment check
                float * off_out = nullptr;
                if (!block_fusion) {
                    TEST_CUDA_CHECK(cudaMalloc(&off_out, (ns[1] + 4) * sizeof(float)));
                    s1->data = off_out + 1;
                }
                GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
                ggml_backend_synchronize(cuda);
                auto v0 = get_tensor_f32(m0);
                std::vector<float> v1(ns[1]);
                if (!block_fusion) {
                    TEST_CUDA_CHECK(cudaMemcpy(v1.data(), s1->data, ns[1] * sizeof(float), cudaMemcpyDeviceToHost));
                    TEST_CUDA_CHECK(cudaFree(off_out));
                } else {
                    v1 = get_tensor_f32(s1);
                }
                v0.insert(v0.end(), v1.begin(), v1.end());
                ggml_backend_buffer_free(buf);
                ggml_free(gctx);
                return v0;
            };
            ok &= check_bit_exact("exl3_multi_1float_offset_refusal", run_offset(false), run_offset(true));
        }

        ggml_backend_buffer_free(ibuf);
        ggml_backend_buffer_free(wbuf);
        ggml_free(ictx);
        ggml_free(wctx);
    }

    // 6b. EXL3 wo(a * b) + static short_conv + ADD(res) with WEIGHTS buffer
    {
        const int64_t K = 512, C = 512, K_conv = 4;
        ggml_context * wctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
        ggml_context * ictx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
        ggml_tensor * w   = ggml_new_tensor_2d(wctx, t4, K, C);
        ggml_tensor * svh = ggml_new_tensor_1d(wctx, GGML_TYPE_F16, C);
        ggml_tensor * suh = ggml_new_tensor_1d(wctx, GGML_TYPE_F16, K);
        ggml_tensor * a   = ggml_new_tensor_2d(ictx, GGML_TYPE_F32, K, 1);
        ggml_tensor * b   = ggml_new_tensor_2d(ictx, GGML_TYPE_F32, K, 1);
        ggml_tensor * cw  = ggml_new_tensor_2d(ictx, GGML_TYPE_F32, K_conv, C);
        ggml_tensor * res = ggml_new_tensor_2d(ictx, GGML_TYPE_F32, C, 1);
        ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, cuda);
        ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_buffer_t ibuf = ggml_backend_alloc_ctx_tensors(ictx, cuda);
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
            ok &= check_bit_exact(l1, fo, co);
            ok &= check_bit_exact(l2, fs, cs);
        }
        ggml_backend_buffer_free(ibuf);
        ggml_backend_buffer_free(wbuf);
        ggml_free(ictx);
        ggml_free(wctx);
    }
    return ok;
}

// ----------------------------------------------------------------------------
// 7. EXL3 4-bit MoE decode fusions + Finding 3 (ne11=2 repeats & padded row pitch views)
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
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, cuda);
    ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    fill_exl3_random(wg, svhg, suhg, 6001);
    fill_exl3_random(wu, svhu, suhu, 6002);
    fill_exl3_random(wd, svhd, suhd, 6003);

    std::vector<float> hprobs(n_used), hpast((K_conv - 1) * K), hcw(K_conv * K), hres(K);
    std::vector<int32_t> hids = { 0, 1, 3, 5, 8, 10, 12, 15 };
    fill_f32(hprobs, 6011, 0.3f);
    fill_f32(hpast, 6012, 0.6f); fill_f32(hcw, 6013, 0.3f); fill_f32(hres, 6014, 0.5f);

    // 7a. Standard ne11=1 (past_inplace=0/1) AND ne11=2 repeated activation rows (Finding 3)
    //     + padded row pitch (aligned +4 floats and unaligned +1 float)
    struct mode { int64_t ne11; int64_t pad_floats; bool past_inplace; const char * tag; };
    const mode modes[] = {
        { 1, 0, false, "ne11_1_ip0" },
        { 1, 0, true,  "ne11_1_ip1" },
        { 2, 0, false, "ne11_2_repeat" },
        { 2, 4, false, "ne11_2_pitch16B" },
        { 2, 1, false, "ne11_2_pitch4B_fallback" },
    };
    for (const auto & md : modes) {
        const int64_t x_stride = K + md.pad_floats;
        const int64_t dn_stride = N + md.pad_floats;
        std::vector<float> hx_pad(x_stride * md.ne11, 0.0f);
        fill_f32(hx_pad, 6010 + uint32_t(md.ne11 * 10 + md.pad_floats), 0.7f);
        std::vector<float> hdn_pad(dn_stride * md.ne11, 0.0f);
        fill_f32(hdn_pad, 6090 + uint32_t(md.ne11 * 10 + md.pad_floats), 0.7f);

        auto run_moe = [&](bool block_fusion, std::vector<float> & hid_v, std::vector<float> & out_v, std::vector<float> & st_v) {
            ggml_context * gctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
            ggml_tensor * x_raw = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, x_stride, md.ne11);
            ggml_tensor * x     = (md.pad_floats == 0)
                ? ggml_reshape_3d(gctx, x_raw, K, md.ne11, 1)
                : ggml_view_3d(gctx, x_raw, K, md.ne11, 1, x_stride * sizeof(float), x_stride * md.ne11 * sizeof(float), 0);
            ggml_tensor * dn_raw = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, dn_stride, md.ne11);
            ggml_tensor * dn_in  = (md.pad_floats == 0)
                ? ggml_reshape_3d(gctx, dn_raw, N, md.ne11, 1)
                : ggml_view_3d(gctx, dn_raw, N, md.ne11, 1, dn_stride * sizeof(float), dn_stride * md.ne11 * sizeof(float), 0);
            ggml_tensor * ids   = ggml_new_tensor_2d(gctx, GGML_TYPE_I32, n_used, 1);
            ggml_tensor * probs = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, 1, n_used, 1);
            ggml_tensor * cw    = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, K_conv, K);
            ggml_tensor * res   = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, K, 1);
            ggml_tensor * past0 = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, (K_conv - 1) * K, 1);
            ggml_tensor * state = md.past_inplace ? past0 : ggml_new_tensor_2d(gctx, GGML_TYPE_F32, (K_conv - 1) * K, 1);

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

            // For ne11 == 2, feed dn_in (which itself has ne11=2 + optional pitch) into down_reduce_short_conv!
            ggml_tensor * down_src = (md.ne11 == 2) ? dn_in : hid;
            ggml_tensor * dn = ggml_mul_mat_id(gctx, wd, down_src, ids);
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
            // Match production build_moe_ffn order: expand gm and um adjacently before SITU!
            ggml_build_forward_expand(gf, gm);
            ggml_build_forward_expand(gf, um);
            ggml_build_forward_expand(gf, hid);
            ggml_build_forward_expand(gf, cpy);
            ggml_build_forward_expand(gf, out);
            if (!block_fusion) {
                GGML_ASSERT(find_node_idx(gf, um) == find_node_idx(gf, gm) + 1);
            }
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(gctx, cuda);
            set_tensor_f32(x_raw, hx_pad);
            set_tensor_f32(dn_raw, hdn_pad);
            ggml_backend_tensor_set(ids, hids.data(), 0, ggml_nbytes(ids));
            set_tensor_f32(probs, hprobs); set_tensor_f32(cw, hcw); set_tensor_f32(res, hres);
            set_tensor_f32(past0, hpast);
            if (!md.past_inplace) {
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
        char l0[96], l1[96], l2[96];
        snprintf(l0, sizeof(l0), "exl3_moe_%s.hid", md.tag);
        snprintf(l1, sizeof(l1), "exl3_moe_%s.out", md.tag);
        snprintf(l2, sizeof(l2), "exl3_moe_%s.st",  md.tag);
        ok &= check_bit_exact(l0, fh, ch);
        ok &= check_bit_exact(l1, fo, co);
        ok &= check_bit_exact(l2, fs, cs);

        // Also compare plain EXL3 MUL_MAT_ID with ne11=2 against per-expert explicit rows (tests exl3-gemv-int8.cuh:451!)
        if (md.ne11 == 2 && md.pad_floats == 0) {
            std::vector<float> got_mmid, ref_mmid;
            {
                ggml_context * gctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
                ggml_tensor * x   = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, K, 2, 1);
                ggml_tensor * ids = ggml_new_tensor_2d(gctx, GGML_TYPE_I32, n_used, 1);
                ggml_tensor * y   = ggml_mul_mat_id(gctx, wg, x, ids);
                y->src[3] = svhg; y->src[4] = suhg;
                ggml_cgraph * gf = ggml_new_graph(gctx);
                ggml_build_forward_expand(gf, y);
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(gctx, cuda);
                set_tensor_f32(x, hx_pad);
                ggml_backend_tensor_set(ids, hids.data(), 0, ggml_nbytes(ids));
                GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
                ggml_backend_synchronize(cuda);
                got_mmid = get_tensor_f32(y);
                ggml_backend_buffer_free(buf);
                ggml_free(gctx);
            }
            {
                // Reference: explicitly repeat the 2 rows to 8 rows
                std::vector<float> hx8(K * n_used);
                for (int e = 0; e < n_used; ++e) {
                    memcpy(&hx8[e * K], &hx_pad[(e % 2) * K], K * sizeof(float));
                }
                ggml_context * gctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
                ggml_tensor * x   = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, K, n_used, 1);
                ggml_tensor * ids = ggml_new_tensor_2d(gctx, GGML_TYPE_I32, n_used, 1);
                ggml_tensor * y   = ggml_mul_mat_id(gctx, wg, x, ids);
                y->src[3] = svhg; y->src[4] = suhg;
                ggml_cgraph * gf = ggml_new_graph(gctx);
                ggml_build_forward_expand(gf, y);
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(gctx, cuda);
                set_tensor_f32(x, hx8);
                ggml_backend_tensor_set(ids, hids.data(), 0, ggml_nbytes(ids));
                GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
                ggml_backend_synchronize(cuda);
                ref_mmid = get_tensor_f32(y);
                ggml_backend_buffer_free(buf);
                ggml_free(gctx);
            }
            ok &= check_bit_exact("exl3_plain_mmid_ne11_2_repeat", got_mmid, ref_mmid);
        }
    }

    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
    return ok;
}

// ----------------------------------------------------------------------------
// 8. Finding 10: Negative IDs with non-zero SITU(0,0)=0.5 + distinct/shared scale_ids
// ----------------------------------------------------------------------------
static bool test_neg_ids_and_scale_ids(ggml_backend_t cuda) {
    printf("[neg_ids_and_scale_ids]\n");
    bool ok = true;
    const int64_t K = 256, N = 256, n_exp = 16, n_used = 8, K_conv = 4;
    // Outer biases b1 = 1.0, b3 = 1.0, inner biases b0 = b2 = 0.0 -> SITU(0, 0) = 1.0 * 0.5 * 1.0 = 0.5 != 0.0!
    const float s0 = 1.0f, b0 = 0.0f, s1 = 1.0f, b1 = 1.0f, s2 = 1.0f, b2 = 0.0f, s3 = 1.0f, b3 = 1.0f;
    const std::vector<int32_t> h_neg_ids   = { 0, -1, 3, -1, 5, 7, -1, 9 };
    const std::vector<int32_t> h_valid_ids = { 0,  1, 2,  3, 4, 5,  6, 7 };

    std::vector<float> h_wgu(K * 2 * N * n_exp), h_wd(N * K * n_exp), h_x(K), h_dnx(N * n_used);
    std::vector<float> h_probs(n_used), h_past((K_conv - 1) * K), h_cw(K_conv * K), h_res(K), h_stbl(n_exp);
    fill_f32(h_wgu, 8101, 0.25f); fill_f32(h_wd, 8102, 0.25f);
    fill_f32(h_x,   8103, 0.6f);  fill_f32(h_dnx, 8104, 0.5f);
    fill_f32(h_probs, 8105, 0.3f); fill_f32(h_past, 8106, 0.4f);
    fill_f32(h_cw,    8107, 0.3f); fill_f32(h_res,  8108, 0.5f);
    for (int64_t e = 0; e < n_exp; ++e) h_stbl[e] = 0.4f + 0.07f * float(e);

    // 8a. BF16 & F16: negative down/gate_up IDs with SITU(0,0)=0.5 + unscaled & valid scale_ids (Finding 12: exact same graph fused vs unfused)
    for (ggml_type wtype : { GGML_TYPE_BF16, GGML_TYPE_F16 }) {
        for (int sc_mode = 0; sc_mode < 2; ++sc_mode) {
            // sc_mode: 0 = unscaled, 1 = valid scale_ids (independent of negative down_ids)
            auto run_mmvf = [&](bool block_fusion, const std::vector<int32_t> & scale_ids_vec,
                    std::vector<float> & hid_v, std::vector<float> & out_v) {
                ggml_context * wctx = ggml_init({ 32 * 1024 * 1024, nullptr, true });
                ggml_tensor * wgu = ggml_new_tensor_3d(wctx, wtype, K, 2 * N, n_exp);
                ggml_tensor * wd  = ggml_new_tensor_3d(wctx, wtype, N, K, n_exp);
                ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, cuda);
                ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                set_tensor_f32(wgu, h_wgu); set_tensor_f32(wd, h_wd);

                ggml_context * ctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
                ggml_tensor * x     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, 1);
                ggml_tensor * ids   = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, 1);
                ggml_tensor * sids  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, 1);
                ggml_tensor * stbl  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_exp);
                ggml_tensor * probs = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, n_used, 1);
                ggml_tensor * past0 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (K_conv - 1) * K, 1);
                ggml_tensor * state = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (K_conv - 1) * K, 1);
                ggml_tensor * cw    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K_conv, K);
                ggml_tensor * res   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, 1);

                ggml_tensor * gu = ggml_mul_mat_id(ctx, wgu, x, ids);
                if (block_fusion) ggml_set_output(gu);
                ggml_tensor * gate = ggml_view_3d(ctx, gu, N, n_used, 1, gu->nb[1], gu->nb[2], 0);
                ggml_tensor * up   = ggml_view_3d(ctx, gu, N, n_used, 1, gu->nb[1], gu->nb[2], N * sizeof(float));
                ggml_tensor * act  = ggml_scale_bias(ctx, ggml_tanh(ctx, ggml_scale_bias(ctx, gate, s0, b0)), s1, b1);
                ggml_tensor * sig  = ggml_sigmoid(ctx, gate);
                ggml_tensor * lin  = ggml_scale_bias(ctx, ggml_tanh(ctx, ggml_scale_bias(ctx, up, s2, b2)), s3, b3);
                ggml_tensor * hid  = ggml_mul(ctx, ggml_mul(ctx, act, sig), lin);
                ggml_set_output(hid);

                ggml_tensor * dn = ggml_mul_mat_id(ctx, wd, hid, ids);
                if (block_fusion) ggml_set_output(dn);
                ggml_tensor * cur = dn;
                if (sc_mode > 0) {
                    ggml_tensor * srsh = ggml_reshape_3d(ctx, stbl, 1, n_exp, 1);
                    ggml_tensor * srep = ggml_repeat(ctx, srsh, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, n_exp, 1));
                    ggml_tensor * sget = ggml_get_rows(ctx, srep, sids);
                    cur = ggml_mul(ctx, cur, sget);
                }
                ggml_tensor * weighted = ggml_mul(ctx, cur, probs);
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
                ggml_tensor * out  = ggml_add(ctx, res, sc);

                ggml_cgraph * gf = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, cpy);
                ggml_build_forward_expand(gf, out);
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
                set_tensor_f32(x, h_x);
                ggml_backend_tensor_set(ids,  h_neg_ids.data(), 0, ggml_nbytes(ids));
                ggml_backend_tensor_set(sids, scale_ids_vec.data(), 0, ggml_nbytes(sids));
                set_tensor_f32(stbl, h_stbl); set_tensor_f32(probs, h_probs);
                set_tensor_f32(past0, h_past); set_tensor_f32(cw, h_cw); set_tensor_f32(res, h_res);
                // R3 Finding 5: Poison intermediate & output storage IDENTICALLY on both fused and unfused paths!
                // Neither path pre-zeros intermediates; both must deterministically write 0.0f / SITU(0,0)=0.5f.
                {
                    std::vector<float> pgu(ggml_nelements(gu), -777.0f), pdn(ggml_nelements(dn), -777.0f);
                    std::vector<float> ph(ggml_nelements(hid), -777.0f), po(ggml_nelements(out), -777.0f);
                    set_tensor_f32(gu, pgu); set_tensor_f32(dn, pdn);
                    set_tensor_f32(hid, ph); set_tensor_f32(out, po);
                }
                GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
                ggml_backend_synchronize(cuda);
                hid_v = get_tensor_f32(hid);
                out_v = get_tensor_f32(out);
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
                ggml_backend_buffer_free(wbuf);
                ggml_free(wctx);
            };
            std::vector<float> fh, fo, uh, uo;
            run_mmvf(false, h_valid_ids, fh, fo);
            run_mmvf(true,  h_valid_ids, uh, uo);
            // Explicitly verify that EVERY negative slot in BOTH fused & unfused hid == 0.5f (SITU(0,0)), NOT poison/0!
            for (int neg_s : { 1, 3, 6 }) {
                for (int64_t r = 0; r < N; ++r) {
                    GGML_ASSERT(fabsf(fh[neg_s * N + r] - 0.5f) < 1e-5f);
                    GGML_ASSERT(fabsf(uh[neg_s * N + r] - 0.5f) < 1e-5f);
                }
            }
            char l0[96], l1[96];
            snprintf(l0, sizeof(l0), "negid_%s_sc%d.situ", ggml_type_name(wtype), sc_mode);
            snprintf(l1, sizeof(l1), "negid_%s_sc%d.out",  ggml_type_name(wtype), sc_mode);
            ok &= check_close(l0, fh, uh, 1e-4f, 0.0f);
            ok &= check_close(l1, fo, uo, 1e-4f, 0.0f);
        }
    }

    // 8b. Q4_K down+sc with negative down_ids + unscaled / valid scale_ids (exact same graph fused vs unfused)
    {
        for (int sc_mode = 0; sc_mode < 2; ++sc_mode) {
            auto run_q4 = [&](bool block_fusion, const std::vector<int32_t> & scale_ids_vec) {
                ggml_context * wctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
                ggml_tensor * wd = ggml_new_tensor_3d(wctx, GGML_TYPE_Q4_K, N, K, n_exp);
                ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, cuda);
                ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                set_tensor_f32(wd, h_wd);

                ggml_context * ctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
                ggml_tensor * x     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, N, n_used, 1);
                ggml_tensor * ids   = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, 1);
                ggml_tensor * sids  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, 1);
                ggml_tensor * stbl  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_exp);
                ggml_tensor * probs = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, n_used, 1);
                ggml_tensor * past0 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (K_conv - 1) * K, 1);
                ggml_tensor * state = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (K_conv - 1) * K, 1);
                ggml_tensor * cw    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K_conv, K);
                ggml_tensor * res   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, 1);

                ggml_tensor * dn = ggml_mul_mat_id(ctx, wd, x, ids);
                if (block_fusion) ggml_set_output(dn);
                ggml_tensor * cur = dn;
                if (sc_mode > 0) {
                    ggml_tensor * srsh = ggml_reshape_3d(ctx, stbl, 1, n_exp, 1);
                    ggml_tensor * srep = ggml_repeat(ctx, srsh, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, n_exp, 1));
                    ggml_tensor * sget = ggml_get_rows(ctx, srep, sids);
                    cur = ggml_mul(ctx, cur, sget);
                }
                ggml_tensor * weighted = ggml_mul(ctx, cur, probs);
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
                ggml_tensor * out  = ggml_add(ctx, res, sc);

                ggml_cgraph * gf = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, cpy);
                ggml_build_forward_expand(gf, out);
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
                set_tensor_f32(x, h_dnx);
                ggml_backend_tensor_set(ids,  h_neg_ids.data(), 0, ggml_nbytes(ids));
                ggml_backend_tensor_set(sids, scale_ids_vec.data(), 0, ggml_nbytes(sids));
                set_tensor_f32(stbl, h_stbl); set_tensor_f32(probs, h_probs);
                set_tensor_f32(past0, h_past); set_tensor_f32(cw, h_cw); set_tensor_f32(res, h_res);
                // Identically poison dn & out on both fused and unfused paths (no pre-zeroing!)
                {
                    std::vector<float> pdn(ggml_nelements(dn), -777.0f), po(ggml_nelements(out), -777.0f);
                    set_tensor_f32(dn, pdn);
                    set_tensor_f32(out, po);
                }
                GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
                ggml_backend_synchronize(cuda);
                if (block_fusion) {
                    // Explicitly check masked slots of unfused Q4_K MMVQ output are exact 0.0f from poisoned storage!
                    auto dn_v = get_tensor_f32(dn);
                    for (int neg_s : { 1, 3, 6 }) {
                        for (int64_t r = 0; r < K; ++r) {
                            GGML_ASSERT(dn_v[neg_s * K + r] == 0.0f);
                        }
                    }
                }
                auto out_v = get_tensor_f32(out);
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
                ggml_backend_buffer_free(wbuf);
                ggml_free(wctx);
                return out_v;
            };
            char l[64];
            snprintf(l, sizeof(l), "negid_q4k_sc%d.out", sc_mode);
            ok &= check_bit_exact(l, run_q4(false, h_valid_ids), run_q4(true, h_valid_ids));
        }
    }

    // 8c. EXL3: negative IDs in gate_up+SITU (SITU(0,0)=0.5) AND down+sc with unscaled / valid scale_ids
    if (exl3_gpu_supported(cuda)) {
        const ggml_type t4 = ggml_exl3_type(4, 2);
        ggml_context * wctx = ggml_init({ 32 * 1024 * 1024, nullptr, true });
        ggml_tensor * wg = ggml_new_tensor_3d(wctx, t4, K, N, n_exp);
        ggml_tensor * svhg = ggml_new_tensor_2d(wctx, GGML_TYPE_F16, N, n_exp);
        ggml_tensor * suhg = ggml_new_tensor_2d(wctx, GGML_TYPE_F16, K, n_exp);
        ggml_tensor * wu = ggml_new_tensor_3d(wctx, t4, K, N, n_exp);
        ggml_tensor * svhu = ggml_new_tensor_2d(wctx, GGML_TYPE_F16, N, n_exp);
        ggml_tensor * suhu = ggml_new_tensor_2d(wctx, GGML_TYPE_F16, K, n_exp);
        ggml_tensor * wd = ggml_new_tensor_3d(wctx, t4, N, K, n_exp);
        ggml_tensor * svhd = ggml_new_tensor_2d(wctx, GGML_TYPE_F16, K, n_exp);
        ggml_tensor * suhd = ggml_new_tensor_2d(wctx, GGML_TYPE_F16, N, n_exp);
        ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, cuda);
        ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        fill_exl3_random(wg, svhg, suhg, 8201);
        fill_exl3_random(wu, svhu, suhu, 8202);
        fill_exl3_random(wd, svhd, suhd, 8203);

        for (int sc_mode = 0; sc_mode < 2; ++sc_mode) {
            auto run_exl3 = [&](bool block_fusion, const std::vector<int32_t> & scale_ids_vec,
                    std::vector<float> & hid_v, std::vector<float> & out_v) {
                ggml_context * ctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
                ggml_tensor * x     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, 1);
                ggml_tensor * ids   = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, 1);
                ggml_tensor * sids  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, 1);
                ggml_tensor * stbl  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_exp);
                ggml_tensor * probs = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, n_used, 1);
                ggml_tensor * past0 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (K_conv - 1) * K, 1);
                ggml_tensor * state = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (K_conv - 1) * K, 1);
                ggml_tensor * cw    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K_conv, K);
                ggml_tensor * res   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, 1);

                ggml_tensor * gm = ggml_mul_mat_id(ctx, wg, x, ids); gm->src[3] = svhg; gm->src[4] = suhg;
                ggml_tensor * um = ggml_mul_mat_id(ctx, wu, x, ids); um->src[3] = svhu; um->src[4] = suhu;
                if (block_fusion) { ggml_set_output(gm); ggml_set_output(um); }
                ggml_tensor * act = ggml_scale_bias(ctx, ggml_tanh(ctx, ggml_scale_bias(ctx, gm, s0, b0)), s1, b1);
                ggml_tensor * sig = ggml_sigmoid(ctx, gm);
                ggml_tensor * lin = ggml_scale_bias(ctx, ggml_tanh(ctx, ggml_scale_bias(ctx, um, s2, b2)), s3, b3);
                ggml_tensor * hid = ggml_mul(ctx, ggml_mul(ctx, act, sig), lin);
                ggml_set_output(hid);

                ggml_tensor * dn = ggml_mul_mat_id(ctx, wd, hid, ids); dn->src[3] = svhd; dn->src[4] = suhd;
                if (block_fusion) ggml_set_output(dn);
                ggml_tensor * cur = dn;
                if (sc_mode > 0) {
                    ggml_tensor * srsh = ggml_reshape_3d(ctx, stbl, 1, n_exp, 1);
                    ggml_tensor * srep = ggml_repeat(ctx, srsh, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, n_exp, 1));
                    ggml_tensor * sget = ggml_get_rows(ctx, srep, sids);
                    cur = ggml_mul(ctx, cur, sget);
                }
                ggml_tensor * weighted = ggml_mul(ctx, cur, probs);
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
                ggml_tensor * out  = ggml_add(ctx, res, sc);

                ggml_cgraph * gf = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, gm);
                ggml_build_forward_expand(gf, um);
                ggml_build_forward_expand(gf, hid);
                ggml_build_forward_expand(gf, cpy);
                ggml_build_forward_expand(gf, out);
                if (!block_fusion) {
                    GGML_ASSERT(find_node_idx(gf, um) == find_node_idx(gf, gm) + 1);
                }
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
                set_tensor_f32(x, h_x);
                ggml_backend_tensor_set(ids,  h_neg_ids.data(), 0, ggml_nbytes(ids));
                ggml_backend_tensor_set(sids, scale_ids_vec.data(), 0, ggml_nbytes(sids));
                set_tensor_f32(stbl, h_stbl); set_tensor_f32(probs, h_probs);
                set_tensor_f32(past0, h_past); set_tensor_f32(cw, h_cw); set_tensor_f32(res, h_res);
                // Identically poison gm, um, dn, hid, out on both fused and unfused paths (no pre-zeroing!)
                {
                    std::vector<float> pgm(ggml_nelements(gm), -777.0f), pum(ggml_nelements(um), -777.0f);
                    std::vector<float> pdn(ggml_nelements(dn), -777.0f);
                    std::vector<float> ph(ggml_nelements(hid), -777.0f), po(ggml_nelements(out), -777.0f);
                    set_tensor_f32(gm, pgm); set_tensor_f32(um, pum); set_tensor_f32(dn, pdn);
                    set_tensor_f32(hid, ph); set_tensor_f32(out, po);
                }
                GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
                ggml_backend_synchronize(cuda);
                if (block_fusion) {
                    auto gm_v = get_tensor_f32(gm), um_v = get_tensor_f32(um), dn_v = get_tensor_f32(dn);
                    for (int neg_s : { 1, 3, 6 }) {
                        for (int64_t r = 0; r < N; ++r) {
                            GGML_ASSERT(gm_v[neg_s * N + r] == 0.0f);
                            GGML_ASSERT(um_v[neg_s * N + r] == 0.0f);
                        }
                        for (int64_t r = 0; r < K; ++r) {
                            GGML_ASSERT(dn_v[neg_s * K + r] == 0.0f);
                        }
                    }
                }
                hid_v = get_tensor_f32(hid);
                out_v = get_tensor_f32(out);
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
            };
            std::vector<float> fh, fo, uh, uo;
            run_exl3(false, h_valid_ids, fh, fo);
            run_exl3(true,  h_valid_ids, uh, uo);
            for (int neg_s : { 1, 3, 6 }) {
                for (int64_t r = 0; r < N; ++r) {
                    GGML_ASSERT(fabsf(fh[neg_s * N + r] - 0.5f) < 1e-5f);
                    GGML_ASSERT(fabsf(uh[neg_s * N + r] - 0.5f) < 1e-5f);
                }
            }
            char l0[64], l1[64];
            snprintf(l0, sizeof(l0), "negid_exl3_sc%d.situ", sc_mode);
            snprintf(l1, sizeof(l1), "negid_exl3_sc%d.out",  sc_mode);
            ok &= check_bit_exact(l0, fh, uh);
            ok &= check_bit_exact(l1, fo, uo);
        }
        ggml_backend_buffer_free(wbuf);
        ggml_free(wctx);
    }

    // 8d. R3 Finding 5: Direct non-windowed negative-ID NVFP4 MMID (Blackwell direct + multi-token MMVQ MoE) from poisoned dst!
    {
        for (int64_t n_tok : { int64_t(1), int64_t(2) }) {
            ggml_context * ctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
            ggml_tensor * w   = ggml_new_tensor_3d(ctx, GGML_TYPE_NVFP4, N, K, n_exp);
            ggml_tensor * x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, N, 1, n_tok);
            ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);
            ggml_tensor * y   = ggml_mul_mat_id(ctx, w, x, ids);
            ggml_cgraph * gf  = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, y);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
            set_tensor_f32(w, h_wd);
            std::vector<float> hx(N * n_tok); fill_f32(hx, 8250 + uint32_t(n_tok), 0.5f);
            set_tensor_f32(x, hx);
            std::vector<int32_t> hids(n_used * n_tok);
            for (int64_t t = 0; t < n_tok; ++t) {
                for (int64_t s = 0; s < n_used; ++s) hids[t * n_used + s] = h_neg_ids[s];
            }
            ggml_backend_tensor_set(ids, hids.data(), 0, ggml_nbytes(ids));
            std::vector<float> py(ggml_nelements(y), -777.0f);
            set_tensor_f32(y, py);
            GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(cuda);
            auto yv = get_tensor_f32(y);
            std::vector<float> got_masked, ref_masked;
            for (int64_t t = 0; t < n_tok; ++t) {
                for (int neg_s : { 1, 3, 6 }) {
                    for (int64_t r = 0; r < K; ++r) {
                        got_masked.push_back(yv[(t * n_used + neg_s) * K + r]);
                        ref_masked.push_back(0.0f);
                    }
                }
            }
            char lbl[64];
            snprintf(lbl, sizeof(lbl), "negid_nvfp4_direct_t%d_masked_zero", int(n_tok));
            ok &= check_bit_exact(lbl, got_masked, ref_masked);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
        }
    }

    // 8e. R4 Finding 1: Small-K single-token Q4_0 MMVQ (K=32, N=5, n_used=2 -> 4-row CTA partial tail!)
    //     Independently sized output buffer so any OOB store on rows 5..7 faults under memcheck or corrupts slot 1!
    {
        const int64_t SK = 32, SN = 5, sn_exp = 4, sn_used = 2;
        std::vector<float> h_sw(SK * SN * sn_exp), h_sx(SK);
        fill_f32(h_sw, 8281, 0.5f);
        fill_f32(h_sx, 8282, 0.7f);

        const std::vector<std::pair<std::vector<int32_t>, const char *>> cases = {
            { { -1, -1 }, "all_masked" },
            { { -1,  1 }, "slot0_masked_slot1_valid" },
            { {  2, -1 }, "slot0_valid_slot1_masked" },
            { {  0,  3 }, "all_valid" },
        };
        for (const auto & tc : cases) {
            ggml_context * wctx = ggml_init({ 2 * 1024 * 1024, nullptr, true });
            ggml_tensor * sw = ggml_new_tensor_3d(wctx, GGML_TYPE_Q4_0, SK, SN, sn_exp);
            ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, cuda);
            set_tensor_f32(sw, h_sw);

            ggml_context * ctx = ggml_init({ 2 * 1024 * 1024, nullptr, true });
            ggml_tensor * sx   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, SK, 1, 1);
            ggml_tensor * sids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, sn_used, 1);
            ggml_tensor * sy   = ggml_mul_mat_id(ctx, sw, sx, sids);
            ggml_cgraph * gf   = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, sy);
            // Test BOTH an exact-size 40-byte cudaMalloc (memcheck catches any store at bytes 40..51)
            // AND a 40+32-byte canary buffer (explicitly verifies bytes 40..71 stay untouched even without memcheck!).
            const size_t exact_bytes = size_t(SN * sn_used) * sizeof(float);
            float * exact_dev = nullptr;
            TEST_CUDA_CHECK(cudaMalloc(&exact_dev, exact_bytes));
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
            void * orig_sy_data = sy->data;
            sy->data = exact_dev;
            set_tensor_f32(sx, h_sx);
            ggml_backend_tensor_set(sids, tc.first.data(), 0, ggml_nbytes(sids));
            std::vector<float> py(SN * sn_used, -777.0f);
            TEST_CUDA_CHECK(cudaMemcpy(exact_dev, py.data(), exact_bytes, cudaMemcpyHostToDevice));
            GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(cuda);
            std::vector<float> got(SN * sn_used);
            TEST_CUDA_CHECK(cudaMemcpy(got.data(), exact_dev, exact_bytes, cudaMemcpyDeviceToHost));
            TEST_CUDA_CHECK(cudaFree(exact_dev));

            // Second run with trailing 8-float canary immediately after element 9
            constexpr int n_canary = 8;
            float * canary_dev = nullptr;
            TEST_CUDA_CHECK(cudaMalloc(&canary_dev, size_t(SN * sn_used + n_canary) * sizeof(float)));
            std::vector<float> h_canary(SN * sn_used + n_canary, 12345.0f);
            for (int i = 0; i < SN * sn_used; ++i) h_canary[i] = -777.0f;
            TEST_CUDA_CHECK(cudaMemcpy(canary_dev, h_canary.data(), h_canary.size() * sizeof(float), cudaMemcpyHostToDevice));
            sy->data = canary_dev;
            GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(cuda);
            std::vector<float> h_canary_out(SN * sn_used + n_canary, 0.0f);
            TEST_CUDA_CHECK(cudaMemcpy(h_canary_out.data(), canary_dev, h_canary_out.size() * sizeof(float), cudaMemcpyDeviceToHost));
            for (int c = 0; c < n_canary; ++c) {
                GGML_ASSERT(h_canary_out[SN * sn_used + c] == 12345.0f && "MMVQ tail store overran trailing canary!");
            }
            TEST_CUDA_CHECK(cudaFree(canary_dev));
            sy->data = orig_sy_data;

            // Compute exact per-slot reference using single-expert MUL_MAT on the same Q4_0 weights
            std::vector<float> ref(SN * sn_used, 0.0f);
            for (int s = 0; s < sn_used; ++s) {
                const int32_t e = tc.first[s];
                if (e < 0) continue;
                ggml_context * rctx = ggml_init({ 2 * 1024 * 1024, nullptr, true });
                ggml_tensor * we = ggml_view_2d(rctx, sw, SK, SN, sw->nb[1], size_t(e) * sw->nb[2]);
                ggml_tensor * rx = ggml_new_tensor_2d(rctx, GGML_TYPE_F32, SK, 1);
                ggml_tensor * ry = ggml_mul_mat(rctx, we, rx);
                ggml_cgraph * rgf = ggml_new_graph(rctx);
                ggml_build_forward_expand(rgf, ry);
                ggml_backend_buffer_t rbuf = ggml_backend_alloc_ctx_tensors(rctx, cuda);
                set_tensor_f32(rx, h_sx);
                GGML_ASSERT(ggml_backend_graph_compute(cuda, rgf) == GGML_STATUS_SUCCESS);
                ggml_backend_synchronize(cuda);
                auto rv = get_tensor_f32(ry);
                memcpy(&ref[s * SN], rv.data(), SN * sizeof(float));
                ggml_backend_buffer_free(rbuf);
                ggml_free(rctx);
            }
            char lbl[80];
            snprintf(lbl, sizeof(lbl), "negid_smallk_q4_0_n5_%s", tc.second);
            ok &= check_bit_exact(lbl, got, ref);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            ggml_backend_buffer_free(wbuf);
            ggml_free(wctx);
        }
    }
    return ok;
}

// ----------------------------------------------------------------------------
// 9. R3 Finding 1 & R2 Findings 5/8: Sort-only host counting sort (F32 K=65 declines MMF!)
//    Tests valid duplicate expert IDs for BOTH ne11=1 (broadcast) AND ne11=2 (distinct rows!),
//    out-of-range positive IDs, negative IDs, poisoned dst -> exact 0.0f sentinel ONLY on masked slots,
//    AND an all-masked batch (ne_active_rows == 0) on both F32 K=65 and EXL3 pairs > 2048.
// ----------------------------------------------------------------------------
static bool test_mmid_sort_bounds_and_dups(ggml_backend_t cuda) {
    printf("[mmid_sort_bounds_and_dups]\n");
    bool ok = true;
    // K = 65 fails mmf.cu:163 (65 % 32 != 0), guaranteeing ggml_cuda_mul_mat_id enters the host counting sort!
    const int64_t K = 65, N = 64, n_exp = 16, n_used = 4, n_tok = 64;
    std::vector<float> h_w(K * N * n_exp);
    fill_f32(h_w, 9501, 0.3f);

    for (int64_t ne11 : { int64_t(1), int64_t(2) }) {
        std::vector<float> h_x(K * ne11 * n_tok);
        fill_f32(h_x, 9502 + uint32_t(ne11), 0.6f);
        if (ne11 == 2) {
            // Make activation row 1 strongly distinct from row 0 so [W3*x0, W3*x1] is distinguishable!
            for (int64_t t = 0; t < n_tok; ++t) {
                for (int64_t c = 0; c < K; ++c) {
                    h_x[(t * 2 + 1) * K + c] += 1.25f;
                }
            }
        }
        for (bool all_masked : { false, true }) {
            if (ne11 == 2 && all_masked) continue;
            std::vector<int32_t> h_ids(n_used * n_tok, -1);
            if (!all_masked) {
                for (int64_t t = 0; t < n_tok; ++t) {
                    if (t == 0) {
                        h_ids[0] = 3; h_ids[1] = 3; h_ids[2] = 5; h_ids[3] = 3;         // duplicates within row!
                    } else if (t == 1) {
                        h_ids[4] = 16; h_ids[5] = 999999; h_ids[6] = -1; h_ids[7] = 2; // out-of-range positive + negative + valid
                    } else if (t == 2) {
                        h_ids[8] = -7; h_ids[9] = 17; h_ids[10] = 4; h_ids[11] = 4;    // mixed invalid + dup
                    } else {
                        for (int64_t s = 0; s < n_used; ++s) {
                            h_ids[t * n_used + s] = int32_t((t + s * 3) % n_exp);
                        }
                    }
                }
            }

            ggml_context * ctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
            ggml_tensor * w   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, N, n_exp);
            ggml_tensor * x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, ne11, n_tok);
            ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);
            ggml_tensor * y   = ggml_mul_mat_id(ctx, w, x, ids);
            ggml_cgraph * gf  = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, y);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
            set_tensor_f32(w, h_w);
            set_tensor_f32(x, h_x);
            ggml_backend_tensor_set(ids, h_ids.data(), 0, ggml_nbytes(ids));
            std::vector<float> poison(ggml_nelements(y), -777.0f);
            set_tensor_f32(y, poison);
            GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(cuda);
            auto got = get_tensor_f32(y);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);

            std::vector<float> got_valid, ref_valid, got_masked, ref_masked;
            for (int64_t t = 0; t < n_tok; ++t) {
                for (int64_t s = 0; s < n_used; ++s) {
                    const int32_t e = h_ids[t * n_used + s];
                    if (e < 0 || e >= n_exp) {
                        for (int64_t r = 0; r < N; ++r) {
                            got_masked.push_back(got[(t * n_used + s) * N + r]);
                            ref_masked.push_back(0.0f);
                        }
                        continue;
                    }
                    const int64_t xrow = t * ne11 + (s % ne11);
                    for (int64_t r = 0; r < N; ++r) {
                        float acc = 0.0f;
                        for (int64_t c = 0; c < K; ++c) {
                            acc += h_w[(e * N + r) * K + c] * h_x[xrow * K + c];
                        }
                        got_valid.push_back(got[(t * n_used + s) * N + r]);
                        ref_valid.push_back(acc);
                    }
                }
            }
            char lv[64], lm[64];
            snprintf(lv, sizeof(lv), "mmid_sort_k65_ne11_%d_valid_incl_dups", int(ne11));
            snprintf(lm, sizeof(lm), "mmid_sort_k65_ne11_%d_masked_zero", int(ne11));
            if (!all_masked) {
                ok &= check_close(lv, got_valid, ref_valid, 5e-3f, 5e-3f);
                ok &= check_bit_exact(lm, got_masked, ref_masked);
            } else {
                ok &= check_bit_exact("mmid_sort_k65_all_masked_zero", got_masked, ref_masked);
            }
        }
    }

    // Also test all-masked EXL3 grouped prefill (pairs = 2400 > 2048, ne_active_rows = 0) from poisoned storage!
    if (exl3_gpu_supported(cuda)) {
        const ggml_type t4 = ggml_exl3_type(4, 2);
        const int64_t EK = 256, EN = 128, en_exp = 8, en_used = 8, en_tok = 300;
        ggml_context * ctx = ggml_init({ 32 * 1024 * 1024, nullptr, true });
        ggml_tensor * w   = ggml_new_tensor_3d(ctx, t4, EK, EN, en_exp);
        ggml_tensor * svh = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, EN, en_exp);
        ggml_tensor * suh = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, EK, en_exp);
        ggml_tensor * x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, EK, 1, en_tok);
        ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, en_used, en_tok);
        ggml_tensor * y   = ggml_mul_mat_id(ctx, w, x, ids);
        y->src[3] = svh; y->src[4] = suh;
        ggml_cgraph * gf  = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, y);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
        fill_exl3_random(w, svh, suh, 9555);
        std::vector<float> hx(EK * en_tok, 0.5f), poison(ggml_nelements(y), -777.0f), zeros(ggml_nelements(y), 0.0f);
        std::vector<int32_t> all_neg(en_used * en_tok, -1);
        set_tensor_f32(x, hx);
        ggml_backend_tensor_set(ids, all_neg.data(), 0, ggml_nbytes(ids));
        set_tensor_f32(y, poison);
        GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(cuda);
        ok &= check_bit_exact("mmid_sort_exl3_all_masked_zero", get_tensor_f32(y), zeros);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }

    // R4 Finding 3: Dispatch-positive duplicate-slot tests on ordinary MMF (small-batch T=1 AND large-batch T=20)
    // and ordinary MMQ (Q4_K T=16), with non-final duplicate expert, poisoned outputs, broadcast & distinct rows!
    {
        const int64_t DK = 256, DN = 256, dn_exp = 8, dn_used = 4;
        std::vector<float> h_dw(DK * DN * dn_exp);
        fill_f32(h_dw, 9571, 0.25f);

        struct dup_case { ggml_type wtype; int64_t n_tok; int64_t ne11; const char * tag; };
        const dup_case dcases[] = {
            { GGML_TYPE_BF16,  1, 1, "mmf_small_bf16_bcast" },     // small-batch MMF (T=1 <= 16), ne11=1
            { GGML_TYPE_BF16,  1, 4, "mmf_small_bf16_distinct" },  // small-batch MMF (T=1 <= 16), ne11=4
            { GGML_TYPE_BF16, 20, 1, "mmf_large_bf16_bcast" },     // large-batch MMF_IDS (T=20 > 16), ne11=1
            { GGML_TYPE_BF16, 20, 4, "mmf_large_bf16_distinct" },  // large-batch MMF_IDS (T=20 > 16), ne11=4
            { GGML_TYPE_Q4_K, 16, 1, "mmq_q4k_bcast" },            // MMQ (T=16 > MMVQ_MAX_BATCH_SIZE), dedup_bcast=true
            { GGML_TYPE_Q4_K, 16, 4, "mmq_q4k_distinct" },         // MMQ (T=16 > MMVQ_MAX_BATCH_SIZE), distinct rows
        };

        for (const auto & dc : dcases) {
            std::vector<float> h_dx(DK * dc.ne11 * dc.n_tok);
            fill_f32(h_dx, 9580 + uint32_t(dc.n_tok * 10 + dc.ne11), 0.5f);
            if (dc.ne11 > 1) {
                for (int64_t t = 0; t < dc.n_tok; ++t) {
                    for (int64_t r = 0; r < dc.ne11; ++r) {
                        for (int64_t c = 0; c < DK; ++c) {
                            h_dx[(t * dc.ne11 + r) * DK + c] += 0.6f * float(r);
                        }
                    }
                }
            }
            if (dc.wtype == GGML_TYPE_BF16) {
                // Round activations to BF16 so single-row MUL_MAT (F32 mmvf) and MUL_MAT_ID (BF16 mmf) see identical operands.
                std::vector<ggml_bf16_t> btmp(h_dx.size());
                ggml_fp32_to_bf16_row(h_dx.data(), btmp.data(), h_dx.size());
                ggml_bf16_to_fp32_row(btmp.data(), h_dx.data(), h_dx.size());
            }
            // Non-final duplicate expert (expert 1 out of 8!) in multiple slots + masked slot on token 1
            std::vector<int32_t> h_dids(dn_used * dc.n_tok);
            for (int64_t t = 0; t < dc.n_tok; ++t) {
                if (t == 0) {
                    h_dids[0] = 1; h_dids[1] = 1; h_dids[2] = 3; h_dids[3] = 1; // triple duplicate of non-final expert 1!
                } else if (t == 1) {
                    h_dids[t * dn_used + 0] = 2; h_dids[t * dn_used + 1] = -1;
                    h_dids[t * dn_used + 2] = 2; h_dids[t * dn_used + 3] = 5;   // duplicate + masked -1!
                } else {
                    h_dids[t * dn_used + 0] = int32_t((t) % dn_exp);
                    h_dids[t * dn_used + 1] = int32_t((t) % dn_exp);            // duplicate on every token!
                    h_dids[t * dn_used + 2] = int32_t((t + 2) % dn_exp);
                    h_dids[t * dn_used + 3] = int32_t((t + 5) % dn_exp);
                }
            }

            ggml_context * wctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
            ggml_tensor * dw = ggml_new_tensor_3d(wctx, dc.wtype, DK, DN, dn_exp);
            ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, cuda);
            set_tensor_f32(dw, h_dw);

            ggml_context * ctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
            ggml_tensor * dx   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, DK, dc.ne11, dc.n_tok);
            ggml_tensor * dids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, dn_used, dc.n_tok);
            ggml_tensor * dy   = ggml_mul_mat_id(ctx, dw, dx, dids);
            ggml_cgraph * gf   = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, dy);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
            set_tensor_f32(dx, h_dx);
            ggml_backend_tensor_set(dids, h_dids.data(), 0, ggml_nbytes(dids));
            std::vector<float> py(ggml_nelements(dy), -777.0f);
            set_tensor_f32(dy, py);
            GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(cuda);
            auto got = get_tensor_f32(dy);

            // Independent per-slot single-expert MUL_MAT reference on the exact same GPU weights
            std::vector<float> ref(ggml_nelements(dy), 0.0f);
            for (int64_t e = 0; e < dn_exp; ++e) {
                std::vector<std::pair<int64_t, int64_t>> slots;
                for (int64_t t = 0; t < dc.n_tok; ++t) {
                    for (int64_t s = 0; s < dn_used; ++s) {
                        if (h_dids[t * dn_used + s] == e) slots.push_back({ t, s });
                    }
                }
                if (slots.empty()) continue;
                const int64_t m_e = int64_t(slots.size());
                ggml_context * rctx = ggml_init({ 8 * 1024 * 1024, nullptr, true });
                ggml_tensor * we = ggml_view_2d(rctx, dw, DK, DN, dw->nb[1], size_t(e) * dw->nb[2]);
                ggml_tensor * rx = ggml_new_tensor_2d(rctx, GGML_TYPE_F32, DK, m_e);
                ggml_tensor * ry = ggml_mul_mat(rctx, we, rx);
                ggml_cgraph * rgf = ggml_new_graph(rctx);
                ggml_build_forward_expand(rgf, ry);
                ggml_backend_buffer_t rbuf = ggml_backend_alloc_ctx_tensors(rctx, cuda);
                std::vector<float> hrx(m_e * DK);
                for (int64_t j = 0; j < m_e; ++j) {
                    const int64_t xrow = slots[j].first * dc.ne11 + (slots[j].second % dc.ne11);
                    memcpy(&hrx[j * DK], &h_dx[xrow * DK], DK * sizeof(float));
                }
                set_tensor_f32(rx, hrx);
                GGML_ASSERT(ggml_backend_graph_compute(cuda, rgf) == GGML_STATUS_SUCCESS);
                ggml_backend_synchronize(cuda);
                auto rv = get_tensor_f32(ry);
                for (int64_t j = 0; j < m_e; ++j) {
                    const size_t off = size_t(slots[j].first * dn_used + slots[j].second) * DN;
                    memcpy(&ref[off], &rv[j * DN], DN * sizeof(float));
                }
                ggml_backend_buffer_free(rbuf);
                ggml_free(rctx);
            }

            // Separate exact 0.0f check on masked slots and close check on valid duplicate slots
            std::vector<float> gm, rm;
            for (int64_t t = 0; t < dc.n_tok; ++t) {
                for (int64_t s = 0; s < dn_used; ++s) {
                    if (h_dids[t * dn_used + s] < 0) {
                        const size_t off = size_t(t * dn_used + s) * DN;
                        gm.insert(gm.end(), got.begin() + off, got.begin() + off + DN);
                        rm.insert(rm.end(), DN, 0.0f);
                    }
                }
            }
            const float tol = (dc.wtype == GGML_TYPE_BF16) ? 1e-4f : 5e-2f;
            ok &= check_close((std::string("mmid_dup_") + dc.tag).c_str(), got, ref, tol, 0.0f);
            if (!gm.empty()) {
                ok &= check_bit_exact((std::string("mmid_dup_") + dc.tag + "_masked_zero").c_str(), gm, rm);
            }
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            ggml_backend_buffer_free(wbuf);
            ggml_free(wctx);
        }
    }
    return ok;
}

// ----------------------------------------------------------------------------
// 10. Finding 6: Skewed EXL3 grouped prefill (pairs > 2048) preserving per-expert INT8 vs FP16 arithmetic
// ----------------------------------------------------------------------------
static bool test_exl3_grouped_prefill(ggml_backend_t cuda, ggml_backend_dev_t gpu_dev) {
    printf("[exl3_grouped_prefill]\n");
    if (!exl3_gpu_supported(cuda)) {
        printf("  SKIP [exl3_grouped_prefill]: EXL3 unsupported on device\n");
        return true;
    }
    const ggml_type t4 = ggml_exl3_type(4, 2);
    const int64_t K = 256, N = 256, n_exp = 16, n_used = 8, n_tok = 300; // 2400 pairs > 2048

    ggml_context * wctx = ggml_init({ 32 * 1024 * 1024, nullptr, true });
    ggml_tensor * w   = ggml_new_tensor_3d(wctx, t4, K, N, n_exp);
    ggml_tensor * svh = ggml_new_tensor_2d(wctx, GGML_TYPE_F16, N, n_exp);
    ggml_tensor * suh = ggml_new_tensor_2d(wctx, GGML_TYPE_F16, K, n_exp);
    ggml_tensor * x   = ggml_new_tensor_3d(wctx, GGML_TYPE_F32, K, 1, n_tok);
    ggml_tensor * ids = ggml_new_tensor_2d(wctx, GGML_TYPE_I32, n_used, n_tok);
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, cuda);
    ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    fill_exl3_random(w, svh, suh, 7001);

    std::vector<float> hx(K * n_tok);
    fill_f32(hx, 7002, 0.7f);
    set_tensor_f32(x, hx);

    // Construct skewed routing spanning BOTH the SM120 INT8/FP16 boundary (8/9) AND the SM86 boundary (16/17),
    // plus 0-token expert & -1 masked slots (verified == 0.0f from poisoned dst!).
    std::vector<int32_t> hids(n_used * n_tok, -1);
    for (int64_t t = 0; t < n_tok; ++t) {
        hids[t * n_used + 0] = (t < 9)  ? 0 : 1;           // expert 0: 9 toks (SM120 FP16 boundary!), expert 1: 291 toks
        hids[t * n_used + 1] = (t < 1)  ? 2 : 3;           // expert 2: 1 tok (INT8), expert 3: 299 toks
        hids[t * n_used + 2] = (t < 4)  ? 4 : 5;           // expert 4: 4 toks (INT8), expert 5: 296 toks
        hids[t * n_used + 3] = (t < 8)  ? 6 : 7;           // expert 6: 8 toks (SM120 INT8 boundary!), expert 7: 292 toks
        hids[t * n_used + 4] = (t < 16) ? 8 : 9;           // expert 8: 16 toks (SM86 INT8 / SM120 FP16), expert 9: 284 toks
        hids[t * n_used + 5] = (t < 17) ? 10 : 11;         // expert 10: 17 toks (SM86 FP16 boundary!), expert 11: 283 toks
        hids[t * n_used + 6] = (t < 33) ? 12 : 13;         // expert 12: 33 toks, expert 13: 267 toks
        hids[t * n_used + 7] = (t < 2)  ? 14 : ((t % 5 == 0) ? -1 : 13); // expert 14: 2 toks (INT8), expert 15: 0 toks, -1 slots
    }
    ggml_backend_tensor_set(ids, hids.data(), 0, ggml_nbytes(ids));

    // Run grouped prefill via MUL_MAT_ID (2400 pairs) from poisoned destination storage
    std::vector<float> grouped_out;
    {
        ggml_context * gctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
        ggml_tensor * y = ggml_mul_mat_id(gctx, w, x, ids);
        y->src[3] = svh;
        y->src[4] = suh;
        ggml_cgraph * gf = ggml_new_graph(gctx);
        ggml_build_forward_expand(gf, y);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(gctx, cuda);
        std::vector<float> poison(ggml_nelements(y), -777.0f);
        set_tensor_f32(y, poison);
        GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(cuda);
        grouped_out = get_tensor_f32(y);
        ggml_backend_buffer_free(buf);
        ggml_free(gctx);
    }

    // Query production INT8 cutoff for the active backend device (respects compiled arch & GGML_CUDA_EXL3_INT8 policy).
    using int8_max_m_fn_t = int (*)(ggml_backend_dev_t, int);
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(gpu_dev);
    auto max_m_fn = reinterpret_cast<int8_max_m_fn_t>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_exl3_int8_max_m"));
    GGML_ASSERT(max_m_fn != nullptr);
    const int64_t max_int8_m = max_m_fn(gpu_dev, 4);

    // Exact per-expert sorted oracle (every valid slot computes its own dot; only negative slots are masked to 0.0f)
    std::vector<std::vector<std::pair<int64_t, int64_t>>> exp_toks(n_exp);
    std::vector<float> got_masked, ref_masked;
    for (int64_t t = 0; t < n_tok; ++t) {
        for (int64_t s = 0; s < n_used; ++s) {
            const int32_t e = hids[t * n_used + s];
            if (e < 0) {
                const size_t goff = size_t(t * n_used + s) * N;
                got_masked.insert(got_masked.end(), grouped_out.begin() + goff, grouped_out.begin() + goff + N);
                ref_masked.insert(ref_masked.end(), N, 0.0f);
            } else {
                exp_toks[e].push_back({ t, s });
            }
        }
    }

    std::vector<float> grp_int8, ref_int8, grp_fp16, ref_fp16;
    for (int64_t e = 0; e < n_exp; ++e) {
        const int64_t m_e = (int64_t) exp_toks[e].size();
        if (m_e == 0) continue;
        ggml_context * gctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
        ggml_tensor * xe = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, K, m_e);
        ggml_tensor * we = ggml_view_2d(gctx, w, K, N, w->nb[1], e * w->nb[2]);
        ggml_tensor * sv = ggml_view_1d(gctx, svh, N, e * svh->nb[1]);
        ggml_tensor * su = ggml_view_1d(gctx, suh, K, e * suh->nb[1]);
        ggml_tensor * ye = ggml_mul_mat(gctx, we, xe);
        ye->src[2] = sv;
        ye->src[3] = su;
        ggml_cgraph * gf = ggml_new_graph(gctx);
        ggml_build_forward_expand(gf, ye);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(gctx, cuda);
        std::vector<float> hxe(m_e * K);
        for (int64_t j = 0; j < m_e; ++j) {
            memcpy(&hxe[j * K], &hx[exp_toks[e][j].first * K], K * sizeof(float));
        }
        set_tensor_f32(xe, hxe);
        GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(cuda);
        auto ref_e = get_tensor_f32(ye);
        ggml_backend_buffer_free(buf);
        ggml_free(gctx);

        auto & dst_g = (m_e <= max_int8_m) ? grp_int8 : grp_fp16;
        auto & dst_r = (m_e <= max_int8_m) ? ref_int8 : ref_fp16;
        for (int64_t j = 0; j < m_e; ++j) {
            const int64_t t = exp_toks[e][j].first;
            const int64_t s = exp_toks[e][j].second;
            const size_t goff = size_t(t * n_used + s) * N;
            dst_g.insert(dst_g.end(), grouped_out.begin() + goff, grouped_out.begin() + goff + N);
            dst_r.insert(dst_r.end(), ref_e.begin() + j * N, ref_e.begin() + (j + 1) * N);
        }
    }

    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
    // INT8 experts (m_e <= max_int8_m) run the exact same per-plane INT8 executor (bit-exact 0 ULP);
    // FP16 experts (m_e > max_int8_m) match owner-approved pure-absolute FP32 reduction-order ceiling (<= 1e-5, rtol=0).
    return check_bit_exact("exl3_grouped_prefill_int8_experts_bitexact", grp_int8, ref_int8) &&
           check_close("exl3_grouped_prefill_fp16_experts_f32accum", grp_fp16, ref_fp16, 1e-5f, 0.0f) &&
           check_bit_exact("exl3_grouped_prefill_masked_slots_zero", got_masked, ref_masked);
}

// ----------------------------------------------------------------------------
// 11. Finding 4: Real Inkling-2 loop_ctrl split-K=3 (n=2304, rank=64, T=1)
//     Tests observable `down` (gate) output, external `down` reader, and batch3 (+ post-norm)
// ----------------------------------------------------------------------------
static bool test_loop_ctrl_split3(ggml_backend_t cuda, ggml_backend_t cpu) {
    printf("[loop_ctrl_split3]\n");
    bool ok = true;
    const int64_t N = 2304, R = 64, T = 1;
    const float eps = 1e-6f, norm_eps = 1e-6f;

    std::vector<float> h_cur[3], h_msg[3], h_wd[3], h_wf[3], h_wg[3], h_nw[3];
    for (int j = 0; j < 3; ++j) {
        h_cur[j].resize(N * T); h_msg[j].resize(N * T);
        h_wd[j].resize(2 * N * R); h_wf[j].resize(R * N); h_wg[j].resize(R * N); h_nw[j].resize(N);
        fill_f32(h_cur[j], 8001 + j, 0.8f);
        fill_f32(h_msg[j], 8011 + j, 0.8f);
        fill_f32(h_wd[j],  8021 + j, 0.12f);
        fill_f32(h_wf[j],  8031 + j, 0.12f);
        fill_f32(h_wg[j],  8041 + j, 0.12f);
        fill_f32(h_nw[j],  8051 + j, 0.9f);
    }

    auto build_one_ctrl = [&](ggml_context * ctx, ggml_tensor * cur, ggml_tensor * msg,
            ggml_tensor * wd, ggml_tensor * wf, ggml_tensor * wg, ggml_tensor * nw,
            ggml_tensor * & down_out, bool block_fusion) -> ggml_tensor * {
        ggml_tensor * c3   = ggml_reshape_3d(ctx, cur, N, 1, T);
        ggml_tensor * m3   = ggml_reshape_3d(ctx, msg, N, 1, T);
        ggml_tensor * cc   = ggml_concat(ctx, c3, m3, 1);
        ggml_tensor * rn   = ggml_rms_norm(ctx, cc, eps);
        if (block_fusion) ggml_set_output(rn); // blocks loop_ctrl fusion cleanly
        ggml_tensor * rsh  = ggml_reshape_2d(ctx, rn, 2 * N, T);
        ggml_tensor * down = ggml_mul_mat(ctx, wd, rsh);
        down_out = down;
        ggml_tensor * f    = ggml_tanh(ctx, ggml_mul_mat(ctx, wf, down));
        ggml_tensor * kept = ggml_sub(ctx, cur, ggml_mul(ctx, f, cur));
        ggml_tensor * g    = ggml_tanh(ctx, ggml_mul_mat(ctx, wg, down));
        ggml_tensor * dst  = ggml_add(ctx, kept, ggml_mul(ctx, g, msg));
        if (nw != nullptr) {
            dst = ggml_mul(ctx, ggml_rms_norm(ctx, dst, norm_eps), nw);
        }
        return dst;
    };

    // 11a. Single controller: gate (`down`) marked as OUTPUT AND separately read by a consumer!
    for (bool with_ext_reader : { false, true }) {
        auto run_single = [&](ggml_backend_t be, bool block_fusion,
                std::vector<float> & gate_v, std::vector<float> & dst_v, std::vector<float> & ext_v) {
            ggml_context * ctx = ggml_init({ 32 * 1024 * 1024, nullptr, true });
            ggml_tensor * cur = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N, T);
            ggml_tensor * msg = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N, T);
            ggml_tensor * wd  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2 * N, R);
            ggml_tensor * wf  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, R, N);
            ggml_tensor * wg  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, R, N);
            ggml_tensor * down = nullptr;
            ggml_tensor * dst  = build_one_ctrl(ctx, cur, msg, wd, wf, wg, nullptr, down, block_fusion);
            ggml_set_output(down);
            ggml_set_output(dst);
            ggml_tensor * ext = with_ext_reader ? ggml_scale(ctx, down, 2.5f) : nullptr;
            if (ext) ggml_set_output(ext);

            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, dst);
            if (ext) ggml_build_forward_expand(gf, ext);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
            set_tensor_f32(cur, h_cur[0]); set_tensor_f32(msg, h_msg[0]);
            set_tensor_f32(wd,  h_wd[0]);  set_tensor_f32(wf,  h_wf[0]); set_tensor_f32(wg, h_wg[0]);
            // Poison `down` with sentinel values to prove the fused kernel actually materializes it!
            std::vector<float> poison(R * T, -777.0f);
            set_tensor_f32(down, poison);

            GGML_ASSERT(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(be);
            gate_v = get_tensor_f32(down);
            dst_v  = get_tensor_f32(dst);
            if (ext) ext_v = get_tensor_f32(ext);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
        };
        std::vector<float> fg, fd, fe, ug, ud, ue, cg, cd, ce;
        run_single(cuda, false, fg, fd, fe);
        run_single(cuda, true,  ug, ud, ue);
        const char * sfx = with_ext_reader ? "ext_reader" : "gate_output";
        ok &= check_close((std::string("loop_ctrl_single_split3_") + sfx + ".gate").c_str(), fg, ug, 1e-4f, 0.0f);
        ok &= check_close((std::string("loop_ctrl_single_split3_") + sfx + ".dst").c_str(),  fd, ud, 1e-4f, 0.0f);
        if (with_ext_reader) {
            ok &= check_close("loop_ctrl_single_split3_ext_reader.ext", fe, ue, 2.5e-4f, 0.0f);
        } else {
            run_single(cpu, false, cg, cd, ce);
            ok &= check_close("loop_ctrl_single_split3.vs_cpu", fd, cd, 1e-4f, 1e-4f);
        }
    }

    // 11b. Real batch3 (3 consecutive independent controllers, with and without post-norm)
    for (bool with_norm : { false, true }) {
        auto run_batch3 = [&](ggml_backend_t be, bool block_fusion) {
            ggml_context * ctx = ggml_init({ 64 * 1024 * 1024, nullptr, true });
            ggml_tensor * cur[3], * msg[3], * wd[3], * wf[3], * wg[3], * nw[3], * dst[3];
            ggml_cgraph * gf = ggml_new_graph(ctx);
            for (int j = 0; j < 3; ++j) {
                cur[j] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N, T);
                msg[j] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N, T);
                wd[j]  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2 * N, R);
                wf[j]  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, R, N);
                wg[j]  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, R, N);
                nw[j]  = with_norm ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, N) : nullptr;
                ggml_tensor * down = nullptr;
                dst[j] = build_one_ctrl(ctx, cur[j], msg[j], wd[j], wf[j], wg[j], nw[j], down, block_fusion);
                ggml_set_output(dst[j]);
                ggml_build_forward_expand(gf, dst[j]);
            }
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
            for (int j = 0; j < 3; ++j) {
                set_tensor_f32(cur[j], h_cur[j]); set_tensor_f32(msg[j], h_msg[j]);
                set_tensor_f32(wd[j],  h_wd[j]);  set_tensor_f32(wf[j],  h_wf[j]); set_tensor_f32(wg[j], h_wg[j]);
                if (nw[j]) set_tensor_f32(nw[j], h_nw[j]);
            }
            GGML_ASSERT(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(be);
            std::vector<float> flat;
            for (int j = 0; j < 3; ++j) {
                auto v = get_tensor_f32(dst[j]);
                flat.insert(flat.end(), v.begin(), v.end());
            }
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return flat;
        };
        const char * lbl = with_norm ? "loop_ctrl_batch3_norm" : "loop_ctrl_batch3_plain";
        ok &= check_close((std::string(lbl) + ".vs_unfused_cuda").c_str(), run_batch3(cuda, false), run_batch3(cuda, true), 1e-4f, 0.0f);
        ok &= check_close((std::string(lbl) + ".vs_cpu").c_str(),          run_batch3(cuda, false), run_batch3(cpu,  false), 1e-4f, 1e-4f);
    }
    return ok;
}

// ----------------------------------------------------------------------------
// 12. Parallel prefill moe_reduce_short_conv & REAL short_conv_kv_d128 (SET_ROWS tail + dyn + rollback kw=4)
// ----------------------------------------------------------------------------
static bool test_prefill_short_conv_parallel(ggml_backend_t cuda, ggml_backend_t cpu) {
    printf("[prefill_short_conv_parallel]\n");
    bool ok = true;
    const int64_t Ts = 64, K_conv = 4;

    // 12a. moe_reduce_short_conv_f32 multi-run prefill (Ts=64, S=1 and S=2, has_res=0/1)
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

            auto run = [&](ggml_backend_t be, bool block_fusion, std::vector<float> & out_v, std::vector<float> & st_v) {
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
                if (block_fusion) ggml_set_output(acc);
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
            std::vector<float> go, gs, uo, us, ro, rs;
            run(cuda, false, go, gs);
            run(cuda, true,  uo, us);
            char l1[64], l2[64];
            snprintf(l1, sizeof(l1), "prefill_moe_sc_S%d_r%d.out", int(S), int(with_res));
            snprintf(l2, sizeof(l2), "prefill_moe_sc_S%d_r%d.st",  int(S), int(with_res));
            ok &= check_bit_exact(l1, go, uo);
            ok &= check_bit_exact(l2, gs, us);
            if (S == 2 && with_res) {
                run(cpu, false, ro, rs);
                ok &= check_close("prefill_moe_sc_S2_r1.vs_cpu", go, ro, 1e-4f, 1e-4f);
            }
        }
    }

    // 12b. REAL short_conv_kv_f32_d128 (S=1, Ts=64, H=8, D=128, C=1024, K=4)
    //      Matches ggml-cuda.cu:8375-8455 (K-tail L2_NORM->SCALE->VIEW->SET_ROWS and V-tail RMS_NORM->VIEW->SET_ROWS),
    //      with real per-lag dynamic taps (dyn=0/1), F16 & F32 KV cache, AND rollback ring-state (kw=4)!
    {
        const int64_t H = 8, D = 128, C = H * D, K1 = K_conv - 1, kv_rows = Ts + 16;
        std::vector<float> h_cur(C * Ts), h_past(K1 * C), h_cw(K_conv * C), h_dyn(K_conv * H * Ts);
        std::vector<float> h_kv_init(C * kv_rows);
        fill_f32(h_cur,     9101, 0.6f);
        fill_f32(h_past,    9102, 0.5f);
        fill_f32(h_cw,      9103, 0.3f);
        fill_f32(h_dyn,     9104, 0.25f);
        fill_f32(h_kv_init, 9105, 0.9f); // non-zero sentinel to verify untouched KV rows stay intact!
        std::vector<int64_t> h_kv_idxs(Ts);
        for (int64_t t = 0; t < Ts; ++t) h_kv_idxs[t] = 5 + t; // rows 0..4 and 69..79 untouched

        struct kv_cfg { bool is_k; bool has_dyn; ggml_type kv_type; int64_t kw; const char * tag; };
        const kv_cfg cfgs[] = {
            { true,  false, GGML_TYPE_F16, 1, "K_f16_static_kw1" },
            { true,  true,  GGML_TYPE_F16, 4, "K_f16_dyn_kw4_rollback" },
            { false, false, GGML_TYPE_F16, 1, "V_f16_static_kw1" },
            { false, true,  GGML_TYPE_F32, 4, "V_f32_dyn_kw4_rollback" },
        };
        for (const auto & c : cfgs) {
            const int64_t n_slots = (c.kw > 1) ? 8 : 1;
            auto run_kv = [&](bool block_fusion, std::vector<uint8_t> & kv_bytes, std::vector<float> & st_v) {
                ggml_context * ctx = ggml_init({ 64 * 1024 * 1024, nullptr, true });
                ggml_tensor * cur   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C, Ts);
                ggml_tensor * past0 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K1 * C, 1);
                ggml_tensor * state = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, K1 * n_slots * C);
                ggml_tensor * cw    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K_conv, C);
                ggml_tensor * dyn   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K_conv * H, Ts);
                ggml_tensor * kv    = ggml_new_tensor_2d(ctx, c.kv_type, C, kv_rows);
                ggml_tensor * idxs  = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, Ts);

                ggml_tensor * pv  = ggml_view_3d(ctx, past0, K1, C, 1, K1 * sizeof(float), K1 * C * sizeof(float), 0);
                ggml_tensor * cat = ggml_concat(ctx, pv, ggml_transpose(ctx, ggml_reshape_3d(ctx, cur, C, Ts, 1)), 0);
                ggml_tensor * st_op = nullptr;
                if (c.kw > 1) {
                    ggml_tensor * win = ggml_view_4d(ctx, cat, K1, c.kw, C, 1, sizeof(float), cat->nb[1], cat->nb[2], (Ts - (c.kw - 1)) * sizeof(float));
                    ggml_tensor * ar  = ggml_arange(ctx, 0.0f, float(n_slots), 1.0f);
                    ggml_tensor * sb  = ggml_scale_bias(ctx, ar, -1.0f, float(n_slots - 1));
                    ggml_tensor * cs  = ggml_cast(ctx, sb, GGML_TYPE_I32);
                    ggml_tensor * ord = ggml_view_1d(ctx, cs, c.kw, (n_slots - c.kw) * sizeof(int32_t));
                    ggml_tensor * sl  = ggml_view_4d(ctx, state, K1, n_slots, C, 1, K1 * sizeof(float), K1 * n_slots * sizeof(float), K1 * n_slots * C * sizeof(float), 0);
                    st_op = ggml_set_rows(ctx, sl, win, ord);
                } else {
                    ggml_tensor * tail = ggml_view_3d(ctx, cat, K1, C, 1, cat->nb[1], cat->nb[2], Ts * sizeof(float));
                    ggml_tensor * cell = ggml_view_2d(ctx, state, K1 * C, 1, K1 * C * sizeof(float), 0);
                    st_op = ggml_cpy(ctx, tail, cell);
                }
                ggml_tensor * conv = ggml_reshape_2d(ctx, ggml_ssm_conv(ctx, cat, cw), C, Ts);
                ggml_tensor * out_t = conv;
                if (c.has_dyn) {
                    ggml_tensor * d3 = ggml_reshape_3d(ctx, dyn, K_conv, H, Ts);
                    for (int64_t lag = 0; lag < K_conv; ++lag) {
                        ggml_tensor * win  = ggml_view_3d(ctx, cat, Ts, C, 1, cat->nb[1], cat->nb[2], (K1 - lag) * sizeof(float));
                        ggml_tensor * tr   = ggml_transpose(ctx, win);
                        ggml_tensor * ct   = ggml_cont(ctx, tr);
                        ggml_tensor * wr   = ggml_reshape_3d(ctx, ct, C / H, H, Ts);
                        ggml_tensor * tap  = ggml_view_3d(ctx, d3, 1, H, Ts, dyn->nb[0] * K_conv, dyn->nb[1], lag * sizeof(float));
                        ggml_tensor * mul  = ggml_mul(ctx, wr, tap);
                        ggml_tensor * term = ggml_reshape_2d(ctx, mul, C, Ts);
                        out_t = ggml_add(ctx, out_t, term);
                    }
                }
                ggml_tensor * sc = ggml_scale(ctx, ggml_add(ctx, cur, out_t), 0.5f);
                if (block_fusion) ggml_set_output(sc);
                ggml_tensor * rsh = ggml_reshape_3d(ctx, sc, D, H, Ts);
                ggml_tensor * normed = c.is_k
                    ? ggml_scale(ctx, ggml_l2_norm(ctx, rsh, 1e-6f), 4.0f)
                    : ggml_rms_norm(ctx, rsh, 1e-6f);
                ggml_tensor * vw = ggml_view_2d(ctx, normed, C, Ts, C * sizeof(float), 0);
                ggml_tensor * sr = ggml_set_rows(ctx, kv, vw, idxs);

                ggml_cgraph * gf = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, st_op);
                ggml_build_forward_expand(gf, sr);
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
                set_tensor_f32(cur, h_cur); set_tensor_f32(past0, h_past);
                set_tensor_f32(cw, h_cw);   set_tensor_f32(dyn, h_dyn);
                set_tensor_f32(kv, h_kv_init);
                ggml_backend_tensor_set(idxs, h_kv_idxs.data(), 0, ggml_nbytes(idxs));
                std::vector<float> st_init(K1 * n_slots * C, -13.0f); // sentinel for untouched rollback slots
                set_tensor_f32(state, st_init);

                GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
                ggml_backend_synchronize(cuda);
                kv_bytes = get_tensor_bytes(kv);
                st_v     = get_tensor_f32(state);
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
            };
            std::vector<uint8_t> f_kv, u_kv;
            std::vector<float> f_st, u_st;
            run_kv(false, f_kv, f_st);
            run_kv(true,  u_kv, u_st);

            // Convert KV cache bytes to F32 for clean comparison (and verify untouched rows are byte-exact!)
            auto bytes_to_f32 = [&](const std::vector<uint8_t> & b) {
                std::vector<float> v(C * kv_rows);
                if (c.kv_type == GGML_TYPE_F16) {
                    ggml_fp16_to_fp32_row((const ggml_fp16_t *) b.data(), v.data(), C * kv_rows);
                } else {
                    memcpy(v.data(), b.data(), b.size());
                }
                return v;
            };
            const size_t row_bytes = size_t(C) * ggml_type_size(c.kv_type);
            GGML_ASSERT(memcmp(f_kv.data(), u_kv.data(), 5 * row_bytes) == 0);
            GGML_ASSERT(memcmp(f_kv.data() + (5 + Ts) * row_bytes, u_kv.data() + (5 + Ts) * row_bytes, 11 * row_bytes) == 0);
            char l1[96], l2[96];
            snprintf(l1, sizeof(l1), "prefill_kv_sc_%s.kv", c.tag);
            snprintf(l2, sizeof(l2), "prefill_kv_sc_%s.st", c.tag);
            const float tol = (c.kv_type == GGML_TYPE_F16) ? 1e-3f : 1e-5f;
            ok &= check_close(l1, bytes_to_f32(f_kv), bytes_to_f32(u_kv), tol, 0.0f);
            ok &= check_bit_exact(l2, f_st, u_st);
        }
    }
    return ok;
}

// ----------------------------------------------------------------------------
// 13. Finding 8: EXL3 counter block init across aborted CUDA graph capture
//     (poisoned counters on stream 0 + fresh sibling stream 1 -> capture abort -> retry)
// ----------------------------------------------------------------------------
static __global__ void k_delay_sibling_stream(uint64_t ticks, volatile uint64_t * sink) {
    const uint64_t t0 = clock64();
    while (clock64() - t0 < ticks) {
    }
    if (sink) {
        *sink = clock64();
    }
}

static bool test_exl3_capture_abort_retry(ggml_backend_dev_t gpu_dev) {
    printf("[exl3_capture_abort_retry]\n");
    ggml_backend_t cuda2 = ggml_backend_dev_init(gpu_dev, nullptr);
    GGML_ASSERT(cuda2 != nullptr);
    if (!exl3_gpu_supported(cuda2)) {
        printf("  SKIP [exl3_capture_abort_retry]: EXL3 unsupported on device\n");
        ggml_backend_free(cuda2);
        return true;
    }
    bool ok = true;
    auto * cctx = static_cast<ggml_backend_cuda_context *>(cuda2->context);
    const ggml_type t4 = ggml_exl3_type(4, 2);
    const int64_t K = 256, N = 256, n_exp = 8, n_used = 4, K_conv = 4;

    ggml_context * wctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
    ggml_tensor * wd   = ggml_new_tensor_3d(wctx, t4, K, N, n_exp);
    ggml_tensor * svhd = ggml_new_tensor_2d(wctx, GGML_TYPE_F16, N, n_exp);
    ggml_tensor * suhd = ggml_new_tensor_2d(wctx, GGML_TYPE_F16, K, n_exp);
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, cuda2);
    ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    fill_exl3_random(wd, svhd, suhd, 9301);

    std::vector<float> hx(K * n_used), hprobs(n_used), hpast((K_conv - 1) * N), hcw(K_conv * N), hres(N);
    std::vector<int32_t> hids = { 0, 2, 4, 6 };
    fill_f32(hx, 9302, 0.7f); fill_f32(hprobs, 9303, 0.3f);
    fill_f32(hpast, 9304, 0.5f); fill_f32(hcw, 9305, 0.3f); fill_f32(hres, 9306, 0.5f);

    auto build_and_alloc = [&](bool block_fusion, ggml_context * & gctx, ggml_cgraph * & gf,
            ggml_backend_buffer_t & buf, ggml_tensor * & out_t) {
        gctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
        ggml_tensor * x     = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, K, n_used, 1);
        ggml_tensor * ids   = ggml_new_tensor_2d(gctx, GGML_TYPE_I32, n_used, 1);
        ggml_tensor * probs = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, 1, n_used, 1);
        ggml_tensor * past0 = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, (K_conv - 1) * N, 1);
        ggml_tensor * state = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, (K_conv - 1) * N, 1);
        ggml_tensor * cw    = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, K_conv, N);
        ggml_tensor * res   = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, N, 1);
        ggml_tensor * dn = ggml_mul_mat_id(gctx, wd, x, ids); dn->src[3] = svhd; dn->src[4] = suhd;
        if (block_fusion) ggml_set_output(dn);
        ggml_tensor * weighted = ggml_mul(gctx, dn, probs);
        ggml_tensor * acc = ggml_view_2d(gctx, weighted, N, 1, weighted->nb[2], 0);
        for (int e = 1; e < n_used; ++e) {
            acc = ggml_add(gctx, acc, ggml_view_2d(gctx, weighted, N, 1, weighted->nb[2], e * weighted->nb[1]));
        }
        ggml_tensor * pv   = ggml_view_3d(gctx, past0, K_conv - 1, N, 1, (K_conv - 1) * sizeof(float), (K_conv - 1) * N * sizeof(float), 0);
        ggml_tensor * cat  = ggml_concat(gctx, pv, ggml_transpose(gctx, ggml_reshape_3d(gctx, acc, N, 1, 1)), 0);
        ggml_tensor * tail = ggml_view_3d(gctx, cat, K_conv - 1, N, 1, cat->nb[1], cat->nb[2], sizeof(float));
        ggml_tensor * cell = ggml_view_2d(gctx, state, (K_conv - 1) * N, 1, state->nb[1], 0);
        ggml_tensor * cpy  = ggml_cpy(gctx, tail, cell);
        ggml_tensor * conv = ggml_reshape_2d(gctx, ggml_ssm_conv(gctx, cat, cw), N, 1);
        ggml_tensor * sc   = ggml_scale(gctx, ggml_add(gctx, acc, conv), 0.5f);
        out_t = ggml_add(gctx, res, sc);
        gf = ggml_new_graph(gctx);
        ggml_build_forward_expand(gf, cpy);
        ggml_build_forward_expand(gf, out_t);
        buf = ggml_backend_alloc_ctx_tensors(gctx, cuda2);
        set_tensor_f32(x, hx);
        ggml_backend_tensor_set(ids, hids.data(), 0, ggml_nbytes(ids));
        set_tensor_f32(probs, hprobs); set_tensor_f32(past0, hpast);
        set_tensor_f32(cw, hcw); set_tensor_f32(res, hres);
        std::vector<float> zout(N, -999.0f);
        set_tensor_f32(out_t, zout);
    };

    // First compute unfused reference on a separate clean context so cuda2's counters stay pristine!
    std::vector<float> ref_out;
    {
        ggml_backend_t cuda_ref = ggml_backend_dev_init(gpu_dev, nullptr);
        ggml_context * rctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
        ggml_tensor * rwd   = ggml_new_tensor_3d(rctx, t4, K, N, n_exp);
        ggml_tensor * rsvhd = ggml_new_tensor_2d(rctx, GGML_TYPE_F16, N, n_exp);
        ggml_tensor * rsuhd = ggml_new_tensor_2d(rctx, GGML_TYPE_F16, K, n_exp);
        ggml_tensor * x     = ggml_new_tensor_3d(rctx, GGML_TYPE_F32, K, n_used, 1);
        ggml_tensor * ids   = ggml_new_tensor_2d(rctx, GGML_TYPE_I32, n_used, 1);
        ggml_tensor * probs = ggml_new_tensor_3d(rctx, GGML_TYPE_F32, 1, n_used, 1);
        ggml_tensor * past0 = ggml_new_tensor_2d(rctx, GGML_TYPE_F32, (K_conv - 1) * N, 1);
        ggml_tensor * state = ggml_new_tensor_2d(rctx, GGML_TYPE_F32, (K_conv - 1) * N, 1);
        ggml_tensor * cw    = ggml_new_tensor_2d(rctx, GGML_TYPE_F32, K_conv, N);
        ggml_tensor * res   = ggml_new_tensor_2d(rctx, GGML_TYPE_F32, N, 1);
        ggml_tensor * dn = ggml_mul_mat_id(rctx, rwd, x, ids); dn->src[3] = rsvhd; dn->src[4] = rsuhd;
        ggml_set_output(dn);
        ggml_tensor * weighted = ggml_mul(rctx, dn, probs);
        ggml_tensor * acc = ggml_view_2d(rctx, weighted, N, 1, weighted->nb[2], 0);
        for (int e = 1; e < n_used; ++e) acc = ggml_add(rctx, acc, ggml_view_2d(rctx, weighted, N, 1, weighted->nb[2], e * weighted->nb[1]));
        ggml_tensor * pv   = ggml_view_3d(rctx, past0, K_conv - 1, N, 1, (K_conv - 1) * sizeof(float), (K_conv - 1) * N * sizeof(float), 0);
        ggml_tensor * cat  = ggml_concat(rctx, pv, ggml_transpose(rctx, ggml_reshape_3d(rctx, acc, N, 1, 1)), 0);
        ggml_tensor * tail = ggml_view_3d(rctx, cat, K_conv - 1, N, 1, cat->nb[1], cat->nb[2], sizeof(float));
        ggml_tensor * cell = ggml_view_2d(rctx, state, (K_conv - 1) * N, 1, state->nb[1], 0);
        ggml_tensor * cpy  = ggml_cpy(rctx, tail, cell);
        ggml_tensor * conv = ggml_reshape_2d(rctx, ggml_ssm_conv(rctx, cat, cw), N, 1);
        ggml_tensor * sc   = ggml_scale(rctx, ggml_add(rctx, acc, conv), 0.5f);
        ggml_tensor * out_t = ggml_add(rctx, res, sc);
        ggml_cgraph * gf = ggml_new_graph(rctx);
        ggml_build_forward_expand(gf, cpy);
        ggml_build_forward_expand(gf, out_t);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(rctx, cuda_ref);
        fill_exl3_random(rwd, rsvhd, rsuhd, 9301);
        set_tensor_f32(x, hx);
        ggml_backend_tensor_set(ids, hids.data(), 0, ggml_nbytes(ids));
        set_tensor_f32(probs, hprobs); set_tensor_f32(past0, hpast);
        set_tensor_f32(cw, hcw); set_tensor_f32(res, hres);
        GGML_ASSERT(ggml_backend_graph_compute(cuda_ref, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(cuda_ref);
        ref_out = get_tensor_f32(out_t);
        ggml_backend_buffer_free(buf);
        ggml_free(rctx);
        ggml_backend_free(cuda_ref);
    }

    // Part A: Poison stream 0 counters (0x7f) with inited=false, capture EXL3 down_reduce_short_conv,
    //         DISCARD capture without launching, assert device counters are already 0, then retry!
    {
        constexpr size_t bytes = 65536 * sizeof(int);
        int * poison_ptr = nullptr;
        TEST_CUDA_CHECK(cudaMalloc(&poison_ptr, bytes));
        TEST_CUDA_CHECK(cudaMemset(poison_ptr, 0x7f, bytes));
        TEST_CUDA_CHECK(cudaDeviceSynchronize());
        cctx->exl3_int8_counter_storage[0] = poison_ptr;
        cctx->exl3_int8_counter_init[0]    = false;

        ggml_context * gctx = nullptr; ggml_cgraph * gf = nullptr;
        ggml_backend_buffer_t buf = nullptr; ggml_tensor * out_t = nullptr;
        build_and_alloc(false, gctx, gf, buf, out_t);

        // Simulate first use during an external CUDA graph capture that gets aborted/discarded
        TEST_CUDA_CHECK(cudaStreamBeginCapture(cctx->stream(), cudaStreamCaptureModeRelaxed));
        cctx->external_capture = true;
        GGML_ASSERT(ggml_backend_graph_compute_async(cuda2, gf) == GGML_STATUS_SUCCESS);
        cctx->external_capture = false;
        cudaGraph_t discarded = nullptr;
        TEST_CUDA_CHECK(cudaStreamEndCapture(cctx->stream(), &discarded));
        if (discarded) TEST_CUDA_CHECK(cudaGraphDestroy(discarded));

        // Verify counters were zeroed OUTSIDE the discarded capture!
        std::vector<int> chk(64, -1);
        TEST_CUDA_CHECK(cudaMemcpy(chk.data(), cctx->exl3_int8_counter_storage[0], 64 * sizeof(int), cudaMemcpyDeviceToHost));
        for (int v : chk) {
            GGML_ASSERT(v == 0 && "counter block remained poisoned after aborted capture!");
        }
        GGML_ASSERT(cctx->exl3_int8_counter_init[0]);

        // Retry outside capture: must produce exact output (not hung or suppressed by poisoned counters!)
        GGML_ASSERT(ggml_backend_graph_compute(cuda2, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(cuda2);
        ok &= check_bit_exact("exl3_capture_abort_retry_poisoned_s0", get_tensor_f32(out_t), ref_out);
        ggml_backend_buffer_free(buf);
        ggml_free(gctx);
    }

    // Part B: REAL fresh sibling stream 1 (ws[1] == nullptr) via a 2-stream concurrent plan!
    //         Branch 1 runs EXL3 down_reduce_short_conv on sibling stream 1 inside an aborted capture;
    //         verify storage[1] is allocated & zeroed OUTSIDE the discarded capture, then retry cleanly!
    {
        GGML_ASSERT(cctx->exl3_int8_counter_storage[1] == nullptr);
        ggml_context * gctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
        ggml_tensor * root_in = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, N);
        ggml_tensor * root    = ggml_scale(gctx, root_in, 1.0f); // fork node
        ggml_tensor * b0      = ggml_scale(gctx, root, 0.0f);    // branch on stream 2 (or 0)

        ggml_tensor * x     = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, K, n_used, 1);
        ggml_tensor * ids   = ggml_new_tensor_2d(gctx, GGML_TYPE_I32, n_used, 1);
        ggml_tensor * probs = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, 1, n_used, 1);
        ggml_tensor * past0 = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, (K_conv - 1) * N, 1);
        ggml_tensor * state = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, (K_conv - 1) * N, 1);
        ggml_tensor * cw    = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, K_conv, N);
        ggml_tensor * res   = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, N, 1);
        ggml_tensor * dn = ggml_mul_mat_id(gctx, wd, x, ids); dn->src[3] = svhd; dn->src[4] = suhd;
        ggml_tensor * weighted = ggml_mul(gctx, dn, probs);
        ggml_tensor * acc = ggml_view_2d(gctx, weighted, N, 1, weighted->nb[2], 0);
        for (int e = 1; e < n_used; ++e) {
            acc = ggml_add(gctx, acc, ggml_view_2d(gctx, weighted, N, 1, weighted->nb[2], e * weighted->nb[1]));
        }
        ggml_tensor * pv   = ggml_view_3d(gctx, past0, K_conv - 1, N, 1, (K_conv - 1) * sizeof(float), (K_conv - 1) * N * sizeof(float), 0);
        ggml_tensor * cat  = ggml_concat(gctx, pv, ggml_transpose(gctx, ggml_reshape_3d(gctx, acc, N, 1, 1)), 0);
        ggml_tensor * tail = ggml_view_3d(gctx, cat, K_conv - 1, N, 1, cat->nb[1], cat->nb[2], sizeof(float));
        ggml_tensor * cell = ggml_view_2d(gctx, state, (K_conv - 1) * N, 1, state->nb[1], 0);
        ggml_tensor * cpy  = ggml_cpy(gctx, tail, cell);
        ggml_tensor * conv = ggml_reshape_2d(gctx, ggml_ssm_conv(gctx, cat, cw), N, 1);
        ggml_tensor * sc   = ggml_scale(gctx, ggml_add(gctx, acc, conv), 0.5f);
        ggml_tensor * b1   = ggml_add(gctx, res, sc);
        ggml_tensor * join = ggml_add(gctx, b1, b0);
        ggml_set_output(join);

        ggml_cgraph * gf = ggml_new_graph(gctx);
        ggml_build_forward_expand(gf, root);
        const int br_start = gf->n_nodes;
        ggml_build_forward_expand(gf, cpy);
        ggml_build_forward_expand(gf, b1);
        const int br1_end = gf->n_nodes;
        ggml_build_forward_expand(gf, b0);
        const int br2_end = gf->n_nodes;
        ggml_build_forward_expand(gf, join);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(gctx, cuda2);
        std::vector<float> hroot(N, 0.0f), zout(N, -999.0f);
        set_tensor_f32(root_in, hroot);
        set_tensor_f32(x, hx);
        ggml_backend_tensor_set(ids, hids.data(), 0, ggml_nbytes(ids));
        set_tensor_f32(probs, hprobs); set_tensor_f32(past0, hpast);
        set_tensor_f32(cw, hcw); set_tensor_f32(res, hres);
        set_tensor_f32(join, zout);

        // Arm a 2-stream concurrent plan placing the entire EXL3 down+sc subgraph on sibling stream 1!
        {
            ggml_cuda_stream_context & sctx = cctx->stream_context();
            sctx.reset();
            ggml_cuda_concurrent_event ev(2);
            ev.join_node = join;
            for (int idx = br_start; idx < br1_end; ++idx) {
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

        // Capture on stream 0 (which forks to sibling stream 1 during capture!) and DISCARD without launching
        TEST_CUDA_CHECK(cudaStreamBeginCapture(cctx->stream(), cudaStreamCaptureModeRelaxed));
        cctx->external_capture = true;
        GGML_ASSERT(ggml_backend_graph_compute_async(cuda2, gf) == GGML_STATUS_SUCCESS);
        cctx->external_capture = false;
        cudaGraph_t discarded = nullptr;
        TEST_CUDA_CHECK(cudaStreamEndCapture(cctx->stream(), &discarded));
        if (discarded) TEST_CUDA_CHECK(cudaGraphDestroy(discarded));

        // Prove sibling stream 1 actually initialized & zeroed its counter block outside the discarded capture!
        GGML_ASSERT(cctx->exl3_int8_counter_storage[1] != nullptr);
        GGML_ASSERT(cctx->exl3_int8_counter_init[1]);
        std::vector<int> chk(64, -1);
        TEST_CUDA_CHECK(cudaMemcpy(chk.data(), cctx->exl3_int8_counter_storage[1], 64 * sizeof(int), cudaMemcpyDeviceToHost));
        for (int v : chk) {
            GGML_ASSERT(v == 0 && "sibling stream 1 counter block not zeroed outside aborted capture!");
        }

        // Now retry eagerly on the same concurrent sibling stream 1 plan and check exact output!
        GGML_ASSERT(ggml_backend_graph_compute(cuda2, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(cuda2);
        ok &= check_bit_exact("exl3_capture_abort_retry_fresh_sibling_s1", get_tensor_f32(join), ref_out);
        cctx->stream_context().reset();

        // Part C (R4 Finding 2): Real INTERNAL ggml CUDA graph capture & launch with a delayed sibling reset!
        // Warm up once eagerly so Call 2 triggers internal capture (ggml_cuda_exl3_prepare_capture + cudaStreamBeginCapture),
        // then queue a ~15ms spin kernel + poison memset (0x7f) on sibling stream 1 with inited[1]=false right before Call 2!
        {
            ggml_backend_t cuda3 = ggml_backend_dev_init(gpu_dev, nullptr);
            auto * cctx3 = reinterpret_cast<ggml_backend_cuda_context *>(cuda3->context);
            ggml_backend_buffer_t buf3 = ggml_backend_alloc_ctx_tensors(gctx, cuda3);
            set_tensor_f32(root_in, hroot);
            set_tensor_f32(x, hx);
            ggml_backend_tensor_set(ids, hids.data(), 0, ggml_nbytes(ids));
            set_tensor_f32(probs, hprobs); set_tensor_f32(past0, hpast);
            set_tensor_f32(cw, hcw); set_tensor_f32(res, hres);
            set_tensor_f32(join, zout);
            {
                ggml_cuda_stream_context & sctx3 = cctx3->stream_context();
                sctx3.reset();
                ggml_cuda_concurrent_event ev(2);
                ev.join_node = join;
                for (int idx = br_start; idx < br1_end; ++idx) {
                    ev.stream_mapping[gf->nodes[idx]] = 1;
                    ev.original_order.push_back(gf->nodes[idx]);
                }
                for (int idx = br1_end; idx < br2_end; ++idx) {
                    ev.stream_mapping[gf->nodes[idx]] = 2;
                    ev.original_order.push_back(gf->nodes[idx]);
                }
                GGML_ASSERT(ev.is_valid());
                sctx3.concurrent_events.emplace(root, std::move(ev));
            }
            // Call 1: eager warmup (allocates ws[1] too)
            GGML_ASSERT(ggml_backend_graph_compute(cuda3, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(cuda3);
            GGML_ASSERT(cctx3->exl3_int8_counter_storage[1] != nullptr);

            // Queue ~15ms GPU delay + poison (0x7f) on sibling stream 1, mark inited[1]=false, poison output!
            uint64_t * delay_sink = nullptr;
            TEST_CUDA_CHECK(cudaMalloc(&delay_sink, sizeof(uint64_t)));
            cudaStream_t sib1 = cctx3->stream(cctx3->device, 1);
            k_delay_sibling_stream<<<1, 1, 0, sib1>>>(30000000ULL, delay_sink);
            TEST_CUDA_CHECK(cudaMemsetAsync(cctx3->exl3_int8_counter_storage[1], 0x7f, 65536 * sizeof(int), sib1));
            cctx3->exl3_int8_counter_init[1] = false;
            set_tensor_f32(join, zout);

            // Call 2: triggers internal ggml CUDA graph capture (ggml_cuda_exl3_prepare_capture) + FIRST graph launch!
            GGML_ASSERT(ggml_backend_graph_compute(cuda3, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(cuda3);
            GGML_ASSERT(cctx3->exl3_int8_counter_init[1]);
#ifdef USE_CUDA_GRAPH
            cudaGraphExec_t captured_inst = nullptr;
            uint64_t captured_cnt = 0;
            bool graphs_enabled = false;
            for (const auto & kv : cctx3->cuda_graphs) {
                if (kv.second && kv.second->is_enabled()) {
                    graphs_enabled = true;
                    if (kv.second->instance != nullptr) {
                        captured_inst = kv.second->instance;
                        captured_cnt  = kv.second->capture_count;
                    }
                }
            }
            if (graphs_enabled) {
                GGML_ASSERT(captured_inst != nullptr && captured_cnt == 1 &&
                    "Call 2 must capture a live CUDA graph instance (not run eagerly)!");
            }
#endif
            ok &= check_bit_exact("exl3_internal_capture_delayed_sibling_first_launch", get_tensor_f32(join), ref_out);

            // Call 3: graph replay (must reuse identical instance with unchanged capture_count == 1)
            set_tensor_f32(join, zout);
            GGML_ASSERT(ggml_backend_graph_compute(cuda3, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(cuda3);
#ifdef USE_CUDA_GRAPH
            if (graphs_enabled) {
                cudaGraphExec_t replay_inst = nullptr;
                uint64_t replay_cnt = 0;
                for (const auto & kv : cctx3->cuda_graphs) {
                    if (kv.second && kv.second->instance != nullptr) {
                        replay_inst = kv.second->instance;
                        replay_cnt  = kv.second->capture_count;
                    }
                }
                GGML_ASSERT(replay_inst == captured_inst && replay_cnt == captured_cnt &&
                    "Call 3 must replay the captured CUDA graph without re-capturing!");
            }
#endif
            ok &= check_bit_exact("exl3_internal_capture_delayed_sibling_replay", get_tensor_f32(join), ref_out);

            TEST_CUDA_CHECK(cudaFree(delay_sink));
            cctx3->stream_context().reset();
            ggml_backend_buffer_free(buf3);
            ggml_backend_free(cuda3);
        }

        ggml_backend_buffer_free(buf);
        ggml_free(gctx);
    }

    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
    ggml_backend_free(cuda2);
    return ok;
}

// ----------------------------------------------------------------------------
// 14. Finding 1: Two-token strided MUL_MAT_ID fallback (integral & non-integral nb12)
//     Tests [K, 2, 2] over poisoned [K, 3, 2] (nb12=3*nb11) AND non-integral nb12=2*nb11+16 / +4
//     on both BF16 (mmf declined) and EXL3 (alignment refused -> sorted fallback).
// ----------------------------------------------------------------------------
static bool test_mmid_strided_tokens(ggml_backend_t cuda) {
    printf("[mmid_strided_tokens]\n");
    bool ok = true;
    const int64_t K = 256, N = 128, n_exp = 8, n_used = 8, ne11 = 2, n_tok = 2;
    std::vector<int32_t> h_ids = {
        0, 1, 2, 3, 4, 5, 6, 7, // token 0
        7, 6, 5, 4, 3, 2, 1, 0, // token 1 (distinguishable!)
    };
    std::vector<float> h_x_packed(K * ne11 * n_tok);
    fill_f32(h_x_packed, 9401, 0.8f);
    // Make token 1 strongly distinct from token 0
    for (int64_t i = K * ne11; i < K * ne11 * n_tok; ++i) h_x_packed[i] += 1.5f;

    struct pitch_cfg { size_t row_pad_bytes; size_t slab_pad_bytes; const char * tag; };
    const pitch_cfg pcfgs[] = {
        { 0,  size_t(K) * sizeof(float), "integral_3rows_per_tok" }, // [K, 2, 2] over [K, 3, 2]: nb12 = 3 * nb11
        { 0,  16,                        "nonintegral_slab_16B" },   // nb12 = 2 * nb11 + 16
        { 4,  12,                        "nonintegral_row4B_slab" }, // nb11 = K*4+4 (unaligned!), nb12 = 2*nb11 + 12
    };

    // Helper: build flat poisoned backing buffer with valid rows placed at i12*nb12 + i11*nb11
    auto make_strided_buf = [&](size_t nb11, size_t nb12, std::vector<float> & raw_out) {
        const size_t total_bytes = size_t(n_tok - 1) * nb12 + size_t(ne11 - 1) * nb11 + size_t(K) * sizeof(float) + 64;
        raw_out.assign((total_bytes + 3) / 4, -999.0f); // poisoned padding!
        char * base = reinterpret_cast<char *>(raw_out.data());
        for (int64_t t = 0; t < n_tok; ++t) {
            for (int64_t r = 0; r < ne11; ++r) {
                memcpy(base + t * nb12 + r * nb11, &h_x_packed[(t * ne11 + r) * K], size_t(K) * sizeof(float));
            }
        }
    };

    // 14a. BF16 (ne11=2, n_used=8 declines mmf -> enters sorted fallback with k_pack_mmid_src1_f32)
    {
        std::vector<float> h_w(K * N * n_exp);
        fill_f32(h_w, 9402, 0.25f);
        auto run_bf16 = [&](bool strided, size_t nb11, size_t nb12) {
            ggml_context * ctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
            ggml_tensor * w   = ggml_new_tensor_3d(ctx, GGML_TYPE_BF16, K, N, n_exp);
            ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);
            ggml_tensor * x_base = nullptr, * x = nullptr;
            std::vector<float> raw_buf;
            if (strided) {
                make_strided_buf(nb11, nb12, raw_buf);
                x_base = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, int64_t(raw_buf.size()));
                x = ggml_view_3d(ctx, x_base, K, ne11, n_tok, nb11, nb12, 0);
            } else {
                x_base = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, ne11, n_tok);
                x = x_base;
            }
            ggml_tensor * y  = ggml_mul_mat_id(ctx, w, x, ids);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, y);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
            set_tensor_f32(w, h_w);
            set_tensor_f32(x_base, strided ? raw_buf : h_x_packed);
            ggml_backend_tensor_set(ids, h_ids.data(), 0, ggml_nbytes(ids));
            GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(cuda);
            auto out = get_tensor_f32(y);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return out;
        };
        auto ref = run_bf16(false, 0, 0);
        for (const auto & pc : pcfgs) {
            const size_t nb11 = size_t(K) * sizeof(float) + pc.row_pad_bytes;
            const size_t nb12 = size_t(ne11) * nb11 + pc.slab_pad_bytes;
            char lbl[96];
            snprintf(lbl, sizeof(lbl), "mmid_strided_bf16_%s", pc.tag);
            ok &= check_bit_exact(lbl, run_bf16(true, nb11, nb12), ref);
        }
    }

    // 14b. EXL3 (4B-pitched row/slab refuses fast path -> enters sorted fallback with k_pack_mmid_src1_f32)
    if (exl3_gpu_supported(cuda)) {
        const ggml_type t4 = ggml_exl3_type(4, 2);
        ggml_context * wctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
        ggml_tensor * w   = ggml_new_tensor_3d(wctx, t4, K, N, n_exp);
        ggml_tensor * svh = ggml_new_tensor_2d(wctx, GGML_TYPE_F16, N, n_exp);
        ggml_tensor * suh = ggml_new_tensor_2d(wctx, GGML_TYPE_F16, K, n_exp);
        ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, cuda);
        ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        fill_exl3_random(w, svh, suh, 9403);

        auto run_exl3 = [&](bool strided, size_t nb11, size_t nb12) {
            ggml_context * ctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
            ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);
            ggml_tensor * x_base = nullptr, * x = nullptr;
            std::vector<float> raw_buf;
            if (strided) {
                make_strided_buf(nb11, nb12, raw_buf);
                x_base = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, int64_t(raw_buf.size()));
                x = ggml_view_3d(ctx, x_base, K, ne11, n_tok, nb11, nb12, 0);
            } else {
                x_base = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, ne11, n_tok);
                x = x_base;
            }
            ggml_tensor * y = ggml_mul_mat_id(ctx, w, x, ids);
            y->src[3] = svh; y->src[4] = suh;
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, y);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
            set_tensor_f32(x_base, strided ? raw_buf : h_x_packed);
            ggml_backend_tensor_set(ids, h_ids.data(), 0, ggml_nbytes(ids));
            GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(cuda);
            auto out = get_tensor_f32(y);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return out;
        };
        auto ref = run_exl3(false, 0, 0);
        for (const auto & pc : pcfgs) {
            const size_t nb11 = size_t(K) * sizeof(float) + pc.row_pad_bytes;
            const size_t nb12 = size_t(ne11) * nb11 + pc.slab_pad_bytes;
            char lbl[96];
            snprintf(lbl, sizeof(lbl), "mmid_strided_exl3_%s", pc.tag);
            ok &= check_bit_exact(lbl, run_exl3(true, nb11, nb12), ref);
        }
        ggml_backend_buffer_free(wbuf);
        ggml_free(wctx);
    }

    // 14c. R3 Finding 2: Permuted non-unit feature stride [2, K, T] -> [K, 2, T] (nb10=8, nb11=4)
    //      Tested for BOTH T=1 AND T=2 on EXL3 AND BF16 vs explicitly packed contiguous copy with distinguishable channels!
    for (int64_t t_cnt : { int64_t(1), int64_t(2) }) {
        // Backing layout [2, K, T]: channel 0 and channel 1 interleaved at stride 2 floats (nb10=8, nb11=4)
        std::vector<float> h_perm_raw(2 * K * t_cnt);
        std::vector<float> h_packed_ref(K * 2 * t_cnt);
        fill_f32(h_packed_ref, 9450 + uint32_t(t_cnt), 0.7f);
        for (int64_t t = 0; t < t_cnt; ++t) {
            for (int64_t c = 0; c < K; ++c) {
                h_packed_ref[(t * 2 + 1) * K + c] += 1.75f; // strongly distinct channel 1 vs channel 0
                h_perm_raw[(t * K + c) * 2 + 0] = h_packed_ref[(t * 2 + 0) * K + c];
                h_perm_raw[(t * K + c) * 2 + 1] = h_packed_ref[(t * 2 + 1) * K + c];
            }
        }
        std::vector<int32_t> h_tids(h_ids.begin(), h_ids.begin() + n_used * t_cnt);

        // BF16 (ne11=2 < n_used=8 declines mmf -> enters sorted fallback with stride-aware k_gather_mmid_src1_f32!)
        {
            std::vector<float> h_w(K * N * n_exp);
            fill_f32(h_w, 9460, 0.25f);
            auto run_perm_bf16 = [&](bool permuted) {
                ggml_context * ctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
                ggml_tensor * w   = ggml_new_tensor_3d(ctx, GGML_TYPE_BF16, K, N, n_exp);
                ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, t_cnt);
                ggml_tensor * xb  = permuted
                    ? ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2, K, t_cnt)
                    : ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 2, t_cnt);
                ggml_tensor * x   = permuted ? ggml_permute(ctx, xb, 1, 0, 2, 3) : xb;
                GGML_ASSERT(!permuted || (x->nb[0] == 8 && x->nb[1] == 4));
                ggml_tensor * y   = ggml_mul_mat_id(ctx, w, x, ids);
                ggml_cgraph * gf  = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, y);
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
                set_tensor_f32(w, h_w);
                set_tensor_f32(xb, permuted ? h_perm_raw : h_packed_ref);
                ggml_backend_tensor_set(ids, h_tids.data(), 0, ggml_nbytes(ids));
                GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
                ggml_backend_synchronize(cuda);
                auto out = get_tensor_f32(y);
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
                return out;
            };
            char lbl[64];
            snprintf(lbl, sizeof(lbl), "mmid_permuted_nb10_bf16_t%d", int(t_cnt));
            ok &= check_bit_exact(lbl, run_perm_bf16(true), run_perm_bf16(false));

            // R4 Finding 4: MMF-eligible shape with ne11 == n_used == 2 and permuted nb10=8, nb11=4!
            // Previously bypassed sorted gather and asserted at mmf.cu:28; must cleanly route through 3-stride gather!
            auto run_perm_bf16_nused2 = [&](bool permuted) {
                ggml_context * ctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
                ggml_tensor * w   = ggml_new_tensor_3d(ctx, GGML_TYPE_BF16, K, N, n_exp);
                ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, t_cnt);
                ggml_tensor * xb  = permuted
                    ? ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2, K, t_cnt)
                    : ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 2, t_cnt);
                ggml_tensor * x   = permuted ? ggml_permute(ctx, xb, 1, 0, 2, 3) : xb;
                GGML_ASSERT(!permuted || (x->nb[0] == 8 && x->nb[1] == 4));
                ggml_tensor * y   = ggml_mul_mat_id(ctx, w, x, ids);
                ggml_cgraph * gf  = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, y);
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
                set_tensor_f32(w, h_w);
                set_tensor_f32(xb, permuted ? h_perm_raw : h_packed_ref);
                std::vector<int32_t> ids2 = (t_cnt == 1) ? std::vector<int32_t>{ 2, 5 } : std::vector<int32_t>{ 2, 5, 6, 1 };
                ggml_backend_tensor_set(ids, ids2.data(), 0, ggml_nbytes(ids));
                GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
                ggml_backend_synchronize(cuda);
                auto out = get_tensor_f32(y);
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
                return out;
            };
            char lbl2[80];
            snprintf(lbl2, sizeof(lbl2), "mmid_permuted_nb10_bf16_mmf_nused2_t%d", int(t_cnt));
            ok &= check_close(lbl2, run_perm_bf16_nused2(true), run_perm_bf16_nused2(false), 1e-4f, 0.0f);
        }

        // EXL3 (nb10=8 refuses exl3 fast path -> enters sorted fallback with stride-aware k_gather_mmid_src1_f32!)
        if (exl3_gpu_supported(cuda)) {
            const ggml_type t4 = ggml_exl3_type(4, 2);
            ggml_context * wctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
            ggml_tensor * w   = ggml_new_tensor_3d(wctx, t4, K, N, n_exp);
            ggml_tensor * svh = ggml_new_tensor_2d(wctx, GGML_TYPE_F16, N, n_exp);
            ggml_tensor * suh = ggml_new_tensor_2d(wctx, GGML_TYPE_F16, K, n_exp);
            ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, cuda);
            ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            fill_exl3_random(w, svh, suh, 9470);

            auto run_perm_exl3 = [&](bool permuted) {
                ggml_context * ctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
                ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, t_cnt);
                ggml_tensor * xb  = permuted
                    ? ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2, K, t_cnt)
                    : ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 2, t_cnt);
                ggml_tensor * x   = permuted ? ggml_permute(ctx, xb, 1, 0, 2, 3) : xb;
                GGML_ASSERT(!permuted || (x->nb[0] == 8 && x->nb[1] == 4));
                ggml_tensor * y   = ggml_mul_mat_id(ctx, w, x, ids);
                y->src[3] = svh; y->src[4] = suh;
                ggml_cgraph * gf  = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, y);
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
                set_tensor_f32(xb, permuted ? h_perm_raw : h_packed_ref);
                ggml_backend_tensor_set(ids, h_tids.data(), 0, ggml_nbytes(ids));
                GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
                ggml_backend_synchronize(cuda);
                auto out = get_tensor_f32(y);
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
                return out;
            };
            char lbl[64];
            snprintf(lbl, sizeof(lbl), "mmid_permuted_nb10_exl3_t%d", int(t_cnt));
            ok &= check_bit_exact(lbl, run_perm_exl3(true), run_perm_exl3(false));
            ggml_backend_buffer_free(wbuf);
            ggml_free(wctx);
        }
    }
    return ok;
}

// ----------------------------------------------------------------------------
// 15. R2 Finding 2 & R3 Findings 4/Medium: EXL3 scale views, invalid-bank host rejection,
//     and clamped SWIGLU -> EXL3 alignment fallback (2B-shifted suh/svh + 4B-shifted residual/out).
// ----------------------------------------------------------------------------
static bool test_exl3_scale_views(ggml_backend_t cuda, ggml_backend_dev_t gpu_dev) {
    printf("[exl3_scale_views]\n");
    if (!exl3_gpu_supported(cuda)) {
        printf("  SKIP [exl3_scale_views]: EXL3 unsupported on device\n");
        return true;
    }
    bool ok = true;
    const ggml_type t4 = ggml_exl3_type(4, 2);
    const int64_t K = 256, N = 128, n_exp = 8;

    // Generate deterministic weights + packed F16 scales on host
    ggml_context * wctx = ggml_init({ 32 * 1024 * 1024, nullptr, true });
    ggml_tensor * w      = ggml_new_tensor_3d(wctx, t4, K, N, n_exp);
    ggml_tensor * svh_pk = ggml_new_tensor_2d(wctx, GGML_TYPE_F16, N, n_exp);
    ggml_tensor * suh_pk = ggml_new_tensor_2d(wctx, GGML_TYPE_F16, K, n_exp);
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, cuda);
    ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    fill_exl3_random(w, svh_pk, suh_pk, 9601);

    std::vector<ggml_fp16_t> h_svh(N * n_exp), h_suh(K * n_exp);
    ggml_backend_tensor_get(svh_pk, h_svh.data(), 0, ggml_nbytes(svh_pk));
    ggml_backend_tensor_get(suh_pk, h_suh.data(), 0, ggml_nbytes(suh_pk));

    // Helper: create a 2D F16 scale view with optional base_off_elems (1 = 2B misaligned!) & row_pad_elems (2 = 4B padded pitch!)
    auto make_scale_view = [&](ggml_context * ctx, const std::vector<ggml_fp16_t> & src,
            int64_t ne0, int64_t ne1, int64_t base_off, int64_t row_pad,
            ggml_tensor * & raw_out, std::vector<ggml_fp16_t> & raw_host) -> ggml_tensor * {
        const int64_t stride = ne0 + row_pad;
        raw_host.assign(size_t(base_off + stride * ne1 + 4), ggml_fp32_to_fp16(99.0f)); // poisoned padding!
        for (int64_t e = 0; e < ne1; ++e) {
            memcpy(&raw_host[base_off + e * stride], &src[e * ne0], size_t(ne0) * sizeof(ggml_fp16_t));
        }
        raw_out = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, int64_t(raw_host.size()));
        if (ne1 == 1) {
            return ggml_view_1d(ctx, raw_out, ne0, size_t(base_off) * sizeof(ggml_fp16_t));
        }
        return ggml_view_2d(ctx, raw_out, ne0, ne1, size_t(stride) * sizeof(ggml_fp16_t), size_t(base_off) * sizeof(ggml_fp16_t));
    };

    // 15a. Dense decode: independently 2B-offset suh and 2B-offset svh (refused by exl3_multi -> staged by exl3_mul_mat_plane!)
    {
        std::vector<float> hx(K);
        fill_f32(hx, 9602, 0.7f);
        auto run_dense = [&](int64_t svh_off, int64_t suh_off) {
            ggml_context * ctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
            ggml_tensor * w0 = ggml_view_2d(ctx, w, K, N, w->nb[1], 0);
            ggml_tensor * x  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, 1);
            ggml_tensor * raw_svh = nullptr, * raw_suh = nullptr;
            std::vector<ggml_fp16_t> h_rsvh, h_rsuh;
            std::vector<ggml_fp16_t> sv0(h_svh.begin(), h_svh.begin() + N);
            std::vector<ggml_fp16_t> su0(h_suh.begin(), h_suh.begin() + K);
            ggml_tensor * sv = make_scale_view(ctx, sv0, N, 1, svh_off, 0, raw_svh, h_rsvh);
            ggml_tensor * su = make_scale_view(ctx, su0, K, 1, suh_off, 0, raw_suh, h_rsuh);
            ggml_tensor * y  = ggml_mul_mat(ctx, w0, x);
            y->src[2] = sv; y->src[3] = su;
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, y);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
            set_tensor_f32(x, hx);
            ggml_backend_tensor_set(raw_svh, h_rsvh.data(), 0, ggml_nbytes(raw_svh));
            ggml_backend_tensor_set(raw_suh, h_rsuh.data(), 0, ggml_nbytes(raw_suh));
            GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(cuda);
            auto out = get_tensor_f32(y);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return out;
        };
        auto ref = run_dense(0, 0);
        ok &= check_bit_exact("exl3_dense_2B_offset_suh",     run_dense(0, 1), ref);
        ok &= check_bit_exact("exl3_dense_2B_offset_svh",     run_dense(1, 0), ref);
        ok &= check_bit_exact("exl3_dense_2B_offset_suh_svh", run_dense(1, 1), ref);
    }

    // 15b. Routed decode (pairs = 8 <= 2048) AND grouped prefill (pairs = 2400 > 2048):
    //      independently 2B-offset suh/svh AND padded expert rows (row_pad = 2 -> 4B-aligned pitch, and row_pad = 1 -> 2B-misaligned pitch!)
    for (int64_t n_tok : { int64_t(1), int64_t(300) }) {
        const int64_t n_used = 8;
        std::vector<float> hx(K * n_tok);
        fill_f32(hx, 9610 + uint32_t(n_tok), 0.7f);
        std::vector<int32_t> hids(n_used * n_tok);
        for (int64_t t = 0; t < n_tok; ++t) {
            for (int64_t s = 0; s < n_used; ++s) {
                hids[t * n_used + s] = int32_t((t + s) % n_exp);
            }
        }
        auto run_mmid = [&](int64_t svh_off, int64_t suh_off, int64_t row_pad) {
            ggml_context * ctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
            ggml_tensor * x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, n_tok);
            ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);
            ggml_tensor * raw_svh = nullptr, * raw_suh = nullptr;
            std::vector<ggml_fp16_t> h_rsvh, h_rsuh;
            ggml_tensor * sv = make_scale_view(ctx, h_svh, N, n_exp, svh_off, row_pad, raw_svh, h_rsvh);
            ggml_tensor * su = make_scale_view(ctx, h_suh, K, n_exp, suh_off, row_pad, raw_suh, h_rsuh);
            ggml_tensor * y  = ggml_mul_mat_id(ctx, w, x, ids);
            y->src[3] = sv; y->src[4] = su;
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, y);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
            set_tensor_f32(x, hx);
            ggml_backend_tensor_set(ids, hids.data(), 0, ggml_nbytes(ids));
            ggml_backend_tensor_set(raw_svh, h_rsvh.data(), 0, ggml_nbytes(raw_svh));
            ggml_backend_tensor_set(raw_suh, h_rsuh.data(), 0, ggml_nbytes(raw_suh));
            GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(cuda);
            auto out = get_tensor_f32(y);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return out;
        };
        auto ref = run_mmid(0, 0, 0);
        const char * pfx = (n_tok == 1) ? "exl3_routed_decode" : "exl3_grouped_prefill";
        if (n_tok == 1) {
            ok &= check_bit_exact((std::string(pfx) + "_2B_off_suh").c_str(),     run_mmid(0, 1, 0), ref);
            ok &= check_bit_exact((std::string(pfx) + "_2B_off_svh").c_str(),     run_mmid(1, 0, 0), ref);
            ok &= check_bit_exact((std::string(pfx) + "_pad4B_pitch").c_str(),    run_mmid(0, 0, 2), ref);
            ok &= check_bit_exact((std::string(pfx) + "_pad2B_pitch").c_str(),    run_mmid(0, 0, 1), ref);
        } else {
            ok &= check_close((std::string(pfx) + "_2B_off_suh").c_str(),     run_mmid(0, 1, 0), ref, 1e-5f, 0.0f);
            ok &= check_close((std::string(pfx) + "_2B_off_svh").c_str(),     run_mmid(1, 0, 0), ref, 1e-5f, 0.0f);
            ok &= check_close((std::string(pfx) + "_pad4B_pitch").c_str(),    run_mmid(0, 0, 2), ref, 1e-5f, 0.0f);
            ok &= check_close((std::string(pfx) + "_pad2B_pitch").c_str(),    run_mmid(0, 0, 1), ref, 1e-5f, 0.0f);
        }
    }

    // 15c. R3 Finding 4: Host-side ggml_backend_dev_supports_op rejection of invalid EXL3 scale banks
    {
        ggml_context * sctx = ggml_init({ 4 * 1024 * 1024, nullptr, true });
        ggml_tensor * sw    = ggml_new_tensor_3d(sctx, t4, K, N, n_exp);
        ggml_tensor * sx    = ggml_new_tensor_3d(sctx, GGML_TYPE_F32, K, 1, 1);
        ggml_tensor * sids  = ggml_new_tensor_2d(sctx, GGML_TYPE_I32, 4, 1);
        ggml_tensor * sv_ok = ggml_new_tensor_2d(sctx, GGML_TYPE_F16, N, n_exp);
        ggml_tensor * su_ok = ggml_new_tensor_2d(sctx, GGML_TYPE_F16, K, n_exp);
        ggml_tensor * su_short = ggml_new_tensor_2d(sctx, GGML_TYPE_F16, K, n_exp - 1); // short bank!
        ggml_tensor * sv_short = ggml_new_tensor_2d(sctx, GGML_TYPE_F16, N, n_exp - 1);
        ggml_tensor * su_f32   = ggml_new_tensor_2d(sctx, GGML_TYPE_F32, K, n_exp);     // wrong dtype!
        ggml_tensor * su_raw   = ggml_new_tensor_1d(sctx, GGML_TYPE_F16, (K + 1) * n_exp + 4);
        ggml_tensor * su_pad   = ggml_view_2d(sctx, su_raw, K, n_exp, size_t(K + 1) * sizeof(ggml_fp16_t), sizeof(ggml_fp16_t));

        // Valid full bank -> admitted
        ggml_tensor * op_ok = ggml_mul_mat_id(sctx, sw, sx, sids);
        op_ok->src[3] = sv_ok; op_ok->src[4] = su_ok;
        GGML_ASSERT(ggml_backend_dev_supports_op(gpu_dev, op_ok));
        // Valid shifted/padded bank -> admitted (staged safely at execution)
        ggml_tensor * op_pad = ggml_mul_mat_id(sctx, sw, sx, sids);
        op_pad->src[3] = sv_ok; op_pad->src[4] = su_pad;
        GGML_ASSERT(ggml_backend_dev_supports_op(gpu_dev, op_pad));
        // Bare support probe (both scales null) -> admitted for loader probe
        ggml_tensor * op_bare = ggml_mul_mat_id(sctx, sw, sx, sids);
        GGML_ASSERT(ggml_backend_dev_supports_op(gpu_dev, op_bare));
        // Short suh bank [K, E-1] -> MUST be rejected!
        ggml_tensor * op_short_su = ggml_mul_mat_id(sctx, sw, sx, sids);
        op_short_su->src[3] = sv_ok; op_short_su->src[4] = su_short;
        GGML_ASSERT(!ggml_backend_dev_supports_op(gpu_dev, op_short_su));
        // Short svh bank [N, E-1] -> MUST be rejected!
        ggml_tensor * op_short_sv = ggml_mul_mat_id(sctx, sw, sx, sids);
        op_short_sv->src[3] = sv_short; op_short_sv->src[4] = su_ok;
        GGML_ASSERT(!ggml_backend_dev_supports_op(gpu_dev, op_short_sv));
        // Wrong dtype suh (F32) -> MUST be rejected!
        ggml_tensor * op_f32 = ggml_mul_mat_id(sctx, sw, sx, sids);
        op_f32->src[3] = sv_ok; op_f32->src[4] = su_f32;
        GGML_ASSERT(!ggml_backend_dev_supports_op(gpu_dev, op_f32));
        // Half-missing companion (svh present, suh null) -> MUST be rejected!
        ggml_tensor * op_half = ggml_mul_mat_id(sctx, sw, sx, sids);
        op_half->src[3] = sv_ok; op_half->src[4] = nullptr;
        GGML_ASSERT(!ggml_backend_dev_supports_op(gpu_dev, op_half));
        ggml_free(sctx);
        printf("  PASS [exl3_invalid_scale_bank_host_reject]\n");
    }

    // 15d. R3 Medium: Clamped SWIGLU -> EXL3 MUL_MAT (+ optional ADD) with 2B-shifted suh/svh & 4B-shifted residual/out
    {
        std::vector<float> hg(K), hu(K), hres(N);
        fill_f32(hg, 9651, 0.9f);
        fill_f32(hu, 9652, 0.9f);
        fill_f32(hres, 9653, 0.5f);
        for (bool with_add : { false, true }) {
            auto run_glu = [&](int64_t scale_off, int64_t f32_off) {
                ggml_context * ctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
                ggml_tensor * w0 = ggml_view_2d(ctx, w, K, N, w->nb[1], 0);
                ggml_tensor * raw_svh = nullptr, * raw_suh = nullptr;
                std::vector<ggml_fp16_t> h_rsvh, h_rsuh;
                std::vector<ggml_fp16_t> sv0(h_svh.begin(), h_svh.begin() + N);
                std::vector<ggml_fp16_t> su0(h_suh.begin(), h_suh.begin() + K);
                ggml_tensor * sv = make_scale_view(ctx, sv0, N, 1, scale_off, 0, raw_svh, h_rsvh);
                ggml_tensor * su = make_scale_view(ctx, su0, K, 1, scale_off, 0, raw_suh, h_rsuh);

                ggml_tensor * g_raw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, K + f32_off);
                ggml_tensor * u_raw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, K + f32_off);
                ggml_tensor * r_raw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, N + f32_off);
                ggml_tensor * gate  = ggml_view_2d(ctx, g_raw, K, 1, K * sizeof(float), size_t(f32_off) * sizeof(float));
                ggml_tensor * up    = ggml_view_2d(ctx, u_raw, K, 1, K * sizeof(float), size_t(f32_off) * sizeof(float));
                ggml_tensor * res   = ggml_view_2d(ctx, r_raw, N, 1, N * sizeof(float), size_t(f32_off) * sizeof(float));

                ggml_tensor * glu = ggml_swiglu_clamp(ctx, gate, up, 7.0f);
                ggml_tensor * mm  = ggml_mul_mat(ctx, w0, glu);
                mm->src[2] = sv; mm->src[3] = su;
                ggml_tensor * out = with_add ? ggml_add_inplace(ctx, res, mm) : mm;

                ggml_cgraph * gf = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, out);
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
                std::vector<float> bg(K + f32_off, -99.0f), bu(K + f32_off, -99.0f), br(N + f32_off, -99.0f);
                memcpy(bg.data() + f32_off, hg.data(), K * sizeof(float));
                memcpy(bu.data() + f32_off, hu.data(), K * sizeof(float));
                memcpy(br.data() + f32_off, hres.data(), N * sizeof(float));
                set_tensor_f32(g_raw, bg); set_tensor_f32(u_raw, bu); set_tensor_f32(r_raw, br);
                ggml_backend_tensor_set(raw_svh, h_rsvh.data(), 0, ggml_nbytes(raw_svh));
                ggml_backend_tensor_set(raw_suh, h_rsuh.data(), 0, ggml_nbytes(raw_suh));
                GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
                ggml_backend_synchronize(cuda);
                auto res_v = get_tensor_f32(out);
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
                return res_v;
            };
            auto ref = run_glu(0, 0);
            char l1[64], l2[64];
            snprintf(l1, sizeof(l1), "exl3_swiglu_clamp_add%d_2B_scale", int(with_add));
            snprintf(l2, sizeof(l2), "exl3_swiglu_clamp_add%d_4B_f32",   int(with_add));
            ok &= check_bit_exact(l1, run_glu(1, 0), ref);
            ok &= check_bit_exact(l2, run_glu(0, 1), ref);
        }
    }

    // 15e. R4 Finding 7: Transposed I32 expert-ID matrix (ids->nb[0] != 4) on EXL3 through scheduling & sorted execution!
    {
        const int64_t tn_used = 4, tn_tok = 3;
        std::vector<float> hx(K * tn_tok);
        fill_f32(hx, 9681, 0.7f);
        // Logical ids[t, s] with distinguishable slots per token
        const int32_t logical_ids[3][4] = {
            { 0, 3, 5, 7 },
            { 6, 1, 4, 2 },
            { 7, 2, 0, 5 },
        };
        std::vector<int32_t> h_dense(tn_used * tn_tok);
        std::vector<int32_t> h_trans(tn_tok * tn_used); // backing [tn_tok, tn_used] transposed to [tn_used, tn_tok]
        for (int64_t t = 0; t < tn_tok; ++t) {
            for (int64_t s = 0; s < tn_used; ++s) {
                h_dense[t * tn_used + s] = logical_ids[t][s];
                h_trans[s * tn_tok + t]  = logical_ids[t][s];
            }
        }

        auto run_ids_layout = [&](bool transposed) {
            ggml_context * ctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
            ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, tn_tok);
            ggml_tensor * ids_base = transposed
                ? ggml_new_tensor_2d(ctx, GGML_TYPE_I32, tn_tok, tn_used)
                : ggml_new_tensor_2d(ctx, GGML_TYPE_I32, tn_used, tn_tok);
            ggml_tensor * ids = transposed ? ggml_transpose(ctx, ids_base) : ids_base;
            GGML_ASSERT(!transposed || (ids->nb[0] == tn_tok * sizeof(int32_t) && ids->nb[1] == sizeof(int32_t)));
            ggml_tensor * y = ggml_mul_mat_id(ctx, w, x, ids);
            y->src[3] = svh_pk; y->src[4] = suh_pk;
            // Verify device supports_op admits transposed EXL3 IDs!
            GGML_ASSERT(ggml_backend_dev_supports_op(gpu_dev, y));
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, y);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
            set_tensor_f32(x, hx);
            ggml_backend_tensor_set(ids_base, transposed ? h_trans.data() : h_dense.data(), 0, ggml_nbytes(ids_base));
            GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(cuda);
            auto out = get_tensor_f32(y);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return out;
        };
        ok &= check_bit_exact("exl3_transposed_ids_sorted", run_ids_layout(true), run_ids_layout(false));
    }

    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
    return ok;
}

// ----------------------------------------------------------------------------
// 16. Finding 6: Host-resident EXL3 weights + 1-float-offset view over unallocated producer
//     Tests ggml_backend_sched planning/execution handoff so alignment decision matches before & after alloc.
// ----------------------------------------------------------------------------
static bool test_exl3_host_route_offset_view(ggml_backend_t cuda, ggml_backend_t cpu) {
    printf("[exl3_host_route_offset_view]\n");
    if (!exl3_gpu_supported(cuda)) {
        printf("  SKIP [exl3_host_route_offset_view]: EXL3 unsupported on device\n");
        return true;
    }
    bool ok = true;
    const ggml_type t4 = ggml_exl3_type(4, 2);
    // K=2048, N=1024 -> 1 MiB/expert >= moe-cache min-expert (512 KiB), so moe-cache REALLY routes aligned views!
    const int64_t K = 2048, N = 1024, n_exp = 8, n_used = 4;

    // Host-resident pinned EXL3 weights (ggml_backend_cuda_host_buffer_type + WEIGHTS usage -> real moe-cache route!)
    ggml_context * hctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
    ggml_tensor * hw   = ggml_new_tensor_3d(hctx, t4, K, N, n_exp);
    ggml_tensor * hsvh = ggml_new_tensor_2d(hctx, GGML_TYPE_F16, N, n_exp);
    ggml_tensor * hsuh = ggml_new_tensor_2d(hctx, GGML_TYPE_F16, K, n_exp);
    ggml_set_name(hw, "blk.0.ffn_gate_exps.weight");
    ggml_backend_buffer_type_t host_buft = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(cuda));
    GGML_ASSERT(host_buft != nullptr);
    ggml_backend_buffer_t hbuf = ggml_backend_alloc_ctx_tensors_from_buft(hctx, host_buft);
    ggml_backend_buffer_set_usage(hbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    fill_exl3_random(hw, hsvh, hsuh, 9701);

    // Exact device-resident reference copy
    ggml_context * dctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
    ggml_tensor * dw   = ggml_new_tensor_3d(dctx, t4, K, N, n_exp);
    ggml_tensor * dsvh = ggml_new_tensor_2d(dctx, GGML_TYPE_F16, N, n_exp);
    ggml_tensor * dsuh = ggml_new_tensor_2d(dctx, GGML_TYPE_F16, K, n_exp);
    ggml_backend_buffer_t dbuf = ggml_backend_alloc_ctx_tensors(dctx, cuda);
    ggml_backend_buffer_set_usage(dbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    fill_exl3_random(dw, dsvh, dsuh, 9701);

    std::vector<float> hx_pad(K + 8, 0.0f);
    fill_f32(hx_pad, 9702, 0.7f);
    std::vector<int32_t> hids = { 0, 2, 5, 7 };

    for (size_t view_off_floats : { size_t(1), size_t(4) }) {
        // Compute reference on device-resident weights
        std::vector<float> ref_out;
        {
            ggml_context * ctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
            ggml_tensor * x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, 1);
            ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, 1);
            ggml_tensor * y   = ggml_mul_mat_id(ctx, dw, x, ids);
            y->src[3] = dsvh; y->src[4] = dsuh;
            ggml_cgraph * gf  = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, y);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
            std::vector<float> hslice(hx_pad.begin() + view_off_floats, hx_pad.begin() + view_off_floats + K);
            set_tensor_f32(x, hslice);
            ggml_backend_tensor_set(ids, hids.data(), 0, ggml_nbytes(ids));
            GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(cuda);
            ref_out = get_tensor_f32(y);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
        }

        // Run through ggml_backend_sched with host-resident EXL3 weights + offset view over unallocated producer!
        ggml_backend_t backends[2] = { cuda, cpu };
        ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, GGML_DEFAULT_GRAPH_SIZE, false, true);
        ggml_context * ictx = ggml_init({ 8 * 1024 * 1024, nullptr, true });
        ggml_tensor * x_in = ggml_new_tensor_1d(ictx, GGML_TYPE_F32, K + 8);
        ggml_tensor * ids  = ggml_new_tensor_2d(ictx, GGML_TYPE_I32, n_used, 1);
        ggml_backend_buffer_t ibuf = ggml_backend_alloc_ctx_tensors(ictx, cuda);
        set_tensor_f32(x_in, hx_pad);
        ggml_backend_tensor_set(ids, hids.data(), 0, ggml_nbytes(ids));

        ggml_context * gctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
        ggml_tensor * prod  = ggml_scale(gctx, x_in, 1.0f); // unallocated at planning time!
        ggml_tensor * x_vw  = ggml_view_3d(gctx, prod, K, 1, 1, K * sizeof(float), K * sizeof(float), view_off_floats * sizeof(float));
        ggml_tensor * y     = ggml_mul_mat_id(gctx, hw, x_vw, ids);
        y->src[3] = hsvh; y->src[4] = hsuh;
        ggml_set_output(y);
        ggml_cgraph * gf = ggml_new_graph(gctx);
        ggml_build_forward_expand(gf, y);

        GGML_ASSERT(ggml_backend_sched_alloc_graph(sched, gf));
        ggml_backend_t assigned = ggml_backend_sched_get_tensor_backend(sched, y);
        // Planning-time invariant: 1-float-offset view MUST be declined by moe-cache (assigned to CPU);
        // 4-float (16B) aligned view MUST be accepted and routed by moe-cache on CUDA!
        if (view_off_floats == 1) {
            GGML_ASSERT(assigned == cpu && "1-float-offset view over unallocated producer must not route to GPU moe-cache!");
        } else {
            GGML_ASSERT(assigned == cuda && "16B-aligned view over unallocated producer should route to GPU moe-cache!");
        }
        GGML_ASSERT(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(cuda);
        auto got = get_tensor_f32(y);

        char lbl[96];
        snprintf(lbl, sizeof(lbl), "exl3_host_sched_view_off%zu_floats", view_off_floats);
        if (view_off_floats == 4) {
            ok &= check_bit_exact(lbl, got, ref_out);
        } else {
            // CPU fallback uses FP32 EXL3 vs GPU INT8 ref (~1e-2 max on K=2048 random trellis); also verify exact CPU parity!
            ggml_context * cctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
            ggml_tensor * cx   = ggml_new_tensor_3d(cctx, GGML_TYPE_F32, K, 1, 1);
            ggml_tensor * cids = ggml_new_tensor_2d(cctx, GGML_TYPE_I32, n_used, 1);
            ggml_tensor * cy   = ggml_mul_mat_id(cctx, hw, cx, cids);
            cy->src[3] = hsvh; cy->src[4] = hsuh;
            ggml_cgraph * cgf  = ggml_new_graph(cctx);
            ggml_build_forward_expand(cgf, cy);
            ggml_backend_buffer_t cbuf = ggml_backend_alloc_ctx_tensors(cctx, cpu);
            std::vector<float> hslice(hx_pad.begin() + view_off_floats, hx_pad.begin() + view_off_floats + K);
            set_tensor_f32(cx, hslice);
            ggml_backend_tensor_set(cids, hids.data(), 0, ggml_nbytes(cids));
            GGML_ASSERT(ggml_backend_graph_compute(cpu, cgf) == GGML_STATUS_SUCCESS);
            ok &= check_bit_exact(lbl, got, get_tensor_f32(cy));
            ggml_backend_buffer_free(cbuf);
            ggml_free(cctx);
        }

        ggml_backend_sched_free(sched);
        ggml_backend_buffer_free(ibuf);
        ggml_free(gctx);
        ggml_free(ictx);
    }

    ggml_backend_buffer_free(dbuf);
    ggml_backend_buffer_free(hbuf);
    ggml_free(dctx);
    ggml_free(hctx);
    return ok;
}

// ----------------------------------------------------------------------------
// 17. Finding 10: Memory fit estimator budgets EXL3 grouped prefill xh + metadata workspace
// ----------------------------------------------------------------------------
static bool test_exl3_fit_estimate(ggml_backend_dev_t gpu_dev) {
    printf("[exl3_fit_estimate]\n");
    using fn_t = size_t (*)(ggml_backend_dev_t, ggml_type, int64_t, int64_t, int64_t, int64_t, int64_t);
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(gpu_dev);
    auto fn = reinterpret_cast<fn_t>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_mul_mat_id_sorted_bytes"));
    GGML_ASSERT(fn != nullptr);

    const ggml_type t4 = ggml_exl3_type(4, 2);
    const int64_t n_in = 2304, n_out = 1152, n_expert = 128, n_used = 8;
    // Small prompt (pairs = 8 <= 2048): fast path -> 0 sorted bytes
    const size_t small_b = fn(gpu_dev, t4, n_in, n_out, n_expert, n_used, 1);
    GGML_ASSERT(small_b == 0);
    // Large prefill (T = 2048, pairs = 16384): must include ids_buf_dev + src1_sorted + dst_sorted + sentinel + F16 xh + metadata!
    const size_t prefill_b = fn(gpu_dev, t4, n_in, n_out, n_expert, n_used, 2048);
    const size_t pairs = 2048ull * 8ull;
    const size_t ids_bytes = 2 * pairs * sizeof(int32_t);
    const size_t base_sorted = pairs * (n_in * sizeof(float) + n_out * sizeof(float)) + size_t(n_out) * sizeof(float);
    const size_t xh_bytes = pairs * n_in * sizeof(ggml_fp16_t); // 75,497,472 bytes (~72 MiB)
    const size_t meta_bytes = (2 * pairs + 3 * (pairs / 32 + size_t(n_expert) + 1)) * sizeof(int32_t);
    GGML_ASSERT(prefill_b >= ids_bytes + base_sorted + xh_bytes + meta_bytes);
    printf("  PASS [exl3_fit_estimate]: small=%zu B, prefill2048=%zu B (ids=%zu + base+sentinel=%zu + xh+meta=%zu)\n",
        small_b, prefill_b, ids_bytes, base_sorted, prefill_b - ids_bytes - base_sorted);
    return true;
}

// ----------------------------------------------------------------------------
// 18. R5 Regressions (Findings #1-#7):
//   18a. Concentrated duplicate routes (T=256, all 4 slots -> expert 1 -> 1024 rows > T) on BF16 mmf_ids & Q4_K mmq
//   18b. Raw F8_E4M3 indexed decode (dense MMVQ + capture-safe) & strided-ID SORTED fallback
//   18c. MoE-cache host Q4_K (pinned + file-backed RAM tier): transposed-ID refusal vs packed-ID route-positive control
//   18d. Indexed Q4_K merged gate_up+SITU refusal on 8B-strided IDs (matches fusion-off & packed reference)
//   18e. MMQ 1-float-padded rows (bcast + distinct, poisoned pad) & 4B-shifted base + 2B-shifted BF16 weight view
//   18f. Windowed EXL3 with transposed IDs (local + foreign slots) + capture-planning consistency
//   18g. Q6_K mmvq_moe_down_reduce_short_conv at K=512 (U=8 2-warp & U=4 4-warp) cancellation-sensitive bit-exact
// ----------------------------------------------------------------------------
static bool test_r5_regressions(ggml_backend_t cuda, ggml_backend_t cpu, ggml_backend_dev_t gpu_dev) {
    printf("[r5_regressions]\n");
    bool ok = true;

    // 18a. Finding #1: Concentrated duplicate routes (every token routes all 4 slots to non-final expert 1)
    //      T=256, n_used=4 -> 1024 rows in expert 1 (> T=256), for BF16 compact mmf_ids AND Q4_K mmq (bcast + distinct).
    {
        const int64_t K = 256, N = 64, n_exp = 8, n_used = 4, n_tok = 256;
        std::vector<int32_t> h_ids(n_used * n_tok, 1); // ALL 1024 slots -> non-final expert 1!
        std::vector<float> h_w(K * N * n_exp);
        fill_f32(h_w, 9801, 0.25f);

        for (ggml_type wtype : { GGML_TYPE_BF16, GGML_TYPE_Q4_K }) {
            // Allocate weight tensor once on CUDA so single-expert oracle uses identical quantized bytes
            ggml_context * wctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
            ggml_tensor * w = ggml_new_tensor_3d(wctx, wtype, K, N, n_exp);
            ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, cuda);
            set_tensor_f32(w, h_w);

            for (int64_t ne11 : { int64_t(1), n_used }) {
                std::vector<float> h_x(K * ne11 * n_tok);
                fill_f32(h_x, 9810 + uint32_t(ne11) + uint32_t(wtype), 0.7f);
                // Make BF16 inputs BF16-representable so single-expert oracle & MMF share exact inputs
                if (wtype == GGML_TYPE_BF16) {
                    for (float & v : h_x) v = ggml_bf16_to_fp32(ggml_fp32_to_bf16(v));
                }

                // Compute MMID from poisoned output
                ggml_context * ctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
                ggml_tensor * x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, ne11, n_tok);
                ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);
                ggml_tensor * y   = ggml_mul_mat_id(ctx, w, x, ids);
                ggml_cgraph * gf  = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, y);
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
                set_tensor_f32(x, h_x);
                ggml_backend_tensor_set(ids, h_ids.data(), 0, ggml_nbytes(ids));
                std::vector<float> poison(ggml_nelements(y), -777.0f);
                set_tensor_f32(y, poison);
                GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
                ggml_backend_synchronize(cuda);
                auto got = get_tensor_f32(y);
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);

                // Independent oracle: plain dense MUL_MAT against expert 1 for all n_tok * ne11 rows
                ggml_context * rctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
                ggml_tensor * w1  = ggml_view_2d(rctx, w, K, N, w->nb[1], size_t(1) * w->nb[2]);
                ggml_tensor * rx  = ggml_new_tensor_2d(rctx, GGML_TYPE_F32, K, ne11 * n_tok);
                ggml_tensor * ry  = ggml_mul_mat(rctx, w1, rx);
                ggml_cgraph * rgf = ggml_new_graph(rctx);
                ggml_build_forward_expand(rgf, ry);
                ggml_backend_buffer_t rbuf = ggml_backend_alloc_ctx_tensors(rctx, cuda);
                set_tensor_f32(rx, h_x);
                GGML_ASSERT(ggml_backend_graph_compute(cuda, rgf) == GGML_STATUS_SUCCESS);
                ggml_backend_synchronize(cuda);
                auto raw_ref = get_tensor_f32(ry);
                ggml_backend_buffer_free(rbuf);
                ggml_free(rctx);

                std::vector<float> ref(size_t(N * n_used * n_tok), 0.0f);
                for (int64_t t = 0; t < n_tok; ++t) {
                    for (int64_t s = 0; s < n_used; ++s) {
                        const int64_t r = t * ne11 + (s % ne11);
                        memcpy(&ref[(t * n_used + s) * N], &raw_ref[r * N], size_t(N) * sizeof(float));
                    }
                }
                char lbl[80];
                snprintf(lbl, sizeof(lbl), "r5_conc_dup_%s_%s", ggml_type_name(wtype), ne11 == 1 ? "bcast" : "distinct");
                // Independent per-expert dense MUL_MAT oracle (cuBLAS/MMQ vs MMF/MMQ-ID)
                ok &= check_close(lbl, got, ref, wtype == GGML_TYPE_BF16 ? 1e-3f : 2e-2f, 1e-3f);
            }
            ggml_backend_buffer_free(wbuf);
            ggml_free(wctx);
        }
    }

    // 18b. Finding #2: Dense device-resident raw F8_E4M3 indexed decode (MMVQ + graph-capturable) + strided-ID SORTED fallback
    {
        const int64_t K = 256, N = 64, n_exp = 4, n_used = 2;
        std::vector<float> h_w(K * N * n_exp), h_x(K);
        fill_f32(h_w, 9821, 0.4f);
        fill_f32(h_x, 9822, 0.7f);
        std::vector<int32_t> h_ids = { 1, 3 };

        ggml_context * wctx = ggml_init({ 8 * 1024 * 1024, nullptr, true });
        ggml_tensor * w = ggml_new_tensor_3d(wctx, GGML_TYPE_F8_E4M3, K, N, n_exp);
        ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, cuda);
        set_tensor_f32(w, h_w);

        // Per-expert reference using plain MUL_MAT on the same F8_E4M3 weights (both run MMVQ!)
        std::vector<float> ref(size_t(N * n_used), 0.0f);
        for (int s = 0; s < n_used; ++s) {
            ggml_context * rctx = ggml_init({ 4 * 1024 * 1024, nullptr, true });
            ggml_tensor * we = ggml_view_2d(rctx, w, K, N, w->nb[1], size_t(h_ids[s]) * w->nb[2]);
            ggml_tensor * rx = ggml_new_tensor_2d(rctx, GGML_TYPE_F32, K, 1);
            ggml_tensor * ry = ggml_mul_mat(rctx, we, rx);
            ggml_cgraph * rgf = ggml_new_graph(rctx);
            ggml_build_forward_expand(rgf, ry);
            ggml_backend_buffer_t rbuf = ggml_backend_alloc_ctx_tensors(rctx, cuda);
            set_tensor_f32(rx, h_x);
            GGML_ASSERT(ggml_backend_graph_compute(cuda, rgf) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(cuda);
            auto rv = get_tensor_f32(ry);
            memcpy(&ref[s * N], rv.data(), size_t(N) * sizeof(float));
            ggml_backend_buffer_free(rbuf);
            ggml_free(rctx);
        }

        // Dense raw F8_E4M3 indexed decode (must take MMVQ, capture cleanly in CUDA graph!)
        {
            ggml_backend_t cuda_g = ggml_backend_dev_init(gpu_dev, nullptr);
            auto * cctx_g = static_cast<ggml_backend_cuda_context *>(cuda_g->context);
            ggml_context * ctx = ggml_init({ 4 * 1024 * 1024, nullptr, true });
            ggml_tensor * x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, 1);
            ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, 1);
            ggml_tensor * y   = ggml_mul_mat_id(ctx, w, x, ids);
            ggml_cgraph * gf  = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, y);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda_g);
            set_tensor_f32(x, h_x);
            ggml_backend_tensor_set(ids, h_ids.data(), 0, ggml_nbytes(ids));
            // Call 1 (warmup) + Call 2 (graph capture if enabled: proves MMVQ, NOT SORTED!)
            GGML_ASSERT(ggml_backend_graph_compute(cuda_g, gf) == GGML_STATUS_SUCCESS);
            GGML_ASSERT(ggml_backend_graph_compute(cuda_g, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(cuda_g);
#ifdef USE_CUDA_GRAPH
            bool graphs_enabled = false, captured = false;
            for (const auto & kv : cctx_g->cuda_graphs) {
                if (kv.second && kv.second->is_enabled()) {
                    graphs_enabled = true;
                    if (kv.second->instance != nullptr) captured = true;
                }
            }
            if (graphs_enabled) {
                GGML_ASSERT(captured && "Dense raw F8_E4M3 indexed decode must dispatch MMVQ (CUDA-graph-capturable)!");
            }
#endif
            ok &= check_bit_exact("r5_fp8_indexed_decode_dense_mmvq", get_tensor_f32(y), ref);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            ggml_backend_free(cuda_g);
        }

        // Ineligible strided-ID raw F8_E4M3 (ids->nb[0] = 8 -> SORTED fallback, must NOT abort!)
        {
            ggml_context * ctx = ggml_init({ 4 * 1024 * 1024, nullptr, true });
            ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, 1);
            ggml_tensor * ids_raw = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, n_used);
            ggml_tensor * ids = ggml_view_2d(ctx, ids_raw, n_used, 1, size_t(n_used) * 8, 0);
            ids->nb[0] = 8; // 8B slot stride -> refuses MMVQ, enters SORTED with type_src1_sorted == F32!
            ggml_tensor * y = ggml_mul_mat_id(ctx, w, x, ids);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, y);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
            set_tensor_f32(x, h_x);
            int32_t raw_ids[4] = { h_ids[0], -99, h_ids[1], -99 };
            ggml_backend_tensor_set(ids_raw, raw_ids, 0, sizeof(raw_ids));
            GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(cuda);
            ok &= check_bit_exact("r5_fp8_indexed_decode_strided_fallback", get_tensor_f32(y), ref);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
        }

        ggml_backend_buffer_free(wbuf);
        ggml_free(wctx);
    }

    // 18c. Finding #3: MoE-cache host Q4_K expert (>= 512 KiB/expert) on BOTH pinned host AND file-backed RAM tier
    //      Transposed IDs MUST decline moe_cache routing and compute accurately; packed IDs MUST route positively!
    if (ggml_moe_cache.route_supported && ggml_moe_cache.session_create && ggml_moe_cache.query_config) {
        const int64_t K = 1024, N = 1024, n_exp = 4, n_used = 2, n_tok = 2; // Q4_K: 576 KiB/expert >= 512 KiB
        std::vector<float> h_w(K * N * n_exp), h_x(K * n_tok);
        fill_f32(h_w, 9831, 0.2f);
        fill_f32(h_x, 9832, 0.6f);
        // Logical [n_used=2, n_tok=2]: tok0={1,3}, tok1={2,0}
        std::vector<int32_t> h_ids = { 1, 3, 2, 0 };
        // Transposed backing [n_tok=2, n_used=2] so ggml_transpose gives [n_used=2, n_tok=2] with nb[0]=8, nb[1]=4!
        std::vector<int32_t> h_ids_tr = { 1, 2, 3, 0 };

        // Quantize once into a host Q4_K blob so pinned, file-backed, and CUDA reference share identical bytes
        const size_t w_bytes = ggml_row_size(GGML_TYPE_Q4_K, K) * size_t(N * n_exp);
        std::vector<uint8_t> h_q4k(w_bytes);
        {
            ggml_context * qctx = ggml_init({ 4 * 1024 * 1024, nullptr, true });
            ggml_tensor * qw = ggml_new_tensor_3d(qctx, GGML_TYPE_Q4_K, K, N, n_exp);
            ggml_backend_buffer_t qbuf = ggml_backend_alloc_ctx_tensors(qctx, cpu);
            set_tensor_f32(qw, h_w);
            memcpy(h_q4k.data(), qw->data, w_bytes);
            ggml_backend_buffer_free(qbuf);
            ggml_free(qctx);
        }

        // Exact CUDA reference using device-resident copy
        std::vector<float> ref_out;
        {
            ggml_context * rctx = ggml_init({ 8 * 1024 * 1024, nullptr, true });
            ggml_tensor * rw   = ggml_new_tensor_3d(rctx, GGML_TYPE_Q4_K, K, N, n_exp);
            ggml_tensor * rx   = ggml_new_tensor_3d(rctx, GGML_TYPE_F32, K, 1, n_tok);
            ggml_tensor * rids = ggml_new_tensor_2d(rctx, GGML_TYPE_I32, n_used, n_tok);
            ggml_tensor * ry   = ggml_mul_mat_id(rctx, rw, rx, rids);
            ggml_cgraph * rgf  = ggml_new_graph(rctx);
            ggml_build_forward_expand(rgf, ry);
            ggml_backend_buffer_t rbuf = ggml_backend_alloc_ctx_tensors(rctx, cuda);
            ggml_backend_tensor_set(rw, h_q4k.data(), 0, w_bytes);
            set_tensor_f32(rx, h_x);
            ggml_backend_tensor_set(rids, h_ids.data(), 0, ggml_nbytes(rids));
            GGML_ASSERT(ggml_backend_graph_compute(cuda, rgf) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(cuda);
            ref_out = get_tensor_f32(ry);
            ggml_backend_buffer_free(rbuf);
            ggml_free(rctx);
        }

        auto run_moe_tier_check = [&](const char * tier_tag, ggml_tensor * host_w) {
            ggml_backend_t backends[2] = { cuda, cpu };
            ggml_moe_cache_config cfg = {};
            GGML_ASSERT(ggml_moe_cache.query_config(0, 64, &cfg) != 0);
            void * session = ggml_moe_cache.session_create((void * const *) backends, 2, &cfg);
            GGML_ASSERT(session != nullptr);

            // 1) Probe route_supported directly for packed vs transposed IDs
            {
                ggml_context * pctx = ggml_init({ 4 * 1024 * 1024, nullptr, true });
                ggml_tensor * px = ggml_new_tensor_3d(pctx, GGML_TYPE_F32, K, 1, n_tok);
                ggml_tensor * pids_pk = ggml_new_tensor_2d(pctx, GGML_TYPE_I32, n_used, n_tok);
                ggml_tensor * py_pk = ggml_mul_mat_id(pctx, host_w, px, pids_pk);

                ggml_tensor * pids_raw = ggml_new_tensor_2d(pctx, GGML_TYPE_I32, n_tok, n_used);
                ggml_tensor * pids_tr  = ggml_transpose(pctx, pids_raw);
                GGML_ASSERT(pids_tr->nb[0] == n_tok * sizeof(int32_t));
                ggml_tensor * py_tr = ggml_mul_mat_id(pctx, host_w, px, pids_tr);

                const int rc_pk = ggml_moe_cache.route_supported(session, cuda, py_pk);
                const int rc_tr = ggml_moe_cache.route_supported(session, cuda, py_tr);
                printf("  [%s] route_supported packed=%d transposed=%d\n", tier_tag, rc_pk, rc_tr);
                GGML_ASSERT(rc_pk == 1 && "Packed-ID host Q4_K expert must be admitted by moe_cache route_supported!");
                GGML_ASSERT(rc_tr == 0 && "Transposed-ID host Q4_K expert must be DECLINED by moe_cache route_supported!");
                ggml_free(pctx);
            }
            ggml_moe_cache.session_destroy(session);

            // 2) Full scheduler execution with moe_cache ON for BOTH packed (routed) and transposed (copied/fallback)
            for (bool transposed : { false, true }) {
                ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, GGML_DEFAULT_GRAPH_SIZE, false, true);
                ggml_backend_sched_set_moe_cache(sched, GGML_MOE_CACHE_MODE_ON, 64, 1, nullptr, 0, 0, nullptr);
                GGML_ASSERT(ggml_backend_sched_has_moe_cache(sched));

                // Allocate graph inputs (x, ids_in) in a CUDA buffer (as in production inference)
                ggml_context * ictx = ggml_init({ 4 * 1024 * 1024, nullptr, true });
                ggml_tensor * x = ggml_new_tensor_3d(ictx, GGML_TYPE_F32, K, 1, n_tok);
                ggml_tensor * ids_in = transposed
                    ? ggml_new_tensor_2d(ictx, GGML_TYPE_I32, n_tok, n_used)
                    : ggml_new_tensor_2d(ictx, GGML_TYPE_I32, n_used, n_tok);
                ggml_backend_buffer_t ibuf = ggml_backend_alloc_ctx_tensors(ictx, cuda);
                set_tensor_f32(x, h_x);
                if (transposed) {
                    ggml_backend_tensor_set(ids_in, h_ids_tr.data(), 0, ggml_nbytes(ids_in));
                } else {
                    ggml_backend_tensor_set(ids_in, h_ids.data(), 0, ggml_nbytes(ids_in));
                }

                ggml_context * gctx = ggml_init({ 8 * 1024 * 1024, nullptr, true });
                ggml_tensor * ids = transposed ? ggml_transpose(gctx, ids_in) : ids_in;
                ggml_tensor * y = ggml_mul_mat_id(gctx, host_w, x, ids);
                ggml_cgraph * gf = ggml_new_graph(gctx);
                ggml_build_forward_expand(gf, y);
                // Force y onto CUDA so scheduler either routes (packed) or copies host_w -> CUDA (transposed)
                ggml_backend_sched_set_tensor_backend(sched, y, cuda);
                GGML_ASSERT(ggml_backend_sched_alloc_graph(sched, gf));
                GGML_ASSERT(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);
                ggml_backend_sched_synchronize(sched);
                auto got = get_tensor_f32(y);
                char lbl[96];
                snprintf(lbl, sizeof(lbl), "r5_moe_cache_%s_%s", tier_tag, transposed ? "transposed_declined" : "packed_routed");
                ok &= check_bit_exact(lbl, got, ref_out);
                ggml_backend_sched_free(sched);
                ggml_free(gctx);
                ggml_backend_buffer_free(ibuf);
                ggml_free(ictx);
            }
        };

        // Tier 1: Pinned CUDA host buffer
        {
            ggml_context * hctx = ggml_init({ 4 * 1024 * 1024, nullptr, true });
            ggml_tensor * hw = ggml_new_tensor_3d(hctx, GGML_TYPE_Q4_K, K, N, n_exp);
            ggml_set_name(hw, "blk.0.ffn_gate_exps.weight");
            ggml_backend_buffer_t hbuf = ggml_backend_alloc_ctx_tensors_from_buft(hctx, ggml_backend_cuda_host_buffer_type());
            ggml_backend_buffer_set_usage(hbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            memcpy(hw->data, h_q4k.data(), w_bytes);
            run_moe_tier_check("pinned", hw);
            ggml_backend_buffer_free(hbuf);
            ggml_free(hctx);
        }

        // Tier 2: File-backed RAM tier (mmap + ggml_moe_store_map + ggml_backend_cpu_buffer_from_ptr)
#if defined(__linux__)
        {
            char tmp_path[] = ".test_wave3_r5_moetier_XXXXXX";
            int fd = mkstemp(tmp_path);
            GGML_ASSERT(fd >= 0);
            unlink(tmp_path);
            size_t written = 0;
            while (written < w_bytes) {
                ssize_t n = write(fd, h_q4k.data() + written, w_bytes - written);
                GGML_ASSERT(n > 0);
                written += size_t(n);
            }
            void * mapped = mmap(nullptr, w_bytes, PROT_READ, MAP_PRIVATE, fd, 0);
            GGML_ASSERT(mapped != MAP_FAILED);
            ggml_moe_store_map(mapped, w_bytes, fd);

            ggml_context * mctx = ggml_init({ 4 * 1024 * 1024, nullptr, true });
            ggml_tensor * mw = ggml_new_tensor_3d(mctx, GGML_TYPE_Q4_K, K, N, n_exp);
            ggml_set_name(mw, "blk.1.ffn_gate_exps.weight");
            ggml_backend_buffer_t mbuf = ggml_backend_cpu_buffer_from_ptr(mapped, w_bytes);
            ggml_backend_buffer_set_usage(mbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            mw->buffer = mbuf;
            mw->data   = mapped;
            run_moe_tier_check("file_ram_tier", mw);
            ggml_backend_buffer_free(mbuf);
            ggml_free(mctx);
            ggml_moe_store_unmap(mapped, w_bytes);
            munmap(mapped, w_bytes);
            close(fd);
        }
#endif
    }

    // 18d. Finding #4: Canonical Q4_K merged gate_up + SITU with 8B-strided IDs (must refuse fusion & match packed/unfused!)
    {
        const int64_t K = 256, N = 128, n_exp = 8, n_used = 4;
        const float s0 = 0.8f, b0 = 0.05f, s1 = 1.1f, b1 = 0.1f, s2 = 0.7f, b2 = -0.05f, s3 = 0.9f, b3 = 0.02f;
        std::vector<float> h_w(K * (2 * N) * n_exp), h_x(K);
        fill_f32(h_w, 9841, 0.25f);
        fill_f32(h_x, 9842, 0.7f);
        std::vector<int32_t> h_ids = { 0, 2, 5, 7 };

        ggml_context * wctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
        ggml_tensor * w = ggml_new_tensor_3d(wctx, GGML_TYPE_Q4_K, K, 2 * N, n_exp);
        ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, cuda);
        ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        set_tensor_f32(w, h_w);

        auto run_situ = [&](bool strided_ids, bool block_fusion) {
            ggml_context * ctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
            ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, 1);
            ggml_tensor * ids_raw = strided_ids
                ? ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, n_used)
                : ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, 1);
            ggml_tensor * ids = ids_raw;
            if (strided_ids) {
                ids = ggml_view_2d(ctx, ids_raw, n_used, 1, size_t(n_used) * 8, 0);
                ids->nb[0] = 8; // 8-byte slot stride!
            }
            ggml_tensor * gu = ggml_mul_mat_id(ctx, w, x, ids);
            if (block_fusion) ggml_set_output(gu);
            ggml_tensor * gate = ggml_view_3d(ctx, gu, N, n_used, 1, gu->nb[1], gu->nb[2], 0);
            ggml_tensor * up   = ggml_view_3d(ctx, gu, N, n_used, 1, gu->nb[1], gu->nb[2], size_t(N) * sizeof(float));
            ggml_tensor * act  = ggml_scale_bias(ctx, ggml_tanh(ctx, ggml_scale_bias(ctx, gate, s0, b0)), s1, b1);
            ggml_tensor * sig  = ggml_sigmoid(ctx, gate);
            ggml_tensor * lin  = ggml_scale_bias(ctx, ggml_tanh(ctx, ggml_scale_bias(ctx, up, s2, b2)), s3, b3);
            ggml_tensor * hid  = ggml_mul(ctx, ggml_mul(ctx, act, sig), lin);
            ggml_cgraph * gf   = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, hid);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
            set_tensor_f32(x, h_x);
            if (strided_ids) {
                int32_t raw[8] = { h_ids[0], -1, h_ids[1], -1, h_ids[2], -1, h_ids[3], -1 };
                ggml_backend_tensor_set(ids_raw, raw, 0, sizeof(raw));
            } else {
                ggml_backend_tensor_set(ids_raw, h_ids.data(), 0, ggml_nbytes(ids_raw));
            }
            GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(cuda);
            auto out = get_tensor_f32(hid);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return out;
        };

        auto ref_packed  = run_situ(false, true);
        auto strided_on  = run_situ(true,  false);
        auto strided_off = run_situ(true,  true);
        ok &= check_bit_exact("r5_gate_up_situ_strided_ids_vs_fusion_off", strided_on, strided_off);
        ok &= check_bit_exact("r5_gate_up_situ_strided_ids_vs_packed_ref", strided_on, ref_packed);

        ggml_backend_buffer_free(wbuf);
        ggml_free(wctx);
    }

    // 18e. Finding #5: MMQ 1-float-padded rows (bcast + distinct, poisoned padding) & 4B-shifted base,
    //      plus 2B-shifted BF16 weight view refusal/fallback (T=4 and T=32).
    {
        const int64_t K = 256, N = 64, n_exp = 4, n_used = 2, n_tok = 32;
        std::vector<float> h_w(K * N * n_exp);
        fill_f32(h_w, 9851, 0.25f);
        std::vector<int32_t> h_ids(n_used * n_tok);
        for (int64_t t = 0; t < n_tok; ++t) {
            h_ids[t * n_used + 0] = int32_t((t + 0) % n_exp);
            h_ids[t * n_used + 1] = int32_t((t + 2) % n_exp);
        }

        // Q4_K MMQ-positive prefill with 1-float row pad (nb11 = 257*4) and 4B base shift
        {
            ggml_context * wctx = ggml_init({ 8 * 1024 * 1024, nullptr, true });
            ggml_tensor * w = ggml_new_tensor_3d(wctx, GGML_TYPE_Q4_K, K, N, n_exp);
            ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, cuda);
            set_tensor_f32(w, h_w);

            for (int64_t ne11 : { int64_t(1), n_used }) {
                std::vector<float> h_x_pk(K * ne11 * n_tok);
                fill_f32(h_x_pk, 9855 + uint32_t(ne11), 0.7f);

                auto run_q4k_mmid = [&](int64_t base_off_floats, int64_t row_pad_floats) {
                    ggml_context * ctx = ggml_init({ 8 * 1024 * 1024, nullptr, true });
                    ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);
                    const int64_t stride = K + row_pad_floats;
                    std::vector<float> raw(size_t(base_off_floats + stride * ne11 * n_tok + 8), 1e6f); // poisoned pad!
                    for (int64_t r = 0; r < ne11 * n_tok; ++r) {
                        memcpy(&raw[base_off_floats + r * stride], &h_x_pk[r * K], size_t(K) * sizeof(float));
                    }
                    ggml_tensor * x_base = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, int64_t(raw.size()));
                    ggml_tensor * x = ggml_view_3d(ctx, x_base, K, ne11, n_tok,
                        size_t(stride) * sizeof(float), size_t(stride * ne11) * sizeof(float),
                        size_t(base_off_floats) * sizeof(float));
                    ggml_tensor * y = ggml_mul_mat_id(ctx, w, x, ids);
                    ggml_cgraph * gf = ggml_new_graph(ctx);
                    ggml_build_forward_expand(gf, y);
                    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
                    set_tensor_f32(x_base, raw);
                    ggml_backend_tensor_set(ids, h_ids.data(), 0, ggml_nbytes(ids));
                    GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
                    ggml_backend_synchronize(cuda);
                    auto out = get_tensor_f32(y);
                    ggml_backend_buffer_free(buf);
                    ggml_free(ctx);
                    return out;
                };

                auto ref = run_q4k_mmid(0, 0);
                char l_pad[64], l_sh[64];
                snprintf(l_pad, sizeof(l_pad), "r5_mmq_pad1f_%s", ne11 == 1 ? "bcast" : "distinct");
                snprintf(l_sh,  sizeof(l_sh),  "r5_mmq_shift4B_%s", ne11 == 1 ? "bcast" : "distinct");
                // Declined MMQ enters SORTED -> per-expert MMQ/cuBLAS vs batched MMQ
                ok &= check_close(l_pad, run_q4k_mmid(0, 1), ref, 1e-3f, 1e-3f);
                ok &= check_close(l_sh,  run_q4k_mmid(1, 0), ref, 1e-3f, 1e-3f);
            }
            ggml_backend_buffer_free(wbuf);
            ggml_free(wctx);
        }

        // 2B-shifted BF16 weight view (starts 1 half into parent) -> must refuse MMF/MMVF and succeed via cuBLAS!
        for (int64_t btok : { int64_t(4), int64_t(32) }) {
            std::vector<float> h_x(K * btok);
            fill_f32(h_x, 9860 + uint32_t(btok), 0.6f);
            for (float & v : h_x) v = ggml_bf16_to_fp32(ggml_fp32_to_bf16(v));
            std::vector<int32_t> bids(h_ids.begin(), h_ids.begin() + n_used * btok);

            auto run_bf16_shift = [&](int64_t w_off_elems) {
                ggml_context * ctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
                ggml_tensor * w_base = ggml_new_tensor_1d(ctx, GGML_TYPE_BF16, K * N * n_exp + w_off_elems + 4);
                ggml_tensor * w = ggml_view_3d(ctx, w_base, K, N, n_exp,
                    size_t(K) * sizeof(ggml_bf16_t), size_t(K * N) * sizeof(ggml_bf16_t),
                    size_t(w_off_elems) * sizeof(ggml_bf16_t));
                ggml_tensor * x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, btok);
                ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, btok);
                ggml_tensor * y   = ggml_mul_mat_id(ctx, w, x, ids);
                ggml_cgraph * gf  = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, y);
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
                std::vector<float> h_wb(size_t(K * N * n_exp + w_off_elems + 4), 99.0f);
                memcpy(&h_wb[w_off_elems], h_w.data(), h_w.size() * sizeof(float));
                set_tensor_f32(w_base, h_wb);
                set_tensor_f32(x, h_x);
                ggml_backend_tensor_set(ids, bids.data(), 0, ggml_nbytes(ids));
                GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
                ggml_backend_synchronize(cuda);
                auto out = get_tensor_f32(y);
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
                return out;
            };
            char lbl[64];
            snprintf(lbl, sizeof(lbl), "r5_mmf_bf16_2B_weight_shift_t%d", int(btok));
            ok &= check_close(lbl, run_bf16_shift(1), run_bf16_shift(0), 1e-3f, 1e-3f);
        }
    }

    // 18f. Finding #6: Windowed EXL3 with transposed IDs (lo=1, n_local=2, E_total=4; local & foreign slots) + capture consistency
    if (exl3_gpu_supported(cuda)) {
        const ggml_type t4 = ggml_exl3_type(4, 2);
        const int64_t K = 256, N = 128, n_local = 2, n_used = 4;
        const int32_t win_lo = 1; // local experts are global IDs {1, 2}; foreign are {0, 3}

        ggml_context * wctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
        ggml_tensor * w   = ggml_new_tensor_3d(wctx, t4, K, N, n_local);
        ggml_tensor * svh = ggml_new_tensor_2d(wctx, GGML_TYPE_F16, N, n_local);
        ggml_tensor * suh = ggml_new_tensor_2d(wctx, GGML_TYPE_F16, K, n_local);
        ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, cuda);
        ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        fill_exl3_random(w, svh, suh, 9871);

        // 2 tokens, each with both local (1, 2) and foreign (0, 3) IDs
        const int64_t n_tok = 2;
        std::vector<float> h_x(K * n_tok);
        fill_f32(h_x, 9872, 0.7f);
        // Logical [n_used=4, n_tok=2]: tok0={0,1,2,3}, tok1={2,3,0,1}
        std::vector<int32_t> h_ids_global = { 0, 1, 2, 3, 2, 3, 0, 1 };
        std::vector<int32_t> h_ids_local  = { -1, 0, 1, -1, 1, -1, -1, 0 };
        // Transposed backing [n_tok=2, n_used=4] so ggml_transpose gives nb[0]=8, nb[1]=4!
        std::vector<int32_t> h_ids_transp(n_tok * n_used);
        for (int64_t t = 0; t < n_tok; ++t) {
            for (int64_t s = 0; s < n_used; ++s) {
                h_ids_transp[s * n_tok + t] = h_ids_global[t * n_used + s];
            }
        }

        // Reference: unwindowed local EXL3 with packed remapped IDs {-1, 0, 1, -1, ...}
        std::vector<float> ref_out;
        {
            ggml_context * rctx = ggml_init({ 8 * 1024 * 1024, nullptr, true });
            ggml_tensor * x   = ggml_new_tensor_3d(rctx, GGML_TYPE_F32, K, 1, n_tok);
            ggml_tensor * ids = ggml_new_tensor_2d(rctx, GGML_TYPE_I32, n_used, n_tok);
            ggml_tensor * y   = ggml_mul_mat_id(rctx, w, x, ids);
            y->src[3] = svh; y->src[4] = suh;
            ggml_cgraph * gf  = ggml_new_graph(rctx);
            ggml_build_forward_expand(gf, y);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(rctx, cuda);
            set_tensor_f32(x, h_x);
            ggml_backend_tensor_set(ids, h_ids_local.data(), 0, ggml_nbytes(ids));
            std::vector<float> poison(ggml_nelements(y), -777.0f);
            set_tensor_f32(y, poison);
            GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(cuda);
            ref_out = get_tensor_f32(y);
            ggml_backend_buffer_free(buf);
            ggml_free(rctx);
        }

        // Windowed EXL3 with transposed IDs (nb[0] == 8) on fresh CUDA backend (runs 3x to verify live capture & replay!)
        {
            ggml_backend_t cuda_w = ggml_backend_dev_init(gpu_dev, nullptr);
            auto * cctx_w = static_cast<ggml_backend_cuda_context *>(cuda_w->context);
            ggml_context * ctx = ggml_init({ 8 * 1024 * 1024, nullptr, true });
            ggml_tensor * x       = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, n_tok);
            ggml_tensor * ids_raw = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_tok, n_used);
            ggml_tensor * ids     = ggml_transpose(ctx, ids_raw); // shape [n_used=4, n_tok=2], nb[0]=8, nb[1]=4!
            GGML_ASSERT(ids->nb[0] == n_tok * sizeof(int32_t) && ids->nb[1] == sizeof(int32_t));
            ggml_tensor * y = ggml_mul_mat_id(ctx, w, x, ids);
            y->src[3] = svh; y->src[4] = suh;
            ggml_mul_mat_id_set_expert_window(y, win_lo, int32_t(n_local));
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, y);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda_w);
            set_tensor_f32(x, h_x);
            ggml_backend_tensor_set(ids_raw, h_ids_transp.data(), 0, ggml_nbytes(ids_raw));
            std::vector<float> poison(ggml_nelements(y), -777.0f);
            set_tensor_f32(y, poison);
            // Call 1 (warmup) + Call 2 (captures cleanly because shadow ids_local is packed -> EXL3_FAST!)
            GGML_ASSERT(ggml_backend_graph_compute(cuda_w, gf) == GGML_STATUS_SUCCESS);
            set_tensor_f32(y, poison);
            GGML_ASSERT(ggml_backend_graph_compute(cuda_w, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(cuda_w);
#ifdef USE_CUDA_GRAPH
            cudaGraphExec_t win_inst = nullptr;
            uint64_t win_cnt = 0;
            bool win_graphs_enabled = false;
            for (const auto & kv : cctx_w->cuda_graphs) {
                if (kv.second && kv.second->is_enabled()) {
                    win_graphs_enabled = true;
                    if (kv.second->instance != nullptr) {
                        win_inst = kv.second->instance;
                        win_cnt  = kv.second->capture_count;
                    }
                }
            }
            if (win_graphs_enabled) {
                GGML_ASSERT(win_inst != nullptr && win_cnt == 1 &&
                    "Windowed EXL3 transposed-ID Call 2 must capture a live CUDA graph!");
            }
#endif
            // Call 3 (replay: instance and capture_count must stay identical!)
            set_tensor_f32(y, poison);
            GGML_ASSERT(ggml_backend_graph_compute(cuda_w, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(cuda_w);
#ifdef USE_CUDA_GRAPH
            if (win_graphs_enabled) {
                cudaGraphExec_t replay_inst = nullptr;
                uint64_t replay_cnt = 0;
                for (const auto & kv : cctx_w->cuda_graphs) {
                    if (kv.second && kv.second->instance != nullptr) {
                        replay_inst = kv.second->instance;
                        replay_cnt  = kv.second->capture_count;
                    }
                }
                GGML_ASSERT(replay_inst == win_inst && replay_cnt == win_cnt &&
                    "Windowed EXL3 transposed-ID Call 3 must replay without re-capturing!");
            }
#endif
            auto got = get_tensor_f32(y);
            // Explicitly assert foreign slots are exact 0.0f
            for (int64_t t = 0; t < n_tok; ++t) {
                for (int64_t s = 0; s < n_used; ++s) {
                    if (h_ids_local[t * n_used + s] < 0) {
                        for (int64_t r = 0; r < N; ++r) {
                            GGML_ASSERT(got[(t * n_used + s) * N + r] == 0.0f);
                        }
                    }
                }
            }
            ok &= check_bit_exact("r5_windowed_exl3_transposed_ids", got, ref_out);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            ggml_backend_free(cuda_w);
        }

        ggml_backend_buffer_free(wbuf);
        ggml_free(wctx);
    }

    // 18g. Finding #7: Q6_K mmvq_moe_down_reduce_short_conv at K=512 (2 superblocks) with cancellation-sensitive
    //      inputs for BOTH U=8 (2-warp baseline) and U=4 (4-warp baseline) -> MUST be bit-exact (0 ULP) on out & state!
    for (int64_t n_used : { int64_t(8), int64_t(4) }) {
        const int64_t K = 512, N = 256, n_exp = 16, K_conv = 4;
        std::vector<float> h_wd(K * N * n_exp), h_x(K * n_used), h_probs(n_used);
        std::vector<float> h_past((K_conv - 1) * N), h_cw(K_conv * N), h_res(N);
        std::vector<int32_t> h_ids(n_used);
        for (int64_t e = 0; e < n_used; ++e) h_ids[e] = int32_t(e * 2);
        fill_f32(h_wd,    9881 + uint32_t(n_used), 1.0f);
        fill_f32(h_probs, 9883, 0.25f);
        fill_f32(h_past,  9884, 0.5f);
        fill_f32(h_cw,    9885, 0.3f);
        fill_f32(h_res,   9886, 0.5f);
        // Cancellation-sensitive activations across K blocks [0..255] vs [256..511]:
        // large opposing values + tiny sub-ULP perturbations so any addition reordering changes FP32 bits!
        for (int64_t e = 0; e < n_used; ++e) {
            for (int64_t k = 0; k < K; ++k) {
                const float big = (k < 256) ? ((k & 1) ? 128.0f : -128.0f) : ((k & 1) ? -128.0f : 128.0f);
                const float eps = 1e-3f * float(((k * 17 + e * 31) % 29) - 14);
                h_x[e * K + k] = big + eps;
            }
        }

        ggml_context * wctx = ggml_init({ 32 * 1024 * 1024, nullptr, true });
        ggml_tensor * wd = ggml_new_tensor_3d(wctx, GGML_TYPE_Q6_K, K, N, n_exp);
        ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, cuda);
        ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        set_tensor_f32(wd, h_wd);

        auto run_q6k = [&](bool block_fusion, std::vector<float> & out_v, std::vector<float> & st_v) {
            ggml_context * ctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
            ggml_tensor * x     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, n_used, 1);
            ggml_tensor * ids   = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, 1);
            ggml_tensor * probs = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, n_used, 1);
            ggml_tensor * past0 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (K_conv - 1) * N, 1);
            ggml_tensor * state = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (K_conv - 1) * N, 1);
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
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
            set_tensor_f32(x, h_x);
            ggml_backend_tensor_set(ids, h_ids.data(), 0, ggml_nbytes(ids));
            set_tensor_f32(probs, h_probs);
            set_tensor_f32(past0, h_past);
            std::vector<float> z((K_conv - 1) * N, 0.0f);
            set_tensor_f32(state, z);
            set_tensor_f32(cw, h_cw);
            set_tensor_f32(res, h_res);
            GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(cuda);
            out_v = get_tensor_f32(out);
            st_v  = get_tensor_f32(state);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
        };
        std::vector<float> fo, fs, uo, us;
        run_q6k(false, fo, fs);
        run_q6k(true,  uo, us);
        char l1[80], l2[80];
        snprintf(l1, sizeof(l1), "r5_q6k_k512_cancel_u%d.out", int(n_used));
        snprintf(l2, sizeof(l2), "r5_q6k_k512_cancel_u%d.st",  int(n_used));
        ok &= check_bit_exact(l1, fo, uo);
        ok &= check_bit_exact(l2, fs, us);
        ggml_backend_buffer_free(wbuf);
        ggml_free(wctx);
    }

    return ok;
}

// ----------------------------------------------------------------------------
// 19. R6 Regressions (Findings #1-#4 + Nonblocking Stream-K fixup overflow evidence):
//   19a. Raw FP8 weight +1B offset AND 257B padded row pitch vs dense aligned control
//   19b. MMVF F16/BF16 shifted primary weight + ADD_ID, shifted secondary GLU gate weight,
//        shifted F32 activation + ADD_ID (fusion on/off), and odd-K refusal
//   19c. Blackwell Q8_0 K=2048 cancellation-sensitive mmvq_moe_down_reduce_short_conv (U=8 & U=4, 0 ULP)
//   19d. MoE-cache refusal + selective expert copy with non-windowed masked -1 slots (mixed + all-masked,
//        pinned + file-backed RAM tier, forced MMID-first CUDA split)
//   19e. Concentrated duplicate Q4_K at K=1024 (partial Stream-K fixup + overflow tiles)
// ----------------------------------------------------------------------------
static bool test_r6_regressions(ggml_backend_t cuda, ggml_backend_t cpu) {
    printf("[r6_regressions]\n");
    bool ok = true;

    // 19a. Finding #1: Raw F8_E4M3 +1B weight view AND 257B padded weight-row pitch vs dense aligned control
    {
        const int64_t K = 256, N = 64, n_exp = 4, n_used = 2;
        std::vector<float> h_w(K * N * n_exp), h_x(K);
        fill_f32(h_w, 9901, 0.4f);
        fill_f32(h_x, 9902, 0.7f);
        std::vector<int32_t> h_ids = { 1, 3 };

        // Convert once to exact E4M3 bytes on host so dense, +1B-shifted, and 257B-pitched share identical bytes
        std::vector<uint8_t> h_fp8(size_t(K * N * n_exp));
        {
            ggml_context * qctx = ggml_init({ 4 * 1024 * 1024, nullptr, true });
            ggml_tensor * qw = ggml_new_tensor_3d(qctx, GGML_TYPE_F8_E4M3, K, N, n_exp);
            ggml_backend_buffer_t qbuf = ggml_backend_alloc_ctx_tensors(qctx, cpu);
            set_tensor_f32(qw, h_w);
            memcpy(h_fp8.data(), qw->data, h_fp8.size());
            ggml_backend_buffer_free(qbuf);
            ggml_free(qctx);
        }

        auto run_fp8_w = [&](int64_t base_off_bytes, int64_t row_pad_bytes) {
            const int64_t pitch = K + row_pad_bytes;
            const size_t total = size_t(base_off_bytes + pitch * N * n_exp + 32);
            std::vector<uint8_t> raw(total, 0x7eu); // poisoned bytes in padding/prefix!
            for (int64_t e = 0; e < n_exp; ++e) {
                for (int64_t r = 0; r < N; ++r) {
                    memcpy(&raw[base_off_bytes + (e * N + r) * pitch], &h_fp8[(e * N + r) * K], size_t(K));
                }
            }
            ggml_context * ctx = ggml_init({ 8 * 1024 * 1024, nullptr, true });
            ggml_tensor * wb  = ggml_new_tensor_1d(ctx, GGML_TYPE_F8_E4M3, int64_t(total));
            ggml_tensor * w   = ggml_view_3d(ctx, wb, K, N, n_exp, size_t(pitch), size_t(pitch * N), size_t(base_off_bytes));
            ggml_tensor * x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, 1);
            ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, 1);
            ggml_tensor * y   = ggml_mul_mat_id(ctx, w, x, ids);
            ggml_cgraph * gf  = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, y);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
            ggml_backend_tensor_set(wb, raw.data(), 0, raw.size());
            set_tensor_f32(x, h_x);
            ggml_backend_tensor_set(ids, h_ids.data(), 0, ggml_nbytes(ids));
            GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(cuda);
            auto out = get_tensor_f32(y);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return out;
        };

        auto ref_dense = run_fp8_w(0, 0);
        // Declined FP8 views fall through SORTED -> cuBLAS (BF16/F32) vs aligned MMVQ (Q8_1 activations)
        ok &= check_close("r6_fp8_weight_offset_1B",     run_fp8_w(1, 0), ref_dense, 6e-2f, 3e-2f);
        ok &= check_close("r6_fp8_weight_pad_pitch_257B", run_fp8_w(0, 1), ref_dense, 6e-2f, 3e-2f);
        // Verify +1B-shifted and 257B-pitched agree bit-for-bit with each other (both hit cuBLAS path!)
        ok &= check_bit_exact("r6_fp8_1B_vs_257B_cublas", run_fp8_w(1, 0), run_fp8_w(0, 1));
    }

    // 19b. Finding #2: MMVF F16/BF16 shifted primary weight + ADD_ID, shifted secondary GLU gate weight,
    //      shifted F32 activation + ADD_ID (fusion on/off), plus odd-K (K=255) refusal.
    {
        const int64_t K = 256, N = 128, n_exp = 4, n_used = 2;
        std::vector<float> h_w(K * N * n_exp), h_g(K * N * n_exp), h_b(N * n_exp), h_x(K);
        fill_f32(h_w, 9911, 0.3f);
        fill_f32(h_g, 9912, 0.3f);
        fill_f32(h_b, 9913, 0.2f);
        fill_f32(h_x, 9914, 0.6f);
        std::vector<int32_t> h_ids = { 0, 2 };

        for (ggml_type wtype : { GGML_TYPE_F16, GGML_TYPE_BF16 }) {
            const size_t ts = ggml_type_size(wtype);
            // (i) Shifted primary weight (+2B) or shifted activation (+4B) + ADD_ID bias tail
            auto run_bias = [&](int64_t w_off, int64_t x_off, bool block_fusion) {
                ggml_context * ctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
                ggml_tensor * wb = ggml_new_tensor_1d(ctx, wtype, K * N * n_exp + w_off + 4);
                ggml_tensor * w  = ggml_view_3d(ctx, wb, K, N, n_exp, size_t(K) * ts, size_t(K * N) * ts, size_t(w_off) * ts);
                ggml_tensor * xb = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, K + x_off + 4);
                ggml_tensor * x  = ggml_view_3d(ctx, xb, K, 1, 1, size_t(K) * sizeof(float), size_t(K) * sizeof(float), size_t(x_off) * sizeof(float));
                ggml_tensor * bias = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N, n_exp);
                ggml_tensor * ids  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, 1);
                ggml_tensor * mm   = ggml_mul_mat_id(ctx, w, x, ids);
                if (block_fusion) ggml_set_output(mm);
                ggml_tensor * out  = ggml_add_id(ctx, mm, bias, ids);
                ggml_cgraph * gf   = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, out);
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
                std::vector<float> hwb(size_t(K * N * n_exp + w_off + 4), 77.0f);
                memcpy(&hwb[w_off], h_w.data(), h_w.size() * sizeof(float));
                std::vector<float> hxb(size_t(K + x_off + 4), 77.0f);
                memcpy(&hxb[x_off], h_x.data(), h_x.size() * sizeof(float));
                set_tensor_f32(wb, hwb);
                set_tensor_f32(xb, hxb);
                set_tensor_f32(bias, h_b);
                ggml_backend_tensor_set(ids, h_ids.data(), 0, ggml_nbytes(ids));
                GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
                ggml_backend_synchronize(cuda);
                auto res = get_tensor_f32(out);
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
                return res;
            };
            auto ref_b = run_bias(0, 0, true);
            auto shw_on  = run_bias(1, 0, false);
            auto shw_off = run_bias(1, 0, true);
            auto shx_on  = run_bias(0, 1, false);
            auto shx_off = run_bias(0, 1, true);
            char l1[80], l2[80], l3[80], l4[80];
            snprintf(l1, sizeof(l1), "r6_mmvf_%s_shift2B_w_add_id.on_vs_off", ggml_type_name(wtype));
            snprintf(l2, sizeof(l2), "r6_mmvf_%s_shift2B_w_add_id.vs_ref",    ggml_type_name(wtype));
            snprintf(l3, sizeof(l3), "r6_mmvf_%s_shift4B_x_add_id.on_vs_off", ggml_type_name(wtype));
            snprintf(l4, sizeof(l4), "r6_mmvf_%s_shift4B_x_add_id.vs_ref",    ggml_type_name(wtype));
            ok &= check_bit_exact(l1, shw_on, shw_off);
            ok &= check_close(l2, shw_on, ref_b, 2e-3f, 1e-3f);
            ok &= check_bit_exact(l3, shx_on, shx_off);
            ok &= check_close(l4, shx_on, ref_b, 2e-3f, 1e-3f);

            // (ii) Aligned primary weight + shifted secondary GLU gate weight (+2B) -> must decline GLU MMVF fusion!
            auto run_glu = [&](int64_t g_off, bool block_fusion) {
                ggml_context * ctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
                ggml_tensor * wu = ggml_new_tensor_3d(ctx, wtype, K, N, n_exp);
                ggml_tensor * gb = ggml_new_tensor_1d(ctx, wtype, K * N * n_exp + g_off + 4);
                ggml_tensor * wg = ggml_view_3d(ctx, gb, K, N, n_exp, size_t(K) * ts, size_t(K * N) * ts, size_t(g_off) * ts);
                ggml_tensor * x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, 1);
                ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, 1);
                ggml_tensor * up  = ggml_mul_mat_id(ctx, wu, x, ids);
                ggml_tensor * gt  = ggml_mul_mat_id(ctx, wg, x, ids);
                if (block_fusion) { ggml_set_output(up); ggml_set_output(gt); }
                ggml_tensor * out = ggml_swiglu_split(ctx, gt, up);
                ggml_cgraph * gf  = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, out);
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
                set_tensor_f32(wu, h_w);
                std::vector<float> hgb(size_t(K * N * n_exp + g_off + 4), 77.0f);
                memcpy(&hgb[g_off], h_g.data(), h_g.size() * sizeof(float));
                set_tensor_f32(gb, hgb);
                set_tensor_f32(x, h_x);
                ggml_backend_tensor_set(ids, h_ids.data(), 0, ggml_nbytes(ids));
                GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
                ggml_backend_synchronize(cuda);
                auto res = get_tensor_f32(out);
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
                return res;
            };
            auto ref_g = run_glu(0, true);
            auto shg_on  = run_glu(1, false);
            auto shg_off = run_glu(1, true);
            char lg1[80], lg2[80];
            snprintf(lg1, sizeof(lg1), "r6_mmvf_%s_shift2B_gate_glu.on_vs_off", ggml_type_name(wtype));
            snprintf(lg2, sizeof(lg2), "r6_mmvf_%s_shift2B_gate_glu.vs_ref",    ggml_type_name(wtype));
            ok &= check_bit_exact(lg1, shg_on, shg_off);
            ok &= check_close(lg2, shg_on, ref_g, 2e-3f, 1e-3f);
        }

        // (iii) Odd-K (K=255) F16 MUL_MAT_ID refusal (must not hit mmvf.cu:1451 assert!)
        {
            const int64_t Ko = 255;
            std::vector<float> hwo(Ko * N * n_exp), hxo(Ko);
            fill_f32(hwo, 9918, 0.3f); fill_f32(hxo, 9919, 0.6f);
            auto run_odd = [&](ggml_backend_t be) {
                ggml_context * ctx = ggml_init({ 8 * 1024 * 1024, nullptr, true });
                ggml_tensor * w = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, Ko, N, n_exp);
                ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, Ko, 1, 1);
                ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, 1);
                ggml_tensor * y = ggml_mul_mat_id(ctx, w, x, ids);
                ggml_cgraph * gf = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, y);
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
                set_tensor_f32(w, hwo); set_tensor_f32(x, hxo);
                ggml_backend_tensor_set(ids, h_ids.data(), 0, ggml_nbytes(ids));
                GGML_ASSERT(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS);
                ggml_backend_synchronize(be);
                auto res = get_tensor_f32(y);
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
                return res;
            };
            ok &= check_close("r6_mmvf_f16_odd_k255_vs_cpu", run_odd(cuda), run_odd(cpu), 5e-3f, 5e-3f);
        }
    }

    // 19c. Finding #3: Blackwell Q8_0 K=2048 cancellation-sensitive mmvq_moe_down_reduce_short_conv (U=8 & U=4) -> 0 ULP!
    for (int64_t n_used : { int64_t(8), int64_t(4) }) {
        const int64_t K = 2048, N = 256, n_exp = 16, K_conv = 4;
        std::vector<float> h_wd(K * N * n_exp), h_x(K * n_used), h_probs(n_used);
        std::vector<float> h_past((K_conv - 1) * N), h_cw(K_conv * N), h_res(N);
        std::vector<int32_t> h_ids(n_used);
        for (int64_t e = 0; e < n_used; ++e) h_ids[e] = int32_t(e * 2);
        fill_f32(h_wd,    9921 + uint32_t(n_used), 1.0f);
        fill_f32(h_probs, 9923, 0.25f);
        fill_f32(h_past,  9924, 0.5f);
        fill_f32(h_cw,    9925, 0.3f);
        fill_f32(h_res,   9926, 0.5f);
        // Alternating large cancelling blocks across K=0..2047 + tiny perturbations -> any warp-grouping mismatch breaks 0 ULP!
        for (int64_t e = 0; e < n_used; ++e) {
            for (int64_t k = 0; k < K; ++k) {
                const int blk = int(k / 32);
                const float big = ((blk & 1) ^ (int(k) & 1)) ? 128.0f : -128.0f;
                const float eps = 1e-3f * float(((k * 13 + e * 29 + blk * 7) % 31) - 15);
                h_x[e * K + k] = big + eps;
            }
        }

        ggml_context * wctx = ggml_init({ 32 * 1024 * 1024, nullptr, true });
        ggml_tensor * wd = ggml_new_tensor_3d(wctx, GGML_TYPE_Q8_0, K, N, n_exp);
        ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, cuda);
        ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        set_tensor_f32(wd, h_wd);

        auto run_q8 = [&](bool block_fusion, std::vector<float> & out_v, std::vector<float> & st_v) {
            ggml_context * ctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
            ggml_tensor * x     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, n_used, 1);
            ggml_tensor * ids   = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, 1);
            ggml_tensor * probs = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, n_used, 1);
            ggml_tensor * past0 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (K_conv - 1) * N, 1);
            ggml_tensor * state = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (K_conv - 1) * N, 1);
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
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
            set_tensor_f32(x, h_x);
            ggml_backend_tensor_set(ids, h_ids.data(), 0, ggml_nbytes(ids));
            set_tensor_f32(probs, h_probs); set_tensor_f32(past0, h_past);
            std::vector<float> z((K_conv - 1) * N, 0.0f);
            set_tensor_f32(state, z);
            set_tensor_f32(cw, h_cw); set_tensor_f32(res, h_res);
            GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(cuda);
            out_v = get_tensor_f32(out);
            st_v  = get_tensor_f32(state);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
        };
        std::vector<float> fo, fs, uo, us;
        run_q8(false, fo, fs);
        run_q8(true,  uo, us);
        char l1[80], l2[80];
        snprintf(l1, sizeof(l1), "r6_q8_0_k2048_cancel_u%d.out", int(n_used));
        snprintf(l2, sizeof(l2), "r6_q8_0_k2048_cancel_u%d.st",  int(n_used));
        ok &= check_bit_exact(l1, fo, uo);
        ok &= check_bit_exact(l2, fs, us);
        ggml_backend_buffer_free(wbuf);
        ggml_free(wctx);
    }

    // 19d. Finding #4: MoE-cache refusal + selective expert copy with non-windowed masked -1 slots!
    //      Forced CUDA MMID-first split (ids on CPU so transpose runs on CPU -> MMID is split->nodes[0] on CUDA ->
    //      triggers selective expert_copy at ggml-backend.cpp:2399,2456!). Tested for mixed + all-masked on pinned & RAM tier!
    if (ggml_moe_cache.route_supported && ggml_moe_cache.session_create && ggml_moe_cache.query_config) {
        const int64_t K = 1024, N = 1024, n_exp = 4, n_used = 2, n_tok = 2; // 576 KiB/expert Q4_K
        std::vector<float> h_w(K * N * n_exp), h_x(K * n_tok);
        fill_f32(h_w, 9931, 0.2f);
        fill_f32(h_x, 9932, 0.6f);

        const size_t w_bytes = ggml_row_size(GGML_TYPE_Q4_K, K) * size_t(N * n_exp);
        std::vector<uint8_t> h_q4k(w_bytes);
        {
            ggml_context * qctx = ggml_init({ 4 * 1024 * 1024, nullptr, true });
            ggml_tensor * qw = ggml_new_tensor_3d(qctx, GGML_TYPE_Q4_K, K, N, n_exp);
            ggml_backend_buffer_t qbuf = ggml_backend_alloc_ctx_tensors(qctx, cpu);
            set_tensor_f32(qw, h_w);
            memcpy(h_q4k.data(), qw->data, w_bytes);
            ggml_backend_buffer_free(qbuf);
            ggml_free(qctx);
        }

        // Case 0: mixed valid + masked -1 ({1, -1, 2, -1}); Case 1: ALL masked ({-1, -1, -1, -1})
        const std::vector<std::pair<std::vector<int32_t>, const char *>> mcases = {
            { { 1, -1, 2, -1 },   "mixed_masked" },
            { { -1, -1, -1, -1 }, "all_masked" },
        };

        auto run_selective_masked = [&](const char * tier_tag, ggml_tensor * host_w) {
            ggml_backend_t backends[2] = { cuda, cpu };
            for (const auto & mc : mcases) {
                const auto & h_ids = mc.first;
                // Transpose [n_used=2, n_tok=2] -> backing [n_tok=2, n_used=2]
                std::vector<int32_t> h_ids_tr = { h_ids[0], h_ids[2], h_ids[1], h_ids[3] };

                // Device-resident exact CUDA reference
                std::vector<float> ref_out;
                {
                    ggml_context * rctx = ggml_init({ 8 * 1024 * 1024, nullptr, true });
                    ggml_tensor * rw   = ggml_new_tensor_3d(rctx, GGML_TYPE_Q4_K, K, N, n_exp);
                    ggml_tensor * rx   = ggml_new_tensor_3d(rctx, GGML_TYPE_F32, K, 1, n_tok);
                    ggml_tensor * rids = ggml_new_tensor_2d(rctx, GGML_TYPE_I32, n_used, n_tok);
                    ggml_tensor * ry   = ggml_mul_mat_id(rctx, rw, rx, rids);
                    ggml_cgraph * rgf  = ggml_new_graph(rctx);
                    ggml_build_forward_expand(rgf, ry);
                    ggml_backend_buffer_t rbuf = ggml_backend_alloc_ctx_tensors(rctx, cuda);
                    ggml_backend_tensor_set(rw, h_q4k.data(), 0, w_bytes);
                    set_tensor_f32(rx, h_x);
                    ggml_backend_tensor_set(rids, h_ids.data(), 0, ggml_nbytes(rids));
                    std::vector<float> py(ggml_nelements(ry), -777.0f);
                    set_tensor_f32(ry, py);
                    GGML_ASSERT(ggml_backend_graph_compute(cuda, rgf) == GGML_STATUS_SUCCESS);
                    ggml_backend_synchronize(cuda);
                    ref_out = get_tensor_f32(ry);
                    ggml_backend_buffer_free(rbuf);
                    ggml_free(rctx);
                }

                ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, GGML_DEFAULT_GRAPH_SIZE, false, true);
                ggml_backend_sched_set_moe_cache(sched, GGML_MOE_CACHE_MODE_ON, 64, 1, nullptr, 0, 0, nullptr);
                GGML_ASSERT(ggml_backend_sched_has_moe_cache(sched));

                // Put x and ids_in on CPU, force ids (transpose) on CPU and y (MUL_MAT_ID) on CUDA!
                // That guarantees y is split->graph.nodes[0] on the CUDA split -> exercises selective expert_copy!
                ggml_context * ictx = ggml_init({ 4 * 1024 * 1024, nullptr, true });
                ggml_tensor * x      = ggml_new_tensor_3d(ictx, GGML_TYPE_F32, K, 1, n_tok);
                ggml_tensor * ids_in = ggml_new_tensor_2d(ictx, GGML_TYPE_I32, n_tok, n_used);
                ggml_backend_buffer_t ibuf = ggml_backend_alloc_ctx_tensors(ictx, cpu);
                set_tensor_f32(x, h_x);
                memcpy(ids_in->data, h_ids_tr.data(), ggml_nbytes(ids_in));

                ggml_context * gctx = ggml_init({ 8 * 1024 * 1024, nullptr, true });
                ggml_tensor * ids = ggml_transpose(gctx, ids_in);
                ggml_tensor * y   = ggml_mul_mat_id(gctx, host_w, x, ids);
                ggml_cgraph * gf  = ggml_new_graph(gctx);
                ggml_build_forward_expand(gf, y);
                ggml_backend_sched_set_tensor_backend(sched, ids, cpu);
                ggml_backend_sched_set_tensor_backend(sched, y, cuda);
                GGML_ASSERT(ggml_backend_sched_alloc_graph(sched, gf));
                // Poison y on CUDA before compute so masked slots must be explicitly zeroed
                std::vector<float> py(ggml_nelements(y), -777.0f);
                set_tensor_f32(y, py);
                GGML_ASSERT(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);
                ggml_backend_sched_synchronize(sched);
                auto got = get_tensor_f32(y);
                for (int64_t idx = 0; idx < n_used * n_tok; ++idx) {
                    if (h_ids[idx] < 0) {
                        for (int64_t r = 0; r < N; ++r) {
                            GGML_ASSERT(got[idx * N + r] == 0.0f);
                        }
                    }
                }
                char lbl[96];
                snprintf(lbl, sizeof(lbl), "r6_moe_selective_%s_%s", tier_tag, mc.second);
                ok &= check_bit_exact(lbl, got, ref_out);
                ggml_backend_sched_free(sched);
                ggml_free(gctx);
                ggml_backend_buffer_free(ibuf);
                ggml_free(ictx);
            }
        };

        // Pinned host tier
        {
            ggml_context * hctx = ggml_init({ 4 * 1024 * 1024, nullptr, true });
            ggml_tensor * hw = ggml_new_tensor_3d(hctx, GGML_TYPE_Q4_K, K, N, n_exp);
            ggml_set_name(hw, "blk.2.ffn_gate_exps.weight");
            ggml_backend_buffer_t hbuf = ggml_backend_alloc_ctx_tensors_from_buft(hctx, ggml_backend_cuda_host_buffer_type());
            ggml_backend_buffer_set_usage(hbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            memcpy(hw->data, h_q4k.data(), w_bytes);
            run_selective_masked("pinned", hw);
            ggml_backend_buffer_free(hbuf);
            ggml_free(hctx);
        }
#if defined(__linux__)
        // File-backed RAM tier
        {
            char tmp_path[] = ".test_wave3_r6_moetier_XXXXXX";
            int fd = mkstemp(tmp_path);
            GGML_ASSERT(fd >= 0);
            unlink(tmp_path);
            size_t written = 0;
            while (written < w_bytes) {
                ssize_t n = write(fd, h_q4k.data() + written, w_bytes - written);
                GGML_ASSERT(n > 0);
                written += size_t(n);
            }
            void * mapped = mmap(nullptr, w_bytes, PROT_READ, MAP_PRIVATE, fd, 0);
            GGML_ASSERT(mapped != MAP_FAILED);
            ggml_moe_store_map(mapped, w_bytes, fd);

            ggml_context * mctx = ggml_init({ 4 * 1024 * 1024, nullptr, true });
            ggml_tensor * mw = ggml_new_tensor_3d(mctx, GGML_TYPE_Q4_K, K, N, n_exp);
            ggml_set_name(mw, "blk.3.ffn_gate_exps.weight");
            ggml_backend_buffer_t mbuf = ggml_backend_cpu_buffer_from_ptr(mapped, w_bytes);
            ggml_backend_buffer_set_usage(mbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            mw->buffer = mbuf;
            mw->data   = mapped;
            run_selective_masked("file_ram_tier", mw);
            ggml_backend_buffer_free(mbuf);
            ggml_free(mctx);
            ggml_moe_store_unmap(mapped, w_bytes);
            munmap(mapped, w_bytes);
            close(fd);
        }
#endif
    }

    // 19e. Nonblocking evidence: Concentrated duplicate Q4_K at K=1024 (4 superblocks -> partial Stream-K fixup + overflow!)
    //      ntiles_dst = nty(1) * ntx(4) * n_exp(8) = 32 (< 188 SMs on Blackwell -> stream_k fixup_needed = true!)
    {
        const int64_t K = 1024, N = 64, n_exp = 8, n_used = 4, n_tok = 256;
        std::vector<int32_t> h_ids(n_used * n_tok, 1); // all 1024 slots -> non-final expert 1
        std::vector<float> h_w(K * N * n_exp);
        fill_f32(h_w, 9941, 0.25f);

        ggml_context * wctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
        ggml_tensor * w = ggml_new_tensor_3d(wctx, GGML_TYPE_Q4_K, K, N, n_exp);
        ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, cuda);
        set_tensor_f32(w, h_w);

        for (int64_t ne11 : { int64_t(1), n_used }) {
            std::vector<float> h_x(K * ne11 * n_tok);
            fill_f32(h_x, 9945 + uint32_t(ne11), 0.7f);

            ggml_context * ctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
            ggml_tensor * x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, ne11, n_tok);
            ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);
            ggml_tensor * y   = ggml_mul_mat_id(ctx, w, x, ids);
            ggml_cgraph * gf  = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, y);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
            set_tensor_f32(x, h_x);
            ggml_backend_tensor_set(ids, h_ids.data(), 0, ggml_nbytes(ids));
            std::vector<float> poison(ggml_nelements(y), -777.0f);
            set_tensor_f32(y, poison);
            GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(cuda);
            auto got = get_tensor_f32(y);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);

            ggml_context * rctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
            ggml_tensor * w1  = ggml_view_2d(rctx, w, K, N, w->nb[1], size_t(1) * w->nb[2]);
            ggml_tensor * rx  = ggml_new_tensor_2d(rctx, GGML_TYPE_F32, K, ne11 * n_tok);
            ggml_tensor * ry  = ggml_mul_mat(rctx, w1, rx);
            ggml_cgraph * rgf = ggml_new_graph(rctx);
            ggml_build_forward_expand(rgf, ry);
            ggml_backend_buffer_t rbuf = ggml_backend_alloc_ctx_tensors(rctx, cuda);
            set_tensor_f32(rx, h_x);
            GGML_ASSERT(ggml_backend_graph_compute(cuda, rgf) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(cuda);
            auto raw_ref = get_tensor_f32(ry);
            ggml_backend_buffer_free(rbuf);
            ggml_free(rctx);

            std::vector<float> ref(size_t(N * n_used * n_tok), 0.0f);
            for (int64_t t = 0; t < n_tok; ++t) {
                for (int64_t s = 0; s < n_used; ++s) {
                    const int64_t r = t * ne11 + (s % ne11);
                    memcpy(&ref[(t * n_used + s) * N], &raw_ref[r * N], size_t(N) * sizeof(float));
                }
            }
            char lbl[80];
            snprintf(lbl, sizeof(lbl), "r6_conc_dup_q4_K_k1024_streamk_%s", ne11 == 1 ? "bcast" : "distinct");
            ok &= check_close(lbl, got, ref, 1e-4f, 1e-4f);
        }
        ggml_backend_buffer_free(wbuf);
        ggml_free(wctx);
    }

    return ok;
}

// ----------------------------------------------------------------------------
// 20. R7 Regressions (Findings #1-#4 + Nonblocking tiled MMQ overflow control):
//   20a. Scaled raw F8_E4M3 GLU (aligned up + +1B-shifted gate, with/without bias) vs fusion-off & aligned control
//   20b. Ordinary BF16 MUL_MAT with odd-float channel pitch (nb[2]=257*4) & sample pitch (nb[3]=257*4)
//   20c. Singleton-token F16 MUL_MAT_ID with odd-float nb[2]=257*4 (bare + ADD_ID bias tail)
//   20d. Second-backend masked-ID verification (CPU mixed/all-masked exact zeros + non-CUDA/non-CPU refusal)
//   20e. Concentrated duplicate IQ3_XXS at K=1024, T=256 (SM120 non-Stream-K mmq_stream_mode::tiled control)
// ----------------------------------------------------------------------------
static bool test_r7_regressions(ggml_backend_t cuda, ggml_backend_t cpu) {
    printf("[r7_regressions]\n");
    bool ok = true;

    // 20a. Finding #1: Scaled raw F8_E4M3 single-token GLU (BF16 per-output scales), aligned up + +1B-shifted gate
    {
        const int64_t K = 256, N = 128;
        std::vector<float> h_wu(K * N), h_wg(K * N), h_su(N), h_sg(N), h_bu(N), h_bg(N), h_x(K);
        fill_f32(h_wu, 9951, 0.4f); fill_f32(h_wg, 9952, 0.4f);
        fill_f32(h_su, 9953, 0.5f); fill_f32(h_sg, 9954, 0.5f);
        fill_f32(h_bu, 9955, 0.2f); fill_f32(h_bg, 9956, 0.2f);
        fill_f32(h_x,  9957, 0.6f);

        std::vector<uint8_t> h_fp8_u(size_t(K * N)), h_fp8_g(size_t(K * N));
        {
            ggml_context * qctx = ggml_init({ 4 * 1024 * 1024, nullptr, true });
            ggml_tensor * qu = ggml_new_tensor_2d(qctx, GGML_TYPE_F8_E4M3, K, N);
            ggml_tensor * qg = ggml_new_tensor_2d(qctx, GGML_TYPE_F8_E4M3, K, N);
            ggml_backend_buffer_t qbuf = ggml_backend_alloc_ctx_tensors(qctx, cpu);
            set_tensor_f32(qu, h_wu); set_tensor_f32(qg, h_wg);
            memcpy(h_fp8_u.data(), qu->data, h_fp8_u.size());
            memcpy(h_fp8_g.data(), qg->data, h_fp8_g.size());
            ggml_backend_buffer_free(qbuf);
            ggml_free(qctx);
        }

        for (bool with_bias : { false, true }) {
            auto run_fp8_glu = [&](int64_t gate_off_bytes, bool block_fusion) {
                ggml_context * ctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
                ggml_tensor * wu = ggml_new_tensor_2d(ctx, GGML_TYPE_F8_E4M3, K, N);
                ggml_tensor * gb = ggml_new_tensor_1d(ctx, GGML_TYPE_F8_E4M3, K * N + gate_off_bytes + 16);
                ggml_tensor * wg = ggml_view_2d(ctx, gb, K, N, size_t(K), size_t(gate_off_bytes));
                ggml_tensor * su = ggml_new_tensor_1d(ctx, GGML_TYPE_BF16, N);
                ggml_tensor * sg = ggml_new_tensor_1d(ctx, GGML_TYPE_BF16, N);
                ggml_tensor * bu = with_bias ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, N) : nullptr;
                ggml_tensor * bg = with_bias ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, N) : nullptr;
                ggml_tensor * x  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, 1);

                ggml_tensor * up_mm = ggml_mul_mat(ctx, wu, x);
                ggml_tensor * gt_mm = ggml_mul_mat(ctx, wg, x);
                if (block_fusion) { ggml_set_output(up_mm); ggml_set_output(gt_mm); }
                ggml_tensor * up_sc = ggml_mul(ctx, up_mm, su);
                ggml_tensor * gt_sc = ggml_mul(ctx, gt_mm, sg);
                ggml_tensor * up_o  = with_bias ? ggml_add(ctx, up_sc, bu) : up_sc;
                ggml_tensor * gt_o  = with_bias ? ggml_add(ctx, gt_sc, bg) : gt_sc;
                ggml_tensor * out   = ggml_swiglu_split(ctx, gt_o, up_o);

                ggml_cgraph * gf = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, out);
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
                ggml_backend_tensor_set(wu, h_fp8_u.data(), 0, h_fp8_u.size());
                std::vector<uint8_t> raw_g(size_t(K * N + gate_off_bytes + 16), 0x7eu);
                memcpy(&raw_g[gate_off_bytes], h_fp8_g.data(), h_fp8_g.size());
                ggml_backend_tensor_set(gb, raw_g.data(), 0, raw_g.size());
                set_tensor_f32(su, h_su); set_tensor_f32(sg, h_sg);
                if (with_bias) { set_tensor_f32(bu, h_bu); set_tensor_f32(bg, h_bg); }
                set_tensor_f32(x, h_x);
                GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
                ggml_backend_synchronize(cuda);
                auto res = get_tensor_f32(out);
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
                return res;
            };
            auto aligned_on  = run_fp8_glu(0, false);
            auto aligned_off = run_fp8_glu(0, true);
            auto shifted_on  = run_fp8_glu(1, false);
            auto shifted_off = run_fp8_glu(1, true);
            char l1[80], l2[80], l3[80];
            snprintf(l1, sizeof(l1), "r7_fp8_scaled_glu_b%d_aligned_ctrl", int(with_bias));
            snprintf(l2, sizeof(l2), "r7_fp8_scaled_glu_b%d_shift1B_on_vs_off", int(with_bias));
            snprintf(l3, sizeof(l3), "r7_fp8_scaled_glu_b%d_shift1B_vs_aligned", int(with_bias));
            ok &= check_close(l1, aligned_on, aligned_off, 1e-4f, 1e-4f);
            ok &= check_bit_exact(l2, shifted_on, shifted_off);
            ok &= check_close(l3, shifted_on, aligned_off, 1e-1f, 5e-2f);
        }
    }

    // 20b. Finding #2: Ordinary BF16 MUL_MAT with odd-float channel pitch (nb[2]=257*4) & sample pitch (nb[3]=257*4)
    {
        const int64_t K = 256, N = 128;
        std::vector<float> h_w(K * N), h_x(K * 2);
        fill_f32(h_w, 9961, 0.3f);
        fill_f32(h_x, 9962, 0.6f);
        for (int64_t i = K; i < 2 * K; ++i) h_x[i] += 1.5f; // strongly distinct second slab

        for (bool is_sample : { false, true }) {
            const int64_t ne2 = is_sample ? 1 : 2;
            const int64_t ne3 = is_sample ? 2 : 1;
            auto run_slab = [&](int64_t pad_floats) {
                const int64_t slab_stride = K + pad_floats;
                std::vector<float> raw(size_t(2 * slab_stride + 8), 999.0f); // poisoned pad!
                memcpy(&raw[0],           &h_x[0], size_t(K) * sizeof(float));
                memcpy(&raw[slab_stride], &h_x[K], size_t(K) * sizeof(float));
                ggml_context * ctx = ggml_init({ 8 * 1024 * 1024, nullptr, true });
                ggml_tensor * w  = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, K, N);
                ggml_tensor * xb = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, int64_t(raw.size()));
                const size_t nb1 = size_t(K) * sizeof(float);
                const size_t nb2 = is_sample ? nb1 : size_t(slab_stride) * sizeof(float);
                const size_t nb3 = is_sample ? size_t(slab_stride) * sizeof(float) : nb2 * 2;
                ggml_tensor * x  = ggml_view_4d(ctx, xb, K, 1, ne2, ne3, nb1, nb2, nb3, 0);
                ggml_tensor * y  = ggml_mul_mat(ctx, w, x);
                ggml_cgraph * gf = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, y);
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
                set_tensor_f32(w, h_w);
                set_tensor_f32(xb, raw);
                GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
                ggml_backend_synchronize(cuda);
                auto res = get_tensor_f32(y);
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
                return res;
            };
            const char * tag = is_sample ? "r7_mmf_bf16_odd_sample_nb3" : "r7_mmf_bf16_odd_channel_nb2";
            ok &= check_close(tag, run_slab(1), run_slab(0), 2e-3f, 1e-3f);
        }
    }

    // 20c. Finding #3: Singleton-token F16 MUL_MAT_ID with aligned even-K weight and odd-float src1->nb[2]=257*4
    //      Tested both bare and with fused ADD_ID bias tail (must not hit mmvf.cu:1453 assert!)
    {
        const int64_t K = 256, N = 128, n_exp = 4, n_used = 2;
        std::vector<float> h_w(K * N * n_exp), h_b(N * n_exp), h_x(K);
        fill_f32(h_w, 9971, 0.3f); fill_f32(h_b, 9972, 0.2f); fill_f32(h_x, 9973, 0.6f);
        std::vector<int32_t> h_ids = { 1, 3 };

        for (bool with_bias : { false, true }) {
            auto run_nb2_odd = [&](int64_t nb2_pad_floats, bool block_fusion) {
                ggml_context * ctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
                ggml_tensor * w    = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, K, N, n_exp);
                ggml_tensor * xb   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, K + nb2_pad_floats + 8);
                ggml_tensor * x    = ggml_view_3d(ctx, xb, K, 1, 1,
                    size_t(K) * sizeof(float), size_t(K + nb2_pad_floats) * sizeof(float), 0);
                ggml_tensor * bias = with_bias ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N, n_exp) : nullptr;
                ggml_tensor * ids  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, 1);
                ggml_tensor * mm   = ggml_mul_mat_id(ctx, w, x, ids);
                if (block_fusion) ggml_set_output(mm);
                ggml_tensor * out  = with_bias ? ggml_add_id(ctx, mm, bias, ids) : mm;
                ggml_cgraph * gf   = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, out);
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
                set_tensor_f32(w, h_w);
                std::vector<float> hxb(size_t(K + nb2_pad_floats + 8), 88.0f);
                memcpy(hxb.data(), h_x.data(), h_x.size() * sizeof(float));
                set_tensor_f32(xb, hxb);
                if (with_bias) set_tensor_f32(bias, h_b);
                ggml_backend_tensor_set(ids, h_ids.data(), 0, ggml_nbytes(ids));
                GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
                ggml_backend_synchronize(cuda);
                auto res = get_tensor_f32(out);
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
                return res;
            };
            auto ref_even = run_nb2_odd(0, true);
            auto odd_on   = run_nb2_odd(1, false);
            auto odd_off  = run_nb2_odd(1, true);
            char l1[80], l2[80];
            snprintf(l1, sizeof(l1), "r7_mmvf_f16_singleton_odd_nb2_b%d.on_vs_off", int(with_bias));
            snprintf(l2, sizeof(l2), "r7_mmvf_f16_singleton_odd_nb2_b%d.vs_ref",    int(with_bias));
            ok &= check_bit_exact(l1, odd_on, odd_off);
            ok &= check_close(l2, odd_on, ref_even, 2e-3f, 1e-3f);
        }
    }

    // 20d. Finding #4: Second-backend masked non-windowed ID verification (CPU mixed + all-masked exact zeros)
    {
        const int64_t K = 256, N = 64, n_exp = 4, n_used = 2, n_tok = 2;
        std::vector<float> h_w(K * N * n_exp), h_x(K * n_tok);
        fill_f32(h_w, 9981, 0.25f); fill_f32(h_x, 9982, 0.6f);
        const std::vector<std::pair<std::vector<int32_t>, const char *>> cases = {
            { { 1, -1, 2, -1 },   "mixed_masked" },
            { { -1, -1, -1, -1 }, "all_masked" },
        };
        for (const auto & tc : cases) {
            auto run_be = [&](ggml_backend_t be) {
                ggml_context * ctx = ggml_init({ 8 * 1024 * 1024, nullptr, true });
                ggml_tensor * w   = ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_K, K, N, n_exp);
                ggml_tensor * x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, n_tok);
                ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);
                ggml_tensor * y   = ggml_mul_mat_id(ctx, w, x, ids);
                ggml_cgraph * gf  = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, y);
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
                set_tensor_f32(w, h_w); set_tensor_f32(x, h_x);
                ggml_backend_tensor_set(ids, tc.first.data(), 0, ggml_nbytes(ids));
                std::vector<float> py(ggml_nelements(y), -777.0f);
                set_tensor_f32(y, py);
                GGML_ASSERT(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS);
                ggml_backend_synchronize(be);
                auto res = get_tensor_f32(y);
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
                return res;
            };
            auto cpu_out  = run_be(cpu);
            auto cuda_out = run_be(cuda);
            for (int64_t idx = 0; idx < n_used * n_tok; ++idx) {
                if (tc.first[idx] < 0) {
                    for (int64_t r = 0; r < N; ++r) {
                        GGML_ASSERT(cpu_out[idx * N + r] == 0.0f);
                        GGML_ASSERT(cuda_out[idx * N + r] == 0.0f);
                    }
                }
            }
            char lbl[64];
            snprintf(lbl, sizeof(lbl), "r7_cpu_masked_mmid_%s", tc.second);
            ok &= check_close(lbl, cuda_out, cpu_out, 6e-2f, 3e-2f);
        }
    }

    // 20e. Nonblocking: Concentrated duplicate IQ3_XXS at K=1024, T=256 (SM120 non-Stream-K mmq_stream_mode::tiled!)
    {
        const int64_t K = 1024, N = 64, n_exp = 8, n_used = 4, n_tok = 256;
        std::vector<int32_t> h_ids(n_used * n_tok, 1); // all 1024 slots -> non-final expert 1
        std::vector<float> h_w(K * N * n_exp);
        fill_f32(h_w, 9991, 0.25f);

        ggml_context * wctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
        ggml_tensor * w = ggml_new_tensor_3d(wctx, GGML_TYPE_IQ3_XXS, K, N, n_exp);
        ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, cuda);
        set_tensor_f32(w, h_w);

        for (int64_t ne11 : { int64_t(1), n_used }) {
            std::vector<float> h_x(K * ne11 * n_tok);
            fill_f32(h_x, 9995 + uint32_t(ne11), 0.7f);

            ggml_context * ctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
            ggml_tensor * x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, ne11, n_tok);
            ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);
            ggml_tensor * y   = ggml_mul_mat_id(ctx, w, x, ids);
            ggml_cgraph * gf  = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, y);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
            set_tensor_f32(x, h_x);
            ggml_backend_tensor_set(ids, h_ids.data(), 0, ggml_nbytes(ids));
            std::vector<float> poison(ggml_nelements(y), -777.0f);
            set_tensor_f32(y, poison);
            GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(cuda);
            auto got = get_tensor_f32(y);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);

            ggml_context * rctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
            ggml_tensor * w1  = ggml_view_2d(rctx, w, K, N, w->nb[1], size_t(1) * w->nb[2]);
            ggml_tensor * rx  = ggml_new_tensor_2d(rctx, GGML_TYPE_F32, K, ne11 * n_tok);
            ggml_tensor * ry  = ggml_mul_mat(rctx, w1, rx);
            ggml_cgraph * rgf = ggml_new_graph(rctx);
            ggml_build_forward_expand(rgf, ry);
            ggml_backend_buffer_t rbuf = ggml_backend_alloc_ctx_tensors(rctx, cuda);
            set_tensor_f32(rx, h_x);
            GGML_ASSERT(ggml_backend_graph_compute(cuda, rgf) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(cuda);
            auto raw_ref = get_tensor_f32(ry);
            ggml_backend_buffer_free(rbuf);
            ggml_free(rctx);

            std::vector<float> ref(size_t(N * n_used * n_tok), 0.0f);
            for (int64_t t = 0; t < n_tok; ++t) {
                for (int64_t s = 0; s < n_used; ++s) {
                    const int64_t r = t * ne11 + (s % ne11);
                    memcpy(&ref[(t * n_used + s) * N], &raw_ref[r * N], size_t(N) * sizeof(float));
                }
            }
            char lbl[80];
            snprintf(lbl, sizeof(lbl), "r7_conc_dup_iq3_xxs_k1024_tiled_%s", ne11 == 1 ? "bcast" : "distinct");
            ok &= check_close(lbl, got, ref, 1e-4f, 1e-4f);
        }
        ggml_backend_buffer_free(wbuf);
        ggml_free(wctx);
    }

    return ok;
}

int main(int argc, char ** argv) {
#if defined(__linux__)
    // Enable the file-backed MoE RAM tier (>= moe_tier_slots_min=1088 * 576 KiB ~= 627 MiB) so 18c tests it.
    setenv("GGML_CUDA_MOE_TIER", "1024", 0);
#endif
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
    if (want("q8_cache_transient"))        ok &= test_q8_cache_transient_and_invalidate(cuda);
    if (want("mmvq_moe_down_sc"))          ok &= test_mmvq_moe_down_sc(cuda, cpu);
    if (want("exl3_dense_fusions"))        ok &= test_exl3_dense_fusions(cuda);
    if (want("exl3_moe_decode_fusions"))   ok &= test_exl3_moe_decode_fusions(cuda);
    if (want("neg_ids_and_scale_ids"))     ok &= test_neg_ids_and_scale_ids(cuda);
    if (want("mmid_sort_bounds_and_dups")) ok &= test_mmid_sort_bounds_and_dups(cuda);
    if (want("exl3_grouped_prefill"))      ok &= test_exl3_grouped_prefill(cuda, gpu_dev);
    if (want("loop_ctrl_split3"))          ok &= test_loop_ctrl_split3(cuda, cpu);
    if (want("prefill_short_conv"))        ok &= test_prefill_short_conv_parallel(cuda, cpu);
    if (want("exl3_capture_abort_retry"))  ok &= test_exl3_capture_abort_retry(gpu_dev);
    if (want("mmid_strided_tokens"))       ok &= test_mmid_strided_tokens(cuda);
    if (want("exl3_scale_views"))          ok &= test_exl3_scale_views(cuda, gpu_dev);
    if (want("exl3_host_route_offset"))    ok &= test_exl3_host_route_offset_view(cuda, cpu);
    if (want("exl3_fit_estimate"))         ok &= test_exl3_fit_estimate(gpu_dev);
    if (want("r5_regressions"))            ok &= test_r5_regressions(cuda, cpu, gpu_dev);
    if (want("r6_regressions"))            ok &= test_r6_regressions(cuda, cpu);
    if (want("r7_regressions"))            ok &= test_r7_regressions(cuda, cpu);

    ggml_backend_free(cpu);
    ggml_backend_free(cuda);

    if (ran == 0) {
        fprintf(stderr, "ERROR: unknown --case '%s'\n", only_case.c_str());
        return 1;
    }

    printf("%s\n", ok ? "ALL PASS" : "FAILED");
    return ok ? 0 : 1;
}
