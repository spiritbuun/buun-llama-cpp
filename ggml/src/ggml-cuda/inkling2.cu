#include "inkling2.cuh"
#include <atomic>
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 12000
#include <cooperative_groups.h>
#endif

// the fused kernels keep the operation order of the unfused graph where it is cheap to do so,
// __fmul_rn/__fadd_rn stop the compiler from contracting a separate MUL and ADD into one FMA

template <bool has_scale>
static __global__ void situ_f32(
        const float * gate, const float * up, const float * row_scale, float * dst,
        const int ne0, const int ne1, const int ne2, const int64_t nrows,
        const int64_t g_s1, const int64_t g_s2, const int64_t g_s3,
        const int64_t u_s1, const int64_t u_s2, const int64_t u_s3,
        const int64_t rs_s1, const int64_t rs_s2, const int64_t rs_s3,
        const float s0, const float b0, const float s1, const float b1,
        const float s2, const float b2, const float s3, const float b3) {
    ggml_cuda_pdl_lc();
    const int i0 = blockIdx.x*blockDim.x + threadIdx.x;

    ggml_cuda_pdl_sync();
    if (i0 >= ne0) {
        return;
    }

    for (int64_t row = blockIdx.y; row < nrows; row += gridDim.y) {
        const int64_t i1 = row % ne1;
        const int64_t i2 = (row / ne1) % ne2;
        const int64_t i3 = row / ((int64_t) ne1*ne2);

        float g = gate[i3*g_s3 + i2*g_s2 + i1*g_s1 + i0];
        float u = up  [i3*u_s3 + i2*u_s2 + i1*u_s1 + i0];
        if constexpr (has_scale) {
            const float rs = row_scale[i3*rs_s3 + i2*rs_s2 + i1*rs_s1];
            g = __fmul_rn(g, rs);
            u = __fmul_rn(u, rs);
        }

        const float act = s1*tanhf(s0*g + b0) + b1;
        const float sig = 1.0f/(1.0f + expf(-g));
        const float lin = s3*tanhf(s2*u + b2) + b3;

        dst[row*ne0 + i0] = __fmul_rn(__fmul_rn(act, sig), lin);
    }
}

template <bool has_scale>
static __global__ void situ_f32_vec4(
        const float4 * gate, const float4 * up,
        const float * row_scale, float4 * dst,
        const int n4, const int64_t nrows, const int64_t g_s1_4, const int64_t u_s1_4,
        const float s0, const float b0, const float s1, const float b1,
        const float s2, const float b2, const float s3, const float b3) {
    ggml_cuda_pdl_lc();
    const int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    ggml_cuda_pdl_sync();
    if (i4 >= n4) {
        return;
    }

    auto eval = [=] __device__ (float g, float u, float rs) -> float {
        if constexpr (has_scale) {
            g = __fmul_rn(g, rs);
            u = __fmul_rn(u, rs);
        }
        const float act = s1*tanhf(s0*g + b0) + b1;
        const float sig = 1.0f/(1.0f + expf(-g));
        const float lin = s3*tanhf(s2*u + b2) + b3;
        return __fmul_rn(__fmul_rn(act, sig), lin);
    };

    for (int64_t row = blockIdx.y; row < nrows; row += gridDim.y) {
        const float rs = has_scale ? row_scale[row] : 1.0f;
        const float4 gv = gate[row * g_s1_4 + i4];
        const float4 uv = up  [row * u_s1_4 + i4];
        dst[row * n4 + i4] = make_float4(
            eval(gv.x, uv.x, rs),
            eval(gv.y, uv.y, rs),
            eval(gv.z, uv.z, rs),
            eval(gv.w, uv.w, rs));
    }
}

void ggml_cuda_op_situ(ggml_backend_cuda_context & ctx, const ggml_tensor * gate, const ggml_tensor * up,
        const float * s, const float * b, ggml_tensor * dst, const ggml_tensor * row_scale) {
    GGML_ASSERT(gate->type == GGML_TYPE_F32 && up->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(gate->nb[0] == sizeof(float) && up->nb[0] == sizeof(float) && ggml_is_contiguous(dst));
    GGML_ASSERT(ggml_are_same_shape(gate, up) && ggml_are_same_shape(gate, dst));
    if (row_scale) {
        GGML_ASSERT(row_scale->type == GGML_TYPE_F32 && row_scale->ne[0] == 1 &&
                row_scale->ne[1] == gate->ne[1] && row_scale->ne[2] == gate->ne[2] && row_scale->ne[3] == gate->ne[3]);
    }

    const int64_t ne0   = gate->ne[0];
    const int64_t nrows = ggml_nrows(gate);

    const bool flat_2d =
        gate->nb[2] == gate->nb[1] * gate->ne[1] && gate->nb[3] == gate->nb[2] * gate->ne[2] &&
        up->nb[2]   == up->nb[1]   * up->ne[1]   && up->nb[3]   == up->nb[2]   * up->ne[2] &&
        (!row_scale || ggml_is_contiguous(row_scale));
    const bool vec4_ok = flat_2d && (ne0 % 4 == 0) &&
        ((uintptr_t(gate->data) | uintptr_t(up->data) | uintptr_t(dst->data)) & 15) == 0 &&
        (gate->nb[1] & 15) == 0 && (up->nb[1] & 15) == 0;

    if (vec4_ok) {
        const int64_t n4 = ne0 / 4;
        const int block_size = n4 <= 128 ? 128 : 256;
        const dim3 grid((n4 + block_size - 1) / block_size, std::min<int64_t>(nrows, 65535), 1);
        const ggml_cuda_kernel_launch_params params(grid, dim3(block_size, 1, 1), 0, ctx.stream());
        if (row_scale) {
            ggml_cuda_kernel_launch(situ_f32_vec4<true>, params,
                (const float4 *) gate->data, (const float4 *) up->data, (const float *) row_scale->data, (float4 *) dst->data,
                (int) n4, nrows, (int64_t)(gate->nb[1] / sizeof(float4)), (int64_t)(up->nb[1] / sizeof(float4)),
                s[0], b[0], s[1], b[1], s[2], b[2], s[3], b[3]);
        } else {
            ggml_cuda_kernel_launch(situ_f32_vec4<false>, params,
                (const float4 *) gate->data, (const float4 *) up->data, (const float *) nullptr, (float4 *) dst->data,
                (int) n4, nrows, (int64_t)(gate->nb[1] / sizeof(float4)), (int64_t)(up->nb[1] / sizeof(float4)),
                s[0], b[0], s[1], b[1], s[2], b[2], s[3], b[3]);
        }
        return;
    }

    const int  block_size = 256;
    const dim3 grid((ne0 + block_size - 1)/block_size, std::min<int64_t>(nrows, 65535), 1);
    const ggml_cuda_kernel_launch_params params(grid, dim3(block_size, 1, 1), 0, ctx.stream());
    const int64_t rs_s1 = row_scale ? (int64_t)(row_scale->nb[1] / sizeof(float)) : 0;
    const int64_t rs_s2 = row_scale ? (int64_t)(row_scale->nb[2] / sizeof(float)) : 0;
    const int64_t rs_s3 = row_scale ? (int64_t)(row_scale->nb[3] / sizeof(float)) : 0;
    if (row_scale) {
        ggml_cuda_kernel_launch(situ_f32<true>, params,
            (const float *) gate->data, (const float *) up->data, (const float *) row_scale->data, (float *) dst->data,
            (int) ne0, (int) gate->ne[1], (int) gate->ne[2], nrows,
            (int64_t) (gate->nb[1]/sizeof(float)), (int64_t) (gate->nb[2]/sizeof(float)), (int64_t) (gate->nb[3]/sizeof(float)),
            (int64_t) (up->nb[1]/sizeof(float)), (int64_t) (up->nb[2]/sizeof(float)), (int64_t) (up->nb[3]/sizeof(float)),
            rs_s1, rs_s2, rs_s3,
            s[0], b[0], s[1], b[1], s[2], b[2], s[3], b[3]);
    } else {
        ggml_cuda_kernel_launch(situ_f32<false>, params,
            (const float *) gate->data, (const float *) up->data, (const float *) nullptr, (float *) dst->data,
            (int) ne0, (int) gate->ne[1], (int) gate->ne[2], nrows,
            (int64_t) (gate->nb[1]/sizeof(float)), (int64_t) (gate->nb[2]/sizeof(float)), (int64_t) (gate->nb[3]/sizeof(float)),
            (int64_t) (up->nb[1]/sizeof(float)), (int64_t) (up->nb[2]/sizeof(float)), (int64_t) (up->nb[3]/sizeof(float)),
            rs_s1, rs_s2, rs_s3,
            s[0], b[0], s[1], b[1], s[2], b[2], s[3], b[3]);
    }
}

// one thread per (channel, run of tokens of one sequence). the last K columns of x stay in registers, right-aligned in
// M = GGML_CUDA_SHORT_CONV_MAX_K slots with zero weights in front, so K needs no template and the sums keep their order.
// a thread reads cur at a token before it writes dst there and never again, so dst may be cur itself when a thread has
// the whole sequence
template <bool has_dyn, bool has_res>
static __global__ void short_conv_f32(const ggml_cuda_short_conv_args a) {
    ggml_cuda_pdl_lc();
    constexpr int M = GGML_CUDA_SHORT_CONV_MAX_K;

    const int K  = a.K;
    const int K1 = K - 1;
    const int c  = blockIdx.x*blockDim.x + threadIdx.x;

    ggml_cuda_pdl_sync();
    if (c >= a.C) {
        return;
    }

    float w[M];
#pragma unroll
    for (int m = 0; m < M; ++m) {
        w[m] = m >= M - K ? a.w[c*K + m - (M - K)] : 0.0f;
    }

    const int n_runs = (a.Ts + a.run - 1)/a.run;
    for (int r = blockIdx.y; r < a.S*n_runs; r += gridDim.y) {
        const int s  = r / n_runs;
        const int t0 = (r - s*n_runs)*a.run;
        const int t1 = min(t0 + a.run, a.Ts);

        const float * pc = a.past + c*a.past_s1 + s*a.past_s2;
        const float * xc = a.cur + (int64_t) s*a.Ts*a.C + c;

        // x[M - K + k] is column ts + k of [past; cur^T]
        float x[M];
#pragma unroll
        for (int m = 0; m < M - 1; ++m) {
            const int j = t0 + m - (M - K);
            x[m] = j < 0 ? 0.0f : j < K1 ? pc[j] : xc[(int64_t) (j - K1)*a.C];
        }

        for (int ts = t0; ts < t1; ++ts) {
            const int64_t t = (int64_t) s*a.Ts + ts;

            x[M - 1] = xc[(int64_t) ts*a.C];

            float y = 0.0f;
#pragma unroll
            for (int m = 0; m < M; ++m) {
                y += x[m]*w[m];
            }

            if constexpr (has_dyn) {
                const float * d = a.dyn + t*a.dyn_s1 + (c / (a.C / a.n_heads))*K;
#pragma unroll
                for (int lag = 0; lag < M; ++lag) {
                    if (lag < K) {
                        y = __fadd_rn(y, __fmul_rn(x[M - 1 - lag], d[lag]));
                    }
                }
            }

            float o = a.scale*__fadd_rn(x[M - 1], y) + a.bias;
            if constexpr (has_res) {
                o = __fadd_rn(a.res[t*a.C + c], o);
            }
            a.dst[t*a.C + c] = o;

#pragma unroll
            for (int m = 0; m < M - 1; ++m) {
                x[m] = x[m + 1];
            }

            // x now holds the K - 1 columns that end at token ts: the conv state of slot Ts - 1 - ts, if it is kept
            if (ts >= a.Ts - a.kw) {
                float * st = a.state + (a.Ts - 1 - ts)*a.state_slot_s + c*a.state_ch_s + s*a.state_seq_s;
#pragma unroll
                for (int m = 0; m < M - 1; ++m) {
                    if (m >= M - K) {
                        st[m - (M - K)] = x[m];
                    }
                }
            }
        }
    }
}

// Vectorized static short_conv: 1 thread processes 4 adjacent channels (float4) over a run of `run` tokens.
// Specializing M = 4 (for K <= 4) halves register pressure and loop overhead; run = 16/8 cuts cur reads by ~3.4x.
template <int M, bool has_res>
static __global__ void short_conv_f32_vec4(const ggml_cuda_short_conv_args a) {
    const int K  = a.K;
    const int K1 = K - 1;
    const int n4 = a.C / 4;
    const int c4 = blockIdx.x * blockDim.x + threadIdx.x;

    ggml_cuda_pdl_sync();
    ggml_cuda_pdl_lc();
    if (c4 >= n4) {
        return;
    }
    const int c0 = c4 * 4;

    float4 w[M];
    if constexpr (M == 4) {
        if (K == 4 && ((uintptr_t) a.w & 15) == 0) {
            const float4 * w4 = reinterpret_cast<const float4 *>(a.w);
            const float4 r0 = w4[c0 + 0];
            const float4 r1 = w4[c0 + 1];
            const float4 r2 = w4[c0 + 2];
            const float4 r3 = w4[c0 + 3];
            w[0] = make_float4(r0.x, r1.x, r2.x, r3.x);
            w[1] = make_float4(r0.y, r1.y, r2.y, r3.y);
            w[2] = make_float4(r0.z, r1.z, r2.z, r3.z);
            w[3] = make_float4(r0.w, r1.w, r2.w, r3.w);
        } else {
#pragma unroll
            for (int m = 0; m < M; ++m) {
                if (m >= M - K) {
                    const int k = m - (M - K);
                    w[m] = make_float4(
                        a.w[(c0 + 0) * K + k],
                        a.w[(c0 + 1) * K + k],
                        a.w[(c0 + 2) * K + k],
                        a.w[(c0 + 3) * K + k]);
                } else {
                    w[m] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            }
        }
    } else {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            if (m >= M - K) {
                const int k = m - (M - K);
                w[m] = make_float4(
                    a.w[(c0 + 0) * K + k],
                    a.w[(c0 + 1) * K + k],
                    a.w[(c0 + 2) * K + k],
                    a.w[(c0 + 3) * K + k]);
            } else {
                w[m] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
    }

    const float4 * cur4 = reinterpret_cast<const float4 *>(a.cur);
    const float4 * res4 = has_res ? reinterpret_cast<const float4 *>(a.res) : nullptr;
    float4       * dst4 = reinterpret_cast<float4 *>(a.dst);

    const int n_runs = (a.Ts + a.run - 1) / a.run;
    for (int r = blockIdx.y; r < a.S * n_runs; r += gridDim.y) {
        const int s  = r / n_runs;
        const int t0 = (r - s * n_runs) * a.run;
        const int t1 = min(t0 + a.run, a.Ts);

        const float * pc0 = a.past + (c0 + 0) * a.past_s1 + s * a.past_s2;
        const float * pc1 = a.past + (c0 + 1) * a.past_s1 + s * a.past_s2;
        const float * pc2 = a.past + (c0 + 2) * a.past_s1 + s * a.past_s2;
        const float * pc3 = a.past + (c0 + 3) * a.past_s1 + s * a.past_s2;
        const float4 * xc4 = cur4 + (int64_t) s * a.Ts * n4 + c4;

        float4 x[M];
#pragma unroll
        for (int m = 0; m < M - 1; ++m) {
            const int j = t0 + m - (M - K);
            if (j < 0) {
                x[m] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            } else if (j < K1) {
                x[m] = make_float4(pc0[j], pc1[j], pc2[j], pc3[j]);
            } else {
                x[m] = xc4[(int64_t) (j - K1) * n4];
            }
        }

        for (int ts = t0; ts < t1; ++ts) {
            const int64_t t = (int64_t) s * a.Ts + ts;
            x[M - 1] = xc4[(int64_t) ts * n4];

            float4 y = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
            for (int m = 0; m < M; ++m) {
                y.x += x[m].x * w[m].x;
                y.y += x[m].y * w[m].y;
                y.z += x[m].z * w[m].z;
                y.w += x[m].w * w[m].w;
            }

            float4 o = make_float4(
                a.scale * __fadd_rn(x[M - 1].x, y.x) + a.bias,
                a.scale * __fadd_rn(x[M - 1].y, y.y) + a.bias,
                a.scale * __fadd_rn(x[M - 1].z, y.z) + a.bias,
                a.scale * __fadd_rn(x[M - 1].w, y.w) + a.bias);
            if constexpr (has_res) {
                const float4 rv = res4[t * n4 + c4];
                o.x = __fadd_rn(rv.x, o.x);
                o.y = __fadd_rn(rv.y, o.y);
                o.z = __fadd_rn(rv.z, o.z);
                o.w = __fadd_rn(rv.w, o.w);
            }
            dst4[t * n4 + c4] = o;

#pragma unroll
            for (int m = 0; m < M - 1; ++m) {
                x[m] = x[m + 1];
            }

            if (ts >= a.Ts - a.kw) {
                const int64_t base_st = (a.Ts - 1 - ts) * a.state_slot_s + s * a.state_seq_s;
                float * st0 = a.state + base_st + (c0 + 0) * a.state_ch_s;
                float * st1 = a.state + base_st + (c0 + 1) * a.state_ch_s;
                float * st2 = a.state + base_st + (c0 + 2) * a.state_ch_s;
                float * st3 = a.state + base_st + (c0 + 3) * a.state_ch_s;
#pragma unroll
                for (int m = 0; m < M - 1; ++m) {
                    if (m >= M - K) {
                        const int slot = m - (M - K);
                        st0[slot] = x[m].x;
                        st1[slot] = x[m].y;
                        st2[slot] = x[m].z;
                        st3[slot] = x[m].w;
                    }
                }
            }
        }
    }
}

void ggml_cuda_op_short_conv(ggml_backend_cuda_context & ctx, const ggml_cuda_short_conv_args & a_in) {
    GGML_ASSERT(a_in.K >= 2 && a_in.K <= GGML_CUDA_SHORT_CONV_MAX_K);

    ggml_cuda_short_conv_args a = a_in;
    // When caller chose run == 1 (out-of-place prefill), batch 8-16 sequential tokens per CTA so each
    // token in `cur` is loaded once from VRAM instead of K=4 times.
    // For small multi-token batches (2 <= Ts <= 8, e.g. speculative verify) out-of-place, parallelize
    // across Ts (run = 1) with 64-thread CTAs so wide GPUs run ~72 CTAs concurrently instead of 5.
    if (a.run == 1 && a.Ts >= 16 && a.dst != a.cur) {
        a.run = a.Ts >= 1024 ? 16 : 8;
    } else if (a.Ts >= 2 && a.Ts <= 8 && a.dst != a.cur) {
        a.run = 1;
    }

    const bool vec4_ok = !a.dyn && (a.C % 4 == 0) &&
        ((uintptr_t(a.cur) | uintptr_t(a.dst) | (a.res ? uintptr_t(a.res) : 0)) & 15) == 0;
    if (vec4_ok) {
        const int n4 = a.C / 4;
        const int block_size = (a.Ts >= 2 && a.Ts <= 8) ? (a.run == 1 ? 64 : 32) : 128;
        const int n_runs = (a.Ts + a.run - 1) / a.run;
        const dim3 grid((n4 + block_size - 1) / block_size, std::min(a.S * n_runs, 65535), 1);
        const ggml_cuda_kernel_launch_params params(grid, dim3(block_size, 1, 1), 0, ctx.stream());
        if (a.K <= 4) {
            if (a.res) {
                ggml_cuda_kernel_launch(short_conv_f32_vec4<4, true>, params, a);
            } else {
                ggml_cuda_kernel_launch(short_conv_f32_vec4<4, false>, params, a);
            }
        } else {
            if (a.res) {
                ggml_cuda_kernel_launch(short_conv_f32_vec4<GGML_CUDA_SHORT_CONV_MAX_K, true>, params, a);
            } else {
                ggml_cuda_kernel_launch(short_conv_f32_vec4<GGML_CUDA_SHORT_CONV_MAX_K, false>, params, a);
            }
        }
        return;
    }

    const int  block_size = 128;
    const int  n_runs     = (a.Ts + a.run - 1)/a.run;
    const dim3 grid((a.C + block_size - 1)/block_size, std::min(a.S*n_runs, 65535), 1);

    const ggml_cuda_kernel_launch_params params(grid, dim3(block_size, 1, 1), 0, ctx.stream());
    if (a.dyn) {
        if (a.res) {
            ggml_cuda_kernel_launch(short_conv_f32<true, true>, params, a);
        } else {
            ggml_cuda_kernel_launch(short_conv_f32<true, false>, params, a);
        }
    } else {
        if (a.res) {
            ggml_cuda_kernel_launch(short_conv_f32<false, true>, params, a);
        } else {
            ggml_cuda_kernel_launch(short_conv_f32<false, false>, params, a);
        }
    }
}

template <typename kv_t>
static __device__ __forceinline__ kv_t inkling2_f32_to_kv(float v) {
    if constexpr (std::is_same_v<kv_t, half>) {
        return __float2half(v);
    } else if constexpr (std::is_same_v<kv_t, nv_bfloat16>) {
        return __float2bfloat16(v);
    } else {
        return v;
    }
}

// Fused K/V short_conv + per-head l2_clip (K) or rms_norm (V) + direct KV-cache SET_ROWS write.
// One block of 128 threads per (KV head, token run, sequence); parallelizes across Ts for prefill
// while keeping the K-tap conv window in registers.
template <bool has_dyn, bool is_v, typename kv_t, typename idx_t>
static __global__ void short_conv_kv_f32_d128(const ggml_cuda_short_conv_kv_args a) {
    ggml_cuda_pdl_lc();
    constexpr int M  = GGML_CUDA_SHORT_CONV_MAX_K;
    constexpr int D  = 128;
    constexpr int NW = D / WARP_SIZE;

    const int d    = threadIdx.x;
    const int lane = d % WARP_SIZE;
    const int warp = d / WARP_SIZE;
    const int h    = blockIdx.x;
    const int s    = blockIdx.z;
    const int c    = h * D + d;
    const int K    = a.sc.K;
    const int run  = a.sc.run > 0 ? a.sc.run : a.sc.Ts;
    const int n_runs = (a.sc.Ts + run - 1) / run;

    __shared__ float s_ss[NW];

    ggml_cuda_pdl_sync();

    float w[M];
#pragma unroll
    for (int m = 0; m < M; ++m) {
        w[m] = m >= M - K ? a.sc.w[c * K + m - (M - K)] : 0.0f;
    }

    const float * pc = a.sc.past + c * a.sc.past_s1 + s * a.sc.past_s2;
    const float * xc = a.sc.cur + (int64_t) s * a.sc.Ts * a.sc.C + c;
    const idx_t * idx_p = reinterpret_cast<const idx_t *>(a.idxs);
    kv_t        * kv_p  = reinterpret_cast<kv_t *>(a.kv_dst);

    for (int r = blockIdx.y; r < n_runs; r += gridDim.y) {
        const int t0 = r * run;
        const int t1 = min(t0 + run, a.sc.Ts);

        float x[M];
#pragma unroll
        for (int m = 0; m < M - 1; ++m) {
            const int j = m - (M - K);
            if (j < 0) {
                x[m] = 0.0f;
            } else {
                const int t_prev = t0 - (K - 1 - j);
                x[m] = t_prev < 0 ? pc[j + t0] : xc[(int64_t) t_prev * a.sc.C];
            }
        }

        for (int ts = t0; ts < t1; ++ts) {
            const int64_t t = (int64_t) s * a.sc.Ts + ts;
            x[M - 1] = xc[(int64_t) ts * a.sc.C];

            float y = 0.0f;
#pragma unroll
            for (int m = 0; m < M; ++m) {
                y += x[m] * w[m];
            }

            if constexpr (has_dyn) {
                const float * dp = a.sc.dyn + t * a.sc.dyn_s1 + (c / (a.sc.C / a.sc.n_heads)) * K;
#pragma unroll
                for (int lag = 0; lag < M; ++lag) {
                    if (lag < K) {
                        y = __fadd_rn(y, __fmul_rn(x[M - 1 - lag], dp[lag]));
                    }
                }
            }

            const float o = a.sc.scale * __fadd_rn(x[M - 1], y) + a.sc.bias;

#pragma unroll
            for (int m = 0; m < M - 1; ++m) {
                x[m] = x[m + 1];
            }
            if (ts >= a.sc.Ts - a.sc.kw) {
                float * st = a.sc.state + (a.sc.Ts - 1 - ts) * a.sc.state_slot_s + c * a.sc.state_ch_s + s * a.sc.state_seq_s;
#pragma unroll
                for (int m = 0; m < M - 1; ++m) {
                    if (m >= M - K) {
                        st[m - (M - K)] = x[m];
                    }
                }
            }

            float ss = warp_reduce_sum(o * o);
            if (lane == 0) {
                s_ss[warp] = ss;
            }
            __syncthreads();
            float total_ss = 0.0f;
#pragma unroll
            for (int wi = 0; wi < NW; ++wi) {
                total_ss += s_ss[wi];
            }
            if (t1 - t0 > 1) {
                __syncthreads();
            }

            float out;
            if constexpr (is_v) {
                out = o * rsqrtf(total_ss * (1.0f / 128.0f) + a.norm_eps);
            } else {
                const float l2 = rsqrtf(fmaxf(total_ss, a.norm_eps * a.norm_eps));
                out = a.clip_scale * (l2 * o) + a.clip_bias;
            }

            const int64_t dst_row = (int64_t) idx_p[t * a.idx_s0];
            if (dst_row >= 0) {
                kv_p[dst_row * a.kv_s1 + c] = inkling2_f32_to_kv<kv_t>(out);
            }
        }
    }
}

template <bool has_dyn, bool is_v, typename kv_t>
static void launch_short_conv_kv_idx(const ggml_cuda_short_conv_kv_args & a, const ggml_cuda_kernel_launch_params & params) {
    if (a.idx_is_i64) {
        ggml_cuda_kernel_launch(short_conv_kv_f32_d128<has_dyn, is_v, kv_t, int64_t>, params, a);
    } else {
        ggml_cuda_kernel_launch(short_conv_kv_f32_d128<has_dyn, is_v, kv_t, int32_t>, params, a);
    }
}

template <bool has_dyn, bool is_v>
static void launch_short_conv_kv_type(const ggml_cuda_short_conv_kv_args & a, const ggml_cuda_kernel_launch_params & params) {
    switch (a.kv_type) {
        case GGML_TYPE_F16:  launch_short_conv_kv_idx<has_dyn, is_v, half>(a, params); break;
        case GGML_TYPE_BF16: launch_short_conv_kv_idx<has_dyn, is_v, nv_bfloat16>(a, params); break;
        case GGML_TYPE_F32:  launch_short_conv_kv_idx<has_dyn, is_v, float>(a, params); break;
        default: GGML_ABORT("unsupported kv_type in ggml_cuda_op_short_conv_kv");
    }
}

void ggml_cuda_op_short_conv_kv(ggml_backend_cuda_context & ctx, const ggml_cuda_short_conv_kv_args & a_in) {
    GGML_ASSERT(a_in.sc.K >= 2 && a_in.sc.K <= GGML_CUDA_SHORT_CONV_MAX_K);
    GGML_ASSERT(a_in.head_dim == 128 && a_in.sc.C == a_in.head_dim * a_in.n_kv_heads);

    ggml_cuda_short_conv_kv_args a = a_in;
    // Parallelize across Ts: for small batches (Ts <= 8, e.g. speculative verify), run=1 launches
    // n_kv_heads * Ts CTAs concurrently (zero sequential token loop); for prefill, chunk by 8 tokens.
    const int run = a.sc.Ts <= 8 ? 1 : 8;
    a.sc.run = run;
    const int n_runs = (a.sc.Ts + run - 1) / run;
    const dim3 grid((unsigned) a.n_kv_heads, (unsigned) std::min(n_runs, 65535), (unsigned) a.sc.S);
    const ggml_cuda_kernel_launch_params params(grid, dim3(128, 1, 1), 0, ctx.stream());
    if (a.sc.dyn) {
        if (a.is_v) {
            launch_short_conv_kv_type<true, true>(a, params);
        } else {
            launch_short_conv_kv_type<true, false>(a, params);
        }
    } else {
        if (a.is_v) {
            launch_short_conv_kv_type<false, true>(a, params);
        } else {
            launch_short_conv_kv_type<false, false>(a, params);
        }
    }
}

// Fused MoE weighted expert reduction + static short_conv + optional residual add.
// Parallelizes across Ts in chunks of a.sc.run tokens during prefill (past/state disjoint when Ts > 1),
// preserving exact __fmul_rn/__fadd_rn boundaries of moe_weighted_reduction_f32 and short_conv_f32.
template <bool has_scale_table, bool has_scale_flat, bool has_res>
static __global__ void moe_reduce_short_conv_f32(const ggml_cuda_moe_reduce_short_conv_args a) {
    ggml_cuda_pdl_lc();
    constexpr int M = GGML_CUDA_SHORT_CONV_MAX_K;

    const int K      = a.sc.K;
    const int c      = blockIdx.x * blockDim.x + threadIdx.x;
    const int run    = a.sc.run > 0 ? a.sc.run : a.sc.Ts;
    const int n_runs = (a.sc.Ts + run - 1) / run;

    ggml_cuda_pdl_sync();
    if (c >= a.sc.C) {
        return;
    }

    float w[M];
#pragma unroll
    for (int m = 0; m < M; ++m) {
        w[m] = m >= M - K ? a.sc.w[c * K + m - (M - K)] : 0.0f;
    }

    const float * pc = a.sc.past + c * a.sc.past_s1;
    const int n_used = a.n_expert_used;
    const int64_t C  = a.sc.C;

    auto reduce_tok = [&](int ts) -> float {
        const uint64_t first_row = (uint64_t) ts * n_used;
        float sc0 = 1.0f;
        if constexpr (has_scale_table) {
            const int32_t sid0 = a.ids[ts * a.ids_s1];
            sc0 = sid0 >= 0 ? a.scale_table[sid0] : 0.0f;
        } else if constexpr (has_scale_flat) {
            sc0 = a.expert_scale[first_row];
        }
        float cur_val = __fmul_rn(__fmul_rn(a.experts[first_row * C + c], sc0), a.weights[first_row]);
        for (int e = 1; e < n_used; ++e) {
            const uint64_t row = first_row + e;
            float sce = 1.0f;
            if constexpr (has_scale_table) {
                const int32_t side = a.ids[ts * a.ids_s1 + e];
                sce = side >= 0 ? a.scale_table[side] : 0.0f;
            } else if constexpr (has_scale_flat) {
                sce = a.expert_scale[row];
            }
            cur_val = __fadd_rn(cur_val, __fmul_rn(__fmul_rn(a.experts[row * C + c], sce), a.weights[row]));
        }
        return cur_val;
    };

    for (int r = blockIdx.y; r < n_runs; r += gridDim.y) {
        const int t0 = r * run;
        const int t1 = min(t0 + run, a.sc.Ts);

        float x[M];
#pragma unroll
        for (int m = 0; m < M - 1; ++m) {
            const int j = m - (M - K);
            if (j < 0) {
                x[m] = 0.0f;
            } else {
                const int t_prev = t0 - (K - 1 - j);
                x[m] = t_prev < 0 ? pc[j + t0] : reduce_tok(t_prev);
            }
        }

        for (int ts = t0; ts < t1; ++ts) {
            x[M - 1] = reduce_tok(ts);

            float y = 0.0f;
#pragma unroll
            for (int m = 0; m < M; ++m) {
                y += x[m] * w[m];
            }

            float o = a.sc.scale * __fadd_rn(x[M - 1], y) + a.sc.bias;
            if constexpr (has_res) {
                o = __fadd_rn(a.sc.res[(int64_t) ts * C + c], o);
            }
            a.sc.dst[(int64_t) ts * C + c] = o;

#pragma unroll
            for (int m = 0; m < M - 1; ++m) {
                x[m] = x[m + 1];
            }

            if (ts >= a.sc.Ts - a.sc.kw) {
                float * st = a.sc.state + (a.sc.Ts - 1 - ts) * a.sc.state_slot_s + c * a.sc.state_ch_s;
#pragma unroll
                for (int m = 0; m < M - 1; ++m) {
                    if (m >= M - K) {
                        st[m - (M - K)] = x[m];
                    }
                }
            }
        }
    }
}

void ggml_cuda_op_moe_reduce_short_conv(ggml_backend_cuda_context & ctx, const ggml_cuda_moe_reduce_short_conv_args & a_in) {
    GGML_ASSERT(a_in.sc.K >= 2 && a_in.sc.K <= GGML_CUDA_SHORT_CONV_MAX_K);
    GGML_ASSERT(a_in.sc.S == 1 && a_in.sc.dyn == nullptr && a_in.n_expert_used >= 2);

    ggml_cuda_moe_reduce_short_conv_args a = a_in;
    const int run = a.sc.Ts <= 8 ? a.sc.Ts : 16;
    a.sc.run = run;
    const int n_runs = (a.sc.Ts + run - 1) / run;

    const int block_size = a.sc.Ts <= 8 ? 32 : 128;
    const dim3 grid((unsigned) ((a.sc.C + block_size - 1) / block_size), (unsigned) std::min(n_runs, 65535), 1);
    const ggml_cuda_kernel_launch_params params(grid, dim3(block_size, 1, 1), 0, ctx.stream());
    const bool has_res = a.sc.res != nullptr;
    if (a.scale_table != nullptr) {
        if (has_res) {
            ggml_cuda_kernel_launch(moe_reduce_short_conv_f32<true, false, true>, params, a);
        } else {
            ggml_cuda_kernel_launch(moe_reduce_short_conv_f32<true, false, false>, params, a);
        }
    } else if (a.expert_scale != nullptr) {
        if (has_res) {
            ggml_cuda_kernel_launch(moe_reduce_short_conv_f32<false, true, true>, params, a);
        } else {
            ggml_cuda_kernel_launch(moe_reduce_short_conv_f32<false, true, false>, params, a);
        }
    } else {
        if (has_res) {
            ggml_cuda_kernel_launch(moe_reduce_short_conv_f32<false, false, true>, params, a);
        } else {
            ggml_cuda_kernel_launch(moe_reduce_short_conv_f32<false, false, false>, params, a);
        }
    }
}

struct depth_mix_post_ptrs {
    float       * dst[4];
    const float * w[4];
};

// Multi-query (Q in {3, 4}) vectorized depth_mix for prefill (T > 1):
// One CTA per token reads `stack` and `cur` ONCE for all Q queries instead of Q separate times,
// and optionally writes directly to Q separate contiguous [n, T] outputs (with or without post-RMSNorm).
template <int block_size, int Q_FIXED, int MAX_B, int REG_ITERS, bool HAS_POST_NORM, bool DST_SPLIT>
static __global__ void depth_mix_f32_multi_q_vec4(
        const float * stack, const float * cur, const float * query,
        float * dst, const int n4, const int B,
        const int64_t stack_s1_4, const int64_t stack_s2_4, const int64_t cur_s1_4, const int64_t query_s1_4,
        const bool norm_cur, const float eps, const float scale,
        const depth_mix_post_ptrs post, const float post_eps) {
    ggml_cuda_pdl_lc();
    constexpr int NW = block_size / WARP_SIZE;

    const int t    = blockIdx.y;
    const int tid  = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int warp = tid / WARP_SIZE;

    const float4 * qv = reinterpret_cast<const float4 *>(query);
    const float4 * st = reinterpret_cast<const float4 *>(stack) + (int64_t) t * stack_s2_4;
    const float4 * xc = reinterpret_cast<const float4 *>(cur)   + (int64_t) t * cur_s1_4;

    float dot[Q_FIXED][MAX_B + 1];
#pragma unroll
    for (int q = 0; q < Q_FIXED; ++q) {
#pragma unroll
        for (int r = 0; r < MAX_B + 1; ++r) {
            dot[q][r] = 0.0f;
        }
    }
    float ss_cur = 0.0f;

    float4 c_xc[REG_ITERS > 0 ? REG_ITERS : 1];
    float4 c_st[REG_ITERS > 0 ? REG_ITERS : 1][REG_ITERS > 0 ? MAX_B : 1];

    ggml_cuda_pdl_sync();

    if constexpr (REG_ITERS > 0) {
#pragma unroll
        for (int it = 0; it < REG_ITERS; ++it) {
            const int i4 = tid + it * block_size;
            if (i4 < n4) {
                float4 qi[Q_FIXED];
#pragma unroll
                for (int q = 0; q < Q_FIXED; ++q) {
                    qi[q] = qv[(int64_t) q * query_s1_4 + i4];
                }
                const float4 xi = xc[i4];
                c_xc[it] = xi;
                ss_cur += xi.x * xi.x + xi.y * xi.y + xi.z * xi.z + xi.w * xi.w;
#pragma unroll
                for (int q = 0; q < Q_FIXED; ++q) {
                    dot[q][MAX_B] += xi.x * qi[q].x + xi.y * qi[q].y + xi.z * qi[q].z + xi.w * qi[q].w;
                }
#pragma unroll
                for (int r = 0; r < MAX_B; ++r) {
                    if (r < B) {
                        const float4 si = st[(int64_t) r * stack_s1_4 + i4];
                        c_st[it][r] = si;
#pragma unroll
                        for (int q = 0; q < Q_FIXED; ++q) {
                            dot[q][r] += si.x * qi[q].x + si.y * qi[q].y + si.z * qi[q].z + si.w * qi[q].w;
                        }
                    }
                }
            }
        }
    } else {
        for (int i4 = tid; i4 < n4; i4 += block_size) {
            float4 qi[Q_FIXED];
#pragma unroll
            for (int q = 0; q < Q_FIXED; ++q) {
                qi[q] = qv[(int64_t) q * query_s1_4 + i4];
            }
            const float4 xi = xc[i4];
            ss_cur += xi.x * xi.x + xi.y * xi.y + xi.z * xi.z + xi.w * xi.w;
#pragma unroll
            for (int q = 0; q < Q_FIXED; ++q) {
                dot[q][MAX_B] += xi.x * qi[q].x + xi.y * qi[q].y + xi.z * qi[q].z + xi.w * qi[q].w;
            }
#pragma unroll
            for (int r = 0; r < MAX_B; ++r) {
                if (r < B) {
                    const float4 si = st[(int64_t) r * stack_s1_4 + i4];
#pragma unroll
                    for (int q = 0; q < Q_FIXED; ++q) {
                        dot[q][r] += si.x * qi[q].x + si.y * qi[q].y + si.z * qi[q].z + si.w * qi[q].w;
                    }
                }
            }
        }
    }

    __shared__ float s_ss[NW];
    __shared__ float s_acc[NW][Q_FIXED][MAX_B + 1];
    __shared__ float s_post[HAS_POST_NORM ? NW : 1][HAS_POST_NORM ? Q_FIXED : 1];

    ss_cur = warp_reduce_sum(ss_cur);
    if (lane == 0) {
        s_ss[warp] = ss_cur;
    }
#pragma unroll
    for (int q = 0; q < Q_FIXED; ++q) {
#pragma unroll
        for (int r = 0; r < MAX_B + 1; ++r) {
            if (r < B || r == MAX_B) {
                float v = warp_reduce_sum(dot[q][r]);
                if (lane == 0) {
                    s_acc[warp][q][r] = v;
                }
            }
        }
    }
    __syncthreads();

    float tot_ss = 0.0f;
#pragma unroll
    for (int w = 0; w < NW; ++w) {
        tot_ss += s_ss[w];
    }
    const int n = n4 * 4;
    const float sc = norm_cur ? rsqrtf(tot_ss / n + eps) : 1.0f;

    float p_cur[Q_FIXED];
#pragma unroll
    for (int q = 0; q < Q_FIXED; ++q) {
        float d_cur = 0.0f;
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            d_cur += s_acc[w][q][MAX_B];
        }
        float mx = scale * (sc * d_cur);
#pragma unroll
        for (int r = 0; r < MAX_B; ++r) {
            if (r < B) {
                float dr = 0.0f;
#pragma unroll
                for (int w = 0; w < NW; ++w) {
                    dr += s_acc[w][q][r];
                }
                dot[q][r] = scale * dr;
                mx = fmaxf(mx, dot[q][r]);
            }
        }
        float pc = expf(scale * (sc * d_cur) - mx);
        float sum = pc;
#pragma unroll
        for (int r = 0; r < MAX_B; ++r) {
            if (r < B) {
                dot[q][r] = expf(dot[q][r] - mx);
                sum += dot[q][r];
            }
        }
        const float inv = 1.0f / sum;
#pragma unroll
        for (int r = 0; r < MAX_B; ++r) {
            dot[q][r] *= inv;
        }
        p_cur[q] = pc * inv * sc;
    }

    float4 * yd[Q_FIXED];
#pragma unroll
    for (int q = 0; q < Q_FIXED; ++q) {
        if constexpr (HAS_POST_NORM || DST_SPLIT) {
            yd[q] = reinterpret_cast<float4 *>(post.dst[q]) + (int64_t) t * n4;
        } else {
            yd[q] = reinterpret_cast<float4 *>(dst) + ((int64_t) t * Q_FIXED + q) * n4;
        }
    }

    if constexpr (REG_ITERS > 0) {
        float4 o_cache[HAS_POST_NORM ? Q_FIXED : 1][HAS_POST_NORM ? REG_ITERS : 1];
        float ss_out[HAS_POST_NORM ? Q_FIXED : 1];
        if constexpr (HAS_POST_NORM) {
#pragma unroll
            for (int q = 0; q < Q_FIXED; ++q) {
                ss_out[q] = 0.0f;
            }
        }
#pragma unroll
        for (int it = 0; it < REG_ITERS; ++it) {
            const int i4 = tid + it * block_size;
            if (i4 < n4) {
                const float4 xi = c_xc[it];
#pragma unroll
                for (int q = 0; q < Q_FIXED; ++q) {
                    float4 o = make_float4(p_cur[q] * xi.x, p_cur[q] * xi.y, p_cur[q] * xi.z, p_cur[q] * xi.w);
#pragma unroll
                    for (int r = 0; r < MAX_B; ++r) {
                        if (r < B) {
                            const float wr = dot[q][r];
                            o.x += wr * c_st[it][r].x;
                            o.y += wr * c_st[it][r].y;
                            o.z += wr * c_st[it][r].z;
                            o.w += wr * c_st[it][r].w;
                        }
                    }
                    if constexpr (HAS_POST_NORM) {
                        o_cache[q][it] = o;
                        ss_out[q] += o.x * o.x + o.y * o.y + o.z * o.z + o.w * o.w;
                    } else {
                        yd[q][i4] = o;
                    }
                }
            }
        }
        if constexpr (HAS_POST_NORM) {
#pragma unroll
            for (int q = 0; q < Q_FIXED; ++q) {
                float v = warp_reduce_sum(ss_out[q]);
                if (lane == 0) {
                    s_post[warp][q] = v;
                }
            }
            __syncthreads();
#pragma unroll
            for (int q = 0; q < Q_FIXED; ++q) {
                float tot = 0.0f;
#pragma unroll
                for (int w = 0; w < NW; ++w) {
                    tot += s_post[w][q];
                }
                const float inv_rms = rsqrtf(tot / n + post_eps);
                const float4 * pw4 = reinterpret_cast<const float4 *>(post.w[q]);
#pragma unroll
                for (int it = 0; it < REG_ITERS; ++it) {
                    const int i4 = tid + it * block_size;
                    if (i4 < n4) {
                        const float4 wi = pw4[i4];
                        const float4 o  = o_cache[q][it];
                        yd[q][i4] = make_float4(
                            (o.x * inv_rms) * wi.x,
                            (o.y * inv_rms) * wi.y,
                            (o.z * inv_rms) * wi.z,
                            (o.w * inv_rms) * wi.w);
                    }
                }
            }
        }
    } else {
        float ss_out[HAS_POST_NORM ? Q_FIXED : 1];
        if constexpr (HAS_POST_NORM) {
#pragma unroll
            for (int q = 0; q < Q_FIXED; ++q) {
                ss_out[q] = 0.0f;
            }
        }
        for (int i4 = tid; i4 < n4; i4 += block_size) {
            const float4 xi = xc[i4];
            float4 o[Q_FIXED];
#pragma unroll
            for (int q = 0; q < Q_FIXED; ++q) {
                o[q] = make_float4(p_cur[q] * xi.x, p_cur[q] * xi.y, p_cur[q] * xi.z, p_cur[q] * xi.w);
            }
#pragma unroll
            for (int r = 0; r < MAX_B; ++r) {
                if (r < B) {
                    const float4 si = st[(int64_t) r * stack_s1_4 + i4];
#pragma unroll
                    for (int q = 0; q < Q_FIXED; ++q) {
                        const float wr = dot[q][r];
                        o[q].x += wr * si.x;
                        o[q].y += wr * si.y;
                        o[q].z += wr * si.z;
                        o[q].w += wr * si.w;
                    }
                }
            }
#pragma unroll
            for (int q = 0; q < Q_FIXED; ++q) {
                if constexpr (HAS_POST_NORM) {
                    ss_out[q] += o[q].x * o[q].x + o[q].y * o[q].y + o[q].z * o[q].z + o[q].w * o[q].w;
                }
                yd[q][i4] = o[q];
            }
        }
        if constexpr (HAS_POST_NORM) {
#pragma unroll
            for (int q = 0; q < Q_FIXED; ++q) {
                float v = warp_reduce_sum(ss_out[q]);
                if (lane == 0) {
                    s_post[warp][q] = v;
                }
            }
            __syncthreads();
#pragma unroll
            for (int q = 0; q < Q_FIXED; ++q) {
                float tot = 0.0f;
#pragma unroll
                for (int w = 0; w < NW; ++w) {
                    tot += s_post[w][q];
                }
                const float inv_rms = rsqrtf(tot / n + post_eps);
                const float4 * pw4 = reinterpret_cast<const float4 *>(post.w[q]);
                for (int i4 = tid; i4 < n4; i4 += block_size) {
                    const float4 wi = pw4[i4];
                    const float4 o  = yd[q][i4];
                    yd[q][i4] = make_float4(
                        (o.x * inv_rms) * wi.x,
                        (o.y * inv_rms) * wi.y,
                        (o.z * inv_rms) * wi.z,
                        (o.w * inv_rms) * wi.w);
                }
            }
        }
    }
}

// Fast vectorized depth_mix for 16-byte aligned float4 rows with contiguous [n, Q, T] output.
// Specializes on MAX_B and REG_ITERS (0 = streaming, >0 = register-cached Pass 2 with zero reloads).
// When HAS_POST_NORM is true (Q == 1 or Q == 3), fuses trailing rms_norm(out[q], post_eps) * post.w[q] directly in registers.
template <int block_size, int MAX_B, int REG_ITERS, bool HAS_POST_NORM>
static __global__ void depth_mix_f32_vec4(
        const float * stack, const float * cur, const float * query,
        float * dst, const int n4, const int B, const int Q,
        const int64_t stack_s1_4, const int64_t stack_s2_4, const int64_t cur_s1_4, const int64_t query_s1_4,
        const bool norm_cur, const float eps, const float scale,
        const depth_mix_post_ptrs post, const float post_eps) {
    ggml_cuda_pdl_lc();
    constexpr int NW = block_size / WARP_SIZE;

    const int q    = blockIdx.x;
    const int t    = blockIdx.y;
    const int tid  = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int warp = tid / WARP_SIZE;

    const float4 * qv = reinterpret_cast<const float4 *>(query) + q * query_s1_4;
    const float4 * st = reinterpret_cast<const float4 *>(stack) + t * stack_s2_4;
    const float4 * xc = reinterpret_cast<const float4 *>(cur)   + t * cur_s1_4;
    float4       * yd = (HAS_POST_NORM || post.dst[0] != nullptr)
        ? (reinterpret_cast<float4 *>(post.dst[q]) + (int64_t) t * n4)
        : (reinterpret_cast<float4 *>(dst)         + ((int64_t) t * Q + q) * n4);

    float acc[MAX_B + 2];
#pragma unroll
    for (int r = 0; r < MAX_B + 2; ++r) {
        acc[r] = 0.0f;
    }

    float4 c_xc[REG_ITERS > 0 ? REG_ITERS : 1];
    float4 c_st[REG_ITERS > 0 ? REG_ITERS : 1][REG_ITERS > 0 ? MAX_B : 1];

    ggml_cuda_pdl_sync();

    if constexpr (REG_ITERS > 0) {
#pragma unroll
        for (int it = 0; it < REG_ITERS; ++it) {
            const int i4 = tid + it * block_size;
            if (i4 < n4) {
                const float4 qi = qv[i4];
                const float4 xi = xc[i4];
                c_xc[it] = xi;
                acc[MAX_B]     += xi.x * qi.x + xi.y * qi.y + xi.z * qi.z + xi.w * qi.w;
                acc[MAX_B + 1] += xi.x * xi.x + xi.y * xi.y + xi.z * xi.z + xi.w * xi.w;
#pragma unroll
                for (int r = 0; r < MAX_B; ++r) {
                    if (r < B) {
                        const float4 si = st[r * stack_s1_4 + i4];
                        c_st[it][r] = si;
                        acc[r] += si.x * qi.x + si.y * qi.y + si.z * qi.z + si.w * qi.w;
                    }
                }
            }
        }
    } else {
        for (int i4 = tid; i4 < n4; i4 += block_size) {
            const float4 qi = qv[i4];
            const float4 xi = xc[i4];
            acc[MAX_B]     += xi.x * qi.x + xi.y * qi.y + xi.z * qi.z + xi.w * qi.w;
            acc[MAX_B + 1] += xi.x * xi.x + xi.y * xi.y + xi.z * xi.z + xi.w * xi.w;
#pragma unroll
            for (int r = 0; r < MAX_B; ++r) {
                if (r < B) {
                    const float4 si = st[r * stack_s1_4 + i4];
                    acc[r] += si.x * qi.x + si.y * qi.y + si.z * qi.z + si.w * qi.w;
                }
            }
        }
    }

    __shared__ float s_acc[NW][MAX_B + 2];
    __shared__ float s_post[HAS_POST_NORM ? NW : 1];
#pragma unroll
    for (int r = 0; r < MAX_B + 2; ++r) {
        if (r < B || r >= MAX_B) {
            acc[r] = warp_reduce_sum(acc[r]);
            if (lane == 0) {
                s_acc[warp][r] = acc[r];
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int r = 0; r < MAX_B + 2; ++r) {
        if (r < B || r >= MAX_B) {
            float v = 0.0f;
#pragma unroll
            for (int w = 0; w < NW; ++w) {
                v += s_acc[w][r];
            }
            acc[r] = v;
        }
    }

    const int n = n4 * 4;
    const float sc = norm_cur ? rsqrtf(acc[MAX_B + 1] / n + eps) : 1.0f;

    float mx = scale * (sc * acc[MAX_B]);
#pragma unroll
    for (int r = 0; r < MAX_B; ++r) {
        if (r < B) {
            acc[r] = scale * acc[r];
            mx = fmaxf(mx, acc[r]);
        }
    }

    float p_cur = expf(scale * (sc * acc[MAX_B]) - mx);
    float sum = p_cur;
#pragma unroll
    for (int r = 0; r < MAX_B; ++r) {
        if (r < B) {
            acc[r] = expf(acc[r] - mx);
            sum += acc[r];
        }
    }

    const float inv = 1.0f / sum;
#pragma unroll
    for (int r = 0; r < MAX_B; ++r) {
        acc[r] *= inv;
    }
    p_cur *= inv * sc;

    if constexpr (REG_ITERS > 0) {
        float4 o_cache[HAS_POST_NORM ? REG_ITERS : 1];
        float ss_out = 0.0f;
#pragma unroll
        for (int it = 0; it < REG_ITERS; ++it) {
            const int i4 = tid + it * block_size;
            if (i4 < n4) {
                float4 o = make_float4(p_cur * c_xc[it].x, p_cur * c_xc[it].y, p_cur * c_xc[it].z, p_cur * c_xc[it].w);
#pragma unroll
                for (int r = 0; r < MAX_B; ++r) {
                    if (r < B) {
                        const float wr = acc[r];
                        o.x += wr * c_st[it][r].x;
                        o.y += wr * c_st[it][r].y;
                        o.z += wr * c_st[it][r].z;
                        o.w += wr * c_st[it][r].w;
                    }
                }
                if constexpr (HAS_POST_NORM) {
                    o_cache[it] = o;
                    ss_out += o.x * o.x + o.y * o.y + o.z * o.z + o.w * o.w;
                } else {
                    yd[i4] = o;
                }
            }
        }
        if constexpr (HAS_POST_NORM) {
            ss_out = warp_reduce_sum(ss_out);
            if (lane == 0) {
                s_post[warp] = ss_out;
            }
            __syncthreads();
            float total_ss = 0.0f;
#pragma unroll
            for (int w = 0; w < NW; ++w) {
                total_ss += s_post[w];
            }
            const float inv_rms = rsqrtf(total_ss / n + post_eps);
            const float4 * pw4 = reinterpret_cast<const float4 *>(post.w[q]);
#pragma unroll
            for (int it = 0; it < REG_ITERS; ++it) {
                const int i4 = tid + it * block_size;
                if (i4 < n4) {
                    const float4 wi = pw4[i4];
                    const float4 o  = o_cache[it];
                    yd[i4] = make_float4(
                        (o.x * inv_rms) * wi.x,
                        (o.y * inv_rms) * wi.y,
                        (o.z * inv_rms) * wi.z,
                        (o.w * inv_rms) * wi.w);
                }
            }
        }
    } else {
        float ss_out = 0.0f;
        for (int i4 = tid; i4 < n4; i4 += block_size) {
            const float4 xi = xc[i4];
            float4 o = make_float4(p_cur * xi.x, p_cur * xi.y, p_cur * xi.z, p_cur * xi.w);
#pragma unroll
            for (int r = 0; r < MAX_B; ++r) {
                if (r < B) {
                    const float4 si = st[r * stack_s1_4 + i4];
                    const float wr = acc[r];
                    o.x += wr * si.x;
                    o.y += wr * si.y;
                    o.z += wr * si.z;
                    o.w += wr * si.w;
                }
            }
            if constexpr (HAS_POST_NORM) {
                ss_out += o.x * o.x + o.y * o.y + o.z * o.z + o.w * o.w;
            }
            yd[i4] = o;
        }
        if constexpr (HAS_POST_NORM) {
            ss_out = warp_reduce_sum(ss_out);
            if (lane == 0) {
                s_post[warp] = ss_out;
            }
            __syncthreads();
            float total_ss = 0.0f;
#pragma unroll
            for (int w = 0; w < NW; ++w) {
                total_ss += s_post[w];
            }
            const float inv_rms = rsqrtf(total_ss / n + post_eps);
            const float4 * pw4 = reinterpret_cast<const float4 *>(post.w[q]);
            for (int i4 = tid; i4 < n4; i4 += block_size) {
                const float4 wi = pw4[i4];
                const float4 o  = yd[i4];
                yd[i4] = make_float4(
                    (o.x * inv_rms) * wi.x,
                    (o.y * inv_rms) * wi.y,
                    (o.z * inv_rms) * wi.z,
                    (o.w * inv_rms) * wi.w);
            }
        }
    }
}

// one block per (query, token): the dot products of the B stack rows and of cur with the query, the softmax over the
// B + 1 rows and the weighted sum; the norm of cur is a scale of its dot product
template <int block_size, bool dst_ne_major>
static __global__ void depth_mix_f32(
        const float * stack, const float * cur, const float * query, float * dst, const int n, const int B, const int Q,
        const int64_t stack_s1, const int64_t stack_s2, const int64_t cur_s1, const int64_t query_s1,
        const bool norm_cur, const float eps, const float scale,
        const depth_mix_post_ptrs post, const float post_eps) {
    ggml_cuda_pdl_lc();
    constexpr int MAX = GGML_CUDA_DEPTH_MIX_MAX_ROWS;
    constexpr int NW  = block_size/WARP_SIZE;

    const int q    = blockIdx.x;
    const int t    = blockIdx.y;
    const int tid  = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int warp = tid / WARP_SIZE;

    const float * qv = query + q*query_s1;
    const float * st = stack + t*stack_s2;
    const float * xc = cur   + t*cur_s1;

    // [0, B): the stack rows, MAX: cur, MAX + 1: the sum of squares of cur
    float acc[MAX + 2];
#pragma unroll
    for (int r = 0; r < MAX + 2; ++r) {
        acc[r] = 0.0f;
    }

    ggml_cuda_pdl_sync();

    for (int i = tid; i < n; i += block_size) {
        const float qi = qv[i];
#pragma unroll
        for (int r = 0; r < MAX; ++r) {
            if (r < B) {
                acc[r] += st[r*stack_s1 + i]*qi;
            }
        }
        const float xi = xc[i];
        acc[MAX]     += xi*qi;
        acc[MAX + 1] += xi*xi;
    }

    __shared__ float s_acc[NW][MAX + 2];
    __shared__ float s_post[NW];
#pragma unroll
    for (int r = 0; r < MAX + 2; ++r) {
        if (r < B || r >= MAX) {
            acc[r] = warp_reduce_sum(acc[r]);
            if (lane == 0) {
                s_acc[warp][r] = acc[r];
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int r = 0; r < MAX + 2; ++r) {
        if (r < B || r >= MAX) {
            acc[r] = 0.0f;
#pragma unroll
            for (int w = 0; w < NW; ++w) {
                acc[r] += s_acc[w][r];
            }
        }
    }

    const float sc = norm_cur ? rsqrtf(acc[MAX + 1]/n + eps) : 1.0f;

    float mx = scale*(sc*acc[MAX]);
#pragma unroll
    for (int r = 0; r < MAX; ++r) {
        if (r < B) {
            acc[r] = scale*acc[r];
            mx = fmaxf(mx, acc[r]);
        }
    }

    float p_cur = expf(scale*(sc*acc[MAX]) - mx);
    float sum = 0.0f;
#pragma unroll
    for (int r = 0; r < MAX; ++r) {
        if (r < B) {
            acc[r] = expf(acc[r] - mx);
            sum += acc[r];
        }
    }
    sum += p_cur;

    const float inv = 1.0f/sum;
#pragma unroll
    for (int r = 0; r < MAX; ++r) {
        acc[r] *= inv;
    }
    p_cur *= inv*sc;

    const bool has_split = dst_ne_major && post.dst[0] != nullptr;
    const bool has_post  = has_split && post.w[0] != nullptr;
    float * out_row = has_split ? (post.dst[q] + (int64_t) t * n) : (dst + ((int64_t) t * Q + q) * n);
    float ss_out = 0.0f;
    for (int i = tid; i < n; i += block_size) {
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < MAX; ++r) {
            if (r < B) {
                o += acc[r]*st[r*stack_s1 + i];
            }
        }
        o += p_cur*xc[i];
        if constexpr (dst_ne_major) {
            if (has_post) {
                ss_out += o * o;
            }
            out_row[i] = o;
        } else {
            dst[((int64_t) t*n + i)*Q + q] = o;
        }
    }
    if constexpr (dst_ne_major) {
        if (has_post) {
            ss_out = warp_reduce_sum(ss_out);
            if (lane == 0) {
                s_post[warp] = ss_out;
            }
            __syncthreads();
            float total_ss = 0.0f;
#pragma unroll
            for (int w = 0; w < NW; ++w) {
                total_ss += s_post[w];
            }
            const float inv_rms = rsqrtf(total_ss / n + post_eps);
            const float * pw = post.w[q];
            for (int i = tid; i < n; i += block_size) {
                out_row[i] = (out_row[i] * inv_rms) * pw[i];
            }
        }
    }
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 12000
// Hopper/Blackwell (sm_90+) Thread Block Cluster depth_mix: distributes n4 float4s across CLUSTER_SIZE CTAs
// (e.g. 8 CTAs x 96 threads = 8x L2 bandwidth, 1 float4/thread, DSMEM reduction via cluster.sync(), zero scratch).
template <int CLUSTER_SIZE, int BLOCK_SIZE, int MAX_B, bool HAS_POST_NORM>
static __global__ void depth_mix_f32_cluster_vec4(
        const float * stack, const float * cur, const float * query,
        float * dst, const int n4, const int B, const int Q,
        const int64_t stack_s1_4, const int64_t stack_s2_4, const int64_t cur_s1_4, const int64_t query_s1_4,
        const bool norm_cur, const float eps, const float scale,
        const depth_mix_post_ptrs post, const float post_eps, const bool query_static) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    namespace cg = cooperative_groups;
    constexpr int NW = BLOCK_SIZE / WARP_SIZE;

    const cg::cluster_group cluster = cg::this_cluster();
    const int cta_rank = (int) cluster.block_rank();
    const int q    = blockIdx.y;
    const int t    = blockIdx.z;
    const int tid  = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int warp = tid / WARP_SIZE;

    const int per_cta = (n4 + CLUSTER_SIZE - 1) / CLUSTER_SIZE;
    const int i4      = cta_rank * per_cta + tid;
    const bool active = (tid < per_cta) && (i4 < n4);

    const float4 * qv = reinterpret_cast<const float4 *>(query) + q * query_s1_4;
    const float4 * st = reinterpret_cast<const float4 *>(stack) + t * stack_s2_4;
    const float4 * xc = reinterpret_cast<const float4 *>(cur)   + t * cur_s1_4;
    float * post_dst_q = post.dst[q];
    const float * post_w_q = HAS_POST_NORM ? (q == 0 ? post.w[0] : (q == 1 ? post.w[1] : post.w[2])) : nullptr;
    float4 * yd = (HAS_POST_NORM || post.dst[0] != nullptr)
        ? (reinterpret_cast<float4 *>(post_dst_q) + (int64_t) t * n4)
        : (reinterpret_cast<float4 *>(dst)        + ((int64_t) t * Q + q) * n4);

    float acc[MAX_B + 2];
#pragma unroll
    for (int r = 0; r < MAX_B + 2; ++r) {
        acc[r] = 0.0f;
    }

    float4 c_xc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 c_st[MAX_B];
    float4 qi_pre = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (query_static && active) {
        qi_pre = qv[i4];
    }

    ggml_cuda_pdl_sync();
    ggml_cuda_pdl_lc();

    if (active) {
        const float4 qi = query_static ? qi_pre : qv[i4];
        const float4 xi = xc[i4];
        c_xc = xi;
        acc[MAX_B]     = xi.x * qi.x + xi.y * qi.y + xi.z * qi.z + xi.w * qi.w;
        acc[MAX_B + 1] = xi.x * xi.x + xi.y * xi.y + xi.z * xi.z + xi.w * xi.w;
#pragma unroll
        for (int r = 0; r < MAX_B; ++r) {
            if (r < B) {
                const float4 si = st[r * stack_s1_4 + i4];
                c_st[r] = si;
                acc[r] = si.x * qi.x + si.y * qi.y + si.z * qi.z + si.w * qi.w;
            }
        }
    }

    __shared__ float s_w[NW][MAX_B + 2];
    __shared__ float s_cta[MAX_B + 2];
    __shared__ float s_tot[MAX_B + 2];

#pragma unroll
    for (int r = 0; r < MAX_B + 2; ++r) {
        if (r < B || r >= MAX_B) {
            float v = warp_reduce_sum(acc[r]);
            if (lane == 0) {
                s_w[warp][r] = v;
            }
        }
    }
    __syncthreads();
    if (tid < MAX_B + 2) {
        float v = 0.0f;
        if (tid < B || tid >= MAX_B) {
#pragma unroll
            for (int w = 0; w < NW; ++w) {
                v += s_w[w][tid];
            }
        }
        s_cta[tid] = v;
    }
    cluster.sync();

    if (tid < MAX_B + 2) {
        float v = 0.0f;
        if (tid < B || tid >= MAX_B) {
#pragma unroll
            for (int cr = 0; cr < CLUSTER_SIZE; ++cr) {
                const float * peer = cluster.map_shared_rank(s_cta, cr);
                v += peer[tid];
            }
        }
        s_tot[tid] = v;
    }
    if constexpr (HAS_POST_NORM) {
        // s_cta is never modified again and every CTA executes the post-norm cluster.sync() below,
        // so only a local __syncthreads() is needed to make s_tot visible within this CTA.
        __syncthreads();
    } else {
        // Wait until all peer CTAs finish reading our s_cta via DSMEM before any CTA can exit.
        cluster.sync();
    }

#pragma unroll
    for (int r = 0; r < MAX_B + 2; ++r) {
        acc[r] = s_tot[r];
    }

    const int n = n4 * 4;
    const float sc = norm_cur ? rsqrtf(acc[MAX_B + 1] / n + eps) : 1.0f;

    float mx = scale * (sc * acc[MAX_B]);
#pragma unroll
    for (int r = 0; r < MAX_B; ++r) {
        if (r < B) {
            acc[r] = scale * acc[r];
            mx = fmaxf(mx, acc[r]);
        }
    }

    float p_cur = expf(scale * (sc * acc[MAX_B]) - mx);
    float sum = p_cur;
#pragma unroll
    for (int r = 0; r < MAX_B; ++r) {
        if (r < B) {
            acc[r] = expf(acc[r] - mx);
            sum += acc[r];
        }
    }

    const float inv = 1.0f / sum;
#pragma unroll
    for (int r = 0; r < MAX_B; ++r) {
        acc[r] *= inv;
    }
    p_cur *= inv * sc;

    float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float ss_out = 0.0f;
    if (active) {
        o = make_float4(p_cur * c_xc.x, p_cur * c_xc.y, p_cur * c_xc.z, p_cur * c_xc.w);
#pragma unroll
        for (int r = 0; r < MAX_B; ++r) {
            if (r < B) {
                const float wr = acc[r];
                o.x += wr * c_st[r].x;
                o.y += wr * c_st[r].y;
                o.z += wr * c_st[r].z;
                o.w += wr * c_st[r].w;
            }
        }
        if constexpr (HAS_POST_NORM) {
            ss_out = o.x * o.x + o.y * o.y + o.z * o.z + o.w * o.w;
        } else {
            yd[i4] = o;
        }
    }

    if constexpr (HAS_POST_NORM) {
        __shared__ float s_pw[NW];
        __shared__ float s_p_cta;
        __shared__ float s_ptot;
        float v = warp_reduce_sum(ss_out);
        if (lane == 0) {
            s_pw[warp] = v;
        }
        __syncthreads();
        if (tid == 0) {
            float s = 0.0f;
#pragma unroll
            for (int w = 0; w < NW; ++w) {
                s += s_pw[w];
            }
            s_p_cta = s;
        }
        cluster.sync();
        if (tid == 0) {
            float tot = 0.0f;
#pragma unroll
            for (int cr = 0; cr < CLUSTER_SIZE; ++cr) {
                tot += *cluster.map_shared_rank(&s_p_cta, cr);
            }
            s_ptot = tot;
        }
        // Wait until all peer CTAs finish reading our s_p_cta via DSMEM before any CTA exits.
        cluster.sync();
        if (active) {
            const float inv_rms = rsqrtf(s_ptot / n + post_eps);
            const float4 pw = reinterpret_cast<const float4 *>(post_w_q)[i4];
            yd[i4] = make_float4(
                (o.x * inv_rms) * pw.x,
                (o.y * inv_rms) * pw.y,
                (o.z * inv_rms) * pw.z,
                (o.w * inv_rms) * pw.w);
        }
    }
#else
    GGML_UNUSED_VARS(stack, cur, query, dst, n4, B, Q, stack_s1_4, stack_s2_4, cur_s1_4, query_s1_4,
        norm_cur, eps, scale, post, post_eps, query_static);
    NO_DEVICE_CODE;
#endif
}
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 12000

static void ggml_cuda_op_depth_mix_dispatch(ggml_backend_cuda_context & ctx, const ggml_tensor * stack, const ggml_tensor * cur,
        bool norm_cur, float eps, const ggml_tensor * query, float scale, float * dst_ptr, bool dst_ne_major,
        const depth_mix_post_ptrs & post, bool has_post, float post_norm_eps, uintptr_t align_mask) {
    const int64_t n = cur->ne[0];
    const int64_t B = stack->ne[1];
    const int64_t T = stack->ne[2];
    const int64_t Q = query->ne[1];

    const int64_t stack_s1 = stack->nb[1] / sizeof(float);
    const int64_t stack_s2 = stack->nb[2] / sizeof(float);
    const int64_t cur_s1   = cur->nb[2] / sizeof(float);
    const int64_t query_s1 = query->nb[1] / sizeof(float);

    const bool vec4_ok = dst_ne_major && (n % 4 == 0) &&
        (stack_s1 % 4 == 0) && (stack_s2 % 4 == 0) && (cur_s1 % 4 == 0) && (query_s1 % 4 == 0) &&
        ((align_mask | (uintptr_t) stack->data | (uintptr_t) cur->data | (uintptr_t) query->data) & 15) == 0;

    if (vec4_ok) {
        const int n4 = (int) (n / 4);
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 12000
        const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
        if (cc >= GGML_CUDA_CC_HOPPER && T <= 8 && B <= 8 && n4 >= 256 && n4 <= 768) {
            auto try_launch_cluster = [&](auto cs_tag, auto bs_tag, auto maxb_tag, auto post_tag) -> bool {
                constexpr int CS   = decltype(cs_tag)::value;
                constexpr int BS   = decltype(bs_tag)::value;
                constexpr int MB   = decltype(maxb_tag)::value;
                constexpr bool HP  = decltype(post_tag)::value;
                static const int max_cluster_env = []() {
                    const char * e = getenv("GGML_CUDA_DEPTH_MIX_MAX_CLUSTER");
                    return e ? std::atoi(e) : 0;
                }();
                if (max_cluster_env > 0 && CS > max_cluster_env) {
                    return false;
                }
                auto fn = depth_mix_f32_cluster_vec4<CS, BS, MB, HP>;
                const int dev = ggml_cuda_get_device();
                static std::atomic<int> cached_ok[GGML_CUDA_MAX_DEVICES] = {}; // 0=unknown, 1=ok, -1=no
                if (dev < 0 || dev >= GGML_CUDA_MAX_DEVICES) {
                    return false;
                }
                int ok_state = cached_ok[dev].load(std::memory_order_acquire);
                if (ok_state == 0) {
                    cudaFuncAttributes attr = {};
                    int max_cs = 0;
                    cudaLaunchConfig_t probe_cfg = {};
                    probe_cfg.blockDim = dim3((unsigned) BS, 1, 1);
                    const cudaError_t attr_err = cudaFuncGetAttributes(&attr, fn);
                    if (attr_err == cudaSuccess && attr.ptxVersion >= 90) {
                        const cudaError_t occ_err = cudaOccupancyMaxPotentialClusterSize(&max_cs, fn, &probe_cfg);
                        if (occ_err == cudaSuccess) {
                            ok_state = (max_cs >= CS) ? 1 : -1;
                            cached_ok[dev].store(ok_state, std::memory_order_release);
                        } else if (occ_err == cudaErrorNotSupported || occ_err == cudaErrorInvalidDeviceFunction ||
                                   occ_err == cudaErrorInsufficientDriver || occ_err == cudaErrorInvalidValue) {
                            (void) cudaGetLastError();
                            ok_state = -1;
                            cached_ok[dev].store(ok_state, std::memory_order_release);
                        } else {
                            CUDA_CHECK(occ_err);
                        }
                    } else if (attr_err == cudaSuccess) {
                        ok_state = -1;
                        cached_ok[dev].store(ok_state, std::memory_order_release);
                    } else if (attr_err == cudaErrorInvalidDeviceFunction || attr_err == cudaErrorNotSupported) {
                        (void) cudaGetLastError();
                        ok_state = -1;
                        cached_ok[dev].store(ok_state, std::memory_order_release);
                    } else {
                        CUDA_CHECK(attr_err);
                    }
                }
                if (ok_state < 0) {
                    return false;
                }
                cudaLaunchAttribute attrs[2];
                int n_attrs = 0;
                attrs[n_attrs].id = cudaLaunchAttributeClusterDimension;
                attrs[n_attrs].val.clusterDim.x = CS;
                attrs[n_attrs].val.clusterDim.y = 1;
                attrs[n_attrs].val.clusterDim.z = 1;
                n_attrs++;
#if defined(GGML_CUDA_USE_PDL)
                static const bool env_pdl = []() {
                    const char * e = getenv("GGML_CUDA_PDL");
                    return e == nullptr || std::atoi(e) != 0;
                }();
                if (env_pdl && ggml_cuda_kernel_can_use_pdl(reinterpret_cast<const void *>(fn))) {
                    attrs[n_attrs].id = cudaLaunchAttributeProgrammaticStreamSerialization;
                    attrs[n_attrs].val.programmaticStreamSerializationAllowed = 1;
                    n_attrs++;
                }
#endif
                cudaLaunchConfig_t cfg = {};
                cfg.gridDim          = dim3((unsigned) CS, (unsigned) Q, (unsigned) T);
                cfg.blockDim         = dim3((unsigned) BS, 1, 1);
                cfg.dynamicSmemBytes = 0;
                cfg.stream           = ctx.stream();
                cfg.attrs            = attrs;
                cfg.numAttrs         = n_attrs;
                const bool query_static = ggml_cuda_tensor_is_immutable_weights(query);
                CUDA_CHECK(cudaLaunchKernelEx(&cfg, fn,
                    (const float *) stack->data, (const float *) cur->data, (const float *) query->data, dst_ptr,
                    n4, (int) B, (int) Q, stack_s1 / 4, stack_s2 / 4, cur_s1 / 4, query_s1 / 4, norm_cur, eps, scale,
                    post, post_norm_eps, query_static));
                return true;
            };
            auto dispatch_cluster = [&](auto post_tag) -> bool {
                if (B <= 4) {
                    if (try_launch_cluster(std::integral_constant<int, 8>{}, std::integral_constant<int, 96>{},
                                           std::integral_constant<int, 4>{}, post_tag)) {
                        return true;
                    }
                    if (n4 <= 640 && try_launch_cluster(std::integral_constant<int, 4>{}, std::integral_constant<int, 160>{},
                                                        std::integral_constant<int, 4>{}, post_tag)) {
                        return true;
                    }
                    return try_launch_cluster(std::integral_constant<int, 4>{}, std::integral_constant<int, 192>{},
                                              std::integral_constant<int, 4>{}, post_tag);
                }
                if (try_launch_cluster(std::integral_constant<int, 8>{}, std::integral_constant<int, 96>{},
                                       std::integral_constant<int, 8>{}, post_tag)) {
                    return true;
                }
                return try_launch_cluster(std::integral_constant<int, 4>{}, std::integral_constant<int, 192>{},
                                          std::integral_constant<int, 8>{}, post_tag);
            };
            if (has_post ? dispatch_cluster(std::true_type{}) : dispatch_cluster(std::false_type{})) {
                return;
            }
        }
#endif
        if (T > 1 && (Q == 3 || Q == 4) && B <= 8) {
            const bool dst_split = !has_post && post.dst[0] != nullptr;
            auto launch_mq = [&](auto q_tag, auto post_tag, auto split_tag) {
                constexpr int  QF = decltype(q_tag)::value;
                constexpr bool HP = decltype(post_tag)::value;
                constexpr bool DS = decltype(split_tag)::value;
                const int bs = (n4 > 384 && n4 <= 576) ? (B <= 4 ? 192 : 288) : ((B <= 4 && n4 <= 768) ? 256 : 512);
                const dim3 grid_mq(1, (unsigned int) T, 1);
                const ggml_cuda_kernel_launch_params params_mq(grid_mq, dim3(bs, 1, 1), 0, ctx.stream());
                auto call_fn = [&](auto fn) {
                    ggml_cuda_kernel_launch(fn, params_mq,
                        (const float *) stack->data, (const float *) cur->data, (const float *) query->data, dst_ptr,
                        n4, (int) B, stack_s1 / 4, stack_s2 / 4, cur_s1 / 4, query_s1 / 4, norm_cur, eps, scale,
                        post, post_norm_eps);
                };
                if (bs == 192) {
                    call_fn(depth_mix_f32_multi_q_vec4<192, QF, 4, 3, HP, DS>);
                } else if (bs == 288) {
                    call_fn(depth_mix_f32_multi_q_vec4<288, QF, 8, 2, HP, DS>);
                } else if (bs == 256) {
                    call_fn(depth_mix_f32_multi_q_vec4<256, QF, 4, 3, HP, DS>);
                } else if (B <= 4 && n4 <= 1024) {
                    call_fn(depth_mix_f32_multi_q_vec4<512, QF, 4, 2, HP, DS>);
                } else if (B <= 4) {
                    call_fn(depth_mix_f32_multi_q_vec4<512, QF, 4, 0, HP, DS>);
                } else if (n4 <= 1024) {
                    call_fn(depth_mix_f32_multi_q_vec4<512, QF, 8, 2, HP, DS>);
                } else {
                    call_fn(depth_mix_f32_multi_q_vec4<512, QF, 8, 0, HP, DS>);
                }
            };
            if (Q == 3) {
                if (has_post) {
                    launch_mq(std::integral_constant<int, 3>{}, std::true_type{}, std::false_type{});
                } else if (dst_split) {
                    launch_mq(std::integral_constant<int, 3>{}, std::false_type{}, std::true_type{});
                } else {
                    launch_mq(std::integral_constant<int, 3>{}, std::false_type{}, std::false_type{});
                }
            } else {
                if (dst_split) {
                    launch_mq(std::integral_constant<int, 4>{}, std::false_type{}, std::true_type{});
                } else {
                    launch_mq(std::integral_constant<int, 4>{}, std::false_type{}, std::false_type{});
                }
            }
            return;
        }
        const int block_size = (T > 1 && n4 > 384 && n4 <= 576 && B <= 8) ? (B <= 4 ? 192 : 288)
            : ((!has_post && n4 <= 768 && B <= 4) ? 256 : (n4 <= 256 ? 256 : 512));
        const dim3 grid(Q, T, 1);
        const ggml_cuda_kernel_launch_params params(grid, dim3(block_size, 1, 1), 0, ctx.stream());
        auto launch = [&](auto fn) {
            ggml_cuda_kernel_launch(fn, params,
                    (const float *) stack->data, (const float *) cur->data, (const float *) query->data, dst_ptr,
                    n4, (int) B, (int) Q, stack_s1 / 4, stack_s2 / 4, cur_s1 / 4, query_s1 / 4, norm_cur, eps, scale,
                    post, post_norm_eps);
        };
        auto dispatch = [&](auto post_tag) {
            constexpr bool HP = decltype(post_tag)::value;
            if (block_size == 192) {
                launch(depth_mix_f32_vec4<192, 4, 3, HP>);
            } else if (block_size == 288) {
                launch(depth_mix_f32_vec4<288, 8, 2, HP>);
            } else if (block_size == 256) {
                if (B <= 4 && n4 <= 256) {
                    launch(depth_mix_f32_vec4<256, 4, 1, HP>);
                } else if (B <= 4 && n4 <= 768) {
                    launch(depth_mix_f32_vec4<256, 4, 3, HP>);
                } else if (B <= 8) {
                    launch(depth_mix_f32_vec4<256, 8, 2, HP>);
                } else {
                    launch(depth_mix_f32_vec4<256, GGML_CUDA_DEPTH_MIX_MAX_ROWS, 0, HP>);
                }
            } else {
                if (B <= 4 && n4 <= 1024) {
                    launch(depth_mix_f32_vec4<512, 4, 2, HP>);
                } else if (B <= 4) {
                    launch(depth_mix_f32_vec4<512, 4, 0, HP>);
                } else if (B <= 8 && n4 <= 1024) {
                    launch(depth_mix_f32_vec4<512, 8, 2, HP>);
                } else if (B <= 8) {
                    launch(depth_mix_f32_vec4<512, 8, 0, HP>);
                } else {
                    launch(depth_mix_f32_vec4<512, GGML_CUDA_DEPTH_MIX_MAX_ROWS, 0, HP>);
                }
            }
        };
        if (has_post) {
            dispatch(std::true_type{});
        } else {
            dispatch(std::false_type{});
        }
        return;
    }

    const int  block_size = 256;
    const dim3 grid(Q, T, 1);

    const ggml_cuda_kernel_launch_params params(grid, dim3(block_size, 1, 1), 0, ctx.stream());
    if (dst_ne_major) {
        ggml_cuda_kernel_launch(depth_mix_f32<block_size, true>, params,
                (const float *) stack->data, (const float *) cur->data, (const float *) query->data, dst_ptr,
                (int) n, (int) B, (int) Q, stack_s1, stack_s2, cur_s1, query_s1, norm_cur, eps, scale,
                post, post_norm_eps);
    } else {
        depth_mix_post_ptrs no_post = {};
        ggml_cuda_kernel_launch(depth_mix_f32<block_size, false>, params,
                (const float *) stack->data, (const float *) cur->data, (const float *) query->data, dst_ptr,
                (int) n, (int) B, (int) Q, stack_s1, stack_s2, cur_s1, query_s1, norm_cur, eps, scale,
                no_post, 0.0f);
    }
}

void ggml_cuda_op_depth_mix(ggml_backend_cuda_context & ctx, const ggml_tensor * stack, const ggml_tensor * cur,
        bool norm_cur, float eps, const ggml_tensor * query, float scale, ggml_tensor * dst, bool dst_ne_major,
        const ggml_tensor * post_norm_w, float post_norm_eps) {
    const int64_t n = cur->ne[0];
    const int64_t B = stack->ne[1];
    const int64_t T = stack->ne[2];
    const int64_t Q = query->ne[1];

    GGML_ASSERT(B >= 1 && B <= GGML_CUDA_DEPTH_MIX_MAX_ROWS);
    GGML_ASSERT(stack->nb[0] == sizeof(float) && cur->nb[0] == sizeof(float) && query->nb[0] == sizeof(float));
    GGML_ASSERT(ggml_is_contiguous(dst));
    if (post_norm_w) {
        GGML_ASSERT(dst_ne_major && Q == 1 && post_norm_w->type == GGML_TYPE_F32 && ggml_is_contiguous(post_norm_w) &&
                post_norm_w->ne[0] == n && dst->ne[0] == n && ggml_nelements(dst) == n * T);
    } else {
        GGML_ASSERT(dst->ne[2] == T &&
                (dst_ne_major ? (dst->ne[0] == n && dst->ne[1] == Q) : (dst->ne[0] == Q && dst->ne[1] == n)));
    }
    GGML_ASSERT(T <= 65535 && Q <= 65535);

    depth_mix_post_ptrs post = {};
    if (post_norm_w) {
        post.dst[0] = (float *) dst->data;
        post.w[0]   = (const float *) post_norm_w->data;
    }
    const uintptr_t align_mask = (uintptr_t) dst->data | (uintptr_t) post.w[0];
    ggml_cuda_op_depth_mix_dispatch(ctx, stack, cur, norm_cur, eps, query, scale,
            (float *) dst->data, dst_ne_major, post, post_norm_w != nullptr, post_norm_eps, align_mask);
}

void ggml_cuda_op_depth_mix_post3(ggml_backend_cuda_context & ctx, const ggml_tensor * stack, const ggml_tensor * cur,
        bool norm_cur, float eps, const ggml_tensor * query, float scale,
        ggml_tensor * const dsts[3], const ggml_tensor * const post_norm_w[3], float post_norm_eps) {
    const int64_t n = cur->ne[0];
    const int64_t B = stack->ne[1];
    const int64_t T = stack->ne[2];
    const int64_t Q = query->ne[1];

    GGML_ASSERT(B >= 1 && B <= GGML_CUDA_DEPTH_MIX_MAX_ROWS);
    GGML_ASSERT(Q == 3 && T <= 65535);
    GGML_ASSERT(stack->nb[0] == sizeof(float) && cur->nb[0] == sizeof(float) && query->nb[0] == sizeof(float));

    depth_mix_post_ptrs post = {};
    uintptr_t align_mask = 0;
    for (int j = 0; j < 3; ++j) {
        GGML_ASSERT(dsts[j] != nullptr && post_norm_w[j] != nullptr);
        GGML_ASSERT(post_norm_w[j]->type == GGML_TYPE_F32 && ggml_is_contiguous(post_norm_w[j]) && post_norm_w[j]->ne[0] == n);
        GGML_ASSERT(dsts[j]->type == GGML_TYPE_F32 && ggml_is_contiguous(dsts[j]) && dsts[j]->ne[0] == n && ggml_nelements(dsts[j]) == n * T);
        post.dst[j] = (float *) dsts[j]->data;
        post.w[j]   = (const float *) post_norm_w[j]->data;
        align_mask |= (uintptr_t) post.dst[j] | (uintptr_t) post.w[j];
    }
    ggml_cuda_op_depth_mix_dispatch(ctx, stack, cur, norm_cur, eps, query, scale,
            nullptr, true, post, true, post_norm_eps, align_mask);
}

void ggml_cuda_op_depth_mix_split(ggml_backend_cuda_context & ctx, const ggml_tensor * stack, const ggml_tensor * cur,
        bool norm_cur, float eps, const ggml_tensor * query, float scale,
        ggml_tensor * const * dsts, int Q) {
    const int64_t n = cur->ne[0];
    const int64_t B = stack->ne[1];
    const int64_t T = stack->ne[2];

    GGML_ASSERT(B >= 1 && B <= GGML_CUDA_DEPTH_MIX_MAX_ROWS);
    GGML_ASSERT((Q == 3 || Q == 4) && query->ne[1] == Q && T <= 65535);
    GGML_ASSERT(stack->nb[0] == sizeof(float) && cur->nb[0] == sizeof(float) && query->nb[0] == sizeof(float));

    depth_mix_post_ptrs post = {};
    uintptr_t align_mask = 0;
    for (int j = 0; j < Q; ++j) {
        GGML_ASSERT(dsts[j] != nullptr && dsts[j]->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(dsts[j]) && dsts[j]->ne[0] == n && ggml_nelements(dsts[j]) == n * T);
        post.dst[j] = (float *) dsts[j]->data;
        align_mask |= (uintptr_t) post.dst[j];
    }
    ggml_cuda_op_depth_mix_dispatch(ctx, stack, cur, norm_cur, eps, query, scale,
            nullptr, true, post, false, 0.0f, align_mask);
}

static __global__ void mul_sigmoid_f32_vec4(
        const float4 * a, const float4 * b,
        float4 * dst, const int64_t n4) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t) gridDim.x * blockDim.x;
    ggml_cuda_pdl_sync();
    ggml_cuda_pdl_lc();
    for (int64_t i = idx; i < n4; i += stride) {
        const float4 av = a[i];
        const float4 bv = b[i];
        dst[i] = make_float4(
            av.x * __fdividef(1.0f, 1.0f + __expf(-bv.x)),
            av.y * __fdividef(1.0f, 1.0f + __expf(-bv.y)),
            av.z * __fdividef(1.0f, 1.0f + __expf(-bv.z)),
            av.w * __fdividef(1.0f, 1.0f + __expf(-bv.w)));
    }
}

#if !defined(GGML_USE_HIP)
static __global__ void mul_sigmoid_bf16_vec4(
        const float4 * a, const float4 * b,
        uint2 * dst, const int64_t n4) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t) gridDim.x * blockDim.x;
    ggml_cuda_pdl_sync();
    ggml_cuda_pdl_lc();
    for (int64_t i = idx; i < n4; i += stride) {
        const float4 av = a[i];
        const float4 bv = b[i];
        const nv_bfloat162 o0 = __floats2bfloat162_rn(
            av.x * __fdividef(1.0f, 1.0f + __expf(-bv.x)),
            av.y * __fdividef(1.0f, 1.0f + __expf(-bv.y)));
        const nv_bfloat162 o1 = __floats2bfloat162_rn(
            av.z * __fdividef(1.0f, 1.0f + __expf(-bv.z)),
            av.w * __fdividef(1.0f, 1.0f + __expf(-bv.w)));
        uint2 packed;
        packed.x = *reinterpret_cast<const uint32_t *>(&o0);
        packed.y = *reinterpret_cast<const uint32_t *>(&o1);
        dst[i] = packed;
    }
}
#endif

void ggml_cuda_op_mul_sigmoid(ggml_backend_cuda_context & ctx, const ggml_tensor * a, const ggml_tensor * b, ggml_tensor * dst,
        const ggml_tensor * bf16_activation) {
    GGML_ASSERT(a->type == GGML_TYPE_F32 && b->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(a) && ggml_is_contiguous(b) && ggml_is_contiguous(dst));
    const int64_t ne = ggml_nelements(dst);
    GGML_ASSERT(ne == ggml_nelements(a) && ne == ggml_nelements(b) && (ne % 4) == 0);
    const int64_t n4 = ne / 4;
    const int block_size = 256;
    const int n_blocks = (int) std::min<int64_t>((n4 + block_size - 1) / block_size, 65535);
    const ggml_cuda_kernel_launch_params params(dim3(n_blocks, 1, 1), dim3(block_size, 1, 1), 0, ctx.stream());
#if !defined(GGML_USE_HIP)
    if (bf16_activation != nullptr && bf16_activation->data == dst->data && dst->data != a->data && dst->data != b->data) {
        ggml_cuda_kernel_launch(mul_sigmoid_bf16_vec4, params,
            (const float4 *) a->data, (const float4 *) b->data, (uint2 *) dst->data, n4);
        ctx.humming_bf16_activations.insert(bf16_activation);
        return;
    }
#else
    GGML_UNUSED(bf16_activation);
#endif
    ggml_cuda_kernel_launch(mul_sigmoid_f32_vec4, params,
        (const float4 *) a->data, (const float4 *) b->data, (float4 *) dst->data, n4);
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
struct split_f32_multi_args {
    float * dst[8];
    int     row_start[8];
    int     row_end[8];
    int     n_mats;
};

static __global__ void split_f32_multi_vec4(
        const float4 * src_f32, const split_f32_multi_args args, const int M4, const int T) {
    const int c4 = blockIdx.x * blockDim.x + threadIdx.x;
    ggml_cuda_pdl_sync();
    ggml_cuda_pdl_lc();
    if (c4 >= M4) {
        return;
    }
    int k = 0;
    while (k + 1 < args.n_mats && c4 >= args.row_end[k]) {
        ++k;
    }
    const int local_c4 = c4 - args.row_start[k];
    const int dst_m4   = args.row_end[k] - args.row_start[k];
    float4 * dst4      = reinterpret_cast<float4 *>(args.dst[k]);

    for (int t = blockIdx.y; t < T; t += gridDim.y) {
        dst4[int64_t(t) * dst_m4 + local_c4] = src_f32[int64_t(t) * M4 + c4];
    }
}

static __global__ void split_f32_multi_scalar(
        const float * src_f32, const split_f32_multi_args args, const int M_total, const int T) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    ggml_cuda_pdl_sync();
    ggml_cuda_pdl_lc();
    if (c >= M_total) {
        return;
    }
    int k = 0;
    while (k + 1 < args.n_mats && c >= args.row_end[k]) {
        ++k;
    }
    const int local_c = c - args.row_start[k];
    const int dst_m   = args.row_end[k] - args.row_start[k];
    float * dst       = args.dst[k];

    for (int t = blockIdx.y; t < T; t += gridDim.y) {
        dst[int64_t(t) * dst_m + local_c] = src_f32[int64_t(t) * M_total + c];
    }
}

void ggml_cuda_split_f32_multi(
        const float * src_f32, float * const * dsts, const int * row_ends,
        const int n_mats, const int M_total, const int T, cudaStream_t stream) {
    GGML_ASSERT(n_mats >= 2 && n_mats <= 8 && (M_total % 4) == 0);
    bool aligned16 = ((uintptr_t(src_f32) & 15) == 0);
    for (int k = 0; k < n_mats; ++k) {
        if ((uintptr_t(dsts[k]) & 15) != 0) {
            aligned16 = false;
        }
    }
    split_f32_multi_args args = {};
    args.n_mats = n_mats;
    int prev = 0;
    const int div = aligned16 ? 4 : 1;
    for (int k = 0; k < n_mats; ++k) {
        GGML_ASSERT((row_ends[k] % 4) == 0 && row_ends[k] > prev);
        args.dst[k]       = dsts[k];
        args.row_start[k] = prev / div;
        args.row_end[k]   = row_ends[k] / div;
        prev = row_ends[k];
    }
    GGML_ASSERT(prev == M_total);
    const int block_size = 256;
    const unsigned gy = (unsigned) std::min<int>(T, 65535);
    if (aligned16) {
        const int M4 = M_total / 4;
        const dim3 grid((unsigned) ((M4 + block_size - 1) / block_size), gy, 1);
        const ggml_cuda_kernel_launch_params params(grid, dim3(block_size, 1, 1), 0, stream);
        ggml_cuda_kernel_launch(split_f32_multi_vec4, params,
            reinterpret_cast<const float4 *>(src_f32), args, M4, T);
    } else {
        const dim3 grid((unsigned) ((M_total + block_size - 1) / block_size), gy, 1);
        const ggml_cuda_kernel_launch_params params(grid, dim3(block_size, 1, 1), 0, stream);
        ggml_cuda_kernel_launch(split_f32_multi_scalar, params,
            src_f32, args, M_total, T);
    }
}
#endif

// Fused relative-position bias for d_rel == 16 (with optional fused leading l2_clip on R):
//   dst[d, h, t] = dot(w[d, 0..15], r[0..15, h, t]) - sinks[h, t]  for d < n_ext
//   dst[n_ext, h, t] = -sinks[h, t]                                 for d == n_ext
// One warp per (32 distance slots, 4 heads, 1 token): loads 4 heads of R (+ optional l2_clip) & sinks into shared memory,
// reads each w[d, 0..15] once via float4, and reuses it across 4 heads.
template <bool has_clip, bool has_w, bool has_f>
static __global__ void rel_bias_f32_d16(
        const float * w, const float * r, const float * sinks,
        float * dst, const int n_ext, const int n_head,
        const float * clip_w, const float * clip_f,
        const int64_t clip_w_s1, const int64_t clip_w_s2, const int64_t clip_f_s2,
        const float clip_eps, const float clip_scale, const float clip_bias) {
    ggml_cuda_pdl_lc();
    constexpr int H_TILE = 4;

    __shared__ float4 s_r[H_TILE][4];
    __shared__ float  s_s[H_TILE];

    const int lane  = threadIdx.x;
    const int d     = blockIdx.x * 32 + lane;
    const int h0    = blockIdx.y * H_TILE;
    const int t     = blockIdx.z;
    const int n_out = n_ext + 1;

    ggml_cuda_pdl_sync();

    if constexpr (has_clip) {
        const int hh = lane >> 2;
        const int kk = lane & 3;
        const int h  = h0 + hh;
        float4 rv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (lane < H_TILE * 4 && h < n_head) {
            rv = reinterpret_cast<const float4 *>(r + ((int64_t) t * n_head + h) * 16)[kk];
            if constexpr (has_w) {
                const float4 cw = reinterpret_cast<const float4 *>(clip_w + t * clip_w_s2 + h * clip_w_s1)[kk];
                rv.x *= cw.x; rv.y *= cw.y; rv.z *= cw.z; rv.w *= cw.w;
            }
        }
        float ss = rv.x * rv.x + rv.y * rv.y + rv.z * rv.z + rv.w * rv.w;
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        if (lane < H_TILE * 4) {
            if (h < n_head) {
                const float l2 = rsqrtf(fmaxf(ss, clip_eps * clip_eps));
                float y0 = clip_scale * (l2 * rv.x) + clip_bias;
                float y1 = clip_scale * (l2 * rv.y) + clip_bias;
                float y2 = clip_scale * (l2 * rv.z) + clip_bias;
                float y3 = clip_scale * (l2 * rv.w) + clip_bias;
                if constexpr (has_f) {
                    const float fc = clip_f[t * clip_f_s2];
                    y0 *= fc; y1 *= fc; y2 *= fc; y3 *= fc;
                }
                s_r[hh][kk] = make_float4(y0, y1, y2, y3);
            } else {
                s_r[hh][kk] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
    } else {
        if (lane < H_TILE * 4) {
            const int hh = lane >> 2;
            const int kk = lane & 3;
            const int h  = h0 + hh;
            s_r[hh][kk] = (h < n_head)
                ? reinterpret_cast<const float4 *>(r + ((int64_t) t * n_head + h) * 16)[kk]
                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
    if (lane < H_TILE) {
        const int h = h0 + lane;
        s_s[lane] = (h < n_head) ? sinks[(int64_t) t * n_head + h] : 0.0f;
    }
    __syncthreads();

    if (d < n_ext) {
        const float4 * wd = reinterpret_cast<const float4 *>(w + (int64_t) d * 16);
        const float4 w0 = wd[0];
        const float4 w1 = wd[1];
        const float4 w2 = wd[2];
        const float4 w3 = wd[3];
#pragma unroll
        for (int hh = 0; hh < H_TILE; ++hh) {
            const int h = h0 + hh;
            if (h < n_head) {
                const float4 r0 = s_r[hh][0];
                const float4 r1 = s_r[hh][1];
                const float4 r2 = s_r[hh][2];
                const float4 r3 = s_r[hh][3];
                const float dot =
                    w0.x * r0.x + w0.y * r0.y + w0.z * r0.z + w0.w * r0.w +
                    w1.x * r1.x + w1.y * r1.y + w1.z * r1.z + w1.w * r1.w +
                    w2.x * r2.x + w2.y * r2.y + w2.z * r2.z + w2.w * r2.w +
                    w3.x * r3.x + w3.y * r3.y + w3.z * r3.z + w3.w * r3.w;
                dst[((int64_t) t * n_head + h) * n_out + d] = dot - s_s[hh];
            }
        }
    } else if (d == n_ext) {
#pragma unroll
        for (int hh = 0; hh < H_TILE; ++hh) {
            const int h = h0 + hh;
            if (h < n_head) {
                dst[((int64_t) t * n_head + h) * n_out + n_ext] = -s_s[hh];
            }
        }
    }
}

static __global__ void rel_bias_f32_generic(
        const float * w, const float * r, const float * sinks,
        float * dst, const int d_rel, const int n_ext, const int n_head) {
    ggml_cuda_pdl_lc();
    const int d     = blockIdx.x * blockDim.x + threadIdx.x;
    const int h     = blockIdx.y;
    const int t     = blockIdx.z;
    const int n_out = n_ext + 1;

    ggml_cuda_pdl_sync();
    if (d >= n_out) {
        return;
    }

    const float sink = sinks[(int64_t) t * n_head + h];
    float dot = 0.0f;
    if (d < n_ext) {
        const float * wd = w + (int64_t) d * d_rel;
        const float * rh = r + ((int64_t) t * n_head + h) * d_rel;
        for (int k = 0; k < d_rel; ++k) {
            dot += wd[k] * rh[k];
        }
    }
    dst[((int64_t) t * n_head + h) * n_out + d] = dot - sink;
}

void ggml_cuda_op_rel_bias(ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * r,
        const ggml_tensor * sinks, ggml_tensor * dst,
        bool has_clip, const ggml_tensor * clip_w,
        float clip_eps, float clip_scale, float clip_bias,
        const ggml_tensor * clip_f) {
    const int64_t d_rel  = w->ne[0];
    const int64_t n_ext  = w->ne[1];
    const int64_t n_head = r->ne[1];
    const int64_t T      = r->ne[2];

    GGML_ASSERT(w->type == GGML_TYPE_F32 && r->type == GGML_TYPE_F32 && sinks->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(w) && ggml_is_contiguous(r) && ggml_is_contiguous(sinks) && ggml_is_contiguous(dst));
    GGML_ASSERT(r->ne[0] == d_rel && dst->ne[0] == n_ext + 1 && dst->ne[1] == n_head && dst->ne[2] == T);
    GGML_ASSERT(T <= 65535 && n_head <= 65535);

    const bool fast_d16 = (d_rel == 16) && ((((uintptr_t) w->data | (uintptr_t) r->data) & 15) == 0) &&
            (!clip_w || (((uintptr_t) clip_w->data & 15) == 0 && (clip_w->nb[1] & 15) == 0 && (clip_w->nb[2] & 15) == 0));
    GGML_ASSERT(!has_clip || fast_d16);

    if (fast_d16) {
        const dim3 grid((int) ((n_ext + 1 + 31) / 32), (int) ((n_head + 3) / 4), (int) T);
        const ggml_cuda_kernel_launch_params params(grid, dim3(32, 1, 1), 0, ctx.stream());
        const float * cw_d  = clip_w ? (const float *) clip_w->data : nullptr;
        const float * cf_d  = clip_f ? (const float *) clip_f->data : nullptr;
        const int64_t cw_s1 = (clip_w && clip_w->ne[1] > 1) ? (clip_w->nb[1] / sizeof(float)) : 0;
        const int64_t cw_s2 = (clip_w && clip_w->ne[2] > 1) ? (clip_w->nb[2] / sizeof(float)) : 0;
        const int64_t cf_s2 = (clip_f && clip_f->ne[2] > 1) ? (clip_f->nb[2] / sizeof(float)) : 0;
        auto launch = [&](auto kernel) {
            ggml_cuda_kernel_launch(kernel, params,
                    (const float *) w->data, (const float *) r->data, (const float *) sinks->data, (float *) dst->data,
                    (int) n_ext, (int) n_head, cw_d, cf_d, cw_s1, cw_s2, cf_s2, clip_eps, clip_scale, clip_bias);
        };
        if (!has_clip) {
            launch(rel_bias_f32_d16<false, false, false>);
        } else if (clip_w && clip_f) {
            launch(rel_bias_f32_d16<true, true, true>);
        } else if (clip_w) {
            launch(rel_bias_f32_d16<true, true, false>);
        } else if (clip_f) {
            launch(rel_bias_f32_d16<true, false, true>);
        } else {
            launch(rel_bias_f32_d16<true, false, false>);
        }
    } else {
        const int block_size = 128;
        const dim3 grid((int) ((n_ext + 1 + block_size - 1) / block_size), (int) n_head, (int) T);
        const ggml_cuda_kernel_launch_params params(grid, dim3(block_size, 1, 1), 0, ctx.stream());
        ggml_cuda_kernel_launch(rel_bias_f32_generic, params,
                (const float *) w->data, (const float *) r->data, (const float *) sinks->data, (float *) dst->data,
                (int) d_rel, (int) n_ext, (int) n_head);
    }
}

// Vectorized float4 loop_ctrl_down: one block per (rank row, token), 128-bit coalesced loads.
template <int block_size, bool prefetch_w>
static __global__ void loop_ctrl_down_f32_vec4(
        const float * cur, const float * msg, const float * w,
        float * gate, const int n4,
        const int64_t cur_s1_4, const int64_t msg_s1_4, const int64_t w_s1_4, const int64_t gate_s1, const float eps) {
    ggml_cuda_pdl_lc();
    const int r   = blockIdx.x;
    const int t   = blockIdx.y;
    const int tid = threadIdx.x;

    const float4 * xc = reinterpret_cast<const float4 *>(cur) + t * cur_s1_4;
    const float4 * xm = reinterpret_cast<const float4 *>(msg) + t * msg_s1_4;
    const float4 * wc = reinterpret_cast<const float4 *>(w)   + r * w_s1_4;
    const float4 * wm = wc + n4;

    float2 ss = make_float2(0.0f, 0.0f);
    float2 dd = make_float2(0.0f, 0.0f);
    int i4 = tid;
    if constexpr (prefetch_w) {
        float4 a0 = {};
        float4 b0 = {};
        if (i4 < n4) {
            a0 = wc[i4];
            b0 = wm[i4];
        }
        ggml_cuda_pdl_sync();
        if (i4 < n4) {
            const float4 c = xc[i4];
            const float4 m = xm[i4];
            ss.x += c.x * c.x + c.y * c.y + c.z * c.z + c.w * c.w;
            ss.y += m.x * m.x + m.y * m.y + m.z * m.z + m.w * m.w;
            dd.x += a0.x * c.x + a0.y * c.y + a0.z * c.z + a0.w * c.w;
            dd.y += b0.x * m.x + b0.y * m.y + b0.z * m.z + b0.w * m.w;
            i4 += block_size;
        }
    } else {
        ggml_cuda_pdl_sync();
    }

    for (; i4 < n4; i4 += block_size) {
        const float4 c = xc[i4];
        const float4 m = xm[i4];
        const float4 a = wc[i4];
        const float4 b = wm[i4];
        ss.x += c.x * c.x + c.y * c.y + c.z * c.z + c.w * c.w;
        ss.y += m.x * m.x + m.y * m.y + m.z * m.z + m.w * m.w;
        dd.x += a.x * c.x + a.y * c.y + a.z * c.z + a.w * c.w;
        dd.y += b.x * m.x + b.y * m.y + b.z * m.z + b.w * m.w;
    }

    __shared__ float2 s_ss[32];
    __shared__ float2 s_dd[32];
    ss = block_reduce<block_reduce_method::SUM, block_size>(ss, s_ss);
    dd = block_reduce<block_reduce_method::SUM, block_size>(dd, s_dd);

    if (tid == 0) {
        const int n = n4 * 4;
        gate[t * gate_s1 + r] = rsqrtf(ss.x / n + eps) * dd.x + rsqrtf(ss.y / n + eps) * dd.y;
    }
}

// Multi-row (R_TILE=4) float4 loop_ctrl_down: computes 4 rank rows per CTA, cutting cur/msg loads and
// RMS_NORM block reductions by 4x and CTAs from 64*T to 16*T (single wave on T=8, 188 SMs!).
template <int block_size, bool prefetch_w>
static __global__ void loop_ctrl_down_r4_f32_vec4(
        const float * cur, const float * msg, const float * w,
        float * gate, const int n4, const int rank,
        const int64_t cur_s1_4, const int64_t msg_s1_4, const int64_t w_s1_4, const int64_t gate_s1, const float eps) {
    const int r0  = blockIdx.x * 4;
    const int t   = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    constexpr int nwarps = block_size / 32;

    const float4 * xc = reinterpret_cast<const float4 *>(cur) + (int64_t) t * cur_s1_4;
    const float4 * xm = reinterpret_cast<const float4 *>(msg) + (int64_t) t * msg_s1_4;
    const float4 * w0 = reinterpret_cast<const float4 *>(w)   + (int64_t) r0 * w_s1_4;
    const float4 * w1 = (r0 + 1 < rank) ? (w0 + 1 * w_s1_4) : w0;
    const float4 * w2 = (r0 + 2 < rank) ? (w0 + 2 * w_s1_4) : w0;
    const float4 * w3 = (r0 + 3 < rank) ? (w0 + 3 * w_s1_4) : w0;

    float2 ss = make_float2(0.0f, 0.0f);
    float2 dd[4] = { {0,0}, {0,0}, {0,0}, {0,0} };

    int i4 = tid;
    if constexpr (prefetch_w) {
        float4 uc0 = {}, vm0 = {}, uc1 = {}, vm1 = {}, uc2 = {}, vm2 = {}, uc3 = {}, vm3 = {};
        if (i4 < n4) {
            uc0 = w0[i4]; vm0 = w0[i4 + n4];
            uc1 = w1[i4]; vm1 = w1[i4 + n4];
            uc2 = w2[i4]; vm2 = w2[i4 + n4];
            uc3 = w3[i4]; vm3 = w3[i4 + n4];
        }
        ggml_cuda_pdl_sync();
        ggml_cuda_pdl_lc();
        if (i4 < n4) {
            const float4 c = xc[i4];
            const float4 m = xm[i4];
            ss.x += c.x * c.x + c.y * c.y + c.z * c.z + c.w * c.w;
            ss.y += m.x * m.x + m.y * m.y + m.z * m.z + m.w * m.w;
            dd[0].x += uc0.x * c.x + uc0.y * c.y + uc0.z * c.z + uc0.w * c.w;
            dd[0].y += vm0.x * m.x + vm0.y * m.y + vm0.z * m.z + vm0.w * m.w;
            dd[1].x += uc1.x * c.x + uc1.y * c.y + uc1.z * c.z + uc1.w * c.w;
            dd[1].y += vm1.x * m.x + vm1.y * m.y + vm1.z * m.z + vm1.w * m.w;
            dd[2].x += uc2.x * c.x + uc2.y * c.y + uc2.z * c.z + uc2.w * c.w;
            dd[2].y += vm2.x * m.x + vm2.y * m.y + vm2.z * m.z + vm2.w * m.w;
            dd[3].x += uc3.x * c.x + uc3.y * c.y + uc3.z * c.z + uc3.w * c.w;
            dd[3].y += vm3.x * m.x + vm3.y * m.y + vm3.z * m.z + vm3.w * m.w;
            i4 += block_size;
        }
    } else {
        ggml_cuda_pdl_sync();
        ggml_cuda_pdl_lc();
    }

    for (; i4 < n4; i4 += block_size) {
        const float4 c = xc[i4];
        const float4 m = xm[i4];
        ss.x += c.x * c.x + c.y * c.y + c.z * c.z + c.w * c.w;
        ss.y += m.x * m.x + m.y * m.y + m.z * m.z + m.w * m.w;
        const float4 uc0 = w0[i4], vm0 = w0[i4 + n4];
        const float4 uc1 = w1[i4], vm1 = w1[i4 + n4];
        const float4 uc2 = w2[i4], vm2 = w2[i4 + n4];
        const float4 uc3 = w3[i4], vm3 = w3[i4 + n4];
        dd[0].x += uc0.x * c.x + uc0.y * c.y + uc0.z * c.z + uc0.w * c.w;
        dd[0].y += vm0.x * m.x + vm0.y * m.y + vm0.z * m.z + vm0.w * m.w;
        dd[1].x += uc1.x * c.x + uc1.y * c.y + uc1.z * c.z + uc1.w * c.w;
        dd[1].y += vm1.x * m.x + vm1.y * m.y + vm1.z * m.z + vm1.w * m.w;
        dd[2].x += uc2.x * c.x + uc2.y * c.y + uc2.z * c.z + uc2.w * c.w;
        dd[2].y += vm2.x * m.x + vm2.y * m.y + vm2.z * m.z + vm2.w * m.w;
        dd[3].x += uc3.x * c.x + uc3.y * c.y + uc3.z * c.z + uc3.w * c.w;
        dd[3].y += vm3.x * m.x + vm3.y * m.y + vm3.z * m.z + vm3.w * m.w;
    }

    ss = warp_reduce_sum<32>(ss);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        dd[k] = warp_reduce_sum<32>(dd[k]);
    }
    __shared__ float2 s_ss[nwarps];
    __shared__ float2 s_dd[4][nwarps];
    if (lane == 0) {
        s_ss[warp] = ss;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            s_dd[k][warp] = dd[k];
        }
    }
    __syncthreads();
    if (tid == 0) {
        float2 tot_ss = make_float2(0.0f, 0.0f);
#pragma unroll
        for (int w_i = 0; w_i < nwarps; ++w_i) {
            tot_ss.x += s_ss[w_i].x;
            tot_ss.y += s_ss[w_i].y;
        }
        const int n = n4 * 4;
        const float rc = rsqrtf(tot_ss.x / n + eps);
        const float rm = rsqrtf(tot_ss.y / n + eps);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (r0 + k < rank) {
                float2 tot_dd = make_float2(0.0f, 0.0f);
#pragma unroll
                for (int w_i = 0; w_i < nwarps; ++w_i) {
                    tot_dd.x += s_dd[k][w_i].x;
                    tot_dd.y += s_dd[k][w_i].y;
                }
                gate[t * gate_s1 + r0 + k] = rc * tot_dd.x + rm * tot_dd.y;
            }
        }
    }
}

static __global__ void loop_ctrl_wd_f32_to_f16_check_kernel(
        const float * src, half * dst, const int64_t ne, uint32_t * out_of_range);

static __global__ void loop_ctrl_w_f32_to_bf16_check_kernel(
        const float * src, nv_bfloat16 * dst, const int64_t ne, uint32_t * non_exact) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < ne) {
        const float v = src[i];
        const uint32_t bits = __float_as_uint(v);
        if ((bits & 0xFFFFu) != 0u) {
            *non_exact = 1u;
        }
        dst[i] = __float2bfloat16(v);
    }
}

static __device__ __forceinline__ float4 loop_ctrl_unpack_bf16x4(const uint2 raw) {
    const nv_bfloat162 * b2 = reinterpret_cast<const nv_bfloat162 *>(&raw);
    const float2 lo = __bfloat1622float2(b2[0]);
    const float2 hi = __bfloat1622float2(b2[1]);
    return make_float4(lo.x, lo.y, hi.x, hi.y);
}

// Cache immutable F32 loop_ctrl weights in BF16 ONLY when every element is bit-exact BF16 (0 ULP),
// cutting DRAM bandwidth 2x on native-BF16 checkpoints (e.g. Inkling-2) with zero precision loss.
static nv_bfloat16 * ggml_cuda_loop_ctrl_get_bf16_weight(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * w,
        const int64_t ne,
        cudaStream_t stream) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(ctx, w, ne, stream);
    return nullptr;
#else
    if (!w || w->type != GGML_TYPE_F32 || !ggml_cuda_tensor_is_immutable_weights(w)) {
        return nullptr;
    }
    if (ctx.cached_weight_epoch != ggml_cuda_weight_buffer_epoch().load(std::memory_order_relaxed)) {
        return nullptr;
    }
    const ggml_backend_cuda_context::cached_weight_key key{w->data, nullptr, nullptr, ne, 2};
    auto it = ctx.loop_ctrl_wd_f16_cache.find(key);
    if (it != ctx.loop_ctrl_wd_f16_cache.end()) {
        ggml_backend_cuda_context::wait_cached_weight_ready(it->second.producer_stream, it->second.ready_event, stream);
        return reinterpret_cast<nv_bfloat16 *>(it->second.dev_ptr);
    }
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
            cap_status == cudaStreamCaptureStatusNone) {
        nv_bfloat16 * dev_w = nullptr;
        uint32_t * d_flag = nullptr;
        if (cudaMalloc(&dev_w, size_t(ne) * sizeof(nv_bfloat16)) == cudaSuccess &&
                cudaMalloc(&d_flag, sizeof(uint32_t)) == cudaSuccess) {
            CUDA_CHECK(cudaMemsetAsync(d_flag, 0, sizeof(uint32_t), stream));
            const int threads = 256;
            const int blocks  = int((ne + threads - 1) / threads);
            loop_ctrl_w_f32_to_bf16_check_kernel<<<blocks, threads, 0, stream>>>(
                (const float *) w->data, dev_w, ne, d_flag);
            CUDA_CHECK(cudaGetLastError());
            uint32_t h_flag = 1u;
            CUDA_CHECK(cudaMemcpyAsync(&h_flag, d_flag, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaFree(d_flag));
            if (h_flag == 0u) {
                ctx.loop_ctrl_wd_f16_cache.emplace(key, ggml_backend_cuda_context::cached_weight_entry{dev_w, nullptr, nullptr});
                return dev_w;
            }
            CUDA_CHECK(cudaFree(dev_w));
            ctx.loop_ctrl_wd_f16_cache.emplace(key, ggml_backend_cuda_context::cached_weight_entry{nullptr, nullptr, nullptr});
            return nullptr;
        }
        if (dev_w) { (void) cudaFree(dev_w); }
        if (d_flag) { (void) cudaFree(d_flag); }
    }
    return nullptr;
#endif
}

// Multi-row (R_TILE=4) BF16-weight loop_ctrl_down for T >= 2: 2x less weight bandwidth + 4x fewer cur/msg loads & reductions.
template <int block_size>
static __global__ void loop_ctrl_down_r4_bf16_vec4(
        const float * cur, const float * msg, const nv_bfloat16 * w_bf16,
        float * gate, const int n4, const int rank,
        const int64_t cur_s1_4, const int64_t msg_s1_4, const int64_t gate_s1, const float eps) {
    const int r0   = blockIdx.x * 4;
    const int t    = blockIdx.y;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    constexpr int nwarps = block_size / 32;

    const float4 * xc = reinterpret_cast<const float4 *>(cur) + (int64_t) t * cur_s1_4;
    const float4 * xm = reinterpret_cast<const float4 *>(msg) + (int64_t) t * msg_s1_4;
    const int64_t s_w2 = 2 * n4;
    const uint2 * w0 = reinterpret_cast<const uint2 *>(w_bf16) + (int64_t) r0 * s_w2;
    const uint2 * w1 = (r0 + 1 < rank) ? (w0 + 1 * s_w2) : w0;
    const uint2 * w2 = (r0 + 2 < rank) ? (w0 + 2 * s_w2) : w0;
    const uint2 * w3 = (r0 + 3 < rank) ? (w0 + 3 * s_w2) : w0;

    float2 ss = make_float2(0.0f, 0.0f);
    float2 dd[4] = { {0,0}, {0,0}, {0,0}, {0,0} };

    int i4 = tid;
    uint2 uc0_r = {}, vm0_r = {}, uc1_r = {}, vm1_r = {}, uc2_r = {}, vm2_r = {}, uc3_r = {}, vm3_r = {};
    if (i4 < n4) {
        uc0_r = w0[i4]; vm0_r = w0[i4 + n4];
        uc1_r = w1[i4]; vm1_r = w1[i4 + n4];
        uc2_r = w2[i4]; vm2_r = w2[i4 + n4];
        uc3_r = w3[i4]; vm3_r = w3[i4 + n4];
    }
    ggml_cuda_pdl_sync();
    ggml_cuda_pdl_lc();

    if (i4 < n4) {
        const float4 c = xc[i4];
        const float4 m = xm[i4];
        ss.x += c.x * c.x + c.y * c.y + c.z * c.z + c.w * c.w;
        ss.y += m.x * m.x + m.y * m.y + m.z * m.z + m.w * m.w;
        const float4 uc0 = loop_ctrl_unpack_bf16x4(uc0_r), vm0 = loop_ctrl_unpack_bf16x4(vm0_r);
        const float4 uc1 = loop_ctrl_unpack_bf16x4(uc1_r), vm1 = loop_ctrl_unpack_bf16x4(vm1_r);
        const float4 uc2 = loop_ctrl_unpack_bf16x4(uc2_r), vm2 = loop_ctrl_unpack_bf16x4(vm2_r);
        const float4 uc3 = loop_ctrl_unpack_bf16x4(uc3_r), vm3 = loop_ctrl_unpack_bf16x4(vm3_r);
        dd[0].x += uc0.x * c.x + uc0.y * c.y + uc0.z * c.z + uc0.w * c.w;
        dd[0].y += vm0.x * m.x + vm0.y * m.y + vm0.z * m.z + vm0.w * m.w;
        dd[1].x += uc1.x * c.x + uc1.y * c.y + uc1.z * c.z + uc1.w * c.w;
        dd[1].y += vm1.x * m.x + vm1.y * m.y + vm1.z * m.z + vm1.w * m.w;
        dd[2].x += uc2.x * c.x + uc2.y * c.y + uc2.z * c.z + uc2.w * c.w;
        dd[2].y += vm2.x * m.x + vm2.y * m.y + vm2.z * m.z + vm2.w * m.w;
        dd[3].x += uc3.x * c.x + uc3.y * c.y + uc3.z * c.z + uc3.w * c.w;
        dd[3].y += vm3.x * m.x + vm3.y * m.y + vm3.z * m.z + vm3.w * m.w;
        i4 += block_size;
    }
    for (; i4 < n4; i4 += block_size) {
        const float4 c = xc[i4];
        const float4 m = xm[i4];
        ss.x += c.x * c.x + c.y * c.y + c.z * c.z + c.w * c.w;
        ss.y += m.x * m.x + m.y * m.y + m.z * m.z + m.w * m.w;
        const float4 uc0 = loop_ctrl_unpack_bf16x4(w0[i4]), vm0 = loop_ctrl_unpack_bf16x4(w0[i4 + n4]);
        const float4 uc1 = loop_ctrl_unpack_bf16x4(w1[i4]), vm1 = loop_ctrl_unpack_bf16x4(w1[i4 + n4]);
        const float4 uc2 = loop_ctrl_unpack_bf16x4(w2[i4]), vm2 = loop_ctrl_unpack_bf16x4(w2[i4 + n4]);
        const float4 uc3 = loop_ctrl_unpack_bf16x4(w3[i4]), vm3 = loop_ctrl_unpack_bf16x4(w3[i4 + n4]);
        dd[0].x += uc0.x * c.x + uc0.y * c.y + uc0.z * c.z + uc0.w * c.w;
        dd[0].y += vm0.x * m.x + vm0.y * m.y + vm0.z * m.z + vm0.w * m.w;
        dd[1].x += uc1.x * c.x + uc1.y * c.y + uc1.z * c.z + uc1.w * c.w;
        dd[1].y += vm1.x * m.x + vm1.y * m.y + vm1.z * m.z + vm1.w * m.w;
        dd[2].x += uc2.x * c.x + uc2.y * c.y + uc2.z * c.z + uc2.w * c.w;
        dd[2].y += vm2.x * m.x + vm2.y * m.y + vm2.z * m.z + vm2.w * m.w;
        dd[3].x += uc3.x * c.x + uc3.y * c.y + uc3.z * c.z + uc3.w * c.w;
        dd[3].y += vm3.x * m.x + vm3.y * m.y + vm3.z * m.z + vm3.w * m.w;
    }

    ss = warp_reduce_sum<32>(ss);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        dd[k] = warp_reduce_sum<32>(dd[k]);
    }
    __shared__ float2 s_ss[nwarps];
    __shared__ float2 s_dd[4][nwarps];
    if (lane == 0) {
        s_ss[warp] = ss;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            s_dd[k][warp] = dd[k];
        }
    }
    __syncthreads();
    if (tid == 0) {
        float2 tot_ss = make_float2(0.0f, 0.0f);
#pragma unroll
        for (int w_i = 0; w_i < nwarps; ++w_i) {
            tot_ss.x += s_ss[w_i].x;
            tot_ss.y += s_ss[w_i].y;
        }
        const int n = n4 * 4;
        const float rc = rsqrtf(tot_ss.x / n + eps);
        const float rm = rsqrtf(tot_ss.y / n + eps);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (r0 + k < rank) {
                float2 tot_dd = make_float2(0.0f, 0.0f);
#pragma unroll
                for (int w_i = 0; w_i < nwarps; ++w_i) {
                    tot_dd.x += s_dd[k][w_i].x;
                    tot_dd.y += s_dd[k][w_i].y;
                }
                gate[(int64_t) t * gate_s1 + r0 + k] = rc * tot_dd.x + rm * tot_dd.y;
            }
        }
    }
}


// FP16-weight loop_ctrl_down for T >= 2 (reuses ctx.loop_ctrl_wd_f16_cache from prefill: 2x less weight bandwidth!).
template <int block_size>
static __global__ void loop_ctrl_down_f16_vec4(
        const float * cur, const float * msg, const half * w_f16,
        float * gate, const int n4,
        const int64_t cur_s1_4, const int64_t msg_s1_4, const int64_t gate_s1, const float eps) {
    const int r   = blockIdx.x;
    const int t   = blockIdx.y;
    const int tid = threadIdx.x;

    const float4 * xc = reinterpret_cast<const float4 *>(cur) + (int64_t) t * cur_s1_4;
    const float4 * xm = reinterpret_cast<const float4 *>(msg) + (int64_t) t * msg_s1_4;
    const half2  * wc = reinterpret_cast<const half2 *>(w_f16) + (int64_t) r * (n4 * 4);
    const half2  * wm = wc + n4 * 2;

    float2 ss = make_float2(0.0f, 0.0f);
    float2 dd = make_float2(0.0f, 0.0f);
    int i4 = tid;
    uint2 a0_raw = {}, b0_raw = {};
    if (i4 < n4) {
        a0_raw = reinterpret_cast<const uint2 *>(wc)[i4];
        b0_raw = reinterpret_cast<const uint2 *>(wm)[i4];
    }
    ggml_cuda_pdl_sync();
    ggml_cuda_pdl_lc();
    if (i4 < n4) {
        const float4 c = xc[i4];
        const float4 m = xm[i4];
        const half2 * ah = reinterpret_cast<const half2 *>(&a0_raw);
        const half2 * bh = reinterpret_cast<const half2 *>(&b0_raw);
        const float2 a0 = __half22float2(ah[0]);
        const float2 a1 = __half22float2(ah[1]);
        const float2 b0 = __half22float2(bh[0]);
        const float2 b1 = __half22float2(bh[1]);
        ss.x += c.x * c.x + c.y * c.y + c.z * c.z + c.w * c.w;
        ss.y += m.x * m.x + m.y * m.y + m.z * m.z + m.w * m.w;
        dd.x += a0.x * c.x + a0.y * c.y + a1.x * c.z + a1.y * c.w;
        dd.y += b0.x * m.x + b0.y * m.y + b1.x * m.z + b1.y * m.w;
        i4 += block_size;
    }
    for (; i4 < n4; i4 += block_size) {
        const float4 c = xc[i4];
        const float4 m = xm[i4];
        const uint2 ar = reinterpret_cast<const uint2 *>(wc)[i4];
        const uint2 br = reinterpret_cast<const uint2 *>(wm)[i4];
        const half2 * ah = reinterpret_cast<const half2 *>(&ar);
        const half2 * bh = reinterpret_cast<const half2 *>(&br);
        const float2 a0 = __half22float2(ah[0]);
        const float2 a1 = __half22float2(ah[1]);
        const float2 b0 = __half22float2(bh[0]);
        const float2 b1 = __half22float2(bh[1]);
        ss.x += c.x * c.x + c.y * c.y + c.z * c.z + c.w * c.w;
        ss.y += m.x * m.x + m.y * m.y + m.z * m.z + m.w * m.w;
        dd.x += a0.x * c.x + a0.y * c.y + a1.x * c.z + a1.y * c.w;
        dd.y += b0.x * m.x + b0.y * m.y + b1.x * m.z + b1.y * m.w;
    }

    __shared__ float2 s_ss[32];
    __shared__ float2 s_dd[32];
    ss = block_reduce<block_reduce_method::SUM, block_size>(ss, s_ss);
    dd = block_reduce<block_reduce_method::SUM, block_size>(dd, s_dd);

    if (tid == 0) {
        const int n = n4 * 4;
        gate[t * gate_s1 + r] = rsqrtf(ss.x / n + eps) * dd.x + rsqrtf(ss.y / n + eps) * dd.y;
    }
}

// Vectorized float4 loop_ctrl_up: zero-smem L1-cached gate vector, 16-lane zero-loop for rank=64 (rank4==16)
// with pre-pdl_sync static weight prefetch so wg/wf loads overlap behind loop_ctrl_down.
template <int SUBWARP, bool prefetch_w>
static __global__ void loop_ctrl_up_f32_vec4(
        const float * cur, const float * msg, const float * gate,
        const float * wg, const float * wf, float * dst,
        const int n, const int rank4, const int64_t cur_s1, const int64_t msg_s1, const int64_t gate_s1_4,
        const int64_t wg_s1_4, const int64_t wf_s1_4, const int64_t dst_s1) {
    ggml_cuda_pdl_lc();

    const int tid    = threadIdx.x;
    const int t      = blockIdx.y;
    const int n_rows = blockDim.x / SUBWARP;
    const int row_id = tid / SUBWARP;
    const int lane   = tid % SUBWARP;
    const int i      = blockIdx.x * n_rows + row_id;

    if (i >= n) {
        return;
    }

    const float4 * gt4 = reinterpret_cast<const float4 *>(gate) + t * gate_s1_4;
    const float4 * wgi = reinterpret_cast<const float4 *>(wg)   + i * wg_s1_4;
    const float4 * wfi = reinterpret_cast<const float4 *>(wf)   + i * wf_s1_4;

    float g = 0.0f;
    float f = 0.0f;
    int k4 = lane;
    if constexpr (prefetch_w) {
        float4 vg0 = {};
        float4 vf0 = {};
        if (k4 < rank4) {
            vg0 = wgi[k4];
            vf0 = wfi[k4];
        }
        ggml_cuda_pdl_sync();
        if (k4 < rank4) {
            const float4 x = gt4[k4];
            g += vg0.x * x.x + vg0.y * x.y + vg0.z * x.z + vg0.w * x.w;
            f += vf0.x * x.x + vf0.y * x.y + vf0.z * x.z + vf0.w * x.w;
            k4 += SUBWARP;
        }
    } else {
        ggml_cuda_pdl_sync();
    }
    for (; k4 < rank4; k4 += SUBWARP) {
        const float4 x  = gt4[k4];
        const float4 vg = wgi[k4];
        const float4 vf = wfi[k4];
        g += vg.x * x.x + vg.y * x.y + vg.z * x.z + vg.w * x.w;
        f += vf.x * x.x + vf.y * x.y + vf.z * x.z + vf.w * x.w;
    }

#pragma unroll
    for (int off = SUBWARP / 2; off >= 1; off >>= 1) {
        g += __shfl_xor_sync(0xffffffff, g, off, SUBWARP);
        f += __shfl_xor_sync(0xffffffff, f, off, SUBWARP);
    }

    if (lane == 0) {
        const float c = cur[t * cur_s1 + i];
        const float m = msg[t * msg_s1 + i];
        const float a = __fsub_rn(c, __fmul_rn(tanhf(f), c));
        dst[t * dst_s1 + i] = __fadd_rn(a, __fmul_rn(tanhf(g), m));
    }
}

// Split-K=3 zero-loop loop_ctrl_down for T == 1 (3*rank = 192 CTAs on 188 SMs, 1 float4/thread when n4 <= 576).
template <int block_size, bool prefetch_w>
static __global__ void loop_ctrl_down_split3_f32_vec4(
        const float * cur, const float * msg, const float * w,
        float4 * part, const int n4, const int chunk4,
        const int64_t w_s1_4, const int rank) {
    ggml_cuda_pdl_lc();
    constexpr int NW = block_size / WARP_SIZE;
    const int r    = blockIdx.x;
    const int s    = blockIdx.y;
    const int tid  = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int warp = tid / WARP_SIZE;

    const int i4 = s * chunk4 + tid;
    const bool active = (tid < chunk4) && (i4 < n4);

    const float4 * xc = reinterpret_cast<const float4 *>(cur);
    const float4 * xm = reinterpret_cast<const float4 *>(msg);
    const float4 * wc = reinterpret_cast<const float4 *>(w) + (int64_t) r * w_s1_4;
    const float4 * wm = wc + n4;

    float sx = 0.0f, sy = 0.0f, dx = 0.0f, dy = 0.0f;
    if constexpr (prefetch_w) {
        float4 a0 = {}, b0 = {};
        if (active) {
            a0 = wc[i4];
            b0 = wm[i4];
        }
        ggml_cuda_pdl_sync();
        if (active) {
            const float4 c = xc[i4];
            const float4 m = xm[i4];
            sx = c.x * c.x + c.y * c.y + c.z * c.z + c.w * c.w;
            sy = m.x * m.x + m.y * m.y + m.z * m.z + m.w * m.w;
            dx = a0.x * c.x + a0.y * c.y + a0.z * c.z + a0.w * c.w;
            dy = b0.x * m.x + b0.y * m.y + b0.z * m.z + b0.w * m.w;
        }
    } else {
        ggml_cuda_pdl_sync();
        if (active) {
            const float4 c = xc[i4];
            const float4 m = xm[i4];
            const float4 a = wc[i4];
            const float4 b = wm[i4];
            sx = c.x * c.x + c.y * c.y + c.z * c.z + c.w * c.w;
            sy = m.x * m.x + m.y * m.y + m.z * m.z + m.w * m.w;
            dx = a.x * c.x + a.y * c.y + a.z * c.z + a.w * c.w;
            dy = b.x * m.x + b.y * m.y + b.z * m.z + b.w * m.w;
        }
    }

    __shared__ float4 s_w[NW];
    sx = warp_reduce_sum(sx);
    sy = warp_reduce_sum(sy);
    dx = warp_reduce_sum(dx);
    dy = warp_reduce_sum(dy);
    if (lane == 0) {
        s_w[warp] = make_float4(sx, sy, dx, dy);
    }
    __syncthreads();
    if (tid == 0) {
        float4 tot = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int w_i = 0; w_i < NW; ++w_i) {
            tot.x += s_w[w_i].x;
            tot.y += s_w[w_i].y;
            tot.z += s_w[w_i].z;
            tot.w += s_w[w_i].w;
        }
        part[s * rank + r] = tot;
    }
}

// Companion loop_ctrl_up for Split-K=3 (T == 1, rank == 64): reduces 3 partials into s_gate[64] inline
// while overlapping wg/wf pre-pdl_sync loads behind loop_ctrl_down_split3.
template <bool prefetch_w>
static __global__ void loop_ctrl_up_split3_f32_vec4(
        const float * cur, const float * msg, const float4 * part,
        const float * wg, const float * wf, float * gate_dst, float * dst,
        const int n, const float eps,
        const int64_t wg_s1_4, const int64_t wf_s1_4) {
    ggml_cuda_pdl_lc();
    constexpr int SUBWARP = 16;

    const int tid    = threadIdx.x;
    const int n_rows = blockDim.x / SUBWARP;
    const int row_id = tid / SUBWARP;
    const int lane   = tid % SUBWARP;
    const int i      = blockIdx.x * n_rows + row_id;
    const bool row_active = i < n;

    __shared__ float s_gate[64];

    const float4 * wgi = reinterpret_cast<const float4 *>(wg) + (int64_t) i * wg_s1_4;
    const float4 * wfi = reinterpret_cast<const float4 *>(wf) + (int64_t) i * wf_s1_4;

    float4 vg0 = {}, vf0 = {};
    if constexpr (prefetch_w) {
        if (row_active) {
            vg0 = wgi[lane];
            vf0 = wfi[lane];
        }
    }

    ggml_cuda_pdl_sync();

    if (tid < 64) {
        const float4 p0 = part[tid];
        const float4 p1 = part[64 + tid];
        const float4 p2 = part[128 + tid];
        const float ssx = p0.x + p1.x + p2.x;
        const float ssy = p0.y + p1.y + p2.y;
        const float ddx = p0.z + p1.z + p2.z;
        const float ddy = p0.w + p1.w + p2.w;
        const float gv  = rsqrtf(ssx / n + eps) * ddx + rsqrtf(ssy / n + eps) * ddy;
        s_gate[tid] = gv;
        if (blockIdx.x == 0 && gate_dst != nullptr) {
            gate_dst[tid] = gv;
        }
    }
    __syncthreads();

    if (!row_active) {
        return;
    }
    if constexpr (!prefetch_w) {
        vg0 = wgi[lane];
        vf0 = wfi[lane];
    }

    const float4 x = reinterpret_cast<const float4 *>(s_gate)[lane];
    float g = vg0.x * x.x + vg0.y * x.y + vg0.z * x.z + vg0.w * x.w;
    float f = vf0.x * x.x + vf0.y * x.y + vf0.z * x.z + vf0.w * x.w;

#pragma unroll
    for (int off = SUBWARP / 2; off >= 1; off >>= 1) {
        g += __shfl_xor_sync(0xffffffff, g, off, SUBWARP);
        f += __shfl_xor_sync(0xffffffff, f, off, SUBWARP);
    }

    if (lane == 0) {
        const float c = cur[i];
        const float m = msg[i];
        const float a = __fsub_rn(c, __fmul_rn(tanhf(f), c));
        dst[i] = __fadd_rn(a, __fmul_rn(tanhf(g), m));
    }
}

struct loop_ctrl_batch3_args {
    const float * cur[3];
    const float * msg[3];
    const float * wd[3];
    const float * wg[3];
    const float * wf[3];
    const nv_bfloat16 * wd_bf16[3];
    const nv_bfloat16 * wg_bf16[3];
    const nv_bfloat16 * wf_bf16[3];
    const float * norm_w[3];
    float       * gate_tmp;
    float       * ctrl_dst[3];
    float       * norm_dst[3];
    int64_t       cur_s1[3];
    int64_t       msg_s1[3];
    int64_t       wd_s1[3];
    int64_t       wg_s1[3];
    int64_t       wf_s1[3];
    int64_t       ctrl_dst_s1[3];
    int64_t       norm_dst_s1[3];
    int           n;
    int           n4;
    int           rank;
    int           rank4;
    int           T;
    float         eps;
    float         norm_eps;
};

template <int block_size, bool prefetch_w>
static __global__ void loop_ctrl_down_batch3_f32_vec4(const loop_ctrl_batch3_args a) {
    ggml_cuda_pdl_lc();
    const int r   = blockIdx.x;
    const int j   = blockIdx.y;
    const int t   = blockIdx.z;
    const int tid = threadIdx.x;

    const float * p_cur = j == 0 ? a.cur[0] : (j == 1 ? a.cur[1] : a.cur[2]);
    const float * p_msg = j == 0 ? a.msg[0] : (j == 1 ? a.msg[1] : a.msg[2]);
    const float * p_wd  = j == 0 ? a.wd[0]  : (j == 1 ? a.wd[1]  : a.wd[2]);
    const int64_t s_cur = j == 0 ? a.cur_s1[0] : (j == 1 ? a.cur_s1[1] : a.cur_s1[2]);
    const int64_t s_msg = j == 0 ? a.msg_s1[0] : (j == 1 ? a.msg_s1[1] : a.msg_s1[2]);
    const int64_t s_wd  = j == 0 ? a.wd_s1[0]  : (j == 1 ? a.wd_s1[1]  : a.wd_s1[2]);

    const float4 * xc = reinterpret_cast<const float4 *>(p_cur) + t * (s_cur / 4);
    const float4 * xm = reinterpret_cast<const float4 *>(p_msg) + t * (s_msg / 4);
    const float4 * wc = reinterpret_cast<const float4 *>(p_wd)  + r * (s_wd / 4);
    const float4 * wm = wc + a.n4;

    float2 ss = make_float2(0.0f, 0.0f);
    float2 dd = make_float2(0.0f, 0.0f);
    int i4 = tid;
    if constexpr (prefetch_w) {
        float4 u0 = {};
        float4 v0 = {};
        if (i4 < a.n4) {
            u0 = wc[i4];
            v0 = wm[i4];
        }
        ggml_cuda_pdl_sync();
        if (i4 < a.n4) {
            const float4 c = xc[i4];
            const float4 m = xm[i4];
            ss.x += c.x * c.x + c.y * c.y + c.z * c.z + c.w * c.w;
            ss.y += m.x * m.x + m.y * m.y + m.z * m.z + m.w * m.w;
            dd.x += u0.x * c.x + u0.y * c.y + u0.z * c.z + u0.w * c.w;
            dd.y += v0.x * m.x + v0.y * m.y + v0.z * m.z + v0.w * m.w;
            i4 += block_size;
        }
    } else {
        ggml_cuda_pdl_sync();
    }

    for (; i4 < a.n4; i4 += block_size) {
        const float4 c = xc[i4];
        const float4 m = xm[i4];
        const float4 u = wc[i4];
        const float4 v = wm[i4];
        ss.x += c.x * c.x + c.y * c.y + c.z * c.z + c.w * c.w;
        ss.y += m.x * m.x + m.y * m.y + m.z * m.z + m.w * m.w;
        dd.x += u.x * c.x + u.y * c.y + u.z * c.z + u.w * c.w;
        dd.y += v.x * m.x + v.y * m.y + v.z * m.z + v.w * m.w;
    }

    __shared__ float2 s_ss[32];
    __shared__ float2 s_dd[32];
    ss = block_reduce<block_reduce_method::SUM, block_size>(ss, s_ss);
    dd = block_reduce<block_reduce_method::SUM, block_size>(dd, s_dd);

    if (tid == 0) {
        a.gate_tmp[(j * a.T + t) * a.rank + r] = rsqrtf(ss.x / a.n + a.eps) * dd.x + rsqrtf(ss.y / a.n + a.eps) * dd.y;
    }
}

// Multi-row (R_TILE=4) float4 loop_ctrl_down_batch3: 16*3*8 = 384 CTAs (2 waves on 188 SMs vs 1536 CTAs = 8 waves!),
// 4x fewer cur/msg loads and 4x fewer RMS_NORM reductions.
template <int block_size, bool prefetch_w>
static __global__ void loop_ctrl_down_batch3_r4_f32_vec4(const loop_ctrl_batch3_args a) {
    const int r0   = blockIdx.x * 4;
    const int j    = blockIdx.y;
    const int t    = blockIdx.z;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    constexpr int nwarps = block_size / 32;

    const float * p_cur = j == 0 ? a.cur[0] : (j == 1 ? a.cur[1] : a.cur[2]);
    const float * p_msg = j == 0 ? a.msg[0] : (j == 1 ? a.msg[1] : a.msg[2]);
    const float * p_wd  = j == 0 ? a.wd[0]  : (j == 1 ? a.wd[1]  : a.wd[2]);
    const int64_t s_cur = j == 0 ? a.cur_s1[0] : (j == 1 ? a.cur_s1[1] : a.cur_s1[2]);
    const int64_t s_msg = j == 0 ? a.msg_s1[0] : (j == 1 ? a.msg_s1[1] : a.msg_s1[2]);
    const int64_t s_wd4 = (j == 0 ? a.wd_s1[0] : (j == 1 ? a.wd_s1[1] : a.wd_s1[2])) / 4;

    const float4 * xc = reinterpret_cast<const float4 *>(p_cur) + (int64_t) t * (s_cur / 4);
    const float4 * xm = reinterpret_cast<const float4 *>(p_msg) + (int64_t) t * (s_msg / 4);
    const float4 * w0 = reinterpret_cast<const float4 *>(p_wd)  + (int64_t) r0 * s_wd4;
    const float4 * w1 = (r0 + 1 < a.rank) ? (w0 + 1 * s_wd4) : w0;
    const float4 * w2 = (r0 + 2 < a.rank) ? (w0 + 2 * s_wd4) : w0;
    const float4 * w3 = (r0 + 3 < a.rank) ? (w0 + 3 * s_wd4) : w0;

    float2 ss = make_float2(0.0f, 0.0f);
    float2 dd[4] = { {0,0}, {0,0}, {0,0}, {0,0} };
    int i4 = tid;
    if constexpr (prefetch_w) {
        float4 uc0 = {}, vm0 = {}, uc1 = {}, vm1 = {}, uc2 = {}, vm2 = {}, uc3 = {}, vm3 = {};
        if (i4 < a.n4) {
            uc0 = w0[i4]; vm0 = w0[i4 + a.n4];
            uc1 = w1[i4]; vm1 = w1[i4 + a.n4];
            uc2 = w2[i4]; vm2 = w2[i4 + a.n4];
            uc3 = w3[i4]; vm3 = w3[i4 + a.n4];
        }
        ggml_cuda_pdl_sync();
        ggml_cuda_pdl_lc();
        if (i4 < a.n4) {
            const float4 c = xc[i4];
            const float4 m = xm[i4];
            ss.x += c.x * c.x + c.y * c.y + c.z * c.z + c.w * c.w;
            ss.y += m.x * m.x + m.y * m.y + m.z * m.z + m.w * m.w;
            dd[0].x += uc0.x * c.x + uc0.y * c.y + uc0.z * c.z + uc0.w * c.w;
            dd[0].y += vm0.x * m.x + vm0.y * m.y + vm0.z * m.z + vm0.w * m.w;
            dd[1].x += uc1.x * c.x + uc1.y * c.y + uc1.z * c.z + uc1.w * c.w;
            dd[1].y += vm1.x * m.x + vm1.y * m.y + vm1.z * m.z + vm1.w * m.w;
            dd[2].x += uc2.x * c.x + uc2.y * c.y + uc2.z * c.z + uc2.w * c.w;
            dd[2].y += vm2.x * m.x + vm2.y * m.y + vm2.z * m.z + vm2.w * m.w;
            dd[3].x += uc3.x * c.x + uc3.y * c.y + uc3.z * c.z + uc3.w * c.w;
            dd[3].y += vm3.x * m.x + vm3.y * m.y + vm3.z * m.z + vm3.w * m.w;
            i4 += block_size;
        }
    } else {
        ggml_cuda_pdl_sync();
        ggml_cuda_pdl_lc();
    }

    for (; i4 < a.n4; i4 += block_size) {
        const float4 c = xc[i4];
        const float4 m = xm[i4];
        ss.x += c.x * c.x + c.y * c.y + c.z * c.z + c.w * c.w;
        ss.y += m.x * m.x + m.y * m.y + m.z * m.z + m.w * m.w;
        const float4 uc0 = w0[i4], vm0 = w0[i4 + a.n4];
        const float4 uc1 = w1[i4], vm1 = w1[i4 + a.n4];
        const float4 uc2 = w2[i4], vm2 = w2[i4 + a.n4];
        const float4 uc3 = w3[i4], vm3 = w3[i4 + a.n4];
        dd[0].x += uc0.x * c.x + uc0.y * c.y + uc0.z * c.z + uc0.w * c.w;
        dd[0].y += vm0.x * m.x + vm0.y * m.y + vm0.z * m.z + vm0.w * m.w;
        dd[1].x += uc1.x * c.x + uc1.y * c.y + uc1.z * c.z + uc1.w * c.w;
        dd[1].y += vm1.x * m.x + vm1.y * m.y + vm1.z * m.z + vm1.w * m.w;
        dd[2].x += uc2.x * c.x + uc2.y * c.y + uc2.z * c.z + uc2.w * c.w;
        dd[2].y += vm2.x * m.x + vm2.y * m.y + vm2.z * m.z + vm2.w * m.w;
        dd[3].x += uc3.x * c.x + uc3.y * c.y + uc3.z * c.z + uc3.w * c.w;
        dd[3].y += vm3.x * m.x + vm3.y * m.y + vm3.z * m.z + vm3.w * m.w;
    }

    ss = warp_reduce_sum<32>(ss);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        dd[k] = warp_reduce_sum<32>(dd[k]);
    }
    __shared__ float2 s_ss[nwarps];
    __shared__ float2 s_dd[4][nwarps];
    if (lane == 0) {
        s_ss[warp] = ss;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            s_dd[k][warp] = dd[k];
        }
    }
    __syncthreads();
    if (tid == 0) {
        float2 tot_ss = make_float2(0.0f, 0.0f);
#pragma unroll
        for (int w_i = 0; w_i < nwarps; ++w_i) {
            tot_ss.x += s_ss[w_i].x;
            tot_ss.y += s_ss[w_i].y;
        }
        const float rc = rsqrtf(tot_ss.x / a.n + a.eps);
        const float rm = rsqrtf(tot_ss.y / a.n + a.eps);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (r0 + k < a.rank) {
                float2 tot_dd = make_float2(0.0f, 0.0f);
#pragma unroll
                for (int w_i = 0; w_i < nwarps; ++w_i) {
                    tot_dd.x += s_dd[k][w_i].x;
                    tot_dd.y += s_dd[k][w_i].y;
                }
                a.gate_tmp[(j * a.T + t) * a.rank + r0 + k] = rc * tot_dd.x + rm * tot_dd.y;
            }
        }
    }
}

template <int SUBWARP, bool prefetch_w>
static __global__ void loop_ctrl_up_batch3_f32_vec4(const loop_ctrl_batch3_args a) {
    ggml_cuda_pdl_lc();

    const int tid    = threadIdx.x;
    const int j      = blockIdx.y;
    const int t      = blockIdx.z;
    const int n_rows = blockDim.x / SUBWARP;
    const int row_id = tid / SUBWARP;
    const int lane   = tid % SUBWARP;
    const int i      = blockIdx.x * n_rows + row_id;

    if (i >= a.n) {
        return;
    }

    const float * p_wg   = j == 0 ? a.wg[0]       : (j == 1 ? a.wg[1]       : a.wg[2]);
    const float * p_wf   = j == 0 ? a.wf[0]       : (j == 1 ? a.wf[1]       : a.wf[2]);
    const int64_t s_wg   = j == 0 ? a.wg_s1[0]    : (j == 1 ? a.wg_s1[1]    : a.wg_s1[2]);
    const int64_t s_wf   = j == 0 ? a.wf_s1[0]    : (j == 1 ? a.wf_s1[1]    : a.wf_s1[2]);
    const float * p_cur  = j == 0 ? a.cur[0]      : (j == 1 ? a.cur[1]      : a.cur[2]);
    const float * p_msg  = j == 0 ? a.msg[0]      : (j == 1 ? a.msg[1]      : a.msg[2]);
    const int64_t s_cur  = j == 0 ? a.cur_s1[0]   : (j == 1 ? a.cur_s1[1]   : a.cur_s1[2]);
    const int64_t s_msg  = j == 0 ? a.msg_s1[0]   : (j == 1 ? a.msg_s1[1]   : a.msg_s1[2]);
    float       * p_dst  = j == 0 ? a.ctrl_dst[0] : (j == 1 ? a.ctrl_dst[1] : a.ctrl_dst[2]);
    const int64_t s_dst  = j == 0 ? a.ctrl_dst_s1[0] : (j == 1 ? a.ctrl_dst_s1[1] : a.ctrl_dst_s1[2]);

    const float4 * gt4 = reinterpret_cast<const float4 *>(a.gate_tmp) + (j * a.T + t) * a.rank4;
    const float4 * wgi = reinterpret_cast<const float4 *>(p_wg) + i * (s_wg / 4);
    const float4 * wfi = reinterpret_cast<const float4 *>(p_wf) + i * (s_wf / 4);

    float g = 0.0f;
    float f = 0.0f;
    int k4 = lane;
    if constexpr (prefetch_w) {
        float4 vg0 = {};
        float4 vf0 = {};
        if (k4 < a.rank4) {
            vg0 = wgi[k4];
            vf0 = wfi[k4];
        }
        ggml_cuda_pdl_sync();
        if (k4 < a.rank4) {
            const float4 x = gt4[k4];
            g += vg0.x * x.x + vg0.y * x.y + vg0.z * x.z + vg0.w * x.w;
            f += vf0.x * x.x + vf0.y * x.y + vf0.z * x.z + vf0.w * x.w;
            k4 += SUBWARP;
        }
    } else {
        ggml_cuda_pdl_sync();
    }
    for (; k4 < a.rank4; k4 += SUBWARP) {
        const float4 x  = gt4[k4];
        const float4 vg = wgi[k4];
        const float4 vf = wfi[k4];
        g += vg.x * x.x + vg.y * x.y + vg.z * x.z + vg.w * x.w;
        f += vf.x * x.x + vf.y * x.y + vf.z * x.z + vf.w * x.w;
    }

#pragma unroll
    for (int off = SUBWARP / 2; off >= 1; off >>= 1) {
        g += __shfl_xor_sync(0xffffffff, g, off, SUBWARP);
        f += __shfl_xor_sync(0xffffffff, f, off, SUBWARP);
    }

    if (lane == 0) {
        const float c = p_cur[t * s_cur + i];
        const float m = p_msg[t * s_msg + i];
        const float v = __fsub_rn(c, __fmul_rn(tanhf(f), c));
        p_dst[t * s_dst + i] = __fadd_rn(v, __fmul_rn(tanhf(g), m));
    }
}

// Multi-row (R_TILE=4) BF16-weight loop_ctrl_down_batch3 for T >= 2: 2x less weight bandwidth + 4x fewer cur/msg loads.
template <int block_size>
static __global__ void loop_ctrl_down_batch3_r4_bf16_vec4(const loop_ctrl_batch3_args a) {
    const int r0   = blockIdx.x * 4;
    const int j    = blockIdx.y;
    const int t    = blockIdx.z;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    constexpr int nwarps = block_size / 32;

    const float       * p_cur = j == 0 ? a.cur[0]     : (j == 1 ? a.cur[1]     : a.cur[2]);
    const float       * p_msg = j == 0 ? a.msg[0]     : (j == 1 ? a.msg[1]     : a.msg[2]);
    const nv_bfloat16 * p_wd  = j == 0 ? a.wd_bf16[0] : (j == 1 ? a.wd_bf16[1] : a.wd_bf16[2]);
    const int64_t s_cur = j == 0 ? a.cur_s1[0] : (j == 1 ? a.cur_s1[1] : a.cur_s1[2]);
    const int64_t s_msg = j == 0 ? a.msg_s1[0] : (j == 1 ? a.msg_s1[1] : a.msg_s1[2]);

    const float4 * xc = reinterpret_cast<const float4 *>(p_cur) + (int64_t) t * (s_cur / 4);
    const float4 * xm = reinterpret_cast<const float4 *>(p_msg) + (int64_t) t * (s_msg / 4);
    const int64_t s_w2 = 2 * a.n4;
    const uint2 * w0 = reinterpret_cast<const uint2 *>(p_wd) + (int64_t) r0 * s_w2;
    const uint2 * w1 = (r0 + 1 < a.rank) ? (w0 + 1 * s_w2) : w0;
    const uint2 * w2 = (r0 + 2 < a.rank) ? (w0 + 2 * s_w2) : w0;
    const uint2 * w3 = (r0 + 3 < a.rank) ? (w0 + 3 * s_w2) : w0;

    float2 ss = make_float2(0.0f, 0.0f);
    float2 dd[4] = { {0,0}, {0,0}, {0,0}, {0,0} };
    int i4 = tid;
    uint2 uc0_r = {}, vm0_r = {}, uc1_r = {}, vm1_r = {}, uc2_r = {}, vm2_r = {}, uc3_r = {}, vm3_r = {};
    if (i4 < a.n4) {
        uc0_r = w0[i4]; vm0_r = w0[i4 + a.n4];
        uc1_r = w1[i4]; vm1_r = w1[i4 + a.n4];
        uc2_r = w2[i4]; vm2_r = w2[i4 + a.n4];
        uc3_r = w3[i4]; vm3_r = w3[i4 + a.n4];
    }
    ggml_cuda_pdl_sync();
    ggml_cuda_pdl_lc();

    if (i4 < a.n4) {
        const float4 c = xc[i4];
        const float4 m = xm[i4];
        ss.x += c.x * c.x + c.y * c.y + c.z * c.z + c.w * c.w;
        ss.y += m.x * m.x + m.y * m.y + m.z * m.z + m.w * m.w;
        const float4 uc0 = loop_ctrl_unpack_bf16x4(uc0_r), vm0 = loop_ctrl_unpack_bf16x4(vm0_r);
        const float4 uc1 = loop_ctrl_unpack_bf16x4(uc1_r), vm1 = loop_ctrl_unpack_bf16x4(vm1_r);
        const float4 uc2 = loop_ctrl_unpack_bf16x4(uc2_r), vm2 = loop_ctrl_unpack_bf16x4(vm2_r);
        const float4 uc3 = loop_ctrl_unpack_bf16x4(uc3_r), vm3 = loop_ctrl_unpack_bf16x4(vm3_r);
        dd[0].x += uc0.x * c.x + uc0.y * c.y + uc0.z * c.z + uc0.w * c.w;
        dd[0].y += vm0.x * m.x + vm0.y * m.y + vm0.z * m.z + vm0.w * m.w;
        dd[1].x += uc1.x * c.x + uc1.y * c.y + uc1.z * c.z + uc1.w * c.w;
        dd[1].y += vm1.x * m.x + vm1.y * m.y + vm1.z * m.z + vm1.w * m.w;
        dd[2].x += uc2.x * c.x + uc2.y * c.y + uc2.z * c.z + uc2.w * c.w;
        dd[2].y += vm2.x * m.x + vm2.y * m.y + vm2.z * m.z + vm2.w * m.w;
        dd[3].x += uc3.x * c.x + uc3.y * c.y + uc3.z * c.z + uc3.w * c.w;
        dd[3].y += vm3.x * m.x + vm3.y * m.y + vm3.z * m.z + vm3.w * m.w;
        i4 += block_size;
    }
    for (; i4 < a.n4; i4 += block_size) {
        const float4 c = xc[i4];
        const float4 m = xm[i4];
        ss.x += c.x * c.x + c.y * c.y + c.z * c.z + c.w * c.w;
        ss.y += m.x * m.x + m.y * m.y + m.z * m.z + m.w * m.w;
        const float4 uc0 = loop_ctrl_unpack_bf16x4(w0[i4]), vm0 = loop_ctrl_unpack_bf16x4(w0[i4 + a.n4]);
        const float4 uc1 = loop_ctrl_unpack_bf16x4(w1[i4]), vm1 = loop_ctrl_unpack_bf16x4(w1[i4 + a.n4]);
        const float4 uc2 = loop_ctrl_unpack_bf16x4(w2[i4]), vm2 = loop_ctrl_unpack_bf16x4(w2[i4 + a.n4]);
        const float4 uc3 = loop_ctrl_unpack_bf16x4(w3[i4]), vm3 = loop_ctrl_unpack_bf16x4(w3[i4 + a.n4]);
        dd[0].x += uc0.x * c.x + uc0.y * c.y + uc0.z * c.z + uc0.w * c.w;
        dd[0].y += vm0.x * m.x + vm0.y * m.y + vm0.z * m.z + vm0.w * m.w;
        dd[1].x += uc1.x * c.x + uc1.y * c.y + uc1.z * c.z + uc1.w * c.w;
        dd[1].y += vm1.x * m.x + vm1.y * m.y + vm1.z * m.z + vm1.w * m.w;
        dd[2].x += uc2.x * c.x + uc2.y * c.y + uc2.z * c.z + uc2.w * c.w;
        dd[2].y += vm2.x * m.x + vm2.y * m.y + vm2.z * m.z + vm2.w * m.w;
        dd[3].x += uc3.x * c.x + uc3.y * c.y + uc3.z * c.z + uc3.w * c.w;
        dd[3].y += vm3.x * m.x + vm3.y * m.y + vm3.z * m.z + vm3.w * m.w;
    }

    ss = warp_reduce_sum<32>(ss);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        dd[k] = warp_reduce_sum<32>(dd[k]);
    }
    __shared__ float2 s_ss[nwarps];
    __shared__ float2 s_dd[4][nwarps];
    if (lane == 0) {
        s_ss[warp] = ss;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            s_dd[k][warp] = dd[k];
        }
    }
    __syncthreads();
    if (tid == 0) {
        float2 tot_ss = make_float2(0.0f, 0.0f);
#pragma unroll
        for (int w_i = 0; w_i < nwarps; ++w_i) {
            tot_ss.x += s_ss[w_i].x;
            tot_ss.y += s_ss[w_i].y;
        }
        const float rc = rsqrtf(tot_ss.x / a.n + a.eps);
        const float rm = rsqrtf(tot_ss.y / a.n + a.eps);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (r0 + k < a.rank) {
                float2 tot_dd = make_float2(0.0f, 0.0f);
#pragma unroll
                for (int w_i = 0; w_i < nwarps; ++w_i) {
                    tot_dd.x += s_dd[k][w_i].x;
                    tot_dd.y += s_dd[k][w_i].y;
                }
                a.gate_tmp[(j * a.T + t) * a.rank + r0 + k] = rc * tot_dd.x + rm * tot_dd.y;
            }
        }
    }
}

// Weight-reuse BF16 loop_ctrl_up_batch3 for 2 <= T <= 8, rank == 64:
// 432 CTAs vs 3,456 CTAs (8x fewer CTAs!), reads BF16 wg/wf ONCE across all T tokens with pre-PDL weight prefetch!
static __global__ void loop_ctrl_up_batch3_t8_bf16_vec4(const loop_ctrl_batch3_args a) {
    constexpr int SUBWARP = 16;
    const int tid    = threadIdx.x;
    const int j      = blockIdx.y;
    const int row_id = tid >> 4;
    const int lane   = tid & 15;
    const int i      = blockIdx.x * 16 + row_id;

    const nv_bfloat16 * p_wg  = j == 0 ? a.wg_bf16[0]  : (j == 1 ? a.wg_bf16[1]  : a.wg_bf16[2]);
    const nv_bfloat16 * p_wf  = j == 0 ? a.wf_bf16[0]  : (j == 1 ? a.wf_bf16[1]  : a.wf_bf16[2]);
    const float       * p_cur = j == 0 ? a.cur[0]      : (j == 1 ? a.cur[1]      : a.cur[2]);
    const float       * p_msg = j == 0 ? a.msg[0]      : (j == 1 ? a.msg[1]      : a.msg[2]);
    const int64_t       s_cur = j == 0 ? a.cur_s1[0]   : (j == 1 ? a.cur_s1[1]   : a.cur_s1[2]);
    const int64_t       s_msg = j == 0 ? a.msg_s1[0]   : (j == 1 ? a.msg_s1[1]   : a.msg_s1[2]);
    float             * p_dst = j == 0 ? a.ctrl_dst[0] : (j == 1 ? a.ctrl_dst[1] : a.ctrl_dst[2]);
    const int64_t       s_dst = j == 0 ? a.ctrl_dst_s1[0] : (j == 1 ? a.ctrl_dst_s1[1] : a.ctrl_dst_s1[2]);

    uint2 vg_raw = {}, vf_raw = {};
    if (i < a.n) {
        const uint2 * wgi = reinterpret_cast<const uint2 *>(p_wg) + (int64_t) i * 16;
        const uint2 * wfi = reinterpret_cast<const uint2 *>(p_wf) + (int64_t) i * 16;
        vg_raw = wgi[lane];
        vf_raw = wfi[lane];
    }

    ggml_cuda_pdl_sync();

    __shared__ float4 s_gate[8][16];
    if (tid < a.T * 16) {
        const int gt = tid >> 4;
        const int gk = tid & 15;
        s_gate[gt][gk] = reinterpret_cast<const float4 *>(a.gate_tmp)[(j * a.T + gt) * 16 + gk];
    }
    __syncthreads();

    if (i < a.n) {
        const float4 vg = loop_ctrl_unpack_bf16x4(vg_raw);
        const float4 vf = loop_ctrl_unpack_bf16x4(vf_raw);
        for (int t = 0; t < a.T; ++t) {
            const float4 x = s_gate[t][lane];
            float g = vg.x * x.x + vg.y * x.y + vg.z * x.z + vg.w * x.w;
            float f = vf.x * x.x + vf.y * x.y + vf.z * x.z + vf.w * x.w;
#pragma unroll
            for (int off = SUBWARP / 2; off >= 1; off >>= 1) {
                g += __shfl_xor_sync(0xffffffff, g, off, SUBWARP);
                f += __shfl_xor_sync(0xffffffff, f, off, SUBWARP);
            }
            if (lane == 0) {
                const float c = p_cur[(int64_t) t * s_cur + i];
                const float m = p_msg[(int64_t) t * s_msg + i];
                const float v = __fsub_rn(c, __fmul_rn(tanhf(f), c));
                p_dst[(int64_t) t * s_dst + i] = __fadd_rn(v, __fmul_rn(tanhf(g), m));
            }
        }
    }
    ggml_cuda_pdl_lc();
}

// Split-K=3 zero-loop loop_ctrl_down_batch3 for T == 1 (576 CTAs = 3.06 CTAs/SM, 1 float4/thread when n4 <= 576).
template <int block_size, bool prefetch_w>
static __global__ void loop_ctrl_down_batch3_split3_f32_vec4(const loop_ctrl_batch3_args a, const int chunk4) {
    ggml_cuda_pdl_lc();
    constexpr int NW = block_size / WARP_SIZE;
    const int r    = blockIdx.x;
    const int j    = blockIdx.y;
    const int s    = blockIdx.z;
    const int tid  = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int warp = tid / WARP_SIZE;

    const int i4 = s * chunk4 + tid;
    const bool active = (tid < chunk4) && (i4 < a.n4);

    const float * p_cur = j == 0 ? a.cur[0] : (j == 1 ? a.cur[1] : a.cur[2]);
    const float * p_msg = j == 0 ? a.msg[0] : (j == 1 ? a.msg[1] : a.msg[2]);
    const float * p_wd  = j == 0 ? a.wd[0]  : (j == 1 ? a.wd[1]  : a.wd[2]);
    const int64_t s_wd  = j == 0 ? a.wd_s1[0] : (j == 1 ? a.wd_s1[1] : a.wd_s1[2]);

    const float4 * xc = reinterpret_cast<const float4 *>(p_cur);
    const float4 * xm = reinterpret_cast<const float4 *>(p_msg);
    const float4 * wc = reinterpret_cast<const float4 *>(p_wd) + (int64_t) r * (s_wd / 4);
    const float4 * wm = wc + a.n4;

    float sx = 0.0f, sy = 0.0f, dx = 0.0f, dy = 0.0f;
    if constexpr (prefetch_w) {
        float4 u0 = {}, v0 = {};
        if (active) {
            u0 = wc[i4];
            v0 = wm[i4];
        }
        ggml_cuda_pdl_sync();
        if (active) {
            const float4 c = xc[i4];
            const float4 m = xm[i4];
            sx = c.x * c.x + c.y * c.y + c.z * c.z + c.w * c.w;
            sy = m.x * m.x + m.y * m.y + m.z * m.z + m.w * m.w;
            dx = u0.x * c.x + u0.y * c.y + u0.z * c.z + u0.w * c.w;
            dy = v0.x * m.x + v0.y * m.y + v0.z * m.z + v0.w * m.w;
        }
    } else {
        ggml_cuda_pdl_sync();
        if (active) {
            const float4 c = xc[i4];
            const float4 m = xm[i4];
            const float4 u = wc[i4];
            const float4 v = wm[i4];
            sx = c.x * c.x + c.y * c.y + c.z * c.z + c.w * c.w;
            sy = m.x * m.x + m.y * m.y + m.z * m.z + m.w * m.w;
            dx = u.x * c.x + u.y * c.y + u.z * c.z + u.w * c.w;
            dy = v.x * m.x + v.y * m.y + v.z * m.z + v.w * m.w;
        }
    }

    __shared__ float4 s_w[NW];
    sx = warp_reduce_sum(sx);
    sy = warp_reduce_sum(sy);
    dx = warp_reduce_sum(dx);
    dy = warp_reduce_sum(dy);
    if (lane == 0) {
        s_w[warp] = make_float4(sx, sy, dx, dy);
    }
    __syncthreads();
    if (tid == 0) {
        float4 tot = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int w_i = 0; w_i < NW; ++w_i) {
            tot.x += s_w[w_i].x;
            tot.y += s_w[w_i].y;
            tot.z += s_w[w_i].z;
            tot.w += s_w[w_i].w;
        }
        reinterpret_cast<float4 *>(a.gate_tmp)[(j * 3 + s) * a.rank + r] = tot;
    }
}

template <bool prefetch_w>
static __global__ void loop_ctrl_up_batch3_split3_f32_vec4(const loop_ctrl_batch3_args a) {
    ggml_cuda_pdl_lc();
    constexpr int SUBWARP = 16;

    const int tid    = threadIdx.x;
    const int j      = blockIdx.y;
    const int n_rows = blockDim.x / SUBWARP;
    const int row_id = tid / SUBWARP;
    const int lane   = tid % SUBWARP;
    const int i      = blockIdx.x * n_rows + row_id;
    const bool row_active = i < a.n;

    __shared__ float s_gate[64];

    const float * p_wg   = j == 0 ? a.wg[0]       : (j == 1 ? a.wg[1]       : a.wg[2]);
    const float * p_wf   = j == 0 ? a.wf[0]       : (j == 1 ? a.wf[1]       : a.wf[2]);
    const int64_t s_wg   = j == 0 ? a.wg_s1[0]    : (j == 1 ? a.wg_s1[1]    : a.wg_s1[2]);
    const int64_t s_wf   = j == 0 ? a.wf_s1[0]    : (j == 1 ? a.wf_s1[1]    : a.wf_s1[2]);
    const float * p_cur  = j == 0 ? a.cur[0]      : (j == 1 ? a.cur[1]      : a.cur[2]);
    const float * p_msg  = j == 0 ? a.msg[0]      : (j == 1 ? a.msg[1]      : a.msg[2]);
    float       * p_dst  = j == 0 ? a.ctrl_dst[0] : (j == 1 ? a.ctrl_dst[1] : a.ctrl_dst[2]);

    const float4 * wgi = reinterpret_cast<const float4 *>(p_wg) + (int64_t) i * (s_wg / 4);
    const float4 * wfi = reinterpret_cast<const float4 *>(p_wf) + (int64_t) i * (s_wf / 4);

    float4 vg0 = {}, vf0 = {};
    if constexpr (prefetch_w) {
        if (row_active) {
            vg0 = wgi[lane];
            vf0 = wfi[lane];
        }
    }

    ggml_cuda_pdl_sync();

    if (tid < 64) {
        const float4 * part = reinterpret_cast<const float4 *>(a.gate_tmp) + j * 3 * 64;
        const float4 p0 = part[tid];
        const float4 p1 = part[64 + tid];
        const float4 p2 = part[128 + tid];
        const float ssx = p0.x + p1.x + p2.x;
        const float ssy = p0.y + p1.y + p2.y;
        const float ddx = p0.z + p1.z + p2.z;
        const float ddy = p0.w + p1.w + p2.w;
        s_gate[tid] = rsqrtf(ssx / a.n + a.eps) * ddx + rsqrtf(ssy / a.n + a.eps) * ddy;
    }
    __syncthreads();

    if (!row_active) {
        return;
    }
    if constexpr (!prefetch_w) {
        vg0 = wgi[lane];
        vf0 = wfi[lane];
    }

    const float4 x = reinterpret_cast<const float4 *>(s_gate)[lane];
    float g = vg0.x * x.x + vg0.y * x.y + vg0.z * x.z + vg0.w * x.w;
    float f = vf0.x * x.x + vf0.y * x.y + vf0.z * x.z + vf0.w * x.w;

#pragma unroll
    for (int off = SUBWARP / 2; off >= 1; off >>= 1) {
        g += __shfl_xor_sync(0xffffffff, g, off, SUBWARP);
        f += __shfl_xor_sync(0xffffffff, f, off, SUBWARP);
    }

    if (lane == 0) {
        const float c = p_cur[i];
        const float m = p_msg[i];
        const float v = __fsub_rn(c, __fmul_rn(tanhf(f), c));
        p_dst[i] = __fadd_rn(v, __fmul_rn(tanhf(g), m));
    }
}

template <int block_size, bool REG_CACHE, bool PREFETCH_W = false>
static __global__ void rms_norm_mul_batch3_f32_vec4(const loop_ctrl_batch3_args a) {
    constexpr int NW = block_size / WARP_SIZE;

    const int j    = blockIdx.x;
    const int t    = blockIdx.y;
    const int tid  = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int warp = tid / WARP_SIZE;

    const float4 * x4 = reinterpret_cast<const float4 *>(a.ctrl_dst[j]) + t * (a.ctrl_dst_s1[j] / 4);
    const float4 * w4 = reinterpret_cast<const float4 *>(a.norm_w[j]);
    float4       * y4 = reinterpret_cast<float4 *>(a.norm_dst[j]) + t * (a.norm_dst_s1[j] / 4);

    float4 w_pre[REG_CACHE ? 2 : 1] = {};
    if constexpr (PREFETCH_W && REG_CACHE) {
        if constexpr (block_size == 576) {
            if (tid < a.n4) {
                w_pre[0] = w4[tid];
            }
        } else {
#pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int i4 = tid + it * block_size;
                if (i4 < a.n4) {
                    w_pre[it] = w4[i4];
                }
            }
        }
    }

    ggml_cuda_pdl_sync();
    ggml_cuda_pdl_lc();

    float4 cache[REG_CACHE ? 2 : 1];
    float ss = 0.0f;

    if constexpr (REG_CACHE && block_size == 576) {
        if (tid < a.n4) {
            const float4 v = x4[tid];
            cache[0] = v;
            ss = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    } else if constexpr (REG_CACHE) {
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int i4 = tid + it * block_size;
            if (i4 < a.n4) {
                const float4 v = x4[i4];
                cache[it] = v;
                ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            }
        }
    } else {
        for (int i4 = tid; i4 < a.n4; i4 += block_size) {
            const float4 v = x4[i4];
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    }

    __shared__ float s_ss[NW];
    ss = warp_reduce_sum(ss);
    if (lane == 0) {
        s_ss[warp] = ss;
    }
    __syncthreads();
    float total_ss = 0.0f;
#pragma unroll
    for (int w = 0; w < NW; ++w) {
        total_ss += s_ss[w];
    }
    const float inv_rms = rsqrtf(total_ss / a.n + a.norm_eps);

    if constexpr (REG_CACHE && block_size == 576) {
        if (tid < a.n4) {
            const float4 wi = PREFETCH_W ? w_pre[0] : w4[tid];
            const float4 v  = cache[0];
            y4[tid] = make_float4((v.x * inv_rms) * wi.x, (v.y * inv_rms) * wi.y,
                                  (v.z * inv_rms) * wi.z, (v.w * inv_rms) * wi.w);
        }
    } else if constexpr (REG_CACHE) {
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int i4 = tid + it * block_size;
            if (i4 < a.n4) {
                const float4 wi = PREFETCH_W ? w_pre[it] : w4[i4];
                const float4 v  = cache[it];
                y4[i4] = make_float4((v.x * inv_rms) * wi.x, (v.y * inv_rms) * wi.y,
                                     (v.z * inv_rms) * wi.z, (v.w * inv_rms) * wi.w);
            }
        }
    } else {
        for (int i4 = tid; i4 < a.n4; i4 += block_size) {
            const float4 wi = w4[i4];
            const float4 v  = x4[i4];
            y4[i4] = make_float4((v.x * inv_rms) * wi.x, (v.y * inv_rms) * wi.y,
                                 (v.z * inv_rms) * wi.z, (v.w * inv_rms) * wi.w);
        }
    }
}

template <int block_size>
static __global__ void rms_norm_mul_f32_scalar(
        const float * x, const float * w, float * y, const int n, const int64_t x_s1, const int64_t y_s1, const float eps) {
    ggml_cuda_pdl_lc();
    constexpr int NW = block_size / WARP_SIZE;
    const int t    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int warp = tid / WARP_SIZE;
    const float * xt = x + t * x_s1;
    float       * yt = y + t * y_s1;
    ggml_cuda_pdl_sync();
    float ss = 0.0f;
    for (int i = tid; i < n; i += block_size) {
        const float v = xt[i];
        ss += v * v;
    }
    __shared__ float s_ss[NW];
    ss = warp_reduce_sum(ss);
    if (lane == 0) {
        s_ss[warp] = ss;
    }
    __syncthreads();
    float total_ss = 0.0f;
#pragma unroll
    for (int k = 0; k < NW; ++k) {
        total_ss += s_ss[k];
    }
    const float inv_rms = rsqrtf(total_ss / n + eps);
    for (int i = tid; i < n; i += block_size) {
        yt[i] = (xt[i] * inv_rms) * w[i];
    }
}

// one block per (rank row, token): the sums of squares of cur and msg and their dot products with the two halves of the row
template <int block_size>
static __global__ void loop_ctrl_down_f32(
        const float * cur, const float * msg, const float * w, float * gate, const int n,
        const int64_t cur_s1, const int64_t msg_s1, const int64_t w_s1, const int64_t gate_s1, const float eps) {
    ggml_cuda_pdl_lc();
    const int r   = blockIdx.x;
    const int t   = blockIdx.y;
    const int tid = threadIdx.x;

    const float * xc = cur + t*cur_s1;
    const float * xm = msg + t*msg_s1;
    const float * wr = w   + r*w_s1;

    ggml_cuda_pdl_sync();

    float2 ss = make_float2(0.0f, 0.0f);
    float2 dd = make_float2(0.0f, 0.0f);
    for (int i = tid; i < n; i += block_size) {
        const float c = xc[i];
        const float m = xm[i];
        ss.x += c*c;
        ss.y += m*m;
        dd.x += wr[i]*c;
        dd.y += wr[n + i]*m;
    }

    __shared__ float2 s_ss[32];
    __shared__ float2 s_dd[32];
    ss = block_reduce<block_reduce_method::SUM, block_size>(ss, s_ss);
    dd = block_reduce<block_reduce_method::SUM, block_size>(dd, s_dd);

    if (tid == 0) {
        gate[t*gate_s1 + r] = rsqrtf(ss.x/n + eps)*dd.x + rsqrtf(ss.y/n + eps)*dd.y;
    }
}

// one warp per (output channel, token): the gain and forget dot products over the rank and the combine
static __global__ void loop_ctrl_up_f32(
        const float * cur, const float * msg, const float * gate, const float * wg, const float * wf, float * dst,
        const int n, const int rank, const int64_t cur_s1, const int64_t msg_s1, const int64_t gate_s1,
        const int64_t wg_s1, const int64_t wf_s1, const int64_t dst_s1) {
    ggml_cuda_pdl_lc();
    const int i    = blockIdx.x*blockDim.y + threadIdx.y;
    const int t    = blockIdx.y;
    const int lane = threadIdx.x;

    ggml_cuda_pdl_sync();
    if (i >= n) {
        return;
    }

    const float * gt = gate + t*gate_s1;

    float g = 0.0f;
    float f = 0.0f;
    for (int k = lane; k < rank; k += WARP_SIZE) {
        const float x = gt[k];
        g += wg[i*wg_s1 + k]*x;
        f += wf[i*wf_s1 + k]*x;
    }
    g = warp_reduce_sum(g);
    f = warp_reduce_sum(f);

    if (lane == 0) {
        const float c = cur[t*cur_s1 + i];
        const float m = msg[t*msg_s1 + i];
        const float a = __fsub_rn(c, __fmul_rn(tanhf(f), c));
        dst[t*dst_s1 + i] = __fadd_rn(a, __fmul_rn(tanhf(g), m));
    }
}

void ggml_cuda_op_loop_ctrl(ggml_backend_cuda_context & ctx, const ggml_tensor * cur, const ggml_tensor * msg, float eps,
        const ggml_tensor * w_down, const ggml_tensor * w_gain, const ggml_tensor * w_forget, ggml_tensor * gate, ggml_tensor * dst) {
    const int64_t n    = cur->ne[0];
    const int64_t T    = cur->ne[1];
    const int64_t rank = w_down->ne[1];

    GGML_ASSERT(cur->nb[0] == sizeof(float) && msg->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float));
    GGML_ASSERT(w_down->ne[0] == 2*n && w_gain->ne[0] == rank && w_forget->ne[0] == rank && w_gain->ne[1] == n && w_forget->ne[1] == n);
    GGML_ASSERT(T <= GGML_CUDA_LOOP_CTRL_MAX_TOKENS);

    cudaStream_t stream = ctx.stream();

    ggml_cuda_pool_alloc<float> gate_tmp(ctx.pool());
    float * gate_ptr = nullptr;
    int64_t gate_s1  = 0;
    if (gate != nullptr) {
        GGML_ASSERT(gate->nb[0] == sizeof(float));
        gate_ptr = (float *) gate->data;
        gate_s1  = gate->nb[1] / sizeof(float);
    } else {
        gate_tmp.alloc((size_t) rank * (size_t) T);
        gate_ptr = gate_tmp.get();
        gate_s1  = rank;
    }

    const int64_t cur_s1  = cur->nb[1] / sizeof(float);
    const int64_t msg_s1  = msg->nb[1] / sizeof(float);
    const int64_t wd_s1   = w_down->nb[1] / sizeof(float);
    const int64_t wg_s1   = w_gain->nb[1] / sizeof(float);
    const int64_t wf_s1   = w_forget->nb[1] / sizeof(float);
    const int64_t dst_s1  = dst->nb[1] / sizeof(float);

    const bool wd_static = ggml_cuda_tensor_is_immutable_weights(w_down);
    const bool wu_static = ggml_cuda_tensor_is_immutable_weights(w_gain) &&
                           ggml_cuda_tensor_is_immutable_weights(w_forget);

    const bool down_vec4 = (n % 4 == 0) && (cur_s1 % 4 == 0) && (msg_s1 % 4 == 0) && (wd_s1 % 4 == 0) &&
        (((uintptr_t) cur->data | (uintptr_t) msg->data | (uintptr_t) w_down->data) & 15) == 0;
    const bool up_vec4 = (rank % 4 == 0) && (gate_s1 % 4 == 0) && (wg_s1 % 4 == 0) && (wf_s1 % 4 == 0) &&
        (((uintptr_t) gate_ptr | (uintptr_t) w_gain->data | (uintptr_t) w_forget->data) & 15) == 0;

    if (T == 1 && rank == 64 && down_vec4 && up_vec4 && (n / 4) >= 384 && (n / 4) <= 768) {
        const int n4 = (int) (n / 4);
        const int chunk4 = (n4 + 2) / 3;
        ggml_cuda_pool_alloc<float4> part_alloc(ctx.pool(), (size_t) (3 * rank));
        const int down_bs = chunk4 <= 192 ? 192 : 256;
        const ggml_cuda_kernel_launch_params dp(dim3((unsigned) rank, 3, 1), dim3((unsigned) down_bs, 1, 1), 0, stream);
        if (down_bs == 192) {
            if (wd_static) {
                ggml_cuda_kernel_launch(loop_ctrl_down_split3_f32_vec4<192, true>, dp,
                    (const float *) cur->data, (const float *) msg->data, (const float *) w_down->data,
                    part_alloc.ptr, n4, chunk4, wd_s1 / 4, (int) rank);
            } else {
                ggml_cuda_kernel_launch(loop_ctrl_down_split3_f32_vec4<192, false>, dp,
                    (const float *) cur->data, (const float *) msg->data, (const float *) w_down->data,
                    part_alloc.ptr, n4, chunk4, wd_s1 / 4, (int) rank);
            }
        } else {
            if (wd_static) {
                ggml_cuda_kernel_launch(loop_ctrl_down_split3_f32_vec4<256, true>, dp,
                    (const float *) cur->data, (const float *) msg->data, (const float *) w_down->data,
                    part_alloc.ptr, n4, chunk4, wd_s1 / 4, (int) rank);
            } else {
                ggml_cuda_kernel_launch(loop_ctrl_down_split3_f32_vec4<256, false>, dp,
                    (const float *) cur->data, (const float *) msg->data, (const float *) w_down->data,
                    part_alloc.ptr, n4, chunk4, wd_s1 / 4, (int) rank);
            }
        }
        constexpr int ROWS_PER_BLOCK = 16;
        const ggml_cuda_kernel_launch_params up(dim3((unsigned) ((n + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK), 1, 1), dim3(256, 1, 1), 0, stream);
        if (wu_static) {
            ggml_cuda_kernel_launch(loop_ctrl_up_split3_f32_vec4<true>, up,
                (const float *) cur->data, (const float *) msg->data, part_alloc.ptr,
                (const float *) w_gain->data, (const float *) w_forget->data, gate_ptr, (float *) dst->data,
                (int) n, eps, wg_s1 / 4, wf_s1 / 4);
        } else {
            ggml_cuda_kernel_launch(loop_ctrl_up_split3_f32_vec4<false>, up,
                (const float *) cur->data, (const float *) msg->data, part_alloc.ptr,
                (const float *) w_gain->data, (const float *) w_forget->data, gate_ptr, (float *) dst->data,
                (int) n, eps, wg_s1 / 4, wf_s1 / 4);
        }
        return;
    }

    if (down_vec4) {
        nv_bfloat16 * wd_bf16 = (T >= 2 && T <= 8 && wd_s1 == 2 * n && (n / 4) <= 768)
            ? ggml_cuda_loop_ctrl_get_bf16_weight(ctx, w_down, 2 * n * rank, stream)
            : nullptr;
        if (wd_bf16 != nullptr) {
            const int n4 = (int) (n / 4);
            const unsigned n_r4 = (unsigned) ((rank + 3) / 4);
            if (n4 <= 576) {
                const ggml_cuda_kernel_launch_params params(dim3(n_r4, (unsigned) T, 1), dim3(192, 1, 1), 0, stream);
                ggml_cuda_kernel_launch(loop_ctrl_down_r4_bf16_vec4<192>, params,
                        (const float *) cur->data, (const float *) msg->data, wd_bf16, gate_ptr,
                        n4, (int) rank, cur_s1 / 4, msg_s1 / 4, gate_s1, eps);
            } else {
                const ggml_cuda_kernel_launch_params params(dim3(n_r4, (unsigned) T, 1), dim3(256, 1, 1), 0, stream);
                ggml_cuda_kernel_launch(loop_ctrl_down_r4_bf16_vec4<256>, params,
                        (const float *) cur->data, (const float *) msg->data, wd_bf16, gate_ptr,
                        n4, (int) rank, cur_s1 / 4, msg_s1 / 4, gate_s1, eps);
            }
        } else if (T >= 2) {
            constexpr int block_size = 192;
            const ggml_cuda_kernel_launch_params params(dim3((unsigned) ((rank + 3) / 4), (unsigned) T, 1), dim3(block_size, 1, 1), 0, stream);
            if (wd_static) {
                ggml_cuda_kernel_launch(loop_ctrl_down_r4_f32_vec4<block_size, true>, params,
                        (const float *) cur->data, (const float *) msg->data, (const float *) w_down->data, gate_ptr,
                        (int) (n / 4), (int) rank, cur_s1 / 4, msg_s1 / 4, wd_s1 / 4, gate_s1, eps);
            } else {
                ggml_cuda_kernel_launch(loop_ctrl_down_r4_f32_vec4<block_size, false>, params,
                        (const float *) cur->data, (const float *) msg->data, (const float *) w_down->data, gate_ptr,
                        (int) (n / 4), (int) rank, cur_s1 / 4, msg_s1 / 4, wd_s1 / 4, gate_s1, eps);
            }
        } else {
            const int block_size = 256;
            const ggml_cuda_kernel_launch_params params(dim3(rank, T, 1), dim3(block_size, 1, 1), 0, stream);
            if (wd_static) {
                ggml_cuda_kernel_launch(loop_ctrl_down_f32_vec4<block_size, true>, params,
                        (const float *) cur->data, (const float *) msg->data, (const float *) w_down->data, gate_ptr,
                        (int) (n / 4), cur_s1 / 4, msg_s1 / 4, wd_s1 / 4, gate_s1, eps);
            } else {
                ggml_cuda_kernel_launch(loop_ctrl_down_f32_vec4<block_size, false>, params,
                        (const float *) cur->data, (const float *) msg->data, (const float *) w_down->data, gate_ptr,
                        (int) (n / 4), cur_s1 / 4, msg_s1 / 4, wd_s1 / 4, gate_s1, eps);
            }
        }
    } else {
        const int block_size = 256;
        const ggml_cuda_kernel_launch_params params(dim3(rank, T, 1), dim3(block_size, 1, 1), 0, stream);
        ggml_cuda_kernel_launch(loop_ctrl_down_f32<block_size>, params,
                (const float *) cur->data, (const float *) msg->data, (const float *) w_down->data, gate_ptr, (int) n,
                cur_s1, msg_s1, wd_s1, gate_s1, eps);
    }

    if (up_vec4) {
        const int rank4 = (int) (rank / 4);
        if (rank4 == 16) {
            // 16 lanes/row x 16 rows/CTA (256 threads): zero-loop 1 float4/lane + full pre-pdl weight prefetch!
            constexpr int SUBWARP = 16;
            constexpr int THREADS = 256;
            constexpr int ROWS_PER_BLOCK = THREADS / SUBWARP;
            const ggml_cuda_kernel_launch_params params(dim3((n + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK, T, 1), dim3(THREADS, 1, 1), 0, stream);
            if (wu_static) {
                ggml_cuda_kernel_launch(loop_ctrl_up_f32_vec4<SUBWARP, true>, params,
                        (const float *) cur->data, (const float *) msg->data, (const float *) gate_ptr,
                        (const float *) w_gain->data, (const float *) w_forget->data, (float *) dst->data,
                        (int) n, rank4, cur_s1, msg_s1, gate_s1 / 4, wg_s1 / 4, wf_s1 / 4, dst_s1);
            } else {
                ggml_cuda_kernel_launch(loop_ctrl_up_f32_vec4<SUBWARP, false>, params,
                        (const float *) cur->data, (const float *) msg->data, (const float *) gate_ptr,
                        (const float *) w_gain->data, (const float *) w_forget->data, (float *) dst->data,
                        (int) n, rank4, cur_s1, msg_s1, gate_s1 / 4, wg_s1 / 4, wf_s1 / 4, dst_s1);
            }
        } else if (rank4 < 16) {
            constexpr int SUBWARP = 8;
            constexpr int THREADS = 64;
            constexpr int ROWS_PER_BLOCK = THREADS / SUBWARP;
            const ggml_cuda_kernel_launch_params params(dim3((n + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK, T, 1), dim3(THREADS, 1, 1), 0, stream);
            if (wu_static) {
                ggml_cuda_kernel_launch(loop_ctrl_up_f32_vec4<SUBWARP, true>, params,
                        (const float *) cur->data, (const float *) msg->data, (const float *) gate_ptr,
                        (const float *) w_gain->data, (const float *) w_forget->data, (float *) dst->data,
                        (int) n, rank4, cur_s1, msg_s1, gate_s1 / 4, wg_s1 / 4, wf_s1 / 4, dst_s1);
            } else {
                ggml_cuda_kernel_launch(loop_ctrl_up_f32_vec4<SUBWARP, false>, params,
                        (const float *) cur->data, (const float *) msg->data, (const float *) gate_ptr,
                        (const float *) w_gain->data, (const float *) w_forget->data, (float *) dst->data,
                        (int) n, rank4, cur_s1, msg_s1, gate_s1 / 4, wg_s1 / 4, wf_s1 / 4, dst_s1);
            }
        } else {
            constexpr int SUBWARP = 16;
            constexpr int THREADS = 128;
            constexpr int ROWS_PER_BLOCK = THREADS / SUBWARP;
            const ggml_cuda_kernel_launch_params params(dim3((n + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK, T, 1), dim3(THREADS, 1, 1), 0, stream);
            if (wu_static) {
                ggml_cuda_kernel_launch(loop_ctrl_up_f32_vec4<SUBWARP, true>, params,
                        (const float *) cur->data, (const float *) msg->data, (const float *) gate_ptr,
                        (const float *) w_gain->data, (const float *) w_forget->data, (float *) dst->data,
                        (int) n, rank4, cur_s1, msg_s1, gate_s1 / 4, wg_s1 / 4, wf_s1 / 4, dst_s1);
            } else {
                ggml_cuda_kernel_launch(loop_ctrl_up_f32_vec4<SUBWARP, false>, params,
                        (const float *) cur->data, (const float *) msg->data, (const float *) gate_ptr,
                        (const float *) w_gain->data, (const float *) w_forget->data, (float *) dst->data,
                        (int) n, rank4, cur_s1, msg_s1, gate_s1 / 4, wg_s1 / 4, wf_s1 / 4, dst_s1);
            }
        }
    } else {
        const int rows_per_block = 8;
        const ggml_cuda_kernel_launch_params params(dim3((n + rows_per_block - 1)/rows_per_block, T, 1), dim3(WARP_SIZE, rows_per_block, 1), 0, stream);
        ggml_cuda_kernel_launch(loop_ctrl_up_f32, params,
                (const float *) cur->data, (const float *) msg->data, (const float *) gate_ptr,
                (const float *) w_gain->data, (const float *) w_forget->data, (float *) dst->data, (int) n, (int) rank,
                cur_s1, msg_s1, gate_s1, wg_s1, wf_s1, dst_s1);
    }
}

void ggml_cuda_op_loop_ctrl_batch3(ggml_backend_cuda_context & ctx,
        const ggml_tensor * const cur[3], const ggml_tensor * const msg[3], float eps,
        const ggml_tensor * const w_down[3], const ggml_tensor * const w_gain[3], const ggml_tensor * const w_forget[3],
        ggml_tensor * const dst[3], const ggml_tensor * const norm_w[3], float norm_eps) {
    const int64_t n    = cur[0]->ne[0];
    const int64_t T    = cur[0]->ne[1];
    const int64_t rank = w_down[0]->ne[1];
    const bool has_norm = norm_w[0] != nullptr;

    GGML_ASSERT(T <= GGML_CUDA_LOOP_CTRL_MAX_TOKENS);
    cudaStream_t stream = ctx.stream();

    // Allocate guaranteed-disjoint scratch from pool for internal gate (or Split-K=3 float4 partials for T==1, rank==64)
    // and ctrl output when post-norm is fused.
    const bool want_split3 = (T == 1 && rank == 64 && (n % 4 == 0) && (n / 4) >= 384 && (n / 4) <= 768);
    ggml_cuda_pool_alloc<float> gate_alloc(ctx.pool(), (size_t) (want_split3 ? (3 * 3 * rank * 4) : (3 * T * rank)));
    ggml_cuda_pool_alloc<float> ctrl_alloc(ctx.pool());
    if (has_norm) {
        ctrl_alloc.alloc((size_t) (3 * T * n));
    }

    loop_ctrl_batch3_args a = {};
    a.gate_tmp = gate_alloc.ptr;
    a.n        = (int) n;
    a.n4       = (int) (n / 4);
    a.rank     = (int) rank;
    a.rank4    = (int) (rank / 4);
    a.T        = (int) T;
    a.eps      = eps;
    a.norm_eps = norm_eps;

    bool all_vec4 = (n % 4 == 0) && (rank % 4 == 0) && (((uintptr_t) a.gate_tmp & 15) == 0);
    for (int j = 0; j < 3; ++j) {
        a.cur[j]         = (const float *) cur[j]->data;
        a.msg[j]         = (const float *) msg[j]->data;
        a.wd[j]          = (const float *) w_down[j]->data;
        a.wg[j]          = (const float *) w_gain[j]->data;
        a.wf[j]          = (const float *) w_forget[j]->data;
        a.cur_s1[j]      = cur[j]->nb[1] / sizeof(float);
        a.msg_s1[j]      = msg[j]->nb[1] / sizeof(float);
        a.wd_s1[j]       = w_down[j]->nb[1] / sizeof(float);
        a.wg_s1[j]       = w_gain[j]->nb[1] / sizeof(float);
        a.wf_s1[j]       = w_forget[j]->nb[1] / sizeof(float);
        if (has_norm) {
            a.ctrl_dst[j]    = ctrl_alloc.ptr + (size_t) j * T * n;
            a.ctrl_dst_s1[j] = n;
            a.norm_w[j]      = (const float *) norm_w[j]->data;
            a.norm_dst[j]    = (float *) dst[j]->data;
            a.norm_dst_s1[j] = dst[j]->nb[1] / sizeof(float);
        } else {
            a.ctrl_dst[j]    = (float *) dst[j]->data;
            a.ctrl_dst_s1[j] = dst[j]->nb[1] / sizeof(float);
        }
        const bool j_ok =
            (a.cur_s1[j] % 4 == 0) && (a.msg_s1[j] % 4 == 0) && (a.wd_s1[j] % 4 == 0) &&
            (a.wg_s1[j] % 4 == 0) && (a.wf_s1[j] % 4 == 0) &&
            (((uintptr_t) a.cur[j] | (uintptr_t) a.msg[j] | (uintptr_t) a.wd[j] |
              (uintptr_t) a.wg[j] | (uintptr_t) a.wf[j]) & 15) == 0 &&
            (!has_norm || ((a.ctrl_dst_s1[j] % 4 == 0) && (a.norm_dst_s1[j] % 4 == 0) &&
                           (((uintptr_t) a.ctrl_dst[j] | (uintptr_t) a.norm_w[j] | (uintptr_t) a.norm_dst[j]) & 15) == 0));
        all_vec4 = all_vec4 && j_ok;
    }

    if (all_vec4) {
        bool all_wd_static = true;
        bool all_wu_static = true;
        for (int j = 0; j < 3; ++j) {
            if (!ggml_cuda_tensor_is_immutable_weights(w_down[j])) {
                all_wd_static = false;
            }
            if (!ggml_cuda_tensor_is_immutable_weights(w_gain[j]) ||
                !ggml_cuda_tensor_is_immutable_weights(w_forget[j])) {
                all_wu_static = false;
            }
        }
        if (want_split3) {
            const int chunk4 = (a.n4 + 2) / 3;
            const int down_bs = chunk4 <= 192 ? 192 : 256;
            const ggml_cuda_kernel_launch_params dp(dim3((unsigned) rank, 3, 3), dim3((unsigned) down_bs, 1, 1), 0, stream);
            if (down_bs == 192) {
                if (all_wd_static) {
                    ggml_cuda_kernel_launch(loop_ctrl_down_batch3_split3_f32_vec4<192, true>, dp, a, chunk4);
                } else {
                    ggml_cuda_kernel_launch(loop_ctrl_down_batch3_split3_f32_vec4<192, false>, dp, a, chunk4);
                }
            } else {
                if (all_wd_static) {
                    ggml_cuda_kernel_launch(loop_ctrl_down_batch3_split3_f32_vec4<256, true>, dp, a, chunk4);
                } else {
                    ggml_cuda_kernel_launch(loop_ctrl_down_batch3_split3_f32_vec4<256, false>, dp, a, chunk4);
                }
            }
            constexpr int ROWS_PER_BLOCK = 16;
            const ggml_cuda_kernel_launch_params up(
                    dim3((unsigned) ((n + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK), 3, 1), dim3(256, 1, 1), 0, stream);
            if (all_wu_static) {
                ggml_cuda_kernel_launch(loop_ctrl_up_batch3_split3_f32_vec4<true>, up, a);
            } else {
                ggml_cuda_kernel_launch(loop_ctrl_up_batch3_split3_f32_vec4<false>, up, a);
            }
        } else {
            bool use_down_t8_bf16 = (T >= 2 && T <= 8 && a.n4 <= 768);
            if (use_down_t8_bf16) {
                for (int j = 0; j < 3; ++j) {
                    if (a.wd_s1[j] != 2 * n) {
                        use_down_t8_bf16 = false;
                        break;
                    }
                    a.wd_bf16[j] = ggml_cuda_loop_ctrl_get_bf16_weight(ctx, w_down[j], 2 * n * rank, stream);
                    if (a.wd_bf16[j] == nullptr) {
                        use_down_t8_bf16 = false;
                        break;
                    }
                }
            }
            if (use_down_t8_bf16) {
                const unsigned n_r4 = (unsigned) ((rank + 3) / 4);
                if (a.n4 <= 576) {
                    const ggml_cuda_kernel_launch_params params(dim3(n_r4, 3, (unsigned) T), dim3(192, 1, 1), 0, stream);
                    ggml_cuda_kernel_launch(loop_ctrl_down_batch3_r4_bf16_vec4<192>, params, a);
                } else {
                    const ggml_cuda_kernel_launch_params params(dim3(n_r4, 3, (unsigned) T), dim3(256, 1, 1), 0, stream);
                    ggml_cuda_kernel_launch(loop_ctrl_down_batch3_r4_bf16_vec4<256>, params, a);
                }
            } else {
                const unsigned n_r4 = (unsigned) ((rank + 3) / 4);
                if (a.n4 <= 576) {
                    const ggml_cuda_kernel_launch_params params(dim3(n_r4, 3, (unsigned) T), dim3(192, 1, 1), 0, stream);
                    if (all_wd_static) {
                        ggml_cuda_kernel_launch(loop_ctrl_down_batch3_r4_f32_vec4<192, true>, params, a);
                    } else {
                        ggml_cuda_kernel_launch(loop_ctrl_down_batch3_r4_f32_vec4<192, false>, params, a);
                    }
                } else {
                    const ggml_cuda_kernel_launch_params params(dim3(n_r4, 3, (unsigned) T), dim3(256, 1, 1), 0, stream);
                    if (all_wd_static) {
                        ggml_cuda_kernel_launch(loop_ctrl_down_batch3_r4_f32_vec4<256, true>, params, a);
                    } else {
                        ggml_cuda_kernel_launch(loop_ctrl_down_batch3_r4_f32_vec4<256, false>, params, a);
                    }
                }
            }
            {
                bool use_up_t8_bf16 = (T >= 2 && T <= 8 && a.rank4 == 16);
                if (use_up_t8_bf16) {
                    for (int j = 0; j < 3; ++j) {
                        if (a.wg_s1[j] != rank || a.wf_s1[j] != rank) {
                            use_up_t8_bf16 = false;
                            break;
                        }
                        a.wg_bf16[j] = ggml_cuda_loop_ctrl_get_bf16_weight(ctx, w_gain[j],   n * rank, stream);
                        a.wf_bf16[j] = ggml_cuda_loop_ctrl_get_bf16_weight(ctx, w_forget[j], n * rank, stream);
                        if (a.wg_bf16[j] == nullptr || a.wf_bf16[j] == nullptr) {
                            use_up_t8_bf16 = false;
                            break;
                        }
                    }
                }
                if (use_up_t8_bf16) {
                    constexpr int ROWS_PER_BLOCK = 16;
                    const ggml_cuda_kernel_launch_params params(
                            dim3((unsigned) ((n + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK), 3, 1),
                            dim3(256, 1, 1), 0, stream);
                    ggml_cuda_kernel_launch(loop_ctrl_up_batch3_t8_bf16_vec4, params, a);
                } else if (a.rank4 == 16) {
                    constexpr int SUBWARP = 16;
                    constexpr int THREADS = 256;
                    constexpr int ROWS_PER_BLOCK = THREADS / SUBWARP;
                    const ggml_cuda_kernel_launch_params params(
                            dim3((unsigned) ((n + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK), 3, (unsigned) T),
                            dim3(THREADS, 1, 1), 0, stream);
                    if (all_wu_static) {
                        ggml_cuda_kernel_launch(loop_ctrl_up_batch3_f32_vec4<SUBWARP, true>, params, a);
                    } else {
                        ggml_cuda_kernel_launch(loop_ctrl_up_batch3_f32_vec4<SUBWARP, false>, params, a);
                    }
                } else if (a.rank4 < 16) {
                    constexpr int SUBWARP = 8;
                    constexpr int THREADS = 64;
                    constexpr int ROWS_PER_BLOCK = THREADS / SUBWARP;
                    const ggml_cuda_kernel_launch_params params(
                            dim3((unsigned) ((n + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK), 3, (unsigned) T),
                            dim3(THREADS, 1, 1), 0, stream);
                    if (all_wu_static) {
                        ggml_cuda_kernel_launch(loop_ctrl_up_batch3_f32_vec4<SUBWARP, true>, params, a);
                    } else {
                        ggml_cuda_kernel_launch(loop_ctrl_up_batch3_f32_vec4<SUBWARP, false>, params, a);
                    }
                } else {
                    constexpr int SUBWARP = 16;
                    constexpr int THREADS = 128;
                    constexpr int ROWS_PER_BLOCK = THREADS / SUBWARP;
                    const ggml_cuda_kernel_launch_params params(
                            dim3((unsigned) ((n + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK), 3, (unsigned) T),
                            dim3(THREADS, 1, 1), 0, stream);
                    if (all_wu_static) {
                        ggml_cuda_kernel_launch(loop_ctrl_up_batch3_f32_vec4<SUBWARP, true>, params, a);
                    } else {
                        ggml_cuda_kernel_launch(loop_ctrl_up_batch3_f32_vec4<SUBWARP, false>, params, a);
                    }
                }
            }
        }
        if (has_norm) {
            const bool all_nw_static =
                ggml_cuda_tensor_is_immutable_weights(norm_w[0]) &&
                ggml_cuda_tensor_is_immutable_weights(norm_w[1]) &&
                ggml_cuda_tensor_is_immutable_weights(norm_w[2]);
            if (a.n4 > 512 && a.n4 <= 576) {
                const ggml_cuda_kernel_launch_params params(dim3(3, (unsigned) T, 1), dim3(576, 1, 1), 0, stream);
                if (all_nw_static) {
                    ggml_cuda_kernel_launch((rms_norm_mul_batch3_f32_vec4<576, true, true>), params, a);
                } else {
                    ggml_cuda_kernel_launch((rms_norm_mul_batch3_f32_vec4<576, true, false>), params, a);
                }
            } else {
                const int block_size = a.n4 <= 256 ? 256 : 512;
                const ggml_cuda_kernel_launch_params params(dim3(3, (unsigned) T, 1), dim3(block_size, 1, 1), 0, stream);
                if (block_size == 512) {
                    if (a.n4 <= 1024) {
                        if (all_nw_static) {
                            ggml_cuda_kernel_launch((rms_norm_mul_batch3_f32_vec4<512, true, true>), params, a);
                        } else {
                            ggml_cuda_kernel_launch((rms_norm_mul_batch3_f32_vec4<512, true, false>), params, a);
                        }
                    } else {
                        ggml_cuda_kernel_launch((rms_norm_mul_batch3_f32_vec4<512, false, false>), params, a);
                    }
                } else {
                    ggml_cuda_kernel_launch((rms_norm_mul_batch3_f32_vec4<256, true, false>), params, a);
                }
            }
        }
        return;
    }

    // Scalar fallback for unaligned or non-multiple-of-4 dimensions.
    for (int j = 0; j < 3; ++j) {
        ggml_tensor tmp_gate = {};
        tmp_gate.ne[0] = rank; tmp_gate.ne[1] = T; tmp_gate.ne[2] = 1; tmp_gate.ne[3] = 1;
        tmp_gate.nb[0] = sizeof(float); tmp_gate.nb[1] = rank * sizeof(float);
        tmp_gate.data  = a.gate_tmp + (size_t) j * T * rank;
        if (has_norm) {
            ggml_tensor tmp_ctrl = *dst[j];
            tmp_ctrl.nb[0] = sizeof(float); tmp_ctrl.nb[1] = n * sizeof(float);
            tmp_ctrl.data  = a.ctrl_dst[j];
            ggml_cuda_op_loop_ctrl(ctx, cur[j], msg[j], eps, w_down[j], w_gain[j], w_forget[j], &tmp_gate, &tmp_ctrl);
            const ggml_cuda_kernel_launch_params params(dim3((unsigned) T, 1, 1), dim3(256, 1, 1), 0, stream);
            ggml_cuda_kernel_launch(rms_norm_mul_f32_scalar<256>, params,
                    a.ctrl_dst[j], a.norm_w[j], a.norm_dst[j], (int) n, n, a.norm_dst_s1[j], norm_eps);
        } else {
            ggml_cuda_op_loop_ctrl(ctx, cur[j], msg[j], eps, w_down[j], w_gain[j], w_forget[j], &tmp_gate, dst[j]);
        }
    }
}

// Prefill (T > 8) fused pair RMSNorm: block (t, 0) normalizes cur[:, t] -> dst[0..n-1, t];
// block (t, 1) normalizes msg[:, t] -> dst[n..2*n-1, t]. Keeps values in registers for n4 <= 768 (1-pass!).
template <int MAX_V4>
static __global__ void loop_ctrl_pair_rms_norm_f32_vec4(
        const float * cur, const float * msg, float * normed,
        const int n, const int64_t cur_s1, const int64_t msg_s1, const float eps) {
    ggml_cuda_pdl_lc();
    const int t   = blockIdx.x;
    const int src = blockIdx.y; // 0 = cur, 1 = msg
    const int tid = threadIdx.x;
    const int n4  = n / 4;

    ggml_cuda_pdl_sync();

    const float4 * in4  = reinterpret_cast<const float4 *>(src == 0 ? (cur + int64_t(t) * cur_s1) : (msg + int64_t(t) * msg_s1));
    float4       * out4 = reinterpret_cast<float4 *>(normed + int64_t(t) * (2 * n) + (src == 0 ? 0 : n));

    float4 cached[MAX_V4];
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < MAX_V4; ++k) {
        const int i4 = tid + k * 256;
        if (i4 < n4) {
            const float4 v = in4[i4];
            cached[k] = v;
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    }

    ss = warp_reduce_sum<WARP_SIZE>(ss);
    __shared__ float s_sum[8];
    const int warp = tid / WARP_SIZE;
    const int lane = tid % WARP_SIZE;
    if (lane == 0) {
        s_sum[warp] = ss;
    }
    __syncthreads();
    if (warp == 0) {
        float tot = lane < 8 ? s_sum[lane] : 0.0f;
        tot = warp_reduce_sum<WARP_SIZE>(tot);
        if (lane == 0) {
            s_sum[0] = rsqrtf(tot / float(n) + eps);
        }
    }
    __syncthreads();
    const float rstd = s_sum[0];

#pragma unroll
    for (int k = 0; k < MAX_V4; ++k) {
        const int i4 = tid + k * 256;
        if (i4 < n4) {
            const float4 v = cached[k];
            out4[i4] = make_float4(v.x * rstd, v.y * rstd, v.z * rstd, v.w * rstd);
        }
    }
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// Prefill fused pair RMSNorm directly to FP16: halves normed HBM write/read traffic and enables
// 2x faster FP16 Tensor Core w_down GEMM at identical 10-bit mantissa precision to TF32.
template <int MAX_V4, int BS = 256>
static __global__ void loop_ctrl_pair_rms_norm_f16_vec4(
        const float * cur, const float * msg, half * normed,
        const int n, const int64_t cur_s1, const int64_t msg_s1, const float eps) {
    ggml_cuda_pdl_lc();
    const int t   = blockIdx.x;
    const int src = blockIdx.y; // 0 = cur, 1 = msg
    const int tid = threadIdx.x;
    const int n4  = n / 4;

    ggml_cuda_pdl_sync();

    const float4 * in4  = reinterpret_cast<const float4 *>(src == 0 ? (cur + int64_t(t) * cur_s1) : (msg + int64_t(t) * msg_s1));
    uint2        * out4 = reinterpret_cast<uint2 *>(normed + int64_t(t) * (2 * n) + (src == 0 ? 0 : n));

    float4 cached[MAX_V4];
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < MAX_V4; ++k) {
        const int i4 = tid + k * BS;
        if (i4 < n4) {
            const float4 v = in4[i4];
            cached[k] = v;
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    }

    constexpr int NW = BS / WARP_SIZE;
    ss = warp_reduce_sum<WARP_SIZE>(ss);
    __shared__ float s_sum[NW];
    const int warp = tid / WARP_SIZE;
    const int lane = tid % WARP_SIZE;
    if (lane == 0) {
        s_sum[warp] = ss;
    }
    __syncthreads();
    if (warp == 0) {
        float tot = lane < NW ? s_sum[lane] : 0.0f;
        tot = warp_reduce_sum<WARP_SIZE>(tot);
        if (lane == 0) {
            s_sum[0] = rsqrtf(tot / float(n) + eps);
        }
    }
    __syncthreads();
    const float rstd = s_sum[0];

#pragma unroll
    for (int k = 0; k < MAX_V4; ++k) {
        const int i4 = tid + k * BS;
        if (i4 < n4) {
            const float4 v = cached[k];
            const half2 h0 = __floats2half2_rn(v.x * rstd, v.y * rstd);
            const half2 h1 = __floats2half2_rn(v.z * rstd, v.w * rstd);
            uint2 packed;
            packed.x = *reinterpret_cast<const uint32_t *>(&h0);
            packed.y = *reinterpret_cast<const uint32_t *>(&h1);
            out4[i4] = packed;
        }
    }
}

static __global__ void loop_ctrl_wd_f32_to_f16_check_kernel(
        const float * src, half * dst, const int64_t ne, uint32_t * out_of_range) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < ne) {
        const float v = src[i];
        const half h = __float2half_rn(v);
        // Reject overflow/NaN/Inf AND nonzero values that underflow to zero in FP16.
        if (!(fabsf(v) <= 65504.0f) || (v != 0.0f && __half2float(h) == 0.0f)) {
            *out_of_range = 1u;
        }
        dst[i] = h;
    }
}

struct loop_ctrl_prefill3_args {
    const float * cur[3];
    const float * msg[3];
    const float * wg[3];
    const float * wf[3];
    float       * dst[3];
    int64_t       cur_s1[3];
    int64_t       msg_s1[3];
    int64_t       wg_s1[3];
    int64_t       wf_s1[3];
    int64_t       dst_s1[3];
    bool          shared_cur;
};

template <int MAX_V4, int BS>
static __global__ void loop_ctrl_pair_rms_norm_f16_batch3_vec4(
        const loop_ctrl_prefill3_args a, half * normed,
        const int n, const int T, const float eps) {
    ggml_cuda_pdl_lc();
    const int t   = blockIdx.x;
    const int by  = blockIdx.y;
    const int tid = threadIdx.x;
    const int n4  = n / 4;
    const int64_t stride_j = int64_t(T) * (2 * n);

    ggml_cuda_pdl_sync();

    const bool write_all_cur = a.shared_cur && (by == 0);
    const int  j   = a.shared_cur ? (by == 0 ? 0 : by - 1) : (by >> 1);
    const int  src = a.shared_cur ? (by == 0 ? 0 : 1)      : (by & 1);

    const float4 * in4 = reinterpret_cast<const float4 *>(
        src == 0 ? (a.cur[j] + int64_t(t) * a.cur_s1[j]) : (a.msg[j] + int64_t(t) * a.msg_s1[j]));

    float4 cached[MAX_V4];
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < MAX_V4; ++k) {
        const int i4 = tid + k * BS;
        if (i4 < n4) {
            const float4 v = in4[i4];
            cached[k] = v;
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    }

    constexpr int NW = BS / WARP_SIZE;
    ss = warp_reduce_sum<WARP_SIZE>(ss);
    __shared__ float s_sum[NW];
    const int warp = tid / WARP_SIZE;
    const int lane = tid % WARP_SIZE;
    if (lane == 0) {
        s_sum[warp] = ss;
    }
    __syncthreads();
    if (warp == 0) {
        float tot = lane < NW ? s_sum[lane] : 0.0f;
        tot = warp_reduce_sum<WARP_SIZE>(tot);
        if (lane == 0) {
            s_sum[0] = rsqrtf(tot / float(n) + eps);
        }
    }
    __syncthreads();
    const float rstd = s_sum[0];

    if (write_all_cur) {
        uint2 * out0 = reinterpret_cast<uint2 *>(normed + 0 * stride_j + int64_t(t) * (2 * n));
        uint2 * out1 = reinterpret_cast<uint2 *>(normed + 1 * stride_j + int64_t(t) * (2 * n));
        uint2 * out2 = reinterpret_cast<uint2 *>(normed + 2 * stride_j + int64_t(t) * (2 * n));
#pragma unroll
        for (int k = 0; k < MAX_V4; ++k) {
            const int i4 = tid + k * BS;
            if (i4 < n4) {
                const float4 v = cached[k];
                const half2 h0 = __floats2half2_rn(v.x * rstd, v.y * rstd);
                const half2 h1 = __floats2half2_rn(v.z * rstd, v.w * rstd);
                uint2 packed;
                packed.x = *reinterpret_cast<const uint32_t *>(&h0);
                packed.y = *reinterpret_cast<const uint32_t *>(&h1);
                out0[i4] = packed;
                out1[i4] = packed;
                out2[i4] = packed;
            }
        }
    } else {
        uint2 * out4 = reinterpret_cast<uint2 *>(normed + int64_t(j) * stride_j + int64_t(t) * (2 * n) + (src == 0 ? 0 : n));
#pragma unroll
        for (int k = 0; k < MAX_V4; ++k) {
            const int i4 = tid + k * BS;
            if (i4 < n4) {
                const float4 v = cached[k];
                const half2 h0 = __floats2half2_rn(v.x * rstd, v.y * rstd);
                const half2 h1 = __floats2half2_rn(v.z * rstd, v.w * rstd);
                uint2 packed;
                packed.x = *reinterpret_cast<const uint32_t *>(&h0);
                packed.y = *reinterpret_cast<const uint32_t *>(&h1);
                out4[i4] = packed;
            }
        }
    }
}

static __device__ __forceinline__ uint32_t f32_to_tf32(float x) {
    uint32_t r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
#else
    r = __float_as_uint(x);
#endif
    return r;
}

static __device__ __forceinline__ float tanh_approx_f32(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_TURING
    float y;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
#else
    return tanhf(x);
#endif
}

__launch_bounds__(128, 4)
static __global__ void loop_ctrl_up_blend_tf32_batch3_kernel(
        const float * gate_base, const loop_ctrl_prefill3_args a,
        const int n, const int T, const int rank) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    ggml_cuda_pdl_lc();
    const int d0   = blockIdx.x * 64;
    const int t0   = blockIdx.y * 32;
    const int j    = blockIdx.z;
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid  = warp * 32 + lane;

    const float * gate = gate_base + int64_t(j) * T * rank;
    const float * wg   = a.wg[j];
    const float * wf   = a.wf[j];
    const float * cur  = a.cur[j];
    const float * msg  = a.msg[j];
    float       * dst  = a.dst[j];
    const int64_t wg_s1  = a.wg_s1[j];
    const int64_t wf_s1  = a.wf_s1[j];
    const int64_t cur_s1 = a.cur_s1[j];
    const int64_t msg_s1 = a.msg_s1[j];
    const int64_t dst_s1 = a.dst_s1[j];

    __shared__ uint32_t s_gate[32][36];
    __shared__ uint32_t s_wg[64][36];
    __shared__ uint32_t s_wf[64][36];

    const int m_base = (warp >> 1) * 16;
    const int n_base = (warp & 1) * 32;

    float acc_g[4][4] = {};
    float acc_f[4][4] = {};

    const bool gate_vec4 = (rank % 4 == 0) && ((uintptr_t(gate) & 15) == 0);
    const bool w_vec4    = (rank % 4 == 0) && (wg_s1 % 4 == 0) && (wf_s1 % 4 == 0) &&
                           (((uintptr_t(wg) | uintptr_t(wf)) & 15) == 0);

    ggml_cuda_pdl_sync();
    for (int k0 = 0; k0 < rank; k0 += 32) {
#pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            const int idx = iter * 128 + tid;
            const int r   = idx >> 3;
            const int c4  = (idx & 7) << 2;
            const int k   = k0 + c4;
            if (gate_vec4 && t0 + r < T && k + 3 < rank) {
                const float4 v = *reinterpret_cast<const float4 *>(gate + int64_t(t0 + r) * rank + k);
                s_gate[r][c4 + 0] = f32_to_tf32(v.x);
                s_gate[r][c4 + 1] = f32_to_tf32(v.y);
                s_gate[r][c4 + 2] = f32_to_tf32(v.z);
                s_gate[r][c4 + 3] = f32_to_tf32(v.w);
            } else {
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const float v = (t0 + r < T && k + u < rank) ? gate[int64_t(t0 + r) * rank + k + u] : 0.0f;
                    s_gate[r][c4 + u] = f32_to_tf32(v);
                }
            }
        }
#pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            const int idx = iter * 128 + tid;
            const int r   = idx >> 3;
            const int c4  = (idx & 7) << 2;
            const int k   = k0 + c4;
            if (w_vec4 && d0 + r < n && k + 3 < rank) {
                const float4 vg = *reinterpret_cast<const float4 *>(wg + int64_t(d0 + r) * wg_s1 + k);
                const float4 vf = *reinterpret_cast<const float4 *>(wf + int64_t(d0 + r) * wf_s1 + k);
                s_wg[r][c4 + 0] = f32_to_tf32(vg.x);
                s_wg[r][c4 + 1] = f32_to_tf32(vg.y);
                s_wg[r][c4 + 2] = f32_to_tf32(vg.z);
                s_wg[r][c4 + 3] = f32_to_tf32(vg.w);
                s_wf[r][c4 + 0] = f32_to_tf32(vf.x);
                s_wf[r][c4 + 1] = f32_to_tf32(vf.y);
                s_wf[r][c4 + 2] = f32_to_tf32(vf.z);
                s_wf[r][c4 + 3] = f32_to_tf32(vf.w);
            } else {
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const float vg = (d0 + r < n && k + u < rank) ? wg[int64_t(d0 + r) * wg_s1 + k + u] : 0.0f;
                    const float vf = (d0 + r < n && k + u < rank) ? wf[int64_t(d0 + r) * wf_s1 + k + u] : 0.0f;
                    s_wg[r][c4 + u] = f32_to_tf32(vg);
                    s_wf[r][c4 + u] = f32_to_tf32(vf);
                }
            }
        }
        __syncthreads();

        const int r0  = m_base + (lane >> 2);
        const int r1  = r0 + 8;
        const int l_k = lane & 3;
        const int l_n = lane >> 2;
#pragma unroll
        for (int kk = 0; kk < 32; kk += 8) {
            const int c0 = kk + l_k;
            const int c1 = c0 + 4;
            const uint32_t a0 = s_gate[r0][c0];
            const uint32_t a1 = s_gate[r1][c0];
            const uint32_t a2 = s_gate[r0][c1];
            const uint32_t a3 = s_gate[r1][c1];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int dn = n_base + nt * 8 + l_n;
                const uint32_t bg0 = s_wg[dn][c0];
                const uint32_t bg1 = s_wg[dn][c1];
                asm volatile(
                    "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                    : "+f"(acc_g[nt][0]), "+f"(acc_g[nt][1]), "+f"(acc_g[nt][2]), "+f"(acc_g[nt][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bg0), "r"(bg1));
                const uint32_t bf0 = s_wf[dn][c0];
                const uint32_t bf1 = s_wf[dn][c1];
                asm volatile(
                    "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                    : "+f"(acc_f[nt][0]), "+f"(acc_f[nt][1]), "+f"(acc_f[nt][2]), "+f"(acc_f[nt][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bf0), "r"(bf1));
            }
        }
        __syncthreads();
    }

    const int tr0 = t0 + m_base + (lane >> 2);
    const int tr1 = tr0 + 8;
    const bool vec2_ok = ((cur_s1 | msg_s1 | dst_s1) & 1) == 0 &&
                         (((uintptr_t(cur) | uintptr_t(msg) | uintptr_t(dst)) & 7) == 0);
    auto blend = [] __device__ (float c, float m, float f, float g) -> float {
        const float v = __fsub_rn(c, __fmul_rn(tanh_approx_f32(f), c));
        return __fadd_rn(v, __fmul_rn(tanh_approx_f32(g), m));
    };

#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int dc0 = d0 + n_base + nt * 8 + (lane & 3) * 2;
        if (tr0 < T) {
            if (vec2_ok && dc0 + 1 < n) {
                const float2 c = *reinterpret_cast<const float2 *>(cur + int64_t(tr0) * cur_s1 + dc0);
                const float2 m = *reinterpret_cast<const float2 *>(msg + int64_t(tr0) * msg_s1 + dc0);
                *reinterpret_cast<float2 *>(dst + int64_t(tr0) * dst_s1 + dc0) = make_float2(
                    blend(c.x, m.x, acc_f[nt][0], acc_g[nt][0]),
                    blend(c.y, m.y, acc_f[nt][1], acc_g[nt][1]));
            } else {
                if (dc0 < n) {
                    dst[int64_t(tr0) * dst_s1 + dc0] = blend(
                        cur[int64_t(tr0) * cur_s1 + dc0], msg[int64_t(tr0) * msg_s1 + dc0], acc_f[nt][0], acc_g[nt][0]);
                }
                if (dc0 + 1 < n) {
                    dst[int64_t(tr0) * dst_s1 + dc0 + 1] = blend(
                        cur[int64_t(tr0) * cur_s1 + dc0 + 1], msg[int64_t(tr0) * msg_s1 + dc0 + 1], acc_f[nt][1], acc_g[nt][1]);
                }
            }
        }
        if (tr1 < T) {
            if (vec2_ok && dc0 + 1 < n) {
                const float2 c = *reinterpret_cast<const float2 *>(cur + int64_t(tr1) * cur_s1 + dc0);
                const float2 m = *reinterpret_cast<const float2 *>(msg + int64_t(tr1) * msg_s1 + dc0);
                *reinterpret_cast<float2 *>(dst + int64_t(tr1) * dst_s1 + dc0) = make_float2(
                    blend(c.x, m.x, acc_f[nt][2], acc_g[nt][2]),
                    blend(c.y, m.y, acc_f[nt][3], acc_g[nt][3]));
            } else {
                if (dc0 < n) {
                    dst[int64_t(tr1) * dst_s1 + dc0] = blend(
                        cur[int64_t(tr1) * cur_s1 + dc0], msg[int64_t(tr1) * msg_s1 + dc0], acc_f[nt][2], acc_g[nt][2]);
                }
                if (dc0 + 1 < n) {
                    dst[int64_t(tr1) * dst_s1 + dc0 + 1] = blend(
                        cur[int64_t(tr1) * cur_s1 + dc0 + 1], msg[int64_t(tr1) * msg_s1 + dc0 + 1], acc_f[nt][3], acc_g[nt][3]);
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(gate_base, a, n, T, rank);
    NO_DEVICE_CODE;
#endif
}
#endif

static __global__ void loop_ctrl_pair_rms_norm_f32_scalar(
        const float * cur, const float * msg, float * normed,
        const int n, const int64_t cur_s1, const int64_t msg_s1, const float eps) {
    ggml_cuda_pdl_lc();
    const int t   = blockIdx.x;
    const int src = blockIdx.y;
    const int tid = threadIdx.x;

    ggml_cuda_pdl_sync();

    const float * in  = src == 0 ? (cur + int64_t(t) * cur_s1) : (msg + int64_t(t) * msg_s1);
    float       * out = normed + int64_t(t) * (2 * n) + (src == 0 ? 0 : n);

    float ss = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) {
        const float v = in[i];
        ss += v * v;
    }
    ss = warp_reduce_sum<WARP_SIZE>(ss);
    __shared__ float s_sum[8];
    const int warp = tid / WARP_SIZE;
    const int lane = tid % WARP_SIZE;
    if (lane == 0) {
        s_sum[warp] = ss;
    }
    __syncthreads();
    if (warp == 0) {
        float tot = lane < 8 ? s_sum[lane] : 0.0f;
        tot = warp_reduce_sum<WARP_SIZE>(tot);
        if (lane == 0) {
            s_sum[0] = rsqrtf(tot / float(n) + eps);
        }
    }
    __syncthreads();
    const float rstd = s_sum[0];
    for (int i = tid; i < n; i += blockDim.x) {
        out[i] = in[i] * rstd;
    }
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// Prefill fused loop_ctrl up + tanh + blend using TF32 mma.m16n8k8.
// Tile: BT=32 tokens x BD=64 channels, BK=32 rank per step, 4 warps (2x2 warp grid, 128 threads), 23 KiB SMEM.
// Halves register pressure vs BT=64 (4 CTAs/SM) and eliminates wave quantization on pp512 (576 CTAs).
__launch_bounds__(128, 4)
static __global__ void loop_ctrl_up_blend_tf32_kernel(
        const float * gate,
        const float * wg,
        const float * wf,
        const float * cur,
        const float * msg,
        float       * dst,
        const int n, const int T, const int rank,
        const int64_t gate_s1, const int64_t wg_s1, const int64_t wf_s1,
        const int64_t cur_s1, const int64_t msg_s1, const int64_t dst_s1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    ggml_cuda_pdl_lc();
    const int d0   = blockIdx.x * 64;
    const int t0   = blockIdx.y * 32;
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid  = warp * 32 + lane;

    __shared__ uint32_t s_gate[32][36];
    __shared__ uint32_t s_wg[64][36];
    __shared__ uint32_t s_wf[64][36];

    const int m_base = (warp >> 1) * 16;
    const int n_base = (warp & 1) * 32;

    float acc_g[4][4] = {};
    float acc_f[4][4] = {};

    const bool gate_vec4 = (rank % 4 == 0) && (gate_s1 % 4 == 0) && ((uintptr_t(gate) & 15) == 0);
    const bool w_vec4    = (rank % 4 == 0) && (wg_s1 % 4 == 0) && (wf_s1 % 4 == 0) &&
                           (((uintptr_t(wg) | uintptr_t(wf)) & 15) == 0);

    ggml_cuda_pdl_sync();
    for (int k0 = 0; k0 < rank; k0 += 32) {
        // Load 32x32 gate tile (256 float4s = 2 per thread) and 64x32 weight tiles (512 float4s = 4 per thread).
#pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            const int idx = iter * 128 + tid;
            const int r   = idx >> 3;       // 0..31
            const int c4  = (idx & 7) << 2; // 0,4,...,28
            const int k   = k0 + c4;

            if (gate_vec4 && t0 + r < T && k + 3 < rank) {
                const float4 v = *reinterpret_cast<const float4 *>(gate + int64_t(t0 + r) * gate_s1 + k);
                s_gate[r][c4 + 0] = f32_to_tf32(v.x);
                s_gate[r][c4 + 1] = f32_to_tf32(v.y);
                s_gate[r][c4 + 2] = f32_to_tf32(v.z);
                s_gate[r][c4 + 3] = f32_to_tf32(v.w);
            } else {
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const float v = (t0 + r < T && k + u < rank) ? gate[int64_t(t0 + r) * gate_s1 + k + u] : 0.0f;
                    s_gate[r][c4 + u] = f32_to_tf32(v);
                }
            }
        }
#pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            const int idx = iter * 128 + tid;
            const int r   = idx >> 3;       // 0..63
            const int c4  = (idx & 7) << 2; // 0,4,...,28
            const int k   = k0 + c4;

            if (w_vec4 && d0 + r < n && k + 3 < rank) {
                const float4 vg = *reinterpret_cast<const float4 *>(wg + int64_t(d0 + r) * wg_s1 + k);
                const float4 vf = *reinterpret_cast<const float4 *>(wf + int64_t(d0 + r) * wf_s1 + k);
                s_wg[r][c4 + 0] = f32_to_tf32(vg.x);
                s_wg[r][c4 + 1] = f32_to_tf32(vg.y);
                s_wg[r][c4 + 2] = f32_to_tf32(vg.z);
                s_wg[r][c4 + 3] = f32_to_tf32(vg.w);
                s_wf[r][c4 + 0] = f32_to_tf32(vf.x);
                s_wf[r][c4 + 1] = f32_to_tf32(vf.y);
                s_wf[r][c4 + 2] = f32_to_tf32(vf.z);
                s_wf[r][c4 + 3] = f32_to_tf32(vf.w);
            } else {
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const float vg = (d0 + r < n && k + u < rank) ? wg[int64_t(d0 + r) * wg_s1 + k + u] : 0.0f;
                    const float vf = (d0 + r < n && k + u < rank) ? wf[int64_t(d0 + r) * wf_s1 + k + u] : 0.0f;
                    s_wg[r][c4 + u] = f32_to_tf32(vg);
                    s_wf[r][c4 + u] = f32_to_tf32(vf);
                }
            }
        }
        __syncthreads();

        const int r0  = m_base + (lane >> 2);
        const int r1  = r0 + 8;
        const int l_k = lane & 3;
        const int l_n = lane >> 2;

#pragma unroll
        for (int kk = 0; kk < 32; kk += 8) {
            const int c0 = kk + l_k;
            const int c1 = c0 + 4;
            const uint32_t a0 = s_gate[r0][c0];
            const uint32_t a1 = s_gate[r1][c0];
            const uint32_t a2 = s_gate[r0][c1];
            const uint32_t a3 = s_gate[r1][c1];

#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int dn = n_base + nt * 8 + l_n;
                const uint32_t bg0 = s_wg[dn][c0];
                const uint32_t bg1 = s_wg[dn][c1];
                asm volatile(
                    "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                    : "+f"(acc_g[nt][0]), "+f"(acc_g[nt][1]), "+f"(acc_g[nt][2]), "+f"(acc_g[nt][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bg0), "r"(bg1));

                const uint32_t bf0 = s_wf[dn][c0];
                const uint32_t bf1 = s_wf[dn][c1];
                asm volatile(
                    "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                    : "+f"(acc_f[nt][0]), "+f"(acc_f[nt][1]), "+f"(acc_f[nt][2]), "+f"(acc_f[nt][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bf0), "r"(bf1));
            }
        }
        __syncthreads();
    }

    const int tr0 = t0 + m_base + (lane >> 2);
    const int tr1 = tr0 + 8;
    const bool vec2_ok = ((cur_s1 | msg_s1 | dst_s1) & 1) == 0 &&
                         (((uintptr_t(cur) | uintptr_t(msg) | uintptr_t(dst)) & 7) == 0);

    auto blend = [] __device__ (float c, float m, float f, float g) -> float {
        const float a = __fsub_rn(c, __fmul_rn(tanh_approx_f32(f), c));
        return __fadd_rn(a, __fmul_rn(tanh_approx_f32(g), m));
    };

#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int dc0 = d0 + n_base + nt * 8 + (lane & 3) * 2;
        if (tr0 < T) {
            if (vec2_ok && dc0 + 1 < n) {
                const float2 c = *reinterpret_cast<const float2 *>(cur + int64_t(tr0) * cur_s1 + dc0);
                const float2 m = *reinterpret_cast<const float2 *>(msg + int64_t(tr0) * msg_s1 + dc0);
                *reinterpret_cast<float2 *>(dst + int64_t(tr0) * dst_s1 + dc0) = make_float2(
                    blend(c.x, m.x, acc_f[nt][0], acc_g[nt][0]),
                    blend(c.y, m.y, acc_f[nt][1], acc_g[nt][1]));
            } else {
                if (dc0 < n) {
                    dst[int64_t(tr0) * dst_s1 + dc0] = blend(
                        cur[int64_t(tr0) * cur_s1 + dc0], msg[int64_t(tr0) * msg_s1 + dc0], acc_f[nt][0], acc_g[nt][0]);
                }
                if (dc0 + 1 < n) {
                    dst[int64_t(tr0) * dst_s1 + dc0 + 1] = blend(
                        cur[int64_t(tr0) * cur_s1 + dc0 + 1], msg[int64_t(tr0) * msg_s1 + dc0 + 1], acc_f[nt][1], acc_g[nt][1]);
                }
            }
        }
        if (tr1 < T) {
            if (vec2_ok && dc0 + 1 < n) {
                const float2 c = *reinterpret_cast<const float2 *>(cur + int64_t(tr1) * cur_s1 + dc0);
                const float2 m = *reinterpret_cast<const float2 *>(msg + int64_t(tr1) * msg_s1 + dc0);
                *reinterpret_cast<float2 *>(dst + int64_t(tr1) * dst_s1 + dc0) = make_float2(
                    blend(c.x, m.x, acc_f[nt][2], acc_g[nt][2]),
                    blend(c.y, m.y, acc_f[nt][3], acc_g[nt][3]));
            } else {
                if (dc0 < n) {
                    dst[int64_t(tr1) * dst_s1 + dc0] = blend(
                        cur[int64_t(tr1) * cur_s1 + dc0], msg[int64_t(tr1) * msg_s1 + dc0], acc_f[nt][2], acc_g[nt][2]);
                }
                if (dc0 + 1 < n) {
                    dst[int64_t(tr1) * dst_s1 + dc0 + 1] = blend(
                        cur[int64_t(tr1) * cur_s1 + dc0 + 1], msg[int64_t(tr1) * msg_s1 + dc0 + 1], acc_f[nt][3], acc_g[nt][3]);
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(gate, wg, wf, cur, msg, dst, n, T, rank, gate_s1, wg_s1, wf_s1, cur_s1, msg_s1, dst_s1);
    NO_DEVICE_CODE;
#endif
}
#endif // !GGML_USE_HIP && !GGML_USE_MUSA

void ggml_cuda_op_loop_ctrl_prefill(ggml_backend_cuda_context & ctx, const ggml_tensor * cur, const ggml_tensor * msg, float eps,
        const ggml_tensor * w_down, const ggml_tensor * w_gain, const ggml_tensor * w_forget, ggml_tensor * gate, ggml_tensor * dst) {
    const int64_t n    = cur->ne[0];
    const int64_t T    = cur->ne[1];
    const int64_t rank = w_down->ne[1];

    GGML_ASSERT(cur->nb[0] == sizeof(float) && msg->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float));
    GGML_ASSERT(w_down->ne[0] == 2*n && w_gain->ne[0] == rank && w_forget->ne[0] == rank && w_gain->ne[1] == n && w_forget->ne[1] == n);

    cudaStream_t stream = ctx.stream();
    const int64_t cur_s1 = cur->nb[1] / sizeof(float);
    const int64_t msg_s1 = msg->nb[1] / sizeof(float);
    const int64_t wd_s1  = w_down->nb[1] / sizeof(float);
    const int64_t wg_s1  = w_gain->nb[1] / sizeof(float);
    const int64_t wf_s1  = w_forget->nb[1] / sizeof(float);
    const int64_t dst_s1 = dst->nb[1] / sizeof(float);

    ggml_cuda_pool_alloc<float> gate_alloc(ctx.pool());
    float * gate_ptr = nullptr;
    int64_t gate_s1  = rank;
    if (gate != nullptr) {
        gate_ptr = (float *) gate->data;
        gate_s1  = gate->nb[1] / sizeof(float);
    } else {
        gate_alloc.alloc(size_t(rank) * size_t(T));
        gate_ptr = gate_alloc.ptr;
        gate_s1  = rank;
    }

    const float alpha = 1.0f;
    const float beta  = 0.0f;
    cublasHandle_t cublas_h = ctx.cublas_handle();
    CUBLAS_CHECK(cublasSetStream(cublas_h, stream));
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const bool vec4_ok = (n % 4 == 0) && (cur_s1 % 4 == 0) && (msg_s1 % 4 == 0) &&
        (((uintptr_t(cur->data) | uintptr_t(msg->data)) & 15) == 0);

    // Fast FP16 down path (same 10-bit mantissa as TF32, 2x less normed/weight traffic & 2x Tensor Core peak):
    half * wd_f16 = nullptr;
    if (cc >= GGML_CUDA_CC_AMPERE && vec4_ok && n / 4 <= 768 && wd_s1 == 2 * n &&
            ggml_cuda_tensor_is_immutable_weights(w_down) &&
            ctx.cached_weight_epoch == ggml_cuda_weight_buffer_epoch().load(std::memory_order_relaxed)) {
        const int64_t ne_wd = 2 * n * rank;
        const ggml_backend_cuda_context::cached_weight_key key{w_down->data, nullptr, nullptr, ne_wd, 0};
        auto it = ctx.loop_ctrl_wd_f16_cache.find(key);
        if (it != ctx.loop_ctrl_wd_f16_cache.end()) {
            ggml_backend_cuda_context::wait_cached_weight_ready(it->second.producer_stream, it->second.ready_event, stream);
            wd_f16 = reinterpret_cast<half *>(it->second.dev_ptr);
        } else {
            cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
                    cap_status == cudaStreamCaptureStatusNone) {
                half * dev_wd = nullptr;
                uint32_t * d_flag = nullptr;
                if (cudaMalloc(&dev_wd, size_t(ne_wd) * sizeof(half)) == cudaSuccess &&
                        cudaMalloc(&d_flag, sizeof(uint32_t)) == cudaSuccess) {
                    CUDA_CHECK(cudaMemsetAsync(d_flag, 0, sizeof(uint32_t), stream));
                    const int threads = 256;
                    const int blocks  = int((ne_wd + threads - 1) / threads);
                    loop_ctrl_wd_f32_to_f16_check_kernel<<<blocks, threads, 0, stream>>>(
                        (const float *) w_down->data, dev_wd, ne_wd, d_flag);
                    CUDA_CHECK(cudaGetLastError());
                    uint32_t h_flag = 1u;
                    CUDA_CHECK(cudaMemcpyAsync(&h_flag, d_flag, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    CUDA_CHECK(cudaFree(d_flag));
                    if (h_flag == 0u) {
                        ctx.loop_ctrl_wd_f16_cache.emplace(key, ggml_backend_cuda_context::cached_weight_entry{dev_wd, nullptr, nullptr});
                        wd_f16 = dev_wd;
                    } else {
                        CUDA_CHECK(cudaFree(dev_wd));
                        ctx.loop_ctrl_wd_f16_cache.emplace(key, ggml_backend_cuda_context::cached_weight_entry{nullptr, nullptr, nullptr});
                    }
                } else {
                    if (dev_wd) { (void) cudaFree(dev_wd); }
                    if (d_flag) { (void) cudaFree(d_flag); }
                }
            }
        }
    }

    if (wd_f16 != nullptr) {
        ggml_cuda_pool_alloc<half> normed_f16(ctx.pool(), size_t(2 * n) * size_t(T));
        const dim3 norm_grid((unsigned) T, 2, 1);
        if (n / 4 <= 576) {
            const ggml_cuda_kernel_launch_params norm_params(norm_grid, dim3(192, 1, 1), 0, stream);
            ggml_cuda_kernel_launch(loop_ctrl_pair_rms_norm_f16_vec4<3, 192>, norm_params,
                (const float *) cur->data, (const float *) msg->data, normed_f16.ptr,
                (int) n, cur_s1, msg_s1, eps);
        } else {
            const ggml_cuda_kernel_launch_params norm_params(norm_grid, dim3(256, 1, 1), 0, stream);
            ggml_cuda_kernel_launch(loop_ctrl_pair_rms_norm_f16_vec4<3, 256>, norm_params,
                (const float *) cur->data, (const float *) msg->data, normed_f16.ptr,
                (int) n, cur_s1, msg_s1, eps);
        }
        CUBLAS_CHECK(cublasGemmEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
            (int) rank, (int) T, (int) (2 * n),
            &alpha, wd_f16, CUDA_R_16F, (int) (2 * n),
                    normed_f16.ptr, CUDA_R_16F, (int) (2 * n),
            &beta,  gate_ptr, CUDA_R_32F, (int) gate_s1,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else
#endif
    {
        // 1. Fused pair RMSNorm into pool buffer [2*n, T] F32.
        ggml_cuda_pool_alloc<float> normed_alloc(ctx.pool(), size_t(2 * n) * size_t(T));
        const bool vec4_f32_ok = (n % 4 == 0) && (cur_s1 % 4 == 0) && (msg_s1 % 4 == 0) &&
            (((uintptr_t(cur->data) | uintptr_t(msg->data) | uintptr_t(normed_alloc.ptr)) & 15) == 0);
        const dim3 norm_grid((unsigned) T, 2, 1);
        const ggml_cuda_kernel_launch_params norm_params(norm_grid, dim3(256, 1, 1), 0, stream);
        if (vec4_f32_ok && n / 4 <= 768) {
            ggml_cuda_kernel_launch(loop_ctrl_pair_rms_norm_f32_vec4<3>, norm_params,
                (const float *) cur->data, (const float *) msg->data, normed_alloc.ptr,
                (int) n, cur_s1, msg_s1, eps);
        } else {
            ggml_cuda_kernel_launch(loop_ctrl_pair_rms_norm_f32_scalar, norm_params,
                (const float *) cur->data, (const float *) msg->data, normed_alloc.ptr,
                (int) n, cur_s1, msg_s1, eps);
        }

        // 2. Down projection via cuBLAS TF32: gate[rank, T] = w_down^T * normed.
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        if (cc >= GGML_CUDA_CC_AMPERE) {
            CUBLAS_CHECK(cublasGemmEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                (int) rank, (int) T, (int) (2 * n),
                &alpha, w_down->data, CUDA_R_32F, (int) wd_s1,
                        normed_alloc.ptr, CUDA_R_32F, (int) (2 * n),
                &beta,  gate_ptr, CUDA_R_32F, (int) gate_s1,
                CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        } else
#endif
        {
            CUBLAS_CHECK(cublasSgemm(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                (int) rank, (int) T, (int) (2 * n),
                &alpha, (const float *) w_down->data, (int) wd_s1,
                        normed_alloc.ptr, (int) (2 * n),
                &beta,  gate_ptr, (int) gate_s1));
        }
    }

    // 3. Fused TF32 MMA up + tanh + blend (zero gain/forget VRAM buffers).
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (cc >= GGML_CUDA_CC_AMPERE) {
        const dim3 up_grid((unsigned) ((n + 63) / 64), (unsigned) ((T + 31) / 32), 1);
        const ggml_cuda_kernel_launch_params up_params(up_grid, dim3(32, 4, 1), 0, stream);
        ggml_cuda_kernel_launch(loop_ctrl_up_blend_tf32_kernel, up_params,
            gate_ptr, (const float *) w_gain->data, (const float *) w_forget->data,
            (const float *) cur->data, (const float *) msg->data, (float *) dst->data,
            (int) n, (int) T, (int) rank,
            gate_s1, wg_s1, wf_s1, cur_s1, msg_s1, dst_s1);
        return;
    }
#endif
    GGML_ABORT("ggml_cuda_op_loop_ctrl_prefill requires SM >= 80");
}

void ggml_cuda_op_loop_ctrl_prefill_batch3(ggml_backend_cuda_context & ctx,
        const ggml_tensor * const cur[3], const ggml_tensor * const msg[3], float eps,
        const ggml_tensor * const w_down[3], const ggml_tensor * const w_gain[3], const ggml_tensor * const w_forget[3],
        ggml_tensor * const dst[3]) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const int64_t n    = cur[0]->ne[0];
    const int64_t T    = cur[0]->ne[1];
    const int64_t rank = w_down[0]->ne[1];
    const int cc       = ggml_cuda_info().devices[ctx.device].cc;
    cudaStream_t stream = ctx.stream();

    loop_ctrl_prefill3_args a = {};
    bool ok = (cc >= GGML_CUDA_CC_AMPERE) && (n % 4 == 0) && (n / 4 <= 576);
    for (int j = 0; j < 3; ++j) {
        a.cur[j]    = (const float *) cur[j]->data;
        a.msg[j]    = (const float *) msg[j]->data;
        a.wg[j]     = (const float *) w_gain[j]->data;
        a.wf[j]     = (const float *) w_forget[j]->data;
        a.dst[j]    = (float *) dst[j]->data;
        a.cur_s1[j] = cur[j]->nb[1] / sizeof(float);
        a.msg_s1[j] = msg[j]->nb[1] / sizeof(float);
        a.wg_s1[j]  = w_gain[j]->nb[1] / sizeof(float);
        a.wf_s1[j]  = w_forget[j]->nb[1] / sizeof(float);
        a.dst_s1[j] = dst[j]->nb[1] / sizeof(float);
        ok = ok && (a.cur_s1[j] % 4 == 0) && (a.msg_s1[j] % 4 == 0) &&
             (((uintptr_t(a.cur[j]) | uintptr_t(a.msg[j])) & 15) == 0) &&
             (int64_t(w_down[j]->nb[1] / sizeof(float)) == 2 * n) &&
             ggml_cuda_tensor_is_immutable_weights(w_down[j]);
    }
    a.shared_cur = (a.cur[0] == a.cur[1] && a.cur[0] == a.cur[2] &&
                    a.cur_s1[0] == a.cur_s1[1] && a.cur_s1[0] == a.cur_s1[2]);

    half * wd3_f16 = nullptr;
    if (ok && ctx.cached_weight_epoch == ggml_cuda_weight_buffer_epoch().load(std::memory_order_relaxed)) {
        const int64_t ne_one = 2 * n * rank;
        const ggml_backend_cuda_context::cached_weight_key key{
            w_down[0]->data, w_down[1]->data, w_down[2]->data, ne_one, 1};
        auto it = ctx.loop_ctrl_wd_f16_cache.find(key);
        if (it != ctx.loop_ctrl_wd_f16_cache.end()) {
            ggml_backend_cuda_context::wait_cached_weight_ready(it->second.producer_stream, it->second.ready_event, stream);
            wd3_f16 = reinterpret_cast<half *>(it->second.dev_ptr);
        } else {
            cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
                    cap_status == cudaStreamCaptureStatusNone) {
                half * dev_wd = nullptr;
                uint32_t * d_flag = nullptr;
                if (cudaMalloc(&dev_wd, size_t(3 * ne_one) * sizeof(half)) == cudaSuccess &&
                        cudaMalloc(&d_flag, sizeof(uint32_t)) == cudaSuccess) {
                    CUDA_CHECK(cudaMemsetAsync(d_flag, 0, sizeof(uint32_t), stream));
                    const int threads = 256;
                    const int blocks  = int((ne_one + threads - 1) / threads);
                    for (int j = 0; j < 3; ++j) {
                        loop_ctrl_wd_f32_to_f16_check_kernel<<<blocks, threads, 0, stream>>>(
                            (const float *) w_down[j]->data, dev_wd + j * ne_one, ne_one, d_flag);
                    }
                    CUDA_CHECK(cudaGetLastError());
                    uint32_t h_flag = 1u;
                    CUDA_CHECK(cudaMemcpyAsync(&h_flag, d_flag, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    CUDA_CHECK(cudaFree(d_flag));
                    if (h_flag == 0u) {
                        ctx.loop_ctrl_wd_f16_cache.emplace(key, ggml_backend_cuda_context::cached_weight_entry{dev_wd, nullptr, nullptr});
                        wd3_f16 = dev_wd;
                    } else {
                        CUDA_CHECK(cudaFree(dev_wd));
                        ctx.loop_ctrl_wd_f16_cache.emplace(key, ggml_backend_cuda_context::cached_weight_entry{nullptr, nullptr, nullptr});
                    }
                } else {
                    if (dev_wd) { (void) cudaFree(dev_wd); }
                    if (d_flag) { (void) cudaFree(d_flag); }
                }
            }
        }
    }

    if (wd3_f16 != nullptr) {
        ggml_cuda_pool_alloc<half>  normed_f16(ctx.pool(), size_t(3 * 2 * n) * size_t(T));
        ggml_cuda_pool_alloc<float> gate_alloc(ctx.pool(), size_t(3 * rank)  * size_t(T));

        const dim3 norm_grid((unsigned) T, a.shared_cur ? 4u : 6u, 1);
        const ggml_cuda_kernel_launch_params norm_params(norm_grid, dim3(192, 1, 1), 0, stream);
        ggml_cuda_kernel_launch(loop_ctrl_pair_rms_norm_f16_batch3_vec4<3, 192>, norm_params,
            a, normed_f16.ptr, (int) n, (int) T, eps);

        const float alpha = 1.0f;
        const float beta  = 0.0f;
        cublasHandle_t cublas_h = ctx.cublas_handle();
        CUBLAS_CHECK(cublasSetStream(cublas_h, stream));
        CUBLAS_CHECK(cublasGemmStridedBatchedEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
            (int) rank, (int) T, (int) (2 * n),
            &alpha, wd3_f16,        CUDA_R_16F, (int) (2 * n), (long long) (2 * n * rank),
                    normed_f16.ptr, CUDA_R_16F, (int) (2 * n), (long long) (2 * n * T),
            &beta,  gate_alloc.ptr, CUDA_R_32F, (int) rank,    (long long) (rank * T),
            3, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

        const dim3 up_grid((unsigned) ((n + 63) / 64), (unsigned) ((T + 31) / 32), 3);
        const ggml_cuda_kernel_launch_params up_params(up_grid, dim3(32, 4, 1), 0, stream);
        ggml_cuda_kernel_launch(loop_ctrl_up_blend_tf32_batch3_kernel, up_params,
            gate_alloc.ptr, a, (int) n, (int) T, (int) rank);
        return;
    }
#endif
    for (int j = 0; j < 3; ++j) {
        ggml_cuda_op_loop_ctrl_prefill(ctx, cur[j], msg[j], eps, w_down[j], w_gain[j], w_forget[j], nullptr, dst[j]);
    }
}

// Fused T == 1, S == 1 parallel pre-attention chain:
// Runs [optional Q l2_clip (d=128)], [K short_conv_kv (d=128)], [V short_conv_kv (d=128)], and
// [R l2_clip + rel_bias_f32_d16] concurrently across SMs in a single 128-thread/CTA launch.
// When q_overlap is true (q_dst partially overlaps q_x), a single CTA stages all Q heads into shared memory
// before writing any of q_dst, eliminating read-after-write hazards without falling back to unfused ops.
template <bool has_dyn, bool q_overlap, bool prefetch_static, typename kv_t>
static __global__ void inkling2_pre_attn_fused_f32(const ggml_cuda_pre_attn_args a) {
    ggml_cuda_pdl_lc();

    constexpr int M      = GGML_CUDA_SHORT_CONV_MAX_K;
    constexpr int D      = 128;
    constexpr int NW     = D / WARP_SIZE; // 4
    constexpr int H_TILE = 4;

    const int cta  = blockIdx.x;
    const int ts   = blockIdx.y;
    const int tid  = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int warp = tid / WARP_SIZE;

    const int n_q_ctas  = a.has_q ? (q_overlap ? 1 : a.q_n_head) : 0;
    const int n_k_ctas  = a.k.n_kv_heads;
    const int n_v_ctas  = a.v.n_kv_heads;
    const int n_d_tiles = (a.rb_n_ext + 1 + D - 1) / D;

    __shared__ float  s_ss[NW];
    __shared__ float4 s_r[H_TILE][4];
    __shared__ float  s_s[H_TILE];
    __shared__ float  s_q[q_overlap ? 32 : 1][q_overlap ? D : 1];
    __shared__ float  s_q_ss[q_overlap ? 32 : 1][q_overlap ? NW : 1];

    // 1. Q l2_clip
    if (cta < n_q_ctas) {
        if constexpr (q_overlap) {
            ggml_cuda_pdl_sync();
            const int n_head = a.q_n_head;
            for (int h = 0; h < n_head; ++h) {
                float v = a.q_x[(int64_t) h * D + tid];
                if (a.q_w) {
                    v *= a.q_w[(int64_t) h * a.q_w_s1 + tid];
                }
                s_q[h][tid] = v;
                const float ss = warp_reduce_sum(v * v);
                if (lane == 0) {
                    s_q_ss[h][warp] = ss;
                }
            }
            __syncthreads();
            const float fc = a.q_f ? a.q_f[0] : 1.0f;
            const float eps2 = a.q_eps * a.q_eps;
            for (int h = 0; h < n_head; ++h) {
                float total_ss = 0.0f;
#pragma unroll
                for (int wi = 0; wi < NW; ++wi) {
                    total_ss += s_q_ss[h][wi];
                }
                const float l2 = rsqrtf(fmaxf(total_ss, eps2));
                const float yi = a.q_scale * (l2 * s_q[h][tid]) + a.q_bias;
                a.q_dst[(int64_t) h * D + tid] = a.q_f ? (yi * fc) : yi;
            }
        } else {
            const int h = cta;
            float qw = 1.0f;
            if constexpr (prefetch_static) {
                if (a.q_w) {
                    qw = a.q_w[(int64_t) h * a.q_w_s1 + tid];
                }
            }
            ggml_cuda_pdl_sync();
            if constexpr (!prefetch_static) {
                if (a.q_w) {
                    qw = a.q_w[(int64_t) h * a.q_w_s1 + tid];
                }
            }
            const int64_t q_off = ((int64_t) ts * a.q_n_head + h) * D + tid;
            const float xv = a.q_x[q_off];
            const float v  = a.q_w ? (xv * qw) : xv;
            const float ss = warp_reduce_sum(v * v);
            if (lane == 0) {
                s_ss[warp] = ss;
            }
            __syncthreads();
            float total_ss = 0.0f;
#pragma unroll
            for (int wi = 0; wi < NW; ++wi) {
                total_ss += s_ss[wi];
            }
            const float l2 = rsqrtf(fmaxf(total_ss, a.q_eps * a.q_eps));
            const float yi = a.q_scale * (l2 * v) + a.q_bias;
            a.q_dst[q_off] = a.q_f ? (yi * a.q_f[(int64_t) ts * a.q_f_s2]) : yi;
        }
        return;
    }

    // 2 & 3. K or V short_conv_kv (d = 128, 1 <= Ts <= 8, S = 1)
    if (cta < n_q_ctas + n_k_ctas + n_v_ctas) {
        const bool is_v = cta >= n_q_ctas + n_k_ctas;
        const ggml_cuda_short_conv_kv_args & kv = is_v ? a.v : a.k;
        const int h = is_v ? (cta - n_q_ctas - n_k_ctas) : (cta - n_q_ctas);
        const int c = h * D + tid;
        const int K = kv.sc.K;

        float w[M];
        if constexpr (prefetch_static) {
#pragma unroll
            for (int m = 0; m < M; ++m) {
                w[m] = m >= M - K ? kv.sc.w[c * K + m - (M - K)] : 0.0f;
            }
        }

        ggml_cuda_pdl_sync();

        if constexpr (!prefetch_static) {
#pragma unroll
            for (int m = 0; m < M; ++m) {
                w[m] = m >= M - K ? kv.sc.w[c * K + m - (M - K)] : 0.0f;
            }
        }

        const float * pc = kv.sc.past + c * kv.sc.past_s1;
        const float * xc = kv.sc.cur + c;
        float x[M];
#pragma unroll
        for (int m = 0; m < M - 1; ++m) {
            const int j = m - (M - K);
            if (j < 0) {
                x[m] = 0.0f;
            } else {
                const int t_prev = ts - (K - 1 - j);
                x[m] = t_prev < 0 ? pc[j + ts] : xc[(int64_t) t_prev * kv.sc.C];
            }
        }
        x[M - 1] = xc[(int64_t) ts * kv.sc.C];

        float y = 0.0f;
#pragma unroll
        for (int m = 0; m < M; ++m) {
            y += x[m] * w[m];
        }

        if constexpr (has_dyn) {
            const float * dp = kv.sc.dyn + (int64_t) ts * kv.sc.dyn_s1 + (c / (kv.sc.C / kv.sc.n_heads)) * K;
#pragma unroll
            for (int lag = 0; lag < M; ++lag) {
                if (lag < K) {
                    y = __fadd_rn(y, __fmul_rn(x[M - 1 - lag], dp[lag]));
                }
            }
        }

        const float o = kv.sc.scale * __fadd_rn(x[M - 1], y) + kv.sc.bias;

#pragma unroll
        for (int m = 0; m < M - 1; ++m) {
            x[m] = x[m + 1];
        }
        if (ts >= kv.sc.Ts - kv.sc.kw) {
            float * st = kv.sc.state + (int64_t) (kv.sc.Ts - 1 - ts) * kv.sc.state_slot_s + c * kv.sc.state_ch_s;
#pragma unroll
            for (int m = 0; m < M - 1; ++m) {
                if (m >= M - K) {
                    st[m - (M - K)] = x[m];
                }
            }
        }

        const float ss = warp_reduce_sum(o * o);
        if (lane == 0) {
            s_ss[warp] = ss;
        }
        __syncthreads();
        float total_ss = 0.0f;
#pragma unroll
        for (int wi = 0; wi < NW; ++wi) {
            total_ss += s_ss[wi];
        }

        float out;
        if (is_v) {
            out = o * rsqrtf(total_ss * (1.0f / 128.0f) + kv.norm_eps);
        } else {
            const float l2 = rsqrtf(fmaxf(total_ss, kv.norm_eps * kv.norm_eps));
            out = kv.clip_scale * (l2 * o) + kv.clip_bias;
        }

        const int64_t dst_row = kv.idx_is_i64
            ? reinterpret_cast<const int64_t *>(kv.idxs)[(int64_t) ts * kv.idx_s0]
            : (int64_t) reinterpret_cast<const int32_t *>(kv.idxs)[(int64_t) ts * kv.idx_s0];
        if (dst_row >= 0) {
            reinterpret_cast<kv_t *>(kv.kv_dst)[dst_row * kv.kv_s1 + c] = inkling2_f32_to_kv<kv_t>(out);
        }
        return;
    }

    // 4. R l2_clip + rel_bias_f32_d16 (128 distance slots x 4 heads per CTA)
    const int r_cta  = cta - (n_q_ctas + n_k_ctas + n_v_ctas);
    const int d_tile = r_cta % n_d_tiles;
    const int h_tile = r_cta / n_d_tiles;
    const int dd     = d_tile * D + tid;
    const int h0     = h_tile * H_TILE;
    const int n_out  = a.rb_n_ext + 1;

    float4 w0, w1, w2, w3;
    float4 cw_pre = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    if constexpr (prefetch_static) {
        if (dd < a.rb_n_ext) {
            const float4 * wd = reinterpret_cast<const float4 *>(a.rb_w + (int64_t) dd * 16);
            w0 = wd[0]; w1 = wd[1]; w2 = wd[2]; w3 = wd[3];
        }
        if (tid < H_TILE * 4 && a.r_clip_w != nullptr) {
            const int hh = tid >> 2;
            const int kk = tid & 3;
            const int h  = h0 + hh;
            if (h < a.rb_n_head) {
                cw_pre = reinterpret_cast<const float4 *>(a.r_clip_w + (int64_t) h * a.r_clip_w_s1)[kk];
            }
        }
    }

    ggml_cuda_pdl_sync();

    if constexpr (!prefetch_static) {
        if (dd < a.rb_n_ext) {
            const float4 * wd = reinterpret_cast<const float4 *>(a.rb_w + (int64_t) dd * 16);
            w0 = wd[0]; w1 = wd[1]; w2 = wd[2]; w3 = wd[3];
        }
        if (tid < H_TILE * 4 && a.r_clip_w != nullptr) {
            const int hh = tid >> 2;
            const int kk = tid & 3;
            const int h  = h0 + hh;
            if (h < a.rb_n_head) {
                cw_pre = reinterpret_cast<const float4 *>(a.r_clip_w + (int64_t) h * a.r_clip_w_s1)[kk];
            }
        }
    }

    const int64_t r_head_base = (int64_t) ts * a.rb_n_head;
    if (tid < WARP_SIZE) {
        const int hh = tid >> 2;
        const int kk = tid & 3;
        const int h  = h0 + hh;
        float4 rv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (tid < H_TILE * 4 && h < a.rb_n_head) {
            rv = reinterpret_cast<const float4 *>(a.r_x + (r_head_base + h) * 16)[kk];
            if (a.r_clip_w != nullptr) {
                rv.x *= cw_pre.x; rv.y *= cw_pre.y; rv.z *= cw_pre.z; rv.w *= cw_pre.w;
            }
        }
        float ss = rv.x * rv.x + rv.y * rv.y + rv.z * rv.z + rv.w * rv.w;
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        if (tid < H_TILE * 4) {
            if (h < a.rb_n_head) {
                const float l2 = rsqrtf(fmaxf(ss, a.r_clip_eps * a.r_clip_eps));
                float y0 = a.r_clip_scale * (l2 * rv.x) + a.r_clip_bias;
                float y1 = a.r_clip_scale * (l2 * rv.y) + a.r_clip_bias;
                float y2 = a.r_clip_scale * (l2 * rv.z) + a.r_clip_bias;
                float y3 = a.r_clip_scale * (l2 * rv.w) + a.r_clip_bias;
                if (a.r_clip_f != nullptr) {
                    const float fc = a.r_clip_f[(int64_t) ts * a.r_clip_f_s2];
                    y0 *= fc; y1 *= fc; y2 *= fc; y3 *= fc;
                }
                s_r[hh][kk] = make_float4(y0, y1, y2, y3);
            } else {
                s_r[hh][kk] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        if (tid < H_TILE) {
            const int hs = h0 + tid;
            s_s[tid] = (hs < a.rb_n_head) ? a.r_sinks[r_head_base + hs] : 0.0f;
        }
    }
    __syncthreads();

    if (dd < a.rb_n_ext) {
#pragma unroll
        for (int hh = 0; hh < H_TILE; ++hh) {
            const int h = h0 + hh;
            if (h < a.rb_n_head) {
                const float4 r0 = s_r[hh][0];
                const float4 r1 = s_r[hh][1];
                const float4 r2 = s_r[hh][2];
                const float4 r3 = s_r[hh][3];
                const float dot =
                    w0.x * r0.x + w0.y * r0.y + w0.z * r0.z + w0.w * r0.w +
                    w1.x * r1.x + w1.y * r1.y + w1.z * r1.z + w1.w * r1.w +
                    w2.x * r2.x + w2.y * r2.y + w2.z * r2.z + w2.w * r2.w +
                    w3.x * r3.x + w3.y * r3.y + w3.z * r3.z + w3.w * r3.w;
                a.rb_dst[(r_head_base + h) * n_out + dd] = dot - s_s[hh];
            }
        }
    } else if (dd == a.rb_n_ext) {
#pragma unroll
        for (int hh = 0; hh < H_TILE; ++hh) {
            const int h = h0 + hh;
            if (h < a.rb_n_head) {
                a.rb_dst[(r_head_base + h) * n_out + a.rb_n_ext] = -s_s[hh];
            }
        }
    }
}

template <bool has_dyn, bool q_overlap, bool prefetch_static>
static void launch_pre_attn_kv_type(const ggml_cuda_pre_attn_args & a, const ggml_cuda_kernel_launch_params & params) {
    switch (a.k.kv_type) {
        case GGML_TYPE_F16:  ggml_cuda_kernel_launch(inkling2_pre_attn_fused_f32<has_dyn, q_overlap, prefetch_static, half>,        params, a); break;
        case GGML_TYPE_BF16: ggml_cuda_kernel_launch(inkling2_pre_attn_fused_f32<has_dyn, q_overlap, prefetch_static, nv_bfloat16>, params, a); break;
        case GGML_TYPE_F32:  ggml_cuda_kernel_launch(inkling2_pre_attn_fused_f32<has_dyn, q_overlap, prefetch_static, float>,       params, a); break;
        default: GGML_ABORT("unsupported kv_type in ggml_cuda_op_pre_attn");
    }
}

void ggml_cuda_op_pre_attn(ggml_backend_cuda_context & ctx, const ggml_cuda_pre_attn_args & a) {
    GGML_ASSERT(a.k.sc.Ts >= 1 && a.k.sc.Ts <= 8 && a.k.sc.S == 1 && a.k.head_dim == 128);
    GGML_ASSERT(a.v.sc.Ts == a.k.sc.Ts && a.v.sc.S == 1 && a.v.head_dim == 128);
    GGML_ASSERT(a.k.kv_type == a.v.kv_type);
    GGML_ASSERT((a.k.sc.dyn != nullptr) == (a.v.sc.dyn != nullptr));
    GGML_ASSERT(!a.has_q || (!a.q_self_overlap || (a.k.sc.Ts == 1 && a.q_n_head <= 32)));

    const int n_q_ctas  = a.has_q ? (a.q_self_overlap ? 1 : a.q_n_head) : 0;
    const int n_d_tiles = (a.rb_n_ext + 1 + 127) / 128;
    const int n_h_tiles = (a.rb_n_head + 3) / 4;
    const int total_ctas = n_q_ctas + a.k.n_kv_heads + a.v.n_kv_heads + n_d_tiles * n_h_tiles;

    const ggml_cuda_kernel_launch_params params(dim3((unsigned) total_ctas, (unsigned) a.k.sc.Ts, 1), dim3(128, 1, 1), 0, ctx.stream());
    const bool has_dyn = a.k.sc.dyn != nullptr;
    const bool q_ov    = a.has_q && a.q_self_overlap;

    if (has_dyn) {
        if (q_ov) {
            if (a.prefetch_static) { launch_pre_attn_kv_type<true,  true,  true >(a, params); }
            else                   { launch_pre_attn_kv_type<true,  true,  false>(a, params); }
        } else {
            if (a.prefetch_static) { launch_pre_attn_kv_type<true,  false, true >(a, params); }
            else                   { launch_pre_attn_kv_type<true,  false, false>(a, params); }
        }
    } else {
        if (q_ov) {
            if (a.prefetch_static) { launch_pre_attn_kv_type<false, true,  true >(a, params); }
            else                   { launch_pre_attn_kv_type<false, true,  false>(a, params); }
        } else {
            if (a.prefetch_static) { launch_pre_attn_kv_type<false, false, true >(a, params); }
            else                   { launch_pre_attn_kv_type<false, false, false>(a, params); }
        }
    }
}

// ============================================================================
// GGML_OP_KQ_MASK_POS: GPU-side causal/SWA KQ mask & relative-pos index matrix
// ============================================================================

static __device__ __forceinline__ bool kq_pos_is_masked(
        int32_t p0, int32_t p1, int32_t n_swa, int32_t swa_type, int32_t causal) {
    if (p0 < 0 || p1 < 0) {
        return true;
    }
    if (causal && p0 > p1) {
        return true;
    }
    if (swa_type == 1) { // STANDARD
        return int64_t(p1) - int64_t(p0) >= int64_t(n_swa);
    } else if (swa_type == 2) { // CHUNKED
        return n_swa > 0 && p0 < (p1 / n_swa) * n_swa;
    } else if (swa_type == 3) { // SYMMETRIC
        const int64_t half_swa = int64_t(n_swa / 2);
        const int64_t diff = int64_t(p1) - int64_t(p0);
        return diff < -half_swa || diff > half_swa;
    }
    return false;
}

static __device__ __forceinline__ int32_t rel_pos_val(int32_t p0, int32_t p1, int32_t extent) {
    if (p0 < 0 || p1 < 0) {
        return extent;
    }
    const int64_t d = int64_t(p1) - int64_t(p0);
    return (d >= 0 && d < int64_t(extent)) ? int32_t(d) : extent;
}

static __global__ void kq_mask_pos_f16_vec8_kernel(
        const int32_t * k_pos,
        const int32_t * q_pos,
        uint4         * dst_vec,
        int64_t n_kv_vec, int64_t n_q, int32_t n_swa, int32_t swa_type, int32_t causal) {
    ggml_cuda_pdl_sync();
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = n_kv_vec * n_q;
    if (idx >= total) {
        return;
    }
    const int64_t row = idx / n_kv_vec;
    const int64_t col = idx - row * n_kv_vec;
    const int32_t p1  = q_pos[row];
    const int4 k0 = ((const int4 *) k_pos)[col * 2 + 0];
    const int4 k1 = ((const int4 *) k_pos)[col * 2 + 1];

    uint4 out;
    out.x = (kq_pos_is_masked(k0.x, p1, n_swa, swa_type, causal) ? 0xFC00u : 0u) |
            (kq_pos_is_masked(k0.y, p1, n_swa, swa_type, causal) ? 0xFC000000u : 0u);
    out.y = (kq_pos_is_masked(k0.z, p1, n_swa, swa_type, causal) ? 0xFC00u : 0u) |
            (kq_pos_is_masked(k0.w, p1, n_swa, swa_type, causal) ? 0xFC000000u : 0u);
    out.z = (kq_pos_is_masked(k1.x, p1, n_swa, swa_type, causal) ? 0xFC00u : 0u) |
            (kq_pos_is_masked(k1.y, p1, n_swa, swa_type, causal) ? 0xFC000000u : 0u);
    out.w = (kq_pos_is_masked(k1.z, p1, n_swa, swa_type, causal) ? 0xFC00u : 0u) |
            (kq_pos_is_masked(k1.w, p1, n_swa, swa_type, causal) ? 0xFC000000u : 0u);
    dst_vec[idx] = out;
}

static __global__ void kq_mask_pos_f16_scalar_kernel(
        const int32_t * k_pos,
        const int32_t * q_pos,
        uint16_t      * dst,
        int64_t n_kv, int64_t n_q, int32_t n_swa, int32_t swa_type, int32_t causal) {
    ggml_cuda_pdl_sync();
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = n_kv * n_q;
    if (idx >= total) {
        return;
    }
    const int64_t row = idx / n_kv;
    const int64_t col = idx - row * n_kv;
    dst[idx] = kq_pos_is_masked(k_pos[col], q_pos[row], n_swa, swa_type, causal) ? uint16_t(0xFC00u) : uint16_t(0u);
}

static __global__ void kq_mask_pos_f32_vec4_kernel(
        const int32_t * k_pos,
        const int32_t * q_pos,
        float4        * dst_vec,
        int64_t n_kv_vec, int64_t n_q, int32_t n_swa, int32_t swa_type, int32_t causal) {
    ggml_cuda_pdl_sync();
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = n_kv_vec * n_q;
    if (idx >= total) {
        return;
    }
    const int64_t row = idx / n_kv_vec;
    const int64_t col = idx - row * n_kv_vec;
    const int32_t p1  = q_pos[row];
    const int4 k0 = ((const int4 *) k_pos)[col];
    float4 out;
    out.x = kq_pos_is_masked(k0.x, p1, n_swa, swa_type, causal) ? -INFINITY : 0.0f;
    out.y = kq_pos_is_masked(k0.y, p1, n_swa, swa_type, causal) ? -INFINITY : 0.0f;
    out.z = kq_pos_is_masked(k0.z, p1, n_swa, swa_type, causal) ? -INFINITY : 0.0f;
    out.w = kq_pos_is_masked(k0.w, p1, n_swa, swa_type, causal) ? -INFINITY : 0.0f;
    dst_vec[idx] = out;
}

static __global__ void kq_mask_pos_f32_scalar_kernel(
        const int32_t * k_pos,
        const int32_t * q_pos,
        float         * dst,
        int64_t n_kv, int64_t n_q, int32_t n_swa, int32_t swa_type, int32_t causal) {
    ggml_cuda_pdl_sync();
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = n_kv * n_q;
    if (idx >= total) {
        return;
    }
    const int64_t row = idx / n_kv;
    const int64_t col = idx - row * n_kv;
    dst[idx] = kq_pos_is_masked(k_pos[col], q_pos[row], n_swa, swa_type, causal) ? -INFINITY : 0.0f;
}

static __global__ void rel_pos_i32_vec4_kernel(
        const int32_t * k_pos,
        const int32_t * q_pos,
        int4          * dst_vec,
        int64_t n_kv_vec, int64_t n_q, int32_t extent) {
    ggml_cuda_pdl_sync();
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = n_kv_vec * n_q;
    if (idx >= total) {
        return;
    }
    const int64_t row = idx / n_kv_vec;
    const int64_t col = idx - row * n_kv_vec;
    const int32_t p1  = q_pos[row];
    const int4 k0 = ((const int4 *) k_pos)[col];
    int4 out;
    out.x = rel_pos_val(k0.x, p1, extent);
    out.y = rel_pos_val(k0.y, p1, extent);
    out.z = rel_pos_val(k0.z, p1, extent);
    out.w = rel_pos_val(k0.w, p1, extent);
    dst_vec[idx] = out;
}

static __global__ void rel_pos_i32_scalar_kernel(
        const int32_t * k_pos,
        const int32_t * q_pos,
        int32_t       * dst,
        int64_t n_kv, int64_t n_q, int32_t extent) {
    ggml_cuda_pdl_sync();
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = n_kv * n_q;
    if (idx >= total) {
        return;
    }
    const int64_t row = idx / n_kv;
    const int64_t col = idx - row * n_kv;
    dst[idx] = rel_pos_val(k_pos[col], q_pos[row], extent);
}

void ggml_cuda_op_kq_mask_pos(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int32_t * k_pos = (const int32_t *) dst->src[0]->data;
    const int32_t * q_pos = (const int32_t *) dst->src[1]->data;
    const int64_t n_kv = dst->ne[0];
    const int64_t n_q  = dst->ne[1];
    if (n_kv <= 0 || n_q <= 0) {
        return;
    }

    constexpr int BLOCK = 256;
    cudaStream_t stream = ctx.stream();

    if (dst->type == GGML_TYPE_I32) {
        const int32_t extent = ggml_get_op_params_i32(dst, 0);
        if ((n_kv % 4) == 0 && (uintptr_t(k_pos) & 15) == 0 && (uintptr_t(dst->data) & 15) == 0) {
            const int64_t n_kv_vec = n_kv / 4;
            const int64_t total = n_kv_vec * n_q;
            const int blocks = (int) ((total + BLOCK - 1) / BLOCK);
            const ggml_cuda_kernel_launch_params lp(dim3(blocks), dim3(BLOCK), 0, stream);
            ggml_cuda_kernel_launch(rel_pos_i32_vec4_kernel, lp,
                    k_pos, q_pos, (int4 *) dst->data, n_kv_vec, n_q, extent);
        } else {
            const int64_t total = n_kv * n_q;
            const int blocks = (int) ((total + BLOCK - 1) / BLOCK);
            const ggml_cuda_kernel_launch_params lp(dim3(blocks), dim3(BLOCK), 0, stream);
            ggml_cuda_kernel_launch(rel_pos_i32_scalar_kernel, lp,
                    k_pos, q_pos, (int32_t *) dst->data, n_kv, n_q, extent);
        }
        return;
    }

    const int32_t n_swa    = ggml_get_op_params_i32(dst, 0);
    const int32_t swa_type = ggml_get_op_params_i32(dst, 1);
    const int32_t causal   = ggml_get_op_params_i32(dst, 2);

    if (dst->type == GGML_TYPE_F16) {
        if ((n_kv % 8) == 0 && (uintptr_t(k_pos) & 15) == 0 && (uintptr_t(dst->data) & 15) == 0) {
            const int64_t n_kv_vec = n_kv / 8;
            const int64_t total = n_kv_vec * n_q;
            const int blocks = (int) ((total + BLOCK - 1) / BLOCK);
            const ggml_cuda_kernel_launch_params lp(dim3(blocks), dim3(BLOCK), 0, stream);
            ggml_cuda_kernel_launch(kq_mask_pos_f16_vec8_kernel, lp,
                    k_pos, q_pos, (uint4 *) dst->data, n_kv_vec, n_q, n_swa, swa_type, causal);
        } else {
            const int64_t total = n_kv * n_q;
            const int blocks = (int) ((total + BLOCK - 1) / BLOCK);
            const ggml_cuda_kernel_launch_params lp(dim3(blocks), dim3(BLOCK), 0, stream);
            ggml_cuda_kernel_launch(kq_mask_pos_f16_scalar_kernel, lp,
                    k_pos, q_pos, (uint16_t *) dst->data, n_kv, n_q, n_swa, swa_type, causal);
        }
    } else if (dst->type == GGML_TYPE_F32) {
        if ((n_kv % 4) == 0 && (uintptr_t(k_pos) & 15) == 0 && (uintptr_t(dst->data) & 15) == 0) {
            const int64_t n_kv_vec = n_kv / 4;
            const int64_t total = n_kv_vec * n_q;
            const int blocks = (int) ((total + BLOCK - 1) / BLOCK);
            const ggml_cuda_kernel_launch_params lp(dim3(blocks), dim3(BLOCK), 0, stream);
            ggml_cuda_kernel_launch(kq_mask_pos_f32_vec4_kernel, lp,
                    k_pos, q_pos, (float4 *) dst->data, n_kv_vec, n_q, n_swa, swa_type, causal);
        } else {
            const int64_t total = n_kv * n_q;
            const int blocks = (int) ((total + BLOCK - 1) / BLOCK);
            const ggml_cuda_kernel_launch_params lp(dim3(blocks), dim3(BLOCK), 0, stream);
            ggml_cuda_kernel_launch(kq_mask_pos_f32_scalar_kernel, lp,
                    k_pos, q_pos, (float *) dst->data, n_kv, n_q, n_swa, swa_type, causal);
        }
    } else {
        GGML_ABORT("unsupported type for GGML_OP_KQ_MASK_POS");
    }
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
template <bool has_b1, bool has_b2, bool has_softcap>
static __global__ void dspark_fold_gemv_bf16_k256_f32(
        const nv_bfloat16 * W,
        const float * x,
        const float * b1,
        const float * b2,
        float * dst,
        const int64_t nrows,
        const float inv_cap,
        const float cap) {
#if __CUDA_ARCH__ >= 800
    ggml_cuda_pdl_lc();

    constexpr int NWARPS        = 4;
    constexpr int ROWS_PER_WARP = 4;
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int64_t base_row = (int64_t) blockIdx.x * (NWARPS * ROWS_PER_WARP);

    ggml_cuda_pdl_sync();

    const float4 * x4 = reinterpret_cast<const float4 *>(x);
    const float4 x0 = x4[lane * 2 + 0];
    const float4 x1 = x4[lane * 2 + 1];

#pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        const int64_t row = base_row + r * NWARPS + warp;
        if (row >= nrows) {
            break;
        }
        const uint4 wv = reinterpret_cast<const uint4 *>(W + row * 256)[lane];
        const nv_bfloat162 * bw = reinterpret_cast<const nv_bfloat162 *>(&wv);
        const float2 f0 = __bfloat1622float2(bw[0]);
        const float2 f1 = __bfloat1622float2(bw[1]);
        const float2 f2 = __bfloat1622float2(bw[2]);
        const float2 f3 = __bfloat1622float2(bw[3]);

        float acc = f0.x * x0.x + f0.y * x0.y;
        acc = fmaf(f1.x, x0.z, acc);
        acc = fmaf(f1.y, x0.w, acc);
        acc = fmaf(f2.x, x1.x, acc);
        acc = fmaf(f2.y, x1.y, acc);
        acc = fmaf(f3.x, x1.z, acc);
        acc = fmaf(f3.y, x1.w, acc);

#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            acc += __shfl_xor_sync(0xffffffffu, acc, off, 32);
        }

        if (lane == 0) {
            if constexpr (has_b1) {
                acc += b1[row];
            }
            if constexpr (has_b2) {
                acc += b2[row];
            }
            if constexpr (has_softcap) {
                acc = cap * tanhf(acc * inv_cap);
            }
            dst[row] = acc;
        }
    }
#else
    GGML_UNUSED_VARS(W, x, b1, b2, dst, nrows, inv_cap, cap);
    NO_DEVICE_CODE;
#endif
}
#endif

bool ggml_cuda_op_dspark_fold_gemv_bf16_k256(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * w, const ggml_tensor * x,
        const ggml_tensor * b1, const ggml_tensor * b2,
        float inv_cap, float cap, ggml_tensor * dst) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (cc < GGML_CUDA_CC_AMPERE || !w || !x || !dst ||
            w->type != GGML_TYPE_BF16 || x->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            w->ne[0] != 256 || x->ne[0] != 256 || x->ne[1] != 1 || x->ne[2] != 1 || x->ne[3] != 1 ||
            w->ne[2] != 1 || w->ne[3] != 1 || dst->ne[0] != w->ne[1] ||
            dst->ne[1] != 1 || dst->ne[2] != 1 || dst->ne[3] != 1 ||
            !ggml_is_contiguous(w) || !ggml_is_contiguous(x) || !ggml_is_contiguous(dst) ||
            ((uintptr_t) w->data & 15) != 0 || ((uintptr_t) x->data & 15) != 0) {
        return false;
    }
    auto is_vec_f32 = [&](const ggml_tensor * t) {
        return t->type == GGML_TYPE_F32 && t->nb[0] == sizeof(float) &&
               t->ne[0] == dst->ne[0] && t->ne[1] == 1 && t->ne[2] == 1 && t->ne[3] == 1;
    };
    if (b1 && !is_vec_f32(b1)) {
        return false;
    }
    if (b2 && !is_vec_f32(b2)) {
        return false;
    }

    const int64_t nrows = w->ne[1];
    constexpr int NWARPS = 4;
    constexpr int ROWS_PER_WARP = 4;
    constexpr int ROWS_PER_CTA  = NWARPS * ROWS_PER_WARP;
    const dim3 grid((unsigned) ((nrows + ROWS_PER_CTA - 1) / ROWS_PER_CTA), 1, 1);
    const dim3 block(32, NWARPS, 1);
    const ggml_cuda_kernel_launch_params lp(grid, block, 0, ctx.stream());

    const nv_bfloat16 * W_d  = (const nv_bfloat16 *) w->data;
    const float *       x_d  = (const float *) x->data;
    const float *       b1_d = b1 ? (const float *) b1->data : nullptr;
    const float *       b2_d = b2 ? (const float *) b2->data : nullptr;
    float *             y_d  = (float *) dst->data;

    auto launch = [&](auto hb1, auto hb2, auto hsc) {
        ggml_cuda_kernel_launch(
            dspark_fold_gemv_bf16_k256_f32<decltype(hb1)::value, decltype(hb2)::value, decltype(hsc)::value>,
            lp, W_d, x_d, b1_d, b2_d, y_d, nrows, inv_cap, cap);
    };
    const bool has_sc = cap != 0.0f;
    if (b1 && b2) {
        if (has_sc) { launch(std::true_type{}, std::true_type{}, std::true_type{});  }
        else        { launch(std::true_type{}, std::true_type{}, std::false_type{}); }
    } else if (b1) {
        if (has_sc) { launch(std::true_type{}, std::false_type{}, std::true_type{});  }
        else        { launch(std::true_type{}, std::false_type{}, std::false_type{}); }
    } else if (b2) {
        if (has_sc) { launch(std::false_type{}, std::true_type{}, std::true_type{});  }
        else        { launch(std::false_type{}, std::true_type{}, std::false_type{}); }
    } else {
        if (has_sc) { launch(std::false_type{}, std::false_type{}, std::true_type{});  }
        else        { launch(std::false_type{}, std::false_type{}, std::false_type{}); }
    }
    return true;
#else
    GGML_UNUSED_VARS(ctx, w, x, b1, b2, inv_cap, cap, dst);
    return false;
#endif
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
template <bool has_b1, bool has_b2>
static __global__ void dspark_fold_gemv_bf16_k256_argmax_f32(
        const nv_bfloat16 * W,
        const float       * x,
        const float       * b1,
        const float       * b2,
        float             * part_val,
        int32_t           * part_idx,
        const int64_t nrows) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    constexpr int NWARPS = 4;
    constexpr int ROWS_PER_WARP = 8;
    constexpr int ROWS_PER_CTA  = NWARPS * ROWS_PER_WARP;

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int64_t row_base = (int64_t) blockIdx.x * ROWS_PER_CTA + warp * ROWS_PER_WARP;

    ggml_cuda_pdl_sync();

    const float4 xv0 = reinterpret_cast<const float4 *>(x)[lane * 2 + 0];
    const float4 xv1 = reinterpret_cast<const float4 *>(x)[lane * 2 + 1];

    float   best_v = -INFINITY;
    int32_t best_i = 0;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint64_t l2_keep;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(l2_keep));
#endif
#pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        const int64_t row = row_base + r;
        if (row >= nrows) {
            break;
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        uint4 wv;
        const void * wp = reinterpret_cast<const uint4 *>(W + row * 256) + lane;
        asm volatile("ld.global.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
            : "=r"(wv.x), "=r"(wv.y), "=r"(wv.z), "=r"(wv.w) : "l"(wp), "l"(l2_keep));
#else
        const uint4 wv = reinterpret_cast<const uint4 *>(W + row * 256)[lane];
#endif
        const nv_bfloat162 * bp = reinterpret_cast<const nv_bfloat162 *>(&wv);
        const float2 f0 = __bfloat1622float2(bp[0]);
        const float2 f1 = __bfloat1622float2(bp[1]);
        const float2 f2 = __bfloat1622float2(bp[2]);
        const float2 f3 = __bfloat1622float2(bp[3]);
        float acc = f0.x * xv0.x + f0.y * xv0.y + f1.x * xv0.z + f1.y * xv0.w +
                    f2.x * xv1.x + f2.y * xv1.y + f3.x * xv1.z + f3.y * xv1.w;
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            acc += __shfl_xor_sync(0xffffffffu, acc, off, 32);
        }
        if (lane == 0) {
            if constexpr (has_b1) { acc += b1[row]; }
            if constexpr (has_b2) { acc += b2[row]; }
            if (acc > best_v) {
                best_v = acc;
                best_i = (int32_t) row;
            }
        }
    }

    __shared__ float   s_val[NWARPS];
    __shared__ int32_t s_idx[NWARPS];
    if (lane == 0) {
        s_val[warp] = best_v;
        s_idx[warp] = best_i;
    }
    __syncthreads();
    if (warp == 0 && lane == 0) {
        float   mv = s_val[0];
        int32_t mi = s_idx[0];
#pragma unroll
        for (int w = 1; w < NWARPS; ++w) {
            if (s_val[w] > mv || (s_val[w] == mv && s_idx[w] < mi)) {
                mv = s_val[w];
                mi = s_idx[w];
            }
        }
        part_val[blockIdx.x] = mv;
        part_idx[blockIdx.x] = mi;
    }
#else
    GGML_UNUSED_VARS(W, x, b1, b2, part_val, part_idx, nrows);
    NO_DEVICE_CODE;
#endif
}

static __global__ void dspark_argmax_stage2_f32(
        const float   * part_val,
        const int32_t * part_idx,
        int32_t       * dst,
        const int n_parts) {
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    ggml_cuda_pdl_sync();
    float   mv = -INFINITY;
    int32_t mi = INT_MAX;
    for (int i = tid; i < n_parts; i += 256) {
        const float   v = part_val[i];
        const int32_t k = part_idx[i];
        if (v > mv || (v == mv && k < mi)) {
            mv = v;
            mi = k;
        }
    }
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        const float   ov = __shfl_xor_sync(0xffffffffu, mv, off, 32);
        const int32_t ok = __shfl_xor_sync(0xffffffffu, mi, off, 32);
        if (ov > mv || (ov == mv && ok < mi)) {
            mv = ov;
            mi = ok;
        }
    }
    __shared__ float   s_val[8];
    __shared__ int32_t s_idx[8];
    if (lane == 0) {
        s_val[warp] = mv;
        s_idx[warp] = mi;
    }
    __syncthreads();
    if (tid == 0) {
        float   bv = s_val[0];
        int32_t bi = s_idx[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (s_val[w] > bv || (s_val[w] == bv && s_idx[w] < bi)) {
                bv = s_val[w];
                bi = s_idx[w];
            }
        }
        dst[0] = bi;
    }
}

template <bool w1_bf16, bool proj_bf16>
static __global__ void dspark_rnn_step_f32_kernel(
        const void    * w1_ptr,
        const int32_t * prev_ptr,
        const float   * state_in,
        const void    * proj_ptr,
        const float   * ctx_s,
        float         * latent_out,
        float         * state_out,
        const int rank,
        const int64_t w1_s1) {
    // 128 threads/CTA, 2 output indices per CTA (for rank=256 -> 128 CTAs = 1 wave on 188 SMs).
    // Loads [state_in[0..rank-1]; w1[prev][0..rank-1]] once into smem (2 KB for rank=256).
    const int tid = threadIdx.x;
    const int r0  = blockIdx.x * 2;
    const int r1  = r0 + 1;
    const int K2  = 2 * rank;

    ggml_cuda_pdl_sync();

    extern __shared__ float s_in[];
    const int tok = prev_ptr[0];
    for (int i = tid; i < rank; i += 128) {
        s_in[i] = state_in[i];
        if constexpr (w1_bf16) {
            const nv_bfloat16 * w1_b = reinterpret_cast<const nv_bfloat16 *>(w1_ptr);
            s_in[rank + i] = __bfloat162float(w1_b[(int64_t) tok * w1_s1 + i]);
        } else {
            const float * w1_f = reinterpret_cast<const float *>(w1_ptr);
            s_in[rank + i] = w1_f[(int64_t) tok * w1_s1 + i];
        }
    }
    __syncthreads();

    auto compute_row = [&](int r) {
        if (r >= rank) {
            return;
        }
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f;
        const int64_t off0 = (int64_t) r * K2;
        const int64_t off1 = (int64_t) (r + rank) * K2;
        const int64_t off2 = (int64_t) (r + 2 * rank) * K2;
        if constexpr (proj_bf16) {
            const nv_bfloat16 * pb = reinterpret_cast<const nv_bfloat16 *>(proj_ptr);
            for (int k = tid; k < K2; k += 128) {
                const float x = s_in[k];
                d0 += __bfloat162float(pb[off0 + k]) * x;
                d1 += __bfloat162float(pb[off1 + k]) * x;
                d2 += __bfloat162float(pb[off2 + k]) * x;
            }
        } else {
            const float * pf = reinterpret_cast<const float *>(proj_ptr);
            for (int k = tid; k < K2; k += 128) {
                const float x = s_in[k];
                d0 += pf[off0 + k] * x;
                d1 += pf[off1 + k] * x;
                d2 += pf[off2 + k] * x;
            }
        }
        __shared__ float3 s_red[4];
        const int lane = tid & 31;
        const int warp = tid >> 5;
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            d0 += __shfl_xor_sync(0xffffffffu, d0, off, 32);
            d1 += __shfl_xor_sync(0xffffffffu, d1, off, 32);
            d2 += __shfl_xor_sync(0xffffffffu, d2, off, 32);
        }
        if (lane == 0) {
            s_red[warp] = make_float3(d0, d1, d2);
        }
        __syncthreads();
        if (tid == 0) {
            const float sum0 = s_red[0].x + s_red[1].x + s_red[2].x + s_red[3].x + ctx_s[r];
            const float sum1 = s_red[0].y + s_red[1].y + s_red[2].y + s_red[3].y + ctx_s[r + rank];
            const float sum2 = s_red[0].z + s_red[1].z + s_red[2].z + s_red[3].z + ctx_s[r + 2 * rank];
            const float g = 1.0f / (1.0f + expf(-sum0));
            const float c = tanhf(sum1);
            latent_out[r] = tanhf(sum2);
            state_out[r]  = g * s_in[r] + (1.0f - g) * c;
        }
        __syncthreads();
    };

    compute_row(r0);
    compute_row(r1);
}
#endif

bool ggml_cuda_op_dspark_fold_gemv_bf16_k256_argmax(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * w, const ggml_tensor * x,
        const ggml_tensor * b1, const ggml_tensor * b2,
        ggml_tensor * dst_argmax) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (cc < GGML_CUDA_CC_AMPERE || !w || !x || !dst_argmax ||
            w->type != GGML_TYPE_BF16 || x->type != GGML_TYPE_F32 || dst_argmax->type != GGML_TYPE_I32 ||
            w->ne[0] != 256 || x->ne[0] != 256 || x->ne[1] != 1 || x->ne[2] != 1 || x->ne[3] != 1 ||
            w->ne[2] != 1 || w->ne[3] != 1 || ggml_nelements(dst_argmax) != 1 ||
            !ggml_is_contiguous(w) || !ggml_is_contiguous(x) ||
            ((uintptr_t) w->data & 15) != 0 || ((uintptr_t) x->data & 15) != 0) {
        return false;
    }
    const int64_t nrows = w->ne[1];
    auto is_vec_f32 = [&](const ggml_tensor * t) {
        return t->type == GGML_TYPE_F32 && t->nb[0] == sizeof(float) &&
               t->ne[0] == nrows && t->ne[1] == 1 && t->ne[2] == 1 && t->ne[3] == 1;
    };
    if ((b1 && !is_vec_f32(b1)) || (b2 && !is_vec_f32(b2))) {
        return false;
    }

    constexpr int NWARPS = 4;
    constexpr int ROWS_PER_CTA = NWARPS * 8;
    const int n_parts = int((nrows + ROWS_PER_CTA - 1) / ROWS_PER_CTA);
    ggml_cuda_pool_alloc<float>   part_val(ctx.pool(), n_parts);
    ggml_cuda_pool_alloc<int32_t> part_idx(ctx.pool(), n_parts);

    const nv_bfloat16 * W_d  = (const nv_bfloat16 *) w->data;
    const float *       x_d  = (const float *) x->data;
    const float *       b1_d = b1 ? (const float *) b1->data : nullptr;
    const float *       b2_d = b2 ? (const float *) b2->data : nullptr;

    const ggml_cuda_kernel_launch_params lp1(dim3((unsigned) n_parts, 1, 1), dim3(32, NWARPS, 1), 0, ctx.stream());
    if (b1 && b2) {
        ggml_cuda_kernel_launch(dspark_fold_gemv_bf16_k256_argmax_f32<true, true>,   lp1, W_d, x_d, b1_d, b2_d, part_val.ptr, part_idx.ptr, nrows);
    } else if (b1) {
        ggml_cuda_kernel_launch(dspark_fold_gemv_bf16_k256_argmax_f32<true, false>,  lp1, W_d, x_d, b1_d, b2_d, part_val.ptr, part_idx.ptr, nrows);
    } else if (b2) {
        ggml_cuda_kernel_launch(dspark_fold_gemv_bf16_k256_argmax_f32<false, true>,  lp1, W_d, x_d, b1_d, b2_d, part_val.ptr, part_idx.ptr, nrows);
    } else {
        ggml_cuda_kernel_launch(dspark_fold_gemv_bf16_k256_argmax_f32<false, false>, lp1, W_d, x_d, b1_d, b2_d, part_val.ptr, part_idx.ptr, nrows);
    }
    const ggml_cuda_kernel_launch_params lp2(dim3(1, 1, 1), dim3(256, 1, 1), 0, ctx.stream());
    ggml_cuda_kernel_launch(dspark_argmax_stage2_f32, lp2, part_val.ptr, part_idx.ptr, (int32_t *) dst_argmax->data, n_parts);
    return true;
#else
    GGML_UNUSED_VARS(ctx, w, x, b1, b2, dst_argmax);
    return false;
#endif
}

bool ggml_cuda_op_dspark_rnn_step(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * w1, const ggml_tensor * prev,
        const ggml_tensor * state_in, const ggml_tensor * proj_state,
        const ggml_tensor * ctx_s,
        ggml_tensor * latent_out, ggml_tensor * state_out) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (!w1 || !prev || !state_in || !proj_state || !ctx_s || !latent_out || !state_out) {
        return false;
    }
    const int64_t rank = state_in->ne[0];
    if (rank < 32 || rank > 1024 || (rank % 2) != 0 ||
            state_in->type != GGML_TYPE_F32 || ctx_s->type != GGML_TYPE_F32 ||
            latent_out->type != GGML_TYPE_F32 || state_out->type != GGML_TYPE_F32 ||
            prev->type != GGML_TYPE_I32 ||
            (w1->type != GGML_TYPE_F32 && w1->type != GGML_TYPE_BF16) ||
            (proj_state->type != GGML_TYPE_F32 && proj_state->type != GGML_TYPE_BF16) ||
            ggml_nelements(prev) != 1 || ggml_nelements(state_in) != rank ||
            ggml_nelements(ctx_s) != 3 * rank || ggml_nelements(latent_out) != rank ||
            ggml_nelements(state_out) != rank ||
            w1->ne[0] != rank || proj_state->ne[0] != 2 * rank || proj_state->ne[1] != 3 * rank ||
            !ggml_is_contiguous(proj_state) || !ggml_is_contiguous(ctx_s) ||
            !ggml_is_contiguous(state_in) || !ggml_is_contiguous(latent_out) || !ggml_is_contiguous(state_out)) {
        return false;
    }
    const int64_t w1_s1 = w1->nb[1] / ggml_type_size(w1->type);
    const size_t smem = size_t(2 * rank) * sizeof(float);
    const ggml_cuda_kernel_launch_params lp(dim3((unsigned) ((rank + 1) / 2), 1, 1), dim3(128, 1, 1), smem, ctx.stream());
    const bool w1_bf16   = w1->type == GGML_TYPE_BF16;
    const bool proj_bf16 = proj_state->type == GGML_TYPE_BF16;

    // If latent_out or state_out aliases state_in or prev, stage into tiny pool buffers first so the
    // multi-CTA kernel never races reads of state_in/prev against writes of state_out/latent_out.
    auto ptr_overlap = [](const ggml_tensor * a, const ggml_tensor * b) {
        const uintptr_t a0 = (uintptr_t) a->data, a1 = a0 + ggml_nbytes(a);
        const uintptr_t b0 = (uintptr_t) b->data, b1 = b0 + ggml_nbytes(b);
        return a0 < b1 && b0 < a1;
    };
    const bool stage_latent = ptr_overlap(latent_out, state_in) || ptr_overlap(latent_out, prev);
    const bool stage_state  = ptr_overlap(state_out,  state_in) || ptr_overlap(state_out,  prev);
    ggml_cuda_pool_alloc<float> tmp_latent(ctx.pool());
    ggml_cuda_pool_alloc<float> tmp_state(ctx.pool());
    float * lat_d = (float *) latent_out->data;
    float * st_d  = (float *) state_out->data;
    if (stage_latent) {
        tmp_latent.alloc(rank);
        lat_d = tmp_latent.ptr;
    }
    if (stage_state) {
        tmp_state.alloc(rank);
        st_d = tmp_state.ptr;
    }

    if (w1_bf16 && proj_bf16) {
        ggml_cuda_kernel_launch(dspark_rnn_step_f32_kernel<true, true>, lp,
            w1->data, (const int32_t *) prev->data, (const float *) state_in->data,
            proj_state->data, (const float *) ctx_s->data, lat_d, st_d,
            (int) rank, w1_s1);
    } else if (w1_bf16) {
        ggml_cuda_kernel_launch(dspark_rnn_step_f32_kernel<true, false>, lp,
            w1->data, (const int32_t *) prev->data, (const float *) state_in->data,
            proj_state->data, (const float *) ctx_s->data, lat_d, st_d,
            (int) rank, w1_s1);
    } else if (proj_bf16) {
        ggml_cuda_kernel_launch(dspark_rnn_step_f32_kernel<false, true>, lp,
            w1->data, (const int32_t *) prev->data, (const float *) state_in->data,
            proj_state->data, (const float *) ctx_s->data, lat_d, st_d,
            (int) rank, w1_s1);
    } else {
        ggml_cuda_kernel_launch(dspark_rnn_step_f32_kernel<false, false>, lp,
            w1->data, (const int32_t *) prev->data, (const float *) state_in->data,
            proj_state->data, (const float *) ctx_s->data, lat_d, st_d,
            (int) rank, w1_s1);
    }
    if (stage_latent) {
        CUDA_CHECK(cudaMemcpyAsync(latent_out->data, lat_d, size_t(rank) * sizeof(float), cudaMemcpyDeviceToDevice, ctx.stream()));
    }
    if (stage_state) {
        CUDA_CHECK(cudaMemcpyAsync(state_out->data, st_d, size_t(rank) * sizeof(float), cudaMemcpyDeviceToDevice, ctx.stream()));
    }
    return true;
#else
    GGML_UNUSED_VARS(ctx, w1, prev, state_in, proj_state, ctx_s, latent_out, state_out);
    return false;
#endif
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
struct bf16_t8_out_desc {
    float      * dsts[8];
    const void * xs[8];
    int          row_ends[8];
    int          n_outs;
    int          multi_x;
    int          w_immutable;
    const float * hc_res;
    const float * hc_inj;
    int64_t       hc_inj_sp0;
    int64_t       hc_inj_sp1;
    float         hc_inj_scale;
    float         softcap_s1;
    float         softcap_s2;
};

// V4: Zero-SMEM direct-register uint4 m16n8k16 (A = W[M_TILE,16], B = X[T<=8*N_TILES,16]^T).
// Uses K-element commutativity: lane (gid, gth) owns 8 contiguous BF16 elements (16B uint4) at k + gth*8
// (64B coalesced across gth=0..3) and feeds two m16n8k16 MMAs per 32-element K step without SMEM staging,
// cp.async, or __syncwarp(). Keeps <= 8 KB static SMEM for reduction only, reaching 1,547 GB/s on sm_120.
static __device__ __forceinline__ uint4 bf16_t8_ld_w_u4(const void * ptr, bool evict_w, uint64_t w_l2_policy) {
    uint4 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    if (evict_w) {
        asm volatile("ld.global.cs.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
            : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
            : "l"(ptr), "l"(w_l2_policy));
    } else {
        asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
            : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
            : "l"(ptr));
    }
#else
    GGML_UNUSED_VARS(ptr, evict_w, w_l2_policy);
    v = make_uint4(0u, 0u, 0u, 0u);
#endif
    return v;
}

template <int NWARPS, int M_TILE, bool X_IS_BF16, int N_TILES = 1, int MIN_BLKS = 1>
static __global__ __launch_bounds__(NWARPS * 32, MIN_BLKS) void mul_mat_bf16_t8_mma_kernel(
        const nv_bfloat16 * W,
        const void        * X_ptr,
        const int64_t M,
        const int64_t K,
        const int64_t T,
        const int64_t stride_x,
        const bf16_t8_out_desc out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    static_assert(M_TILE == 8 || M_TILE == 16, "M_TILE must be 8 or 16");
    constexpr int K_STEP = 32;
    constexpr int T_MAX  = 8 * N_TILES;

    const int lane = threadIdx.x; // 0..31
    const int warp = threadIdx.y; // 0..NWARPS-1
    const int tid  = warp * 32 + lane;
    const int64_t m0 = (int64_t) blockIdx.x * M_TILE;

    const void * x_base = X_ptr;
    if (out.multi_x) {
        for (int oi = 0; oi < out.n_outs; ++oi) {
            if (m0 < out.row_ends[oi]) {
                x_base = out.xs[oi];
                break;
            }
        }
    }

    const int gid = lane >> 2; // 0..7
    const int gth = lane & 3;  // 0..3

    uint64_t w_l2_policy = 0;
    // Stream all >= 1 MiB dense BF16 weights with evict-first so activations, GDN state,
    // and L2-resident draft heads stay hot in the 96 MB Blackwell L2 cache.
    const bool evict_w = (M * K >= (512LL * 1024LL));
    if (evict_w) {
        asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(w_l2_policy));
    }

    const int64_t row0 = m0 + gid;
    const bool valid0  = (row0 < M);
    const nv_bfloat16 * w0_row = valid0 ? (W + row0 * K + gth * 8) : nullptr;
    const int64_t row1 = m0 + gid + 8;
    const bool valid1  = (M_TILE == 16) && (row1 < M);
    const nv_bfloat16 * w1_row = valid1 ? (W + row1 * K + gth * 8) : nullptr;

    float c[N_TILES][4];
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        c[nt][0] = 0.0f; c[nt][1] = 0.0f; c[nt][2] = 0.0f; c[nt][3] = 0.0f;
    }

    const int64_t k_stride = (int64_t) NWARPS * K_STEP;
    const int64_t k_init   = (int64_t) warp * K_STEP;

    auto mma_step = [&](const uint4 w0, const uint4 w1, int64_t k) {
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const int t_idx = nt * 8 + gid;
            uint32_t bx0 = 0u, bx1 = 0u, bx2 = 0u, bx3 = 0u;
            if (t_idx < T) {
                const int64_t x_off = (int64_t) t_idx * stride_x + k + gth * 8;
                if constexpr (X_IS_BF16) {
                    const uint4 xv = *reinterpret_cast<const uint4 *>(reinterpret_cast<const nv_bfloat16 *>(x_base) + x_off);
                    bx0 = xv.x; bx1 = xv.y; bx2 = xv.z; bx3 = xv.w;
                } else {
                    const float * xp = reinterpret_cast<const float *>(x_base) + x_off;
                    const float4 xf0 = *reinterpret_cast<const float4 *>(xp);
                    const float4 xf1 = *reinterpret_cast<const float4 *>(xp + 4);
                    const nv_bfloat162 h0 = __floats2bfloat162_rn(xf0.x, xf0.y);
                    const nv_bfloat162 h1 = __floats2bfloat162_rn(xf0.z, xf0.w);
                    const nv_bfloat162 h2 = __floats2bfloat162_rn(xf1.x, xf1.y);
                    const nv_bfloat162 h3 = __floats2bfloat162_rn(xf1.z, xf1.w);
                    bx0 = *reinterpret_cast<const uint32_t *>(&h0);
                    bx1 = *reinterpret_cast<const uint32_t *>(&h1);
                    bx2 = *reinterpret_cast<const uint32_t *>(&h2);
                    bx3 = *reinterpret_cast<const uint32_t *>(&h3);
                }
            }
            const uint32_t a1_0 = (M_TILE == 16) ? w1.x : 0u;
            const uint32_t a3_0 = (M_TILE == 16) ? w1.y : 0u;
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                : "+f"(c[nt][0]), "+f"(c[nt][1]), "+f"(c[nt][2]), "+f"(c[nt][3])
                : "r"(w0.x), "r"(a1_0), "r"(w0.y), "r"(a3_0), "r"(bx0), "r"(bx1));
            const uint32_t a1_1 = (M_TILE == 16) ? w1.z : 0u;
            const uint32_t a3_1 = (M_TILE == 16) ? w1.w : 0u;
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                : "+f"(c[nt][0]), "+f"(c[nt][1]), "+f"(c[nt][2]), "+f"(c[nt][3])
                : "r"(w0.z), "r"(a1_1), "r"(w0.w), "r"(a3_1), "r"(bx2), "r"(bx3));
        }
    };

    // Prefetch first immutable weight chunk BEFORE pdl_sync to overlap cold DRAM latency with
    // the preceding kernel's tail; for mutable leaf weights, synchronize PDL first.
    if (!out.w_immutable) {
        ggml_cuda_pdl_sync();
    }
    uint4 w0_init = make_uint4(0u, 0u, 0u, 0u);
    uint4 w1_init = make_uint4(0u, 0u, 0u, 0u);
    if (k_init < K) {
        if (valid0) {
            w0_init = bf16_t8_ld_w_u4(w0_row + k_init, evict_w, w_l2_policy);
        }
        if constexpr (M_TILE == 16) {
            if (valid1) {
                w1_init = bf16_t8_ld_w_u4(w1_row + k_init, evict_w, w_l2_policy);
            }
        }
    }
    if (out.w_immutable) {
        ggml_cuda_pdl_sync();
    }
    ggml_cuda_pdl_lc();

    if (k_init < K) {
        mma_step(w0_init, w1_init, k_init);
        for (int64_t k = k_init + k_stride; k < K; k += k_stride) {
            uint4 w0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 w1 = make_uint4(0u, 0u, 0u, 0u);
            if (valid0) {
                w0 = bf16_t8_ld_w_u4(w0_row + k, evict_w, w_l2_policy);
            }
            if constexpr (M_TILE == 16) {
                if (valid1) {
                    w1 = bf16_t8_ld_w_u4(w1_row + k, evict_w, w_l2_policy);
                }
            }
            mma_step(w0, w1, k);
        }
    }

    __shared__ float s_C[NWARPS][M_TILE][T_MAX];
    __shared__ float s_pv[T_MAX][4];
    if (out.hc_res != nullptr && tid < (int) T * 4) {
        const int ht = tid >> 2;
        const int hh = tid & 3;
        const float pv_raw = out.hc_inj[(int64_t) hh * out.hc_inj_sp0 + (int64_t) ht * out.hc_inj_sp1];
        const float scaled = __fmaf_rn(out.hc_inj_scale, pv_raw, 0.0f);
        s_pv[ht][hh] = __fmaf_rn(2.0f, 1.0f / (1.0f + expf(-scaled)), 0.0f);
    }
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        s_C[warp][gid][nt * 8 + 2 * gth + 0] = c[nt][0];
        s_C[warp][gid][nt * 8 + 2 * gth + 1] = c[nt][1];
        if constexpr (M_TILE == 16) {
            s_C[warp][gid + 8][nt * 8 + 2 * gth + 0] = c[nt][2];
            s_C[warp][gid + 8][nt * 8 + 2 * gth + 1] = c[nt][3];
        }
    }
    __syncthreads();

    for (int idx = tid; idx < M_TILE * T_MAX; idx += NWARPS * 32) {
        const int r = idx / T_MAX;
        const int t = idx % T_MAX;
        const int64_t row = m0 + r;
        if (t < T && row < M) {
            float val = 0.0f;
#pragma unroll
            for (int w = 0; w < NWARPS; ++w) {
                val += s_C[w][r][t];
            }
            if (out.n_outs == 1) {
                if (out.hc_res != nullptr) {
#pragma unroll
                    for (int hh = 0; hh < 4; ++hh) {
                        const int64_t hc_idx = ((int64_t) t * 4 + hh) * M + row;
                        out.dsts[0][hc_idx] = __fadd_rn(out.hc_res[hc_idx], __fmul_rn(val, s_pv[t][hh]));
                    }
                } else {
                    if (out.softcap_s1 != 0.0f) {
                        val = out.softcap_s2 * tanhf(out.softcap_s1 * val);
                    }
                    out.dsts[0][(int64_t) t * M + row] = val;
                }
            } else {
                int beg = 0;
                for (int oi = 0; oi < out.n_outs; ++oi) {
                    const int end = out.row_ends[oi];
                    if (row < end) {
                        out.dsts[oi][(int64_t) t * (end - beg) + (row - beg)] = val;
                        break;
                    }
                    beg = end;
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(W, X_ptr, M, K, T, stride_x, out);
    NO_DEVICE_CODE;
#endif
}
template <int NWARPS, int M_TILE, int MIN_BLKS = 1>
static __global__ __launch_bounds__(NWARPS * 32, MIN_BLKS) void mul_mat_bf16_t8_mma_swiglu_kernel(
        const nv_bfloat16 * W_up,
        const nv_bfloat16 * W_gate,
        const float       * X_ptr,
        float             * dst,
        const int64_t M,
        const int64_t K,
        const int64_t T,
        const int64_t stride_x,
        const int     w_immutable) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    static_assert(M_TILE == 8 || M_TILE == 16, "M_TILE must be 8 or 16");
    constexpr int K_STEP = 32;

    const int lane = threadIdx.x; // 0..31
    const int warp = threadIdx.y; // 0..NWARPS-1
    const int tid  = warp * 32 + lane;
    const int64_t m0 = (int64_t) blockIdx.x * M_TILE;
    const int gid = lane >> 2; // 0..7
    const int gth = lane & 3;  // 0..3

    uint64_t w_l2_policy = 0;
    const bool evict_w = (M > 2048);
    if (evict_w) {
        asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(w_l2_policy));
    }

    const int64_t row0 = m0 + gid;
    const bool valid0  = (row0 < M);
    const nv_bfloat16 * wu0_row = valid0 ? (W_up   + row0 * K + gth * 8) : nullptr;
    const nv_bfloat16 * wg0_row = valid0 ? (W_gate + row0 * K + gth * 8) : nullptr;
    const int64_t row1 = m0 + gid + 8;
    const bool valid1  = (M_TILE == 16) && (row1 < M);
    const nv_bfloat16 * wu1_row = valid1 ? (W_up   + row1 * K + gth * 8) : nullptr;
    const nv_bfloat16 * wg1_row = valid1 ? (W_gate + row1 * K + gth * 8) : nullptr;

    float cu0 = 0.0f, cu1 = 0.0f, cu2 = 0.0f, cu3 = 0.0f;
    float cg0 = 0.0f, cg1 = 0.0f, cg2 = 0.0f, cg3 = 0.0f;

    const int64_t k_stride = (int64_t) NWARPS * K_STEP;
    const int64_t k_init   = (int64_t) warp * K_STEP;

    auto mma_pair = [&](const uint4 wu0, const uint4 wu1, const uint4 wg0, const uint4 wg1, int64_t k) {
        uint32_t bx0 = 0u, bx1 = 0u, bx2 = 0u, bx3 = 0u;
        if (gid < T) {
            const float * xp = X_ptr + (int64_t) gid * stride_x + k + gth * 8;
            const float4 xf0 = *reinterpret_cast<const float4 *>(xp);
            const float4 xf1 = *reinterpret_cast<const float4 *>(xp + 4);
            const nv_bfloat162 h0 = __floats2bfloat162_rn(xf0.x, xf0.y);
            const nv_bfloat162 h1 = __floats2bfloat162_rn(xf0.z, xf0.w);
            const nv_bfloat162 h2 = __floats2bfloat162_rn(xf1.x, xf1.y);
            const nv_bfloat162 h3 = __floats2bfloat162_rn(xf1.z, xf1.w);
            bx0 = *reinterpret_cast<const uint32_t *>(&h0);
            bx1 = *reinterpret_cast<const uint32_t *>(&h1);
            bx2 = *reinterpret_cast<const uint32_t *>(&h2);
            bx3 = *reinterpret_cast<const uint32_t *>(&h3);
        }
        const uint32_t ua1_0 = (M_TILE == 16) ? wu1.x : 0u;
        const uint32_t ua3_0 = (M_TILE == 16) ? wu1.y : 0u;
        const uint32_t ua1_1 = (M_TILE == 16) ? wu1.z : 0u;
        const uint32_t ua3_1 = (M_TILE == 16) ? wu1.w : 0u;
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
            : "+f"(cu0), "+f"(cu1), "+f"(cu2), "+f"(cu3)
            : "r"(wu0.x), "r"(ua1_0), "r"(wu0.y), "r"(ua3_0), "r"(bx0), "r"(bx1));
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
            : "+f"(cu0), "+f"(cu1), "+f"(cu2), "+f"(cu3)
            : "r"(wu0.z), "r"(ua1_1), "r"(wu0.w), "r"(ua3_1), "r"(bx2), "r"(bx3));

        const uint32_t ga1_0 = (M_TILE == 16) ? wg1.x : 0u;
        const uint32_t ga3_0 = (M_TILE == 16) ? wg1.y : 0u;
        const uint32_t ga1_1 = (M_TILE == 16) ? wg1.z : 0u;
        const uint32_t ga3_1 = (M_TILE == 16) ? wg1.w : 0u;
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
            : "+f"(cg0), "+f"(cg1), "+f"(cg2), "+f"(cg3)
            : "r"(wg0.x), "r"(ga1_0), "r"(wg0.y), "r"(ga3_0), "r"(bx0), "r"(bx1));
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
            : "+f"(cg0), "+f"(cg1), "+f"(cg2), "+f"(cg3)
            : "r"(wg0.z), "r"(ga1_1), "r"(wg0.w), "r"(ga3_1), "r"(bx2), "r"(bx3));
    };

    if (!w_immutable) {
        ggml_cuda_pdl_sync();
    }
    uint4 wu0_init = make_uint4(0u, 0u, 0u, 0u), wu1_init = make_uint4(0u, 0u, 0u, 0u);
    uint4 wg0_init = make_uint4(0u, 0u, 0u, 0u), wg1_init = make_uint4(0u, 0u, 0u, 0u);
    if (k_init < K) {
        if (valid0) {
            wu0_init = bf16_t8_ld_w_u4(wu0_row + k_init, evict_w, w_l2_policy);
            wg0_init = bf16_t8_ld_w_u4(wg0_row + k_init, evict_w, w_l2_policy);
        }
        if constexpr (M_TILE == 16) {
            if (valid1) {
                wu1_init = bf16_t8_ld_w_u4(wu1_row + k_init, evict_w, w_l2_policy);
                wg1_init = bf16_t8_ld_w_u4(wg1_row + k_init, evict_w, w_l2_policy);
            }
        }
    }
    if (w_immutable) {
        ggml_cuda_pdl_sync();
    }
    ggml_cuda_pdl_lc();

    if (k_init < K) {
        mma_pair(wu0_init, wu1_init, wg0_init, wg1_init, k_init);
        for (int64_t k = k_init + k_stride; k < K; k += k_stride) {
            uint4 wu0 = make_uint4(0u, 0u, 0u, 0u), wu1 = make_uint4(0u, 0u, 0u, 0u);
            uint4 wg0 = make_uint4(0u, 0u, 0u, 0u), wg1 = make_uint4(0u, 0u, 0u, 0u);
            if (valid0) {
                wu0 = bf16_t8_ld_w_u4(wu0_row + k, evict_w, w_l2_policy);
                wg0 = bf16_t8_ld_w_u4(wg0_row + k, evict_w, w_l2_policy);
            }
            if constexpr (M_TILE == 16) {
                if (valid1) {
                    wu1 = bf16_t8_ld_w_u4(wu1_row + k, evict_w, w_l2_policy);
                    wg1 = bf16_t8_ld_w_u4(wg1_row + k, evict_w, w_l2_policy);
                }
            }
            mma_pair(wu0, wu1, wg0, wg1, k);
        }
    }

    __shared__ float s_U[NWARPS][M_TILE][8];
    __shared__ float s_G[NWARPS][M_TILE][8];
    s_U[warp][gid][2 * gth + 0] = cu0;
    s_U[warp][gid][2 * gth + 1] = cu1;
    s_G[warp][gid][2 * gth + 0] = cg0;
    s_G[warp][gid][2 * gth + 1] = cg1;
    if constexpr (M_TILE == 16) {
        s_U[warp][gid + 8][2 * gth + 0] = cu2;
        s_U[warp][gid + 8][2 * gth + 1] = cu3;
        s_G[warp][gid + 8][2 * gth + 0] = cg2;
        s_G[warp][gid + 8][2 * gth + 1] = cg3;
    }
    __syncthreads();

    for (int idx = tid; idx < M_TILE * 8; idx += NWARPS * 32) {
        const int r = idx >> 3;
        const int t = idx & 7;
        const int64_t row = m0 + r;
        if (t < T && row < M) {
            float uv = 0.0f;
            float gv = 0.0f;
#pragma unroll
            for (int w = 0; w < NWARPS; ++w) {
                uv += s_U[w][r][t];
                gv += s_G[w][r][t];
            }
            dst[(int64_t) t * M + row] = (gv / (1.0f + expf(-gv))) * uv;
        }
    }
#else
    GGML_UNUSED_VARS(W_up, W_gate, X_ptr, dst, M, K, T, stride_x, w_immutable);
    NO_DEVICE_CODE;
#endif
}
#endif

bool ggml_cuda_op_mul_mat_bf16_t8_mma(
        ggml_backend_cuda_context & ctx,
        const nv_bfloat16 * W, const void * X, bool x_is_bf16,
        int64_t M, int64_t K, int64_t T, int64_t stride_x,
        int n_outs, float * const * dsts, const int * row_ends,
        const void * const * xs,
        bool w_immutable,
        const float * hc_res, const float * hc_inj,
        int64_t hc_inj_sp0, int64_t hc_inj_sp1, float hc_inj_scale,
        float softcap_s1, float softcap_s2) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!ampere_mma_available(cc) || !W || (!X && !xs) || n_outs < 1 || n_outs > 8 ||
            (hc_res != nullptr && (n_outs != 1 || hc_inj == nullptr)) ||
            (softcap_s1 != 0.0f && (n_outs != 1 || hc_res != nullptr)) ||
            T < 2 || T > 16 || M < 128 || (M < 256 && (M % 16) != 0) ||
            (M >= 32768 && (T > 8 || n_outs != 1 || hc_res != nullptr || M > 65535 * 16)) ||
            (K % 64) != 0 || K < 256 ||
            ((uintptr_t) W & 15) != 0 || (X && ((uintptr_t) X & 15) != 0) ||
            (stride_x & 7) != 0) {
        return false;
    }

    bf16_t8_out_desc out = {};
    out.n_outs       = n_outs;
    out.multi_x      = 0;
    out.w_immutable  = w_immutable ? 1 : 0;
    out.hc_res       = hc_res;
    out.hc_inj       = hc_inj;
    out.hc_inj_sp0   = hc_inj_sp0;
    out.hc_inj_sp1   = hc_inj_sp1;
    out.hc_inj_scale = hc_inj_scale;
    out.softcap_s1   = softcap_s1;
    out.softcap_s2   = softcap_s2;
    for (int i = 0; i < n_outs; ++i) {
        out.dsts[i]     = dsts[i];
        out.row_ends[i] = row_ends[i];
        out.xs[i]       = xs ? xs[i] : X;
        if (!out.xs[i] || ((uintptr_t) out.xs[i] & 15) != 0) {
            return false;
        }
        if (i > 0 && out.xs[i] != out.xs[i - 1]) {
            if ((row_ends[i - 1] & 15) != 0) {
                return false;
            }
            out.multi_x = 1;
        }
    }
    const void * x0 = out.xs[0];

    auto launch_zsmem = [&](auto tag_nw, auto tag_mt, auto tag_nt, auto tag_mb) {
        constexpr int NW = decltype(tag_nw)::value;
        constexpr int MT = decltype(tag_mt)::value;
        constexpr int NT = decltype(tag_nt)::value;
        constexpr int MB = decltype(tag_mb)::value;
        const int n_blocks = int((M + MT - 1) / MT);
        const ggml_cuda_kernel_launch_params lp(dim3((unsigned) n_blocks, 1, 1), dim3(32, NW, 1), 0, ctx.stream());
        if (x_is_bf16) {
            ggml_cuda_kernel_launch((mul_mat_bf16_t8_mma_kernel<NW, MT, true,  NT, MB>), lp, W, x0, M, K, T, stride_x, out);
        } else {
            ggml_cuda_kernel_launch((mul_mat_bf16_t8_mma_kernel<NW, MT, false, NT, MB>), lp, W, x0, M, K, T, stride_x, out);
        }
    };

    if (T <= 8) {
        if (M >= 32768) {
            launch_zsmem(std::integral_constant<int, 8>{}, std::integral_constant<int, 16>{},
                         std::integral_constant<int, 1>{}, std::integral_constant<int, 4>{});
        } else if (M > 4096) {
            launch_zsmem(std::integral_constant<int, 8>{}, std::integral_constant<int, 8>{},
                         std::integral_constant<int, 1>{}, std::integral_constant<int, 4>{});
        } else if (M <= 1536 && K >= 1024) {
            launch_zsmem(std::integral_constant<int, 32>{}, std::integral_constant<int, 8>{},
                         std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{});
        } else if (K >= 3072) {
            if (cc >= GGML_CUDA_CC_BLACKWELL && M <= 2560) {
                launch_zsmem(std::integral_constant<int, 16>{}, std::integral_constant<int, 8>{},
                             std::integral_constant<int, 1>{}, std::integral_constant<int, 2>{});
            } else {
                launch_zsmem(std::integral_constant<int, 8>{}, std::integral_constant<int, 16>{},
                             std::integral_constant<int, 1>{}, std::integral_constant<int, 4>{});
            }
        } else if (K >= 512) {
            launch_zsmem(std::integral_constant<int, 16>{}, std::integral_constant<int, 16>{},
                         std::integral_constant<int, 1>{}, std::integral_constant<int, 2>{});
        } else {
            launch_zsmem(std::integral_constant<int, 8>{}, std::integral_constant<int, 8>{},
                         std::integral_constant<int, 1>{}, std::integral_constant<int, 4>{});
        }
    } else {
        if (M > 4096) {
            launch_zsmem(std::integral_constant<int, 8>{}, std::integral_constant<int, 8>{},
                         std::integral_constant<int, 2>{}, std::integral_constant<int, 4>{});
        } else if (cc >= GGML_CUDA_CC_BLACKWELL && M <= 1536 && K >= 1024) {
            launch_zsmem(std::integral_constant<int, 32>{}, std::integral_constant<int, 8>{},
                         std::integral_constant<int, 2>{}, std::integral_constant<int, 1>{});
        } else if (cc >= GGML_CUDA_CC_BLACKWELL && K >= 3072 && M <= 2560) {
            launch_zsmem(std::integral_constant<int, 16>{}, std::integral_constant<int, 8>{},
                         std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{});
        } else {
            launch_zsmem(std::integral_constant<int, 8>{}, std::integral_constant<int, 16>{},
                         std::integral_constant<int, 2>{}, std::integral_constant<int, 4>{});
        }
    }
    return true;
#else
    GGML_UNUSED_VARS(ctx, W, X, x_is_bf16, M, K, T, stride_x, n_outs, dsts, row_ends, xs, w_immutable,
        hc_res, hc_inj, hc_inj_sp0, hc_inj_sp1, hc_inj_scale, softcap_s1, softcap_s2);
    return false;
#endif
}

bool ggml_cuda_op_mul_mat_bf16_t8_mma_swiglu(
        ggml_backend_cuda_context & ctx,
        const nv_bfloat16 * W_up, const nv_bfloat16 * W_gate,
        const float * X, float * dst,
        int64_t M, int64_t K, int64_t T, int64_t stride_x,
        bool w_immutable) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!ampere_mma_available(cc) || !W_up || !W_gate || !X || !dst ||
            T < 2 || T > 8 || M < 128 || (M < 256 && (M % 16) != 0) || M >= 32768 ||
            (K % 64) != 0 || K < 256 ||
            ((uintptr_t) W_up & 15) != 0 || ((uintptr_t) W_gate & 15) != 0 ||
            ((uintptr_t) X & 15) != 0 || (stride_x & 7) != 0) {
        return false;
    }
    const int w_imm = w_immutable ? 1 : 0;
    if (M <= 1536 && K >= 1024) {
        constexpr int NW = 16;
        constexpr int MT = 8;
        const ggml_cuda_kernel_launch_params lp(dim3((unsigned) ((M + MT - 1) / MT), 1, 1), dim3(32, NW, 1), 0, ctx.stream());
        ggml_cuda_kernel_launch((mul_mat_bf16_t8_mma_swiglu_kernel<NW, MT, 1>), lp,
            W_up, W_gate, X, dst, M, K, T, stride_x, w_imm);
    } else {
        constexpr int NW = 8;
        constexpr int MT = 16;
        const ggml_cuda_kernel_launch_params lp(dim3((unsigned) ((M + MT - 1) / MT), 1, 1), dim3(32, NW, 1), 0, ctx.stream());
        ggml_cuda_kernel_launch((mul_mat_bf16_t8_mma_swiglu_kernel<NW, MT, 2>), lp,
            W_up, W_gate, X, dst, M, K, T, stride_x, w_imm);
    }
    return true;
#else
    GGML_UNUSED_VARS(ctx, W_up, W_gate, X, dst, M, K, T, stride_x, w_immutable);
    return false;
#endif
}
