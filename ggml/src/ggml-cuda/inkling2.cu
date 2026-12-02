#include "inkling2.cuh"

// the fused kernels keep the operation order of the unfused graph where it is cheap to do so,
// __fmul_rn/__fadd_rn stop the compiler from contracting a separate MUL and ADD into one FMA

static __global__ void situ_f32(
        const float * gate, const float * up, float * dst, const int ne0, const int ne1, const int ne2, const int64_t nrows,
        const int64_t g_s1, const int64_t g_s2, const int64_t g_s3, const int64_t u_s1, const int64_t u_s2, const int64_t u_s3,
        const float s0, const float b0, const float s1, const float b1, const float s2, const float b2, const float s3, const float b3) {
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

        const float g = gate[i3*g_s3 + i2*g_s2 + i1*g_s1 + i0];
        const float u = up  [i3*u_s3 + i2*u_s2 + i1*u_s1 + i0];

        const float act = s1*tanhf(s0*g + b0) + b1;
        const float sig = 1.0f/(1.0f + expf(-g));
        const float lin = s3*tanhf(s2*u + b2) + b3;

        dst[row*ne0 + i0] = __fmul_rn(__fmul_rn(act, sig), lin);
    }
}

void ggml_cuda_op_situ(ggml_backend_cuda_context & ctx, const ggml_tensor * gate, const ggml_tensor * up,
        const float * s, const float * b, ggml_tensor * dst) {
    GGML_ASSERT(gate->type == GGML_TYPE_F32 && up->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(gate->nb[0] == sizeof(float) && up->nb[0] == sizeof(float) && ggml_is_contiguous(dst));
    GGML_ASSERT(ggml_are_same_shape(gate, up) && ggml_are_same_shape(gate, dst));

    const int64_t ne0   = gate->ne[0];
    const int64_t nrows = ggml_nrows(gate);

    const int  block_size = 256;
    const dim3 grid((ne0 + block_size - 1)/block_size, std::min<int64_t>(nrows, 65535), 1);

    const ggml_cuda_kernel_launch_params params(grid, dim3(block_size, 1, 1), 0, ctx.stream());
    ggml_cuda_kernel_launch(situ_f32, params,
            (const float *) gate->data, (const float *) up->data, (float *) dst->data, (int) ne0, (int) gate->ne[1], (int) gate->ne[2], nrows,
            (int64_t) (gate->nb[1]/sizeof(float)), (int64_t) (gate->nb[2]/sizeof(float)), (int64_t) (gate->nb[3]/sizeof(float)),
            (int64_t) (up->nb[1]/sizeof(float)), (int64_t) (up->nb[2]/sizeof(float)), (int64_t) (up->nb[3]/sizeof(float)),
            s[0], b[0], s[1], b[1], s[2], b[2], s[3], b[3]);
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

void ggml_cuda_op_short_conv(ggml_backend_cuda_context & ctx, const ggml_cuda_short_conv_args & a) {
    GGML_ASSERT(a.K >= 2 && a.K <= GGML_CUDA_SHORT_CONV_MAX_K);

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

// Fast vectorized depth_mix for 16-byte aligned float4 rows with contiguous [n, Q, T] output.
// Specializes on MAX_B so small stacks (B <= 4 in Inkling-2-Mini) avoid 16-way unrolled reductions
// and cache the 1..2 float4 elements per thread in registers when n4 <= 2*block_size (zero Pass-2 reads!).
template <int block_size, int MAX_B, bool REG_CACHE>
static __global__ void depth_mix_f32_vec4(
        const float * __restrict__ stack, const float * __restrict__ cur, const float * __restrict__ query,
        float * __restrict__ dst, const int n4, const int B, const int Q,
        const int64_t stack_s1_4, const int64_t stack_s2_4, const int64_t cur_s1_4, const int64_t query_s1_4,
        const bool norm_cur, const float eps, const float scale) {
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
    float4       * yd = reinterpret_cast<float4 *>(dst)         + ((int64_t) t * Q + q) * n4;

    float acc[MAX_B + 2];
#pragma unroll
    for (int r = 0; r < MAX_B + 2; ++r) {
        acc[r] = 0.0f;
    }

    // Optional register cache for up to 2 float4s per thread (n <= 8*block_size = 4096 for block_size=512).
    float4 c_xc[REG_CACHE ? 2 : 1];
    float4 c_st[REG_CACHE ? 2 : 1][REG_CACHE ? MAX_B : 1];

    ggml_cuda_pdl_sync();

    if constexpr (REG_CACHE) {
#pragma unroll
        for (int it = 0; it < 2; ++it) {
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

    if constexpr (REG_CACHE) {
#pragma unroll
        for (int it = 0; it < 2; ++it) {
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
                yd[i4] = o;
            }
        }
    } else {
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
            yd[i4] = o;
        }
    }
}

// one block per (query, token): the dot products of the B stack rows and of cur with the query, the softmax over the
// B + 1 rows and the weighted sum; the norm of cur is a scale of its dot product
template <int block_size, bool dst_ne_major>
static __global__ void depth_mix_f32(
        const float * stack, const float * cur, const float * query, float * dst, const int n, const int B, const int Q,
        const int64_t stack_s1, const int64_t stack_s2, const int64_t cur_s1, const int64_t query_s1,
        const bool norm_cur, const float eps, const float scale) {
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
            dst[((int64_t) t*Q + q)*n + i] = o;
        } else {
            dst[((int64_t) t*n + i)*Q + q] = o;
        }
    }
}

void ggml_cuda_op_depth_mix(ggml_backend_cuda_context & ctx, const ggml_tensor * stack, const ggml_tensor * cur,
        bool norm_cur, float eps, const ggml_tensor * query, float scale, ggml_tensor * dst, bool dst_ne_major) {
    const int64_t n = cur->ne[0];
    const int64_t B = stack->ne[1];
    const int64_t T = stack->ne[2];
    const int64_t Q = query->ne[1];

    GGML_ASSERT(B >= 1 && B <= GGML_CUDA_DEPTH_MIX_MAX_ROWS);
    GGML_ASSERT(stack->nb[0] == sizeof(float) && cur->nb[0] == sizeof(float) && query->nb[0] == sizeof(float));
    GGML_ASSERT(ggml_is_contiguous(dst) && dst->ne[2] == T &&
            (dst_ne_major ? (dst->ne[0] == n && dst->ne[1] == Q) : (dst->ne[0] == Q && dst->ne[1] == n)));
    GGML_ASSERT(T <= 65535 && Q <= 65535);

    const int64_t stack_s1 = stack->nb[1] / sizeof(float);
    const int64_t stack_s2 = stack->nb[2] / sizeof(float);
    const int64_t cur_s1   = cur->nb[2] / sizeof(float);
    const int64_t query_s1 = query->nb[1] / sizeof(float);

    const bool vec4_ok = dst_ne_major && (n % 4 == 0) &&
        (stack_s1 % 4 == 0) && (stack_s2 % 4 == 0) && (cur_s1 % 4 == 0) && (query_s1 % 4 == 0) &&
        (((uintptr_t) stack->data | (uintptr_t) cur->data | (uintptr_t) query->data | (uintptr_t) dst->data) & 15) == 0;

    if (vec4_ok) {
        const int n4 = (int) (n / 4);
        const int block_size = n4 <= 256 ? 256 : 512;
        const dim3 grid(Q, T, 1);
        const ggml_cuda_kernel_launch_params params(grid, dim3(block_size, 1, 1), 0, ctx.stream());
        auto launch = [&](auto fn) {
            ggml_cuda_kernel_launch(fn, params,
                    (const float *) stack->data, (const float *) cur->data, (const float *) query->data, (float *) dst->data,
                    n4, (int) B, (int) Q, stack_s1 / 4, stack_s2 / 4, cur_s1 / 4, query_s1 / 4, norm_cur, eps, scale);
        };
        if (block_size == 512) {
            if (B <= 4 && n4 <= 1024) {
                launch(depth_mix_f32_vec4<512, 4, true>);
            } else if (B <= 4) {
                launch(depth_mix_f32_vec4<512, 4, false>);
            } else if (B <= 8 && n4 <= 1024) {
                launch(depth_mix_f32_vec4<512, 8, true>);
            } else if (B <= 8) {
                launch(depth_mix_f32_vec4<512, 8, false>);
            } else {
                launch(depth_mix_f32_vec4<512, GGML_CUDA_DEPTH_MIX_MAX_ROWS, false>);
            }
        } else {
            if (B <= 4) {
                launch(depth_mix_f32_vec4<256, 4, true>);
            } else if (B <= 8) {
                launch(depth_mix_f32_vec4<256, 8, true>);
            } else {
                launch(depth_mix_f32_vec4<256, GGML_CUDA_DEPTH_MIX_MAX_ROWS, false>);
            }
        }
        return;
    }

    const int  block_size = 256;
    const dim3 grid(Q, T, 1);

    const ggml_cuda_kernel_launch_params params(grid, dim3(block_size, 1, 1), 0, ctx.stream());
    if (dst_ne_major) {
        ggml_cuda_kernel_launch(depth_mix_f32<block_size, true>, params,
                (const float *) stack->data, (const float *) cur->data, (const float *) query->data, (float *) dst->data,
                (int) n, (int) B, (int) Q, stack_s1, stack_s2, cur_s1, query_s1, norm_cur, eps, scale);
    } else {
        ggml_cuda_kernel_launch(depth_mix_f32<block_size, false>, params,
                (const float *) stack->data, (const float *) cur->data, (const float *) query->data, (float *) dst->data,
                (int) n, (int) B, (int) Q, stack_s1, stack_s2, cur_s1, query_s1, norm_cur, eps, scale);
    }
}

// Vectorized float4 loop_ctrl_down: one block per (rank row, token), 128-bit coalesced loads.
template <int block_size>
static __global__ void loop_ctrl_down_f32_vec4(
        const float * __restrict__ cur, const float * __restrict__ msg, const float * __restrict__ w,
        float * __restrict__ gate, const int n4,
        const int64_t cur_s1_4, const int64_t msg_s1_4, const int64_t w_s1_4, const int64_t gate_s1, const float eps) {
    ggml_cuda_pdl_lc();
    const int r   = blockIdx.x;
    const int t   = blockIdx.y;
    const int tid = threadIdx.x;

    const float4 * xc = reinterpret_cast<const float4 *>(cur) + t * cur_s1_4;
    const float4 * xm = reinterpret_cast<const float4 *>(msg) + t * msg_s1_4;
    const float4 * wc = reinterpret_cast<const float4 *>(w)   + r * w_s1_4;
    const float4 * wm = wc + n4;

    ggml_cuda_pdl_sync();

    float2 ss = make_float2(0.0f, 0.0f);
    float2 dd = make_float2(0.0f, 0.0f);
    for (int i4 = tid; i4 < n4; i4 += block_size) {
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

// Vectorized float4 loop_ctrl_up: shared-memory gate vector, sub-warp (16 threads) per output channel
// for rank4 <= 32 (e.g., rank=64 -> 1 float4/thread, 16 channels/block of 256 threads!).
template <int SUBWARP>
static __global__ void loop_ctrl_up_f32_vec4(
        const float * __restrict__ cur, const float * __restrict__ msg, const float * __restrict__ gate,
        const float * __restrict__ wg, const float * __restrict__ wf, float * __restrict__ dst,
        const int n, const int rank4, const int64_t cur_s1, const int64_t msg_s1, const int64_t gate_s1,
        const int64_t wg_s1_4, const int64_t wf_s1_4, const int64_t dst_s1) {
    ggml_cuda_pdl_lc();
    extern __shared__ float4 s_gt[];

    const int tid    = threadIdx.x;
    const int t      = blockIdx.y;
    const int n_rows = blockDim.x / SUBWARP;
    const int row_id = tid / SUBWARP;
    const int lane   = tid % SUBWARP;
    const int i      = blockIdx.x * n_rows + row_id;

    const float4 * gt4 = reinterpret_cast<const float4 *>(gate + t * gate_s1);
    ggml_cuda_pdl_sync();

    for (int k4 = tid; k4 < rank4; k4 += blockDim.x) {
        s_gt[k4] = gt4[k4];
    }
    __syncthreads();

    if (i >= n) {
        return;
    }

    const float4 * wgi = reinterpret_cast<const float4 *>(wg) + i * wg_s1_4;
    const float4 * wfi = reinterpret_cast<const float4 *>(wf) + i * wf_s1_4;

    float g = 0.0f;
    float f = 0.0f;
    for (int k4 = lane; k4 < rank4; k4 += SUBWARP) {
        const float4 x  = s_gt[k4];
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

    GGML_ASSERT(cur->nb[0] == sizeof(float) && msg->nb[0] == sizeof(float) && gate->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float));
    GGML_ASSERT(w_down->ne[0] == 2*n && w_gain->ne[0] == rank && w_forget->ne[0] == rank && w_gain->ne[1] == n && w_forget->ne[1] == n);
    GGML_ASSERT(T <= GGML_CUDA_LOOP_CTRL_MAX_TOKENS);

    cudaStream_t stream = ctx.stream();

    const int64_t cur_s1  = cur->nb[1] / sizeof(float);
    const int64_t msg_s1  = msg->nb[1] / sizeof(float);
    const int64_t wd_s1   = w_down->nb[1] / sizeof(float);
    const int64_t gate_s1 = gate->nb[1] / sizeof(float);
    const int64_t wg_s1   = w_gain->nb[1] / sizeof(float);
    const int64_t wf_s1   = w_forget->nb[1] / sizeof(float);
    const int64_t dst_s1  = dst->nb[1] / sizeof(float);

    const bool down_vec4 = (n % 4 == 0) && (cur_s1 % 4 == 0) && (msg_s1 % 4 == 0) && (wd_s1 % 4 == 0) &&
        (((uintptr_t) cur->data | (uintptr_t) msg->data | (uintptr_t) w_down->data) & 15) == 0;
    if (down_vec4) {
        const int block_size = 256;
        const ggml_cuda_kernel_launch_params params(dim3(rank, T, 1), dim3(block_size, 1, 1), 0, stream);
        ggml_cuda_kernel_launch(loop_ctrl_down_f32_vec4<block_size>, params,
                (const float *) cur->data, (const float *) msg->data, (const float *) w_down->data, (float *) gate->data,
                (int) (n / 4), cur_s1 / 4, msg_s1 / 4, wd_s1 / 4, gate_s1, eps);
    } else {
        const int block_size = 256;
        const ggml_cuda_kernel_launch_params params(dim3(rank, T, 1), dim3(block_size, 1, 1), 0, stream);
        ggml_cuda_kernel_launch(loop_ctrl_down_f32<block_size>, params,
                (const float *) cur->data, (const float *) msg->data, (const float *) w_down->data, (float *) gate->data, (int) n,
                cur_s1, msg_s1, wd_s1, gate_s1, eps);
    }

    const bool up_vec4 = (rank % 4 == 0) && (rank <= 4096) && (gate_s1 % 4 == 0) && (wg_s1 % 4 == 0) && (wf_s1 % 4 == 0) &&
        (((uintptr_t) gate->data | (uintptr_t) w_gain->data | (uintptr_t) w_forget->data) & 15) == 0;
    if (up_vec4) {
        const int rank4 = (int) (rank / 4);
        const size_t smem = (size_t) rank4 * sizeof(float4);
        if (rank4 <= 16) {
            constexpr int SUBWARP = 16;
            constexpr int THREADS = 256;
            constexpr int ROWS_PER_BLOCK = THREADS / SUBWARP;
            const ggml_cuda_kernel_launch_params params(dim3((n + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK, T, 1), dim3(THREADS, 1, 1), smem, stream);
            ggml_cuda_kernel_launch(loop_ctrl_up_f32_vec4<SUBWARP>, params,
                    (const float *) cur->data, (const float *) msg->data, (const float *) gate->data,
                    (const float *) w_gain->data, (const float *) w_forget->data, (float *) dst->data,
                    (int) n, rank4, cur_s1, msg_s1, gate_s1, wg_s1 / 4, wf_s1 / 4, dst_s1);
        } else {
            constexpr int SUBWARP = 32;
            constexpr int THREADS = 256;
            constexpr int ROWS_PER_BLOCK = THREADS / SUBWARP;
            const ggml_cuda_kernel_launch_params params(dim3((n + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK, T, 1), dim3(THREADS, 1, 1), smem, stream);
            ggml_cuda_kernel_launch(loop_ctrl_up_f32_vec4<SUBWARP>, params,
                    (const float *) cur->data, (const float *) msg->data, (const float *) gate->data,
                    (const float *) w_gain->data, (const float *) w_forget->data, (float *) dst->data,
                    (int) n, rank4, cur_s1, msg_s1, gate_s1, wg_s1 / 4, wf_s1 / 4, dst_s1);
        }
    } else {
        const int rows_per_block = 8;
        const ggml_cuda_kernel_launch_params params(dim3((n + rows_per_block - 1)/rows_per_block, T, 1), dim3(WARP_SIZE, rows_per_block, 1), 0, stream);
        ggml_cuda_kernel_launch(loop_ctrl_up_f32, params,
                (const float *) cur->data, (const float *) msg->data, (const float *) gate->data,
                (const float *) w_gain->data, (const float *) w_forget->data, (float *) dst->data, (int) n, (int) rank,
                cur_s1, msg_s1, gate_s1, wg_s1, wf_s1, dst_s1);
    }
}
