#include "moe-weighted-reduction.cuh"
#include "moe-cpu-share.cuh"
#include "mmvq.cuh"

// Cycles to wait on the host share before giving up (~10 s at 2 GHz).
static constexpr long long share_done_timeout_cycles = 20000000000ll;

static __global__ void moe_weighted_reduction_f32(const float * __restrict__ experts,
                                                  const float * __restrict__ expert_scale,
                                                  const float * __restrict__ weights,
                                                  float * __restrict__ dst,
                                                  const int64_t n_embd,
                                                  const int     n_expert_used,
                                                  const ggml_moe_cpu_share_args share) {
    const int64_t token = blockIdx.x;
    const int64_t col   = (int64_t) blockIdx.y * blockDim.x + threadIdx.x;

    // Rows the host computed (moe-cpu-share) come from mapped memory once the host is done.
    const uint8_t * skip = share.skip ? share.skip + token * share.ids_stride : nullptr;
    if (skip) {
        bool any = false;
        for (int expert = 0; expert < n_expert_used; ++expert) {
            any |= skip[expert] != 0;
        }
        if (!any) {
            skip = nullptr;
        } else {
            if (threadIdx.x == 0) {
                const uint32_t ticket = *share.ticket;
                const long long t0 = clock64();
                while (*(const volatile uint32_t *) share.done != ticket) {
                    if (clock64() - t0 > share_done_timeout_cycles) {
                        __trap(); // host workers stopped answering
                    }
                }
                __threadfence_system();
            }
            __syncthreads();
        }
    }
    if (col >= n_embd) {
        return;
    }
    const uint64_t first_row = (uint64_t) token * n_expert_used;
    const auto value = [&](int expert) {
        const int entry = skip ? skip[expert] : 0;
        if (!entry) {
            return experts[(first_row + expert) * n_embd + col];
        }
        const float * host_value = share.y + (entry - 1) * n_embd + col;
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
        // HIP mapped host allocations are coherent. Keep this read after the
        // completion-ticket wait without relying on NVIDIA's cache intrinsic.
        return *reinterpret_cast<const volatile float *>(host_value);
#else
        return __ldcv(host_value);
#endif
    };

    const float    first_scale = expert_scale != nullptr ? expert_scale[first_row] : 1.0f;
    // Preserve the separate MUL/ADD store boundaries. Contracting the sum into
    // FMA can perturb downstream routing even though the expert order is unchanged.
    float          sum         = __fmul_rn(__fmul_rn(value(0), first_scale), weights[first_row]);

    for (int expert = 1; expert < n_expert_used; ++expert) {
        const uint64_t row   = first_row + expert;
        const float   scale = expert_scale != nullptr ? expert_scale[row] : 1.0f;
        sum = __fadd_rn(sum, __fmul_rn(__fmul_rn(value(expert), scale), weights[row]));
    }
    dst[token * n_embd + col] = sum;
}

static void launch_moe_weighted_reduction(const float * experts,
                                          const float * expert_scale,
                                          const float * weights,
                                          float *       dst,
                                          int64_t       n_embd,
                                          int64_t       n_tokens,
                                          int           n_expert_used,
                                          const ggml_moe_cpu_share_args & share,
                                          cudaStream_t  stream) {
    constexpr int threads = 256;
    const dim3 blocks(n_tokens, (n_embd + threads - 1) / threads, 1);
    moe_weighted_reduction_f32
        <<<blocks, threads, 0, stream>>>(experts, expert_scale, weights, dst, n_embd, n_expert_used, share);
}

void ggml_cuda_op_moe_weighted_reduction(ggml_backend_cuda_context & ctx,
                                         const ggml_tensor *         experts,
                                         const ggml_tensor *         expert_scale,
                                         const ggml_tensor *         weights,
                                         ggml_tensor *               dst) {
    GGML_ASSERT(experts->type == GGML_TYPE_F32);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(expert_scale == nullptr || expert_scale->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(experts));
    GGML_ASSERT(ggml_is_contiguous(weights));
    GGML_ASSERT(expert_scale == nullptr || ggml_is_contiguous(expert_scale));
    GGML_ASSERT(ggml_is_contiguous(dst));

    const int64_t n_embd        = experts->ne[0];
    const int64_t n_expert_used = experts->ne[1];
    const int64_t n_tokens      = experts->ne[2] * experts->ne[3];
    cudaStream_t  stream        = ctx.stream();

    launch_moe_weighted_reduction((const float *) experts->data,
                                  expert_scale ? (const float *) expert_scale->data : nullptr,
                                  (const float *) weights->data,
                                  (float *) dst->data, n_embd, n_tokens, (int) n_expert_used,
                                  ggml_moe_cpu_share_merge(experts), stream);
    CUDA_CHECK(cudaGetLastError());
}

template <typename w_t, bool round_x_bf16 = false, bool has_hc_post = false>
static __global__ void shared_expert_gate_add_f32(const w_t * __restrict__ w,
                                                  const float * x,
                                                  const float * shexp,
                                                  const float * moe_out,
                                                  float * dst,
                                                  const int64_t n_embd,
                                                  const int64_t x_stride_col,
                                                  const int64_t shexp_stride_col,
                                                  const int64_t moe_stride_col,
                                                  const int64_t dst_stride_col,
                                                  const float * hc_res = nullptr,
                                                  const float * hc_inj = nullptr,
                                                  const int64_t hc_inj_sp0 = 0,
                                                  const int64_t hc_inj_sp1 = 0,
                                                  const float   hc_inj_scale = 0.0f) {
    constexpr int warp_size  = ggml_cuda_get_physical_warp_size();
    constexpr int block_size = 256;
    const int     token      = blockIdx.x;
    const int     tid        = threadIdx.x;

    __shared__ float buf_iw[warp_size];
    __shared__ float s_gate;
    __shared__ float s_pv[4];

    if (tid < warp_size) {
        buf_iw[tid] = 0.0f;
    }
    if constexpr (has_hc_post) {
        if (tid < 4) {
            const float pv_raw = hc_inj[(int64_t) tid * hc_inj_sp0 + (int64_t) token * hc_inj_sp1];
            const float scaled = __fmaf_rn(hc_inj_scale, pv_raw, 0.0f);
            s_pv[tid] = __fmaf_rn(2.0f, 1.0f / (1.0f + expf(-scaled)), 0.0f);
        }
    }
    __syncthreads();

    const float2 * x2     = reinterpret_cast<const float2 *>(x + int64_t(token) * x_stride_col);
    const int      ncols2 = (int) (n_embd / 2);

    float sumf = 0.0f;
    for (int col2 = tid; col2 < ncols2; col2 += block_size) {
        float2 tw;
        if constexpr (std::is_same_v<w_t, float>) {
            tw = reinterpret_cast<const float2 *>(w)[col2];
        } else {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
            tw = __bfloat1622float2(reinterpret_cast<const nv_bfloat162 *>(w)[col2]);
#else
            tw = make_float2(float(w[2 * col2 + 0]), float(w[2 * col2 + 1]));
#endif
        }
        float2 tx = x2[col2];
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        if constexpr (round_x_bf16) {
            tx = make_float2(
                __bfloat162float(__float2bfloat16(tx.x)),
                __bfloat162float(__float2bfloat16(tx.y)));
        }
#endif
        ggml_cuda_mad(sumf, tw.x, tx.x);
        ggml_cuda_mad(sumf, tw.y, tx.y);
    }

    sumf = warp_reduce_sum<warp_size>(sumf);
    if (tid % warp_size == 0) {
        buf_iw[tid / warp_size] = sumf;
    }
    __syncthreads();

    if (tid < warp_size) {
        sumf = buf_iw[tid];
        sumf = warp_reduce_sum<warp_size>(sumf);
        if (tid == 0) {
            s_gate = 1.0f / (1.0f + expf(-sumf));
        }
    }
    __syncthreads();

    const float   g = s_gate;
    const float * s = shexp   + int64_t(token) * shexp_stride_col;
    const float * m = moe_out + int64_t(token) * moe_stride_col;

    if constexpr (has_hc_post) {
        const int      n4   = (int) (n_embd / 4);
        const float4 * s4   = reinterpret_cast<const float4 *>(s);
        const float4 * m4   = reinterpret_cast<const float4 *>(m);
        const float4 * res4 = reinterpret_cast<const float4 *>(hc_res);
        float4       * dst4 = reinterpret_cast<float4 *>(dst);
        const float pv[4]   = { s_pv[0], s_pv[1], s_pv[2], s_pv[3] };
        if (gridDim.x == 1 && n4 <= 4 * block_size) {
            // Single-CTA T=1 fast path: preload all shexp and moe_out elements into registers
            // before __syncthreads(), making arbitrary hc_post overlap with shexp/moe_out race-free.
            float4 sv_reg[4];
            float4 mv_reg[4];
            int k = 0;
#pragma unroll
            for (int iter = 0; iter < 4; ++iter) {
                const int i4 = tid + iter * block_size;
                if (i4 < n4) {
                    sv_reg[iter] = s4[i4];
                    mv_reg[iter] = m4[i4];
                    k = iter + 1;
                }
            }
            __syncthreads();
#pragma unroll
            for (int iter = 0; iter < 4; ++iter) {
                if (iter < k) {
                    const int i4 = tid + iter * block_size;
                    const float4 sv = sv_reg[iter];
                    const float4 mv = mv_reg[iter];
                    const float4 vv = make_float4(
                        __fadd_rn(mv.x, __fmul_rn(sv.x, g)),
                        __fadd_rn(mv.y, __fmul_rn(sv.y, g)),
                        __fadd_rn(mv.z, __fmul_rn(sv.z, g)),
                        __fadd_rn(mv.w, __fmul_rn(sv.w, g)));
#pragma unroll
                    for (int h = 0; h < 4; ++h) {
                        const int64_t idx4 = (int64_t) h * n4 + i4;
                        const float4 rv = res4[idx4];
                        dst4[idx4] = make_float4(
                            __fadd_rn(__fmul_rn(vv.x, pv[h]), rv.x),
                            __fadd_rn(__fmul_rn(vv.y, pv[h]), rv.y),
                            __fadd_rn(__fmul_rn(vv.z, pv[h]), rv.z),
                            __fadd_rn(__fmul_rn(vv.w, pv[h]), rv.w));
                    }
                }
            }
        } else {
            for (int i4 = tid; i4 < n4; i4 += block_size) {
                const float4 sv = s4[i4];
                const float4 mv = m4[i4];
                const float4 vv = make_float4(
                    __fadd_rn(mv.x, __fmul_rn(sv.x, g)),
                    __fadd_rn(mv.y, __fmul_rn(sv.y, g)),
                    __fadd_rn(mv.z, __fmul_rn(sv.z, g)),
                    __fadd_rn(mv.w, __fmul_rn(sv.w, g)));
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    const int64_t idx4 = (int64_t(token) * 4 + h) * n4 + i4;
                    const float4 rv = res4[idx4];
                    dst4[idx4] = make_float4(
                        __fadd_rn(__fmul_rn(vv.x, pv[h]), rv.x),
                        __fadd_rn(__fmul_rn(vv.y, pv[h]), rv.y),
                        __fadd_rn(__fmul_rn(vv.z, pv[h]), rv.z),
                        __fadd_rn(__fmul_rn(vv.w, pv[h]), rv.w));
                }
            }
        }
    } else {
        float * d = dst + int64_t(token) * dst_stride_col;
        if ((n_embd & 3) == 0 && (((uintptr_t(s) | uintptr_t(m) | uintptr_t(d)) & 15) == 0)) {
            const float4 * s4 = reinterpret_cast<const float4 *>(s);
            const float4 * m4 = reinterpret_cast<const float4 *>(m);
            float4       * d4 = reinterpret_cast<float4 *>(d);
            const int      n4 = (int) (n_embd / 4);
            for (int i4 = tid; i4 < n4; i4 += block_size) {
                const float4 sv = s4[i4];
                const float4 mv = m4[i4];
                d4[i4] = make_float4(
                    __fadd_rn(mv.x, __fmul_rn(sv.x, g)),
                    __fadd_rn(mv.y, __fmul_rn(sv.y, g)),
                    __fadd_rn(mv.z, __fmul_rn(sv.z, g)),
                    __fadd_rn(mv.w, __fmul_rn(sv.w, g)));
            }
        } else {
            for (int col = tid; col < (int) n_embd; col += block_size) {
                d[col] = __fadd_rn(m[col], __fmul_rn(s[col], g));
            }
        }
    }
}

bool ggml_cuda_op_shared_expert_gate_add(ggml_backend_cuda_context & ctx,
                                         const ggml_tensor *         w,
                                         const ggml_tensor *         x,
                                         const ggml_tensor *         shexp,
                                         const ggml_tensor *         moe_out,
                                         ggml_tensor *               dst,
                                         bool                        round_x_bf16,
                                         const ggml_tensor *         hc_residual,
                                         const ggml_tensor *         hc_inject,
                                         float                       hc_inject_scale) {
    if (!w || !x || !shexp || !moe_out || !dst) {
        return false;
    }
    const bool has_hc_post = (hc_residual != nullptr && hc_inject != nullptr);
    const bool w_is_f32  = w->type == GGML_TYPE_F32;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const bool w_is_bf16 = w->type == GGML_TYPE_BF16;
#else
    const bool w_is_bf16 = false;
    if (round_x_bf16) {
        return false;
    }
#endif
    if ((!w_is_f32 && !w_is_bf16) || x->type != GGML_TYPE_F32 ||
            shexp->type != GGML_TYPE_F32 || moe_out->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t n_embd   = w->ne[0];
    const int64_t n_tokens = x->ne[1];
    const size_t w_align_mask = w_is_f32 ? 7 : 3;
    if (n_embd < 2 || (n_embd & 1) != 0 || w->ne[1] != 1 || w->ne[2] != 1 || w->ne[3] != 1 ||
            n_tokens < 1 || n_tokens > 65535 || x->ne[0] != n_embd || x->ne[2] != 1 || x->ne[3] != 1 ||
            shexp->ne[0] != n_embd || shexp->ne[1] != n_tokens || shexp->ne[2] != 1 || shexp->ne[3] != 1 ||
            moe_out->ne[0] != n_embd || moe_out->ne[1] != n_tokens || moe_out->ne[2] != 1 || moe_out->ne[3] != 1 ||
            !ggml_is_contiguous(w) || !ggml_is_contiguous(x) ||
            !ggml_is_contiguous(shexp) || !ggml_is_contiguous(moe_out) || !ggml_is_contiguous(dst) ||
            ((uintptr_t) w->data & w_align_mask) != 0 || ((uintptr_t) x->data & 7) != 0 || (x->nb[1] & 7) != 0) {
        return false;
    }
    if (has_hc_post) {
        if ((n_embd & 3) != 0 ||
                hc_residual->type != GGML_TYPE_F32 || hc_inject->type != GGML_TYPE_F32 ||
                hc_residual->ne[0] != n_embd || hc_residual->ne[1] != 4 || hc_residual->ne[2] != n_tokens || hc_residual->ne[3] != 1 ||
                dst->ne[0] != n_embd || dst->ne[1] != 4 || dst->ne[2] != n_tokens || dst->ne[3] != 1 ||
                !ggml_is_contiguous(hc_residual) ||
                (((uintptr_t) shexp->data | (uintptr_t) moe_out->data | (uintptr_t) hc_residual->data | (uintptr_t) dst->data) & 15) != 0 ||
                ((shexp->nb[1] | moe_out->nb[1]) & 15) != 0) {
            return false;
        }
    } else {
        if (dst->ne[0] != n_embd || dst->ne[1] != n_tokens || dst->ne[2] != 1 || dst->ne[3] != 1) {
            return false;
        }
    }

    ggml_cuda_q8_cache_invalidate_range(ctx, dst->data, ggml_cuda_tensor_span_bytes(dst));

    // At T > 1 (or T=1 with n_embd > 4096) with fused hc_post, gallocr can alias dst ([n_embd, 4, T])
    // over shexp/moe_out/x/hc_inject. Stage any overlapping input asynchronously in pool scratch so
    // all 40/40 MoE layers stay fused instead of falling back to a separate dsv4_hc_post_vec4_f32 kernel.
    auto spans_overlap = [](const void * a, size_t a_sz, const void * b, size_t b_sz) -> bool {
        const uintptr_t a0 = (uintptr_t) a, a1 = a0 + a_sz;
        const uintptr_t b0 = (uintptr_t) b, b1 = b0 + b_sz;
        return a0 < b1 && b0 < a1;
    };
    const size_t dst_bytes = ggml_cuda_tensor_span_bytes(dst);
    ggml_cuda_pool_alloc<float> shexp_stage, moe_stage, x_stage, inj_stage;
    const float * x_p      = (const float *) x->data;
    const float * shexp_p  = (const float *) shexp->data;
    const float * moe_p    = (const float *) moe_out->data;
    const float * hc_res_p = has_hc_post ? (const float *) hc_residual->data : nullptr;
    const float * hc_inj_p = has_hc_post ? (const float *) hc_inject->data : nullptr;
    if (has_hc_post && (n_tokens > 1 || n_embd > 4096)) {
        if (spans_overlap(dst->data, dst_bytes, shexp->data, ggml_cuda_tensor_span_bytes(shexp))) {
            const size_t nb = ggml_cuda_tensor_span_bytes(shexp);
            shexp_stage.alloc(ctx.pool(), (nb + sizeof(float) - 1) / sizeof(float));
            CUDA_CHECK(cudaMemcpyAsync(shexp_stage.get(), shexp->data, nb, cudaMemcpyDeviceToDevice, ctx.stream()));
            shexp_p = shexp_stage.get();
        }
        if (spans_overlap(dst->data, dst_bytes, moe_out->data, ggml_cuda_tensor_span_bytes(moe_out))) {
            const size_t nb = ggml_cuda_tensor_span_bytes(moe_out);
            moe_stage.alloc(ctx.pool(), (nb + sizeof(float) - 1) / sizeof(float));
            CUDA_CHECK(cudaMemcpyAsync(moe_stage.get(), moe_out->data, nb, cudaMemcpyDeviceToDevice, ctx.stream()));
            moe_p = moe_stage.get();
        }
        if (n_tokens > 1 && spans_overlap(dst->data, dst_bytes, x->data, ggml_cuda_tensor_span_bytes(x))) {
            const size_t nb = ggml_cuda_tensor_span_bytes(x);
            x_stage.alloc(ctx.pool(), (nb + sizeof(float) - 1) / sizeof(float));
            CUDA_CHECK(cudaMemcpyAsync(x_stage.get(), x->data, nb, cudaMemcpyDeviceToDevice, ctx.stream()));
            x_p = x_stage.get();
        }
        if (n_tokens > 1 && spans_overlap(dst->data, dst_bytes, hc_inject->data, ggml_cuda_tensor_span_bytes(hc_inject))) {
            const size_t nb = ggml_cuda_tensor_span_bytes(hc_inject);
            inj_stage.alloc(ctx.pool(), (nb + sizeof(float) - 1) / sizeof(float));
            CUDA_CHECK(cudaMemcpyAsync(inj_stage.get(), hc_inject->data, nb, cudaMemcpyDeviceToDevice, ctx.stream()));
            hc_inj_p = inj_stage.get();
        }
    }

    const dim3 blocks((unsigned) n_tokens, 1, 1);
    const dim3 threads(256, 1, 1);
    const int64_t hc_sp0   = has_hc_post ? (int64_t) (hc_inject->nb[0] / sizeof(float)) : 0;
    const int64_t hc_sp1   = has_hc_post ? (int64_t) (hc_inject->nb[1] / sizeof(float)) : 0;

    auto launch_shexp = [&](auto hc_tag) {
        constexpr bool HHC = decltype(hc_tag)::value;
        if (w_is_f32) {
            shared_expert_gate_add_f32<float, false, HHC><<<blocks, threads, 0, ctx.stream()>>>(
                (const float *) w->data, x_p,
                shexp_p, moe_p, (float *) dst->data,
                n_embd, x->nb[1] / sizeof(float), shexp->nb[1] / sizeof(float),
                moe_out->nb[1] / sizeof(float), dst->nb[1] / sizeof(float),
                hc_res_p, hc_inj_p, hc_sp0, hc_sp1, hc_inject_scale);
        } else {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
            if (round_x_bf16) {
                shared_expert_gate_add_f32<nv_bfloat16, true, HHC><<<blocks, threads, 0, ctx.stream()>>>(
                    (const nv_bfloat16 *) w->data, x_p,
                    shexp_p, moe_p, (float *) dst->data,
                    n_embd, x->nb[1] / sizeof(float), shexp->nb[1] / sizeof(float),
                    moe_out->nb[1] / sizeof(float), dst->nb[1] / sizeof(float),
                    hc_res_p, hc_inj_p, hc_sp0, hc_sp1, hc_inject_scale);
            } else {
                shared_expert_gate_add_f32<nv_bfloat16, false, HHC><<<blocks, threads, 0, ctx.stream()>>>(
                    (const nv_bfloat16 *) w->data, x_p,
                    shexp_p, moe_p, (float *) dst->data,
                    n_embd, x->nb[1] / sizeof(float), shexp->nb[1] / sizeof(float),
                    moe_out->nb[1] / sizeof(float), dst->nb[1] / sizeof(float),
                    hc_res_p, hc_inj_p, hc_sp0, hc_sp1, hc_inject_scale);
            }
#endif
        }
    };
    if (has_hc_post) {
        launch_shexp(std::true_type{});
    } else {
        launch_shexp(std::false_type{});
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}
