#include "sel-mask.cuh"
#include "convert.cuh"

// One block per token. dst may be mask itself, so the mask under each scattered column is read before the fill
// overwrites the row. -inf + mask is -inf for any mask value but +inf, so the fill skips reading mask.
// Scatters run in order with a block barrier between them, matching the SET_ROWS sequence.
template <typename T>
static __global__ void sel_mask_f(T * dst, const T * mask, const int64_t n_kv, const int64_t s_dst, const int64_t s_mask,
        const sel_mask_scatter sc0, const sel_mask_scatter sc1) {
    extern __shared__ float smask[]; // [sc0.n + sc1.n]
    const int64_t t = blockIdx.x;
    T       * d = dst  + t*s_dst;
    const T * m = mask + t*s_mask;
    const sel_mask_scatter scs[2] = { sc0, sc1 };
    const int              off[2] = { 0, sc0.n };

    for (int k = 0; k < 2; ++k) {
        const sel_mask_scatter & sc = scs[k];
        float * sm = smask + off[k];
        for (int s = threadIdx.x; s < sc.n; s += blockDim.x) {
            const int64_t c = sc.idx[s*sc.s_idx0 + t*sc.s_idx1];
            sm[s] = c < n_kv ? ggml_cuda_cast<float>(m[c]) : 0.0f;
        }
    }
    __syncthreads();
    for (int64_t c = threadIdx.x; c < n_kv; c += blockDim.x) {
        d[c] = ggml_cuda_cast<T>(-INFINITY);
    }
    for (int k = 0; k < 2; ++k) {
        const sel_mask_scatter & sc = scs[k];
        const float * sm = smask + off[k];
        __syncthreads();
        for (int s = threadIdx.x; s < sc.n; s += blockDim.x) {
            const int64_t c = sc.idx[s*sc.s_idx0 + t*sc.s_idx1];
            if (c < n_kv) {
                // SET_ROWS rounds the value to T, then ADD sums in F32
                const float v = ggml_cuda_cast<float>(ggml_cuda_cast<T>(sc.val[s*sc.s_val0 + t*sc.s_val1]));
                d[c] = ggml_cuda_cast<T>(v + sm[s]);
            }
        }
    }
}

void ggml_cuda_op_sel_mask(ggml_backend_cuda_context & ctx, const ggml_tensor * mask,
        const sel_mask_scatter * scatters, int n_scatters, ggml_tensor * dst) {
#if !defined(GGML_USE_HIP)
    ctx.invalidate_sel_tile_bmp();
#endif
    GGML_ASSERT(n_scatters >= 1 && n_scatters <= 2);
    const sel_mask_scatter none = {};
    const sel_mask_scatter & sc1 = n_scatters > 1 ? scatters[1] : none;
    GGML_ASSERT(scatters[0].n + sc1.n <= SEL_MASK_MAX_SLOTS);

    const int64_t n_kv     = dst->ne[0];
    const int64_t n_tokens = dst->ne[1];
    const size_t  ts       = ggml_type_size(dst->type);
    const int     block    = 256;
    const size_t  smem     = (scatters[0].n + sc1.n)*sizeof(float);
    if (dst->type == GGML_TYPE_F16) {
        sel_mask_f<<<n_tokens, block, smem, ctx.stream()>>>((half *) dst->data, (const half *) mask->data,
            n_kv, dst->nb[1]/ts, mask->nb[1]/ts, scatters[0], sc1);
    } else {
        sel_mask_f<<<n_tokens, block, smem, ctx.stream()>>>((float *) dst->data, (const float *) mask->data,
            n_kv, dst->nb[1]/ts, mask->nb[1]/ts, scatters[0], sc1);
    }
}

template <typename T>
static __global__ void __launch_bounds__(256) sel_mask_live_kernel(
        T * __restrict__ dst,
        const T * __restrict__ mask,
        const int32_t * __restrict__ sel_idx,
        const float * __restrict__ live,
        const int64_t n_kv,
        const int64_t n_sel) {
    const int64_t t   = blockIdx.x;
    const int     tid = threadIdx.x;

    T * __restrict__ d       = dst  + t * n_kv;
    const T * __restrict__ m = mask + t * n_kv;

    if constexpr (std::is_same_v<T, half>) {
        if ((n_kv & 7) == 0 && ((((uintptr_t) d) & 15) == 0)) {
            uint4 * d4 = reinterpret_cast<uint4 *>(d);
            const uint4 neg_inf4 = make_uint4(0xfc00fc00u, 0xfc00fc00u, 0xfc00fc00u, 0xfc00fc00u);
            const int64_t n8 = n_kv >> 3;
            for (int64_t c8 = tid; c8 < n8; c8 += 256) {
                d4[c8] = neg_inf4;
            }
        } else {
            const half neg_inf = __float2half(-INFINITY);
            for (int64_t c = tid; c < n_kv; c += 256) {
                d[c] = neg_inf;
            }
        }
    } else {
        if ((n_kv & 3) == 0 && ((((uintptr_t) d) & 15) == 0)) {
            float4 * d4 = reinterpret_cast<float4 *>(d);
            const float4 neg_inf4 = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
            const int64_t n4 = n_kv >> 2;
            for (int64_t c4 = tid; c4 < n4; c4 += 256) {
                d4[c4] = neg_inf4;
            }
        } else {
            for (int64_t c = tid; c < n_kv; c += 256) {
                d[c] = -INFINITY;
            }
        }
    }

    __syncthreads();

    const int32_t * __restrict__ idx_row  = sel_idx + t * n_sel;
    const float   * __restrict__ live_row = live    + t * n_sel;
    for (int64_t s = tid; s < n_sel; s += 256) {
        if (live_row[s] != 0.0f) {
            const int32_t c = idx_row[s];
            if ((uint32_t) c < (uint32_t) n_kv) {
                d[c] = m[c];
            }
        }
    }
}

void ggml_cuda_op_sel_mask_live(ggml_backend_cuda_context & ctx, const ggml_tensor * mask,
        const ggml_tensor * sel_idx, const ggml_tensor * live, ggml_tensor * dst) {
#if !defined(GGML_USE_HIP)
    ctx.invalidate_sel_tile_bmp();
#endif
    const int64_t n_kv     = dst->ne[0];
    const int64_t n_sel    = sel_idx->ne[0];
    const int64_t n_tokens = sel_idx->ne[1];
    if (n_tokens <= 0 || n_kv <= 0) {
        return;
    }
    if (dst->type == GGML_TYPE_F16) {
        sel_mask_live_kernel<half><<<(unsigned) n_tokens, 256, 0, ctx.stream()>>>(
            (half *) dst->data, (const half *) mask->data,
            (const int32_t *) sel_idx->data, (const float *) live->data,
            n_kv, n_sel);
    } else {
        sel_mask_live_kernel<float><<<(unsigned) n_tokens, 256, 0, ctx.stream()>>>(
            (float *) dst->data, (const float *) mask->data,
            (const int32_t *) sel_idx->data, (const float *) live->data,
            n_kv, n_sel);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <typename T, bool SPARSE_FILL_ONLY = false>
static __global__ void __launch_bounds__(256) sel_mask_topk_kernel(
        T * __restrict__ dst,
        const T * __restrict__ mask,
        const int32_t * __restrict__ pool_idxs,
        const int32_t * __restrict__ top_k,
        const float   * __restrict__ score,
        const int32_t * __restrict__ extra_idxs,
        const float   * __restrict__ extra_live,
        uint32_t      * __restrict__ tile_bmp,
        const int64_t n_kv,
        const int64_t kpool,
        const int64_t n_pool,
        const int64_t n_top_pool,
        const int64_t n_extra,
        const int64_t n_bmp_words,
        const int64_t mask_row_div) {
    extern __shared__ int32_t s_mem[];
    int32_t  * s_pid = s_mem;                                            // [n_top_pool]
    uint32_t * s_bmp = reinterpret_cast<uint32_t *>(s_mem + n_top_pool); // [n_bmp_words]
    const int64_t t   = blockIdx.x;
    const int     tid = threadIdx.x;

    const int64_t m_row = (mask_row_div > 1) ? (t / mask_row_div) : t;
    T * __restrict__ d       = dst  + t     * n_kv;
    const T * __restrict__ m = mask + m_row * n_kv;

    if constexpr (std::is_same_v<T, half>) {
        if (tile_bmp != nullptr) {
            for (int64_t w = tid; w < n_bmp_words; w += 256) {
                s_bmp[w] = 0u;
            }
        }
    }

    // 1. Vectorized fill of full dst row with -inf (skipped in SPARSE_FILL_ONLY mode).
    if constexpr (!SPARSE_FILL_ONLY) {
        if constexpr (std::is_same_v<T, half>) {
            if ((n_kv & 7) == 0 && ((((uintptr_t) d) & 15) == 0)) {
                uint4 * d4 = reinterpret_cast<uint4 *>(d);
                const uint4 neg_inf4 = make_uint4(0xfc00fc00u, 0xfc00fc00u, 0xfc00fc00u, 0xfc00fc00u);
                const int64_t n8 = n_kv >> 3;
                for (int64_t c8 = tid; c8 < n8; c8 += 256) {
                    d4[c8] = neg_inf4;
                }
            } else {
                const half neg_inf = __float2half(-INFINITY);
                for (int64_t c = tid; c < n_kv; c += 256) {
                    d[c] = neg_inf;
                }
            }
        } else {
            if ((n_kv & 3) == 0 && ((((uintptr_t) d) & 15) == 0)) {
                float4 * d4 = reinterpret_cast<float4 *>(d);
                const float4 neg_inf4 = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
                const int64_t n4 = n_kv >> 2;
                for (int64_t c4 = tid; c4 < n4; c4 += 256) {
                    d4[c4] = neg_inf4;
                }
            } else {
                for (int64_t c = tid; c < n_kv; c += 256) {
                    d[c] = -INFINITY;
                }
            }
        }
    }

    // 2. Load top_k pool IDs and check live (clamp(score + 1, 0, 1) != 0 <=> score > -1.0f).
    const int32_t * __restrict__ topk_row  = top_k + t * n_top_pool;
    const float   * __restrict__ score_row = score + t * n_pool;
    for (int64_t p = tid; p < n_top_pool; p += 256) {
        const int32_t pid = topk_row[p];
        int32_t valid = -1;
        if ((uint32_t) pid < (uint32_t) n_pool) {
            if (score_row[pid] > -1.0f) {
                valid = pid;
            }
        }
        s_pid[p] = valid;
    }

    __syncthreads();

    const int64_t n_pool_cells = n_top_pool * kpool;

    // When flash_attn_ext_f16 is guaranteed to consume tile_bmp with per-row active-mask skipping,
    // build s_bmp first and ONLY -inf-fill the occupied 32-cell tiles.
    // For the common Qwen4 QSA path (kpool==4 or 16, n_pool_cells<=2048, n_extra<=512), cache
    // all valid (c, val) pairs per thread in compile-time-indexed registers so Pass 3 scatters
    // directly from registers with zero second reads of s_pid/pool_idxs/m[c]/extra.
    if constexpr (SPARSE_FILL_ONLY && std::is_same_v<T, half>) {
        if ((kpool == 4 || kpool == 16) && n_pool_cells <= 2048 && n_extra <= 512) {
            int32_t  p_c[8];
            uint16_t p_v[8];
            int32_t  e_c[2];
            uint16_t e_v[2];
            const int kp_shift = (kpool == 16) ? 4 : 2;
            const int kp_mask  = (int) kpool - 1;

#pragma unroll
            for (int iter = 0; iter < 8; ++iter) {
                p_c[iter] = -1;
                const int64_t s = tid + iter * 256;
                if (s < n_pool_cells) {
                    const int32_t pid = s_pid[s >> kp_shift];
                    if (pid >= 0) {
                        const int32_t c = pool_idxs[((int64_t) pid << kp_shift) + (s & kp_mask)];
                        if ((uint32_t) c < (uint32_t) n_kv) {
                            const uint16_t vu = __half_as_ushort(m[c]);
                            if ((vu & 0x7FFFU) != 0x7C00U) {
                                atomicOr(&s_bmp[c >> 10], 1u << ((c >> 5) & 31));
                                p_c[iter] = c;
                                p_v[iter] = vu;
                            }
                        }
                    }
                }
            }
            if (n_extra > 0) {
                const int32_t * __restrict__ e_idx  = extra_idxs + t * n_extra;
                const float   * __restrict__ e_live = extra_live + t * n_extra;
#pragma unroll
                for (int iter = 0; iter < 2; ++iter) {
                    e_c[iter] = -1;
                    const int64_t s = tid + iter * 256;
                    if (s < n_extra && e_live[s] != 0.0f) {
                        const int32_t c = e_idx[s];
                        if ((uint32_t) c < (uint32_t) n_kv) {
                            const uint16_t vu = __half_as_ushort(m[c]);
                            if ((vu & 0x7FFFU) != 0x7C00U) {
                                atomicOr(&s_bmp[c >> 10], 1u << ((c >> 5) & 31));
                                e_c[iter] = c;
                                e_v[iter] = vu;
                            }
                        }
                    }
                }
            } else {
                e_c[0] = -1;
                e_c[1] = -1;
            }
            __syncthreads();

            // Coalesced warp-per-active-tile -inf fill (32 halfs = 64 B per warp instruction).
            const int wid  = tid >> 5;
            const int lane = tid & 31;
            const half neg_inf = __ushort_as_half(0xfc00u);
            for (int64_t w = wid; w < n_bmp_words; w += 8) {
                uint32_t bits = s_bmp[w];
                while (bits) {
                    const int b = __ffs(bits) - 1;
                    bits &= bits - 1;
                    const int64_t tile = (w << 5) + b;
                    d[(tile << 5) + lane] = neg_inf;
                }
            }
            __syncthreads();

            // Scatter cached live pool + extra cells directly from registers.
#pragma unroll
            for (int iter = 0; iter < 8; ++iter) {
                if (p_c[iter] >= 0) {
                    d[p_c[iter]] = __ushort_as_half(p_v[iter]);
                }
            }
#pragma unroll
            for (int iter = 0; iter < 2; ++iter) {
                if (e_c[iter] >= 0) {
                    d[e_c[iter]] = __ushort_as_half(e_v[iter]);
                }
            }

            if (tile_bmp != nullptr) {
                uint32_t * __restrict__ dst_bmp = tile_bmp + t * n_bmp_words;
                for (int64_t w = tid; w < n_bmp_words; w += 256) {
                    dst_bmp[w] = s_bmp[w];
                }
            }
            return;
        }

        if (kpool == 16) {
            for (int64_t s = tid; s < n_pool_cells; s += 256) {
                const int32_t pid = s_pid[s >> 4];
                if (pid >= 0) {
                    const int32_t c = pool_idxs[(int64_t) pid * 16 + (s & 15)];
                    if ((uint32_t) c < (uint32_t) n_kv && (__half_as_ushort(m[c]) & 0x7FFFU) != 0x7C00U) {
                        atomicOr(&s_bmp[c >> 10], 1u << ((c >> 5) & 31));
                    }
                }
            }
        } else {
            for (int64_t s = tid; s < n_pool_cells; s += 256) {
                const int32_t pid = s_pid[s / kpool];
                if (pid >= 0) {
                    const int32_t c = pool_idxs[(int64_t) pid * kpool + (s % kpool)];
                    if ((uint32_t) c < (uint32_t) n_kv && (__half_as_ushort(m[c]) & 0x7FFFU) != 0x7C00U) {
                        atomicOr(&s_bmp[c >> 10], 1u << ((c >> 5) & 31));
                    }
                }
            }
        }
        if (n_extra > 0) {
            const int32_t * __restrict__ e_idx  = extra_idxs + t * n_extra;
            const float   * __restrict__ e_live = extra_live + t * n_extra;
            for (int64_t s = tid; s < n_extra; s += 256) {
                if (e_live[s] != 0.0f) {
                    const int32_t c = e_idx[s];
                    if ((uint32_t) c < (uint32_t) n_kv && (__half_as_ushort(m[c]) & 0x7FFFU) != 0x7C00U) {
                        atomicOr(&s_bmp[c >> 10], 1u << ((c >> 5) & 31));
                    }
                }
            }
        }
        __syncthreads();

        // Coalesced warp-per-active-tile -inf fill (32 halfs = 64 B per warp instruction).
        const int wid  = tid >> 5;
        const int lane = tid & 31;
        const half neg_inf = __ushort_as_half(0xfc00u);
        for (int64_t w = wid; w < n_bmp_words; w += 8) {
            uint32_t bits = s_bmp[w];
            while (bits) {
                const int b = __ffs(bits) - 1;
                bits &= bits - 1;
                const int64_t tile = (w << 5) + b;
                d[(tile << 5) + lane] = neg_inf;
            }
        }
        __syncthreads();
    }

    // 3. Scatter selected live pool cells directly from pool_idxs[pid, k].
    if (kpool == 16) {
        for (int64_t s = tid; s < n_pool_cells; s += 256) {
            const int32_t pid = s_pid[s >> 4];
            if (pid >= 0) {
                const int32_t c = pool_idxs[(int64_t) pid * 16 + (s & 15)];
                if ((uint32_t) c < (uint32_t) n_kv) {
                    const T val = m[c];
                    if constexpr (SPARSE_FILL_ONLY && std::is_same_v<T, half>) {
                        if ((__half_as_ushort(val) & 0x7FFFU) != 0x7C00U) {
                            d[c] = val;
                        }
                    } else {
                        d[c] = val;
                        if constexpr (std::is_same_v<T, half>) {
                            if (tile_bmp != nullptr && (__half_as_ushort(val) & 0x7FFFU) != 0x7C00U) {
                                atomicOr(&s_bmp[c >> 10], 1u << ((c >> 5) & 31));
                            }
                        }
                    }
                }
            }
        }
    } else {
        for (int64_t s = tid; s < n_pool_cells; s += 256) {
            const int32_t pid = s_pid[s / kpool];
            if (pid >= 0) {
                const int32_t c = pool_idxs[(int64_t) pid * kpool + (s % kpool)];
                if ((uint32_t) c < (uint32_t) n_kv) {
                    const T val = m[c];
                    if constexpr (SPARSE_FILL_ONLY && std::is_same_v<T, half>) {
                        if ((__half_as_ushort(val) & 0x7FFFU) != 0x7C00U) {
                            d[c] = val;
                        }
                    } else {
                        d[c] = val;
                        if constexpr (std::is_same_v<T, half>) {
                            if (tile_bmp != nullptr && (__half_as_ushort(val) & 0x7FFFU) != 0x7C00U) {
                                atomicOr(&s_bmp[c >> 10], 1u << ((c >> 5) & 31));
                            }
                        }
                    }
                }
            }
        }
    }

    // 4. Scatter extra tail cells.
    if (n_extra > 0) {
        const int32_t * __restrict__ e_idx  = extra_idxs + t * n_extra;
        const float   * __restrict__ e_live = extra_live + t * n_extra;
        for (int64_t s = tid; s < n_extra; s += 256) {
            if (e_live[s] != 0.0f) {
                const int32_t c = e_idx[s];
                if ((uint32_t) c < (uint32_t) n_kv) {
                    const T val = m[c];
                    if constexpr (SPARSE_FILL_ONLY && std::is_same_v<T, half>) {
                        if ((__half_as_ushort(val) & 0x7FFFU) != 0x7C00U) {
                            d[c] = val;
                        }
                    } else {
                        d[c] = val;
                        if constexpr (std::is_same_v<T, half>) {
                            if (tile_bmp != nullptr && (__half_as_ushort(val) & 0x7FFFU) != 0x7C00U) {
                                atomicOr(&s_bmp[c >> 10], 1u << ((c >> 5) & 31));
                            }
                        }
                    }
                }
            }
        }
    }

    // 5. Publish per-row 1-bit-per-32-cell tile bitmap to persistent sidecar for flash_attn_ext_f16.
    if constexpr (std::is_same_v<T, half>) {
        if (tile_bmp != nullptr) {
            if constexpr (!SPARSE_FILL_ONLY) {
                __syncthreads();
            }
            uint32_t * __restrict__ dst_bmp = tile_bmp + t * n_bmp_words;
            for (int64_t w = tid; w < n_bmp_words; w += 256) {
                dst_bmp[w] = s_bmp[w];
            }
        }
    }
}

void ggml_cuda_op_sel_mask_topk(ggml_backend_cuda_context & ctx,
        const ggml_tensor * mask,
        const ggml_tensor * pool_idxs,
        const ggml_tensor * top_k,
        const ggml_tensor * score,
        const ggml_tensor * extra_idxs,
        const ggml_tensor * extra_live,
        ggml_tensor * dst,
        bool sparse_fill_only,
        int64_t mask_row_div) {
    const int64_t n_kv       = dst->ne[0];
    const int64_t kpool      = pool_idxs->ne[0];
    const int64_t n_pool     = pool_idxs->ne[1];
    const int64_t n_top_pool = top_k->ne[0];
    const int64_t n_tokens   = top_k->ne[1];
    const int64_t n_extra    = extra_idxs ? extra_idxs->ne[0] : 0;
    if (n_tokens <= 0 || n_kv <= 0) {
#if !defined(GGML_USE_HIP)
        ctx.invalidate_sel_tile_bmp();
#endif
        return;
    }
    static const bool disable_sparse_fill = []() {
        const char * e = std::getenv("GGML_CUDA_NO_SEL_SPARSE_FILL");
        return e != nullptr && std::atoi(e) != 0;
    }();
    uint32_t * tile_bmp = nullptr;
    int64_t n_bmp_words = 0;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    static const bool disable_bmp = []() {
        const char * e = std::getenv("GGML_CUDA_NO_SEL_TILE_BMP");
        return e != nullptr && std::atoi(e) != 0;
    }();
    if (!disable_bmp && !ctx.has_concurrent_events && dst->type == GGML_TYPE_F16 && (n_kv % 32) == 0 && n_kv <= 131072) {
        tile_bmp = ctx.acquire_sel_tile_bmp(dst, n_kv, n_tokens, n_bmp_words, ctx.stream());
    } else {
        ctx.invalidate_sel_tile_bmp();
    }
#endif
    const size_t smem_bytes = (size_t) (n_top_pool + (tile_bmp ? n_bmp_words : 0)) * sizeof(int32_t);
    if (dst->type == GGML_TYPE_F16) {
        if (sparse_fill_only && !disable_sparse_fill && tile_bmp != nullptr) {
            sel_mask_topk_kernel<half, true><<<(unsigned) n_tokens, 256, smem_bytes, ctx.stream()>>>(
                (half *) dst->data, (const half *) mask->data,
                (const int32_t *) pool_idxs->data,
                (const int32_t *) top_k->data,
                (const float *) score->data,
                extra_idxs ? (const int32_t *) extra_idxs->data : nullptr,
                extra_live ? (const float *) extra_live->data : nullptr,
                tile_bmp,
                n_kv, kpool, n_pool, n_top_pool, n_extra, n_bmp_words, mask_row_div);
        } else {
            sel_mask_topk_kernel<half, false><<<(unsigned) n_tokens, 256, smem_bytes, ctx.stream()>>>(
                (half *) dst->data, (const half *) mask->data,
                (const int32_t *) pool_idxs->data,
                (const int32_t *) top_k->data,
                (const float *) score->data,
                extra_idxs ? (const int32_t *) extra_idxs->data : nullptr,
                extra_live ? (const float *) extra_live->data : nullptr,
                tile_bmp,
                n_kv, kpool, n_pool, n_top_pool, n_extra, n_bmp_words, mask_row_div);
        }
    } else {
        sel_mask_topk_kernel<float, false><<<(unsigned) n_tokens, 256, smem_bytes, ctx.stream()>>>(
            (float *) dst->data, (const float *) mask->data,
            (const int32_t *) pool_idxs->data,
            (const int32_t *) top_k->data,
            (const float *) score->data,
            extra_idxs ? (const int32_t *) extra_idxs->data : nullptr,
            extra_live ? (const float *) extra_live->data : nullptr,
            nullptr,
            n_kv, kpool, n_pool, n_top_pool, n_extra, 0, mask_row_div);
    }
    CUDA_CHECK(cudaGetLastError());
}
