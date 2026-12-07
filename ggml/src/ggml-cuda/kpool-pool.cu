#include "kpool-pool.cuh"
#include "convert.cuh"

template <typename dst_t>
static __global__ void kpool_pool(
        const float * __restrict__ gate, const float * __restrict__ ape, const float * __restrict__ key,
        dst_t * __restrict__ dst, const int64_t * __restrict__ rows, const int n_embd, const int kpool,
        const int64_t n_pool, const int64_t s_g1, const int64_t s_g2, const int64_t s_a1, const int64_t s_k1,
        const int64_t s_k2, const int64_t s_d) {
    const int d = blockIdx.x*blockDim.x + threadIdx.x;
    if (d >= n_embd) {
        return;
    }

    for (int64_t n = blockIdx.y; n < n_pool; n += gridDim.y) {
        const int64_t row = rows ? rows[n] : n;
        if (row < 0) {
            continue; // as in SET_ROWS
        }
        const float * g = gate + n*s_g2 + d;
        const float * k = key  + n*s_k2 + d;
        const float * a = ape  + d;

        float vmax = -INFINITY;
        for (int i = 0; i < kpool; ++i) {
            vmax = fmaxf(vmax, g[i*s_g1] + a[i*s_a1]);
        }

        float sum = 0.0f;
        float acc = 0.0f;
        for (int i = 0; i < kpool; ++i) {
            const float e = expf(g[i*s_g1] + a[i*s_a1] - vmax);
            sum += e;
            acc += e*k[i*s_k1];
        }

        dst[row*s_d + d] =ggml_cuda_cast<dst_t>(acc/sum);
    }
}

template <typename dst_t>
static void kpool_pool_cuda(ggml_backend_cuda_context & ctx, const ggml_tensor * gate, const ggml_tensor * ape,
        const ggml_tensor * key, dst_t * dst, const int64_t * rows, int64_t s_d) {
    const int     n_embd = gate->ne[0];
    const int     kpool  = gate->ne[1];
    const int64_t n_pool = gate->ne[2];
    const size_t  ts     = sizeof(float);

    const int block_size = 128;
    const dim3 grid((n_embd + block_size - 1)/block_size, (unsigned) std::min<int64_t>(n_pool, 65535), 1);
    kpool_pool<<<grid, block_size, 0, ctx.stream()>>>(
        (const float *) gate->data, (const float *) ape->data, (const float *) key->data, dst, rows,
        n_embd, kpool, n_pool, gate->nb[1]/ts, gate->nb[2]/ts, ape->nb[1]/ts, key->nb[1]/ts, key->nb[2]/ts, s_d);
}

void ggml_cuda_op_kpool_pool(ggml_backend_cuda_context & ctx, const ggml_tensor * gate, const ggml_tensor * ape,
        const ggml_tensor * key, ggml_tensor * dst, const ggml_tensor * rows) {
    const int64_t * rows_d = rows ? (const int64_t *) rows->data : nullptr;
    const int64_t   s_d    = rows ? dst->nb[1]/ggml_type_size(dst->type) : gate->ne[0];
    switch (dst->type) {
        case GGML_TYPE_F32:  kpool_pool_cuda(ctx, gate, ape, key, (float *) dst->data, rows_d, s_d); break;
        case GGML_TYPE_F16:  kpool_pool_cuda(ctx, gate, ape, key, (half *) dst->data, rows_d, s_d); break;
        case GGML_TYPE_BF16: kpool_pool_cuda(ctx, gate, ape, key, (nv_bfloat16 *) dst->data, rows_d, s_d); break;
        default: GGML_ABORT("unsupported type");
    }
}

namespace {

struct qsa_kpool_mrope_sections {
    int v[4];
};

struct qsa_kpool_corr_dims {
    float v[2];
};

static __device__ __forceinline__ float qsa_kpool_yarn_ramp(const float low, const float high, const int i0) {
    const float y = (i0 / 2 - low) / fmaxf(0.001f, high - low);
    return 1.0f - fminf(1.0f, fmaxf(0.0f, y));
}

static __device__ __forceinline__ void qsa_kpool_rope_yarn(
        const float theta_extrap, const float freq_scale, const qsa_kpool_corr_dims corr_dims,
        const int i0, const float ext_factor, const float mscale,
        float & cos_theta, float & sin_theta) {
    float theta_interp = freq_scale * theta_extrap;
    float theta = theta_interp;
    if (ext_factor != 0.0f) {
        const float ramp_mix = qsa_kpool_yarn_ramp(corr_dims.v[0], corr_dims.v[1], i0) * ext_factor;
        theta = theta_interp * (1.0f - ramp_mix) + theta_extrap * ramp_mix;
    }
    __sincosf(theta, &sin_theta, &cos_theta);
    cos_theta *= mscale;
    sin_theta *= mscale;
}

template <typename cache_t>
static __global__ void qsa_kpool_update_kernel(
        const float   * __restrict__ k_raw,
        const int64_t * __restrict__ k_idxs,
        cache_t       * __restrict__ k_cache,
        const int32_t * __restrict__ new_pool_idxs,
        const int64_t * __restrict__ new_pool_rep,
        const int32_t * __restrict__ new_pool_pos,
        const float   * __restrict__ norm_w,
        const int idx_dim,
        const int n_tokens,
        const int n_new,
        const int kpool,
        const int64_t s_kraw,
        const int64_t s_cache,
        const float eps,
        const int n_dims,
        const float freq_scale,
        const float log2_theta_scale,
        const float ext_factor,
        const float mscale,
        const qsa_kpool_corr_dims corr_dims,
        const qsa_kpool_mrope_sections sections,
        const int n_pos,
        const bool is_neox,
        const bool is_mrope,
        const bool is_imrope) {
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // Phase 1: scatter [k_raw | 0] into k_cache[k_idxs[t]]
    const int total_raw = n_tokens * idx_dim;
    for (int idx = tid; idx < total_raw; idx += blockDim.x) {
        const int t = idx / idx_dim;
        const int d = idx - t * idx_dim;
        const int64_t row = k_idxs[t];
        if (row >= 0) {
            cache_t * dst_row = k_cache + row * s_cache;
            dst_row[d]           = ggml_cuda_cast<cache_t>(k_raw[t * s_kraw + d]);
            dst_row[idx_dim + d] = ggml_cuda_cast<cache_t>(0.0f);
        }
    }
    __threadfence_block();
    __syncthreads();

    // Phase 2: pool each completed block (1 warp per new pool)
    const int n_pairs = idx_dim >> 1;
    const float inv_kpool = 1.0f / (float) kpool;
    constexpr int MAX_ITERS = 4; // supports idx_dim up to 256 (n_pairs <= 128)
    for (int p = warp; p < n_new; p += (blockDim.x >> 5)) {
        const int64_t rep = new_pool_rep[p];
        if (rep < 0) {
            continue;
        }
        float v0[MAX_ITERS];
        float v1[MAX_ITERS];
        int   ix0_arr[MAX_ITERS];
        int   ix1_arr[MAX_ITERS];
        float sq = 0.0f;
        int n_it = 0;
        for (int pair = lane; pair < n_pairs; pair += 32) {
            const int i0 = pair * 2;
            const int ix0 = ((is_neox || is_mrope) && i0 < n_dims) ? (i0 >> 1) : i0;
            const int ix1 = ((is_neox || is_mrope) && i0 < n_dims) ? ((i0 >> 1) + (n_dims >> 1)) : (i0 + 1);
            float s0 = 0.0f;
            float s1 = 0.0f;
            for (int m = 0; m < kpool; ++m) {
                const int32_t r = new_pool_idxs[p * kpool + m];
                const cache_t * src_row = k_cache + (int64_t) r * s_cache;
                s0 += ggml_cuda_cast<float>(src_row[ix0]);
                s1 += ggml_cuda_cast<float>(src_row[ix1]);
            }
            s0 *= inv_kpool;
            s1 *= inv_kpool;
            v0[n_it] = s0;
            v1[n_it] = s1;
            ix0_arr[n_it] = ix0;
            ix1_arr[n_it] = ix1;
            sq += s0 * s0 + s1 * s1;
            ++n_it;
        }
        sq = warp_reduce_sum(sq);
        const float rms_scale = rsqrtf(sq / (float) idx_dim + eps);

        cache_t * dst_pool = k_cache + rep * s_cache + idx_dim;
        int it = 0;
        for (int pair = lane; pair < n_pairs; pair += 32, ++it) {
            const int i0  = pair * 2;
            const int ix0 = ix0_arr[it];
            const int ix1 = ix1_arr[it];
            const float x0 = rms_scale * v0[it] * norm_w[ix0];
            const float x1 = rms_scale * v1[it] * norm_w[ix1];
            if (i0 >= n_dims) {
                dst_pool[ix0] = ggml_cuda_cast<cache_t>(x0);
                dst_pool[ix1] = ggml_cuda_cast<cache_t>(x1);
                continue;
            }
            float theta_base;
            if (is_mrope) {
                const int sect_dims = sections.v[0] + sections.v[1] + sections.v[2] + sections.v[3];
                const int sec_w     = sections.v[1] + sections.v[0];
                const int sector    = pair % sect_dims;
                const float pw      = exp2f((float) pair * log2_theta_scale);
                if (is_imrope) {
                    if (sector % 3 == 1 && sector < 3 * sections.v[1]) {
                        theta_base = new_pool_pos[p + n_pos * 1] * pw;
                    } else if (sector % 3 == 2 && sector < 3 * sections.v[2]) {
                        theta_base = new_pool_pos[p + n_pos * 2] * pw;
                    } else if (sector % 3 == 0 && sector < 3 * sections.v[0]) {
                        theta_base = new_pool_pos[p] * pw;
                    } else {
                        theta_base = new_pool_pos[p + n_pos * 3] * pw;
                    }
                } else {
                    if (sector < sections.v[0]) {
                        theta_base = new_pool_pos[p] * pw;
                    } else if (sector < sec_w) {
                        theta_base = new_pool_pos[p + n_pos * 1] * pw;
                    } else if (sector < sec_w + sections.v[2]) {
                        theta_base = new_pool_pos[p + n_pos * 2] * pw;
                    } else {
                        theta_base = new_pool_pos[p + n_pos * 3] * pw;
                    }
                }
            } else {
                theta_base = new_pool_pos[p] * exp2f((float) pair * log2_theta_scale);
            }
            float cos_theta, sin_theta;
            qsa_kpool_rope_yarn(theta_base, freq_scale, corr_dims, i0, ext_factor, mscale, cos_theta, sin_theta);
            dst_pool[ix0] = ggml_cuda_cast<cache_t>(x0 * cos_theta - x1 * sin_theta);
            dst_pool[ix1] = ggml_cuda_cast<cache_t>(x0 * sin_theta + x1 * cos_theta);
        }
    }
}

// Fast zero-spill 256-thread fused QSA kpool update for the common Qwen4-35B shape
// (idx_dim == 128, kpool == 4, F16 cache, 1..32 tokens, 1..16 new pools).
// Phase 1 runs up to 8 tokens in parallel (1 warp/token, vectorized float4->uint2 stores);
// Phase 2 runs 2 pools in parallel (2 x 128-thread groups) with unconditional barriers.
static __global__ void __launch_bounds__(256) qsa_kpool_update_f16_d128_k4_kernel(
        const float   * __restrict__ k_raw,
        const int64_t * __restrict__ k_idxs,
        half          * __restrict__ k_cache,
        const int32_t * __restrict__ new_pool_idxs,
        const int64_t * __restrict__ new_pool_rep,
        const int32_t * __restrict__ new_pool_pos,
        const float   * __restrict__ norm_w,
        const int n_tokens,
        const int n_new,
        const int64_t s_kraw,
        const int64_t s_cache,
        const float eps,
        const int n_dims,
        const float freq_scale,
        const float log2_theta_scale,
        const float ext_factor,
        const float mscale,
        const qsa_kpool_corr_dims corr_dims,
        const qsa_kpool_mrope_sections sections,
        const int n_pos,
        const bool is_neox,
        const bool is_mrope,
        const bool is_imrope) {
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;   // 0..31

    // Phase 1: 8 warps scatter up to 8 tokens in parallel (32 lanes x 4 floats = 128 dims/warp)
    const uint2 hzero2 = make_uint2(0u, 0u);
    const bool vec_ok = (((uintptr_t) k_raw & 15u) == 0u) && ((s_kraw & 3) == 0) &&
                        (((uintptr_t) k_cache & 7u) == 0u) && ((s_cache & 3) == 0);
    for (int t = warp; t < n_tokens; t += 8) {
        const int64_t row = k_idxs[t];
        if (row >= 0) {
            half * dst_row = k_cache + row * s_cache;
            const float * src_row = k_raw + (int64_t) t * s_kraw;
            if (vec_ok) {
                const float4 fv = reinterpret_cast<const float4 *>(src_row)[lane];
                const __half2 h0 = __float22half2_rn(make_float2(fv.x, fv.y));
                const __half2 h1 = __float22half2_rn(make_float2(fv.z, fv.w));
                uint2 u;
                u.x = *reinterpret_cast<const uint32_t *>(&h0);
                u.y = *reinterpret_cast<const uint32_t *>(&h1);
                reinterpret_cast<uint2 *>(dst_row)[lane]      = u;
                reinterpret_cast<uint2 *>(dst_row)[lane + 32] = hzero2;
            } else {
                const half hzero = __float2half(0.0f);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int d = lane + j * 32;
                    dst_row[d]       = __float2half(src_row[d]);
                    dst_row[d + 128] = hzero;
                }
            }
        }
    }
    __syncthreads();

    // Phase 2: 2 groups of 128 threads pool 2 new pools in parallel per iteration
    __shared__ float s_sum[2][4];
    __shared__ float s_x[2][128];
    const int grp   = tid >> 7;   // 0..1
    const int ltid  = tid & 127;  // 0..127
    const int lwarp = ltid >> 5;  // 0..3

    for (int pb = 0; pb < n_new; pb += 2) {
        const int p = pb + grp;
        const int64_t rep = (p < n_new) ? new_pool_rep[p] : -1;
        float val = 0.0f;
        if (rep >= 0) {
            const int32_t * pidxs = new_pool_idxs + 4 * p;
            val = __half2float(k_cache[(int64_t) pidxs[0] * s_cache + ltid]);
#pragma unroll
            for (int m = 1; m < 4; ++m) {
                val = __fadd_rn(val, __half2float(k_cache[(int64_t) pidxs[m] * s_cache + ltid]));
            }
            val = __fmul_rn(val, 0.25f);
        }

        float sq = warp_reduce_sum(val * val);
        if (lane == 0) {
            s_sum[grp][lwarp] = sq;
        }
        __syncthreads();

        if (rep >= 0) {
            const float total_sq = (s_sum[grp][0] + s_sum[grp][1]) + (s_sum[grp][2] + s_sum[grp][3]);
            const float rms_scale = rsqrtf(total_sq * (1.0f / 128.0f) + eps);
            s_x[grp][ltid] = rms_scale * val * norm_w[ltid];
        }
        __syncthreads();

        if (rep >= 0 && ltid < 64) {
            const int i0 = ltid * 2;
            const int ix0 = ((is_neox || is_mrope) && i0 < n_dims) ? ltid : i0;
            const int ix1 = ((is_neox || is_mrope) && i0 < n_dims) ? (ltid + (n_dims >> 1)) : (i0 + 1);
            const float x0 = s_x[grp][ix0];
            const float x1 = s_x[grp][ix1];
            half * dst_pool = k_cache + rep * s_cache + 128;

            if (i0 >= n_dims) {
                dst_pool[ix0] = __float2half(x0);
                dst_pool[ix1] = __float2half(x1);
            } else {
                const float pw = exp2f((float) ltid * log2_theta_scale);
                float theta_base;
                if (is_mrope) {
                    const int sect_dims = sections.v[0] + sections.v[1] + sections.v[2] + sections.v[3];
                    const int sec_w     = sections.v[1] + sections.v[0];
                    const int sector    = ltid % sect_dims;
                    if (is_imrope) {
                        if (sector % 3 == 1 && sector < 3 * sections.v[1]) {
                            theta_base = new_pool_pos[p + n_pos * 1] * pw;
                        } else if (sector % 3 == 2 && sector < 3 * sections.v[2]) {
                            theta_base = new_pool_pos[p + n_pos * 2] * pw;
                        } else if (sector % 3 == 0 && sector < 3 * sections.v[0]) {
                            theta_base = new_pool_pos[p] * pw;
                        } else {
                            theta_base = new_pool_pos[p + n_pos * 3] * pw;
                        }
                    } else {
                        if (sector < sections.v[0]) {
                            theta_base = new_pool_pos[p] * pw;
                        } else if (sector < sec_w) {
                            theta_base = new_pool_pos[p + n_pos * 1] * pw;
                        } else if (sector < sec_w + sections.v[2]) {
                            theta_base = new_pool_pos[p + n_pos * 2] * pw;
                        } else {
                            theta_base = new_pool_pos[p + n_pos * 3] * pw;
                        }
                    }
                } else {
                    theta_base = new_pool_pos[p] * pw;
                }
                float cos_theta, sin_theta;
                qsa_kpool_rope_yarn(theta_base, freq_scale, corr_dims, i0, ext_factor, mscale, cos_theta, sin_theta);
                dst_pool[ix0] = __float2half(x0 * cos_theta - x1 * sin_theta);
                dst_pool[ix1] = __float2half(x0 * sin_theta + x1 * cos_theta);
            }
        }
        __syncthreads();
    }
}

} // namespace

void ggml_cuda_op_qsa_kpool_update(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * k_raw,
        const ggml_tensor * k_idxs,
        ggml_tensor * k_cache,
        const ggml_tensor * new_pool_idxs,
        const ggml_tensor * new_pool_rep,
        const ggml_tensor * new_pool_pos,
        const ggml_tensor * norm_w,
        const ggml_tensor * rms_node,
        const ggml_tensor * rope_node,
        int kpool) {
    const int idx_dim  = (int) k_raw->ne[0];
    const int n_tokens = (int) k_raw->ne[1];
    const int n_new    = (int) new_pool_rep->ne[0];
    const int64_t s_kraw  = k_raw->nb[1] / sizeof(float);
    const int64_t s_cache = k_cache->nb[1] / ggml_type_size(k_cache->type);

    float eps = 1e-6f;
    memcpy(&eps, rms_node->op_params, sizeof(float));

    const int n_dims     = ((const int32_t *) rope_node->op_params)[1];
    const int mode       = ((const int32_t *) rope_node->op_params)[2];
    const int n_ctx_orig = ((const int32_t *) rope_node->op_params)[4];
    float freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow;
    memcpy(&freq_base,   (const int32_t *) rope_node->op_params +  5, sizeof(float));
    memcpy(&freq_scale,  (const int32_t *) rope_node->op_params +  6, sizeof(float));
    memcpy(&ext_factor,  (const int32_t *) rope_node->op_params +  7, sizeof(float));
    memcpy(&attn_factor, (const int32_t *) rope_node->op_params +  8, sizeof(float));
    memcpy(&beta_fast,   (const int32_t *) rope_node->op_params +  9, sizeof(float));
    memcpy(&beta_slow,   (const int32_t *) rope_node->op_params + 10, sizeof(float));

    qsa_kpool_mrope_sections sections;
    memcpy(sections.v, (const int32_t *) rope_node->op_params + 11, sizeof(int) * 4);

    const bool is_neox   = (mode & GGML_ROPE_TYPE_NEOX) != 0;
    const bool is_mrope  = (mode & GGML_ROPE_TYPE_MROPE) != 0;
    const bool is_imrope = mode == GGML_ROPE_TYPE_IMROPE;
    const float log2_theta_scale = -2.0f * log2f(freq_base) / (float) n_dims;
    qsa_kpool_corr_dims corr_dims;
    ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow, corr_dims.v);
    float mscale = attn_factor;
    if (ext_factor != 0.0f) {
        mscale *= (1.0f + 0.1f * logf(1.0f / freq_scale));
    }

    if (k_cache->type == GGML_TYPE_F16 && idx_dim == 128 && kpool == 4) {
        qsa_kpool_update_f16_d128_k4_kernel<<<1, 256, 0, ctx.stream()>>>(
            (const float *) k_raw->data, (const int64_t *) k_idxs->data, (half *) k_cache->data,
            (const int32_t *) new_pool_idxs->data, (const int64_t *) new_pool_rep->data,
            (const int32_t *) new_pool_pos->data, (const float *) norm_w->data,
            n_tokens, n_new, s_kraw, s_cache, eps, n_dims, freq_scale,
            log2_theta_scale, ext_factor, mscale, corr_dims, sections, n_new, is_neox, is_mrope, is_imrope);
        return;
    }

    const dim3 grid(1, 1, 1);
    const dim3 block(256, 1, 1);
    switch (k_cache->type) {
        case GGML_TYPE_F32:
            qsa_kpool_update_kernel<float><<<grid, block, 0, ctx.stream()>>>(
                (const float *) k_raw->data, (const int64_t *) k_idxs->data, (float *) k_cache->data,
                (const int32_t *) new_pool_idxs->data, (const int64_t *) new_pool_rep->data,
                (const int32_t *) new_pool_pos->data, (const float *) norm_w->data,
                idx_dim, n_tokens, n_new, kpool, s_kraw, s_cache, eps, n_dims, freq_scale,
                log2_theta_scale, ext_factor, mscale, corr_dims, sections, n_new, is_neox, is_mrope, is_imrope);
            break;
        case GGML_TYPE_F16:
            qsa_kpool_update_kernel<half><<<grid, block, 0, ctx.stream()>>>(
                (const float *) k_raw->data, (const int64_t *) k_idxs->data, (half *) k_cache->data,
                (const int32_t *) new_pool_idxs->data, (const int64_t *) new_pool_rep->data,
                (const int32_t *) new_pool_pos->data, (const float *) norm_w->data,
                idx_dim, n_tokens, n_new, kpool, s_kraw, s_cache, eps, n_dims, freq_scale,
                log2_theta_scale, ext_factor, mscale, corr_dims, sections, n_new, is_neox, is_mrope, is_imrope);
            break;
        case GGML_TYPE_BF16:
            qsa_kpool_update_kernel<nv_bfloat16><<<grid, block, 0, ctx.stream()>>>(
                (const float *) k_raw->data, (const int64_t *) k_idxs->data, (nv_bfloat16 *) k_cache->data,
                (const int32_t *) new_pool_idxs->data, (const int64_t *) new_pool_rep->data,
                (const int32_t *) new_pool_pos->data, (const float *) norm_w->data,
                idx_dim, n_tokens, n_new, kpool, s_kraw, s_cache, eps, n_dims, freq_scale,
                log2_theta_scale, ext_factor, mscale, corr_dims, sections, n_new, is_neox, is_mrope, is_imrope);
            break;
        default:
            GGML_ABORT("unsupported k_cache type");
    }
}
