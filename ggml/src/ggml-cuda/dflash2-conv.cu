#include "dflash2-conv.cuh"

template <typename BaseT>
static __device__ __forceinline__ float dflash2_base_to_f32(BaseT value) {
    return (float) value;
}

template <>
__device__ __forceinline__ float dflash2_base_to_f32<nv_bfloat16>(nv_bfloat16 value) {
    return __bfloat162float(value);
}

template <typename BaseT>
static __global__ void dflash2_conv_f32(
        const float * hidden,
        const float * projected,
        const BaseT * base,
        float * dst,
        int64_t n_embd,
        int64_t n_tokens,
        int64_t n_groups,
        int32_t side,
        int32_t group_size,
        int32_t block_size) {
    const int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n_embd*n_tokens) {
        return;
    }
    ggml_cuda_pdl_sync();
    const int64_t token = i / n_embd;
    const int64_t ch    = i - token*n_embd;
    const int64_t group = ch / group_size;
    const int64_t dbase = token*(4*n_groups) + side*2*n_groups + group;
    const int64_t bbase = side*2*n_embd + ch;
    // Match the generic graph's ADD -> MUL -> ADD tensor boundaries exactly.
    // Explicit RN operations prevent compiler contraction from changing selector
    // decisions on proposals whose logits are nearly tied.
    const float c0 = __fadd_rn(dflash2_base_to_f32(base[bbase]), projected[dbase]);
    const float c1 = __fadd_rn(dflash2_base_to_f32(base[bbase + n_embd]), projected[dbase + n_groups]);
    const float prev = token % block_size ? hidden[i - n_embd] : 0.0f;
    dst[i] = __fadd_rn(__fmul_rn(c0, hidden[i]), __fmul_rn(c1, prev));
}

void ggml_cuda_op_dflash2_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * hidden    = dst->src[0];
    const ggml_tensor * projected = dst->src[1];
    const ggml_tensor * base      = dst->src[2];
    const int32_t side       = ggml_get_op_params_i32(dst, 0);
    const int32_t group_size = ggml_get_op_params_i32(dst, 1);
    const int32_t block_size = ggml_get_op_params_i32(dst, 2);
    const int64_t n_embd     = hidden->ne[0];
    const int64_t n_tokens   = hidden->ne[1];
    const int64_t n_groups   = n_embd/group_size;
    const int64_t n          = n_embd*n_tokens;
    const int threads = 256;
    const int blocks  = (int) ((n + threads - 1)/threads);

    const ggml_cuda_kernel_launch_params launch =
        ggml_cuda_kernel_launch_params(blocks, threads, 0, ctx.stream());
    if (base->type == GGML_TYPE_F16) {
        ggml_cuda_kernel_launch(dflash2_conv_f32<half>, launch,
                (const float *) hidden->data, (const float *) projected->data,
                (const half *) base->data, (float *) dst->data,
                n_embd, n_tokens, n_groups, side, group_size, block_size);
    } else if (base->type == GGML_TYPE_BF16) {
        ggml_cuda_kernel_launch(dflash2_conv_f32<nv_bfloat16>, launch,
                (const float *) hidden->data, (const float *) projected->data,
                (const nv_bfloat16 *) base->data, (float *) dst->data,
                n_embd, n_tokens, n_groups, side, group_size, block_size);
    } else {
        GGML_ASSERT(base->type == GGML_TYPE_F32);
        ggml_cuda_kernel_launch(dflash2_conv_f32<float>, launch,
                (const float *) hidden->data, (const float *) projected->data,
                (const float *) base->data, (float *) dst->data,
                n_embd, n_tokens, n_groups, side, group_size, block_size);
    }
}

template <typename BaseT>
static __global__ void dflash2_conv_add_rms_mul_f32(
        const float * __restrict__ hidden,
        const float * __restrict__ projected,
        const BaseT * __restrict__ base,
        const float * residual,
        const float * __restrict__ gamma,
        float * add_dst,
        float * norm_dst,
        int64_t n_embd,
        int64_t n_groups,
        int32_t side,
        int32_t group_size,
        int32_t block_size,
        float eps) {
    const int64_t token = blockIdx.x;
    const int tid  = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    ggml_cuda_pdl_sync();

    const int64_t row_off  = token * n_embd;
    const bool    has_prev = (token % block_size) != 0;
    const float * h_row    = hidden + row_off;
    const float * h_prev   = has_prev ? (hidden + row_off - n_embd) : nullptr;
    const float * p_row    = projected + token * (4 * n_groups) + (int64_t) side * 2 * n_groups;
    const BaseT * b_row    = base + (int64_t) side * 2 * n_embd;
    const float * r_row    = residual + row_off;
    float *       a_row    = add_dst + row_off;
    float *       n_row    = norm_dst + row_off;

    float sq = 0.0f;
    if (n_embd == 2048) {
        const int gshift = ((group_size & (group_size - 1)) == 0) ? (__ffs(group_size) - 1) : -1;
        float y_reg[8];
#pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int ch    = it * 256 + tid;
            const int group = (gshift >= 0) ? (ch >> gshift) : (ch / group_size);
            const float c0   = __fadd_rn(dflash2_base_to_f32(b_row[ch]), p_row[group]);
            const float c1   = __fadd_rn(dflash2_base_to_f32(b_row[ch + 2048]), p_row[group + n_groups]);
            const float prev = has_prev ? h_prev[ch] : 0.0f;
            const float cv   = __fadd_rn(__fmul_rn(c0, h_row[ch]), __fmul_rn(c1, prev));
            const float y    = cv + r_row[ch];
            a_row[ch]        = y;
            y_reg[it]        = y;
            sq              += y * y;
        }
        sq = warp_reduce_sum(sq);
        __shared__ float s_sq[8];
        if (lane == 0) { s_sq[warp] = sq; }
        __syncthreads();
        if (warp == 0) {
            float v = (lane < 8) ? s_sq[lane] : 0.0f;
            v = warp_reduce_sum(v);
            if (lane == 0) { s_sq[0] = rsqrtf(v * (1.0f / 2048.0f) + eps); }
        }
        __syncthreads();
        const float scale = s_sq[0];
#pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int ch = it * 256 + tid;
            n_row[ch] = y_reg[it] * scale * gamma[ch];
        }
    } else {
        for (int64_t ch = tid; ch < n_embd; ch += 256) {
            const int64_t group = ch / group_size;
            const float c0   = __fadd_rn(dflash2_base_to_f32(b_row[ch]), p_row[group]);
            const float c1   = __fadd_rn(dflash2_base_to_f32(b_row[ch + n_embd]), p_row[group + n_groups]);
            const float prev = has_prev ? h_prev[ch] : 0.0f;
            const float cv   = __fadd_rn(__fmul_rn(c0, h_row[ch]), __fmul_rn(c1, prev));
            const float y    = cv + r_row[ch];
            a_row[ch]        = y;
            sq              += y * y;
        }
        sq = warp_reduce_sum(sq);
        __shared__ float s_sq[8];
        if (lane == 0) { s_sq[warp] = sq; }
        __syncthreads();
        if (warp == 0) {
            float v = (lane < 8) ? s_sq[lane] : 0.0f;
            v = warp_reduce_sum(v);
            if (lane == 0) { s_sq[0] = rsqrtf(v / (float) n_embd + eps); }
        }
        __syncthreads();
        const float scale = s_sq[0];
        for (int64_t ch = tid; ch < n_embd; ch += 256) {
            n_row[ch] = a_row[ch] * scale * gamma[ch];
        }
    }
}

void ggml_cuda_op_dflash2_conv_add_rms_mul(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * conv,
        const ggml_tensor * residual,
        ggml_tensor * add_dst,
        const ggml_tensor * gamma,
        float eps,
        ggml_tensor * norm_dst) {
    const ggml_tensor * hidden    = conv->src[0];
    const ggml_tensor * projected = conv->src[1];
    const ggml_tensor * base      = conv->src[2];
    const int32_t side       = ggml_get_op_params_i32(conv, 0);
    const int32_t group_size = ggml_get_op_params_i32(conv, 1);
    const int32_t block_size = ggml_get_op_params_i32(conv, 2);
    const int64_t n_embd     = hidden->ne[0];
    const int64_t n_tokens   = hidden->ne[1];
    const int64_t n_groups   = n_embd / group_size;

    const ggml_cuda_kernel_launch_params launch =
        ggml_cuda_kernel_launch_params(dim3((unsigned) n_tokens), dim3(256), 0, ctx.stream());
    if (base->type == GGML_TYPE_F16) {
        ggml_cuda_kernel_launch(dflash2_conv_add_rms_mul_f32<half>, launch,
                (const float *) hidden->data, (const float *) projected->data,
                (const half *) base->data, (const float *) residual->data,
                (const float *) gamma->data, (float *) add_dst->data, (float *) norm_dst->data,
                n_embd, n_groups, side, group_size, block_size, eps);
    } else if (base->type == GGML_TYPE_BF16) {
        ggml_cuda_kernel_launch(dflash2_conv_add_rms_mul_f32<nv_bfloat16>, launch,
                (const float *) hidden->data, (const float *) projected->data,
                (const nv_bfloat16 *) base->data, (const float *) residual->data,
                (const float *) gamma->data, (float *) add_dst->data, (float *) norm_dst->data,
                n_embd, n_groups, side, group_size, block_size, eps);
    } else {
        GGML_ASSERT(base->type == GGML_TYPE_F32);
        ggml_cuda_kernel_launch(dflash2_conv_add_rms_mul_f32<float>, launch,
                (const float *) hidden->data, (const float *) projected->data,
                (const float *) base->data, (const float *) residual->data,
                (const float *) gamma->data, (float *) add_dst->data, (float *) norm_dst->data,
                n_embd, n_groups, side, group_size, block_size, eps);
    }
}

template <typename CodeT>
static __global__ void __launch_bounds__(256)
dflash2_greedy_selector_kernel(
        const float   * __restrict__ logits,
        const float   * __restrict__ precomputed_unary,
        const int32_t * __restrict__ candidates_local,
        const int32_t * __restrict__ draft_vocab,
        const int32_t * __restrict__ anchor_src,
        const float   * __restrict__ projected,
        const CodeT   * __restrict__ succ_tbl,
        const CodeT   * __restrict__ pred_tbl,
        int32_t       * __restrict__ out_path,
        int64_t logits_stride,
        int64_t proj_stride,
        int64_t succ_stride,
        int64_t pred_stride,
        int rank,
        int top_k,
        int n_steps) {
    const int tid  = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float   s_unary[16][64];
    __shared__ int32_t s_cand[16][64];
    __shared__ float   s_ph[512];
    __shared__ float   s_score[64];
    __shared__ int32_t s_out[17];
    __shared__ int32_t s_prev_tok;

    ggml_cuda_pdl_sync();

    if (tid == 0) {
        const int32_t anc = anchor_src[0];
        s_prev_tok = anc;
        s_out[0]   = anc;
    }

    const int total_ck = n_steps * top_k;
    for (int idx = tid; idx < total_ck; idx += 256) {
        const int s   = idx / top_k;
        const int k   = idx - s * top_k;
        const int loc = candidates_local[idx];
        s_unary[s][k] = precomputed_unary ? precomputed_unary[idx] : logits[(int64_t) s * logits_stride + loc];
        s_cand[s][k]  = draft_vocab ? draft_vocab[loc] : loc;
    }
    __syncthreads();

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    // Prefetch all candidate succ_tbl rows (and prev-step pred_tbl rows) into L2 in parallel
    // across all 256 threads before the sequential step loop starts (hides 7x serial DRAM stalls!).
    {
        const size_t row_bytes = (size_t) rank * sizeof(CodeT);
        const int n_lines = (int) ((row_bytes + 127) >> 7);
        const int total_lines = total_ck * n_lines;
        for (int li = tid; li < total_lines; li += 256) {
            const int idx  = li / n_lines;
            const int line = li - idx * n_lines;
            const int s    = idx / top_k;
            const int k    = idx - s * top_k;
            const int32_t cid = s_cand[s][k];
            const char * ps = reinterpret_cast<const char *>(succ_tbl + (int64_t) cid * succ_stride) + line * 128;
            asm volatile("prefetch.global.L2 [%0];" :: "l"(ps));
            if (s + 1 < n_steps) {
                const char * pp = reinterpret_cast<const char *>(pred_tbl + (int64_t) cid * pred_stride) + line * 128;
                asm volatile("prefetch.global.L2 [%0];" :: "l"(pp));
            }
        }
    }
#endif

    for (int step = 0; step < n_steps; ++step) {
        const int32_t prev_tok = s_prev_tok;
        const CodeT * pred_row = pred_tbl  + (int64_t) prev_tok * pred_stride;
        const float * proj_row = projected + (int64_t) step * proj_stride;

        for (int r = tid; r < rank; r += 256) {
            s_ph[r] = dflash2_base_to_f32(pred_row[r]) * proj_row[r];
        }
        __syncthreads();

        for (int k = warp; k < top_k; k += 8) {
            const int32_t cid = s_cand[step][k];
            const CodeT * succ_row = succ_tbl + (int64_t) cid * succ_stride;
            float acc = 0.0f;
            if constexpr (std::is_same_v<CodeT, nv_bfloat16>) {
                if (rank == 256 && (((uintptr_t) succ_row & 15U) == 0U)) {
                    const uint4 v = reinterpret_cast<const uint4 *>(succ_row)[lane];
                    const float4 p0 = reinterpret_cast<const float4 *>(s_ph)[lane * 2 + 0];
                    const float4 p1 = reinterpret_cast<const float4 *>(s_ph)[lane * 2 + 1];
                    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162 *>(&v.x));
                    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162 *>(&v.y));
                    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162 *>(&v.z));
                    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162 *>(&v.w));
                    acc = f0.x * p0.x + f0.y * p0.y + f1.x * p0.z + f1.y * p0.w +
                          f2.x * p1.x + f2.y * p1.y + f3.x * p1.z + f3.y * p1.w;
                } else {
                    for (int r = lane; r < rank; r += 32) {
                        acc += dflash2_base_to_f32(succ_row[r]) * s_ph[r];
                    }
                }
            } else if constexpr (std::is_same_v<CodeT, half>) {
                if (rank == 256 && (((uintptr_t) succ_row & 15U) == 0U)) {
                    const uint4 v = reinterpret_cast<const uint4 *>(succ_row)[lane];
                    const float4 p0 = reinterpret_cast<const float4 *>(s_ph)[lane * 2 + 0];
                    const float4 p1 = reinterpret_cast<const float4 *>(s_ph)[lane * 2 + 1];
                    const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&v.x));
                    const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&v.y));
                    const float2 f2 = __half22float2(*reinterpret_cast<const __half2 *>(&v.z));
                    const float2 f3 = __half22float2(*reinterpret_cast<const __half2 *>(&v.w));
                    acc = f0.x * p0.x + f0.y * p0.y + f1.x * p0.z + f1.y * p0.w +
                          f2.x * p1.x + f2.y * p1.y + f3.x * p1.z + f3.y * p1.w;
                } else {
                    for (int r = lane; r < rank; r += 32) {
                        acc += dflash2_base_to_f32(succ_row[r]) * s_ph[r];
                    }
                }
            } else {
                for (int r = lane; r < rank; r += 32) {
                    acc += dflash2_base_to_f32(succ_row[r]) * s_ph[r];
                }
            }
            acc = warp_reduce_sum(acc);
            if (lane == 0) {
                s_score[k] = acc + s_unary[step][k];
            }
        }
        __syncthreads();

        if (tid == 0) {
            int   best_k = 0;
            float best_v = s_score[0];
            for (int k = 1; k < top_k; ++k) {
                const float v = s_score[k];
                if (v > best_v) {
                    best_v = v;
                    best_k = k;
                }
            }
            const int32_t chosen = s_cand[step][best_k];
            s_prev_tok           = chosen;
            s_out[step + 1]      = chosen;
        }
        __syncthreads();
    }

    // Write out_path ONLY after all global reads are complete (safe even if gallocr aliased
    // out_path with an earlier temporary such as logits/candidates_local/projected).
    if (tid <= n_steps) {
        out_path[tid] = s_out[tid];
    }
}

void ggml_cuda_op_dflash2_greedy_selector(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * scalar_logits,
        const ggml_tensor * candidates_local,
        const ggml_tensor * draft_vocab,
        const int32_t * anchor_ptr,
        const ggml_tensor * projected,
        const ggml_tensor * succ_tbl,
        const ggml_tensor * pred_tbl,
        ggml_tensor * all_paths,
        const ggml_tensor * precomputed_unary) {
    const float * logits_ptr      = scalar_logits ? (const float *) scalar_logits->data : nullptr;
    const float * unary_ptr       = precomputed_unary ? (const float *) precomputed_unary->data : nullptr;
    const int64_t logits_stride   = scalar_logits ? (scalar_logits->nb[2] / sizeof(float)) : 0;
    const int64_t proj_stride     = projected->nb[1] / sizeof(float);
    const int64_t succ_stride     = succ_tbl->nb[1] / ggml_type_size(succ_tbl->type);
    const int64_t pred_stride     = pred_tbl->nb[1] / ggml_type_size(pred_tbl->type);
    const int rank    = (int) succ_tbl->ne[0];
    const int top_k   = (int) candidates_local->ne[0];
    const int n_steps = (int) candidates_local->ne[1];

    const ggml_cuda_kernel_launch_params launch(dim3(1), dim3(256), 0, ctx.stream());
    if (succ_tbl->type == GGML_TYPE_F16) {
        ggml_cuda_kernel_launch(dflash2_greedy_selector_kernel<half>, launch,
                logits_ptr, unary_ptr, (const int32_t *) candidates_local->data,
                draft_vocab ? (const int32_t *) draft_vocab->data : nullptr,
                anchor_ptr, (const float *) projected->data,
                (const half *) succ_tbl->data, (const half *) pred_tbl->data,
                (int32_t *) all_paths->data,
                logits_stride, proj_stride, succ_stride, pred_stride, rank, top_k, n_steps);
    } else if (succ_tbl->type == GGML_TYPE_BF16) {
        ggml_cuda_kernel_launch(dflash2_greedy_selector_kernel<nv_bfloat16>, launch,
                logits_ptr, unary_ptr, (const int32_t *) candidates_local->data,
                draft_vocab ? (const int32_t *) draft_vocab->data : nullptr,
                anchor_ptr, (const float *) projected->data,
                (const nv_bfloat16 *) succ_tbl->data, (const nv_bfloat16 *) pred_tbl->data,
                (int32_t *) all_paths->data,
                logits_stride, proj_stride, succ_stride, pred_stride, rank, top_k, n_steps);
    } else {
        GGML_ASSERT(succ_tbl->type == GGML_TYPE_F32);
        ggml_cuda_kernel_launch(dflash2_greedy_selector_kernel<float>, launch,
                logits_ptr, unary_ptr, (const int32_t *) candidates_local->data,
                draft_vocab ? (const int32_t *) draft_vocab->data : nullptr,
                anchor_ptr, (const float *) projected->data,
                (const float *) succ_tbl->data, (const float *) pred_tbl->data,
                (int32_t *) all_paths->data,
                logits_stride, proj_stride, succ_stride, pred_stride, rank, top_k, n_steps);
    }
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
namespace {

constexpr int DF2_ATTN_D         = 128;
constexpr int DF2_ATTN_GQA       = 8;
constexpr int DF2_ATTN_TILE_K    = 16;
constexpr int DF2_ATTN_KV_STRIDE = 136; // +8 halfs padding for 16B alignment & zero bank conflicts
constexpr int DF2_ATTN_P_STRIDE  = 24;
constexpr int DF2_ATTN_WS_STRIDE = DF2_ATTN_D + 2; // [o[0..127], m, l]
constexpr float DF2_ATTN_LOG2E   = 1.4426950408889634f;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
static __device__ __forceinline__ uint32_t df2_smem_u32(const void * ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

static __device__ __forceinline__ void df2_ldmatrix_x4(uint32_t & r0, uint32_t & r1, uint32_t & r2, uint32_t & r3, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

static __device__ __forceinline__ void df2_ldmatrix_x4_trans(uint32_t & r0, uint32_t & r1, uint32_t & r2, uint32_t & r3, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

static __device__ __forceinline__ void df2_mma_m16n8k16_f16(
        float & c0, float & c1, float & c2, float & c3,
        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

// Shared-KV 8-warp Tensor-Core MMA Attention for DFlash2 (D=128, GQA=8, F16 K/V, 1..8 live queries).
// All 8 warps (= up to 8 live noise tokens) share the exact same s_k[16][136] and s_v[16][136]
// tiles loaded once per CTA (8x less KV cache bandwidth than per-query flash attention!),
// with register-only online softmax (3 XOR shuffles, zero softmax SMEM/barriers) and empty-chunk skip.
static __global__ __launch_bounds__(256, 2) void dflash2_attn_f16_mma_kernel(
        const float * __restrict__ Q_ptr,
        const half  * __restrict__ K_ptr,
        const half  * __restrict__ V_ptr,
        const half  * __restrict__ mask_ptr,
        float       * __restrict__ dst_ptr,
        float       * __restrict__ ws_ptr,
        const int q_start,
        const int n_q_live,
        const int n_kv,
        const int n_head_kv,
        const int n_splits,
        const int64_t s_q1,
        const int64_t s_q2,
        const int64_t s_k1,
        const int64_t s_k2,
        const int64_t s_v1,
        const int64_t s_v2,
        const int64_t s_m1,
        const float scale_log2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    const int tid      = (int) threadIdx.x;
    const int warp     = tid >> 5;   // 0..7 (1 warp per live query)
    const int lane     = tid & 31;
    const int g        = lane >> 2;  // 0..7
    const int l        = lane & 3;   // 0..3
    const int split_id = (int) blockIdx.x;
    const int hkv      = (int) blockIdx.y;
    const int n_head_q = n_head_kv * DF2_ATTN_GQA;
    const int qh_base  = hkv * DF2_ATTN_GQA;

    const int n_chunks  = (n_kv + DF2_ATTN_TILE_K - 1) / DF2_ATTN_TILE_K;
    const bool active_q = (warp < n_q_live);
    const int  t_abs    = q_start + warp;

    // Strided chunk partition across splits so short KV prefixes spread across all SMs
    // instead of serializing on split 0, with an early empty-split exit before Q load.
    int first_live_chunk = n_chunks;
    for (int chunk = split_id; chunk < n_chunks; chunk += n_splits) {
        const int k0 = chunk * DF2_ATTN_TILE_K;
        bool my_mask_live = false;
        if (tid < n_q_live * DF2_ATTN_TILE_K) {
            const int qi    = tid >> 4;
            const int ki    = tid & 15;
            const int k_abs = k0 + ki;
            if (k_abs < n_kv) {
                const uint16_t mb = *reinterpret_cast<const uint16_t *>(mask_ptr + (int64_t) (q_start + qi) * s_m1 + k_abs);
                my_mask_live = ((mb & 0x7FFFU) < 0x7C00U);
            }
        }
        if (__syncthreads_or(my_mask_live)) {
            first_live_chunk = chunk;
            break;
        }
    }

    if (first_live_chunk >= n_chunks) {
        if (n_splits > 1 && active_q && g == 0) {
            for (int pair = 0; pair < 2; ++pair) {
                const int qh = qh_base + 2 * l + pair;
                float * out = ws_ptr + (((int64_t) warp * n_head_q + qh) * n_splits + split_id) * DF2_ATTN_WS_STRIDE;
                out[DF2_ATTN_D + 0] = -INFINITY;
                out[DF2_ATTN_D + 1] = 0.0f;
            }
        }
        return;
    }

    // Preload Q[t_abs, qh_base + g, 0..127] into 16 B-operand registers (zero SMEM for Q!).
    uint32_t qb[16];
    if (active_q) {
        const float * q_row = Q_ptr + (int64_t) (qh_base + g) * s_q2 + (int64_t) t_abs * s_q1;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int d0 = ks * 16 + 2 * l;
            const __half2 h0 = __floats2half2_rn(q_row[d0],     q_row[d0 + 1]);
            const __half2 h1 = __floats2half2_rn(q_row[d0 + 8], q_row[d0 + 9]);
            qb[2 * ks + 0] = *reinterpret_cast<const uint32_t *>(&h0);
            qb[2 * ks + 1] = *reinterpret_cast<const uint32_t *>(&h1);
        }
    } else {
#pragma unroll
        for (int i = 0; i < 16; ++i) { qb[i] = 0U; }
    }

    float o[8][4];
#pragma unroll
    for (int db = 0; db < 8; ++db) {
        o[db][0] = 0.0f; o[db][1] = 0.0f; o[db][2] = 0.0f; o[db][3] = 0.0f;
    }
    float m_e = -INFINITY, l_e = 0.0f;
    float m_o = -INFINITY, l_o = 0.0f;

    __shared__ alignas(16) __half s_k[DF2_ATTN_TILE_K][DF2_ATTN_KV_STRIDE];
    __shared__ alignas(16) __half s_v[DF2_ATTN_TILE_K][DF2_ATTN_KV_STRIDE];
    __shared__ alignas(16) __half s_p[8][DF2_ATTN_GQA][DF2_ATTN_P_STRIDE];

    const half * K_h = K_ptr + (int64_t) hkv * s_k2;
    const half * V_h = V_ptr + (int64_t) hkv * s_v2;
    const half * mask_my = active_q ? (mask_ptr + (int64_t) t_abs * s_m1) : nullptr;
    const int load_ki = tid >> 4;        // 0..15
    const int load_d  = (tid & 15) * 8;  // 0, 8, ..., 120

    const int k_ld_row = lane & 15;
    const int k_ld_sub = (lane >> 4) * 8;
    const int v_ld_ki  = ((lane >> 4) * 8) + (lane & 7);
    const int v_ld_sub = ((lane >> 3) & 1) * 8;

    for (int chunk = first_live_chunk; chunk < n_chunks; chunk += n_splits) {
        const int k0 = chunk * DF2_ATTN_TILE_K;

        if (chunk > first_live_chunk) {
            // Fast empty-chunk skip across all live queries (128 mask halfs <= 256 threads).
            bool my_mask_live = false;
            if (tid < n_q_live * DF2_ATTN_TILE_K) {
                const int qi = tid >> 4;
                const int ki = tid & 15;
                const int k_abs = k0 + ki;
                if (k_abs < n_kv) {
                    const uint16_t mb = *reinterpret_cast<const uint16_t *>(mask_ptr + (int64_t) (q_start + qi) * s_m1 + k_abs);
                    my_mask_live = ((mb & 0x7FFFU) < 0x7C00U); // finite F16 (not +/-inf or NaN)
                }
            }
            if (!__syncthreads_or(my_mask_live)) {
                continue;
            }
        }

        const int k_abs = k0 + load_ki;
        if (k_abs < n_kv) {
            *reinterpret_cast<uint4 *>(&s_k[load_ki][load_d]) =
                *reinterpret_cast<const uint4 *>(K_h + (int64_t) k_abs * s_k1 + load_d);
            *reinterpret_cast<uint4 *>(&s_v[load_ki][load_d]) =
                *reinterpret_cast<const uint4 *>(V_h + (int64_t) k_abs * s_v1 + load_d);
        } else {
            *reinterpret_cast<uint4 *>(&s_k[load_ki][load_d]) = make_uint4(0U, 0U, 0U, 0U);
            *reinterpret_cast<uint4 *>(&s_v[load_ki][load_d]) = make_uint4(0U, 0U, 0U, 0U);
        }
        __syncthreads();

        if (active_q) {
            float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t a0, a1, a2, a3;
                df2_ldmatrix_x4(a0, a1, a2, a3, df2_smem_u32(&s_k[k_ld_row][ks * 16 + k_ld_sub]));
                df2_mma_m16n8k16_f16(c0, c1, c2, c3, a0, a1, a2, a3, qb[2 * ks + 0], qb[2 * ks + 1]);
            }

            const int k_lo = k0 + g;
            const int k_hi = k0 + g + 8;
            const float m_lo = (k_lo < n_kv) ? __half2float(mask_my[k_lo]) : -INFINITY;
            const float m_hi = (k_hi < n_kv) ? __half2float(mask_my[k_hi]) : -INFINITY;
            const bool  v_lo = isfinite(m_lo);
            const bool  v_hi = isfinite(m_hi);
            const float s0 = v_lo ? (c0 * scale_log2 + m_lo * DF2_ATTN_LOG2E) : -INFINITY;
            const float s1 = v_lo ? (c1 * scale_log2 + m_lo * DF2_ATTN_LOG2E) : -INFINITY;
            const float s2 = v_hi ? (c2 * scale_log2 + m_hi * DF2_ATTN_LOG2E) : -INFINITY;
            const float s3 = v_hi ? (c3 * scale_log2 + m_hi * DF2_ATTN_LOG2E) : -INFINITY;

            // Warp-local online softmax across g = 0..7 (fixed l): 3 XOR shuffles, zero SMEM/barriers!
            float mb_e = fmaxf(s0, s2);
            float mb_o = fmaxf(s1, s3);
            mb_e = fmaxf(mb_e, __shfl_xor_sync(0xffffffffU, mb_e, 4));
            mb_e = fmaxf(mb_e, __shfl_xor_sync(0xffffffffU, mb_e, 8));
            mb_e = fmaxf(mb_e, __shfl_xor_sync(0xffffffffU, mb_e, 16));
            mb_o = fmaxf(mb_o, __shfl_xor_sync(0xffffffffU, mb_o, 4));
            mb_o = fmaxf(mb_o, __shfl_xor_sync(0xffffffffU, mb_o, 8));
            mb_o = fmaxf(mb_o, __shfl_xor_sync(0xffffffffU, mb_o, 16));

            float alpha_e = 1.0f, p0 = 0.0f, p2 = 0.0f;
            if (mb_e > -1e20f) {
                const float mn_e = fmaxf(m_e, mb_e);
                alpha_e = (m_e > -1e20f) ? exp2f(m_e - mn_e) : 0.0f;
                p0 = (s0 > -1e20f) ? exp2f(s0 - mn_e) : 0.0f;
                p2 = (s2 > -1e20f) ? exp2f(s2 - mn_e) : 0.0f;
                float lb_e = p0 + p2;
                lb_e += __shfl_xor_sync(0xffffffffU, lb_e, 4);
                lb_e += __shfl_xor_sync(0xffffffffU, lb_e, 8);
                lb_e += __shfl_xor_sync(0xffffffffU, lb_e, 16);
                l_e = l_e * alpha_e + lb_e;
                m_e = mn_e;
            }
            float alpha_o = 1.0f, p1 = 0.0f, p3 = 0.0f;
            if (mb_o > -1e20f) {
                const float mn_o = fmaxf(m_o, mb_o);
                alpha_o = (m_o > -1e20f) ? exp2f(m_o - mn_o) : 0.0f;
                p1 = (s1 > -1e20f) ? exp2f(s1 - mn_o) : 0.0f;
                p3 = (s3 > -1e20f) ? exp2f(s3 - mn_o) : 0.0f;
                float lb_o = p1 + p3;
                lb_o += __shfl_xor_sync(0xffffffffU, lb_o, 4);
                lb_o += __shfl_xor_sync(0xffffffffU, lb_o, 8);
                lb_o += __shfl_xor_sync(0xffffffffU, lb_o, 16);
                l_o = l_o * alpha_o + lb_o;
                m_o = mn_o;
            }

            s_p[warp][2 * l + 0][g]     = __float2half_rn(p0);
            s_p[warp][2 * l + 0][g + 8] = __float2half_rn(p2);
            s_p[warp][2 * l + 1][g]     = __float2half_rn(p1);
            s_p[warp][2 * l + 1][g + 8] = __float2half_rn(p3);
            __syncwarp();

            const uint32_t pb0 = *reinterpret_cast<const uint32_t *>(&s_p[warp][g][2 * l]);
            const uint32_t pb1 = *reinterpret_cast<const uint32_t *>(&s_p[warp][g][8 + 2 * l]);

#pragma unroll
            for (int db = 0; db < 8; ++db) {
                o[db][0] *= alpha_e;
                o[db][2] *= alpha_e;
                o[db][1] *= alpha_o;
                o[db][3] *= alpha_o;
                uint32_t a0, a1, a2, a3;
                df2_ldmatrix_x4_trans(a0, a1, a2, a3, df2_smem_u32(&s_v[v_ld_ki][db * 16 + v_ld_sub]));
                df2_mma_m16n8k16_f16(o[db][0], o[db][1], o[db][2], o[db][3], a0, a1, a2, a3, pb0, pb1);
            }
        }
        __syncthreads();
    }

    if (!active_q) {
        return;
    }

    const int qh_e = qh_base + 2 * l + 0;
    const int qh_o = qh_base + 2 * l + 1;
    if (n_splits == 1) {
        const float inv_e = (l_e > 0.0f) ? (1.0f / l_e) : 0.0f;
        const float inv_o = (l_o > 0.0f) ? (1.0f / l_o) : 0.0f;
        float * out_e = dst_ptr + ((int64_t) t_abs * n_head_q + qh_e) * DF2_ATTN_D;
        float * out_o = dst_ptr + ((int64_t) t_abs * n_head_q + qh_o) * DF2_ATTN_D;
#pragma unroll
        for (int db = 0; db < 8; ++db) {
            out_e[db * 16 + g]     = o[db][0] * inv_e;
            out_e[db * 16 + g + 8] = o[db][2] * inv_e;
            out_o[db * 16 + g]     = o[db][1] * inv_o;
            out_o[db * 16 + g + 8] = o[db][3] * inv_o;
        }
        return;
    }

    float * ws_e = ws_ptr + (((int64_t) warp * n_head_q + qh_e) * n_splits + split_id) * DF2_ATTN_WS_STRIDE;
    float * ws_o = ws_ptr + (((int64_t) warp * n_head_q + qh_o) * n_splits + split_id) * DF2_ATTN_WS_STRIDE;
    if (g == 0) {
        ws_e[DF2_ATTN_D + 0] = m_e;
        ws_e[DF2_ATTN_D + 1] = l_e;
        ws_o[DF2_ATTN_D + 0] = m_o;
        ws_o[DF2_ATTN_D + 1] = l_o;
    }
    if (l_e > 0.0f) {
#pragma unroll
        for (int db = 0; db < 8; ++db) {
            ws_e[db * 16 + g]     = o[db][0];
            ws_e[db * 16 + g + 8] = o[db][2];
        }
    }
    if (l_o > 0.0f) {
#pragma unroll
        for (int db = 0; db < 8; ++db) {
            ws_o[db * 16 + g]     = o[db][1];
            ws_o[db * 16 + g + 8] = o[db][3];
        }
    }
#else
    GGML_UNUSED_VARS(Q_ptr, K_ptr, V_ptr, mask_ptr, dst_ptr, ws_ptr,
        q_start, n_q_live, n_kv, n_head_kv, n_splits, s_q1, s_q2, s_k1, s_k2, s_v1, s_v2, s_m1, scale_log2);
    NO_DEVICE_CODE;
#endif
}

static __global__ __launch_bounds__(128) void dflash2_attn_f16_merge_kernel(
        const float * __restrict__ ws_ptr,
        float       * __restrict__ dst_ptr,
        const int q_start,
        const int n_head_q,
        const int n_splits) {
    const int blk   = (int) blockIdx.x;
    const int q_idx = blk / n_head_q;
    const int hq    = blk - q_idx * n_head_q;
    const int d     = (int) threadIdx.x; // 0..127

    const float * ws_base = ws_ptr + ((int64_t) q_idx * n_head_q + hq) * n_splits * DF2_ATTN_WS_STRIDE;
    __shared__ float s_m[32];
    __shared__ float s_l[32];
    __shared__ float s_mg;
    if (d < n_splits) {
        s_m[d] = ws_base[(int64_t) d * DF2_ATTN_WS_STRIDE + DF2_ATTN_D + 0];
        s_l[d] = ws_base[(int64_t) d * DF2_ATTN_WS_STRIDE + DF2_ATTN_D + 1];
    }
    __syncthreads();
    if (d == 0) {
        float mg = -INFINITY;
        for (int sp = 0; sp < n_splits; ++sp) {
            mg = fmaxf(mg, s_m[sp]);
        }
        s_mg = mg;
    }
    __syncthreads();
    const float m_glob = s_mg;
    float out_v = 0.0f;
    float l_glob = 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
        const float ls = s_l[sp];
        if (ls > 0.0f) {
            const float w = exp2f(s_m[sp] - m_glob);
            l_glob += ls * w;
            out_v = fmaf(ws_base[(int64_t) sp * DF2_ATTN_WS_STRIDE + d], w, out_v);
        }
    }
    const float inv_l = (l_glob > 0.0f) ? (1.0f / l_glob) : 0.0f;
    dst_ptr[((int64_t) (q_start + q_idx) * n_head_q + hq) * DF2_ATTN_D + d] = out_v * inv_l;
}

} // namespace
#endif // !GGML_USE_HIP && !GGML_USE_MUSA

bool ggml_cuda_op_dflash2_attn_f16(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * dst,
        int q_start,
        int n_q_live) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (cc < GGML_CUDA_CC_AMPERE || cc >= 890) {
        return false;
    }
    static const bool enabled = [] {
        const char * e = getenv("GGML_CUDA_DFLASH2_ATTN");
        return e == nullptr || std::atoi(e) != 0;
    }();
    if (!enabled) {
        return false;
    }

    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * V     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];
    if (!Q || !K || !V || !mask || sinks != nullptr) {
        return false;
    }
    if (Q->type != GGML_TYPE_F32 || K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16 ||
            mask->type != GGML_TYPE_F16 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (Q->ne[0] != DF2_ATTN_D || K->ne[0] != DF2_ATTN_D || V->ne[0] != DF2_ATTN_D || dst->ne[0] != DF2_ATTN_D) {
        return false;
    }
    const int64_t n_q       = Q->ne[1];
    const int64_t n_head_q  = Q->ne[2];
    const int64_t n_kv      = K->ne[1];
    const int64_t n_head_kv = K->ne[2];
    if (q_start < 0 || n_q_live < 1 || n_q_live > 8 || q_start + n_q_live > n_q ||
            Q->ne[3] != 1 || K->ne[3] != 1 || V->ne[3] != 1 ||
            V->ne[1] != n_kv || V->ne[2] != n_head_kv ||
            n_head_q != n_head_kv * DF2_ATTN_GQA ||
            mask->ne[0] < n_kv || mask->ne[1] < q_start + n_q_live || mask->ne[2] != 1 || mask->ne[3] != 1 ||
            Q->nb[0] != sizeof(float) || mask->nb[0] != sizeof(half) ||
            K->nb[0] != sizeof(half) || V->nb[0] != sizeof(half) ||
            (((uintptr_t) K->data & 15U) != 0U) || (((uintptr_t) V->data & 15U) != 0U) ||
            ((K->nb[1] & 15U) != 0U) || ((V->nb[1] & 15U) != 0U) ||
            !ggml_is_contiguous(dst) || dst->ne[1] != n_head_q || dst->ne[2] != n_q || dst->ne[3] != 1) {
        return false;
    }

    float scale = 1.0f, max_bias = 0.0f, logit_softcap = 0.0f;
    memcpy(&scale,         (const float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f) {
        return false;
    }

    const int n_chunks = std::max(1, (int) ((n_kv + DF2_ATTN_TILE_K - 1) / DF2_ATTN_TILE_K));
    const int n_splits = std::max(1, std::min(32, std::min(n_chunks, (n_head_kv == 1) ? 32 : 16)));
    ggml_cuda_pool_alloc<float> ws;
    if (n_splits > 1) {
        const size_t ws_elems = (size_t) n_q_live * (size_t) n_head_q * (size_t) n_splits * DF2_ATTN_WS_STRIDE;
        ws.alloc(ctx.pool(), ws_elems);
    }

    const dim3 grid((unsigned) n_splits, (unsigned) n_head_kv, 1);
    dflash2_attn_f16_mma_kernel<<<grid, 256, 0, ctx.stream()>>>(
        (const float *) Q->data,
        (const half *)  K->data,
        (const half *)  V->data,
        (const half *)  mask->data,
        (float *)       dst->data,
        n_splits > 1 ? ws.get() : nullptr,
        q_start, n_q_live, (int) n_kv, (int) n_head_kv, n_splits,
        Q->nb[1] / sizeof(float), Q->nb[2] / sizeof(float),
        K->nb[1] / sizeof(half),  K->nb[2] / sizeof(half),
        V->nb[1] / sizeof(half),  V->nb[2] / sizeof(half),
        mask->nb[1] / sizeof(half),
        scale * DF2_ATTN_LOG2E);
    if (n_splits > 1) {
        dflash2_attn_f16_merge_kernel<<<(unsigned) (n_q_live * n_head_q), 128, 0, ctx.stream()>>>(
            ws.get(), (float *) dst->data, q_start, (int) n_head_q, n_splits);
    }
    return true;
#else
    GGML_UNUSED_VARS(ctx, dst, q_start, n_q_live);
    return false;
#endif
}
