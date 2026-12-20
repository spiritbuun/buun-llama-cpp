#include "common.cuh"
#include "ssm-conv.cuh"
#include "unary.cuh"

template <bool apply_silu, size_t split_d_inner, size_t d_conv>
static __global__ void ssm_conv_f32(const float * src0_ptr, const float * src1_ptr,
                                    const float * bias_ptr,
                                    const int src0_nb0, const int src0_nb1, const int src0_nb2, const int src1_nb1,
                                    float * dst_ptr, const int dst_nb0, const int dst_nb1, const int dst_nb2,
                                    const int64_t n_t, const int64_t nr) {
    ggml_cuda_pdl_lc();
    const float * GGML_CUDA_RESTRICT src0 = src0_ptr;
    const float * GGML_CUDA_RESTRICT src1 = src1_ptr;
    const float * GGML_CUDA_RESTRICT bias = bias_ptr;
    float       * GGML_CUDA_RESTRICT dst  = dst_ptr;
    GGML_UNUSED(src0_nb0);
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;
    // ragged tail: a tensor-split shard of the channels need not be a multiple of the block
    if ((int64_t) bidy * split_d_inner + tid >= nr) {
        return;
    }

    const float * x_block = (const float *) ((const char *) src0 + bidx * src0_nb2 + bidy * split_d_inner * src0_nb1);
    const float * w_block = (const float *) ((const char *) src1 + bidy * split_d_inner * src1_nb1);
    float *       y_block = (float *) ((char *) dst + bidx * dst_nb2 + bidy * split_d_inner * dst_nb0);

    const int stride_x = src0_nb1 / sizeof(float);
    const int stride_w = src1_nb1 / sizeof(float);
    const int stride_y = dst_nb1 / sizeof(float);

    float x[d_conv] = { 0.0f };
    float w[d_conv] = { 0.0f };

    ggml_cuda_pdl_sync();
#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        w[j] = w_block[tid * stride_w + j];
    }

    float b = bias != nullptr ? bias[bidy * split_d_inner + tid] : 0.0f;

    for (int64_t i = 0; i < n_t; i++) {
        float sumf = 0.0f;

        if (i == 0) {
            for (size_t j = 0; j < d_conv; j++) {
                x[j] = x_block[tid * stride_x + j];
            }
        } else {
            x[(i - 1) % d_conv] = x_block[tid * stride_x + i + d_conv - 1];
        }

#pragma unroll
        for (size_t j = 0; j < d_conv; j++) {
            sumf += x[(i + j) % d_conv] * w[j];
        }
        sumf += b;
        y_block[i * stride_y + tid] = apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;
    }
}

template <bool apply_silu, size_t split_d_inner, size_t d_conv, int64_t split_n_t>
static __global__ void ssm_conv_long_token_f32(const float * __restrict__ src0, const float * __restrict__ src1,
                                               const float * __restrict__ bias,
                                               const int src0_nb0, const int src0_nb1, const int src0_nb2,
                                               const int src1_nb1, float * __restrict__ dst, const int dst_nb0,
                                               const int dst_nb1, const int dst_nb2, const int64_t n_t, const int64_t nr) {
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;
    const int bidz = blockIdx.z;
    // ragged tail (tensor-split shards): inactive threads still join the barrier, but touch nothing
    const bool active = (int64_t) bidy * split_d_inner + tid < nr;

    const float * x_block = (const float *) ((const char *) src0 + bidx * src0_nb2 + bidy * split_d_inner * src0_nb1 +
                                             bidz * split_n_t * src0_nb0);
    const float * w_block = (const float *) ((const char *) src1 + bidy * split_d_inner * src1_nb1);
    float *       y_block =
        (float *) ((char *) dst + bidx * dst_nb2 + bidz * split_n_t * dst_nb1 + bidy * split_d_inner * dst_nb0);

    const int stride_x = src0_nb1 / sizeof(float);
    const int stride_w = src1_nb1 / sizeof(float);
    const int stride_y = dst_nb1 / sizeof(float);

    const int64_t local_n_t = min(split_n_t, n_t - bidz * split_n_t);
    const int     n_cols    = d_conv - 1 + split_n_t;
    const int     valid_cols = (int) (local_n_t + (int64_t) d_conv - 1);

    extern __shared__ float smem[];

    constexpr int load_cols   = d_conv - 1 + split_n_t;
    constexpr int total_elems = split_d_inner * load_cols;
    int row = tid / load_cols;
    int col = tid % load_cols;
#pragma unroll
    for (int idx = 0; idx < total_elems; idx += split_d_inner) {
        if (row < (int)split_d_inner && (int64_t) bidy * split_d_inner + row < nr && col < valid_cols) {
            smem[row * n_cols + col] = x_block[row * stride_x + col];
        }

        col += split_d_inner;
        row += col / load_cols;
        col  = col % load_cols;
        if (idx >= total_elems - tid - split_d_inner) {
            break;
        }
    }
    __syncthreads();
    if (!active) {
        return;
    }

    // Load weights into registers (done once, small)
    float w[d_conv] = { 0.0f };
#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        w[j] = w_block[tid * stride_w + j];
    }

    float b = bias != nullptr ? bias[bidy * split_d_inner + tid] : 0.0f;

    // Compute from shared memory
    for (int64_t i = 0; i < local_n_t; i++) {
        float sumf = 0.0f;
#pragma unroll
        for (size_t j = 0; j < d_conv; j++) {
            sumf += smem[tid * n_cols + i + j] * w[j];
        }
        sumf += b;
        y_block[i * stride_y + tid] = apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;
    }
}

template <bool apply_silu>
static void ssm_conv_f32_cuda(const float * src0, const float * src1, const float * bias, const int src0_nb0, const int src0_nb1,
                              const int src0_nb2, const int src1_nb1, float * dst, const int dst_nb0, const int dst_nb1,
                              const int dst_nb2, const int64_t nc, const int64_t nr, const int64_t n_t,
                              const int64_t n_s, cudaStream_t stream) {
    constexpr int short_threads = 128;
    // nr need not be a multiple of the block: a tensor-split shard of the conv channels can be
    // ragged; both kernels bounds-check their channel.

    auto launch_kernel = [&](auto NC) {
        constexpr int kNC = decltype(NC)::value;
        if (n_t <= 32) {
            const dim3 blocks(n_s, (nr + short_threads - 1) / short_threads, 1);
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks, short_threads, 0, stream);
            ggml_cuda_kernel_launch(ssm_conv_f32<apply_silu, short_threads, kNC>, launch_params, src0, src1, bias, src0_nb0, src0_nb1,
                                                                        src0_nb2, src1_nb1, dst, dst_nb0, dst_nb1, dst_nb2, n_t, nr);
        } else {
            // Prefill is latency-bound by the long serial token loop at 32
            // tokens per CTA. Match the successful channel-last scheduling
            // shape used by contemporary GDN implementations: 256 channels x
            // 8 tokens. The arithmetic for every output element is unchanged.
            constexpr int long_threads = 256;
            constexpr int64_t split_n_t = 8;
            dim3          blocks(n_s, (nr + long_threads - 1) / long_threads, (n_t + split_n_t - 1) / split_n_t);
            const size_t  smem_size = long_threads * (kNC - 1 + split_n_t) * sizeof(float);
            ssm_conv_long_token_f32<apply_silu, long_threads, kNC, split_n_t><<<blocks, long_threads, smem_size, stream>>>(
                src0, src1, bias, src0_nb0, src0_nb1, src0_nb2, src1_nb1, dst, dst_nb0, dst_nb1, dst_nb2, n_t, nr);
        }
    };

    switch (nc) {
        case 2:  launch_kernel(std::integral_constant<int, 2 >{}); break;
        case 3:  launch_kernel(std::integral_constant<int, 3 >{}); break;
        case 4:  launch_kernel(std::integral_constant<int, 4 >{}); break;
        case 5:  launch_kernel(std::integral_constant<int, 5 >{}); break;
        case 9:  launch_kernel(std::integral_constant<int, 9 >{}); break;
        case 15: launch_kernel(std::integral_constant<int, 15>{}); break;
        default: GGML_ABORT("Only support kernel sizes 2, 3, 4, 5, 9, 15 right now.");
    }
}

// ============================================================================
// Tree-mode SSM Conv: follows parent pointers for convolution window
// ============================================================================

template <bool apply_silu, size_t split_d_inner, size_t d_conv>
static __global__ void ssm_conv_tree_f32(const float * __restrict__ src0,
                                         const float * __restrict__ src1,
                                         const int32_t * __restrict__ parent_ids,
                                         const int src0_nb0, const int src0_nb1, const int src0_nb2,
                                         const int src1_nb1,
                                         float * __restrict__ dst, const int dst_nb0, const int dst_nb1,
                                         const int dst_nb2,
                                         const int64_t n_t, const int64_t nr) {
    GGML_UNUSED(src0_nb0);
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;
    if ((int64_t) bidy * split_d_inner + tid >= nr) {
        return; // ragged tail of a tensor-split channel shard
    }

    const float * x_block = (const float *) ((const char *) src0 + bidx * src0_nb2 + bidy * split_d_inner * src0_nb1);
    const float * w_block = (const float *) ((const char *) src1 + bidy * split_d_inner * src1_nb1);
    float *       y_block = (float *) ((char *) dst + bidx * dst_nb2 + bidy * split_d_inner * dst_nb0);

    const int stride_x = src0_nb1 / sizeof(float);
    const int stride_w = src1_nb1 / sizeof(float);
    const int stride_y = dst_nb1 / sizeof(float);

    // Load weights
    float w[d_conv] = { 0.0f };
#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        w[j] = w_block[tid * stride_w + j];
    }

    for (int64_t i = 0; i < n_t; i++) {
        // Walk parent chain to find conv window ancestors
        // ancestors[d_conv-1] = current token i
        // ancestors[k] = parent of ancestors[k+1], or negative for old state region
        int ancestors[d_conv];
        ancestors[d_conv - 1] = (int)i;
        for (int k = (int)d_conv - 2; k >= 0; k--) {
            int prev = ancestors[k + 1];
            if (prev >= 0) {
                ancestors[k] = parent_ids[prev]; // -1 means initial state
            } else {
                ancestors[k] = prev - 1; // keep going into old state region
            }
        }

        // Compute convolution using ancestor slots
        // Slot mapping: token index p (>=0) maps to column (d_conv-1+p) in conv_input
        //               negative values -1,-2,... map to columns (d_conv-2),(d_conv-3),... (old state)
        float sumf = 0.0f;
#pragma unroll
        for (size_t k = 0; k < d_conv; k++) {
            int slot = (int)(d_conv - 1) + ancestors[k];
            sumf += x_block[tid * stride_x + slot] * w[k];
        }
        y_block[i * stride_y + tid] = apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;
    }
}

template <bool apply_silu>
static void ssm_conv_tree_f32_cuda(const float * src0, const float * src1, const int32_t * parent_ids,
                                   const int src0_nb0, const int src0_nb1, const int src0_nb2,
                                   const int src1_nb1, float * dst, const int dst_nb0, const int dst_nb1,
                                   const int dst_nb2, const int64_t nc, const int64_t nr, const int64_t n_t,
                                   const int64_t n_s, cudaStream_t stream) {
    const int threads = 128;
    const dim3 blocks(n_s, (nr + threads - 1) / threads, 1);

    auto launch_kernel = [&](auto NC) {
        constexpr int kNC = decltype(NC)::value;
        ssm_conv_tree_f32<apply_silu, threads, kNC><<<blocks, threads, 0, stream>>>(
            src0, src1, parent_ids, src0_nb0, src0_nb1, src0_nb2, src1_nb1,
            dst, dst_nb0, dst_nb1, dst_nb2, n_t, nr);
    };

    switch (nc) {
        case 3: launch_kernel(std::integral_constant<int, 3>{}); break;
        case 4: launch_kernel(std::integral_constant<int, 4>{}); break;
        case 9: launch_kernel(std::integral_constant<int, 9>{}); break;
        default: GGML_ABORT("Only support kernel sizes 3, 4, 9 right now.");
    }
}

void ggml_cuda_op_ssm_conv_tree(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const struct ggml_tensor * src0 = dst->src[0];  // conv_input
    const struct ggml_tensor * src1 = dst->src[1];  // conv1d.weight
    const struct ggml_tensor * src2 = dst->src[2];  // parent_ids

    const int64_t nc  = src1->ne[0];                // d_conv
    const int64_t nr  = src0->ne[1];                // d_inner
    const int64_t n_t = dst->ne[1];                 // tokens per sequence
    const int64_t n_s = dst->ne[2];                 // number of sequences

    GGML_ASSERT(dst->ne[0] == nr);
    GGML_ASSERT(src0->nb[0] == sizeof(float));
    GGML_ASSERT(src1->nb[0] == sizeof(float));
    GGML_ASSERT(src0->nb[1] == src0->ne[0] * sizeof(float));
    GGML_ASSERT(src2->type == GGML_TYPE_I32);

    const float *   src0_d = (const float *)   src0->data;
    const float *   src1_d = (const float *)   src1->data;
    const int32_t * pids_d = (const int32_t *) src2->data;
    float *         dst_d  = (float *) dst->data;
    cudaStream_t    stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    // Tree conv always fuses silu (same as normal decode path)
    ssm_conv_tree_f32_cuda<true>(src0_d, src1_d, pids_d,
        src0->nb[0], src0->nb[1], src0->nb[2], src1->nb[1],
        dst_d, dst->nb[0], dst->nb[1], dst->nb[2], nc, nr, n_t, n_s, stream);
}

void ggml_cuda_op_ssm_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * bias_add_node, ggml_tensor * silu_dst) {
    const struct ggml_tensor * src0 = dst->src[0];  // conv_x
    const struct ggml_tensor * src1 = dst->src[1];  // conv1d.weight
    const bool fuse_bias = bias_add_node != nullptr;
    const bool fuse_silu = silu_dst != nullptr;

    // bias always comes with silu.
    GGML_ASSERT(!fuse_bias || fuse_silu);

    // The bias (when fused) is the non-conv operand of the ADD node.
    const struct ggml_tensor * bias = fuse_bias ? (bias_add_node->src[0] == dst ? bias_add_node->src[1] : bias_add_node->src[0]) : nullptr;

    // When fusing, write to silu_dst (the node downstream references).
    const struct ggml_tensor * out = fuse_silu ? silu_dst : dst;

    const int64_t nc  = src1->ne[0];                // d_conv
    const int64_t nr  = src0->ne[1];                // d_inner
    const int64_t n_t = out->ne[1];                 // tokens per sequence
    const int64_t n_s = out->ne[2];                 // number of sequences in the batch

    GGML_ASSERT(out->ne[0] == nr);
    GGML_ASSERT(src0->nb[0] == sizeof(float));
    GGML_ASSERT(src1->nb[0] == sizeof(float));
    GGML_ASSERT(src0->nb[1] == src0->ne[0] * sizeof(float));

    const float * src0_d = (const float *) src0->data;
    const float * src1_d = (const float *) src1->data;
    const float * bias_d = fuse_bias ? (const float *) bias->data : nullptr;
    float *       dst_d  = (float *) out->data;
    cudaStream_t  stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(out->type == GGML_TYPE_F32);
    if (fuse_bias) {
        GGML_ASSERT(bias->type == GGML_TYPE_F32);
        GGML_ASSERT(ggml_is_contiguous(bias));
        GGML_ASSERT(ggml_nelements(bias) == nr);
    }

    if (fuse_silu) {
        ssm_conv_f32_cuda<true>(src0_d, src1_d, bias_d, src0->nb[0], src0->nb[1], src0->nb[2], src1->nb[1], dst_d, out->nb[0], out->nb[1],
                          out->nb[2], nc, nr, n_t, n_s, stream);
    } else {
        ssm_conv_f32_cuda<false>(src0_d, src1_d, bias_d, src0->nb[0], src0->nb[1], src0->nb[2], src1->nb[1], dst_d, out->nb[0], out->nb[1],
                          out->nb[2], nc, nr, n_t, n_s, stream);
    }
}

// Specialized register/SMEM-backed depthwise conv_state_concat for Qwen3.5/Qwen4 GDN (n_prefix==3, n_t<=16):
// 64 threads/CTA, bank-conflict-free s_win[19][64] (zero local-memory spill from runtime-indexed window[32]),
// pure-register n_t==1 fast path, and vectorized float4 conv weight preload ahead of pdl_sync().
static __global__ __launch_bounds__(64, 8) void conv_state_concat_k4_t16(
        const float * prefix,
        const int32_t * prefix_rows,
        const float * body_ptr,
        const ggml_cuda_conv_state_slots slots,
        int64_t channels,
        int n_t,
        int64_t prefix_seq_stride,
        int64_t body_seq_stride,
        int64_t body_row_stride,
        const float * __restrict__ weight,
        int64_t weight_stride,
        float * silu,
        int64_t silu_seq_stride) {
    const int     tid     = threadIdx.x;
    const int64_t channel = int64_t(blockIdx.x) * 64 + tid;
    const int64_t seq     = blockIdx.y;

    __shared__ float s_win[19][64];

    ggml_cuda_pdl_lc();
    float4 wv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (channel < channels) {
        const float * wp = weight + channel * weight_stride;
        if (weight_stride == 4 && (((uintptr_t) weight & 15) == 0)) {
            wv = *reinterpret_cast<const float4 *>(wp);
        } else {
            wv = make_float4(wp[0], wp[1], wp[2], wp[3]);
        }
    }
    ggml_cuda_pdl_sync();
#if defined(GGML_CUDA_USE_PDL) && __CUDA_ARCH__ >= GGML_CUDA_CC_HOPPER
    asm("" : "+l"(body_ptr));
    asm("" : "+l"(prefix));
#endif
    if (channel >= channels) {
        return;
    }

    const int64_t p_seq      = prefix_rows ? (int64_t) prefix_rows[seq] : seq;
    const float * prefix_row = prefix + p_seq * prefix_seq_stride + channel * 3;
    const float * body_col   = body_ptr + seq * body_seq_stride + channel;

    const float w0 = prefix_row[0];
    const float w1 = prefix_row[1];
    const float w2 = prefix_row[2];

    float * out = silu + seq * silu_seq_stride + channel;
    if (n_t == 1 && slots.n_slots == 1 && slots.slots[0].tail_offset == 1) {
        const float cur = body_col[0];
        float sum = 0.0f;
        sum += w0 * wv.x;
        sum += w1 * wv.y;
        sum += w2 * wv.z;
        sum += cur * wv.w;
        sum += 0.0f;
        out[0] = ggml_cuda_op_silu_single(sum);
        float * state_row = slots.slots[0].data + seq * slots.slots[0].seq_stride + channel * 3;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
        __stcs(&state_row[0], w1);
        __stcs(&state_row[1], w2);
        __stcs(&state_row[2], cur);
#else
        state_row[0] = w1;
        state_row[1] = w2;
        state_row[2] = cur;
#endif
        return;
    }

    s_win[0][tid] = w0;
    s_win[1][tid] = w1;
    s_win[2][tid] = w2;

    float p0 = w0, p1 = w1, p2 = w2;
    if (n_t == 8) {
        float xv[8];
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            xv[t] = body_col[t * body_row_stride];
        }
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const float cur = xv[t];
            s_win[3 + t][tid] = cur;
            float sum = 0.0f;
            sum += p0 * wv.x;
            sum += p1 * wv.y;
            sum += p2 * wv.z;
            sum += cur * wv.w;
            sum += 0.0f;
            out[t * channels] = ggml_cuda_op_silu_single(sum);
            p0 = p1; p1 = p2; p2 = cur;
        }
    } else {
        for (int t = 0; t < n_t; ++t) {
            const float cur = body_col[t * body_row_stride];
            s_win[3 + t][tid] = cur;
            float sum = 0.0f;
            sum += p0 * wv.x;
            sum += p1 * wv.y;
            sum += p2 * wv.z;
            sum += cur * wv.w;
            sum += 0.0f;
            out[t * channels] = ggml_cuda_op_silu_single(sum);
            p0 = p1; p1 = p2; p2 = cur;
        }
    }

    for (int s = 0; s < slots.n_slots; ++s) {
        float * state_row = slots.slots[s].data + seq * slots.slots[s].seq_stride + channel * 3;
        const int off = slots.slots[s].tail_offset;
        const float v0 = s_win[off + 0][tid];
        const float v1 = s_win[off + 1][tid];
        const float v2 = s_win[off + 2][tid];
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
        __stcs(&state_row[0], v0);
        __stcs(&state_row[1], v1);
        __stcs(&state_row[2], v2);
#else
        state_row[0] = v0;
        state_row[1] = v1;
        state_row[2] = v2;
#endif
    }
}

// Decode-width recurrent conv state update: one pass reads the saved prefix
// and the token-major projection, writes their concatenation for SSM_CONV and
// the new saved prefix (the last columns) into the state slot.
static __global__ void conv_state_concat(
        const float * prefix,
        const int32_t * prefix_rows,
        const float * body_ptr,
        float * dst_ptr,
        const ggml_cuda_conv_state_slots slots,
        int64_t channels,
        int n_prefix,
        int n_t,
        int64_t prefix_seq_stride,
        int64_t body_seq_stride,
        int64_t body_row_stride,
        int64_t dst_seq_stride,
        const float * weight_ptr,
        int64_t weight_stride,
        float * silu_ptr,
        int64_t silu_seq_stride) {
    const float * body                      = body_ptr;
    float *       GGML_CUDA_RESTRICT dst    = dst_ptr;
    const float * GGML_CUDA_RESTRICT weight = weight_ptr;
    float *       silu                      = silu_ptr;
    const int64_t channel = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t seq     = blockIdx.y;
    ggml_cuda_pdl_sync();
    ggml_cuda_pdl_lc();
    if (channel >= channels) {
        return;
    }
    const int64_t p_seq      = prefix_rows ? (int64_t) prefix_rows[seq] : seq;
    const float * prefix_row = prefix + p_seq * prefix_seq_stride + channel * n_prefix;
    const float * body_col   = body   + seq * body_seq_stride   + channel;

    // The saved prefix may be read from the very slot it is written back to,
    // so the whole window stays in registers until everything is written.
    float window[32];
    for (int j = 0; j < n_prefix; ++j) {
        window[j] = prefix_row[j];
    }
    for (int t = 0; t < n_t; ++t) {
        window[n_prefix + t] = body_col[t * body_row_stride];
    }
    if (dst != nullptr) {
        float * dst_row = dst + seq * dst_seq_stride + channel * (n_prefix + n_t);
        for (int j = 0; j < n_prefix + n_t; ++j) {
            dst_row[j] = window[j];
        }
    }
    // Write all state slots (primary + speculative rollback checkpoints).
    for (int s = 0; s < slots.n_slots; ++s) {
        float * state_row = slots.slots[s].data + seq * slots.slots[s].seq_stride + channel * n_prefix;
        const int off = slots.slots[s].tail_offset;
        for (int j = 0; j < n_prefix; ++j) {
            state_row[j] = window[off + j];
        }
    }
    if (silu != nullptr) {
        // Same accumulation order as ssm_conv_f32 (bias-free, then SiLU).
        const float * w   = weight + channel * weight_stride;
        float *       out = silu + seq * silu_seq_stride + channel;
        if (n_prefix == 3 && weight_stride == 4 && (((uintptr_t) weight & 15) == 0)) {
            const float4 wv = *reinterpret_cast<const float4 *>(w);
            for (int t = 0; t < n_t; ++t) {
                float sum = 0.0f;
                sum += window[t + 0] * wv.x;
                sum += window[t + 1] * wv.y;
                sum += window[t + 2] * wv.z;
                sum += window[t + 3] * wv.w;
                sum += 0.0f;
                out[t * channels] = ggml_cuda_op_silu_single(sum);
            }
        } else {
            for (int t = 0; t < n_t; ++t) {
                float sum = 0.0f;
                for (int j = 0; j <= n_prefix; ++j) {
                    sum += window[t + j] * w[j];
                }
                sum += 0.0f;
                out[t * channels] = ggml_cuda_op_silu_single(sum);
            }
        }
    }
}

// Wide batches: 32x32 tiles through shared memory so the token-major reads
// and the channel-major writes both coalesce.  The blocks of the first token
// tile also copy the saved prefix and write the new one.
static __global__ void conv_state_concat_tiled(
        const float * __restrict__ prefix,
        const float * __restrict__ body,
        float * __restrict__ dst,
        ggml_cuda_conv_state_slots slots,
        int64_t channels,
        int n_prefix,
        int n_t,
        int64_t prefix_seq_stride,
        int64_t body_seq_stride,
        int64_t body_row_stride,
        int64_t dst_seq_stride) {
    __shared__ float tile[32][33];
    const int seq = blockIdx.z;
    const int c0  = blockIdx.x * 32;
    const int t0  = blockIdx.y * 32;
    const int tx  = threadIdx.x;
    const int ty  = threadIdx.y;
    prefix += seq * prefix_seq_stride;
    body   += seq * body_seq_stride;
    dst    += seq * dst_seq_stride;
    const int64_t row = n_prefix + n_t;

    for (int j = ty; j < 32; j += blockDim.y) {
        const int t = t0 + j;
        const int c = c0 + tx;
        if (t < n_t && c < channels) {
            tile[j][tx] = body[int64_t(t) * body_row_stride + c];
        }
    }
    __syncthreads();
    for (int j = ty; j < 32; j += blockDim.y) {
        const int c = c0 + j;
        const int t = t0 + tx;
        if (t < n_t && c < channels) {
            dst[c * row + n_prefix + t] = tile[tx][j];
        }
    }
    if (blockIdx.y == 0) {
        for (int j = ty; j < 32; j += blockDim.y) {
            const int c = c0 + j;
            if (c < channels && tx < n_prefix) {
                // Read the old prefix before any state slot is written: one slot
                // may alias prefix in place, and each thread owns one (c, tx) element.
                const float old = prefix[c * n_prefix + tx];
                dst[c * row + tx] = old;
                for (int s = 0; s < slots.n_slots; ++s) {
                    const int col = slots.slots[s].tail_offset + tx;
                    const float val = col < n_prefix
                        ? old
                        : body[int64_t(col - n_prefix) * body_row_stride + c];
                    slots.slots[s].data[seq * slots.slots[s].seq_stride + c * n_prefix + tx] = val;
                }
            }
        }
    }
}

// Save the 3-token pre-tile halos and final 3-token state tail (plus any extra
// rollback slot tails) into a disjoint scratch buffer (`node->data`, unused by
// prefill DConv4) so conv_state_silu_prefill can execute safely in-place when
// silu->data == body->data.
static __global__ void conv_state_save_halos(
        const float * __restrict__ body,
        float * __restrict__ halo,
        ggml_cuda_conv_state_slots slots,
        int64_t channels, int n_t, int n_tiles,
        int64_t body_seq_stride, int64_t body_row_stride, int64_t halo_seq_stride) {
    const int seq = blockIdx.z;
    const int tile_idx = blockIdx.y;
    const int h = threadIdx.y;
    const int64_t channel = int64_t(blockIdx.x) * 32 + threadIdx.x;
    if (channel >= channels) {
        return;
    }
    const int t = (tile_idx < n_tiles - 1) ? ((tile_idx + 1) * 32 - 3 + h) : (n_t - 3 + h);
    halo[seq * halo_seq_stride + int64_t(tile_idx * 3 + h) * channels + channel] =
        body[seq * body_seq_stride + int64_t(t) * body_row_stride + channel];
    if (tile_idx == 0 && slots.n_slots > 1) {
        for (int s = 0; s < slots.n_slots; ++s) {
            const int pos = slots.slots[s].tail_offset + h;
            if (pos >= 3) {
                halo[seq * halo_seq_stride + int64_t((n_tiles + s) * 3 + h) * channels + channel] =
                    body[seq * body_seq_stride + int64_t(pos - 3) * body_row_stride + channel];
            }
        }
    }
}

// Prefill DConv4: read the token-major projection directly, retaining the
// three-token halo in shared memory. The matcher proves the concatenation
// has no remaining observer, so only SiLU output and saved state are written.
// All prefix reads finish before state writes, including an in-place prefix.
// When use_halo is true, out may alias body identically: pre-tile halos and
// saved state tails are read from `halo` so each block only reads and
// overwrites its own disjoint [t0, t0 + 32) slice of body/out.
template <bool use_halo>
static __global__ void conv_state_silu_prefill(
        const float * prefix, const float * body, const float * weight,
        const float * halo,
        ggml_cuda_conv_state_slots slots, float * out, int64_t channels, int n_t, int n_tiles,
        int64_t prefix_seq_stride, int64_t body_seq_stride, int64_t body_row_stride,
        int64_t halo_seq_stride, int64_t out_seq_stride) {
    __shared__ float tile[35][32];
    const int seq = blockIdx.z;
    const int64_t channel = int64_t(blockIdx.x) * 32 + threadIdx.x;
    const int t0 = blockIdx.y * 32;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    prefix += seq * prefix_seq_stride;
    body += seq * body_seq_stride;
    if constexpr (use_halo) {
        halo += seq * halo_seq_stride;
    }
    out += seq * out_seq_stride;

    for (int j = ty; j < 35; j += 8) {
        const int t = t0 + j - 3;
        float x = 0.0f;
        if (channel < channels && t < n_t) {
            if (t < 0) {
                x = prefix[channel * 3 + t + 3];
            } else if constexpr (use_halo) {
                x = (j < 3) ? halo[int64_t((blockIdx.y - 1) * 3 + j) * channels + channel]
                            : body[int64_t(t) * body_row_stride + channel];
            } else {
                x = body[int64_t(t) * body_row_stride + channel];
            }
        }
        tile[j][tx] = x;
    }
    __syncthreads();
    if (channel >= channels) {
        return;
    }
    if (t0 == 0 && ty < 3) {
        if constexpr (use_halo) {
            if (slots.n_slots == 1) {
                const int pos = slots.slots[0].tail_offset + ty;
                const float val = pos < 3
                    ? tile[pos][tx]
                    : halo[int64_t((n_tiles - 1) * 3 + ty) * channels + channel];
                slots.slots[0].data[seq * slots.slots[0].seq_stride + channel * 3 + ty] = val;
            } else {
                for (int s = 0; s < slots.n_slots; ++s) {
                    const int pos = slots.slots[s].tail_offset + ty;
                    const float val = pos < 3
                        ? tile[pos][tx]
                        : halo[int64_t((n_tiles + s) * 3 + ty) * channels + channel];
                    slots.slots[s].data[seq * slots.slots[s].seq_stride + channel * 3 + ty] = val;
                }
            }
        } else {
            for (int s = 0; s < slots.n_slots; ++s) {
                const int pos = slots.slots[s].tail_offset + ty;
                const float val = pos < 3
                    ? tile[pos][tx]
                    : body[int64_t(pos - 3) * body_row_stride + channel];
                slots.slots[s].data[seq * slots.slots[s].seq_stride + channel * 3 + ty] = val;
            }
        }
    }
    float w[4];
#pragma unroll
    for (int d = 0; d < 4; ++d) {
        w[d] = weight[channel * 4 + d];
    }
    for (int j = ty; j < 32 && t0 + j < n_t; j += 8) {
        float sum = 0.0f;
#pragma unroll
        for (int d = 0; d < 4; ++d) {
            sum += tile[j + d][tx] * w[d];
        }
        sum += 0.0f;
        out[int64_t(t0 + j) * channels + channel] = ggml_cuda_op_silu_single(sum);
    }
}

void ggml_cuda_op_conv_state_concat(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * prefix,
        const ggml_tensor * body,
        ggml_tensor * dst,
        ggml_tensor * state,
        const ggml_tensor * conv_weight,
        ggml_tensor * silu,
        const ggml_cuda_conv_state_slots * extra_slots,
        bool elide_dst,
        const float * prefix_base,
        const int32_t * prefix_rows,
        int64_t prefix_row_stride) {
    const int64_t n_prefix = prefix->ne[0];
    const int64_t channels = prefix->ne[1];
    const int64_t n_s      = prefix->ne[2];
    const int64_t n_t      = body->ne[0];
    const float * p_ptr    = prefix_rows ? prefix_base : static_cast<const float *>(prefix->data);
    const int64_t p_stride = prefix_rows ? prefix_row_stride : int64_t(prefix->nb[2] / sizeof(float));
    GGML_ASSERT(n_prefix <= 16);
    GGML_ASSERT(silu == nullptr || (conv_weight != nullptr && conv_weight->ne[0] == n_prefix + 1));
    ggml_cuda_conv_state_slots slots{};
    if (extra_slots != nullptr && extra_slots->n_slots > 0) {
        slots = *extra_slots;
    } else {
        slots.n_slots = 1;
        slots.slots[0] = { static_cast<float *>(state->data), int64_t(state->nb[1] / sizeof(float)), int(n_t) };
    }
    if (silu != nullptr && n_t > 16) {
        GGML_ASSERT(prefix_rows == nullptr);
        GGML_ASSERT(slots.n_slots >= 1 && slots.n_slots <= GGML_CUDA_CONV_STATE_MAX_SLOTS);
        GGML_ASSERT(n_prefix == 3 && n_t > 32 && ggml_is_contiguous(conv_weight));
        const int n_tiles = int((n_t + 31) / 32);
        const dim3 blocks((channels + 31) / 32, n_tiles, n_s);
        if (silu->data == body->data) {
            const int64_t halo_rows = int64_t(n_tiles + (slots.n_slots > 1 ? slots.n_slots : 0)) * 3;
            GGML_ASSERT(halo_rows <= n_prefix + n_t);
            const int64_t halo_seq_stride = halo_rows * channels;
            float * halo_buf = static_cast<float *>(dst->data);
            conv_state_save_halos<<<blocks, dim3(32, 3), 0, ctx.stream()>>>(
                static_cast<const float *>(body->data), halo_buf, slots,
                channels, int(n_t), n_tiles,
                body->nb[2] / sizeof(float), body->nb[0] / sizeof(float), halo_seq_stride);
            conv_state_silu_prefill<true><<<blocks, dim3(32, 8), 0, ctx.stream()>>>(
                static_cast<const float *>(prefix->data), static_cast<const float *>(body->data),
                static_cast<const float *>(conv_weight->data), halo_buf,
                slots, static_cast<float *>(silu->data),
                channels, int(n_t), n_tiles,
                prefix->nb[2] / sizeof(float), body->nb[2] / sizeof(float), body->nb[0] / sizeof(float),
                halo_seq_stride, silu->nb[2] / sizeof(float));
        } else {
            conv_state_silu_prefill<false><<<blocks, dim3(32, 8), 0, ctx.stream()>>>(
                static_cast<const float *>(prefix->data), static_cast<const float *>(body->data),
                static_cast<const float *>(conv_weight->data), nullptr,
                slots, static_cast<float *>(silu->data),
                channels, int(n_t), n_tiles,
                prefix->nb[2] / sizeof(float), body->nb[2] / sizeof(float), body->nb[0] / sizeof(float),
                0, silu->nb[2] / sizeof(float));
        }
        return;
    }
    if (n_t <= 16) {
        if (elide_dst && silu != nullptr && n_prefix == 3 && n_t <= 16) {
            const dim3 blocks((channels + 63) / 64, n_s);
            const ggml_cuda_kernel_launch_params params(blocks, dim3(64), 0, ctx.stream());
            ggml_cuda_kernel_launch(conv_state_concat_k4_t16, params,
                p_ptr, prefix_rows, static_cast<const float *>(body->data), slots,
                channels, int(n_t), p_stride,
                body->nb[2] / sizeof(float), body->nb[0] / sizeof(float),
                static_cast<const float *>(conv_weight->data), conv_weight->nb[1] / sizeof(float),
                static_cast<float *>(silu->data), silu->nb[2] / sizeof(float));
            return;
        }
        const dim3 blocks((channels + 255) / 256, n_s);
        const ggml_cuda_kernel_launch_params params(blocks, dim3(256), 0, ctx.stream());
        ggml_cuda_kernel_launch(conv_state_concat, params,
            p_ptr, prefix_rows, static_cast<const float *>(body->data),
            elide_dst ? nullptr : static_cast<float *>(dst->data), slots,
            channels, int(n_prefix), int(n_t),
            p_stride, body->nb[2] / sizeof(float), body->nb[0] / sizeof(float),
            dst->nb[2] / sizeof(float),
            silu != nullptr ? static_cast<const float *>(conv_weight->data) : nullptr,
            silu != nullptr ? conv_weight->nb[1] / sizeof(float) : 0,
            silu != nullptr ? static_cast<float *>(silu->data) : nullptr,
            silu != nullptr ? silu->nb[2] / sizeof(float) : 0);
        return;
    }
    const dim3 blocks((channels + 31) / 32, (n_t + 31) / 32, n_s);
    conv_state_concat_tiled<<<blocks, dim3(32, 8), 0, ctx.stream()>>>(
        static_cast<const float *>(prefix->data), static_cast<const float *>(body->data),
        static_cast<float *>(dst->data), slots,
        channels, int(n_prefix), int(n_t),
        prefix->nb[2] / sizeof(float), body->nb[2] / sizeof(float), body->nb[0] / sizeof(float),
        dst->nb[2] / sizeof(float));
}
