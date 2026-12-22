#include "gated_delta_net.cuh"
#include "gdn-norm.cuh"
#include "gated_delta_net_fla_ptx.cuh"
#include "mmvq.cuh"
#if !defined(GGML_USE_HIP)
#include "gdn-chunk-kernel.cuh"
#endif
#include "ggml-cuda/common.cuh"

#include <atomic>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <shared_mutex>
#include <type_traits>
#include <unordered_map>
#include <vector>

// RDNA3 wants 1 block/SM here: with 2 blocks/SM the compiler is forced under
// ~128 VGPR/lane and spills on this kernel. 1 block/SM raises the per-lane
// VGPR budget to ~256 and eliminates the spill entirely. CUDA keeps 2.
// See llama.cpp issue #20354 (GATED_DELTA_NET HIP underperforms on RDNA3).
// exp2 is a single SFU instruction (ex2.approx) vs expf's multiply + ex2 + range reduction
#define GDN_EXPF(x) exp2f((x) * 1.442695041f)

#if defined(GGML_USE_HIP)
#define GGML_GDN_MIN_BLOCKS_PER_SM 1
#else
#define GGML_GDN_MIN_BLOCKS_PER_SM 2
#endif

template <int S_v, bool KDA, bool keep_rs_t, bool sum_eps_t, bool indexed_state = false, int cols_per_warp = 1, bool fuse_rms_t1 = false>
__global__ void __launch_bounds__((ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v) * 4, GGML_GDN_MIN_BLOCKS_PER_SM)
gated_delta_net_cuda(const float * q,
                                     const float * k,
                                     const float * v,
                                     const float * g,
                                     const float * beta,
                                     const float * curr_state,
                                     float *       dst,
                                     float *       state,
                                     int64_t       H,
                                     int64_t       n_tokens,
                                     int64_t       n_seqs,
                                     int64_t       sq1,
                                     int64_t       sq2,
                                     int64_t       sq3,
                                     int64_t       sv1,
                                     int64_t       sv2,
                                     int64_t       sv3,
                                     int64_t       sb1,
                                     int64_t       sb2,
                                     int64_t       sb3,
                                     const uint3   neqk1_magic,
                                     const uint3   rq3_magic,
                                     float         scale,
                                     int64_t       state_slot_stride,
                                     int           K,
                                     int           snap_stride,
                                     ggml_cuda_gdn_norm l2_norm, const int32_t * input_rows, int64_t state_row_stride,
                                     const float * rms_w = nullptr, const float * rms_gate = nullptr,
                                     float * rms_out = nullptr, float rms_eps = 0.0f, bool rms_gate_sigmoid = false,
                                     float * head_sq = nullptr, unsigned int * head_cnt = nullptr,
                                     block_q8_1 * rms_out_q8 = nullptr) {
    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;
    // Columns share q/k loads, but retain independent state and row reductions.
    const int      lane     = threadIdx.x;
    const int      col      = (blockIdx.z * blockDim.y + threadIdx.y) * cols_per_warp;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    float *       attn_data        = dst;

    // input state holds s0 only: [S_v, S_v, H, n_seqs] — seq stride is D = H * S_v * S_v.
    // output state layout (per-slot D * n_seqs) — same per-(seq,head) offset as before.
    // indexed_state: read the recurrent cache row input_rows[sequence] (the skipped GET_ROWS
    // source) with the cache's row stride, which may exceed D for strided caches.
    const int64_t input_sequence       = indexed_state ? input_rows[sequence] : sequence;
    const int64_t state_in_offset      = indexed_state
                                            ? (int64_t) input_sequence * state_row_stride + h_idx * S_v * S_v
                                            : sequence * H * S_v * S_v + h_idx * S_v * S_v;
    const int64_t state_out_offset     = (sequence * H + h_idx) * S_v * S_v;
    state += state_out_offset;
    curr_state += state_in_offset + col * S_v;
    attn_data += (sequence * n_tokens * H + h_idx) * S_v;
    float * const attn_head = attn_data;
    __shared__ float sh_sq[4];
    __shared__ bool  sh_is_last;

    constexpr int warp_size = ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v;
    static_assert(S_v % warp_size == 0, "S_v must be a multiple of warp_size");
    static_assert(S_v % (4 * cols_per_warp) == 0, "column tiles must cover the state exactly");
    constexpr int rows_per_lane = (S_v + warp_size - 1) / warp_size;
    float         s_shards[cols_per_warp][rows_per_lane];
    // state is stored transposed: M[col][i] = S[i][col], row col is contiguous

    ggml_cuda_pdl_sync();
    ggml_cuda_pdl_lc();
#pragma unroll
    for (int c = 0; c < cols_per_warp; ++c) {
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i = r * warp_size + lane;
            s_shards[c][r] = curr_state[c * S_v + i];
        }
    }

    for (int t = 0; t < n_tokens; t++) {
        const float * q_t = q + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const float * k_t = k + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const float * v_t = v + sequence * sv3 + t * sv2 + h_idx * sv1;

        const int64_t gb_offset = sequence * sb3 + t * sb2 + h_idx * sb1;
        const float * beta_t = beta + gb_offset;
        const float * g_t    = g    + gb_offset * (KDA ? S_v : 1);

        const float beta_val = *beta_t;

        // Cache k and q in registers
        float k_reg[rows_per_lane];
        float q_reg[rows_per_lane];
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i = r * warp_size + lane;
            k_reg[r] = k_t[i];
            q_reg[r] = q_t[i];
        }
#if !defined(GGML_USE_HIP)
        // HIP normalizes in the preceding paired kernel and never defers it.
        // Keep this unused branch out of its recurrent token loop.
        // Deferred q/k normalization retains the graph's epsilon convention.
        if (sum_eps_t || l2_norm.eps >= 0.0f) {
            float sum_q = 0.0f;
            float sum_k = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                sum_q += q_reg[r] * q_reg[r];
                sum_k += k_reg[r] * k_reg[r];
            }
            sum_q = warp_reduce_sum<warp_size>(sum_q);
            sum_k = warp_reduce_sum<warp_size>(sum_k);
            const float scale_q = sum_eps_t ? rsqrtf(sum_q + l2_norm.eps) : l2_norm.inverse(sum_q, S_v);
            const float scale_k = sum_eps_t ? rsqrtf(sum_k + l2_norm.eps) : l2_norm.inverse(sum_k, S_v);
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                q_reg[r] = sum_eps_t ? q_reg[r] * scale_q : l2_norm.apply(q_reg[r], scale_q);
                k_reg[r] = sum_eps_t ? k_reg[r] * scale_k : l2_norm.apply(k_reg[r], scale_k);
            }
        }

#else
        GGML_UNUSED(l2_norm);
#endif

        if constexpr (cols_per_warp == 4) {
            // Interleave independent columns without changing each column's
            // FMA or XOR reduction order. The existing SM86 prefill dispatcher
            // alone selects this four-column geometry. KDA's per-channel decay
            // is computed once per row and shared by the four columns.
            float g_row[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; ++r) {
                g_row[r] = GDN_EXPF(KDA ? g_t[r * warp_size + lane] : *g_t);
            }
            float kv[cols_per_warp] = {}, delta[cols_per_warp], output[cols_per_warp] = {};
#pragma unroll
            for (int r = 0; r < rows_per_lane; ++r) {
#pragma unroll
                for (int c = 0; c < cols_per_warp; ++c) {
                    if constexpr (KDA) {
                        kv[c] += g_row[r] * s_shards[c][r] * k_reg[r];
                    } else {
                        kv[c] += s_shards[c][r] * k_reg[r];
                    }
                }
            }
#pragma unroll
            for (int offset = warp_size/2; offset > 0; offset >>= 1) {
#pragma unroll
                for (int c = 0; c < cols_per_warp; ++c) {
                    kv[c] += __shfl_xor_sync(0xFFFFFFFFULL, kv[c], offset, warp_size);
                }
            }
#pragma unroll
            for (int c = 0; c < cols_per_warp; ++c) {
                delta[c] = (v_t[col + c] - (KDA ? kv[c] : g_row[0] * kv[c])) * beta_val;
            }
#pragma unroll
            for (int r = 0; r < rows_per_lane; ++r) {
#pragma unroll
                for (int c = 0; c < cols_per_warp; ++c) {
                    s_shards[c][r] = g_row[r] * s_shards[c][r] + k_reg[r] * delta[c];
                    output[c] += s_shards[c][r] * q_reg[r];
                }
            }
#pragma unroll
            for (int offset = warp_size/2; offset > 0; offset >>= 1) {
#pragma unroll
                for (int c = 0; c < cols_per_warp; ++c) {
                    output[c] += __shfl_xor_sync(0xFFFFFFFFULL, output[c], offset, warp_size);
                }
            }
            if (lane == 0) {
                float w_sq = 0.0f;
#pragma unroll
                for (int c = 0; c < cols_per_warp; ++c) {
                    const float ov = output[c] * scale;
                    attn_data[col + c] = ov;
                    if constexpr (fuse_rms_t1) {
                        w_sq += ov * ov;
                    }
                }
                if constexpr (fuse_rms_t1) {
                    sh_sq[threadIdx.y] = w_sq;
                }
            }
        } else if constexpr (!KDA) {
            const float g_val = GDN_EXPF(*g_t);

#pragma unroll
            for (int c = 0; c < cols_per_warp; ++c) {
                float * s_shard = s_shards[c];
                // kv[col] = (S^T @ k)[col] = sum_i S[i][col] * k[i]
                float kv_shard = 0.0f;
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    kv_shard += s_shard[r] * k_reg[r];
                }
                float kv_col = warp_reduce_sum<warp_size>(kv_shard);

                // delta[col] = (v[col] - g * kv[col]) * beta
                float delta_col = (v_t[col + c] - g_val * kv_col) * beta_val;

                // fused: S[i][col] = g * S[i][col] + k[i] * delta[col]
                // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
                float attn_partial = 0.0f;
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    s_shard[r]  = g_val * s_shard[r] + k_reg[r] * delta_col;
                    attn_partial += s_shard[r] * q_reg[r];
                }

                float attn_col = warp_reduce_sum<warp_size>(attn_partial);

                if (lane == 0) {
                    attn_data[col + c] = attn_col * scale;
                }
            }
        } else {
            static_assert(cols_per_warp == 1, "KDA fallback is single-column");
            float * s_shard = s_shards[0];
            // kv[col] = sum_i g[i] * S[i][col] * k[i]
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                const int i = r * warp_size + lane;
                kv_shard += GDN_EXPF(g_t[i]) * s_shard[r] * k_reg[r];
            }

            float kv_col = warp_reduce_sum<warp_size>(kv_shard);

            // delta[col] = (v[col] - kv[col]) * beta
            float delta_col = (v_t[col] - kv_col) * beta_val;

            // fused: S[i][col] = g[i] * S[i][col] + k[i] * delta[col]
            // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                const int i = r * warp_size + lane;
                s_shard[r]  = GDN_EXPF(g_t[i]) * s_shard[r] + k_reg[r] * delta_col;
                attn_partial += s_shard[r] * q_reg[r];
            }

            float attn_col = warp_reduce_sum<warp_size>(attn_partial);

            if (lane == 0) {
                attn_data[col] = attn_col * scale;
            }
        }

        attn_data += S_v * H;

        if constexpr (keep_rs_t) {
            // snapshot slot mapping: slot 0 = most recent logical token, slot s = s logical tokens back.
            // snap_stride > 1 aligns snapshots to multi-substep token boundaries (e.g. r=3 Householder GDP).
            const int back = (int) n_tokens - 1 - t;
            if (back >= 0 && (back % snap_stride) == 0) {
                const int target_slot = back / snap_stride;
                if (target_slot < K) {
                    float * curr_state = state + target_slot * state_slot_stride;
#pragma unroll
                    for (int c = 0; c < cols_per_warp; ++c) {
#pragma unroll
                        for (int r = 0; r < rows_per_lane; r++) {
                            const int i = r * warp_size + lane;
                            curr_state[(col + c) * S_v + i] = s_shards[c][r];
                        }
                    }
                }
            }
        }
    }

    if constexpr (!keep_rs_t) {
#pragma unroll
        for (int c = 0; c < cols_per_warp; ++c) {
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                const int i = r * warp_size + lane;
                state[(col + c) * S_v + i] = s_shards[c][r];
            }
        }
    }

#if !defined(GGML_USE_HIP)
    if constexpr (fuse_rms_t1 && S_v == 128 && cols_per_warp == 4) {
        __syncthreads();
        if (threadIdx.y == 0 && lane == 0) {
            const float sq16 = sh_sq[0] + sh_sq[1] + sh_sq[2] + sh_sq[3];
            atomicAdd(head_sq + h_idx, sq16);
            __threadfence();
            sh_is_last = (atomicInc(head_cnt + h_idx, 7u) == 7u);
        }
        __syncthreads();
        if (sh_is_last) {
            const int tid = threadIdx.y * warp_size + lane;
            const float sq_tot = __ldcg(head_sq + h_idx);
            __syncthreads();
            if (tid == 0) {
                head_sq[h_idx] = 0.0f;
            }
            const float inv_rms = rsqrtf(sq_tot * (1.0f / 128.0f) + rms_eps);
            const float val = __ldcg(attn_head + tid);
            const float w   = rms_w[tid];
            const float gv  = rms_gate[h_idx * 128 + tid];
            const float act = rms_gate_sigmoid ? (1.0f / (1.0f + expf(-gv))) : (gv / (1.0f + expf(-gv)));
            const float out_v = (val * inv_rms * w) * act;
            rms_out[h_idx * 128 + tid] = out_v;
            if (rms_out_q8 != nullptr) {
                const float amax = warp_reduce_max<32>(fabsf(out_v));
                const float d    = amax / 127.0f;
                const int8_t q   = amax == 0.0f ? 0 : (int8_t) roundf(out_v / d);
                const float sum  = d * warp_reduce_sum<32>(int(q));
                block_q8_1 * yb  = rms_out_q8 + (size_t) h_idx * 4 + threadIdx.y;
                yb->qs[lane] = q;
                if (lane == 0) {
                    yb->ds = make_half2(__float2half(d), __float2half(sum));
                }
            }
        }
    }
#endif
}

#if !defined(GGML_USE_HIP)
struct gdn_dec1_rms_scratch {
    float        * head_sq  = nullptr;
    unsigned int * head_cnt = nullptr;
};

static gdn_dec1_rms_scratch gdn_dec1_rms_get_scratch(int device, int stream_no) {
    static std::mutex mtx;
    static gdn_dec1_rms_scratch table[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS];
    std::lock_guard<std::mutex> lock(mtx);
    auto & e = table[device][stream_no];
    if (e.head_sq == nullptr) {
        ggml_cuda_set_device(device);
        void * p = nullptr;
        const size_t nbytes = 64 * sizeof(float) + 64 * sizeof(unsigned int);
        CUDA_CHECK(cudaMalloc(&p, nbytes));
        CUDA_CHECK(cudaMemset(p, 0, nbytes));
        e.head_sq  = static_cast<float *>(p);
        e.head_cnt = reinterpret_cast<unsigned int *>(e.head_sq + 64);
    }
    return e;
}
#endif

bool ggml_cuda_gdn_dec1_rms_applies(int cc, bool kda, int K, int64_t S_v, int64_t H, int64_t n_tokens, int64_t n_seqs) {
#if defined(GGML_USE_HIP)
    GGML_UNUSED_VARS(cc, kda, K, S_v, H, n_tokens, n_seqs);
    return false;
#else
    static const bool en = [] {
        const char * e = std::getenv("GGML_CUDA_GDN_DEC1_RMS");
        return e == nullptr || std::atoi(e) != 0;
    }();
    return en && cc >= GGML_CUDA_CC_AMPERE && !kda && K <= 1 && S_v == 128 &&
        H > 0 && H <= 64 && n_tokens == 1 && n_seqs == 1;
#endif
}

template <bool KDA, bool keep_rs_t>
static void launch_gated_delta_net(
        const float * q_d, const float * k_d, const float * v_d,
        const float * g_d, const float * b_d, const float * s_d,
        float * dst_d, float * state_d,
        int64_t S_v,   int64_t H, int64_t n_tokens, int64_t n_seqs,
        int64_t sq1,   int64_t sq2, int64_t sq3,
        int64_t sv1,   int64_t sv2, int64_t sv3,
        int64_t sb1,   int64_t sb2, int64_t sb3,
        int64_t neqk1, int64_t rq3,
        float scale, int64_t state_slot_stride, int K, int snap_stride, ggml_cuda_gdn_norm l2_norm, cudaStream_t stream,
        const int32_t * input_rows = nullptr, int64_t state_row_stride = 0,
        ggml_backend_cuda_context * ctx = nullptr, const ggml_cuda_gated_delta_net_fused_cache * cache = nullptr) {
    //TODO: Add chunked kernel for even faster pre-fill
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    const int num_warps = 4;
    dim3      grid_dims(H, n_seqs, (S_v + num_warps - 1) / num_warps);
    dim3      block_dims(warp_size <= S_v ? warp_size : S_v, num_warps, 1);

    const uint3 neqk1_magic = init_fastdiv_values(neqk1);
    const uint3 rq3_magic   = init_fastdiv_values(rq3);

    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, stream);
    // Select canonical normalization once, outside the recurrent token loop.
    const auto launch = [&](auto sum_eps_tag) {
        constexpr bool sum_eps_t = decltype(sum_eps_tag)::value;
        // input_rows (the skipped GET_ROWS source, or the narrow 3-node match) reads the state
        // through the cache rows for any S_v / keep_rs; everything else uses the plain form
#define GDN_LAUNCH(SV_) \
        do { \
            if (input_rows != nullptr) { \
                ggml_cuda_kernel_launch(gated_delta_net_cuda<SV_, KDA, keep_rs_t, sum_eps_t, true>, launch_params, \
                    q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H, \
                    n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3, \
                    sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, snap_stride, l2_norm, input_rows, state_row_stride, \
                    (const float *) nullptr, (const float *) nullptr, (float *) nullptr, 0.0f, false, (float *) nullptr, (unsigned int *) nullptr, (block_q8_1 *) nullptr); \
            } else { \
                ggml_cuda_kernel_launch(gated_delta_net_cuda<SV_, KDA, keep_rs_t, sum_eps_t, false>, launch_params, \
                    q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H, \
                    n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3, \
                    sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, snap_stride, l2_norm, input_rows, state_row_stride, \
                    (const float *) nullptr, (const float *) nullptr, (float *) nullptr, 0.0f, false, (float *) nullptr, (unsigned int *) nullptr, (block_q8_1 *) nullptr); \
            } \
        } while (0)
        switch (S_v) {
            case 16:
                GDN_LAUNCH(16);
                break;
            case 32:
                GDN_LAUNCH(32);
                break;
            case 64:
                GDN_LAUNCH(64);
                break;
            case 128: {
#if !defined(GGML_USE_HIP)
                // Four columns per warp: SM86 prefill, and SM90+/Blackwell decode/verify (cuts 1024 -> 256 CTAs and 4x q/k traffic).
                const int gdn_cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
                if constexpr (!KDA && !keep_rs_t) {
                    if (!input_rows && ctx != nullptr && cache != nullptr &&
                            cache->rms_output != nullptr && cache->rms_weight != nullptr && cache->rms_gate != nullptr &&
                            !cache->rms_gate_bf16 && !cache->rms_output_bf16 && !cache->rms_output_int8 &&
                            ggml_cuda_gdn_dec1_rms_applies(gdn_cc, false, K, S_v, H, n_tokens, n_seqs)) {
                        const auto sc = gdn_dec1_rms_get_scratch(ctx->device, ctx->curr_stream_no);
                        block_q8_1 * rms_out_q8 = nullptr;
                        const size_t rms_ne = (size_t) H * (size_t) S_v;
                        const size_t rms_q8_bytes = (rms_ne / QK8_1) * sizeof(block_q8_1);
                        if ((rms_ne % MATRIX_ROW_PADDING) == 0 && ggml_cuda_q8_cacheable(*ctx, rms_q8_bytes)) {
                            rms_out_q8 = reinterpret_cast<block_q8_1 *>(
                                ggml_cuda_q8_cache_claim_raw(*ctx, cache->rms_output, rms_ne * sizeof(float),
                                    GGML_TYPE_Q8_0, rms_q8_bytes, (int64_t) rms_ne));
                        }
                        const dim3 paired_grid(H, n_seqs, S_v / (num_warps * 4));
                        const auto paired_launch = ggml_cuda_kernel_launch_params(paired_grid, block_dims, 0, stream);
                        ggml_cuda_kernel_launch((gated_delta_net_cuda<128, false, false, sum_eps_t, false, 4, true>), paired_launch,
                            q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                            n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                            sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, snap_stride, l2_norm, input_rows, state_row_stride,
                            cache->rms_weight, cache->rms_gate, cache->rms_output, cache->rms_eps, cache->rms_gate_sigmoid,
                            sc.head_sq, sc.head_cnt, rms_out_q8);
                        break;
                    }
                }
                if (!input_rows && ((n_tokens >= 256 && gdn_cc == 860) || (!KDA && n_tokens <= 8 && gdn_cc >= 800))) {
                    const dim3 paired_grid(H, n_seqs, S_v / (num_warps * 4));
                    const auto paired_launch = ggml_cuda_kernel_launch_params(paired_grid, block_dims, 0, stream);
                    ggml_cuda_kernel_launch(gated_delta_net_cuda<128, KDA, keep_rs_t, sum_eps_t, false, 4>, paired_launch,
                        q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                        n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                        sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, snap_stride, l2_norm, input_rows, state_row_stride,
                        (const float *) nullptr, (const float *) nullptr, (float *) nullptr, 0.0f, false, (float *) nullptr, (unsigned int *) nullptr, (block_q8_1 *) nullptr);
                    break;
                }
#endif
                GDN_LAUNCH(128);
                break;
            }
            default:
                GGML_ABORT("fatal error");
                break;
        }
#undef GDN_LAUNCH
    };
#if defined(GGML_USE_HIP)
    launch(std::false_type{});
#else
    if (l2_norm.sum_eps) {
        launch(std::true_type{});
    } else {
        launch(std::false_type{});
    }
#endif
}

// same per-column math as gated_delta_net_cuda, but each warp owns NC state columns so the NC
// reduction chains interleave; multi-token, scalar-gate, S_v == 128 only (GGML_CUDA_SM86_GDN_COLS)
template <int S_v, bool keep_rs_t, int NC, bool PREFETCH, bool sum_eps_t>
__global__ void __launch_bounds__((ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v) * 4, GGML_GDN_MIN_BLOCKS_PER_SM)
gated_delta_net_cuda_ilp(const float * q,
                         const float * k,
                         const float * v,
                         const float * g,
                         const float * beta,
                         const float * curr_state,
                         float *       dst,
                         float *       state,
                         int64_t       H,
                         int64_t       n_tokens,
                         int64_t       n_seqs,
                         int64_t       sq1,
                         int64_t       sq2,
                         int64_t       sq3,
                         int64_t       sv1,
                         int64_t       sv2,
                         int64_t       sv3,
                         int64_t       sb1,
                         int64_t       sb2,
                         int64_t       sb3,
                         const uint3   neqk1_magic,
                         const uint3   rq3_magic,
                         float         scale,
                         int64_t       state_slot_stride,
                         int           K,
                         int           snap_stride,
                         ggml_cuda_gdn_norm l2_norm,
                         const int32_t * input_rows, int64_t state_row_stride) {
    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;
    const int      lane     = threadIdx.x;
    const int      col0     = (blockIdx.z * blockDim.y + threadIdx.y) * NC;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    float * attn_data = dst;

    // input state: src[5] at sequence * D, or the recurrent cache row input_rows[sequence]
    // (row stride in floats, always D = H * S_v * S_v for the shapes matched)
    const int64_t state_in_offset = (input_rows ? (int64_t) input_rows[sequence] * state_row_stride :
                                      sequence * H * S_v * S_v) + h_idx * S_v * S_v;
    const int64_t state_out_offset = (sequence * H + h_idx) * S_v * S_v;
    state      += state_out_offset;
    curr_state += state_in_offset + col0 * S_v;
    attn_data  += (sequence * n_tokens * H + h_idx) * S_v;

    constexpr int warp_size = ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v;
    static_assert(S_v % warp_size == 0, "S_v must be a multiple of warp_size");
    constexpr int rows_per_lane = S_v / warp_size;

    float s_shard[NC][rows_per_lane];

    ggml_cuda_pdl_sync();
    ggml_cuda_pdl_lc();
#pragma unroll
    for (int c = 0; c < NC; c++) {
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            s_shard[c][r] = curr_state[c * S_v + r * warp_size + lane];
        }
    }

    const float * q_base = q + iq3 * sq3 + iq1 * sq1;
    const float * k_base = k + iq3 * sq3 + iq1 * sq1;
    const float * v_base = v + sequence * sv3 + h_idx * sv1 + col0;
    const float * b_base = beta + sequence * sb3 + h_idx * sb1;
    const float * g_base = g    + sequence * sb3 + h_idx * sb1;

    float k_reg[rows_per_lane];
    float q_reg[rows_per_lane];
    float v_reg[NC];
    float g_raw;
    float beta_val;

    auto load_tok = [&](int t, float * kr, float * qr, float * vr, float & gr, float & br) {
        const float * q_t = q_base + t * sq2;
        const float * k_t = k_base + t * sq2;
        const float * v_t = v_base + t * sv2;
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            kr[r] = k_t[r * warp_size + lane];
            qr[r] = q_t[r * warp_size + lane];
        }
#pragma unroll
        for (int c = 0; c < NC; c++) {
            vr[c] = v_t[c];
        }
        gr = g_base[t * sb2];
        br = b_base[t * sb2];
#if !defined(GGML_USE_HIP)
        // deferred q/k normalization, same variants as the serial kernel: applied here once per
        // token so the PREFETCH registers are already normalized when swapped in
        if (sum_eps_t || l2_norm.eps >= 0.0f) {
            float sum_q = 0.0f;
            float sum_k = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                sum_q += qr[r] * qr[r];
                sum_k += kr[r] * kr[r];
            }
            sum_q = warp_reduce_sum<warp_size>(sum_q);
            sum_k = warp_reduce_sum<warp_size>(sum_k);
            const float scale_q = sum_eps_t ? rsqrtf(sum_q + l2_norm.eps) : l2_norm.inverse(sum_q, S_v);
            const float scale_k = sum_eps_t ? rsqrtf(sum_k + l2_norm.eps) : l2_norm.inverse(sum_k, S_v);
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                qr[r] = sum_eps_t ? qr[r] * scale_q : l2_norm.apply(qr[r], scale_q);
                kr[r] = sum_eps_t ? kr[r] * scale_k : l2_norm.apply(kr[r], scale_k);
            }
        }
#else
        GGML_UNUSED(l2_norm);
#endif
    };

    if constexpr (PREFETCH) {
        load_tok(0, k_reg, q_reg, v_reg, g_raw, beta_val);
    }

    for (int t = 0; t < n_tokens; t++) {
        float kn_reg[rows_per_lane];
        float qn_reg[rows_per_lane];
        float vn_reg[NC];
        float gn_raw = 0.0f;
        float bn_val = 0.0f;
        if constexpr (PREFETCH) {
            if (t + 1 < n_tokens) {
                load_tok(t + 1, kn_reg, qn_reg, vn_reg, gn_raw, bn_val);
            }
        } else {
            load_tok(t, k_reg, q_reg, v_reg, g_raw, beta_val);
        }

        const float g_val = GDN_EXPF(g_raw);

        // kv[col] = sum_i S[i][col] * k[i]   (same order as the serial kernel, per column)
        float kv_shard[NC];
#pragma unroll
        for (int c = 0; c < NC; c++) {
            kv_shard[c] = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv_shard[c] += s_shard[c][r] * k_reg[r];
            }
        }
        float kv_col[NC];
#pragma unroll
        for (int c = 0; c < NC; c++) {
            kv_col[c] = warp_reduce_sum<warp_size>(kv_shard[c]);
        }

        float attn_partial[NC];
#pragma unroll
        for (int c = 0; c < NC; c++) {
            const float delta_col = (v_reg[c] - g_val * kv_col[c]) * beta_val;
            attn_partial[c] = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[c][r]    = g_val * s_shard[c][r] + k_reg[r] * delta_col;
                attn_partial[c] += s_shard[c][r] * q_reg[r];
            }
        }
        float attn_col[NC];
#pragma unroll
        for (int c = 0; c < NC; c++) {
            attn_col[c] = warp_reduce_sum<warp_size>(attn_partial[c]);
        }

        if (lane == 0) {
#pragma unroll
            for (int c = 0; c < NC; c++) {
                attn_data[col0 + c] = attn_col[c] * scale;
            }
        }

        attn_data += S_v * H;

        if constexpr (keep_rs_t) {
            const int back = (int) n_tokens - 1 - t;
            if (back >= 0 && (back % snap_stride) == 0) {
                const int target_slot = back / snap_stride;
                if (target_slot < K) {
                    float * snap = state + (int64_t) target_slot * state_slot_stride;
#pragma unroll
                    for (int c = 0; c < NC; c++) {
#pragma unroll
                        for (int r = 0; r < rows_per_lane; r++) {
                            snap[(col0 + c) * S_v + r * warp_size + lane] = s_shard[c][r];
                        }
                    }
                }
            }
        }

        if constexpr (PREFETCH) {
            if (t + 1 < n_tokens) {
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    k_reg[r] = kn_reg[r];
                    q_reg[r] = qn_reg[r];
                }
#pragma unroll
                for (int c = 0; c < NC; c++) {
                    v_reg[c] = vn_reg[c];
                }
                g_raw    = gn_raw;
                beta_val = bn_val;
            }
        }
    }

    if constexpr (!keep_rs_t) {
#pragma unroll
        for (int c = 0; c < NC; c++) {
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                state[(col0 + c) * S_v + r * warp_size + lane] = s_shard[c][r];
            }
        }
    }
}

// default 4; 1 selects the serial kernel (with prefetch), 2/8 widen the per-warp column span
static int ggml_cuda_sm86_gdn_cols() {
    static const int cols = [] {
        const char * s = getenv("GGML_CUDA_SM86_GDN_COLS");
        const int v = s ? atoi(s) : 4;
        return (v == 1 || v == 2 || v == 4 || v == 8) ? v : 4;
    }();
    return cols;
}

static bool ggml_cuda_sm86_gdn_prefetch() {
    static const bool on = [] {
        const char * s = getenv("GGML_CUDA_SM86_GDN_PREFETCH");
        return s != nullptr && atoi(s) != 0;
    }();
    return on;
}

template <bool keep_rs_t, int NC, bool PREFETCH, bool sum_eps_t>
static void launch_gated_delta_net_ilp_inst(
        const float * q_d, const float * k_d, const float * v_d,
        const float * g_d, const float * b_d, const float * s_d,
        float * dst_d, float * state_d,
        int64_t H, int64_t n_tokens, int64_t n_seqs,
        int64_t sq1,   int64_t sq2, int64_t sq3,
        int64_t sv1,   int64_t sv2, int64_t sv3,
        int64_t sb1,   int64_t sb2, int64_t sb3,
        int64_t neqk1, int64_t rq3,
        float scale, int64_t state_slot_stride, int K, int snap_stride, ggml_cuda_gdn_norm l2_norm,
        const int32_t * input_rows, int64_t state_row_stride, cudaStream_t stream) {
    constexpr int S_v = 128;
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    const int num_warps = 4;
    GGML_ASSERT(S_v % (num_warps * NC) == 0);
    dim3 grid_dims(H, n_seqs, S_v / (num_warps * NC));
    dim3 block_dims(warp_size <= S_v ? warp_size : S_v, num_warps, 1);

    const uint3 neqk1_magic = init_fastdiv_values(neqk1);
    const uint3 rq3_magic   = init_fastdiv_values(rq3);

    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, stream);
    ggml_cuda_kernel_launch(gated_delta_net_cuda_ilp<S_v, keep_rs_t, NC, PREFETCH, sum_eps_t>, launch_params,
        q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
        n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
        sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, snap_stride, l2_norm, input_rows, state_row_stride);
}

// returns false when this path does not apply; caller falls back to the serial kernel
template <bool keep_rs_t>
static bool launch_gated_delta_net_ilp(
        const float * q_d, const float * k_d, const float * v_d,
        const float * g_d, const float * b_d, const float * s_d,
        float * dst_d, float * state_d,
        int64_t S_v,   int64_t H, int64_t n_tokens, int64_t n_seqs,
        int64_t sq1,   int64_t sq2, int64_t sq3,
        int64_t sv1,   int64_t sv2, int64_t sv3,
        int64_t sb1,   int64_t sb2, int64_t sb3,
        int64_t neqk1, int64_t rq3,
        float scale, int64_t state_slot_stride, int K, int snap_stride, ggml_cuda_gdn_norm l2_norm,
        const int32_t * input_rows, int64_t state_row_stride, cudaStream_t stream) {
    const int  nc       = ggml_cuda_sm86_gdn_cols();
    const bool prefetch = ggml_cuda_sm86_gdn_prefetch();
    if (S_v != 128 || n_tokens < 2 || (nc == 1 && !prefetch)) {
        return false;
    }
    const auto launch = [&](auto sum_eps_tag) {
        constexpr bool sum_eps_t = decltype(sum_eps_tag)::value;
#define GDN_ILP_LAUNCH(NC_, PF_) \
        launch_gated_delta_net_ilp_inst<keep_rs_t, NC_, PF_, sum_eps_t>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, \
            H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, snap_stride, l2_norm, input_rows, state_row_stride, stream)
        if (nc == 8) {
            if (prefetch) { GDN_ILP_LAUNCH(8, true); } else { GDN_ILP_LAUNCH(8, false); }
        } else if (nc == 4) {
            if (prefetch) { GDN_ILP_LAUNCH(4, true); } else { GDN_ILP_LAUNCH(4, false); }
        } else if (nc == 2) {
            if (prefetch) { GDN_ILP_LAUNCH(2, true); } else { GDN_ILP_LAUNCH(2, false); }
        } else {
            GDN_ILP_LAUNCH(1, true);
        }
#undef GDN_ILP_LAUNCH
    };
#if defined(GGML_USE_HIP)
    launch(std::false_type{});
#else
    if (l2_norm.sum_eps) {
        launch(std::true_type{});
    } else {
        launch(std::false_type{});
    }
#endif
    return true;
}

size_t ggml_cuda_gdn_deferred_tensor_span_bytes(const ggml_tensor * t) {
    if (t == nullptr || t->data == nullptr ||
            t->type < 0 || t->type >= GGML_TYPE_COUNT || ggml_is_empty(t)) {
        return 0;
    }
    size_t span = ggml_nbytes(t);
    const size_t  ts = ggml_type_size(t->type);
    const int64_t bs = ggml_blck_size(t->type);
    if (bs == 1) {
        size_t s = ts;
        for (int d = 0; d < GGML_MAX_DIMS; ++d) {
            if (t->ne[d] > 1) {
                s += size_t(t->ne[d] - 1) * t->nb[d];
            }
        }
        span = std::max(span, s);
    } else if (bs > 1 && t->ne[0] > 0) {
        size_t s = ggml_row_size(t->type, t->ne[0]);
        for (int d = 1; d < GGML_MAX_DIMS; ++d) {
            if (t->ne[d] > 1) {
                s += size_t(t->ne[d] - 1) * t->nb[d];
            }
        }
        span = std::max(span, s);
    }
    return span;
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
namespace {

constexpr int GDN_DEFERRED_MAX_T = 8;

struct gdn_deferred_hdr {
    int valid;
    int phase;
    int base_row;
    int prev_n_tokens;
    int done_ctas;
};

struct gdn_deferred_event {
    int         device = -1;
    cudaEvent_t ev     = nullptr;

    gdn_deferred_event(int dev, cudaEvent_t e) : device(dev), ev(e) {}
    gdn_deferred_event(const gdn_deferred_event &) = delete;
    gdn_deferred_event & operator=(const gdn_deferred_event &) = delete;
    ~gdn_deferred_event() {
        if (ev != nullptr) {
            if (device >= 0) {
                ggml_cuda_set_device(device);
            }
            (void) cudaEventDestroy(ev);
            ev = nullptr;
        }
    }
};

struct gdn_deferred_rec_data {
    int                   device            = -1;
    ggml_backend_buffer_t owner_buf         = nullptr;
    const float *         s_base            = nullptr;
    size_t                span_bytes        = 0;
    int64_t               H                 = 0;
    int64_t               neqk1             = 0;
    int                   K                 = 0;
    int64_t               state_row_stride  = 0;
    int64_t               state_slot_stride = 0;
    gdn_deferred_hdr *    hdr               = nullptr;
    float *               buf0              = nullptr;
    float *               buf1              = nullptr;
    std::shared_ptr<gdn_deferred_event> own_event;
    std::shared_ptr<gdn_deferred_event> last_event;
    cudaStream_t          last_stream       = nullptr;

    ~gdn_deferred_rec_data() {
        if (device >= 0) {
            ggml_cuda_set_device(device);
        }
        if (last_event && last_event->ev != nullptr) {
            (void) cudaEventSynchronize(last_event->ev);
        }
        last_event.reset();
        own_event.reset();
        if (hdr)  { (void) cudaFree(hdr);  hdr  = nullptr; }
        if (buf0) { (void) cudaFree(buf0); buf0 = nullptr; }
        if (buf1) { (void) cudaFree(buf1); buf1 = nullptr; }
    }
};

struct gdn_deferred_graph_binding {
    int device      = -1;
    int phys_device = -1;
    std::shared_ptr<gdn_deferred_event> done_event;
    std::vector<std::shared_ptr<gdn_deferred_rec_data>> recs;
};

struct gdn_deferred_device_state {
    std::mutex                                          mtx;
    std::vector<std::shared_ptr<gdn_deferred_rec_data>> recs;
    std::unordered_map<uint64_t, std::vector<std::shared_ptr<gdn_deferred_rec_data>>> capturing_recs;
};

static bool gdn_deferred_needs_stream_wait(cudaStream_t recorded_stream, cudaStream_t caller_stream) {
    // cudaStreamPerThread is a sentinel handle whose underlying stream differs per host thread
    // under PTDS; always issue an event wait when either side uses cudaStreamPerThread.
    return caller_stream == cudaStreamPerThread ||
           recorded_stream == cudaStreamPerThread ||
           recorded_stream != caller_stream;
}

static bool gdn_deferred_get_capture_id(cudaStream_t stream, uint64_t & capture_id_out) {
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    unsigned long long cid = 0;
    if (cudaStreamGetCaptureInfo(stream, &cap_status, &cid) == cudaSuccess &&
            cap_status != cudaStreamCaptureStatusNone && cid != 0) {
        capture_id_out = static_cast<uint64_t>(cid);
        return true;
    }
    capture_id_out = 0;
    return false;
}

static void gdn_deferred_note_capture_rec(
        gdn_deferred_device_state & ds, uint64_t capture_id,
        const std::shared_ptr<gdn_deferred_rec_data> & rec) {
    if (capture_id == 0) {
        return;
    }
    auto & vec = ds.capturing_recs[capture_id];
    for (const auto & existing : vec) {
        if (existing.get() == rec.get()) {
            return;
        }
    }
    vec.push_back(rec);
}

static void gdn_deferred_publish_event_or_drain(
        gdn_deferred_rec_data & rec, const std::shared_ptr<gdn_deferred_event> & ev, cudaStream_t stream) {
    if (ev && ev->ev != nullptr && cudaEventRecord(ev->ev, stream) == cudaSuccess) {
        rec.last_event  = ev;
        rec.last_stream = stream;
    } else {
        (void) cudaGetLastError();
        CUDA_CHECK(cudaStreamSynchronize(stream));
        rec.last_event.reset();
        rec.last_stream = nullptr;
    }
}

static gdn_deferred_device_state g_gdn_deferred[GGML_CUDA_MAX_DEVICES];
static std::shared_mutex         g_gdn_deferred_topology_rwlock[GGML_CUDA_MAX_DEVICES];
static std::atomic<bool>         g_gdn_deferred_any[GGML_CUDA_MAX_DEVICES];
static std::atomic<uint64_t>     g_gdn_deferred_reg_epoch[GGML_CUDA_MAX_DEVICES];
static std::atomic<uintptr_t>    g_gdn_deferred_min[GGML_CUDA_MAX_DEVICES];
static std::atomic<uintptr_t>    g_gdn_deferred_max[GGML_CUDA_MAX_DEVICES];

static int gdn_deferred_phys_dev(int device) {
    const ggml_cuda_device_info & info = ggml_cuda_info();
    if (device < 0 || device >= info.device_count) {
        return -1;
    }
    const int phys = info.devices[device].physical_device;
    return (phys >= 0 && phys < GGML_CUDA_MAX_DEVICES) ? phys : -1;
}

static void gdn_deferred_recompute_bounds(int phys_dev, const gdn_deferred_device_state & ds) {
    if (ds.recs.empty()) {
        g_gdn_deferred_min[phys_dev].store(std::numeric_limits<uintptr_t>::max(), std::memory_order_release);
        g_gdn_deferred_max[phys_dev].store(0, std::memory_order_release);
        g_gdn_deferred_any[phys_dev].store(false, std::memory_order_release);
        return;
    }
    uintptr_t lo = std::numeric_limits<uintptr_t>::max();
    uintptr_t hi = 0;
    for (const auto & r : ds.recs) {
        const uintptr_t r0 = reinterpret_cast<uintptr_t>(r->s_base);
        const uintptr_t r1 = r0 + r->span_bytes;
        if (r0 < lo) { lo = r0; }
        if (r1 > hi) { hi = r1; }
    }
    g_gdn_deferred_min[phys_dev].store(lo, std::memory_order_release);
    g_gdn_deferred_max[phys_dev].store(hi, std::memory_order_release);
    g_gdn_deferred_any[phys_dev].store(true, std::memory_order_release);
}

static bool gdn_deferred_bbox_overlaps(int device, const void * ptr, size_t nbytes) {
    const int phys_dev = gdn_deferred_phys_dev(device);
    if (ptr == nullptr || phys_dev < 0 ||
            !g_gdn_deferred_any[phys_dev].load(std::memory_order_acquire)) {
        return false;
    }
    const uintptr_t lo = g_gdn_deferred_min[phys_dev].load(std::memory_order_acquire);
    const uintptr_t hi = g_gdn_deferred_max[phys_dev].load(std::memory_order_acquire);
    if (lo >= hi) {
        return false;
    }
    const uintptr_t p0 = reinterpret_cast<uintptr_t>(ptr);
    if (nbytes == 0) {
        return p0 >= lo && p0 < hi;
    }
    const uintptr_t p1 = p0 + nbytes;
    return p0 < hi && lo < p1;
}

static bool gdn_deferred_fold_enabled() {
    static const bool on = [] {
        const char * s = getenv("GGML_CUDA_GDN_DEFERRED_FOLD");
        return s == nullptr || atoi(s) != 0;
    }();
    return on;
}

static size_t gdn_deferred_tensor_span_bytes(const ggml_tensor * t) {
    return ggml_cuda_gdn_deferred_tensor_span_bytes(t);
}

static bool gdn_deferred_range_overlaps(const gdn_deferred_rec_data & rec, const void * ptr, size_t nbytes) {
    const uintptr_t r0 = reinterpret_cast<uintptr_t>(rec.s_base);
    const uintptr_t r1 = r0 + rec.span_bytes;
    const uintptr_t p0 = reinterpret_cast<uintptr_t>(ptr);
    if (nbytes == 0) {
        return p0 >= r0 && p0 < r1;
    }
    const uintptr_t p1 = p0 + nbytes;
    return p0 < r1 && r0 < p1;
}

static bool gdn_deferred_range_overlaps_2d(
        const gdn_deferred_rec_data & rec, const void * ptr, size_t size, size_t n_copies, size_t stride_tensor) {
    if (n_copies == 0 || size == 0) {
        return false;
    }
    const uintptr_t r0 = reinterpret_cast<uintptr_t>(rec.s_base);
    const uintptr_t r1 = r0 + rec.span_bytes;
    const uintptr_t base = reinterpret_cast<uintptr_t>(ptr);
    const size_t total_span = (n_copies - 1) * stride_tensor + size;
    const uintptr_t end = base + total_span;
    if (!(base < r1 && r0 < end)) {
        return false;
    }
    if (n_copies == 1 || stride_tensor <= size) {
        return true;
    }
    // Disjoint strided rows: test the unique pair of candidate rows straddling r0 in O(1).
    if (r0 <= base) {
        return true; // row 0 starts at base < r1 and ends at base + size > base >= r0
    }
    const size_t k = (size_t) ((r0 - base) / stride_tensor);
    if (k < n_copies && base + k * stride_tensor + size > r0) {
        return true;
    }
    if (k + 1 < n_copies && base + (k + 1) * stride_tensor < r1) {
        return true;
    }
    return false;
}

__global__ void gdn_deferred_invalidate_kernel(gdn_deferred_hdr * hdr) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        hdr->valid     = 0;
        hdr->done_ctas = 0;
    }
}

template <int S_v, int NC>
__global__ void __launch_bounds__(128, GGML_GDN_MIN_BLOCKS_PER_SM)
gdn_deferred_materialize_kernel(
        float *            s_base,
        int64_t            H,
        int64_t            neqk1,
        const uint3        neqk1_magic,
        int64_t            state_row_stride,
        int64_t            state_slot_stride,
        int                K,
        gdn_deferred_hdr * hdr,
        const float *      buf0,
        const float *      buf1) {
    const int was_valid = hdr->valid;
    if (was_valid == 0) {
        return;
    }
    const int cur_phase = hdr->phase;
    const int base_row  = hdr->base_row;
    const int prev_nt   = hdr->prev_n_tokens;

    const uint32_t h_idx = blockIdx.x;
    const int      lane  = threadIdx.x;
    const int      col0  = (blockIdx.z * blockDim.y + threadIdx.y) * NC;
    const uint32_t iq1   = fastmodulo(h_idx, neqk1_magic);

    constexpr int warp_size     = 32;
    constexpr int rows_per_lane = S_v / warp_size;

    const int64_t v_off = (int64_t) GDN_DEFERRED_MAX_T * neqk1 * S_v;
    const int64_t g_off = v_off + (int64_t) GDN_DEFERRED_MAX_T * H * S_v;
    const int64_t b_off = g_off + (int64_t) GDN_DEFERRED_MAX_T * H;

    const float * prev_buf = cur_phase ? buf1 : buf0;
    const float * pk_base  = prev_buf;
    const float * pv_base  = prev_buf + v_off;
    const float * pg_base  = prev_buf + g_off;
    const float * pb_base  = prev_buf + b_off;

    float * base_state = s_base + (int64_t) base_row * state_row_stride + (int64_t) h_idx * S_v * S_v;
    float s_shard[NC][rows_per_lane];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
#pragma unroll
        for (int r = 0; r < rows_per_lane; ++r) {
            s_shard[c][r] = base_state[(col0 + c) * S_v + r * warp_size + lane];
        }
    }

    for (int t = 0; t < prev_nt; ++t) {
        const float * pk = pk_base + ((int64_t) t * neqk1 + iq1) * S_v;
        const float * pv = pv_base + ((int64_t) t * H + h_idx) * S_v + col0;
        const float g_val    = pg_base[t * H + h_idx];
        const float beta_val = pb_base[t * H + h_idx];
        float kr[rows_per_lane];
#pragma unroll
        for (int r = 0; r < rows_per_lane; ++r) {
            kr[r] = pk[r * warp_size + lane];
        }
        float kv_col[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            float kv_s = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; ++r) {
                kv_s += s_shard[c][r] * kr[r];
            }
            kv_col[c] = warp_reduce_sum<warp_size>(kv_s);
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float delta_col = (pv[c] - g_val * kv_col[c]) * beta_val;
#pragma unroll
            for (int r = 0; r < rows_per_lane; ++r) {
                s_shard[c][r] = g_val * s_shard[c][r] + kr[r] * delta_col;
            }
        }
        const int target_slot = prev_nt - 1 - t;
        if (target_slot >= 0 && target_slot < K) {
            float * snap = base_state + (int64_t) target_slot * state_slot_stride;
#pragma unroll
            for (int c = 0; c < NC; ++c) {
#pragma unroll
                for (int r = 0; r < rows_per_lane; ++r) {
                    snap[(col0 + c) * S_v + r * warp_size + lane] = s_shard[c][r];
                }
            }
        }
    }

    __syncthreads();
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        __threadfence();
        const int total_ctas = (int) (gridDim.x * gridDim.z);
        if (atomicAdd(&hdr->done_ctas, 1) == total_ctas - 1) {
            hdr->valid     = 0;
            hdr->done_ctas = 0;
        }
    }
}

static __device__ __forceinline__ float gdn_warp_sum4_packed(const float x[4], const int lane) {
    // IEEE-754 bit-exact parallel reduction of 4 independent per-warp sums in 6 shuffles (vs 20):
    // lane (c*8 .. c*8+7) receives the exact warp_reduce_sum<32>(x[c]).
    const bool u16 = (lane & 16) != 0;
    const float p0 = (u16 ? x[2] : x[0]) + __shfl_xor_sync(0xffffffffU, u16 ? x[0] : x[2], 16);
    const float p1 = (u16 ? x[3] : x[1]) + __shfl_xor_sync(0xffffffffU, u16 ? x[1] : x[3], 16);
    const bool u8  = (lane & 8) != 0;
    float s = (u8 ? p1 : p0) + __shfl_xor_sync(0xffffffffU, u8 ? p0 : p1, 8);
    s += __shfl_xor_sync(0xffffffffU, s, 4);
    s += __shfl_xor_sync(0xffffffffU, s, 2);
    s += __shfl_xor_sync(0xffffffffU, s, 1);
    return s;
}

template <int S_v, int NC, bool sum_eps_t>
__global__ void __launch_bounds__(128, 4)
gated_delta_net_cuda_ilp_deferred(
        const float * __restrict__ q,
        const float * __restrict__ k,
        const float * __restrict__ v,
        const float * __restrict__ g,
        const float * __restrict__ beta,
        float * __restrict__       s_base,
        float * __restrict__       dst,
        int64_t                    H,
        int64_t                    neqk1,
        int64_t                    n_tokens,
        int64_t                    sq1,
        int64_t                    sq2,
        int64_t                    sv1,
        int64_t                    sv2,
        int64_t                    sb1,
        int64_t                    sb2,
        const uint3                neqk1_magic,
        float                      scale,
        int64_t                    state_row_stride,
        int64_t                    state_slot_stride,
        int                        n_cells,
        int                        K,
        int                        cell_id_out,
        ggml_cuda_gdn_norm         l2_norm,
        const int32_t * __restrict__ input_rows,
        gdn_deferred_hdr *         hdr,
        float *                    buf0,
        float *                    buf1) {
    static_assert(S_v == 128 && NC == 4, "deferred GDN specialized for S_v=128, NC=4");
    const uint32_t h_idx     = blockIdx.x;
    const int      lane      = threadIdx.x;
    const int      warp      = threadIdx.y;
    const int      tile_col0 = (int) blockIdx.z * (4 * NC);
    const int      col0      = tile_col0 + warp * NC;
    const uint32_t iq1       = fastmodulo(h_idx, neqk1_magic);

    constexpr int warp_size = 32;

    __shared__ __align__(16) float s_q[GDN_DEFERRED_MAX_T][128];
    __shared__ __align__(16) float s_k[GDN_DEFERRED_MAX_T][128];
    __shared__ float s_v[GDN_DEFERRED_MAX_T][16];
    __shared__ float s_g[GDN_DEFERRED_MAX_T];
    __shared__ float s_b[GDN_DEFERRED_MAX_T];

    const int was_valid = hdr->valid;
    const int cur_phase = hdr->phase;
    const int prev_base = hdr->base_row;
    const int prev_nt   = hdr->prev_n_tokens;

    const int  row_in          = input_rows[0];
    const int  cell_id_in      = row_in % n_cells;
    const int  rollback        = row_in / n_cells;
    // Fast register-only fold is valid only when:
    //  1) the selected input row belongs to the pending generation (0 <= rollback < prev_nt), AND
    //  2) the current generation overwrites every slot of the pending generation on the same cell
    //     (n_tokens >= prev_nt), so no older suffix slots [n_tokens .. prev_nt-1] would be lost.
    // Otherwise materialize the entire previous generation into canonical planes before reading row_in.
    const bool in_prev_gen     = (was_valid != 0 && prev_base == cell_id_in &&
                                  rollback >= 0 && rollback < prev_nt);
    const bool overwrites_all  = (prev_base == cell_id_out && (int) n_tokens >= prev_nt);
    const bool use_deferred_in = (in_prev_gen && overwrites_all);
    const bool need_mat_prev   = (was_valid != 0 && !use_deferred_in);

    const int64_t v_off = (int64_t) GDN_DEFERRED_MAX_T * neqk1 * S_v;
    const int64_t g_off = v_off + (int64_t) GDN_DEFERRED_MAX_T * H * S_v;
    const int64_t b_off = g_off + (int64_t) GDN_DEFERRED_MAX_T * H;
    const int owned_c   = lane >> 3;

    // 0) Cold multi-cell switch path: if another cell (prev_base) has unmaterialized deferred
    //    tokens, materialize all of its rollback snapshots into s_base before overwriting hdr/buf.
    if (need_mat_prev) {
        float * prev_state = s_base + (int64_t) prev_base * state_row_stride +
            (int64_t) h_idx * S_v * S_v + (int64_t) col0 * S_v;
        const float4 * prev_state4 = reinterpret_cast<const float4 *>(prev_state);
        float4 p_shard[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            p_shard[c] = prev_state4[c * 32 + lane];
        }
        const float * prev_buf = cur_phase ? buf1 : buf0;
        const float * pk_base  = prev_buf;
        const float * pv_base  = prev_buf + v_off;
        const float * pg_base  = prev_buf + g_off;
        const float * pb_base  = prev_buf + b_off;
        for (int t = warp; t < prev_nt; t += 4) {
            const float4 * pk4 = reinterpret_cast<const float4 *>(pk_base + ((int64_t) t * neqk1 + iq1) * S_v);
            reinterpret_cast<float4 *>(s_k[t])[lane] = pk4[lane];
            if (lane < 16) {
                s_v[t][lane] = pv_base[((int64_t) t * H + h_idx) * S_v + tile_col0 + lane];
            }
            if (lane == 0) {
                s_g[t] = pg_base[t * H + h_idx];
                s_b[t] = pb_base[t * H + h_idx];
            }
        }
        __syncthreads();
#pragma unroll 1
        for (int t = 0; t < prev_nt; ++t) {
            const float  g_val    = s_g[t];
            const float  beta_val = s_b[t];
            const float  v_owned  = s_v[t][warp * NC + owned_c];
            const float4 kr       = reinterpret_cast<const float4 *>(s_k[t])[lane];
            float kv_shard[NC];
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                kv_shard[c] = p_shard[c].x * kr.x + p_shard[c].y * kr.y +
                              p_shard[c].z * kr.z + p_shard[c].w * kr.w;
            }
            const float kv_owned    = gdn_warp_sum4_packed(kv_shard, lane);
            const float delta_owned = (v_owned - g_val * kv_owned) * beta_val;
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float delta_col = __shfl_sync(0xffffffffU, delta_owned, c * 8);
                p_shard[c].x = fmaf(kr.x, delta_col, g_val * p_shard[c].x);
                p_shard[c].y = fmaf(kr.y, delta_col, g_val * p_shard[c].y);
                p_shard[c].z = fmaf(kr.z, delta_col, g_val * p_shard[c].z);
                p_shard[c].w = fmaf(kr.w, delta_col, g_val * p_shard[c].w);
            }
            const int target_slot = prev_nt - 1 - t;
            if (target_slot >= 0 && target_slot < K) {
                float4 * snap4 = reinterpret_cast<float4 *>(prev_state + (int64_t) target_slot * state_slot_stride);
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    snap4[c * 32 + lane] = p_shard[c];
                }
            }
        }
        __syncthreads();
    }

    const float * curr_state = s_base +
        (int64_t) (use_deferred_in ? cell_id_in : row_in) * state_row_stride +
        (int64_t) h_idx * S_v * S_v + (int64_t) col0 * S_v;
    float * dst_base_state = s_base +
        (int64_t) cell_id_out * state_row_stride +
        (int64_t) h_idx * S_v * S_v + (int64_t) col0 * S_v;
    float * attn_data      = dst + (int64_t) h_idx * S_v;

    // Lane owns contiguous float4 [4*lane .. 4*lane+3] so state/q/k global & SMEM traffic uses 128-bit LDG/STG.
    const float4 * curr_state4 = reinterpret_cast<const float4 *>(curr_state);
    float4 s_shard[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        s_shard[c] = curr_state4[c * 32 + lane];
    }

    // 1) Cooperatively preload previous round's accepted tokens into SMEM and fold in registers
    if (use_deferred_in) {
        const float * prev_buf = cur_phase ? buf1 : buf0;
        const float * pk_base  = prev_buf;
        const float * pv_base  = prev_buf + v_off;
        const float * pg_base  = prev_buf + g_off;
        const float * pb_base  = prev_buf + b_off;
        const int n_replay = (rollback >= 0 && rollback < prev_nt) ? (prev_nt - rollback) : 0;

        for (int t = warp; t < n_replay; t += 4) {
            const float4 * pk4 = reinterpret_cast<const float4 *>(pk_base + ((int64_t) t * neqk1 + iq1) * S_v);
            reinterpret_cast<float4 *>(s_k[t])[lane] = pk4[lane];
            if (lane < 16) {
                s_v[t][lane] = pv_base[((int64_t) t * H + h_idx) * S_v + tile_col0 + lane];
            }
            if (lane == 0) {
                s_g[t] = pg_base[t * H + h_idx];
                s_b[t] = pb_base[t * H + h_idx];
            }
        }
        __syncthreads();

#pragma unroll 1
        for (int t = 0; t < n_replay; ++t) {
            const float  g_val    = s_g[t];
            const float  beta_val = s_b[t];
            const float  v_owned  = s_v[t][warp * NC + owned_c];
            const float4 kr       = reinterpret_cast<const float4 *>(s_k[t])[lane];
            float kv_shard[NC];
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                kv_shard[c] = s_shard[c].x * kr.x + s_shard[c].y * kr.y +
                              s_shard[c].z * kr.z + s_shard[c].w * kr.w;
            }
            const float kv_owned    = gdn_warp_sum4_packed(kv_shard, lane);
            const float delta_owned = (v_owned - g_val * kv_owned) * beta_val;
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float delta_col = __shfl_sync(0xffffffffU, delta_owned, c * 8);
                s_shard[c].x = fmaf(kr.x, delta_col, g_val * s_shard[c].x);
                s_shard[c].y = fmaf(kr.y, delta_col, g_val * s_shard[c].y);
                s_shard[c].z = fmaf(kr.z, delta_col, g_val * s_shard[c].z);
                s_shard[c].w = fmaf(kr.w, delta_col, g_val * s_shard[c].w);
            }
        }
        __syncthreads();
    }

    // Write the folded base state ONCE (128-bit streaming store avoids L2 weight eviction)
    if (use_deferred_in || row_in != cell_id_out) {
        float4 * dst_base_state4 = reinterpret_cast<float4 *>(dst_base_state);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            __stcs(&dst_base_state4[c * 32 + lane], s_shard[c]);
        }
    }

    // 2) Cooperatively load, L2-normalize (4x less work!), stage to SMEM, and record current round
    float * next_buf = cur_phase ? buf0 : buf1;
    float * nk_base  = next_buf;
    float * nv_base  = next_buf + v_off;
    float * ng_base  = next_buf + g_off;
    float * nb_base  = next_buf + b_off;

    const bool write_k_cta = (blockIdx.z == 0 && h_idx < (uint32_t) neqk1);

    const float * q_base = q + iq1 * sq1;
    const float * k_base = k + iq1 * sq1;
    const float * v_base = v + h_idx * sv1 + tile_col0;
    const float * b_base = beta + h_idx * sb1;
    const float * g_base = g    + h_idx * sb1;

    for (int t = warp; t < (int) n_tokens; t += 4) {
        float4 kr = reinterpret_cast<const float4 *>(k_base + t * sq2)[lane];
        float4 qr = reinterpret_cast<const float4 *>(q_base + t * sq2)[lane];
        if (sum_eps_t || l2_norm.eps >= 0.0f) {
            float sum_q = qr.x * qr.x + qr.y * qr.y + qr.z * qr.z + qr.w * qr.w;
            float sum_k = kr.x * kr.x + kr.y * kr.y + kr.z * kr.z + kr.w * kr.w;
            sum_q = warp_reduce_sum<warp_size>(sum_q);
            sum_k = warp_reduce_sum<warp_size>(sum_k);
            const float scale_q = sum_eps_t ? rsqrtf(sum_q + l2_norm.eps) : l2_norm.inverse(sum_q, S_v);
            const float scale_k = sum_eps_t ? rsqrtf(sum_k + l2_norm.eps) : l2_norm.inverse(sum_k, S_v);
            if constexpr (sum_eps_t) {
                qr.x *= scale_q; qr.y *= scale_q; qr.z *= scale_q; qr.w *= scale_q;
                kr.x *= scale_k; kr.y *= scale_k; kr.z *= scale_k; kr.w *= scale_k;
            } else {
                qr.x = l2_norm.apply(qr.x, scale_q); qr.y = l2_norm.apply(qr.y, scale_q);
                qr.z = l2_norm.apply(qr.z, scale_q); qr.w = l2_norm.apply(qr.w, scale_q);
                kr.x = l2_norm.apply(kr.x, scale_k); kr.y = l2_norm.apply(kr.y, scale_k);
                kr.z = l2_norm.apply(kr.z, scale_k); kr.w = l2_norm.apply(kr.w, scale_k);
            }
        }
        reinterpret_cast<float4 *>(s_q[t])[lane] = qr;
        reinterpret_cast<float4 *>(s_k[t])[lane] = kr;
        if (write_k_cta) {
            reinterpret_cast<float4 *>(nk_base + ((int64_t) t * neqk1 + h_idx) * S_v)[lane] = kr;
        }
        if (lane < 16) {
            const float vv = v_base[t * sv2 + lane];
            s_v[t][lane] = vv;
            nv_base[((int64_t) t * H + h_idx) * S_v + tile_col0 + lane] = vv;
        }
        if (lane == 0) {
            const float gv = GDN_EXPF(g_base[t * sb2]);
            const float bv = b_base[t * sb2];
            s_g[t] = gv;
            s_b[t] = bv;
            if (blockIdx.z == 0) {
                ng_base[t * H + h_idx] = gv;
                nb_base[t * H + h_idx] = bv;
            }
        }
    }
    __syncthreads();

    // 3) Run current verify tokens from SMEM with packed warp reductions (zero snapshot writes)
#pragma unroll 1
    for (int t = 0; t < (int) n_tokens; ++t) {
        const float  g_val    = s_g[t];
        const float  beta_val = s_b[t];
        const float  v_owned  = s_v[t][warp * NC + owned_c];
        const float4 k_reg    = reinterpret_cast<const float4 *>(s_k[t])[lane];
        float kv_shard[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            kv_shard[c] = s_shard[c].x * k_reg.x + s_shard[c].y * k_reg.y +
                          s_shard[c].z * k_reg.z + s_shard[c].w * k_reg.w;
        }
        const float kv_owned    = gdn_warp_sum4_packed(kv_shard, lane);
        const float delta_owned = (v_owned - g_val * kv_owned) * beta_val;

        const float4 q_reg = reinterpret_cast<const float4 *>(s_q[t])[lane];
        float attn_partial[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float delta_col = __shfl_sync(0xffffffffU, delta_owned, c * 8);
            s_shard[c].x = fmaf(k_reg.x, delta_col, g_val * s_shard[c].x);
            s_shard[c].y = fmaf(k_reg.y, delta_col, g_val * s_shard[c].y);
            s_shard[c].z = fmaf(k_reg.z, delta_col, g_val * s_shard[c].z);
            s_shard[c].w = fmaf(k_reg.w, delta_col, g_val * s_shard[c].w);
            attn_partial[c] = s_shard[c].x * q_reg.x + s_shard[c].y * q_reg.y +
                              s_shard[c].z * q_reg.z + s_shard[c].w * q_reg.w;
        }
        const float attn_owned = gdn_warp_sum4_packed(attn_partial, lane);
        if ((lane & 7) == 0) {
            attn_data[col0 + owned_c] = attn_owned * scale;
        }
        attn_data += S_v * H;
    }

    __syncthreads();
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        __threadfence();
        const int total_ctas = (int) (gridDim.x * gridDim.z);
        if (atomicAdd(&hdr->done_ctas, 1) == total_ctas - 1) {
            hdr->phase         = cur_phase ^ 1;
            hdr->valid         = 1;
            hdr->base_row      = cell_id_out;
            hdr->prev_n_tokens = (int) n_tokens;
            hdr->done_ctas     = 0;
        }
    }
}

static bool try_launch_gated_delta_net_deferred(
        ggml_backend_cuda_context & ctx,
        int cc,
        const float * q_d, const float * k_d, const float * v_d,
        const float * g_d, const float * b_d, const float * s_d,
        float * dst_d, float * state_d,
        int64_t S_v, int64_t H, int64_t n_tokens, int64_t n_seqs,
        int64_t sq1, int64_t sq2, int64_t sv1, int64_t sv2, int64_t sb1, int64_t sb2,
        int64_t neqk1, float scale,
        int64_t state_slot_stride, int64_t state_row_stride, int K,
        bool kda, bool keep_rs, bool has_deferred_conv,
        ggml_cuda_gdn_norm l2_norm,
        const int32_t * input_rows,
        size_t s_in_span_bytes,
        size_t state_span_bytes,
        const ggml_cuda_gated_delta_net_fused_cache * cache,
        cudaStream_t stream) {
    if (!gdn_deferred_fold_enabled() || cc < GGML_CUDA_CC_AMPERE || cc >= 890) {
        return false;
    }
    if (kda || !keep_rs || has_deferred_conv || S_v != 128 || n_seqs != 1 ||
        n_tokens < 2 || n_tokens > GDN_DEFERRED_MAX_T || K < n_tokens ||
        input_rows == nullptr || cache == nullptr || cache->data == nullptr ||
        cache->data_buffer == nullptr || cache->data_buffer != cache->input_buffer ||
        s_d == nullptr || state_d == nullptr || ctx.curr_stream_no != 0 ||
        neqk1 <= 0 || H < neqk1 || (H % neqk1) != 0 ||
        (((uintptr_t) s_d & 15U) != 0U) || (((uintptr_t) state_d & 15U) != 0U) ||
        (((uintptr_t) q_d & 15U) != 0U) || (((uintptr_t) k_d & 15U) != 0U) ||
        (sq1 & 3) != 0 || (sq2 & 3) != 0) {
        return false;
    }
    if (state_row_stride != S_v * S_v * H || state_slot_stride < state_row_stride ||
        (state_slot_stride % state_row_stride) != 0) {
        return false;
    }
    const int64_t n_cells = state_slot_stride / state_row_stride;
    const int64_t out_off = state_d - s_d;
    if (n_cells <= 0 || out_off < 0 || (out_off % state_row_stride) != 0 ||
        (out_off / state_row_stride) >= n_cells) {
        return false;
    }
    float * s_mut = state_d - out_off;
    const int cell_id_out = (int) (out_off / state_row_stride);
    const int dev = ctx.device;
    const int phys_dev = gdn_deferred_phys_dev(dev);
    if (dev < 0 || dev >= GGML_CUDA_MAX_DEVICES || phys_dev < 0) {
        return false;
    }

    const size_t new_rec_span = (size_t) K * (size_t) state_slot_stride * sizeof(float);
    // Prove the full K-plane deferred span fits strictly inside the backing buffer allocation so
    // freeing an adjacent owned allocation can never overlap by_range and retire this live state.
    void * const    buf_base = ggml_backend_buffer_get_base(cache->data_buffer);
    const size_t    buf_size = ggml_backend_buffer_get_size(cache->data_buffer);
    const uintptr_t buf_lo   = (uintptr_t) buf_base;
    const uintptr_t buf_hi   = buf_lo + buf_size;
    const uintptr_t s_lo     = (uintptr_t) s_d;
    const uintptr_t st_lo    = (uintptr_t) state_d;
    if (buf_base == nullptr || buf_hi < buf_lo ||
        s_lo < buf_lo || s_lo > buf_hi || new_rec_span > buf_hi - s_lo ||
        s_in_span_bytes > buf_hi - s_lo ||
        st_lo < buf_lo || st_lo > buf_hi || state_span_bytes > buf_hi - st_lo) {
        return false;
    }

    std::shared_ptr<gdn_deferred_rec_data> rec;
    uint64_t capture_id = 0;
    const bool capturing = gdn_deferred_get_capture_id(stream, capture_id);
    auto & ds = g_gdn_deferred[phys_dev];
    std::unique_lock<std::mutex> lock(ds.mtx);
    auto find_existing = [&]() -> int {
        int matched = 0;
        for (const auto & r : ds.recs) {
            if (r->s_base == s_d) {
                if (r->owner_buf != cache->data_buffer || r->H != H || r->neqk1 != neqk1 || r->K != K ||
                    r->state_row_stride != state_row_stride || r->state_slot_stride != state_slot_stride) {
                    return -1;
                }
                rec = r;
                matched = 1;
            } else if (gdn_deferred_range_overlaps(*r, s_mut, new_rec_span) ||
                       gdn_deferred_range_overlaps(*r, s_d, s_in_span_bytes) ||
                       gdn_deferred_range_overlaps(*r, state_d, state_span_bytes)) {
                return -1;
            }
        }
        return matched;
    };
    const int found = find_existing();
    if (found < 0) {
        return false;
    }
    if (!rec) {
        if (capturing) {
            return false;
        }
        // Maintain strict lock order (g_gdn_deferred_topology_rwlock -> ds.mtx) so first
        // registration is atomic with respect to single-GPU / TP replay epoch checks.
        lock.unlock();
        std::unique_lock<std::shared_mutex> topo_wr(g_gdn_deferred_topology_rwlock[phys_dev]);
        lock.lock();
        const int found_retry = find_existing();
        if (found_retry < 0) {
            return false;
        }
        if (!rec) {
            const size_t buf_floats = (size_t) GDN_DEFERRED_MAX_T * ((size_t) neqk1 * 128 + (size_t) H * 128 + (size_t) H * 2);
            struct reg_res_guard {
                int                dev  = -1;
                gdn_deferred_hdr * hdr  = nullptr;
                float *            buf0 = nullptr;
                float *            buf1 = nullptr;
                cudaEvent_t        ev   = nullptr;
                ~reg_res_guard() {
                    if (ev || hdr || buf0 || buf1) {
                        if (dev >= 0) {
                            ggml_cuda_set_device(dev);
                        }
                        if (ev)   { (void) cudaEventDestroy(ev); }
                        if (hdr)  { (void) cudaFree(hdr); }
                        if (buf0) { (void) cudaFree(buf0); }
                        if (buf1) { (void) cudaFree(buf1); }
                    }
                }
            } res{ dev };
            if (cudaMalloc(&res.hdr, sizeof(gdn_deferred_hdr)) != cudaSuccess ||
                cudaMemset(res.hdr, 0, sizeof(gdn_deferred_hdr)) != cudaSuccess ||
                cudaMalloc(&res.buf0, buf_floats * sizeof(float)) != cudaSuccess ||
                cudaMalloc(&res.buf1, buf_floats * sizeof(float)) != cudaSuccess ||
                cudaEventCreateWithFlags(&res.ev, cudaEventDisableTiming) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            try {
                ds.recs.reserve(ds.recs.size() + 1);
                auto new_rec = std::make_shared<gdn_deferred_rec_data>();
                auto new_ev  = std::make_shared<gdn_deferred_event>(dev, res.ev);
                res.ev       = nullptr;
                new_rec->device            = dev;
                new_rec->owner_buf         = cache->data_buffer;
                new_rec->s_base            = s_d;
                new_rec->span_bytes        = new_rec_span;
                new_rec->H                 = H;
                new_rec->neqk1             = neqk1;
                new_rec->K                 = K;
                new_rec->state_row_stride  = state_row_stride;
                new_rec->state_slot_stride = state_slot_stride;
                new_rec->hdr               = res.hdr;  res.hdr  = nullptr;
                new_rec->buf0              = res.buf0; res.buf0 = nullptr;
                new_rec->buf1              = res.buf1; res.buf1 = nullptr;
                new_rec->own_event         = std::move(new_ev);
                ds.recs.push_back(new_rec); // noexcept: capacity already reserved
                rec = std::move(new_rec);
            } catch (const std::bad_alloc &) {
                return false;
            }
            gdn_deferred_recompute_bounds(phys_dev, ds);
            // Bump capture epoch under topo_wr so any graph captured without this record's fold
            // cannot pass epoch validation and submit concurrently.
            g_gdn_deferred_reg_epoch[phys_dev].fetch_add(1, std::memory_order_release);
        }
    }

    if (capturing) {
        gdn_deferred_note_capture_rec(ds, capture_id, rec);
        lock.unlock();
    } else if (rec->last_event && rec->last_event->ev != nullptr &&
            gdn_deferred_needs_stream_wait(rec->last_stream, stream)) {
        CUDA_CHECK(cudaStreamWaitEvent(stream, rec->last_event->ev, 0));
    }

    constexpr int NC = 4;
    const dim3 grid_dims((uint32_t) H, 1, 128 / (4 * NC));
    const dim3 block_dims(32, 4, 1);
    const uint3 neqk1_magic = init_fastdiv_values(neqk1);
    const ggml_cuda_kernel_launch_params lp(grid_dims, block_dims, 0, stream);
    if (l2_norm.sum_eps) {
        ggml_cuda_kernel_launch((gated_delta_net_cuda_ilp_deferred<128, NC, true>), lp,
            q_d, k_d, v_d, g_d, b_d, s_mut, dst_d,
            H, neqk1, n_tokens, sq1, sq2, sv1, sv2, sb1, sb2,
            neqk1_magic, scale, state_row_stride, state_slot_stride, (int) n_cells, K, cell_id_out,
            l2_norm, input_rows, rec->hdr, rec->buf0, rec->buf1);
    } else {
        ggml_cuda_kernel_launch((gated_delta_net_cuda_ilp_deferred<128, NC, false>), lp,
            q_d, k_d, v_d, g_d, b_d, s_mut, dst_d,
            H, neqk1, n_tokens, sq1, sq2, sv1, sv2, sb1, sb2,
            neqk1_magic, scale, state_row_stride, state_slot_stride, (int) n_cells, K, cell_id_out,
            l2_norm, input_rows, rec->hdr, rec->buf0, rec->buf1);
    }
    if (!capturing) {
        gdn_deferred_publish_event_or_drain(*rec, rec->own_event, stream);
    }
    return true;
}

template <typename MatchFn>
static void gdn_deferred_materialize_matching(int device, MatchFn && match_fn, cudaStream_t stream, bool sync) {
    const int phys_dev = gdn_deferred_phys_dev(device);
    if (phys_dev < 0) {
        return;
    }
    bool matched_any = false;
    {
        auto & ds = g_gdn_deferred[phys_dev];
        std::lock_guard<std::mutex> lock(ds.mtx);
        uint64_t capture_id = 0;
        const bool capturing = gdn_deferred_get_capture_id(stream, capture_id);
        constexpr int NC = 4;
        for (auto & rec : ds.recs) {
            if (!match_fn(*rec)) {
                continue;
            }
            if (!matched_any) {
                ggml_cuda_set_device(device);
                matched_any = true;
            }
            if (capturing) {
                gdn_deferred_note_capture_rec(ds, capture_id, rec);
            } else if (rec->last_event && rec->last_event->ev != nullptr &&
                    gdn_deferred_needs_stream_wait(rec->last_stream, stream)) {
                CUDA_CHECK(cudaStreamWaitEvent(stream, rec->last_event->ev, 0));
            }
            const dim3 grid_dims((uint32_t) rec->H, 1, 128 / (4 * NC));
            const dim3 block_dims(32, 4, 1);
            const uint3 neqk1_magic = init_fastdiv_values(rec->neqk1);
            const ggml_cuda_kernel_launch_params lp(grid_dims, block_dims, 0, stream);
            ggml_cuda_kernel_launch((gdn_deferred_materialize_kernel<128, NC>), lp,
                const_cast<float *>(rec->s_base), rec->H, rec->neqk1, neqk1_magic,
                rec->state_row_stride, rec->state_slot_stride, rec->K,
                rec->hdr, rec->buf0, rec->buf1);
            if (!capturing) {
                gdn_deferred_publish_event_or_drain(*rec, rec->own_event, stream);
            }
        }
    }
    if (sync && matched_any) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
}

} // namespace
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

void ggml_cuda_gdn_deferred_materialize_ptr(int device, const void * ptr, size_t nbytes, cudaStream_t stream, bool sync) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (!gdn_deferred_bbox_overlaps(device, ptr, nbytes)) {
        return;
    }
    gdn_deferred_materialize_matching(
        device,
        [&](const gdn_deferred_rec_data & rec) { return gdn_deferred_range_overlaps(rec, ptr, nbytes); },
        stream, sync);
#else
    GGML_UNUSED_VARS(device, ptr, nbytes, stream, sync);
#endif
}

void ggml_cuda_gdn_deferred_materialize_ptr_2d(
        int device, const void * ptr, size_t size, size_t n_copies, size_t stride_tensor, cudaStream_t stream, bool sync) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (size == 0 || n_copies == 0) {
        return;
    }
    const size_t total_span = (n_copies - 1) * stride_tensor + size;
    if (!gdn_deferred_bbox_overlaps(device, ptr, total_span)) {
        return;
    }
    gdn_deferred_materialize_matching(
        device,
        [&](const gdn_deferred_rec_data & rec) { return gdn_deferred_range_overlaps_2d(rec, ptr, size, n_copies, stride_tensor); },
        stream, sync);
#else
    GGML_UNUSED_VARS(device, ptr, size, n_copies, stride_tensor, stream, sync);
#endif
}

bool ggml_cuda_gdn_deferred_node_overlaps_any(int device, const ggml_tensor * node) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const int phys_dev = gdn_deferred_phys_dev(device);
    if (node == nullptr || phys_dev < 0 ||
            !g_gdn_deferred_any[phys_dev].load(std::memory_order_acquire)) {
        return false;
    }
    bool bbox_hit = (node->data != nullptr &&
        gdn_deferred_bbox_overlaps(device, node->data, gdn_deferred_tensor_span_bytes(node)));
    for (int s = 0; !bbox_hit && s < GGML_MAX_SRC; ++s) {
        const ggml_tensor * src = node->src[s];
        if (src != nullptr && src->data != nullptr &&
                gdn_deferred_bbox_overlaps(device, src->data, gdn_deferred_tensor_span_bytes(src))) {
            bbox_hit = true;
        }
    }
    if (!bbox_hit) {
        return false;
    }
    auto & ds = g_gdn_deferred[phys_dev];
    std::lock_guard<std::mutex> lock(ds.mtx);
    auto exact_hit = [&](const ggml_tensor * t) -> bool {
        if (t == nullptr || t->data == nullptr) {
            return false;
        }
        const size_t nbytes = gdn_deferred_tensor_span_bytes(t);
        for (const auto & rec : ds.recs) {
            if (gdn_deferred_range_overlaps(*rec, t->data, nbytes)) {
                return true;
            }
        }
        return false;
    };
    if (exact_hit(node)) {
        return true;
    }
    for (int s = 0; s < GGML_MAX_SRC; ++s) {
        if (exact_hit(node->src[s])) {
            return true;
        }
    }
    return false;
#else
    GGML_UNUSED_VARS(device, node);
    return false;
#endif
}

void ggml_cuda_gdn_deferred_materialize_node(int device, const ggml_tensor * node, cudaStream_t stream) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (!ggml_cuda_gdn_deferred_node_overlaps_any(device, node)) {
        return;
    }
    if (node->data != nullptr) {
        ggml_cuda_gdn_deferred_materialize_ptr(device, node->data, gdn_deferred_tensor_span_bytes(node), stream, false);
    }
    for (int s = 0; s < GGML_MAX_SRC; ++s) {
        const ggml_tensor * src = node->src[s];
        if (src != nullptr && src->data != nullptr) {
            ggml_cuda_gdn_deferred_materialize_ptr(device, src->data, gdn_deferred_tensor_span_bytes(src), stream, false);
        }
    }
#else
    GGML_UNUSED_VARS(device, node, stream);
#endif
}

void ggml_cuda_gdn_deferred_invalidate_ptr(int device, const void * ptr, size_t nbytes, cudaStream_t stream, bool sync) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const int phys_dev = gdn_deferred_phys_dev(device);
    if (phys_dev < 0 || !gdn_deferred_bbox_overlaps(device, ptr, nbytes)) {
        return;
    }
    bool matched_any = false;
    {
        auto & ds = g_gdn_deferred[phys_dev];
        std::lock_guard<std::mutex> lock(ds.mtx);
        uint64_t capture_id = 0;
        const bool capturing = gdn_deferred_get_capture_id(stream, capture_id);
        for (auto & rec : ds.recs) {
            if (!gdn_deferred_range_overlaps(*rec, ptr, nbytes)) {
                continue;
            }
            if (!matched_any) {
                ggml_cuda_set_device(device);
                matched_any = true;
            }
            if (capturing) {
                gdn_deferred_note_capture_rec(ds, capture_id, rec);
            } else if (rec->last_event && rec->last_event->ev != nullptr &&
                    gdn_deferred_needs_stream_wait(rec->last_stream, stream)) {
                CUDA_CHECK(cudaStreamWaitEvent(stream, rec->last_event->ev, 0));
            }
            gdn_deferred_invalidate_kernel<<<1, 1, 0, stream>>>(rec->hdr);
            if (!capturing) {
                gdn_deferred_publish_event_or_drain(*rec, rec->own_event, stream);
            }
        }
    }
    if (sync && matched_any) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
#else
    GGML_UNUSED_VARS(device, ptr, nbytes, stream, sync);
#endif
}

void ggml_cuda_gdn_deferred_free_buffer(
        int device, ggml_backend_buffer_t buffer, const void * ptr, size_t nbytes, bool owned) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const int phys_dev = gdn_deferred_phys_dev(device);
    if (phys_dev < 0 ||
        !g_gdn_deferred_any[phys_dev].load(std::memory_order_acquire)) {
        return;
    }
    auto & ds = g_gdn_deferred[phys_dev];
    // Allocation-free retirement loop: never throws std::bad_alloc or leaves moved-from nulls in ds.recs.
    for (;;) {
        std::shared_ptr<gdn_deferred_rec_data> retired;
        std::shared_ptr<gdn_deferred_event>    ev_to_drain;
        {
            std::unique_lock<std::shared_mutex> topo_wr(g_gdn_deferred_topology_rwlock[phys_dev]);
            std::lock_guard<std::mutex> lock(ds.mtx);
            size_t match_idx = ds.recs.size();
            bool   need_materialize = false;
            for (size_t i = 0; i < ds.recs.size(); ++i) {
                const auto & rec = ds.recs[i];
                const bool by_buf   = (buffer != nullptr && rec->owner_buf == buffer);
                const bool by_range = (owned && ptr != nullptr && gdn_deferred_range_overlaps(*rec, ptr, nbytes));
                if (by_buf || by_range) {
                    match_idx = i;
                    // Destroying a registering non-owning wrapper leaves the underlying GPU
                    // allocation live for other wrappers, so fold pending snapshots into the
                    // canonical planes and fence before withdrawing the record.
                    need_materialize = (!owned && by_buf);
                    break;
                }
            }
            if (match_idx == ds.recs.size()) {
                break;
            }
            retired = std::move(ds.recs[match_idx]);
            if (match_idx + 1 != ds.recs.size()) {
                ds.recs[match_idx] = std::move(ds.recs.back());
            }
            ds.recs.pop_back();
            if (need_materialize) {
                ggml_cuda_set_device(device);
                if (retired->last_event && retired->last_event->ev != nullptr) {
                    CUDA_CHECK(cudaStreamWaitEvent(cudaStreamPerThread, retired->last_event->ev, 0));
                }
                constexpr int NC = 4;
                const dim3 grid_dims((uint32_t) retired->H, 1, 128 / (4 * NC));
                const dim3 block_dims(32, 4, 1);
                const uint3 neqk1_magic = init_fastdiv_values(retired->neqk1);
                const ggml_cuda_kernel_launch_params lp(grid_dims, block_dims, 0, cudaStreamPerThread);
                ggml_cuda_kernel_launch((gdn_deferred_materialize_kernel<128, NC>), lp,
                    const_cast<float *>(retired->s_base), retired->H, retired->neqk1, neqk1_magic,
                    retired->state_row_stride, retired->state_slot_stride, retired->K,
                    retired->hdr, retired->buf0, retired->buf1);
                CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
                retired->last_event.reset();
                retired->last_stream = nullptr;
            } else if (retired->last_event && retired->last_event->ev != nullptr) {
                ev_to_drain = retired->last_event;
            }
            gdn_deferred_recompute_bounds(phys_dev, ds);
            g_gdn_deferred_reg_epoch[phys_dev].fetch_add(1, std::memory_order_release);
        }
        // Drain the last GPU use of an owned retired record before returning to buffer teardown,
        // even if a cached graph lease still pins the record's private scratch.
        if (ev_to_drain && ev_to_drain->ev != nullptr) {
            ggml_cuda_set_device(device);
            (void) cudaEventSynchronize(ev_to_drain->ev);
        }
        ev_to_drain.reset();
        retired.reset();
    }
#else
    GGML_UNUSED_VARS(device, buffer, ptr, nbytes, owned);
#endif
}

uint64_t ggml_cuda_gdn_deferred_epoch(int device) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const int phys_dev = gdn_deferred_phys_dev(device);
    if (phys_dev < 0) {
        return 0;
    }
    return g_gdn_deferred_reg_epoch[phys_dev].load(std::memory_order_acquire);
#else
    GGML_UNUSED(device);
    return 0;
#endif
}

bool ggml_cuda_gdn_deferred_graph_blocks_concurrent_events(int device, const ggml_cgraph * cgraph, bool is_capture) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const int phys_dev = gdn_deferred_phys_dev(device);
    if (cgraph == nullptr || phys_dev < 0 || !gdn_deferred_fold_enabled()) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[device].cc;
    if (cc < GGML_CUDA_CC_AMPERE || cc >= 890) {
        return false;
    }
    // During capture on an Ampere device with deferred GDN enabled, conservatively disable
    // concurrent sibling-stream forks whenever any op that could read/write a deferred state
    // (even before first registration) is present, preventing intra-capture materializer races.
    if (is_capture) {
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            const ggml_tensor * node = cgraph->nodes[i];
            if (node == nullptr) {
                continue;
            }
            if (node->op == GGML_OP_GET_ROWS || node->op == GGML_OP_CPY ||
                    node->op == GGML_OP_DUP || node->op == GGML_OP_CONT ||
                    node->op == GGML_OP_FILL || node->op == GGML_OP_GATED_DELTA_NET) {
                return true;
            }
        }
    }
    if (!g_gdn_deferred_any[phys_dev].load(std::memory_order_acquire)) {
        return false;
    }
    auto & ds = g_gdn_deferred[phys_dev];
    std::lock_guard<std::mutex> lock(ds.mtx);
    if (ds.recs.empty()) {
        return false;
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (node == nullptr || ggml_is_empty(node)) {
            continue;
        }
        auto overlaps_any = [&](const ggml_tensor * t) -> bool {
            if (t == nullptr || t->data == nullptr) {
                return false;
            }
            const size_t nbytes = gdn_deferred_tensor_span_bytes(t);
            for (const auto & rec : ds.recs) {
                if (gdn_deferred_range_overlaps(*rec, t->data, nbytes)) {
                    return true;
                }
            }
            return false;
        };
        if (overlaps_any(node)) {
            return true;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (overlaps_any(node->src[s])) {
                return true;
            }
        }
    }
    return false;
#else
    GGML_UNUSED_VARS(device, cgraph, is_capture);
    return false;
#endif
}

void ggml_cuda_gdn_deferred_topology_lock_shared_mask(uint32_t phys_mask) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    for (int d = 0; d < GGML_CUDA_MAX_DEVICES; ++d) {
        if (phys_mask & (1u << d)) {
            g_gdn_deferred_topology_rwlock[d].lock_shared();
        }
    }
#else
    GGML_UNUSED(phys_mask);
#endif
}

void ggml_cuda_gdn_deferred_topology_unlock_shared_mask(uint32_t phys_mask) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    for (int d = GGML_CUDA_MAX_DEVICES - 1; d >= 0; --d) {
        if (phys_mask & (1u << d)) {
            g_gdn_deferred_topology_rwlock[d].unlock_shared();
        }
    }
#else
    GGML_UNUSED(phys_mask);
#endif
}

void ggml_cuda_gdn_deferred_topology_lease::lock_shared(int device) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    unlock();
    const int phys = gdn_deferred_phys_dev(device);
    if (phys >= 0) {
        g_gdn_deferred_topology_rwlock[phys].lock_shared();
        rd_mask = 1u << phys;
    }
#else
    GGML_UNUSED(device);
#endif
}

void ggml_cuda_gdn_deferred_topology_lease::lock_shared_mask(uint32_t phys_mask) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    unlock();
    ggml_cuda_gdn_deferred_topology_lock_shared_mask(phys_mask);
    rd_mask = phys_mask;
#else
    GGML_UNUSED(phys_mask);
#endif
}

void ggml_cuda_gdn_deferred_topology_lease::unlock() {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (rd_mask != 0) {
        ggml_cuda_gdn_deferred_topology_unlock_shared_mask(rd_mask);
        rd_mask = 0;
    }
#endif
}

ggml_cuda_gdn_deferred_topology_lease::~ggml_cuda_gdn_deferred_topology_lease() {
    unlock();
}

uint64_t ggml_cuda_gdn_deferred_capture_begin(int device, cudaStream_t stream) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const int phys_dev = gdn_deferred_phys_dev(device);
    if (phys_dev < 0) {
        return 0;
    }
    uint64_t capture_id = 0;
    if (!gdn_deferred_get_capture_id(stream, capture_id)) {
        return 0;
    }
    auto & ds = g_gdn_deferred[phys_dev];
    std::lock_guard<std::mutex> lock(ds.mtx);
    ds.capturing_recs.erase(capture_id);
    return capture_id;
#else
    GGML_UNUSED_VARS(device, stream);
    return 0;
#endif
}

std::shared_ptr<void> ggml_cuda_gdn_deferred_capture_commit(
        int device, const uint64_t * capture_ids, size_t n_capture_ids, bool * ok_out) noexcept {
    if (ok_out != nullptr) {
        *ok_out = true;
    }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const int phys_dev = gdn_deferred_phys_dev(device);
    if (phys_dev < 0 || capture_ids == nullptr || n_capture_ids == 0) {
        return nullptr;
    }
    try {
        std::vector<std::shared_ptr<gdn_deferred_rec_data>> touched;
        {
            auto & ds = g_gdn_deferred[phys_dev];
            std::lock_guard<std::mutex> lock(ds.mtx);
            for (size_t idx = 0; idx < n_capture_ids; ++idx) {
                const uint64_t cid = capture_ids[idx];
                if (cid == 0) {
                    continue;
                }
                auto it = ds.capturing_recs.find(cid);
                if (it == ds.capturing_recs.end()) {
                    continue;
                }
                for (auto & r : it->second) {
                    bool dup = false;
                    for (const auto & e : touched) {
                        if (e.get() == r.get()) {
                            dup = true;
                            break;
                        }
                    }
                    if (!dup) {
                        touched.push_back(std::move(r));
                    }
                }
                ds.capturing_recs.erase(it);
            }
        }
        if (touched.empty()) {
            return nullptr;
        }
        ggml_cuda_set_device(device);
        cudaEvent_t raw_ev = nullptr;
        if (cudaEventCreateWithFlags(&raw_ev, cudaEventDisableTiming) != cudaSuccess || raw_ev == nullptr) {
            (void) cudaGetLastError();
            if (ok_out != nullptr) {
                *ok_out = false;
            }
            return nullptr;
        }
        // Transfer raw_ev into RAII ownership immediately so any subsequent host allocation failure
        // destroys the CUDA event cleanly and reports failure via *ok_out without throwing.
        struct event_owner_guard {
            int         device;
            cudaEvent_t ev;
            ~event_owner_guard() {
                if (ev != nullptr) {
                    ggml_cuda_set_device(device);
                    (void) cudaEventDestroy(ev);
                }
            }
        } ev_guard{ device, raw_ev };
        auto ev_sp = std::make_shared<gdn_deferred_event>(device, raw_ev);
        ev_guard.ev = nullptr;
        auto b         = std::make_shared<gdn_deferred_graph_binding>();
        b->device      = device;
        b->phys_device = phys_dev;
        b->done_event  = std::move(ev_sp);
        b->recs        = std::move(touched);
        return b;
    } catch (const std::bad_alloc &) {
        ggml_cuda_gdn_deferred_capture_abort(device, capture_ids, n_capture_ids);
        if (ok_out != nullptr) {
            *ok_out = false;
        }
        return nullptr;
    }
#else
    GGML_UNUSED_VARS(device, capture_ids, n_capture_ids);
    return nullptr;
#endif
}

void ggml_cuda_gdn_deferred_capture_abort(
        int device, const uint64_t * capture_ids, size_t n_capture_ids) noexcept {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const int phys_dev = gdn_deferred_phys_dev(device);
    if (phys_dev < 0 || capture_ids == nullptr || n_capture_ids == 0) {
        return;
    }
    auto & ds = g_gdn_deferred[phys_dev];
    std::lock_guard<std::mutex> lock(ds.mtx);
    for (size_t idx = 0; idx < n_capture_ids; ++idx) {
        if (capture_ids[idx] != 0) {
            ds.capturing_recs.erase(capture_ids[idx]);
        }
    }
#else
    GGML_UNUSED_VARS(device, capture_ids, n_capture_ids);
#endif
}

ggml_cuda_gdn_deferred_graph_launch_guard::ggml_cuda_gdn_deferred_graph_launch_guard(
        const std::shared_ptr<void> & lease, cudaStream_t st, bool allow_sync)
    : binding(lease), stream(st), active(false), launched(false), allow_sync_on_error(allow_sync) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (!binding) {
        return;
    }
    auto * b = static_cast<gdn_deferred_graph_binding *>(binding.get());
    if (b->phys_device < 0 || b->phys_device >= GGML_CUDA_MAX_DEVICES || b->recs.empty()) {
        return;
    }
    auto & ds = g_gdn_deferred[b->phys_device];
    ds.mtx.lock();
    active = true;
    // Wait ONLY on events of records actually touched by this graph (disjoint TP contexts never wait on each other).
    for (const auto & rec : b->recs) {
        if (rec->last_event && rec->last_event->ev != nullptr &&
                gdn_deferred_needs_stream_wait(rec->last_stream, stream)) {
            CUDA_CHECK(cudaStreamWaitEvent(stream, rec->last_event->ev, 0));
        }
    }
#else
    GGML_UNUSED_VARS(lease, st, allow_sync);
#endif
}

ggml_cuda_gdn_deferred_graph_launch_guard::~ggml_cuda_gdn_deferred_graph_launch_guard() {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (!active) {
        return;
    }
    auto * b = static_cast<gdn_deferred_graph_binding *>(binding.get());
    auto & ds = g_gdn_deferred[b->phys_device];
    if (launched) {
        const cudaError_t ev_err = (b->done_event && b->done_event->ev != nullptr)
            ? cudaEventRecord(b->done_event->ev, stream)
            : cudaErrorInvalidResourceHandle;
        if (ev_err == cudaSuccess) {
            for (auto & rec : b->recs) {
                rec->last_event  = b->done_event;
                rec->last_stream = stream;
            }
        } else {
            (void) cudaGetLastError();
            if (!allow_sync_on_error) {
                // Multi-GPU TP rank: synchronizing this stream could deadlock waiting on a peer
                // rank that has not yet been submitted; surface an unrecoverable error immediately.
                ds.mtx.unlock();
                GGML_ABORT("gdn deferred completion event record failed after TP rank submission: %s",
                           cudaGetErrorString(ev_err));
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));
            for (auto & rec : b->recs) {
                rec->last_event.reset();
                rec->last_stream = nullptr;
            }
        }
    }
    ds.mtx.unlock();
#endif
}

#if !defined(GGML_USE_HIP)
// GGML_CUDA_GDN_CHUNK=N (default 16 on sm_80+; 0 = off): multi-token GATED_DELTA_NET of at least N
// tokens per sequence runs the fused chunked kernel (gdn-chunk-kernel.cuh: kkt + solve + w/u + state
// recurrence + output in one launch, fp16/bf16 tensor cores, f32 state in registers) instead of the
// ILP token recurrence. Shapes the FLA/PF2 prefill owns (one sequence, >= 508 tokens) stay there
// unless GGML_CUDA_GDN_CHUNK_FLA=1. Scalar gate, d = 128, no rollback snapshots (K == 1).
static int ggml_cuda_gdn_chunk_min_tokens() {
    static const int n = [] {
        const char * e = getenv("GGML_CUDA_GDN_CHUNK");
        const int v = e ? atoi(e) : 16;
        return v <= 0 ? 0 : std::max(v, 2);
    }();
    return n;
}

static bool ggml_cuda_gdn_chunk_shape_ok(int cc, bool kda, int K, int64_t S_v, int64_t H, int64_t H_k,
                                         int64_t n_tokens, int64_t n_seqs) {
    const int min_t = ggml_cuda_gdn_chunk_min_tokens();
    if (min_t == 0 || cc < 800 || kda || K > 1 || S_v != 128 || n_tokens < min_t || H_k <= 0 || H % H_k != 0) {
        return false;
    }
    static const bool take_fla = [] {
        const char * e = getenv("GGML_CUDA_GDN_CHUNK_FLA");
        return e != nullptr && atoi(e) != 0;
    }();
    if (!take_fla && ggml_cuda_gdn_fla_ptx_supported(cc, kda, false, S_v, H, H_k, n_tokens, n_seqs)) {
        return false;
    }
    return true;
}

static bool ggml_cuda_gdn_chunk_f16() {
    static const bool f16 = [] {
        const char * e = getenv("GGML_CUDA_GDN_CHUNK_BF16");
        return !(e != nullptr && atoi(e) != 0);
    }();
    return f16;
}

bool ggml_cuda_gdn_chunk_rms_fold() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_GDN_CHUNK_RMS");
        return e == nullptr || atoi(e) != 0;
    }();
    return on;
}

bool ggml_cuda_gdn_chunk_applies(const ggml_tensor * gdn) {
    if (gdn == nullptr || gdn->op != GGML_OP_GATED_DELTA_NET) {
        return false;
    }
    const ggml_tensor * v = gdn->src[2];
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    return ggml_cuda_gdn_chunk_shape_ok(cc, gdn->src[3]->ne[0] == v->ne[0], ggml_get_op_params_i32(gdn, 0),
                                        v->ne[0], v->ne[1], gdn->src[0]->ne[1], v->ne[2], v->ne[3]);
}
#else
bool ggml_cuda_gdn_chunk_rms_fold() { return false; }
bool ggml_cuda_gdn_chunk_applies(const ggml_tensor *) { return false; }
#endif

static void ggml_cuda_op_gated_delta_net_impl(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_gated_delta_net_fused_cache * cache) {
    ggml_tensor * src_q     = dst->src[0];
    ggml_tensor * src_k     = dst->src[1];
    ggml_tensor * src_v     = dst->src[2];
    ggml_tensor * src_g     = dst->src[3];
    ggml_tensor * src_beta  = dst->src[4];
    ggml_tensor * src_state = dst->src[5];

    GGML_TENSOR_LOCALS(int64_t, neq, src_q, ne);
    GGML_TENSOR_LOCALS(size_t , nbq, src_q, nb);
    GGML_TENSOR_LOCALS(int64_t, nek, src_k, ne);
    GGML_TENSOR_LOCALS(size_t , nbk, src_k, nb);
    GGML_TENSOR_LOCALS(int64_t, nev, src_v, ne);
    GGML_TENSOR_LOCALS(size_t,  nbv, src_v, nb);
    GGML_TENSOR_LOCALS(size_t,  nbb, src_beta, nb);

    const int64_t S_v      = nev0;
    const int64_t H        = nev1;
    const int64_t n_tokens = nev2;
    const int64_t n_seqs   = nev3;

    const bool kda = (src_g->ne[0] == S_v);

    GGML_ASSERT(neq1 == nek1);
    const int64_t neqk1 = neq1;

    const int64_t rq3 = nev3 / neq3;

#if !defined(GGML_USE_HIP)
    bool has_deferred_conv = false;
    ggml_cuda_gdn_deferred_conv deferred_conv{};
    if (auto it = ctx.gdn_deferred_convs.find(dst); it != ctx.gdn_deferred_convs.end()) {
        deferred_conv = it->second;
        ctx.gdn_deferred_convs.erase(it);
        has_deferred_conv = true;
    }
    const bool defer_q_l2 = !has_deferred_conv && ctx.gdn_deferred_l2.erase(src_q->data) != 0;
    const bool defer_k_l2 = !has_deferred_conv && ctx.gdn_deferred_l2.erase(src_k->data) != 0;
#else
    const bool has_deferred_conv = false;
    const ggml_cuda_gdn_deferred_conv deferred_conv{};
    const bool defer_q_l2 = false;
    const bool defer_k_l2 = false;
#endif
    GGML_ASSERT(defer_q_l2 == defer_k_l2);

    ggml_cuda_gdn_norm l2_norm, k_norm;
    const ggml_tensor * packed_q = src_q;
    const ggml_tensor * packed_k = src_k;
    if (has_deferred_conv) {
        l2_norm.eps        = deferred_conv.norm_eps;
        l2_norm.post_scale = deferred_conv.norm_post_scale;
        l2_norm.rms        = deferred_conv.norm_rms;
        l2_norm.sum_eps    = deferred_conv.norm_sum_eps;
    } else if (defer_q_l2) {
        packed_q = ggml_cuda_gdn_norm_input(src_q, l2_norm);
        packed_k = ggml_cuda_gdn_norm_input(src_k, k_norm);
        GGML_ASSERT(packed_q && packed_k);
        GGML_ASSERT(l2_norm.eps == k_norm.eps && l2_norm.rms == k_norm.rms && l2_norm.sum_eps == k_norm.sum_eps &&
                    l2_norm.post_scale == k_norm.post_scale);
    }

    const float * q_d = (const float *) packed_q->data;
    const float * k_d = (const float *) packed_k->data;
    const float * v_d = (const float *) src_v->data;
    const float * g_d = (const float *) src_g->data;
    const float * b_d = (const float *) src_beta->data;

    const float * s_d   = cache && cache->input_state ? cache->input_state : (const float *) src_state->data;
    const int32_t * input_rows = cache ? cache->input_rows : nullptr;
    size_t s_in_backing_span   = (cache && cache->input_state) ? cache->input_span_bytes : ggml_cuda_gdn_deferred_tensor_span_bytes(src_state);
    size_t input_rows_nbytes   = (cache && cache->input_rows)
        ? (cache->input_rows_nbytes ? cache->input_rows_nbytes : (size_t) n_seqs * sizeof(int32_t))
        : 0;
    int64_t state_row_stride   = S_v * S_v * H;
    // the GET_ROWS that gathered src[5] from the recurrent cache was skipped by the graph
    // evaluator (ggml_cuda_gdn_state_read_plan): read the source rows directly. Same floats,
    // same positions, so the launch computes exactly what it would have from the gathered copy.
    for (auto & e : ctx.gdn_state_reads) {
        if (e.gdn == dst) {
            GGML_ASSERT(!e.used);
            s_d               = e.base;
            input_rows        = e.rows;
            s_in_backing_span = e.base_nbytes;
            input_rows_nbytes = e.rows_nbytes ? e.rows_nbytes : (size_t) n_seqs * sizeof(int32_t);
            state_row_stride  = e.row_stride;
            e.used            = true;
            ctx.gdn_state_read_count++;
            break;
        }
    }
    float *       dst_d = (float *) dst->data;

    GGML_ASSERT(ggml_is_contiguous_rows(src_q));
    GGML_ASSERT(ggml_is_contiguous_rows(src_k));
    GGML_ASSERT(ggml_is_contiguous_rows(src_v));
    GGML_ASSERT(ggml_are_same_stride(src_q, src_k));
    GGML_ASSERT(src_g->ne[0] == 1 || kda);
    GGML_ASSERT(ggml_is_contiguous(src_g));
    GGML_ASSERT(ggml_is_contiguous(src_beta));
    GGML_ASSERT(ggml_is_contiguous(src_state));

    // strides in floats (beta strides used for both g and beta offset computation)
    const int64_t sq1 = packed_q->nb[1] / sizeof(float);
    int64_t sq2 = packed_q->nb[2] / sizeof(float);
    int64_t sq3 = packed_q->nb[3] / sizeof(float);
    const int64_t sv1 = nbv1 / sizeof(float);
    const int64_t sv2 = nbv2 / sizeof(float);
    const int64_t sv3 = nbv3 / sizeof(float);
    const int64_t sb1 = nbb1 / sizeof(float);
    const int64_t sb2 = nbb2 / sizeof(float);
    const int64_t sb3 = nbb3 / sizeof(float);

    const float scale = 1.0f / sqrtf((float) S_v);

    cudaStream_t stream = ctx.stream();

    // K (snapshot slot count) is op_params[0]; snap_stride (substeps per logical token, default 1) is op_params[1].
    const int K = ggml_get_op_params_i32(dst, 0);
    const int snap_stride = std::max(1, ggml_get_op_params_i32(dst, 1));
    const bool keep_rs = K > 1;

    // recurrent state -> gdn_out tail (after attention scores), or the cache when fusing
    float * state_d           = dst_d + S_v * H * n_tokens * n_seqs;
    int64_t state_slot_stride = S_v * S_v * H * n_seqs;
    if (cache != nullptr && cache->data != nullptr) {
        state_d           = cache->data;
        state_slot_stride = cache->slot_stride;
    }

    const int cc = ggml_cuda_info().devices[ctx.device].cc;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    // Materialize every non-primary-state operand before deciding deferred vs canonical launch
    // (ggml_cuda_compute_forward exempts GATED_DELTA_NET so the deferred kernel can fold its
    // own primary state, so all other operands must be checked explicitly here).
    auto materialize_tensor = [&](const ggml_tensor * t) {
        if (t != nullptr && t->data != nullptr) {
            ggml_cuda_gdn_deferred_materialize_ptr(ctx.device, t->data, ggml_cuda_gdn_deferred_tensor_span_bytes(t), stream, false);
        }
    };
    materialize_tensor(packed_q);
    if (packed_q != src_q) { materialize_tensor(src_q); }
    materialize_tensor(packed_k);
    if (packed_k != src_k) { materialize_tensor(src_k); }
    materialize_tensor(src_v);
    materialize_tensor(src_g);
    materialize_tensor(src_beta);
    const size_t attn_out_bytes = (size_t) S_v * (size_t) H * (size_t) n_tokens * (size_t) n_seqs * sizeof(float);
    ggml_cuda_gdn_deferred_materialize_ptr(ctx.device, dst_d, attn_out_bytes, stream, false);
    if (input_rows != nullptr && input_rows_nbytes > 0) {
        ggml_cuda_gdn_deferred_materialize_ptr(ctx.device, input_rows, input_rows_nbytes, stream, false);
    }
    if (cache != nullptr) {
        if (cache->rms_weight != nullptr) {
            ggml_cuda_gdn_deferred_materialize_ptr(ctx.device, cache->rms_weight, (size_t) S_v * sizeof(float), stream, false);
        }
        if (cache->rms_gate != nullptr) {
            const size_t gate_bytes = (size_t) S_v * (size_t) H * (size_t) n_tokens * (size_t) n_seqs *
                (cache->rms_gate_bf16 ? sizeof(uint16_t) : sizeof(float));
            ggml_cuda_gdn_deferred_materialize_ptr(ctx.device, cache->rms_gate, gate_bytes, stream, false);
        }
        if (cache->rms_output != nullptr) {
            ggml_cuda_gdn_deferred_materialize_ptr(ctx.device, cache->rms_output, attn_out_bytes, stream, false);
        }
    }
    if (has_deferred_conv) {
        if (deferred_conv.prefix != nullptr && deferred_conv.prefix_nbytes > 0) {
            ggml_cuda_gdn_deferred_materialize_ptr(ctx.device, deferred_conv.prefix, deferred_conv.prefix_nbytes, stream, false);
        }
        if (deferred_conv.body != nullptr && deferred_conv.body_nbytes > 0) {
            ggml_cuda_gdn_deferred_materialize_ptr(ctx.device, deferred_conv.body, deferred_conv.body_nbytes, stream, false);
        }
        if (deferred_conv.conv_weight != nullptr && deferred_conv.conv_weight_nbytes > 0) {
            ggml_cuda_gdn_deferred_materialize_ptr(ctx.device, deferred_conv.conv_weight, deferred_conv.conv_weight_nbytes, stream, false);
        }
        if (deferred_conv.conv_state_out != nullptr && deferred_conv.conv_state_out_nbytes > 0) {
            ggml_cuda_gdn_deferred_materialize_ptr(ctx.device, deferred_conv.conv_state_out, deferred_conv.conv_state_out_nbytes, stream, false);
        }
    }

    const size_t single_slot_bytes = (size_t) S_v * (size_t) S_v * (size_t) H * (size_t) n_seqs * sizeof(float);
    size_t state_span_bytes = (K > 1 && state_slot_stride > 0)
        ? ((size_t) (K - 1) * (size_t) state_slot_stride * sizeof(float) + single_slot_bytes)
        : single_slot_bytes;
    if (cache != nullptr && cache->data != nullptr && cache->data_span_bytes > state_span_bytes) {
        state_span_bytes = cache->data_span_bytes;
    }
    const size_t s_in_span_bytes = s_in_backing_span > 0
        ? s_in_backing_span
        : std::max(state_span_bytes, single_slot_bytes);
    if (snap_stride == 1 && try_launch_gated_delta_net_deferred(ctx, cc, q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
            S_v, H, n_tokens, n_seqs, sq1, sq2, sv1, sv2, sb1, sb2, neqk1, scale,
            state_slot_stride, state_row_stride, K, kda, keep_rs, has_deferred_conv,
            l2_norm, input_rows, s_in_span_bytes, state_span_bytes, cache, stream)) {
        return;
    }
    ggml_cuda_gdn_deferred_materialize_ptr(ctx.device, s_d, s_in_span_bytes, stream, false);
    if (state_d != s_d || state_span_bytes > s_in_span_bytes) {
        ggml_cuda_gdn_deferred_materialize_ptr(ctx.device, state_d, state_span_bytes, stream, false);
    }
#endif
    if (!input_rows && ggml_cuda_gdn_fla_ptx_supported(cc, kda, keep_rs, S_v, H, neqk1, n_tokens, n_seqs)) {
        ggml_cuda_gdn_fla_ptx(ctx, cc, q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                              n_tokens, H, neqk1, sq1, sq2, sq3, sv1, sv2, sv3,
                              nullptr,
                              l2_norm,
                              cache != nullptr ? cache->rms_weight : nullptr,
                              cache != nullptr ? cache->rms_gate : nullptr,
                              cache != nullptr ? cache->rms_gate_bf16 : false,
                              cache != nullptr ? cache->rms_output : nullptr,
                              cache != nullptr ? cache->rms_output_bf16 : false,
                              cache != nullptr ? cache->rms_output_int8 : false,
                              cache != nullptr ? cache->rms_output_scale : nullptr,
                              cache != nullptr ? cache->rms_eps : 0.0f,
                              cache != nullptr ? cache->rms_gate_sigmoid : false,
                              has_deferred_conv ? &deferred_conv : nullptr);
        return;
    }

#if !defined(GGML_USE_HIP)
    if (ggml_cuda_gdn_chunk_shape_ok(cc, kda, K, S_v, H, neqk1, n_tokens, n_seqs) &&
            (!has_deferred_conv || (((uintptr_t) deferred_conv.body % 16) == 0 && deferred_conv.body_row_stride % 4 == 0 &&
                                    deferred_conv.body_seq_stride % 4 == 0)) &&
            (cache == nullptr || cache->rms_output == nullptr || (!cache->rms_output_int8 && !cache->rms_gate_bf16 &&
                                                                  cache->rms_gate != nullptr)) &&
            (has_deferred_conv || (((uintptr_t) q_d % 16) == 0 && ((uintptr_t) k_d % 16) == 0 && ((uintptr_t) v_d % 16) == 0)) &&
            sq1 % 4 == 0 && sq2 % 4 == 0 && sq3 % 4 == 0 && sv1 % 4 == 0 && sv2 % 4 == 0 && sv3 % 4 == 0) {
        gdn_chunk::args ca{};
        ca.q = q_d; ca.k = k_d; ca.v = v_d; ca.g = g_d; ca.beta = b_d;
        ca.sq1 = sq1; ca.sq2 = sq2; ca.sq3 = sq3; ca.sv1 = sv1; ca.sv2 = sv2; ca.sv3 = sv3;
        ca.sb1 = sb1; ca.sb2 = sb2; ca.sb3 = sb3;
        ca.state_in = s_d; ca.in_rows = input_rows; ca.in_row_stride = state_row_stride;
        ca.state_out = state_d; ca.dst = dst_d;
        ca.H = (int) H; ca.HK = (int) neqk1; ca.n_tokens = (int) n_tokens; ca.n_seqs = (int) n_seqs; ca.rq3 = (int) rq3;
        ca.scale = scale;
        ca.norm = { l2_norm.eps, l2_norm.post_scale, l2_norm.rms, l2_norm.sum_eps };
        if (has_deferred_conv) {
            ca.cv_prefix = deferred_conv.prefix; ca.cv_body = deferred_conv.body; ca.cv_w = deferred_conv.conv_weight;
            ca.cv_state_out = deferred_conv.conv_state_out;
            ca.cv_pss = deferred_conv.prefix_seq_stride; ca.cv_bts = deferred_conv.body_row_stride;
            ca.cv_bss = deferred_conv.body_seq_stride; ca.cv_sos = deferred_conv.state_out_seq_stride;
        }
        if (cache != nullptr && cache->rms_output != nullptr) {
            ca.rms_w = cache->rms_weight; ca.rms_gate = cache->rms_gate; ca.rms_out = cache->rms_output;
            ca.rms_out_bf16 = cache->rms_output_bf16; ca.rms_gate_sigmoid = cache->rms_gate_sigmoid; ca.rms_eps = cache->rms_eps;
        }
        ggml_cuda_pool_alloc<int32_t> alias_flags(ctx.pool());
        if (input_rows != nullptr && n_seqs > 1) {
            const int64_t D = S_v * S_v * H;
            int64_t dst_row0 = INT64_MIN / 2;
            const ptrdiff_t off = state_d - s_d;
            if (off >= 0 && off % state_row_stride == 0) {
                dst_row0 = off / state_row_stride;
            }
            alias_flags.alloc(n_seqs);
            gdn_chunk::gdn_chunk_alias_fix<<<(unsigned) n_seqs, 256, 0, stream>>>(
                s_d, input_rows, state_row_stride, dst_row0, (int) n_seqs, D, (float *) src_state->data, alias_flags.get());
            CUDA_CHECK(cudaGetLastError());
            ca.alias_flags = alias_flags.get();
            ca.alias_scratch = (const float *) src_state->data;
        }
        gdn_chunk::launch(ca, stream, ggml_cuda_gdn_chunk_f16());
        CUDA_CHECK(cudaGetLastError());
        return;
    }
#endif
    GGML_ASSERT(!has_deferred_conv);

    // Long prefill with either rollback snapshots (keep_rs, K > 1) or unaligned prompt length on
    // Ampere (n_tokens % 64 != 0): run chunked FLA PTX on the aligned prefix [0 .. n_prefix - 1],
    // then step the short tail [n_prefix .. n_tokens - 1] through the ILP kernel.
    if (!input_rows && (cache == nullptr || cache->rms_output == nullptr)) {
        const int64_t n_prefix = ggml_cuda_gdn_fla_prefill_prefix_len(
            cc, kda, keep_rs ? K * snap_stride : 1, S_v, H, neqk1, n_tokens, n_seqs);
        if (n_prefix > 0 && n_prefix < n_tokens) {
            // Acquire split-FLA scratch fallibly: if the pool cannot fit the ~200 MiB
            // workspace (e.g. tight VRAM or capture planning), all partial pool allocations
            // unwind cleanly before any prefix kernel is enqueued and we fall back to the
            // full-token ILP/serial path below.
            try {
                const int64_t n_tail = n_tokens - n_prefix;
                ggml_cuda_pool_alloc<float> s_mid(ctx.pool(), (size_t) S_v * S_v * H);
                ggml_cuda_gdn_fla_ptx(ctx, cc, q_d, k_d, v_d, g_d, b_d, s_d, dst_d, s_mid.get(),
                                      n_prefix, H, neqk1, sq1, sq2, sq3, sv1, sv2, sv3,
                                      nullptr, l2_norm,
                                      nullptr, nullptr, false, nullptr, false, false, nullptr, 0.0f);

                const float * q_tail   = q_d   + n_prefix * sq2;
                const float * k_tail   = k_d   + n_prefix * sq2;
                const float * v_tail   = v_d   + n_prefix * sv2;
                const float * g_tail   = g_d   + n_prefix * sb2;
                const float * b_tail   = b_d   + n_prefix * sb2;
                float       * dst_tail = dst_d + S_v * H * n_prefix;

                if (keep_rs) {
                    if (launch_gated_delta_net_ilp<true>(q_tail, k_tail, v_tail, g_tail, b_tail, s_mid.get(), dst_tail, state_d,
                            S_v, H, n_tail, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                            sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, snap_stride, l2_norm, nullptr, state_row_stride, stream)) {
                        return;
                    }
                    launch_gated_delta_net<false, true>(q_tail, k_tail, v_tail, g_tail, b_tail, s_mid.get(), dst_tail, state_d,
                        S_v, H, n_tail, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                        sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, snap_stride, l2_norm, stream, nullptr, state_row_stride);
                } else {
                    if (launch_gated_delta_net_ilp<false>(q_tail, k_tail, v_tail, g_tail, b_tail, s_mid.get(), dst_tail, state_d,
                            S_v, H, n_tail, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                            sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, snap_stride, l2_norm, nullptr, state_row_stride, stream)) {
                        return;
                    }
                    launch_gated_delta_net<false, false>(q_tail, k_tail, v_tail, g_tail, b_tail, s_mid.get(), dst_tail, state_d,
                        S_v, H, n_tail, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                        sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, snap_stride, l2_norm, stream, nullptr, state_row_stride);
                }
                return;
            } catch (const ggml_cuda_pool_alloc_failure &) {
                // Fall back to full-token recurrent ILP/serial path.
            }
        }
    }

    // ILP kernel (multiple state columns per warp): scalar gate, S_v 128, multi-token only.
    // The FLA PTX path above already returned for the shapes it owns (n_tokens >= 512, no
    // keep_rs), so the two are mutually exclusive; keep_rs snapshots use the K-slot layout
    // (no emit_ingredients in this op) and the input state comes from src[5] or the cache
    // row (cache->input_state/input_rows), same as the serial kernel.
    if (kda) {
        if (keep_rs) {
            launch_gated_delta_net<true, true>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, snap_stride, l2_norm, stream, input_rows, state_row_stride);
        } else {
            launch_gated_delta_net<true, false>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, snap_stride, l2_norm, stream, input_rows, state_row_stride);
        }
    } else {
        if (keep_rs) {
            if (launch_gated_delta_net_ilp<true>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                    S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                    sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, snap_stride, l2_norm, input_rows, state_row_stride, stream)) {
                return;
            }
            launch_gated_delta_net<false, true>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, snap_stride, l2_norm, stream, input_rows, state_row_stride);
        } else {
            if (launch_gated_delta_net_ilp<false>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                    S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                    sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, snap_stride, l2_norm, input_rows, state_row_stride, stream)) {
                return;
            }
            launch_gated_delta_net<false, false>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, snap_stride, l2_norm, stream, input_rows, state_row_stride,
                &ctx, cache);
        }
    }
}

void ggml_cuda_op_gated_delta_net_tree(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_ABORT("tree GDN kernel not yet ported to upstream state layout");
    GGML_UNUSED(ctx);
    GGML_UNUSED(dst);
}

void ggml_cuda_op_gated_delta_net(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, nullptr);
}

void ggml_cuda_op_gated_delta_net_fused_cache(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_cuda_gated_delta_net_fused_cache cache) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, &cache);
}
