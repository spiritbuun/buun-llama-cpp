#include "common.cuh"
#include "lightning-indexer.cuh"
#include "fattn-common.cuh"
#include "convert.cuh"
#include "cp-async.cuh"

#include <algorithm>
#include <mutex>
#include <unordered_map>
#include <vector>

// the K row of key i_kv, read through the gather list when K is the ungathered source
static __device__ __forceinline__ int64_t k_row_idx(const int32_t * K_idx, int64_t i_kv) {
    return K_idx ? K_idx[i_kv] : i_kv;
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#if defined(TURING_MMA_AVAILABLE)

typedef union {
    int2 i2;
    half2 h2[2];
} half4;

// TODO add support for AMD cards via rocWMMA
#include <mma.h>
namespace wmma = nvcuda::wmma;

template <int WARPS_PER_BLOCK, int K_VECS_PER_BLOCK, int64_t N_EMBD, int64_t N_HEAD, ggml_type TYPE_K>
static __global__ void lightning_indexer_kernel_wmma(
        const float * Q, const char * K, const int32_t * K_idx, const float * W, const half * M, float * dst,
        int64_t n_stream, int64_t n_batch, int64_t n_kv,
        size_t nb1, size_t nb2, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk1, size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw2, size_t nbw3,
        size_t nbm1, size_t nbm2, size_t nbm3,
        int64_t nem1, int64_t nem3
    ) {

    constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * WARP_SIZE;
    constexpr int HEADS_PER_INNER_LOOP = 8;
    constexpr int K_EMBD_PER_INNER_LOOP = 16;
    constexpr int N_EMBD_PADDED = N_EMBD + 8;

    const int i_batch  = blockIdx.y;
    const int i_stream = blockIdx.z;
    const int i_warp   = threadIdx.y;
    const int i_lane   = threadIdx.x;
    const int tid      = i_warp * WARP_SIZE + i_lane;

    // each block processes K_VECS_PER_BLOCK K vectors
    const int start_kv = blockIdx.x * K_VECS_PER_BLOCK;

    const char  * q_base = (const char  *)                 Q + i_batch*nbq2 + i_stream*nbq3;
    const float * w_base = (const float *) ((const char *) W + i_batch*nbw1 + i_stream*nbw3);

    // phase 1 - load weights and first Q tile to shared memory

    __shared__ float w_shared[N_HEAD];
    __shared__ int2  q_shared_h[HEADS_PER_INNER_LOOP][N_EMBD_PADDED / 4];

    if (tid < N_HEAD) {
        w_shared[tid] = w_base[tid];
    }

    // total number of half4 elements in HEADS_PER_INNER_LOOP x N_EMBD Q tile
    constexpr int N_Q_TILE = HEADS_PER_INNER_LOOP * (N_EMBD / 4);
    // number of registers needed in each thread to store Q tile in thread block
    constexpr int N_Q_NEXT = (N_Q_TILE + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;

#pragma unroll
    for (int i_q = tid; i_q < N_Q_TILE; i_q += THREADS_PER_BLOCK) {
        const int i_head = i_q / (N_EMBD / 4);
        const int i_embd = i_q % (N_EMBD / 4);
        const float4 q = *(const float4 *) (q_base + i_head*nbq1 + i_embd*sizeof(float4));
        half4 q_packed;
        q_packed.h2[0] = __float22half2_rn(make_float2(q.x, q.y));
        q_packed.h2[1] = __float22half2_rn(make_float2(q.z, q.w));
        q_shared_h[i_head][i_embd] = q_packed.i2;
    }

    // phase 2 - load (and dequantize if needed) K to shared mem

    __shared__ half2 k_shared_h[K_VECS_PER_BLOCK][N_EMBD_PADDED / 4][2];

    constexpr int n_k = K_VECS_PER_BLOCK * (N_EMBD / 4);

    if constexpr (TYPE_K == GGML_TYPE_F16) {
#pragma unroll
        for (int i_k = tid; i_k < n_k; i_k += THREADS_PER_BLOCK) {
            const int i_k_vec = i_k / (N_EMBD / 4);
            const int i_embd = i_k % (N_EMBD / 4);
            const int i_kv = start_kv + i_k_vec;
            if (i_kv < n_kv) {
                const int2 * k_base = (const int2 *) ((const char *) K + k_row_idx(K_idx, i_kv)*nbk2 + i_stream*nbk3);
                *(int2*) &k_shared_h[i_k_vec][i_embd] = k_base[i_embd];
            } else {
                *(int2*) &k_shared_h[i_k_vec][i_embd] = make_int2(0, 0);
            }
        }
    } else {
        constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, half, 4>();
#pragma unroll
        for (int i_k = tid; i_k < n_k; i_k += THREADS_PER_BLOCK) {
            const int i_k_vec = i_k / (N_EMBD / 4);
            const int i_embd = i_k % (N_EMBD / 4);
            const int i_kv = start_kv + i_k_vec;
            if (i_kv < n_kv) {
                const void * k_base = (const void *) ((const char *) K + k_row_idx(K_idx, i_kv)*nbk2 + i_stream*nbk3);
                dequantize_k(k_base, &k_shared_h[i_k_vec][i_embd][0], i_embd * 4);
            } else {
                *(int2*) &k_shared_h[i_k_vec][i_embd] = make_int2(0, 0);
            }
        }
    }

    __syncthreads();

    // phase 3 - calculate lightning indexer scores

    __shared__ float qk_shared[WARPS_PER_BLOCK][HEADS_PER_INNER_LOOP][K_VECS_PER_BLOCK];

    // load K fragment
    wmma::fragment<wmma::matrix_b, HEADS_PER_INNER_LOOP, K_VECS_PER_BLOCK, K_EMBD_PER_INNER_LOOP, half, wmma::col_major> frag_k;
    wmma::load_matrix_sync(frag_k, (half*) &k_shared_h[0][i_warp * K_EMBD_PER_INNER_LOOP / 4], N_EMBD_PADDED);

    float score_k = 0.0f;

    for (int i_head_0 = 0; i_head_0 < N_HEAD; i_head_0 += HEADS_PER_INNER_LOOP) {
        const int i_head_next = i_head_0 + HEADS_PER_INNER_LOOP;

        // we don't use accumulator for anything, fill it with zeros
        wmma::fragment<wmma::accumulator, HEADS_PER_INNER_LOOP, K_VECS_PER_BLOCK, K_EMBD_PER_INNER_LOOP, float> frag_acc;
        wmma::fill_fragment(frag_acc, 0.0f);

        // load Q fragment
        wmma::fragment<wmma::matrix_a, HEADS_PER_INNER_LOOP, K_VECS_PER_BLOCK, K_EMBD_PER_INNER_LOOP, half, wmma::row_major> frag_q;
        wmma::load_matrix_sync(frag_q, (half*) &q_shared_h[0][i_warp * K_EMBD_PER_INNER_LOOP / 4], N_EMBD_PADDED);

        // preload next Q tile to registers during matrix multiplication
        float4 q_next[N_Q_NEXT];

        if (i_head_next < N_HEAD) {
#pragma unroll
            for (int i_q = tid, i_q_next = 0; i_q < N_Q_TILE; i_q += THREADS_PER_BLOCK) {
                const int i_head = i_head_next + i_q / (N_EMBD / 4);
                const int i_embd =               i_q % (N_EMBD / 4);
                q_next[i_q_next++] = *(const float4 *) (q_base + i_head*nbq1 + i_embd*sizeof(float4));
            }
        }

        // perform matrix multiplication
        wmma::mma_sync(frag_acc, frag_q, frag_k, frag_acc);
        wmma::store_matrix_sync((float*) &qk_shared[i_warp][0][0], frag_acc, K_VECS_PER_BLOCK, wmma::mem_row_major);

        // make sure all threads finished using q_shared_h so we can store next tile
        __syncthreads();

        // write preloaded Q tile to shared memory
        if (i_head_next < N_HEAD) {
#pragma unroll
            for (int i_q = tid, i_q_next = 0; i_q < N_Q_TILE; i_q += THREADS_PER_BLOCK) {
                const int i_head = i_q / (N_EMBD / 4);
                const int i_embd = i_q % (N_EMBD / 4);
                half4 q_packed;
                q_packed.h2[0] = __float22half2_rn(make_float2(q_next[i_q_next].x, q_next[i_q_next].y));
                q_packed.h2[1] = __float22half2_rn(make_float2(q_next[i_q_next].z, q_next[i_q_next].w));
                q_shared_h[i_head][i_embd] = q_packed.i2;
                ++i_q_next;
            }
        }

        // accumulate QK multiplication results from all block warps
        // (there are 256 threads in block and 256 matmul outputs)
        // TODO it will break if WARP_SIZE is not 32
        const int h = tid / K_VECS_PER_BLOCK;
        const int k = tid % K_VECS_PER_BLOCK;
        const float w_val = w_shared[i_head_0 + h];

        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < WARPS_PER_BLOCK; ++w) {
            sum += qk_shared[w][h][k];
        }

        // ReLU, weight
        sum = sum > 0.0f ? sum : 0.0f;
        sum *= w_val;

        // wait until qk_shared[0] is no longer used
        __syncthreads();

        // reuse qk_shared[0] for storing partial results
        qk_shared[0][h][k] = sum;

        // wait until all threads write their results
        __syncthreads();

        // accumulate result over heads
        if (tid < K_VECS_PER_BLOCK) {
#pragma unroll
            for (int i_head = 0; i_head < HEADS_PER_INNER_LOOP; ++i_head) {
                score_k += qk_shared[0][i_head][tid];
            }
        }

        // make sure all threads finished using qk_shared
        __syncthreads();
    }

    // phase 4 - store output to VRAM

    if (tid < K_VECS_PER_BLOCK) {
        const int i_kv = start_kv + tid;
        if (i_kv < n_kv) {
            const int64_t m_repeat = n_batch / nem1;
            const half * m_base = (const half *) ((const char *) M + (i_batch/m_repeat)*nbm1 + (i_stream%nem3)*nbm3);
            float * dst_base = (float *) ((char *) dst + i_batch*nb1 + i_stream*nb3);
            dst_base[i_kv] = score_k + __half2float(m_base[i_kv]);
        }
    }
}

#else // defined(TURING_MMA_AVAILABLE)

template <int WARPS_PER_BLOCK, int K_VECS_PER_BLOCK, int64_t N_EMBD, int64_t N_HEAD, ggml_type TYPE_K>
static __global__ void lightning_indexer_kernel_wmma(
        const float * Q, const char * K, const int32_t * K_idx, const float * W, const half * M, float * dst,
        int64_t n_stream, int64_t n_batch, int64_t n_kv,
        size_t nb1, size_t nb2, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk1, size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw2, size_t nbw3,
        size_t nbm1, size_t nbm2, size_t nbm3,
        int64_t nem1, int64_t nem3
    ) {
    GGML_UNUSED_VARS(Q, K, K_idx, W, M, dst,
        n_stream, n_batch, n_kv,
        nb1, nb2, nb3,
        nbq1, nbq2, nbq3,
        nbk1, nbk2, nbk3,
        nbw1, nbw2, nbw3,
        nem1, nem3);
    NO_DEVICE_CODE;
}

#endif // defined(TURING_MMA_AVAILABLE)
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

// tokens scored per block by the tile kernel
#define LIGHTNING_INDEXER_TILE_TOKENS 8

// TODO there is one ugly assumption used in this kernel - that WARP_SIZE is equal to 32
// thanks to that one warp operating on float4 processes whole indexer K/Q vectors
// 32 * 4 = 128 (N_EMBD)

template <int WARPS_PER_BLOCK, int K_VECS_PER_BLOCK, int64_t N_EMBD, int64_t N_HEAD, ggml_type TYPE_K>
static __global__ void lightning_indexer_kernel_vec(
        const float * Q, const char * K, const int32_t * K_idx, const float * W, const half * M, float * dst,
        int64_t n_stream, int64_t n_batch, int64_t n_kv,
        size_t nb1, size_t nb2, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk1, size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw2, size_t nbw3,
        size_t nbm1, size_t nbm2, size_t nbm3,
        int64_t nem1, int64_t nem3
    ) {

    constexpr int K_VECS_PER_WARP = K_VECS_PER_BLOCK / WARPS_PER_BLOCK;
    constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * WARP_SIZE;

    const int i_batch  = blockIdx.y;
    const int i_stream = blockIdx.z;
    const int i_warp   = threadIdx.y;
    const int i_lane   = threadIdx.x;
    const int tid      = i_warp * WARP_SIZE + i_lane;

    // each warp processes K_VECS_PER_WARP K vectors
    const int start_kv_block = blockIdx.x * K_VECS_PER_BLOCK;
    const int start_kv = start_kv_block + i_warp * K_VECS_PER_WARP;

    const char  * q_base = (const char  *)                 Q + i_batch*nbq2 + i_stream*nbq3;
    const float * w_base = (const float *) ((const char *) W + i_batch*nbw1 + i_stream*nbw3);

    // phase 1 - load (and dequantize if needed) K to registers

    float4 k_reg_f[K_VECS_PER_WARP];

    if constexpr (TYPE_K == GGML_TYPE_F32) {
        // direct copy of float4
#pragma unroll
        for (int k = 0; k < K_VECS_PER_WARP; ++k) {
            int i_kv = start_kv + k;
            if (i_kv < n_kv) {
                const float4 * k_base = (const float4 *) ((const char *) K + k_row_idx(K_idx, i_kv)*nbk2 + i_stream*nbk3);
                k_reg_f[k] = k_base[i_lane];
            } else {
                k_reg_f[k] = make_float4(0, 0, 0, 0);
            }
        }
    } else {
        // dequantize remaining types to float
        constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, float, 4>();
#pragma unroll
        for (int k = 0; k < K_VECS_PER_WARP; ++k) {
            int i_kv = start_kv + k;
            if (i_kv < n_kv) {
                const void * k_base = (const void *) ((const char *) K + k_row_idx(K_idx, i_kv)*nbk2 + i_stream*nbk3);
                dequantize_k(k_base, &k_reg_f[k], i_lane * 4);
            } else {
                k_reg_f[k] = make_float4(0, 0, 0, 0);
            }
        }
    }

    float score_k[K_VECS_PER_WARP] = { 0.0f };

    // load weights and Q only for N_HEAD_INNER heads at once to reduce shared memory usage
    constexpr int N_HEAD_INNER = N_HEAD / 4;

    for (int i_head_0 = 0; i_head_0 < N_HEAD; i_head_0 += N_HEAD_INNER) {
        // phase 2 - load weights and Q to shared memory

        __shared__ float  w_shared[N_HEAD_INNER];
        __shared__ float4 q_shared_f[N_HEAD_INNER][N_EMBD / 4];

        if (tid < N_HEAD_INNER) {
            w_shared[tid] = w_base[i_head_0 + tid];
        }

        constexpr int n_q = N_HEAD_INNER * (N_EMBD / 4);
#pragma unroll
        for (int i_q = tid; i_q < n_q; i_q += THREADS_PER_BLOCK) {
            const int i_head_inner = i_q / (N_EMBD / 4);
            const int i_head = i_head_0 + i_head_inner;
            const int i_embd = i_q % (N_EMBD / 4);
            q_shared_f[i_head_inner][i_embd] = *(const float4 *) (q_base + i_head*nbq1 + i_embd*sizeof(float4));
        }

        __syncthreads();

        // phase 3 - calculate lightning indexer scores

        for (int i_head_inner = 0; i_head_inner < N_HEAD_INNER; ++i_head_inner) {
            const float w_val = w_shared[i_head_inner];
            float qk[K_VECS_PER_WARP] = { 0.0f };

            // dot product of floats
            const float4 q_vec = q_shared_f[i_head_inner][i_lane];

#pragma unroll
            for (int k = 0; k < K_VECS_PER_WARP; ++k) {
                ggml_cuda_mad(qk[k], q_vec.x, k_reg_f[k].x);
                ggml_cuda_mad(qk[k], q_vec.y, k_reg_f[k].y);
                ggml_cuda_mad(qk[k], q_vec.z, k_reg_f[k].z);
                ggml_cuda_mad(qk[k], q_vec.w, k_reg_f[k].w);
            }

#pragma unroll
            for (int k = 0; k < K_VECS_PER_WARP; ++k) {
                float sum = warp_reduce_sum(qk[k]);

                // ReLU, weight
                if (i_lane == 0) {
                    sum = (sum > 0.0f) ? sum : 0.0f;
                    score_k[k] += sum * w_val;
                }
            }
        }

        __syncthreads();
    }

    // phase 4 - store outputs to shared memory

    __shared__ float dst_shared[K_VECS_PER_BLOCK];

    if (i_lane == 0) {
#pragma unroll
        for (int k = 0; k < K_VECS_PER_WARP; ++k) {
            dst_shared[i_warp * K_VECS_PER_WARP + k] = score_k[k];
        }
    }

    __syncthreads();

    // phase 5 - write from shared memory to VRAM in coalesced manner

    if (tid < K_VECS_PER_BLOCK) {
        int i_kv = start_kv_block + tid;
        if (i_kv < n_kv) {
            const int64_t m_repeat = n_batch / nem1;
            const half * m_base = (const half *) ((const char *) M + (i_batch/m_repeat)*nbm1 + (i_stream%nem3)*nbm3);
            float * dst_base = (float *) ((char *) dst + i_batch*nb1 + i_stream*nb3);
            dst_base[i_kv] = dst_shared[tid] + __half2float(m_base[i_kv]);
        }
    }
}

// one block scores a tile of K_VECS_PER_BLOCK keys against TOKENS_PER_BLOCK tokens: the keys are
// staged in half precision and the queries of every head in float, each thread owns KEYS_PER_THREAD
// keys for one token, a warp shares its token so the query reads are broadcasts, and every key
// element is widened once for all heads, so no dot product needs a cross thread reduction
template <int WARPS_PER_BLOCK, int K_VECS_PER_BLOCK, int64_t N_EMBD, int64_t N_HEAD, ggml_type TYPE_K>
static __global__ void lightning_indexer_kernel_tile(
        const float * Q, const char * K, const int32_t * K_idx, const float * W, const half * M, float * dst,
        int64_t n_stream, int64_t n_batch, int64_t n_kv,
        size_t nb1, size_t nb2, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk1, size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw2, size_t nbw3,
        size_t nbm1, size_t nbm2, size_t nbm3,
        int64_t nem1, int64_t nem3
    ) {

    constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * WARP_SIZE;
    constexpr int TOKENS_PER_BLOCK  = LIGHTNING_INDEXER_TILE_TOKENS;
    constexpr int KEY_LANES         = THREADS_PER_BLOCK / TOKENS_PER_BLOCK;
    constexpr int KEYS_PER_THREAD   = K_VECS_PER_BLOCK / KEY_LANES;

    static_assert(THREADS_PER_BLOCK % TOKENS_PER_BLOCK == 0, "threads must cover the token tile");
    static_assert(K_VECS_PER_BLOCK % KEY_LANES == 0, "key lanes must cover the key tile");

    const int tid         = threadIdx.y * WARP_SIZE + threadIdx.x;
    const int start_kv    = blockIdx.x * K_VECS_PER_BLOCK;
    const int start_batch = blockIdx.y * TOKENS_PER_BLOCK;
    const int i_stream    = blockIdx.z;

    const int kl      = tid % KEY_LANES;
    const int tl      = tid / KEY_LANES;
    const int i_batch = start_batch + tl;

    // Wave 16A: Bit-exact mask early-skip. In multi-stream decoding ~95% of (token, kv_pool)
    // tiles are completely masked (-inf) across streams. Check M first before touching Q/K/FMAs.
    // Wave 32: Compact per-sequence pool_mask (nem1 divides n_batch, e.g. m_repeat = B = 64)
    // eliminates 64x redundant CPU fill + H2D AND keeps M resident in Blackwell's L2 across all QSA layers.
    const int64_t m_repeat = n_batch / nem1;
    half m_reg[KEYS_PER_THREAD];
    bool has_live = false;
    if (i_batch < n_batch) {
        const half * m_base = (const half *) ((const char *) M + (i_batch/m_repeat)*nbm1 + (i_stream%nem3)*nbm3);
#pragma unroll
        for (int j = 0; j < KEYS_PER_THREAD; ++j) {
            const int i_kv = start_kv + kl + j*KEY_LANES;
            if (i_kv < n_kv) {
                const half mv = m_base[i_kv];
                m_reg[j] = mv;
                if (*reinterpret_cast<const uint16_t *>(&mv) != 0xfc00u) {
                    has_live = true;
                }
            }
        }
    }
    if (__syncthreads_or(has_live) == 0) {
        if (i_batch < n_batch) {
            float * dst_base = (float *) ((char *) dst + i_batch*nb1 + i_stream*nb3);
#pragma unroll
            for (int j = 0; j < KEYS_PER_THREAD; ++j) {
                const int i_kv = start_kv + kl + j*KEY_LANES;
                if (i_kv < n_kv) {
                    dst_base[i_kv] = -INFINITY;
                }
            }
        }
        return;
    }

    // Wave 17C: Stream N_EMBD in 2 halves (CHUNK_EMBD = N_EMBD / 2) to halve static SMEM
    // (34 KB -> 16.8 KB -> 3x CTA occupancy on Blackwell for all 4,864 tiles, including dead tiles!).
    constexpr int CHUNK_EMBD = N_EMBD / 2;
    constexpr int CHUNK_H2   = CHUNK_EMBD / 2;
    constexpr int CHUNK_4    = CHUNK_EMBD / 4;
    static_assert(N_EMBD % 8 == 0, "N_EMBD must be divisible by 8");

    // the row padding keeps the keys of consecutive threads in distinct banks
    __shared__ half2 k_shared[K_VECS_PER_BLOCK][CHUNK_H2 + 1];
    __shared__ float2 q_shared[N_HEAD][TOKENS_PER_BLOCK][CHUNK_H2];
    __shared__ float w_shared[N_HEAD][TOKENS_PER_BLOCK];

    if (tid < N_HEAD * TOKENS_PER_BLOCK) {
        const int h = tid / TOKENS_PER_BLOCK;
        const int r = tid % TOKENS_PER_BLOCK;
        w_shared[h][r] = start_batch + r < n_batch ?
            ((const float *) ((const char *) W + (start_batch + r)*nbw1 + i_stream*nbw3))[h] : 0.0f;
    }

    float qk[N_HEAD][KEYS_PER_THREAD] = { { 0.0f } };

#pragma unroll
    for (int chunk = 0; chunk < 2; ++chunk) {
        const int c4_base = chunk * CHUNK_4;

        // phase 1 - stage this half of the key tile four elements at a time, rows past n_kv are zero
#pragma unroll
        for (int i = tid; i < K_VECS_PER_BLOCK * CHUNK_4; i += THREADS_PER_BLOCK) {
            const int r  = i / CHUNK_4;
            const int c4 = i % CHUNK_4;
            const int g4 = c4_base + c4;

            half2 lo = make_half2(0.0f, 0.0f);
            half2 hi = lo;
            if (start_kv + r < n_kv) {
                const char * k_row = K + k_row_idx(K_idx, start_kv + r)*nbk2 + i_stream*nbk3;
                if constexpr (TYPE_K == GGML_TYPE_F16) {
                    lo = ((const half2 *) k_row)[2*g4 + 0];
                    hi = ((const half2 *) k_row)[2*g4 + 1];
                } else {
                    float4 v;
                    if constexpr (TYPE_K == GGML_TYPE_F32) {
                        v = ((const float4 *) k_row)[g4];
                    } else {
                        constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, float, 4>();
                        dequantize_k(k_row, &v, g4 * 4);
                    }
                    lo = make_half2(v.x, v.y);
                    hi = make_half2(v.z, v.w);
                }
            }

            k_shared[r][2*c4 + 0] = lo;
            k_shared[r][2*c4 + 1] = hi;
        }

        // phase 2 - stage this half of the queries of every head, tokens past n_batch are zero
#pragma unroll
        for (int i = tid; i < N_HEAD * TOKENS_PER_BLOCK * CHUNK_4; i += THREADS_PER_BLOCK) {
            const int h  = i / (TOKENS_PER_BLOCK * CHUNK_4);
            const int r  = (i / CHUNK_4) % TOKENS_PER_BLOCK;
            const int c4 = i % CHUNK_4;
            const int g4 = c4_base + c4;

            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (start_batch + r < n_batch) {
                v = *(const float4 *) ((const char *) Q + h*nbq1 + (start_batch + r)*nbq2 + i_stream*nbq3 + g4*sizeof(float4));
            }

            q_shared[h][r][2*c4 + 0] = make_float2(v.x, v.y);
            q_shared[h][r][2*c4 + 1] = make_float2(v.z, v.w);
        }

        __syncthreads();

        // phase 3 - float products of the widened keys for every head (skip dead threads in boundary tiles)
        if (has_live) {
#pragma unroll 8
            for (int c = 0; c < CHUNK_H2; ++c) {
                float2 k_val[KEYS_PER_THREAD];
#pragma unroll
                for (int j = 0; j < KEYS_PER_THREAD; ++j) {
                    k_val[j] = __half22float2(k_shared[kl + j*KEY_LANES][c]);
                }
#pragma unroll
                for (int h = 0; h < N_HEAD; ++h) {
                    const float2 q_val = q_shared[h][tl][c];
#pragma unroll
                    for (int j = 0; j < KEYS_PER_THREAD; ++j) {
                        qk[h][j] = fmaf(k_val[j].x, q_val.x, qk[h][j]);
                        qk[h][j] = fmaf(k_val[j].y, q_val.y, qk[h][j]);
                    }
                }
            }
        }

        if (chunk == 0) {
            __syncthreads();
        }
    }

    float score[KEYS_PER_THREAD] = { 0.0f };

    if (has_live) {
#pragma unroll
        for (int h = 0; h < N_HEAD; ++h) {
#pragma unroll
            for (int j = 0; j < KEYS_PER_THREAD; ++j) {
                score[j] += fmaxf(qk[h][j], 0.0f) * w_shared[h][tl];
            }
        }
    }

    // phase 4 - add the already-loaded mask and write, consecutive threads write consecutive keys

    if (i_batch >= n_batch) {
        return;
    }

    float * dst_base = (float *) ((char *) dst + i_batch*nb1 + i_stream*nb3);

#pragma unroll
    for (int j = 0; j < KEYS_PER_THREAD; ++j) {
        const int i_kv = start_kv + kl + j*KEY_LANES;
        if (i_kv < n_kv) {
            dst_base[i_kv] = score[j] + __half2float(m_reg[j]);
        }
    }
}

// a5 (GGML_A5_IDX_MMA, default on for sm_80+): 4-head 128-dim lightning indexer on f16 tensor cores
// with q split into f16 hi + lo so scores match the f32 tile kernel to f32 summation order.
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#define A5_IDX_TOK 32
#define A5_IDX_KEYS 64
#define A5_IDX_KT 8
#define A5_IDX_KSTRIDE 136 // halves per staged key row (128 + 8: conflict-free b-fragment reads)

static __device__ __forceinline__ void a5_mma_16816(float (&c)[4], const uint32_t (&a)[4], const uint32_t b0, const uint32_t b1) {
#if defined(TURING_MMA_AVAILABLE)
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    GGML_UNUSED_VARS(c, a, b0, b1);
    NO_DEVICE_CODE;
#endif
}

static __device__ __forceinline__ void a5_split_h2(const float2 v, uint32_t & hi, uint32_t & lo) {
    const half2 h = __floats2half2_rn(v.x, v.y);
    const float2 hf = __half22float2(h);
    const half2 l = __floats2half2_rn(v.x - hf.x, v.y - hf.y);
    hi = *reinterpret_cast<const uint32_t *>(&h);
    lo = *reinterpret_cast<const uint32_t *>(&l);
}

static __device__ __forceinline__ void a5_idx_stage_keys(half * k_buf, const char * K, const int32_t * K_idx,
        const int64_t key0, const int64_t n_kv, const size_t nbk2, const size_t nbk3, const int64_t i_stream, const int tid) {
#if defined(CP_ASYNC_AVAILABLE)
    const unsigned base = ggml_cuda_cvta_generic_to_shared(k_buf);
#pragma unroll
    for (int i = tid; i < A5_IDX_KEYS * 16; i += 256) {
        const int r = i >> 4, c = i & 15;
        if (key0 + r < n_kv) {
            cp_async_cg_16<0>(base + (r*A5_IDX_KSTRIDE + 8*c)*sizeof(half),
                (const uint4 *) (K + k_row_idx(K_idx, key0 + r)*nbk2 + i_stream*nbk3) + c);
        } else {
            *(uint4 *) (k_buf + r*A5_IDX_KSTRIDE + 8*c) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
#else
    GGML_UNUSED_VARS(k_buf, K, K_idx, key0, n_kv, nbk2, nbk3, i_stream, tid);
#endif
}

static __global__ void __launch_bounds__(256) a5_lightning_indexer_mma(
        const float * Q, const char * K, const int32_t * K_idx, const float * W, const half * M, float * dst,
        int64_t n_batch, int64_t n_kv,
        size_t nb1, size_t nb3, size_t nbq1, size_t nbq2, size_t nbq3, size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw3, size_t nbm1, size_t nbm3, int64_t nem1, int64_t nem3) {
#if defined(TURING_MMA_AVAILABLE) && defined(CP_ASYNC_AVAILABLE)
    __shared__ __align__(16) half k_s[2][A5_IDX_KEYS * A5_IDX_KSTRIDE];
    __shared__ float s_s[A5_IDX_TOK][A5_IDX_KEYS + 4];
    __shared__ float w_s[A5_IDX_TOK][4];

    const int tid  = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int64_t tok0     = (int64_t) blockIdx.y * A5_IDX_TOK;
    const int64_t i_stream = blockIdx.z;
    const int64_t m_repeat = n_batch / nem1;
    const int64_t key_base = (int64_t) blockIdx.x * A5_IDX_KT * A5_IDX_KEYS;
    const int     n_kt     = (int) min((int64_t) A5_IDX_KT, (n_kv - key_base + A5_IDX_KEYS - 1) / A5_IDX_KEYS);

    a5_idx_stage_keys(k_s[0], K, K_idx, key_base, n_kv, nbk2, nbk3, i_stream, tid);

    if (tid < A5_IDX_TOK * 4) {
        const int64_t tk = tok0 + tid / 4;
        w_s[tid / 4][tid % 4] = tk < n_batch ? ((const float *) ((const char *) W + tk*nbw1 + i_stream*nbw3))[tid % 4] : 0.0f;
    }

    uint32_t a_hi[8][4], a_lo[8][4];
    {
        const int64_t tk_a = tok0 + 4*warp + (g >> 2);
        const int64_t tk_b = tok0 + 4*warp + 2 + (g >> 2);
        const int     h    = g & 3;
        const float * qa = (const float *) ((const char *) Q + h*nbq1 + tk_a*nbq2 + i_stream*nbq3);
        const float * qb = (const float *) ((const char *) Q + h*nbq1 + tk_b*nbq2 + i_stream*nbq3);
#pragma unroll
        for (int kc = 0; kc < 8; ++kc) {
            const int d = 16*kc + 2*t;
            const float2 z = make_float2(0.0f, 0.0f);
            a5_split_h2(tk_a < n_batch ? *(const float2 *) (qa + d)     : z, a_hi[kc][0], a_lo[kc][0]);
            a5_split_h2(tk_b < n_batch ? *(const float2 *) (qb + d)     : z, a_hi[kc][1], a_lo[kc][1]);
            a5_split_h2(tk_a < n_batch ? *(const float2 *) (qa + d + 8) : z, a_hi[kc][2], a_lo[kc][2]);
            a5_split_h2(tk_b < n_batch ? *(const float2 *) (qb + d + 8) : z, a_hi[kc][3], a_lo[kc][3]);
        }
    }

    const int     e_tok = tid >> 3;
    const int     e_k0  = 8 * (tid & 7);
    const int64_t e_tk  = tok0 + e_tok;
    const half * m_row  = (const half *) ((const char *) M + (e_tk < n_batch ? e_tk / m_repeat : 0)*nbm1 + (i_stream % nem3)*nbm3);
    float * d_row       = (float *) ((char *) dst + (e_tk < n_batch ? e_tk : 0)*nb1 + i_stream*nb3);
    const bool vec_m    = (nbm1 % 16) == 0 && (nbm3 % 16) == 0 && ((uintptr_t) M % 16) == 0;
    const bool vec_d    = (nb1 % 16) == 0 && (nb3 % 16) == 0 && ((uintptr_t) dst % 16) == 0;

    for (int kt = 0; kt < n_kt; ++kt) {
        const int64_t key0 = key_base + (int64_t) kt * A5_IDX_KEYS;
        const bool full = e_tk < n_batch && key0 + e_k0 + 8 <= n_kv;
        half m_reg[8];
        if (full && vec_m) {
            *(uint4 *) m_reg = *(const uint4 *) (m_row + key0 + e_k0);
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int64_t kk = key0 + e_k0 + j;
                m_reg[j] = (e_tk < n_batch && kk < n_kv) ? m_row[kk] : __ushort_as_half(0xFC00u);
            }
        }
        bool live = false;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            live |= __half_as_ushort(m_reg[j]) != 0xFC00u;
        }
        cp_async_wait_all();
        const bool any = __syncthreads_or(live) != 0;
        if (kt + 1 < n_kt) {
            a5_idx_stage_keys(k_s[(kt + 1) & 1], K, K_idx, key0 + A5_IDX_KEYS, n_kv, nbk2, nbk3, i_stream, tid);
        }
        float out[8];
        if (any) {
            const half * k_cur = k_s[kt & 1];
#pragma unroll
            for (int nb = 0; nb < A5_IDX_KEYS / 8; ++nb) {
                float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                const half * kb = k_cur + (8*nb + g)*A5_IDX_KSTRIDE + 2*t;
#pragma unroll
                for (int kc = 0; kc < 8; ++kc) {
                    const uint32_t b0 = *(const uint32_t *) (kb + 16*kc);
                    const uint32_t b1 = *(const uint32_t *) (kb + 16*kc + 8);
                    a5_mma_16816(c, a_hi[kc], b0, b1);
                    a5_mma_16816(c, a_lo[kc], b0, b1);
                }
                const int h = g & 3;
                const int tl_a = 4*warp + (g >> 2), tl_b = tl_a + 2;
                float v0 = fmaxf(c[0], 0.0f) * w_s[tl_a][h];
                float v1 = fmaxf(c[1], 0.0f) * w_s[tl_a][h];
                float v2 = fmaxf(c[2], 0.0f) * w_s[tl_b][h];
                float v3 = fmaxf(c[3], 0.0f) * w_s[tl_b][h];
#pragma unroll
                for (int o = 4; o <= 8; o <<= 1) {
                    v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, o);
                    v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, o);
                    v2 += __shfl_xor_sync(0xFFFFFFFFu, v2, o);
                    v3 += __shfl_xor_sync(0xFFFFFFFFu, v3, o);
                }
                if (h == 0) {
                    *(float2 *) &s_s[tl_a][8*nb + 2*t] = make_float2(v0, v1);
                    *(float2 *) &s_s[tl_b][8*nb + 2*t] = make_float2(v2, v3);
                }
            }
            __syncthreads();
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                out[j] = s_s[e_tok][e_k0 + j] + __half2float(m_reg[j]);
            }
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                out[j] = -INFINITY;
            }
        }
        if (full && vec_d) {
            *(float4 *) (d_row + key0 + e_k0)     = make_float4(out[0], out[1], out[2], out[3]);
            *(float4 *) (d_row + key0 + e_k0 + 4) = make_float4(out[4], out[5], out[6], out[7]);
        } else if (e_tk < n_batch) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (key0 + e_k0 + j < n_kv) {
                    d_row[key0 + e_k0 + j] = out[j];
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(Q, K, K_idx, W, M, dst, n_batch, n_kv, nb1, nb3, nbq1, nbq2, nbq3, nbk2, nbk3, nbw1, nbw3, nbm1, nbm3, nem1, nem3);
    NO_DEVICE_CODE;
#endif
}

static bool a5_idx_mma_enabled() {
    static const bool v = []() { const char * e = getenv("GGML_A5_IDX_MMA"); return e == nullptr || atoi(e) != 0; }();
    return v;
}
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

#ifndef GGML_USE_MUSA
// Wave 39: Sparse active-tile bypass for lightning_indexer -> register_top_k_select.
// Scans the compact per-sequence F16 pool_mask [n_pool, nem1] once per step to build a dense
// list of live 64-pool tiles per sequence, then runs lightning_indexer ONLY on live tiles
// (skipping ~97% dead CTAs and ~130 MB/layer of -INFINITY DRAM writes).

static __device__ __forceinline__ int idx_sparse_block_excl_sum_256(int val, int * warp_sums, int & total) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    int x = val;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int y = __shfl_up_sync(0xFFFFFFFFU, x, off);
        if (lane >= off) {
            x += y;
        }
    }
    if (lane == 31) {
        warp_sums[warp] = x;
    }
    __syncthreads();
    if (warp == 0) {
        int w = (lane < 8) ? warp_sums[lane] : 0;
#pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const int y = __shfl_up_sync(0xFFFFFFFFU, w, off);
            if (lane >= off) {
                w += y;
            }
        }
        if (lane < 8) {
            warp_sums[lane] = w;
        }
    }
    __syncthreads();
    total = warp_sums[7];
    const int w_off = (warp > 0) ? warp_sums[warp - 1] : 0;
    return w_off + x - val;
}

static __global__ void __launch_bounds__(256) idx_sparse_build_scan_kernel(
        const half * __restrict__ M,
        const int64_t n_pool,
        const int64_t n_tiles,
        const size_t  nbm1,
        int32_t * __restrict__ live_tile_ids,
        int32_t * __restrict__ live_tile_cnt) {
    __shared__ uint8_t s_live[2048];
    __shared__ int     s_wsums[8];

    const int s    = blockIdx.x;
    const int t    = threadIdx.x;
    const int warp = t >> 5;
    const int lane = t & 31;
    const half * __restrict__ m_row = (const half *) ((const char *) M + (int64_t) s * nbm1);
    const bool aligned4 = ((((uintptr_t) m_row) & 3u) == 0u);

    for (int tile_base = 0; tile_base < (int) n_tiles; tile_base += 8) {
        const int tile = tile_base + warp;
        bool is_live = false;
        if (tile < (int) n_tiles) {
            const int c0 = (tile << 6) + (lane << 1);
            if (c0 + 1 < (int) n_pool) {
                if (aligned4) {
                    const uint32_t h2 = *reinterpret_cast<const uint32_t *>(m_row + c0);
                    is_live = ((h2 & 0xFFFFu) != 0xfc00u) || ((h2 >> 16) != 0xfc00u);
                } else {
                    const uint16_t a = *reinterpret_cast<const uint16_t *>(m_row + c0);
                    const uint16_t b = *reinterpret_cast<const uint16_t *>(m_row + c0 + 1);
                    is_live = (a != 0xfc00u) || (b != 0xfc00u);
                }
            } else if (c0 < (int) n_pool) {
                is_live = (*reinterpret_cast<const uint16_t *>(m_row + c0) != 0xfc00u);
            }
        }
        const uint32_t mask = __ballot_sync(0xFFFFFFFFU, is_live);
        if (lane == 0 && tile < (int) n_tiles) {
            s_live[tile] = (mask != 0u) ? 1u : 0u;
        }
    }
    __syncthreads();

    int running = 0;
    int32_t * __restrict__ dst_row = live_tile_ids + (int64_t) s * n_tiles;
    for (int base = 0; base < (int) n_tiles; base += 256) {
        const int idx = base + t;
        const int v   = (idx < (int) n_tiles) ? (int) s_live[idx] : 0;
        int chunk_tot = 0;
        const int excl = idx_sparse_block_excl_sum_256(v, s_wsums, chunk_tot);
        if (v) {
            dst_row[running + excl] = idx;
        }
        running += chunk_tot;
        __syncthreads();
    }
    if (t == 0) {
        live_tile_cnt[s] = running;
    }
}

static __global__ void __launch_bounds__(256) idx_sparse_build_pack_kernel(
        const int32_t * __restrict__ live_tile_ids,
        const int32_t * __restrict__ live_tile_cnt,
        const int64_t nem1,
        const int64_t n_tiles,
        int32_t  * __restrict__ seq_tile_off,
        uint32_t * __restrict__ work_item_packed) {
    __shared__ int s_cnt[256];
    __shared__ int s_off[256];
    __shared__ int s_wsums[8];

    const int t = threadIdx.x;
    const int c = (t < (int) nem1) ? live_tile_cnt[t] : 0;
    int total = 0;
    const int off = idx_sparse_block_excl_sum_256(c, s_wsums, total);
    if (t < (int) nem1) {
        s_cnt[t] = c;
        s_off[t] = off;
        seq_tile_off[t] = off;
    }
    if (t == 0) {
        seq_tile_off[nem1] = total;
    }
    __syncthreads();

    for (int s = 0; s < (int) nem1; ++s) {
        const int base = s_off[s];
        const int cnt  = s_cnt[s];
        const int32_t * __restrict__ src_row = live_tile_ids + (int64_t) s * n_tiles;
        for (int j = t; j < cnt; j += 256) {
            work_item_packed[base + j] = ((uint32_t) s << 16) | (uint32_t) src_row[j];
        }
    }
}

template <int WARPS_PER_BLOCK, int K_VECS_PER_BLOCK, int64_t N_EMBD, int64_t N_HEAD, ggml_type TYPE_K>
static __global__ void lightning_indexer_kernel_tile_sparse(
        const float * Q, const char * K, const int32_t * K_idx, const float * W, const half * M, float * dst,
        int64_t n_batch, int64_t n_kv,
        size_t nb1,
        size_t nbq1, size_t nbq2,
        size_t nbk2,
        size_t nbw1,
        size_t nbm1,
        int64_t nem1, int64_t m_repeat,
        const int32_t  * __restrict__ seq_tile_off,
        const uint32_t * __restrict__ work_item_packed) {
    constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * WARP_SIZE;
    constexpr int TOKENS_PER_BLOCK  = LIGHTNING_INDEXER_TILE_TOKENS;
    constexpr int KEY_LANES         = THREADS_PER_BLOCK / TOKENS_PER_BLOCK;
    constexpr int KEYS_PER_THREAD   = K_VECS_PER_BLOCK / KEY_LANES;
    constexpr int CHUNK_EMBD        = N_EMBD / 2;
    constexpr int CHUNK_H2          = CHUNK_EMBD / 2;
    constexpr int CHUNK_4           = CHUNK_EMBD / 4;

    __shared__ half2  k_shared[K_VECS_PER_BLOCK][CHUNK_H2 + 1];
    __shared__ float2 q_shared[N_HEAD][TOKENS_PER_BLOCK][CHUNK_H2];
    __shared__ float  w_shared[N_HEAD][TOKENS_PER_BLOCK];

    const int tid = threadIdx.y * WARP_SIZE + threadIdx.x;
    const int kl  = tid % KEY_LANES;
    const int tl  = tid / KEY_LANES;

    const int total_seq_tiles   = seq_tile_off[nem1];
    const int tok_tiles_per_seq = (int) (m_repeat / TOKENS_PER_BLOCK);
    const int total_work        = total_seq_tiles * tok_tiles_per_seq;

    for (int w_idx = blockIdx.x; w_idx < total_work; w_idx += gridDim.x) {
        const int      seq_tile_i = w_idx / tok_tiles_per_seq;
        const int      sub_tok    = w_idx - seq_tile_i * tok_tiles_per_seq;
        const uint32_t packed     = work_item_packed[seq_tile_i];
        const int      s_idx      = (int) (packed >> 16);
        const int      kv_tile    = (int) (packed & 0xFFFFu);

        const int start_kv    = kv_tile * K_VECS_PER_BLOCK;
        const int start_batch = s_idx * (int) m_repeat + sub_tok * TOKENS_PER_BLOCK;
        const int i_batch     = start_batch + tl;

        half m_reg[KEYS_PER_THREAD];
        bool has_live = false;
        if (i_batch < n_batch) {
            const half * m_base = (const half *) ((const char *) M + (int64_t) s_idx * nbm1);
#pragma unroll
            for (int j = 0; j < KEYS_PER_THREAD; ++j) {
                const int i_kv = start_kv + kl + j * KEY_LANES;
                if (i_kv < n_kv) {
                    const half mv = m_base[i_kv];
                    m_reg[j] = mv;
                    if (*reinterpret_cast<const uint16_t *>(&mv) != 0xfc00u) {
                        has_live = true;
                    }
                }
            }
        }

        if (tid < N_HEAD * TOKENS_PER_BLOCK) {
            const int h = tid / TOKENS_PER_BLOCK;
            const int r = tid % TOKENS_PER_BLOCK;
            w_shared[h][r] = (start_batch + r < n_batch)
                ? ((const float *) ((const char *) W + (start_batch + r) * nbw1))[h]
                : 0.0f;
        }

        float qk[N_HEAD][KEYS_PER_THREAD] = { { 0.0f } };

#pragma unroll
        for (int chunk = 0; chunk < 2; ++chunk) {
            const int c4_base = chunk * CHUNK_4;

#pragma unroll
            for (int i = tid; i < K_VECS_PER_BLOCK * CHUNK_4; i += THREADS_PER_BLOCK) {
                const int r  = i / CHUNK_4;
                const int c4 = i % CHUNK_4;
                const int g4 = c4_base + c4;

                half2 lo = make_half2(0.0f, 0.0f);
                half2 hi = lo;
                if (start_kv + r < n_kv) {
                    const char * k_row = K + k_row_idx(K_idx, start_kv + r) * nbk2;
                    lo = ((const half2 *) k_row)[2 * g4 + 0];
                    hi = ((const half2 *) k_row)[2 * g4 + 1];
                }

                k_shared[r][2 * c4 + 0] = lo;
                k_shared[r][2 * c4 + 1] = hi;
            }

#pragma unroll
            for (int i = tid; i < N_HEAD * TOKENS_PER_BLOCK * CHUNK_4; i += THREADS_PER_BLOCK) {
                const int h  = i / (TOKENS_PER_BLOCK * CHUNK_4);
                const int r  = (i / CHUNK_4) % TOKENS_PER_BLOCK;
                const int c4 = i % CHUNK_4;
                const int g4 = c4_base + c4;

                float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (start_batch + r < n_batch) {
                    v = *(const float4 *) ((const char *) Q + h * nbq1 + (start_batch + r) * nbq2 + g4 * sizeof(float4));
                }

                q_shared[h][r][2 * c4 + 0] = make_float2(v.x, v.y);
                q_shared[h][r][2 * c4 + 1] = make_float2(v.z, v.w);
            }

            __syncthreads();

            if (has_live) {
#pragma unroll 8
                for (int c = 0; c < CHUNK_H2; ++c) {
                    float2 k_val[KEYS_PER_THREAD];
#pragma unroll
                    for (int j = 0; j < KEYS_PER_THREAD; ++j) {
                        k_val[j] = __half22float2(k_shared[kl + j * KEY_LANES][c]);
                    }
#pragma unroll
                    for (int h = 0; h < N_HEAD; ++h) {
                        const float2 q_val = q_shared[h][tl][c];
#pragma unroll
                        for (int j = 0; j < KEYS_PER_THREAD; ++j) {
                            qk[h][j] = fmaf(k_val[j].x, q_val.x, qk[h][j]);
                            qk[h][j] = fmaf(k_val[j].y, q_val.y, qk[h][j]);
                        }
                    }
                }
            }

            if (chunk == 0) {
                __syncthreads();
            }
        }

        if (i_batch < n_batch) {
            float score[KEYS_PER_THREAD] = { 0.0f };
            if (has_live) {
#pragma unroll
                for (int h = 0; h < N_HEAD; ++h) {
#pragma unroll
                    for (int j = 0; j < KEYS_PER_THREAD; ++j) {
                        score[j] += fmaxf(qk[h][j], 0.0f) * w_shared[h][tl];
                    }
                }
            }
            float * dst_base = (float *) ((char *) dst + i_batch * nb1);
#pragma unroll
            for (int j = 0; j < KEYS_PER_THREAD; ++j) {
                const int i_kv = start_kv + kl + j * KEY_LANES;
                if (i_kv < n_kv) {
                    dst_base[i_kv] = score[j] + __half2float(m_reg[j]);
                }
            }
        }
        // Warp 0 must not refill w_shared for the next work item while
        // another warp is still applying this item's weights.
        __syncthreads();
    }
}

struct idx_sparse_ctx_state {
    void *   buf              = nullptr;
    size_t   cap              = 0;
    bool     used_in_graph    = false;
    std::vector<void *> retired;

    // Last scanned pool_mask within current graph eval (reused across all 10 QSA layers).
    const ggml_tensor * cached_mask_ptr = nullptr;
    int64_t      cached_n_pool   = 0;
    int64_t      cached_nem1     = 0;
    size_t       cached_nbm1     = 0;

    // Active score tensor metadata published for the immediately following GGML_OP_TOP_K.
    const void * score_ptr     = nullptr;
    int64_t      score_n_pool  = 0;
    int64_t      score_n_batch = 0;
    int64_t      score_n_tiles = 0;
    int64_t      score_m_rep   = 0;
    int32_t *    live_tile_ids = nullptr;
    int32_t *    live_tile_cnt = nullptr;
    int32_t *    seq_tile_off  = nullptr;
    uint32_t *   work_packed   = nullptr;
};

static std::mutex g_idx_sparse_mu;
static std::unordered_map<const ggml_backend_cuda_context *, idx_sparse_ctx_state> g_idx_sparse_map;

static bool idx_sparse_ensure_buf(idx_sparse_ctx_state & st, size_t nbytes, bool capturing, cudaStream_t stream) {
    if (st.buf != nullptr && st.cap >= nbytes) {
        if (capturing) {
            st.used_in_graph = true;
        }
        return true;
    }
    if (capturing) {
        return false;
    }
    size_t alloc_bytes = std::max(nbytes, size_t(512 * 1024));
    if (st.cap > 0) {
        alloc_bytes = std::max(alloc_bytes, st.cap * 2);
    }
    void * new_ptr = nullptr;
    if (cudaMalloc(&new_ptr, alloc_bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (st.buf != nullptr) {
        if (st.used_in_graph) {
            st.retired.push_back(st.buf);
        } else {
            (void) cudaStreamSynchronize(stream);
            (void) cudaFree(st.buf);
        }
    }
    st.buf           = new_ptr;
    st.cap           = alloc_bytes;
    st.used_in_graph = false;
    return true;
}
#endif // !GGML_USE_MUSA

void ggml_cuda_invalidate_idx_sparse_meta(const ggml_backend_cuda_context & ctx) {
#ifndef GGML_USE_MUSA
    std::lock_guard<std::mutex> lock(g_idx_sparse_mu);
    auto it = g_idx_sparse_map.find(&ctx);
    if (it != g_idx_sparse_map.end()) {
        it->second.cached_mask_ptr = nullptr;
        it->second.score_ptr       = nullptr;
    }
#else
    GGML_UNUSED(ctx);
#endif
}

void ggml_cuda_release_idx_sparse_meta(const ggml_backend_cuda_context & ctx) {
#ifndef GGML_USE_MUSA
    std::lock_guard<std::mutex> lock(g_idx_sparse_mu);
    auto it = g_idx_sparse_map.find(&ctx);
    if (it != g_idx_sparse_map.end()) {
        if (it->second.buf != nullptr) {
            (void) cudaFree(it->second.buf);
            it->second.buf = nullptr;
            it->second.cap = 0;
        }
        for (void * ptr : it->second.retired) {
            if (ptr != nullptr) {
                (void) cudaFree(ptr);
            }
        }
        it->second.retired.clear();
        g_idx_sparse_map.erase(it);
    }
#else
    GGML_UNUSED(ctx);
#endif
}

bool ggml_cuda_lookup_idx_sparse_meta(
        const ggml_backend_cuda_context & ctx, const void * score_ptr, int64_t n_pool, int64_t n_batch,
        ggml_cuda_idx_sparse_view & out) {
#ifndef GGML_USE_MUSA
    std::lock_guard<std::mutex> lock(g_idx_sparse_mu);
    auto it = g_idx_sparse_map.find(&ctx);
    if (it != g_idx_sparse_map.end()) {
        auto & st = it->second;
        if (st.score_ptr == score_ptr && st.score_n_pool == n_pool && st.score_n_batch == n_batch &&
                st.live_tile_ids != nullptr && st.live_tile_cnt != nullptr) {
            // Only the immediate TOP_K may consume these scores. Its buffer
            // can be recycled for an unrelated same-shaped tensor later.
            st.score_ptr      = nullptr;
            out.live_tile_ids = st.live_tile_ids;
            out.live_tile_cnt = st.live_tile_cnt;
            out.n_tiles       = st.score_n_tiles;
            out.m_repeat      = st.score_m_rep;
            return true;
        }
    }
#else
    GGML_UNUSED(ctx); GGML_UNUSED(score_ptr); GGML_UNUSED(n_pool); GGML_UNUSED(n_batch); GGML_UNUSED(out);
#endif
    return false;
}

#define LIGHTNING_INDEXER_CASE(lightning_indexer_kernel, n_embd, n_head, K, type_K)         \
    if (K->type == (type_K)) {                                                              \
        lightning_indexer_kernel<WARPS_PER_BLOCK, K_VECS_PER_BLOCK, n_embd, n_head, type_K> \
            <<<grid, block, 0, ctx.stream()>>>(                                             \
            q_d, k_d, k_idx_d, w_d, m_d, dst_d,                                             \
            n_stream, n_batch, n_kv,                                                        \
            nb1, nb2, nb3,                                                                  \
            nbq1, nbq2, nbq3,                                                               \
            nbk1, k_nb2, nbk3,                                                             \
            nbw1, nbw2, nbw3,                                                               \
            nbm1, nbm2, nbm3,                                                               \
            nem1, nem3                                                                      \
        );                                                                                  \
    } else

void ggml_cuda_lightning_indexer(ggml_backend_cuda_context & ctx, ggml_tensor * dst, bool sparse_bypass) {
#ifndef GGML_USE_MUSA
    if (!sparse_bypass) {
        std::lock_guard<std::mutex> lock(g_idx_sparse_mu);
        auto it = g_idx_sparse_map.find(&ctx);
        if (it != g_idx_sparse_map.end()) {
            it->second.score_ptr = nullptr;
        }
    }
#endif
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * w = dst->src[2]; // weights
    const ggml_tensor * m = dst->src[3]; // mask

    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(  q->type == GGML_TYPE_F32);
    GGML_ASSERT(  w->type == GGML_TYPE_F32);
    GGML_ASSERT(  m->type == GGML_TYPE_F16);

    GGML_TENSOR_LOCALS(int64_t, neq,  q, ne)
    GGML_TENSOR_LOCALS(size_t,  nbq,  q, nb)
    GGML_TENSOR_LOCALS(int64_t, nek,  k, ne)
    GGML_TENSOR_LOCALS(size_t,  nbk,  k, nb)
    GGML_TENSOR_LOCALS(int64_t, new,  w, ne)
    GGML_TENSOR_LOCALS(size_t,  nbw,  w, nb)
    GGML_TENSOR_LOCALS(int64_t, nem,  m, ne)
    GGML_TENSOR_LOCALS(size_t,  nbm,  m, nb)
    GGML_TENSOR_LOCALS(int64_t, ne, dst, ne)
    GGML_TENSOR_LOCALS(size_t,  nb, dst, nb)

    // input tensor rows must be contiguous
    GGML_ASSERT(nbq0 == ggml_type_size(q->type));
    GGML_ASSERT(nbk0 == ggml_type_size(k->type));
    GGML_ASSERT(nbw0 == ggml_type_size(w->type));
    GGML_ASSERT(nbm0 == ggml_type_size(m->type));

    // dst cannot be transposed or permuted
    GGML_ASSERT(nb0 == sizeof(float));
    GGML_ASSERT(nb0 <= nb1);
    GGML_ASSERT(nb1 <= nb2);
    GGML_ASSERT(nb2 <= nb3);

    const int n_embd   = q->ne[0];
    const int n_head   = q->ne[1];
    const int n_batch  = q->ne[2];
    const int n_stream = q->ne[3];
    const int n_kv     = k->ne[2];

    // a key gather the graph deferred to us (see ggml_cuda_defer_lightning_k_gather): read the
    // rows of its source through its index list, which skips the materialized copy
    const int32_t * k_idx_d = nullptr;
    size_t k_nb2 = nbk2;
    if (k->op == GGML_OP_RESHAPE && k->src[0]->op == GGML_OP_GET_ROWS && ctx.lightning_deferred_k.erase(k->src[0]->data) != 0) {
        const ggml_tensor * gather = k->src[0];
        k       = gather->src[0];
        k_idx_d = (const int32_t *) gather->src[1]->data;
        k_nb2   = k->nb[1];
    }

    const float *   q_d = (const float *)   q->data;
    const char  *   k_d = (const char  *)   k->data;
    const float *   w_d = (const float *)   w->data;
    const half  *   m_d = (const half  *)   m->data;
    float       * dst_d = (      float *) dst->data;

    const int device = ggml_cuda_get_device();
    const int cc     = ggml_cuda_info().devices[device].cc;

    if (n_embd == 128 && n_head == 64) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        if (GGML_CUDA_CC_IS_NVIDIA(cc) && turing_mma_available(cc) && k->type != GGML_TYPE_F32 && k->type != GGML_TYPE_BF16) {
            // use wmma kernel
            constexpr int K_VECS_PER_BLOCK = 32;
            constexpr int WARPS_PER_BLOCK = 8;

            dim3 block(32, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_wmma, 128, 64, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_wmma, 128, 64, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_wmma, 128, 64, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_wmma, 128, 64, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_wmma, 128, 64, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_wmma, 128, 64, k, GGML_TYPE_Q8_0)
            GGML_ABORT("fatal error");
        } else {
#else // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        {
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
            // use vector kernel
            constexpr int K_VECS_PER_WARP = 8;
            constexpr int WARPS_PER_BLOCK = 8;
            constexpr int K_VECS_PER_BLOCK = K_VECS_PER_WARP * WARPS_PER_BLOCK;

            dim3 block(32, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q8_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_BF16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_F32)
            GGML_ABORT("fatal error");
        }
    } else if (n_embd == 128 && n_head == 32) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        if (GGML_CUDA_CC_IS_NVIDIA(cc) && turing_mma_available(cc) && k->type != GGML_TYPE_F32 && k->type != GGML_TYPE_BF16) {
            // use wmma kernel
            constexpr int K_VECS_PER_BLOCK = 32;
            constexpr int WARPS_PER_BLOCK = 8;

            dim3 block(32, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_wmma, 128, 32, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_wmma, 128, 32, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_wmma, 128, 32, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_wmma, 128, 32, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_wmma, 128, 32, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_wmma, 128, 32, k, GGML_TYPE_Q8_0)
            GGML_ABORT("fatal error");
        } else {
#else // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        {
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
            // use vector kernel
            constexpr int K_VECS_PER_WARP = 8;
            constexpr int WARPS_PER_BLOCK = 8;
            constexpr int K_VECS_PER_BLOCK = K_VECS_PER_WARP * WARPS_PER_BLOCK;

            dim3 block(32, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q8_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_BF16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_F32)
            GGML_ABORT("fatal error");
        }
#ifndef GGML_USE_MUSA
    // MUSA archs 21 and 22 cap static shared memory at 28 KB, below what the tile kernel stages
    } else if (n_embd == 128 && n_head == 4 && n_batch >= LIGHTNING_INDEXER_TILE_TOKENS) {
        // too few heads for a wmma tile, the tile kernel shares the keys across the tokens
        constexpr int WARPS_PER_BLOCK = 8;
        constexpr int K_VECS_PER_BLOCK = 64;

        dim3 block(32, WARPS_PER_BLOCK);
        int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
        int num_batch_blocks = (n_batch + LIGHTNING_INDEXER_TILE_TOKENS - 1) / LIGHTNING_INDEXER_TILE_TOKENS;

        if (sparse_bypass && k->type == GGML_TYPE_F16 && n_stream == 1 && nem3 == 1 &&
                nem1 > 0 && nem1 <= 256 && (n_batch % nem1) == 0 && ((n_batch / nem1) % LIGHTNING_INDEXER_TILE_TOKENS) == 0 &&
                n_kv > 0 && n_kv <= 131072 && num_kv_blocks <= 2048) {
            const int64_t m_repeat = n_batch / nem1;
            const size_t  n_tiles  = (size_t) num_kv_blocks;
            const size_t  off_ids  = 0;
            const size_t  sz_ids   = ((size_t) nem1 * n_tiles * sizeof(int32_t) + 255u) & ~size_t(255u);
            const size_t  off_cnt  = off_ids + sz_ids;
            const size_t  sz_cnt   = (((size_t) nem1 + 1u) * sizeof(int32_t) + 255u) & ~size_t(255u);
            const size_t  off_soff = off_cnt + sz_cnt;
            const size_t  sz_soff  = (((size_t) nem1 + 1u) * sizeof(int32_t) + 255u) & ~size_t(255u);
            const size_t  off_pack = off_soff + sz_soff;
            const size_t  sz_pack  = ((size_t) nem1 * n_tiles * sizeof(uint32_t) + 255u) & ~size_t(255u);
            const size_t  tot_bytes = off_pack + sz_pack;

            cudaStream_t stream = ctx.stream();
            cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
            const bool capturing = ctx.external_capture ||
                (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
                 cap_status != cudaStreamCaptureStatusNone);

            int32_t  * live_tile_ids = nullptr;
            int32_t  * live_tile_cnt = nullptr;
            int32_t  * seq_tile_off  = nullptr;
            uint32_t * work_packed   = nullptr;
            bool need_scan = true;
            bool ready = false;
            {
                std::lock_guard<std::mutex> lock(g_idx_sparse_mu);
                auto & st = g_idx_sparse_map[&ctx];
                if (idx_sparse_ensure_buf(st, tot_bytes, capturing, stream)) {
                    char * base = (char *) st.buf;
                    live_tile_ids = (int32_t  *) (base + off_ids);
                    live_tile_cnt = (int32_t  *) (base + off_cnt);
                    seq_tile_off  = (int32_t  *) (base + off_soff);
                    work_packed   = (uint32_t *) (base + off_pack);
                    need_scan = capturing || !(m->flags & GGML_TENSOR_FLAG_INPUT) ||
                        st.cached_mask_ptr != m || st.cached_n_pool != n_kv ||
                        st.cached_nem1 != nem1 || st.cached_nbm1 != nbm1;
                    st.cached_mask_ptr = m;
                    st.cached_n_pool   = n_kv;
                    st.cached_nem1     = nem1;
                    st.cached_nbm1     = nbm1;
                    st.score_ptr       = dst->data;
                    st.score_n_pool    = n_kv;
                    st.score_n_batch   = n_batch;
                    st.score_n_tiles   = (int64_t) num_kv_blocks;
                    st.score_m_rep     = m_repeat;
                    st.live_tile_ids   = live_tile_ids;
                    st.live_tile_cnt   = live_tile_cnt;
                    st.seq_tile_off    = seq_tile_off;
                    st.work_packed     = work_packed;
                    ready = true;
                } else {
                    st.score_ptr = nullptr;
                }
            }
            if (ready) {
                if (need_scan) {
                    idx_sparse_build_scan_kernel<<<(unsigned) nem1, 256, 0, stream>>>(
                        m_d, n_kv, num_kv_blocks, nbm1, live_tile_ids, live_tile_cnt);
                    idx_sparse_build_pack_kernel<<<1, 256, 0, stream>>>(
                        live_tile_ids, live_tile_cnt, nem1, num_kv_blocks, seq_tile_off, work_packed);
                }
                const int nsm = ggml_cuda_info().devices[ctx.device].nsm;
                const int grid_x = (int) std::min<int64_t>((int64_t) num_kv_blocks * num_batch_blocks, (int64_t) nsm * 4);
                lightning_indexer_kernel_tile_sparse<WARPS_PER_BLOCK, K_VECS_PER_BLOCK, 128, 4, GGML_TYPE_F16>
                    <<<dim3(grid_x, 1, 1), block, 0, stream>>>(
                        q_d, k_d, k_idx_d, w_d, m_d, dst_d,
                        n_batch, n_kv,
                        nb1,
                        nbq1, nbq2,
                        k_nb2,
                        nbw1,
                        nbm1,
                        nem1, m_repeat,
                        seq_tile_off, work_packed);
                return;
            }
        }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        // a5: tensor-core scores for prefill-sized batches on Ampere+ (cp.async + mma.sync.m16n8k16)
        if (a5_idx_mma_enabled() && GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_AMPERE && turing_mma_available(cc) &&
                k->type == GGML_TYPE_F16 && n_batch >= 64 && k->nb[0] == sizeof(half) && (k_nb2 % 16) == 0 && (nbk3 % 16) == 0 &&
                ((uintptr_t) k_d % 16) == 0 && (nbq2 % 8) == 0 && (nbq1 % 8) == 0) {
            const dim3 grid_a5((unsigned) ((n_kv + A5_IDX_KEYS*A5_IDX_KT - 1) / (A5_IDX_KEYS*A5_IDX_KT)),
                               (unsigned) ((n_batch + A5_IDX_TOK - 1) / A5_IDX_TOK), (unsigned) n_stream);
            a5_lightning_indexer_mma<<<grid_a5, 256, 0, ctx.stream()>>>(q_d, k_d, k_idx_d, w_d, m_d, dst_d,
                n_batch, n_kv, nb1, nb3, nbq1, nbq2, nbq3, k_nb2, nbk3, nbw1, nbw3, nbm1, nbm3, nem1, nem3);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
#endif

        dim3 grid(num_kv_blocks, num_batch_blocks, n_stream);

        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_F16)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_Q4_0)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_Q4_1)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_Q5_0)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_Q5_1)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_Q8_0)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_BF16)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_F32)
        GGML_ABORT("fatal error");
#endif // GGML_USE_MUSA
    } else if (n_embd == 128 && n_head == 4) {
        // a batch smaller than a token tile, or MUSA, use vector kernel
        constexpr int K_VECS_PER_WARP = 8;
        constexpr int WARPS_PER_BLOCK = 8;
        constexpr int K_VECS_PER_BLOCK = K_VECS_PER_WARP * WARPS_PER_BLOCK;

        dim3 block(32, WARPS_PER_BLOCK);
        int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
        dim3 grid(num_kv_blocks, n_batch, n_stream);

        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_F16)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q4_0)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q4_1)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q5_0)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q5_1)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q8_0)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_BF16)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_F32)
        GGML_ABORT("fatal error");
    } else {
        GGML_ABORT("fatal error");
    }
}

bool ggml_cuda_lightning_indexer_supported(int device, const ggml_tensor * dst) {
    GGML_UNUSED(device);

    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * w = dst->src[2]; // weights
    const ggml_tensor * m = dst->src[3]; // mask

    GGML_TENSOR_LOCALS(int64_t, neq,  q, ne)
    GGML_TENSOR_LOCALS(size_t,  nbq,  q, nb)
    GGML_TENSOR_LOCALS(int64_t, nek,  k, ne)
    GGML_TENSOR_LOCALS(size_t,  nbk,  k, nb)
    GGML_TENSOR_LOCALS(int64_t, new,  w, ne)
    GGML_TENSOR_LOCALS(size_t,  nbw,  w, nb)
    GGML_TENSOR_LOCALS(int64_t, nem,  m, ne)
    GGML_TENSOR_LOCALS(size_t,  nbm,  m, nb)
    GGML_TENSOR_LOCALS(int64_t, ne, dst, ne)
    GGML_TENSOR_LOCALS(size_t,  nb, dst, nb)

    if (neq0 != 128) {
        return false;
    }

    if (neq1 != 64 && neq1 != 32 && neq1 != 4) {
        return false;
    }

    // alignment checks
    for (const ggml_tensor * t : {q, k}) {
        if (ggml_is_quantized(t->type)) {
            continue;
        }
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                return false;
            }
        }
    }

    return ggml_cuda_lightning_indexer_k_type_supported(k->type);
}

bool ggml_cuda_lightning_indexer_k_type_supported(ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_BF16:
        case GGML_TYPE_F16:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q4_0:
            return true;
        default:
            return false;
    }
}
