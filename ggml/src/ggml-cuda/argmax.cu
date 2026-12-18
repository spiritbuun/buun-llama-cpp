#include <algorithm>
#include <cstdint>

#include "argmax.cuh"
#include "common.cuh"
#include "sum.cuh"

// philox-style counter-based PRNG: fast, stateless, deterministic per (seed, counter)
static __device__ __forceinline__ uint32_t philox_hash(uint64_t seed, uint64_t counter) {
    uint32_t lo = (uint32_t)(counter);
    uint32_t hi = (uint32_t)(counter >> 32);
    uint32_t k0 = (uint32_t)(seed);
    uint32_t k1 = (uint32_t)(seed >> 32);
    // 4 rounds of philox-like mixing
    for (int i = 0; i < 4; i++) {
        uint64_t prod = (uint64_t)lo * 0xD2511F53u;
        lo = (uint32_t)(prod >> 32) ^ hi ^ k0;
        hi = (uint32_t)(prod);
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    return lo;
}

static __device__ __forceinline__ float gumbel_noise(uint64_t seed, int64_t row, int64_t col, int64_t ncols) {
    uint32_t h = philox_hash(seed, row * ncols + col);
    // uniform in (0, 1) — avoid exact 0 and 1
    float u = ((h >> 8) + 0.5f) * (1.0f / 16777216.0f);
    return -logf(-logf(u));
}

// Argmax kernel with optional Gumbel sampling and log-probability output.
// When output_logprob=true, also computes log_prob = log(softmax(logits/temp)[argmax_token])
//   = logits[argmax]/temp - logsumexp(logits/temp)
// using online softmax (single pass over data).
static __global__ void argmax_f32(
        const float * __restrict__ x,
        int32_t * __restrict__ dst,
        const int64_t ncols,
        const int64_t nrows,
        const float inv_temp,
        const uint64_t seed,
        const bool output_logprob,
        const bool output_raw_val) {

    const int64_t row = blockIdx.x;

    float maxval = -FLT_MAX;
    int   argmax = -1;
    // For log-prob: track the max scaled logit and sum of exp(scaled_logit - max)
    float logit_max = -FLT_MAX;  // max of logits[col] * inv_temp (without gumbel)
    float sum_exp = 0.0f;        // running sum for online softmax

    const float * rowx = x + row * ncols;
    const bool use_gumbel = (seed != 0);

    for (int32_t col = threadIdx.x; col < ncols; col += blockDim.x) {
        float scaled = rowx[col] * inv_temp;

        // Online softmax accumulation (always on scaled logits, no gumbel)
        if (output_logprob) {
            if (scaled > logit_max) {
                sum_exp = sum_exp * expf(logit_max - scaled) + 1.0f;
                logit_max = scaled;
            } else {
                sum_exp += expf(scaled - logit_max);
            }
        }

        // Argmax (with optional gumbel perturbation)
        float val = scaled;
        if (use_gumbel) {
            val += gumbel_noise(seed, row, col, ncols);
        }
        if (val > maxval) {
            maxval = val;
            argmax = col;
        }
    }

    // Warp reduction for argmax
#pragma unroll
    for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
        const float val = __shfl_xor_sync(0xFFFFFFFFULL, maxval, offset, WARP_SIZE);
        const int   col = __shfl_xor_sync(0xFFFFFFFFULL, argmax, offset, WARP_SIZE);
        if (val > maxval) {
            maxval = val;
            argmax = col;
        }
    }

    // Warp reduction for online softmax (merge logit_max and sum_exp)
    if (output_logprob) {
#pragma unroll
        for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
            float other_max = __shfl_xor_sync(0xFFFFFFFFULL, logit_max, offset, WARP_SIZE);
            float other_sum = __shfl_xor_sync(0xFFFFFFFFULL, sum_exp, offset, WARP_SIZE);
            if (other_max > logit_max) {
                sum_exp = sum_exp * expf(logit_max - other_max) + other_sum;
                logit_max = other_max;
            } else {
                sum_exp = sum_exp + other_sum * expf(other_max - logit_max);
            }
        }
    }

    const int n_warps = blockDim.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int warp_id = threadIdx.x / WARP_SIZE;

    if (n_warps > 1) {
        constexpr int    max_warps = 1024 / WARP_SIZE;
        __shared__ float shared_maxval[max_warps];
        __shared__ int   shared_argmax[max_warps];
        __shared__ float shared_logit_max[max_warps];
        __shared__ float shared_sum_exp[max_warps];

        if (lane_id == 0) {
            shared_maxval[warp_id] = maxval;
            shared_argmax[warp_id] = argmax;
            if (output_logprob) {
                shared_logit_max[warp_id] = logit_max;
                shared_sum_exp[warp_id] = sum_exp;
            }
        }

        __syncthreads();

        if (warp_id == 0) {
            if (lane_id < n_warps) {
                maxval = shared_maxval[lane_id];
                argmax = shared_argmax[lane_id];
                if (output_logprob) {
                    logit_max = shared_logit_max[lane_id];
                    sum_exp = shared_sum_exp[lane_id];
                }
            } else {
                maxval = -FLT_MAX;
                argmax = -1;
                logit_max = -FLT_MAX;
                sum_exp = 0.0f;
            }

#pragma unroll
            for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
                float val = __shfl_xor_sync(0xFFFFFFFFULL, maxval, offset, WARP_SIZE);
                int   col = __shfl_xor_sync(0xFFFFFFFFULL, argmax, offset, WARP_SIZE);
                if (val > maxval) {
                    maxval = val;
                    argmax = col;
                }

                if (output_logprob) {
                    float other_max = __shfl_xor_sync(0xFFFFFFFFULL, logit_max, offset, WARP_SIZE);
                    float other_sum = __shfl_xor_sync(0xFFFFFFFFULL, sum_exp, offset, WARP_SIZE);
                    if (other_max > logit_max) {
                        sum_exp = sum_exp * expf(logit_max - other_max) + other_sum;
                        logit_max = other_max;
                    } else {
                        sum_exp = sum_exp + other_sum * expf(other_max - logit_max);
                    }
                }
            }
        }
    }

    if (warp_id == 0 && lane_id == 0) {
        dst[row] = argmax;

        if (output_logprob) {
            // log_prob = logits[argmax] * inv_temp - (logit_max + log(sum_exp))
            float log_prob = rowx[argmax] * inv_temp - logit_max - logf(sum_exp);
            int32_t prob_bits;
            memcpy(&prob_bits, &log_prob, sizeof(float));
            dst[nrows + row] = prob_bits;
        } else if (output_raw_val) {
            int32_t val_bits;
            memcpy(&val_bits, &maxval, sizeof(float));
            dst[nrows + row] = val_bits;
        }
        // NOTE: no else-branch store. Plain ggml_argmax allocates dst with exactly nrows
        // elements, so writing dst[nrows + row] there is out of bounds.
    }
}

// Top-K kernel: each block handles one row, outputs K best tokens + log-probs.
// Uses a register-based min-heap per thread, then merges via shared memory.
// K is a runtime parameter; MAXK is the compiled heap capacity. K <= MAXK is
// asserted at the launch site — ggml_topk_ext() admits K up to 64, so both a
// 32 and a 64 instance are dispatched (keeps the common K<=32 stack frame small).
template <int MAXK>
static __global__ void topk_f32(
        const float * __restrict__ x,
        int32_t * __restrict__ dst,
        const int64_t ncols,
        const int64_t nrows,
        const int K,
        const float inv_temp,
        const uint64_t seed,
        const bool output_logprob,
        const bool output_raw_val) {

    const int64_t row = blockIdx.x;
    const float * rowx = x + row * ncols;
    const bool use_gumbel = (seed != 0);

    // Per-thread top-K heap (min-heap: smallest score at index 0)
    float  heap_val[MAXK];
    int32_t heap_idx[MAXK];
    for (int i = 0; i < K; i++) {
        heap_val[i] = -FLT_MAX;
        heap_idx[i] = -1;
    }

    // Online softmax accumulators
    float logit_max = -FLT_MAX;
    float sum_exp = 0.0f;

    for (int32_t col = threadIdx.x; col < ncols; col += blockDim.x) {
        float scaled = rowx[col] * inv_temp;

        if (output_logprob) {
            if (scaled > logit_max) {
                sum_exp = sum_exp * expf(logit_max - scaled) + 1.0f;
                logit_max = scaled;
            } else {
                sum_exp += expf(scaled - logit_max);
            }
        }

        float val = scaled;
        if (use_gumbel) {
            val += gumbel_noise(seed, row, col, ncols);
        }

        // Insert into min-heap if larger than min
        if (val > heap_val[0]) {
            heap_val[0] = val;
            heap_idx[0] = col;
            // sift down
            int pos = 0;
            while (true) {
                int left = 2 * pos + 1;
                int right = 2 * pos + 2;
                int smallest = pos;
                if (left < K && heap_val[left] < heap_val[smallest]) smallest = left;
                if (right < K && heap_val[right] < heap_val[smallest]) smallest = right;
                if (smallest == pos) break;
                float tv = heap_val[pos]; heap_val[pos] = heap_val[smallest]; heap_val[smallest] = tv;
                int32_t ti = heap_idx[pos]; heap_idx[pos] = heap_idx[smallest]; heap_idx[smallest] = ti;
                pos = smallest;
            }
        }
    }

    // Warp reduction for online softmax (merge logit_max and sum_exp), same as
    // argmax_f32. Must happen for every warp BEFORE the cross-warp merge: the
    // warp leaders below publish their accumulators to shared memory, so those
    // must already cover the whole warp, not just lane 0's column stripe.
    if (output_logprob) {
#pragma unroll
        for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
            float other_max = __shfl_xor_sync(0xFFFFFFFFULL, logit_max, offset, WARP_SIZE);
            float other_sum = __shfl_xor_sync(0xFFFFFFFFULL, sum_exp, offset, WARP_SIZE);
            if (other_max > logit_max) {
                sum_exp = sum_exp * expf(logit_max - other_max) + other_sum;
                logit_max = other_max;
            } else {
                sum_exp = sum_exp + other_sum * expf(other_max - logit_max);
            }
        }
    }

    // Cross-thread merge via shared memory
    // Strategy: iterative pairwise merge within warp, then across warps
    const int n_warps = blockDim.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int warp_id = threadIdx.x / WARP_SIZE;

    // Shared memory for cross-warp merge: need K * n_warps entries
    extern __shared__ char smem[];
    float  * s_val = (float  *)smem;
    int32_t * s_idx = (int32_t *)(smem + K * n_warps * sizeof(float));
    float  * s_logit_max = (float *)(smem + 2 * K * n_warps * sizeof(float));
    float  * s_sum_exp   = s_logit_max + n_warps;

    // Intra-warp merge: pair-reduce within warp using shuffle.
    // The exchange must shuffle from a SNAPSHOT of the heap taken before the
    // step: both lanes of a pair mutate their heaps while inserting, so
    // shuffling the live heap sends a mid-merge mixture (elements bounce back,
    // duplicate, and drop — wrong tail-of-top-K for K >= 8). With the snapshot
    // both lanes merge each other's original sets and converge to the same
    // top-K of the union, which keeps the butterfly reduction correct.
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        float   snap_val[MAXK];
        int32_t snap_idx[MAXK];
        for (int i = 0; i < K; i++) {
            snap_val[i] = heap_val[i];
            snap_idx[i] = heap_idx[i];
        }
        for (int i = 0; i < K; i++) {
            float partner_val = __shfl_xor_sync(0xFFFFFFFFULL, snap_val[i], offset);
            int partner_idx = __shfl_xor_sync(0xFFFFFFFFULL, snap_idx[i], offset);
            if (partner_val > heap_val[0]) {
                heap_val[0] = partner_val;
                heap_idx[0] = partner_idx;
                // sift down
                int pos = 0;
                while (true) {
                    int left = 2 * pos + 1;
                    int right = 2 * pos + 2;
                    int smallest = pos;
                    if (left < K && heap_val[left] < heap_val[smallest]) smallest = left;
                    if (right < K && heap_val[right] < heap_val[smallest]) smallest = right;
                    if (smallest == pos) break;
                    float tv = heap_val[pos]; heap_val[pos] = heap_val[smallest]; heap_val[smallest] = tv;
                    int32_t ti = heap_idx[pos]; heap_idx[pos] = heap_idx[smallest]; heap_idx[smallest] = ti;
                    pos = smallest;
                }
            }
        }
    }

    // Warp 0 has best K for intra-warp; for multi-warp, merge across warps
    if (n_warps > 1) {
        // Each warp leader writes its K candidates to shared memory
        if (lane_id == 0) {
            for (int i = 0; i < K; i++) {
                s_val[warp_id * K + i] = heap_val[i];
                s_idx[warp_id * K + i] = heap_idx[i];
            }
            if (output_logprob) {
                s_logit_max[warp_id] = logit_max;
                s_sum_exp[warp_id] = sum_exp;
            }
        }
        __syncthreads();

        // Warp 0, lane 0 merges all warps' candidates
        if (warp_id == 0 && lane_id == 0) {
            // Start with warp 0's heap (already in registers)
            for (int w = 1; w < n_warps; w++) {
                for (int i = 0; i < K; i++) {
                    float cand_val = s_val[w * K + i];
                    int32_t cand_idx = s_idx[w * K + i];
                    if (cand_val > heap_val[0]) {
                        heap_val[0] = cand_val;
                        heap_idx[0] = cand_idx;
                        int pos = 0;
                        while (true) {
                            int left = 2 * pos + 1;
                            int right = 2 * pos + 2;
                            int smallest = pos;
                            if (left < K && heap_val[left] < heap_val[smallest]) smallest = left;
                            if (right < K && heap_val[right] < heap_val[smallest]) smallest = right;
                            if (smallest == pos) break;
                            float tv = heap_val[pos]; heap_val[pos] = heap_val[smallest]; heap_val[smallest] = tv;
                            int32_t ti = heap_idx[pos]; heap_idx[pos] = heap_idx[smallest]; heap_idx[smallest] = ti;
                            pos = smallest;
                        }
                    }
                }
            }

            // Merge online softmax across warps
            if (output_logprob) {
                for (int w = 1; w < n_warps; w++) {
                    float other_max = s_logit_max[w];
                    float other_sum = s_sum_exp[w];
                    if (other_max > logit_max) {
                        sum_exp = sum_exp * expf(logit_max - other_max) + other_sum;
                        logit_max = other_max;
                    } else {
                        sum_exp = sum_exp + other_sum * expf(other_max - logit_max);
                    }
                }
            }
        }
    }
    // (single-warp softmax reduction is covered by the unified warp reduction above)

    // Output: sort heap descending and write
    if ((n_warps == 1 && lane_id == 0) || (n_warps > 1 && warp_id == 0 && lane_id == 0)) {
        // Sort K elements descending by val (insertion sort, K is small)
        for (int i = 1; i < K; i++) {
            float kv = heap_val[i];
            int32_t ki = heap_idx[i];
            int j = i - 1;
            while (j >= 0 && heap_val[j] < kv) {
                heap_val[j + 1] = heap_val[j];
                heap_idx[j + 1] = heap_idx[j];
                j--;
            }
            heap_val[j + 1] = kv;
            heap_idx[j + 1] = ki;
        }

        // Write token IDs: dst[row * K + 0..K-1]
        for (int i = 0; i < K; i++) {
            dst[row * K + i] = heap_idx[i];
        }

        // Write log-probs (or raw max logits for distributed TP merge): dst[K*nrows + row * K + 0..K-1]
        if (output_logprob) {
            float log_norm = logit_max + logf(sum_exp);
            for (int i = 0; i < K; i++) {
                float log_prob = (heap_idx[i] >= 0) ? (rowx[heap_idx[i]] * inv_temp - log_norm) : -FLT_MAX;
                int32_t prob_bits;
                memcpy(&prob_bits, &log_prob, sizeof(float));
                dst[K * nrows + row * K + i] = prob_bits;
            }
        } else if (output_raw_val) {
            for (int i = 0; i < K; i++) {
                int32_t val_bits;
                memcpy(&val_bits, &heap_val[i], sizeof(float));
                dst[K * nrows + row * K + i] = val_bits;
            }
        } else {
            for (int i = 0; i < K; i++) {
                dst[K * nrows + row * K + i] = 0;
            }
        }
    }
}

// Two-stage parallel argmax for wide single/few-row vocab tensors (e.g. 200k logits in DSpark).
// Stage 1: grid=(ARGMAX_PART_BLOCKS, nrows, 1) reduces strided chunks to per-CTA (maxval, argmax) pairs.
// Stage 2: grid=(nrows, 1, 1) reduces the pairs with exact lowest-index tie breaking.
static constexpr int ARGMAX_PART_BLOCKS  = 64;
static constexpr int ARGMAX_PART_THREADS = 256;

// col < 0 marks an empty candidate
static __device__ __forceinline__ void argmax_take(float & maxval, int & argmax, const float val, const int col) {
    if (col >= 0 && (val > maxval || (val == maxval && (argmax < 0 || col < argmax)))) {
        maxval = val;
        argmax = col;
    }
}

static __device__ __forceinline__ void argmax_warp_reduce(float & maxval, int & argmax) {
#pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        const float val = __shfl_xor_sync(0xFFFFFFFFULL, maxval, offset, WARP_SIZE);
        const int   col = __shfl_xor_sync(0xFFFFFFFFULL, argmax, offset, WARP_SIZE);
        argmax_take(maxval, argmax, val, col);
    }
}

static __global__ void __launch_bounds__(ARGMAX_PART_THREADS) argmax_f32_stage1(
        const float * __restrict__ x,
        float * __restrict__ part_val,
        int32_t * __restrict__ part_idx,
        const int64_t ncols,
        const float inv_temp) {
    const int64_t row = blockIdx.y;
    const float * rowx = x + row * ncols;

    float maxval = -FLT_MAX;
    int   argmax = -1;

    const int64_t stride = (int64_t) gridDim.x * ARGMAX_PART_THREADS;
    for (int64_t col = (int64_t) blockIdx.x * ARGMAX_PART_THREADS + threadIdx.x; col < ncols; col += stride) {
        argmax_take(maxval, argmax, rowx[col] * inv_temp, (int) col);
    }
    argmax_warp_reduce(maxval, argmax);

    constexpr int n_warps = ARGMAX_PART_THREADS / WARP_SIZE;
    __shared__ float s_val[n_warps];
    __shared__ int   s_idx[n_warps];
    const int lane = threadIdx.x % WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;
    if (lane == 0) {
        s_val[warp] = maxval;
        s_idx[warp] = argmax;
    }
    __syncthreads();

    if (warp == 0) {
        maxval = lane < n_warps ? s_val[lane] : -FLT_MAX;
        argmax = lane < n_warps ? s_idx[lane] : -1;
        argmax_warp_reduce(maxval, argmax);
        if (lane == 0) {
            part_val[row * gridDim.x + blockIdx.x] = maxval;
            part_idx[row * gridDim.x + blockIdx.x] = argmax;
        }
    }
}

static __global__ void argmax_f32_stage2(
        const float * __restrict__ part_val,
        const int32_t * __restrict__ part_idx,
        int32_t * __restrict__ dst,
        const int n_parts,
        const int64_t nrows,
        const bool output_raw_val) {
    const int64_t row = blockIdx.x;
    float maxval = -FLT_MAX;
    int   argmax = -1;
    for (int i = threadIdx.x; i < n_parts; i += blockDim.x) {
        argmax_take(maxval, argmax, part_val[row * n_parts + i], part_idx[row * n_parts + i]);
    }
    argmax_warp_reduce(maxval, argmax);

    if (threadIdx.x == 0) {
        dst[row] = argmax;
        if (output_raw_val) {
            int32_t val_bits;
            memcpy(&val_bits, &maxval, sizeof(float));
            dst[nrows + row] = val_bits;
        }
    }
}

static __device__ __forceinline__ void online_softmax_merge(
        float & maxval, int & argmax, float & sum_exp,
        const float o_val, const int o_idx, const float o_sum) {
    if (o_idx < 0) {
        return;
    }
    if (o_sum == 0.0f) {
        if (sum_exp == 0.0f && (argmax < 0 || o_idx < argmax)) {
            maxval = o_val;
            argmax = o_idx;
        }
        return;
    }
    if (sum_exp == 0.0f) {
        maxval  = o_val;
        argmax  = o_idx;
        sum_exp = o_sum;
        return;
    }
    if (o_val > maxval) {
        sum_exp = sum_exp * expf(maxval - o_val) + o_sum;
        maxval  = o_val;
        argmax  = o_idx;
    } else if (o_val == maxval) {
        if (o_idx < argmax) {
            argmax = o_idx;
        }
        sum_exp += o_sum;
    } else {
        sum_exp += o_sum * expf(o_val - maxval);
    }
}

static __device__ __forceinline__ void online_softmax_warp_reduce(
        float & maxval, int & argmax, float & sum_exp) {
#pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        const float o_val = __shfl_xor_sync(0xFFFFFFFFULL, maxval,  offset, WARP_SIZE);
        const int   o_idx = __shfl_xor_sync(0xFFFFFFFFULL, argmax,  offset, WARP_SIZE);
        const float o_sum = __shfl_xor_sync(0xFFFFFFFFULL, sum_exp, offset, WARP_SIZE);
        online_softmax_merge(maxval, argmax, sum_exp, o_val, o_idx, o_sum);
    }
}

static __global__ void __launch_bounds__(ARGMAX_PART_THREADS) argmax_prob_f32_stage1(
        const float * __restrict__ x,
        float * __restrict__ part_val,
        int32_t * __restrict__ part_idx,
        float * __restrict__ part_sum,
        const int64_t ncols,
        const float inv_temp) {
    const int64_t row = blockIdx.y;
    const float * rowx = x + row * ncols;

    float maxval  = -INFINITY;
    int   argmax  = -1;
    float sum_exp = 0.0f;

    const int64_t stride = (int64_t) gridDim.x * ARGMAX_PART_THREADS;
    for (int64_t col = (int64_t) blockIdx.x * ARGMAX_PART_THREADS + threadIdx.x; col < ncols; col += stride) {
        const float v = rowx[col] * inv_temp;
        if (isnan(v)) {
            continue;
        }
        if (v == -INFINITY) {
            if (sum_exp == 0.0f && (argmax < 0 || (int) col < argmax)) {
                maxval = v;
                argmax = (int) col;
            }
            continue;
        }
        if (sum_exp == 0.0f) {
            maxval  = v;
            argmax  = (int) col;
            sum_exp = 1.0f;
        } else if (v > maxval) {
            sum_exp = sum_exp * expf(maxval - v) + 1.0f;
            maxval  = v;
            argmax  = (int) col;
        } else if (v == maxval) {
            if ((int) col < argmax) {
                argmax = (int) col;
            }
            sum_exp += 1.0f;
        } else {
            sum_exp += expf(v - maxval);
        }
    }

    online_softmax_warp_reduce(maxval, argmax, sum_exp);

    constexpr int n_warps = ARGMAX_PART_THREADS / WARP_SIZE;
    __shared__ float s_val[n_warps];
    __shared__ int   s_idx[n_warps];
    __shared__ float s_sum[n_warps];
    const int lane = threadIdx.x % WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;
    if (lane == 0) {
        s_val[warp] = maxval;
        s_idx[warp] = argmax;
        s_sum[warp] = sum_exp;
    }
    __syncthreads();

    if (warp == 0) {
        maxval  = lane < n_warps ? s_val[lane] : -INFINITY;
        argmax  = lane < n_warps ? s_idx[lane] : -1;
        sum_exp = lane < n_warps ? s_sum[lane] : 0.0f;
        online_softmax_warp_reduce(maxval, argmax, sum_exp);
        if (lane == 0) {
            part_val[row * gridDim.x + blockIdx.x] = maxval;
            part_idx[row * gridDim.x + blockIdx.x] = argmax;
            part_sum[row * gridDim.x + blockIdx.x] = sum_exp;
        }
    }
}

static __global__ void argmax_prob_f32_stage2(
        const float * __restrict__ part_val,
        const int32_t * __restrict__ part_idx,
        const float * __restrict__ part_sum,
        const int32_t * __restrict__ d2t,
        int32_t * __restrict__ dst_tok,
        float * __restrict__ dst_prob,
        const int n_parts,
        const int64_t nrows,
        const bool store_logprob_in_dst) {
    const int64_t row = blockIdx.x;
    float maxval  = -INFINITY;
    int   argmax  = -1;
    float sum_exp = 0.0f;
    for (int i = threadIdx.x; i < n_parts; i += blockDim.x) {
        online_softmax_merge(maxval, argmax, sum_exp,
            part_val[row * n_parts + i],
            part_idx[row * n_parts + i],
            part_sum[row * n_parts + i]);
    }
    online_softmax_warp_reduce(maxval, argmax, sum_exp);

    if (threadIdx.x == 0) {
        const int32_t idx = argmax >= 0 ? argmax : 0;
        const int32_t tok = (d2t != nullptr) ? d2t[idx] : idx;
        dst_tok[row] = tok;
        if (store_logprob_in_dst) {
            const float lp = (sum_exp > 0.0f) ? -logf(sum_exp) : -FLT_MAX;
            int32_t bits;
            memcpy(&bits, &lp, sizeof(float));
            dst_tok[nrows + row] = bits;
        } else if (dst_prob != nullptr) {
            dst_prob[row] = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
        }
    }
}

void ggml_cuda_argmax_top1_prob(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src_logits,
        const ggml_tensor * d2t,
        ggml_tensor * dst_tok,
        ggml_tensor * dst_prob) {
    GGML_ASSERT(src_logits->type == GGML_TYPE_F32 && ggml_is_contiguous(src_logits));
    GGML_ASSERT(dst_tok->type == GGML_TYPE_I32 && dst_prob->type == GGML_TYPE_F32);
    GGML_ASSERT(d2t == nullptr || (d2t->type == GGML_TYPE_I32 && ggml_is_contiguous(d2t)));

    const int64_t ne00  = src_logits->ne[0];
    const int64_t nrows = ggml_nrows(src_logits);
    GGML_ASSERT(nrows == 1);

    const float   * src_d  = (const float   *) src_logits->data;
    const int32_t * d2t_d  = d2t ? (const int32_t *) d2t->data : nullptr;
    int32_t       * tok_d  = (int32_t *) dst_tok->data;
    float         * prob_d = (float   *) dst_prob->data;
    cudaStream_t stream = ctx.stream();

    const int n_parts = (int) std::min<int64_t>(ARGMAX_PART_BLOCKS, std::max<int64_t>(1, (ne00 + ARGMAX_PART_THREADS - 1) / ARGMAX_PART_THREADS));
    ggml_cuda_pool_alloc<float>   part_val(ctx.pool(), (size_t) nrows * n_parts);
    ggml_cuda_pool_alloc<int32_t> part_idx(ctx.pool(), (size_t) nrows * n_parts);
    ggml_cuda_pool_alloc<float>   part_sum(ctx.pool(), (size_t) nrows * n_parts);
    argmax_prob_f32_stage1<<<dim3((unsigned) n_parts, (unsigned) nrows, 1), dim3(ARGMAX_PART_THREADS, 1, 1), 0, stream>>>(
        src_d, part_val.get(), part_idx.get(), part_sum.get(), ne00, 1.0f);
    argmax_prob_f32_stage2<<<dim3((unsigned) nrows, 1, 1), dim3(WARP_SIZE, 1, 1), 0, stream>>>(
        part_val.get(), part_idx.get(), part_sum.get(), d2t_d, tok_d, prob_d, n_parts, nrows, /*store_logprob_in_dst=*/false);
}

void ggml_cuda_argmax(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_I32);

    GGML_ASSERT(ggml_is_contiguous(src0));

    const int64_t ne00  = src0->ne[0];
    const int64_t nrows = ggml_nrows(src0);

    const float * src0_d = (const float *) src0->data;
    int32_t     * dst_d  = (int32_t     *) dst->data;

    cudaStream_t stream = ctx.stream();

    // read temperature and seed from op_params
    float temp = 0.0f;
    uint64_t seed = 0;
    memcpy(&temp, &dst->op_params[0], sizeof(float));
    uint32_t seed_lo = 0, seed_hi = 0;
    memcpy(&seed_lo, &dst->op_params[1], sizeof(uint32_t));
    memcpy(&seed_hi, &dst->op_params[2], sizeof(uint32_t));
    seed = ((uint64_t)seed_hi << 32) | seed_lo;

    // read K from op_params[3] (0 means K=1; negative means raw-value top-K for distributed TP merge)
    int32_t K_param = 0;
    memcpy(&K_param, &dst->op_params[3], sizeof(int32_t));
    const bool output_raw_val = (K_param < 0);
    const int32_t K = output_raw_val ? -K_param : (K_param > 0 ? K_param : 1);

    const float inv_temp = (temp > 0.0f) ? (1.0f / temp) : 1.0f;
    // ggml_argmax_ext() allocates 2*nrows (argmax row + packed log-prob row); plain
    // ggml_argmax() allocates only nrows. Deriving the flag from the real dst extent keeps
    // the log-prob store (needed for p_min early stopping + DDTree) in bounds for both.
    const bool output_logprob = !output_raw_val && ggml_nelements(dst) >= 2*nrows;

    const int64_t num_blocks = nrows;
    const int64_t num_threads = std::min<int64_t>(1024, (ne00 + WARP_SIZE - 1) / WARP_SIZE * WARP_SIZE);
    const dim3 blocks_dim(num_threads, 1, 1);
    const dim3 blocks_num(num_blocks, 1, 1);

    if (K == 1) {
        if (seed == 0 && ne00 >= 32768 && nrows >= 1 && nrows <= 16) {
            ggml_cuda_pool_alloc<float>   part_val(ctx.pool(), (size_t) nrows * ARGMAX_PART_BLOCKS);
            ggml_cuda_pool_alloc<int32_t> part_idx(ctx.pool(), (size_t) nrows * ARGMAX_PART_BLOCKS);
            if (output_logprob) {
                ggml_cuda_pool_alloc<float> part_sum(ctx.pool(), (size_t) nrows * ARGMAX_PART_BLOCKS);
                argmax_prob_f32_stage1<<<dim3(ARGMAX_PART_BLOCKS, (unsigned) nrows, 1), dim3(ARGMAX_PART_THREADS, 1, 1), 0, stream>>>(
                    src0_d, part_val.get(), part_idx.get(), part_sum.get(), ne00, inv_temp);
                argmax_prob_f32_stage2<<<dim3((unsigned) nrows, 1, 1), dim3(WARP_SIZE, 1, 1), 0, stream>>>(
                    part_val.get(), part_idx.get(), part_sum.get(), nullptr, dst_d, nullptr, ARGMAX_PART_BLOCKS, nrows, /*store_logprob_in_dst=*/true);
            } else {
                argmax_f32_stage1<<<dim3(ARGMAX_PART_BLOCKS, (unsigned) nrows, 1), dim3(ARGMAX_PART_THREADS, 1, 1), 0, stream>>>(
                    src0_d, part_val.get(), part_idx.get(), ne00, inv_temp);
                argmax_f32_stage2<<<dim3((unsigned) nrows, 1, 1), dim3(WARP_SIZE, 1, 1), 0, stream>>>(
                    part_val.get(), part_idx.get(), dst_d, ARGMAX_PART_BLOCKS, nrows, output_raw_val);
            }
        } else {
            argmax_f32<<<blocks_num, blocks_dim, 0, stream>>>(src0_d, dst_d, ne00, nrows, inv_temp, seed, output_logprob, output_raw_val);
        }
    } else {
        // ggml_topk_ext() admits K in [1, 64]; the heap capacity is a template
        // parameter, so an out-of-range K here is a build-graph/kernel mismatch.
        GGML_ASSERT(K <= 64);
        // Shared memory: K * n_warps floats + K * n_warps ints + 2 * n_warps floats (softmax)
        const int n_warps = (int)(num_threads / WARP_SIZE);
        const size_t smem_size = K * n_warps * (sizeof(float) + sizeof(int32_t)) + 2 * n_warps * sizeof(float);
        if (K <= 32) {
            topk_f32<32><<<blocks_num, blocks_dim, smem_size, stream>>>(src0_d, dst_d, ne00, nrows, K, inv_temp, seed, output_logprob, output_raw_val);
        } else {
            topk_f32<64><<<blocks_num, blocks_dim, smem_size, stream>>>(src0_d, dst_d, ne00, nrows, K, inv_temp, seed, output_logprob, output_raw_val);
        }
    }
}
