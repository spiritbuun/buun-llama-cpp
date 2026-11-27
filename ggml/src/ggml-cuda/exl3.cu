// EXL3 (exllamav3) trellis-coded weights: decode gemv, prefill reconstruct + cuBLAS,
// and the 128-block Hadamard input/output transforms.
// The tile decode and the gemv structure follow exllamav3 (MIT, Copyright (c) 2025 Turboderp):
// exllamav3_ext/quant/{exl3_gemv_kernel,hadamard_inner,reconstruct}.cu*.
#include "exl3.cuh"

#include <atomic>

#define EXL3_DISPATCH_CB(fn, bits, cb, ...)                    \
    switch (bits) {                                          \
        case 1: fn<1, cb>(__VA_ARGS__); break;                \
        case 2: fn<2, cb>(__VA_ARGS__); break;                \
        case 3: fn<3, cb>(__VA_ARGS__); break;                \
        case 4: fn<4, cb>(__VA_ARGS__); break;                \
        case 5: fn<5, cb>(__VA_ARGS__); break;                \
        case 6: fn<6, cb>(__VA_ARGS__); break;                \
        case 7: fn<7, cb>(__VA_ARGS__); break;                \
        case 8: fn<8, cb>(__VA_ARGS__); break;                \
        default: GGML_ABORT("invalid EXL3 bit width");        \
    }

// bits x codebook (2 = mul1, 1 = mcg, 0 = 3inst)
#define EXL3_DISPATCH(fn, bits, cb, ...)                       \
    switch (cb) {                                            \
        case 2: EXL3_DISPATCH_CB(fn, bits, 2, __VA_ARGS__); break; \
        case 1: EXL3_DISPATCH_CB(fn, bits, 1, __VA_ARGS__); break; \
        case 0: EXL3_DISPATCH_CB(fn, bits, 0, __VA_ARGS__); break; \
        default: GGML_ABORT("invalid EXL3 codebook");         \
    }

#include <climits>
#include <cstring>
#include <map>
#include <mutex>
#include <vector>
#include <cstdio>
#include "exl3-dq.cuh"
#include "exl3-had.cuh"
#include "exl3-gemv.cuh"
#include "exl3-gemv-int8.cuh"
#include "exl3-int8-warpk.cuh"
#include "exl3-moe-fused.cuh"
#include "moe-cache.cuh"
#include "moe-tier.cuh"
#include "exl3-cpu-lane.cuh"
#include "moe-cpu-share.cuh"
#if !defined(GGML_USE_HIP)
#include "exl3-gemm.cuh"
#include "exl3-head.cuh"
#endif

namespace {

using exl3::FragB;
using exl3::FragC_h;

constexpr float EXL3_HAD_SCALE = exl3_had::SCALE;

// Runtime CC alone is insufficient: a compatible older cubin/PTX can execute
// on SM86 without the SM86-only kernels or their compact shared-memory layout.
static bool exl3_sm86_available(int cc) {
    return cc == 860 && ggml_cuda_highest_compiled_arch(cc) == 860;
}
constexpr int EXL3_GEMV_MAX_M = 8;

// tile element order (exllamav3 tensor_core_perm): lane t = idx/8, slot j = idx%8
__device__ __forceinline__ void exl3_tile_rc(int idx, int & r, int & c) {
    const int t = idx >> 3;
    const int j = idx & 7;
    r = (t & 3) * 2 + (j & 1) + ((j & 2) ? 8 : 0);   // k within the tile
    c = (t >> 2) + ((j & 4) ? 8 : 0);                 // n within the tile
}

// n-tile-major tile stream: tile (nt, kt) of a [k, n] tensor
__device__ __forceinline__ const uint32_t * exl3_tile(const uint8_t * data, int bits, int nt, int kt, int k_tiles) {
    return reinterpret_cast<const uint32_t *>(data + (size_t(nt) * k_tiles + kt) * 32 * bits);
}

// ---- reconstruct: rows [n0, n1) of W[n][k] as F16 ------------------------------------------

// One warp per 16x16 tile: lane l decodes run t = 8l..8l+7 (rows (l%4)*2 + {0,1,8,9}, cols l/4 and
// l/4 + 8) and writes W[n][k] as half2 pairs.  grid = tiles / 8, 256 threads.
template <int bits, int cb>
__global__ void __launch_bounds__(256) exl3_reconstruct_kernel(const uint8_t * __restrict__ data, half * __restrict__ dst,
        int k, int nt0, int nt1) {
    const int lane = threadIdx.x & 31;
    const size_t tile = size_t(blockIdx.x) * 8 + (threadIdx.x >> 5);
    const int k_tiles = k / 16;
    const int nt = nt0 + int(tile / k_tiles);
    const int kt = int(tile % k_tiles);
    if (nt >= nt1) {
        return;
    }
    const uint32_t * tp = reinterpret_cast<const uint32_t *>(exl3_tile(data, bits, nt, kt, k_tiles));
    uint32_t w[8];
    exl3_int8::ext8w<bits>(tp, lane << 3, w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]);
    const half2 v01 = exl3_gemv::exl3_decode_pair<cb>(w[0], w[1]);   // rows r, r+1     col c
    const half2 v23 = exl3_gemv::exl3_decode_pair<cb>(w[2], w[3]);   // rows r+8, r+9   col c
    const half2 v45 = exl3_gemv::exl3_decode_pair<cb>(w[4], w[5]);   // rows r, r+1     col c+8
    const half2 v67 = exl3_gemv::exl3_decode_pair<cb>(w[6], w[7]);   // rows r+8, r+9   col c+8
    const int r = (lane & 3) * 2;
    const int c = lane >> 2;
    half * row0 = dst + (size_t(nt - nt0) * 16 + c) * k + size_t(kt) * 16 + r;
    half * row8 = row0 + size_t(8) * k;
    *reinterpret_cast<half2 *>(row0)     = v01;
    *reinterpret_cast<half2 *>(row0 + 8) = v23;
    *reinterpret_cast<half2 *>(row8)     = v45;
    *reinterpret_cast<half2 *>(row8 + 8) = v67;
}

// xh[m][k] (F16) = had128(x[m][k] * suh) / sqrt(128); grid (k/128, m), block 32
__global__ void exl3_had_in_kernel(const float * __restrict__ x, const half * __restrict__ suh,
        half * __restrict__ xh, int k) {
    const int lane = threadIdx.x;
    const int col  = blockIdx.x * 128 + lane * 4;
    const size_t base = size_t(blockIdx.y) * k + col;
    const float4 xv = *reinterpret_cast<const float4 *>(x + base);
    const half2 s01 = *reinterpret_cast<const half2 *>(suh + col);
    const half2 s23 = *reinterpret_cast<const half2 *>(suh + col + 2);
    float v0 = xv.x * __low2float(s01);
    float v1 = xv.y * __high2float(s01);
    float v2 = xv.z * __low2float(s23);
    float v3 = xv.w * __high2float(s23);
    exl3_had::had128(v0, v1, v2, v3, lane);
    half2 * out = reinterpret_cast<half2 *>(xh + base);
    out[0] = __floats2half2_rn(v0 * EXL3_HAD_SCALE, v1 * EXL3_HAD_SCALE);
    out[1] = __floats2half2_rn(v2 * EXL3_HAD_SCALE, v3 * EXL3_HAD_SCALE);
}

// y[m][n] (F32, in place) = had128(y) / sqrt(128) * svh; grid (n/128, m), block 32
__device__ __forceinline__ void exl3_had_out(float * __restrict__ y, const half * __restrict__ svh, int n) {
    const int lane = threadIdx.x;
    const int col  = blockIdx.x * 128 + lane * 4;
    const size_t base = size_t(blockIdx.y) * n + col;
    float4 v = *reinterpret_cast<const float4 *>(y + base);
    exl3_had::had128(v.x, v.y, v.z, v.w, lane);
    const half2 s01 = *reinterpret_cast<const half2 *>(svh + col);
    const half2 s23 = *reinterpret_cast<const half2 *>(svh + col + 2);
    v.x = v.x * EXL3_HAD_SCALE * __low2float(s01);
    v.y = v.y * EXL3_HAD_SCALE * __high2float(s01);
    v.z = v.z * EXL3_HAD_SCALE * __low2float(s23);
    v.w = v.w * EXL3_HAD_SCALE * __high2float(s23);
    *reinterpret_cast<float4 *>(y + base) = v;
}

__global__ void exl3_had_out_kernel(float * y, const half * svh, int n) {
    exl3_had_out(y, svh, n);
}

__global__ void exl3_had_out_pair(float * y0, const half * s0, float * y1, const half * s1, int n, int n1) {
    if (blockIdx.z) n = n1;
    if (blockIdx.x >= n / 128) return;
    exl3_had_out(blockIdx.z ? y1 : y0, blockIdx.z ? s1 : s0, n);
}

template <int bits, int cb>
void exl3_gemv_launch(const half * A, const uint8_t * B, float * C, int m, int k, int n, int sms, cudaStream_t stream) {
    // Micro-benchmarked on A100 (bench_gemv.cu): 16 k-splits x 2 tiles/warp with a 4-deep prefetch
    // ring and one block per 32-column group is the best single config across the Qwen3.8 shapes.
    constexpr int WK = 16, WNT = 2, PF = 4;
    const int grid = n / (WNT * 16);
    GGML_UNUSED(sms);
    exl3_gemv::exl3_gemv_kernel<bits, cb, WK, WNT, PF, false><<<grid, WK * 32, 0, stream>>>(A, B, C, m, k, n);
}

template <int bits, int cb>
void exl3_reconstruct_launch(const uint8_t * data, half * dst, int k, int n0, int n1, cudaStream_t stream) {
    const size_t tiles = size_t(n1 - n0) / 16 * (k / 16);
    exl3_reconstruct_kernel<bits, cb><<<unsigned((tiles + 7) / 8), 256, 0, stream>>>(data, dst, k, n0 / 16, n1 / 16);
}

// ---- int8 activation path (up to MAX_M rows per launch) ---------------------------------
// GGML_EXL3_INT8: 0 = off (fp16 tensor-core gemv), 1 = int8 + error-feedback residual everywhere,
// 2 = plain int8 (residual only for the head), unset = per-tensor rule: plain for K <= 6, residual for K >= 7,
// with the SM86 six-bit vocabulary head using F16 activations and F32 accumulation at M=1..13.
// The residual limits additional activation error for high-bit weights. Plain activations at lower
// bit widths are a precision/performance policy, not exact agreement with the F16-activation executor.

int exl3_int8_mode() {
    static const int mode = [] {
        const char * e = getenv("GGML_EXL3_INT8");
        return e ? atoi(e) : -1;
    }();
    return mode;
}

// whether the int8 path takes the error-feedback residual pass for a weight of this bit width
static bool exl3_int8_resid(int bits, bool head) {
    const int mode = exl3_int8_mode();
    if (mode == 1) {
        return true;
    }
    // The head (output.weight) feeds the logits directly and is DRAM-bound anyway, so it always takes it
    return head || (mode != 2 && bits >= 7);
}

// Self-cleaning context/stream counter block (one int per column group and pair), zero at rest.
constexpr size_t EXL3_INT8_MAX_N = 262144;
constexpr size_t EXL3_INT8_COUNTERS = 65536;   // column groups x (token, expert) pairs

int * exl3_int8_counters(ggml_backend_cuda_context & ctx) {
    int * & ws = ctx.exl3_int8_counter_storage[ctx.curr_stream_no];
    if (ws == nullptr) {
        ggml_cuda_set_device(ctx.device);
        CUDA_CHECK(cudaMalloc(&ws, EXL3_INT8_COUNTERS * sizeof(int)));
        CUDA_CHECK(cudaMemsetAsync(ws, 0, EXL3_INT8_COUNTERS * sizeof(int), ctx.stream()));
    }
    return ws;
}

// Dynamic shared-memory budget per device: the 96 KB design cap, or what the device leaves after the
// largest instantiation's static smem (sh_y[MAX_M][COLS] + reductions; sm_86 opts in to 99 KB total).
// One value for every instantiation so the k-split below does not depend on M.
size_t exl3_int8_smem_cap(int device) {
    constexpr size_t static_worst = size_t(exl3_int8::MAX_M) * exl3_int8::COLS * sizeof(float) + 4096;
    return std::min<size_t>(96 * 1024, ggml_cuda_info().devices[device].smpbo - static_worst);
}

// k-split geometry: ~640 blocks in flight, 128-aligned slices, rows bounded by the shared-memory cap
// at the worst-case per-row cost (M = MAX_M with residual). Dense cb2 calls pass pairs = 1, so fixed
// K/N and device give the same slices at M = 1..MAX_M. This keeps activation scales and partial-sum
// order stable within this path; it does not establish whole-model speculative trajectory equality.
void exl3_int8_geometry(int bits, int nacc, int m, int k, int colblocks, int pairs, size_t cap, int & ksplit, int & nrows, size_t & smem) {
    constexpr int worst_row_bytes = 2 * exl3_int8::MAX_M * 64 + exl3_int8::MAX_M * 32;
    const int kslices = k / 16;
    ksplit = std::max(1, (640 + colblocks * pairs - 1) / (colblocks * pairs));
    nrows  = std::max(8, ((kslices + ksplit - 1) / ksplit + 7) / 8 * 8);
    nrows  = std::min(nrows, int(cap - exl3_int8::stage_bytes(bits)) / worst_row_bytes / 8 * 8);
    GGML_ASSERT(nrows >= 8 && "EXL3 int8 gemv: device shared memory too small");
    ksplit = (kslices + nrows - 1) / nrows;
    smem   = size_t(nrows) * 16 * (size_t(nacc) * 4 + size_t(m) * 2) + exl3_int8::stage_bytes(bits);
}

// Small N cannot amortize preparation; large split counts exceed the ordered
// reduction's shared-memory budget. K6 qualification covers five/six K groups.
static bool exl3_warpk_shape(int bits, bool residual, int n, int ksplit) {
    return (bits == 4 && !residual && n >= 4096 && ksplit <= 40) ||
           (bits == 6 && residual && n >= 131072 && (ksplit == 5 || ksplit == 6));
}

template <int BITS, bool RESID, bool PAIR, int M = 8>
static void exl3_warpk_launch(ggml_backend_cuda_context & ctx, const uint8_t * weights, const float * x,
        const half * suh, const half * svh, float * output, int k, int n, int rows, int splits, int m,
        exl3_int8::warpk_pair pair = {}, const half * svh1 = nullptr) {
    constexpr int NACC = M * (RESID ? 2 : 1);
    const size_t bytes = size_t(splits) * (8 * NACC + NACC * rows * 32);
    const size_t pair_bytes = PAIR ? size_t(pair.splits) * (8 * NACC + NACC * pair.rows * 32) : 0;
    ggml_cuda_pool_alloc<uint8_t> prepared(ctx.pool(), bytes + pair_bytes);
    if constexpr (PAIR) pair.prepared = prepared.get() + bytes;
    const auto stream = ctx.stream();
    const int max_splits = PAIR ? std::max(splits, pair.splits) : splits;
    const int max_rows = PAIR ? std::max(rows, pair.rows) : rows;
    const int max_n = PAIR ? std::max(n, pair.n) : n;
    if constexpr (M == 16) {
        static bool attributes[GGML_CUDA_MAX_DEVICES] = {};
        if (!attributes[ctx.device]) {
            // The K6 consumer also owns a 4.5 KiB static weight stage.
            const int cap = int(ggml_cuda_info().devices[ctx.device].smpbo) - 8192;
            ggml_cuda_set_max_dynamic_smem(exl3_int8::prepare_warpk<RESID, PAIR, M>, cap);
            if constexpr (BITS == 4) {
                ggml_cuda_set_max_dynamic_smem(exl3_int8::gemv_warpk<4, BITS, RESID, PAIR, M>, cap);
                ggml_cuda_set_max_dynamic_smem(exl3_int8::gemv_warpk<5, BITS, RESID, PAIR, M>, cap);
                ggml_cuda_set_max_dynamic_smem(exl3_int8::gemv_warpk<16, BITS, RESID, PAIR, M>, cap);
            } else {
                ggml_cuda_set_max_dynamic_smem(exl3_int8::gemv_warpk<5, BITS, RESID, PAIR, M>, cap);
                ggml_cuda_set_max_dynamic_smem(exl3_int8::gemv_warpk<6, BITS, RESID, PAIR, M>, cap);
            }
            attributes[ctx.device] = true;
        }
    }
    exl3_int8::prepare_warpk<RESID, PAIR, M><<<dim3(1, max_splits, PAIR ? 2 : 1), M * 32, size_t(max_rows) * 16 * (NACC + 2 * M), stream>>>(
            x, suh, prepared.get(), k, rows, m, pair);
    const dim3 grid(max_n / 32, 1, PAIR ? 2 : 1);
    const size_t smem = size_t(max_splits) * M * 32 * sizeof(float);
    if constexpr (BITS == 4) {
        // Wide output projections favor fewer K warps; narrower projections
        // have more original K groups and benefit from the larger block.
        if (n >= 3 * k) {
            // Five warps divide ten original K groups evenly for wider verify
            // batches. Keep the independently measured eight-row schedule.
            if (M == 16 && splits == 10 && (!PAIR || pair.splits == 10)) {
                exl3_int8::gemv_warpk<5, BITS, RESID, PAIR, M><<<grid, 160, smem, stream>>>(weights, prepared.get(), output, k, n, rows, splits, m, pair);
            } else {
                exl3_int8::gemv_warpk<4, BITS, RESID, PAIR, M><<<grid, 128, smem, stream>>>(weights, prepared.get(), output, k, n, rows, splits, m, pair);
            }
        } else {
            if constexpr (M == 16 && !RESID) {
                // Two blocks fit by shared memory, but the unconstrained M16
                // kernel's 81-100 registers otherwise limit residency to one.
                // Drop unused partial rows when that also brings a larger
                // shared-memory projection below the two-block limit.
                const size_t live_smem = size_t(max_splits) * m * 32 * sizeof(float);
                if (smem > 48 * 1024 && live_smem <= 48 * 1024) {
                    exl3_int8::gemv_warpk_m16_compact<PAIR><<<grid, 512, live_smem, stream>>>(weights, prepared.get(), output, k, n, rows, splits, m, pair);
                } else if (smem <= 48 * 1024) {
                    exl3_int8::gemv_warpk_m16<PAIR><<<grid, 512, smem, stream>>>(weights, prepared.get(), output, k, n, rows, splits, m, pair);
                } else {
                    exl3_int8::gemv_warpk<16, BITS, RESID, PAIR, M><<<grid, 512, smem, stream>>>(weights, prepared.get(), output, k, n, rows, splits, m, pair);
                }
            } else {
                exl3_int8::gemv_warpk<16, BITS, RESID, PAIR, M><<<grid, 512, smem, stream>>>(weights, prepared.get(), output, k, n, rows, splits, m, pair);
            }
        }
    } else {
        // One useful warp per original K group avoids idle warps in the head.
        if (splits == 5) {
            exl3_int8::gemv_warpk<5, BITS, RESID, PAIR, M><<<grid, 160, smem, stream>>>(weights, prepared.get(), output, k, n, rows, splits, m, pair);
        } else if (M == 8 && m >= 7 && splits == 6 && n >= 200000) {
            // Large-vocabulary verification benefits from two K groups per
            // warp; smaller heads retain the independently measured schedule.
            exl3_int8::gemv_warpk<3, BITS, RESID, PAIR, M><<<grid, 96, smem, stream>>>(weights, prepared.get(), output, k, n, rows, splits, m, pair);
        } else {
            exl3_int8::gemv_warpk<6, BITS, RESID, PAIR, M><<<grid, 192, smem, stream>>>(weights, prepared.get(), output, k, n, rows, splits, m, pair);
        }
    }
    if constexpr (PAIR) {
        exl3_had_out_pair<<<dim3(max_n / 128, m, 2), 32, 0, stream>>>(output, svh, pair.output, svh1, n, pair.n);
    } else {
        exl3_had_out_kernel<<<dim3(n / 128, m), 32, 0, stream>>>(output, svh, n);
    }
}

// One launch = grid (n/256, ksplit, pairs); dense calls pass pairs = 1 with M tokens, the grouped
// MoE path M = 1 with one (token, expert) pair per block-z.
template <int bits, int cb, int M, bool RESID, bool GROUPED, bool GLU = false>
void exl3_gemv_int8_launch(ggml_backend_cuda_context & ctx, const uint8_t * B, const float * x, const half * suh, const half * svh,
        float * y, int k, int n, int pairs, exl3_int8::grouped_args ga, cudaStream_t stream, exl3_int8::glu_args glu = {},
        int geometry_pairs = 0) {
    const auto kernel = exl3_int8::gemv_int8_kernel<bits, cb, M, RESID, GROUPED, false, exl3_int8::input_mode::inline_quantize, GLU>;
    const size_t cap = M > exl3_int8::MAX_M
        ? std::min(exl3_int8_smem_cap(ctx.device),
                size_t(ggml_cuda_info().devices[ctx.device].smpbo) - size_t(M) * exl3_int8::COLS * sizeof(float) - 4096)
        : exl3_int8_smem_cap(ctx.device);
    // function attributes are per device: opt this instantiation in once on each
    static bool attr_set[GGML_CUDA_MAX_DEVICES] = {};
    if (!attr_set[ctx.device]) {
        ggml_cuda_set_max_dynamic_smem(kernel, int(cap));
        attr_set[ctx.device] = true;
    }
    const int colblocks = (n + exl3_int8::COLS - 1) / exl3_int8::COLS;
    // The kernel reserves the accumulator offset even for F16 codebooks.
    const int nacc = (RESID ? 2 : 1) * M;
    // Grouped launches size the split by pair count for occupancy; their activation scales can
    // therefore differ across batches. The fixed dense geometry does not apply to this grouped path.
    int ksplit, nrows; size_t smem;
    // Keep activation scales and partial-sum order identical to smaller batches.
    // Larger specializations are admitted only when this geometry fits their cap.
    exl3_int8_geometry(bits, nacc, M, k, colblocks, geometry_pairs ? geometry_pairs : pairs,
            exl3_int8_smem_cap(ctx.device), ksplit, nrows, smem);
    if constexpr (M >= 3 && M <= 8 && exl3_int8::sm86_matrix_shape(bits, cb, M, RESID, GROUPED)) {
        if (exl3_sm86_available(ggml_cuda_info().devices[ctx.device].cc)) {
            // Byte activations, F16 transform scratch, and the head's weight ring.
            smem = size_t(nrows) * 16 * (nacc + M * 2) + exl3_int8::head_stage_bytes(bits);
        }
    }
    GGML_ASSERT(smem <= cap);
    if constexpr (cb == 2 && !GLU && !GROUPED && ((bits == 4 && !RESID && M >= 4 && M <= 8) || (bits == 6 && RESID && M >= 5 && M <= 8))) {
        if (exl3_sm86_available(ggml_cuda_info().devices[ctx.device].cc) && exl3_warpk_shape(bits, RESID, n, ksplit)) {
            exl3_warpk_launch<bits, RESID, false>(ctx, B, x, suh, svh, y, k, n, nrows, ksplit, M);
            return;
        }
    }
    ggml_cuda_pool_alloc<float> partials(ctx.pool(), size_t(ksplit) * M * pairs * n);
    int * counters = exl3_int8_counters(ctx);
    if constexpr (cb == 2 && bits == 6 && M >= 3 && M <= 8 && RESID && !GROUPED && !GLU) {
        if (exl3_sm86_available(ggml_cuda_info().devices[ctx.device].cc)) {
            const auto prepare = exl3_int8::gemv_int8_kernel<bits, cb, M, RESID, false, false, exl3_int8::input_mode::prepare>;
            const auto consume = exl3_int8::gemv_int8_kernel<bits, cb, M, RESID, false, false, exl3_int8::input_mode::consume>;
            static bool prep_attr[GGML_CUDA_MAX_DEVICES] = {};
            if (!prep_attr[ctx.device]) {
                ggml_cuda_set_max_dynamic_smem(prepare, int(cap));
                ggml_cuda_set_max_dynamic_smem(consume, int(cap));
                prep_attr[ctx.device] = true;
            }
            ggml_cuda_pool_alloc<uint8_t> prepared(ctx.pool(), size_t(ksplit) * (2 * nacc * sizeof(uint32_t) + nacc * nrows * 16));
            prepare<<<dim3(1, ksplit), exl3_int8::THREADS, smem, stream>>>(
                B, x, suh, svh, y, partials.get(), counters, k, n, nrows, ga, {}, prepared.get(), {});
            const size_t consume_smem = size_t(nacc) * nrows * 16 + exl3_int8::head_stage_bytes(bits);
            consume<<<dim3(colblocks, ksplit), exl3_int8::THREADS, consume_smem, stream>>>(
                B, x, suh, svh, y, partials.get(), counters, k, n, nrows, ga, {}, prepared.get(), {});
            return;
        }
    }
    kernel<<<dim3(colblocks, ksplit, pairs), exl3_int8::THREADS, smem, stream>>>(
        B, x, suh, svh, y, partials.get(), counters, k, n, nrows, ga, {}, nullptr, glu);
}

template <int bits, bool RESID>
void exl3_int8_run(ggml_backend_cuda_context & ctx, const float * x, const half * suh, const uint8_t * B, const half * svh,
        float * y, int m, int k, int n, cudaStream_t stream) {
    const exl3_int8::grouped_args ga {};
    switch (m) {
        case 1: exl3_gemv_int8_launch<bits, 2, 1, RESID, false>(ctx, B, x, suh, svh, y, k, n, 1, ga, stream); break;
        case 2: exl3_gemv_int8_launch<bits, 2, 2, RESID, false>(ctx, B, x, suh, svh, y, k, n, 1, ga, stream); break;
        case 3: exl3_gemv_int8_launch<bits, 2, 3, RESID, false>(ctx, B, x, suh, svh, y, k, n, 1, ga, stream); break;
        case 4: exl3_gemv_int8_launch<bits, 2, 4, RESID, false>(ctx, B, x, suh, svh, y, k, n, 1, ga, stream); break;
        case 5: exl3_gemv_int8_launch<bits, 2, 5, RESID, false>(ctx, B, x, suh, svh, y, k, n, 1, ga, stream); break;
        case 6: exl3_gemv_int8_launch<bits, 2, 6, RESID, false>(ctx, B, x, suh, svh, y, k, n, 1, ga, stream); break;
        case 7: exl3_gemv_int8_launch<bits, 2, 7, RESID, false>(ctx, B, x, suh, svh, y, k, n, 1, ga, stream); break;
        case 8: exl3_gemv_int8_launch<bits, 2, 8, RESID, false>(ctx, B, x, suh, svh, y, k, n, 1, ga, stream); break;
        default: GGML_ABORT("EXL3 int8 gemv: m = %d exceeds MAX_M", m);
    }
}

// grouped MoE launch: one block-z per (token, expert slot) pair, expert ids read on the device
template <int bits, int cb>
void exl3_moe_run(ggml_backend_cuda_context & ctx, const float * x, const half * suh, const uint8_t * B, const half * svh,
        float * y, int k, int n, int pairs, exl3_int8::grouped_args ga, cudaStream_t stream) {
    // The mul1 codebook uses int8 activations in both executors. Preserve the
    // dense executor's residual policy when an expert takes the grouped path.
    if constexpr (cb == 2) {
        if (exl3_int8_resid(bits, false)) {
            exl3_gemv_int8_launch<bits, cb, 1, true, true>(ctx, B, x, suh, svh, y, k, n, pairs, ga, stream);
            return;
        }
    }
    exl3_gemv_int8_launch<bits, cb, 1, false, true>(ctx, B, x, suh, svh, y, k, n, pairs, ga, stream);
}

// (token, expert) pairs the grouped gemv takes before the per-expert fallback. The grouped kernel
// reads an expert once per pair, the fallback reads each active expert once but pays a launch per
// expert (Qwen3.8-Flash-Next: ~15k launches for a 32-token prompt). Measured crossover on 4x3090
// (top-10 of 512 experts): 32-token prompts 2.2x faster grouped, 64-token 1.8x, 128-token 1.3x,
// equal near 256 tokens (2560 pairs), fallback ahead at 512. Larger prompts want a sorted-token
// tensor-core grouped GEMM instead of either.
constexpr int EXL3_MOE_PAIRS_MAX = 2048;

// MoE shapes the grouped kernel takes: F32 in/out, contiguous dst, pair count under the crossover
bool exl3_mul_mat_id_fast_shape(const ggml_tensor * dst) {
    const ggml_tensor * w = dst->src[0], * x = dst->src[1], * ids = dst->src[2];
    const int64_t pairs = ids->ne[0] * ids->ne[1];
    return w->ne[0] % 128 == 0 && w->ne[1] % 128 == 0 && w->ne[1] <= int64_t(EXL3_INT8_MAX_N) &&
        x->type == GGML_TYPE_F32 && x->nb[0] == sizeof(float) && dst->type == GGML_TYPE_F32 && ggml_is_contiguous(dst) &&
        ids->type == GGML_TYPE_I32 && ids->nb[0] == sizeof(int32_t) &&
        pairs >= 1 && pairs <= EXL3_MOE_PAIRS_MAX && size_t(pairs) * ((w->ne[1] + exl3_int8::COLS - 1) / exl3_int8::COLS) <= EXL3_INT8_COUNTERS &&
        dst->src[3] != nullptr && dst->src[4] != nullptr;
}

bool exl3_int8_applicable(int bits, int m, int k, int n, int cc) {
    // SM86: bounded speculative batches reuse the existing eight-row kernels
    // instead of reconstructing the entire weight matrix above eight rows.
    // Dense/head sweeps retain M<=16 for K2..4 and M<=13 for K5..8;
    // wider high-bit batches and K1 residual heads can lose to reconstruction.
    // Keep other architectures at their measured crossover.
    const int max_m = exl3_sm86_available(cc) && bits >= 2 ? (bits <= 4 ? 16 : 13) : exl3_int8::MAX_M;
    return exl3_int8_mode() != 0 && bits >= 1 && bits <= 8 && m >= 1 && m <= max_m &&
        n % 128 == 0 && k % 128 == 0 && size_t(n) <= EXL3_INT8_MAX_N;
}

} // namespace

template <int M>
static bool exl3_int8_bundle_launch(ggml_backend_cuda_context & ctx, ggml_tensor * a, ggml_tensor * b) {
    const auto kernel = exl3_int8::gemv_int8_kernel<4, 2, M, false, false, true>;
    const int k = a->src[0]->ne[0], n0 = a->ne[0], n1 = b->ne[0];
    const int c0 = (n0 + exl3_int8::COLS - 1) / exl3_int8::COLS;
    const int c1 = (n1 + exl3_int8::COLS - 1) / exl3_int8::COLS;
    const size_t cap = std::min(exl3_int8_smem_cap(ctx.device),
            size_t(ggml_cuda_info().devices[ctx.device].smpbo) - M * exl3_int8::COLS * sizeof(float) - 4096);
    int s0, r0, s1, r1;
    size_t sm0, sm1;
    exl3_int8_geometry(4, M, M, k, c0, 1, exl3_int8_smem_cap(ctx.device), s0, r0, sm0);
    exl3_int8_geometry(4, M, M, k, c1, 1, exl3_int8_smem_cap(ctx.device), s1, r1, sm1);
    if constexpr (M >= 4 && M <= 8) {
        sm0 = size_t(r0) * 16 * M * 3;
        sm1 = size_t(r1) * 16 * M * 3;
    }
    if (std::max(sm0, sm1) > cap) {
        return false;
    }
    static bool attr_set[GGML_CUDA_MAX_DEVICES] = {};
    if (!attr_set[ctx.device]) {
        ggml_cuda_set_max_dynamic_smem(kernel, int(cap));
        attr_set[ctx.device] = true;
    }
    ggml_cuda_pool_alloc<float> partials(ctx.pool(), size_t(M) * (size_t(s0) * n0 + size_t(s1) * n1));
    int * counters = exl3_int8_counters(ctx);
    const exl3_int8::bundle_args args {
        static_cast<const uint8_t *>(b->src[0]->data), static_cast<const half *>(b->src[3]->data),
        static_cast<const half *>(b->src[2]->data), static_cast<float *>(b->data),
        partials.get() + size_t(M) * s0 * n0, counters + c0, n1, r1, s1, c0 * s0, c1 * s1,
    };
    kernel<<<c0 * s0 + c1 * s1, exl3_int8::THREADS, std::max(sm0, sm1), ctx.stream()>>>(
        static_cast<const uint8_t *>(a->src[0]->data), static_cast<const float *>(a->src[1]->data),
        static_cast<const half *>(a->src[3]->data), static_cast<const half *>(a->src[2]->data),
        static_cast<float *>(a->data), partials.get(), counters, k, n0, r0, {}, args, nullptr, {});
    return true;
}

bool ggml_cuda_exl3_bundle(ggml_backend_cuda_context & ctx, ggml_tensor * a, ggml_tensor * b) {
    // Measured SM86 mul1/plain-int8 shapes. Each source keeps its own signs;
    // concatenating these weights into an ordinary projection is not equivalent.
    if (!exl3_sm86_available(ggml_cuda_info().devices[ctx.device].cc) ||
            exl3_int8_mode() == 0 || exl3_int8_mode() == 1 ||
            a->src[1] != b->src[1] || a->src[0]->type != ggml_exl3_type(4, 2) ||
            b->src[0]->type != ggml_exl3_type(4, 2) ||
            !ggml_cuda_exl3_supports_mul_mat(a) || !ggml_cuda_exl3_supports_mul_mat(b) ||
            !a->src[2] || !a->src[3] || !b->src[2] || !b->src[3] ||
            a->ne[0] > 32768 || b->ne[0] > 32768 ||
            strcmp(a->src[0]->name, "output.weight") == 0 || strcmp(b->src[0]->name, "output.weight") == 0) {
        return false;
    }
    const int m = a->ne[1], k = a->src[0]->ne[0], n = a->ne[0], n1 = b->ne[0];
    if (((m >= 4 && m <= 8) || m == 13) && n >= 4096 && n1 >= 4096 &&
            (n >= 3 * k) == (n1 >= 3 * k)) {
        // Keep each projection's original quantization slices and input signs.
        int splits, rows, splits1, rows1; size_t smem;
        exl3_int8_geometry(4, 8, 8, k, (n + 255) / 256, 1, exl3_int8_smem_cap(ctx.device), splits, rows, smem);
        exl3_int8_geometry(4, 8, 8, k, (n1 + 255) / 256, 1, exl3_int8_smem_cap(ctx.device), splits1, rows1, smem);
        if (exl3_warpk_shape(4, false, n, splits) && exl3_warpk_shape(4, false, n1, splits1)) {
            exl3_int8::warpk_pair pair {
                static_cast<const uint8_t *>(b->src[0]->data), static_cast<const half *>(b->src[3]->data),
                nullptr, static_cast<float *>(b->data), n1, rows1, splits1,
            };
            if (m == 13) {
                exl3_warpk_launch<4, false, true, 16>(ctx, static_cast<const uint8_t *>(a->src[0]->data),
                        static_cast<const float *>(a->src[1]->data),
                        static_cast<const half *>(a->src[3]->data), static_cast<const half *>(a->src[2]->data),
                        static_cast<float *>(a->data), k, n, rows, splits, m, pair,
                        static_cast<const half *>(b->src[2]->data));
                return true;
            }
            // Smaller adaptive widths use the padded eight-row executor.
            for (int row = 0; row < m; row += 8) {
                pair.output = static_cast<float *>(b->data) + size_t(row) * n1;
                exl3_warpk_launch<4, false, true>(ctx, static_cast<const uint8_t *>(a->src[0]->data),
                        static_cast<const float *>(a->src[1]->data) + size_t(row) * k,
                        static_cast<const half *>(a->src[3]->data), static_cast<const half *>(a->src[2]->data),
                        static_cast<float *>(a->data) + size_t(row) * n, k, n, rows, splits,
                        std::min(8, m - row), pair, static_cast<const half *>(b->src[2]->data));
            }
            return true;
        }
    }
    // Preserve the measured scalar fallback outside the matrix executor's shapes.
    if (m == 13 && n == n1) return false;
    switch (a->ne[1]) {
        case 1:  return exl3_int8_bundle_launch<1>(ctx, a, b);
        case 4:  return exl3_int8_bundle_launch<4>(ctx, a, b);
        case 7:  return exl3_int8_bundle_launch<7>(ctx, a, b);
        case 13: return exl3_int8_bundle_launch<13>(ctx, a, b);
        default: return false;
    }
}

bool ggml_cuda_exl3_supports_mul_mat(const ggml_tensor * dst) {
    const ggml_tensor * w   = dst->src[0];
    const ggml_tensor * x   = dst->src[1];
    const ggml_tensor * svh = dst->src[2];
    const ggml_tensor * suh = dst->src[3];
    // The loader probes buffer-type support with a bare MUL_MAT (no scale sources); the real
    // graph always carries svh/suh, which the executor asserts.
    return w != nullptr && x != nullptr &&
        ggml_cuda_is_exl3(w->type) && w->ne[0] % 128 == 0 && w->ne[1] % 128 == 0 &&
        w->ne[2] == 1 && w->ne[3] == 1 &&
        x->type == GGML_TYPE_F32 && ggml_is_contiguous(x) && x->ne[0] == w->ne[0] &&
        x->ne[2] == 1 && x->ne[3] == 1 &&
        dst->type == GGML_TYPE_F32 && ggml_is_contiguous(dst) &&
        (svh == nullptr || (svh->type == GGML_TYPE_F16 && ggml_is_contiguous(svh) && ggml_nelements(svh) == w->ne[1])) &&
        (suh == nullptr || (suh->type == GGML_TYPE_F16 && ggml_is_contiguous(suh) && ggml_nelements(suh) == w->ne[0]));
}

void ggml_cuda_exl3_reconstruct_rows(const ggml_tensor * src0, int64_t n0, int64_t n1, half * dst, cudaStream_t stream) {
    const int bits = ggml_cuda_exl3_bits(src0->type);
    const int cb   = ggml_cuda_exl3_codebook(src0->type);
    EXL3_DISPATCH(exl3_reconstruct_launch, bits, cb, static_cast<const uint8_t *>(src0->data), dst,
        int(src0->ne[0]), int(n0), int(n1), stream);
}

bool ggml_cuda_exl3_supports_mul_mat_batched(const ggml_tensor * dst) {
    const ggml_tensor * w = dst->src[0];
    const ggml_tensor * x = dst->src[1];
    if (w == nullptr || x == nullptr || w->ne[2] == 1) {
        return ggml_cuda_exl3_supports_mul_mat(dst);
    }
    const ggml_tensor * svh = dst->src[2];
    const ggml_tensor * suh = dst->src[3];
    const int64_t planes = w->ne[2];
    // weight planes matched to src1/dst planes; svh [n, planes], suh [k, planes]
    return ggml_cuda_is_exl3(w->type) && w->ne[0] % 128 == 0 && w->ne[1] % 128 == 0 && w->ne[3] == 1 &&
        x->type == GGML_TYPE_F32 && ggml_is_contiguous(x) && x->ne[0] == w->ne[0] && x->ne[2] == planes && x->ne[3] == 1 &&
        dst->type == GGML_TYPE_F32 && ggml_is_contiguous(dst) && dst->ne[2] == planes &&
        (svh == nullptr || (svh->type == GGML_TYPE_F16 && ggml_is_contiguous(svh) && ggml_nelements(svh) == w->ne[1]*planes)) &&
        (suh == nullptr || (suh->type == GGML_TYPE_F16 && ggml_is_contiguous(suh) && ggml_nelements(suh) == w->ne[0]*planes));
}

static void exl3_mul_mat_plane(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

// EXP: GGML_EXL3_CENSUS=1 lists the dense launches host code issued, by layer-stripped name and shape
static void exl3_census(const ggml_tensor * src0, const ggml_tensor * src1) {
    static const bool on = getenv("GGML_EXL3_CENSUS") != nullptr;
    if (!on) {
        return;
    }
    struct census {
        std::mutex mu;
        std::map<std::string, long long> counts;
        ~census() {
            for (const auto & entry : counts) {
                fprintf(stderr, "EXL3_CENSUS %8lld %s\n", entry.second, entry.first.c_str());
            }
        }
    };
    static census c;
    int layer = 0, end = 0;
    const char * name = src0->name;
    if (sscanf(name, "blk.%d.%n", &layer, &end) == 1 && end > 0) {
        name += end;
    }
    char key[256];
    snprintf(key, sizeof(key), "%s type=%s k=%d n=%d planes=%d m=%d", name, ggml_type_name(src0->type),
            int(src0->ne[0]), int(src0->ne[1]), int(src0->ne[2]), int(src1->ne[1]));
    std::lock_guard<std::mutex> lock(c.mu);
    c.counts[key]++;
}

// one plane per block-z of a grouped launch, at the K-split a single plane would use
template <int bits, int cb>
static void exl3_planes_run(ggml_backend_cuda_context & ctx, const float * x, const half * suh, const uint8_t * B, const half * svh,
        float * y, int k, int n, int planes, exl3_int8::grouped_args ga, cudaStream_t stream) {
    if constexpr (cb == 2) {
        if (exl3_int8_resid(bits, false)) {
            exl3_gemv_int8_launch<bits, cb, 1, true, true>(ctx, B, x, suh, svh, y, k, n, planes, ga, stream, {}, 1);
        } else {
            exl3_gemv_int8_launch<bits, cb, 1, false, true>(ctx, B, x, suh, svh, y, k, n, planes, ga, stream, {}, 1);
        }
    }
}

void ggml_cuda_mul_mat_exl3(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    exl3_census(src0, src1);
    if (src0->ne[2] == 1) {
        exl3_mul_mat_plane(ctx, src0, src1, dst);
        return;
    }
    GGML_ASSERT(ggml_cuda_exl3_supports_mul_mat_batched(dst));
    if (dst->src[2] == nullptr || dst->src[3] == nullptr) {
        GGML_ABORT("EXL3 MUL_MAT on '%s' is missing its svh/suh sources", src0->name);
    }
    // EXP: single-row decode runs every plane in one launch
    static const bool planes_one_launch = getenv("GGML_EXL3_PLANES") != nullptr && atoi(getenv("GGML_EXL3_PLANES")) != 0;
    const int bits = ggml_cuda_exl3_bits(src0->type);
    const int cb   = ggml_cuda_exl3_codebook(src0->type);
    const int k = int(src0->ne[0]), n = int(src0->ne[1]), planes = int(src0->ne[2]);
    if (planes_one_launch && cb == 2 && src1->ne[1] == 1 &&
            exl3_int8_applicable(bits, 1, k, n, ggml_cuda_info().devices[ctx.device].cc) &&
            size_t(planes) * ((n + exl3_int8::COLS - 1) / exl3_int8::COLS) <= EXL3_INT8_COUNTERS) {
        exl3_int8::grouped_args ga = {};
        ga.n_expert_used = planes;
        ga.ne11          = planes;
        ga.x_nb1         = src1->nb[2] / sizeof(float);
        ga.expert_stride = src0->nb[2];
        EXL3_DISPATCH_CB(exl3_planes_run, bits, 2, ctx, static_cast<const float *>(src1->data),
            static_cast<const half *>(dst->src[3]->data), static_cast<const uint8_t *>(src0->data),
            static_cast<const half *>(dst->src[2]->data), static_cast<float *>(dst->data), k, n, planes, ga, ctx.stream());
        return;
    }
    // batched MUL_MAT: one 2-D product per weight plane, as the MUL_MAT_ID fallback slices experts
    for (int64_t i2 = 0; i2 < src0->ne[2]; ++i2) {
        ggml_tensor w = *src0, x = *src1, y = *dst, svh = *dst->src[2], suh = *dst->src[3];
        w.ne[2] = x.ne[2] = y.ne[2] = 1;
        w.data = (char *) src0->data + i2*src0->nb[2];
        x.data = (char *) src1->data + i2*src1->nb[2];
        y.data = (char *) dst->data  + i2*dst->nb[2];
        svh.ne[0] = src0->ne[1]; svh.ne[1] = svh.ne[2] = svh.ne[3] = 1;
        svh.nb[1] = svh.nb[2] = svh.nb[3] = svh.ne[0]*svh.nb[0];
        svh.data = (char *) dst->src[2]->data + i2*svh.nb[1];
        suh.ne[0] = src0->ne[0]; suh.ne[1] = suh.ne[2] = suh.ne[3] = 1;
        suh.nb[1] = suh.nb[2] = suh.nb[3] = suh.ne[0]*suh.nb[0];
        suh.data = (char *) dst->src[3]->data + i2*suh.nb[1];
        y.src[0] = &w; y.src[1] = &x; y.src[2] = &svh; y.src[3] = &suh;
        exl3_mul_mat_plane(ctx, &w, &x, &y);
    }
}

static void exl3_mul_mat_plane(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(ggml_cuda_exl3_supports_mul_mat(dst));
    if (dst->src[2] == nullptr || dst->src[3] == nullptr) {
        GGML_ABORT("EXL3 MUL_MAT on '%s' is missing its svh/suh sources", src0->name);
    }
    const int k = int(src0->ne[0]);
    const int n = int(src0->ne[1]);
    const int m = int(src1->ne[1]);
    const int bits = ggml_cuda_exl3_bits(src0->type);
    const int cb   = ggml_cuda_exl3_codebook(src0->type);
    const half * suh = static_cast<const half *>(dst->src[3]->data);
    const half * svh = static_cast<const half *>(dst->src[2]->data);
    cudaStream_t stream = ctx.stream();
    float * y = static_cast<float *>(dst->data);

#if !defined(GGML_USE_HIP)
    // Keep one head arithmetic policy across single-row decode and verification.
    // Explicit INT8 modes retain their original executors; this is the default
    // SM86 policy, not a drafting-only switch or an expanded-weight cache.
    if (exl3_int8_mode() == -1 && exl3_sm86_available(ggml_cuda_info().devices[ctx.device].cc) && bits == 6 && cb == 2 &&
            m >= 1 && m <= 13 && k % 128 == 0 && n >= 131072 && n % 128 == 0 &&
            strcmp(src0->name, "output.weight") == 0) {
        ggml_cuda_pool_alloc<half> transformed(ctx.pool(), size_t(m) * k);
        exl3_had_in_kernel<<<dim3(k / 128, m), 32, 0, stream>>>(
            static_cast<const float *>(src1->data), suh, transformed.get(), k);
        const auto * weights = static_cast<const uint8_t *>(src0->data);
        if (m <= 8) {
            exl3_head::project<1><<<n / 32, 512, 0, stream>>>(transformed.get(), weights, y, m, k, n);
        } else {
            exl3_head::project<2><<<n / 32, 512, 0, stream>>>(transformed.get(), weights, y, m, k, n);
        }
        exl3_had_out_kernel<<<dim3(n / 128, m), 32, 0, stream>>>(y, svh, n);
        return;
    }
#endif

    // the int8 path relies on the mul1 codebook being affine in the byte sum
    if (cb == 2 && exl3_int8_applicable(bits, m, k, n, ggml_cuda_info().devices[ctx.device].cc)) {
        // int8 activation path: fused input transform, per-slice quantization, fused output transform
        const uint8_t * B = static_cast<const uint8_t *>(src0->data);
        const float * x = static_cast<const float *>(src1->data);
        const bool resid = exl3_int8_resid(bits, strcmp(src0->name, "output.weight") == 0);
        if (exl3_sm86_available(ggml_cuda_info().devices[ctx.device].cc) && m == 13 && bits == 6 && resid) {
            int splits, rows; size_t smem;
            exl3_int8_geometry(bits, 16, 8, k, (n + 255) / 256, 1,
                    exl3_int8_smem_cap(ctx.device), splits, rows, smem);
            if (exl3_warpk_shape(bits, resid, n, splits)) {
                exl3_warpk_launch<6, true, false, 16>(ctx, B, x, suh, svh, y, k, n, rows, splits, m);
                return;
            }
        }
        if (exl3_sm86_available(ggml_cuda_info().devices[ctx.device].cc) && bits == 4 &&
                m == 13 && n <= 32768 && !resid) {
            const size_t cap = std::min(exl3_int8_smem_cap(ctx.device),
                    size_t(ggml_cuda_info().devices[ctx.device].smpbo) - 13 * exl3_int8::COLS * sizeof(float) - 4096);
            int ksplit, nrows; size_t smem;
            exl3_int8_geometry(bits, 13, 13, k, (n + exl3_int8::COLS - 1) / exl3_int8::COLS,
                    1, exl3_int8_smem_cap(ctx.device), ksplit, nrows, smem);
            if (exl3_warpk_shape(bits, resid, n, ksplit)) {
                exl3_warpk_launch<4, false, false, 16>(ctx, B, x, suh, svh, y, k, n, nrows, ksplit, m);
                return;
            }
            if (smem <= cap) {
                exl3_gemv_int8_launch<4, 2, 13, false, false>(
                        ctx, B, x, suh, svh, y, k, n, 1, {}, stream);
                return;
            }
        }
        for (int row = 0; row < m; row += exl3_int8::MAX_M) {
            const int rows = std::min(exl3_int8::MAX_M, m - row);
            const float * x_rows = x + size_t(row) * k;
            float * y_rows = y + size_t(row) * n;
            switch (bits) {
#define EXL3_INT8_CASE(K) case K: resid ? exl3_int8_run<K, true>(ctx, x_rows, suh, B, svh, y_rows, rows, k, n, stream) \
                                       : exl3_int8_run<K, false>(ctx, x_rows, suh, B, svh, y_rows, rows, k, n, stream); break;
                EXL3_INT8_CASE(1) EXL3_INT8_CASE(2) EXL3_INT8_CASE(3) EXL3_INT8_CASE(4)
                EXL3_INT8_CASE(5) EXL3_INT8_CASE(6) EXL3_INT8_CASE(7) EXL3_INT8_CASE(8)
#undef EXL3_INT8_CASE
                default: GGML_ABORT("EXL3 int8 path: unsupported bit width %d", bits);
            }
        }
        return;
    }

    // input transform: xh = had128(x * suh) / sqrt(128), F16 [m][k]
    ggml_cuda_pool_alloc<half> xh(ctx.pool(), size_t(m) * k);
    exl3_had_in_kernel<<<dim3(k / 128, m), 32, 0, stream>>>(
        static_cast<const float *>(src1->data), suh, xh.get(), k);

#if !defined(GGML_USE_HIP)
    // Consume decoded shared tiles instead of reconstructing the entire
    // projection. SM75 wins at short batches, and up to 128 rows on wide
    // outputs; its narrower shapes favor cuBLAS sooner than SM86's do.
    const int cc_gemm = ggml_cuda_info().devices[ctx.device].cc;
    const bool turing_gemm = ggml_cuda_exl3_turing_gemm_supported(
        cc_gemm, ggml_cuda_highest_compiled_arch(cc_gemm), m, n, k);
    if (bits == 4 && cb == 2 &&
            ((exl3_sm86_available(cc_gemm) && m >= 17) || turing_gemm)) {
        const uint8_t * weights = static_cast<const uint8_t *>(src0->data);
        const int nsm = ggml_cuda_info().devices[ctx.device].nsm;
        // Short batches benefit from smaller row tiles. Keep enough blocks for
        // narrow outputs: BM128 halves their grid and can lose to BM32/64.
        if (m <= 32 || (m <= 64 && n / 64 < nsm)) {
            exl3_gemm_kernel<4, 2, 32, 3><<<dim3(n / 64, (m + 31) / 32), 256, 0, stream>>>(weights, xh.get(), y, k, n, m);
        } else if (m <= 64 || (m <= 128 && n / 64 < (3 * nsm + 1) / 2)) {
            exl3_gemm_kernel<4, 2, 64, 2><<<dim3(n / 64, (m + 63) / 64), 256, 0, stream>>>(weights, xh.get(), y, k, n, m);
        } else {
            const dim3 grid(n / 64, (m + 127) / 128);
            const int blocks = grid.x * grid.y;
            const int sms = ggml_cuda_info().devices[ctx.device].nsm;
            // A third resident CTA shortens some launch tails, but its tighter
            // register budget loses when two CTAs/SM finish in as few waves.
            const int waves2 = (blocks + 2 * sms - 1) / (2 * sms);
            const int waves3 = (blocks + 3 * sms - 1) / (3 * sms);
            if (waves3 < waves2) {
                exl3_gemm_kernel<4, 2, 128, 3><<<grid, 256, 0, stream>>>(weights, xh.get(), y, k, n, m);
            } else {
                exl3_gemm_kernel<4, 2, 128, 2><<<grid, 256, 0, stream>>>(weights, xh.get(), y, k, n, m);
            }
        }
        exl3_had_out_kernel<<<dim3(n / 128, m), 32, 0, stream>>>(y, svh, n);
        return;
    }
#endif

#if !defined(GGML_USE_HIP)
    if (m <= EXL3_GEMV_MAX_M && ampere_mma_available(ggml_cuda_info().devices[ctx.device].cc)) {
        const int sms = ggml_cuda_info().devices[ctx.device].nsm;
        EXL3_DISPATCH(exl3_gemv_launch, bits, cb, xh.get(), static_cast<const uint8_t *>(src0->data), y, m, k, n, sms, stream);
    } else
#endif
    {
        // Prefill, or pre-Ampere FP16 decode: reconstruct row chunks and use cuBLAS (F32 accumulate).
        constexpr size_t chunk_bytes = size_t(256) << 20;
        const int rows_per_chunk = int(std::max<int64_t>(128, std::min<int64_t>(n, int64_t(chunk_bytes / (size_t(k) * sizeof(half))) / 128 * 128)));
        ggml_cuda_pool_alloc<half> w(ctx.pool(), size_t(rows_per_chunk) * k);
        const float alpha = 1.0f;
        const float beta  = 0.0f;
        CUBLAS_CHECK(cublasSetStream(ctx.cublas_handle(), stream));
        for (int row0 = 0; row0 < n; row0 += rows_per_chunk) {
            const int rows = std::min(rows_per_chunk, n - row0);
            ggml_cuda_exl3_reconstruct_rows(src0, row0, row0 + rows, w.get(), stream);
            CUBLAS_CHECK(cublasGemmEx(ctx.cublas_handle(), CUBLAS_OP_T, CUBLAS_OP_N, rows, m, k,
                &alpha, w.get(), CUDA_R_16F, k, xh.get(), CUDA_R_16F, k,
                &beta, y + row0, CUDA_R_32F, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
    }
    // output transform in place: y = had128(y) / sqrt(128) * svh
    exl3_had_out_kernel<<<dim3(n / 128, m), 32, 0, stream>>>(y, svh, n);
}

bool ggml_cuda_mul_mat_exl3_glu(ggml_backend_cuda_context & ctx, const ggml_tensor * glu, ggml_tensor * dst,
        const ggml_tensor * residual, ggml_tensor * sum) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * gate = glu->src[0];
    const ggml_tensor * up   = glu->src[1];
    if (!ggml_cuda_exl3_supports_mul_mat(dst) || dst->src[1] != glu || dst->src[2] == nullptr || dst->src[3] == nullptr ||
            glu->op != GGML_OP_GLU || ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU_CLAMP || up == nullptr ||
            ggml_get_op_params_i32(glu, 1) != 0 || gate->type != GGML_TYPE_F32 || up->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(gate) || !ggml_is_contiguous(up) ||
            !ggml_are_same_shape(gate, glu) || !ggml_are_same_shape(up, glu)) {
        return false;
    }
    const int k = int(src0->ne[0]);
    const int n = int(src0->ne[1]);
    const int bits = ggml_cuda_exl3_bits(src0->type);
    // Single-row plain int8 only: the one executor the int8 path reaches for these shapes.
    if (glu->ne[1] != 1 || ggml_cuda_exl3_codebook(src0->type) != 2 || strcmp(src0->name, "output.weight") == 0 ||
            !exl3_int8_applicable(bits, 1, k, n, ggml_cuda_info().devices[ctx.device].cc) || exl3_int8_resid(bits, false)) {
        return false;
    }
    const uint8_t * B = static_cast<const uint8_t *>(src0->data);
    const float * x = static_cast<const float *>(gate->data);
    const half * suh = static_cast<const half *>(dst->src[3]->data);
    const half * svh = static_cast<const half *>(dst->src[2]->data);
    float * y = static_cast<float *>(sum ? sum->data : dst->data);
    const exl3_int8::glu_args args { static_cast<const float *>(up->data), ggml_get_op_params_f32(glu, 3),
        sum ? static_cast<const float *>(residual->data) : nullptr };
    switch (bits) {
#define EXL3_GLU_CASE(K) case K: exl3_gemv_int8_launch<K, 2, 1, false, false, true>(ctx, B, x, suh, svh, y, k, n, 1, {}, ctx.stream(), args); return true;
        EXL3_GLU_CASE(2) EXL3_GLU_CASE(3) EXL3_GLU_CASE(4) EXL3_GLU_CASE(5) EXL3_GLU_CASE(6)
#undef EXL3_GLU_CASE
        default: return false;
    }
}

bool ggml_cuda_exl3_mul_mat_id_fast(const ggml_tensor * dst) {
    return exl3_int8_mode() != 0 && exl3_mul_mat_id_fast_shape(dst);
}

// The grouped kernel keeps few loads in flight: reading zero-copy host memory through an IOMMU
// it pays a translation miss per page and falls to ~4 GB/s, while a streaming copy runs near
// link rate. Routed launches therefore copy their host-resident experts into VRAM scratch first.
static int exl3_stage_slots(int64_t pairs, int64_t n_expert, size_t expert_size) {
    static const int slots = [] {
        int64_t value = 16;
        moe_cache_env_i64("GGML_CUDA_MOE_STAGE", 0, 256, value);
        return int(value);
    }();
    if (expert_size % sizeof(int4) != 0) {
        return 0;
    }
    return int(std::min<int64_t>({slots, pairs, n_expert}));
}

// One block: copies the table to out, then points up to slots distinct selected experts that live
// in host memory [lo, hi) at scratch and lists their sources after the table (null past the last).
// A launch that does not log its own pairs passes the moe-cache route log.
// The copy destinations follow the sources: a landing slot while the pool offers one
// (the copy is then the expert's cache fill), else scratch.
// Expert window (y set): the table holds the experts from id_lo on, and the n_out wide output rows
// of pairs routed outside it are zeroed here, since the launch skips them.
// CPU lane (lane.box set): a staged miss may be split by output block instead. The bus then copies
// only the first blocks to scratch, and each pair on that expert becomes a host job for the rest.
// The byte count of each copy follows the destinations.
static __global__ void exl3_stage_plan(const void * const * table, const int32_t * ids, int n_used, int n_rows,
        int64_t stride, int n_expert, const char * lo, const char * hi, char * scratch, size_t expert_size, int slots,
        const void ** out, int32_t * log, ggml_moe_cache_land * land, const uint8_t * value, ggml_moe_cache_land_peers peers,
        int id_lo, float * y, int n_out, exl3_lane_args lane, const uint8_t * host_skip) {
    extern __shared__ uint32_t used[];
    __shared__ int n_staged;
    __shared__ int n_landed;
    __shared__ int land_floor;
    __shared__ int peer_floor[2];
    __shared__ int n_gated;
    __shared__ int n_lane;
    __shared__ int n_pairs;
    __shared__ int n_miss_pairs;
    int32_t * staged = (int32_t *) (used + (n_expert + 31) / 32);
    int32_t * fetched = staged + slots; // the landing record a prefetch left for the miss, else -1
    for (int pair = 0; y && pair < n_used * n_rows; pair++) {
        const int32_t e = ids[(pair / n_used) * stride + pair % n_used] - id_lo;
        if (e >= 0 && e < n_expert) {
            continue;
        }
        for (int i = threadIdx.x; i < n_out; i += blockDim.x) {
            y[size_t(pair) * n_out + i] = 0.0f;
        }
    }
    for (int e = threadIdx.x; e < n_expert; e += blockDim.x) {
        out[e] = table[e];
    }
    for (int i = threadIdx.x; i < (n_expert + 31) / 32; i += blockDim.x) {
        used[i] = 0;
    }
    if (threadIdx.x == 0) {
        n_staged = 0;
        n_pairs = 0;
        n_miss_pairs = 0;
        if (lane.box) {
            lane.st->n_job = 0;
        }
        if (log) {
            log[0] = n_used * n_rows;
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < n_used * n_rows; i += blockDim.x) {
        const int32_t e = ids[(i / n_used) * stride + i % n_used] - id_lo;
        if (log) {
            log[1 + i] = e;
        }
        if (e < 0 || e >= n_expert) {
            continue;
        }
        if (host_skip && host_skip[(i / n_used) * stride + i % n_used]) {
            out[e] = nullptr; // the host computes it: no copy, the launch skips it
            continue;
        }
        const char * p = (const char *) table[e];
        const uint32_t bit = 1u << (e % 32);
        if (land) {
            atomicAdd(&n_pairs, 1);
            if (p >= lo && p < hi) {
                atomicAdd(&n_miss_pairs, 1);
            }
        }
        if (p >= lo && p < hi && !(atomicOr(&used[e / 32], bit) & bit)) {
            const int k = atomicAdd(&n_staged, 1);
            if (k < slots) {
                out[n_expert + k] = p;
                staged[k] = e;
            }
        }
    }
    __syncthreads();
    for (int k = n_staged + threadIdx.x; k < slots; k += blockDim.x) {
        out[n_expert + k] = nullptr;
    }
    if (threadIdx.x == 0 && lane.census) {
        const int at = lane.census[0];
        lane.census[1 + (at & (exl3_census_ring - 1))] = min(n_staged, slots);
        __threadfence_system();
        lane.census[0] = at + 1;
    }
    if (threadIdx.x == 0 && land) {
        land->pairs += n_pairs;
        land->miss_pairs += n_miss_pairs;
        land->staged += n_staged;
        land->unstaged += max(n_staged - slots, 0);
    }
    if (n_staged == 0) {
        if (threadIdx.x == 0 && lane.always) {
            lane.box->n_job = 0;
            const uint32_t ticket = ++lane.st->ticket;
            __threadfence_system();
            lane.box->seq = ticket;
        }
        return;
    }
    const int n = min(n_staged, slots);
    for (int k = threadIdx.x; k < n; k += blockDim.x) {
        fetched[k] = -1;
    }
    if (threadIdx.x == 0) {
        n_landed = land ? land->count : 0;
        land_floor = land && value ? land->floor : 0;
        n_gated = 0;
    } else if (threadIdx.x <= 2) {
        peer_floor[threadIdx.x - 1] = ggml_moe_cache_land_floor(peers.land[threadIdx.x - 1], peers.value[threadIdx.x - 1]);
    }
    __syncthreads();
    for (int k = threadIdx.x; land_floor > 0 && k < n; k += blockDim.x) {
        const int e = staged[k];
        bool wanted = value[e] + 1 > land_floor;
        // one decision per expert: a sibling matrix with demand of its own that earned its slot lands this one too
        for (int m = 0; m < 2 && !wanted; ++m) {
            const int v = peer_floor[m] != INT_MAX ? peers.value[m][e] : 0;
            wanted = v > 0 && v + 1 > peer_floor[m];
        }
        if (!wanted) {
            fetched[k] = -2; // not wanted more than the resident its slot would evict: scratch, no landing
            atomicAdd(&n_gated, 1);
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < n_landed; i += blockDim.x) {
        if (land->table[i] != table) {
            continue;
        }
        const int32_t e = land->expert[i];
        for (int k = 0; k < n; k++) {
            if (staged[k] == e) {
                fetched[k] = i;
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int taken = n_landed;
        const int offered = land ? land->n : 0;
        int hits = 0;
        int n_scratch = 0;
        const int n_block = n_out / 128;
        const int block0 = (n_block * lane.link_num + 128) / 256;
        int n_job = 0;
        for (int k = 0; k < n; k++) {
            char * d = scratch + k * expert_size;
            size_t bytes = expert_size;
            int n_pair = 0;
            out[n_expert + 3 * slots + k] = (const void *) intptr_t(-1);
            if (lane.box && fetched[k] < 0 && (block0 < n_block || lane.meet)) {
                for (int i = 0; i < n_used * n_rows; i++) {
                    n_pair += ids[(i / n_used) * stride + i % n_used] - id_lo == staged[k];
                }
                if (n_job + n_pair > exl3_lane_max_jobs ||
                        (lane.land_every > 0 && lane.st->misses++ % lane.land_every == 0)) {
                    n_pair = 0;
                }
            }
            if (n_pair == 1 && lane.meet) {
                // the copy and the host meet somewhere in the matrix; the fetch reads where
                for (int i = 0; i < n_used * n_rows; i++) {
                    if (ids[(i / n_used) * stride + i % n_used] - id_lo == staged[k]) {
                        lane.st->pair[n_job] = i;
                    }
                }
                lane.st->expert[n_job] = staged[k];
                lane.st->block0[n_job] = 0;
                lane.st->meet[n_job] = 1;
                lane.st->tail[n_job] = nullptr;
                if (lane.meet_land > 0 && taken < offered && lane.st->met++ % lane.meet_land == 0) {
                    d = land->slot[taken];
                    land->table[taken] = table;
                    land->expert[taken] = staged[k];
                    taken++;
                    lane.st->tail[n_job] = d;
                }
                lane.st->claim[n_job] = 0;
                lane.box->w[n_job] = out[n_expert + k];
                lane.box->block0[n_job] = 0;
                lane.box->meet[n_job] = 1;
                lane.box->cpu_low[n_job] = n_block;
                lane.box->gpu_next[n_job] = 0;
                out[n_expert + 3 * slots + k] = (const void *) intptr_t(n_job);
                n_job++;
            } else if (n_pair > 0 && block0 < n_block && !lane.meet) {
                for (int i = 0; i < n_used * n_rows; i++) {
                    if (ids[(i / n_used) * stride + i % n_used] - id_lo != staged[k]) {
                        continue;
                    }
                    lane.st->pair[n_job] = i;
                    lane.st->expert[n_job] = staged[k];
                    lane.st->block0[n_job] = block0;
                    lane.st->meet[n_job] = 0;
                    lane.box->w[n_job] = out[n_expert + k];
                    lane.box->block0[n_job] = block0;
                    lane.box->meet[n_job] = 0;
                    n_job++;
                }
                bytes = block0 * (expert_size / n_block);
            } else if (fetched[k] >= 0) {
                d = land->slot[fetched[k]];
                out[n_expert + k] = nullptr;
                hits++;
            } else if (taken < offered && fetched[k] == -1) {
                d = land->slot[taken];
                land->table[taken] = table;
                land->expert[taken] = staged[k];
                taken++;
            } else if (land && fetched[k] == -1) {
                n_scratch++;
            }
            out[staged[k]] = d;
            out[n_expert + slots + k] = d;
            out[n_expert + 2 * slots + k] = (const void *) bytes;
        }
        if (land && taken != n_landed) {
            land->count = taken;
        }
        if (hits) {
            land->fetch_hits += hits;
        }
        if (n_gated) {
            land->gated += n_gated;
        }
        if (n_scratch) {
            land->scratch += n_scratch;
        }
        n_lane = n_job;
    }
    if (!lane.box) {
        return;
    }
    __syncthreads();
    // each job's inputs: the pair's activation row and its expert's scale rows
    for (int j = 0; j < n_lane; j++) {
        const int pair = lane.st->pair[j], e = lane.st->expert[j];
        const float * x = lane.x + (pair / n_used) * lane.x_nb2 + (lane.ne11 == 1 ? 0 : (pair % n_used) * lane.x_nb1);
        char * in = lane.in + j * exl3_lane_in_bytes;
        float * jx = (float *) in;
        uint16_t * jsuh = (uint16_t *) (in + size_t(exl3_lane_max_dim) * 4);
        uint16_t * jsvh = (uint16_t *) (in + size_t(exl3_lane_max_dim) * 6);
        for (int i = threadIdx.x; i < lane.k; i += blockDim.x) {
            jx[i] = x[i];
            jsuh[i] = lane.suh[size_t(e) * lane.k + i];
        }
        for (int i = threadIdx.x; i < n_out; i += blockDim.x) {
            jsvh[i] = lane.svh[size_t(e) * n_out + i];
        }
    }
    __syncthreads();
    if (threadIdx.x == 0 && (n_lane > 0 || lane.always)) {
        lane.box->n_job = n_lane;
        lane.box->type = lane.type;
        lane.box->k = lane.k;
        lane.box->n = n_out;
        lane.st->n_job = n_lane;
        const uint32_t ticket = ++lane.st->ticket;
        __threadfence_system();
        lane.box->seq = ticket;
    }
}

// grid (blocks per expert, slots): four independent 16-byte loads in flight per thread
static __global__ void exl3_stage_copy(const void * const * src) {
    const int4 * s = (const int4 *) src[blockIdx.y];
    if (!s) {
        return;
    }
    int4 * d = (int4 *) src[gridDim.y + blockIdx.y];
    const size_t n = (size_t) src[2 * gridDim.y + blockIdx.y] / sizeof(int4);
    const size_t step = size_t(gridDim.x) * blockDim.x;
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += 4 * step) {
        int4 v[4];
#pragma unroll
        for (int j = 0; j < 4; j++) {
            if (i + j * step < n) {
                v[j] = s[i + j * step];
            }
        }
#pragma unroll
        for (int j = 0; j < 4; j++) {
            if (i + j * step < n) {
                d[i + j * step] = v[j];
            }
        }
    }
}

// Meet mode copy, grid (blocks per expert, slots): a met slot's first meet_ctas blocks claim 16 KiB
// chunks in order and stop at the host's watermark; other slots copy whole as exl3_stage_copy does.
// table: sources, destinations, byte counts, then each slot's meet job (-1 = none).
static __global__ void exl3_stage_copy_meet(const void * const * src, exl3_lane_box * box, exl3_lane_state * st,
        size_t expert_size, int n_block, int meet_ctas) {
    const int slots = gridDim.y;
    const int m = int(intptr_t(src[3 * slots + blockIdx.y]));
    const int4 * s = (const int4 *) src[blockIdx.y];
    if (!s) {
        return;
    }
    int4 * d = (int4 *) src[slots + blockIdx.y];
    if (m < 0) {
        const size_t n = (size_t) src[2 * slots + blockIdx.y] / sizeof(int4);
        const size_t step = size_t(gridDim.x) * blockDim.x;
        for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += 4 * step) {
            int4 v[4];
#pragma unroll
            for (int j = 0; j < 4; j++) {
                if (i + j * step < n) {
                    v[j] = s[i + j * step];
                }
            }
#pragma unroll
            for (int j = 0; j < 4; j++) {
                if (i + j * step < n) {
                    d[i + j * step] = v[j];
                }
            }
        }
        return;
    }
    if (int(blockIdx.x) >= meet_ctas) {
        return;
    }
    constexpr int chunk = 32768 / sizeof(int4);
    const size_t block_n = expert_size / n_block / sizeof(int4);
    const int per_block = int((block_n + chunk - 1) / chunk);
    __shared__ int claim[2];
    // a claim stops at the host's watermark; the next claim (atomic + mapped read) overlaps the loads
    auto take = [&]() {
        int c = atomicAdd(&st->claim[m], 1);
        const int b = c / per_block;
        if (b >= n_block || b >= box->cpu_low[m]) {
            return -1;
        }
        box->gpu_next[m] = b + 1;
        return c;
    };
    if (threadIdx.x == 0) {
        claim[0] = take();
    }
    __syncthreads();
    for (int it = 0; ; it ^= 1) {
        const int c = claim[it];
        if (c < 0) {
            return;
        }
        const size_t lo = size_t(c / per_block) * block_n + size_t(c % per_block) * chunk;
        const size_t hi = min(lo + chunk, size_t(c / per_block + 1) * block_n);
        int4 v[chunk / 256];
#pragma unroll
        for (int j = 0; j < chunk / 256; j++) {
            const size_t i = lo + j * 256 + threadIdx.x;
            if (i < hi) {
                v[j] = s[i];
            }
        }
        if (threadIdx.x == 0) {
            claim[it ^ 1] = take();
        }
#pragma unroll
        for (int j = 0; j < chunk / 256; j++) {
            const size_t i = lo + j * 256 + threadIdx.x;
            if (i < hi) {
                d[i] = v[j];
            }
        }
        __syncthreads();
    }
}

// Peer lane, on the serving device: waits for the peer's plan of the same launch, then lays its jobs
// out as a grouped launch of exl3_lane_max_jobs pairs (job j = pair j = expert j, -1 past the last).
// table: [jobs] weight bases, then the stage copy's sources, destinations and byte counts.
// ids: [jobs] then each job's first block.
static __global__ void exl3_peer_plan(const exl3_lane_state * st, const exl3_lane_box * box, const char * in, char * scratch,
        size_t expert_size, const void ** table, int32_t * ids, float * x, uint16_t * suh, uint16_t * svh, int k, int n) {
    __shared__ int n_job;
    if (threadIdx.x == 0) {
        const uint32_t ticket = st->ticket;
        const long long t0 = clock64();
        while (*(const volatile uint32_t *) &box->seq != ticket) {
            if (clock64() - t0 > 20000000000ll) {
                __trap(); // the peer never planned this launch
            }
        }
        n_job = box->n_job;
        const size_t block_bytes = expert_size / (n / 128);
        for (int j = 0; j < exl3_lane_max_jobs; j++) {
            const bool on = j < n_job;
            const int b0 = on ? box->block0[j] : 0;
            char * d = scratch + j * expert_size;
            ids[j] = on ? j : -1;
            ids[exl3_lane_max_jobs + j] = b0;
            table[j] = d;
            table[exl3_lane_max_jobs + j] = on ? (const char *) box->w[j] + b0 * block_bytes : nullptr;
            table[2 * exl3_lane_max_jobs + j] = d + b0 * block_bytes;
            table[3 * exl3_lane_max_jobs + j] = (const void *) ((n / 128 - b0) * block_bytes);
        }
    }
    __syncthreads();
    for (int j = 0; j < n_job; j++) {
        const char * job = in + j * exl3_lane_in_bytes;
        const float * jx = (const float *) job;
        const uint16_t * jsuh = (const uint16_t *) (job + size_t(exl3_lane_max_dim) * 4);
        const uint16_t * jsvh = (const uint16_t *) (job + size_t(exl3_lane_max_dim) * 6);
        for (int i = threadIdx.x; i < k; i += blockDim.x) {
            x[size_t(j) * k + i] = jx[i];
            suh[size_t(j) * k + i] = jsuh[i];
        }
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            svh[size_t(j) * n + i] = jsvh[i];
        }
    }
}

// grid (n / 256, jobs): the served columns go to the peer's mailbox
static __global__ void exl3_peer_post(const int32_t * ids, const float * y, float * y_peer, int n) {
    const int j = blockIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (ids[j] < 0 || col >= n || col < ids[exl3_lane_max_jobs + j] * 128) {
        return;
    }
    y_peer[size_t(j) * exl3_lane_max_dim + col] = y[size_t(j) * n + col];
}

static __global__ void exl3_peer_done(const exl3_lane_state * st, exl3_lane_box * box) {
    __threadfence_system();
    box->done = st->ticket;
}

template <int bits, int cb>
static void exl3_peer_run(ggml_backend_cuda_context & ctx, const exl3_lane_args & lane, int k, int n, size_t expert_size,
        cudaStream_t stream) {
    const int jobs = exl3_lane_max_jobs;
    ggml_cuda_pool_alloc<const void *> table(ctx.pool(), 4 * jobs);
    ggml_cuda_pool_alloc<int32_t> ids(ctx.pool(), 2 * jobs);
    ggml_cuda_pool_alloc<float> x(ctx.pool(), size_t(jobs) * k);
    ggml_cuda_pool_alloc<float> y(ctx.pool(), size_t(jobs) * n);
    ggml_cuda_pool_alloc<uint16_t> scales(ctx.pool(), size_t(jobs) * (k + n));
    ggml_cuda_pool_alloc<char> scratch(ctx.pool(), size_t(jobs) * expert_size);
    uint16_t * suh = scales.get(), * svh = scales.get() + size_t(jobs) * k;
    exl3_peer_plan<<<1, 256, 0, stream>>>(lane.st, lane.peer_box, lane.peer_in, scratch.get(), expert_size, table.get(),
            ids.get(), x.get(), suh, svh, k, n);
    exl3_stage_copy<<<dim3(64, jobs), 256, 0, stream>>>(table.get() + jobs);
    exl3_int8::grouped_args ga;
    ga.ids           = ids.get();
    ga.ids_nb1       = jobs;
    ga.n_expert_used = jobs;
    ga.ne11          = jobs;
    ga.x_nb1         = k;
    ga.x_nb2         = size_t(jobs) * k;
    ga.expert_stride = expert_size;
    ga.table         = table.get();
    exl3_moe_run<bits, cb>(ctx, x.get(), reinterpret_cast<const half *>(suh), nullptr, reinterpret_cast<const half *>(svh),
            y.get(), k, n, jobs, ga, stream);
    exl3_peer_post<<<dim3((n + 255) / 256, jobs), 256, 0, stream>>>(ids.get(), y.get(), lane.peer_y, n);
    exl3_peer_done<<<1, 1, 0, stream>>>(lane.st, const_cast<exl3_lane_box *>(lane.peer_box));
    CUDA_CHECK(cudaGetLastError());
}

// The resolved route's per-expert pointers for one launch, its host-resident experts staged.
static const void * const * exl3_route_stage(ggml_moe_cache_route_table & route, const ggml_tensor * w, const ggml_tensor * ids,
        int32_t * log, ggml_cuda_pool_alloc<const void *> & table, ggml_cuda_pool_alloc<char> & scratch, cudaStream_t stream,
        int id_lo = 0, float * y = nullptr, const exl3_lane_args & lane = {}, const uint8_t * host_skip = nullptr) {
    const int64_t n_expert = w->ne[2];
    const int slots = exl3_stage_slots(ids->ne[0] * ids->ne[1], n_expert, w->nb[2]);
    if (slots <= 0) {
        return route.table;
    }
    if (route.tier) {
        ggml_moe_tier_arena(route.tier, &route.host_lo, &route.host_hi);
    }
    table.alloc(n_expert + 4 * slots);
    scratch.alloc(size_t(slots) * w->nb[2]);
    exl3_stage_plan<<<1, 256, ((n_expert + 31) / 32 + 2 * slots) * sizeof(uint32_t), stream>>>(route.table,
            static_cast<const int32_t *>(ids->data), int(ids->ne[0]), int(ids->ne[1]), ids->nb[1] / sizeof(int32_t),
            int(n_expert), route.host_lo, route.host_hi, scratch.get(), w->nb[2], slots, table.get(), log, route.land,
            route.value, route.peers,
            id_lo, y, int(w->ne[1]), lane, host_skip);
    if (lane.box && lane.meet) {
        exl3_stage_copy_meet<<<dim3(64, slots), 256, 0, stream>>>(table.get() + n_expert, lane.box, lane.st, w->nb[2],
                int(w->ne[1] / 128), lane.meet_ctas);
    } else {
        exl3_stage_copy<<<dim3(64, slots), 256, 0, stream>>>(table.get() + n_expert);
    }
    return table.get();
}

// Expert windows this file's launch takes whole: the plan zeroes the rows of other devices' experts.
bool ggml_cuda_exl3_mul_mat_id_window(const ggml_tensor * dst) {
    const ggml_tensor * w = dst->src[0], * ids = dst->src[2];
    ggml_moe_cache_route_table route;
    return ggml_cuda_is_exl3(w->type) && ggml_cuda_exl3_mul_mat_id_fast(dst) &&
        ggml_mmid_window_n_local(dst) == w->ne[2] && exl3_stage_slots(ids->ne[0] * ids->ne[1], w->ne[2], w->nb[2]) > 0 &&
        ggml_moe_cache_route_find(w->data, route);
}

void ggml_cuda_mul_mat_id_exl3(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * w = dst->src[0], * x = dst->src[1], * ids = dst->src[2];
    const ggml_tensor * svh = dst->src[3], * suh = dst->src[4];
    GGML_ASSERT(exl3_mul_mat_id_fast_shape(dst));
    const int k = int(w->ne[0]), n = int(w->ne[1]);
    const int bits = ggml_cuda_exl3_bits(w->type);
    const int cb   = ggml_cuda_exl3_codebook(w->type);
    exl3_int8::grouped_args ga;
    ga.ids           = static_cast<const int32_t *>(ids->data);
    ga.ids_nb1       = int(ids->nb[1] / sizeof(int32_t));
    ga.n_expert_used = int(ids->ne[0]);
    ga.ne11          = int(x->ne[1]);
    ga.x_nb1         = x->nb[1] / sizeof(float);
    ga.x_nb2         = x->nb[2] / sizeof(float);
    ga.expert_stride = w->nb[2];
    ga.n_local       = ggml_mmid_window_n_local(dst);
    ga.id_lo         = ga.n_local != 0 ? ggml_mmid_window_lo(dst) : 0;
    const void * svh_data = svh->data, * suh_data = suh->data;
    cudaStream_t stream = ctx.stream();
    const int pairs = int(ids->ne[0] * ids->ne[1]);
    ggml_moe_cache_route_table route;
    ggml_cuda_pool_alloc<const void *> stage_table(ctx.pool());
    ggml_cuda_pool_alloc<char> stage_scratch(ctx.pool());
    exl3_lane_args lane;
    const uint8_t * host_skip = nullptr;
    if (ggml_moe_cache_route_find(w->data, route)) {
        // EXP: GGML_EXL3_ID_TRACE=<file> appends one text line of routed expert ids per row (synchronous readback)
        static FILE * id_trace = getenv("GGML_EXL3_ID_TRACE") ? fopen(getenv("GGML_EXL3_ID_TRACE"), "a") : nullptr;
        if (id_trace) {
            static std::mutex id_trace_mu;
            std::vector<int32_t> host(size_t(ga.ids_nb1) * ids->ne[1]);
            CUDA_CHECK(cudaMemcpyAsync(host.data(), ids->data, host.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            std::lock_guard<std::mutex> lock(id_trace_mu);
            for (int64_t r = 0; r < ids->ne[1]; r++) {
                fprintf(id_trace, "%d %s", ctx.device, w->name);
                for (int j = 0; j < ga.n_expert_used; j++) {
                    fprintf(id_trace, " %d", host[size_t(r) * ga.ids_nb1 + j]);
                }
                fputc('\n', id_trace);
            }
            fflush(id_trace);
        }
        ga.route_log = route.log;
        if (route.scales[0]) {
            svh_data = route.scales[0];
            suh_data = route.scales[1];
        }
        ggml_moe_tier_resolve(route, nullptr, ids, x, stream, ga.id_lo);
        // meet-land: the last side copy finishes before this plan reuses the lane state or reads its slots
        ggml_cuda_exl3_lane_wait_tail(ctx.device, stream);
        // EXP moe-cpu-share: the layer's host-assigned misses run on the host, uncopied
        host_skip = ggml_moe_cpu_share_exl3_launch(dst, route, stream, ga.id_lo, ga.n_local);
        // decode-sized launches only: a prefill launch has more misses than the host can take
        if (pairs <= 64 && cb == 2 && !host_skip) {
            lane = ggml_cuda_exl3_lane_begin(ctx.device, w->type, k, n, w->nb[2]);
            lane.x     = static_cast<const float *>(x->data);
            lane.x_nb1 = ga.x_nb1;
            lane.x_nb2 = ga.x_nb2;
            lane.ne11  = ga.ne11;
            lane.suh   = static_cast<const uint16_t *>(suh_data);
            lane.svh   = static_cast<const uint16_t *>(svh_data);
            lane.census = ggml_cuda_exl3_miss_census(ctx.device);
            // a peer lane pairs the devices' launches by order: only launches every device makes
            if (lane.always && ga.n_local == 0) {
                lane = {};
            }
            static std::atomic<int> traced{0};
            if (getenv("GGML_EXL3_PEER_TRACE") && traced.fetch_add(1) < 80) {
                GGML_LOG_WARN("EXP exl3 lane launch dev=%d %s pairs=%d n_local=%d lo=%d lane=%d\n", ctx.device, w->name, pairs,
                    ga.n_local, ga.id_lo, int(lane.box != nullptr));
            }
        }
        ga.table = exl3_route_stage(route, w, ids, nullptr, stage_table, stage_scratch, stream, ga.id_lo,
                ga.n_local != 0 ? static_cast<float *>(dst->data) : nullptr, lane, host_skip);
    }
    GGML_ASSERT(ga.n_local == 0 || ga.table != route.table); // a window's foreign rows are zeroed by the stage plan
    EXL3_DISPATCH(exl3_moe_run, bits, cb, ctx, static_cast<const float *>(x->data), static_cast<const half *>(suh_data),
        static_cast<const uint8_t *>(w->data), static_cast<const half *>(svh_data), static_cast<float *>(dst->data), k, n, pairs, ga, stream);
    if (lane.peer_box) {
        EXL3_DISPATCH(exl3_peer_run, bits, cb, ctx, lane, k, n, w->nb[2], stream);
    }
    ggml_cuda_exl3_lane_fetch(lane, static_cast<float *>(dst->data), n, stream, w->nb[2]);
}

template <int BG, int BD, int BS>
static void exl3_moe_fused_launch(ggml_backend_cuda_context & ctx, const exl3_moe_fused::args & a) {
    const auto kernel = exl3_moe_fused::moe<BG, BD, BS>;
    static int occ[GGML_CUDA_MAX_DEVICES] = {};
    if (occ[ctx.device] == 0) {
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ[ctx.device], kernel, exl3_moe_fused::THREADS, 0));
    }
    const int grid = occ[ctx.device] * ggml_cuda_info().devices[ctx.device].nsm;
    kernel<<<grid, exl3_moe_fused::THREADS, 0, ctx.stream()>>>(a);
    CUDA_CHECK(cudaGetLastError());
}

bool ggml_cuda_exl3_moe_fused(ggml_backend_cuda_context & ctx, const ggml_tensor * up, const ggml_tensor * gate,
        const ggml_tensor * down, float limit, const ggml_tensor * weights, const ggml_tensor * sh_up,
        const ggml_tensor * sh_gate, const ggml_tensor * sh_down, ggml_tensor * dst, bool dst_aliases_src) {
    static const bool enabled = [] {
        const char * e = getenv("GGML_EXL3_MOE_FUSED");
        return e == nullptr || atoi(e) != 0;
    }();
    {
        static int said = 0;
        if (up->src[2]->ne[1] == 1 && said < 6) {
            said++;
            GGML_LOG_WARN("EXP exl3 fused enter %s sh=%d enabled=%d int8=%d\n", up->src[0]->name, int(sh_gate != nullptr), int(enabled), exl3_int8_mode());
        }
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!enabled || GGML_CUDA_CC_IS_AMD(cc) || cc < GGML_CUDA_CC_AMPERE ||
            ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_AMPERE || exl3_int8_mode() == 0) {
        return false;
    }
    const ggml_tensor * wu = up->src[0], * wg = gate->src[0], * wd = down->src[0];
    const ggml_tensor * x = up->src[1], * ids = up->src[2];
    const int bg = ggml_cuda_exl3_bits(wg->type), bd = ggml_cuda_exl3_bits(wd->type);
    const int k1 = int(wg->ne[0]), n1 = int(wg->ne[1]);
    const int n_used = int(ids->ne[0]), n_tok = int(ids->ne[1]);
    // shared expert: plain MUL_MATs on the same rows, n1 wide, one bit width
    const int bs = sh_gate ? ggml_cuda_exl3_bits(sh_gate->src[0]->type) : 0;
    if (sh_gate) {
        const ggml_tensor * sx = sh_gate->src[1];
        for (const ggml_tensor * mm : { sh_up, sh_gate, sh_down }) {
            if (!ggml_cuda_exl3_supports_mul_mat(mm) || mm->src[2] == nullptr || mm->src[3] == nullptr ||
                    ggml_cuda_exl3_codebook(mm->src[0]->type) != 2 || ggml_cuda_exl3_bits(mm->src[0]->type) != bs ||
                    exl3_int8_resid(bs, false)) {
                static int said = 0;
                if (n_tok == 1 && said < 4) {
                    said++;
                    GGML_LOG_WARN("EXP exl3 fused shared reject %s sup=%d cb=%d bits=%d bs=%d\n", mm->src[0]->name, int(ggml_cuda_exl3_supports_mul_mat(mm)),
                        ggml_cuda_exl3_codebook(mm->src[0]->type), ggml_cuda_exl3_bits(mm->src[0]->type), bs);
                }
                return false;
            }
        }
        // same rows of the same tensor: equal addresses alone could be a reused buffer
        const ggml_tensor * sroot = sx->view_src ? sx->view_src : sx;
        const ggml_tensor * xroot = x->view_src ? x->view_src : x;
        if ((bs != bg && bs != 4) || sh_up->src[1] != sx || sroot != xroot || sx->data != x->data ||sx->ne[1] != n_tok || sx->nb[1] != x->nb[2] ||
                sh_gate->src[0]->ne[0] != k1 || sh_gate->src[0]->ne[1] != n1 || !ggml_are_same_shape(sh_up->src[0], sh_gate->src[0]) ||
                sh_down->src[0]->ne[0] != n1 || sh_down->src[0]->ne[1] != k1) {
            static int said = 0;
            if (n_tok == 1 && said < 4) {
                said++;
                GGML_LOG_WARN("EXP exl3 fused shared layout reject bs=%d bg=%d sg=%dx%d\n", bs, bg, int(sh_gate->src[0]->ne[0]), int(sh_gate->src[0]->ne[1]));
            }
            return false;
        }
    }
    const int n_shared = sh_gate ? n_tok : 0, pairs = n_shared + n_used * n_tok;
    for (const ggml_tensor * mm : { up, gate, down }) {
        ggml_moe_cache_route_table route;
        {
            // EXP: why a layer stays unfused
            static int said = 0;
            const bool r = ggml_moe_cache_route_find(mm->src[0]->data, route);
            const int why = !ggml_cuda_is_exl3(mm->src[0]->type) ? 1 : ggml_cuda_exl3_codebook(mm->src[0]->type) != 2 ? 2 :
                !exl3_mul_mat_id_fast_shape(mm) ? 3 : ggml_mmid_window_n_local(mm) != 0 ? 4 :
                r && exl3_stage_slots(pairs, mm->src[0]->ne[2], mm->src[0]->nb[2]) <= 0 ? 5 : r && n_used * n_tok > moe_cache_route_log_max ? 6 :
                exl3_int8_resid(ggml_cuda_exl3_bits(mm->src[0]->type), false) ? 7 : 0;
            if (why && said < 8) {
                said++;
                GGML_LOG_WARN("EXP exl3 fused reject why=%d routed=%d %s n_tok=%d\n", why, int(r), mm->src[0]->name, n_tok);
            }
        }
        if (!ggml_cuda_is_exl3(mm->src[0]->type) || ggml_cuda_exl3_codebook(mm->src[0]->type) != 2 ||
                !exl3_mul_mat_id_fast_shape(mm) || ggml_mmid_window_n_local(mm) != 0 ||
                // routed experts are read through staged tables, and the route log holds every pair
                (ggml_moe_cache_route_find(mm->src[0]->data, route) &&
                    (exl3_stage_slots(pairs, mm->src[0]->ne[2], mm->src[0]->nb[2]) <= 0 || n_used * n_tok > moe_cache_route_log_max)) ||
                exl3_int8_resid(ggml_cuda_exl3_bits(mm->src[0]->type), false)) {
            return false;
        }
    }
    // a few tokens, gate/up with identical layout, down mapping n1 back to k1
    if (wu->type != wg->type || bg != bd || bg < 2 || bg > 4 || gate->src[1] != x || gate->src[2] != ids || down->src[2] != ids ||
            !ggml_are_same_shape(wu, wg) || wu->nb[2] != wg->nb[2] || wd->ne[0] != n1 || wd->ne[1] != k1 ||
            k1 % (128 * exl3_moe_fused::NG1) != 0 || n1 % 128 != 0 ||
            n_tok > exl3_moe_fused::MAX_TOKENS || x->ne[1] != 1 || x->ne[2] != n_tok || x->ne[3] != 1 ||
            weights->nb[1] != sizeof(float) || dst->ne[0] != k1 || ggml_nrows(dst) != n_tok || !ggml_is_contiguous(dst) ||
            size_t(exl3_moe_fused::sync_count(pairs, k1)) > EXL3_INT8_COUNTERS) {
        static int said = 0;
        if (n_tok <= exl3_moe_fused::MAX_TOKENS && said < 4) {
            said++;
            GGML_LOG_WARN("EXP exl3 fused shape reject %s n_tok=%d bg=%d bd=%d types=%d k1=%d n1=%d\n", wg->name, n_tok, bg, bd, int(wu->type == wg->type), k1, n1);
        }
        return false;
    }

    {
        static int said = 0;
        if (said < 4) {
            said++;
            GGML_LOG_WARN("EXP exl3 fused launch %s n_tok=%d shared=%d\n", wg->name, n_tok, int(sh_gate != nullptr));
        }
    }
    const int KW1 = k1 / 128 / exl3_moe_fused::NG1, KW2 = (n1 / 128 + exl3_moe_fused::NG2 - 1) / exl3_moe_fused::NG2;
    ggml_cuda_pool_alloc<float> part1(ctx.pool(), size_t(pairs) * 2 * KW1 * n1);
    ggml_cuda_pool_alloc<float> part2(ctx.pool(), size_t(pairs) * KW2 * k1);
    ggml_cuda_pool_alloc<uint32_t> xq2(ctx.pool(), size_t(pairs) * n1);
    ggml_cuda_pool_alloc<float2> xs2(ctx.pool(), size_t(pairs) * (n1 / 128));
    // items read ids/weights/x until late in the launch, so an aliased dst is written via scratch
    ggml_cuda_pool_alloc<float> out_tmp(ctx.pool());
    if (dst_aliases_src) {
        out_tmp.alloc(size_t(n_tok) * k1);
    }

    exl3_moe_fused::args a {};
    const ggml_tensor * mats[2][3] = { { gate, up, down }, { sh_gate, sh_up, sh_down } };
    for (int s = 0; s < (sh_gate ? 2 : 1); ++s) {
        for (int m = 0; m < 3; ++m) {
            // MUL_MAT_ID carries svh/suh in src[3]/src[4], MUL_MAT in src[2]/src[3]
            const ggml_tensor * mm = mats[s][m];
            a.m[s][m] = { static_cast<const uint8_t *>(mm->src[0]->data), s ? 0 : mm->src[0]->nb[2],
                static_cast<const half *>(mm->src[s ? 3 : 4]->data), static_cast<const half *>(mm->src[s ? 2 : 3]->data), nullptr };
        }
    }
    // device-routed experts: gate and up resolve together (their launch input hints the next layer), then down
    ggml_moe_cache_route_table routes[3];
    // declared in allocation order: the pool frees strictly last-in first-out
    ggml_cuda_pool_alloc<const void *> table_g(ctx.pool());
    ggml_cuda_pool_alloc<char> scratch_g(ctx.pool());
    ggml_cuda_pool_alloc<const void *> table_u(ctx.pool());
    ggml_cuda_pool_alloc<char> scratch_u(ctx.pool());
    ggml_cuda_pool_alloc<const void *> table_d(ctx.pool());
    ggml_cuda_pool_alloc<char> scratch_d(ctx.pool());
    ggml_cuda_pool_alloc<const void *> * stage_table[3] = { &table_g, &table_u, &table_d };
    ggml_cuda_pool_alloc<char> * stage_scratch[3] = { &scratch_g, &scratch_u, &scratch_d };
    bool routed[3];
    for (int m = 0; m < 3; ++m) {
        routed[m] = ggml_moe_cache_route_find(mats[0][m]->src[0]->data, routes[m]);
    }
    if (routed[0] || routed[1]) {
        const int first = routed[0] ? 0 : 1;
        ggml_moe_tier_resolve(routes[first], routed[0] && routed[1] ? &routes[1] : nullptr, ids, x, ctx.stream());
    }
    if (routed[2]) {
        ggml_moe_tier_resolve(routes[2], nullptr, ids, nullptr, ctx.stream());
    }
    for (int m = 0; m < 3; ++m) {
        if (!routed[m]) {
            continue;
        }
        if (routes[m].scales[0]) {
            a.m[0][m].svh = static_cast<const half *>(routes[m].scales[0]);
            a.m[0][m].suh = static_cast<const half *>(routes[m].scales[1]);
        }
        a.m[0][m].table = exl3_route_stage(routes[m], mats[0][m]->src[0], ids, routes[m].log, *stage_table[m], *stage_scratch[m], ctx.stream());
    }
    a.x = static_cast<const float *>(x->data);           a.x_nb1 = int(x->nb[2] / sizeof(float));
    a.ids = static_cast<const int32_t *>(ids->data);     a.ids_nb1 = int(ids->nb[1] / sizeof(int32_t));
    a.w = static_cast<const float *>(weights->data);     a.w_nb1 = int(weights->nb[2] / sizeof(float));
    a.n_used = n_used;
    a.n_tok = n_tok;
    a.pairs = pairs;
    a.limit = limit;
    a.out = dst_aliases_src ? out_tmp.get() : static_cast<float *>(dst->data);
    a.part1 = part1.get(); a.part2 = part2.get(); a.xq2 = xq2.get(); a.xs2 = xs2.get();
    a.sync = exl3_int8_counters(ctx);
    a.k1 = k1; a.n1 = n1;
    switch (bg * 10 + bs) {
        case 20: exl3_moe_fused_launch<2, 2, 0>(ctx, a); break;
        case 22: exl3_moe_fused_launch<2, 2, 2>(ctx, a); break;
        case 24: exl3_moe_fused_launch<2, 2, 4>(ctx, a); break;
        case 30: exl3_moe_fused_launch<3, 3, 0>(ctx, a); break;
        case 33: exl3_moe_fused_launch<3, 3, 3>(ctx, a); break;
        case 34: exl3_moe_fused_launch<3, 3, 4>(ctx, a); break;
        case 40: exl3_moe_fused_launch<4, 4, 0>(ctx, a); break;
        case 44: exl3_moe_fused_launch<4, 4, 4>(ctx, a); break;
        default: GGML_ABORT("unreachable");
    }
    if (dst_aliases_src) {
        CUDA_CHECK(cudaMemcpyAsync(dst->data, a.out, size_t(n_tok) * k1 * sizeof(float), cudaMemcpyDeviceToDevice, ctx.stream()));
    }
    return true;
}

// The cache receives CPU-transformed activations and returns untransformed
// dot products. It needs no NVIDIA MMA instructions; keep its accumulation
// order and F16 codebook rounding identical to the CPU fallback on HIP too.
template<int cb>
__device__ __forceinline__ float exl3_cache_value(uint32_t state) {
#if defined(GGML_USE_HIP)
    if constexpr (cb == 2) {
        const uint32_t x = state * 0x83dcd12du;
        const uint16_t sum = 0x6400 + (x & 255) + ((x >> 8) & 255) +
                             ((x >> 16) & 255) + (x >> 24);
        return __half2float(__float2half_rn(fmaf(__half2float(__ushort_as_half(sum)),
            __half2float(__ushort_as_half(0x1eee)), __half2float(__ushort_as_half(0xc931)))));
    } else {
        uint32_t x = cb == 1 ? state * 0xcbac1fedu : state * 89226354u + 64248484u;
        x = (x & 0x8fff8fffu) ^ 0x3b603b60u;
        return __half2float(__float2half_rn(__half2float(__ushort_as_half(uint16_t(x))) +
                                           __half2float(__ushort_as_half(uint16_t(x >> 16)))));
    }
#else
    return __half2float(exl3::decode_3inst<cb>(state));
#endif
}

template<int bits, int cb>
__global__ void exl3_cache_dot(const uint8_t * weights, const float * activations,
        const int32_t * slots, const int32_t * activation_ids, float * output,
        int k, int n, size_t expert_bytes, int activation_rows) {
    const int col = blockIdx.x*128 + threadIdx.x;
    const int row = blockIdx.y;
    if (col >= n) return;
    const int activation = activation_ids ? activation_ids[row] : row % activation_rows;
    const float * x = activations + size_t(activation)*k;
    const uint8_t * w = weights + size_t(slots[row])*expert_bytes;
    float sum = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 860
    // Expose independent tile loads/decodes without changing the FMA order.
    // SM86 sweeps across expert shapes favor four tiles for mul1 2-4 bit,
    // two for 3inst 8-bit. Other combinations regress on some down shapes.
    constexpr int tile_unroll = cb == 2 && bits >= 2 && bits <= 4 ? 4 :
                               cb == 0 && bits == 8 ? 2 : 1;
#pragma unroll tile_unroll
#endif
    for (int kt = 0; kt < k/16; ++kt) {
        const uint32_t * tile = reinterpret_cast<const uint32_t *>(
            w + (size_t(col/16) * (k/16) + kt) * 32 * bits);
        const int c = col%16;
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int element = ((c%8)*4+(r%8)/2)*8 + r%2 + (r/8)*2 + (c/8)*4;
            const int pos = ((element+1)*bits + 256*bits - 16) % (256*bits);
            const uint64_t words = (uint64_t(tile[pos/32]) << 32) | tile[(pos/32+1) % (8*bits)];
            const uint32_t state = (words >> (48-pos%32)) & 65535;
            sum = fmaf(exl3_cache_value<cb>(state), x[kt*16+r], sum);
        }
    }
    output[size_t(row)*n+col] = sum;
}

template<int bits, int cb>
void exl3_cache_launch(const void * weights, const float * activations,
        const int32_t * slots, const int32_t * activation_ids, float * output,
        int k, int n, size_t expert_bytes, int rows, int activation_rows, cudaStream_t stream) {
    exl3_cache_dot<bits, cb><<<dim3((n+127)/128, rows), 128, 0, stream>>>(
        static_cast<const uint8_t *>(weights), activations, slots, activation_ids,
        output, k, n, expert_bytes, activation_rows);
}

void ggml_cuda_exl3_cache_mmv(const void * weights, ggml_type type,
        const float * activations, const int32_t * slots, const int32_t * activation_ids,
        float * output, int k, int n, size_t expert_bytes, int rows, int activation_rows, cudaStream_t stream) {
    EXL3_DISPATCH(exl3_cache_launch, ggml_exl3_bits(type), ggml_exl3_codebook(type),
        weights, activations, slots, activation_ids, output, k, n, expert_bytes, rows, activation_rows, stream);
}
