#include "mmvq.cuh"
#include "moe-weighted-reduction.cuh"
#include "mmvf.cuh"
#include "convert.cuh"
#include "inkling2.cuh"
#include "mmvq-tuning.h"
#include "moe-cache-mmv-tuning.h"
#include "moe-cache.cuh"
#include "moe-cpu-share.cuh"
#include "moe-stage.cuh"
#include "moe-tier.cuh"
#include "quantize.cuh"
#include "fwht.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"
#include "cp-async.cuh"
#if !defined(GGML_USE_HIP)
#include "mmq.cuh"
#include "humming-fp8.cuh"
#include "humming-fp8-block.cuh"
#include "marlin-q4-a32.cuh"
#include "marlin-q8-g128.cuh"
#include "marlin-common.cuh"
#endif

#include <atomic>
#include <mutex>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <unordered_map>
#include <vector>

// only enabled on DGX Spark, where it is a gain on every type below. On the higher-bandwidth parts the kernel
// has little exposed latency left to hide and the extra requests cost more than they save.
// For perf data, see https://github.com/ggml-org/llama.cpp/pull/26705#issuecomment-5569335031
#if __CUDA_ARCH__ == GGML_CUDA_CC_DGX_SPARK
// returns true only for those quants that benefit from prefetch and false otherwise
static constexpr __host__ __device__ bool mmvq_should_prefetch(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
            return true;
        default:
            return false;
    }
}

static __device__ __forceinline__ void mmvq_prefetch_l2(const void * p) {
    asm volatile("prefetch.global.L2 [%0];" :: "l"(p));
}
#endif

struct ggml_cuda_mmvq_fusion_args_device : ggml_cuda_mm_fusion_args_device {
    float post_scale = 1.0f;
    bool  post_silu = false;
    bool  x_scale_f32 = false;
    bool  round_scale = false;
    const float * conv_prefix = nullptr;
    const float * conv_weight = nullptr;
    float * conv_state = nullptr;
    bool prefetch_weights = false; // immutable dense weights only
    // Device-routed MUL_MAT_ID: per-expert weight pointers (VRAM cache slot or
    // host memory) and mapped logs of the routed experts for the cache host.
    const void * const * x_table = nullptr;
    const void * const * gate_table = nullptr;
    int32_t * x_route_log = nullptr;
    int32_t * gate_route_log = nullptr;
    // Routed entries computed on the host instead (moe-cpu-share).
    ggml_moe_cpu_share_args share;
    // Inkling-2 fused merged gate_up + SITU activation.
    bool  use_situ = false;
    float situ_s[4] = {};
    float situ_b[4] = {};
};

typedef float (*vec_dot_q_cuda_t)(const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs);

#if !defined(GGML_USE_HIP)
static nv_bfloat16 * ggml_cuda_humming_get_input(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src,
    size_t count,
    cudaStream_t stream,
    ggml_cuda_pool_alloc<nv_bfloat16> & fallback);

static __global__ void dequantize_fp8_block_bf16_kernel(
        const uint8_t * weight,
        const float * scale,
        nv_bfloat16 * dst,
        int64_t k,
        int64_t n,
        int64_t batches) {
    const int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= k * n * batches) {
        return;
    }
    const int64_t batch = index / (k * n);
    const int64_t local = index - batch * k * n;
    const int64_t row = local / k;
    const int64_t col = local - row * k;
    const int64_t n_blocks = n / 128;
    const int64_t all_n_blocks = n_blocks * batches;
    const float block_scale = scale[(col / 128) * all_n_blocks + batch * n_blocks + row / 128];
    dst[index] = __float2bfloat16(ggml_cuda_e4m3_to_fp32(weight[index]) * block_scale);
}

void ggml_cuda_dequantize_fp8_block_bf16(
        const ggml_tensor * weight,
        const ggml_tensor * scale,
        nv_bfloat16 * dst,
        cudaStream_t stream) {
    GGML_ASSERT(weight->type == GGML_TYPE_F8_E4M3 && scale->type == GGML_TYPE_F32);
    GGML_ASSERT(weight->ne[0] % 128 == 0 && weight->ne[1] % 128 == 0 && weight->ne[3] == 1);
    GGML_ASSERT(scale->ne[0] == weight->ne[1] * weight->ne[2] / 128 &&
                scale->ne[1] == weight->ne[0] / 128 && scale->ne[2] == 1 && scale->ne[3] == 1);
    const int64_t count = weight->ne[0] * weight->ne[1] * weight->ne[2];
    constexpr int threads = 256;
    dequantize_fp8_block_bf16_kernel<<<(count + threads - 1) / threads, threads, 0, stream>>>(
        static_cast<const uint8_t *>(weight->data), static_cast<const float *>(scale->data),
        dst, weight->ne[0], weight->ne[1], weight->ne[2]);
}

// The MUL_MAT contract a Marlin executor serves, independent of whether the
// weight is currently repacked. The pre-capture canonicalization pass uses the
// same predicate, so a repacked weight can never reach a canonical executor.
static bool ggml_cuda_marlin_accepts_mul_mat(
        ggml_type weight_type,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * ids,
        const ggml_tensor * dst) {
    return src0->type == weight_type && ids == nullptr &&
        src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        src0->ne[2] == 1 && src0->ne[3] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1 &&
        dst->ne[2] == 1 && dst->ne[3] == 1 &&
        ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst) &&
        src1->ne[0] == src0->ne[0] && dst->ne[0] == src0->ne[1] && dst->ne[1] == src1->ne[1];
}

bool ggml_cuda_marlin_q4_a32_accepts_mul_mat(
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
        const ggml_tensor * dst, int cc) {
    return ggml_cuda_marlin_q4_a32_enabled() &&
        ggml_cuda_marlin_accepts_mul_mat(GGML_TYPE_Q4_A32, src0, src1, ids, dst) &&
        ggml_cuda_marlin_q4_a32_supports_shape(src0->ne[1], src0->ne[0], src1->ne[1], cc);
}

bool ggml_cuda_marlin_q8_g128_accepts_mul_mat(
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
        const ggml_tensor * dst, int cc) {
    return ggml_cuda_marlin_q8_g128_enabled() &&
        ggml_cuda_marlin_accepts_mul_mat(GGML_TYPE_Q8_0_G128, src0, src1, ids, dst) &&
        ggml_cuda_marlin_q8_g128_supports_shape(src0->ne[1], src0->ne[0], src1->ne[1], cc);
}

using marlin_dequant_fn = void (*)(const void *, nv_bfloat16 *, int64_t, int64_t, int64_t, int64_t, cudaStream_t);

// Large-batch route for a Marlin-repacked weight: dequantize row chunks of the
// private layout to BF16 and multiply with cuBLAS. output is [m][n], BF16 for
// a fused epilogue or F32 written straight into the graph tensor.
static void ggml_cuda_marlin_gemm_bf16(
        ggml_backend_cuda_context & ctx,
        marlin_dequant_fn dequant,
        const void * storage,
        const nv_bfloat16 * input,
        void * output,
        cudaDataType_t output_type,
        int64_t n,
        int64_t k,
        int64_t m,
        cudaStream_t stream) {
    // One chunk per matrix unless the BF16 copy would be very large: small
    // chunks cost more in cuBLAS host overhead and split-K inefficiency than
    // they save in cache residency (A100: 3116 chunks/pass added ~200 ms).
    constexpr size_t chunk_bytes = size_t(256) << 20;
    const int64_t rows_per_chunk = std::max<int64_t>(64,
        std::min<int64_t>(n, int64_t(chunk_bytes / (size_t(k) * sizeof(nv_bfloat16))) / 64 * 64));
    ggml_cuda_pool_alloc<nv_bfloat16> weight(ctx.pool(), size_t(rows_per_chunk) * k);
    const float alpha = 1.0f;
    const float beta  = 0.0f;
    CUBLAS_CHECK(cublasSetStream(ctx.cublas_handle(), stream));
    for (int64_t row0 = 0; row0 < n; row0 += rows_per_chunk) {
        const int64_t rows = std::min(rows_per_chunk, n - row0);
        dequant(storage, weight.get(), n, k, row0, rows, stream);
        void * out = static_cast<char *>(output) + row0 * (output_type == CUDA_R_32F ? sizeof(float) : sizeof(nv_bfloat16));
        CUBLAS_CHECK(cublasGemmEx(ctx.cublas_handle(), CUBLAS_OP_T, CUBLAS_OP_N, rows, m, k,
            &alpha, weight.get(), CUDA_R_16BF, k, input, CUDA_R_16BF, k,
            &beta, out, output_type, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
}

bool ggml_cuda_mul_mat_marlin_q4_a32(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * ids,
        ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!ggml_cuda_marlin_q4_a32_accepts_mul_mat(src0, src1, ids, dst, cc)) {
        return false;
    }

    const ggml_tensor * gate = fusion != nullptr ? fusion->gate : nullptr;
    if (fusion != nullptr && (fusion->x_scale != nullptr || fusion->gate_scale != nullptr ||
            fusion->x_bias != nullptr || fusion->gate_bias != nullptr)) {
        return false;
    }
    static const bool disable_glu = std::getenv("GGML_CUDA_DISABLE_MARLIN_Q4_GLU") != nullptr;
    static const bool disable_residual = std::getenv("GGML_CUDA_DISABLE_MARLIN_RESIDUAL") != nullptr;
    if ((disable_glu && gate != nullptr) || (disable_residual && fusion != nullptr && fusion->residual != nullptr)) {
        return false;
    }
    if (gate != nullptr && (fusion->glu_op != GGML_GLU_OP_SWIGLU ||
            gate->type != GGML_TYPE_Q4_A32 || !ggml_are_same_shape(gate, src0) ||
            !ggml_are_same_stride(gate, src0) || !ggml_is_contiguous(gate))) {
        return false;
    }

    const int64_t k = src0->ne[0];
    const int64_t n = src0->ne[1];
    const int64_t m = src1->ne[1];
    const int max_shared = int(ggml_cuda_info().devices[ctx.device].smpbo);
    const int sms = ggml_cuda_info().devices[ctx.device].nsm;

    cudaStream_t stream = ctx.stream();
    if (!ggml_cuda_marlin_q4_a32_is_repacked(src0) ||
            (gate != nullptr && !ggml_cuda_marlin_q4_a32_is_repacked(gate))) {
        return false;
    }

    auto prepare_weight = [&](const ggml_tensor * weight) {
        ggml_cuda_marlin_q4_a32_layout entry;
        entry.weight_size = size_t(n) * k / 2;
        entry.scale_size  = size_t(n) * k / QG4_A32 * sizeof(nv_bfloat16);
        entry.zero_size   = size_t(n) * k / QG4_A32 / 2;
        entry.weight = weight->data;
        entry.scale  = static_cast<char *>(weight->data) + entry.weight_size;
        entry.zero   = static_cast<char *>(entry.scale) + entry.scale_size;
        return entry;
    };
    const ggml_cuda_marlin_q4_a32_layout entry = prepare_weight(src0);
    const ggml_cuda_marlin_q4_a32_layout gate_entry = gate != nullptr ? prepare_weight(gate) :
        ggml_cuda_marlin_q4_a32_layout{};

    // One 2n-wide gate|up launch only wins at decode-sized batches; prefill keeps
    // two narrow launches (measured on the A100, see the architecture plan).
    const bool pair_launch = gate != nullptr && m <= 8;
    auto & lock_storage = ctx.humming_fp8_locks[ctx.curr_stream_no];
    const size_t required_locks = ((m + 15) / 16) * (((pair_launch ? 2 : 1) * n + 63) / 64);
    if (lock_storage.count < required_locks) {
        if (lock_storage.ptr != nullptr) {
            lock_storage.retired.push_back(lock_storage.ptr);
        }
        CUDA_CHECK(cudaMalloc(&lock_storage.ptr, required_locks * sizeof(int32_t)));
        CUDA_CHECK(cudaMemsetAsync(lock_storage.ptr, 0, required_locks * sizeof(int32_t), stream));
        lock_storage.count = required_locks;
    }

    ggml_cuda_pool_alloc<nv_bfloat16> input_fallback(ctx.pool());
    nv_bfloat16 * input = ggml_cuda_humming_get_input(ctx, src1, size_t(m) * k, stream, input_fallback);
    if (input == nullptr) {
        return false;
    }
    ggml_cuda_pool_alloc<nv_bfloat16> output_scratch(ctx.pool());
    nv_bfloat16 * output = output_scratch.alloc(size_t(m) * n * (pair_launch ? 2 : 1));
    ggml_cuda_pool_alloc<nv_bfloat16> gate_output(ctx.pool());
    if (gate != nullptr && !pair_launch) {
        gate_output.alloc(size_t(m) * n);
    }
    // Unfused projections take the GEMM result as F32 directly; fused epilogues
    // consume the BF16 scratch exactly as they do after a Marlin launch.
    const bool direct_f32 = gate == nullptr && (fusion == nullptr || fusion->residual == nullptr);
    if (pair_launch) {
        const bool retain_bf16 = fusion->retain_bf16_output;
        ggml_cuda_marlin_q4_a32_launch(
            input, entry.weight, entry.scale, entry.zero,
            gate_entry.weight, gate_entry.scale, gate_entry.zero,
            output, false, lock_storage.ptr, n, k, m, max_shared, sms, stream);
        ggml_cuda_humming_fp8_swiglu_paired(output, dst->data, m, n, retain_bf16, stream);
        if (retain_bf16) {
            ctx.humming_bf16_activations.insert(dst);
        }
        return true;
    }
    // SM86 prefill: canonicalize one projection at a time for grouped INT8 MMQ.
    // Smaller batches keep Marlin: the conversion costs more than MMQ saves.
    // Bound workspace and leave the large vocabulary projection unchanged.
    const size_t canonical_bytes = ggml_nbytes(src0);
    // MMQ loads full K tiles, including padding after the last weight row.
    const size_t canonical_padding = ggml_row_size(src0->type, GGML_PAD(k, MATRIX_ROW_PADDING) - k);
    if (cc == 860 && m >= 256 && canonical_bytes + canonical_padding <= 64 * 1024 * 1024 &&
            ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
            (gate == nullptr || ggml_backend_buffer_get_usage(gate->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS)) {
        ggml_cuda_pool_alloc<char> canonical(ctx.pool(), canonical_bytes + canonical_padding);
        if (canonical_padding != 0) {
            CUDA_CHECK(cudaMemsetAsync(canonical.get() + canonical_bytes, 0, canonical_padding, stream));
        }
        ggml_cuda_pool_alloc<float> input_f32(ctx.pool(), size_t(m) * k);
        ggml_cuda_pool_alloc<float> result_f32(ctx.pool());
        if (!direct_f32) {
            result_f32.alloc(size_t(m) * n);
        }
        ggml_cuda_humming_fp8_output_bf16_to_f32(input, nullptr, input_f32.get(), size_t(m) * k, stream);
        ggml_tensor x = *src1;
        x.data = input_f32.get();
        auto project = [&](const ggml_tensor * weight, nv_bfloat16 * result) {
            ggml_cuda_marlin_q4_a32_canonical_async(weight->data, canonical.get(), n, k, stream);
            ggml_tensor w = *weight;
            w.data = canonical.get();
            ggml_tensor y = *dst;
            y.data = direct_f32 ? dst->data : result_f32.get();
            ggml_cuda_mul_mat_q(ctx, &w, &x, nullptr, &y);
            if (!direct_f32) {
                ggml_cuda_humming_fp8_input_f32_to_bf16(result_f32.get(), result, size_t(m) * n, stream);
            }
        };
        project(src0, output);
        if (gate != nullptr) {
            project(gate, gate_output.get());
        }
        if (direct_f32) {
            return true;
        }
    } else if (m >= ggml_cuda_marlin::gemm_min_m()) {
        ggml_cuda_marlin_gemm_bf16(ctx, ggml_cuda_marlin_q4_a32_dequant_bf16, src0->data, input,
            direct_f32 ? dst->data : static_cast<void *>(output), direct_f32 ? CUDA_R_32F : CUDA_R_16BF, n, k, m, stream);
        if (gate != nullptr) {
            ggml_cuda_marlin_gemm_bf16(ctx, ggml_cuda_marlin_q4_a32_dequant_bf16, gate->data, input,
                gate_output.get(), CUDA_R_16BF, n, k, m, stream);
        }
        if (direct_f32) {
            return true;
        }
    } else {
        // An unfused projection writes F32 straight into the graph tensor.
        ggml_cuda_marlin_q4_a32_launch(
            input, entry.weight, entry.scale, entry.zero, nullptr, nullptr, nullptr,
            direct_f32 ? dst->data : static_cast<void *>(output), direct_f32, lock_storage.ptr,
            n, k, m, max_shared, sms, stream);
        if (gate != nullptr) {
            ggml_cuda_marlin_q4_a32_launch(
                input, gate_entry.weight, gate_entry.scale, gate_entry.zero, nullptr, nullptr, nullptr,
                gate_output.get(), false, lock_storage.ptr, n, k, m, max_shared, sms, stream);
        }
        if (direct_f32) {
            return true;
        }
    }

    if (fusion != nullptr && fusion->residual != nullptr &&
            ggml_cuda_humming_finish_residual_rms(ctx, fusion, output, dst, n, m, stream)) {
        // The fused epilogue materializes the required F32 graph outputs and
        // preserves a BF16 normalized activation for following projections.
    } else if (gate != nullptr && fusion != nullptr && fusion->retain_bf16_output) {
        ggml_cuda_humming_fp8_swiglu_bf16(
            output, gate_output.get(), static_cast<nv_bfloat16 *>(dst->data), size_t(m) * n, stream);
        ctx.humming_bf16_activations.insert(dst);
    } else {
        ggml_cuda_humming_fp8_output_bf16_to_f32(
            output, gate != nullptr ? gate_output.get() : nullptr,
            static_cast<float *>(dst->data), size_t(m) * n, stream);
    }
    return true;
}

bool ggml_cuda_mul_mat_marlin_q8_g128(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * ids,
        ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!ggml_cuda_marlin_q8_g128_accepts_mul_mat(src0, src1, ids, dst, cc)) {
        return false;
    }

    // The fusions requested for this executor are gate/up + SwiGLU (optionally
    // retaining the BF16 result for a Marlin consumer) and the residual + RMS
    // norm epilogue of an unfused projection.
    static const bool disable_glu = std::getenv("GGML_CUDA_DISABLE_MARLIN_Q8_GLU") != nullptr;
    static const bool disable_residual = std::getenv("GGML_CUDA_DISABLE_MARLIN_RESIDUAL") != nullptr;
    const ggml_tensor * gate = fusion != nullptr ? fusion->gate : nullptr;
    if (disable_residual && fusion != nullptr && fusion->residual != nullptr) {
        return false;
    }
    if (fusion != nullptr && ((gate == nullptr) == (fusion->residual == nullptr) ||
            fusion->x_scale != nullptr || fusion->gate_scale != nullptr ||
            fusion->x_bias != nullptr || fusion->gate_bias != nullptr)) {
        return false;
    }
    if (gate != nullptr && (disable_glu || fusion->glu_op != GGML_GLU_OP_SWIGLU ||
            gate->type != GGML_TYPE_Q8_0_G128 || !ggml_are_same_shape(gate, src0) ||
            !ggml_are_same_stride(gate, src0) || !ggml_is_contiguous(gate))) {
        return false;
    }
    if (!ggml_cuda_marlin_q8_g128_is_repacked(src0) ||
            (gate != nullptr && !ggml_cuda_marlin_q8_g128_is_repacked(gate))) {
        return false;
    }

    const int64_t k = src0->ne[0];
    const int64_t n = src0->ne[1];
    const int64_t m = src1->ne[1];
    const int max_shared = int(ggml_cuda_info().devices[ctx.device].smpbo);
    const int sms = ggml_cuda_info().devices[ctx.device].nsm;
    // Marlin storage holds the packed weights followed by the BF16 group scales.
    auto scales_of = [&](const ggml_tensor * weight) {
        return static_cast<const char *>(weight->data) + size_t(n) * k;
    };

    cudaStream_t stream = ctx.stream();
    // One 2n-wide gate|up launch only wins at decode-sized batches; prefill keeps
    // two narrow launches (measured on the A100, see the architecture plan).
    const bool pair_launch = gate != nullptr && m <= 8;
    auto & lock_storage = ctx.humming_fp8_locks[ctx.curr_stream_no];
    const size_t required_locks = ((m + 15) / 16) * (((pair_launch ? 2 : 1) * n + 63) / 64);
    if (lock_storage.count < required_locks) {
        if (lock_storage.ptr != nullptr) {
            lock_storage.retired.push_back(lock_storage.ptr);
        }
        CUDA_CHECK(cudaMalloc(&lock_storage.ptr, required_locks * sizeof(int32_t)));
        CUDA_CHECK(cudaMemsetAsync(lock_storage.ptr, 0, required_locks * sizeof(int32_t), stream));
        lock_storage.count = required_locks;
    }

    ggml_cuda_pool_alloc<nv_bfloat16> input_fallback(ctx.pool());
    nv_bfloat16 * input = ggml_cuda_humming_get_input(ctx, src1, size_t(m) * k, stream, input_fallback);
    if (input == nullptr) {
        return false;
    }
    const size_t output_count = size_t(m) * n;
    ggml_cuda_pool_alloc<nv_bfloat16> output_scratch(ctx.pool(), output_count * (gate != nullptr ? 2 : 1));
    nv_bfloat16 * output = output_scratch.get();
    // A retained result is written as BF16 into the F32-sized destination and
    // handed straight to the consuming Marlin projection.
    const bool retain_bf16 = gate != nullptr && fusion->retain_bf16_output;
    if (retain_bf16) {
        ctx.humming_bf16_activations.insert(dst);
    }
    if (pair_launch) {
        ggml_cuda_marlin_q8_g128_launch(
            input, src0->data, scales_of(src0), gate->data, scales_of(gate), output, false, lock_storage.ptr,
            n, k, m, max_shared, sms, stream);
        ggml_cuda_humming_fp8_swiglu_paired(output, dst->data, m, n, retain_bf16, stream);
        return true;
    }
    nv_bfloat16 * gate_output = gate != nullptr ? output + output_count : nullptr;
    if (m >= ggml_cuda_marlin::gemm_min_m()) {
        // An unfused projection takes the GEMM result as F32 directly unless
        // a residual + RMS epilogue consumes the BF16 result.
        const bool direct_f32 = gate == nullptr && fusion == nullptr;
        ggml_cuda_marlin_gemm_bf16(ctx, ggml_cuda_marlin_q8_g128_dequant_bf16, src0->data, input,
            direct_f32 ? dst->data : static_cast<void *>(output), direct_f32 ? CUDA_R_32F : CUDA_R_16BF,
            n, k, m, stream);
        if (direct_f32) {
            return true;
        }
        if (gate == nullptr) {
            return ggml_cuda_humming_finish_residual_rms(ctx, fusion, output, dst, n, m, stream);
        }
        ggml_cuda_marlin_gemm_bf16(ctx, ggml_cuda_marlin_q8_g128_dequant_bf16, gate->data, input,
            gate_output, CUDA_R_16BF, n, k, m, stream);
    } else {
        // An unfused projection writes F32 straight into the graph tensor
        // unless a residual + RMS epilogue consumes the BF16 result.
        const bool direct_f32 = gate == nullptr && fusion == nullptr;
        ggml_cuda_marlin_q8_g128_launch(
            input, src0->data, scales_of(src0), nullptr, nullptr,
            direct_f32 ? dst->data : static_cast<void *>(output), direct_f32, lock_storage.ptr,
            n, k, m, max_shared, sms, stream);
        if (direct_f32) {
            return true;
        }
        if (gate == nullptr) {
            return ggml_cuda_humming_finish_residual_rms(ctx, fusion, output, dst, n, m, stream);
        }
        ggml_cuda_marlin_q8_g128_launch(
            input, gate->data, scales_of(gate), nullptr, nullptr, gate_output, false, lock_storage.ptr,
            n, k, m, max_shared, sms, stream);
    }
    if (retain_bf16) {
        ggml_cuda_humming_fp8_swiglu_bf16(
            output, gate_output, static_cast<nv_bfloat16 *>(dst->data), output_count, stream);
    } else {
        ggml_cuda_humming_fp8_output_bf16_to_f32(
            output, gate_output, static_cast<float *>(dst->data), output_count, stream);
    }
    return true;
}

nv_bfloat16 * ggml_cuda_prepare_bf16_input(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src,
        size_t count,
        cudaStream_t stream) {
    auto & storage = ctx.humming_inputs[ctx.curr_stream_no];
    if (storage.count < count) {
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess && cap_status != cudaStreamCaptureStatusNone) {
            return nullptr;
        }
        if (storage.ptr != nullptr) {
            storage.retired.push_back(storage.ptr);
        }
        CUDA_CHECK(cudaMalloc(&storage.ptr, count * sizeof(nv_bfloat16)));
        storage.count = count;
        storage.source = nullptr;
    }
    if (storage.source != src || storage.source_count != count) {
        const auto to_bf16 = ggml_get_to_bf16_cuda(GGML_TYPE_F32);
        to_bf16(src->data, storage.ptr, count, stream);
        storage.source = src;
        storage.source_count = count;
    }
    return storage.ptr;
}

static nv_bfloat16 * ggml_cuda_humming_get_input(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src,
        size_t count,
        cudaStream_t stream,
        ggml_cuda_pool_alloc<nv_bfloat16> & fallback) {
    const nv_bfloat16 * cached = ggml_cuda_get_cached_bf16_input(ctx, src, count);
    if (cached != nullptr) {
        return const_cast<nv_bfloat16 *>(cached);
    }
    nv_bfloat16 * ptr = ggml_cuda_prepare_bf16_input(ctx, src, count, stream);
    if (ptr != nullptr) {
        return ptr;
    }
    // Capture-time growth of persistent humming_inputs is disallowed; fall back to stream-safe pool staging.
    // (Legacy non-VMM pools decline graph capture for Humming/Marlin graphs before recording begins.)
    fallback.alloc(count);
    const auto to_bf16 = ggml_get_to_bf16_cuda(GGML_TYPE_F32);
    to_bf16(src->data, fallback.get(), count, stream);
    return fallback.get();
}

const nv_bfloat16 * ggml_cuda_get_cached_bf16_input(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src,
        size_t count) {
    auto prepared = ctx.humming_prepared_activations.find(src);
    if (prepared != ctx.humming_prepared_activations.end() &&
            ctx.humming_prepared_active.count(src) != 0) {
        GGML_ASSERT(prepared->second.count >= count);
        return prepared->second.ptr;
    }
    if (ctx.consume_bf16_activation(src)) {
        return static_cast<nv_bfloat16 *>(src->data);
    }
    return nullptr;
}

bool ggml_cuda_humming_finish_residual_rms(
        ggml_backend_cuda_context & ctx,
        const ggml_cuda_mm_fusion_args_host * fusion,
        const nv_bfloat16 * output,
        ggml_tensor * dst,
        int64_t n,
        int64_t m,
        cudaStream_t stream) {
    if (fusion->residual == nullptr) {
        return false;
    }
    if (fusion->rms_weight == nullptr) {
        GGML_ASSERT(fusion->residual_out == nullptr);
        GGML_ASSERT(fusion->residual->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
        GGML_ASSERT(ggml_is_contiguous(fusion->residual) && ggml_is_contiguous(dst));
        GGML_ASSERT(ggml_nelements(fusion->residual) == m * n && ggml_nelements(dst) == m * n);
        ggml_cuda_humming_fp8_residual_add(
            output, static_cast<const float *>(fusion->residual->data),
            static_cast<float *>(dst->data), m * n, stream);
        return true;
    }
    GGML_ASSERT(fusion->residual_out != nullptr);
    GGML_ASSERT(fusion->residual->type == GGML_TYPE_F32 &&
                fusion->residual_out->type == GGML_TYPE_F32 &&
                fusion->rms_weight->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(fusion->residual) &&
                ggml_is_contiguous(fusion->residual_out) &&
                ggml_is_contiguous(fusion->rms_weight) && ggml_is_contiguous(dst));
    GGML_ASSERT(ggml_nelements(fusion->residual) == m * n &&
                ggml_nelements(fusion->residual_out) == m * n &&
                ggml_nelements(fusion->rms_weight) == n && ggml_nelements(dst) == m * n);

    const size_t prepared_count = size_t(m) * size_t(n);
    auto result = ctx.humming_prepared_activations.try_emplace(dst);
    ggml_cuda_humming_prepared_activation & prepared = result.first->second;
    if (prepared.count < prepared_count) {
        if (prepared.ptr != nullptr) {
            prepared.retired.push_back(prepared.ptr);
        }
        prepared.count = prepared_count;
        CUDA_CHECK(cudaMalloc(&prepared.ptr, prepared.count * sizeof(nv_bfloat16)));
    }
    ctx.humming_prepared_active.insert(dst);

    ggml_cuda_humming_residual_rms_prepare(
        output,
        static_cast<const float *>(fusion->residual->data),
        static_cast<const float *>(fusion->rms_weight->data),
        static_cast<float *>(fusion->residual_out->data),
        fusion->materialize_rms_output ? static_cast<float *>(dst->data) : nullptr,
        prepared.ptr,
        n, m, fusion->rms_eps, stream);
    return true;
}

bool ggml_cuda_mul_mat_humming_fp8(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * ids,
        ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion) {
    if (!ggml_cuda_humming_fp8_enabled()) {
        return false;
    }

    if (src0->type != GGML_TYPE_F8_E4M3 || !ggml_cuda_humming_fp8_is_repacked(src0) ||
        ids != nullptr || fusion == nullptr ||
        fusion->x_scale == nullptr || fusion->x_bias != nullptr || fusion->gate_bias != nullptr ||
        src1->ne[2] != 1 || src1->ne[3] != 1 || src0->ne[2] != 1 || src0->ne[3] != 1 ||
        dst->ne[2] != 1 || dst->ne[3] != 1 ||
        !ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) {
        return false;
    }

    const int64_t k = src0->ne[0];
    const int64_t n = src0->ne[1];
    const int64_t m = src1->ne[1];
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!ggml_cuda_humming_fp8_supports_shape(n, k, m, cc) || src1->ne[0] != k ||
        dst->ne[0] != n || dst->ne[1] != m) {
        return false;
    }

    const ggml_tensor * x_scale = fusion->x_scale;
    if (x_scale->type != GGML_TYPE_BF16 || !ggml_is_contiguous(x_scale) ||
        x_scale->ne[0] != n || x_scale->ne[1] != 1 || x_scale->ne[2] != 1 || x_scale->ne[3] != 1) {
        return false;
    }

    const ggml_tensor * gate = fusion->gate;
    const ggml_tensor * gate_scale = fusion->gate_scale;
    if (gate != nullptr) {
        if (fusion->glu_op != GGML_GLU_OP_SWIGLU || gate_scale == nullptr ||
            gate->type != GGML_TYPE_F8_E4M3 || !ggml_cuda_humming_fp8_is_repacked(gate) ||
            !ggml_are_same_shape(gate, src0) ||
            !ggml_are_same_stride(gate, src0) || !ggml_is_contiguous(gate) ||
            gate_scale->type != GGML_TYPE_BF16 || !ggml_is_contiguous(gate_scale) ||
            gate_scale->ne[0] != n || gate_scale->ne[1] != 1 ||
            gate_scale->ne[2] != 1 || gate_scale->ne[3] != 1) {
            return false;
        }
    } else if (gate_scale != nullptr) {
        return false;
    }

    cudaStream_t stream = ctx.stream();
    ggml_cuda_pool_alloc<nv_bfloat16> up_scale_tmp(ctx.pool());
    ggml_cuda_pool_alloc<nv_bfloat16> gate_scale_tmp(ctx.pool());
    auto prepare_scale = [&](const ggml_tensor * weight, const ggml_tensor * scale,
            ggml_cuda_pool_alloc<nv_bfloat16> & tmp_alloc) -> const nv_bfloat16 * {
        // Only cache reordered scales for proven immutable WEIGHTS buffers; for mutable scales
        // or a second distinct scale tensor paired with the same weight, reorder into pool scratch.
        if (ggml_cuda_tensor_is_immutable_weights(scale)) {
            auto it = ctx.humming_fp8_cache.find(weight->data);
            if (it == ctx.humming_fp8_cache.end()) {
                // Never publish a new persistent scale cache entry during external step capture
                // (a failure or decline on another rank can discard the recorded reorder kernel).
                if (!ctx.external_capture) {
                    auto [ins_it, inserted] = ctx.humming_fp8_cache.try_emplace(weight->data);
                    GGML_ASSERT(inserted);
                    ggml_cuda_humming_fp8_cache_entry & entry = ins_it->second;
                    entry.scale_size   = ggml_nbytes(scale);
                    entry.source_scale = scale->data;
                    CUDA_CHECK(cudaMalloc(&entry.scale, entry.scale_size));
                    ggml_cuda_humming_fp8_reorder_scale(
                        static_cast<const nv_bfloat16 *>(scale->data),
                        static_cast<nv_bfloat16 *>(entry.scale), n, stream);
                    return static_cast<const nv_bfloat16 *>(entry.scale);
                }
            } else if (it->second.source_scale == scale->data && it->second.scale_size == ggml_nbytes(scale)) {
                return static_cast<const nv_bfloat16 *>(it->second.scale);
            }
        }
        tmp_alloc.alloc(size_t(n));
        ggml_cuda_humming_fp8_reorder_scale(
            static_cast<const nv_bfloat16 *>(scale->data), tmp_alloc.get(), n, stream);
        return tmp_alloc.get();
    };

    const nv_bfloat16 * up_scale_reordered   = prepare_scale(src0, x_scale, up_scale_tmp);
    const nv_bfloat16 * gate_scale_reordered = gate ? prepare_scale(gate, gate_scale, gate_scale_tmp) : nullptr;

    auto & lock_storage = ctx.humming_fp8_locks[ctx.curr_stream_no];
    const size_t block_m = m <= 16 ? 16 : 128;
    const size_t required_locks = ((m + block_m - 1) / block_m) * ((n + 63) / 64);
    if (lock_storage.count < required_locks) {
        if (lock_storage.ptr != nullptr) {
            lock_storage.retired.push_back(lock_storage.ptr);
        }
        CUDA_CHECK(cudaMalloc(&lock_storage.ptr, required_locks * sizeof(int32_t)));
        CUDA_CHECK(cudaMemsetAsync(lock_storage.ptr, 0, required_locks * sizeof(int32_t), stream));
        lock_storage.count = required_locks;
    }
    int32_t * locks = lock_storage.ptr;

    ggml_cuda_pool_alloc<nv_bfloat16> output_scratch(ctx.pool());
    nv_bfloat16 * output = output_scratch.alloc(m * n);
    ggml_cuda_pool_alloc<nv_bfloat16> gate_output(ctx.pool());
    if (gate != nullptr) {
        gate_output.alloc(m * n);
    }
    ggml_cuda_pool_alloc<nv_bfloat16> input_fallback(ctx.pool());
    nv_bfloat16 * input = ggml_cuda_humming_get_input(ctx, src1, m * k, stream, input_fallback);
    if (input == nullptr) {
        return false;
    }

    const int sms = ggml_cuda_info().devices[ctx.device].nsm;
    ggml_cuda_humming_fp8_launch(
        input, src0->data, up_scale_reordered,
        output, locks, n, k, m, sms, stream);
    if (gate != nullptr) {
        ggml_cuda_humming_fp8_launch(
            input, gate->data, gate_scale_reordered,
            gate_output.get(), locks, n, k, m, sms, stream);
    }
    if (ggml_cuda_humming_finish_residual_rms(ctx, fusion, output, dst, n, m, stream)) {
        // See the NVFP4 path above.
    } else if (gate != nullptr && fusion->retain_bf16_output && n == 17408) {
        ggml_cuda_humming_fp8_swiglu_bf16(
            output, gate_output.get(), static_cast<nv_bfloat16 *>(dst->data), m * n, stream);
        ctx.humming_bf16_activations.insert(dst);
    } else {
        ggml_cuda_humming_fp8_output_bf16_to_f32(
            output, gate ? gate_output.get() : nullptr,
            static_cast<float *>(dst->data), m * n, stream);
    }
    return true;
}

static bool ggml_cuda_mul_mat_humming_fp8_block_impl(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * scale,
        const ggml_tensor * gate,
        const ggml_tensor * gate_scale,
        ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion) {
    if (!ggml_cuda_humming_fp8_enabled() || src0->type != GGML_TYPE_F8_E4M3 ||
        !ggml_cuda_humming_fp8_is_repacked(src0) || scale == nullptr ||
        scale->type != GGML_TYPE_F32 ||
        src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
        src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 ||
        dst->ne[2] != 1 || dst->ne[3] != 1 ||
        !ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) ||
        !ggml_is_contiguous(scale) || !ggml_is_contiguous(dst)) {
        return false;
    }

    if (gate != nullptr) {
        if (gate_scale == nullptr || gate->type != GGML_TYPE_F8_E4M3 ||
            !ggml_cuda_humming_fp8_is_repacked(gate) ||
            !ggml_are_same_shape(gate, src0) || !ggml_are_same_stride(gate, src0) ||
            !ggml_is_contiguous(gate) || gate_scale->type != GGML_TYPE_F32 ||
            !ggml_are_same_shape(gate_scale, scale) || !ggml_is_contiguous(gate_scale)) {
            return false;
        }
    } else if (gate_scale != nullptr) {
        return false;
    }

    const int64_t k = src0->ne[0];
    const int64_t n = src0->ne[1];
    const int64_t m = src1->ne[1];
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (k % 128 != 0 || n % 128 != 0 || src1->ne[0] != k ||
        scale->ne[0] != n / 128 || scale->ne[1] != k / 128 ||
        scale->ne[2] != 1 || scale->ne[3] != 1 ||
        dst->ne[0] != n || dst->ne[1] != m ||
        !ggml_cuda_humming_fp8_block_supports_shape(n, k, m, cc)) {
        return false;
    }

    cudaStream_t stream = ctx.stream();
    auto & lock_storage = ctx.humming_fp8_locks[ctx.curr_stream_no];
    const size_t block_m = m <= 16 ? 16 : 128;
    const size_t required_locks = ((m + block_m - 1) / block_m) * ((n + 63) / 64);
    if (lock_storage.count < required_locks) {
        if (lock_storage.ptr != nullptr) {
            lock_storage.retired.push_back(lock_storage.ptr);
        }
        CUDA_CHECK(cudaMalloc(&lock_storage.ptr, required_locks * sizeof(int32_t)));
        CUDA_CHECK(cudaMemsetAsync(lock_storage.ptr, 0, required_locks * sizeof(int32_t), stream));
        lock_storage.count = required_locks;
    }

    ggml_cuda_pool_alloc<nv_bfloat16> output(ctx.pool(), m * n);
    ggml_cuda_pool_alloc<nv_bfloat16> gate_output(ctx.pool());
    if (gate != nullptr) {
        gate_output.alloc(m * n);
    }
    ggml_cuda_pool_alloc<nv_bfloat16> input_fallback(ctx.pool());
    nv_bfloat16 * input = ggml_cuda_humming_get_input(ctx, src1, m * k, stream, input_fallback);
    if (input == nullptr) {
        return false;
    }
    const int sms = ggml_cuda_info().devices[ctx.device].nsm;
    ggml_cuda_humming_fp8_block_launch(
        input, src0->data, static_cast<const float *>(scale->data), output.get(),
        lock_storage.ptr, n, k, m, sms, stream);
    if (gate != nullptr) {
        ggml_cuda_humming_fp8_block_launch(
            input, gate->data, static_cast<const float *>(gate_scale->data), gate_output.get(),
            lock_storage.ptr, n, k, m, sms, stream);
    }
    if (fusion != nullptr && ggml_cuda_humming_finish_residual_rms(
            ctx, fusion, output.get(), dst, n, m, stream)) {
        // The fused epilogue materializes the required F32 graph outputs and
        // retains a BF16 normalized activation for following projections.
    } else if (gate != nullptr && fusion != nullptr && fusion->retain_bf16_output && n == 17408) {
        ggml_cuda_humming_fp8_swiglu_bf16(
            output.get(), gate_output.get(), static_cast<nv_bfloat16 *>(dst->data), m * n, stream);
        ctx.humming_bf16_activations.insert(dst);
    } else {
        ggml_cuda_humming_fp8_output_bf16_to_f32(
            output.get(), gate ? gate_output.get() : nullptr, static_cast<float *>(dst->data), m * n, stream);
    }
    return true;
}

bool ggml_cuda_mul_mat_humming_fp8_block(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst) {
    return ggml_cuda_mul_mat_humming_fp8_block_impl(
        ctx, src0, src1, dst->src[2], nullptr, nullptr, dst, nullptr);
}

bool ggml_cuda_mul_mat_humming_fp8_block_fused(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * scale,
        ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion) {
    if (fusion == nullptr || fusion->gate != nullptr || fusion->gate_scale != nullptr) {
        return false;
    }
    return ggml_cuda_mul_mat_humming_fp8_block_impl(
        ctx, src0, src1, scale, nullptr, nullptr, dst, fusion);
}

bool ggml_cuda_mul_mat_humming_fp8_block_swiglu(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * up,
        const ggml_tensor * gate,
        const ggml_tensor * src1,
        ggml_tensor * dst,
        bool retain_bf16_output) {
    static const bool enabled = std::getenv("GGML_CUDA_DISABLE_HUMMING_FP8_BLOCK_SWIGLU") == nullptr;
    if (!enabled) {
        return false;
    }
    if (up == nullptr || gate == nullptr || up->op != GGML_OP_MUL_MAT || gate->op != GGML_OP_MUL_MAT ||
        up->src[1] != src1 || gate->src[1] != src1 || up->src[2] == nullptr || gate->src[2] == nullptr ||
        ggml_get_glu_op(dst) != GGML_GLU_OP_SWIGLU) {
        return false;
    }
    ggml_cuda_mm_fusion_args_host fusion{};
    fusion.retain_bf16_output = retain_bf16_output;
    return ggml_cuda_mul_mat_humming_fp8_block_impl(
        ctx, up->src[0], src1, up->src[2], gate->src[0], gate->src[2], dst, &fusion);
}
#endif

// Raw E4M3 weights have no embedded block metadata, but MMVQ consumes weights
// in units aligned with one Q8_1 activation block. ggml_cuda_mul_mat_vec_q()
// converts byte strides to these logical 32-value blocks before launch.
template<>
struct ggml_cuda_type_traits<GGML_TYPE_F8_E4M3> {
    static constexpr int qk = QK8_1;
    static constexpr int qr = 1;
    static constexpr int qi = QK8_1/16;
};

#define VDR_F8_E4M3_Q8_1_MMVQ 1

static __device__ __forceinline__ float e4m3fn_to_fp32_fast(const uint8_t x) {
    const uint32_t sign = uint32_t(x & 0x80) << 24;
    const uint32_t exp  = (x >> 3) & 0x0f;
    const uint32_t man  = x & 0x07;

    if (exp != 0) {
        if (exp == 0x0f && man == 0x07) {
            return NAN;
        }
        return __uint_as_float(sign | ((exp + 120) << 23) | (man << 20));
    }
    if (man == 0) {
        return __uint_as_float(sign);
    }

    const uint32_t p = 31 - __clz(man);
    return __uint_as_float(sign | ((p + 118) << 23) | ((man - (1U << p)) << (23 - p)));
}

static __device__ __forceinline__ float vec_dot_f8_e4m3_q8_1(
        const void * __restrict__ vf8,
        const block_q8_1 * __restrict__ bq8_1,
        const int32_t & kbx,
        const int32_t & iqs) {
    const uint4 packed = ((const uint4 *) vf8)[kbx*(QK8_1/16) + iqs];
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const uint32_t word = i < 4 ? packed.x : i < 8 ? packed.y : i < 12 ? packed.z : packed.w;
        const uint8_t value = uint8_t(word >> (8*(i & 3)));
        sum = fmaf(e4m3fn_to_fp32_fast(value), float(bq8_1->qs[16*iqs + i]), sum);
    }
    return sum * __low2float(bq8_1->ds);
}

static __device__ __forceinline__ float vec_dot_f8_e4m3_q8_1_lut(
        const void * __restrict__ vf8,
        const block_q8_1 * __restrict__ bq8_1,
        const int32_t & kbx,
        const int32_t & iqs,
        const half * __restrict__ lut) {
    const uint4 packed = ((const uint4 *) vf8)[kbx*(QK8_1/16) + iqs];
    float sum = 0.0f;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && __CUDA_ARCH__ < 1300
    // E4M3 values are exactly representable in F16. Convert pairs in hardware
    // instead of fetching arbitrary entries from shared memory; retain the
    // original scalar F32 FMA order and Q8_1 activation scaling.
#pragma unroll
    for (int i = 0; i < 16; i += 2) {
        const uint32_t word = i < 4 ? packed.x : i < 8 ? packed.y : i < 12 ? packed.z : packed.w;
        const auto pair = __nv_cvt_fp8x2_to_halfraw2(
            uint16_t(word >> (8*(i & 3))), __NV_E4M3);
        const float2 values = __half22float2(static_cast<half2>(pair));
        // Q8_1 blocks and their qs payload are four-byte aligned. Load one
        // word per four activations, preserving signed bytes and FMA order.
        const uint32_t activations = get_int_b4(bq8_1->qs, 4*iqs + i/4);
        const int shift = 8*(i & 3);
        sum = fmaf(values.x, float(int8_t(activations >> shift)), sum);
        sum = fmaf(values.y, float(int8_t(activations >> (shift + 8))), sum);
    }
    GGML_UNUSED(lut);
#else
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const uint32_t word = i < 4 ? packed.x : i < 8 ? packed.y : i < 12 ? packed.z : packed.w;
        const uint8_t value = uint8_t(word >> (8*(i & 3)));
        sum = fmaf(__half2float(lut[value]), float(bq8_1->qs[16*iqs + i]), sum);
    }
#endif
    return sum * __low2float(bq8_1->ds);
}

#ifdef GGML_CUDA_Q8_MMV_TEST_INSTRUMENTATION
static std::atomic<uint64_t> g_q8_0_mmv_test_baseline{0};
static std::atomic<uint64_t> g_q8_0_mmv_test_nwarps_2{0};

void ggml_cuda_q8_0_mmv_test_stats_reset() {
    g_q8_0_mmv_test_baseline.store(0, std::memory_order_relaxed);
    g_q8_0_mmv_test_nwarps_2.store(0, std::memory_order_relaxed);
}

void ggml_cuda_q8_0_mmv_test_stats_get(uint64_t * baseline, uint64_t * nwarps_2) {
    *baseline = g_q8_0_mmv_test_baseline.load(std::memory_order_relaxed);
    *nwarps_2 = g_q8_0_mmv_test_nwarps_2.load(std::memory_order_relaxed);
}

int ggml_cuda_q8_0_mmv_test_compute_capability() {
    return ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
}
#endif

#ifdef GGML_CUDA_MOE_CACHE_FLAT_HITS_TEST_INSTRUMENTATION
static std::atomic<uint64_t> g_moe_cache_flat_hits_factor_1{0};
static std::atomic<uint64_t> g_moe_cache_flat_hits_factor_2{0};

void ggml_cuda_moe_cache_flat_hits_test_stats_reset() {
    g_moe_cache_flat_hits_factor_1.store(0, std::memory_order_relaxed);
    g_moe_cache_flat_hits_factor_2.store(0, std::memory_order_relaxed);
}

void ggml_cuda_moe_cache_flat_hits_test_stats_get(uint64_t * factor_1, uint64_t * factor_2) {
    *factor_1 = g_moe_cache_flat_hits_factor_1.load(std::memory_order_relaxed);
    *factor_2 = g_moe_cache_flat_hits_factor_2.load(std::memory_order_relaxed);
}

#endif

static void ggml_cuda_moe_cache_flat_hits_record(ggml_cuda_moe_cache_flat_hits_path path) {
#ifdef GGML_CUDA_MOE_CACHE_FLAT_HITS_TEST_INSTRUMENTATION
    switch (path) {
        case ggml_cuda_moe_cache_flat_hits_path::factor_1:
            g_moe_cache_flat_hits_factor_1.fetch_add(1, std::memory_order_relaxed); break;
        case ggml_cuda_moe_cache_flat_hits_path::factor_2:
            g_moe_cache_flat_hits_factor_2.fetch_add(1, std::memory_order_relaxed); break;
    }
#else
    GGML_UNUSED(path);
#endif
}

#ifdef GGML_CUDA_Q8_POST_SILU_TEST_INSTRUMENTATION
static std::atomic<uint64_t> g_q8_post_silu_test_tuned_dispatches{0};

void ggml_cuda_q8_post_silu_test_kernel_stats_reset() {
    g_q8_post_silu_test_tuned_dispatches.store(0, std::memory_order_relaxed);
}

void ggml_cuda_q8_post_silu_test_kernel_stats_get(uint64_t * tuned_post_dispatches) {
    *tuned_post_dispatches = g_q8_post_silu_test_tuned_dispatches.load(std::memory_order_relaxed);
}

int ggml_cuda_q8_post_silu_test_compute_capability() {
    return ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
}
#endif

static constexpr __device__ vec_dot_q_cuda_t get_vec_dot_q_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_F8_E4M3: return vec_dot_f8_e4m3_q8_1;
        case GGML_TYPE_Q1_0:    return vec_dot_q1_0_q8_1;
        case GGML_TYPE_Q2_0:    return vec_dot_q2_0_q8_1;
        case GGML_TYPE_Q2_0_G128: return vec_dot_q2_0_g128_q8_1;
        case GGML_TYPE_PTQ1_0: return vec_dot_ptq1_0_q8_1;
        case GGML_TYPE_Q4_0:    return vec_dot_q4_0_q8_1;
        case GGML_TYPE_Q4_1:    return vec_dot_q4_1_q8_1;
        case GGML_TYPE_Q4_A32:  return vec_dot_q4_a32_q8_1;
        case GGML_TYPE_Q5_0:    return vec_dot_q5_0_q8_1;
        case GGML_TYPE_Q5_1:    return vec_dot_q5_1_q8_1;
        case GGML_TYPE_Q8_0:    return vec_dot_q8_0_q8_1;
        case GGML_TYPE_Q8_0_G128: return vec_dot_q8_0_g128_q8_1;
        case GGML_TYPE_MXFP4:   return vec_dot_mxfp4_q8_1;
        case GGML_TYPE_NVFP4:   return vec_dot_nvfp4_q8_1;
        case GGML_TYPE_Q2_K:    return vec_dot_q2_K_q8_1;
        case GGML_TYPE_Q3_K:    return vec_dot_q3_K_q8_1;
        case GGML_TYPE_Q4_K:    return vec_dot_q4_K_q8_1;
        case GGML_TYPE_Q5_K:    return vec_dot_q5_K_q8_1;
        case GGML_TYPE_Q6_K:    return vec_dot_q6_K_q8_1;
        case GGML_TYPE_IQ2_XXS: return vec_dot_iq2_xxs_q8_1;
        case GGML_TYPE_IQ2_XS:  return vec_dot_iq2_xs_q8_1;
        case GGML_TYPE_IQ2_S:   return vec_dot_iq2_s_q8_1;
        case GGML_TYPE_IQ3_XXS: return vec_dot_iq3_xxs_q8_1;
        case GGML_TYPE_IQ1_S:   return vec_dot_iq1_s_q8_1;
        case GGML_TYPE_IQ1_M:   return vec_dot_iq1_m_q8_1;
        case GGML_TYPE_IQ4_NL:  return vec_dot_iq4_nl_q8_1;
        case GGML_TYPE_IQ4_XS:  return vec_dot_iq4_xs_q8_1;
        case GGML_TYPE_IQ3_S:   return vec_dot_iq3_s_q8_1;
        default:                return nullptr;
    }
}

// IQ4_XS: decode the eight nibbles of each 32-bit weight group once (interleaved 4-PRMT lookup)
// and dp4a them into one integer accumulator per destination column. The per-column integer
// sum, scale multiply and FP32 ops are exactly those of vec_dot_iq4_xs_q8_1, so each column's
// dot is bit-identical to the single-column path.
template<int ncols_dst>
static __device__ __forceinline__ void vec_dot_iq4_xs_q8_1_multi(
        const void * __restrict__ vbq, const block_q8_1 * __restrict__ y,
        const int stride_col_y, const int kby, const int kbx, const int iqs,
        float (&dots)[ncols_dst]) {
    const block_iq4_xs * bq4 = (const block_iq4_xs *) vbq + kbx;

    int sumi[ncols_dst];
#pragma unroll
    for (int col = 0; col < ncols_dst; ++col) {
        sumi[col] = 0;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int aux_q4 = get_int_b4(bq4->qs, iqs + j);
        const int2 v = get_int_from_table_16_interleaved(aux_q4, kvalues_iq4nl);
#pragma unroll
        for (int col = 0; col < ncols_dst; ++col) {
            const block_q8_1 * bq8 = y + col*stride_col_y + kby + iqs/4;
            sumi[col] = ggml_cuda_dp4a(v.x, get_int_b4(bq8->qs, 2*j + 0), sumi[col]);
            sumi[col] = ggml_cuda_dp4a(v.y, get_int_b4(bq8->qs, 2*j + 1), sumi[col]);
        }
    }

    const int ls = vec_dot_iq4_xs_q8_1_scale(bq4, iqs);
#pragma unroll
    for (int col = 0; col < ncols_dst; ++col) {
        int s = sumi[col];
        s *= ls - 32;
        const float d = __half2float(bq4->d) * __low2float((y + col*stride_col_y + kby + iqs/4)->ds);
        dots[col] = d * s;
    }
}

// Q5_0: the 5th bit of each weight is assembled from `qh` with four shift+mask pairs per
// 32-bit group, ten integer ops per group that the generic path repeats for every destination column.
// Assemble the group once and dp4a it into one integer accumulator per column. The accumulation order
// within a column, the scale multiply and the -16 offset term are exactly those of vec_dot_q5_0_q8_1,
// so each column's dot is bit-identical to the single-column path.
template<int ncols_dst>
static __device__ __forceinline__ void vec_dot_q5_0_q8_1_multi(
        const void * __restrict__ vbq, const block_q8_1 * __restrict__ y,
        const int stride_col_y, const int kby, const int kbx, const int iqs,
        float (&dots)[ncols_dst]) {
    const block_q5_0 * bq5_0 = (const block_q5_0 *) vbq + kbx;

    int sumi[ncols_dst];
#pragma unroll
    for (int col = 0; col < ncols_dst; ++col) {
        sumi[col] = 0;
    }

    const int qh = get_int_b2(bq5_0->qh, 0);
#pragma unroll
    for (int i = 0; i < VDR_Q5_0_Q8_1_MMVQ; ++i) {
        const int vl = get_int_b2(bq5_0->qs, iqs + i);
        const int vh = qh >> (4 * (iqs + i));

        int vi0 = (vl >>  0) & 0x0F0F0F0F; // lower 4 qs bits, still need qh as 5th bits
        vi0    |= (vh <<  4) & 0x00000010; // 0 ->  4
        vi0    |= (vh << 11) & 0x00001000; // 1 -> 12
        vi0    |= (vh << 18) & 0x00100000; // 2 -> 20
        vi0    |= (vh << 25) & 0x10000000; // 3 -> 28

        int vi1 = (vl >>  4) & 0x0F0F0F0F; // upper 4 qs bits, still need qh as 5th bits
        vi1    |= (vh >> 12) & 0x00000010; // 16 ->  4
        vi1    |= (vh >>  5) & 0x00001000; // 17 -> 12
        vi1    |= (vh <<  2) & 0x00100000; // 18 -> 20
        vi1    |= (vh <<  9) & 0x10000000; // 19 -> 28

#pragma unroll
        for (int col = 0; col < ncols_dst; ++col) {
            const block_q8_1 * bq8 = y + col*stride_col_y + kby;
            sumi[col] = ggml_cuda_dp4a(vi0, get_int_b4(bq8->qs, iqs + i),          sumi[col]);
            sumi[col] = ggml_cuda_dp4a(vi1, get_int_b4(bq8->qs, iqs + i + QI5_0), sumi[col]);
        }
    }

    const float d5 = bq5_0->d;
#pragma unroll
    for (int col = 0; col < ncols_dst; ++col) {
        const float2 ds8f = __half22float2((y + col*stride_col_y + kby)->ds);
        // second part effectively subtracts 16 from each quant value
        dots[col] = d5 * (sumi[col] * ds8f.x - (16*VDR_Q5_0_Q8_1_MMVQ/QI5_0) * ds8f.y);
    }
}

// IQ4_XS cross-column reuse is exact and on by default for SM86; GGML_CUDA_SM86_IQ4_REUSE=0 disables it.
static bool ggml_cuda_sm86_iq4_reuse() {
    static const bool value = [] {
        const char * env = getenv("GGML_CUDA_SM86_IQ4_REUSE");
        return env == nullptr || env[0] != '0';
    }();
    return value;
}

// Q5_0 cross-column reuse is exact and on by default for SM86; GGML_CUDA_SM86_Q5_0_REUSE=0 disables it.
static bool ggml_cuda_sm86_q5_0_reuse() {
    static const bool value = [] {
        const char * env = getenv("GGML_CUDA_SM86_Q5_0_REUSE");
        return env == nullptr || env[0] != '0';
    }();
    return value;
}

static constexpr __host__ __device__ int get_vdr_mmvq(ggml_type type) {
    switch (type) {
        case GGML_TYPE_F8_E4M3: return VDR_F8_E4M3_Q8_1_MMVQ;
        case GGML_TYPE_Q1_0:    return VDR_Q1_0_Q8_1_MMVQ;
        case GGML_TYPE_Q2_0:    return VDR_Q2_0_Q8_1_MMVQ;
        case GGML_TYPE_Q2_0_G128: return VDR_Q2_0_Q8_1_MMVQ;
        case GGML_TYPE_PTQ1_0: return VDR_PTQ1_0_Q8_1_MMVQ;
        case GGML_TYPE_Q4_0:    return VDR_Q4_0_Q8_1_MMVQ;
        case GGML_TYPE_Q4_1:    return VDR_Q4_1_Q8_1_MMVQ;
        case GGML_TYPE_Q4_A32:  return VDR_Q4_A32_Q8_1_MMVQ;
        case GGML_TYPE_Q5_0:    return VDR_Q5_0_Q8_1_MMVQ;
        case GGML_TYPE_Q5_1:    return VDR_Q5_1_Q8_1_MMVQ;
        case GGML_TYPE_Q8_0:    return VDR_Q8_0_Q8_1_MMVQ;
        case GGML_TYPE_Q8_0_G128: return VDR_Q8_0_G128_Q8_1_MMVQ;
        case GGML_TYPE_MXFP4:   return VDR_MXFP4_Q8_1_MMVQ;
        case GGML_TYPE_NVFP4:   return VDR_NVFP4_Q8_1_MMVQ;
        case GGML_TYPE_Q2_K:    return VDR_Q2_K_Q8_1_MMVQ;
        case GGML_TYPE_Q3_K:    return VDR_Q3_K_Q8_1_MMVQ;
        case GGML_TYPE_Q4_K:    return VDR_Q4_K_Q8_1_MMVQ;
        case GGML_TYPE_Q5_K:    return VDR_Q5_K_Q8_1_MMVQ;
        case GGML_TYPE_Q6_K:    return VDR_Q6_K_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XXS: return VDR_IQ2_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XS:  return VDR_IQ2_XS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_S:   return VDR_IQ2_S_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_XXS: return VDR_IQ3_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_S:   return VDR_IQ3_S_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_NL:  return VDR_IQ4_NL_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_XS:  return VDR_IQ4_XS_Q8_1_MMVQ;
        default:                return 1;
    }
}

enum mmvq_parameter_table_id {
    MMVQ_PARAMETERS_GENERIC = 0,
    MMVQ_PARAMETERS_TURING,
    MMVQ_PARAMETERS_GCN,
    MMVQ_PARAMETERS_RDNA2,
    MMVQ_PARAMETERS_RDNA3_0,
    MMVQ_PARAMETERS_RDNA4,
    MMVQ_PARAMETERS_GB10
};

static constexpr __device__ mmvq_parameter_table_id get_device_table_id() {
#if defined(RDNA4)
    return MMVQ_PARAMETERS_RDNA4;
#elif defined(RDNA3_0)
    return MMVQ_PARAMETERS_RDNA3_0;
#elif defined(RDNA2) || defined(RDNA3_5)
    return MMVQ_PARAMETERS_RDNA2;
#elif defined(GCN) || defined(CDNA)
    return MMVQ_PARAMETERS_GCN;
#elif __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA && __CUDA_ARCH__ < GGML_CUDA_CC_AMPERE
    return MMVQ_PARAMETERS_TURING;
#elif __CUDA_ARCH__ == GGML_CUDA_CC_DGX_SPARK
    return MMVQ_PARAMETERS_GB10;
#else
    return MMVQ_PARAMETERS_GENERIC;
#endif
}

static __host__ mmvq_parameter_table_id get_device_table_id(int cc) {
    if (GGML_CUDA_CC_IS_RDNA4(cc)) {
        return MMVQ_PARAMETERS_RDNA4;
    }
    if (GGML_CUDA_CC_IS_RDNA3_0(cc)) {
        return MMVQ_PARAMETERS_RDNA3_0;
    }
    if (GGML_CUDA_CC_IS_RDNA2(cc) || GGML_CUDA_CC_IS_RDNA3_5(cc)) {
        return MMVQ_PARAMETERS_RDNA2;
    }
    if (GGML_CUDA_CC_IS_GCN(cc) || GGML_CUDA_CC_IS_CDNA(cc)) {
        return MMVQ_PARAMETERS_GCN;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_VOLTA && ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_AMPERE) {
        return MMVQ_PARAMETERS_TURING;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_DGX_SPARK) {
        return MMVQ_PARAMETERS_GB10;
    }
    return MMVQ_PARAMETERS_GENERIC;
}

// Per-architecture maximum batch size for which MMVQ should be used for MUL_MAT_ID.
// Returns a value <= MMVQ_MAX_BATCH_SIZE. Default is MMVQ_MAX_BATCH_SIZE.
// Check https://github.com/ggml-org/llama.cpp/pull/20905#issuecomment-4145835627 for details

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_pascal_older(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 6;
        case GGML_TYPE_IQ1_M:   return 6;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 5;
        case GGML_TYPE_IQ2_XXS: return 5;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 5;
        case GGML_TYPE_MXFP4:   return 4;
        case GGML_TYPE_NVFP4:   return 4;
        case GGML_TYPE_Q2_K:    return 4;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 6;
        case GGML_TYPE_Q4_1:    return 6;
        case GGML_TYPE_Q4_K:    return 5;
        case GGML_TYPE_Q5_0:    return 6;
        case GGML_TYPE_Q5_1:    return 6;
        case GGML_TYPE_Q5_K:    return 5;
        case GGML_TYPE_Q6_K:    return 4;
        case GGML_TYPE_Q8_0:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_turing_plus(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 7;
        case GGML_TYPE_IQ3_S:   return 6;
        case GGML_TYPE_IQ3_XXS: return 7;
        case GGML_TYPE_MXFP4:   return 7;
        case GGML_TYPE_NVFP4:   return 8;
        case GGML_TYPE_Q2_K:    return 7;
        case GGML_TYPE_Q3_K:    return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_gcn(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 5;
        case GGML_TYPE_IQ1_M:   return 5;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 4;
        case GGML_TYPE_Q2_K:    return 4;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 5;
        case GGML_TYPE_Q4_1:    return 5;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_K:    return 4;
        case GGML_TYPE_Q6_K:    return 4;
        case GGML_TYPE_Q8_0:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_cdna(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 5;
        case GGML_TYPE_IQ2_XS:  return 5;
        case GGML_TYPE_IQ2_XXS: return 5;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna1_rdna2(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_Q2_K:    return 7;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_K:    return 5;
        case GGML_TYPE_Q5_K:    return 6;
        case GGML_TYPE_Q6_K:    return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna3(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 6;
        case GGML_TYPE_IQ1_M:   return 6;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 6;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_K:    return 4;
        case GGML_TYPE_Q6_K:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna4(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 7;
        case GGML_TYPE_IQ1_M:   return 7;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 7;
        case GGML_TYPE_IQ4_XS:  return 5;
        case GGML_TYPE_MXFP4:   return 5;
        case GGML_TYPE_NVFP4:   return 5;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 7;
        case GGML_TYPE_Q4_1:    return 7;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_0:    return 7;
        case GGML_TYPE_Q5_1:    return 7;
        case GGML_TYPE_Q5_K:    return 5;
        case GGML_TYPE_Q6_K:    return 5;
        case GGML_TYPE_Q8_0:    return 7;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

// Host function: returns the max batch size for the current arch+type at runtime.
int get_mmvq_mmid_max_batch(ggml_type type, int cc) {
    // NVIDIA: Volta, Ada Lovelace, and Blackwell always use MMVQ for MUL_MAT_ID.
    if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
        if (cc == GGML_CUDA_CC_VOLTA || cc >= GGML_CUDA_CC_ADA_LOVELACE) {
            return MMVQ_MAX_BATCH_SIZE;
        }
        if (cc >= GGML_CUDA_CC_TURING) {
            return get_mmvq_mmid_max_batch_turing_plus(type);
        }
        return get_mmvq_mmid_max_batch_pascal_older(type);
    }

    // AMD
    if (GGML_CUDA_CC_IS_AMD(cc)) {
        if (GGML_CUDA_CC_IS_RDNA4(cc)) {
            return get_mmvq_mmid_max_batch_rdna4(type);
        }
        if (GGML_CUDA_CC_IS_RDNA3(cc)) {
            return get_mmvq_mmid_max_batch_rdna3(type);
        }
        if (GGML_CUDA_CC_IS_RDNA1(cc) || GGML_CUDA_CC_IS_RDNA2(cc)) {
            return get_mmvq_mmid_max_batch_rdna1_rdna2(type);
        }
        if (GGML_CUDA_CC_IS_CDNA(cc)) {
            return get_mmvq_mmid_max_batch_cdna(type);
        }
        if (GGML_CUDA_CC_IS_GCN(cc)) {
            return get_mmvq_mmid_max_batch_gcn(type);
        }
    }
    return MMVQ_MAX_BATCH_SIZE;
}

bool ggml_cuda_should_use_mmvq(enum ggml_type type, int cc, int64_t ne11) {
    if (!ggml_is_quantized(type) && type != GGML_TYPE_F8_E4M3) {
        return false;
    }
    // tuning knob: cap the batch size handed to MMVQ (larger batches go to MMQ)
    static const int64_t max_n_env = [] {
        const char * s = getenv("GGML_CUDA_MMVQ_MAX_N");
        return s != nullptr ? (int64_t) atoi(s) : (int64_t) -1;
    }();
    if (max_n_env >= 0) {
        return ne11 <= max_n_env;
    }
    if (cc == GGML_CUDA_CC_VOLTA) {
        switch (type) {
            case GGML_TYPE_Q2_K: return ne11 <= 4;
            case GGML_TYPE_Q3_K: return ne11 <= 6;
            case GGML_TYPE_Q4_K: return ne11 <= 5;
            case GGML_TYPE_Q5_K: return ne11 <= 6;
            case GGML_TYPE_Q6_K: return ne11 <= 7;
            default: return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_ORIN) {
        switch (type) {
            case GGML_TYPE_Q2_K:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
            case GGML_TYPE_Q6_K:
                return ne11 <= 1;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    // Consumer Ampere (GA10x): MMQ's int8 tensor-core path is flat from n=2 to n=8 while MMVQ re-reads and
    // re-decodes the weights per column. Q2_K/Q3_K decode dearest and cross over at n=3; the other K-quants
    // and IQ4_NL reach parity at n=4 in isolation and win there under multi-stream load (speculative verify
    // batches); the cheap-to-decode types keep MMVQ to n=5. Tuned on RTX 3090, k=4096/14336, m=2560..129280.
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc > GGML_CUDA_CC_AMPERE && cc < GGML_CUDA_CC_ADA_LOVELACE) {
        switch (type) {
            case GGML_TYPE_Q2_K:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
                return ne11 <= 2;
            case GGML_TYPE_Q5_K:
            case GGML_TYPE_Q6_K:
            case GGML_TYPE_IQ4_NL:
                return ne11 <= 4;
            case GGML_TYPE_Q8_0:
                return ne11 <= 8;
            default:
                return ne11 <= 5;
        }
    }
#if !defined(GGML_USE_HIP)
    if (type == GGML_TYPE_PTQ1_0 && GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_TURING) {
        return ne11 <= 7;
    }
#endif
    // k-quants cost more to decode and mvq redoes that per column, so MMQ wins sooner.
    // Only list quant-types MMQ supports, others would fall back to cuBLAS.
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_ADA_LOVELACE) {
        switch (type) { // tuned on RTX 4090
            case GGML_TYPE_Q2_K:
                return ne11 <= 4;
            case GGML_TYPE_Q3_K:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_BLACKWELL) {
        switch (type) { // tuned on RTX 5090
            case GGML_TYPE_Q2_K:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
                return ne11 <= 5;
            case GGML_TYPE_Q5_K:
                return ne11 <= 6;
            case GGML_TYPE_Q6_K:
                return ne11 <= 7;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_DGX_SPARK) {
        switch (type) { // tuned on DGX Spark GB10
            case GGML_TYPE_Q2_K:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_CDNA(cc)) {
        if (GGML_CUDA_CC_IS_CDNA1(cc)) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                    return ne11 <= 7;
                case GGML_TYPE_Q5_1:
                    return ne11 <= 7;
                case GGML_TYPE_Q8_0:
                    return ne11 <= 6;
                case GGML_TYPE_Q2_K:
                    return ne11 <= 4;
                case GGML_TYPE_Q3_K:
                    return ne11 <= 3;
                case GGML_TYPE_Q4_K:
                    return ne11 <= 2;
                case GGML_TYPE_Q5_K:
                    return ne11 <= 3;
                case GGML_TYPE_Q6_K:
                    return ne11 <= 4;
                case GGML_TYPE_IQ1_S:
                    return ne11 <= 5;
                case GGML_TYPE_IQ2_XXS:
                case GGML_TYPE_IQ3_S:
                case GGML_TYPE_IQ4_XS:
                    return ne11 <= 6;
                default:
                    return ne11 <= MMVQ_MAX_BATCH_SIZE;
            }
        }
        switch (type) { // tuned for CDNA2
            case GGML_TYPE_Q2_K:
                return ne11 <= 5;
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
                return ne11 <= 3;
            case GGML_TYPE_Q6_K:
                return ne11 <= 5;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    return ne11 <= MMVQ_MAX_BATCH_SIZE;
}

// Device constexpr: returns the max batch size for the current arch+type at compile time.
template <ggml_type type>
static constexpr __device__ int get_mmvq_mmid_max_batch_for_device() {
#if defined(RDNA4)
    return get_mmvq_mmid_max_batch_rdna4(type);
#elif defined(RDNA3)
    return get_mmvq_mmid_max_batch_rdna3(type);
#elif defined(RDNA2) || defined(RDNA1)
    return get_mmvq_mmid_max_batch_rdna1_rdna2(type);
#elif defined(CDNA)
    return get_mmvq_mmid_max_batch_cdna(type);
#elif defined(GCN)
    return get_mmvq_mmid_max_batch_gcn(type);
#elif !defined(GGML_USE_MUSA) && (__CUDA_ARCH__ == GGML_CUDA_CC_VOLTA || __CUDA_ARCH__ >= GGML_CUDA_CC_ADA_LOVELACE)
    return MMVQ_MAX_BATCH_SIZE;
#elif !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_TURING
    return get_mmvq_mmid_max_batch_turing_plus(type);
#else
    return get_mmvq_mmid_max_batch_pascal_older(type);
#endif
}

static constexpr __host__ __device__ int calc_nwarps(ggml_type type, int ncols_dst, mmvq_parameter_table_id table_id, bool small_k = false, bool halve_iters = false) {
    if (table_id == MMVQ_PARAMETERS_GENERIC) {
        switch (ncols_dst) {
            case 1:
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    } else if (table_id == MMVQ_PARAMETERS_GCN) {
        switch (ncols_dst) {
            case 1:
            case 2:
            case 3:
            case 4:
                return 2;
            case 5:
            case 6:
            case 7:
            case 8:
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_RDNA4) {
        // nwarps=8 benefits types with simple vec_dot on RDNA4 (ncols_dst=1).
        // Types with complex vec_dot (Q3_K, IQ2_*, IQ3_*) regress due to register
        // pressure and lookup table contention at higher thread counts.
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q2_K:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_IQ4_NL:
                case GGML_TYPE_IQ4_XS:
                    return 8;
                default:
                    return 1;
            }
        }
        return 1;
    }
    if (table_id == MMVQ_PARAMETERS_RDNA3_0) {
        // RDNA3 (W7900): stricter whitelist than RDNA4.
        // Q2_K / Q5_K / IQ4_XS regress in full quant sweeps.
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                    return 8;
                case GGML_TYPE_Q6_K:
                    return 2;
                case GGML_TYPE_IQ4_NL:
                    return 8;
                default:
                    return 1;
            }
        }
        return 1;
    }
    if (table_id == MMVQ_PARAMETERS_TURING) {
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q2_K:
                case GGML_TYPE_Q3_K:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                    return 2;
                default:
                    return 4;
            }
        }
        switch (ncols_dst) {
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_GB10) {
        const int generic = calc_nwarps(type, ncols_dst, MMVQ_PARAMETERS_GENERIC);
        // Only worth the wider block when it actually retires the K loop in half the trips (Observation)
        if (ncols_dst == 1 && !small_k && halve_iters) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_IQ4_NL:
                    return 2 * generic;
                default:
                    break;
            }
        }
        return generic;
    }
    return 1;
}

static constexpr __host__ __device__ int calc_rows_per_block(int ncols_dst, int table_id, bool small_k = false, int nwarps = 1) {
    if (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_GCN || table_id == MMVQ_PARAMETERS_TURING || table_id == MMVQ_PARAMETERS_GB10) {
        switch (ncols_dst) {
            case 1:
                return small_k ? nwarps : 1;
            case 2:
            case 3:
            case 4:
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    return 1;
}

bool ggml_cuda_q8_0_mmv_post_silu_supported(int cc, int64_t ncols_x) {
    if (cc != 860 || ncols_x <= 0 || ncols_x % QK8_0 != 0) {
        return false;
    }
    constexpr int qk  = ggml_cuda_type_traits<GGML_TYPE_Q8_0>::qk;
    constexpr int qi  = ggml_cuda_type_traits<GGML_TYPE_Q8_0>::qi;
    constexpr int vdr = get_vdr_mmvq(GGML_TYPE_Q8_0);
    const mmvq_parameter_table_id table_id = get_device_table_id(cc);
    const int nwarps = calc_nwarps(GGML_TYPE_Q8_0, 1, table_id);
    const int blocks_per_row_x = ncols_x / qk;
    const int blocks_per_iter_1warp = vdr * WARP_SIZE / qi;
    const bool small_k = nwarps > 1 && blocks_per_row_x < nwarps * blocks_per_iter_1warp;
    return ggml_cuda_select_q8_0_mmv_path({
        cc, 1, false, ggml_cuda_q8_0_mmv_fusion_kind::post_only, small_k, false,
    }) == ggml_cuda_q8_0_mmv_path::nwarps_2;
}

template <ggml_type type, int ncols_dst, bool has_fusion, bool small_k = false, bool halve_iters = false,
          int nwarps_override = 0, bool has_post_silu = false, bool has_post_conv = false,
          bool reuse_weights = false>
__launch_bounds__((nwarps_override > 0 ? nwarps_override : calc_nwarps(type, ncols_dst, get_device_table_id(), small_k, halve_iters))*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mmvq_fusion_args_device fusion, float * dst_ptr,
        const uint32_t ncols_x, const uint32_t nrows_x, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const uint32_t ids_stride) {
    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    float         * GGML_CUDA_RESTRICT dst = dst_ptr;

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr mmvq_parameter_table_id table_id = get_device_table_id();
    constexpr int nwarps = nwarps_override > 0 ? nwarps_override : calc_nwarps(type, ncols_dst, table_id, small_k, halve_iters);
    constexpr int rows_per_cuda_block = calc_rows_per_block(ncols_dst, table_id, small_k, nwarps);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

    const     int tid = warp_size*threadIdx.y + threadIdx.x;
    const     int row0 = rows_per_cuda_block*blockIdx.x;
    const     int blocks_per_row_x = ncols_x / qk;
    constexpr int blocks_per_iter = vdr * nwarps*warp_size / qi;

    float conv_history[3] = {};
    float conv_taps[4] = {};

    __shared__ half f8_lut[type == GGML_TYPE_F8_E4M3 ? 256 : 1];
    if constexpr (type == GGML_TYPE_F8_E4M3) {
        for (int i = tid; i < 256; i += nwarps*warp_size) {
            f8_lut[i] = __float2half(e4m3fn_to_fp32_fast(uint8_t(i)));
        }
        __syncthreads();
    }

    const bool shared_expert = has_fusion && fusion.shared_up && blockIdx.y == gridDim.y - 1;
    const uint32_t channel_dst = shared_expert ? 0 : blockIdx.y;
    if (shared_expert) {
        vx = fusion.shared_up;
        dst = fusion.shared_dst;
        stride_col_dst = fusion.shared_stride_col_dst;
    }

    uint32_t channel_x;
    uint32_t channel_y;
    uint32_t sample_dst;

#if defined(BLACKWELL_MMA_AVAILABLE)
    if constexpr (type == GGML_TYPE_F8_E4M3 && ncols_dst == 1) {
        if (fusion.prefetch_weights) {
            const char * row = static_cast<const char *>(vx) + size_t(row0)*stride_row_x*QK8_1;
            for (int offset = tid*128; offset < int(ncols_x); offset += nwarps*warp_size*128) {
                asm volatile("prefetch.global.L2 [%0];" :: "l"(row + offset));
            }
        }
    }
#endif
    ggml_cuda_pdl_sync();
    if constexpr (has_post_conv) {
        if (tid == 0) {
#pragma unroll
            for (int j = 0; j < 3; ++j) conv_history[j] = fusion.conv_prefix[3 * row0 + j];
#pragma unroll
            for (int j = 0; j < 4; ++j) conv_taps[j] = fusion.conv_weight[4 * row0 + j];
        }
    }
    channel_x  = shared_expert ? 0 : ncols_dst == 1 && ids ? ids[channel_dst] : fastdiv(channel_dst, channel_ratio);
    channel_y  = ncols_dst == 1 && ids ? fastmodulo(channel_dst, nchannels_y) : channel_dst;
    sample_dst = blockIdx.z;
    if (ncols_dst == 1 && ids && (int32_t) channel_x < 0) {
        if (threadIdx.y == 0 && threadIdx.x < rows_per_cuda_block &&
                (rows_per_cuda_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
            float val = 0.0f;
            if constexpr (has_fusion) {
                if (fusion.gate != nullptr && fusion.use_situ) {
                    const float act = fusion.situ_s[1] * tanhf(fusion.situ_b[0]) + fusion.situ_b[1];
                    const float sig = 0.5f;
                    const float lin = fusion.situ_s[3] * tanhf(fusion.situ_b[2]) + fusion.situ_b[3];
                    val = __fmul_rn(__fmul_rn(act, sig), lin);
                }
            }
            dst[sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row0 + threadIdx.x] = val;
        }
        return; // masked / expert-parallel foreign slot: write exact 0.0f (or SITU(0, 0))
    }

    const uint32_t sample_x    = fastdiv(sample_dst, sample_ratio);
    const uint32_t sample_y    = sample_dst;

    bool use_gate = false;
    bool use_bias = false;
    bool use_gate_bias = false;
    bool use_scale = false;
    bool use_gate_scale = false;
    [[maybe_unused]] const void * vgate = nullptr;
    const float * x_bias = nullptr;
    const float * gate_bias = nullptr;
    const void * x_scale = nullptr;
    const void * gate_scale = nullptr;
    const float * residual = nullptr;
    ggml_glu_op active_glu;
    float glu_limit = 0.0f;

    if constexpr (has_fusion) {
        use_gate      = fusion.gate      != nullptr;
        use_bias      = fusion.x_bias    != nullptr;
        use_gate_bias = fusion.gate_bias != nullptr && use_gate;
        vgate         = shared_expert ? fusion.shared_gate : fusion.gate;
        x_bias        = (const float *) fusion.x_bias;
        gate_bias     = (const float *) fusion.gate_bias;
        active_glu    = fusion.glu_op;
        glu_limit     = fusion.glu_limit;
        if constexpr (type == GGML_TYPE_NVFP4 || type == GGML_TYPE_F8_E4M3) {
            use_scale      = fusion.x_scale    != nullptr;
            use_gate_scale = fusion.gate_scale != nullptr && use_gate;
        x_scale        = fusion.x_scale;
        gate_scale     = fusion.gate_scale;
        residual       = fusion.residual;
        }
    }


    [[maybe_unused]] float x_biases[ncols_dst]    = { 0.0f };
    [[maybe_unused]] float gate_biases[ncols_dst] = { 0.0f };
    [[maybe_unused]] float x_scales = 1.0f;
    [[maybe_unused]] float gate_scales = 1.0f;
    if constexpr (has_fusion) {
        // 1. Hide latency by prefetching bias, gates and scales here
        // 2. load only on threads that won't die after partial sum calculation
        const uint32_t channel_bias = ids ? channel_x : channel_dst;
        if (threadIdx.x < rows_per_cuda_block && threadIdx.y == 0 &&
            (rows_per_cuda_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
            if (use_bias) {
                x_bias = x_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    x_biases[j] = x_bias[j * stride_col_dst + threadIdx.x];
                }
            }
            if (use_gate_bias) {
                gate_bias = gate_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    gate_biases[j] = gate_bias[j * stride_col_dst + threadIdx.x];
                }
            }
            if constexpr (type == GGML_TYPE_NVFP4) {
                if (use_scale) {
                    x_scales = ((const float *) x_scale)[ids ? channel_x : 0];
                }
                if (use_gate_scale) {
                    gate_scales = ((const float *) gate_scale)[ids ? channel_x : 0];
                }
            } else if constexpr (type == GGML_TYPE_F8_E4M3) {
                if (use_scale) {
                    x_scales = fusion.x_scale_f32 ? ((const float *) x_scale)[row0 + threadIdx.x] :
                        __bfloat162float(((const nv_bfloat16 *) x_scale)[row0 + threadIdx.x]);
                }
                if (use_gate_scale) {
                    gate_scales = __bfloat162float(((const nv_bfloat16 *) gate_scale)[row0 + threadIdx.x]);
                }
            }
        }
    }

    // partial sum for each thread
    float tmp[ncols_dst][rows_per_cuda_block] = {{0.0f}};
    float tmp_gate[ncols_dst][rows_per_cuda_block] = {{0.0f}};

    const block_q8_1 * y = ((const block_q8_1 *) vy) + sample_y*stride_sample_y + channel_y*stride_channel_y;

    // Tail rows re-read the last valid row and are dropped at write-out. A bound check in the dot loop would make
    // every dot conditional and re-issue its loads per destination column.
    int kbx_offset[rows_per_cuda_block];
#pragma unroll
    for (int i = 0; i < rows_per_cuda_block; ++i) {
        kbx_offset[i] = sample_x*stride_sample_x + channel_x*stride_channel_x + (row0 + min(i, int(nrows_x) - 1 - row0))*stride_row_x;
    }

    for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1); // y block index that aligns with kbx

        // x block quant index when casting the quants to int
        const int kqs = vdr * (tid % (qi/vdr));

#if __CUDA_ARCH__ == GGML_CUDA_CC_DGX_SPARK
        // start the next iterations' weight loads early
        if constexpr (mmvq_should_prefetch(type)) {
            constexpr int pf_dist = 2; // loop iterations, not blocks
            const int kbx_pf = kbx + pf_dist*blocks_per_iter;
            if (kbx_pf < blocks_per_row_x) {
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    const size_t off = (size_t)(kbx_offset[i] + kbx_pf) * ggml_cuda_type_traits<type>::bs;
                    mmvq_prefetch_l2((const char *) vx + off);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            mmvq_prefetch_l2((const char *) vgate + off);
                        }
                    }
                }
            }
        }
#endif

        if constexpr (reuse_weights && (type == GGML_TYPE_IQ4_XS || type == GGML_TYPE_Q5_0)) {
            // Cross-column weight reuse: decode the weight group once and dp4a it into one
            // accumulator per destination column. Mutually exclusive with the DGX-Spark
            // prefetch above (cc 860 vs cc 1210). Each column's dot is bit-identical to the
            // single-column path (same accumulation order, scale multiply and FP32 ops).
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                float dots[ncols_dst];
                if constexpr (type == GGML_TYPE_IQ4_XS) {
                    vec_dot_iq4_xs_q8_1_multi<ncols_dst>(
                        vx, y, stride_col_y, kby, kbx_offset[i] + kbx, kqs, dots);
                } else {
                    vec_dot_q5_0_q8_1_multi<ncols_dst>(
                        vx, y, stride_col_y, kby, kbx_offset[i] + kbx, kqs, dots);
                }
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    tmp[j][i] += dots[j];
                }
            }
        } else {
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    if constexpr (has_fusion && type == GGML_TYPE_Q4_K) {
                        if (use_gate) {
                            float d_up, d_gate;
                            vec_dot_q4_K_q8_1_pair(
                                vx, vgate, &y[j*stride_col_y + kby], kbx_offset[i] + kbx, kqs, d_up, d_gate);
                            tmp[j][i]      += d_up;
                            tmp_gate[j][i] += d_gate;
                            continue;
                        }
                    }
                    if constexpr (type == GGML_TYPE_F8_E4M3) {
                        tmp[j][i] += vec_dot_f8_e4m3_q8_1_lut(
                            vx, &y[j*stride_col_y + kby], kbx_offset[i] + kbx, kqs, f8_lut);
                    } else {
                        tmp[j][i] += vec_dot_q_cuda(
                            vx, &y[j*stride_col_y + kby], kbx_offset[i] + kbx, kqs);
                    }
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            if constexpr (type == GGML_TYPE_F8_E4M3) {
                                tmp_gate[j][i] += vec_dot_f8_e4m3_q8_1_lut(
                                    vgate, &y[j*stride_col_y + kby], kbx_offset[i] + kbx, kqs, f8_lut);
                            } else {
                                tmp_gate[j][i] += vec_dot_q_cuda(
                                    vgate, &y[j*stride_col_y + kby], kbx_offset[i] + kbx, kqs);
                            }
                        }
                    }
                }
            }
        }
    }

    __shared__ float tmp_shared[nwarps-1 > 0 ? nwarps-1 : 1][ncols_dst][rows_per_cuda_block][warp_size];
    [[maybe_unused]] __shared__ float tmp_shared_gate[(has_fusion && (nwarps-1 > 0)) ? nwarps-1 : 1][ncols_dst][rows_per_cuda_block][warp_size];

    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                tmp_shared[threadIdx.y-1][j][i][threadIdx.x] = tmp[j][i];
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_shared_gate[threadIdx.y-1][j][i][threadIdx.x] = tmp_gate[j][i];
                    }
                }
            }
        }
    }
    __syncthreads();
    if (threadIdx.y > 0) {
        return;
    }

    dst += sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row0;

    // sum up partial sums and write back result
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
        for (int i = 0; i < rows_per_cuda_block; ++i) {
#pragma unroll
            for (int l = 0; l < nwarps-1; ++l) {
                tmp[j][i] += tmp_shared[l][j][i][threadIdx.x];
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_gate[j][i] += tmp_shared_gate[l][j][i][threadIdx.x];
                    }
                }
            }
            tmp[j][i] = warp_reduce_sum<warp_size>(tmp[j][i]);
            if constexpr (has_fusion) {
                if (use_gate) {
                    tmp_gate[j][i] = warp_reduce_sum<warp_size>(tmp_gate[j][i]);
                }
            }

            if (threadIdx.x == i && (rows_per_cuda_block == 1 || uint32_t(row0 + i) < nrows_x)) {
                float result = tmp[j][i];
                if constexpr (has_fusion) {
                    if constexpr (type == GGML_TYPE_F8_E4M3) {
                        // Dynamic FP8's ordinary route stores the scaled F32
                        // value before a residual add. Do not contract that pair.
                        result = fusion.round_scale ? __fmul_rn(result, x_scales) : result * x_scales;
                    } else if constexpr (type == GGML_TYPE_NVFP4) {
                        result = fusion.round_scale ? __fmul_rn(result, x_scales) : result * x_scales;
                    }
                    if constexpr (type == GGML_TYPE_F8_E4M3) {
                        // Scale-only fusion must not introduce a dummy +0 rounding
                        // (notably, changing the sign of an exact zero).
                        if (use_bias || !use_scale || use_gate || (!fusion.round_scale && residual != nullptr)) {
                            result += x_biases[j];
                        }
                    } else if (use_bias) {
                        result += x_biases[j];
                    }
                    if (residual != nullptr) {
                        result += residual[sample_dst*stride_sample_dst +
                                           channel_dst*stride_channel_dst +
                                           j*stride_col_dst + row0 + i];
                    }
                    if (use_gate) {
                        float gate_value = tmp_gate[j][i];
                        if constexpr (type == GGML_TYPE_NVFP4 || type == GGML_TYPE_F8_E4M3) {
                            gate_value *= gate_scales;
                        }
                        if (use_gate_bias) {
                            gate_value += gate_biases[j];
                        }
                        if (fusion.use_situ) {
                            const float act = fusion.situ_s[1] * tanhf(fusion.situ_s[0] * gate_value + fusion.situ_b[0]) + fusion.situ_b[1];
                            const float sig = 1.0f / (1.0f + expf(-gate_value));
                            const float lin = fusion.situ_s[3] * tanhf(fusion.situ_s[2] * result + fusion.situ_b[2]) + fusion.situ_b[3];
                            result = __fmul_rn(__fmul_rn(act, sig), lin);
                        } else {
                            switch (active_glu) {
                                case GGML_GLU_OP_SWIGLU:
                                    result *= ggml_cuda_op_silu_single(gate_value);
                                    break;
                                case GGML_GLU_OP_GEGLU:
                                    result *= ggml_cuda_op_gelu_single(gate_value);
                                    break;
                                case GGML_GLU_OP_SWIGLU_OAI:
                                    result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                                    break;
                                case GGML_GLU_OP_SWIGLU_CLAMP:
                                    result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
                                    break;
                                default:
                                    result = result * gate_value;
                                    break;
                            }
                        }
                    }
                }
                if constexpr (has_post_silu) {
                    result = __fmaf_rn(fusion.post_scale, result, 0.0f);
                    result = ggml_cuda_op_silu_single(result);
                }
                if constexpr (has_post_conv) {
                    static_assert(type == GGML_TYPE_F8_E4M3 && ncols_dst == 1 && rows_per_cuda_block == 1);
                    const float h0 = conv_history[0], h1 = conv_history[1], h2 = conv_history[2];
                    float value = 0.0f;
                    value = fmaf(h0, conv_taps[0], value);
                    value = fmaf(h1, conv_taps[1], value);
                    value = fmaf(h2, conv_taps[2], value);
                    value = fmaf(result, conv_taps[3], value);
                    value += 0.0f;
                    // Each CTA owns one channel, including its three history
                    // values. Prefix and state may be the same row.
                    fusion.conv_state[3 * row0 + 0] = h1;
                    fusion.conv_state[3 * row0 + 1] = h2;
                    fusion.conv_state[3 * row0 + 2] = result;
                    result = ggml_cuda_op_silu_single(value);
                }
                dst[j*stride_col_dst + i] = result;
            }
        }
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, use_bias, use_gate_bias, use_scale, use_gate_scale, active_glu, glu_limit, gate_bias, x_bias, x_scale, gate_scale, residual, tmp_gate);
    }
    if constexpr (type != GGML_TYPE_NVFP4 && type != GGML_TYPE_F8_E4M3) {
        GGML_UNUSED_VARS(use_scale, use_gate_scale, x_scale, gate_scale, x_scales, gate_scales);
    }
}

// Dedicated MoE multi-token kernel.
// Grid: (ceil(nrows_x / c_rows_per_block), nchannels_dst)
// Block: (warp_size, ncols_dst) - each warp handles one token independently.
// No shared memory reduction needed since each warp works alone.
template <ggml_type type, int c_rows_per_block, bool has_fusion, bool has_clamp, bool flat_hits = false>
__launch_bounds__((flat_hits ? 4 : get_mmvq_mmid_max_batch_for_device<type>())*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q_moe(
        const void * vx_ptr, const void * vy_ptr,
        const int32_t * ids_ptr, const int32_t * act_ids_ptr,
        const void * gate_ptr, const int32_t * gate_ids_ptr,
        const ggml_cuda_mmvq_fusion_args_device fusion,
        float * dst_ptr,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride,
        const float up_min, const float up_max, const float gate_min, const float gate_max) {
    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    const int32_t * GGML_CUDA_RESTRICT act_ids = act_ids_ptr;
    const int32_t * GGML_CUDA_RESTRICT gate_ids = gate_ids_ptr;
    float         * GGML_CUDA_RESTRICT dst = dst_ptr;

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

    // The iq2_xxs grid staged in shared memory: a warp's scattered codebook reads then cost bank
    // conflicts instead of one L1 wavefront per distinct line. iq2_s's 8 KiB grid costs more to stage than it saves.
    constexpr bool grid_smem = type == GGML_TYPE_IQ2_XXS;
    __shared__ uint64_t grid_s[grid_smem ? 256 : 1];
    if constexpr (grid_smem) {
        for (int i = threadIdx.y*warp_size + threadIdx.x; i < 256; i += blockDim.y*warp_size) {
            grid_s[i] = iq2xxs_grid[i];
        }
        __syncthreads();
    }
    const auto vec_dot = [&](const void * v, const block_q8_1 * yb, const int kbx, const int kqs) {
        if constexpr (grid_smem) {
            return vec_dot_iq2_xxs_q8_1_grid(v, yb, kbx, kqs, grid_s);
        } else {
            return vec_dot_q_cuda(v, yb, kbx, kqs);
        }
    };

    const bool shared_expert = !flat_hits && has_fusion && fusion.shared_up && blockIdx.y == gridDim.y - 1;
    if (shared_expert) {
        vx = fusion.shared_up;
        dst = fusion.shared_dst;
        stride_col_dst = fusion.shared_stride_col_dst;
    }
    uint32_t token_idx;
    uint32_t channel_dst;
    uint32_t route_idx;
    if constexpr (flat_hits) {
        token_idx = 0;
        route_idx = blockIdx.y*blockDim.y + threadIdx.y;
        channel_dst = route_idx;
        if (route_idx >= ncols_dst) {
            return;
        }
    } else {
        token_idx = blockIdx.z*blockDim.y + threadIdx.y;
        channel_dst = shared_expert ? 0 : blockIdx.y;
        route_idx = channel_dst + token_idx*ids_stride;
        if (token_idx >= ncols_dst) {
            return;
        }
    }

    // fuse gate, bias, scales, and glu_op into the up projection
    const bool   use_cache_gate = gate_ptr != nullptr;
    bool         use_gate    = use_cache_gate;
    const void  * vgate      = gate_ptr;
    const float * x_bias     = nullptr;
    const float * gate_bias  = nullptr;
    const float * x_scale    = nullptr;
    const float * gate_scale = nullptr;
    ggml_glu_op   active_glu = GGML_GLU_OP_SWIGLU;
    float         glu_limit  = 0.0f;

    if constexpr (has_fusion) {
        if (fusion.gate != nullptr) {
            use_gate = true;
            vgate    = shared_expert ? fusion.shared_gate : fusion.gate;
        }
        x_bias     = (const float *) fusion.x_bias;
        gate_bias  = (const float *) fusion.gate_bias;
        active_glu = fusion.glu_op;
        glu_limit  = fusion.glu_limit;
        if constexpr (type == GGML_TYPE_NVFP4) {
            x_scale    = (const float *) fusion.x_scale;
            gate_scale = (const float *) fusion.gate_scale;
        }
    }
    const int      row0        = c_rows_per_block*blockIdx.x;
    const int      blocks_per_row_x = ncols_x / qk;
    constexpr int  blocks_per_iter  = vdr * warp_size / qi;

    ggml_cuda_pdl_sync();
    const uint32_t channel_x = shared_expert ? 0 : ids[route_idx];
    const uint32_t channel_gate = gate_ids ? gate_ids[route_idx] : channel_x;
    // flat launches carry one token, so its routes are numbered like the strided layout's
    if (fusion.x_route_log && blockIdx.x == 0 && threadIdx.x == 0) {
        const uint32_t entry   = flat_hits ? route_idx  : token_idx*gridDim.y + channel_dst;
        const uint32_t n_entry = flat_hits ? ncols_dst : gridDim.y*ncols_dst;
        fusion.x_route_log[1 + entry] = channel_x;
        if (fusion.gate_route_log) {
            fusion.gate_route_log[1 + entry] = channel_gate;
        }
        if (entry == 0) {
            fusion.x_route_log[0] = n_entry;
            if (fusion.gate_route_log) {
                fusion.gate_route_log[0] = n_entry;
            }
        }
    }
    if ((int32_t) channel_x < 0) {
        if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
            float val = 0.0f;
            if constexpr (has_fusion) {
                if (use_gate && !use_cache_gate && fusion.use_situ) {
                    const float act = fusion.situ_s[1] * tanhf(fusion.situ_b[0]) + fusion.situ_b[1];
                    const float sig = 0.5f;
                    const float lin = fusion.situ_s[3] * tanhf(fusion.situ_b[2]) + fusion.situ_b[3];
                    val = __fmul_rn(__fmul_rn(act, sig), lin);
                }
            }
            if constexpr (flat_hits) {
                dst[route_idx*stride_channel_dst + row0 + threadIdx.x] = val;
            } else {
                dst[channel_dst*stride_channel_dst + token_idx*stride_col_dst + row0 + threadIdx.x] = val;
            }
        }
        return; // masked / expert-parallel foreign slot: write exact 0.0f (or SITU(0, 0))
    }
    if (fusion.share.skip && fusion.share.skip[route_idx]) {
        return; // the host computes this entry; the weighted reduction reads its rows
    }
    const uint32_t channel_y = act_ids
        ? act_ids[route_idx]
        : fastmodulo(channel_dst, nchannels_y);

    // Routed experts each have their own base pointer, so only the row offset remains.
    const uint32_t channel_x_offset = fusion.x_table ? 0 : channel_x;
    const uint32_t channel_gate_offset = fusion.gate_table ? 0 : channel_gate;
    if (fusion.x_table) {
        vx = fusion.x_table[channel_x];
    }
    if constexpr (has_fusion) {
        if (fusion.gate_table) {
            vgate = fusion.gate_table[channel_gate];
        }
    }

    const block_q8_1 * y = ((const block_q8_1 *) vy) + channel_y*stride_channel_y + token_idx*stride_col_y;
    const int kbx_offset  = channel_x_offset*stride_channel_x + row0*stride_row_x;
    const int gate_kbx_offset = channel_gate_offset*stride_channel_x + row0*stride_row_x;

    // partial sum for each thread
    float tmp[c_rows_per_block] = {0.0f};
    float tmp_gate[c_rows_per_block] = {0.0f};

    for (int kbx = threadIdx.x / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1);
        const int kqs = vdr * (threadIdx.x % (qi/vdr));

#pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            if (uint32_t(row0 + i) < nrows_x) {
                tmp[i] += vec_dot(vx, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_gate[i] += vec_dot(vgate, &y[kby], gate_kbx_offset + i*stride_row_x + kbx, kqs);
                    }
                }
            }
        }
    }

    ggml_cuda_pdl_lc();

    // Warp-level reduction only - no shared memory needed
#pragma unroll
    for (int i = 0; i < c_rows_per_block; ++i) {
        tmp[i] = warp_reduce_sum<warp_size>(tmp[i]);
        if constexpr (has_fusion) {
            if (use_gate) {
                tmp_gate[i] = warp_reduce_sum<warp_size>(tmp_gate[i]);
            }
        }
    }

    // Write results
    if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
        float result = tmp[threadIdx.x];
        if constexpr (has_fusion) {
            const uint32_t bias_idx = channel_x*stride_channel_dst + row0 + threadIdx.x;

            if constexpr (type == GGML_TYPE_NVFP4) {
                if (x_scale) {
                    result *= x_scale[channel_x];
                }
            }
            if (x_bias) {
                result += x_bias[bias_idx];
            }
            if (use_gate) {
                float gate_value = tmp_gate[threadIdx.x];
                if (use_cache_gate) {
                    if constexpr (has_clamp) {
                        result = fmaxf(fminf(result, up_max), up_min);
                        gate_value = fmaxf(fminf(gate_value, gate_max), gate_min);
                    }
                    result *= ggml_cuda_op_silu_single(gate_value);
                } else {
                    if constexpr (type == GGML_TYPE_NVFP4) {
                        if (gate_scale) {
                            gate_value *= gate_scale[channel_x];
                        }
                    }
                    if (gate_bias) {
                        gate_value += gate_bias[bias_idx];
                    }
                    if (fusion.use_situ) {
                        const float act = fusion.situ_s[1] * tanhf(fusion.situ_s[0] * gate_value + fusion.situ_b[0]) + fusion.situ_b[1];
                        const float sig = 1.0f / (1.0f + expf(-gate_value));
                        const float lin = fusion.situ_s[3] * tanhf(fusion.situ_s[2] * result + fusion.situ_b[2]) + fusion.situ_b[3];
                        result = __fmul_rn(__fmul_rn(act, sig), lin);
                    } else {
                        switch (active_glu) {
                            case GGML_GLU_OP_SWIGLU:
                                result *= ggml_cuda_op_silu_single(gate_value);
                                break;
                            case GGML_GLU_OP_GEGLU:
                                result *= ggml_cuda_op_gelu_single(gate_value);
                                break;
                            case GGML_GLU_OP_SWIGLU_OAI:
                                result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                                break;
                            case GGML_GLU_OP_SWIGLU_CLAMP:
                                result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
                                break;
                            default:
                                result *= gate_value;
                                break;
                        }
                    }
                }
            }
        }
        if constexpr (flat_hits) {
            dst[route_idx*stride_channel_dst + row0 + threadIdx.x] = result;
        } else {
            dst[channel_dst*stride_channel_dst + token_idx*stride_col_dst + row0 + threadIdx.x] = result;
        }
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, use_cache_gate, tmp_gate, vgate, x_bias, gate_bias, active_glu, glu_limit, x_scale, gate_scale);
    } else if constexpr (type != GGML_TYPE_NVFP4) {
        GGML_UNUSED_VARS(x_scale, gate_scale);
    }
    if constexpr (!has_clamp) {
        GGML_UNUSED_VARS(up_min, up_max, gate_min, gate_max);
    }
}

template<ggml_type type>
static std::pair<dim3, dim3> calc_launch_params(
        const int ncols_dst, const int nrows_x, const int nchannels_dst, const int nsamples_or_ntokens,
        const int warp_size, const mmvq_parameter_table_id table_id, const bool small_k = false, const bool halve_iters = false) {
    const int nwarps = calc_nwarps(type, ncols_dst, table_id, small_k, halve_iters);
    const int rpb = calc_rows_per_block(ncols_dst, table_id, small_k, nwarps);
    const int64_t nblocks = (nrows_x + rpb - 1) / rpb;
    const dim3 block_nums(nblocks, nchannels_dst, nsamples_or_ntokens);
    const dim3 block_dims(warp_size, nwarps, 1);
    return {block_nums, block_dims};
}

static bool mmvq_has_existing_fusion(const ggml_cuda_mmvq_fusion_args_device & fusion) {
    return fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
           fusion.x_scale != nullptr || fusion.gate_scale != nullptr || fusion.residual != nullptr;
}

template<ggml_type type, int c_ncols_dst, bool small_k = false, bool halve_iters = false, int nwarps_override = 0>
static void mul_mat_vec_q_switch_fusion(
        const bool reuse_weights,
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mmvq_fusion_args_device fusion, float * dst,
        const uint32_t ncols_x, const uint32_t nrows_x, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        const uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const dim3 & block_nums, const dim3 & block_dims, const int nbytes_shared,
        const uint32_t ids_stride, cudaStream_t stream) {

    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, nbytes_shared, stream);
    if (reuse_weights) {
        ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, false, small_k, halve_iters, nwarps_override, false, false, true>, launch_params,
            vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
            channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
            sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
        return;
    }

    const bool has_existing_fusion = mmvq_has_existing_fusion(fusion);
    if constexpr (c_ncols_dst == 1) {
        if (has_existing_fusion) {
            ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, true, small_k, halve_iters, nwarps_override>, launch_params,
                 vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
            return;
        }
    } else if constexpr (type == GGML_TYPE_Q8_0 && c_ncols_dst <= MMVQ_MAX_BATCH_SIZE) {
        if (has_existing_fusion) {
            GGML_ASSERT(!fusion.x_bias && !fusion.gate_bias && !fusion.post_silu);
            ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, true, small_k, halve_iters, nwarps_override>, launch_params,
                 vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
            return;
        }
    }

    GGML_ASSERT(!has_existing_fusion && !fusion.post_silu && "fusion only supported for ncols_dst=1");

    ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, false, small_k, halve_iters, nwarps_override>, launch_params,
        vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
        channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
        sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
}

template <ggml_type type, bool has_fusion = false, bool has_clamp = false>
static void mul_mat_vec_q_moe_launch(
        const void * vx, const void * vy, const int32_t * ids,
        const int32_t * act_ids, const void * gate,
        const int32_t * gate_ids, const ggml_cuda_mmvq_fusion_args_device fusion,
        float * dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride,
        const int warp_size, const int nchannels_dst,
        const float up_min, const float up_max, const float gate_min,
        const float gate_max, cudaStream_t stream) {

    constexpr int rows_per_block = 2; // 2 gives best perf based on tuning
    const bool use_fusion = has_fusion || mmvq_has_existing_fusion(fusion);
    const int64_t nblocks_rows = (nrows_x + rows_per_block - 1) / rows_per_block;

    // n_cols is ncols_dst, or the number of routes for the packed single-token kernel
    const auto launch = [&](auto kernel, const dim3 block_nums, const dim3 block_dims, const uint32_t n_cols) {
        ggml_cuda_kernel_launch(kernel, ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream),
            vx, vy, ids, act_ids, gate, gate_ids, fusion, dst, ncols_x, nchannels_y, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            n_cols, ids_stride, up_min, up_max, gate_min, gate_max);
    };

    // A single token's routes pack 4 warps to a CTA: one-warp CTAs keep too few loads in flight
    // to reach full bandwidth on an expert's rows.
    if (ncols_dst == 1 && !fusion.shared_up) {
        constexpr int route_pack = 4;
        const dim3 block_nums(nblocks_rows, (nchannels_dst + route_pack - 1) / route_pack);
        const dim3 block_dims(warp_size, route_pack);
        if (use_fusion) {
            launch(mul_mat_vec_q_moe<type, rows_per_block, true, has_clamp, true>, block_nums, block_dims, nchannels_dst);
        } else {
            launch(mul_mat_vec_q_moe<type, rows_per_block, false, false, true>, block_nums, block_dims, nchannels_dst);
        }
        return;
    }

    // routed host experts take batches past the mmid cap: z walks the tokens in chunks of the cap
    const int cols_per_block = std::min<int>(ncols_dst, get_mmvq_mmid_max_batch(type, ggml_cuda_info().devices[ggml_cuda_get_device()].cc));
    const dim3 block_nums(nblocks_rows, nchannels_dst + (fusion.shared_up != nullptr), (ncols_dst + cols_per_block - 1) / cols_per_block);
    const dim3 block_dims(warp_size, cols_per_block);
    if (use_fusion) {
        launch(mul_mat_vec_q_moe<type, rows_per_block, true, has_clamp>, block_nums, block_dims, ncols_dst);
    } else {
        launch(mul_mat_vec_q_moe<type, rows_per_block, false, false>, block_nums, block_dims, ncols_dst);
    }
}

template <ggml_type type, bool has_fusion = false, bool has_clamp = false>
static void mul_mat_vec_q_moe_cache_launch(
        const void * vx, const void * vy, const int32_t * ids,
        const int32_t * act_ids, const void * gate,
        const int32_t * gate_ids, float * dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t n_hits, const int warp_size,
        const float up_min, const float up_max, const float gate_min,
        const float gate_max, cudaStream_t stream) {

    constexpr int rows_per_block = 2;
    const int device = ggml_cuda_get_device();
    if constexpr (type == GGML_TYPE_Q2_0_G128 && !has_fusion) {
        // Mooney's short projections benefit from more rows per warp and
        // two independent hits per CTA. Other shapes retain their tuning.
        if (ggml_cuda_info().devices[device].cc == 860 &&
                ((ncols_x == 2560 && nrows_x == 640) || (ncols_x == 640 && nrows_x == 2560))) {
            const ggml_cuda_kernel_launch_params params(
                dim3((nrows_x + 3) / 4, (n_hits + 1) / 2), dim3(warp_size, 2), 0, stream);
            ggml_cuda_kernel_launch(mul_mat_vec_q_moe<type, 4, false, false, true>, params,
                vx, vy, ids, act_ids, gate, gate_ids, ggml_cuda_mmvq_fusion_args_device{}, dst,
                ncols_x, nchannels_y, nrows_x, stride_row_x, 0, 0,
                stride_channel_x, stride_channel_y, stride_channel_dst,
                n_hits, n_hits, up_min, up_max, gate_min, gate_max);
            ggml_cuda_moe_cache_flat_hits_record(ggml_cuda_moe_cache_flat_hits_path::factor_2);
            return;
        }
    }
    const auto flat_hits = ggml_cuda_select_moe_cache_flat_hits(
        ggml_cuda_info().devices[device].cc, type, n_hits);
    if (flat_hits.path == ggml_cuda_moe_cache_flat_hits_path::factor_1) {
        mul_mat_vec_q_moe_launch<type, has_fusion, has_clamp>(
            vx, vy, ids, act_ids, gate, gate_ids, {}, dst, ncols_x, nchannels_y, nrows_x,
            stride_row_x, 0, 0, stride_channel_x, stride_channel_y, stride_channel_dst,
            1, n_hits, warp_size, n_hits, up_min, up_max, gate_min, gate_max, stream);
        ggml_cuda_moe_cache_flat_hits_record(flat_hits.path);
        return;
    }
    const int64_t nblocks_rows = (nrows_x + rows_per_block - 1) / rows_per_block;
    const dim3 block_nums(nblocks_rows, (n_hits + flat_hits.factor - 1) / flat_hits.factor);
    const dim3 block_dims(warp_size, flat_hits.factor);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);

    ggml_cuda_kernel_launch(mul_mat_vec_q_moe<type, rows_per_block, has_fusion, has_clamp, true>, launch_params,
        vx, vy, ids, act_ids, gate, gate_ids, ggml_cuda_mmvq_fusion_args_device{}, dst, ncols_x, nchannels_y, nrows_x,
        stride_row_x, 0, 0, stride_channel_x, stride_channel_y, stride_channel_dst,
        n_hits, n_hits, up_min, up_max, gate_min, gate_max);
    ggml_cuda_moe_cache_flat_hits_record(flat_hits.path);
}

// Single authoritative warp-count override selector for indexed single-token (ncols_dst == 1)
// MMVQ decode on NVIDIA, shared between standalone mul_mat_vec_q_switch_ncols_dst and fused
// ggml_cuda_mmvq_moe_down_reduce_short_conv so both always preserve the exact FP32 accumulation tree.
// Returns 0 when no override applies (use calc_nwarps(type, 1, table_id, false, false)).
static int mmvq_id1_nwarps_override(
        ggml_type type, int cc, int64_t nchannels_dst, bool has_shared_up, bool has_post_silu) {
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_AMPERE && nchannels_dst >= 8 && !has_shared_up) {
        if (type == GGML_TYPE_IQ3_XXS || type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q4_K) {
            return 1;
        }
        if (type == GGML_TYPE_Q6_K || type == GGML_TYPE_IQ4_XS) {
            return 2;
        }
        if (type == GGML_TYPE_Q8_0 && !has_post_silu) {
            return 1;
        }
    }
    return 0;
}

static int mmvq_id1_baseline_nwarps(
        ggml_type type, int cc, int warp_size, int64_t ncols_x, int64_t nchannels_dst) {
    const int ovr = mmvq_id1_nwarps_override(type, cc, nchannels_dst, /*has_shared_up=*/false, /*has_post_silu=*/false);
    if (ovr > 0) {
        return ovr;
    }
    const mmvq_parameter_table_id table_id = get_device_table_id(cc);
    if (type == GGML_TYPE_Q8_0) {
        constexpr int qk = ggml_cuda_type_traits<GGML_TYPE_Q8_0>::qk;
        constexpr int qi = ggml_cuda_type_traits<GGML_TYPE_Q8_0>::qi;
        constexpr int vdr = get_vdr_mmvq(GGML_TYPE_Q8_0);
        const int blocks_per_row_x = int(ncols_x / qk);
        const int blocks_per_iter_1warp = vdr * warp_size / qi;
        const int generic_nwarps = calc_nwarps(type, 1, table_id, false, false);
        const bool is_nvidia_pascal_older = GGML_CUDA_CC_IS_NVIDIA(cc) && cc < GGML_CUDA_CC_VOLTA;
        const bool use_small_k = generic_nwarps > 1 && blocks_per_row_x < generic_nwarps * blocks_per_iter_1warp &&
            !is_nvidia_pascal_older && !GGML_CUDA_CC_IS_RDNA(cc);
        const ggml_cuda_q8_0_mmv_path path = ggml_cuda_select_q8_0_mmv_path({
            cc, 1, /*has_ids=*/true, ggml_cuda_q8_0_mmv_fusion_kind::none, use_small_k, /*halve_iters=*/false,
        });
        if (path == ggml_cuda_q8_0_mmv_path::nwarps_2) {
            return 2;
        }
    }
    return calc_nwarps(type, /*ncols_dst=*/1, table_id, /*small_k=*/false, /*halve_iters=*/false);
}

template <ggml_type type>
static void mul_mat_vec_q_switch_ncols_dst(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mmvq_fusion_args_device fusion, float * dst,
        const int ncols_x, const int nrows_x, const int ncols_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, cudaStream_t stream, bool allow_small_k) {

    GGML_ASSERT(ncols_x % ggml_blck_size(type) == 0);
    GGML_ASSERT(ncols_dst <= MMVQ_MAX_BATCH_SIZE || (ids && fusion.x_table));

    const uint3 nchannels_y_fd   = ids ? init_fastdiv_values(nchannels_y) : make_uint3(0, 0, 0);
    const uint3 channel_ratio_fd = ids ? make_uint3(0, 0, 0)              : init_fastdiv_values(nchannels_dst / nchannels_x);
    const uint3 sample_ratio_fd  = init_fastdiv_values(nsamples_dst  / nsamples_x);

    const int device = ggml_cuda_get_device();
    const int                     cc        = ggml_cuda_info().devices[device].cc;
    const int warp_size = ggml_cuda_info().devices[device].warp_size;
    const mmvq_parameter_table_id table_id  = get_device_table_id(cc);

    const bool has_ids = ids != nullptr;
    const bool is_nvidia_turing_plus = GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_TURING;

    // How the K loop divides up at the baseline block width, both decisions below use these.
    constexpr int qk                    = ggml_cuda_type_traits<type>::qk;
    constexpr int qi                    = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr                   = get_vdr_mmvq(type);
    const int     blocks_per_row_x      = ncols_x / qk;
    const int     blocks_per_iter_1warp = vdr * warp_size / qi;

    const auto should_use_small_k = [&](int c_ncols_dst) {
        // When K is small, increase rows_per_block to match nwarps so each warp has more work to do
        // Trigger when the full thread block covers all K blocks in a single loop iteration and few threads remain idle.
        const int  nwarps = calc_nwarps(type, c_ncols_dst, table_id);
        bool       use    = nwarps > 1 && blocks_per_row_x < nwarps * blocks_per_iter_1warp;

        constexpr std::array<ggml_type, 2> iq_slow_turing = {
            GGML_TYPE_IQ3_XXS,
            GGML_TYPE_IQ3_S,
        };
        constexpr std::array<ggml_type, 8> iq_slow_other = {
            GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M,   GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS,
            GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S,   GGML_TYPE_IQ4_XS,
        };
        constexpr std::array<ggml_type, 3> slow_pascal = {
            GGML_TYPE_IQ3_S,
            GGML_TYPE_Q2_K,
            GGML_TYPE_Q3_K,
        };

        const bool is_nvidia_pascal_older = GGML_CUDA_CC_IS_NVIDIA(cc) && cc < GGML_CUDA_CC_VOLTA;

        if (is_nvidia_turing_plus) {
            if (ncols_dst == 1 &&
                    std::find(iq_slow_turing.begin(), iq_slow_turing.end(), type) != iq_slow_turing.end()) {
                use = false;
            }
        } else if ((ncols_dst == 1 && std::find(iq_slow_other.begin(), iq_slow_other.end(), type) != iq_slow_other.end()) ||
                (is_nvidia_pascal_older && std::find(slow_pascal.begin(), slow_pascal.end(), type) != slow_pascal.end()) ||
                GGML_CUDA_CC_IS_RDNA(cc)) {
            use = false;
        }

        return use;
    };

    // Whether doubling nwarps pays off on the ncols_dst == 1 path, where K sets the K loop trip count.
    const auto should_halve_iters = [&] {
        if (table_id != MMVQ_PARAMETERS_GB10) {
            return false;
        }

        // Expert rows are gathered per token, so a wider block adds reduction work without reuse.
        if (has_ids) {
            return false;
        }

        const int blocks_per_iter = calc_nwarps(type, 1, table_id) * blocks_per_iter_1warp;
        const int iters           = (blocks_per_row_x + blocks_per_iter - 1) /  blocks_per_iter;
        const int iters_wide      = (blocks_per_row_x + blocks_per_iter * 2 - 1) / (blocks_per_iter * 2);

        // An odd trip count leaves half the wider block idle for its last iteration, that tail is
        // only affordable once the loop is long enough to dilute it to an eighth of the work (observation).
        const int idle = iters_wide * 2 - iters;

        return idle * 8 <= iters_wide * 2;
    };

    // A single token's iq2_xxs experts are faster through the packed kernel with its shared-memory
    // codebook (tuned on Ampere); other types measured neutral or slower there.
    const bool packed_one_token = type == GGML_TYPE_IQ2_XXS && is_nvidia_turing_plus;
    if (has_ids && (ncols_dst > 1 || fusion.x_table || packed_one_token)) {
        // Multi-token or device-routed MUL_MAT_ID path - dedicated MoE kernel
        mul_mat_vec_q_moe_launch<type>(
            vx, vy, ids, nullptr, nullptr, nullptr, fusion, dst,
            ncols_x, nchannels_y_fd, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride, warp_size, nchannels_dst,
            0.0f, 0.0f, 0.0f, 0.0f, stream);
        return;
    }

    // SM86 cross-column weight reuse for the IQ4_XS (primary) and Q5_0 decode weights.
    // Exact (per-column bit-identical), on by default, ncols_dst 2..5 only.
    const bool sm86_reuse = cc == 860 && ncols_dst >= 2 && ncols_dst <= 5 &&
        (type == GGML_TYPE_IQ4_XS ? ggml_cuda_sm86_iq4_reuse() :
         type == GGML_TYPE_Q5_0   ? ggml_cuda_sm86_q5_0_reuse() : false);

    switch (ncols_dst) {
        case 1: {
            // static, else MSVC lambda capture breaks the constexpr uses below
            static constexpr int c_ncols_dst = 1;
            const bool has_existing_fusion = mmvq_has_existing_fusion(fusion);

            if constexpr (type == GGML_TYPE_IQ3_XXS || type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q6_K || type == GGML_TYPE_IQ4_XS) {
                const int nw_ovr = has_ids ? mmvq_id1_nwarps_override(type, cc, nchannels_dst, fusion.shared_up != nullptr, false) : 0;
                if (nw_ovr > 0) {
                    const dim3 block_nums(nrows_x, nchannels_dst, nsamples_dst);
                    const dim3 block_dims(warp_size, nw_ovr, 1);
                    if constexpr (type == GGML_TYPE_Q6_K || type == GGML_TYPE_IQ4_XS) {
                        mul_mat_vec_q_switch_fusion<type, c_ncols_dst, false, false, 2>(
                            false,
                            vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y_fd, stride_row_x, stride_col_y,
                            stride_col_dst, channel_ratio_fd, stride_channel_x, stride_channel_y,
                            stride_channel_dst, sample_ratio_fd, stride_sample_x, stride_sample_y,
                            stride_sample_dst, block_nums, block_dims, 0, ids_stride, stream);
                    } else {
                        mul_mat_vec_q_switch_fusion<type, c_ncols_dst, false, false, 1>(
                            false,
                            vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y_fd, stride_row_x, stride_col_y,
                            stride_col_dst, channel_ratio_fd, stride_channel_x, stride_channel_y,
                            stride_channel_dst, sample_ratio_fd, stride_sample_x, stride_sample_y,
                            stride_sample_dst, block_nums, block_dims, 0, ids_stride, stream);
                    }
                    break;
                }
            }

            // Tag types keep the flags compile-time, so __launch_bounds__ matches what is launched.
            const auto launch = [&](auto small_k_tag, auto halve_iters_tag) {
                constexpr bool c_small_k = decltype(small_k_tag)::value;
                // Types the table does not promote would compile a second, identical kernel.
                constexpr bool c_promoted =
                    calc_nwarps(type, c_ncols_dst, MMVQ_PARAMETERS_GB10, false, true) !=
                    calc_nwarps(type, c_ncols_dst, MMVQ_PARAMETERS_GB10, false, false);

                constexpr bool c_halve_iters = decltype(halve_iters_tag)::value && c_promoted;

                const std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst + (fusion.shared_up != nullptr),
                                                                              nsamples_dst, warp_size, table_id, c_small_k, c_halve_iters);
                mul_mat_vec_q_switch_fusion<type, c_ncols_dst, c_small_k, c_halve_iters>(
                    false,
                    vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                    channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd,
                    stride_sample_x, stride_sample_y, stride_sample_dst, dims.first, dims.second, 0, ids_stride,
                    stream);
            };

            const bool use_small_k  = allow_small_k && should_use_small_k(c_ncols_dst);
            const bool halve_iters = !use_small_k && should_halve_iters();

            if constexpr (type == GGML_TYPE_Q8_0) {
                if (has_ids && mmvq_id1_nwarps_override(type, cc, nchannels_dst, fusion.shared_up != nullptr, fusion.post_silu) == 1) {
                    const dim3 block_nums(nrows_x, nchannels_dst, nsamples_dst);
                    const dim3 block_dims(warp_size, 1, 1);
                    mul_mat_vec_q_switch_fusion<type, c_ncols_dst, false, false, 1>(
                        false,
                        vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y_fd, stride_row_x, stride_col_y,
                        stride_col_dst, channel_ratio_fd, stride_channel_x, stride_channel_y,
                        stride_channel_dst, sample_ratio_fd, stride_sample_x, stride_sample_y,
                        stride_sample_dst, block_nums, block_dims, 0, ids_stride, stream);
                    break;
                }
                const ggml_cuda_q8_0_mmv_fusion_kind fusion_kind = fusion.post_silu
                    ? ggml_cuda_q8_0_mmv_fusion_kind::post_only
                    : has_existing_fusion ? ggml_cuda_q8_0_mmv_fusion_kind::existing
                                          : ggml_cuda_q8_0_mmv_fusion_kind::none;
                const ggml_cuda_q8_0_mmv_path path = ggml_cuda_select_q8_0_mmv_path({
                    cc, c_ncols_dst, has_ids, fusion_kind, use_small_k, halve_iters,
                });
                if (fusion.post_silu) {
                    GGML_ASSERT(ggml_cuda_q8_0_mmv_post_silu_supported(cc, ncols_x) &&
                        path == ggml_cuda_q8_0_mmv_path::nwarps_2 && !has_existing_fusion);
                    const dim3 block_nums(nrows_x, nchannels_dst, nsamples_dst);
                    const dim3 block_dims(warp_size, 2, 1);
                    const ggml_cuda_kernel_launch_params launch_params =
                        ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);
                    ggml_cuda_kernel_launch(
                        mul_mat_vec_q<GGML_TYPE_Q8_0, 1, false, false, false, 2, true>, launch_params,
                        vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y_fd, stride_row_x, stride_col_y,
                        stride_col_dst, channel_ratio_fd, stride_channel_x, stride_channel_y,
                        stride_channel_dst, sample_ratio_fd, stride_sample_x, stride_sample_y,
                        stride_sample_dst, ids_stride);
#ifdef GGML_CUDA_Q8_MMV_TEST_INSTRUMENTATION
                    g_q8_0_mmv_test_nwarps_2.fetch_add(1, std::memory_order_relaxed);
#endif
#ifdef GGML_CUDA_Q8_POST_SILU_TEST_INSTRUMENTATION
                    g_q8_post_silu_test_tuned_dispatches.fetch_add(1, std::memory_order_relaxed);
#endif
                    break;
                }
                if (path == ggml_cuda_q8_0_mmv_path::nwarps_2) {
                    const dim3 block_nums(nrows_x, nchannels_dst, nsamples_dst);
                    const dim3 block_dims(warp_size, 2, 1);
                    mul_mat_vec_q_switch_fusion<type, c_ncols_dst, false, false, 2>(
                        false,
                        vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y_fd, stride_row_x, stride_col_y,
                        stride_col_dst, channel_ratio_fd, stride_channel_x, stride_channel_y,
                        stride_channel_dst, sample_ratio_fd, stride_sample_x, stride_sample_y,
                        stride_sample_dst, block_nums, block_dims, 0, ids_stride, stream);
#ifdef GGML_CUDA_Q8_MMV_TEST_INSTRUMENTATION
                    g_q8_0_mmv_test_nwarps_2.fetch_add(1, std::memory_order_relaxed);
#endif
                    break;
                }
#ifdef GGML_CUDA_Q8_MMV_TEST_INSTRUMENTATION
                g_q8_0_mmv_test_baseline.fetch_add(1, std::memory_order_relaxed);
#endif
            }

            if (use_small_k) {
                launch(std::true_type{},  std::false_type{});
            } else if (halve_iters) {
                launch(std::false_type{}, std::true_type{});
            } else {
                launch(std::false_type{}, std::false_type{});
            }
        } break;
        case 2: {
            constexpr int c_ncols_dst = 2;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(sm86_reuse, vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 3: {
            constexpr int c_ncols_dst = 3;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(sm86_reuse, vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 4: {
            constexpr int c_ncols_dst = 4;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(sm86_reuse, vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 5: {
            constexpr int c_ncols_dst = 5;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(sm86_reuse, vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 6: {
            constexpr int c_ncols_dst = 6;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(sm86_reuse, vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 7: {
            constexpr int c_ncols_dst = 7;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(sm86_reuse, vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 8: {
            constexpr int c_ncols_dst = 8;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(sm86_reuse, vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        default:
            GGML_ABORT("fatal error");
            break;
    }
}
static void mul_mat_vec_q_switch_type(
        const void * vx, const ggml_type type_x, const void * vy, const int32_t * ids, const ggml_cuda_mmvq_fusion_args_device fusion, float * dst,
        const int ncols_x, const int nrows_x, const int ncols_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, cudaStream_t stream, bool allow_small_k = true) {
    switch (type_x) {
        case GGML_TYPE_F8_E4M3:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_F8_E4M3>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, allow_small_k);
            break;
        case GGML_TYPE_Q1_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q1_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, allow_small_k);
            break;
        case GGML_TYPE_PTQ1_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_PTQ1_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, allow_small_k);
            break;
        case GGML_TYPE_Q2_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q2_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, allow_small_k);
            break;
        case GGML_TYPE_Q2_0_G128:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q2_0_G128>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, allow_small_k);
            break;
        case GGML_TYPE_Q4_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, allow_small_k);
            break;
        case GGML_TYPE_Q4_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_1>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, allow_small_k);
            break;
        case GGML_TYPE_Q4_A32:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_A32>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, allow_small_k);
            break;
        case GGML_TYPE_Q5_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, allow_small_k);
            break;
        case GGML_TYPE_Q5_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_1>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, allow_small_k);
            break;
        case GGML_TYPE_Q8_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q8_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, allow_small_k);
            break;
        case GGML_TYPE_Q8_0_G128:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q8_0_G128>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, allow_small_k);
            break;
        case GGML_TYPE_MXFP4:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_MXFP4>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, allow_small_k);
            break;
        case GGML_TYPE_NVFP4:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_NVFP4>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, allow_small_k);
            break;
        case GGML_TYPE_Q2_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q2_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, allow_small_k);
            break;
        case GGML_TYPE_Q3_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q3_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, allow_small_k);
            break;
        case GGML_TYPE_Q4_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, allow_small_k);
            break;
        case GGML_TYPE_Q5_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, allow_small_k);
            break;
        case GGML_TYPE_Q6_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q6_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, allow_small_k);
            break;
        case GGML_TYPE_IQ2_XXS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_XXS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, allow_small_k);
            break;
        case GGML_TYPE_IQ2_XS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_XS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, allow_small_k);
            break;
        case GGML_TYPE_IQ2_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_S>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, allow_small_k);
            break;
        case GGML_TYPE_IQ3_XXS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ3_XXS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, allow_small_k);
            break;
        case GGML_TYPE_IQ1_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ1_S>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, allow_small_k);
            break;
        case GGML_TYPE_IQ1_M:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ1_M>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, allow_small_k);
            break;
        case GGML_TYPE_IQ4_NL:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ4_NL>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, allow_small_k);
            break;
        case GGML_TYPE_IQ4_XS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ4_XS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, allow_small_k);
            break;
        case GGML_TYPE_IQ3_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ3_S>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, allow_small_k);
            break;
        default:
            GGML_ABORT("fatal error");
            break;
    }
}

size_t ggml_cuda_tensor_span_bytes(const ggml_tensor * t) {
    if (t == nullptr || ggml_is_empty(t)) {
        return 0;
    }
    size_t span = ggml_nbytes(t);
    if (t->buffer != nullptr) {
        span = std::max(span, ggml_backend_buffer_get_alloc_size(t->buffer, const_cast<ggml_tensor *>(t)));
    }
    const size_t ts  = ggml_type_size(t->type);
    const int64_t bs = ggml_blck_size(t->type);
    if (bs == 1) {
        size_t s = ts;
        for (int d = 0; d < GGML_MAX_DIMS; ++d) {
            if (t->ne[d] > 1) {
                s += size_t(t->ne[d] - 1) * t->nb[d];
            }
        }
        span = std::max(span, s);
    } else if (t->ne[0] > 0) {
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

bool ggml_cuda_q8_cacheable(const ggml_backend_cuda_context & ctx, size_t q8_bytes) {
    static const bool q8_cache_disabled = getenv("GGML_CUDA_Q8CACHE") != nullptr && atoi(getenv("GGML_CUDA_Q8CACHE")) == 0;
    // Main stream only for writing/claiming: a sibling stream could consume the buffer with no cross-stream ordering.
    return !q8_cache_disabled && q8_bytes <= (1u << 20) && ctx.curr_stream_no == 0;
}

bool ggml_cuda_q8_cacheable_read(const ggml_backend_cuda_context & ctx, size_t q8_bytes) {
    static const bool q8_cache_disabled = getenv("GGML_CUDA_Q8CACHE") != nullptr && atoi(getenv("GGML_CUDA_Q8CACHE")) == 0;
    // Aux stream 1 forked from stream 0 via aux_fork_ev may safely read (and pin) a stream-0 entry.
    return !q8_cache_disabled && q8_bytes <= (1u << 20) &&
        (ctx.curr_stream_no == 0 || (ctx.curr_stream_no == 1 && !ctx.has_concurrent_events));
}

// The q8_1 layout depends on the weight type only through the IQ4_XS swizzle (quantize_row_q8_1_cuda), so the
// cache keys on that layout, not on the type.
static bool ggml_cuda_q8_cache_swizzle(ggml_type type_src0) {
    return type_src0 == GGML_TYPE_IQ4_XS;
}

static ggml_backend_cuda_context::q8_cache_entry * ggml_cuda_q8_cache_find(ggml_backend_cuda_context & ctx, const ggml_tensor * src1,
                                                                           ggml_type type_src0, size_t q8_bytes, int64_t ne10_padded) {
    const bool swizzle = ggml_cuda_q8_cache_swizzle(type_src0);
    const bool src1_cont = ggml_is_contiguous(src1);
    const size_t src1_span = src1_cont ? ggml_cuda_tensor_span_bytes(src1) : 0;
    for (auto & e : ctx.q8_cache.entries) {
        if (e.epoch == ctx.graph_epoch && e.data == src1->data && e.size == q8_bytes &&
            e.ne10_padded == ne10_padded && e.swizzle_iq4 == swizzle && e.dev == ctx.device &&
            (e.src1 == src1 ||
             (src1_cont && src1->type == GGML_TYPE_F32 && e.src_bytes == src1_span &&
              (e.src1 == nullptr ||
               (ggml_is_contiguous(e.src1) && e.src1->type == src1->type && e.src1->ne[0] == src1->ne[0]))))) {
            return &e;
        }
    }
    return nullptr;
}

static ggml_backend_cuda_context::q8_cache_entry * ggml_cuda_q8_cache_pick_slot(
        ggml_backend_cuda_context & ctx, const void * data, size_t src_bytes,
        bool swizzle, size_t q8_bytes, int64_t ne10_padded) {
    auto & qc = ctx.q8_cache;
    // Reuse an existing identical slot first (never evict aux_pinned_ptr).
    for (auto & e : qc.entries) {
        if (e.epoch == ctx.graph_epoch && e.data == data && e.src_bytes == src_bytes &&
                e.size == q8_bytes && e.ne10_padded == ne10_padded && e.swizzle_iq4 == swizzle &&
                e.dev == ctx.device && e.ptr != qc.aux_pinned_ptr) {
            return &e;
        }
    }
    ggml_backend_cuda_context::q8_cache_entry * qe = nullptr;
    for (auto & e : qc.entries) {
        if (qc.aux_pinned_ptr != nullptr && e.ptr == qc.aux_pinned_ptr) {
            continue;
        }
        if (e.epoch != ctx.graph_epoch) {
            return &e;
        }
        if (qe == nullptr || e.last_use < qe->last_use) {
            qe = &e;
        }
    }
    return qe;
}

char * ggml_cuda_q8_cache_claim(ggml_backend_cuda_context & ctx, const ggml_tensor * src1, ggml_type type_src0,
                                size_t q8_bytes, int64_t ne10_padded) {
    auto & qc = ctx.q8_cache;
    const bool swizzle = ggml_cuda_q8_cache_swizzle(type_src0);
    ggml_backend_cuda_context::q8_cache_entry * qe = ggml_cuda_q8_cache_find(ctx, src1, type_src0, q8_bytes, ne10_padded);
    if (qe != nullptr && qc.aux_pinned_ptr != nullptr && qe->ptr == qc.aux_pinned_ptr) {
        qe = nullptr;
    }
    if (qe == nullptr) {
        qe = ggml_cuda_q8_cache_pick_slot(ctx, src1->data, ggml_cuda_tensor_span_bytes(src1), swizzle, q8_bytes, ne10_padded);
        if (qe == nullptr) {
            return nullptr;
        }
    }
    qe->last_use = ++qc.tick;
    if (qe->dev != ctx.device || qe->cap < q8_bytes) {
        if (qe->ptr != nullptr) {
            qc.retired.push_back(qe->ptr);
        }
        CUDA_CHECK(ggml_cuda_device_malloc((void **) &qe->ptr, q8_bytes, ctx.device));
        qe->cap = q8_bytes;
        qe->dev = ctx.device;
    }
    qe->src1        = src1;
    qe->data        = src1->data;
    qe->src_bytes   = ggml_cuda_tensor_span_bytes(src1);
    qe->epoch       = ctx.graph_epoch;
    qe->size        = q8_bytes;
    qe->ne10_padded = ne10_padded;
    qe->swizzle_iq4 = swizzle;
    return qe->ptr;
}

static thread_local const void * tl_q8_fresh_raw_data = nullptr;

void ggml_cuda_q8_cache_reset_fresh_raw() {
    tl_q8_fresh_raw_data = nullptr;
}

const void * ggml_cuda_q8_cache_fresh_raw_data() {
    return tl_q8_fresh_raw_data;
}

char * ggml_cuda_q8_cache_claim_raw(ggml_backend_cuda_context & ctx, const void * data, size_t src_bytes,
                                    ggml_type type_src0, size_t q8_bytes, int64_t ne10_padded) {
    if (data == nullptr || src_bytes == 0 || !ggml_cuda_q8_cacheable(ctx, q8_bytes)) {
        return nullptr;
    }
    ggml_cuda_q8_cache_invalidate_range(ctx, data, src_bytes);
    auto & qc = ctx.q8_cache;
    const bool swizzle = ggml_cuda_q8_cache_swizzle(type_src0);
    ggml_backend_cuda_context::q8_cache_entry * qe =
        ggml_cuda_q8_cache_pick_slot(ctx, data, src_bytes, swizzle, q8_bytes, ne10_padded);
    if (qe == nullptr) {
        return nullptr;
    }
    qe->last_use = ++qc.tick;
    if (qe->dev != ctx.device || qe->cap < q8_bytes) {
        if (qe->ptr != nullptr) {
            qc.retired.push_back(qe->ptr);
        }
        CUDA_CHECK(ggml_cuda_device_malloc((void **) &qe->ptr, q8_bytes, ctx.device));
        qe->cap = q8_bytes;
        qe->dev = ctx.device;
    }
    qe->src1        = nullptr;
    qe->data        = data;
    qe->src_bytes   = src_bytes;
    qe->epoch       = ctx.graph_epoch;
    qe->size        = q8_bytes;
    qe->ne10_padded = ne10_padded;
    qe->swizzle_iq4 = swizzle;
    tl_q8_fresh_raw_data = data;
    return qe->ptr;
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
struct moe_group_table_cache_slot {
    moe_group_table * ptr       = nullptr;
    const void *      ids_data  = nullptr;
    size_t            ids_bytes = 0;
    int               dev       = -1;
    int               stream_no = -1;
    uint64_t          epoch     = 0;
    int               n_used    = 0;
    int               n_tok     = 0;
};

static std::mutex g_moe_grp_cache_mu;
static std::atomic<int> g_moe_grp_cache_active_ctxs{0};
// Only a claim made by this synchronous fusion attempt can skip invalidation.
static thread_local uint64_t tl_moe_grp_claim_gen = 0;
static std::unordered_map<const ggml_backend_cuda_context *, std::vector<moe_group_table_cache_slot>> g_moe_grp_cache_by_ctx;

uint64_t ggml_cuda_moe_group_table_claim_gen() {
    return tl_moe_grp_claim_gen;
}

moe_group_table * ggml_cuda_moe_group_table_claim(
        ggml_backend_cuda_context & ctx, const void * ids_data, size_t ids_bytes, int n_used, int n_tok) {
    if (ids_data == nullptr || ids_bytes == 0 || ctx.curr_stream_no != 0 || n_used * n_tok > 64) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lk(g_moe_grp_cache_mu);
    auto ins = g_moe_grp_cache_by_ctx.emplace(&ctx, std::vector<moe_group_table_cache_slot>{});
    if (ins.second) {
        g_moe_grp_cache_active_ctxs.fetch_add(1, std::memory_order_relaxed);
    }
    auto & slots = ins.first->second;
    int pick = -1;
    for (int i = 0; i < (int) slots.size(); ++i) {
        if (slots[i].dev == ctx.device && slots[i].ids_data == ids_data) {
            pick = i;
            break;
        }
    }
    if (pick < 0) {
        for (int i = 0; i < (int) slots.size(); ++i) {
            if (slots[i].dev == ctx.device && slots[i].epoch != ctx.graph_epoch) {
                pick = i;
                break;
            }
        }
    }
    if (pick < 0) {
        int dev_count = 0;
        for (const auto & s : slots) {
            if (s.dev == ctx.device) {
                ++dev_count;
            }
        }
        if (dev_count >= 16) {
            return nullptr;
        }
        moe_group_table_cache_slot ns;
        CUDA_CHECK(ggml_cuda_device_malloc((void **) &ns.ptr, sizeof(moe_group_table), ctx.device));
        ns.dev = ctx.device;
        slots.push_back(ns);
        pick = (int) slots.size() - 1;
    }
    auto & s = slots[pick];
    s.ids_data  = ids_data;
    s.ids_bytes = ids_bytes;
    s.stream_no = ctx.curr_stream_no;
    s.epoch     = ctx.graph_epoch;
    s.n_used    = n_used;
    s.n_tok     = n_tok;
    ++tl_moe_grp_claim_gen;
    return s.ptr;
}

static const moe_group_table * ggml_cuda_moe_group_table_lookup(
        ggml_backend_cuda_context & ctx, const void * ids_data, int n_used, int n_tok, size_t ids_stride, bool invalidate) {
    if (ids_data == nullptr || ctx.curr_stream_no != 0 ||
            g_moe_grp_cache_active_ctxs.load(std::memory_order_relaxed) == 0) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lk(g_moe_grp_cache_mu);
    auto it = g_moe_grp_cache_by_ctx.find(&ctx);
    if (it == g_moe_grp_cache_by_ctx.end()) {
        return nullptr;
    }
    for (auto & s : it->second) {
        if (s.ptr != nullptr && s.dev == ctx.device && s.epoch == ctx.graph_epoch &&
                s.stream_no == ctx.curr_stream_no && s.ids_data == ids_data &&
                s.n_used == n_used && s.n_tok == n_tok && s.ids_bytes == ids_stride * n_tok * sizeof(int32_t)) {
            if (invalidate) {
                s.epoch = 0;
            }
            return s.ptr;
        }
    }
    return nullptr;
}

void ggml_cuda_moe_group_table_invalidate(
        ggml_backend_cuda_context & ctx, const void * data, size_t nbytes) {
    if (nbytes == 0 || g_moe_grp_cache_active_ctxs.load(std::memory_order_relaxed) == 0) {
        return;
    }
    const bool broad = (data == nullptr && nbytes == SIZE_MAX);
    if (!broad && data == nullptr) {
        return;
    }
    std::lock_guard<std::mutex> lk(g_moe_grp_cache_mu);
    auto it = g_moe_grp_cache_by_ctx.find(&ctx);
    if (it == g_moe_grp_cache_by_ctx.end()) {
        return;
    }
    const uintptr_t p0 = reinterpret_cast<uintptr_t>(data);
    const uintptr_t p1 = p0 + nbytes;
    for (auto & s : it->second) {
        if (s.dev == ctx.device && s.epoch == ctx.graph_epoch) {
            if (broad) {
                s.epoch = 0;
            } else if (s.ids_data != nullptr && s.ids_bytes > 0) {
                const uintptr_t ep0 = reinterpret_cast<uintptr_t>(s.ids_data);
                const uintptr_t ep1 = ep0 + s.ids_bytes;
                if (p0 < ep1 && ep0 < p1) {
                    s.epoch = 0;
                }
            }
        }
    }
}

void ggml_cuda_moe_group_table_release_ctx(const ggml_backend_cuda_context * ctx) {
    if (ctx == nullptr || g_moe_grp_cache_active_ctxs.load(std::memory_order_relaxed) == 0) {
        return;
    }
    std::vector<moe_group_table_cache_slot> to_free;
    {
        std::lock_guard<std::mutex> lk(g_moe_grp_cache_mu);
        auto it = g_moe_grp_cache_by_ctx.find(ctx);
        if (it == g_moe_grp_cache_by_ctx.end()) {
            return;
        }
        to_free = std::move(it->second);
        g_moe_grp_cache_by_ctx.erase(it);
        g_moe_grp_cache_active_ctxs.fetch_sub(1, std::memory_order_relaxed);
    }
    for (const auto & s : to_free) {
        if (s.ptr != nullptr) {
            ggml_cuda_set_device(s.dev);
            CUDA_CHECK(cudaFree(s.ptr));
        }
    }
}

// 1-warp kernel that sorts & groups <= 64 (tok, slot) MoE routing pairs by expert_id
// so multi-token verify (2 <= T <= 8) reads each unique active expert weight matrix ONCE.
static __global__ void moe_group_ids_kernel(
        const int32_t * ids_ptr,
        const int n_used, const int n_tok, const int stride_col_ids,
        moe_group_table * tbl) {
    const int lane = threadIdx.x;
    const int N = n_used * n_tok;

    __shared__ int32_t  s_exp[64];
    __shared__ uint16_t s_ts[64];

    ggml_cuda_pdl_sync();

    for (int idx = lane; idx < 64; idx += 32) {
        if (idx < N) {
            const int tok  = idx / n_used;
            const int slot = idx - tok * n_used;
            s_exp[idx] = ids_ptr[(int64_t) tok * stride_col_ids + slot];
            s_ts[idx]  = (uint16_t) ((tok << 8) | slot);
        } else {
            s_exp[idx] = INT32_MAX;
            s_ts[idx]  = 0xFFFFu;
        }
    }
    __syncwarp();

    for (int k = 2; k <= 64; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int mask = j - 1;
            const int i    = ((lane & ~mask) << 1) | (lane & mask);
            const int ixj  = i | j;
            const bool asc = (i & k) == 0;
            const int32_t  ei = s_exp[i];
            const int32_t  ej = s_exp[ixj];
            const uint16_t ti = s_ts[i];
            const uint16_t tj = s_ts[ixj];
            const bool do_swap = asc ? (ei > ej || (ei == ej && ti > tj))
                                     : (ei < ej || (ei == ej && ti < tj));
            if (do_swap) {
                s_exp[i] = ej; s_exp[ixj] = ei;
                s_ts[i]  = tj; s_ts[ixj]  = ti;
            }
            __syncwarp();
        }
    }

    // Warp-parallel group boundary detection (replaces serial lane==0 while loop).
    const bool is_valid = (lane < N);
    uint32_t head_lo = 0, head_hi = 0;
    {
        const int idx0 = lane;
        const bool v0  = idx0 < N;
        const bool h0  = v0 && (idx0 == 0 || s_exp[idx0] != s_exp[idx0 - 1]);
        head_lo = __ballot_sync(0xffffffffu, h0);

        const int idx1 = lane + 32;
        const bool v1  = idx1 < N;
        const bool h1  = v1 && (s_exp[idx1] != s_exp[idx1 - 1]);
        head_hi = __ballot_sync(0xffffffffu, h1);
    }
    const int n_lo = __popc(head_lo);
    const int n_hi = __popc(head_hi);
    for (int idx = lane; idx < N; idx += 32) {
        tbl->pair_tok[idx]  = (int32_t) (s_ts[idx] >> 8);
        tbl->pair_slot[idx] = (int32_t) (s_ts[idx] & 0xFF);
    }
    const uint64_t head_mask = uint64_t(head_lo) | (uint64_t(head_hi) << 32);
    const bool any_long = __any_sync(0xffffffffu,
        (lane + 8 < N && s_exp[lane] == s_exp[lane + 8]) ||
        (lane + 40 < N && s_exp[lane + 32] == s_exp[lane + 40]));
    if (!any_long) {
        if ((head_lo >> lane) & 1u) {
            const int g = __popc(head_lo & ((1u << lane) - 1u));
            tbl->expert_id[g] = s_exp[lane];
            tbl->group_off[g] = lane;
        }
        if ((head_hi >> lane) & 1u) {
            const int g = n_lo + __popc(head_hi & ((1u << lane) - 1u));
            tbl->expert_id[g] = s_exp[lane + 32];
            tbl->group_off[g] = lane + 32;
        }
        if (lane == 0) {
            const int ng = n_lo + n_hi;
            tbl->group_off[ng] = N;
            tbl->n_groups = ng;
        }
    } else if (lane == 0) {
        (void) head_mask;
        (void) is_valid;
        int ng = 0;
        int p  = 0;
        while (p < N) {
            const int32_t exp = s_exp[p];
            int q = p + 1;
            while (q < N && s_exp[q] == exp && (q - p) < 8) {
                ++q;
            }
            tbl->expert_id[ng] = exp;
            tbl->group_off[ng] = p;
            ++ng;
            p = q;
        }
        tbl->group_off[ng] = N;
        tbl->n_groups = ng;
    }
    ggml_cuda_pdl_lc();
}
#endif

void ggml_cuda_q8_cache_invalidate_range(ggml_backend_cuda_context & ctx, const void * data, size_t nbytes,
                                         const void * skip_raw_data) {
    if (data == nullptr || nbytes == 0) {
        return;
    }
    const char * p = static_cast<const char *>(data);
    for (auto & e : ctx.q8_cache.entries) {
        if (e.epoch == ctx.graph_epoch && e.data != nullptr && e.src_bytes > 0) {
            if (skip_raw_data != nullptr && e.src1 == nullptr && e.data == skip_raw_data) {
                continue;
            }
            const char * ep = static_cast<const char *>(e.data);
            const size_t en = e.src_bytes;
            if (p < ep + en && ep < p + nbytes) {
                e.epoch = 0;
            }
        }
    }
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 12080
enum nvfp4_moe_act {
    NVFP4_MOE_ACT_NONE   = 0,
    NVFP4_MOE_ACT_SITU   = 1,
    NVFP4_MOE_ACT_SWIGLU = 2,
};

static __device__ __forceinline__ void nvfp4_load_sub16(
        const block_nvfp4 & blk, int sub, bool cache_l2,
        uint8_t & d_raw, uint32_t & q0, uint32_t & q1) {
    const uint32_t * qp = reinterpret_cast<const uint32_t *>(blk.qs + sub * 8);
    if (cache_l2) {
        d_raw = __ldg(&blk.d[sub]);
        q0    = __ldg(qp + 0);
        q1    = __ldg(qp + 1);
    } else {
        d_raw = __ldcs(&blk.d[sub]);
        q0    = __ldcs(qp + 0);
        q1    = __ldcs(qp + 1);
    }
}

static __device__ __forceinline__ float nvfp4_fp8_scale_byte(uint8_t d_raw) {
#if defined(BLACKWELL_MMA_AVAILABLE)
    const uint32_t dbits = (uint32_t) d_raw * (d_raw != 0x7F && d_raw != 0xFF);
    return static_cast<float>(*reinterpret_cast<const __nv_fp8_e4m3 *>(&dbits));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    // Branchless exact E4M3FN -> FP32 (NaN 0x7F/0xFF -> 0.0f):
    // placing E4M3 bits at FP16 [13:7] yields exact_val * 2^-8 for all normals and subnormals.
    const uint32_t c_d  = ((d_raw & 0x7FU) == 0x7FU) ? 0U : (uint32_t) d_raw;
    const uint16_t raw  = (uint16_t) (((c_d & 0x80U) << 8) | ((c_d & 0x7FU) << 7));
    return __half2float(*reinterpret_cast<const __half *>(&raw)) * 256.0f;
#else
    GGML_UNUSED(d_raw);
    return 0.0f;
#endif
}

static __device__ __forceinline__ __half2 nvfp4_e2m1x2_raw_half2(uint32_t byte_val) {
    // Raw E2M1 bits placed at FP16 [11:9] represent exact_value * 2^-14 (including subnormal 0.5).
    const uint32_t s   = ((byte_val & 0x08U) << 12) | ((byte_val & 0x80U) << 24);
    const uint32_t em  = ((byte_val & 0x07U) <<  9) | ((byte_val & 0x70U) << 21);
    const uint32_t raw = s | em;
    return *reinterpret_cast<const __half2 *>(&raw);
}

static __device__ __forceinline__ __half2 nvfp4_fp8_scales_x128_half2(uint8_t d0_raw, uint8_t d1_raw) {
    // Branchless exact dual E4M3FN -> FP16x2(d * 128.0h) in a single HMUL2 (NaN 0x7F/0xFF -> 0.0h):
    // E4M3 placed at FP16 [13:7] represents exact_val * 2^-8; multiplying by 2^15 = 32768.0h (0x7800)
    // yields exact_val * 2^7 = exact_val * 128 (max 448 * 128 = 57344 <= 65504, min 2^-9 * 128 = 0.25).
    const uint32_t c0  = ((d0_raw & 0x7FU) == 0x7FU) ? 0U : (uint32_t) d0_raw;
    const uint32_t c1  = ((d1_raw & 0x7FU) == 0x7FU) ? 0U : (uint32_t) d1_raw;
    const uint32_t s   = ((c0 & 0x80U) << 8) | ((c1 & 0x80U) << 24);
    const uint32_t em  = ((c0 & 0x7FU) << 7) | ((c1 & 0x7FU) << 23);
    const uint32_t raw = s | em;
    constexpr uint32_t k32768 = 0x78007800U;
    return __hmul2(*reinterpret_cast<const __half2 *>(&raw),
                   *reinterpret_cast<const __half2 *>(&k32768));
}

#if defined(BLACKWELL_MMA_AVAILABLE)
static __device__ __forceinline__ float2 nvfp4_cvt_e2m1x2_f32(uint32_t byte) {
    return __half22float2(static_cast<__half2>(__nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t) (byte), __NV_E2M1)));
}
#endif

static __device__ __forceinline__ float nvfp4_dot_sub16_loaded(
        uint8_t d_raw, uint32_t q0, uint32_t q1,
        const float4 & x0, const float4 & x1, const float4 & x2, const float4 & x3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
#if defined(BLACKWELL_MMA_AVAILABLE)
    const float d = nvfp4_fp8_scale_byte(d_raw);

    const float2 f0 = nvfp4_cvt_e2m1x2_f32(q0      );
    const float2 f1 = nvfp4_cvt_e2m1x2_f32(q0 >>  8);
    const float2 f2 = nvfp4_cvt_e2m1x2_f32(q0 >> 16);
    const float2 f3 = nvfp4_cvt_e2m1x2_f32(q0 >> 24);
    const float2 f4 = nvfp4_cvt_e2m1x2_f32(q1      );
    const float2 f5 = nvfp4_cvt_e2m1x2_f32(q1 >>  8);
    const float2 f6 = nvfp4_cvt_e2m1x2_f32(q1 >> 16);
    const float2 f7 = nvfp4_cvt_e2m1x2_f32(q1 >> 24);
#else
    // Branchless exact E2M1 decode on Ampere/Ada/Hopper (zero constant-cache LUT loads):
    // nvfp4_e2m1x2_raw_half2 yields exact_val * 2^-14; restore exact 2^14 = 16384.0f via d.
    const float d = nvfp4_fp8_scale_byte(d_raw) * 16384.0f;

    const float2 f0 = __half22float2(nvfp4_e2m1x2_raw_half2(q0      ));
    const float2 f1 = __half22float2(nvfp4_e2m1x2_raw_half2(q0 >>  8));
    const float2 f2 = __half22float2(nvfp4_e2m1x2_raw_half2(q0 >> 16));
    const float2 f3 = __half22float2(nvfp4_e2m1x2_raw_half2(q0 >> 24));
    const float2 f4 = __half22float2(nvfp4_e2m1x2_raw_half2(q1      ));
    const float2 f5 = __half22float2(nvfp4_e2m1x2_raw_half2(q1 >>  8));
    const float2 f6 = __half22float2(nvfp4_e2m1x2_raw_half2(q1 >> 16));
    const float2 f7 = __half22float2(nvfp4_e2m1x2_raw_half2(q1 >> 24));
#endif

    float s0_a = f0.x * x0.x + f0.y * x2.x;
    float s1_a = f1.x * x0.y + f1.y * x2.y;
    s0_a = fmaf(f2.x, x0.z, s0_a); s1_a = fmaf(f2.y, x2.z, s1_a);
    s0_a = fmaf(f3.x, x0.w, s0_a); s1_a = fmaf(f3.y, x2.w, s1_a);
    s0_a = fmaf(f4.x, x1.x, s0_a); s1_a = fmaf(f4.y, x3.x, s1_a);
    s0_a = fmaf(f5.x, x1.y, s0_a); s1_a = fmaf(f5.y, x3.y, s1_a);
    s0_a = fmaf(f6.x, x1.z, s0_a); s1_a = fmaf(f6.y, x3.z, s1_a);
    s0_a = fmaf(f7.x, x1.w, s0_a); s1_a = fmaf(f7.y, x3.w, s1_a);
    return d * (s0_a + s1_a);
#else
    GGML_UNUSED_VARS(d_raw, q0, q1, x0, x1, x2, x3);
    return 0.0f;
#endif
}

template <bool FROM_SMEM>
static __device__ __forceinline__ float nvfp4_dot_sub16(
        const block_nvfp4 & blk, int sub,
        const float4 & x0, const float4 & x1, const float4 & x2, const float4 & x3,
        bool cache_l2 = false) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    uint8_t d_raw;
    uint32_t q0, q1;
    if constexpr (FROM_SMEM) {
        d_raw = blk.d[sub];
        const uint32_t * qp = reinterpret_cast<const uint32_t *>(blk.qs + sub * 8);
        q0 = qp[0];
        q1 = qp[1];
    } else {
        nvfp4_load_sub16(blk, sub, cache_l2, d_raw, q0, q1);
    }
    return nvfp4_dot_sub16_loaded(d_raw, q0, q1, x0, x1, x2, x3);
#else
    GGML_UNUSED_VARS(blk, sub, x0, x1, x2, x3, cache_l2);
    return 0.0f;
#endif
}

static __device__ __forceinline__ uint64_t nvfp4_l2_evict_first_policy() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint64_t pol = 0;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
#else
    return 0;
#endif
}

static __device__ __forceinline__ uint2 nvfp4_ld_stream_u64(const uint2 * p, uint64_t l2_pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint2 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v2.u32 {%0, %1}, [%2], %3;"
        : "=r"(v.x), "=r"(v.y) : "l"(p), "l"(l2_pol));
    return v;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    GGML_UNUSED(l2_pol);
    uint2 v;
    asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];"
        : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
#else
    GGML_UNUSED(l2_pol);
    return __ldcs(p);
#endif
}

static __device__ __forceinline__ uint4 nvfp4_ld_stream_u128(const uint4 * p, uint64_t l2_pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(l2_pol));
    return v;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    GGML_UNUSED(l2_pol);
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
#else
    GGML_UNUSED(l2_pol);
    return __ldcs(p);
#endif
}

struct nvfp4_2blk_raw {
    uint2 v0, v1, v2;
};

struct nvfp4_4blk_raw {
    uint4 v0, v1, v2;
};

// Coalesced 128-bit streaming load of 4 consecutive block_nvfp4 (144 bytes = 9 x uint4, 16B-aligned)
// across the 4 lanes gth=0..3 of each row group (3 v4.u32 loads instead of 6 v2.u32 loads, 0% overfetch
// on K=512 / K=2048 rows), with on-the-fly per-block warp-shuffle unpack via nvfp4_unpack_4blk_k<BLK>.
static __device__ __forceinline__ nvfp4_4blk_raw nvfp4_load_4blk(const block_nvfp4 * b, int gth, uint64_t l2_pol) {
    const uint4 * p4 = reinterpret_cast<const uint4 *>(b);
    nvfp4_4blk_raw r;
    r.v0 = nvfp4_ld_stream_u128(p4 + gth, l2_pol);
    r.v1 = nvfp4_ld_stream_u128(p4 + 4 + gth, l2_pol);
    r.v2 = (gth == 0) ? nvfp4_ld_stream_u128(p4 + 8, l2_pol) : make_uint4(0U, 0U, 0U, 0U);
    return r;
}

template <int BLK>
static __device__ __forceinline__ void nvfp4_unpack_4blk_k(
        const nvfp4_4blk_raw & r, int gth,
        uint8_t & d, uint32_t & q0, uint32_t & q1) {
    const uint32_t quad_mask = 0xFU << ((threadIdx.x & 31) & ~3);
    if constexpr (BLK == 0) {
        const uint32_t d_all = __shfl_sync(quad_mask, r.v0.x, 0, 4);
        d = (uint8_t) ((d_all >> (8 * gth)) & 0xFFU);
        const uint32_t a0 = __shfl_sync(quad_mask, r.v0.y, gth >> 1, 4);
        const uint32_t a1 = __shfl_sync(quad_mask, r.v0.w, gth >> 1, 4);
        const uint32_t b0 = __shfl_sync(quad_mask, r.v0.z, gth >> 1, 4);
        const uint32_t b1 = __shfl_sync(quad_mask, r.v0.x, (gth >> 1) + 1, 4);
        q0 = (gth & 1) ? a1 : a0;
        q1 = (gth & 1) ? b1 : b0;
    } else if constexpr (BLK == 1) {
        const uint32_t d_all = __shfl_sync(quad_mask, r.v0.y, 2, 4);
        d = (uint8_t) ((d_all >> (8 * gth)) & 0xFFU);
        const int s_odd = (2 + ((gth + 1) >> 1)) & 3;
        const uint32_t a0 = __shfl_sync(quad_mask, r.v0.z, 2 + (gth >> 1), 4);
        const uint32_t a1 = __shfl_sync(quad_mask, (gth == 0) ? r.v1.x : r.v0.x, s_odd, 4);
        const uint32_t b0 = __shfl_sync(quad_mask, r.v0.w, 2 + (gth >> 1), 4);
        const uint32_t b1 = __shfl_sync(quad_mask, (gth == 0) ? r.v1.y : r.v0.y, s_odd, 4);
        q0 = (gth & 1) ? a1 : a0;
        q1 = (gth & 1) ? b1 : b0;
    } else if constexpr (BLK == 2) {
        const uint32_t d_all = __shfl_sync(quad_mask, r.v1.z, 0, 4);
        d = (uint8_t) ((d_all >> (8 * gth)) & 0xFFU);
        const uint32_t a0 = __shfl_sync(quad_mask, r.v1.w, gth >> 1, 4);
        const uint32_t a1 = __shfl_sync(quad_mask, r.v1.y, (gth >> 1) + 1, 4);
        const uint32_t b0 = __shfl_sync(quad_mask, r.v1.x, (gth >> 1) + 1, 4);
        const uint32_t b1 = __shfl_sync(quad_mask, r.v1.z, (gth >> 1) + 1, 4);
        q0 = (gth & 1) ? a1 : a0;
        q1 = (gth & 1) ? b1 : b0;
    } else {
        const uint32_t d_all = __shfl_sync(quad_mask, r.v1.w, 2, 4);
        d = (uint8_t) ((d_all >> (8 * gth)) & 0xFFU);
        const int s_lane = (gth < 2) ? 3 : 0;
        const uint32_t a0 = __shfl_sync(quad_mask, (gth == 0) ? r.v2.x : r.v1.x, s_lane, 4);
        const uint32_t a1 = __shfl_sync(quad_mask, (gth == 0) ? r.v2.z : r.v1.z, s_lane, 4);
        const uint32_t b0 = __shfl_sync(quad_mask, (gth == 0) ? r.v2.y : r.v1.y, s_lane, 4);
        const uint32_t b1 = __shfl_sync(quad_mask, (gth == 0) ? r.v2.w : r.v1.w, s_lane, 4);
        q0 = (gth & 1) ? a1 : a0;
        q1 = (gth & 1) ? b1 : b0;
    }
}

// Coalesced 64-bit streaming load of 2 consecutive block_nvfp4 (72 bytes = 9 x uint2, 8B-aligned)
// across the 4 lanes gth=0..3 of each row group, followed by warp-local redistribution into
// per-subblock (d, q0, q1) pairs for both blocks.
static __device__ __forceinline__ nvfp4_2blk_raw nvfp4_load_2blk(const block_nvfp4 * b, int gth, uint64_t l2_pol) {
    const uint2 * p2 = reinterpret_cast<const uint2 *>(b);
    nvfp4_2blk_raw r;
    r.v0 = nvfp4_ld_stream_u64(p2 + gth, l2_pol);
    r.v1 = nvfp4_ld_stream_u64(p2 + 4 + gth, l2_pol);
    r.v2 = (gth == 0) ? nvfp4_ld_stream_u64(p2 + 8, l2_pol) : make_uint2(0U, 0U);
    return r;
}

static __device__ __forceinline__ void nvfp4_unpack_2blk(
        const nvfp4_2blk_raw & r, int gth,
        uint8_t & d0, uint32_t & q00, uint32_t & q01,
        uint8_t & d1, uint32_t & q10, uint32_t & q11) {
    const uint32_t quad_mask = 0xFU << ((threadIdx.x & 31) & ~3);
    const int next_g = (gth + 1) & 3;
    const uint32_t d0_all = __shfl_sync(quad_mask, r.v0.x, 0, 4);
    const uint32_t d1_all = __shfl_sync(quad_mask, r.v1.y, 0, 4);
    d0  = (uint8_t) ((d0_all >> (8 * gth)) & 0xFFU);
    d1  = (uint8_t) ((d1_all >> (8 * gth)) & 0xFFU);
    q00 = r.v0.y;
    q01 = __shfl_sync(quad_mask, (gth == 0) ? r.v1.x : r.v0.x, next_g, 4);
    q10 = __shfl_sync(quad_mask, (gth == 0) ? r.v2.x : r.v1.x, next_g, 4);
    q11 = __shfl_sync(quad_mask, (gth == 0) ? r.v2.y : r.v1.y, next_g, 4);
}

// Direct F32 x NVFP4 MoE GEMV (hardware cvt.rn.f16x2.e2m1x2 on sm_120, branchless FP16 shift on sm_80+):
// eliminates quantize_q8_1, shared-memory reduction, and idle warps on NVFP4 MoE experts.
template <int SUBWARP, nvfp4_moe_act ACT>
static __global__ void nvfp4_moe_gemv_f32(
        const void * vx_ptr, const void * vgate_ptr, const float * x_ptr,
        const int32_t * ids_ptr, const float * x_scale_ptr, const float * gate_scale_ptr,
        float * dst_ptr,
        const int ncols_x, const int nrows_x, const int nchannels_y,
        const int stride_row_x, const int stride_channel_x,
        const int stride_channel_y, const int stride_channel_dst,
        const int stride_col_ids, const int stride_col_y, const int stride_col_dst,
        const float s0, const float b0, const float s1, const float b1,
        const float s2, const float b2, const float s3, const float b3,
        const bool weights_static) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    constexpr bool has_gate = (ACT != NVFP4_MOE_ACT_NONE);
    constexpr int ROWS_PER_BLOCK = 128 / SUBWARP;
    const int tid  = threadIdx.x;
    const int row  = blockIdx.x * ROWS_PER_BLOCK + tid / SUBWARP;
    const int lane = tid % SUBWARP;
    const int ch   = blockIdx.y;
    const int col  = blockIdx.z;

    ggml_cuda_pdl_sync();
    ggml_cuda_pdl_lc();

    if (row >= nrows_x) {
        return;
    }
    const int32_t expert = ids_ptr[(int64_t) col * stride_col_ids + ch];
    if (expert < 0) {
        if (lane == 0) {
            float res = 0.0f;
            if constexpr (ACT == NVFP4_MOE_ACT_SITU) {
                const float act = s1 * tanhf(b0) + b1;
                const float sig = 0.5f;
                const float lin = s3 * tanhf(b2) + b3;
                res = __fmul_rn(__fmul_rn(act, sig), lin);
            }
            dst_ptr[(int64_t) col * stride_col_dst + (int64_t) ch * stride_channel_dst + row] = res;
        }
        return;
    }

    const int ch_y = (nchannels_y == 1) ? 0 : (ch % nchannels_y);
    const float * x = x_ptr + (int64_t) col * stride_col_y + (int64_t) ch_y * stride_channel_y;

    const int64_t row_blk_off = (int64_t) expert * stride_channel_x + (int64_t) row * stride_row_x;
    const block_nvfp4 * w_up   = (const block_nvfp4 *) vx_ptr + row_blk_off;
    const block_nvfp4 * w_gate = has_gate ? ((const block_nvfp4 *) vgate_ptr + row_blk_off) : nullptr;

    const int n_sub = ncols_x / QK_NVFP4_SUB;
    const bool cache_w = (gridDim.z > 1) && weights_static;
    float acc_up   = 0.0f;
    float acc_gate = 0.0f;

#if !defined(BLACKWELL_MMA_AVAILABLE)
    // Coalesced 128-bit (4-block, 144B) and 64-bit (2-block, 72B) streaming load paths for Ampere/Ada/Hopper.
    if constexpr ((SUBWARP & 3) == 0) {
        if ((ncols_x & 255) == 0 && !cache_w &&
                ((uintptr_t) vx_ptr & 15) == 0 && (!has_gate || ((uintptr_t) vgate_ptr & 15) == 0) &&
                (stride_row_x & 3) == 0 && (stride_channel_x & 3) == 0) {
            const int n_4blks = ncols_x >> 8;
            const int n_quads = SUBWARP >> 2;
            const int quad    = lane >> 2;
            const int gth     = lane & 3;
            for (int q4 = quad; q4 < n_4blks; q4 += n_quads) {
                const int kb = q4 << 2;
                const nvfp4_4blk_raw r_up = nvfp4_load_4blk(w_up + kb, gth, 0ULL);
                nvfp4_4blk_raw r_gt;
                if constexpr (has_gate) {
                    r_gt = nvfp4_load_4blk(w_gate + kb, gth, 0ULL);
                }
                auto step_blk = [&](auto blk_tag) {
                    constexpr int B = decltype(blk_tag)::value;
                    uint8_t d; uint32_t q0, q1;
                    nvfp4_unpack_4blk_k<B>(r_up, gth, d, q0, q1);
                    const float4 * xp = reinterpret_cast<const float4 *>(x + (kb + B) * 64 + gth * 16);
                    const float4 a0 = xp[0], a1 = xp[1], a2 = xp[2], a3 = xp[3];
                    acc_up += nvfp4_dot_sub16_loaded(d, q0, q1, a0, a1, a2, a3);
                    if constexpr (has_gate) {
                        uint8_t gd; uint32_t gq0, gq1;
                        nvfp4_unpack_4blk_k<B>(r_gt, gth, gd, gq0, gq1);
                        acc_gate += nvfp4_dot_sub16_loaded(gd, gq0, gq1, a0, a1, a2, a3);
                    }
                };
                step_blk(std::integral_constant<int, 0>{});
                step_blk(std::integral_constant<int, 1>{});
                step_blk(std::integral_constant<int, 2>{});
                step_blk(std::integral_constant<int, 3>{});
            }
            goto nvfp4_moe_gemv_reduce;
        }
        if ((ncols_x & 127) == 0 && !cache_w &&
                ((uintptr_t) vx_ptr & 7) == 0 && (!has_gate || ((uintptr_t) vgate_ptr & 7) == 0) &&
                (stride_row_x & 1) == 0 && (stride_channel_x & 1) == 0) {
            const int n_pairs = ncols_x >> 7;
            const int n_quads = SUBWARP >> 2;
            const int quad    = lane >> 2;
            const int gth     = lane & 3;
            for (int pair = quad; pair < n_pairs; pair += n_quads) {
                const int kb = pair << 1;
                const nvfp4_2blk_raw r_up = nvfp4_load_2blk(w_up + kb, gth, 0ULL);
                nvfp4_2blk_raw r_gt;
                if constexpr (has_gate) {
                    r_gt = nvfp4_load_2blk(w_gate + kb, gth, 0ULL);
                }
                uint8_t d0, d1;
                uint32_t q00, q01, q10, q11;
                nvfp4_unpack_2blk(r_up, gth, d0, q00, q01, d1, q10, q11);
                const float4 * xp0 = reinterpret_cast<const float4 *>(x + kb * 64 + gth * 16);
                const float4 a0 = xp0[0], a1 = xp0[1], a2 = xp0[2], a3 = xp0[3];
                acc_up += nvfp4_dot_sub16_loaded(d0, q00, q01, a0, a1, a2, a3);
                const float4 * xp1 = reinterpret_cast<const float4 *>(x + (kb + 1) * 64 + gth * 16);
                const float4 b0 = xp1[0], b1 = xp1[1], b2 = xp1[2], b3 = xp1[3];
                acc_up += nvfp4_dot_sub16_loaded(d1, q10, q11, b0, b1, b2, b3);
                if constexpr (has_gate) {
                    uint8_t gd0, gd1;
                    uint32_t gq00, gq01, gq10, gq11;
                    nvfp4_unpack_2blk(r_gt, gth, gd0, gq00, gq01, gd1, gq10, gq11);
                    acc_gate += nvfp4_dot_sub16_loaded(gd0, gq00, gq01, a0, a1, a2, a3);
                    acc_gate += nvfp4_dot_sub16_loaded(gd1, gq10, gq11, b0, b1, b2, b3);
                }
            }
            goto nvfp4_moe_gemv_reduce;
        }
    }
#endif
#pragma unroll 4
    for (int isb = lane; isb < n_sub; isb += SUBWARP) {
        const int kb  = isb >> 2;
        const int sub = isb & 3;
        const float4 * xp = reinterpret_cast<const float4 *>(x + isb * 16);
        const float4 x0 = xp[0];
        const float4 x1 = xp[1];
        const float4 x2 = xp[2];
        const float4 x3 = xp[3];

        acc_up += nvfp4_dot_sub16<false>(w_up[kb], sub, x0, x1, x2, x3, cache_w);
        if constexpr (has_gate) {
            acc_gate += nvfp4_dot_sub16<false>(w_gate[kb], sub, x0, x1, x2, x3, cache_w);
        }
    }
nvfp4_moe_gemv_reduce:

#pragma unroll
    for (int off = SUBWARP / 2; off >= 1; off >>= 1) {
        acc_up += __shfl_xor_sync(0xffffffffu, acc_up, off, SUBWARP);
        if constexpr (has_gate) {
            acc_gate += __shfl_xor_sync(0xffffffffu, acc_gate, off, SUBWARP);
        }
    }

    if (lane == 0) {
        float res = acc_up;
        if (x_scale_ptr) {
            res *= x_scale_ptr[expert];
        }
        if constexpr (ACT == NVFP4_MOE_ACT_SITU) {
            float g = acc_gate;
            if (gate_scale_ptr) {
                g *= gate_scale_ptr[expert];
            }
            const float act = s1 * tanhf(s0 * g + b0) + b1;
            const float sig = 1.0f / (1.0f + expf(-g));
            const float lin = s3 * tanhf(s2 * res + b2) + b3;
            res = __fmul_rn(__fmul_rn(act, sig), lin);
        } else if constexpr (ACT == NVFP4_MOE_ACT_SWIGLU) {
            float g = acc_gate;
            if (gate_scale_ptr) {
                g *= gate_scale_ptr[expert];
            }
            res *= ggml_cuda_op_silu_single(g);
        }
        dst_ptr[(int64_t) col * stride_col_dst + (int64_t) ch * stride_channel_dst + row] = res;
    }
#else
    GGML_UNUSED_VARS(vx_ptr, vgate_ptr, x_ptr, ids_ptr, x_scale_ptr, gate_scale_ptr, dst_ptr,
        ncols_x, nrows_x, nchannels_y, stride_row_x, stride_channel_x, stride_channel_y, stride_channel_dst,
        stride_col_ids, stride_col_y, stride_col_dst,
        s0, b0, s1, b1, s2, b2, s3, b3, weights_static);
    NO_DEVICE_CODE;
#endif
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 12080
#if defined(BLACKWELL_MMA_AVAILABLE) && CUDART_VERSION >= 13020 && (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__))
#define GGML_NVFP4_MMA_USE_BLACKWELL_BF16 1
#else
#define GGML_NVFP4_MMA_USE_BLACKWELL_BF16 0
#endif

static __device__ __forceinline__ float nvfp4_mma_restore_scale() {
#if GGML_NVFP4_MMA_USE_BLACKWELL_BF16
    return 1.0f;
#else
    return 128.0f;
#endif
}

static __device__ __forceinline__ void nvfp4_store_interleaved_16b(float * dst_p, int64_t idx, float v) {
#if GGML_NVFP4_MMA_USE_BLACKWELL_BF16
    reinterpret_cast<nv_bfloat16 *>(dst_p)[idx] = __float2bfloat16_rn(v);
#else
    reinterpret_cast<__half *>(dst_p)[idx] = __float2half_rn(v);
#endif
}

// Zero-shuffle coalesced 64-element block_nvfp4 -> m16n8k16 MMA accumulator (BF16 on Blackwell, Direct-FP16 on Ampere+).
// Lane gth=0..3 owns sub-block gth (d[gth], qs[gth*8..gth*8+7]) and X[gth*16..gth*16+15],
// exploiting dot-product commutativity for zero warp shuffles, 1 FP8 scale decode/block/row,
// and 128-bit float4 X loads. FP8 E4M3 (3b mant) x FP4 E2M1 (1b mant) <= BF16/FP16 is bit-exact.
static __device__ __forceinline__ void nvfp4_pack_x_blk64(
        const float4 & x0, const float4 & x1, const float4 & x2, const float4 & x3,
        uint32_t xb[4][2]) {
    // Pair (x[i], x[i+8]) directly to match nibble unpack order, eliminating all 16 permutes per 64-element block.
#if GGML_NVFP4_MMA_USE_BLACKWELL_BF16
    const nv_bfloat162 h00 = __floats2bfloat162_rn(x0.x, x2.x);
    const nv_bfloat162 h01 = __floats2bfloat162_rn(x0.y, x2.y);
    const nv_bfloat162 h10 = __floats2bfloat162_rn(x0.z, x2.z);
    const nv_bfloat162 h11 = __floats2bfloat162_rn(x0.w, x2.w);
    const nv_bfloat162 h20 = __floats2bfloat162_rn(x1.x, x3.x);
    const nv_bfloat162 h21 = __floats2bfloat162_rn(x1.y, x3.y);
    const nv_bfloat162 h30 = __floats2bfloat162_rn(x1.z, x3.z);
    const nv_bfloat162 h31 = __floats2bfloat162_rn(x1.w, x3.w);
#else
    const __half2 h00 = __floats2half2_rn(x0.x, x2.x);
    const __half2 h01 = __floats2half2_rn(x0.y, x2.y);
    const __half2 h10 = __floats2half2_rn(x0.z, x2.z);
    const __half2 h11 = __floats2half2_rn(x0.w, x2.w);
    const __half2 h20 = __floats2half2_rn(x1.x, x3.x);
    const __half2 h21 = __floats2half2_rn(x1.y, x3.y);
    const __half2 h30 = __floats2half2_rn(x1.z, x3.z);
    const __half2 h31 = __floats2half2_rn(x1.w, x3.w);
#endif
    xb[0][0] = *reinterpret_cast<const uint32_t *>(&h00); xb[0][1] = *reinterpret_cast<const uint32_t *>(&h01);
    xb[1][0] = *reinterpret_cast<const uint32_t *>(&h10); xb[1][1] = *reinterpret_cast<const uint32_t *>(&h11);
    xb[2][0] = *reinterpret_cast<const uint32_t *>(&h20); xb[2][1] = *reinterpret_cast<const uint32_t *>(&h21);
    xb[3][0] = *reinterpret_cast<const uint32_t *>(&h30); xb[3][1] = *reinterpret_cast<const uint32_t *>(&h31);
}

static __device__ __forceinline__ int32_t nvfp4_ld_settled_i32(const int32_t * p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    int32_t v;
    asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
#else
    return __ldcg(p);
#endif
}

static __device__ __forceinline__ void nvfp4_mma_blk64(
        uint8_t d0_raw, uint32_t r0_q0, uint32_t r0_q1,
        uint8_t d1_raw, uint32_t r1_q0, uint32_t r1_q1,
        const uint32_t xb[4][2],
        float & c0, float & c1, float & c2, float & c3) {
#if GGML_NVFP4_MMA_USE_BLACKWELL_BF16
    const uint8_t c0_d = ((d0_raw & 0x7FU) == 0x7FU) ? 0U : d0_raw;
    const uint8_t c1_d = ((d1_raw & 0x7FU) == 0x7FU) ? 0U : d1_raw;
    const uint16_t d01 = (uint16_t) c0_d | ((uint16_t) c1_d << 8);
    uint32_t s2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(s2) : "h"(d01));
    const float2 sf = __half22float2(*reinterpret_cast<const __half2 *>(&s2));
    const nv_bfloat162 s0 = __float2bfloat162_rn(sf.x);
    const nv_bfloat162 s1 = __float2bfloat162_rn(sf.y);
    auto unpack_word = [&](uint32_t w, const nv_bfloat162 sc, uint32_t & lo0, uint32_t & hi0, uint32_t & lo1, uint32_t & hi1) {
        uint32_t b0, b1, b2, b3;
        asm("{\n"
            ".reg .b8 x0, x1, x2, x3;\n"
            "mov.b32 {x0, x1, x2, x3}, %4;\n"
            "cvt.rn.bf16x2.e2m1x2 %0, x0;\n"
            "cvt.rn.bf16x2.e2m1x2 %1, x1;\n"
            "cvt.rn.bf16x2.e2m1x2 %2, x2;\n"
            "cvt.rn.bf16x2.e2m1x2 %3, x3;\n"
            "}"
            : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3)
            : "r"(w));
        const nv_bfloat162 h0 = __hmul2(*reinterpret_cast<const nv_bfloat162 *>(&b0), sc);
        const nv_bfloat162 h1 = __hmul2(*reinterpret_cast<const nv_bfloat162 *>(&b1), sc);
        const nv_bfloat162 h2 = __hmul2(*reinterpret_cast<const nv_bfloat162 *>(&b2), sc);
        const nv_bfloat162 h3 = __hmul2(*reinterpret_cast<const nv_bfloat162 *>(&b3), sc);
        lo0 = *reinterpret_cast<const uint32_t *>(&h0);
        hi0 = *reinterpret_cast<const uint32_t *>(&h1);
        lo1 = *reinterpret_cast<const uint32_t *>(&h2);
        hi1 = *reinterpret_cast<const uint32_t *>(&h3);
    };
    auto mma2 = [&](uint32_t r0_w, uint32_t r1_w, int idx0, int idx1) {
        uint32_t a0_0, a2_0, a0_1, a2_1;
        uint32_t a1_0, a3_0, a1_1, a3_1;
        unpack_word(r0_w, s0, a0_0, a2_0, a0_1, a2_1);
        unpack_word(r1_w, s1, a1_0, a3_0, a1_1, a3_1);
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
            : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
            : "r"(a0_0), "r"(a1_0), "r"(a2_0), "r"(a3_0), "r"(xb[idx0][0]), "r"(xb[idx0][1]));
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
            : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
            : "r"(a0_1), "r"(a1_1), "r"(a2_1), "r"(a3_1), "r"(xb[idx1][0]), "r"(xb[idx1][1]));
    };
    mma2(r0_q0, r1_q0, 0, 1);
    mma2(r0_q1, r1_q1, 2, 3);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    // Branchless Direct-FP16 m16n8k16 MMA with 2^7 scale hoisting (bit-exact E2M1 x E4M3, 0 LUT loads).
    // Epilogue restores exact 2^7 = 128.0f via nvfp4_mma_restore_scale().
    const __half2 s01 = nvfp4_fp8_scales_x128_half2(d0_raw, d1_raw);
    const __half2 s0  = __low2half2(s01);
    const __half2 s1  = __high2half2(s01);
    auto step = [&](uint32_t q0_16, uint32_t q1_16, uint32_t b0, uint32_t b1) {
        const __half2 ha0 = __hmul2(nvfp4_e2m1x2_raw_half2(q0_16     ), s0);
        const __half2 ha2 = __hmul2(nvfp4_e2m1x2_raw_half2(q0_16 >> 8), s0);
        const __half2 ha1 = __hmul2(nvfp4_e2m1x2_raw_half2(q1_16     ), s1);
        const __half2 ha3 = __hmul2(nvfp4_e2m1x2_raw_half2(q1_16 >> 8), s1);
        const uint32_t a0 = *reinterpret_cast<const uint32_t *>(&ha0);
        const uint32_t a1 = *reinterpret_cast<const uint32_t *>(&ha1);
        const uint32_t a2 = *reinterpret_cast<const uint32_t *>(&ha2);
        const uint32_t a3 = *reinterpret_cast<const uint32_t *>(&ha3);
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
            : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    };
    step(r0_q0 & 0xFFFFU, r1_q0 & 0xFFFFU, xb[0][0], xb[0][1]);
    step(r0_q0 >> 16,     r1_q0 >> 16,     xb[1][0], xb[1][1]);
    step(r0_q1 & 0xFFFFU, r1_q1 & 0xFFFFU, xb[2][0], xb[2][1]);
    step(r0_q1 >> 16,     r1_q1 >> 16,     xb[3][0], xb[3][1]);
#else
    GGML_UNUSED_VARS(d0_raw, r0_q0, r0_q1, d1_raw, r1_q0, r1_q1, xb, c0, c1, c2, c3);
#endif
}

// High-occupancy deduplicated multi-token (2 <= T <= 8) Tensor-Core NVFP4 MoE gate_up / up kernel:
// Launches 1 CTA per (row_tile, routing_slot) and deduplicates via a 3-instruction warp ballot
// (zero serial dedup loop, zero s_uexp SMEM, >1128 CTAs so PDL overlaps down only on the tail wave).
// For gated activations (SwiGLU/SITU), packs 8 rows of up into MMA rows 0..7 and the matching 8 rows
// of gate into MMA rows 8..15 so ONE single m16n8k16 MMA computes both up and gate simultaneously.
// Streams 2 consecutive block_nvfp4 (72B) with coalesced 64-bit L1::no_allocate.L2::256B loads
// and double-buffers both weights and packed BF16 activations across the strided K-loop.
template <nvfp4_moe_act ACT, bool OUT_BF16_INT = false>
static __global__ __launch_bounds__(4 * 32, 6) void nvfp4_moe_gate_up_t8_mma(
        const void * vx_ptr, const void * vgate_ptr, const float * x_ptr,
        const int32_t * ids_ptr, const float * x_scale_ptr, const float * gate_scale_ptr,
        float * dst_ptr,
        const int ncols_x, const int nrows_x, const int n_experts,
        const int n_expert_used, const int n_tokens,
        const int64_t stride_row_x, const int64_t stride_channel_x,
        const int64_t stride_col_y, const int64_t stride_channel_dst,
        const int64_t stride_col_ids, const int64_t stride_col_dst,
        const float s0, const float b0, const float s1, const float b1,
        const float s2, const float b2, const float s3, const float b3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    constexpr bool has_gate = (ACT != NVFP4_MOE_ACT_NONE);
    constexpr int  NWARPS   = 4;
    constexpr int  ROWS_CTA = has_gate ? 8 : 16;

    const void * GGML_CUDA_RESTRICT vx_p          = vx_ptr;
    const void * GGML_CUDA_RESTRICT vgate_p       = vgate_ptr;
    const float * GGML_CUDA_RESTRICT x_scale_p    = x_scale_ptr;
    const float * GGML_CUDA_RESTRICT gate_scale_p = gate_scale_ptr;
    float * GGML_CUDA_RESTRICT dst_p              = dst_ptr;

    const int lane   = threadIdx.x; // 0..31
    const int warp   = threadIdx.y; // 0..3
    const int gid    = lane >> 2;   // 0..7
    const int gth    = lane & 3;    // 0..3
    const int slot   = (int) blockIdx.y;
    const int m0     = (int) blockIdx.x * ROWS_CTA;
    const int row0   = m0 + gid;
    const int row1   = has_gate ? row0 : (m0 + gid + 8);
    const bool has_r0 = row0 < nrows_x;
    const bool has_r1 = has_gate ? has_r0 : (row1 < nrows_x);
    const int nslots  = n_tokens * n_expert_used;
    const uint32_t slot_bits = (1U << n_expert_used) - 1U;

    ggml_cuda_pdl_sync();
    ggml_cuda_pdl_lc();

    const int s_lo = lane;
    const int s_hi = lane + 32;
    int e_lo = -1, e_hi = -1;
    if (s_lo < nslots) {
        const int tok = s_lo / n_expert_used;
        const int sl  = s_lo - tok * n_expert_used;
        e_lo = ids_ptr[(int64_t) tok * stride_col_ids + sl];
    }
    if (s_hi < nslots) {
        const int tok = s_hi / n_expert_used;
        const int sl  = s_hi - tok * n_expert_used;
        e_hi = ids_ptr[(int64_t) tok * stride_col_ids + sl];
    }
    const int expert    = __shfl_sync(0xffffffffU, (slot < 32) ? e_lo : e_hi, slot & 31);
    const uint32_t m_lo = __ballot_sync(0xffffffffU, s_lo < nslots && e_lo == expert);
    const uint32_t m_hi = __ballot_sync(0xffffffffU, s_hi < nslots && e_hi == expert);
    const uint64_t mask = uint64_t(m_lo) | (uint64_t(m_hi) << 32);
    if (__ffsll((long long) mask) - 1 != slot) {
        return;
    }

    __shared__ float s_part[NWARPS][4][32];

    const bool valid_exp = (expert >= 0 && expert < n_experts);
    const int  n_pairs   = ncols_x / (2 * QK_NVFP4);
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;

#if !defined(BLACKWELL_MMA_AVAILABLE)
    const bool use_4blk = (ncols_x & 255) == 0 &&
        ((uintptr_t) vx_p & 15) == 0 && (!has_gate || ((uintptr_t) vgate_p & 15) == 0) &&
        (stride_row_x & 3) == 0 && (stride_channel_x & 3) == 0;
#else
    constexpr bool use_4blk = false;
#endif

    if (use_4blk) {
        const int n_4blks = ncols_x / (4 * QK_NVFP4);
        if (valid_exp && warp < n_4blks) {
            const block_nvfp4 * w0_exp = (const block_nvfp4 *) vx_p + (int64_t) expert * stride_channel_x;
            const block_nvfp4 * w1_exp = has_gate
                ? ((const block_nvfp4 *) vgate_p + (int64_t) expert * stride_channel_x) : w0_exp;
            const block_nvfp4 * b0_base = has_r0 ? (w0_exp + (int64_t) row0 * stride_row_x) : nullptr;
            const block_nvfp4 * b1_base = has_r1 ? (w1_exp + (int64_t) row1 * stride_row_x) : nullptr;

            const uint32_t tm_gid = (gid < n_tokens) ? (uint32_t(mask >> (gid * n_expert_used)) & slot_bits) : 0U;
            const bool tok_active = (tm_gid != 0U);
            const float * x_tok   = tok_active ? (x_ptr + (int64_t) gid * stride_col_y) : nullptr;

            struct nvfp4_gu_w4_frag {
                nvfp4_4blk_raw r0, r1;
            };
            const uint64_t w_l2_pol = nvfp4_l2_evict_first_policy();
            auto load_w_quad = [&](int q4, nvfp4_gu_w4_frag & f) {
                const int kb = q4 * 4;
                if (has_r0) {
                    f.r0 = nvfp4_load_4blk(b0_base + kb, gth, w_l2_pol);
                } else {
                    f.r0.v0 = f.r0.v1 = f.r0.v2 = make_uint4(0U, 0U, 0U, 0U);
                }
                if (has_r1) {
                    f.r1 = nvfp4_load_4blk(b1_base + kb, gth, w_l2_pol);
                } else {
                    f.r1.v0 = f.r1.v1 = f.r1.v2 = make_uint4(0U, 0U, 0U, 0U);
                }
            };

            nvfp4_gu_w4_frag nxt;
            load_w_quad(warp, nxt);
            for (int q4 = warp; q4 < n_4blks; q4 += NWARPS) {
                const nvfp4_gu_w4_frag cur = nxt;
                if (q4 + NWARPS < n_4blks) {
                    load_w_quad(q4 + NWARPS, nxt);
                }
                const int kb = q4 * 4;
                auto step_blk = [&](auto blk_tag) {
                    constexpr int B = decltype(blk_tag)::value;
                    uint8_t r0_d, r1_d;
                    uint32_t r0_q0, r0_q1, r1_q0, r1_q1;
                    nvfp4_unpack_4blk_k<B>(cur.r0, gth, r0_d, r0_q0, r0_q1);
                    nvfp4_unpack_4blk_k<B>(cur.r1, gth, r1_d, r1_q0, r1_q1);
                    uint32_t xb[4][2] = {};
                    if (tok_active) {
                        const float4 * xp = reinterpret_cast<const float4 *>(x_tok + (kb + B) * 64 + gth * 16);
                        nvfp4_pack_x_blk64(xp[0], xp[1], xp[2], xp[3], xb);
                    }
                    nvfp4_mma_blk64(r0_d, r0_q0, r0_q1, r1_d, r1_q0, r1_q1, xb, c0, c1, c2, c3);
                };
                step_blk(std::integral_constant<int, 0>{});
                step_blk(std::integral_constant<int, 1>{});
                step_blk(std::integral_constant<int, 2>{});
                step_blk(std::integral_constant<int, 3>{});
            }
        }
    } else if (valid_exp && warp < n_pairs) {
        const block_nvfp4 * w0_exp = (const block_nvfp4 *) vx_p + (int64_t) expert * stride_channel_x;
        const block_nvfp4 * w1_exp = has_gate
            ? ((const block_nvfp4 *) vgate_p + (int64_t) expert * stride_channel_x) : w0_exp;
        const block_nvfp4 * b0_base = has_r0 ? (w0_exp + (int64_t) row0 * stride_row_x) : nullptr;
        const block_nvfp4 * b1_base = has_r1 ? (w1_exp + (int64_t) row1 * stride_row_x) : nullptr;

        const uint32_t tm_gid = (gid < n_tokens) ? (uint32_t(mask >> (gid * n_expert_used)) & slot_bits) : 0U;
        const bool tok_active = (tm_gid != 0U);
        const float * x_tok   = tok_active ? (x_ptr + (int64_t) gid * stride_col_y) : nullptr;

        struct nvfp4_gu_w_frag {
            nvfp4_2blk_raw r0, r1;
        };

        const uint64_t w_l2_pol = nvfp4_l2_evict_first_policy();
        auto load_w_pair = [&](int pair, nvfp4_gu_w_frag & f) {
            const int kb = pair * 2;
            if (has_r0) {
                f.r0 = nvfp4_load_2blk(b0_base + kb, gth, w_l2_pol);
            } else {
                f.r0.v0 = f.r0.v1 = f.r0.v2 = make_uint2(0U, 0U);
            }
            if (has_r1) {
                f.r1 = nvfp4_load_2blk(b1_base + kb, gth, w_l2_pol);
            } else {
                f.r1.v0 = f.r1.v1 = f.r1.v2 = make_uint2(0U, 0U);
            }
        };

        nvfp4_gu_w_frag nxt;
        load_w_pair(warp, nxt);

        for (int pair = warp; pair < n_pairs; pair += NWARPS) {
            const nvfp4_gu_w_frag cur = nxt;
            if (pair + NWARPS < n_pairs) {
                load_w_pair(pair + NWARPS, nxt);
            }
            const int kb = pair * 2;
            uint8_t r0_d0, r0_d1, r1_d0, r1_d1;
            uint32_t r0_q00, r0_q01, r0_q10, r0_q11;
            uint32_t r1_q00, r1_q01, r1_q10, r1_q11;
            nvfp4_unpack_2blk(cur.r0, gth, r0_d0, r0_q00, r0_q01, r0_d1, r0_q10, r0_q11);
            nvfp4_unpack_2blk(cur.r1, gth, r1_d0, r1_q00, r1_q01, r1_d1, r1_q10, r1_q11);
            {
                uint32_t xb[4][2] = {};
                if (tok_active) {
                    const float4 * xp = reinterpret_cast<const float4 *>(x_tok + kb * 64 + gth * 16);
                    nvfp4_pack_x_blk64(xp[0], xp[1], xp[2], xp[3], xb);
                }
                nvfp4_mma_blk64(r0_d0, r0_q00, r0_q01, r1_d0, r1_q00, r1_q01, xb, c0, c1, c2, c3);
            }
            {
                uint32_t xb[4][2] = {};
                if (tok_active) {
                    const float4 * xp = reinterpret_cast<const float4 *>(x_tok + (kb + 1) * 64 + gth * 16);
                    nvfp4_pack_x_blk64(xp[0], xp[1], xp[2], xp[3], xb);
                }
                nvfp4_mma_blk64(r0_d1, r0_q10, r0_q11, r1_d1, r1_q10, r1_q11, xb, c0, c1, c2, c3);
            }
        }
    }

    s_part[warp][0][lane] = c0;
    s_part[warp][1][lane] = c1;
    s_part[warp][2][lane] = c2;
    s_part[warp][3][lane] = c3;
    __syncthreads();

    if (warp == 0) {
        float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
        if (valid_exp) {
#pragma unroll
            for (int w = 0; w < NWARPS; ++w) {
                r0 += s_part[w][0][lane];
                r1 += s_part[w][1][lane];
                r2 += s_part[w][2][lane];
                r3 += s_part[w][3][lane];
            }
        }
        const float mma_restore = nvfp4_mma_restore_scale();
        const float xsc = ((valid_exp && x_scale_p) ? x_scale_p[expert] : 1.0f) * mma_restore;
        const float gsc = ((valid_exp && gate_scale_p) ? gate_scale_p[expert] : 1.0f) * mma_restore;

        auto apply_act = [&](float u_val, float g_val) -> float {
            if (!valid_exp) {
                if constexpr (ACT == NVFP4_MOE_ACT_SITU) {
                    const float act = s1 * tanhf(b0) + b1;
                    const float lin = s3 * tanhf(b2) + b3;
                    return __fmul_rn(__fmul_rn(act, 0.5f), lin);
                }
                return 0.0f;
            }
            float res = u_val * xsc;
            if constexpr (ACT == NVFP4_MOE_ACT_SITU) {
                const float g   = g_val * gsc;
                const float act = s1 * tanhf(s0 * g + b0) + b1;
                const float sig = 1.0f / (1.0f + expf(-g));
                const float lin = s3 * tanhf(s2 * res + b2) + b3;
                res = __fmul_rn(__fmul_rn(act, sig), lin);
            } else if constexpr (ACT == NVFP4_MOE_ACT_SWIGLU) {
                const float g = g_val * gsc;
                res *= ggml_cuda_op_silu_single(g);
            }
            return res;
        };

        const int t0 = 2 * gth + 0;
        const int t1 = 2 * gth + 1;
        const int row0_out = OUT_BF16_INT ? ((row0 & ~15) | ((row0 & 7) << 1) | ((row0 >> 3) & 1)) : row0;
        if (t0 < n_tokens) {
            uint32_t tm = uint32_t(mask >> (t0 * n_expert_used)) & slot_bits;
            if (tm) {
                if constexpr (has_gate) {
                    if (has_r0) {
                        const float v = apply_act(r0, r2);
                        while (tm) {
                            const int sl = __ffs(tm) - 1;
                            tm &= tm - 1U;
                            const int64_t idx = (int64_t) t0 * stride_col_dst + (int64_t) sl * stride_channel_dst + row0_out;
                            if constexpr (OUT_BF16_INT) {
                                nvfp4_store_interleaved_16b(dst_p, idx, v);
                            } else {
                                dst_p[idx] = v;
                            }
                        }
                    }
                } else {
                    const float v0 = has_r0 ? apply_act(r0, 0.0f) : 0.0f;
                    const float v1 = has_r1 ? apply_act(r2, 0.0f) : 0.0f;
                    while (tm) {
                        const int sl = __ffs(tm) - 1;
                        tm &= tm - 1U;
                        const int64_t base_off = (int64_t) t0 * stride_col_dst + (int64_t) sl * stride_channel_dst;
                        if (has_r0) { dst_p[base_off + row0] = v0; }
                        if (has_r1) { dst_p[base_off + row1] = v1; }
                    }
                }
            }
        }
        if (t1 < n_tokens) {
            uint32_t tm = uint32_t(mask >> (t1 * n_expert_used)) & slot_bits;
            if (tm) {
                if constexpr (has_gate) {
                    if (has_r0) {
                        const float v = apply_act(r1, r3);
                        while (tm) {
                            const int sl = __ffs(tm) - 1;
                            tm &= tm - 1U;
                            const int64_t idx = (int64_t) t1 * stride_col_dst + (int64_t) sl * stride_channel_dst + row0_out;
                            if constexpr (OUT_BF16_INT) {
                                nvfp4_store_interleaved_16b(dst_p, idx, v);
                            } else {
                                dst_p[idx] = v;
                            }
                        }
                    }
                } else {
                    const float v0 = has_r0 ? apply_act(r1, 0.0f) : 0.0f;
                    const float v1 = has_r1 ? apply_act(r3, 0.0f) : 0.0f;
                    while (tm) {
                        const int sl = __ffs(tm) - 1;
                        tm &= tm - 1U;
                        const int64_t base_off = (int64_t) t1 * stride_col_dst + (int64_t) sl * stride_channel_dst;
                        if (has_r0) { dst_p[base_off + row0] = v0; }
                        if (has_r1) { dst_p[base_off + row1] = v1; }
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(vx_ptr, vgate_ptr, x_ptr, ids_ptr, x_scale_ptr, gate_scale_ptr, dst_ptr,
        ncols_x, nrows_x, n_experts, n_expert_used, n_tokens,
        stride_row_x, stride_channel_x, stride_col_y, stride_channel_dst, stride_col_ids, stride_col_dst,
        s0, b0, s1, b1, s2, b2, s3, b3);
    NO_DEVICE_CODE;
#endif
}

static __device__ __forceinline__ uint32_t nvfp4_extract_tok_mask(
        uint64_t m_lo, uint64_t m_hi, int tok, int n_expert_used, uint32_t slot_bits) {
    const int bit = tok * n_expert_used;
    if (bit + n_expert_used <= 64) {
        return uint32_t(m_lo >> bit) & slot_bits;
    } else if (bit >= 64) {
        return uint32_t(m_hi >> (bit - 64)) & slot_bits;
    } else {
        const int lo_bits = 64 - bit;
        return (uint32_t(m_lo >> bit) | uint32_t(m_hi << lo_bits)) & slot_bits;
    }
}

// High-occupancy deduplicated multi-token (2 <= T <= 16) Tensor-Core NVFP4 MoE gate_up / up kernel:
// Launches 1 CTA per (row_tile, routing_slot) and deduplicates via a 3-instruction warp ballot
// (zero serial dedup loop, zero s_uexp SMEM, >1128 CTAs so PDL overlaps down only on the tail wave).
// For gated activations (SwiGLU/SITU), packs 8 rows of up into MMA rows 0..7 and the matching 8 rows
// of gate into MMA rows 8..15 so ONE single m16n8k16 MMA computes both up and gate simultaneously.
// Streams 2 consecutive block_nvfp4 (72B) with coalesced 64-bit L1::no_allocate.L2::256B loads
// and double-buffers both weights and packed BF16 activations across the strided K-loop.
template <nvfp4_moe_act ACT, bool OUT_BF16_INT = false, int N_TILES = 2>
static __global__ __launch_bounds__(4 * 32, 4) void nvfp4_moe_gate_up_t16_mma(
        const void * vx_ptr, const void * vgate_ptr, const float * x_ptr,
        const int32_t * ids_ptr, const float * x_scale_ptr, const float * gate_scale_ptr,
        float * dst_ptr,
        const int ncols_x, const int nrows_x, const int n_experts,
        const int n_expert_used, const int n_tokens,
        const int64_t stride_row_x, const int64_t stride_channel_x,
        const int64_t stride_col_y, const int64_t stride_channel_dst,
        const int64_t stride_col_ids, const int64_t stride_col_dst,
        const float s0, const float b0, const float s1, const float b1,
        const float s2, const float b2, const float s3, const float b3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    constexpr bool has_gate = (ACT != NVFP4_MOE_ACT_NONE);
    constexpr int  NWARPS   = 4;
    constexpr int  ROWS_CTA = has_gate ? 8 : 16;

    const void * GGML_CUDA_RESTRICT vx_p          = vx_ptr;
    const void * GGML_CUDA_RESTRICT vgate_p       = vgate_ptr;
    const float * GGML_CUDA_RESTRICT x_scale_p    = x_scale_ptr;
    const float * GGML_CUDA_RESTRICT gate_scale_p = gate_scale_ptr;
    float * GGML_CUDA_RESTRICT dst_p              = dst_ptr;

    const int lane   = threadIdx.x; // 0..31
    const int warp   = threadIdx.y; // 0..3
    const int gid    = lane >> 2;   // 0..7
    const int gth    = lane & 3;    // 0..3
    const int slot   = (int) blockIdx.y;
    const int m0     = (int) blockIdx.x * ROWS_CTA;
    const int row0   = m0 + gid;
    const int row1   = has_gate ? row0 : (m0 + gid + 8);
    const bool has_r0 = row0 < nrows_x;
    const bool has_r1 = has_gate ? has_r0 : (row1 < nrows_x);
    const int nslots  = n_tokens * n_expert_used;
    const uint32_t slot_bits = (1U << n_expert_used) - 1U;

    ggml_cuda_pdl_sync();
    ggml_cuda_pdl_lc();

    auto load_slot_id = [&](int s) -> int {
        if (s >= nslots) {
            return -1;
        }
        const int tok = s / n_expert_used;
        const int sl  = s - tok * n_expert_used;
        return ids_ptr[(int64_t) tok * stride_col_ids + sl];
    };
    const int e0 = load_slot_id(lane);
    const int e1 = load_slot_id(lane + 32);
    int e2 = -1, e3 = -1;
    if constexpr (N_TILES > 1) {
        e2 = load_slot_id(lane + 64);
        e3 = load_slot_id(lane + 96);
    }
    const int slot_q = slot >> 5;
    const int expert_src = (slot_q == 0) ? e0 : ((slot_q == 1) ? e1 : ((slot_q == 2) ? e2 : e3));
    const int expert     = __shfl_sync(0xffffffffU, expert_src, slot & 31);
    const uint32_t m0_b  = __ballot_sync(0xffffffffU, lane < nslots && e0 == expert);
    const uint32_t m1_b  = __ballot_sync(0xffffffffU, (lane + 32) < nslots && e1 == expert);
    const uint64_t mask_lo = uint64_t(m0_b) | (uint64_t(m1_b) << 32);
    uint64_t mask_hi = 0ULL;
    if constexpr (N_TILES > 1) {
        const uint32_t m2_b = __ballot_sync(0xffffffffU, (lane + 64) < nslots && e2 == expert);
        const uint32_t m3_b = __ballot_sync(0xffffffffU, (lane + 96) < nslots && e3 == expert);
        mask_hi = uint64_t(m2_b) | (uint64_t(m3_b) << 32);
    }
    const int first_slot = mask_lo ? (__ffsll((long long) mask_lo) - 1) : (64 + __ffsll((long long) mask_hi) - 1);
    if (first_slot != slot) {
        return;
    }

    __shared__ float s_part[NWARPS][N_TILES][4][32];

    const bool valid_exp = (expert >= 0 && expert < n_experts);
    const int  n_pairs   = ncols_x / (2 * QK_NVFP4);
    float c[N_TILES][4];
#pragma unroll
    for (int it = 0; it < N_TILES; ++it) {
        c[it][0] = 0.0f; c[it][1] = 0.0f; c[it][2] = 0.0f; c[it][3] = 0.0f;
    }

    if (valid_exp && warp < n_pairs) {
        const block_nvfp4 * w0_exp = (const block_nvfp4 *) vx_p + (int64_t) expert * stride_channel_x;
        const block_nvfp4 * w1_exp = has_gate
            ? ((const block_nvfp4 *) vgate_p + (int64_t) expert * stride_channel_x) : w0_exp;
        const block_nvfp4 * b0_base = has_r0 ? (w0_exp + (int64_t) row0 * stride_row_x) : nullptr;
        const block_nvfp4 * b1_base = has_r1 ? (w1_exp + (int64_t) row1 * stride_row_x) : nullptr;

        bool tok_active[N_TILES];
        const float * x_tok[N_TILES];
#pragma unroll
        for (int it = 0; it < N_TILES; ++it) {
            const int t_idx = it * 8 + gid;
            const uint32_t tm = (t_idx < n_tokens)
                ? nvfp4_extract_tok_mask(mask_lo, mask_hi, t_idx, n_expert_used, slot_bits) : 0U;
            tok_active[it] = (tm != 0U);
            x_tok[it] = tok_active[it] ? (x_ptr + (int64_t) t_idx * stride_col_y) : nullptr;
        }

        struct nvfp4_gu_w_frag {
            nvfp4_2blk_raw r0, r1;
        };

        const uint64_t w_l2_pol = nvfp4_l2_evict_first_policy();
        auto load_w_pair = [&](int pair, nvfp4_gu_w_frag & f) {
            const int kb = pair * 2;
            if (has_r0) {
                f.r0 = nvfp4_load_2blk(b0_base + kb, gth, w_l2_pol);
            } else {
                f.r0.v0 = f.r0.v1 = f.r0.v2 = make_uint2(0U, 0U);
            }
            if (has_r1) {
                f.r1 = nvfp4_load_2blk(b1_base + kb, gth, w_l2_pol);
            } else {
                f.r1.v0 = f.r1.v1 = f.r1.v2 = make_uint2(0U, 0U);
            }
        };

        nvfp4_gu_w_frag nxt;
        load_w_pair(warp, nxt);

        for (int pair = warp; pair < n_pairs; pair += NWARPS) {
            const nvfp4_gu_w_frag cur = nxt;
            if (pair + NWARPS < n_pairs) {
                load_w_pair(pair + NWARPS, nxt);
            }
            const int kb = pair * 2;
            uint8_t r0_d0, r0_d1, r1_d0, r1_d1;
            uint32_t r0_q00, r0_q01, r0_q10, r0_q11;
            uint32_t r1_q00, r1_q01, r1_q10, r1_q11;
            nvfp4_unpack_2blk(cur.r0, gth, r0_d0, r0_q00, r0_q01, r0_d1, r0_q10, r0_q11);
            nvfp4_unpack_2blk(cur.r1, gth, r1_d0, r1_q00, r1_q01, r1_d1, r1_q10, r1_q11);
#pragma unroll
            for (int it = 0; it < N_TILES; ++it) {
                uint32_t xb[4][2] = {};
                if (tok_active[it]) {
                    const float4 * xp = reinterpret_cast<const float4 *>(x_tok[it] + kb * 64 + gth * 16);
                    nvfp4_pack_x_blk64(xp[0], xp[1], xp[2], xp[3], xb);
                }
                nvfp4_mma_blk64(r0_d0, r0_q00, r0_q01, r1_d0, r1_q00, r1_q01, xb,
                    c[it][0], c[it][1], c[it][2], c[it][3]);
            }
#pragma unroll
            for (int it = 0; it < N_TILES; ++it) {
                uint32_t xb[4][2] = {};
                if (tok_active[it]) {
                    const float4 * xp = reinterpret_cast<const float4 *>(x_tok[it] + (kb + 1) * 64 + gth * 16);
                    nvfp4_pack_x_blk64(xp[0], xp[1], xp[2], xp[3], xb);
                }
                nvfp4_mma_blk64(r0_d1, r0_q10, r0_q11, r1_d1, r1_q10, r1_q11, xb,
                    c[it][0], c[it][1], c[it][2], c[it][3]);
            }
        }
    }

#pragma unroll
    for (int it = 0; it < N_TILES; ++it) {
        s_part[warp][it][0][lane] = c[it][0];
        s_part[warp][it][1][lane] = c[it][1];
        s_part[warp][it][2][lane] = c[it][2];
        s_part[warp][it][3][lane] = c[it][3];
    }
    __syncthreads();

    if (warp == 0) {
        const float mma_restore = nvfp4_mma_restore_scale();
        const float xsc = ((valid_exp && x_scale_p) ? x_scale_p[expert] : 1.0f) * mma_restore;
        const float gsc = ((valid_exp && gate_scale_p) ? gate_scale_p[expert] : 1.0f) * mma_restore;

        auto apply_act = [&](float u_val, float g_val) -> float {
            if (!valid_exp) {
                if constexpr (ACT == NVFP4_MOE_ACT_SITU) {
                    const float act = s1 * tanhf(b0) + b1;
                    const float lin = s3 * tanhf(b2) + b3;
                    return __fmul_rn(__fmul_rn(act, 0.5f), lin);
                }
                return 0.0f;
            }
            float res = u_val * xsc;
            if constexpr (ACT == NVFP4_MOE_ACT_SITU) {
                const float g   = g_val * gsc;
                const float act = s1 * tanhf(s0 * g + b0) + b1;
                const float sig = 1.0f / (1.0f + expf(-g));
                const float lin = s3 * tanhf(s2 * res + b2) + b3;
                res = __fmul_rn(__fmul_rn(act, sig), lin);
            } else if constexpr (ACT == NVFP4_MOE_ACT_SWIGLU) {
                const float g = g_val * gsc;
                res *= ggml_cuda_op_silu_single(g);
            }
            return res;
        };

        const int row0_out = OUT_BF16_INT ? ((row0 & ~15) | ((row0 & 7) << 1) | ((row0 >> 3) & 1)) : row0;
#pragma unroll
        for (int it = 0; it < N_TILES; ++it) {
            float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
            if (valid_exp) {
#pragma unroll
                for (int w = 0; w < NWARPS; ++w) {
                    r0 += s_part[w][it][0][lane];
                    r1 += s_part[w][it][1][lane];
                    r2 += s_part[w][it][2][lane];
                    r3 += s_part[w][it][3][lane];
                }
            }
            const int t0 = it * 8 + 2 * gth + 0;
            const int t1 = it * 8 + 2 * gth + 1;
            if (t0 < n_tokens) {
                uint32_t tm = nvfp4_extract_tok_mask(mask_lo, mask_hi, t0, n_expert_used, slot_bits);
                if (tm) {
                    if constexpr (has_gate) {
                        if (has_r0) {
                            const float v = apply_act(r0, r2);
                            while (tm) {
                                const int sl = __ffs(tm) - 1;
                                tm &= tm - 1U;
                                const int64_t idx = (int64_t) t0 * stride_col_dst + (int64_t) sl * stride_channel_dst + row0_out;
                                if constexpr (OUT_BF16_INT) {
                                    nvfp4_store_interleaved_16b(dst_p, idx, v);
                                } else {
                                    dst_p[idx] = v;
                                }
                            }
                        }
                    } else {
                        const float v0 = has_r0 ? apply_act(r0, 0.0f) : 0.0f;
                        const float v1 = has_r1 ? apply_act(r2, 0.0f) : 0.0f;
                        while (tm) {
                            const int sl = __ffs(tm) - 1;
                            tm &= tm - 1U;
                            const int64_t base_off = (int64_t) t0 * stride_col_dst + (int64_t) sl * stride_channel_dst;
                            if (has_r0) { dst_p[base_off + row0] = v0; }
                            if (has_r1) { dst_p[base_off + row1] = v1; }
                        }
                    }
                }
            }
            if (t1 < n_tokens) {
                uint32_t tm = nvfp4_extract_tok_mask(mask_lo, mask_hi, t1, n_expert_used, slot_bits);
                if (tm) {
                    if constexpr (has_gate) {
                        if (has_r0) {
                            const float v = apply_act(r1, r3);
                            while (tm) {
                                const int sl = __ffs(tm) - 1;
                                tm &= tm - 1U;
                                const int64_t idx = (int64_t) t1 * stride_col_dst + (int64_t) sl * stride_channel_dst + row0_out;
                                if constexpr (OUT_BF16_INT) {
                                    nvfp4_store_interleaved_16b(dst_p, idx, v);
                                } else {
                                    dst_p[idx] = v;
                                }
                            }
                        }
                    } else {
                        const float v0 = has_r0 ? apply_act(r1, 0.0f) : 0.0f;
                        const float v1 = has_r1 ? apply_act(r3, 0.0f) : 0.0f;
                        while (tm) {
                            const int sl = __ffs(tm) - 1;
                            tm &= tm - 1U;
                            const int64_t base_off = (int64_t) t1 * stride_col_dst + (int64_t) sl * stride_channel_dst;
                            if (has_r0) { dst_p[base_off + row0] = v0; }
                            if (has_r1) { dst_p[base_off + row1] = v1; }
                        }
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(vx_ptr, vgate_ptr, x_ptr, ids_ptr, x_scale_ptr, gate_scale_ptr, dst_ptr,
        ncols_x, nrows_x, n_experts, n_expert_used, n_tokens,
        stride_row_x, stride_channel_x, stride_col_y, stride_channel_dst, stride_col_ids, stride_col_dst,
        s0, b0, s1, b1, s2, b2, s3, b3);
    NO_DEVICE_CODE;
#endif
}
#endif

// Expert-grouped Q8_0 x Q8_1 dp4a MoE GEMM for speculative verify (2 <= T <= 8):
// reads each unique active expert's Q8_0 weight row ONCE across all tokens (1..8) routed to it,
// with optional fused SITU activation for gate_up projections.
template <int SUBWARP, bool has_situ>
static __global__ void q8_0_moe_grouped_dp4a(
        const void * vx_ptr, const void * vgate_ptr,
        const block_q8_1 * y_ptr,
        const moe_group_table * tbl,
        const float * x_scale_ptr, const float * gate_scale_ptr,
        float * dst_ptr,
        const int ncols_x, const int nrows_x, const int nchannels_y,
        const int stride_row_x, const int stride_channel_x,
        const int stride_channel_y, const int stride_channel_dst,
        const int stride_col_y, const int stride_col_dst,
        const float s0, const float b0, const float s1, const float b1,
        const float s2, const float b2, const float s3, const float b3) {
    constexpr int ROWS_PER_BLOCK = 128 / SUBWARP;
    const int tid  = threadIdx.x;
    const int row  = blockIdx.x * ROWS_PER_BLOCK + tid / SUBWARP;
    const int lane = tid % SUBWARP;
    const int g    = blockIdx.y;

    ggml_cuda_pdl_sync();

    if (row >= nrows_x || g >= tbl->n_groups) {
        return;
    }

    const int32_t expert = tbl->expert_id[g];
    const int beg = tbl->group_off[g];
    const int cnt = tbl->group_off[g + 1] - beg; // 1..8

    if (expert < 0) {
        if (lane == 0) {
            float res = 0.0f;
            if constexpr (has_situ) {
                const float act = s1 * tanhf(b0) + b1;
                const float sig = 0.5f;
                const float lin = s3 * tanhf(b2) + b3;
                res = __fmul_rn(__fmul_rn(act, sig), lin);
            }
            for (int t = 0; t < cnt; ++t) {
                const int tok  = tbl->pair_tok[beg + t];
                const int slot = tbl->pair_slot[beg + t];
                dst_ptr[(int64_t) tok * stride_col_dst + (int64_t) slot * stride_channel_dst + row] = res;
            }
        }
        return;
    }

    const int64_t row_blk_off = (int64_t) expert * stride_channel_x + (int64_t) row * stride_row_x;
    const block_q8_0 * w_up   = (const block_q8_0 *) vx_ptr + row_blk_off;
    const block_q8_0 * w_gate = has_situ ? ((const block_q8_0 *) vgate_ptr + row_blk_off) : nullptr;
    const int n_blocks = ncols_x / QK8_0;

    auto run_fixed = [&](auto C_tag) {
        constexpr int C = decltype(C_tag)::value;
        int toks[C];
        int slots[C];
        const block_q8_1 * y_ptrs[C];
#pragma unroll
        for (int t = 0; t < C; ++t) {
            const int idx = beg + (t < cnt ? t : 0);
            toks[t]  = tbl->pair_tok[idx];
            slots[t] = tbl->pair_slot[idx];
            const int ch_y = (nchannels_y == 1) ? 0 : (slots[t] % nchannels_y);
            y_ptrs[t] = y_ptr + (int64_t) toks[t] * stride_col_y + (int64_t) ch_y * stride_channel_y;
        }
        float acc_up[C];
        float acc_gate[C];
#pragma unroll
        for (int t = 0; t < C; ++t) {
            acc_up[t] = 0.0f;
            acc_gate[t] = 0.0f;
        }

        for (int kb = lane; kb < n_blocks; kb += SUBWARP) {
            const block_q8_0 * bu = w_up + kb;
            const float du = __half2float(bu->d);
            int vu[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                vu[j] = get_int_b2(bu->qs, j);
            }
            float dg = 0.0f;
            int vg[8];
            if constexpr (has_situ) {
                const block_q8_0 * bg = w_gate + kb;
                dg = __half2float(bg->d);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    vg[j] = get_int_b2(bg->qs, j);
                }
            }
#pragma unroll
            for (int t = 0; t < C; ++t) {
                if (C <= 4 || t < cnt) {
                    const block_q8_1 * by = y_ptrs[t] + kb;
                    const float dy = __low2float(by->ds);
                    int su = 0;
                    int sg = 0;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int yq = get_int_b4(by->qs, j);
                        su = ggml_cuda_dp4a(vu[j], yq, su);
                        if constexpr (has_situ) {
                            sg = ggml_cuda_dp4a(vg[j], yq, sg);
                        }
                    }
                    acc_up[t] = fmaf((float) su, du * dy, acc_up[t]);
                    if constexpr (has_situ) {
                        acc_gate[t] = fmaf((float) sg, dg * dy, acc_gate[t]);
                    }
                }
            }
        }

#pragma unroll
        for (int t = 0; t < C; ++t) {
            if (C <= 4 || t < cnt) {
#pragma unroll
                for (int off = SUBWARP / 2; off >= 1; off >>= 1) {
                    acc_up[t] += __shfl_xor_sync(0xffffffffu, acc_up[t], off, SUBWARP);
                    if constexpr (has_situ) {
                        acc_gate[t] += __shfl_xor_sync(0xffffffffu, acc_gate[t], off, SUBWARP);
                    }
                }
            }
        }

        if (lane == 0) {
            const float xs_e = x_scale_ptr ? x_scale_ptr[expert] : 1.0f;
            const float gs_e = (has_situ && gate_scale_ptr) ? gate_scale_ptr[expert] : 1.0f;
#pragma unroll
            for (int t = 0; t < C; ++t) {
                if (C <= 4 || t < cnt) {
                    float res = x_scale_ptr ? (acc_up[t] * xs_e) : acc_up[t];
                    if constexpr (has_situ) {
                        float gv = gate_scale_ptr ? (acc_gate[t] * gs_e) : acc_gate[t];
                        const float act = s1 * tanhf(s0 * gv + b0) + b1;
                        const float sig = 1.0f / (1.0f + expf(-gv));
                        const float lin = s3 * tanhf(s2 * res + b2) + b3;
                        res = __fmul_rn(__fmul_rn(act, sig), lin);
                    }
                    dst_ptr[(int64_t) toks[t] * stride_col_dst + (int64_t) slots[t] * stride_channel_dst + row] = res;
                }
            }
        }
    };

    switch (cnt) {
        case 1: run_fixed(std::integral_constant<int, 1>{}); break;
        case 2: run_fixed(std::integral_constant<int, 2>{}); break;
        case 3: run_fixed(std::integral_constant<int, 3>{}); break;
        case 4: run_fixed(std::integral_constant<int, 4>{}); break;
        default: run_fixed(std::integral_constant<int, 8>{}); break;
    }
}

// Fused Blackwell NVFP4 down_exps MUL_MAT_ID + 8-expert deterministic reduction + static short_conv + residual (Ts <= 8).
// 8 warps/CTA (1 warp per active expert slot), zero weight-SMEM, 4 rows/CTA (8-lane subwarps) so 576 CTAs saturate
// 188 SMs; for multi-token speculative verify (Ts <= 8), loops over tokens in-register keeping conv state/weights in
// registers and eliminating the [C, 8, Ts] DRAM round-trip + separate moe_reduce_short_conv launch.
template <int ROWS_PER_CTA, bool has_scale_table, bool has_scale_flat, bool has_res, bool multi_tok>
static __global__ void nvfp4_moe_down_reduce_short_conv_f32(
        const void * vx_ptr, const float * x_ptr,
        const int32_t * down_ids_ptr,
        const int ncols_x, const int nrows_x, const int nchannels_y,
        const int64_t stride_row_x, const int64_t stride_channel_x,
        const int64_t stride_channel_y, const int64_t stride_col_y, const int64_t down_ids_s1,
        const ggml_cuda_moe_reduce_short_conv_args a) {
#if defined(BLACKWELL_MMA_AVAILABLE)
    ggml_cuda_pdl_lc();

    constexpr int M = GGML_CUDA_SHORT_CONV_MAX_K;

    const int lane   = threadIdx.x;
    const int e      = threadIdx.y; // 0..7 active expert slot
    const int tid    = e * WARP_SIZE + lane;
    const int row0   = blockIdx.x * ROWS_PER_CTA;
    const int n_used = a.n_expert_used;
    const int n_sub  = ncols_x / QK_NVFP4_SUB;

    __shared__ float s_acc[ROWS_PER_CTA][8];

    ggml_cuda_pdl_sync();

    auto dot_sub16 = [](const block_nvfp4 & blk, int sub,
                        const float4 & x0, const float4 & x1, const float4 & x2, const float4 & x3) -> float {
        const uint8_t d_raw = blk.d[sub];
        const uint32_t dbits = (uint32_t) d_raw * (d_raw != 0x7F && d_raw != 0xFF);
        const float d = static_cast<float>(*reinterpret_cast<const __nv_fp8_e4m3 *>(&dbits));

        const uint32_t * qp = reinterpret_cast<const uint32_t *>(blk.qs + sub * 8);
        const uint32_t q0 = qp[0];
        const uint32_t q1 = qp[1];

        const float2 f0 = __half22float2(static_cast<__half2>(__nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)(q0      ), __NV_E2M1)));
        const float2 f1 = __half22float2(static_cast<__half2>(__nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)(q0 >>  8), __NV_E2M1)));
        const float2 f2 = __half22float2(static_cast<__half2>(__nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)(q0 >> 16), __NV_E2M1)));
        const float2 f3 = __half22float2(static_cast<__half2>(__nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)(q0 >> 24), __NV_E2M1)));
        const float2 f4 = __half22float2(static_cast<__half2>(__nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)(q1      ), __NV_E2M1)));
        const float2 f5 = __half22float2(static_cast<__half2>(__nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)(q1 >>  8), __NV_E2M1)));
        const float2 f6 = __half22float2(static_cast<__half2>(__nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)(q1 >> 16), __NV_E2M1)));
        const float2 f7 = __half22float2(static_cast<__half2>(__nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)(q1 >> 24), __NV_E2M1)));

        float s0_a = f0.x * x0.x + f0.y * x2.x;
        float s1_a = f1.x * x0.y + f1.y * x2.y;
        s0_a = fmaf(f2.x, x0.z, s0_a); s1_a = fmaf(f2.y, x2.z, s1_a);
        s0_a = fmaf(f3.x, x0.w, s0_a); s1_a = fmaf(f3.y, x2.w, s1_a);
        s0_a = fmaf(f4.x, x1.x, s0_a); s1_a = fmaf(f4.y, x3.x, s1_a);
        s0_a = fmaf(f5.x, x1.y, s0_a); s1_a = fmaf(f5.y, x3.y, s1_a);
        s0_a = fmaf(f6.x, x1.z, s0_a); s1_a = fmaf(f6.y, x3.z, s1_a);
        s0_a = fmaf(f7.x, x1.w, s0_a); s1_a = fmaf(f7.y, x3.w, s1_a);
        return d * (s0_a + s1_a);
    };

    const int K = a.sc.K;
    float w_c[M];
    float xv[M];
    if constexpr (multi_tok) {
        if (tid < ROWS_PER_CTA) {
            const int c = row0 + tid;
            if (c < nrows_x) {
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    w_c[m] = m >= M - K ? a.sc.w[c * K + m - (M - K)] : 0.0f;
                }
                const float * pc = a.sc.past + c * a.sc.past_s1;
#pragma unroll
                for (int m = 0; m < M - 1; ++m) {
                    const int j = m - (M - K);
                    xv[m] = j < 0 ? 0.0f : pc[j];
                }
            }
        }
    }

    const int n_tok = multi_tok ? a.sc.Ts : 1;
    for (int ts = 0; ts < n_tok; ++ts) {
        if (e < n_used) {
            const int32_t expert = multi_tok ? down_ids_ptr[(int64_t) ts * down_ids_s1 + e] : down_ids_ptr[e];
            if (expert < 0) {
                if (lane == 0) {
#pragma unroll
                    for (int r = 0; r < ROWS_PER_CTA; ++r) {
                        s_acc[r][e] = 0.0f;
                    }
                }
            } else {
                const int ch_y = (nchannels_y == 1) ? 0 : (e % nchannels_y);
                const float * x_e = x_ptr + (multi_tok ? (int64_t) ts * stride_col_y : 0) + (int64_t) ch_y * stride_channel_y;
                const block_nvfp4 * w_exp = (const block_nvfp4 *) vx_ptr + (int64_t) expert * stride_channel_x;

                float sc_e = 1.0f;
                if constexpr (has_scale_table) {
                    const int32_t sid = multi_tok ? a.ids[(int64_t) ts * a.ids_s1 + e] : a.ids[e];
                    sc_e = sid >= 0 ? a.scale_table[sid] : 0.0f;
                } else if constexpr (has_scale_flat) {
                    sc_e = a.expert_scale[(int64_t) ts * n_used + e];
                }
                const float w_e = a.weights[(int64_t) ts * n_used + e];

                // 4 subwarps of 8 lanes per warp x 1 row per subwarp = 4 rows/CTA (grid=576 = 3.06 exact waves, low regs!)
                constexpr int SW = 8;
                const int sw_id   = lane / SW; // 0..3
                const int sw_lane = lane % SW; // 0..7
                const int row_sw  = row0 + sw_id;
                float acc0 = 0.0f;
                if (row_sw < nrows_x) {
                    const block_nvfp4 * w0 = w_exp + (int64_t) row_sw * stride_row_x;
#pragma unroll 3
                    for (int isb = sw_lane; isb < n_sub; isb += SW) {
                        const int kb  = isb >> 2;
                        const int sub = isb & 3;
                        const float4 * xp = reinterpret_cast<const float4 *>(x_e + isb * 16);
                        const float4 x0 = xp[0];
                        const float4 x1 = xp[1];
                        const float4 x2 = xp[2];
                        const float4 x3 = xp[3];
                        acc0 += dot_sub16(w0[kb], sub, x0, x1, x2, x3);
                    }
                }
                // All 32 lanes unconditionally participate in the warp shuffle even on partial last row groups.
#pragma unroll
                for (int off = SW / 2; off >= 1; off >>= 1) {
                    acc0 += __shfl_xor_sync(0xffffffffu, acc0, off, SW);
                }
                if (sw_lane == 0) {
                    s_acc[sw_id][e] = (row_sw < nrows_x) ? __fmul_rn(__fmul_rn(acc0, sc_e), w_e) : 0.0f;
                }
            }
        }

        __syncthreads();

        if (tid < ROWS_PER_CTA) {
            const int c = row0 + tid;
            if (c < nrows_x) {
                float cur_val = s_acc[tid][0];
                for (int k = 1; k < n_used; ++k) {
                    cur_val = __fadd_rn(cur_val, s_acc[tid][k]);
                }

                if constexpr (!multi_tok) {
#pragma unroll
                    for (int m = 0; m < M; ++m) {
                        w_c[m] = m >= M - K ? a.sc.w[c * K + m - (M - K)] : 0.0f;
                    }
                    const float * pc = a.sc.past + c * a.sc.past_s1;
#pragma unroll
                    for (int m = 0; m < M - 1; ++m) {
                        const int j = m - (M - K);
                        xv[m] = j < 0 ? 0.0f : pc[j];
                    }
                }
                xv[M - 1] = cur_val;

                float y = 0.0f;
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    y += xv[m] * w_c[m];
                }

                float o = a.sc.scale * __fadd_rn(xv[M - 1], y) + a.sc.bias;
                const int64_t out_off = multi_tok ? ((int64_t) ts * nrows_x + c) : (int64_t) c;
                if constexpr (has_res) {
                    o = __fadd_rn(a.sc.res[out_off], o);
                }
                a.sc.dst[out_off] = o;

                if constexpr (multi_tok) {
#pragma unroll
                    for (int m = 0; m < M - 1; ++m) {
                        xv[m] = xv[m + 1];
                    }
                    if (ts >= a.sc.Ts - a.sc.kw) {
                        float * st = a.sc.state + (int64_t) (a.sc.Ts - 1 - ts) * a.sc.state_slot_s + (int64_t) c * a.sc.state_ch_s;
#pragma unroll
                        for (int m = 0; m < M - 1; ++m) {
                            if (m >= M - K) {
                                st[m - (M - K)] = xv[m];
                            }
                        }
                    }
                } else {
                    float * st = a.sc.state + (int64_t) c * a.sc.state_ch_s;
#pragma unroll
                    for (int m = 0; m < M - 1; ++m) {
                        if (m >= M - K) {
                            st[m - (M - K)] = xv[m + 1];
                        }
                    }
                }
            }
        }

        if constexpr (multi_tok) {
            if (ts + 1 < n_tok) {
                __syncthreads();
            }
        }
    }
#else
    GGML_UNUSED_VARS(vx_ptr, x_ptr, down_ids_ptr, ncols_x, nrows_x, nchannels_y,
        stride_row_x, stride_channel_x, stride_channel_y, stride_col_y, down_ids_s1, a);
    NO_DEVICE_CODE;
#endif
}
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 12080

bool ggml_cuda_nvfp4_moe_down_reduce_short_conv(ggml_backend_cuda_context & ctx,
        const ggml_tensor * down_w, const ggml_tensor * down_x, const ggml_tensor * down_ids,
        const ggml_cuda_moe_reduce_short_conv_args & args) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 12080
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (!blackwell_mma_available(cc)) {
        return false;
    }
    if (!down_w || !down_x || !down_ids ||
            down_w->type != GGML_TYPE_NVFP4 || down_x->type != GGML_TYPE_F32 || down_ids->type != GGML_TYPE_I32 ||
            (down_w->buffer && ggml_backend_buffer_get_usage(down_w->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) ||
            args.sc.S != 1 || args.sc.Ts < 1 || args.sc.Ts > 8 ||
            args.sc.kw < 1 || args.sc.kw > args.sc.Ts || args.sc.dyn != nullptr ||
            args.sc.K < 2 || args.sc.K > GGML_CUDA_SHORT_CONV_MAX_K ||
            args.n_expert_used < 2 || args.n_expert_used > 8) {
        return false;
    }
    ggml_moe_cache_route_table x_route;
    if (ggml_moe_cache_route_find(down_w->data, x_route)) {
        return false;
    }
    const int64_t ncols_x = down_w->ne[0];
    const int64_t nrows_x = down_w->ne[1];
    if (nrows_x != args.sc.C || ncols_x < QK_NVFP4 || ncols_x % QK_NVFP4 != 0 ||
            down_x->ne[0] != ncols_x || down_x->ne[1] <= 0 || args.n_expert_used % down_x->ne[1] != 0 ||
            (down_x->ne[2] != 1 && down_x->ne[2] != args.sc.Ts) || down_x->ne[3] != 1 ||
            down_w->ne[3] != 1 || down_ids->ne[0] != args.n_expert_used ||
            down_ids->ne[1] != args.sc.Ts || down_ids->ne[2] != 1 || down_ids->ne[3] != 1 ||
            down_w->nb[0] != sizeof(block_nvfp4) ||
            down_w->nb[1] % sizeof(block_nvfp4) != 0 || down_w->nb[2] % sizeof(block_nvfp4) != 0 ||
            (uintptr_t) down_w->data % 4 != 0 ||
            down_x->nb[0] != sizeof(float) || down_x->nb[1] % 16 != 0 ||
            (down_x->ne[2] > 1 && down_x->nb[2] % 16 != 0) || (uintptr_t) down_x->data % 16 != 0 ||
            down_ids->nb[0] != sizeof(int32_t) ||
            (down_ids->ne[1] > 1 && down_ids->nb[1] % sizeof(int32_t) != 0)) {
        return false;
    }
    const int64_t stride_row_x     = down_w->nb[1] / sizeof(block_nvfp4);
    const int64_t stride_channel_x = down_w->nb[2] / sizeof(block_nvfp4);
    const int64_t stride_channel_y = down_x->nb[1] / sizeof(float);
    const int64_t stride_col_y     = down_x->ne[2] == 1 ? 0 : (down_x->nb[2] / sizeof(float));
    const int64_t down_ids_s1      = down_ids->ne[1] == 1 ? 0 : (down_ids->nb[1] / sizeof(int32_t));
    const int     nchannels_y      = (int) down_x->ne[1];

    constexpr int ROWS_PER_CTA = 4;
    const dim3 grid((unsigned) ((nrows_x + ROWS_PER_CTA - 1) / ROWS_PER_CTA), 1, 1);
    const dim3 block(WARP_SIZE, 8, 1);
    const ggml_cuda_kernel_launch_params params(grid, block, 0, ctx.stream());

    const bool has_st    = args.scale_table != nullptr;
    const bool has_sf    = !has_st && args.expert_scale != nullptr;
    const bool has_r     = args.sc.res != nullptr;
    const bool multi_tok = args.sc.Ts > 1 || args.sc.kw != 1;
    auto launch_down = [&](auto st_tag, auto sf_tag, auto r_tag) {
        constexpr bool ST = decltype(st_tag)::value;
        constexpr bool SF = decltype(sf_tag)::value;
        constexpr bool R  = decltype(r_tag)::value;
        if (multi_tok) {
            ggml_cuda_kernel_launch(nvfp4_moe_down_reduce_short_conv_f32<ROWS_PER_CTA, ST, SF, R, true>, params,
                down_w->data, (const float *) down_x->data, (const int32_t *) down_ids->data,
                (int) ncols_x, (int) nrows_x, nchannels_y, stride_row_x, stride_channel_x,
                stride_channel_y, stride_col_y, down_ids_s1, args);
        } else {
            ggml_cuda_kernel_launch(nvfp4_moe_down_reduce_short_conv_f32<ROWS_PER_CTA, ST, SF, R, false>, params,
                down_w->data, (const float *) down_x->data, (const int32_t *) down_ids->data,
                (int) ncols_x, (int) nrows_x, nchannels_y, stride_row_x, stride_channel_x,
                stride_channel_y, stride_col_y, down_ids_s1, args);
        }
    };
    if (has_st) {
        if (has_r) { launch_down(std::true_type{}, std::false_type{}, std::true_type{});  }
        else       { launch_down(std::true_type{}, std::false_type{}, std::false_type{}); }
    } else if (has_sf) {
        if (has_r) { launch_down(std::false_type{}, std::true_type{}, std::true_type{});  }
        else       { launch_down(std::false_type{}, std::true_type{}, std::false_type{}); }
    } else {
        if (has_r) { launch_down(std::false_type{}, std::false_type{}, std::true_type{});  }
        else       { launch_down(std::false_type{}, std::false_type{}, std::false_type{}); }
    }
    return true;
#else
    GGML_UNUSED_VARS(ctx, down_w, down_x, down_ids, args);
    return false;
#endif
}

bool ggml_cuda_mul_mat_vec_q_mul_in_sc_supported(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_MXFP4:
            return true;
        default:
            return false;
    }
}

// Fused quantized GEMV -> static short_conv [+ optional residual add] reading pre-quantized Q8_1(a * b).
// Uses the exact same multi-warp K-parallelism and rows_per_cuda_block geometry as stock mul_mat_vec_q,
// eliminating the trailing short_conv_f32 launch on wo (Ts == 1) with zero bandwidth loss.
template <ggml_type type>
static __global__ void mul_mat_vec_q_mul_sc(
        const void * vx_ptr, const block_q8_1 * y_ptr,
        const int ncols_x, const int nrows_x, const int64_t stride_row_x_bytes,
        const ggml_cuda_mmvf_short_conv_epilogue sc) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    constexpr int qk        = ggml_cuda_type_traits<type>::qk;
    constexpr int qi        = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr       = get_vdr_mmvq(type);
    constexpr mmvq_parameter_table_id table_id = get_device_table_id();
    constexpr int nwarps    = calc_nwarps(type, 1, table_id, false, false);
    constexpr int rows_per_cuda_block = calc_rows_per_block(1, table_id, false, nwarps);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int blocks_per_iter = vdr * nwarps * warp_size / qi;
    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

    ggml_cuda_pdl_lc();

    const int tid  = warp_size * threadIdx.y + threadIdx.x;
    const int row0 = rows_per_cuda_block * blockIdx.x;
    const int blocks_per_row_x = ncols_x / qk;

    ggml_cuda_pdl_sync();

    float tmp[rows_per_cuda_block] = { 0.0f };
    for (int kbx = tid / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk / QK8_1);
        const int kqs = vdr * (tid % (qi / vdr));
#pragma unroll
        for (int i = 0; i < rows_per_cuda_block; ++i) {
            if (row0 + i < nrows_x) {
                const char * w_r = (const char *) vx_ptr + (int64_t) (row0 + i) * stride_row_x_bytes;
                tmp[i] += vec_dot_q_cuda(w_r, &y_ptr[kby], kbx, kqs);
            }
        }
    }

    __shared__ float tmp_shared[nwarps - 1 > 0 ? nwarps - 1 : 1][rows_per_cuda_block][warp_size];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < rows_per_cuda_block; ++i) {
            tmp_shared[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
        }
    }
    __syncthreads();
    if (threadIdx.y > 0) {
        return;
    }

#pragma unroll
    for (int i = 0; i < rows_per_cuda_block; ++i) {
#pragma unroll
        for (int l = 0; l < nwarps - 1; ++l) {
            tmp[i] += tmp_shared[l][i][threadIdx.x];
        }
        const float s = warp_reduce_sum<warp_size>(tmp[i]);
        const int row = row0 + i;
        if (threadIdx.x == i && row < nrows_x) {
            const int K  = sc.K;
            const int K1 = K - 1;
            const float * pc = sc.past + int64_t(row) * sc.past_s1;
            const float * wc = sc.w + int64_t(row) * K;
            float xbuf[8];
#pragma unroll
            for (int k = 0; k < 7; ++k) {
                if (k < K1) {
                    xbuf[k] = pc[k];
                }
            }
            xbuf[K1] = s;
            float y = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                if (k < K) {
                    y += xbuf[k] * wc[k];
                }
            }
            float o = sc.scale * __fadd_rn(s, y) + sc.bias;
            if (sc.res) {
                o = __fadd_rn(sc.res[row], o);
            }
            sc.dst[row] = o;
            float * st = sc.state + int64_t(row) * sc.state_ch_s;
#pragma unroll
            for (int k = 0; k < 7; ++k) {
                if (k < K1) {
                    st[k] = xbuf[k + 1];
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(vx_ptr, y_ptr, ncols_x, nrows_x, stride_row_x_bytes, sc);
    NO_DEVICE_CODE;
#endif
}

bool ggml_cuda_mul_mat_vec_q_mul_in_sc(ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * src1_mul,
        const ggml_cuda_mmvf_short_conv_epilogue & sc) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const int dev = ggml_cuda_get_device();
    const auto & dev_info = ggml_cuda_info().devices[dev];
    if (dev_info.warp_size != QK8_1) {
        return false;
    }
    if (!src0 || !src1 || !src1_mul ||
            !ggml_cuda_mul_mat_vec_q_mul_in_sc_supported(src0->type) ||
            (src0->buffer && ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) ||
            src1->type != GGML_TYPE_F32 || src1_mul->type != GGML_TYPE_F32 ||
            sc.K < 2 || sc.K > 8) {
        return false;
    }
    const int64_t ncols_x = src0->ne[0];
    const int64_t nrows_x = src0->ne[1];
    const size_t  ts0     = ggml_type_size(src0->type);
    const int64_t qk0     = ggml_blck_size(src0->type);
    if (ncols_x < QK8_1 || ncols_x % qk0 != 0 || ncols_x % QK8_1 != 0 ||
            src0->ne[2] != 1 || src0->ne[3] != 1 ||
            src1->ne[0] != ncols_x || src1->ne[1] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 ||
            !ggml_are_same_shape(src1, src1_mul) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(src1_mul) ||
            src0->nb[0] != ts0 || src0->nb[1] % ts0 != 0) {
        return false;
    }
    cudaStream_t stream = ctx.stream();
    const int64_t ne10_padded = GGML_PAD(ncols_x, MATRIX_ROW_PADDING);
    const size_t  q8_bytes    = (size_t) (ne10_padded / QK8_1) * sizeof(block_q8_1);
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool(), q8_bytes);
    const int64_t s11 = src1->nb[1] / sizeof(float);
    const int64_t s12 = src1->nb[2] / sizeof(float);
    const int64_t s13 = src1->nb[3] / sizeof(float);
    quantize_row_q8_1_mul_cuda((const float *) src1->data, (const float *) src1_mul->data, src1_q8_1.get(), src0->type,
        ncols_x, s11, s12, s13, ne10_padded, 1, 1, 1, stream);

    const mmvq_parameter_table_id table_id = get_device_table_id(dev_info.cc);
    const int64_t stride_row_x_bytes = (int64_t) src0->nb[1];

    auto launch = [&](auto type_tag) {
        constexpr ggml_type T = decltype(type_tag)::value;
        const int nwarps = calc_nwarps(T, 1, table_id, false, false);
        const int rows_per_block = calc_rows_per_block(1, table_id, false, nwarps);
        const dim3 grid((unsigned) ((nrows_x + rows_per_block - 1) / rows_per_block), 1, 1);
        const dim3 block(dev_info.warp_size, nwarps, 1);
        const ggml_cuda_kernel_launch_params params(grid, block, 0, stream);
        ggml_cuda_kernel_launch(mul_mat_vec_q_mul_sc<T>, params,
            src0->data, (const block_q8_1 *) src1_q8_1.get(),
            (int) ncols_x, (int) nrows_x, stride_row_x_bytes, sc);
        return true;
    };
    switch (src0->type) {
        case GGML_TYPE_Q4_0:  return launch(std::integral_constant<ggml_type, GGML_TYPE_Q4_0>{});
        case GGML_TYPE_Q5_0:  return launch(std::integral_constant<ggml_type, GGML_TYPE_Q5_0>{});
        case GGML_TYPE_Q8_0:  return launch(std::integral_constant<ggml_type, GGML_TYPE_Q8_0>{});
        case GGML_TYPE_Q3_K:  return launch(std::integral_constant<ggml_type, GGML_TYPE_Q3_K>{});
        case GGML_TYPE_Q4_K:  return launch(std::integral_constant<ggml_type, GGML_TYPE_Q4_K>{});
        case GGML_TYPE_Q5_K:  return launch(std::integral_constant<ggml_type, GGML_TYPE_Q5_K>{});
        case GGML_TYPE_Q6_K:  return launch(std::integral_constant<ggml_type, GGML_TYPE_Q6_K>{});
        case GGML_TYPE_MXFP4: return launch(std::integral_constant<ggml_type, GGML_TYPE_MXFP4>{});
        default:              return false;
    }
#else
    GGML_UNUSED_VARS(ctx, src0, src1, src1_mul, sc);
    return false;
#endif
}

// Fused T==1 quantized MoE down_exps + deterministic weighted expert combine + static short_conv [+ residual add].
// 8 warps = 1 warp/expert compute ROWS_PER_CTA output channels in parallel, preserving the exact per-warp
// FP32 accumulation order (BASE_NWARPS accumulators combined 0..BASE_NWARPS-1 before warp_reduce_sum) of
// unfused mul_mat_vec_q, then lane 0..ROWS_PER_CTA-1 reduces experts 0..n_expert_used-1 in exact unfused order
// and applies short_conv directly without intermediate DRAM traffic.
template <ggml_type type, int BASE_NWARPS, bool has_scale_table, bool has_scale_flat, bool has_res>
static __global__ void __launch_bounds__(256, 2) mmvq_moe_down_reduce_short_conv_f32(
        const void * vx_ptr, const block_q8_1 * y_q8_ptr, const int32_t * down_ids,
        const int ncols_x, const int nrows_x, const int ne11,
        const int64_t stride_row_x_bytes, const int64_t stride_channel_x_bytes, const int64_t stride_col_y,
        const ggml_cuda_moe_reduce_short_conv_args a) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    constexpr int ROWS_PER_CTA    = 4;
    constexpr int M               = GGML_CUDA_SHORT_CONV_MAX_K;
    constexpr int qk              = ggml_cuda_type_traits<type>::qk;
    constexpr int qi              = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr             = get_vdr_mmvq(type);
    constexpr int warp_size       = 32;
    constexpr int kqs_per_block   = qi / vdr;
    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

    if constexpr ((BASE_NWARPS * warp_size) % kqs_per_block != 0) {
        NO_DEVICE_CODE;
        return;
    } else {
    constexpr int blocks_per_iter = (BASE_NWARPS * warp_size) / kqs_per_block;

    ggml_cuda_pdl_lc();

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int row0 = blockIdx.x * ROWS_PER_CTA;
    const int blocks_per_row_x = ncols_x / qk;

    __shared__ float s_exp[8][ROWS_PER_CTA];

    ggml_cuda_pdl_sync();

    if (warp < a.n_expert_used) {
        const int expert = down_ids[warp];
        if (expert < 0) {
            if (lane == 0) {
#pragma unroll
                for (int r = 0; r < ROWS_PER_CTA; ++r) {
                    s_exp[warp][r] = 0.0f;
                }
            }
        } else {
            const int y_row  = ne11 == 1 ? 0 : (warp % ne11);
            const block_q8_1 * y_e = y_q8_ptr + (int64_t) y_row * stride_col_y;
            const char * w_e = (const char *) vx_ptr + (int64_t) expert * stride_channel_x_bytes;

            float tmp_w[BASE_NWARPS][ROWS_PER_CTA] = {};
            const int n_iters = (blocks_per_row_x + blocks_per_iter - 1) / blocks_per_iter;
            for (int iter = 0; iter < n_iters; ++iter) {
                const int kbx_base = iter * blocks_per_iter;
#pragma unroll
                for (int w = 0; w < BASE_NWARPS; ++w) {
                    const int tid = w * warp_size + lane;
                    const int kbx = kbx_base + tid / kqs_per_block;
                    if (kbx < blocks_per_row_x) {
                        const int kby = kbx * (qk / QK8_1);
                        const int kqs = vdr * (tid % kqs_per_block);
#pragma unroll
                        for (int r = 0; r < ROWS_PER_CTA; ++r) {
                            if (row0 + r < nrows_x) {
                                const char * w_r = w_e + (int64_t) (row0 + r) * stride_row_x_bytes;
                                tmp_w[w][r] += vec_dot_q_cuda(w_r, &y_e[kby], kbx, kqs);
                            }
                        }
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < ROWS_PER_CTA; ++r) {
                float acc = tmp_w[0][r];
#pragma unroll
                for (int w = 1; w < BASE_NWARPS; ++w) {
                    acc += tmp_w[w][r];
                }
                const float s = warp_reduce_sum<warp_size>(acc);
                if (lane == 0) {
                    s_exp[warp][r] = s;
                }
            }
        }
    }
    __syncthreads();

    if (warp == 0 && lane < ROWS_PER_CTA) {
        const int col = row0 + lane;
        if (col < nrows_x) {
            float cur_val = 0.0f;
            for (int e = 0; e < a.n_expert_used; ++e) {
                float sc = 1.0f;
                if constexpr (has_scale_table) {
                    const int32_t sid = a.ids[e];
                    sc = sid >= 0 ? a.scale_table[sid] : 0.0f;
                } else if constexpr (has_scale_flat) {
                    sc = a.expert_scale[e];
                }
                const float term = __fmul_rn(__fmul_rn(s_exp[e][lane], sc), a.weights[e]);
                cur_val = e == 0 ? term : __fadd_rn(cur_val, term);
            }

            const int K = a.sc.K;
            float w_c[M];
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const int j = m - (M - K);
                w_c[m] = j < 0 ? 0.0f : a.sc.w[(int64_t) col * K + j];
            }

            const float * pc = a.sc.past + (int64_t) col * a.sc.past_s1;
            float xv[M];
#pragma unroll
            for (int m = 0; m < M - 1; ++m) {
                const int j = m - (M - K);
                xv[m] = j < 0 ? 0.0f : pc[j];
            }
            xv[M - 1] = cur_val;

            float ys = 0.0f;
#pragma unroll
            for (int m = 0; m < M; ++m) {
                ys += xv[m] * w_c[m];
            }

            float ov = a.sc.scale * __fadd_rn(xv[M - 1], ys) + a.sc.bias;
            if constexpr (has_res) {
                ov = __fadd_rn(a.sc.res[col], ov);
            }
            a.sc.dst[col] = ov;

            float * st = a.sc.state + (int64_t) col * a.sc.state_ch_s;
#pragma unroll
            for (int m = 0; m < M - 1; ++m) {
                if (m >= M - K) {
                    st[m - (M - K)] = xv[m + 1];
                }
            }
        }
    }
    }
#else
    GGML_UNUSED_VARS(vx_ptr, y_q8_ptr, down_ids, ncols_x, nrows_x, ne11,
        stride_row_x_bytes, stride_channel_x_bytes, stride_col_y, a);
    NO_DEVICE_CODE;
#endif
}

bool ggml_cuda_mmvq_moe_down_reduce_short_conv_supported(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_MXFP4:
            return true;
        default:
            return false;
    }
}

bool ggml_cuda_mmvq_moe_down_reduce_short_conv(ggml_backend_cuda_context & ctx,
        const ggml_tensor * down_w, const ggml_tensor * down_x, const ggml_tensor * down_ids,
        const ggml_cuda_moe_reduce_short_conv_args & args) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const int dev = ggml_cuda_get_device();
    const auto & dev_info = ggml_cuda_info().devices[dev];
    if (dev_info.warp_size != QK8_1) {
        return false;
    }
    if (!down_w || !down_x || !down_ids ||
            !ggml_cuda_mmvq_moe_down_reduce_short_conv_supported(down_w->type) ||
            (down_w->buffer && ggml_backend_buffer_get_usage(down_w->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) ||
            down_x->type != GGML_TYPE_F32 || down_ids->type != GGML_TYPE_I32 ||
            args.sc.S != 1 || args.sc.Ts != 1 || args.sc.kw != 1 || args.sc.dyn != nullptr ||
            args.sc.K < 2 || args.sc.K > GGML_CUDA_SHORT_CONV_MAX_K ||
            args.n_expert_used < 2 || args.n_expert_used > 8 ||
            down_ids->ne[0] != args.n_expert_used || down_ids->ne[1] != 1 || down_ids->ne[2] != 1 || down_ids->ne[3] != 1 ||
            down_x->ne[2] != 1 || down_x->ne[3] != 1 ||
            down_x->ne[1] <= 0 || args.n_expert_used % down_x->ne[1] != 0 ||
            down_w->ne[1] != args.sc.C || down_w->ne[3] != 1) {
        return false;
    }
    ggml_moe_cache_route_table route;
    if (ggml_moe_cache_route_find(down_w->data, route)) {
        return false;
    }
    const int64_t ncols_x = down_w->ne[0];
    const int64_t nrows_x = down_w->ne[1];
    const size_t  ts0     = ggml_type_size(down_w->type);
    const int64_t qk0     = ggml_blck_size(down_w->type);
    if (ncols_x < QK8_1 || ncols_x % qk0 != 0 || ncols_x % QK8_1 != 0 ||
            down_x->ne[0] != ncols_x || !ggml_is_contiguous(down_x) ||
            down_ids->nb[0] != sizeof(int32_t) ||
            down_w->nb[0] != ts0 || down_w->nb[1] % ts0 != 0 || down_w->nb[2] % ts0 != 0) {
        return false;
    }

    const int cc = dev_info.cc;
    const int base_nwarps = mmvq_id1_baseline_nwarps(down_w->type, cc, dev_info.warp_size, ncols_x, args.n_expert_used);
    if (base_nwarps != 1 && base_nwarps != 2 && base_nwarps != 4) {
        return false;
    }

    cudaStream_t stream = ctx.stream();
    const int64_t ne11 = down_x->ne[1];
    const int64_t ne10_padded = GGML_PAD(ncols_x, MATRIX_ROW_PADDING);
    const size_t  q8_bytes    = (size_t) (ne11 * (ne10_padded / QK8_1)) * sizeof(block_q8_1);
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool(), q8_bytes);
    quantize_row_q8_1_cuda((const float *) down_x->data, nullptr, src1_q8_1.get(), down_w->type,
        ncols_x, down_x->nb[1] / sizeof(float), 0, 0, ne10_padded, ne11, 1, 1, stream);

    const int64_t stride_row_x_bytes     = (int64_t) down_w->nb[1];
    const int64_t stride_channel_x_bytes = (int64_t) down_w->nb[2];
    const int64_t stride_col_y           = ne10_padded / QK8_1;
    const dim3 grid((unsigned) ((nrows_x + 3) / 4), 1, 1);
    const dim3 block(32, 8, 1);
    const ggml_cuda_kernel_launch_params lp(grid, block, 0, stream);

    const bool has_st = args.scale_table != nullptr;
    const bool has_sf = !has_st && args.expert_scale != nullptr;
    const bool has_r  = args.sc.res != nullptr;

    auto dispatch_type = [&](auto type_tag) -> bool {
        // Keep template arguments as types across nested lambdas for MSVC.
        using T = decltype(type_tag);
        auto launch_nw = [&](auto nw_tag) -> bool {
            using NW = decltype(nw_tag);
            constexpr int kqs_per_block = ggml_cuda_type_traits<T::value>::qi / get_vdr_mmvq(T::value);
            if constexpr ((NW::value * 32) % kqs_per_block != 0) {
                return false;
            } else {
                auto launch = [&](auto st_tag, auto sf_tag, auto r_tag) {
                    constexpr bool ST = decltype(st_tag)::value;
                    constexpr bool SF = decltype(sf_tag)::value;
                    constexpr bool R  = decltype(r_tag)::value;
                    ggml_cuda_kernel_launch(mmvq_moe_down_reduce_short_conv_f32<T::value, NW::value, ST, SF, R>, lp,
                        down_w->data, (const block_q8_1 *) src1_q8_1.get(), (const int32_t *) down_ids->data,
                        (int) ncols_x, (int) nrows_x, (int) ne11,
                        stride_row_x_bytes, stride_channel_x_bytes, stride_col_y, args);
                };
                if (has_st) {
                    if (has_r) { launch(std::true_type{}, std::false_type{}, std::true_type{}); }
                    else       { launch(std::true_type{}, std::false_type{}, std::false_type{}); }
                } else if (has_sf) {
                    if (has_r) { launch(std::false_type{}, std::true_type{}, std::true_type{}); }
                    else       { launch(std::false_type{}, std::true_type{}, std::false_type{}); }
                } else {
                    if (has_r) { launch(std::false_type{}, std::false_type{}, std::true_type{}); }
                    else       { launch(std::false_type{}, std::false_type{}, std::false_type{}); }
                }
                return true;
            }
        };
        switch (base_nwarps) {
            case 1: return launch_nw(std::integral_constant<int, 1>{});
            case 2: return launch_nw(std::integral_constant<int, 2>{});
            case 4: return launch_nw(std::integral_constant<int, 4>{});
            default: return false;
        }
    };

    switch (down_w->type) {
        case GGML_TYPE_Q4_0:  return dispatch_type(std::integral_constant<ggml_type, GGML_TYPE_Q4_0>{});
        case GGML_TYPE_Q4_1:  return dispatch_type(std::integral_constant<ggml_type, GGML_TYPE_Q4_1>{});
        case GGML_TYPE_Q5_0:  return dispatch_type(std::integral_constant<ggml_type, GGML_TYPE_Q5_0>{});
        case GGML_TYPE_Q5_1:  return dispatch_type(std::integral_constant<ggml_type, GGML_TYPE_Q5_1>{});
        case GGML_TYPE_Q8_0:  return dispatch_type(std::integral_constant<ggml_type, GGML_TYPE_Q8_0>{});
        case GGML_TYPE_Q3_K:  return dispatch_type(std::integral_constant<ggml_type, GGML_TYPE_Q3_K>{});
        case GGML_TYPE_Q4_K:  return dispatch_type(std::integral_constant<ggml_type, GGML_TYPE_Q4_K>{});
        case GGML_TYPE_Q5_K:  return dispatch_type(std::integral_constant<ggml_type, GGML_TYPE_Q5_K>{});
        case GGML_TYPE_Q6_K:  return dispatch_type(std::integral_constant<ggml_type, GGML_TYPE_Q6_K>{});
        case GGML_TYPE_MXFP4: return dispatch_type(std::integral_constant<ggml_type, GGML_TYPE_MXFP4>{});
        default:              return false;
    }
#else
    GGML_UNUSED_VARS(ctx, down_w, down_x, down_ids, args);
    return false;
#endif
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
static __device__ __forceinline__ float iq4_xs_dot_subblock_loaded(
        const uint2 hdr, const uint2 q01, const uint2 q23, const int sb,
        const int u0, const int u1, const int u2, const int u3,
        const int u4, const int u5, const int u6, const int u7,
        const float d8) {
    int sumi = 0;
    const int2 v0 = get_int_from_table_16_interleaved((int) q01.x, kvalues_iq4nl);
    sumi = ggml_cuda_dp4a(v0.x, u0, sumi);
    sumi = ggml_cuda_dp4a(v0.y, u1, sumi);
    const int2 v1 = get_int_from_table_16_interleaved((int) q01.y, kvalues_iq4nl);
    sumi = ggml_cuda_dp4a(v1.x, u2, sumi);
    sumi = ggml_cuda_dp4a(v1.y, u3, sumi);
    const int2 v2 = get_int_from_table_16_interleaved((int) q23.x, kvalues_iq4nl);
    sumi = ggml_cuda_dp4a(v2.x, u4, sumi);
    sumi = ggml_cuda_dp4a(v2.y, u5, sumi);
    const int2 v3 = get_int_from_table_16_interleaved((int) q23.y, kvalues_iq4nl);
    sumi = ggml_cuda_dp4a(v3.x, u6, sumi);
    sumi = ggml_cuda_dp4a(v3.y, u7, sumi);

    const uint16_t d_bits = (uint16_t) (hdr.x & 0xFFFFu);
    const uint32_t sh     = hdr.x >> 16;
    const int ls = (int) (((hdr.y >> (4 * sb)) & 0x0Fu) | (((sh >> (2 * sb)) & 0x03u) << 4));
    sumi *= ls - 32;

    const float d_w = __half2float(*reinterpret_cast<const __half *>(&d_bits));
    return (d_w * d8) * sumi;
}

// Single-token IQ4_XS MoE gate+up+SwiGLU reading pre-quantized swizzled q8_1 activations (2.3 KB, L1/L2 hit).
// 8 warps/CTA (1 row/warp, 512 CTAs = 48 warps/SM on 3090 -> 100% SM occupancy), zero SMEM, zero __syncthreads(),
// and rolling 2-in-flight weight pipelining (pass-0 up+gate -> overlap pass-1 loads with pass-0 compute) for
static __device__ __forceinline__ void mmvq_mma_m16n8k32_s8(
        int32_t (&d)[4], const uint32_t (&a)[4], const uint32_t b0, const uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b0), "r"(b1),
          "r"(0), "r"(0), "r"(0), "r"(0));
#else
    GGML_UNUSED_VARS(d, a, b0, b1);
    NO_DEVICE_CODE;
#endif
}

static __device__ __forceinline__ uint32_t mmvq_lds_u32_b2(const uint8_t * p) {
    const uint16_t * p16 = reinterpret_cast<const uint16_t *>(p);
    return (uint32_t) p16[0] | ((uint32_t) p16[1] << 16);
}

static __device__ __forceinline__ void mmvq_cp_async_commit() {
#ifdef CP_ASYNC_AVAILABLE
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}

template <int N>
static __device__ __forceinline__ void mmvq_cp_async_wait_group() {
#ifdef CP_ASYNC_AVAILABLE
    asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
#endif
}

// Fast single-token IQ4_XS MoE gate+up+SwiGLU (K=2048) with zero-atomic direct block_q8_1 emit.
// 16 warps/CTA x 2 rows/warp = 32 rows/CTA (128 CTAs for N=512, E=8): loads act_q8 ONCE per 2 rows (2x L1 reuse),
// writes 32 SwiGLU floats to SMEM, and warp 0 emits 1 block_q8_1 directly into q8_cache (eliminates 40 quantize_q8_1/tok!).
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < GGML_CUDA_CC_AMPERE
static __global__ __launch_bounds__(512, 2) void mul_mat_vec_q_iq4_xs_moe_gate_up_swiglu_t1_q8(
#else
static __global__ __launch_bounds__(512, 2) void mul_mat_vec_q_iq4_xs_moe_gate_up_swiglu_t1_q8(
#endif
        const void * __restrict__ vx_up, const void * __restrict__ vx_gate,
        const block_q8_1 * __restrict__ vy, const int32_t * __restrict__ ids,
        float * __restrict__ dst, block_q8_1 * __restrict__ dst_q8,
        const uint32_t nrows_x, const uint32_t n_experts,
        const uint32_t stride_row_x, const uint32_t stride_channel_x,
        const uint32_t stride_channel_dst) {
    const int lane     = threadIdx.x; // 0..31
    const int w        = threadIdx.y; // 0..15
    const int row0     = (int) blockIdx.x * 32;
    const int exp_slot = (int) blockIdx.y;
    const int r0       = row0 + w;
    const int r1       = row0 + 16 + w;

    __shared__ float s_out[32];

    ggml_cuda_pdl_sync();

    const int32_t expert = ids[exp_slot];
    if (expert < 0 || (uint32_t) expert >= n_experts) {
        if (lane == 0) {
            dst[(size_t) exp_slot * stride_channel_dst + r0] = 0.0f;
            dst[(size_t) exp_slot * stride_channel_dst + r1] = 0.0f;
        }
        if (dst_q8 != nullptr && w == 0) {
            block_q8_1 * qb = dst_q8 + (size_t) exp_slot * (nrows_x >> 5) + blockIdx.x;
            qb->qs[lane] = 0;
            if (lane == 0) { qb->ds = make_half2(__float2half(0.0f), __float2half(0.0f)); }
        }
        return;
    }

    const int kbx0 = lane >> 3;
    const int sb   = lane & 7;
    const block_iq4_xs * up_e   = reinterpret_cast<const block_iq4_xs *>(vx_up)   + (size_t) expert * stride_channel_x;
    const block_iq4_xs * gate_e = reinterpret_cast<const block_iq4_xs *>(vx_gate) + (size_t) expert * stride_channel_x;
    const block_iq4_xs * up0    = up_e   + (size_t) r0 * stride_row_x;
    const block_iq4_xs * gate0  = gate_e + (size_t) r0 * stride_row_x;
    const block_iq4_xs * up1    = up_e   + (size_t) r1 * stride_row_x;
    const block_iq4_xs * gate1  = gate_e + (size_t) r1 * stride_row_x;

    // Pass 0: load y0 ONCE and reuse across both r0 and r1 (up + gate).
    const block_q8_1 * y0 = vy + lane;
    int u0 = get_int_b4(y0->qs, 0), u1 = get_int_b4(y0->qs, 1);
    int u2 = get_int_b4(y0->qs, 2), u3 = get_int_b4(y0->qs, 3);
    int u4 = get_int_b4(y0->qs, 4), u5 = get_int_b4(y0->qs, 5);
    int u6 = get_int_b4(y0->qs, 6), u7 = get_int_b4(y0->qs, 7);
    float d8 = __low2float(y0->ds);

    auto load_dot = [&](const block_iq4_xs * b) -> float {
        const uint2 hdr = *reinterpret_cast<const uint2 *>(b);
        const uint2 q01 = reinterpret_cast<const uint2 *>(b->qs + 16 * sb)[0];
        const uint2 q23 = reinterpret_cast<const uint2 *>(b->qs + 16 * sb)[1];
        return iq4_xs_dot_subblock_loaded(hdr, q01, q23, sb, u0, u1, u2, u3, u4, u5, u6, u7, d8);
    };

    float au0 = load_dot(up0   + kbx0);
    float ag0 = load_dot(gate0 + kbx0);
    float au1 = load_dot(up1   + kbx0);
    float ag1 = load_dot(gate1 + kbx0);

    // Pass 1: load y1 ONCE and reuse across both r0 and r1.
    const block_q8_1 * y1 = vy + (32 + lane);
    u0 = get_int_b4(y1->qs, 0); u1 = get_int_b4(y1->qs, 1);
    u2 = get_int_b4(y1->qs, 2); u3 = get_int_b4(y1->qs, 3);
    u4 = get_int_b4(y1->qs, 4); u5 = get_int_b4(y1->qs, 5);
    u6 = get_int_b4(y1->qs, 6); u7 = get_int_b4(y1->qs, 7);
    d8 = __low2float(y1->ds);

    au0 += load_dot(up0   + 4 + kbx0);
    ag0 += load_dot(gate0 + 4 + kbx0);
    au1 += load_dot(up1   + 4 + kbx0);
    ag1 += load_dot(gate1 + 4 + kbx0);

    // 4-way packed butterfly reduction (5 shuffles total instead of 20!).
    const bool p0 = (lane & 1) != 0;
    const float v0 = (p0 ? ag0 : au0) + __shfl_xor_sync(0xffffffffu, p0 ? au0 : ag0, 1);
    const float v1 = (p0 ? ag1 : au1) + __shfl_xor_sync(0xffffffffu, p0 ? au1 : ag1, 1);
    const bool p1 = (lane & 2) != 0;
    float vr = (p1 ? v1 : v0) + __shfl_xor_sync(0xffffffffu, p1 ? v0 : v1, 2);
    vr += __shfl_xor_sync(0xffffffffu, vr, 4);
    vr += __shfl_xor_sync(0xffffffffu, vr, 8);
    vr += __shfl_xor_sync(0xffffffffu, vr, 16);
    const float f_au0 = __shfl_sync(0xffffffffu, vr, 0);
    const float f_ag0 = __shfl_sync(0xffffffffu, vr, 1);
    const float f_au1 = __shfl_sync(0xffffffffu, vr, 2);
    const float f_ag1 = __shfl_sync(0xffffffffu, vr, 3);

    if (lane == 0) {
        const float out0 = f_au0 * ggml_cuda_op_silu_single(f_ag0);
        const float out1 = f_au1 * ggml_cuda_op_silu_single(f_ag1);
        dst[(size_t) exp_slot * stride_channel_dst + r0] = out0;
        dst[(size_t) exp_slot * stride_channel_dst + r1] = out1;
        s_out[w]      = out0;
        s_out[16 + w] = out1;
    }

    if (dst_q8 != nullptr) {
        __syncthreads();
        if (w == 0) {
            const float val  = s_out[lane];
            const float amax = warp_reduce_max<32>(fabsf(val));
            const float sum  = warp_reduce_sum<32>(val);
            const float d    = amax / 127.0f;
            const float inv  = amax > 0.0f ? 127.0f / amax : 0.0f;
            block_q8_1 * qb  = dst_q8 + (size_t) exp_slot * (nrows_x >> 5) + blockIdx.x;
            qb->qs[lane] = (int8_t) __float2int_rn(val * inv);
            if (lane == 0) {
                qb->ds = make_half2(__float2half(d), __float2half(sum));
            }
        }
    }
}

// <= 36 regs/thread (zero register spills).
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < GGML_CUDA_CC_AMPERE
static __global__ __launch_bounds__(256, 4) void mul_mat_vec_q_iq4_xs_moe_gate_up_swiglu_t1(
#else
static __global__ __launch_bounds__(256, 6) void mul_mat_vec_q_iq4_xs_moe_gate_up_swiglu_t1(
#endif
        const void * __restrict__ vx_up, const void * __restrict__ vx_gate,
        const block_q8_1 * __restrict__ vy, const int32_t * __restrict__ ids,
        float * __restrict__ dst,
        const uint32_t nrows_x, const uint32_t n_experts,
        const uint32_t stride_row_x, const uint32_t stride_channel_x,
        const uint32_t stride_channel_dst) {
    const int lane     = threadIdx.x;
    const int w        = threadIdx.y;
    const int row0     = (int) blockIdx.x * 8;
    const int exp_slot = (int) blockIdx.y;
    const int r        = row0 + w;

    ggml_cuda_pdl_sync();

    if (r >= (int) nrows_x) {
        return;
    }

    const int32_t expert = ids[exp_slot];
    if (expert < 0 || (uint32_t) expert >= n_experts) {
        if (lane == 0) {
            dst[(size_t) exp_slot * stride_channel_dst + r] = 0.0f;
        }
        return;
    }

    const int kbx0 = lane >> 3;
    const int sb   = lane & 7;
    const size_t row_off = (size_t) expert * stride_channel_x + (size_t) r * stride_row_x;
    const block_iq4_xs * up_row   = reinterpret_cast<const block_iq4_xs *>(vx_up)   + row_off;
    const block_iq4_xs * gate_row = reinterpret_cast<const block_iq4_xs *>(vx_gate) + row_off;

    // Issue pass-0 weight loads (up + gate) together.
    const block_iq4_xs * bu0 = up_row   + kbx0;
    const block_iq4_xs * bg0 = gate_row + kbx0;
    const uint2 u0_hdr = *reinterpret_cast<const uint2 *>(bu0);
    const uint2 u0_q01 = reinterpret_cast<const uint2 *>(bu0->qs + 16 * sb)[0];
    const uint2 u0_q23 = reinterpret_cast<const uint2 *>(bu0->qs + 16 * sb)[1];
    const uint2 g0_hdr = *reinterpret_cast<const uint2 *>(bg0);
    const uint2 g0_q01 = reinterpret_cast<const uint2 *>(bg0->qs + 16 * sb)[0];
    const uint2 g0_q23 = reinterpret_cast<const uint2 *>(bg0->qs + 16 * sb)[1];

    // Load pass-0 L1/L2-cached swizzled q8_1 block.
    const block_q8_1 * y0 = vy + lane;
    int u0 = get_int_b4(y0->qs, 0), u1 = get_int_b4(y0->qs, 1);
    int u2 = get_int_b4(y0->qs, 2), u3 = get_int_b4(y0->qs, 3);
    int u4 = get_int_b4(y0->qs, 4), u5 = get_int_b4(y0->qs, 5);
    int u6 = get_int_b4(y0->qs, 6), u7 = get_int_b4(y0->qs, 7);
    float d8 = __low2float(y0->ds);

    float acc_u = iq4_xs_dot_subblock_loaded(u0_hdr, u0_q01, u0_q23, sb, u0, u1, u2, u3, u4, u5, u6, u7, d8);

    // Issue pass-1 up weight loads while pass-0 gate computes (reuses dead u0 registers).
    const block_iq4_xs * bu1 = up_row + (4 + kbx0);
    const uint2 u1_hdr = *reinterpret_cast<const uint2 *>(bu1);
    const uint2 u1_q01 = reinterpret_cast<const uint2 *>(bu1->qs + 16 * sb)[0];
    const uint2 u1_q23 = reinterpret_cast<const uint2 *>(bu1->qs + 16 * sb)[1];

    float acc_g = iq4_xs_dot_subblock_loaded(g0_hdr, g0_q01, g0_q23, sb, u0, u1, u2, u3, u4, u5, u6, u7, d8);

    // Issue pass-1 gate weight loads (reuses dead g0 registers).
    const block_iq4_xs * bg1 = gate_row + (4 + kbx0);
    const uint2 g1_hdr = *reinterpret_cast<const uint2 *>(bg1);
    const uint2 g1_q01 = reinterpret_cast<const uint2 *>(bg1->qs + 16 * sb)[0];
    const uint2 g1_q23 = reinterpret_cast<const uint2 *>(bg1->qs + 16 * sb)[1];

    // Load pass-1 L1/L2-cached swizzled q8_1 block.
    const block_q8_1 * y1 = vy + (32 + lane);
    u0 = get_int_b4(y1->qs, 0); u1 = get_int_b4(y1->qs, 1);
    u2 = get_int_b4(y1->qs, 2); u3 = get_int_b4(y1->qs, 3);
    u4 = get_int_b4(y1->qs, 4); u5 = get_int_b4(y1->qs, 5);
    u6 = get_int_b4(y1->qs, 6); u7 = get_int_b4(y1->qs, 7);
    d8 = __low2float(y1->ds);

    acc_u += iq4_xs_dot_subblock_loaded(u1_hdr, u1_q01, u1_q23, sb, u0, u1, u2, u3, u4, u5, u6, u7, d8);
    acc_g += iq4_xs_dot_subblock_loaded(g1_hdr, g1_q01, g1_q23, sb, u0, u1, u2, u3, u4, u5, u6, u7, d8);

    acc_u = warp_reduce_sum<32>(acc_u);
    acc_g = warp_reduce_sum<32>(acc_g);

    if (lane == 0) {
        dst[(size_t) exp_slot * stride_channel_dst + r] = acc_u * ggml_cuda_op_silu_single(acc_g);
    }
}

static __device__ __forceinline__ void iq4_xs_decode_subblock(
        const uint2 hdr, const uint2 q01, const uint2 q23, const int sb,
        int2 & v0, int2 & v1, int2 & v2, int2 & v3, float & d_sc) {
    v0 = get_int_from_table_16_interleaved((int) q01.x, kvalues_iq4nl);
    v1 = get_int_from_table_16_interleaved((int) q01.y, kvalues_iq4nl);
    v2 = get_int_from_table_16_interleaved((int) q23.x, kvalues_iq4nl);
    v3 = get_int_from_table_16_interleaved((int) q23.y, kvalues_iq4nl);

    const uint16_t d_bits = (uint16_t) (hdr.x & 0xFFFFu);
    const uint32_t sh     = hdr.x >> 16;
    const int ls = (int) (((hdr.y >> (4 * sb)) & 0x0Fu) | (((sh >> (2 * sb)) & 0x03u) << 4));
    const float d_w = __half2float(*reinterpret_cast<const __half *>(&d_bits));
    d_sc = d_w * (float) (ls - 32);
}

static __device__ __forceinline__ float iq4_xs_dot_decoded(
        const int2 v0, const int2 v1, const int2 v2, const int2 v3, const float d_sc,
        const block_q8_1 * __restrict__ y) {
    int sumi = 0;
    sumi = ggml_cuda_dp4a(v0.x, get_int_b4(y->qs, 0), sumi);
    sumi = ggml_cuda_dp4a(v0.y, get_int_b4(y->qs, 1), sumi);
    sumi = ggml_cuda_dp4a(v1.x, get_int_b4(y->qs, 2), sumi);
    sumi = ggml_cuda_dp4a(v1.y, get_int_b4(y->qs, 3), sumi);
    sumi = ggml_cuda_dp4a(v2.x, get_int_b4(y->qs, 4), sumi);
    sumi = ggml_cuda_dp4a(v2.y, get_int_b4(y->qs, 5), sumi);
    sumi = ggml_cuda_dp4a(v3.x, get_int_b4(y->qs, 6), sumi);
    sumi = ggml_cuda_dp4a(v3.y, get_int_b4(y->qs, 7), sumi);
    return (d_sc * __low2float(y->ds)) * (float) sumi;
}

// INT8 Tensor Core (mma.m16n8k32.s8) Q8_0 fused gate+up+SwiGLU GEMV (T=2..8, e.g. shared expert [512, 2048]).
// 16 rows/CTA x 8 warps split-K: 3.5x faster than DP4A on DFlash2 T=8 (5.5 us vs 19.5 us).
template <int nt>
static __global__ __launch_bounds__(8 * WARP_SIZE, 2) void shexp_gate_up_swiglu_q8_0_mma(
        const void * __restrict__ vx_up, const void * __restrict__ vx_gate,
        const block_q8_1 * __restrict__ vy, float * __restrict__ dst,
        const int ncols_x, const int nrows_x, const int64_t stride_row_x, const int stride_col_y,
        const int64_t stride_col_dst) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int U4_TILE = 16 * 17; // 272 uint4s per warp
    union Smem {
        uint4 w[8][U4_TILE];       // 34,816 B
        float red[2][8][nt][16];   // <= 8,192 B
    };
    __shared__ __align__(16) Smem sm;

    ggml_cuda_pdl_sync();

    const int lane   = threadIdx.x;
    const int warp   = threadIdx.y; // 0..7
    const int rg     = lane >> 2;   // 0..7
    const int tl     = lane & 3;    // 0..3
    const int row0   = (int) blockIdx.x * 16;
    const int n_blk  = ncols_x >> 5;

    const block_q8_0 * up_q8   = static_cast<const block_q8_0 *>(vx_up);
    const block_q8_0 * gate_q8 = static_cast<const block_q8_0 *>(vx_gate);
    const uint32_t smem_w = ggml_cuda_cvta_generic_to_shared(sm.w[warp]);

    float acc_u[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float acc_g[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    auto run_pass = [&](const block_q8_0 * mat_q8, float (&acc)[4]) {
        for (int blk_base = warp * 8; blk_base < n_blk; blk_base += 64) {
            __syncwarp(); // Finish reading the previous tile before staging another one.
#ifdef CP_ASYNC_AVAILABLE
#pragma unroll
            for (int o = lane; o < U4_TILE; o += 32) {
                const int r   = (o * 241) >> 12;
                const int c17 = o - r * 17;
                const uint4 * src = reinterpret_cast<const uint4 *>(
                    mat_q8 + (int64_t) (row0 + r) * stride_row_x + blk_base) + c17;
                cp_async_cg_16<0>(smem_w + (uint32_t) o * 16u, src);
            }
            cp_async_wait_all();
#else
#pragma unroll
            for (int o = lane; o < U4_TILE; o += 32) {
                const int r   = (o * 241) >> 12;
                const int c17 = o - r * 17;
                const uint4 * src = reinterpret_cast<const uint4 *>(
                    mat_q8 + (int64_t) (row0 + r) * stride_row_x + blk_base) + c17;
                sm.w[warp][o] = __ldg(src);
            }
#endif
            __syncwarp();

            const uint8_t * pa_base = reinterpret_cast<const uint8_t *>(sm.w[warp]) + rg * (17 * 16);
            const uint8_t * pb_base = pa_base + 8 * (17 * 16);
#pragma unroll
            for (int sb = 0; sb < 8; ++sb) {
                const uint8_t * pa = pa_base + sb * (int) sizeof(block_q8_0);
                const uint8_t * pb = pb_base + sb * (int) sizeof(block_q8_0);
                const float da = __half2float(*reinterpret_cast<const half *>(pa));
                const float db = __half2float(*reinterpret_cast<const half *>(pb));
                uint32_t wa0, wa1, wb0, wb1;
                if ((sb & 1) == 0) {
                    wa0 = mmvq_lds_u32_b2(pa + 2 + tl * 4);
                    wa1 = mmvq_lds_u32_b2(pa + 18 + tl * 4);
                    wb0 = mmvq_lds_u32_b2(pb + 2 + tl * 4);
                    wb1 = mmvq_lds_u32_b2(pb + 18 + tl * 4);
                } else {
                    wa0 = *reinterpret_cast<const uint32_t *>(pa + 2 + tl * 4);
                    wa1 = *reinterpret_cast<const uint32_t *>(pa + 18 + tl * 4);
                    wb0 = *reinterpret_cast<const uint32_t *>(pb + 2 + tl * 4);
                    wb1 = *reinterpret_cast<const uint32_t *>(pb + 18 + tl * 4);
                }
                const int blk = blk_base + sb;
                const uint32_t bx0 = (rg < nt) ? (uint32_t) __ldg(reinterpret_cast<const int *>(vy[(size_t) rg * stride_col_y + blk].qs) + tl)     : 0u;
                const uint32_t bx1 = (rg < nt) ? (uint32_t) __ldg(reinterpret_cast<const int *>(vy[(size_t) rg * stride_col_y + blk].qs) + 4 + tl) : 0u;
                const float xd0 = (2 * tl     < nt) ? __low2float(__ldg(&vy[(size_t) (2 * tl)     * stride_col_y + blk].ds)) : 0.0f;
                const float xd1 = (2 * tl + 1 < nt) ? __low2float(__ldg(&vy[(size_t) (2 * tl + 1) * stride_col_y + blk].ds)) : 0.0f;
                const uint32_t a_op[4] = { wa0, wb0, wa1, wb1 };
                int32_t d_int[4] = { 0, 0, 0, 0 };
                mmvq_mma_m16n8k32_s8(d_int, a_op, bx0, bx1);
                acc[0] = fmaf(da * xd0, (float) d_int[0], acc[0]);
                acc[1] = fmaf(da * xd1, (float) d_int[1], acc[1]);
                acc[2] = fmaf(db * xd0, (float) d_int[2], acc[2]);
                acc[3] = fmaf(db * xd1, (float) d_int[3], acc[3]);
            }
        }
    };

    run_pass(up_q8,   acc_u);
    run_pass(gate_q8, acc_g);

    __syncthreads();
    const int m0 = 2 * tl;
    const int m1 = 2 * tl + 1;
    if (m0 < nt) {
        sm.red[0][warp][m0][rg]     = acc_u[0];
        sm.red[0][warp][m0][rg + 8] = acc_u[2];
        sm.red[1][warp][m0][rg]     = acc_g[0];
        sm.red[1][warp][m0][rg + 8] = acc_g[2];
    }
    if (m1 < nt) {
        sm.red[0][warp][m1][rg]     = acc_u[1];
        sm.red[0][warp][m1][rg + 8] = acc_u[3];
        sm.red[1][warp][m1][rg]     = acc_g[1];
        sm.red[1][warp][m1][rg + 8] = acc_g[3];
    }
    __syncthreads();

    if (warp < nt && lane < 16) {
        const int tok = warp;
        float su = sm.red[0][0][tok][lane];
        float sg = sm.red[1][0][tok][lane];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            su = __fadd_rn(su, sm.red[0][w][tok][lane]);
            sg = __fadd_rn(sg, sm.red[1][w][tok][lane]);
        }
        dst[(int64_t) tok * stride_col_dst + row0 + lane] = su * ggml_cuda_op_silu_single(sg);
    }
#else
    GGML_UNUSED_VARS(vx_up, vx_gate, vy, dst, ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst);
    NO_DEVICE_CODE;
#endif
}

// Expert-grouped multi-token (2 <= T <= 8) IQ4_XS MoE gate+up+SwiGLU (K=2048).
// Reads each unique active expert's up+gate IQ4_XS weights ONCE from DRAM and decodes nibbles
// ONCE across all tokens routed to that expert; 8 warps/CTA (1 row/warp).
static __global__ __launch_bounds__(256, 4) void mul_mat_vec_q_iq4_xs_moe_grouped_swiglu(
        const void * __restrict__ vx_up, const void * __restrict__ vx_gate,
        const block_q8_1 * __restrict__ vy, const moe_group_table * __restrict__ tbl,
        float * __restrict__ dst,
        const uint32_t nrows_x, const uint32_t n_experts,
        const uint32_t stride_row_x, const uint32_t stride_channel_x,
        const uint32_t stride_col_y, const uint32_t stride_channel_dst,
        const uint32_t stride_col_dst) {
    const int lane = threadIdx.x;
    const int w    = threadIdx.y;
    const int r    = (int) blockIdx.x * 8 + w;
    const int g    = (int) blockIdx.y;

    ggml_cuda_pdl_sync();

    if (r >= (int) nrows_x || g >= tbl->n_groups) {
        return;
    }

    const int32_t expert = tbl->expert_id[g];
    const int beg = tbl->group_off[g];
    const int end = tbl->group_off[g + 1];
    const int cnt = end - beg;

    if (expert < 0 || (uint32_t) expert >= n_experts) {
        if (lane == 0) {
            for (int p = beg; p < end; ++p) {
                const int tok  = tbl->pair_tok[p];
                const int slot = tbl->pair_slot[p];
                dst[(size_t) tok * stride_col_dst + (size_t) slot * stride_channel_dst + r] = 0.0f;
            }
        }
        return;
    }

    const int kbx0 = lane >> 3;
    const int sb   = lane & 7;
    const size_t row_off = (size_t) expert * stride_channel_x + (size_t) r * stride_row_x;
    const block_iq4_xs * up_row   = reinterpret_cast<const block_iq4_xs *>(vx_up)   + row_off;
    const block_iq4_xs * gate_row = reinterpret_cast<const block_iq4_xs *>(vx_gate) + row_off;

    if (cnt == 1) {
        const int tok  = tbl->pair_tok[beg];
        const int slot = tbl->pair_slot[beg];
        const block_q8_1 * y_base = vy + (size_t) tok * stride_col_y;

        const block_iq4_xs * bu0 = up_row   + kbx0;
        const block_iq4_xs * bg0 = gate_row + kbx0;
        const uint2 u0_hdr = *reinterpret_cast<const uint2 *>(bu0);
        const uint2 u0_q01 = reinterpret_cast<const uint2 *>(bu0->qs + 16 * sb)[0];
        const uint2 u0_q23 = reinterpret_cast<const uint2 *>(bu0->qs + 16 * sb)[1];
        const uint2 g0_hdr = *reinterpret_cast<const uint2 *>(bg0);
        const uint2 g0_q01 = reinterpret_cast<const uint2 *>(bg0->qs + 16 * sb)[0];
        const uint2 g0_q23 = reinterpret_cast<const uint2 *>(bg0->qs + 16 * sb)[1];

        const block_q8_1 * y0 = y_base + lane;
        int u0 = get_int_b4(y0->qs, 0), u1 = get_int_b4(y0->qs, 1);
        int u2 = get_int_b4(y0->qs, 2), u3 = get_int_b4(y0->qs, 3);
        int u4 = get_int_b4(y0->qs, 4), u5 = get_int_b4(y0->qs, 5);
        int u6 = get_int_b4(y0->qs, 6), u7 = get_int_b4(y0->qs, 7);
        float d8 = __low2float(y0->ds);

        float acc_u = iq4_xs_dot_subblock_loaded(u0_hdr, u0_q01, u0_q23, sb, u0, u1, u2, u3, u4, u5, u6, u7, d8);

        const block_iq4_xs * bu1 = up_row + (4 + kbx0);
        const uint2 u1_hdr = *reinterpret_cast<const uint2 *>(bu1);
        const uint2 u1_q01 = reinterpret_cast<const uint2 *>(bu1->qs + 16 * sb)[0];
        const uint2 u1_q23 = reinterpret_cast<const uint2 *>(bu1->qs + 16 * sb)[1];

        float acc_g = iq4_xs_dot_subblock_loaded(g0_hdr, g0_q01, g0_q23, sb, u0, u1, u2, u3, u4, u5, u6, u7, d8);

        const block_iq4_xs * bg1 = gate_row + (4 + kbx0);
        const uint2 g1_hdr = *reinterpret_cast<const uint2 *>(bg1);
        const uint2 g1_q01 = reinterpret_cast<const uint2 *>(bg1->qs + 16 * sb)[0];
        const uint2 g1_q23 = reinterpret_cast<const uint2 *>(bg1->qs + 16 * sb)[1];

        const block_q8_1 * y1 = y_base + (32 + lane);
        u0 = get_int_b4(y1->qs, 0); u1 = get_int_b4(y1->qs, 1);
        u2 = get_int_b4(y1->qs, 2); u3 = get_int_b4(y1->qs, 3);
        u4 = get_int_b4(y1->qs, 4); u5 = get_int_b4(y1->qs, 5);
        u6 = get_int_b4(y1->qs, 6); u7 = get_int_b4(y1->qs, 7);
        d8 = __low2float(y1->ds);

        acc_u += iq4_xs_dot_subblock_loaded(u1_hdr, u1_q01, u1_q23, sb, u0, u1, u2, u3, u4, u5, u6, u7, d8);
        acc_g += iq4_xs_dot_subblock_loaded(g1_hdr, g1_q01, g1_q23, sb, u0, u1, u2, u3, u4, u5, u6, u7, d8);

        acc_u = warp_reduce_sum<32>(acc_u);
        acc_g = warp_reduce_sum<32>(acc_g);
        if (lane == 0) {
            dst[(size_t) tok * stride_col_dst + (size_t) slot * stride_channel_dst + r] =
                acc_u * ggml_cuda_op_silu_single(acc_g);
        }
        return;
    }

    // Multi-token path (cnt >= 2): load and decode each IQ4_XS sub-block ONCE across all tokens in the group.
    for (int base = beg; base < end; base += 8) {
        const int c = (end - base) < 8 ? (end - base) : 8;
        int toks[8];
        float acc_u[8] = {};
        float acc_g[8] = {};
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            toks[t] = (t < c) ? tbl->pair_tok[base + t] : 0;
        }

        // Pass 0 & Pass 1
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const block_iq4_xs * bu = up_row   + (pass * 4 + kbx0);
            const block_iq4_xs * bg = gate_row + (pass * 4 + kbx0);
            const uint2 uh = *reinterpret_cast<const uint2 *>(bu);
            const uint2 uq01 = reinterpret_cast<const uint2 *>(bu->qs + 16 * sb)[0];
            const uint2 uq23 = reinterpret_cast<const uint2 *>(bu->qs + 16 * sb)[1];
            const uint2 gh = *reinterpret_cast<const uint2 *>(bg);
            const uint2 gq01 = reinterpret_cast<const uint2 *>(bg->qs + 16 * sb)[0];
            const uint2 gq23 = reinterpret_cast<const uint2 *>(bg->qs + 16 * sb)[1];

            int2 uv0, uv1, uv2, uv3; float ud_sc;
            iq4_xs_decode_subblock(uh, uq01, uq23, sb, uv0, uv1, uv2, uv3, ud_sc);
            int2 gv0, gv1, gv2, gv3; float gd_sc;
            iq4_xs_decode_subblock(gh, gq01, gq23, sb, gv0, gv1, gv2, gv3, gd_sc);

            const int y_off = pass * 32 + lane;
            for (int t = 0; t < c; ++t) {
                const block_q8_1 * yt = vy + (size_t) toks[t] * stride_col_y + y_off;
                acc_u[t] += iq4_xs_dot_decoded(uv0, uv1, uv2, uv3, ud_sc, yt);
                acc_g[t] += iq4_xs_dot_decoded(gv0, gv1, gv2, gv3, gd_sc, yt);
            }
        }

        for (int t = 0; t < c; ++t) {
            const float ru = warp_reduce_sum<32>(acc_u[t]);
            const float rg = warp_reduce_sum<32>(acc_g[t]);
            if (lane == 0) {
                const int slot = tbl->pair_slot[base + t];
                dst[(size_t) toks[t] * stride_col_dst + (size_t) slot * stride_channel_dst + r] =
                    ru * ggml_cuda_op_silu_single(rg);
            }
        }
    }
}
#endif

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// Opt-in for power-limited RTX 3090s. Only the measured Glimmer decode shapes
// use this policy; keep the usual launch sizes for other GPUs and workloads.
static bool glimmer_low_power(int cc) {
    static const bool enabled = [] {
        const char * env = std::getenv("GGML_CUDA_GLIMMER_LOW_POWER");
        return env != nullptr && std::atoi(env) == 1;
    }();
    return enabled && cc == 860;
}

// Four lanes share a Q4_K block. Each lane decodes both 32-value groups
// packed into its 32 bytes and applies the corresponding Q8_1 sums once.
template <int NW, bool paired>
static __global__ __launch_bounds__(NW * 32, 12) void mul_mat_vec_q4_K_t1_vec(
        const void * __restrict__ vx_up, const void * __restrict__ vx_gate,
        const block_q8_1 * __restrict__ vy, float * __restrict__ dst, const int nblk) {
    ggml_cuda_pdl_lc();
    const int row = blockIdx.x;
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid = warp * 32 + lane;
    const int pair = lane & 3;
    const int shift = (pair & 1) * 16;
    float up = 0.0f, gate = 0.0f;
    ggml_cuda_pdl_sync();
#pragma unroll 1
    for (int b = tid / 4; b < nblk; b += NW * 8) {
        const block_q8_1 * y = vy + 8 * b + pair * 2;
        const float2 d0 = __half22float2(y[0].ds);
        const float2 d1 = __half22float2(y[1].ds);
        int lo[8], hi[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            lo[i] = reinterpret_cast<const int *>(y[0].qs)[i];
            hi[i] = reinterpret_cast<const int *>(y[1].qs)[i];
        }
        auto dot = [&](const void * weights) {
            const block_q4_K * x = static_cast<const block_q4_K *>(weights) + (int64_t) row * nblk + b;
            const uint4 h = *reinterpret_cast<const uint4 *>(x);
            half2 dm;
            memcpy(&dm, &h.x, sizeof(dm));
            const float2 d = __half22float2(dm);
            // Groups 4..7 borrow the top two bits of the first eight scale bytes.
            const unsigned scales = pair < 2 ? h.y : ((h.y >> 2) & 0x30303030u) | (h.w & 0x0f0f0f0fu);
            const unsigned mins   = pair < 2 ? h.z : ((h.z >> 2) & 0x30303030u) | ((h.w >> 4) & 0x0f0f0f0fu);
            const unsigned sc = (scales >> shift) & 0x3f3f;
            const unsigned mn = (mins >> shift) & 0x3f3f;
            int l = 0, r = 0;
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                const uint4 v = reinterpret_cast<const uint4 *>(x->qs)[2 * pair + t];
                const unsigned q[4] = { v.x, v.y, v.z, v.w };
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    l = ggml_cuda_dp4a(q[i] & 0x0f0f0f0f, lo[t * 4 + i], l);
                    r = ggml_cuda_dp4a((q[i] >> 4) & 0x0f0f0f0f, hi[t * 4 + i], r);
                }
            }
            const float sd = fmaf(d1.x, (float) (r * (int) (sc >> 8)), d0.x * (l * (int) (sc & 63)));
            const float sm = fmaf(d1.y, (float) (mn >> 8), d0.y * (mn & 63));
            return fmaf(d.x, sd, -d.y * sm);
        };
        up += dot(vx_up);
        if constexpr (paired) {
            gate += dot(vx_gate);
        }
    }
#pragma unroll
    for (int k = 16; k > 0; k >>= 1) {
        up += __shfl_xor_sync(0xffffffffu, up, k);
        if constexpr (paired) {
            gate += __shfl_xor_sync(0xffffffffu, gate, k);
        }
    }
    if constexpr (paired) {
        static_assert(NW == 1, "one warp per SwiGLU row");
        if (lane == 0) {
            dst[row] = up * ggml_cuda_op_silu_single(gate);
        }
    } else {
        static_assert(NW == 2, "two warps per down row");
        __shared__ float sums[2];
        if (lane == 0) {
            sums[warp] = up;
        }
        __syncthreads();
        if (tid == 0) {
            dst[row] = sums[0] + sums[1];
        }
    }
}

// High-occupancy dense Q4_K T=1 fused gate+up+SwiGLU GEMV (4 warps/CTA, 1 row/CTA, __launch_bounds__(128, 4)).
static __global__ __launch_bounds__(128, 4) void mul_mat_vec_q4_K_swiglu_t1_fast(
        const void * __restrict__ vx_up, const void * __restrict__ vx_gate,
        const block_q8_1 * __restrict__ vy,
        float * __restrict__ dst,
        const int n_blk, const int64_t stride_row_up, const int64_t stride_row_gate) {
    ggml_cuda_pdl_lc();
    const int row  = blockIdx.x;
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid  = warp * 32 + lane;
    const int kqs  = 2 * (tid & 15);
    const int kbx0 = tid >> 4;
    const int bq8_offset = 2 * ((kqs >> 1) >> 2);
    const int lane4 = (kqs >> 1) & 3;
    const int j     = bq8_offset >> 1;
    const int jm    = j & 1;
    const uint32_t hi = (uint32_t) -(int32_t) (j >= 2);

    const block_q4_K * up_row   = reinterpret_cast<const block_q4_K *>(vx_up)   + (int64_t) row * stride_row_up;
    const block_q4_K * gate_row = reinterpret_cast<const block_q4_K *>(vx_gate) + (int64_t) row * stride_row_gate;

    ggml_cuda_pdl_sync();

    float su = 0.0f;
    float sg = 0.0f;
    for (int kbx = kbx0; kbx < n_blk; kbx += 8) {
        int u[4];
        float2 ds8[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const block_q8_1 * yb = vy + kbx * 8 + bq8_offset + i;
            ds8[i] = __half22float2(__ldg(&yb->ds));
            const int * q8 = reinterpret_cast<const int *>(yb->qs) + lane4;
            u[2 * i + 0] = __ldg(&q8[0]);
            u[2 * i + 1] = __ldg(&q8[4]);
        }
        auto eval = [&](const block_q4_K * b) -> float {
            const int * q4 = reinterpret_cast<const int *>(b->qs + 16 * bq8_offset + 4 * lane4);
            const int v0 = __ldg(&q4[0]);
            const int v1 = __ldg(&q4[4]);
            const uint16_t * scales = reinterpret_cast<const uint16_t *>(b->scales);
            const uint32_t s0 = __ldg(&scales[jm + 0]);
            const uint32_t s2 = __ldg(&scales[jm + 2]);
            const uint32_t s4 = __ldg(&scales[jm + 4]);
            uint16_t aux[2];
            aux[0] = (uint16_t) (((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
            aux[1] = (uint16_t) (((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
            const uint8_t * sc = reinterpret_cast<const uint8_t *>(aux);
            const uint8_t * m  = sc + 2;
            float sd = 0.0f;
            float sm = 0.0f;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int d = ggml_cuda_dp4a((v1 >> (4 * i)) & 0x0f0f0f0f, u[2 * i + 1],
                              ggml_cuda_dp4a((v0 >> (4 * i)) & 0x0f0f0f0f, u[2 * i + 0], 0));
                sd = fmaf(ds8[i].x, (float) (d * (int) sc[i]), sd);
                sm = fmaf(ds8[i].y, (float) m[i], sm);
            }
            const float2 dm = __half22float2(__ldg(&b->dm));
            return fmaf(dm.x, sd, (-0.25f * dm.y) * sm);
        };
        su += eval(up_row   + kbx);
        sg += eval(gate_row + kbx);
    }

    __shared__ float sr[4][2];
    const bool p0 = (lane & 1) != 0;
    float vr = (p0 ? sg : su) + __shfl_xor_sync(0xffffffffu, p0 ? su : sg, 1);
    vr += __shfl_xor_sync(0xffffffffu, vr, 2);
    vr += __shfl_xor_sync(0xffffffffu, vr, 4);
    vr += __shfl_xor_sync(0xffffffffu, vr, 8);
    vr += __shfl_xor_sync(0xffffffffu, vr, 16);
    const float fu = __shfl_sync(0xffffffffu, vr, 0);
    const float fg = __shfl_sync(0xffffffffu, vr, 1);
    if (lane == 0) {
        sr[warp][0] = fu;
        sr[warp][1] = fg;
    }
    __syncthreads();
    if (warp == 0 && lane == 0) {
        const float tu = (sr[0][0] + sr[1][0]) + (sr[2][0] + sr[3][0]);
        const float tg = (sr[0][1] + sr[1][1]) + (sr[2][1] + sr[3][1]);
        dst[row] = tu * ggml_cuda_op_silu_single(tg);
    }
}
#endif

static void ggml_cuda_mul_mat_vec_q_impl(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion, float post_scale, bool post_silu,
        const ggml_tensor * fp8_marker, const ggml_tensor * conv_prefix = nullptr,
        const ggml_tensor * conv_weight = nullptr, ggml_tensor * conv_state = nullptr,
        const ggml_tensor * fwht_input = nullptr, const ggml_tensor * fwht_signs = nullptr,
        const float * situ_s = nullptr, const float * situ_b = nullptr,
        const ggml_tensor * src1_mul = nullptr) {
    GGML_ASSERT(        src1->type == GGML_TYPE_F32);
    GGML_ASSERT(        dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(!ids || ids->type  == GGML_TYPE_I32); // Optional, used for batched GGML_MUL_MAT_ID.

    GGML_TENSOR_BINARY_OP_LOCALS;

    cudaStream_t stream = ctx.stream();

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(        nb0        == ts_dst);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));

    ggml_moe_cache_route_table x_route, gate_route, down_route;
    const bool x_routed = ids && ggml_moe_cache_route_find(src0->data, x_route);
    GGML_ASSERT(!ids || ne12 <= MMVQ_MAX_BATCH_SIZE || x_routed || (src0->type == GGML_TYPE_NVFP4 && ne12 <= 16));

#if !defined(GGML_USE_HIP)
    if (!fp8_marker && !situ_s && !src1_mul && ggml_cuda_mul_mat_humming_fp8(ctx, src0, src1, ids, dst, fusion)) {
        ggml_cuda_q8_cache_invalidate_range(ctx, dst->data, ggml_cuda_tensor_span_bytes(dst));
        return;
    }
#endif

    const float   * src1_d =       (const float   *) src1->data;
    const int32_t *  ids_d = ids ? (const int32_t *)  ids->data : nullptr;
    float         *  dst_d =       (float         *)  dst->data;

    ggml_cuda_mmvq_fusion_args_device fusion_local{};

    if (post_silu) {
        const bool has_existing_fusion = fusion &&
            (fusion->x_bias || fusion->gate || fusion->gate_bias || fusion->x_scale || fusion->gate_scale);
        const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
        GGML_ASSERT(src0->type == GGML_TYPE_Q8_0 && !ids && dst->ne[1] == 1 && cc == 860);
        GGML_ASSERT(!has_existing_fusion);
    }

    if (fusion) {
        const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
        GGML_ASSERT( !ids || dst->ne[2] <= get_mmvq_mmid_max_batch(src0->type, cc) || x_routed ||
                     (src0->type == GGML_TYPE_NVFP4 && dst->ne[2] <= 16));
        GGML_ASSERT(  ids || dst->ne[1] == 1 ||
                     (src0->type == GGML_TYPE_Q8_0 && dst->ne[1] <= MMVQ_MAX_BATCH_SIZE &&
                      !fusion->x_bias && !fusion->gate_bias && !post_silu));
        // Restrict scale fusion to NVFP4/FP8: checking this at run-time in the prologue is
        // non-negligible for some models such as gpt-oss-20b
        GGML_ASSERT((fusion->x_scale == nullptr && fusion->gate_scale == nullptr) ||
                    src0->type == GGML_TYPE_NVFP4 || src0->type == GGML_TYPE_F8_E4M3);

        if (fusion->shared_up) {
            GGML_ASSERT(ids && fusion->gate && fusion->shared_gate && fusion->shared_dst);
            GGML_ASSERT(!fusion->x_bias && !fusion->gate_bias && !fusion->x_scale && !fusion->gate_scale);
            GGML_ASSERT(ne11 == 1 && ne03 == 1 && ne13 == 1);
            GGML_ASSERT(fusion->shared_up->type == src0->type && fusion->shared_gate->type == src0->type);
            GGML_ASSERT(ggml_are_same_shape(fusion->shared_up, fusion->shared_gate));
            GGML_ASSERT(ggml_is_contiguous(fusion->shared_up) && ggml_is_contiguous(fusion->shared_gate));
            GGML_ASSERT(fusion->shared_up->ne[0] == ne00 && fusion->shared_up->ne[1] == ne01);
            GGML_ASSERT(fusion->shared_up->nb[1] == nb01 && ggml_is_matrix(fusion->shared_up));
            GGML_ASSERT(fusion->shared_dst->type == GGML_TYPE_F32 && ggml_is_contiguous(fusion->shared_dst));
            GGML_ASSERT(fusion->shared_dst->ne[0] == ne0 && fusion->shared_dst->ne[1] == ne2);
            fusion_local.shared_up   = fusion->shared_up->data;
            fusion_local.shared_gate = fusion->shared_gate->data;
            fusion_local.shared_dst  = (float *) fusion->shared_dst->data;
            fusion_local.shared_stride_col_dst = fusion->shared_dst->nb[1] / ts_dst;
        }

        if (fusion->x_bias) {
            GGML_ASSERT(fusion->x_bias->type == GGML_TYPE_F32);
            GGML_ASSERT(fusion->x_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->x_bias->ne[1] == src0->ne[2]);
            fusion_local.x_bias = fusion->x_bias->data;
        }
        if (fusion->gate) {
            GGML_ASSERT(fusion->gate->type == src0->type && ggml_are_same_stride(fusion->gate, src0));
            fusion_local.gate = fusion->gate->data;
        }
        if (fusion->gate_bias) {
            GGML_ASSERT(fusion->gate_bias->type == GGML_TYPE_F32);
            GGML_ASSERT(fusion->gate_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->gate_bias->ne[1] == src0->ne[2]);
            fusion_local.gate_bias = fusion->gate_bias->data;
        }
        if (fusion->x_scale) {
            GGML_ASSERT(ggml_is_contiguous(fusion->x_scale));
            if (src0->type == GGML_TYPE_F8_E4M3) {
                GGML_ASSERT(!ids);
                GGML_ASSERT(fusion->x_scale->type == GGML_TYPE_BF16 || fusion->x_scale->type == GGML_TYPE_F32);
                GGML_ASSERT(ggml_nelements(fusion->x_scale) == src0->ne[1]);
                fusion_local.x_scale_f32 = fusion->x_scale->type == GGML_TYPE_F32;
            } else {
                GGML_ASSERT(fusion->x_scale->type == GGML_TYPE_F32);
                GGML_ASSERT(ggml_nelements(fusion->x_scale) == (ids ? src0->ne[2] : 1));
            }
            fusion_local.x_scale = fusion->x_scale->data;
        }
        if (fusion->gate_scale) {
            GGML_ASSERT(ggml_is_contiguous(fusion->gate_scale));
            if (src0->type == GGML_TYPE_F8_E4M3) {
                GGML_ASSERT(!ids);
                GGML_ASSERT(fusion->gate_scale->type == GGML_TYPE_BF16);
                GGML_ASSERT(ggml_nelements(fusion->gate_scale) == src0->ne[1]);
            } else {
                GGML_ASSERT(fusion->gate_scale->type == GGML_TYPE_F32);
                GGML_ASSERT(ggml_nelements(fusion->gate_scale) == (ids ? src0->ne[2] : 1));
            }
            fusion_local.gate_scale = fusion->gate_scale->data;
        }
        if (fusion->residual) {
            GGML_ASSERT(!ids && fusion->residual->type == GGML_TYPE_F32 &&
                        ggml_is_contiguous(fusion->residual) &&
                        ggml_are_same_shape(fusion->residual, dst));
            fusion_local.residual = static_cast<const float *>(fusion->residual->data);
        }
        fusion_local.glu_op = fusion->glu_op;
        fusion_local.glu_limit = fusion->glu_limit;
    }
    const void * vx_data = src0->data;
    int64_t nrows_x = ne01;
    if (situ_s && situ_b) {
        GGML_ASSERT(ids != nullptr && ne01 == 2 * ne0);
        fusion_local.use_situ = true;
        fusion_local.gate = src0->data;
        vx_data = (const char *) src0->data + ne0 * nb01;
        nrows_x = ne0;
        for (int k = 0; k < 4; ++k) {
            fusion_local.situ_s[k] = situ_s[k];
            fusion_local.situ_b[k] = situ_b[k];
        }
    }
    fusion_local.post_scale = post_scale;
    fusion_local.post_silu  = post_silu;
    fusion_local.prefetch_weights = ggml_cuda_info().devices[ctx.device].cc == GGML_CUDA_CC_BLACKWELL &&
        src0->type == GGML_TYPE_F8_E4M3 && fp8_marker && !ids &&
        ne02 == 1 && ne03 == 1 && ne11 == 1 && ne12 == 1 && ne13 == 1 &&
        ggml_is_contiguous(src0) &&
        ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
    fusion_local.round_scale = fp8_marker != nullptr ||
        (src0->type == GGML_TYPE_NVFP4 && fusion && fusion->residual &&
            ggml_cuda_info().devices[ctx.device].cc == GGML_CUDA_CC_BLACKWELL);

    ggml_moe_stage_bufs stage(ctx.pool());
    if (x_routed) {
        fusion_local.x_route_log = x_route.log;
        const bool gate_routed = fusion && fusion->gate && ggml_moe_cache_route_find(fusion->gate->data, gate_route);
        ggml_moe_tier_resolve(x_route, gate_routed ? &gate_route : nullptr, ids, src1, stream);
        if (gate_routed) {
            fusion_local.gate_route_log = gate_route.log;
            fusion_local.share = ggml_moe_cpu_share_begin(src0, fusion->gate, ids, src1, fusion, stream);
        } else if (!fusion) {
            fusion_local.share = ggml_moe_cpu_share_down(src0, ids, dst);
        }
        fusion_local.x_table = gate_routed ? nullptr : ggml_moe_stage_take(x_route, ids);
        if (!fusion_local.x_table) {
            // the layer's down launch reads the same ids: one copy stages its experts with these
            ggml_moe_stage_mat mats[3];
            mats[0].route = &x_route;
            mats[1].route = gate_routed ? &gate_route : nullptr;
            mats[2].route = gate_routed && x_route.down && ggml_moe_cache_route_find(x_route.down, down_route) ?
                &down_route : nullptr;
            mats[2].ahead = true;
            ggml_moe_stage(stage, mats, 3, ids, 0, fusion_local.share.skip, stream);
            fusion_local.x_table = mats[0].table;
            fusion_local.gate_table = mats[1].table;
        }
    }

    // If src0 is a temporary compute buffer, clear any potential padding.
    if (ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        const size_t size_data  = ggml_nbytes(src0);
        const size_t size_alloc = ggml_backend_buffer_get_alloc_size(src0->buffer, src0);
        if (size_alloc > size_data) {
            GGML_ASSERT(ggml_is_contiguously_allocated(src0));
            GGML_ASSERT(!src0->view_src);
            CUDA_CHECK(cudaMemsetAsync((char *) src0->data + size_data, 0, size_alloc - size_data, stream));
        }
    }

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 12080
    // Fast direct F32 x NVFP4 Blackwell MoE path (ncols_dst <= 8): skips quantize_q8_1 and eliminates idle warps.
    const uintptr_t dst_lo  = (uintptr_t) dst->data;
    const uintptr_t dst_hi  = dst_lo + ggml_nbytes(dst);
    const uintptr_t src1_lo = (uintptr_t) src1->data;
    const uintptr_t src1_hi = src1_lo + ggml_nbytes(src1);
    const bool src1_overlaps_dst = dst_lo < src1_hi && src1_lo < dst_hi;
    const bool nvfp4_swiglu = fusion && fusion->gate && !situ_s &&
            fusion->glu_op == GGML_GLU_OP_SWIGLU &&
            !fusion->x_bias && !fusion->gate_bias && !fusion->residual && !fusion->shared_up;
    if (src0->type == GGML_TYPE_NVFP4 && ids != nullptr && ne2 >= 1 && ne2 <= 16 && ne03 == 1 && ne13 == 1 &&
            !fusion_local.x_table && !fusion_local.share.skip &&
            !src1_mul && !conv_prefix && !fp8_marker && !fwht_input &&
            !fusion_local.post_silu && fusion_local.post_scale == 1.0f &&
            (!fusion || (!fusion->x_bias && !fusion->gate_bias && !fusion->residual && !fusion->shared_up &&
                         (!fusion->gate || situ_s != nullptr || nvfp4_swiglu))) &&
            (!src1_overlaps_dst || ggml_is_contiguous(src1)) &&
            ne00 % QK_NVFP4 == 0 && ((uintptr_t) src1_d & 15) == 0 && (src1->nb[1] & 15) == 0 &&
            (ne12 == 1 || (src1->nb[2] & 15) == 0) &&
            ids->nb[0] == sizeof(int32_t) && (ne2 == 1 || (ids->nb[1] % sizeof(int32_t)) == 0) &&
            ampere_mma_available(ggml_cuda_info().devices[ctx.device].cc)) {
        ggml_cuda_pool_alloc<float> src1_stage(ctx.pool());
        const float * src1_f32 = src1_d;
        if (src1_overlaps_dst) {
            src1_stage.alloc(ggml_nelements(src1));
            CUDA_CHECK(cudaMemcpyAsync(src1_stage.get(), src1_d, ggml_nbytes(src1), cudaMemcpyDeviceToDevice, stream));
            src1_f32 = src1_stage.get();
        }
        const int64_t s01_blk = src0->nb[1] / ts_src0;
        const int64_t s02_blk = src0->nb[2] / ts_src0;
        const int64_t s11_f32 = src1->nb[1] / ts_src1;
        const int64_t s12_f32 = ne12 == 1 ? 0 : (src1->nb[2] / ts_src1);
        const int64_t s1_dst  = dst->nb[1] / ts_dst;
        const int64_t s2_dst  = ne2  == 1 ? 0 : (dst->nb[2]  / ts_dst);
        const int64_t s1_ids  = ne2  == 1 ? 0 : (ids->nb[1]  / sizeof(int32_t));
        const int n_sub = (int) (ne00 / QK_NVFP4_SUB);
        const float * xs = (const float *) fusion_local.x_scale;
        const float * gs = (const float *) fusion_local.gate_scale;
        const bool is_gated = fusion_local.use_situ || nvfp4_swiglu;
        const bool weights_static = ggml_cuda_tensor_is_immutable_weights(src0) &&
                (!fusion || !fusion->gate || ggml_cuda_tensor_is_immutable_weights(fusion->gate));
        const bool allow_bf16_act = !ggml_cuda_mm_requires_f32_act(dst) && (!fusion || !fusion->force_f32_act);
        if (ne2 >= 2 && ne2 <= 16 && ne1 >= 1 && ne1 <= 8 && ne11 == 1 && ne00 >= 256 && (ne00 % 128) == 0 &&
                ne02 <= INT32_MAX && allow_bf16_act && weights_static &&
                ((uintptr_t) vx_data & 7) == 0 && (!is_gated || ((uintptr_t) fusion_local.gate & 7) == 0) &&
                (s01_blk & 1) == 0 && (s02_blk & 1) == 0) {
            const int rows_cta    = is_gated ? 8 : 16;
            const int n_row_tiles = (int) ((nrows_x + rows_cta - 1) / rows_cta);
            const int nslots      = (int) (ne2 * ne1);
            const dim3 grid((unsigned) n_row_tiles, (unsigned) nslots, 1);
            const ggml_cuda_kernel_launch_params params(grid, dim3(32, 4, 1), 0, stream);
            const bool out_bf16_int = (nvfp4_swiglu || fusion_local.use_situ) && fusion && fusion->out_bf16_interleaved &&
                nrows_x >= 128 && (nrows_x % 128) == 0 && ggml_is_contiguous(dst);
            const bool nt2 = (ne2 > 8);
            auto launch_gu_mma = [&](auto act_tag, auto bf16_out_tag) {
                constexpr nvfp4_moe_act ACT = decltype(act_tag)::value;
                constexpr bool OUT_BF16 = decltype(bf16_out_tag)::value;
                if (nt2) {
                    ggml_cuda_kernel_launch((nvfp4_moe_gate_up_t16_mma<ACT, OUT_BF16, 2>), params,
                        vx_data, fusion_local.gate, src1_f32, ids_d, xs, gs, dst_d,
                        (int) ne00, (int) nrows_x, (int) ne02, (int) ne1, (int) ne2,
                        s01_blk, s02_blk, s12_f32, s1_dst, s1_ids, s2_dst,
                        fusion_local.situ_s[0], fusion_local.situ_b[0], fusion_local.situ_s[1], fusion_local.situ_b[1],
                        fusion_local.situ_s[2], fusion_local.situ_b[2], fusion_local.situ_s[3], fusion_local.situ_b[3]);
                } else {
                    ggml_cuda_kernel_launch((nvfp4_moe_gate_up_t8_mma<ACT, OUT_BF16>), params,
                        vx_data, fusion_local.gate, src1_f32, ids_d, xs, gs, dst_d,
                        (int) ne00, (int) nrows_x, (int) ne02, (int) ne1, (int) ne2,
                        s01_blk, s02_blk, s12_f32, s1_dst, s1_ids, s2_dst,
                        fusion_local.situ_s[0], fusion_local.situ_b[0], fusion_local.situ_s[1], fusion_local.situ_b[1],
                        fusion_local.situ_s[2], fusion_local.situ_b[2], fusion_local.situ_s[3], fusion_local.situ_b[3]);
                }
            };
            if (fusion_local.use_situ) {
                if (out_bf16_int) {
                    launch_gu_mma(std::integral_constant<nvfp4_moe_act, NVFP4_MOE_ACT_SITU>{}, std::true_type{});
                } else {
                    launch_gu_mma(std::integral_constant<nvfp4_moe_act, NVFP4_MOE_ACT_SITU>{}, std::false_type{});
                }
            } else if (nvfp4_swiglu) {
                if (out_bf16_int) {
                    launch_gu_mma(std::integral_constant<nvfp4_moe_act, NVFP4_MOE_ACT_SWIGLU>{}, std::true_type{});
                } else {
                    launch_gu_mma(std::integral_constant<nvfp4_moe_act, NVFP4_MOE_ACT_SWIGLU>{}, std::false_type{});
                }
            } else {
                launch_gu_mma(std::integral_constant<nvfp4_moe_act, NVFP4_MOE_ACT_NONE>{}, std::false_type{});
            }
            ggml_cuda_q8_cache_invalidate_range(ctx, dst->data, ggml_cuda_tensor_span_bytes(dst));
            ctx.last_nvfp4_moe_gemv_dst    = dst;
            ctx.last_nvfp4_moe_gemv_stream = ctx.curr_stream_no;
            if (out_bf16_int) {
                ctx.last_nvfp4_moe_bf16_dst = dst;
            }
            return;
        }
        auto launch_nvfp4 = [&](auto subwarp_tag, auto act_tag) {
            constexpr int SW = decltype(subwarp_tag)::value;
            constexpr nvfp4_moe_act ACT = decltype(act_tag)::value;
            constexpr int RPB = 128 / SW;
            const dim3 grid((unsigned) ((nrows_x + RPB - 1) / RPB), (unsigned) ne1, (unsigned) ne2);
            const ggml_cuda_kernel_launch_params params(grid, dim3(128, 1, 1), 0, stream);
            ggml_cuda_kernel_launch(nvfp4_moe_gemv_f32<SW, ACT>, params,
                vx_data, fusion_local.gate, src1_f32, ids_d, xs, gs, dst_d,
                (int) ne00, (int) nrows_x, (int) ne11,
                (int) s01_blk, (int) s02_blk, (int) s11_f32, (int) s1_dst,
                (int) s1_ids, (int) s12_f32, (int) s2_dst,
                fusion_local.situ_s[0], fusion_local.situ_b[0], fusion_local.situ_s[1], fusion_local.situ_b[1],
                fusion_local.situ_s[2], fusion_local.situ_b[2], fusion_local.situ_s[3], fusion_local.situ_b[3],
                weights_static);
        };
        if (fusion_local.use_situ) {
            if (n_sub % 16 == 0 && ne00 >= 2048) {
                launch_nvfp4(std::integral_constant<int, 16>{}, std::integral_constant<nvfp4_moe_act, NVFP4_MOE_ACT_SITU>{});
            } else if (n_sub % 8 == 0) {
                launch_nvfp4(std::integral_constant<int, 8>{}, std::integral_constant<nvfp4_moe_act, NVFP4_MOE_ACT_SITU>{});
            } else {
                launch_nvfp4(std::integral_constant<int, 4>{}, std::integral_constant<nvfp4_moe_act, NVFP4_MOE_ACT_SITU>{});
            }
        } else if (nvfp4_swiglu) {
            if (n_sub % 32 == 0 && ne00 >= 2048) {
                launch_nvfp4(std::integral_constant<int, 32>{}, std::integral_constant<nvfp4_moe_act, NVFP4_MOE_ACT_SWIGLU>{});
            } else if (n_sub % 16 == 0 && ne00 >= 2048) {
                launch_nvfp4(std::integral_constant<int, 16>{}, std::integral_constant<nvfp4_moe_act, NVFP4_MOE_ACT_SWIGLU>{});
            } else if (n_sub % 8 == 0) {
                launch_nvfp4(std::integral_constant<int, 8>{}, std::integral_constant<nvfp4_moe_act, NVFP4_MOE_ACT_SWIGLU>{});
            } else {
                launch_nvfp4(std::integral_constant<int, 4>{}, std::integral_constant<nvfp4_moe_act, NVFP4_MOE_ACT_SWIGLU>{});
            }
        } else {
            if (n_sub % 16 == 0 && ne00 >= 2048) {
                launch_nvfp4(std::integral_constant<int, 16>{}, std::integral_constant<nvfp4_moe_act, NVFP4_MOE_ACT_NONE>{});
            } else if (n_sub % 8 == 0) {
                launch_nvfp4(std::integral_constant<int, 8>{}, std::integral_constant<nvfp4_moe_act, NVFP4_MOE_ACT_NONE>{});
            } else {
                launch_nvfp4(std::integral_constant<int, 4>{}, std::integral_constant<nvfp4_moe_act, NVFP4_MOE_ACT_NONE>{});
            }
        }
        ggml_cuda_q8_cache_invalidate_range(ctx, dst->data, ggml_cuda_tensor_span_bytes(dst));
        ctx.last_nvfp4_moe_gemv_dst    = dst;
        ctx.last_nvfp4_moe_gemv_stream = ctx.curr_stream_no;
        return;
    }
#endif

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool(), ne13*ne12 * ne11*ne10_padded * sizeof(block_q8_1)/QK8_1);

    // Shared-quantize cache: reuse an earlier quantization when the same src1 tensor is
    // consumed again in this graph eval with the same layout (see q8_cache in common.cuh).
    // The layout depends on src0->type only through the IQ4_XS swizzle. ConvRot, the fp8
    // marker and FWHT paths use different quantizers and stay uncached, as does MUL_MAT_ID.
    const size_t q8_bytes = ne13*ne12 * ne11*ne10_padded * sizeof(block_q8_1)/QK8_1;
    const bool q8_eligible = !conv_prefix && (ids == nullptr || ggml_is_contiguous(src1)) &&
        !fp8_marker && !fwht_input && !src1_mul && src1->buffer != nullptr;
    const bool q8_cacheable = q8_eligible && ggml_cuda_q8_cacheable(ctx, q8_bytes);
    const bool q8_readable  = q8_eligible && ggml_cuda_q8_cacheable_read(ctx, q8_bytes);
    ggml_backend_cuda_context::q8_cache_entry * qe =
        q8_readable ? ggml_cuda_q8_cache_find(ctx, src1, src0->type, q8_bytes, ne10_padded) : nullptr;
    char * src1_q8_1_d = nullptr;      // cache buffer to write/read (hit or claim), else nullptr
    bool q8_hit = false;               // entry already holds this quantization: skip quantize
    if (qe != nullptr) {
        qe->last_use = ++ctx.q8_cache.tick;
        src1_q8_1_d = qe->ptr;
        q8_hit      = true;
        if (ctx.curr_stream_no == 1) {
            ctx.q8_cache.aux_pinned_ptr = qe->ptr;
        }
    } else if (q8_cacheable) {
        src1_q8_1_d = ggml_cuda_q8_cache_claim(ctx, src1, src0->type, q8_bytes, ne10_padded);
    }

#if !defined(GGML_USE_HIP)
    if (fp8_marker) {
        GGML_ASSERT(src0->type == GGML_TYPE_F8_E4M3 && !ids && ggml_is_contiguous(src1));
        GGML_ASSERT(fp8_marker->type == GGML_TYPE_I32 && ggml_nelements(fp8_marker) == 1 &&
                    ggml_is_contiguous(fp8_marker));
        quantize_row_fp8_q8_1_cuda(src1_d, static_cast<const int32_t *>(fp8_marker->data),
            src1_q8_1.get(), ne10, ne10_padded, ne11*ne12*ne13, stream);
    } else
#else
    GGML_ASSERT(fp8_marker == nullptr);
#endif
    if (fwht_input) {
        GGML_ASSERT(!ids && !fp8_marker && ne10 == ne10_padded);
        ggml_cuda_fwht_q8_1(ctx, fwht_input, fwht_signs, src1_q8_1.get());
    } else if (src1_mul) {
        GGML_ASSERT(src1_mul->type == GGML_TYPE_F32 && ggml_are_same_shape(src1, src1_mul) &&
                    ggml_are_same_stride(src1, src1_mul));
        const int64_t s11 = src1->nb[1] / ts_src1;
        const int64_t s12 = src1->nb[2] / ts_src1;
        const int64_t s13 = src1->nb[3] / ts_src1;
        quantize_row_q8_1_mul_cuda(src1_d, (const float *) src1_mul->data, src1_q8_1.get(), src0->type,
            ne10, s11, s12, s13, ne10_padded, ne11, ne12, ne13, stream);
    } else if (!q8_hit) {
        const int64_t s11 = src1->nb[1] / ts_src1;
        const int64_t s12 = src1->nb[2] / ts_src1;
        const int64_t s13 = src1->nb[3] / ts_src1;
        char * const q8_dst = src1_q8_1_d != nullptr ? src1_q8_1_d : src1_q8_1.get();
        quantize_row_q8_1_cuda(src1_d, nullptr, q8_dst, src0->type, ne10, s11, s12, s13, ne10_padded, ne11, ne12, ne13, stream);
    }
    char * const act_q8 = src1_q8_1_d != nullptr ? src1_q8_1_d : src1_q8_1.get();
    // If dst overwrites any live q8_cache source range (e.g. in-place / reused dead buffer), invalidate it now.
    ggml_cuda_q8_cache_invalidate_range(ctx, dst->data, ggml_cuda_tensor_span_bytes(dst));
    if (fusion && fusion->shared_dst != nullptr) {
        ggml_cuda_q8_cache_invalidate_range(ctx, fusion->shared_dst->data, ggml_cuda_tensor_span_bytes(fusion->shared_dst));
    }

    int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s11 = ne10_padded / QK8_1;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    const int64_t s12 = ne11*s11;
    const int64_t s13 = ne12*s12;

    if (src0->type == GGML_TYPE_F8_E4M3) {
        GGML_ASSERT(ne00 % QK8_1 == 0);
        GGML_ASSERT(s01 % QK8_1 == 0 && s02 % QK8_1 == 0 && s03 % QK8_1 == 0);
        s01 /= QK8_1;
        s02 /= QK8_1;
        s03 /= QK8_1;
    }

    // For MUL_MAT_ID the memory layout is different than for MUL_MAT:
    const int64_t ncols_dst          = ids ? ne2  : ne1;
    const int64_t nchannels_y        = ids ? ne11 : ne12;
    const int64_t nchannels_dst      = ids ? ne1  : ne2;
    const int64_t stride_col_dst     = ids ? s2   : s1;
    const int64_t stride_col_y       = ids ? s12  : s11;
    const int64_t stride_channel_dst = ids ? s1   : s2;
    const int64_t stride_channel_y   = ids ? s11  : s12;

    const int64_t ids_stride = ids ? ids->nb[1] / ggml_type_size(ids->type) : 0;

    if (conv_prefix) {
        GGML_ASSERT(src0->type == GGML_TYPE_F8_E4M3 && fp8_marker && fusion &&
                    !ids && ne11 == 1 && ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1 &&
                    ne00 >= 2048 && ne00 % 128 == 0 &&
                    ggml_cuda_info().devices[ctx.device].cc == GGML_CUDA_CC_BLACKWELL);
        fusion_local.conv_prefix = static_cast<const float *>(conv_prefix->data);
        fusion_local.conv_weight = static_cast<const float *>(conv_weight->data);
        fusion_local.conv_state = static_cast<float *>(conv_state->data);
        const auto launch = ggml_cuda_kernel_launch_params(dim3(ne01, 1, 1), dim3(32, 4, 1), 0, stream);
        ggml_cuda_kernel_launch(mul_mat_vec_q<GGML_TYPE_F8_E4M3, 1, true, false, false, 0, false, true>,
            launch, src0->data, act_q8, static_cast<const int32_t *>(nullptr), fusion_local, dst_d,
            uint32_t(ne00), uint32_t(ne01), init_fastdiv_values(1), uint32_t(s01), uint32_t(s11), uint32_t(s1),
            init_fastdiv_values(1), uint32_t(s02), uint32_t(s12), uint32_t(s2),
            init_fastdiv_values(1), uint32_t(s03), uint32_t(s13), uint32_t(s3), uint32_t(0));
        return;
    }

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 12080
    // Expert-grouped Q8_0 dp4a MoE path for speculative verify (2 <= T <= 8): reads each unique active
    // expert's Q8_0 weights ONCE across all tokens routed to it, keeping SITU fusion intact.
    if (src0->type == GGML_TYPE_Q8_0 && ids != nullptr &&
            ncols_dst >= 2 && ncols_dst <= 8 && nchannels_dst * ncols_dst <= 64 &&
            ne03 == 1 && ne13 == 1 && ne00 % QK8_0 == 0 &&
            !fusion_local.x_table && !fusion_local.share.skip &&
            !fusion_local.x_bias && !fusion_local.gate_bias && !fusion_local.residual && !fusion_local.shared_up &&
            fusion_local.post_scale == 1.0f && !fusion_local.post_silu &&
            (!fusion_local.gate || fusion_local.use_situ) &&
            ids->nb[0] == sizeof(int32_t) && (ids->nb[1] % sizeof(int32_t)) == 0) {
        ggml_cuda_pool_alloc<moe_group_table> grp_tbl(ctx.pool(), 1);
        const ggml_cuda_kernel_launch_params gp(dim3(1, 1, 1), dim3(32, 1, 1), 0, stream);
        ggml_cuda_kernel_launch(moe_group_ids_kernel, gp,
            ids_d, (int) nchannels_dst, (int) ncols_dst, (int) ids_stride, grp_tbl.get());
        constexpr int SW = 8;
        constexpr int RPB = 128 / SW;
        const dim3 grid((unsigned) ((nrows_x + RPB - 1) / RPB), (unsigned) (nchannels_dst * ncols_dst), 1);
        const ggml_cuda_kernel_launch_params params(grid, dim3(128, 1, 1), 0, stream);
        const float * xs = (const float *) fusion_local.x_scale;
        const float * gs = (const float *) fusion_local.gate_scale;
        if (fusion_local.use_situ) {
            ggml_cuda_kernel_launch(q8_0_moe_grouped_dp4a<SW, true>, params,
                vx_data, fusion_local.gate, reinterpret_cast<const block_q8_1 *>(act_q8), grp_tbl.get(), xs, gs, dst_d,
                (int) ne00, (int) nrows_x, (int) nchannels_y,
                (int) s01, (int) s02, (int) stride_channel_y, (int) stride_channel_dst,
                (int) stride_col_y, (int) stride_col_dst,
                fusion_local.situ_s[0], fusion_local.situ_b[0], fusion_local.situ_s[1], fusion_local.situ_b[1],
                fusion_local.situ_s[2], fusion_local.situ_b[2], fusion_local.situ_s[3], fusion_local.situ_b[3]);
        } else {
            ggml_cuda_kernel_launch(q8_0_moe_grouped_dp4a<SW, false>, params,
                vx_data, fusion_local.gate, reinterpret_cast<const block_q8_1 *>(act_q8), grp_tbl.get(), xs, gs, dst_d,
                (int) ne00, (int) nrows_x, (int) nchannels_y,
                (int) s01, (int) s02, (int) stride_channel_y, (int) stride_channel_dst,
                (int) stride_col_y, (int) stride_col_dst,
                0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f);
        }
        return;
    }
#endif

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    // Fast single-token & expert-grouped IQ4_XS MoE gate+up+SwiGLU paths (K=2048): zero SMEM, zero spills,
    // 100% occupancy (48 warps/SM) with rolling 2-in-flight weight pipelining on L1/L2-cached act_q8.
    {
        const int dev_cc   = ggml_cuda_info().devices[ctx.device].cc;
        const int dev_warp = ggml_cuda_info().devices[ctx.device].warp_size;
        static const bool iq4xs_q8_en = [] {
            const char * e = std::getenv("GGML_CUDA_IQ4XS_Q8");
            return e == nullptr || std::atoi(e) != 0;
        }();
        static const bool shexp_q8_fast_en = [] {
            const char * e = std::getenv("GGML_CUDA_SHEXP_Q8_FAST");
            return e == nullptr || std::atoi(e) != 0;
        }();
        // Fast INT8 Tensor Core Q8_0 fused gate+up+SwiGLU for T=2..8 (shared expert: 2.2x faster than DP4A).
        if (shexp_q8_fast_en && GGML_CUDA_CC_IS_NVIDIA(dev_cc) && ampere_mma_available(dev_cc) && dev_warp == 32 &&
                src0->type == GGML_TYPE_Q8_0 && ids == nullptr &&
                !x_routed && !fusion_local.x_table && !fusion_local.share.skip &&
                fusion != nullptr && fusion->gate != nullptr && fusion->gate->type == GGML_TYPE_Q8_0 &&
                fusion->glu_op == GGML_GLU_OP_SWIGLU && fusion->glu_limit == 0.0f &&
                !fusion->x_bias && !fusion->gate_bias && !fusion->x_scale && !fusion->gate_scale &&
                !fusion->shared_up && !fusion->residual &&
                !situ_s && !conv_prefix && !fp8_marker &&
                !post_silu && post_scale == 1.0f &&
                ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1 &&
                (s01 % 8) == 0 && (src0->nb[1] % ts_src0) == 0 &&
                ((uintptr_t) vx_data & 15) == 0 && ((uintptr_t) fusion_local.gate & 15) == 0 &&
                ncols_dst >= 2 && ncols_dst <= 8 && (ne00 % 256) == 0 && (nrows_x % 16) == 0) {
            const ggml_cuda_kernel_launch_params p(dim3((unsigned) (nrows_x / 16)), dim3(32, 8), 0, stream);
            auto run_sh = [&](auto kernel) {
                ggml_cuda_kernel_launch(kernel, p,
                    vx_data, fusion_local.gate, reinterpret_cast<const block_q8_1 *>(act_q8), dst_d,
                    (int) ne00, (int) nrows_x, (int64_t) s01, (int) stride_col_y, (int64_t) stride_col_dst);
            };
            switch (ncols_dst) {
                case 2: run_sh(shexp_gate_up_swiglu_q8_0_mma<2>); break;
                case 3: run_sh(shexp_gate_up_swiglu_q8_0_mma<3>); break;
                case 4: run_sh(shexp_gate_up_swiglu_q8_0_mma<4>); break;
                case 5: run_sh(shexp_gate_up_swiglu_q8_0_mma<5>); break;
                case 6: run_sh(shexp_gate_up_swiglu_q8_0_mma<6>); break;
                case 7: run_sh(shexp_gate_up_swiglu_q8_0_mma<7>); break;
                case 8: run_sh(shexp_gate_up_swiglu_q8_0_mma<8>); break;
                default: break;
            }
            return;
        }
        if (GGML_CUDA_CC_IS_NVIDIA(dev_cc) && dev_cc >= GGML_CUDA_CC_AMPERE && dev_warp == 32 &&
                src0->type == GGML_TYPE_IQ4_XS && ids != nullptr &&
                !x_routed && !fusion_local.x_table && !fusion_local.share.skip &&
                fusion != nullptr && fusion->gate != nullptr && fusion->gate->type == GGML_TYPE_IQ4_XS &&
                fusion->glu_op == GGML_GLU_OP_SWIGLU && fusion->glu_limit == 0.0f &&
                !fusion->x_bias && !fusion->gate_bias && !fusion->x_scale && !fusion->gate_scale &&
                !fusion->shared_up && !fusion->residual &&
                !situ_s && !conv_prefix && !fp8_marker &&
                !post_silu && post_scale == 1.0f &&
                ne00 == 2048 && nrows_x > 0 && (nrows_x % 8) == 0 && ne03 == 1 && ne13 == 1 &&
                ne11 == 1 && ne12 == 1 && ne2 == 1 && ne1 >= 1 && ne1 <= 16 &&
                ggml_is_contiguous(dst) &&
                ((uintptr_t) vx_data & 7) == 0 && ((uintptr_t) fusion_local.gate & 7) == 0 &&
                (src0->nb[1] % ts_src0) == 0 && (src0->nb[2] % ts_src0) == 0 &&
                ids->nb[0] == sizeof(int32_t)) {
            const size_t dst_q8_bytes = (size_t) ne1 * (size_t) (nrows_x / QK8_1) * sizeof(block_q8_1);
            if (iq4xs_q8_en && (nrows_x % 32) == 0 && (nrows_x % MATRIX_ROW_PADDING) == 0 &&
                    ggml_cuda_q8_cacheable(ctx, dst_q8_bytes)) {
                block_q8_1 * dst_q8 = reinterpret_cast<block_q8_1 *>(
                    ggml_cuda_q8_cache_claim_raw(ctx, dst->data, ggml_cuda_tensor_span_bytes(dst),
                        GGML_TYPE_Q4_K, dst_q8_bytes, nrows_x));
                const dim3 grid((unsigned) (nrows_x / 32), (unsigned) ne1, 1);
                const ggml_cuda_kernel_launch_params params(grid, dim3(32, 16, 1), 0, stream);
                ggml_cuda_kernel_launch(mul_mat_vec_q_iq4_xs_moe_gate_up_swiglu_t1_q8, params,
                    vx_data, fusion_local.gate, reinterpret_cast<const block_q8_1 *>(act_q8), ids_d, dst_d, dst_q8,
                    (uint32_t) nrows_x, (uint32_t) ne02,
                    (uint32_t) s01, (uint32_t) s02, (uint32_t) s1);
                return;
            }
            const dim3 grid((unsigned) (nrows_x / 8), (unsigned) ne1, 1);
            const ggml_cuda_kernel_launch_params params(grid, dim3(32, 8, 1), 0, stream);
            ggml_cuda_kernel_launch(mul_mat_vec_q_iq4_xs_moe_gate_up_swiglu_t1, params,
                vx_data, fusion_local.gate, reinterpret_cast<const block_q8_1 *>(act_q8), ids_d, dst_d,
                (uint32_t) nrows_x, (uint32_t) ne02,
                (uint32_t) s01, (uint32_t) s02, (uint32_t) s1);
            return;
        }
        // Expert-grouped multi-token (2 <= T <= 8) IQ4_XS MoE gate+up+SwiGLU path (K=2048).
        if (GGML_CUDA_CC_IS_NVIDIA(dev_cc) && dev_cc >= GGML_CUDA_CC_AMPERE && dev_warp == 32 &&
                src0->type == GGML_TYPE_IQ4_XS && ids != nullptr &&
                !x_routed && !fusion_local.x_table && !fusion_local.share.skip &&
                fusion != nullptr && fusion->gate != nullptr && fusion->gate->type == GGML_TYPE_IQ4_XS &&
                fusion->glu_op == GGML_GLU_OP_SWIGLU && fusion->glu_limit == 0.0f &&
                !fusion->x_bias && !fusion->gate_bias && !fusion->x_scale && !fusion->gate_scale &&
                !fusion->shared_up && !fusion->residual &&
                !situ_s && !conv_prefix && !fp8_marker &&
                !post_silu && post_scale == 1.0f &&
                ne00 == 2048 && nrows_x > 0 && (nrows_x % 8) == 0 && ne03 == 1 && ne13 == 1 &&
                ne11 == 1 && ne12 == ncols_dst && ncols_dst >= 2 && ncols_dst <= 8 && nchannels_dst >= 1 &&
                nchannels_dst * ncols_dst <= 64 &&
                ((uintptr_t) vx_data & 7) == 0 && ((uintptr_t) fusion_local.gate & 7) == 0 &&
                (src0->nb[1] % ts_src0) == 0 && (src0->nb[2] % ts_src0) == 0 &&
                ids->nb[0] == sizeof(int32_t) && (ids->nb[1] % sizeof(int32_t)) == 0) {
            const moe_group_table * cached_tbl = ggml_cuda_moe_group_table_lookup(
                ctx, ids_d, (int) nchannels_dst, (int) ncols_dst, ids_stride, /*invalidate=*/ false);
            ggml_cuda_pool_alloc<moe_group_table> grp_tbl(ctx.pool());
            const moe_group_table * tbl_ptr = cached_tbl;
            if (tbl_ptr == nullptr) {
                grp_tbl.alloc(1);
                const ggml_cuda_kernel_launch_params gp(dim3(1, 1, 1), dim3(32, 1, 1), 0, stream);
                ggml_cuda_kernel_launch(moe_group_ids_kernel, gp,
                    ids_d, (int) nchannels_dst, (int) ncols_dst, (int) ids_stride, grp_tbl.get());
                tbl_ptr = grp_tbl.get();
            }
            const dim3 grid((unsigned) (nrows_x / 8), (unsigned) (nchannels_dst * ncols_dst), 1);
            const ggml_cuda_kernel_launch_params params(grid, dim3(32, 8, 1), 0, stream);
            ggml_cuda_kernel_launch(mul_mat_vec_q_iq4_xs_moe_grouped_swiglu, params,
                vx_data, fusion_local.gate, reinterpret_cast<const block_q8_1 *>(act_q8), tbl_ptr, dst_d,
                (uint32_t) nrows_x, (uint32_t) ne02,
                (uint32_t) s01, (uint32_t) s02,
                (uint32_t) stride_col_y, (uint32_t) stride_channel_dst, (uint32_t) stride_col_dst);
            return;
        }
        const bool glimmer_q4 = src0->type == GGML_TYPE_Q4_K && glimmer_low_power(dev_cc) &&
                dev_warp == 32 && !ids && !situ_s && !conv_prefix && !fp8_marker &&
                !post_silu && post_scale == 1.0f && !fwht_input && !src1_mul &&
                ne11 == 1 && ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1 &&
                ggml_is_contiguous(src0) && ggml_is_contiguous(dst) && ((uintptr_t) vx_data & 15) == 0;
        if (glimmer_q4 && !fusion && ne00 == 19968 && nrows_x == 6656) {
            const ggml_cuda_kernel_launch_params p(dim3((unsigned) nrows_x), dim3(32, 2), 0, stream);
            ggml_cuda_kernel_launch(mul_mat_vec_q4_K_t1_vec<2, false>, p, vx_data, (const void *) nullptr,
                reinterpret_cast<const block_q8_1 *>(act_q8), dst_d, (int) (ne00 / QK_K));
            return;
        }
        // High-occupancy dense Q4_K T=1 fused gate+up+SwiGLU fast path (sm_80+, 4 warps/CTA, __launch_bounds__(128, 4)).
        static const bool dense_t1_fast_en = [] {
            const char * e = std::getenv("GGML_CUDA_DENSE_T1_FAST");
            return e == nullptr || std::atoi(e) != 0;
        }();
        if (dense_t1_fast_en && GGML_CUDA_CC_IS_NVIDIA(dev_cc) && dev_cc >= GGML_CUDA_CC_AMPERE && dev_warp == 32 &&
                src0->type == GGML_TYPE_Q4_K && ids == nullptr &&
                !x_routed && !fusion_local.x_table && !fusion_local.share.skip &&
                fusion != nullptr && fusion->gate != nullptr && fusion->gate->type == GGML_TYPE_Q4_K &&
                fusion->glu_op == GGML_GLU_OP_SWIGLU && fusion->glu_limit == 0.0f &&
                !fusion->x_bias && !fusion->gate_bias && !fusion->x_scale && !fusion->gate_scale &&
                !fusion->shared_up && !fusion->residual &&
                !situ_s && !conv_prefix && !fp8_marker && !post_silu && post_scale == 1.0f &&
                ncols_dst == 1 && ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1 &&
                nchannels_dst == 1 && ne3 == 1 &&
                ne00 >= 2048 && (ne00 % QK_K) == 0 && (src0->nb[1] % ts_src0) == 0 &&
                (fusion->gate->nb[1] % ts_src0) == 0 && ggml_is_contiguous(dst)) {
            if (glimmer_q4 && ne00 == 6656 && (nrows_x == 19968 || nrows_x == 9984) &&
                    ggml_is_contiguous(fusion->gate) && ((uintptr_t) fusion_local.gate & 15) == 0) {
                const ggml_cuda_kernel_launch_params p(dim3((unsigned) nrows_x), dim3(32), 0, stream);
                ggml_cuda_kernel_launch(mul_mat_vec_q4_K_t1_vec<1, true>, p, vx_data, fusion_local.gate,
                    reinterpret_cast<const block_q8_1 *>(act_q8), dst_d, (int) (ne00 / QK_K));
                return;
            }
            const int n_blk = (int) (ne00 / QK_K);
            const int64_t s01_gate = (int64_t) (fusion->gate->nb[1] / ts_src0);
            const ggml_cuda_kernel_launch_params p(dim3((unsigned) nrows_x, 1, 1), dim3(32, 4, 1), 0, stream);
            ggml_cuda_kernel_launch(mul_mat_vec_q4_K_swiglu_t1_fast, p,
                vx_data, fusion_local.gate, reinterpret_cast<const block_q8_1 *>(act_q8), dst_d,
                n_blk, (int64_t) s01, s01_gate);
            return;
        }
    }
#endif

    mul_mat_vec_q_switch_type(
        vx_data, src0->type, act_q8, ids_d, fusion_local, dst_d, ne00,
        nrows_x,           ncols_dst,     s01, stride_col_y,     stride_col_dst,
        ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
        ne03,              ne3,           s03, s13,              s3,               ids_stride, stream);
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// 1-CTA-per-token shared-expert gate sigmoid scalar (T=1..8): computes sg_out[tok] = sigmoid(dot(shgate_w, shgate_x[tok])).
// Used by Q4_K fast MoE down_reduce when shexp_out was not prescaled on the aux stream.
template <bool SHEXP_BF16>
static __global__ __launch_bounds__(256, 1) void shexp_gate_scalar_t1(
        const void * __restrict__ shgate_w,
        const float * __restrict__ shgate_x,
        float * __restrict__ sg_out,
        const int ncols_gate,
        const int64_t stride_shgate_x) {
    const int tok  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int ncols2 = ncols_gate >> 1;
    const float2 * x2 = reinterpret_cast<const float2 *>(shgate_x + (int64_t) tok * stride_shgate_x);
    float sum_g = 0.0f;
    for (int col2 = tid; col2 < ncols2; col2 += 256) {
        float2 tw;
        if constexpr (SHEXP_BF16) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
            tw = __bfloat1622float2(reinterpret_cast<const nv_bfloat162 *>(shgate_w)[col2]);
#else
            const nv_bfloat162 hv = reinterpret_cast<const nv_bfloat162 *>(shgate_w)[col2];
            tw = make_float2(__bfloat162float(hv.x), __bfloat162float(hv.y));
#endif
        } else {
            tw = reinterpret_cast<const float2 *>(shgate_w)[col2];
        }
        const float2 tx = x2[col2];
        sum_g = fmaf(tw.x, tx.x, sum_g);
        sum_g = fmaf(tw.y, tx.y, sum_g);
    }
    sum_g = warp_reduce_sum<32>(sum_g);
    __shared__ float s_w[8];
    if (lane == 0) {
        s_w[warp] = sum_g;
    }
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            tot += s_w[w];
        }
        sg_out[tok] = 1.0f / (1.0f + expf(-tot));
    }
}

// Pipelined Q4_K MoE down_reduce (T=1..8, K=512, E=8) reading pre-quantized q8_1 activations (L1/L2 hit).
// RPB=4 rows/CTA (512*T CTAs, 48 warps/SM on 3090 -> 100% SM occupancy), 144 B SMEM, zero register spills,
// rolling 2-row weight pipelining, batched warp reductions, and 16-lane coalesced HC epilogue.
template <bool HAS_SHEXP, bool HAS_HC_POST>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < GGML_CUDA_CC_AMPERE
static __global__ __launch_bounds__(256, 4) void mul_mat_vec_q_moe_down_reduce_q4k_k512_t1(
#else
static __global__ __launch_bounds__(256, 6) void mul_mat_vec_q_moe_down_reduce_q4k_k512_t1(
#endif
        const void * __restrict__ vx, const block_q8_1 * __restrict__ vy,
        const int32_t * __restrict__ ids,
        const float * __restrict__ expert_scale, const float * __restrict__ weights,
        const float * __restrict__ shexp_out, const float * __restrict__ shexp_scale,
        const float * __restrict__ hc_res,
        const float * __restrict__ hc_inj, float * __restrict__ dst,
        const uint32_t nrows_x, const uint32_t n_experts,
        const uint32_t stride_row_x, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_col_y,
        const uint32_t ids_stride, const int64_t stride_shexp_out,
        const int64_t hc_inj_sp0, const int64_t hc_inj_sp1, const float hc_inj_scale) {
    constexpr int RPB = 4;

    const int row0 = (int) blockIdx.x * RPB;
    const int tok  = (int) blockIdx.y;
    const int lane = threadIdx.x;
    const int e    = threadIdx.y;

    __shared__ float s_exp[8][RPB];
    __shared__ float s_pv[4];

    ggml_cuda_pdl_sync();

    if constexpr (HAS_HC_POST) {
        if (e == 0 && lane < 4) {
            const float pv_raw = hc_inj[(int64_t) lane * hc_inj_sp0 + (int64_t) tok * hc_inj_sp1];
            const float scaled = __fmaf_rn(hc_inj_scale, pv_raw, 0.0f);
            s_pv[lane] = __fmaf_rn(2.0f, 1.0f / (1.0f + expf(-scaled)), 0.0f);
        }
    }

    const int32_t expert = ids[(size_t) tok * ids_stride + e];
    if (expert >= 0 && (uint32_t) expert < n_experts) {
        const int kbx        = lane >> 4;
        const int l          = lane & 15;
        const int bq8_offset = (l >> 2) << 1;
        const int b0         = 8 * kbx + bq8_offset;
        const int q8_w       = l & 3;
        const int j          = l >> 2;
        const int jm         = j & 1;
        const uint32_t hi    = (uint32_t) -(int32_t) (j >= 2);
        const int q4_off     = 16 * bq8_offset + 4 * q8_w;

        const block_q4_K * bq4_base = reinterpret_cast<const block_q4_K *>(vx) +
            (size_t) expert * stride_channel_x + (size_t) row0 * stride_row_x + kbx;

        // Issue rows 0..1 DRAM loads up front.
        const block_q4_K * bq0 = bq4_base;
        const block_q4_K * bq1 = bq4_base + stride_row_x;
        const int * q4_0 = reinterpret_cast<const int *>(bq0->qs + q4_off);
        const int * q4_1 = reinterpret_cast<const int *>(bq1->qs + q4_off);
        int v0_0 = q4_0[0], v0_1 = q4_0[4];
        int v1_0 = q4_1[0], v1_1 = q4_1[4];
        const uint16_t * sc0p = reinterpret_cast<const uint16_t *>(bq0->scales);
        const uint16_t * sc1p = reinterpret_cast<const uint16_t *>(bq1->scales);
        const uint32_t r0_s0 = sc0p[jm + 0], r0_s2 = sc0p[jm + 2], r0_s4 = sc0p[jm + 4];
        const uint32_t r1_s0 = sc1p[jm + 0], r1_s2 = sc1p[jm + 2], r1_s4 = sc1p[jm + 4];
        const half2 dm0 = bq0->dm;
        const half2 dm1 = bq1->dm;

        // Load this lane's L1/L2-cached q8_1 activations ONCE into 6 registers for all RPB=4 rows.
        const block_q8_1 * ye = vy + (size_t) tok * stride_col_y + (size_t) e * stride_channel_y + b0;
        int u[4];
        u[0] = get_int_b4(ye[0].qs, q8_w + 0);
        u[1] = get_int_b4(ye[0].qs, q8_w + 4);
        u[2] = get_int_b4(ye[1].qs, q8_w + 0);
        u[3] = get_int_b4(ye[1].qs, q8_w + 4);
        float d8[2];
        d8[0] = __low2float(ye[0].ds);
        d8[1] = __low2float(ye[1].ds);

        auto dot_row = [&](int va, int vb, uint32_t s0, uint32_t s2, uint32_t s4, half2 dm) -> float {
            int v[2] = {va, vb};
            uint16_t aux[2];
            aux[0] = (uint16_t) (((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
            aux[1] = (uint16_t) (((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
            const uint8_t * sc = reinterpret_cast<const uint8_t *>(aux);
            const uint8_t * m  = sc + 2;
            return vec_dot_q4_K_q8_1_impl_vmmq(v, u, sc, m, dm, d8);
        };

        float tr0 = dot_row(v0_0, v0_1, r0_s0, r0_s2, r0_s4, dm0);

        // Rolling preload of row 2 (reuses dead row-0 registers).
        const block_q4_K * bq2 = bq4_base + 2 * (size_t) stride_row_x;
        const int * q4_2 = reinterpret_cast<const int *>(bq2->qs + q4_off);
        int v2_0 = q4_2[0], v2_1 = q4_2[4];
        const uint16_t * sc2p = reinterpret_cast<const uint16_t *>(bq2->scales);
        const uint32_t r2_s0 = sc2p[jm + 0], r2_s2 = sc2p[jm + 2], r2_s4 = sc2p[jm + 4];
        const half2 dm2 = bq2->dm;

        float tr1 = dot_row(v1_0, v1_1, r1_s0, r1_s2, r1_s4, dm1);

        // Rolling preload of row 3 (reuses dead row-1 registers).
        const block_q4_K * bq3 = bq4_base + 3 * (size_t) stride_row_x;
        const int * q4_3 = reinterpret_cast<const int *>(bq3->qs + q4_off);
        int v3_0 = q4_3[0], v3_1 = q4_3[4];
        const uint16_t * sc3p = reinterpret_cast<const uint16_t *>(bq3->scales);
        const uint32_t r3_s0 = sc3p[jm + 0], r3_s2 = sc3p[jm + 2], r3_s4 = sc3p[jm + 4];
        const half2 dm3 = bq3->dm;

        float tr2 = dot_row(v2_0, v2_1, r2_s0, r2_s2, r2_s4, dm2);
        float tr3 = dot_row(v3_0, v3_1, r3_s0, r3_s2, r3_s4, dm3);

        const size_t w_idx = (size_t) tok * 8 + e;
        const float sc_e = expert_scale ? expert_scale[w_idx] : 1.0f;
        const float wt   = weights[w_idx];

        tr0 = warp_reduce_sum<32>(tr0);
        tr1 = warp_reduce_sum<32>(tr1);
        tr2 = warp_reduce_sum<32>(tr2);
        tr3 = warp_reduce_sum<32>(tr3);

        if (lane == 0) {
            s_exp[e][0] = __fmul_rn(__fmul_rn(tr0, sc_e), wt);
            s_exp[e][1] = __fmul_rn(__fmul_rn(tr1, sc_e), wt);
            s_exp[e][2] = __fmul_rn(__fmul_rn(tr2, sc_e), wt);
            s_exp[e][3] = __fmul_rn(__fmul_rn(tr3, sc_e), wt);
        }
    } else {
        if (lane < RPB) {
            s_exp[e][lane] = 0.0f;
        }
    }
    __syncthreads();

    if (e == 0) {
        float sum = 0.0f;
        if (lane < RPB) {
            sum = s_exp[0][lane];
#pragma unroll
            for (int j = 1; j < 8; ++j) {
                sum = __fadd_rn(sum, s_exp[j][lane]);
            }
            if constexpr (HAS_SHEXP) {
                float sv = shexp_out[(int64_t) tok * stride_shexp_out + row0 + lane];
                if (shexp_scale != nullptr) {
                    sv = __fmul_rn(sv, shexp_scale[tok]);
                }
                sum = __fadd_rn(sum, sv);
            }
        }
        if constexpr (HAS_HC_POST) {
            const int r = lane & 3;
            const int c = lane >> 2;
            const float sum_r = __shfl_sync(0xffffffffu, sum, r);
            if (lane < 16) {
                const int64_t idx = (int64_t) (row0 + r) + (int64_t) nrows_x * ((int64_t) c + 4 * (int64_t) tok);
                dst[idx] = __fadd_rn(hc_res[idx], __fmul_rn(sum_r, s_pv[c]));
            }
        } else {
            if (lane < RPB) {
                dst[(int64_t) tok * nrows_x + row0 + lane] = sum;
            }
        }
    }
}

// 16-warp zero-bar.sync INT8 Tensor Core (mma.m16n8k32.s8) expert-grouped Q4_K MoE down_reduce (2 <= nt <= 8).
// Grid: dim3(nrows_x/16) = 128 CTAs x 512 threads (16 independent warps, 36 KB static SMEM, ZERO bar.sync!).
// 8-warp 1-stage cp.async.cg.16 INT8 Tensor Core (mma.m16n8k32.s8) Q4_K MoE down+reduce (5 <= T <= 8, K=512).
// 18 KB static SMEM (8 warps x 144 uint4s) leaves 110 KB L1 for y_q8, fully unrolled j=0..3 + bit-unpacked uint4 headers (STACK:0).
template <int nt, bool HAS_SHEXP, bool HAS_HC_POST>
static __global__ __launch_bounds__(256, 2) void mul_mat_vec_q_moe_down_reduce_q4k_k512_grouped_mma(
        const void * __restrict__ vx, const block_q8_1 * __restrict__ vy,
        const moe_group_table * __restrict__ tbl,
        const float * __restrict__ expert_scale, const float * __restrict__ weights,
        const float * __restrict__ shexp_out, const float * __restrict__ shexp_scale,
        const float * __restrict__ hc_res,
        const float * __restrict__ hc_inj, float * __restrict__ dst,
        const uint32_t nrows_x, const uint32_t n_experts,
        const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_col_y,
        const int64_t stride_shexp_out,
        const int64_t hc_inj_sp0, const int64_t hc_inj_sp1, const float hc_inj_scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int U4_BLK = (16 * (int) sizeof(block_q4_K)) / 16; // 144 uint4s = 2,304 B
    union Smem {
        uint4 w[8][U4_BLK];    // 18,432 B
        float red[8][nt][16];  // <= 4,096 B
    };
    __shared__ __align__(16) Smem sm;
    __shared__ float s_pv[nt][4];

    ggml_cuda_pdl_sync();

    const int lane = threadIdx.x; // 0..31
    const int warp = threadIdx.y; // 0..7
    const int rg   = lane >> 2;   // 0..7
    const int tl   = lane & 3;    // 0..3
    const int row0 = (int) blockIdx.x * 16;

    if constexpr (HAS_HC_POST) {
        if (warp < nt && lane < 4) {
            const float pv_raw = hc_inj[(int64_t) lane * hc_inj_sp0 + (int64_t) warp * hc_inj_sp1];
            const float scaled = __fmaf_rn(hc_inj_scale, pv_raw, 0.0f);
            s_pv[warp][lane] = __fmaf_rn(2.0f, 1.0f / (1.0f + expf(-scaled)), 0.0f);
        }
    }

    float acc_a[nt], acc_b[nt];
#pragma unroll
    for (int t = 0; t < nt; ++t) {
        acc_a[t] = 0.0f;
        acc_b[t] = 0.0f;
    }

    auto q4k_sc_u4 = [](const uint4 & h, int sb) -> float {
        if (sb < 4) { return (float) ((h.y >> (8 * sb)) & 63u); }
        const int k = sb - 4;
        return (float) (((h.w >> (8 * k)) & 0x0Fu) | (((h.y >> (8 * k + 6)) & 0x03u) << 4));
    };
    auto q4k_mn_u4 = [](const uint4 & h, int sb) -> float {
        if (sb < 4) { return (float) ((h.z >> (8 * sb)) & 63u); }
        const int k = sb - 4;
        return (float) (((h.w >> (8 * k + 4)) & 0x0Fu) | (((h.z >> (8 * k + 6)) & 0x03u) << 4));
    };

    const int ng = tbl->n_groups;
    const int n_work = ng * 2;
    const block_q4_K * vx_q4 = reinterpret_cast<const block_q4_K *>(vx);
    const uint32_t sm_dst = ggml_cuda_cvta_generic_to_shared(sm.w[warp]);

    for (int wi = warp; wi < n_work; wi += 8) {
        const int g   = wi >> 1;
        const int kbx = wi & 1;
        const int32_t expert = tbl->expert_id[g];
        if (expert < 0 || (uint32_t) expert >= n_experts) {
            continue;
        }
        const block_q4_K * exp_base = vx_q4 + (size_t) expert * stride_channel_x + (size_t) row0 * 2u + kbx;
        __syncwarp();
#ifdef CP_ASYNC_AVAILABLE
#pragma unroll
        for (int o = lane; o < U4_BLK; o += 32) {
            const int r  = (o * 57) >> 9; // exact o / 9 for o in 0..143
            const int c9 = o - r * 9;
            const uint4 * src = reinterpret_cast<const uint4 *>(exp_base + r * 2) + c9;
            cp_async_cg_16<0>(sm_dst + (uint32_t) o * 16u, src);
        }
        cp_async_wait_all();
#else
#pragma unroll
        for (int o = lane; o < U4_BLK; o += 32) {
            const int r  = (o * 57) >> 9;
            const int c9 = o - r * 9;
            sm.w[warp][o] = __ldg(reinterpret_cast<const uint4 *>(exp_base + r * 2) + c9);
        }
#endif
        __syncwarp();

        const uint8_t * pa = reinterpret_cast<const uint8_t *>(sm.w[warp]) + rg * (int) sizeof(block_q4_K);
        const uint8_t * pb = pa + 8 * (int) sizeof(block_q4_K);
        const uint4 ha = *reinterpret_cast<const uint4 *>(pa);
        const uint4 hb = *reinterpret_cast<const uint4 *>(pb);
        const float2 dma = __half22float2(*reinterpret_cast<const half2 *>(&ha.x));
        const float2 dmb = __half22float2(*reinterpret_cast<const half2 *>(&hb.x));

        const int off0 = tbl->group_off[g];
        const int off1 = tbl->group_off[g + 1];

        for (int p0 = off0; p0 < off1; p0 += 8) {
            const int cnt = (off1 - p0 < 8) ? (off1 - p0) : 8;
            const block_q8_1 * y_rg = nullptr;
            if (rg < cnt) {
                const int tok_r  = tbl->pair_tok[p0 + rg];
                const int slot_r = tbl->pair_slot[p0 + rg];
                y_rg = vy + (size_t) tok_r * stride_col_y + (size_t) slot_r * stride_channel_y + kbx * 8;
            }
            const int c0 = 2 * tl;
            const int c1 = 2 * tl + 1;
            int tok_c0 = -1, tok_c1 = -1;
            float w_c0 = 0.0f, w_c1 = 0.0f;
            const block_q8_1 * y_c0 = nullptr;
            const block_q8_1 * y_c1 = nullptr;
            if (c0 < cnt) {
                tok_c0 = tbl->pair_tok[p0 + c0];
                const int slot_c0 = tbl->pair_slot[p0 + c0];
                y_c0 = vy + (size_t) tok_c0 * stride_col_y + (size_t) slot_c0 * stride_channel_y + kbx * 8;
                const size_t wi_e = (size_t) tok_c0 * 8u + (size_t) slot_c0;
                w_c0 = (expert_scale ? __ldg(expert_scale + wi_e) : 1.0f) * __ldg(weights + wi_e);
            }
            if (c1 < cnt) {
                tok_c1 = tbl->pair_tok[p0 + c1];
                const int slot_c1 = tbl->pair_slot[p0 + c1];
                y_c1 = vy + (size_t) tok_c1 * stride_col_y + (size_t) slot_c1 * stride_channel_y + kbx * 8;
                const size_t wi_e = (size_t) tok_c1 * 8u + (size_t) slot_c1;
                w_c1 = (expert_scale ? __ldg(expert_scale + wi_e) : 1.0f) * __ldg(weights + wi_e);
            }

            float sum_d[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int sb0 = 2 * j;
                const int sb1 = 2 * j + 1;
                const uint32_t qa0 = *reinterpret_cast<const uint32_t *>(pa + 16 + 32 * j + tl * 4);
                const uint32_t qa1 = *reinterpret_cast<const uint32_t *>(pa + 16 + 32 * j + 16 + tl * 4);
                const uint32_t qb0 = *reinterpret_cast<const uint32_t *>(pb + 16 + 32 * j + tl * 4);
                const uint32_t qb1 = *reinterpret_cast<const uint32_t *>(pb + 16 + 32 * j + 16 + tl * 4);

                {
                    const uint32_t bx0 = y_rg ? (uint32_t) __ldg(reinterpret_cast<const int *>(y_rg[sb0].qs) + tl)     : 0u;
                    const uint32_t bx1 = y_rg ? (uint32_t) __ldg(reinterpret_cast<const int *>(y_rg[sb0].qs) + 4 + tl) : 0u;
                    const uint32_t a_op[4] = {
                        qa0 & 0x0F0F0F0Fu, qb0 & 0x0F0F0F0Fu,
                        qa1 & 0x0F0F0F0Fu, qb1 & 0x0F0F0F0Fu
                    };
                    int32_t d_int[4] = { 0, 0, 0, 0 };
                    mmvq_mma_m16n8k32_s8(d_int, a_op, bx0, bx1);
                    const float2 ds0 = y_c0 ? __half22float2(__ldg(&y_c0[sb0].ds)) : make_float2(0.0f, 0.0f);
                    const float2 ds1 = y_c1 ? __half22float2(__ldg(&y_c1[sb0].ds)) : make_float2(0.0f, 0.0f);
                    const float s_a = dma.x * q4k_sc_u4(ha, sb0);
                    const float s_b = dmb.x * q4k_sc_u4(hb, sb0);
                    const float m_a = -dma.y * q4k_mn_u4(ha, sb0);
                    const float m_b = -dmb.y * q4k_mn_u4(hb, sb0);
                    sum_d[0] = fmaf(s_a * ds0.x, (float) d_int[0], fmaf(m_a, ds0.y, sum_d[0]));
                    sum_d[1] = fmaf(s_a * ds1.x, (float) d_int[1], fmaf(m_a, ds1.y, sum_d[1]));
                    sum_d[2] = fmaf(s_b * ds0.x, (float) d_int[2], fmaf(m_b, ds0.y, sum_d[2]));
                    sum_d[3] = fmaf(s_b * ds1.x, (float) d_int[3], fmaf(m_b, ds1.y, sum_d[3]));
                }
                {
                    const uint32_t bx0 = y_rg ? (uint32_t) __ldg(reinterpret_cast<const int *>(y_rg[sb1].qs) + tl)     : 0u;
                    const uint32_t bx1 = y_rg ? (uint32_t) __ldg(reinterpret_cast<const int *>(y_rg[sb1].qs) + 4 + tl) : 0u;
                    const uint32_t a_op[4] = {
                        (qa0 >> 4) & 0x0F0F0F0Fu, (qb0 >> 4) & 0x0F0F0F0Fu,
                        (qa1 >> 4) & 0x0F0F0F0Fu, (qb1 >> 4) & 0x0F0F0F0Fu
                    };
                    int32_t d_int[4] = { 0, 0, 0, 0 };
                    mmvq_mma_m16n8k32_s8(d_int, a_op, bx0, bx1);
                    const float2 ds0 = y_c0 ? __half22float2(__ldg(&y_c0[sb1].ds)) : make_float2(0.0f, 0.0f);
                    const float2 ds1 = y_c1 ? __half22float2(__ldg(&y_c1[sb1].ds)) : make_float2(0.0f, 0.0f);
                    const float s_a = dma.x * q4k_sc_u4(ha, sb1);
                    const float s_b = dmb.x * q4k_sc_u4(hb, sb1);
                    const float m_a = -dma.y * q4k_mn_u4(ha, sb1);
                    const float m_b = -dmb.y * q4k_mn_u4(hb, sb1);
                    sum_d[0] = fmaf(s_a * ds0.x, (float) d_int[0], fmaf(m_a, ds0.y, sum_d[0]));
                    sum_d[1] = fmaf(s_a * ds1.x, (float) d_int[1], fmaf(m_a, ds1.y, sum_d[1]));
                    sum_d[2] = fmaf(s_b * ds0.x, (float) d_int[2], fmaf(m_b, ds0.y, sum_d[2]));
                    sum_d[3] = fmaf(s_b * ds1.x, (float) d_int[3], fmaf(m_b, ds1.y, sum_d[3]));
                }
            }

            const float va0 = sum_d[0] * w_c0;
            const float va1 = sum_d[1] * w_c1;
            const float vb0 = sum_d[2] * w_c0;
            const float vb1 = sum_d[3] * w_c1;
#pragma unroll
            for (int tt = 0; tt < nt; ++tt) {
                if (tok_c0 == tt) { acc_a[tt] += va0; acc_b[tt] += vb0; }
                if (tok_c1 == tt) { acc_a[tt] += va1; acc_b[tt] += vb1; }
            }
        }
    }

    __syncthreads();
#pragma unroll
    for (int t = 0; t < nt; ++t) {
        float sa = acc_a[t];
        float sb = acc_b[t];
        sa += __shfl_xor_sync(0xffffffffu, sa, 2, 4);
        sa += __shfl_xor_sync(0xffffffffu, sa, 1, 4);
        sb += __shfl_xor_sync(0xffffffffu, sb, 2, 4);
        sb += __shfl_xor_sync(0xffffffffu, sb, 1, 4);
        if (tl == 0) {
            sm.red[warp][t][rg]     = sa;
            sm.red[warp][t][rg + 8] = sb;
        }
    }
    __syncthreads();

    if (warp < nt && lane < 16) {
        const int tok = warp;
        float sum = sm.red[0][tok][lane];
#pragma unroll
        for (int jj = 1; jj < 8; ++jj) {
            sum = __fadd_rn(sum, sm.red[jj][tok][lane]);
        }
        if constexpr (HAS_SHEXP) {
            float sv = shexp_out[(int64_t) tok * stride_shexp_out + row0 + lane];
            if (shexp_scale != nullptr) {
                sv = __fmul_rn(sv, shexp_scale[tok]);
            }
            sum = __fadd_rn(sum, sv);
        }
        if constexpr (HAS_HC_POST) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int64_t idx = (int64_t) (row0 + lane) + (int64_t) nrows_x * ((int64_t) c + 4 * (int64_t) tok);
                dst[idx] = __fadd_rn(hc_res[idx], __fmul_rn(sum, s_pv[tok][c]));
            }
        } else {
            dst[(int64_t) tok * nrows_x + row0 + lane] = sum;
        }
    }
#else
    GGML_UNUSED_VARS(vx, vy, tbl, expert_scale, weights, shexp_out, shexp_scale, hc_res, hc_inj, dst,
                     nrows_x, n_experts, stride_channel_x, stride_channel_y, stride_col_y,
                     stride_shexp_out, hc_inj_sp0, hc_inj_sp1, hc_inj_scale);
    NO_DEVICE_CODE;
#endif
}

// Expert-grouped pipelined Q4_K MoE down_reduce (2 <= nt <= 8, K=512, E=8):
// RPB=2 rows/CTA (1024 CTAs x 8 warps), reads each unique active expert's Q4_K weights ONCE across all
// tokens sharing it (reusing moe_group_table from router top-k), accumulates into pure-register acc[nt][2]
// with zero atomics and packed butterfly reductions for nt=4 and nt=8.
template <int nt, bool HAS_SHEXP, bool HAS_HC_POST>
static __global__ __launch_bounds__(256, 4) void mul_mat_vec_q_moe_down_reduce_q4k_k512_grouped(
        const void * __restrict__ vx, const block_q8_1 * __restrict__ vy,
        const moe_group_table * __restrict__ tbl,
        const float * __restrict__ expert_scale, const float * __restrict__ weights,
        const float * __restrict__ shexp_out, const float * __restrict__ shexp_scale,
        const float * __restrict__ hc_res,
        const float * __restrict__ hc_inj, float * __restrict__ dst,
        const uint32_t nrows_x, const uint32_t n_experts,
        const uint32_t stride_row_x, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_col_y,
        const int64_t stride_shexp_out,
        const int64_t hc_inj_sp0, const int64_t hc_inj_sp1, const float hc_inj_scale) {
    constexpr int RPB = 2;

    const int row0 = (int) blockIdx.x * RPB;
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;

    __shared__ float s_exp[8][nt][RPB];
    __shared__ float s_pv[nt][4];

    ggml_cuda_pdl_sync();

    if constexpr (HAS_HC_POST) {
        if (warp < nt && lane < 4) {
            const float pv_raw = hc_inj[(int64_t) lane * hc_inj_sp0 + (int64_t) warp * hc_inj_sp1];
            const float scaled = __fmaf_rn(hc_inj_scale, pv_raw, 0.0f);
            s_pv[warp][lane] = __fmaf_rn(2.0f, 1.0f / (1.0f + expf(-scaled)), 0.0f);
        }
    }

    const int kbx        = lane >> 4;
    const int l          = lane & 15;
    const int bq8_offset = (l >> 2) << 1;
    const int b0         = 8 * kbx + bq8_offset;
    const int q8_w       = l & 3;
    const int j          = l >> 2;
    const int jm         = j & 1;
    const uint32_t hi    = (uint32_t) -(int32_t) (j >= 2);
    const int q4_off     = 16 * bq8_offset + 4 * q8_w;

    float acc[nt][RPB];
#pragma unroll
    for (int t = 0; t < nt; ++t) {
        acc[t][0] = 0.0f;
        acc[t][1] = 0.0f;
    }

    const int ng = tbl->n_groups;
    for (int g = warp; g < ng; g += 8) {
        const int32_t expert = tbl->expert_id[g];
        if (expert < 0 || (uint32_t) expert >= n_experts) {
            continue;
        }
        const int off0 = tbl->group_off[g];
        const int off1 = tbl->group_off[g + 1];

        const block_q4_K * bq0 = reinterpret_cast<const block_q4_K *>(vx) +
            (size_t) expert * stride_channel_x + (size_t) row0 * stride_row_x + kbx;
        const block_q4_K * bq1 = bq0 + stride_row_x;

        // Issue both rows' DRAM loads together to hide memory latency.
        const int * q4_0 = reinterpret_cast<const int *>(bq0->qs + q4_off);
        const int * q4_1 = reinterpret_cast<const int *>(bq1->qs + q4_off);
        const int v0[2] = { q4_0[0], q4_0[4] };
        const int v1[2] = { q4_1[0], q4_1[4] };
        const uint16_t * sc0p = reinterpret_cast<const uint16_t *>(bq0->scales);
        const uint16_t * sc1p = reinterpret_cast<const uint16_t *>(bq1->scales);
        const uint32_t r0_s0 = sc0p[jm + 0], r0_s2 = sc0p[jm + 2], r0_s4 = sc0p[jm + 4];
        const uint32_t r1_s0 = sc1p[jm + 0], r1_s2 = sc1p[jm + 2], r1_s4 = sc1p[jm + 4];
        const half2 dm0 = bq0->dm;
        const half2 dm1 = bq1->dm;

        uint16_t aux0[2];
        aux0[0] = (uint16_t) (((r0_s0 & 0x3f3f) & ~hi) | ((((r0_s4 >> 0) & 0x0f0f) | ((r0_s0 & 0xc0c0) >> 2)) & hi));
        aux0[1] = (uint16_t) (((r0_s2 & 0x3f3f) & ~hi) | ((((r0_s4 >> 4) & 0x0f0f) | ((r0_s2 & 0xc0c0) >> 2)) & hi));
        uint16_t aux1[2];
        aux1[0] = (uint16_t) (((r1_s0 & 0x3f3f) & ~hi) | ((((r1_s4 >> 0) & 0x0f0f) | ((r1_s0 & 0xc0c0) >> 2)) & hi));
        aux1[1] = (uint16_t) (((r1_s2 & 0x3f3f) & ~hi) | ((((r1_s4 >> 4) & 0x0f0f) | ((r1_s2 & 0xc0c0) >> 2)) & hi));
        const uint8_t * sc0 = reinterpret_cast<const uint8_t *>(aux0);
        const uint8_t * sc1 = reinterpret_cast<const uint8_t *>(aux1);

        for (int p = off0; p < off1; ++p) {
            const int tok  = tbl->pair_tok[p];
            const int slot = tbl->pair_slot[p];
            const block_q8_1 * ye = vy + (size_t) tok * stride_col_y + (size_t) slot * stride_channel_y + b0;
            int u[4];
            u[0] = get_int_b4(ye[0].qs, q8_w + 0);
            u[1] = get_int_b4(ye[0].qs, q8_w + 4);
            u[2] = get_int_b4(ye[1].qs, q8_w + 0);
            u[3] = get_int_b4(ye[1].qs, q8_w + 4);
            float d8[2];
            d8[0] = __low2float(ye[0].ds);
            d8[1] = __low2float(ye[1].ds);

            const size_t w_idx = (size_t) tok * 8 + slot;
            const float w_eff  = (expert_scale ? expert_scale[w_idx] : 1.0f) * weights[w_idx];
            const float d0     = vec_dot_q4_K_q8_1_impl_vmmq(v0, u, sc0, sc0 + 2, dm0, d8) * w_eff;
            const float d1     = vec_dot_q4_K_q8_1_impl_vmmq(v1, u, sc1, sc1 + 2, dm1, d8) * w_eff;

#pragma unroll
            for (int tt = 0; tt < nt; ++tt) {
                if (tok == tt) {
                    acc[tt][0] += d0;
                    acc[tt][1] += d1;
                }
            }
        }
    }

    if constexpr (nt == 4) {
        const bool p0 = (lane & 1) != 0;
        const bool p1 = (lane & 2) != 0;
#pragma unroll
        for (int r = 0; r < RPB; ++r) {
            const float v0 = (p0 ? acc[1][r] : acc[0][r]) + __shfl_xor_sync(0xffffffffu, p0 ? acc[0][r] : acc[1][r], 1);
            const float v1 = (p0 ? acc[3][r] : acc[2][r]) + __shfl_xor_sync(0xffffffffu, p0 ? acc[2][r] : acc[3][r], 1);
            float vr = (p1 ? v1 : v0) + __shfl_xor_sync(0xffffffffu, p1 ? v0 : v1, 2);
            vr += __shfl_xor_sync(0xffffffffu, vr, 4);
            vr += __shfl_xor_sync(0xffffffffu, vr, 8);
            vr += __shfl_xor_sync(0xffffffffu, vr, 16);
            if (lane < 4) {
                s_exp[warp][lane][r] = vr;
            }
        }
    } else if constexpr (nt == 8) {
        const bool p0 = (lane & 1) != 0;
        const bool p1 = (lane & 2) != 0;
        const bool p2 = (lane & 4) != 0;
#pragma unroll
        for (int r = 0; r < RPB; ++r) {
            const float v0 = (p0 ? acc[1][r] : acc[0][r]) + __shfl_xor_sync(0xffffffffu, p0 ? acc[0][r] : acc[1][r], 1);
            const float v1 = (p0 ? acc[3][r] : acc[2][r]) + __shfl_xor_sync(0xffffffffu, p0 ? acc[2][r] : acc[3][r], 1);
            const float v2 = (p0 ? acc[5][r] : acc[4][r]) + __shfl_xor_sync(0xffffffffu, p0 ? acc[4][r] : acc[5][r], 1);
            const float v3 = (p0 ? acc[7][r] : acc[6][r]) + __shfl_xor_sync(0xffffffffu, p0 ? acc[6][r] : acc[7][r], 1);
            const float w0 = (p1 ? v1 : v0) + __shfl_xor_sync(0xffffffffu, p1 ? v0 : v1, 2);
            const float w1 = (p1 ? v3 : v2) + __shfl_xor_sync(0xffffffffu, p1 ? v2 : v3, 2);
            float vr = (p2 ? w1 : w0) + __shfl_xor_sync(0xffffffffu, p2 ? w0 : w1, 4);
            vr += __shfl_xor_sync(0xffffffffu, vr, 8);
            vr += __shfl_xor_sync(0xffffffffu, vr, 16);
            if (lane < 8) {
                s_exp[warp][lane][r] = vr;
            }
        }
    } else {
#pragma unroll
        for (int t = 0; t < nt; ++t) {
#pragma unroll
            for (int r = 0; r < RPB; ++r) {
                const float s = warp_reduce_sum<32>(acc[t][r]);
                if (lane == 0) {
                    s_exp[warp][t][r] = s;
                }
            }
        }
    }
    __syncthreads();

    if (warp < nt) {
        const int tok = warp;
        float sum = 0.0f;
        if (lane < RPB) {
            sum = s_exp[0][tok][lane];
#pragma unroll
            for (int jj = 1; jj < 8; ++jj) {
                sum = __fadd_rn(sum, s_exp[jj][tok][lane]);
            }
            if constexpr (HAS_SHEXP) {
                float sv = shexp_out[(int64_t) tok * stride_shexp_out + row0 + lane];
                if (shexp_scale != nullptr) {
                    sv = __fmul_rn(sv, shexp_scale[tok]);
                }
                sum = __fadd_rn(sum, sv);
            }
        }
        if constexpr (HAS_HC_POST) {
            const int r = lane & 1;
            const int c = lane >> 1;
            const float sum_r = __shfl_sync(0xffffffffu, sum, r);
            if (lane < 8) {
                const int64_t idx = (int64_t) (row0 + r) + (int64_t) nrows_x * ((int64_t) c + 4 * (int64_t) tok);
                dst[idx] = __fadd_rn(hc_res[idx], __fmul_rn(sum_r, s_pv[tok][c]));
            }
        } else {
            if (lane < RPB) {
                dst[(int64_t) tok * nrows_x + row0 + lane] = sum;
            }
        }
    }
}
#endif

template <ggml_type type, int nwarps_per_expert>
static __global__ void mul_mat_vec_q_moe_down_reduce_kernel(
        const void * __restrict__ vx, const void * __restrict__ vy,
        const int32_t * __restrict__ ids,
        const float * __restrict__ expert_scale, const float * __restrict__ weights,
        const void * __restrict__ shgate_w, const float * __restrict__ shgate_x,
        const float * shexp_out, const float * hc_res, const float * __restrict__ hc_inj,
        float * dst,
        const uint32_t ncols_x, const uint32_t nrows_x, const uint32_t n_experts, const int n_expert_used,
        const uint3 nchannels_y, const uint32_t stride_row_x,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y,
        const uint32_t stride_col_y, const uint32_t ids_stride,
        const bool shgate_bf16, const int64_t stride_shgate_x, const int64_t stride_shexp_out,
        const int64_t hc_inj_sp0, const int64_t hc_inj_sp1, const float hc_inj_scale) {
    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);
    constexpr int blocks_per_iter = vdr * nwarps_per_expert * warp_size / qi;
    constexpr int RPB = 4;

    const int row0   = blockIdx.x * RPB;
    const int tok    = blockIdx.y;
    const int e      = threadIdx.y / nwarps_per_expert;
    const int warp_e = threadIdx.y % nwarps_per_expert;
    const int tid_e  = warp_e * warp_size + threadIdx.x;
    const int tid    = threadIdx.y * warp_size + threadIdx.x;
    const int nwarps_total = n_expert_used * nwarps_per_expert;
    const int blocks_per_row_x = ncols_x / qk;

    __shared__ float s_exp[8][RPB];
    __shared__ float s_shgate[16];
    __shared__ float s_pv[4];
    [[maybe_unused]] __shared__ float tmp_shared[nwarps_per_expert > 1 ? 8 : 1][nwarps_per_expert > 1 ? (nwarps_per_expert - 1) : 1][RPB][warp_size];

    ggml_cuda_pdl_sync();

    if (shgate_w != nullptr) {
        const int n_threads = nwarps_total * warp_size;
        const int ncols2 = (int) (nrows_x / 2);
        const float2 * x2 = reinterpret_cast<const float2 *>(shgate_x + (int64_t) tok * stride_shgate_x);
        float sum_g = 0.0f;
        if (shgate_bf16) {
            const nv_bfloat162 * w2 = reinterpret_cast<const nv_bfloat162 *>(shgate_w);
            for (int col2 = tid; col2 < ncols2; col2 += n_threads) {
                const float2 tw = __bfloat1622float2(w2[col2]);
                const float2 tx = x2[col2];
                ggml_cuda_mad(sum_g, tw.x, tx.x);
                ggml_cuda_mad(sum_g, tw.y, tx.y);
            }
        } else {
            const float2 * w2 = reinterpret_cast<const float2 *>(shgate_w);
            for (int col2 = tid; col2 < ncols2; col2 += n_threads) {
                const float2 tw = w2[col2];
                const float2 tx = x2[col2];
                ggml_cuda_mad(sum_g, tw.x, tx.x);
                ggml_cuda_mad(sum_g, tw.y, tx.y);
            }
        }
        sum_g = warp_reduce_sum<warp_size>(sum_g);
        if (threadIdx.x == 0) {
            s_shgate[threadIdx.y] = sum_g;
        }
    }

    if (hc_res != nullptr && tid < 4) {
        const float pv_raw = hc_inj[(int64_t) tid * hc_inj_sp0 + (int64_t) tok * hc_inj_sp1];
        const float scaled = __fmaf_rn(hc_inj_scale, pv_raw, 0.0f);
        s_pv[tid] = __fmaf_rn(2.0f, 1.0f / (1.0f + expf(-scaled)), 0.0f);
    }

    float tmp[RPB] = {};
    if (e < n_expert_used) {
        const int32_t channel_x = ids[size_t(tok) * ids_stride + e];
        if (channel_x >= 0 && (uint32_t) channel_x < n_experts) {
            const uint32_t channel_y = fastmodulo((uint32_t) e, nchannels_y);
            const block_q8_1 * y = ((const block_q8_1 *) vy) + size_t(tok) * stride_col_y + size_t(channel_y) * stride_channel_y;
            const uint32_t kbx_ch = uint32_t(channel_x) * stride_channel_x;
            for (int kbx = tid_e / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
                const int kby = kbx * (qk / QK8_1);
                const int kqs = vdr * (tid_e % (qi / vdr));
#pragma unroll
                for (int r = 0; r < RPB; ++r) {
                    const uint32_t row = (uint32_t) (row0 + r);
                    if (row < nrows_x) {
                        const int kbx_offset = int(kbx_ch + row * stride_row_x);
                        tmp[r] += vec_dot_q_cuda(vx, &y[kby], kbx_offset + kbx, kqs);
                    }
                }
            }
        }
    }

    if constexpr (nwarps_per_expert > 1) {
        if (e < n_expert_used && warp_e > 0) {
#pragma unroll
            for (int r = 0; r < RPB; ++r) {
                tmp_shared[e][warp_e - 1][r][threadIdx.x] = tmp[r];
            }
        }
        __syncthreads();
        if (e < n_expert_used && warp_e == 0) {
#pragma unroll
            for (int l = 0; l < nwarps_per_expert - 1; ++l) {
#pragma unroll
                for (int r = 0; r < RPB; ++r) {
                    tmp[r] += tmp_shared[e][l][r][threadIdx.x];
                }
            }
        }
    }

    if (e < n_expert_used && warp_e == 0) {
        const size_t w_idx = size_t(tok) * n_expert_used + e;
        const float sc_e = expert_scale ? expert_scale[w_idx] : 1.0f;
        const float wt = weights[w_idx];
#pragma unroll
        for (int r = 0; r < RPB; ++r) {
            const float tr = warp_reduce_sum<warp_size>(tmp[r]);
            if (threadIdx.x == 0) {
                s_exp[e][r] = __fmul_rn(__fmul_rn(tr, sc_e), wt);
            }
        }
    }
    __syncthreads();

    if (threadIdx.y == 0 && threadIdx.x < RPB) {
        const int r = threadIdx.x;
        const uint32_t row = (uint32_t) (row0 + r);
        if (row < nrows_x) {
            float sum = s_exp[0][r];
            for (int j = 1; j < n_expert_used; ++j) {
                sum = __fadd_rn(sum, s_exp[j][r]);
            }
            if (shexp_out != nullptr) {
                if (shgate_w != nullptr) {
                    float sg = 0.0f;
                    for (int w = 0; w < nwarps_total; ++w) {
                        sg += s_shgate[w];
                    }
                    const float sh_sig = 1.0f / (1.0f + expf(-sg));
                    sum = __fadd_rn(sum, __fmul_rn(shexp_out[(int64_t) tok * stride_shexp_out + row], sh_sig));
                } else {
                    sum = __fadd_rn(sum, shexp_out[(int64_t) tok * stride_shexp_out + row]);
                }
            }
            if (hc_res != nullptr) {
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int64_t idx = (int64_t) row + (int64_t) nrows_x * ((int64_t) c + 4 * (int64_t) tok);
                    dst[idx] = __fadd_rn(hc_res[idx], __fmul_rn(sum, s_pv[c]));
                }
            } else {
                dst[(int64_t) tok * nrows_x + row] = sum;
            }
        }
    }
}

bool ggml_cuda_mmvq_moe_down_reduce(ggml_backend_cuda_context & ctx,
        const ggml_tensor * down_w, const ggml_tensor * down_x, const ggml_tensor * down_ids,
        const ggml_tensor * expert_scale, const ggml_tensor * weights, ggml_tensor * dst,
        const ggml_tensor * shexp_gate_w, const ggml_tensor * shexp_gate_x, const ggml_tensor * shexp_out,
        const ggml_tensor * hc_residual, const ggml_tensor * hc_inject, float hc_inject_scale) {
    if (!down_w || !down_x || !down_ids || !weights || !dst) {
        return false;
    }
    if ((down_w->type != GGML_TYPE_Q4_K && down_w->type != GGML_TYPE_Q6_K && down_w->type != GGML_TYPE_Q8_0) ||
            down_x->type != GGML_TYPE_F32 || down_ids->type != GGML_TYPE_I32 ||
            weights->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            (expert_scale != nullptr && (expert_scale->type != GGML_TYPE_F32 || !ggml_is_contiguous(expert_scale))) ||
            !ggml_is_contiguous(weights) || !ggml_is_contiguous(dst)) {
        return false;
    }
    if (down_w->buffer && ggml_backend_buffer_is_host(down_w->buffer)) {
        return false;
    }
    ggml_moe_cache_route_table route;
    if (ggml_moe_cache_route_find(down_w->data, route)) {
        return false;
    }
    const int device    = ggml_cuda_get_device();
    const int cc        = ggml_cuda_info().devices[device].cc;
    const int warp_size = ggml_cuda_info().devices[device].warp_size;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || warp_size != 32) {
        return false;
    }
    const int64_t ne00          = down_w->ne[0];
    const int64_t nrows_x       = down_w->ne[1];
    const int64_t n_experts     = down_w->ne[2];
    const int64_t n_expert_used = down_ids->ne[0];
    const int64_t n_tokens      = down_ids->ne[1];
    if (n_tokens < 1 || n_tokens > 8) {
        return false;
    }
    // For T=1 match mmvq_id1_nwarps_override; for T=2..8 match mul_mat_vec_q_moe (1 warp/expert).
    // Leave Q8_0 T>=2 on the expert-grouped dp4a path.
    if (down_w->type == GGML_TYPE_Q8_0 && n_tokens > 1) {
        return false;
    }
    const int expected_nw = (down_w->type == GGML_TYPE_Q6_K && n_tokens == 1) ? 2 : 1;
    if (n_tokens == 1 && mmvq_id1_nwarps_override(down_w->type, cc, n_expert_used, false, false) != expected_nw) {
        return false;
    }
    if (n_expert_used < 2 || n_expert_used > 8 || nrows_x < 1 || n_experts < 1 ||
            down_w->ne[3] != 1 || down_x->ne[0] != ne00 || down_x->ne[2] != n_tokens || down_x->ne[3] != 1 ||
            (down_x->ne[1] != 1 && down_x->ne[1] != n_expert_used) ||
            down_ids->ne[2] != 1 || down_ids->ne[3] != 1 ||
            ggml_nelements(weights) != n_expert_used * n_tokens ||
            (expert_scale != nullptr && ggml_nelements(expert_scale) != n_expert_used * n_tokens) ||
            down_x->nb[0] != sizeof(float) || down_ids->nb[0] != sizeof(int32_t) ||
            (down_ids->nb[1] % sizeof(int32_t)) != 0) {
        return false;
    }

    const bool has_shexp       = (shexp_gate_w != nullptr || shexp_gate_x != nullptr || shexp_out != nullptr);
    const bool shexp_prescaled = (shexp_out != nullptr && shexp_gate_w == nullptr && shexp_gate_x == nullptr);
    bool shgate_bf16 = false;
    int64_t stride_shgate_x = 0;
    int64_t stride_shexp_out = 0;
    if (has_shexp) {
        if (shexp_prescaled) {
            if (shexp_out->type != GGML_TYPE_F32 || !ggml_is_contiguous(shexp_out) ||
                    shexp_out->ne[0] != nrows_x || shexp_out->ne[1] != n_tokens ||
                    shexp_out->ne[2] != 1 || shexp_out->ne[3] != 1) {
                return false;
            }
            stride_shexp_out = (int64_t) (shexp_out->nb[1] / sizeof(float));
        } else {
            if (!shexp_gate_w || !shexp_gate_x || !shexp_out) {
                return false;
            }
            shgate_bf16 = (shexp_gate_w->type == GGML_TYPE_BF16);
            if ((!shgate_bf16 && shexp_gate_w->type != GGML_TYPE_F32) ||
                    shexp_gate_x->type != GGML_TYPE_F32 || shexp_out->type != GGML_TYPE_F32 ||
                    !ggml_is_contiguous(shexp_gate_w) || !ggml_is_contiguous(shexp_gate_x) || !ggml_is_contiguous(shexp_out) ||
                    shexp_gate_w->ne[0] != nrows_x || shexp_gate_w->ne[1] != 1 ||
                    shexp_gate_w->ne[2] != 1 || shexp_gate_w->ne[3] != 1 || (nrows_x % 2) != 0 ||
                    shexp_gate_x->ne[0] != nrows_x || shexp_gate_x->ne[1] != n_tokens ||
                    shexp_gate_x->ne[2] != 1 || shexp_gate_x->ne[3] != 1 ||
                    shexp_out->ne[0] != nrows_x || shexp_out->ne[1] != n_tokens ||
                    shexp_out->ne[2] != 1 || shexp_out->ne[3] != 1 ||
                    ((uintptr_t) shexp_gate_w->data & (shgate_bf16 ? 3 : 7)) != 0 ||
                    ((uintptr_t) shexp_gate_x->data & 7) != 0) {
                return false;
            }
            stride_shgate_x  = (int64_t) (shexp_gate_x->nb[1] / sizeof(float));
            stride_shexp_out = (int64_t) (shexp_out->nb[1] / sizeof(float));
        }
    }

    const bool has_hc_post = (hc_residual != nullptr || hc_inject != nullptr);
    int64_t hc_inj_sp0 = 0;
    int64_t hc_inj_sp1 = 0;
    if (has_hc_post) {
        if (!hc_residual || !hc_inject ||
                hc_residual->type != GGML_TYPE_F32 || hc_inject->type != GGML_TYPE_F32 ||
                !ggml_is_contiguous(hc_residual) ||
                hc_residual->ne[0] != nrows_x || hc_residual->ne[1] != 4 ||
                hc_residual->ne[2] != n_tokens || hc_residual->ne[3] != 1 ||
                hc_inject->ne[0] != 4 || hc_inject->ne[1] != n_tokens ||
                hc_inject->ne[2] != 1 || hc_inject->ne[3] != 1 ||
                (hc_inject->nb[0] % sizeof(float)) != 0 || (hc_inject->nb[1] % sizeof(float)) != 0 ||
                dst->ne[0] != nrows_x || dst->ne[1] != 4 ||
                dst->ne[2] != n_tokens || dst->ne[3] != 1) {
            return false;
        }
        hc_inj_sp0 = (int64_t) (hc_inject->nb[0] / sizeof(float));
        hc_inj_sp1 = (int64_t) (hc_inject->nb[1] / sizeof(float));
    } else {
        if (dst->ne[0] != nrows_x || ggml_nelements(dst) != nrows_x * n_tokens) {
            return false;
        }
    }

    const size_t ts_src0 = ggml_type_size(down_w->type);
    const size_t ts_src1 = ggml_type_size(down_x->type);
    if (down_w->nb[0] != ts_src0 || down_w->nb[1] % ts_src0 != 0 || down_w->nb[2] % ts_src0 != 0) {
        return false;
    }
    const int64_t s01 = down_w->nb[1] / ts_src0;
    const int64_t s02 = down_w->nb[2] / ts_src0;
    if (n_experts * s02 + nrows_x * s01 > INT_MAX) {
        return false;
    }

    cudaStream_t stream = ctx.stream();
    const int64_t ne10_padded = GGML_PAD(ne00, MATRIX_ROW_PADDING);
    const int64_t nchannels_y = down_x->ne[1];
    const size_t  q8_bytes    = (size_t) n_tokens * (size_t) nchannels_y * (size_t) ne10_padded * sizeof(block_q8_1) / QK8_1;
    const char *  down_q8_d   = nullptr;
    if (down_x->buffer != nullptr && ggml_cuda_q8_cacheable_read(ctx, q8_bytes)) {
        ggml_backend_cuda_context::q8_cache_entry * qe =
            ggml_cuda_q8_cache_find(ctx, down_x, down_w->type, q8_bytes, ne10_padded);
        if (qe != nullptr) {
            qe->last_use = ++ctx.q8_cache.tick;
            down_q8_d    = qe->ptr;
        }
    }
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool());
    if (down_q8_d == nullptr) {
        src1_q8_1.alloc(q8_bytes);
        const int64_t s11_in = down_x->nb[1] / ts_src1;
        const int64_t s12_in = down_x->nb[2] / ts_src1;
        const int64_t s13_in = down_x->nb[3] / ts_src1;
        quantize_row_q8_1_cuda((const float *) down_x->data, nullptr, src1_q8_1.get(), down_w->type,
            ne00, s11_in, s12_in, s13_in, ne10_padded, nchannels_y, n_tokens, 1, stream);
        down_q8_d = src1_q8_1.get();
    }

    ggml_cuda_q8_cache_invalidate_range(ctx, dst->data, ggml_cuda_tensor_span_bytes(dst));

    const uint3 nchannels_y_fd = init_fastdiv_values((uint32_t) nchannels_y);
    const uint32_t stride_channel_y = (uint32_t) (ne10_padded / QK8_1);
    const uint32_t stride_col_y     = (uint32_t) (nchannels_y * stride_channel_y);
    const uint32_t ids_stride       = (uint32_t) (down_ids->nb[1] / sizeof(int32_t));
    const float * scale_d   = expert_scale ? (const float *) expert_scale->data : nullptr;
    const void  * shgate_w_d = (has_shexp && !shexp_prescaled) ? shexp_gate_w->data : nullptr;
    const float * shgate_x_d = (has_shexp && !shexp_prescaled) ? (const float *) shexp_gate_x->data : nullptr;
    const float * shexp_o_d = has_shexp ? (const float *) shexp_out->data : nullptr;
    const float * hc_res_d  = has_hc_post ? (const float *) hc_residual->data : nullptr;
    const float * hc_inj_d  = has_hc_post ? (const float *) hc_inject->data : nullptr;

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    // Fast pipelined T=1..8 Q4_K K=512 E=8 path:
    // For 2 <= T <= 8, use expert-grouped kernel reusing moe_group_table from router top-k so each
    // unique expert's Q4_K weights are read ONCE across all tokens sharing it.
    // When shexp_out was not prescaled on the aux stream, compute the 1-scalar-per-token sigmoid gate
    // into a tiny scratch buffer instead of falling back to the slow ungrouped kernel.
    if (cc >= GGML_CUDA_CC_AMPERE && down_w->type == GGML_TYPE_Q4_K && n_tokens >= 1 && n_tokens <= 8 && ne00 == 512 &&
            n_expert_used == 8 && (nrows_x % 4) == 0 && nchannels_y == 8 &&
            ((uintptr_t) down_w->data & 3) == 0) {
        ggml_cuda_pool_alloc<float> shgate_vals(ctx.pool());
        const float * shexp_scale_d = nullptr;
        if (has_shexp && !shexp_prescaled) {
            shgate_vals.alloc((size_t) n_tokens);
            const ggml_cuda_kernel_launch_params lp_sg(dim3((unsigned) n_tokens, 1, 1), dim3(256, 1, 1), 0, stream);
            if (shgate_bf16) {
                ggml_cuda_kernel_launch(shexp_gate_scalar_t1<true>, lp_sg,
                    shgate_w_d, shgate_x_d, shgate_vals.get(), (int) nrows_x, stride_shgate_x);
            } else {
                ggml_cuda_kernel_launch(shexp_gate_scalar_t1<false>, lp_sg,
                    shgate_w_d, shgate_x_d, shgate_vals.get(), (int) nrows_x, stride_shgate_x);
            }
            shexp_scale_d = shgate_vals.get();
        }
        if (n_tokens >= 2 && n_tokens <= 8) {
            const moe_group_table * cached_tbl = ggml_cuda_moe_group_table_lookup(
                ctx, down_ids->data, (int) n_expert_used, (int) n_tokens, ids_stride, /*invalidate=*/ true);
            ggml_cuda_pool_alloc<moe_group_table> grp_tbl(ctx.pool());
            const moe_group_table * tbl_ptr = cached_tbl;
            if (tbl_ptr == nullptr) {
                grp_tbl.alloc(1);
                const ggml_cuda_kernel_launch_params gp(dim3(1, 1, 1), dim3(32, 1, 1), 0, stream);
                ggml_cuda_kernel_launch(moe_group_ids_kernel, gp,
                    (const int32_t *) down_ids->data, (int) n_expert_used, (int) n_tokens, (int) ids_stride, grp_tbl.get());
                tbl_ptr = grp_tbl.get();
            }
            static const bool moe_down_mma_en = [] {
                const char * e = std::getenv("GGML_CUDA_MOE_DOWN_MMA");
                return e == nullptr || std::atoi(e) != 0;
            }();
            const bool use_down_mma = moe_down_mma_en && n_tokens >= 5 && ampere_mma_available(cc) &&
                (nrows_x % 16) == 0 && s01 == 2 && (((uintptr_t) down_w->data & 15) == 0);
            if (use_down_mma) {
                const dim3 grid((unsigned) (nrows_x / 16), 1, 1);
                const ggml_cuda_kernel_launch_params params(grid, dim3(32, 8, 1), 0, stream);
                auto launch_mma = [&](auto nt_tag, auto sh_tag, auto hc_tag) {
                    ggml_cuda_kernel_launch(
                        mul_mat_vec_q_moe_down_reduce_q4k_k512_grouped_mma<decltype(nt_tag)::value, decltype(sh_tag)::value, decltype(hc_tag)::value>,
                        params,
                        down_w->data, reinterpret_cast<const block_q8_1 *>(down_q8_d), tbl_ptr,
                        scale_d, (const float *) weights->data,
                        shexp_o_d, shexp_scale_d, hc_res_d, hc_inj_d, (float *) dst->data,
                        (uint32_t) nrows_x, (uint32_t) n_experts,
                        (uint32_t) s02, stride_channel_y, stride_col_y,
                        stride_shexp_out, hc_inj_sp0, hc_inj_sp1, hc_inject_scale);
                };
                auto dispatch_mma = [&](auto sh_tag, auto hc_tag) {
                    switch (n_tokens) {
                        case 5: launch_mma(std::integral_constant<int, 5>{}, sh_tag, hc_tag); break;
                        case 6: launch_mma(std::integral_constant<int, 6>{}, sh_tag, hc_tag); break;
                        case 7: launch_mma(std::integral_constant<int, 7>{}, sh_tag, hc_tag); break;
                        case 8: launch_mma(std::integral_constant<int, 8>{}, sh_tag, hc_tag); break;
                        default: GGML_ABORT("unreachable");
                    }
                };
                if (has_shexp) {
                    if (has_hc_post) { dispatch_mma(std::true_type{},  std::true_type{});  }
                    else             { dispatch_mma(std::true_type{},  std::false_type{}); }
                } else {
                    if (has_hc_post) { dispatch_mma(std::false_type{}, std::true_type{});  }
                    else             { dispatch_mma(std::false_type{}, std::false_type{}); }
                }
                return true;
            }
            const dim3 grid((unsigned) (nrows_x / 2), 1, 1);
            const ggml_cuda_kernel_launch_params params(grid, dim3(32, 8, 1), 0, stream);
            auto launch_grp = [&](auto nt_tag, auto sh_tag, auto hc_tag) {
                ggml_cuda_kernel_launch(
                    mul_mat_vec_q_moe_down_reduce_q4k_k512_grouped<decltype(nt_tag)::value, decltype(sh_tag)::value, decltype(hc_tag)::value>,
                    params,
                    down_w->data, reinterpret_cast<const block_q8_1 *>(down_q8_d), tbl_ptr,
                    scale_d, (const float *) weights->data,
                    shexp_o_d, shexp_scale_d, hc_res_d, hc_inj_d, (float *) dst->data,
                    (uint32_t) nrows_x, (uint32_t) n_experts,
                    (uint32_t) s01, (uint32_t) s02, stride_channel_y, stride_col_y,
                    stride_shexp_out, hc_inj_sp0, hc_inj_sp1, hc_inject_scale);
            };
            auto dispatch_nt = [&](auto sh_tag, auto hc_tag) {
                switch (n_tokens) {
                    case 2: launch_grp(std::integral_constant<int, 2>{}, sh_tag, hc_tag); break;
                    case 3: launch_grp(std::integral_constant<int, 3>{}, sh_tag, hc_tag); break;
                    case 4: launch_grp(std::integral_constant<int, 4>{}, sh_tag, hc_tag); break;
                    case 5: launch_grp(std::integral_constant<int, 5>{}, sh_tag, hc_tag); break;
                    case 6: launch_grp(std::integral_constant<int, 6>{}, sh_tag, hc_tag); break;
                    case 7: launch_grp(std::integral_constant<int, 7>{}, sh_tag, hc_tag); break;
                    case 8: launch_grp(std::integral_constant<int, 8>{}, sh_tag, hc_tag); break;
                    default: GGML_ABORT("unreachable");
                }
            };
            if (has_shexp) {
                if (has_hc_post) { dispatch_nt(std::true_type{},  std::true_type{});  }
                else             { dispatch_nt(std::true_type{},  std::false_type{}); }
            } else {
                if (has_hc_post) { dispatch_nt(std::false_type{}, std::true_type{});  }
                else             { dispatch_nt(std::false_type{}, std::false_type{}); }
            }
            return true;
        }
        const dim3 grid((unsigned) (nrows_x / 4), (unsigned) n_tokens, 1);
        const ggml_cuda_kernel_launch_params params(grid, dim3(32, 8, 1), 0, stream);
        auto launch_dr = [&](auto sh_tag, auto hc_tag) {
            ggml_cuda_kernel_launch(
                (mul_mat_vec_q_moe_down_reduce_q4k_k512_t1<decltype(sh_tag)::value, decltype(hc_tag)::value>), params,
                down_w->data, reinterpret_cast<const block_q8_1 *>(down_q8_d), (const int32_t *) down_ids->data,
                scale_d, (const float *) weights->data,
                shexp_o_d, shexp_scale_d, hc_res_d, hc_inj_d, (float *) dst->data,
                (uint32_t) nrows_x, (uint32_t) n_experts,
                (uint32_t) s01, (uint32_t) s02, stride_channel_y, stride_col_y,
                ids_stride, stride_shexp_out, hc_inj_sp0, hc_inj_sp1, hc_inject_scale);
        };
        if (has_shexp) {
            if (has_hc_post) { launch_dr(std::true_type{},  std::true_type{});  }
            else             { launch_dr(std::true_type{},  std::false_type{}); }
        } else {
            if (has_hc_post) { launch_dr(std::false_type{}, std::true_type{});  }
            else             { launch_dr(std::false_type{}, std::false_type{}); }
        }
        return true;
    }
#endif

    constexpr int RPB = 4;
    const dim3 grid((unsigned) ((nrows_x + RPB - 1) / RPB), (unsigned) n_tokens, 1);
    const dim3 block(32, (unsigned) (n_expert_used * expected_nw), 1);
    const ggml_cuda_kernel_launch_params params(grid, block, 0, stream);

    if (down_w->type == GGML_TYPE_Q4_K) {
        ggml_cuda_kernel_launch(mul_mat_vec_q_moe_down_reduce_kernel<GGML_TYPE_Q4_K, 1>, params,
            down_w->data, down_q8_d, (const int32_t *) down_ids->data,
            scale_d, (const float *) weights->data,
            shgate_w_d, shgate_x_d, shexp_o_d, hc_res_d, hc_inj_d, (float *) dst->data,
            (uint32_t) ne00, (uint32_t) nrows_x, (uint32_t) n_experts, (int) n_expert_used,
            nchannels_y_fd, (uint32_t) s01, (uint32_t) s02, stride_channel_y, stride_col_y, ids_stride,
            shgate_bf16, stride_shgate_x, stride_shexp_out, hc_inj_sp0, hc_inj_sp1, hc_inject_scale);
    } else if (down_w->type == GGML_TYPE_Q8_0) {
        ggml_cuda_kernel_launch(mul_mat_vec_q_moe_down_reduce_kernel<GGML_TYPE_Q8_0, 1>, params,
            down_w->data, down_q8_d, (const int32_t *) down_ids->data,
            scale_d, (const float *) weights->data,
            shgate_w_d, shgate_x_d, shexp_o_d, hc_res_d, hc_inj_d, (float *) dst->data,
            (uint32_t) ne00, (uint32_t) nrows_x, (uint32_t) n_experts, (int) n_expert_used,
            nchannels_y_fd, (uint32_t) s01, (uint32_t) s02, stride_channel_y, stride_col_y, ids_stride,
            shgate_bf16, stride_shgate_x, stride_shexp_out, hc_inj_sp0, hc_inj_sp1, hc_inject_scale);
    } else if (expected_nw == 2) {
        ggml_cuda_kernel_launch(mul_mat_vec_q_moe_down_reduce_kernel<GGML_TYPE_Q6_K, 2>, params,
            down_w->data, down_q8_d, (const int32_t *) down_ids->data,
            scale_d, (const float *) weights->data,
            shgate_w_d, shgate_x_d, shexp_o_d, hc_res_d, hc_inj_d, (float *) dst->data,
            (uint32_t) ne00, (uint32_t) nrows_x, (uint32_t) n_experts, (int) n_expert_used,
            nchannels_y_fd, (uint32_t) s01, (uint32_t) s02, stride_channel_y, stride_col_y, ids_stride,
            shgate_bf16, stride_shgate_x, stride_shexp_out, hc_inj_sp0, hc_inj_sp1, hc_inject_scale);
    } else {
        ggml_cuda_kernel_launch(mul_mat_vec_q_moe_down_reduce_kernel<GGML_TYPE_Q6_K, 1>, params,
            down_w->data, down_q8_d, (const int32_t *) down_ids->data,
            scale_d, (const float *) weights->data,
            shgate_w_d, shgate_x_d, shexp_o_d, hc_res_d, hc_inj_d, (float *) dst->data,
            (uint32_t) ne00, (uint32_t) nrows_x, (uint32_t) n_experts, (int) n_expert_used,
            nchannels_y_fd, (uint32_t) s01, (uint32_t) s02, stride_channel_y, stride_col_y, ids_stride,
            shgate_bf16, stride_shgate_x, stride_shexp_out, hc_inj_sp0, hc_inj_sp1, hc_inject_scale);
    }
    return true;
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 12080
// Fused Blackwell direct F32 x NVFP4 down_exps + per-expert scale + deterministic weighted
// expert reduction, with optional trailing shared-expert gate add and HC post-inject epilogue.
// Each block has n_expert_used warps (1 warp per active expert) and produces RPB output rows
// for 1 token, loading down_x[e] once into registers (for K=512) and reusing it across RPB rows.
// SHEXP_MODE: 0 = none, 1 = F32 shgate, 2 = BF16 shgate, 3 = prescaled on aux stream 1.
template <int RPB, int SHEXP_MODE, bool HAS_HC_POST, bool PRELOAD_W>
static __global__ __launch_bounds__(256, RPB <= 4 ? 4 : 2) void nvfp4_moe_down_reduce_f32(
        const void * vx_ptr,
        const float * x_ptr,
        const int32_t * ids_ptr,
        const float * x_scale_ptr,
        const float * weights_ptr,
        const void * shgate_w_ptr,
        const float * shgate_x_ptr,
        const float * shexp_out_ptr,
        const float * hc_res_ptr,
        const float * hc_inj_ptr,
        float * dst_ptr,
        const int ncols_x, const int nrows_x, const int n_experts, const int n_expert_used,
        const int nchannels_y,
        const int64_t stride_row_x, const int64_t stride_channel_x,
        const int64_t stride_channel_y, const int64_t stride_col_y, const int64_t stride_col_ids,
        const int64_t stride_shgate_x, const int64_t stride_shexp_out,
        const int64_t hc_inj_sp0, const int64_t hc_inj_sp1, const float hc_inj_scale,
        const bool weights_static) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    const void * GGML_CUDA_RESTRICT vx_p       = vx_ptr;
    const float * GGML_CUDA_RESTRICT x_p       = x_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids_p   = ids_ptr;
    const float * GGML_CUDA_RESTRICT x_scale_p = x_scale_ptr;
    const float * GGML_CUDA_RESTRICT weights_p = weights_ptr;
    const void * GGML_CUDA_RESTRICT shgate_w_p = shgate_w_ptr;
    const float * GGML_CUDA_RESTRICT shgate_x_p = shgate_x_ptr;
    const float * GGML_CUDA_RESTRICT hc_inj_p  = hc_inj_ptr;
    const int lane = threadIdx.x;
    const int e    = threadIdx.y;
    const int tid  = e * WARP_SIZE + lane;
    const int row0 = blockIdx.x * RPB;
    const int tok  = blockIdx.y;

    if constexpr (!PRELOAD_W) {
        ggml_cuda_pdl_sync();
        ggml_cuda_pdl_lc();
    }

    constexpr bool HAS_SHEXP      = (SHEXP_MODE != 0);
    constexpr bool COMPUTE_SHGATE = (SHEXP_MODE == 1 || SHEXP_MODE == 2);
    constexpr bool SHEXP_BF16     = (SHEXP_MODE == 2);

    __shared__ float s_exp[8][RPB];
    __shared__ float s_shgate[8];
    __shared__ float s_pv[4];

    if constexpr (COMPUTE_SHGATE) {
        const int n_threads = n_expert_used * WARP_SIZE;
        const int ncols2 = nrows_x / 2;
        const float2 * x2 = reinterpret_cast<const float2 *>(shgate_x_p + (int64_t) tok * stride_shgate_x);
        float sum_g = 0.0f;
        for (int col2 = tid; col2 < ncols2; col2 += n_threads) {
            float2 tw;
            if constexpr (SHEXP_BF16) {
                tw = __bfloat1622float2(reinterpret_cast<const nv_bfloat162 *>(shgate_w_p)[col2]);
            } else {
                tw = reinterpret_cast<const float2 *>(shgate_w_p)[col2];
            }
            const float2 tx = PRELOAD_W ? __ldcg(x2 + col2) : x2[col2];
            ggml_cuda_mad(sum_g, tw.x, tx.x);
            ggml_cuda_mad(sum_g, tw.y, tx.y);
        }
        sum_g = warp_reduce_sum(sum_g);
        if (lane == 0) {
            s_shgate[e] = sum_g;
        }
    }

    if constexpr (HAS_HC_POST) {
        if (tid < 4) {
            const float * pj = hc_inj_p + (int64_t) tid * hc_inj_sp0 + (int64_t) tok * hc_inj_sp1;
            const float pv_raw = PRELOAD_W ? __ldcg(pj) : *pj;
            const float scaled = __fmaf_rn(hc_inj_scale, pv_raw, 0.0f);
            s_pv[tid] = __fmaf_rn(2.0f, 1.0f / (1.0f + expf(-scaled)), 0.0f);
        }
    }

    const int32_t * p_id = ids_p + (int64_t) tok * stride_col_ids + e;
    const float   * p_ew = weights_p + (int64_t) tok * n_expert_used + e;
    const int32_t expert = PRELOAD_W ? __ldcg(p_id) : *p_id;
    const float   ew     = PRELOAD_W ? __ldcg(p_ew) : *p_ew;
    const int     n_sub  = ncols_x / QK_NVFP4_SUB;
    const bool    valid_exp = (expert >= 0 && expert < n_experts);

    const bool cache_w = (gridDim.y > 1) && weights_static;
    uint8_t  pre_d[RPB]  = {};
    uint32_t pre_q0[RPB] = {};
    uint32_t pre_q1[RPB] = {};
    if constexpr (PRELOAD_W) {
        if (valid_exp && n_sub == 32) {
            const block_nvfp4 * w_exp = (const block_nvfp4 *) vx_p + (int64_t) expert * stride_channel_x;
            const int kb  = lane >> 2;
            const int sub = lane & 3;
#pragma unroll
            for (int r = 0; r < RPB; ++r) {
                const int row = row0 + r;
                if (row < nrows_x) {
                    nvfp4_load_sub16(w_exp[(int64_t) row * stride_row_x + kb], sub, cache_w, pre_d[r], pre_q0[r], pre_q1[r]);
                }
            }
        }
        ggml_cuda_pdl_sync();
        ggml_cuda_pdl_lc();
    }

    if (!valid_exp) {
        if (lane == 0) {
#pragma unroll
            for (int r = 0; r < RPB; ++r) {
                s_exp[e][r] = 0.0f;
            }
        }
    } else {
        const float es = x_scale_p ? x_scale_p[expert] : 1.0f;
        const int ch_y = (nchannels_y == 1) ? 0 : (e % nchannels_y);
        const float * x = x_p + (int64_t) tok * stride_col_y + (int64_t) ch_y * stride_channel_y;
        const block_nvfp4 * w_exp = (const block_nvfp4 *) vx_p + (int64_t) expert * stride_channel_x;

        if constexpr (!PRELOAD_W && RPB == 8) {
#if !defined(BLACKWELL_MMA_AVAILABLE)
            if (!cache_w && ncols_x == 256 && ((uintptr_t) vx_p & 15) == 0 &&
                    (stride_row_x & 3) == 0 && (stride_channel_x & 3) == 0) {
                // 8 rows in parallel per warp: 4 lanes/row (1 quad = 4 block_nvfp4 = 144B = 256 elems)
                const int r_loc = lane >> 2;
                const int gth   = lane & 3;
                const int row   = row0 + r_loc;
                float a = 0.0f;
                if (row < nrows_x) {
                    const nvfp4_4blk_raw raw = nvfp4_load_4blk(w_exp + (int64_t) row * stride_row_x, gth, 0ULL);
                    auto step_blk = [&](auto blk_tag) {
                        constexpr int B = decltype(blk_tag)::value;
                        uint8_t d; uint32_t q0, q1;
                        nvfp4_unpack_4blk_k<B>(raw, gth, d, q0, q1);
                        const float4 * xp = reinterpret_cast<const float4 *>(x + B * 64 + gth * 16);
                        a += nvfp4_dot_sub16_loaded(d, q0, q1, xp[0], xp[1], xp[2], xp[3]);
                    };
                    step_blk(std::integral_constant<int, 0>{});
                    step_blk(std::integral_constant<int, 1>{});
                    step_blk(std::integral_constant<int, 2>{});
                    step_blk(std::integral_constant<int, 3>{});
                }
                a += __shfl_xor_sync(0xffffffffu, a, 2, 4);
                a += __shfl_xor_sync(0xffffffffu, a, 1, 4);
                if (gth == 0) {
                    s_exp[e][r_loc] = __fmul_rn(__fmul_rn(a, es), ew);
                }
                goto nvfp4_down_reduce_f32_done;
            }
#endif
        }
        if constexpr (!PRELOAD_W && RPB > 4) {
            if (n_sub == 32) {
                const float4 * xp = reinterpret_cast<const float4 *>(x + lane * 16);
                const float4 x0 = xp[0];
                const float4 x1 = xp[1];
                const float4 x2 = xp[2];
                const float4 x3 = xp[3];
                const int kb  = lane >> 2;
                const int sub = lane & 3;
#pragma unroll 2
                for (int r = 0; r < RPB; ++r) {
                    const int row = row0 + r;
                    float a = 0.0f;
                    if (row < nrows_x) {
                        uint8_t d_r; uint32_t q0_r, q1_r;
                        nvfp4_load_sub16(w_exp[(int64_t) row * stride_row_x + kb], sub, cache_w, d_r, q0_r, q1_r);
                        a = nvfp4_dot_sub16_loaded(d_r, q0_r, q1_r, x0, x1, x2, x3);
                    }
                    const float s = warp_reduce_sum(a);
                    if (lane == 0) {
                        s_exp[e][r] = __fmul_rn(__fmul_rn(s, es), ew);
                    }
                }
            } else {
                for (int r = 0; r < RPB; ++r) {
                    const int row = row0 + r;
                    float a = 0.0f;
                    if (row < nrows_x) {
                        for (int isb = lane; isb < n_sub; isb += WARP_SIZE) {
                            const int kb  = isb >> 2;
                            const int sub = isb & 3;
                            uint8_t d_r; uint32_t q0_r, q1_r;
                            nvfp4_load_sub16(w_exp[(int64_t) row * stride_row_x + kb], sub, cache_w, d_r, q0_r, q1_r);
                            const float4 * xp = reinterpret_cast<const float4 *>(x + isb * 16);
                            a += nvfp4_dot_sub16_loaded(d_r, q0_r, q1_r, xp[0], xp[1], xp[2], xp[3]);
                        }
                    }
                    const float s = warp_reduce_sum(a);
                    if (lane == 0) {
                        s_exp[e][r] = __fmul_rn(__fmul_rn(s, es), ew);
                    }
                }
            }
        } else {
#if !defined(BLACKWELL_MMA_AVAILABLE)
            // Coalesced 128-bit (4-block, 144B) / 64-bit (2-block, 72B) streaming load paths for Ampere/Ada/Hopper:
            // eliminates 1B+4B+4B scalar loads AND keeps 100% of lanes active at K=256 (TP=2) and K=512 (TP=1).
            if constexpr (!PRELOAD_W && RPB == 4) {
                const bool aligned_4blk = ((uintptr_t) vx_p & 15) == 0 &&
                    (stride_row_x & 3) == 0 && (stride_channel_x & 3) == 0;
                const bool aligned_2blk = ((uintptr_t) vx_p & 7) == 0 &&
                    (stride_row_x & 1) == 0 && (stride_channel_x & 1) == 0;
                if (!cache_w && ncols_x == 512 && aligned_4blk) {
                    // 4 rows in parallel per warp: 8 lanes/row (2 quads x 4 lanes = 2 x 4 block_nvfp4 = 288B = exact 9 sectors)
                    const int r_loc = lane >> 3;
                    const int k4    = (lane >> 2) & 1;
                    const int gth   = lane & 3;
                    const int kb    = k4 << 2;
                    const int row   = row0 + r_loc;
                    float a = 0.0f;
                    if (row < nrows_x) {
                        const nvfp4_4blk_raw raw = nvfp4_load_4blk(w_exp + (int64_t) row * stride_row_x + kb, gth, 0ULL);
                        auto step_blk = [&](auto blk_tag) {
                            constexpr int B = decltype(blk_tag)::value;
                            uint8_t d; uint32_t q0, q1;
                            nvfp4_unpack_4blk_k<B>(raw, gth, d, q0, q1);
                            const float4 * xp = reinterpret_cast<const float4 *>(x + (kb + B) * 64 + gth * 16);
                            a += nvfp4_dot_sub16_loaded(d, q0, q1, xp[0], xp[1], xp[2], xp[3]);
                        };
                        step_blk(std::integral_constant<int, 0>{});
                        step_blk(std::integral_constant<int, 1>{});
                        step_blk(std::integral_constant<int, 2>{});
                        step_blk(std::integral_constant<int, 3>{});
                    }
                    a += __shfl_xor_sync(0xffffffffu, a, 4, 8);
                    a += __shfl_xor_sync(0xffffffffu, a, 2, 8);
                    a += __shfl_xor_sync(0xffffffffu, a, 1, 8);
                    if ((lane & 7) == 0) {
                        s_exp[e][r_loc] = __fmul_rn(__fmul_rn(a, es), ew);
                    }
                    goto nvfp4_down_reduce_f32_done;
                } else if (!cache_w && ncols_x == 256 && aligned_2blk) {
                    // 4 rows in parallel per warp: 8 lanes/row (2 quads x 4 lanes = 2 block_nvfp4 pairs = 256 elems)
                    const int r_loc = lane >> 3;
                    const int pair  = (lane >> 2) & 1;
                    const int gth   = lane & 3;
                    const int kb    = pair << 1;
                    const int row   = row0 + r_loc;
                    float a = 0.0f;
                    if (row < nrows_x) {
                        const nvfp4_2blk_raw raw = nvfp4_load_2blk(w_exp + (int64_t) row * stride_row_x + kb, gth, 0ULL);
                        uint8_t d0, d1;
                        uint32_t q00, q01, q10, q11;
                        nvfp4_unpack_2blk(raw, gth, d0, q00, q01, d1, q10, q11);
                        const float4 * xp0 = reinterpret_cast<const float4 *>(x + kb * 64 + gth * 16);
                        const float4 * xp1 = reinterpret_cast<const float4 *>(x + (kb + 1) * 64 + gth * 16);
                        a = nvfp4_dot_sub16_loaded(d0, q00, q01, xp0[0], xp0[1], xp0[2], xp0[3])
                          + nvfp4_dot_sub16_loaded(d1, q10, q11, xp1[0], xp1[1], xp1[2], xp1[3]);
                    }
                    a += __shfl_xor_sync(0xffffffffu, a, 4, 8);
                    a += __shfl_xor_sync(0xffffffffu, a, 2, 8);
                    a += __shfl_xor_sync(0xffffffffu, a, 1, 8);
                    if ((lane & 7) == 0) {
                        s_exp[e][r_loc] = __fmul_rn(__fmul_rn(a, es), ew);
                    }
                    goto nvfp4_down_reduce_f32_done;
                } else if (!cache_w && ncols_x == 512 && aligned_2blk) {
                    // 2 rows in parallel per warp: 16 lanes/row (4 quads x 4 lanes = 4 block_nvfp4 pairs = 512 elems)
                    const int half_w = lane >> 4;
                    const int pair   = (lane >> 2) & 3;
                    const int gth    = lane & 3;
                    const int kb     = pair << 1;
                    const float4 * xp0 = reinterpret_cast<const float4 *>(x + kb * 64 + gth * 16);
                    const float4 a0 = xp0[0], a1 = xp0[1], a2 = xp0[2], a3 = xp0[3];
                    const float4 * xp1 = reinterpret_cast<const float4 *>(x + (kb + 1) * 64 + gth * 16);
                    const float4 b0 = xp1[0], b1 = xp1[1], b2 = xp1[2], b3 = xp1[3];
#pragma unroll
                    for (int pass = 0; pass < 2; ++pass) {
                        const int r_loc = pass * 2 + half_w;
                        const int row   = row0 + r_loc;
                        float a = 0.0f;
                        if (row < nrows_x) {
                            const nvfp4_2blk_raw raw = nvfp4_load_2blk(w_exp + (int64_t) row * stride_row_x + kb, gth, 0ULL);
                            uint8_t d0, d1;
                            uint32_t q00, q01, q10, q11;
                            nvfp4_unpack_2blk(raw, gth, d0, q00, q01, d1, q10, q11);
                            a = nvfp4_dot_sub16_loaded(d0, q00, q01, a0, a1, a2, a3)
                              + nvfp4_dot_sub16_loaded(d1, q10, q11, b0, b1, b2, b3);
                        }
                        a += __shfl_xor_sync(0xffffffffu, a, 8, 16);
                        a += __shfl_xor_sync(0xffffffffu, a, 4, 16);
                        a += __shfl_xor_sync(0xffffffffu, a, 2, 16);
                        a += __shfl_xor_sync(0xffffffffu, a, 1, 16);
                        if ((lane & 15) == 0) {
                            s_exp[e][r_loc] = __fmul_rn(__fmul_rn(a, es), ew);
                        }
                    }
                    goto nvfp4_down_reduce_f32_done;
                }
            }
#endif
            float acc[RPB] = {};
            if (n_sub == 32) {
                if constexpr (!PRELOAD_W) {
                    const int kb  = lane >> 2;
                    const int sub = lane & 3;
#pragma unroll
                    for (int r = 0; r < RPB; ++r) {
                        const int row = row0 + r;
                        if (row < nrows_x) {
                            nvfp4_load_sub16(w_exp[(int64_t) row * stride_row_x + kb], sub, cache_w, pre_d[r], pre_q0[r], pre_q1[r]);
                        }
                    }
                }
                const float4 * xp = reinterpret_cast<const float4 *>(x + lane * 16);
                const float4 x0 = xp[0];
                const float4 x1 = xp[1];
                const float4 x2 = xp[2];
                const float4 x3 = xp[3];
#pragma unroll
                for (int r = 0; r < RPB; ++r) {
                    const int row = row0 + r;
                    if (row < nrows_x) {
                        acc[r] = nvfp4_dot_sub16_loaded(pre_d[r], pre_q0[r], pre_q1[r], x0, x1, x2, x3);
                    }
                }
            } else {
                for (int isb = lane; isb < n_sub; isb += WARP_SIZE) {
                    const int kb  = isb >> 2;
                    const int sub = isb & 3;
                    uint8_t  ld_d[RPB]  = {};
                    uint32_t ld_q0[RPB] = {};
                    uint32_t ld_q1[RPB] = {};
#pragma unroll
                    for (int r = 0; r < RPB; ++r) {
                        const int row = row0 + r;
                        if (row < nrows_x) {
                            nvfp4_load_sub16(w_exp[(int64_t) row * stride_row_x + kb], sub, cache_w, ld_d[r], ld_q0[r], ld_q1[r]);
                        }
                    }
                    const float4 * xp = reinterpret_cast<const float4 *>(x + isb * 16);
                    const float4 x0 = xp[0];
                    const float4 x1 = xp[1];
                    const float4 x2 = xp[2];
                    const float4 x3 = xp[3];
#pragma unroll
                    for (int r = 0; r < RPB; ++r) {
                        const int row = row0 + r;
                        if (row < nrows_x) {
                            acc[r] += nvfp4_dot_sub16_loaded(ld_d[r], ld_q0[r], ld_q1[r], x0, x1, x2, x3);
                        }
                    }
                }
            }

#pragma unroll
            for (int r = 0; r < RPB; ++r) {
                const float s = warp_reduce_sum(acc[r]);
                if (lane == 0) {
                    s_exp[e][r] = __fmul_rn(__fmul_rn(s, es), ew);
                }
            }
        }
    }
nvfp4_down_reduce_f32_done:

    __syncthreads();

    if (tid < RPB) {
        const int row = row0 + tid;
        if (row < nrows_x) {
            float val = s_exp[0][tid];
            for (int j = 1; j < n_expert_used; ++j) {
                val = __fadd_rn(val, s_exp[j][tid]);
            }
            if constexpr (HAS_SHEXP) {
                const float sh_val = shexp_out_ptr[(int64_t) tok * stride_shexp_out + row];
                if constexpr (COMPUTE_SHGATE) {
                    float sg_sum = s_shgate[0];
                    for (int j = 1; j < n_expert_used; ++j) {
                        sg_sum += s_shgate[j];
                    }
                    const float sg = 1.0f / (1.0f + expf(-sg_sum));
                    val = __fadd_rn(val, __fmul_rn(sh_val, sg));
                } else {
                    val = __fadd_rn(val, sh_val);
                }
            }
            if constexpr (HAS_HC_POST) {
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    const int64_t idx = ((int64_t) tok * 4 + h) * nrows_x + row;
                    dst_ptr[idx] = __fadd_rn(hc_res_ptr[idx], __fmul_rn(val, s_pv[h]));
                }
            } else {
                dst_ptr[(int64_t) tok * nrows_x + row] = val;
            }
        }
    }
#else
    GGML_UNUSED_VARS(vx_ptr, x_ptr, ids_ptr, x_scale_ptr, weights_ptr,
        shgate_w_ptr, shgate_x_ptr, shexp_out_ptr, hc_res_ptr, hc_inj_ptr, dst_ptr,
        ncols_x, nrows_x, n_experts, n_expert_used, nchannels_y,
        stride_row_x, stride_channel_x, stride_channel_y, stride_col_y, stride_col_ids,
        stride_shgate_x, stride_shexp_out, hc_inj_sp0, hc_inj_sp1, hc_inj_scale, weights_static);
    NO_DEVICE_CODE;
#endif
}

static unsigned int * nvfp4_down_get_splitu_done_buf(ggml_backend_cuda_context & ctx) {
    static constexpr int MAX_TILES = 256;
    const int stream_no = ctx.curr_stream_no;
    if (stream_no < 0 || stream_no >= GGML_CUDA_MAX_STREAMS) {
        return nullptr;
    }
    unsigned int * & slot = ctx.nvfp4_ctx.down_done_buf[stream_no];
    if (slot != nullptr) {
        return slot;
    }
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(ctx.stream(), &cap_status) == cudaSuccess && cap_status != cudaStreamCaptureStatusNone) {
        return nullptr;
    }
    ggml_cuda_set_device(ctx.device);
    unsigned int * new_buf = nullptr;
    if (cudaMalloc(&new_buf, MAX_TILES * sizeof(unsigned int)) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    if (cudaMemsetAsync(new_buf, 0, MAX_TILES * sizeof(unsigned int), ctx.stream()) != cudaSuccess) {
        (void) cudaGetLastError();
        cudaFree(new_buf);
        return nullptr;
    }
    slot = new_buf;
    return new_buf;
}

// Zero-barrier 128-bit 4-block Ampere (sm_80..86) NVFP4 MoE down_reduce kernel (2 <= T <= 8):
// 4 warps/CTA (128 threads, high occupancy), each warp owns an independent expert slice and loads
// 4 consecutive block_nvfp4 (144 B = 9 x uint4, 100% 16B-aligned, 3 v4.u32 streaming loads) per
// K-quad (K_QUADS=1 for K=256, K_QUADS=2 for K=512 = exact 9 cache sectors = 0% overfetch).
// ZERO __syncthreads() inside the expert loop: each warp accumulates weighted outputs directly into
// 4 private registers (acc0..acc3), reducing across the 4 warps once at the end.
// Supports runtime split_u == 1 (128 CTAs, 0 atomics, 2 barriers total) or split_u > 1 (atomic combine).
template <bool HAS_SHEXP, bool SHEXP_BF16, bool HAS_HC_POST, bool X_BF16_INT, int K_QUADS>
static __global__ __launch_bounds__(4 * 32, 6) void nvfp4_moe_down_reduce_t8_mma_4blk(
        const void * vx_ptr,
        const float * x_ptr,
        const int32_t * ids_ptr,
        const float * x_scale_ptr,
        const float * weights_ptr,
        const void * shgate_w_ptr,
        const float * shgate_x_ptr,
        const float * shexp_out_ptr,
        const float * hc_res_ptr,
        const float * hc_inj_ptr,
        float * partials_ptr,
        unsigned int * done_ptr,
        float * dst_ptr,
        const int ncols_x, const int nrows_x, const int n_experts, const int n_expert_used,
        const int n_tokens, const int nchannels_y, const int split_u,
        const int64_t stride_row_x, const int64_t stride_channel_x,
        const int64_t stride_channel_y, const int64_t stride_col_y, const int64_t stride_col_ids,
        const int64_t stride_shgate_x, const int64_t stride_shexp_out,
        const int64_t hc_inj_sp0, const int64_t hc_inj_sp1, const float hc_inj_scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE && !defined(BLACKWELL_MMA_AVAILABLE)
    constexpr int NWARPS = 4;
    const void * GGML_CUDA_RESTRICT vx_p        = vx_ptr;
    const float * GGML_CUDA_RESTRICT x_scale_p  = x_scale_ptr;
    const void * GGML_CUDA_RESTRICT shgate_w_p  = shgate_w_ptr;
    const float * GGML_CUDA_RESTRICT shgate_x_p = shgate_x_ptr;

    const int lane   = threadIdx.x; // 0..31
    const int warp   = threadIdx.y; // 0..3
    const int tid    = warp * 32 + lane;
    const int gid    = lane >> 2;   // 0..7
    const int gth    = lane & 3;    // 0..3
    const int bx     = (int) blockIdx.x;
    const int gy     = (int) blockIdx.y; // 0..split_u-1
    const int n_tiles = (int) gridDim.x;
    const int m0     = bx * 16;
    const int row0   = m0 + gid;
    const int row1   = m0 + gid + 8;
    const bool has_r0 = row0 < nrows_x;
    const bool has_r1 = row1 < nrows_x;
    const int nslots = n_tokens * n_expert_used;
    const uint32_t slot_bits = (1U << n_expert_used) - 1U;

    __shared__ float    s_part[NWARPS][4][32];
    __shared__ int32_t  s_uexp[64];
    __shared__ uint64_t s_umask[64];
    __shared__ float    s_wts[64];
    __shared__ int      s_nuniq;
    __shared__ float    s_shgate[8];
    __shared__ float    s_pv[8][4];

    if (warp == 0) {
        const int s_lo = lane;
        const int s_hi = lane + 32;
        int e_lo = -1, e_hi = -1;
        if (s_lo < nslots) {
            const int tok = s_lo / n_expert_used;
            const int sl  = s_lo - tok * n_expert_used;
            e_lo = ids_ptr[(int64_t) tok * stride_col_ids + sl];
        }
        if (s_hi < nslots) {
            const int tok = s_hi / n_expert_used;
            const int sl  = s_hi - tok * n_expert_used;
            e_hi = ids_ptr[(int64_t) tok * stride_col_ids + sl];
        }
        uint64_t rem = (nslots == 64) ? ~0ULL : ((1ULL << nslots) - 1ULL);
        int u = 0;
        while (rem) {
            const int first = __ffsll((long long) rem) - 1;
            const int exp   = __shfl_sync(0xffffffffU, first < 32 ? e_lo : e_hi, first & 31);
            const uint32_t m_lo = __ballot_sync(0xffffffffU, s_lo < nslots && e_lo == exp);
            const uint32_t m_hi = __ballot_sync(0xffffffffU, s_hi < nslots && e_hi == exp);
            const uint64_t mask = (uint64_t(m_lo) | (uint64_t(m_hi) << 32)) & rem;
            uint64_t group_mask = mask;
            if (nchannels_y > 1) {
                uint64_t lane_bit = 0ULL;
                if (lane < n_tokens) {
                    const uint32_t tm = uint32_t(mask >> (lane * n_expert_used)) & slot_bits;
                    if (tm) {
                        const uint32_t low = tm & (~tm + 1U);
                        lane_bit = uint64_t(low) << (lane * n_expert_used);
                    }
                }
                lane_bit |= __shfl_xor_sync(0xffffffffU, lane_bit, 1);
                lane_bit |= __shfl_xor_sync(0xffffffffU, lane_bit, 2);
                lane_bit |= __shfl_xor_sync(0xffffffffU, lane_bit, 4);
                group_mask = __shfl_sync(0xffffffffU, lane_bit, 0);
            }
            rem &= ~group_mask;
            if (lane == 0) {
                s_uexp[u]  = exp;
                s_umask[u] = group_mask;
            }
            ++u;
        }
        if (lane == 0) {
            s_nuniq = u;
        }
    } else if (warp == 1) {
        for (int s = lane; s < nslots; s += 32) {
            s_wts[s] = weights_ptr[s];
        }
    }
    __syncthreads();

    const int U        = s_nuniq;
    const int stride_u = split_u * NWARPS;
    const int u_start  = gy * NWARPS + warp;
    const float mma_restore = nvfp4_mma_restore_scale();
    const int t0 = 2 * gth + 0;
    const int t1 = 2 * gth + 1;

    struct nvfp4_4blk_pair {
        nvfp4_4blk_raw r0, r1;
    };
    auto load_w4 = [&](int expert, int kb, nvfp4_4blk_pair & f) {
        if (expert >= 0 && expert < n_experts) {
            const block_nvfp4 * w_exp = (const block_nvfp4 *) vx_p + (int64_t) expert * stride_channel_x;
            if (has_r0) {
                f.r0 = nvfp4_load_4blk(w_exp + (int64_t) row0 * stride_row_x + kb, gth, 0ULL);
            } else {
                f.r0.v0 = f.r0.v1 = f.r0.v2 = make_uint4(0U, 0U, 0U, 0U);
            }
            if (has_r1) {
                f.r1 = nvfp4_load_4blk(w_exp + (int64_t) row1 * stride_row_x + kb, gth, 0ULL);
            } else {
                f.r1.v0 = f.r1.v1 = f.r1.v2 = make_uint4(0U, 0U, 0U, 0U);
            }
        } else {
            f.r0.v0 = f.r0.v1 = f.r0.v2 = make_uint4(0U, 0U, 0U, 0U);
            f.r1.v0 = f.r1.v1 = f.r1.v2 = make_uint4(0U, 0U, 0U, 0U);
        }
    };

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    nvfp4_4blk_pair nxt_w;
    if (u_start < U) {
        load_w4(s_uexp[u_start], 0, nxt_w);
    }

#pragma unroll 1
    for (int u = u_start; u < U; u += stride_u) {
        const int32_t  expert    = s_uexp[u];
        const bool     valid_exp = (expert >= 0 && expert < n_experts);
        const uint64_t mask      = s_umask[u];
        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;

        const uint32_t tm_gid = (valid_exp && gid < n_tokens)
            ? (uint32_t(mask >> (gid * n_expert_used)) & slot_bits) : 0U;
        const bool tok_active = (tm_gid != 0U);
        int ch_y = 0;
        if (tok_active && nchannels_y > 1) {
            const int sl_gid = __ffs(tm_gid) - 1;
            ch_y = sl_gid % nchannels_y;
        }
        const nv_bfloat16 * xb_exp = (X_BF16_INT && tok_active)
            ? (reinterpret_cast<const nv_bfloat16 *>(x_ptr) + (int64_t) gid * stride_col_y + (int64_t) ch_y * stride_channel_y)
            : nullptr;
        const float * xf_exp = (!X_BF16_INT && tok_active)
            ? (x_ptr + (int64_t) gid * stride_col_y + (int64_t) ch_y * stride_channel_y)
            : nullptr;

        auto run_quad = [&](const nvfp4_4blk_pair & cur_w, int k_off) {
            if (!valid_exp) {
                return;
            }
            auto step_blk = [&](auto blk_tag) {
                constexpr int B = decltype(blk_tag)::value;
                uint8_t r0_d, r1_d;
                uint32_t r0_q0, r0_q1, r1_q0, r1_q1;
                nvfp4_unpack_4blk_k<B>(cur_w.r0, gth, r0_d, r0_q0, r0_q1);
                nvfp4_unpack_4blk_k<B>(cur_w.r1, gth, r1_d, r1_q0, r1_q1);
                uint32_t xb[4][2] = {};
                if (tok_active) {
                    if constexpr (X_BF16_INT) {
                        const uint4 * qp = reinterpret_cast<const uint4 *>(xb_exp + k_off + B * 64 + gth * 16);
                        const uint4 v0 = qp[0], v1 = qp[1];
                        xb[0][0] = v0.x; xb[0][1] = v0.y;
                        xb[1][0] = v0.z; xb[1][1] = v0.w;
                        xb[2][0] = v1.x; xb[2][1] = v1.y;
                        xb[3][0] = v1.z; xb[3][1] = v1.w;
                    } else {
                        const float4 * xp = reinterpret_cast<const float4 *>(xf_exp + k_off + B * 64 + gth * 16);
                        nvfp4_pack_x_blk64(xp[0], xp[1], xp[2], xp[3], xb);
                    }
                }
                nvfp4_mma_blk64(r0_d, r0_q0, r0_q1, r1_d, r1_q0, r1_q1, xb, c0, c1, c2, c3);
            };
            step_blk(std::integral_constant<int, 0>{});
            step_blk(std::integral_constant<int, 1>{});
            step_blk(std::integral_constant<int, 2>{});
            step_blk(std::integral_constant<int, 3>{});
        };

        if constexpr (K_QUADS == 1) {
            const nvfp4_4blk_pair cur_w = nxt_w;
            if (u + stride_u < U) {
                load_w4(s_uexp[u + stride_u], 0, nxt_w);
            }
            run_quad(cur_w, 0);
        } else {
            const nvfp4_4blk_pair cur_w0 = nxt_w;
            nvfp4_4blk_pair cur_w1;
            load_w4(expert, 4, cur_w1);
            run_quad(cur_w0, 0);
            if (u + stride_u < U) {
                load_w4(s_uexp[u + stride_u], 0, nxt_w);
            }
            run_quad(cur_w1, 256);
        }

        if (valid_exp) {
            const float xsc = (x_scale_p ? x_scale_p[expert] : 1.0f) * mma_restore;
            if (t0 < n_tokens) {
                uint32_t tm0 = uint32_t(mask >> (t0 * n_expert_used)) & slot_bits;
                if (tm0) {
                    float wt0 = 0.0f;
                    while (tm0) {
                        const int sl = __ffs(tm0) - 1;
                        tm0 &= tm0 - 1U;
                        wt0 += s_wts[t0 * n_expert_used + sl];
                    }
                    const float sc0 = xsc * wt0;
                    acc0 = fmaf(c0, sc0, acc0);
                    acc2 = fmaf(c2, sc0, acc2);
                }
            }
            if (t1 < n_tokens) {
                uint32_t tm1 = uint32_t(mask >> (t1 * n_expert_used)) & slot_bits;
                if (tm1) {
                    float wt1 = 0.0f;
                    while (tm1) {
                        const int sl = __ffs(tm1) - 1;
                        tm1 &= tm1 - 1U;
                        wt1 += s_wts[t1 * n_expert_used + sl];
                    }
                    const float sc1 = xsc * wt1;
                    acc1 = fmaf(c1, sc1, acc1);
                    acc3 = fmaf(c3, sc1, acc3);
                }
            }
        }
    }

    s_part[warp][0][lane] = acc0;
    s_part[warp][1][lane] = acc1;
    s_part[warp][2][lane] = acc2;
    s_part[warp][3][lane] = acc3;

    auto compute_epilogue_params = [&]() {
        if constexpr (HAS_SHEXP) {
            if (shgate_w_p != nullptr) {
                const int ncols2 = nrows_x / 2;
                for (int tok = warp; tok < n_tokens; tok += NWARPS) {
                    const float2 * x2 = reinterpret_cast<const float2 *>(shgate_x_p + (int64_t) tok * stride_shgate_x);
                    float sum_g = 0.0f;
                    for (int col2 = lane; col2 < ncols2; col2 += 32) {
                        float2 tw;
                        if constexpr (SHEXP_BF16) {
                            tw = __bfloat1622float2(reinterpret_cast<const nv_bfloat162 *>(shgate_w_p)[col2]);
                        } else {
                            tw = reinterpret_cast<const float2 *>(shgate_w_p)[col2];
                        }
                        const float2 tx = x2[col2];
                        ggml_cuda_mad(sum_g, tw.x, tx.x);
                        ggml_cuda_mad(sum_g, tw.y, tx.y);
                    }
                    sum_g = warp_reduce_sum(sum_g);
                    if (lane == 0) {
                        s_shgate[tok] = 1.0f / (1.0f + expf(-sum_g));
                    }
                }
            }
        }
        if constexpr (HAS_HC_POST) {
            if (tid < n_tokens * 4) {
                const int t = tid >> 2;
                const int h = tid & 3;
                const float pv_raw = hc_inj_ptr[(int64_t) h * hc_inj_sp0 + (int64_t) t * hc_inj_sp1];
                const float scaled = __fmaf_rn(hc_inj_scale, pv_raw, 0.0f);
                s_pv[t][h] = __fmaf_rn(2.0f, 1.0f / (1.0f + expf(-scaled)), 0.0f);
            }
        }
    };

    auto emit_val = [&](int tok, int row, float val) {
        if (tok < n_tokens && row < nrows_x) {
            if constexpr (HAS_SHEXP) {
                const float sh_v = shexp_out_ptr[(int64_t) tok * stride_shexp_out + row];
                val = __fadd_rn(val, (shgate_w_p != nullptr) ? __fmul_rn(sh_v, s_shgate[tok]) : sh_v);
            }
            if constexpr (HAS_HC_POST) {
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    const int64_t idx = ((int64_t) tok * 4 + h) * nrows_x + row;
                    dst_ptr[idx] = __fadd_rn(hc_res_ptr[idx], __fmul_rn(val, s_pv[tok][h]));
                }
            } else {
                dst_ptr[(int64_t) tok * nrows_x + row] = val;
            }
        }
    };

    if (split_u == 1) {
        compute_epilogue_params();
        __syncthreads();
        if (warp == 0) {
            float s0 = s_part[0][0][lane] + s_part[1][0][lane] + s_part[2][0][lane] + s_part[3][0][lane];
            float s1 = s_part[0][1][lane] + s_part[1][1][lane] + s_part[2][1][lane] + s_part[3][1][lane];
            float s2 = s_part[0][2][lane] + s_part[1][2][lane] + s_part[2][2][lane] + s_part[3][2][lane];
            float s3 = s_part[0][3][lane] + s_part[1][3][lane] + s_part[2][3][lane] + s_part[3][3][lane];
            emit_val(t0, row0, s0);
            emit_val(t1, row0, s1);
            emit_val(t0, row1, s2);
            emit_val(t1, row1, s3);
        }
        return;
    }

    __syncthreads();
    if (warp == 0) {
        float s0 = s_part[0][0][lane] + s_part[1][0][lane] + s_part[2][0][lane] + s_part[3][0][lane];
        float s1 = s_part[0][1][lane] + s_part[1][1][lane] + s_part[2][1][lane] + s_part[3][1][lane];
        float s2 = s_part[0][2][lane] + s_part[1][2][lane] + s_part[2][2][lane] + s_part[3][2][lane];
        float s3 = s_part[0][3][lane] + s_part[1][3][lane] + s_part[2][3][lane] + s_part[3][3][lane];
        reinterpret_cast<float4 *>(partials_ptr)[((int64_t) gy * n_tiles + bx) * 32 + lane] =
            make_float4(s0, s1, s2, s3);
    }
    __syncthreads();
    __threadfence();

    __shared__ bool s_is_last;
    if (tid == 0) {
        const unsigned int prev = atomicAdd(&done_ptr[bx], 1u);
        s_is_last = (prev == (unsigned int) (split_u - 1));
        if (s_is_last) {
            asm volatile("st.global.cg.u32 [%0], %1;" :: "l"(&done_ptr[bx]), "r"(0u) : "memory");
        }
    }
    __syncthreads();

    if (s_is_last) {
        compute_epilogue_params();
        if constexpr (HAS_SHEXP || HAS_HC_POST) {
            __syncthreads();
        }
        if (warp == 0) {
            float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int g = 0; g < split_u; ++g) {
                const float4 * pp = reinterpret_cast<const float4 *>(partials_ptr) + ((int64_t) g * n_tiles + bx) * 32 + lane;
                uint4 raw;
                asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
                    : "=r"(raw.x), "=r"(raw.y), "=r"(raw.z), "=r"(raw.w) : "l"(pp));
                const float4 pv = *reinterpret_cast<const float4 *>(&raw);
                sum.x += pv.x; sum.y += pv.y; sum.z += pv.z; sum.w += pv.w;
            }
            emit_val(t0, row0, sum.x);
            emit_val(t1, row0, sum.y);
            emit_val(t0, row1, sum.z);
            emit_val(t1, row1, sum.w);
        }
    }
#else
    GGML_UNUSED_VARS(vx_ptr, x_ptr, ids_ptr, x_scale_ptr, weights_ptr,
        shgate_w_ptr, shgate_x_ptr, shexp_out_ptr, hc_res_ptr, hc_inj_ptr,
        partials_ptr, done_ptr, dst_ptr,
        ncols_x, nrows_x, n_experts, n_expert_used, n_tokens, nchannels_y, split_u,
        stride_row_x, stride_channel_x, stride_channel_y, stride_col_y, stride_col_ids,
        stride_shgate_x, stride_shexp_out, hc_inj_sp0, hc_inj_sp1, hc_inj_scale);
    NO_DEVICE_CODE;
#endif
}

// 16-warp (4 experts x 4 K-groups) coalesced double-buffered m16n8k16 NVFP4 down_exps + deterministic
// weighted reduction + shared-expert gate + HC post-inject for speculative verify (K == 512, 2 <= T <= 8):
// 128 CTAs (1 single wave on Blackwell), reads each unique expert weight ONCE with 100%-coalesced 32B
// block_nvfp4 loads, prefetches the first 4 experts before pdl_sync(), and double-buffers W+X across experts.
template <bool HAS_SHEXP, bool SHEXP_BF16, bool HAS_HC_POST, bool PRELOAD_W, bool X_BF16_INT = false, int DOWN_GROUPS = 4>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
static __global__ __launch_bounds__((4 * DOWN_GROUPS) * 32, DOWN_GROUPS == 2 ? 3 : (DOWN_GROUPS == 3 ? 2 : 1)) void nvfp4_moe_down_reduce_t8_mma(
#else
static __global__ __launch_bounds__((4 * DOWN_GROUPS) * 32, DOWN_GROUPS == 3 ? 2 : 1) void nvfp4_moe_down_reduce_t8_mma(
#endif
        const void * vx_ptr,
        const float * x_ptr,
        const int32_t * ids_ptr,
        const float * x_scale_ptr,
        const float * weights_ptr,
        const void * shgate_w_ptr,
        const float * shgate_x_ptr,
        const float * shexp_out_ptr,
        const float * hc_res_ptr,
        const float * hc_inj_ptr,
        float * dst_ptr,
        const int ncols_x, const int nrows_x, const int n_experts, const int n_expert_used,
        const int n_tokens, const int nchannels_y,
        const int64_t stride_row_x, const int64_t stride_channel_x,
        const int64_t stride_channel_y, const int64_t stride_col_y, const int64_t stride_col_ids,
        const int64_t stride_shgate_x, const int64_t stride_shexp_out,
        const int64_t hc_inj_sp0, const int64_t hc_inj_sp1, const float hc_inj_scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    const void * GGML_CUDA_RESTRICT vx_p        = vx_ptr;
    const float * GGML_CUDA_RESTRICT x_scale_p  = x_scale_ptr;
    const void * GGML_CUDA_RESTRICT shgate_w_p  = shgate_w_ptr;
    const float * GGML_CUDA_RESTRICT shgate_x_p = shgate_x_ptr;

    constexpr int DOWN_PAR = 4; // 4 experts processed concurrently per iteration
    constexpr int NWARPS   = DOWN_PAR * DOWN_GROUPS;

    const int lane   = threadIdx.x; // 0..31
    const int warp   = threadIdx.y; // 0..NWARPS-1
    const int tid    = warp * 32 + lane;
    const int gid    = lane >> 2;   // 0..7
    const int gth    = lane & 3;    // 0..3
    const int p      = warp / DOWN_GROUPS; // 0..3 (expert slot)
    const int kg     = warp % DOWN_GROUPS; // 0..DOWN_GROUPS-1 (K-group)
    const int m0     = blockIdx.x * 16;
    const int row0   = m0 + gid;
    const int row1   = m0 + gid + 8;
    const bool has_r0 = row0 < nrows_x;
    const bool has_r1 = row1 < nrows_x;
    const int nslots = n_tokens * n_expert_used;
    const uint32_t slot_bits = (1U << n_expert_used) - 1U;

    if constexpr (!PRELOAD_W) {
        ggml_cuda_pdl_sync();
        ggml_cuda_pdl_lc();
    }

    __shared__ float    s_part[2][NWARPS][4][32];
    __shared__ float    s_y[8][8][18];
    __shared__ int32_t  s_uexp[64];
    __shared__ uint64_t s_umask[64];
    __shared__ int      s_nuniq;
    __shared__ float    s_shgate[8];
    __shared__ float    s_pv[8][4];

    // Overlap shgate + hc_inj + ids deduplication across warps before pdl_sync() when PRELOAD_W.
    if constexpr (HAS_SHEXP) {
        if (shgate_w_p != nullptr && warp >= 1 && warp <= n_tokens) {
            const int tok = warp - 1;
            const int ncols2 = nrows_x / 2;
            const float2 * x2 = reinterpret_cast<const float2 *>(shgate_x_p + (int64_t) tok * stride_shgate_x);
            float sum_g = 0.0f;
            for (int col2 = lane; col2 < ncols2; col2 += 32) {
                float2 tw;
                if constexpr (SHEXP_BF16) {
                    tw = __bfloat1622float2(reinterpret_cast<const nv_bfloat162 *>(shgate_w_p)[col2]);
                } else {
                    tw = reinterpret_cast<const float2 *>(shgate_w_p)[col2];
                }
                const float2 tx = PRELOAD_W ? __ldcg(x2 + col2) : x2[col2];
                ggml_cuda_mad(sum_g, tw.x, tx.x);
                ggml_cuda_mad(sum_g, tw.y, tx.y);
            }
            sum_g = warp_reduce_sum(sum_g);
            if (lane == 0) {
                s_shgate[tok] = 1.0f / (1.0f + expf(-sum_g));
            }
        }
    }

    if constexpr (HAS_HC_POST) {
        if (warp == NWARPS - 1 && lane < n_tokens * 4) {
            const int t = lane >> 2;
            const int h = lane & 3;
            const float * pj = hc_inj_ptr + (int64_t) h * hc_inj_sp0 + (int64_t) t * hc_inj_sp1;
            const float pv_raw = PRELOAD_W ? __ldcg(pj) : *pj;
            const float scaled = __fmaf_rn(hc_inj_scale, pv_raw, 0.0f);
            s_pv[t][h] = __fmaf_rn(2.0f, 1.0f / (1.0f + expf(-scaled)), 0.0f);
        }
    }

    if (warp == 0) {
        const int s_lo = lane;
        const int s_hi = lane + 32;
        int e_lo = -1, e_hi = -1;
        if (s_lo < nslots) {
            const int tok = s_lo / n_expert_used;
            const int sl  = s_lo - tok * n_expert_used;
            const int32_t * pid = ids_ptr + (int64_t) tok * stride_col_ids + sl;
            e_lo = PRELOAD_W ? nvfp4_ld_settled_i32(pid) : *pid;
        }
        if (s_hi < nslots) {
            const int tok = s_hi / n_expert_used;
            const int sl  = s_hi - tok * n_expert_used;
            const int32_t * pid = ids_ptr + (int64_t) tok * stride_col_ids + sl;
            e_hi = PRELOAD_W ? nvfp4_ld_settled_i32(pid) : *pid;
        }
        uint64_t rem = (nslots == 64) ? ~0ULL : ((1ULL << nslots) - 1ULL);
        int u = 0;
        while (rem) {
            const int first = __ffsll((long long) rem) - 1;
            const int exp   = __shfl_sync(0xffffffffU, first < 32 ? e_lo : e_hi, first & 31);
            const uint32_t m_lo = __ballot_sync(0xffffffffU, s_lo < nslots && e_lo == exp);
            const uint32_t m_hi = __ballot_sync(0xffffffffU, s_hi < nslots && e_hi == exp);
            const uint64_t mask = (uint64_t(m_lo) | (uint64_t(m_hi) << 32)) & rem;
            uint64_t group_mask = mask;
            if (nchannels_y > 1) {
                uint64_t lane_bit = 0ULL;
                if (lane < n_tokens) {
                    const uint32_t tm = uint32_t(mask >> (lane * n_expert_used)) & slot_bits;
                    if (tm) {
                        const uint32_t low = tm & (~tm + 1U);
                        lane_bit = uint64_t(low) << (lane * n_expert_used);
                    }
                }
                lane_bit |= __shfl_xor_sync(0xffffffffU, lane_bit, 1);
                lane_bit |= __shfl_xor_sync(0xffffffffU, lane_bit, 2);
                lane_bit |= __shfl_xor_sync(0xffffffffU, lane_bit, 4);
                group_mask = __shfl_sync(0xffffffffU, lane_bit, 0);
            }
            rem &= ~group_mask;
            if (lane == 0) {
                s_uexp[u]  = exp;
                s_umask[u] = group_mask;
            }
            ++u;
        }
        if (lane == 0) {
            s_nuniq = u;
        }
    }
    __syncthreads();

    const int U = s_nuniq;

    // On Ampere/Ada (sm_80..89), avoid double-buffering x0..x3 in registers (32 extra regs/thread
    // pushes DOWN_GROUPS=2 to 128 regs -> 2 CTAs/SM); down_x is tiny (32-64 KB) and L1/L2-hot.
#if defined(BLACKWELL_MMA_AVAILABLE)
    constexpr bool DBUF_X = X_BF16_INT;
#else
    constexpr bool DBUF_X = false;
#endif
    struct nvfp4_down_w_frag {
        nvfp4_2blk_raw r0, r1;
        uint4 x0, x1, x2, x3; // used when DBUF_X: 32 pre-interleaved BF16 activations (64 B)
    };

    const int n_pairs = ncols_x / (2 * QK_NVFP4);
    const uint64_t w_l2_pol = nvfp4_l2_evict_first_policy();
    auto load_w = [&](int u, int pair, nvfp4_down_w_frag & f) {
        const int32_t expert = s_uexp[u];
        if (expert >= 0 && expert < n_experts) {
            const block_nvfp4 * w_exp = (const block_nvfp4 *) vx_p + (int64_t) expert * stride_channel_x;
            const int kb0 = pair * 2;
            if (has_r0) {
                f.r0 = nvfp4_load_2blk(w_exp + (int64_t) row0 * stride_row_x + kb0, gth, w_l2_pol);
            } else {
                f.r0.v0 = f.r0.v1 = f.r0.v2 = make_uint2(0U, 0U);
            }
            if (has_r1) {
                f.r1 = nvfp4_load_2blk(w_exp + (int64_t) row1 * stride_row_x + kb0, gth, w_l2_pol);
            } else {
                f.r1.v0 = f.r1.v1 = f.r1.v2 = make_uint2(0U, 0U);
            }
        } else {
            f.r0.v0 = f.r0.v1 = f.r0.v2 = make_uint2(0U, 0U);
            f.r1.v0 = f.r1.v1 = f.r1.v2 = make_uint2(0U, 0U);
        }
    };

    auto load_x_bf16 = [&](int u, int pair, nvfp4_down_w_frag & f) {
        if constexpr (DBUF_X) {
            const int32_t expert = s_uexp[u];
            const uint64_t mask = s_umask[u];
            const uint32_t tm_gid = (expert >= 0 && expert < n_experts && gid < n_tokens)
                ? (uint32_t(mask >> (gid * n_expert_used)) & slot_bits) : 0U;
            if (tm_gid != 0U) {
                const int sl_gid = __ffs(tm_gid) - 1;
                const int ch_y   = (nchannels_y == 1) ? 0 : (sl_gid % nchannels_y);
                const nv_bfloat16 * xb_base = reinterpret_cast<const nv_bfloat16 *>(x_ptr) +
                    (int64_t) gid * stride_col_y + (int64_t) ch_y * stride_channel_y + pair * 128;
                const uint4 * qp0 = reinterpret_cast<const uint4 *>(xb_base + gth * 16);
                const uint4 * qp1 = reinterpret_cast<const uint4 *>(xb_base + 64 + gth * 16);
                f.x0 = qp0[0]; f.x1 = qp0[1];
                f.x2 = qp1[0]; f.x3 = qp1[1];
            } else {
                f.x0 = f.x1 = f.x2 = f.x3 = make_uint4(0U, 0U, 0U, 0U);
            }
        }
    };

    nvfp4_down_w_frag nxt_w;
    if (p < U && kg < n_pairs) {
        load_w(p, kg, nxt_w);
    }

    if constexpr (PRELOAD_W) {
        ggml_cuda_pdl_sync();
        ggml_cuda_pdl_lc();
    }

    if constexpr (DBUF_X) {
        if (p < U && kg < n_pairs) {
            load_x_bf16(p, kg, nxt_w);
        }
    }

    // Preload epilogue inputs into registers so L2/DRAM latency hides behind the W2 MMA loop.
    float pre_sh = 0.0f;
    float pre_res[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    if (tid < n_tokens * 16) {
        const int tok = tid >> 4;
        const int row = m0 + (tid & 15);
        if (row < nrows_x) {
            if constexpr (HAS_SHEXP) {
                pre_sh = shexp_out_ptr[(int64_t) tok * stride_shexp_out + row];
            }
            if constexpr (HAS_HC_POST) {
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    pre_res[h] = hc_res_ptr[((int64_t) tok * 4 + h) * nrows_x + row];
                }
            }
        }
    }

    int stage = 0;
#pragma unroll 1
    for (int base = 0; base < U; base += DOWN_PAR) {
        const int u = base + p;
        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
        if (u < U && kg < n_pairs) {
            const int32_t expert = s_uexp[u];
            const bool valid_exp = (expert >= 0 && expert < n_experts);
            const uint64_t mask  = s_umask[u];
            const uint32_t tm_gid = (valid_exp && gid < n_tokens)
                ? (uint32_t(mask >> (gid * n_expert_used)) & slot_bits) : 0U;
            const bool tok_active = (tm_gid != 0U);
            const float * x_tok_base = nullptr;
            const nv_bfloat16 * xb_tok_base = nullptr;
            if constexpr (!DBUF_X) {
                if (tok_active) {
                    const int sl_gid = __ffs(tm_gid) - 1;
                    const int ch_y   = (nchannels_y == 1) ? 0 : (sl_gid % nchannels_y);
                    if constexpr (X_BF16_INT) {
                        xb_tok_base = reinterpret_cast<const nv_bfloat16 *>(x_ptr) +
                            (int64_t) gid * stride_col_y + (int64_t) ch_y * stride_channel_y;
                    } else {
                        x_tok_base = x_ptr + (int64_t) gid * stride_col_y + (int64_t) ch_y * stride_channel_y;
                    }
                }
            }
            for (int pair = kg; pair < n_pairs; pair += DOWN_GROUPS) {
                const nvfp4_down_w_frag cur_w = nxt_w;
                const int next_pair = pair + DOWN_GROUPS;
                if (next_pair < n_pairs) {
                    load_w(u, next_pair, nxt_w);
                    if constexpr (DBUF_X) {
                        load_x_bf16(u, next_pair, nxt_w);
                    }
                } else if (u + DOWN_PAR < U) {
                    load_w(u + DOWN_PAR, kg, nxt_w);
                    if constexpr (DBUF_X) {
                        load_x_bf16(u + DOWN_PAR, kg, nxt_w);
                    }
                }
                if (valid_exp) {
                    uint8_t r0_d0, r0_d1, r1_d0, r1_d1;
                    uint32_t r0_q00, r0_q01, r0_q10, r0_q11;
                    uint32_t r1_q00, r1_q01, r1_q10, r1_q11;
                    nvfp4_unpack_2blk(cur_w.r0, gth, r0_d0, r0_q00, r0_q01, r0_d1, r0_q10, r0_q11);
                    nvfp4_unpack_2blk(cur_w.r1, gth, r1_d0, r1_q00, r1_q01, r1_d1, r1_q10, r1_q11);
                    if constexpr (DBUF_X) {
                        const uint32_t xb0[4][2] = {
                            { cur_w.x0.x, cur_w.x0.y },
                            { cur_w.x0.z, cur_w.x0.w },
                            { cur_w.x1.x, cur_w.x1.y },
                            { cur_w.x1.z, cur_w.x1.w },
                        };
                        nvfp4_mma_blk64(r0_d0, r0_q00, r0_q01, r1_d0, r1_q00, r1_q01, xb0, c0, c1, c2, c3);
                        const uint32_t xb1[4][2] = {
                            { cur_w.x2.x, cur_w.x2.y },
                            { cur_w.x2.z, cur_w.x2.w },
                            { cur_w.x3.x, cur_w.x3.y },
                            { cur_w.x3.z, cur_w.x3.w },
                        };
                        nvfp4_mma_blk64(r0_d1, r0_q10, r0_q11, r1_d1, r1_q10, r1_q11, xb1, c0, c1, c2, c3);
                    } else if constexpr (X_BF16_INT) {
                        const nv_bfloat16 * xb_base = tok_active ? (xb_tok_base + pair * 128) : nullptr;
                        {
                            uint32_t xb0[4][2] = {};
                            if (tok_active) {
                                const uint4 * qp0 = reinterpret_cast<const uint4 *>(xb_base + gth * 16);
                                const uint4 v0 = qp0[0], v1 = qp0[1];
                                xb0[0][0] = v0.x; xb0[0][1] = v0.y;
                                xb0[1][0] = v0.z; xb0[1][1] = v0.w;
                                xb0[2][0] = v1.x; xb0[2][1] = v1.y;
                                xb0[3][0] = v1.z; xb0[3][1] = v1.w;
                            }
                            nvfp4_mma_blk64(r0_d0, r0_q00, r0_q01, r1_d0, r1_q00, r1_q01, xb0, c0, c1, c2, c3);
                        }
                        {
                            uint32_t xb1[4][2] = {};
                            if (tok_active) {
                                const uint4 * qp1 = reinterpret_cast<const uint4 *>(xb_base + 64 + gth * 16);
                                const uint4 v2 = qp1[0], v3 = qp1[1];
                                xb1[0][0] = v2.x; xb1[0][1] = v2.y;
                                xb1[1][0] = v2.z; xb1[1][1] = v2.w;
                                xb1[2][0] = v3.x; xb1[2][1] = v3.y;
                                xb1[3][0] = v3.z; xb1[3][1] = v3.w;
                            }
                            nvfp4_mma_blk64(r0_d1, r0_q10, r0_q11, r1_d1, r1_q10, r1_q11, xb1, c0, c1, c2, c3);
                        }
                    } else {
                        const float * x_tok = tok_active ? (x_tok_base + pair * 128) : nullptr;
                        {
                            uint32_t xb[4][2] = {};
                            if (tok_active) {
                                const float4 * xp0 = reinterpret_cast<const float4 *>(x_tok + gth * 16);
                                nvfp4_pack_x_blk64(xp0[0], xp0[1], xp0[2], xp0[3], xb);
                            }
                            nvfp4_mma_blk64(r0_d0, r0_q00, r0_q01, r1_d0, r1_q00, r1_q01, xb, c0, c1, c2, c3);
                        }
                        {
                            uint32_t xb[4][2] = {};
                            if (tok_active) {
                                const float4 * xp1 = reinterpret_cast<const float4 *>(x_tok + 64 + gth * 16);
                                nvfp4_pack_x_blk64(xp1[0], xp1[1], xp1[2], xp1[3], xb);
                            }
                            nvfp4_mma_blk64(r0_d1, r0_q10, r0_q11, r1_d1, r1_q10, r1_q11, xb, c0, c1, c2, c3);
                        }
                    }
                }
            }
        }

        s_part[stage][warp][0][lane] = c0;
        s_part[stage][warp][1][lane] = c1;
        s_part[stage][warp][2][lane] = c2;
        s_part[stage][warp][3][lane] = c3;
        __syncthreads();

        if (warp < DOWN_PAR) {
            const int uu = base + warp;
            if (uu < U) {
                const int32_t  expert = s_uexp[uu];
                const uint64_t mask   = s_umask[uu];
                const bool valid_exp  = (expert >= 0 && expert < n_experts);
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                if (valid_exp) {
#pragma unroll
                    for (int j = 0; j < DOWN_GROUPS; ++j) {
                        const int w_idx = warp * DOWN_GROUPS + j;
                        s0 += s_part[stage][w_idx][0][lane];
                        s1 += s_part[stage][w_idx][1][lane];
                        s2 += s_part[stage][w_idx][2][lane];
                        s3 += s_part[stage][w_idx][3][lane];
                    }
                }
                const float es = ((valid_exp && x_scale_p) ? x_scale_p[expert] : 1.0f) * nvfp4_mma_restore_scale();
                const int t0 = 2 * gth + 0;
                const int t1 = 2 * gth + 1;
                if (t0 < n_tokens) {
                    uint32_t tm = uint32_t(mask >> (t0 * n_expert_used)) & slot_bits;
                    const float v0 = valid_exp ? __fmul_rn(s0, es) : 0.0f;
                    const float v2 = valid_exp ? __fmul_rn(s2, es) : 0.0f;
                    while (tm) {
                        const int sl = __ffs(tm) - 1;
                        tm &= tm - 1U;
                        s_y[t0][sl][gid]     = v0;
                        s_y[t0][sl][gid + 8] = v2;
                    }
                }
                if (t1 < n_tokens) {
                    uint32_t tm = uint32_t(mask >> (t1 * n_expert_used)) & slot_bits;
                    const float v1 = valid_exp ? __fmul_rn(s1, es) : 0.0f;
                    const float v3 = valid_exp ? __fmul_rn(s3, es) : 0.0f;
                    while (tm) {
                        const int sl = __ffs(tm) - 1;
                        tm &= tm - 1U;
                        s_y[t1][sl][gid]     = v1;
                        s_y[t1][sl][gid + 8] = v3;
                    }
                }
            }
        }
        stage ^= 1;
    }

    __syncthreads();

    if (tid < n_tokens * 16) {
        const int tok   = tid >> 4;
        const int r_loc = tid & 15;
        const int row   = m0 + r_loc;
        if (row < nrows_x) {
            const float * w_tok = weights_ptr + (int64_t) tok * n_expert_used;
            float val = __fmul_rn(s_y[tok][0][r_loc], w_tok[0]);
            for (int j = 1; j < n_expert_used; ++j) {
                val = __fadd_rn(val, __fmul_rn(s_y[tok][j][r_loc], w_tok[j]));
            }
            if constexpr (HAS_SHEXP) {
                val = __fadd_rn(val, (shgate_w_p != nullptr) ? __fmul_rn(pre_sh, s_shgate[tok]) : pre_sh);
            }
            if constexpr (HAS_HC_POST) {
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    const int64_t idx = ((int64_t) tok * 4 + h) * nrows_x + row;
                    dst_ptr[idx] = __fadd_rn(pre_res[h], __fmul_rn(val, s_pv[tok][h]));
                }
            } else {
                dst_ptr[(int64_t) tok * nrows_x + row] = val;
            }
        }
    }
#else
    GGML_UNUSED_VARS(vx_ptr, x_ptr, ids_ptr, x_scale_ptr, weights_ptr,
        shgate_w_ptr, shgate_x_ptr, shexp_out_ptr, hc_res_ptr, hc_inj_ptr, dst_ptr,
        ncols_x, nrows_x, n_experts, n_expert_used, n_tokens, nchannels_y,
        stride_row_x, stride_channel_x, stride_channel_y, stride_col_y, stride_col_ids,
        stride_shgate_x, stride_shexp_out, hc_inj_sp0, hc_inj_sp1, hc_inj_scale);
    NO_DEVICE_CODE;
#endif
}

// 16-warp (4 experts x 4 K-groups, or barrier-free 16 experts x 1 K-group when DOWN_GROUPS=1, K_STEPS=4),
// 16-row-per-CTA coalesced double-buffered m16n8k16 NVFP4 down_exps +
// deterministic weighted reduction + shared-expert gate + HC post-inject for speculative verify (2 <= T <= 16).
template <bool HAS_SHEXP, bool SHEXP_BF16, bool HAS_HC_POST, bool PRELOAD_W, bool X_BF16_INT = false, int N_TILES = 2, int DOWN_GROUPS = 4, int K_STEPS = 1>
static __global__ __launch_bounds__(16 * 32, 1) void nvfp4_moe_down_reduce_t16_mma(
        const void * vx_ptr,
        const float * x_ptr,
        const int32_t * ids_ptr,
        const float * x_scale_ptr,
        const float * weights_ptr,
        const void * shgate_w_ptr,
        const float * shgate_x_ptr,
        const float * shexp_out_ptr,
        const float * hc_res_ptr,
        const float * hc_inj_ptr,
        float * dst_ptr,
        const int ncols_x, const int nrows_x, const int n_experts, const int n_expert_used,
        const int n_tokens, const int nchannels_y,
        const int64_t stride_row_x, const int64_t stride_channel_x,
        const int64_t stride_channel_y, const int64_t stride_col_y, const int64_t stride_col_ids,
        const int64_t stride_shgate_x, const int64_t stride_shexp_out,
        const int64_t hc_inj_sp0, const int64_t hc_inj_sp1, const float hc_inj_scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    const void * GGML_CUDA_RESTRICT vx_p        = vx_ptr;
    const float * GGML_CUDA_RESTRICT x_scale_p  = x_scale_ptr;
    const void * GGML_CUDA_RESTRICT shgate_w_p  = shgate_w_ptr;
    const float * GGML_CUDA_RESTRICT shgate_x_p = shgate_x_ptr;

    constexpr int NWARPS    = 16;
    constexpr int DOWN_PAR  = NWARPS / DOWN_GROUPS; // 16 when DOWN_GROUPS=1, 4 when DOWN_GROUPS=4
    constexpr int M_TILE    = 16;
    constexpr int T_MAX     = 8 * N_TILES;
    constexpr int MAX_SLOTS = 64 * N_TILES;

    const int lane   = threadIdx.x; // 0..31
    const int warp   = threadIdx.y; // 0..15
    const int tid    = warp * 32 + lane;
    const int gid    = lane >> 2;   // 0..7
    const int gth    = lane & 3;    // 0..3
    const int p      = (DOWN_GROUPS == 1) ? warp : (warp / DOWN_GROUPS);
    const int kg     = (DOWN_GROUPS == 1) ? 0    : (warp % DOWN_GROUPS);
    const int m0     = blockIdx.x * M_TILE;
    const int row0   = m0 + gid;
    const int row1   = m0 + gid + 8;
    const bool has_r0 = row0 < nrows_x;
    const bool has_r1 = row1 < nrows_x;
    const int nslots = n_tokens * n_expert_used;
    const uint32_t slot_bits = (1U << n_expert_used) - 1U;
    GGML_UNUSED(ncols_x);

    if constexpr (!PRELOAD_W) {
        ggml_cuda_pdl_sync();
        ggml_cuda_pdl_lc();
    }

    __shared__ float    s_part[DOWN_GROUPS > 1 ? 2 : 1][DOWN_GROUPS > 1 ? NWARPS : 1][DOWN_GROUPS > 1 ? N_TILES : 1][DOWN_GROUPS > 1 ? 4 : 1][DOWN_GROUPS > 1 ? 32 : 1];
    __shared__ float    s_y[T_MAX][8][18];
    __shared__ int32_t  s_uexp[MAX_SLOTS];
    __shared__ uint64_t s_umask_lo[MAX_SLOTS];
    __shared__ uint64_t s_umask_hi[N_TILES > 1 ? MAX_SLOTS : 1];
    __shared__ int      s_nuniq;
    __shared__ float    s_shgate[T_MAX];
    __shared__ float    s_pv[T_MAX][4];

    // Overlap shgate + hc_inj + ids deduplication across warps before pdl_sync() when PRELOAD_W.
    if constexpr (HAS_SHEXP) {
        constexpr int sh_warps = NWARPS - 1 - (HAS_HC_POST ? 1 : 0);
        if (shgate_w_p != nullptr && warp >= 1 && warp <= sh_warps) {
            const int ncols2 = nrows_x / 2;
            for (int tok = warp - 1; tok < n_tokens; tok += sh_warps) {
                const float2 * x2 = reinterpret_cast<const float2 *>(shgate_x_p + (int64_t) tok * stride_shgate_x);
                float sum_g = 0.0f;
                for (int col2 = lane; col2 < ncols2; col2 += 32) {
                    float2 tw;
                    if constexpr (SHEXP_BF16) {
                        tw = __bfloat1622float2(reinterpret_cast<const nv_bfloat162 *>(shgate_w_p)[col2]);
                    } else {
                        tw = reinterpret_cast<const float2 *>(shgate_w_p)[col2];
                    }
                    const float2 tx = PRELOAD_W ? __ldcg(x2 + col2) : x2[col2];
                    ggml_cuda_mad(sum_g, tw.x, tx.x);
                    ggml_cuda_mad(sum_g, tw.y, tx.y);
                }
                sum_g = warp_reduce_sum(sum_g);
                if (lane == 0) {
                    s_shgate[tok] = 1.0f / (1.0f + expf(-sum_g));
                }
            }
        }
    }

    if constexpr (HAS_HC_POST) {
        if (warp == NWARPS - 1) {
            for (int idx = lane; idx < n_tokens * 4; idx += 32) {
                const int t = idx >> 2;
                const int h = idx & 3;
                const float * pj = hc_inj_ptr + (int64_t) h * hc_inj_sp0 + (int64_t) t * hc_inj_sp1;
                const float pv_raw = PRELOAD_W ? __ldcg(pj) : *pj;
                const float scaled = __fmaf_rn(hc_inj_scale, pv_raw, 0.0f);
                s_pv[t][h] = __fmaf_rn(2.0f, 1.0f / (1.0f + expf(-scaled)), 0.0f);
            }
        }
    }

    if (warp == 0) {
        auto load_id = [&](int s) -> int {
            if (s >= nslots) {
                return -1;
            }
            const int tok = s / n_expert_used;
            const int sl  = s - tok * n_expert_used;
            const int32_t * pid = ids_ptr + (int64_t) tok * stride_col_ids + sl;
            return PRELOAD_W ? nvfp4_ld_settled_i32(pid) : *pid;
        };
        const int e0 = load_id(lane);
        const int e1 = load_id(lane + 32);
        int e2 = -1, e3 = -1;
        if constexpr (N_TILES > 1) {
            e2 = load_id(lane + 64);
            e3 = load_id(lane + 96);
        }
        uint64_t rem_lo = (nslots >= 64) ? ~0ULL : ((1ULL << nslots) - 1ULL);
        uint64_t rem_hi = 0ULL;
        if constexpr (N_TILES > 1) {
            rem_hi = (nslots <= 64) ? 0ULL : ((nslots == 128) ? ~0ULL : ((1ULL << (nslots - 64)) - 1ULL));
        }
        int u = 0;
        while (rem_lo || rem_hi) {
            const int first = rem_lo ? (__ffsll((long long) rem_lo) - 1) : (64 + __ffsll((long long) rem_hi) - 1);
            const int q = first >> 5;
            const int exp_src = (q == 0) ? e0 : ((q == 1) ? e1 : ((q == 2) ? e2 : e3));
            const int exp = __shfl_sync(0xffffffffU, exp_src, first & 31);
            const uint32_t m0_b = __ballot_sync(0xffffffffU, lane < nslots && e0 == exp);
            const uint32_t m1_b = __ballot_sync(0xffffffffU, (lane + 32) < nslots && e1 == exp);
            const uint64_t mask_lo = (uint64_t(m0_b) | (uint64_t(m1_b) << 32)) & rem_lo;
            uint64_t mask_hi = 0ULL;
            if constexpr (N_TILES > 1) {
                const uint32_t m2_b = __ballot_sync(0xffffffffU, (lane + 64) < nslots && e2 == exp);
                const uint32_t m3_b = __ballot_sync(0xffffffffU, (lane + 96) < nslots && e3 == exp);
                mask_hi = (uint64_t(m2_b) | (uint64_t(m3_b) << 32)) & rem_hi;
            }
            uint64_t group_lo = mask_lo;
            uint64_t group_hi = mask_hi;
            if (nchannels_y > 1) {
                uint64_t lb_lo = 0ULL;
                uint64_t lb_hi = 0ULL;
                if (lane < n_tokens) {
                    const uint32_t tm = nvfp4_extract_tok_mask(mask_lo, mask_hi, lane, n_expert_used, slot_bits);
                    if (tm) {
                        const int bit = lane * n_expert_used + (__ffs(tm) - 1);
                        if (bit < 64) {
                            lb_lo = 1ULL << bit;
                        } else {
                            lb_hi = 1ULL << (bit - 64);
                        }
                    }
                }
                lb_lo |= __shfl_xor_sync(0xffffffffU, lb_lo, 1);
                lb_lo |= __shfl_xor_sync(0xffffffffU, lb_lo, 2);
                lb_lo |= __shfl_xor_sync(0xffffffffU, lb_lo, 4);
                if constexpr (N_TILES > 1) {
                    lb_lo |= __shfl_xor_sync(0xffffffffU, lb_lo, 8);
                    lb_hi |= __shfl_xor_sync(0xffffffffU, lb_hi, 1);
                    lb_hi |= __shfl_xor_sync(0xffffffffU, lb_hi, 2);
                    lb_hi |= __shfl_xor_sync(0xffffffffU, lb_hi, 4);
                    lb_hi |= __shfl_xor_sync(0xffffffffU, lb_hi, 8);
                    group_hi = __shfl_sync(0xffffffffU, lb_hi, 0);
                }
                group_lo = __shfl_sync(0xffffffffU, lb_lo, 0);
            }
            rem_lo &= ~group_lo;
            if constexpr (N_TILES > 1) {
                rem_hi &= ~group_hi;
            }
            if (lane == 0) {
                s_uexp[u]     = exp;
                s_umask_lo[u] = group_lo;
                if constexpr (N_TILES > 1) {
                    s_umask_hi[u] = group_hi;
                }
            }
            ++u;
        }
        if (lane == 0) {
            s_nuniq = u;
        }
    }
    __syncthreads();

    const int U = s_nuniq;

    struct nvfp4_down_w_frag {
        nvfp4_2blk_raw r0, r1;
        uint4 x0[N_TILES], x1[N_TILES], x2[N_TILES], x3[N_TILES];
    };

    const int n_pairs = ncols_x / (2 * QK_NVFP4);
    const uint64_t w_l2_pol = nvfp4_l2_evict_first_policy();
    auto load_w = [&](int u, int pair, nvfp4_down_w_frag & f) {
        const int32_t expert = s_uexp[u];
        if (expert >= 0 && expert < n_experts) {
            const block_nvfp4 * w_exp = (const block_nvfp4 *) vx_p + (int64_t) expert * stride_channel_x;
            const int kb0 = pair * 2;
            if (has_r0) { f.r0 = nvfp4_load_2blk(w_exp + (int64_t) row0 * stride_row_x + kb0, gth, w_l2_pol); }
            else        { f.r0.v0 = f.r0.v1 = f.r0.v2 = make_uint2(0U, 0U); }
            if (has_r1) { f.r1 = nvfp4_load_2blk(w_exp + (int64_t) row1 * stride_row_x + kb0, gth, w_l2_pol); }
            else        { f.r1.v0 = f.r1.v1 = f.r1.v2 = make_uint2(0U, 0U); }
        } else {
            f.r0.v0 = f.r0.v1 = f.r0.v2 = make_uint2(0U, 0U);
            f.r1.v0 = f.r1.v1 = f.r1.v2 = make_uint2(0U, 0U);
        }
    };

    auto load_x_bf16 = [&](int u, int pair, nvfp4_down_w_frag & f) {
        if constexpr (X_BF16_INT) {
            const int32_t expert = s_uexp[u];
            const uint64_t m_lo  = s_umask_lo[u];
            const uint64_t m_hi  = (N_TILES > 1) ? s_umask_hi[u] : 0ULL;
#pragma unroll
            for (int it = 0; it < N_TILES; ++it) {
                const int t_idx = it * 8 + gid;
                const uint32_t tm = (expert >= 0 && expert < n_experts && t_idx < n_tokens)
                    ? nvfp4_extract_tok_mask(m_lo, m_hi, t_idx, n_expert_used, slot_bits) : 0U;
                if (tm != 0U) {
                    const int sl_gid = __ffs(tm) - 1;
                    const int ch_y   = (nchannels_y == 1) ? 0 : (sl_gid % nchannels_y);
                    const nv_bfloat16 * xb_base = reinterpret_cast<const nv_bfloat16 *>(x_ptr) +
                        (int64_t) t_idx * stride_col_y + (int64_t) ch_y * stride_channel_y + pair * 128;
                    const uint4 * qp0 = reinterpret_cast<const uint4 *>(xb_base + gth * 16);
                    const uint4 * qp1 = reinterpret_cast<const uint4 *>(xb_base + 64 + gth * 16);
                    f.x0[it] = qp0[0]; f.x1[it] = qp0[1];
                    f.x2[it] = qp1[0]; f.x3[it] = qp1[1];
                } else {
                    f.x0[it] = f.x1[it] = f.x2[it] = f.x3[it] = make_uint4(0U, 0U, 0U, 0U);
                }
            }
        }
    };

    nvfp4_down_w_frag nxt_w;
    if (p < U && kg < n_pairs) {
        load_w(p, kg, nxt_w);
    }

    if constexpr (PRELOAD_W) {
        ggml_cuda_pdl_sync();
        ggml_cuda_pdl_lc();
    }

    if constexpr (X_BF16_INT) {
        if (p < U && kg < n_pairs) {
            load_x_bf16(p, kg, nxt_w);
        }
    }

    // Preload epilogue inputs into registers so L2/DRAM latency hides behind the W2 MMA loop.
    float pre_sh = 0.0f;
    float pre_res[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    if (tid < n_tokens * M_TILE) {
        const int tok = tid >> 4;
        const int row = m0 + (tid & 15);
        if (row < nrows_x) {
            if constexpr (HAS_SHEXP) {
                pre_sh = shexp_out_ptr[(int64_t) tok * stride_shexp_out + row];
            }
            if constexpr (HAS_HC_POST) {
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    pre_res[h] = hc_res_ptr[((int64_t) tok * 4 + h) * nrows_x + row];
                }
            }
        }
    }

    int stage = 0;
#pragma unroll 1
    for (int base = 0; base < U; base += DOWN_PAR) {
        const int u = base + p;

        float c[N_TILES][4];
#pragma unroll
        for (int it = 0; it < N_TILES; ++it) {
            c[it][0] = 0.0f; c[it][1] = 0.0f; c[it][2] = 0.0f; c[it][3] = 0.0f;
        }
        if constexpr (DOWN_GROUPS == 1) {
#pragma unroll
            for (int ks = 0; ks < K_STEPS; ++ks) {
                const nvfp4_down_w_frag cur_w = nxt_w;
                const int next_ks = (ks + 1 < K_STEPS) ? (ks + 1) : 0;
                const int next_u  = (ks + 1 < K_STEPS) ? u : (u + DOWN_PAR);
                if (next_u < U) {
                    load_w(next_u, next_ks, nxt_w);
                    if constexpr (X_BF16_INT) {
                        load_x_bf16(next_u, next_ks, nxt_w);
                    }
                }
                if (u < U) {
                    const int32_t expert = s_uexp[u];
                    if (expert >= 0 && expert < n_experts) {
                        uint8_t r0_d0, r0_d1, r1_d0, r1_d1;
                        uint32_t r0_q00, r0_q01, r0_q10, r0_q11;
                        uint32_t r1_q00, r1_q01, r1_q10, r1_q11;
                        nvfp4_unpack_2blk(cur_w.r0, gth, r0_d0, r0_q00, r0_q01, r0_d1, r0_q10, r0_q11);
                        nvfp4_unpack_2blk(cur_w.r1, gth, r1_d0, r1_q00, r1_q01, r1_d1, r1_q10, r1_q11);
                        if constexpr (X_BF16_INT) {
#pragma unroll
                            for (int it = 0; it < N_TILES; ++it) {
                                const uint32_t xb0[4][2] = {
                                    { cur_w.x0[it].x, cur_w.x0[it].y },
                                    { cur_w.x0[it].z, cur_w.x0[it].w },
                                    { cur_w.x1[it].x, cur_w.x1[it].y },
                                    { cur_w.x1[it].z, cur_w.x1[it].w },
                                };
                                nvfp4_mma_blk64(r0_d0, r0_q00, r0_q01, r1_d0, r1_q00, r1_q01, xb0, c[it][0], c[it][1], c[it][2], c[it][3]);
                                const uint32_t xb1[4][2] = {
                                    { cur_w.x2[it].x, cur_w.x2[it].y },
                                    { cur_w.x2[it].z, cur_w.x2[it].w },
                                    { cur_w.x3[it].x, cur_w.x3[it].y },
                                    { cur_w.x3[it].z, cur_w.x3[it].w },
                                };
                                nvfp4_mma_blk64(r0_d1, r0_q10, r0_q11, r1_d1, r1_q10, r1_q11, xb1, c[it][0], c[it][1], c[it][2], c[it][3]);
                            }
                        } else {
                            const uint64_t m_lo = s_umask_lo[u];
                            const uint64_t m_hi = (N_TILES > 1) ? s_umask_hi[u] : 0ULL;
                            const int k_off     = ks * 128;
#pragma unroll
                            for (int it = 0; it < N_TILES; ++it) {
                                const int t_idx = it * 8 + gid;
                                const uint32_t tm = (t_idx < n_tokens)
                                    ? nvfp4_extract_tok_mask(m_lo, m_hi, t_idx, n_expert_used, slot_bits) : 0U;
                                const bool tok_active = (tm != 0U);
                                const float * x_tok = nullptr;
                                if (tok_active) {
                                    const int sl_gid = __ffs(tm) - 1;
                                    const int ch_y   = (nchannels_y == 1) ? 0 : (sl_gid % nchannels_y);
                                    x_tok = x_ptr + (int64_t) t_idx * stride_col_y + (int64_t) ch_y * stride_channel_y + k_off;
                                }
                                {
                                    uint32_t xb[4][2] = {};
                                    if (tok_active) {
                                        const float4 * xp0 = reinterpret_cast<const float4 *>(x_tok + gth * 16);
                                        nvfp4_pack_x_blk64(xp0[0], xp0[1], xp0[2], xp0[3], xb);
                                    }
                                    nvfp4_mma_blk64(r0_d0, r0_q00, r0_q01, r1_d0, r1_q00, r1_q01, xb, c[it][0], c[it][1], c[it][2], c[it][3]);
                                }
                                {
                                    uint32_t xb[4][2] = {};
                                    if (tok_active) {
                                        const float4 * xp1 = reinterpret_cast<const float4 *>(x_tok + 64 + gth * 16);
                                        nvfp4_pack_x_blk64(xp1[0], xp1[1], xp1[2], xp1[3], xb);
                                    }
                                    nvfp4_mma_blk64(r0_d1, r0_q10, r0_q11, r1_d1, r1_q10, r1_q11, xb, c[it][0], c[it][1], c[it][2], c[it][3]);
                                }
                            }
                        }
                    }
                }
            }
            if (u < U) {
                const int32_t  expert = s_uexp[u];
                const uint64_t m_lo   = s_umask_lo[u];
                const uint64_t m_hi   = (N_TILES > 1) ? s_umask_hi[u] : 0ULL;
                const bool valid_exp  = (expert >= 0 && expert < n_experts);
                const float es = ((valid_exp && x_scale_p) ? x_scale_p[expert] : 1.0f) * nvfp4_mma_restore_scale();
#pragma unroll
                for (int it = 0; it < N_TILES; ++it) {
                    const int t0 = it * 8 + 2 * gth + 0;
                    const int t1 = it * 8 + 2 * gth + 1;
                    if (t0 < n_tokens) {
                        uint32_t tm = nvfp4_extract_tok_mask(m_lo, m_hi, t0, n_expert_used, slot_bits);
                        const float v0 = valid_exp ? __fmul_rn(c[it][0], es) : 0.0f;
                        const float v2 = valid_exp ? __fmul_rn(c[it][2], es) : 0.0f;
                        while (tm) {
                            const int sl = __ffs(tm) - 1;
                            tm &= tm - 1U;
                            s_y[t0][sl][gid]     = v0;
                            s_y[t0][sl][gid + 8] = v2;
                        }
                    }
                    if (t1 < n_tokens) {
                        uint32_t tm = nvfp4_extract_tok_mask(m_lo, m_hi, t1, n_expert_used, slot_bits);
                        const float v1 = valid_exp ? __fmul_rn(c[it][1], es) : 0.0f;
                        const float v3 = valid_exp ? __fmul_rn(c[it][3], es) : 0.0f;
                        while (tm) {
                            const int sl = __ffs(tm) - 1;
                            tm &= tm - 1U;
                            s_y[t1][sl][gid]     = v1;
                            s_y[t1][sl][gid + 8] = v3;
                        }
                    }
                }
            }
        } else {
        if (u < U && kg < n_pairs) {
            const int32_t expert = s_uexp[u];
            const bool valid_exp = (expert >= 0 && expert < n_experts);
            const uint64_t m_lo  = s_umask_lo[u];
            const uint64_t m_hi  = (N_TILES > 1) ? s_umask_hi[u] : 0ULL;
            bool tok_active[N_TILES];
            const float * x_tok_base[N_TILES];
            if constexpr (!X_BF16_INT) {
#pragma unroll
                for (int it = 0; it < N_TILES; ++it) {
                    const int t_idx = it * 8 + gid;
                    const uint32_t tm = (valid_exp && t_idx < n_tokens)
                        ? nvfp4_extract_tok_mask(m_lo, m_hi, t_idx, n_expert_used, slot_bits) : 0U;
                    tok_active[it] = (tm != 0U);
                    if (tok_active[it]) {
                        const int sl_gid = __ffs(tm) - 1;
                        const int ch_y   = (nchannels_y == 1) ? 0 : (sl_gid % nchannels_y);
                        x_tok_base[it] = x_ptr + (int64_t) t_idx * stride_col_y + (int64_t) ch_y * stride_channel_y;
                    } else {
                        x_tok_base[it] = nullptr;
                    }
                }
            }
            for (int pair = kg; pair < n_pairs; pair += DOWN_GROUPS) {
                const nvfp4_down_w_frag cur_w = nxt_w;
                const int next_pair = pair + DOWN_GROUPS;
                if (next_pair < n_pairs) {
                    load_w(u, next_pair, nxt_w);
                    if constexpr (X_BF16_INT) {
                        load_x_bf16(u, next_pair, nxt_w);
                    }
                } else if (u + DOWN_PAR < U) {
                    load_w(u + DOWN_PAR, kg, nxt_w);
                    if constexpr (X_BF16_INT) {
                        load_x_bf16(u + DOWN_PAR, kg, nxt_w);
                    }
                }
                if (valid_exp) {
                    uint8_t r0_d0, r0_d1, r1_d0, r1_d1;
                    uint32_t r0_q00, r0_q01, r0_q10, r0_q11;
                    uint32_t r1_q00, r1_q01, r1_q10, r1_q11;
                    nvfp4_unpack_2blk(cur_w.r0, gth, r0_d0, r0_q00, r0_q01, r0_d1, r0_q10, r0_q11);
                    nvfp4_unpack_2blk(cur_w.r1, gth, r1_d0, r1_q00, r1_q01, r1_d1, r1_q10, r1_q11);
                    if constexpr (X_BF16_INT) {
#pragma unroll
                        for (int it = 0; it < N_TILES; ++it) {
                            const uint32_t xb0[4][2] = {
                                { cur_w.x0[it].x, cur_w.x0[it].y },
                                { cur_w.x0[it].z, cur_w.x0[it].w },
                                { cur_w.x1[it].x, cur_w.x1[it].y },
                                { cur_w.x1[it].z, cur_w.x1[it].w },
                            };
                            nvfp4_mma_blk64(r0_d0, r0_q00, r0_q01, r1_d0, r1_q00, r1_q01, xb0, c[it][0], c[it][1], c[it][2], c[it][3]);
                            const uint32_t xb1[4][2] = {
                                { cur_w.x2[it].x, cur_w.x2[it].y },
                                { cur_w.x2[it].z, cur_w.x2[it].w },
                                { cur_w.x3[it].x, cur_w.x3[it].y },
                                { cur_w.x3[it].z, cur_w.x3[it].w },
                            };
                            nvfp4_mma_blk64(r0_d1, r0_q10, r0_q11, r1_d1, r1_q10, r1_q11, xb1, c[it][0], c[it][1], c[it][2], c[it][3]);
                        }
                    } else {
#pragma unroll
                        for (int it = 0; it < N_TILES; ++it) {
                            const float * x_tok = tok_active[it] ? (x_tok_base[it] + pair * 128) : nullptr;
                            {
                                uint32_t xb[4][2] = {};
                                if (tok_active[it]) {
                                    const float4 * xp0 = reinterpret_cast<const float4 *>(x_tok + gth * 16);
                                    nvfp4_pack_x_blk64(xp0[0], xp0[1], xp0[2], xp0[3], xb);
                                }
                                nvfp4_mma_blk64(r0_d0, r0_q00, r0_q01, r1_d0, r1_q00, r1_q01, xb, c[it][0], c[it][1], c[it][2], c[it][3]);
                            }
                            {
                                uint32_t xb[4][2] = {};
                                if (tok_active[it]) {
                                    const float4 * xp1 = reinterpret_cast<const float4 *>(x_tok + 64 + gth * 16);
                                    nvfp4_pack_x_blk64(xp1[0], xp1[1], xp1[2], xp1[3], xb);
                                }
                                nvfp4_mma_blk64(r0_d1, r0_q10, r0_q11, r1_d1, r1_q10, r1_q11, xb, c[it][0], c[it][1], c[it][2], c[it][3]);
                            }
                        }
                    }
                }
            }
        }

#pragma unroll
        for (int it = 0; it < N_TILES; ++it) {
            s_part[stage][warp][it][0][lane] = c[it][0];
            s_part[stage][warp][it][1][lane] = c[it][1];
            s_part[stage][warp][it][2][lane] = c[it][2];
            s_part[stage][warp][it][3][lane] = c[it][3];
        }
        __syncthreads();

        if (warp < DOWN_PAR) {
            const int uu = base + warp;
            if (uu < U) {
                const int32_t  expert = s_uexp[uu];
                const uint64_t m_lo   = s_umask_lo[uu];
                const uint64_t m_hi   = (N_TILES > 1) ? s_umask_hi[uu] : 0ULL;
                const bool valid_exp  = (expert >= 0 && expert < n_experts);
                const float es = ((valid_exp && x_scale_p) ? x_scale_p[expert] : 1.0f) * nvfp4_mma_restore_scale();
#pragma unroll
                for (int it = 0; it < N_TILES; ++it) {
                    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                    if (valid_exp) {
#pragma unroll
                        for (int j = 0; j < DOWN_GROUPS; ++j) {
                            const int w_idx = warp * DOWN_GROUPS + j;
                            s0 += s_part[stage][w_idx][it][0][lane];
                            s1 += s_part[stage][w_idx][it][1][lane];
                            s2 += s_part[stage][w_idx][it][2][lane];
                            s3 += s_part[stage][w_idx][it][3][lane];
                        }
                    }
                    const int t0 = it * 8 + 2 * gth + 0;
                    const int t1 = it * 8 + 2 * gth + 1;
                    if (t0 < n_tokens) {
                        uint32_t tm = nvfp4_extract_tok_mask(m_lo, m_hi, t0, n_expert_used, slot_bits);
                        const float v0 = valid_exp ? __fmul_rn(s0, es) : 0.0f;
                        const float v2 = valid_exp ? __fmul_rn(s2, es) : 0.0f;
                        while (tm) {
                            const int sl = __ffs(tm) - 1;
                            tm &= tm - 1U;
                            s_y[t0][sl][gid]     = v0;
                            s_y[t0][sl][gid + 8] = v2;
                        }
                    }
                    if (t1 < n_tokens) {
                        uint32_t tm = nvfp4_extract_tok_mask(m_lo, m_hi, t1, n_expert_used, slot_bits);
                        const float v1 = valid_exp ? __fmul_rn(s1, es) : 0.0f;
                        const float v3 = valid_exp ? __fmul_rn(s3, es) : 0.0f;
                        while (tm) {
                            const int sl = __ffs(tm) - 1;
                            tm &= tm - 1U;
                            s_y[t1][sl][gid]     = v1;
                            s_y[t1][sl][gid + 8] = v3;
                        }
                    }
                }
            }
        }
        stage ^= 1;
        }
    }
    GGML_UNUSED(stage);

    __syncthreads();

    if (tid < n_tokens * M_TILE) {
        const int tok   = tid >> 4;
        const int r_loc = tid & 15;
        const int row   = m0 + r_loc;
        if (row < nrows_x) {
            const float * w_tok = weights_ptr + (int64_t) tok * n_expert_used;
            float val = __fmul_rn(s_y[tok][0][r_loc], w_tok[0]);
            for (int j = 1; j < n_expert_used; ++j) {
                val = __fadd_rn(val, __fmul_rn(s_y[tok][j][r_loc], w_tok[j]));
            }
            if constexpr (HAS_SHEXP) {
                val = __fadd_rn(val, (shgate_w_p != nullptr) ? __fmul_rn(pre_sh, s_shgate[tok]) : pre_sh);
            }
            if constexpr (HAS_HC_POST) {
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    const int64_t idx = ((int64_t) tok * 4 + h) * nrows_x + row;
                    dst_ptr[idx] = __fadd_rn(pre_res[h], __fmul_rn(val, s_pv[tok][h]));
                }
            } else {
                dst_ptr[(int64_t) tok * nrows_x + row] = val;
            }
        }
    }
#else
    GGML_UNUSED_VARS(vx_ptr, x_ptr, ids_ptr, x_scale_ptr, weights_ptr,
        shgate_w_ptr, shgate_x_ptr, shexp_out_ptr, hc_res_ptr, hc_inj_ptr, dst_ptr,
        ncols_x, nrows_x, n_experts, n_expert_used, n_tokens, nchannels_y,
        stride_row_x, stride_channel_x, stride_channel_y, stride_col_y, stride_col_ids,
        stride_shgate_x, stride_shexp_out, hc_inj_sp0, hc_inj_sp1, hc_inj_scale);
    NO_DEVICE_CODE;
#endif
}
#endif

bool ggml_cuda_nvfp4_moe_down_reduce(ggml_backend_cuda_context & ctx,
                                     const ggml_tensor *         down_w,
                                     const ggml_tensor *         down_x,
                                     const ggml_tensor *         down_ids,
                                     const ggml_tensor *         expert_scale_table,
                                     const ggml_tensor *         weights,
                                     const ggml_tensor *         shexp_gate_w,
                                     const ggml_tensor *         shexp_gate_x,
                                     const ggml_tensor *         shexp_out,
                                     const ggml_tensor *         hc_residual,
                                     const ggml_tensor *         hc_inject,
                                     float                       hc_inject_scale,
                                     ggml_tensor *               dst,
                                     bool                        preload_before_sync,
                                     bool                        allow_bf16_act,
                                     bool                        x_is_bf16_interleaved) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 12080
    if (!down_w || !down_x || !down_ids || !weights || !dst) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!ampere_mma_available(cc)) {
        return false;
    }
    if (down_w->type != GGML_TYPE_NVFP4 || down_x->type != GGML_TYPE_F32 ||
            down_ids->type != GGML_TYPE_I32 || weights->type != GGML_TYPE_F32 ||
            dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(weights) || !ggml_is_contiguous(dst)) {
        return false;
    }
    if (down_w->buffer && ggml_backend_buffer_is_host(down_w->buffer)) {
        return false;
    }
    ggml_moe_cache_route_table route;
    if (ggml_moe_cache_route_find(down_w->data, route)) {
        return false;
    }

    const int64_t ne00          = down_w->ne[0];
    const int64_t nrows_x       = down_w->ne[1];
    const int64_t n_experts     = down_w->ne[2];
    const int64_t n_expert_used = down_ids->ne[0];
    const int64_t n_tokens      = down_ids->ne[1];
    if (n_tokens < 1 || n_tokens > 16 || n_expert_used < 2 || n_expert_used > 8 ||
            nrows_x < 1 || n_experts < 1 || down_w->ne[3] != 1 ||
            ne00 % QK_NVFP4 != 0 || down_x->ne[0] != ne00 || down_x->ne[2] != n_tokens || down_x->ne[3] != 1 ||
            (down_x->ne[1] != 1 && down_x->ne[1] != n_expert_used) ||
            down_ids->ne[2] != 1 || down_ids->ne[3] != 1 ||
            ggml_nelements(weights) != n_expert_used * n_tokens ||
            down_x->nb[0] != sizeof(float) ||
            ((uintptr_t) down_x->data & 15) != 0 || (down_x->nb[1] & 15) != 0 ||
            (n_tokens > 1 && (down_x->nb[2] & 15) != 0) ||
            down_ids->nb[0] != sizeof(int32_t) || (n_tokens > 1 && (down_ids->nb[1] % sizeof(int32_t)) != 0)) {
        return false;
    }
    if (expert_scale_table && (expert_scale_table->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(expert_scale_table) || ggml_nelements(expert_scale_table) != n_experts)) {
        return false;
    }
    const size_t ts_w = ggml_type_size(GGML_TYPE_NVFP4);
    if (down_w->nb[0] != ts_w || down_w->nb[1] % ts_w != 0 || down_w->nb[2] % ts_w != 0) {
        return false;
    }
    const int64_t s01_blk = down_w->nb[1] / ts_w;
    const int64_t s02_blk = down_w->nb[2] / ts_w;
    const int64_t s11_f32 = down_x->nb[1] / sizeof(float);
    const int64_t s12_f32 = n_tokens == 1 ? 0 : (down_x->nb[2] / sizeof(float));
    const int64_t s1_ids  = n_tokens == 1 ? 0 : (down_ids->nb[1] / sizeof(int32_t));

    const bool has_shexp       = shexp_out != nullptr;
    const bool shexp_prescaled = has_shexp && (shexp_gate_w == nullptr);
    const bool has_hc_post     = hc_residual != nullptr;
    bool shexp_bf16 = false;
    int64_t stride_shgate_x = 0;
    int64_t stride_shexp_out = 0;
    if (has_shexp) {
        if (shexp_prescaled) {
            if (shexp_out->type != GGML_TYPE_F32 || shexp_out->ne[0] != nrows_x ||
                    shexp_out->ne[1] != n_tokens || shexp_out->ne[2] != 1 || shexp_out->ne[3] != 1 ||
                    !ggml_is_contiguous(shexp_out)) {
                return false;
            }
            stride_shexp_out = shexp_out->nb[1] / sizeof(float);
        } else {
            if (!shexp_gate_x) {
                return false;
            }
            shexp_bf16 = shexp_gate_w->type == GGML_TYPE_BF16;
            if ((!shexp_bf16 && shexp_gate_w->type != GGML_TYPE_F32) ||
                    (nrows_x & 1) != 0 || shexp_gate_w->ne[0] != nrows_x || shexp_gate_w->ne[1] != 1 ||
                    shexp_gate_w->ne[2] != 1 || shexp_gate_w->ne[3] != 1 || !ggml_is_contiguous(shexp_gate_w) ||
                    ((uintptr_t) shexp_gate_w->data & (shexp_bf16 ? 3 : 7)) != 0 ||
                    shexp_gate_x->type != GGML_TYPE_F32 || shexp_gate_x->ne[0] != nrows_x ||
                    shexp_gate_x->ne[1] != n_tokens || shexp_gate_x->ne[2] != 1 || shexp_gate_x->ne[3] != 1 ||
                    !ggml_is_contiguous(shexp_gate_x) || ((uintptr_t) shexp_gate_x->data & 7) != 0 ||
                    (shexp_gate_x->nb[1] & 7) != 0 ||
                    shexp_out->type != GGML_TYPE_F32 || shexp_out->ne[0] != nrows_x ||
                    shexp_out->ne[1] != n_tokens || shexp_out->ne[2] != 1 || shexp_out->ne[3] != 1 ||
                    !ggml_is_contiguous(shexp_out)) {
                return false;
            }
            stride_shgate_x  = shexp_gate_x->nb[1] / sizeof(float);
            stride_shexp_out = shexp_out->nb[1] / sizeof(float);
        }
    }

    int64_t hc_inj_sp0 = 0;
    int64_t hc_inj_sp1 = 0;
    if (has_hc_post) {
        if (!hc_inject ||
                hc_residual->type != GGML_TYPE_F32 || !ggml_is_contiguous(hc_residual) ||
                hc_residual->ne[0] != nrows_x || hc_residual->ne[1] != 4 ||
                hc_residual->ne[2] != n_tokens || hc_residual->ne[3] != 1 ||
                hc_inject->type != GGML_TYPE_F32 || hc_inject->ne[0] != 4 ||
                hc_inject->ne[1] != n_tokens || hc_inject->nb[0] != sizeof(float) ||
                (hc_inject->nb[1] % sizeof(float)) != 0 ||
                dst->ne[0] != nrows_x || dst->ne[1] != 4 || dst->ne[2] != n_tokens || dst->ne[3] != 1) {
            return false;
        }
        hc_inj_sp0 = hc_inject->nb[0] / sizeof(float);
        hc_inj_sp1 = hc_inject->nb[1] / sizeof(float);
    } else {
        if (dst->ne[0] != nrows_x || ggml_nelements(dst) != nrows_x * n_tokens) {
            return false;
        }
    }

    ggml_cuda_q8_cache_invalidate_range(ctx, dst->data, ggml_cuda_tensor_span_bytes(dst));

    // If gallocr placed dst over the tiny routing weights or expert ids buffer (<= 4 KiB),
    // stage them into pool scratch first so concurrent CTAs cannot race reading while writing dst.
    ggml_cuda_pool_alloc<float> weights_scratch;
    const float * weights_d = (const float *) weights->data;
    {
        const uintptr_t d_lo = (uintptr_t) dst->data;
        const uintptr_t d_hi = d_lo + ggml_cuda_tensor_span_bytes(dst);
        const uintptr_t w_lo = (uintptr_t) weights->data;
        const uintptr_t w_hi = w_lo + ggml_cuda_tensor_span_bytes(weights);
        if (d_lo < w_hi && w_lo < d_hi) {
            const size_t w_bytes = ggml_cuda_tensor_span_bytes(weights);
            weights_scratch.alloc(ctx.pool(), (w_bytes + sizeof(float) - 1) / sizeof(float));
            CUDA_CHECK(cudaMemcpyAsync(weights_scratch.get(), weights->data,
                w_bytes, cudaMemcpyDeviceToDevice, ctx.stream()));
            weights_d = weights_scratch.get();
        }
    }
    ggml_cuda_pool_alloc<int32_t> ids_scratch;
    const int32_t * ids_d = (const int32_t *) down_ids->data;
    int64_t s1_ids_eff = s1_ids;
    {
        const uintptr_t d_lo = (uintptr_t) dst->data;
        const uintptr_t d_hi = d_lo + ggml_cuda_tensor_span_bytes(dst);
        const uintptr_t i_lo = (uintptr_t) down_ids->data;
        const uintptr_t i_hi = i_lo + ggml_cuda_tensor_span_bytes(down_ids);
        if (d_lo < i_hi && i_lo < d_hi) {
            const size_t row_bytes = (size_t) n_expert_used * sizeof(int32_t);
            ids_scratch.alloc(ctx.pool(), (size_t) n_expert_used * (size_t) n_tokens);
            if (n_tokens == 1 || down_ids->nb[1] == row_bytes) {
                CUDA_CHECK(cudaMemcpyAsync(ids_scratch.get(), down_ids->data,
                    row_bytes * (size_t) n_tokens, cudaMemcpyDeviceToDevice, ctx.stream()));
            } else {
                CUDA_CHECK(cudaMemcpy2DAsync(ids_scratch.get(), row_bytes,
                    down_ids->data, down_ids->nb[1],
                    row_bytes, (size_t) n_tokens, cudaMemcpyDeviceToDevice, ctx.stream()));
            }
            ids_d = ids_scratch.get();
            s1_ids_eff = n_expert_used;
        }
    }

    const bool down_w_static = ggml_cuda_tensor_is_immutable_weights(down_w);
    const bool use_t8_mma = (n_tokens >= 2 && n_tokens <= 16 && n_tokens * n_expert_used <= 128 &&
                             ne00 >= 128 && (ne00 % 128) == 0 && nrows_x >= 16 &&
                             allow_bf16_act && !ggml_cuda_mm_requires_f32_act(dst) &&
                             down_w_static &&
                             ((uintptr_t) down_w->data & 7) == 0 && (s01_blk & 1) == 0 && (s02_blk & 1) == 0);
    if (!use_t8_mma && n_tokens > 8) {
        return false;
    }
    if (x_is_bf16_interleaved) {
        GGML_ASSERT(use_t8_mma);
    }
    const int cc_down         = ggml_cuda_info().devices[ctx.device].cc;
    const int n_tiles_top     = (int) ((nrows_x + 15) / 16);
    static const int splitu_env = [] {
        const char * e = getenv("GGML_CUDA_NVFP4_DOWN_SPLIT_U");
        return (e && *e) ? atoi(e) : 2;
    }();
    const int split_u = (splitu_env >= 1 && splitu_env <= 4) ? splitu_env : 0;
    const bool aligned_4blk_top = ((uintptr_t) down_w->data & 15) == 0 && (s01_blk & 3) == 0 && (s02_blk & 3) == 0;
    bool use_4blk_down = use_t8_mma && !blackwell_mma_available(cc_down) && cc_down < 890 &&
        !preload_before_sync && split_u > 0 && aligned_4blk_top &&
        n_tokens <= 8 && (ne00 == 256 || ne00 == 512) && n_tiles_top <= 256;
    unsigned int * splitu_done = (use_4blk_down && split_u > 1)
        ? nvfp4_down_get_splitu_done_buf(ctx) : nullptr;
    ggml_cuda_pool_alloc<float> splitu_partials;
    if (use_4blk_down && split_u > 1) {
        if (splitu_done != nullptr) {
            try {
                splitu_partials.alloc(ctx.pool(), (size_t) split_u * (size_t) n_tiles_top * 128);
            } catch (const ggml_cuda_pool_alloc_failure &) {
                use_4blk_down = false;
            }
        } else {
            use_4blk_down = false;
        }
    }

    auto launch = [&](auto sh_tag, auto bf16_tag, auto hc_tag, auto pre_tag) {
        // MSVC cannot use captured outer constexpr locals as template arguments in nested lambdas.
        using HS  = decltype(sh_tag);
        using SB  = decltype(bf16_tag);
        using HHC = decltype(hc_tag);
        using PRE = decltype(pre_tag);
        const void  * shgate_w_arg = (has_shexp && !shexp_prescaled) ? shexp_gate_w->data : nullptr;
        const float * shgate_x_arg = (has_shexp && !shexp_prescaled) ? (const float *) shexp_gate_x->data : nullptr;
        const float * shexp_o_arg  = has_shexp ? (const float *) shexp_out->data : nullptr;
        if (use_t8_mma) {
            if constexpr (!PRE::value) {
                if (use_4blk_down) {
                    const int k_quads = (int) (ne00 / 256);
                    const dim3 grid_su((unsigned) n_tiles_top, (unsigned) split_u, 1);
                    const dim3 block_su(WARP_SIZE, 4, 1);
                    const ggml_cuda_kernel_launch_params params_su(grid_su, block_su, 0, ctx.stream());
                    auto launch_4blk = [&](auto xint_tag) {
                        constexpr bool XINT = decltype(xint_tag)::value;
                        if (k_quads == 1) {
                            ggml_cuda_kernel_launch((nvfp4_moe_down_reduce_t8_mma_4blk<HS::value, SB::value, HHC::value, XINT, 1>), params_su,
                                down_w->data, (const float *) down_x->data, ids_d,
                                expert_scale_table ? (const float *) expert_scale_table->data : nullptr,
                                weights_d,
                                shgate_w_arg, shgate_x_arg, shexp_o_arg,
                                has_hc_post ? (const float *) hc_residual->data : nullptr,
                                has_hc_post ? (const float *) hc_inject->data : nullptr,
                                split_u > 1 ? splitu_partials.get() : nullptr, splitu_done, (float *) dst->data,
                                (int) ne00, (int) nrows_x, (int) n_experts, (int) n_expert_used,
                                (int) n_tokens, (int) down_x->ne[1], split_u,
                                s01_blk, s02_blk, s11_f32, s12_f32, s1_ids_eff,
                                stride_shgate_x, stride_shexp_out, hc_inj_sp0, hc_inj_sp1, hc_inject_scale);
                        } else {
                            ggml_cuda_kernel_launch((nvfp4_moe_down_reduce_t8_mma_4blk<HS::value, SB::value, HHC::value, XINT, 2>), params_su,
                                down_w->data, (const float *) down_x->data, ids_d,
                                expert_scale_table ? (const float *) expert_scale_table->data : nullptr,
                                weights_d,
                                shgate_w_arg, shgate_x_arg, shexp_o_arg,
                                has_hc_post ? (const float *) hc_residual->data : nullptr,
                                has_hc_post ? (const float *) hc_inject->data : nullptr,
                                split_u > 1 ? splitu_partials.get() : nullptr, splitu_done, (float *) dst->data,
                                (int) ne00, (int) nrows_x, (int) n_experts, (int) n_expert_used,
                                (int) n_tokens, (int) down_x->ne[1], split_u,
                                s01_blk, s02_blk, s11_f32, s12_f32, s1_ids_eff,
                                stride_shgate_x, stride_shexp_out, hc_inj_sp0, hc_inj_sp1, hc_inject_scale);
                        }
                    };
                    if (x_is_bf16_interleaved) { launch_4blk(std::true_type{}); }
                    else                       { launch_4blk(std::false_type{}); }
                    return;
                }
            }
            const int64_t n_pairs = ne00 / (2 * QK_NVFP4);
            const int dg = (n_tokens <= 8 && n_pairs == 2) ? 2 :
                           (n_tokens <= 8 && (n_pairs % 3) == 0 && (n_pairs % 4) != 0) ? 3 : 4;
            const dim3 grid((unsigned) ((nrows_x + 15) / 16), 1, 1);
            const dim3 block(WARP_SIZE, (unsigned) (dg * 4), 1);
            const ggml_cuda_kernel_launch_params params(grid, block, 0, ctx.stream());
            const bool nt2 = (n_tokens > 8);
            auto launch_down_mma = [&](auto xint_tag, auto nt_tag) {
                constexpr bool XINT = decltype(xint_tag)::value;
                constexpr int  NT   = decltype(nt_tag)::value;
                if constexpr (NT == 2) {
                    if (ne00 == 512) {
                        // Barrier-free DG=1 K_STEPS=4: eliminates 32 KB s_part smem and in-loop
                        // __syncthreads() while streaming 16 experts concurrently per CTA.
                        ggml_cuda_kernel_launch((nvfp4_moe_down_reduce_t16_mma<HS::value, SB::value, HHC::value, PRE::value, XINT, 2, 1, 4>), params,
                            down_w->data, (const float *) down_x->data, ids_d,
                            expert_scale_table ? (const float *) expert_scale_table->data : nullptr,
                            weights_d,
                            shgate_w_arg, shgate_x_arg, shexp_o_arg,
                            has_hc_post ? (const float *) hc_residual->data : nullptr,
                            has_hc_post ? (const float *) hc_inject->data : nullptr,
                            (float *) dst->data,
                            (int) ne00, (int) nrows_x, (int) n_experts, (int) n_expert_used,
                            (int) n_tokens, (int) down_x->ne[1],
                            s01_blk, s02_blk, s11_f32, s12_f32, s1_ids_eff,
                            stride_shgate_x, stride_shexp_out, hc_inj_sp0, hc_inj_sp1, hc_inject_scale);
                    } else {
                        ggml_cuda_kernel_launch((nvfp4_moe_down_reduce_t16_mma<HS::value, SB::value, HHC::value, PRE::value, XINT, 2, 4, 1>), params,
                            down_w->data, (const float *) down_x->data, ids_d,
                            expert_scale_table ? (const float *) expert_scale_table->data : nullptr,
                            weights_d,
                            shgate_w_arg, shgate_x_arg, shexp_o_arg,
                            has_hc_post ? (const float *) hc_residual->data : nullptr,
                            has_hc_post ? (const float *) hc_inject->data : nullptr,
                            (float *) dst->data,
                            (int) ne00, (int) nrows_x, (int) n_experts, (int) n_expert_used,
                            (int) n_tokens, (int) down_x->ne[1],
                            s01_blk, s02_blk, s11_f32, s12_f32, s1_ids_eff,
                            stride_shgate_x, stride_shexp_out, hc_inj_sp0, hc_inj_sp1, hc_inject_scale);
                    }
                } else if (dg == 2) {
                    ggml_cuda_kernel_launch((nvfp4_moe_down_reduce_t8_mma<HS::value, SB::value, HHC::value, PRE::value, XINT, 2>), params,
                        down_w->data, (const float *) down_x->data, ids_d,
                        expert_scale_table ? (const float *) expert_scale_table->data : nullptr,
                        weights_d,
                        shgate_w_arg, shgate_x_arg, shexp_o_arg,
                        has_hc_post ? (const float *) hc_residual->data : nullptr,
                        has_hc_post ? (const float *) hc_inject->data : nullptr,
                        (float *) dst->data,
                        (int) ne00, (int) nrows_x, (int) n_experts, (int) n_expert_used,
                        (int) n_tokens, (int) down_x->ne[1],
                        s01_blk, s02_blk, s11_f32, s12_f32, s1_ids_eff,
                        stride_shgate_x, stride_shexp_out, hc_inj_sp0, hc_inj_sp1, hc_inject_scale);
                } else if (dg == 3) {
                    ggml_cuda_kernel_launch((nvfp4_moe_down_reduce_t8_mma<HS::value, SB::value, HHC::value, PRE::value, XINT, 3>), params,
                        down_w->data, (const float *) down_x->data, ids_d,
                        expert_scale_table ? (const float *) expert_scale_table->data : nullptr,
                        weights_d,
                        shgate_w_arg, shgate_x_arg, shexp_o_arg,
                        has_hc_post ? (const float *) hc_residual->data : nullptr,
                        has_hc_post ? (const float *) hc_inject->data : nullptr,
                        (float *) dst->data,
                        (int) ne00, (int) nrows_x, (int) n_experts, (int) n_expert_used,
                        (int) n_tokens, (int) down_x->ne[1],
                        s01_blk, s02_blk, s11_f32, s12_f32, s1_ids_eff,
                        stride_shgate_x, stride_shexp_out, hc_inj_sp0, hc_inj_sp1, hc_inject_scale);
                } else {
                    ggml_cuda_kernel_launch((nvfp4_moe_down_reduce_t8_mma<HS::value, SB::value, HHC::value, PRE::value, XINT, 4>), params,
                        down_w->data, (const float *) down_x->data, ids_d,
                        expert_scale_table ? (const float *) expert_scale_table->data : nullptr,
                        weights_d,
                        shgate_w_arg, shgate_x_arg, shexp_o_arg,
                        has_hc_post ? (const float *) hc_residual->data : nullptr,
                        has_hc_post ? (const float *) hc_inject->data : nullptr,
                        (float *) dst->data,
                        (int) ne00, (int) nrows_x, (int) n_experts, (int) n_expert_used,
                        (int) n_tokens, (int) down_x->ne[1],
                        s01_blk, s02_blk, s11_f32, s12_f32, s1_ids_eff,
                        stride_shgate_x, stride_shexp_out, hc_inj_sp0, hc_inj_sp1, hc_inject_scale);
                }
            };
            if (x_is_bf16_interleaved) {
                if (nt2) { launch_down_mma(std::true_type{},  std::integral_constant<int, 2>{}); }
                else     { launch_down_mma(std::true_type{},  std::integral_constant<int, 1>{}); }
            } else {
                if (nt2) { launch_down_mma(std::false_type{}, std::integral_constant<int, 2>{}); }
                else     { launch_down_mma(std::false_type{}, std::integral_constant<int, 1>{}); }
            }
        } else {
            constexpr int SM = HS::value ? (SB::value ? 2 : 1) : 0;
            const dim3 block(WARP_SIZE, (unsigned) n_expert_used, 1);
            if constexpr (HS::value && !SB::value) {
                if (shexp_prescaled) {
                    constexpr int RPB_PRE = 8;
                    const dim3 grid_pre((unsigned) ((nrows_x + RPB_PRE - 1) / RPB_PRE), (unsigned) n_tokens, 1);
                    const ggml_cuda_kernel_launch_params params_pre(grid_pre, block, 0, ctx.stream());
                    ggml_cuda_kernel_launch((nvfp4_moe_down_reduce_f32<RPB_PRE, 3, HHC::value, PRE::value>), params_pre,
                        down_w->data, (const float *) down_x->data, ids_d,
                        expert_scale_table ? (const float *) expert_scale_table->data : nullptr,
                        weights_d,
                        nullptr, nullptr, shexp_o_arg,
                        has_hc_post ? (const float *) hc_residual->data : nullptr,
                        has_hc_post ? (const float *) hc_inject->data : nullptr,
                        (float *) dst->data,
                        (int) ne00, (int) nrows_x, (int) n_experts, (int) n_expert_used, (int) down_x->ne[1],
                        s01_blk, s02_blk, s11_f32, s12_f32, s1_ids_eff,
                        stride_shgate_x, stride_shexp_out, hc_inj_sp0, hc_inj_sp1, hc_inject_scale, down_w_static);
                    return;
                }
            }
            if constexpr (!PRE::value) {
                if (!blackwell_mma_available(cc_down) && cc_down < 890 && ne00 == 256 && aligned_4blk_top) {
                    constexpr int RPB8 = 8;
                    const dim3 grid8((unsigned) ((nrows_x + RPB8 - 1) / RPB8), (unsigned) n_tokens, 1);
                    const ggml_cuda_kernel_launch_params params8(grid8, block, 0, ctx.stream());
                    ggml_cuda_kernel_launch((nvfp4_moe_down_reduce_f32<RPB8, SM, HHC::value, false>), params8,
                        down_w->data, (const float *) down_x->data, ids_d,
                        expert_scale_table ? (const float *) expert_scale_table->data : nullptr,
                        weights_d,
                        shgate_w_arg, shgate_x_arg, shexp_o_arg,
                        has_hc_post ? (const float *) hc_residual->data : nullptr,
                        has_hc_post ? (const float *) hc_inject->data : nullptr,
                        (float *) dst->data,
                        (int) ne00, (int) nrows_x, (int) n_experts, (int) n_expert_used, (int) down_x->ne[1],
                        s01_blk, s02_blk, s11_f32, s12_f32, s1_ids_eff,
                        stride_shgate_x, stride_shexp_out, hc_inj_sp0, hc_inj_sp1, hc_inject_scale, down_w_static);
                    return;
                }
            }
            constexpr int RPB = 4;
            const dim3 grid((unsigned) ((nrows_x + RPB - 1) / RPB), (unsigned) n_tokens, 1);
            const ggml_cuda_kernel_launch_params params(grid, block, 0, ctx.stream());
            ggml_cuda_kernel_launch((nvfp4_moe_down_reduce_f32<RPB, SM, HHC::value, PRE::value>), params,
                down_w->data, (const float *) down_x->data, ids_d,
                expert_scale_table ? (const float *) expert_scale_table->data : nullptr,
                weights_d,
                shgate_w_arg, shgate_x_arg, shexp_o_arg,
                has_hc_post ? (const float *) hc_residual->data : nullptr,
                has_hc_post ? (const float *) hc_inject->data : nullptr,
                (float *) dst->data,
                (int) ne00, (int) nrows_x, (int) n_experts, (int) n_expert_used, (int) down_x->ne[1],
                s01_blk, s02_blk, s11_f32, s12_f32, s1_ids_eff,
                stride_shgate_x, stride_shexp_out, hc_inj_sp0, hc_inj_sp1, hc_inject_scale, down_w_static);
        }
    };

    auto launch_pre = [&](auto sh_tag, auto bf16_tag, auto hc_tag) {
        if (preload_before_sync) { launch(sh_tag, bf16_tag, hc_tag, std::true_type{}); }
        else                     { launch(sh_tag, bf16_tag, hc_tag, std::false_type{}); }
    };

    if (has_shexp) {
        if (shexp_bf16) {
            if (has_hc_post) { launch_pre(std::true_type{}, std::true_type{},  std::true_type{}); }
            else             { launch_pre(std::true_type{}, std::true_type{},  std::false_type{}); }
        } else {
            if (has_hc_post) { launch_pre(std::true_type{}, std::false_type{}, std::true_type{}); }
            else             { launch_pre(std::true_type{}, std::false_type{}, std::false_type{}); }
        }
    } else {
        if (has_hc_post) { launch_pre(std::false_type{}, std::false_type{}, std::true_type{}); }
        else             { launch_pre(std::false_type{}, std::false_type{}, std::false_type{}); }
    }
    return true;
#else
    GGML_UNUSED_VARS(ctx, down_w, down_x, down_ids, expert_scale_table, weights,
        shexp_gate_w, shexp_gate_x, shexp_out, hc_residual, hc_inject, hc_inject_scale, dst, preload_before_sync,
        allow_bf16_act, x_is_bf16_interleaved);
    return false;
#endif
}

// 1-CTA-per-token (T=1..16) shared-expert gate + in-place scale on aux stream 1.
// Computes sigmoid(dot(shgate_w, shgate_x)) ONCE per token while shexp_down finishes (PDL overlap),
// then scales shexp_out[tok][0..ncols-1] *= sg in place so MoE down_reduce avoids recomputing
// the 2048-dim dot product across every output CTA on the critical path.
template <bool SHEXP_BF16>
static __global__ __launch_bounds__(256, 1) void shexp_gate_scale_t1_kernel(
        const void * __restrict__ shgate_w,
        const float * __restrict__ shgate_x,
        float * __restrict__ shexp_out,
        const int ncols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    const int tok  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int ncols2 = ncols >> 1;
    const float2 * x2 = reinterpret_cast<const float2 *>(shgate_x + (int64_t) tok * ncols);
    float sum_g = 0.0f;
    for (int col2 = tid; col2 < ncols2; col2 += 256) {
        float2 tw;
        if constexpr (SHEXP_BF16) {
            tw = __bfloat1622float2(__ldg(reinterpret_cast<const nv_bfloat162 *>(shgate_w) + col2));
        } else {
            tw = __ldg(reinterpret_cast<const float2 *>(shgate_w) + col2);
        }
        const float2 tx = __ldg(x2 + col2);
        ggml_cuda_mad(sum_g, tw.x, tx.x);
        ggml_cuda_mad(sum_g, tw.y, tx.y);
    }
    sum_g = warp_reduce_sum(sum_g);
    __shared__ float s_w[8];
    if (lane == 0) {
        s_w[warp] = sum_g;
    }
    __syncthreads();
    float total = (lane < 8) ? s_w[lane] : 0.0f;
    total = warp_reduce_sum(total);
    const float sg = 1.0f / (1.0f + expf(-total));

    ggml_cuda_pdl_sync();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_HOPPER
    asm("" : "+l"(shexp_out));
#endif
    const int ncols4 = ncols >> 2;
    float4 * out4 = reinterpret_cast<float4 *>(shexp_out + (int64_t) tok * ncols);
    for (int c4 = tid; c4 < ncols4; c4 += 256) {
        float4 v = out4[c4];
        v.x = __fmul_rn(v.x, sg);
        v.y = __fmul_rn(v.y, sg);
        v.z = __fmul_rn(v.z, sg);
        v.w = __fmul_rn(v.w, sg);
        out4[c4] = v;
    }
#else
    GGML_UNUSED_VARS(shgate_w, shgate_x, shexp_out, ncols);
#endif
}

bool ggml_cuda_op_shexp_gate_scale_t1(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * shgate_w,
        const ggml_tensor * shgate_x,
        ggml_tensor * shexp_out) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (!shgate_w || !shgate_x || !shexp_out) {
        return false;
    }
    if (ggml_cuda_info().devices[ctx.device].cc < GGML_CUDA_CC_AMPERE) {
        return false;
    }
    const bool is_bf16 = (shgate_w->type == GGML_TYPE_BF16);
    const int64_t n_tokens = shgate_x->ne[1];
    if ((!is_bf16 && shgate_w->type != GGML_TYPE_F32) ||
            shgate_x->type != GGML_TYPE_F32 || shexp_out->type != GGML_TYPE_F32 ||
            shgate_w->ne[1] != 1 || n_tokens < 1 || n_tokens > 16 ||
            shexp_out->ne[1] != n_tokens ||
            shgate_x->ne[2] != 1 || shgate_x->ne[3] != 1 ||
            shexp_out->ne[2] != 1 || shexp_out->ne[3] != 1 ||
            shgate_w->ne[0] != shgate_x->ne[0] || shexp_out->ne[0] != shgate_x->ne[0] ||
            (shgate_x->ne[0] & 3) != 0 ||
            !ggml_is_contiguous(shgate_w) || !ggml_is_contiguous(shgate_x) || !ggml_is_contiguous(shexp_out) ||
            ((uintptr_t) shgate_w->data & (is_bf16 ? 3 : 7)) != 0 ||
            ((uintptr_t) shgate_x->data & 7) != 0 ||
            ((uintptr_t) shexp_out->data & 15) != 0) {
        return false;
    }
    const ggml_cuda_kernel_launch_params lp(dim3((unsigned) n_tokens, 1, 1), dim3(256, 1, 1), 0, ctx.stream());
    if (is_bf16) {
        ggml_cuda_kernel_launch(shexp_gate_scale_t1_kernel<true>, lp,
            shgate_w->data, (const float *) shgate_x->data, (float *) shexp_out->data, (int) shexp_out->ne[0]);
    } else {
        ggml_cuda_kernel_launch(shexp_gate_scale_t1_kernel<false>, lp,
            shgate_w->data, (const float *) shgate_x->data, (float *) shexp_out->data, (int) shexp_out->ne[0]);
    }
    return true;
#else
    GGML_UNUSED_VARS(ctx, shgate_w, shgate_x, shexp_out);
    return false;
#endif
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// 1-CTA-per-token fused shared-expert gate sigmoid + glu[tok][0..511] q8_1 quantization (T=1..8, K=512).
// Computes sg[tok] = sigmoid(dot(shgate_w, shgate_x[tok])) into sg_out[tok] and quantizes glu[tok][0..511] into
// glu_q8[tok*16..+15] in a single launch, eliminating the trailing shexp_gate_scale_t1_kernel overhang.
template <bool SHEXP_BF16>
static __global__ __launch_bounds__(256, 1) void shexp_gate_quantize_q8_1_k512_t1(
        const void * __restrict__ shgate_w,
        const float * __restrict__ shgate_x,
        const float * __restrict__ glu,
        block_q8_1 * __restrict__ glu_q8,
        float * __restrict__ sg_out,
        const int ncols_gate) {
    const int tok  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int ncols2 = ncols_gate >> 1;
    const float2 * x2 = reinterpret_cast<const float2 *>(shgate_x + (int64_t) tok * ncols_gate);
    float sum_g = 0.0f;
    for (int col2 = tid; col2 < ncols2; col2 += 256) {
        float2 tw;
        if constexpr (SHEXP_BF16) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
            tw = __bfloat1622float2(reinterpret_cast<const nv_bfloat162 *>(shgate_w)[col2]);
#else
            const nv_bfloat162 hv = reinterpret_cast<const nv_bfloat162 *>(shgate_w)[col2];
            tw = make_float2(__bfloat162float(hv.x), __bfloat162float(hv.y));
#endif
        } else {
            tw = reinterpret_cast<const float2 *>(shgate_w)[col2];
        }
        const float2 tx = x2[col2];
        sum_g = fmaf(tw.x, tx.x, sum_g);
        sum_g = fmaf(tw.y, tx.y, sum_g);
    }
    sum_g = warp_reduce_sum<32>(sum_g);
    __shared__ float s_w[8];
    if (lane == 0) {
        s_w[warp] = sum_g;
    }
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            tot += s_w[w];
        }
        sg_out[tok] = 1.0f / (1.0f + expf(-tot));
    }

    // Quantize glu[tok][0..511] (16 blocks = 8 warps x 2 blocks/warp).
    const float * glu_t = glu + (int64_t) tok * 512;
    block_q8_1  * q8_t  = glu_q8 + (int64_t) tok * 16;
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int ib = pass * 8 + warp;
        const float xi = glu_t[ib * 32 + lane];
        float amax = warp_reduce_max<32>(fabsf(xi));
        float sum  = warp_reduce_sum<32>(xi);
        const float d = amax / 127.0f;
        const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);
        q8_t[ib].qs[lane] = q;
        if (lane == 0) {
            q8_t[ib].ds = make_half2(d, sum);
        }
    }
}

// Single-pass Q8_0 shared-expert down projection (T=1..8, K=512) with fused FP32 gate scaling.
// 8 warps/CTA (1 row/warp); reads each Q8_0 weight block ONCE into registers and reuses across all N_TOK tokens.
template <int N_TOK>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < GGML_CUDA_CC_AMPERE
static __global__ __launch_bounds__(256, 4) void shexp_down_q8_0_k512_scaled(
#else
static __global__ __launch_bounds__(256, 6) void shexp_down_q8_0_k512_scaled(
#endif
        const void * __restrict__ vx,
        const block_q8_1 * __restrict__ vy,
        const float * __restrict__ sg_ptr,
        float * __restrict__ dst,
        const uint32_t nrows_x,
        const uint32_t stride_row_x) {
    const int lane = threadIdx.x;
    const int w    = threadIdx.y;
    const int r    = (int) blockIdx.x * 8 + w;
    const int ib   = lane >> 1;
    const int half = lane & 1;

    const block_q8_0 * bx = reinterpret_cast<const block_q8_0 *>(vx) + (size_t) r * stride_row_x + ib;
    const int v0 = get_int_b2(bx->qs, half * 4 + 0);
    const int v1 = get_int_b2(bx->qs, half * 4 + 1);
    const int v2 = get_int_b2(bx->qs, half * 4 + 2);
    const int v3 = get_int_b2(bx->qs, half * 4 + 3);
    const float dw = __half2float(bx->d);

#pragma unroll
    for (int t = 0; t < N_TOK; ++t) {
        const block_q8_1 * by = vy + (size_t) t * 16 + ib;
        int sumi = 0;
        sumi = ggml_cuda_dp4a(v0, get_int_b4(by->qs, half * 4 + 0), sumi);
        sumi = ggml_cuda_dp4a(v1, get_int_b4(by->qs, half * 4 + 1), sumi);
        sumi = ggml_cuda_dp4a(v2, get_int_b4(by->qs, half * 4 + 2), sumi);
        sumi = ggml_cuda_dp4a(v3, get_int_b4(by->qs, half * 4 + 3), sumi);

        float acc = (dw * __low2float(by->ds)) * (float) sumi;
        acc = warp_reduce_sum<32>(acc);
        if (lane == 0) {
            dst[(size_t) t * nrows_x + r] = __fmul_rn(acc, sg_ptr[t]);
        }
    }
}
#endif

bool ggml_cuda_op_shexp_down_q8_0_gated_t1(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * down_w,
        const ggml_tensor * glu,
        const ggml_tensor * shgate_w,
        const ggml_tensor * shgate_x,
        ggml_tensor * shexp_out) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (!down_w || !glu || !shgate_w || !shgate_x || !shexp_out) {
        return false;
    }
    const int cc        = ggml_cuda_info().devices[ctx.device].cc;
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE || warp_size != 32) {
        return false;
    }
    const bool is_bf16 = (shgate_w->type == GGML_TYPE_BF16);
    const int64_t n_tokens = shgate_x->ne[1];
    if (down_w->type != GGML_TYPE_Q8_0 || glu->type != GGML_TYPE_F32 ||
            (!is_bf16 && shgate_w->type != GGML_TYPE_F32) ||
            shgate_x->type != GGML_TYPE_F32 || shexp_out->type != GGML_TYPE_F32 ||
            n_tokens < 1 || n_tokens > 8 ||
            down_w->ne[0] != 512 || down_w->ne[1] <= 0 || (down_w->ne[1] % 8) != 0 ||
            down_w->ne[2] != 1 || down_w->ne[3] != 1 ||
            glu->ne[0] != 512 || glu->ne[1] != n_tokens || glu->ne[2] != 1 || glu->ne[3] != 1 ||
            shgate_w->ne[1] != 1 || shgate_w->ne[0] != shgate_x->ne[0] || (shgate_x->ne[0] & 3) != 0 ||
            shgate_x->ne[2] != 1 || shgate_x->ne[3] != 1 ||
            shexp_out->ne[0] != down_w->ne[1] || shexp_out->ne[1] != n_tokens ||
            shexp_out->ne[2] != 1 || shexp_out->ne[3] != 1 ||
            !ggml_is_contiguous(glu) || !ggml_is_contiguous(shgate_w) ||
            !ggml_is_contiguous(shgate_x) || !ggml_is_contiguous(shexp_out) ||
            ((uintptr_t) shgate_w->data & (is_bf16 ? 3 : 7)) != 0 ||
            ((uintptr_t) shgate_x->data & 7) != 0) {
        return false;
    }
    const size_t ts0 = ggml_type_size(GGML_TYPE_Q8_0);
    if (down_w->nb[0] != ts0 || (down_w->nb[1] % ts0) != 0) {
        return false;
    }
    const uint32_t s01 = (uint32_t) (down_w->nb[1] / ts0);
    cudaStream_t stream = ctx.stream();
    const size_t q8_bytes = (size_t) n_tokens * 16 * sizeof(block_q8_1); // 576*T B (16-byte aligned)
    ggml_cuda_pool_alloc<char> scratch(ctx.pool(), q8_bytes + 32);
    block_q8_1 * glu_q8 = reinterpret_cast<block_q8_1 *>(scratch.get());
    float      * sg_ptr = reinterpret_cast<float *>(scratch.get() + q8_bytes);

    const ggml_cuda_kernel_launch_params lp1(dim3((unsigned) n_tokens, 1, 1), dim3(256, 1, 1), 0, stream);
    if (is_bf16) {
        ggml_cuda_kernel_launch(shexp_gate_quantize_q8_1_k512_t1<true>, lp1,
            shgate_w->data, (const float *) shgate_x->data, (const float *) glu->data,
            glu_q8, sg_ptr, (int) shgate_x->ne[0]);
    } else {
        ggml_cuda_kernel_launch(shexp_gate_quantize_q8_1_k512_t1<false>, lp1,
            shgate_w->data, (const float *) shgate_x->data, (const float *) glu->data,
            glu_q8, sg_ptr, (int) shgate_x->ne[0]);
    }
    ggml_cuda_q8_cache_invalidate_range(ctx, shexp_out->data, ggml_cuda_tensor_span_bytes(shexp_out));
    const ggml_cuda_kernel_launch_params lp2(dim3((unsigned) (down_w->ne[1] / 8), 1, 1), dim3(32, 8, 1), 0, stream);
    switch (n_tokens) {
        case 1: ggml_cuda_kernel_launch(shexp_down_q8_0_k512_scaled<1>, lp2, down_w->data, glu_q8, sg_ptr, (float *) shexp_out->data, (uint32_t) down_w->ne[1], s01); break;
        case 2: ggml_cuda_kernel_launch(shexp_down_q8_0_k512_scaled<2>, lp2, down_w->data, glu_q8, sg_ptr, (float *) shexp_out->data, (uint32_t) down_w->ne[1], s01); break;
        case 3: ggml_cuda_kernel_launch(shexp_down_q8_0_k512_scaled<3>, lp2, down_w->data, glu_q8, sg_ptr, (float *) shexp_out->data, (uint32_t) down_w->ne[1], s01); break;
        case 4: ggml_cuda_kernel_launch(shexp_down_q8_0_k512_scaled<4>, lp2, down_w->data, glu_q8, sg_ptr, (float *) shexp_out->data, (uint32_t) down_w->ne[1], s01); break;
        case 5: ggml_cuda_kernel_launch(shexp_down_q8_0_k512_scaled<5>, lp2, down_w->data, glu_q8, sg_ptr, (float *) shexp_out->data, (uint32_t) down_w->ne[1], s01); break;
        case 6: ggml_cuda_kernel_launch(shexp_down_q8_0_k512_scaled<6>, lp2, down_w->data, glu_q8, sg_ptr, (float *) shexp_out->data, (uint32_t) down_w->ne[1], s01); break;
        case 7: ggml_cuda_kernel_launch(shexp_down_q8_0_k512_scaled<7>, lp2, down_w->data, glu_q8, sg_ptr, (float *) shexp_out->data, (uint32_t) down_w->ne[1], s01); break;
        case 8: ggml_cuda_kernel_launch(shexp_down_q8_0_k512_scaled<8>, lp2, down_w->data, glu_q8, sg_ptr, (float *) shexp_out->data, (uint32_t) down_w->ne[1], s01); break;
        default: return false;
    }
    return true;
#else
    GGML_UNUSED_VARS(ctx, down_w, glu, shgate_w, shgate_x, shexp_out);
    return false;
#endif
}

void ggml_cuda_mul_mat_vec_q(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        const ggml_tensor * ids, ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion,
        float post_scale, bool post_silu, const ggml_tensor * fp8_marker) {
    ggml_cuda_mul_mat_vec_q_impl(ctx, src0, src1, ids, dst, fusion, post_scale, post_silu, fp8_marker);
}

void ggml_cuda_mul_mat_vec_q_situ(
        ggml_backend_cuda_context & ctx, const ggml_tensor * gate_up, const ggml_tensor * src1,
        const ggml_tensor * ids, const ggml_tensor * expert_scale,
        const float * situ_s, const float * situ_b, ggml_tensor * dst,
        bool force_f32_act, bool out_bf16_interleaved) {
    ggml_cuda_mm_fusion_args_host fusion{};
    fusion.x_scale              = expert_scale;
    fusion.gate_scale           = expert_scale;
    fusion.force_f32_act        = force_f32_act;
    fusion.out_bf16_interleaved = out_bf16_interleaved;
    ggml_cuda_mul_mat_vec_q_impl(ctx, gate_up, src1, ids, dst, &fusion, 1.0f, false, nullptr,
        nullptr, nullptr, nullptr, nullptr, nullptr, situ_s, situ_b, nullptr);
}

void ggml_cuda_mul_mat_vec_q_mul_in(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0,
        const ggml_tensor * src1, const ggml_tensor * src1_mul, ggml_tensor * dst) {
    ggml_cuda_mul_mat_vec_q_impl(ctx, src0, src1, nullptr, dst, nullptr, 1.0f, false, nullptr,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, src1_mul);
}

void ggml_cuda_mul_mat_vec_q_fwht(ggml_backend_cuda_context & ctx,
        const ggml_tensor * input, const ggml_tensor * signs, ggml_tensor * dst) {
    ggml_cuda_mul_mat_vec_q_impl(ctx, dst->src[0], dst->src[1], nullptr, dst, nullptr,
        1.0f, false, nullptr, nullptr, nullptr, nullptr, input, signs);
}

void ggml_cuda_mul_mat_vec_q_conv(ggml_backend_cuda_context & ctx,
        const ggml_tensor * mm, const ggml_tensor * prefix, const ggml_tensor * conv_weight,
        ggml_tensor * state, ggml_tensor * dst) {
    ggml_cuda_mm_fusion_args_host fusion{};
    fusion.x_scale = mm->src[2];
    ggml_cuda_mul_mat_vec_q_impl(ctx, mm->src[0], mm->src[1], nullptr, dst, &fusion,
        1.0f, false, mm->src[3], prefix, conv_weight, state);
}

struct mmvq_multi_args {
    const void * w[MMVQ_MULTI_MAX];
    const void * y[MMVQ_MULTI_MAX];
    float      * dst[MMVQ_MULTI_MAX];
    float      * sigmoid_dst;
    int64_t      stride_row_x[MMVQ_MULTI_MAX]; // weight blocks per row
    int64_t      stride_dst[MMVQ_MULTI_MAX];   // floats per token
    int          row_end[MMVQ_MULTI_MAX];      // cumulative row count
    uint8_t      w_type[MMVQ_MULTI_MAX];       // per-matrix ggml_type (for mixed-type multi)
};

template <ggml_type type, int ncols_dst>
static __device__ __forceinline__ void mmvq_multi_dot_row(
        const void * vx, const block_q8_1 * y, const int64_t kbx_offset,
        const int ncols_x, const int stride_col_y, const int lane, float (&sum)[ncols_dst]) {
    constexpr int qk        = ggml_cuda_type_traits<type>::qk;
    constexpr int qi        = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr       = get_vdr_mmvq(type);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int kqs_per_block = qi / vdr;
    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);
    const int blocks_per_row_x = ncols_x / qk;

    if constexpr (type == GGML_TYPE_Q8_0) {
        constexpr int blocks_per_iter = warp_size / kqs_per_block;
        const int kqs = vdr * (lane % kqs_per_block);
        const block_q8_0 * x_row = static_cast<const block_q8_0 *>(vx) + kbx_offset;
        for (int kbx = lane / kqs_per_block; kbx < blocks_per_row_x; kbx += blocks_per_iter) {
            const block_q8_0 * bq8_0 = x_row + kbx;
            const int v0 = get_int_b2(bq8_0->qs, kqs + 0);
            const int v1 = get_int_b2(bq8_0->qs, kqs + 1);
            const float d0 = __half2float(bq8_0->d);
#pragma unroll
            for (int t = 0; t < ncols_dst; ++t) {
                const block_q8_1 * bq8_1 = &y[t * stride_col_y + kbx];
                const int u0 = get_int_b4(bq8_1->qs, kqs + 0);
                const int u1 = get_int_b4(bq8_1->qs, kqs + 1);
                const int dp = ggml_cuda_dp4a(v0, u0, ggml_cuda_dp4a(v1, u1, 0));
                sum[t] += (d0 * __low2float(bq8_1->ds)) * (float) dp;
            }
        }
        return;
    }

    if constexpr (warp_size >= kqs_per_block) {
        constexpr int blocks_per_iter = warp_size / kqs_per_block;
        const int kqs = vdr * (lane % kqs_per_block);
        for (int kbx = lane / kqs_per_block; kbx < blocks_per_row_x; kbx += blocks_per_iter) {
            const int kby = kbx * (qk / QK8_1);
#pragma unroll
            for (int t = 0; t < ncols_dst; ++t) {
                sum[t] += vec_dot_q_cuda(vx, &y[t * stride_col_y + kby], kbx_offset + kbx, kqs);
            }
        }
    } else {
        constexpr int sub_iters = kqs_per_block / warp_size;
        for (int kbx = 0; kbx < blocks_per_row_x; ++kbx) {
            const int kby = kbx * (qk / QK8_1);
#pragma unroll
            for (int s = 0; s < sub_iters; ++s) {
                const int kqs = vdr * (s * warp_size + lane);
#pragma unroll
                for (int t = 0; t < ncols_dst; ++t) {
                    sum[t] += vec_dot_q_cuda(vx, &y[t * stride_col_y + kby], kbx_offset + kbx, kqs);
                }
            }
        }
    }
}

// One warp per output row over concatenated same-type quantized matrices; supports per-matrix quantized src1.
template <ggml_type type, int n_mats, int ncols_dst>
static __global__ void mul_mat_vec_q_multi(
        const mmvq_multi_args args, const int ncols_x, const int stride_col_y) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    ggml_cuda_pdl_lc();
    const int lane = threadIdx.x;
    const int row  = blockIdx.x * blockDim.y + threadIdx.y;

    ggml_cuda_pdl_sync();
    if (row >= args.row_end[n_mats - 1]) {
        return;
    }

    int local = row;
    const void * vx = args.w[0];
    const void * vy = args.y[0];
    int64_t srx = args.stride_row_x[0];
    float * dst = args.dst[0];
    int64_t stride_dst = args.stride_dst[0];
    bool is_last = (n_mats == 1);
#pragma unroll
    for (int k = 1; k < n_mats; ++k) {
        if (row >= args.row_end[k - 1]) {
            local      = row - args.row_end[k - 1];
            vx         = args.w[k];
            vy         = args.y[k];
            srx        = args.stride_row_x[k];
            dst        = args.dst[k];
            stride_dst = args.stride_dst[k];
            is_last    = (k == n_mats - 1);
        }
    }
    const int64_t kbx_offset = int64_t(local) * srx;
    const block_q8_1 * y = static_cast<const block_q8_1 *>(vy);

    float sum[ncols_dst] = { 0.0f };
    mmvq_multi_dot_row<type, ncols_dst>(vx, y, kbx_offset, ncols_x, stride_col_y, lane, sum);

#pragma unroll
    for (int t = 0; t < ncols_dst; ++t) {
        const float s = warp_reduce_sum<warp_size>(sum[t]);
        if (lane == 0) {
            const int64_t index = int64_t(t) * stride_dst + local;
            dst[index] = s;
            if (is_last && args.sigmoid_dst) {
                args.sigmoid_dst[index] = ggml_cuda_op_sigmoid_single(s);
            }
        }
    }
}

// Mixed-type variant: every warp belongs to one matrix (warp-uniform wtype -> zero divergence).
template <int n_mats, int ncols_dst>
static __global__ void mul_mat_vec_q_multi_mixed(
        const mmvq_multi_args args, const int ncols_x, const int stride_col_y) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    ggml_cuda_pdl_lc();
    const int lane = threadIdx.x;
    const int row  = blockIdx.x * blockDim.y + threadIdx.y;

    ggml_cuda_pdl_sync();
    if (row >= args.row_end[n_mats - 1]) {
        return;
    }

    int local = row;
    const void * vx = args.w[0];
    const void * vy = args.y[0];
    int64_t srx = args.stride_row_x[0];
    float * dst = args.dst[0];
    int64_t stride_dst = args.stride_dst[0];
    uint8_t wtype = args.w_type[0];
    bool is_last = (n_mats == 1);
#pragma unroll
    for (int k = 1; k < n_mats; ++k) {
        if (row >= args.row_end[k - 1]) {
            local      = row - args.row_end[k - 1];
            vx         = args.w[k];
            vy         = args.y[k];
            srx        = args.stride_row_x[k];
            dst        = args.dst[k];
            stride_dst = args.stride_dst[k];
            wtype      = args.w_type[k];
            is_last    = (k == n_mats - 1);
        }
    }
    const int64_t kbx_offset = int64_t(local) * srx;
    const block_q8_1 * y = static_cast<const block_q8_1 *>(vy);

    float sum[ncols_dst] = { 0.0f };
    switch (wtype) {
        case GGML_TYPE_Q4_0: mmvq_multi_dot_row<GGML_TYPE_Q4_0, ncols_dst>(vx, y, kbx_offset, ncols_x, stride_col_y, lane, sum); break;
        case GGML_TYPE_Q5_0: mmvq_multi_dot_row<GGML_TYPE_Q5_0, ncols_dst>(vx, y, kbx_offset, ncols_x, stride_col_y, lane, sum); break;
        case GGML_TYPE_Q8_0: mmvq_multi_dot_row<GGML_TYPE_Q8_0, ncols_dst>(vx, y, kbx_offset, ncols_x, stride_col_y, lane, sum); break;
        case GGML_TYPE_Q3_K: mmvq_multi_dot_row<GGML_TYPE_Q3_K, ncols_dst>(vx, y, kbx_offset, ncols_x, stride_col_y, lane, sum); break;
        case GGML_TYPE_Q4_K: mmvq_multi_dot_row<GGML_TYPE_Q4_K, ncols_dst>(vx, y, kbx_offset, ncols_x, stride_col_y, lane, sum); break;
        case GGML_TYPE_Q5_K: mmvq_multi_dot_row<GGML_TYPE_Q5_K, ncols_dst>(vx, y, kbx_offset, ncols_x, stride_col_y, lane, sum); break;
        case GGML_TYPE_Q6_K: mmvq_multi_dot_row<GGML_TYPE_Q6_K, ncols_dst>(vx, y, kbx_offset, ncols_x, stride_col_y, lane, sum); break;
        default: break;
    }

#pragma unroll
    for (int t = 0; t < ncols_dst; ++t) {
        const float s = warp_reduce_sum<warp_size>(sum[t]);
        if (lane == 0) {
            const int64_t index = int64_t(t) * stride_dst + local;
            dst[index] = s;
            if (is_last && args.sigmoid_dst) {
                args.sigmoid_dst[index] = ggml_cuda_op_sigmoid_single(s);
            }
        }
    }
}

// Vectorized 16B double-buffered cp.async.cg.16 Q8_0 GEMV + DSV4_HC_POST epilogue (T=1).
// Eliminates 80 scalar 2-byte LDG.U16 loads/row in mmvq_multi_dot_row<Q8_0, 1> (8.5 cp.async.cg.16 loads/row!).
// Grid: dim3((nrows_x + 3) / 4) = 512 CTAs (4 warps/CTA = 1 row/warp, 4.35 KB SMEM -> 100% occupancy).
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
static __global__ __launch_bounds__(4 * WARP_SIZE, 8) void mul_mat_vec_q8_0_hc_post_t1_u4(
        const void * __restrict__ vx_ptr, const block_q8_1 * __restrict__ vy,
        const float * __restrict__ hc_res, const float * __restrict__ hc_inj,
        float * __restrict__ dst,
        const int ncols_x, const int nrows_x,
        const int64_t stride_row_x,
        const int64_t hc_inj_sp0, const float hc_inj_scale) {
    constexpr int U4_CHUNK = (16 * (int) sizeof(block_q8_0)) / 16; // 544 / 16 = 34 uint4s per 16 blocks
    ggml_cuda_pdl_lc();

    const int lane = threadIdx.x; // 0..31
    const int warp = threadIdx.y; // 0..3
    const int row0 = (int) blockIdx.x * 4;
    const int row  = row0 + warp;

    __shared__ __align__(16) uint4 s_w[4][2][U4_CHUNK]; // 4,352 B
    __shared__ float s_pv[4];
    __shared__ float s_val[4];

    ggml_cuda_pdl_sync();

    if (warp == 0 && lane < 4) {
        const float pv_raw = hc_inj[(int64_t) lane * hc_inj_sp0];
        const float scaled = __fmaf_rn(hc_inj_scale, pv_raw, 0.0f);
        s_pv[lane] = __fmaf_rn(2.0f, 1.0f / (1.0f + expf(-scaled)), 0.0f);
    }

    if (row < nrows_x) {
        const uint4 * row_u4 = reinterpret_cast<const uint4 *>(
            static_cast<const block_q8_0 *>(vx_ptr) + (int64_t) row * stride_row_x);
        const int n_chunks = ncols_x >> 9; // ncols_x / 512 (16 blocks per chunk)
        const int b_loc = lane >> 1;       // 0..15
        const int half  = lane & 1;        // 0..1
        const int w0    = (b_loc * (int) sizeof(block_q8_0)) >> 2;
        const bool odd_b = (b_loc & 1) != 0;

#ifdef CP_ASYNC_AVAILABLE
        const uint32_t smem_0 = ggml_cuda_cvta_generic_to_shared(s_w[warp][0]);
        const uint32_t smem_1 = ggml_cuda_cvta_generic_to_shared(s_w[warp][1]);
        auto issue_chunk = [&](uint32_t smem_dst, int c) {
            const uint4 * src = row_u4 + c * U4_CHUNK;
            cp_async_cg_16<0>(smem_dst + (uint32_t) lane * 16u, src + lane);
            if (lane < U4_CHUNK - 32) {
                cp_async_cg_16<0>(smem_dst + (uint32_t) (lane + 32) * 16u, src + lane + 32);
            }
            mmvq_cp_async_commit();
        };
        issue_chunk(smem_0, 0);
#endif

        float sum = 0.0f;
        for (int c = 0; c < n_chunks; ++c) {
            const int cur = c & 1;
#ifdef CP_ASYNC_AVAILABLE
            if (c + 1 < n_chunks) {
                issue_chunk(cur == 0 ? smem_1 : smem_0, c + 1);
                mmvq_cp_async_wait_group<1>();
            } else {
                cp_async_wait_all();
            }
#else
            const uint4 * src = row_u4 + c * U4_CHUNK;
            s_w[warp][cur][lane] = __ldg(src + lane);
            if (lane < U4_CHUNK - 32) {
                s_w[warp][cur][lane + 32] = __ldg(src + lane + 32);
            }
#endif
            __syncwarp();

            const uint32_t * s4 = reinterpret_cast<const uint32_t *>(s_w[warp][cur]);
            float dw;
            int v0, v1, v2, v3;
            if (!odd_b) {
                const uint32_t u0 = s4[w0];
                dw = __half2float(__ushort_as_half((uint16_t) (u0 & 0xFFFFu)));
                const int off = w0 + half * 4;
                const uint32_t a0 = (half == 0) ? u0 : s4[off + 0];
                const uint32_t a1 = s4[off + 1];
                const uint32_t a2 = s4[off + 2];
                const uint32_t a3 = s4[off + 3];
                const uint32_t a4 = s4[off + 4];
                v0 = (int) __byte_perm(a0, a1, 0x5432u);
                v1 = (int) __byte_perm(a1, a2, 0x5432u);
                v2 = (int) __byte_perm(a2, a3, 0x5432u);
                v3 = (int) __byte_perm(a3, a4, 0x5432u);
            } else {
                dw = __half2float(__ushort_as_half((uint16_t) (s4[w0] >> 16)));
                const int off = w0 + 1 + half * 4;
                v0 = (int) s4[off + 0];
                v1 = (int) s4[off + 1];
                v2 = (int) s4[off + 2];
                v3 = (int) s4[off + 3];
            }
            const block_q8_1 * yb = vy + c * 16 + b_loc;
            const int q4 = half * 4;
            int dp = ggml_cuda_dp4a(v0, get_int_b4(yb->qs, q4 + 0), 0);
            dp     = ggml_cuda_dp4a(v1, get_int_b4(yb->qs, q4 + 1), dp);
            dp     = ggml_cuda_dp4a(v2, get_int_b4(yb->qs, q4 + 2), dp);
            dp     = ggml_cuda_dp4a(v3, get_int_b4(yb->qs, q4 + 3), dp);
            sum = fmaf(dw * __low2float(yb->ds), (float) dp, sum);
        }
        sum = warp_reduce_sum<32>(sum);
        if (lane == 0) {
            s_val[warp] = sum;
        }
    }
    __syncthreads();

    if (lane < 4) {
        const int r_out = row0 + lane;
        if (r_out < nrows_x) {
            const int64_t idx = (int64_t) warp * nrows_x + r_out;
            dst[idx] = __fadd_rn(hc_res[idx], __fmul_rn(s_val[lane], s_pv[warp]));
        }
    }
}

// INT8 Tensor Core (mma.m16n8k32.s8) Q8_0 GEMV + DSV4_HC_POST epilogue (T=2..8).
// Grid: dim3(nrows_x/16) = 128 CTAs (1.00 CTA/SM on 128-SM GPUs) x 256 threads (8 warps split-K).
// Stages 8-block (272 B = 17 uint4) aligned chunks via cp.async.cg.16, packs all 32 int8s into 1 MMA/block.
template <int nt>
static __global__ __launch_bounds__(8 * WARP_SIZE, 2) void mul_mat_vec_q8_0_hc_post_mma(
        const void * __restrict__ vx_ptr, const block_q8_1 * __restrict__ vy,
        const float * __restrict__ hc_res, const float * __restrict__ hc_inj,
        float * __restrict__ dst,
        const int ncols_x, const int nrows_x,
        const int64_t stride_row_x, const int stride_col_y,
        const int64_t hc_inj_sp0, const int64_t hc_inj_sp1, const float hc_inj_scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int U4_TILE = 16 * 17; // 272 uint4s per warp
    union Smem {
        uint4 w[8][U4_TILE]; // 34,816 B
        float red[8][nt][16];
    };
    __shared__ __align__(16) Smem sm;
    __shared__ float s_pv[nt][4];

    ggml_cuda_pdl_lc();

    const int lane   = threadIdx.x; // 0..31
    const int warp   = threadIdx.y; // 0..7
    const int tid    = warp * 32 + lane;
    const int rg     = lane >> 2;   // 0..7
    const int tl     = lane & 3;    // 0..3
    const int row0   = (int) blockIdx.x * 16;
    const int n_blk  = ncols_x >> 5;

    ggml_cuda_pdl_sync();

    if (tid < nt * 4) {
        const int t = tid >> 2;
        const int h = tid & 3;
        const float pv_raw = hc_inj[(int64_t) h * hc_inj_sp0 + (int64_t) t * hc_inj_sp1];
        const float scaled = __fmaf_rn(hc_inj_scale, pv_raw, 0.0f);
        s_pv[t][h] = __fmaf_rn(2.0f, 1.0f / (1.0f + expf(-scaled)), 0.0f);
    }

    const block_q8_0 * vx_q8 = static_cast<const block_q8_0 *>(vx_ptr);
    const uint32_t smem_w = ggml_cuda_cvta_generic_to_shared(sm.w[warp]);
    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    for (int blk_base = warp * 8; blk_base < n_blk; blk_base += 64) {
        __syncwarp();
#ifdef CP_ASYNC_AVAILABLE
#pragma unroll
        for (int o = lane; o < U4_TILE; o += 32) {
            const int r   = (o * 241) >> 12;
            const int c17 = o - r * 17;
            const uint4 * src = reinterpret_cast<const uint4 *>(
                vx_q8 + (int64_t) (row0 + r) * stride_row_x + blk_base) + c17;
            cp_async_cg_16<0>(smem_w + (uint32_t) o * 16u, src);
        }
        cp_async_wait_all();
#else
#pragma unroll
        for (int o = lane; o < U4_TILE; o += 32) {
            const int r   = (o * 241) >> 12;
            const int c17 = o - r * 17;
            const uint4 * src = reinterpret_cast<const uint4 *>(
                vx_q8 + (int64_t) (row0 + r) * stride_row_x + blk_base) + c17;
            sm.w[warp][o] = __ldg(src);
        }
#endif
        __syncwarp();

        const uint8_t * pa_base = reinterpret_cast<const uint8_t *>(sm.w[warp]) + rg * (17 * 16);
        const uint8_t * pb_base = pa_base + 8 * (17 * 16);

#pragma unroll
        for (int sb = 0; sb < 8; ++sb) {
            const uint8_t * pa = pa_base + sb * (int) sizeof(block_q8_0);
            const uint8_t * pb = pb_base + sb * (int) sizeof(block_q8_0);
            const float da = __half2float(*reinterpret_cast<const half *>(pa));
            const float db = __half2float(*reinterpret_cast<const half *>(pb));
            uint32_t wa0, wa1, wb0, wb1;
            if ((sb & 1) == 0) {
                wa0 = mmvq_lds_u32_b2(pa + 2 + tl * 4);
                wa1 = mmvq_lds_u32_b2(pa + 18 + tl * 4);
                wb0 = mmvq_lds_u32_b2(pb + 2 + tl * 4);
                wb1 = mmvq_lds_u32_b2(pb + 18 + tl * 4);
            } else {
                wa0 = *reinterpret_cast<const uint32_t *>(pa + 2 + tl * 4);
                wa1 = *reinterpret_cast<const uint32_t *>(pa + 18 + tl * 4);
                wb0 = *reinterpret_cast<const uint32_t *>(pb + 2 + tl * 4);
                wb1 = *reinterpret_cast<const uint32_t *>(pb + 18 + tl * 4);
            }
            const int blk = blk_base + sb;
            const uint32_t bx0 = (rg < nt) ? (uint32_t) __ldg(reinterpret_cast<const int *>(vy[(size_t) rg * stride_col_y + blk].qs) + tl)     : 0u;
            const uint32_t bx1 = (rg < nt) ? (uint32_t) __ldg(reinterpret_cast<const int *>(vy[(size_t) rg * stride_col_y + blk].qs) + 4 + tl) : 0u;
            const float xd0 = (2 * tl     < nt) ? __low2float(__ldg(&vy[(size_t) (2 * tl)     * stride_col_y + blk].ds)) : 0.0f;
            const float xd1 = (2 * tl + 1 < nt) ? __low2float(__ldg(&vy[(size_t) (2 * tl + 1) * stride_col_y + blk].ds)) : 0.0f;
            const uint32_t a_op[4] = { wa0, wb0, wa1, wb1 };
            int32_t d_int[4] = { 0, 0, 0, 0 };
            mmvq_mma_m16n8k32_s8(d_int, a_op, bx0, bx1);
            acc[0] = fmaf(da * xd0, (float) d_int[0], acc[0]);
            acc[1] = fmaf(da * xd1, (float) d_int[1], acc[1]);
            acc[2] = fmaf(db * xd0, (float) d_int[2], acc[2]);
            acc[3] = fmaf(db * xd1, (float) d_int[3], acc[3]);
        }
    }

    __syncthreads();
    const int m0 = 2 * tl;
    const int m1 = 2 * tl + 1;
    if (m0 < nt) {
        sm.red[warp][m0][rg]     = acc[0];
        sm.red[warp][m0][rg + 8] = acc[2];
    }
    if (m1 < nt) {
        sm.red[warp][m1][rg]     = acc[1];
        sm.red[warp][m1][rg + 8] = acc[3];
    }
    __syncthreads();

    if (warp < nt && lane < 16) {
        const int tok = warp;
        float sum = sm.red[0][tok][lane];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            sum = __fadd_rn(sum, sm.red[w][tok][lane]);
        }
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const int64_t idx = ((int64_t) tok * 4 + h) * nrows_x + row0 + lane;
            dst[idx] = __fadd_rn(hc_res[idx], __fmul_rn(sum, s_pv[tok][h]));
        }
    }
#else
    GGML_UNUSED_VARS(vx_ptr, vy, hc_res, hc_inj, dst, ncols_x, nrows_x, stride_row_x, stride_col_y,
                     hc_inj_sp0, hc_inj_sp1, hc_inj_scale);
    NO_DEVICE_CODE;
#endif
}
#endif

// Fused quantized MUL_MAT (Q4_K/Q5_K/Q6_K/Q8_0, T=1..8) + DSV4_HC_POST inject epilogue.
// 4 warps/CTA (512 CTAs for nrows_x=2048 = 4.00 CTAs/SM) with SMEM-cached pv[nt][4] and coalesced epilogue.
template <ggml_type type, int ncols_dst>
static __global__ void mul_mat_vec_q_hc_post_kernel(
        const void * vx_ptr, const block_q8_1 * vy_ptr,
        const float * hc_res, const float * hc_inj_ptr,
        float * dst,
        const int ncols_x, const int nrows_x,
        const int64_t stride_row_x, const int stride_col_y,
        const int64_t hc_inj_sp0, const int64_t hc_inj_sp1, const float hc_inj_scale) {
    const void * GGML_CUDA_RESTRICT vx = vx_ptr;
    const block_q8_1 * GGML_CUDA_RESTRICT vy = vy_ptr;
    const float * GGML_CUDA_RESTRICT hc_inj = hc_inj_ptr;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    ggml_cuda_pdl_lc();
    const int lane = threadIdx.x;
    const int warp = threadIdx.y; // 0..3
    const int tid  = warp * warp_size + lane;
    const int row0 = blockIdx.x * 4;
    const int row  = row0 + warp;

    __shared__ float s_pv[ncols_dst][4];
    __shared__ float s_val[ncols_dst][4];

    ggml_cuda_pdl_sync();

    if (tid < ncols_dst * 4) {
        const int t = tid >> 2;
        const int h = tid & 3;
        const float pv_raw = hc_inj[(int64_t) h * hc_inj_sp0 + (int64_t) t * hc_inj_sp1];
        const float scaled = __fmaf_rn(hc_inj_scale, pv_raw, 0.0f);
        s_pv[t][h] = __fmaf_rn(2.0f, 1.0f / (1.0f + expf(-scaled)), 0.0f);
    }

    if (row < nrows_x) {
        float sum[ncols_dst] = { 0.0f };
        mmvq_multi_dot_row<type, ncols_dst>(vx, vy, int64_t(row) * stride_row_x, ncols_x, stride_col_y, lane, sum);
#pragma unroll
        for (int t = 0; t < ncols_dst; ++t) {
            const float val = warp_reduce_sum<warp_size>(sum[t]);
            if (lane == 0) {
                s_val[t][warp] = val;
            }
        }
    }
    __syncthreads();

    if (lane < 4) {
        const int r_out = row0 + lane;
        if (r_out < nrows_x) {
#pragma unroll
            for (int t = 0; t < ncols_dst; ++t) {
                const int64_t idx = ((int64_t) t * 4 + warp) * (int64_t) nrows_x + r_out;
                dst[idx] = __fadd_rn(hc_res[idx], __fmul_rn(s_val[t][lane], s_pv[t][warp]));
            }
        }
    }
}

template <ggml_type type>
static void mul_mat_vec_q_hc_post_launch_tokens(
        const void * vx, const block_q8_1 * vy,
        const float * hc_res, const float * hc_inj, float * dst,
        int ncols_x, int nrows_x, int n_tokens,
        int64_t stride_row_x, int stride_col_y,
        int64_t hc_inj_sp0, int64_t hc_inj_sp1, float hc_inj_scale,
        int warp_size, cudaStream_t stream) {
    constexpr int warps = 4;
    const dim3 grid((nrows_x + warps - 1) / warps);
    const dim3 block(warp_size, warps);
    const ggml_cuda_kernel_launch_params params(grid, block, 0, stream);
    auto run = [&](auto kernel) {
        ggml_cuda_kernel_launch(kernel, params,
            vx, vy, hc_res, hc_inj, dst, ncols_x, nrows_x,
            stride_row_x, stride_col_y, hc_inj_sp0, hc_inj_sp1, hc_inj_scale);
    };
    switch (n_tokens) {
        case 1: run(mul_mat_vec_q_hc_post_kernel<type, 1>); break;
        case 2: run(mul_mat_vec_q_hc_post_kernel<type, 2>); break;
        case 3: run(mul_mat_vec_q_hc_post_kernel<type, 3>); break;
        case 4: run(mul_mat_vec_q_hc_post_kernel<type, 4>); break;
        case 5: run(mul_mat_vec_q_hc_post_kernel<type, 5>); break;
        case 6: run(mul_mat_vec_q_hc_post_kernel<type, 6>); break;
        case 7: run(mul_mat_vec_q_hc_post_kernel<type, 7>); break;
        case 8: run(mul_mat_vec_q_hc_post_kernel<type, 8>); break;
        default: GGML_ABORT("unsupported token count");
    }
}

bool ggml_cuda_mul_mat_vec_q_hc_post(ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1,
        const ggml_tensor * hc_residual, const ggml_tensor * hc_inject, float hc_inject_scale,
        ggml_tensor * dst) {
    if (!src0 || !src1 || !hc_residual || !hc_inject || !dst) {
        return false;
    }
    const ggml_type w_type = src0->type;
    if (w_type != GGML_TYPE_Q4_K && w_type != GGML_TYPE_Q5_K &&
            w_type != GGML_TYPE_Q6_K && w_type != GGML_TYPE_Q8_0) {
        return false;
    }
    if (src0->buffer && ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        return false;
    }
    const int device = ggml_cuda_get_device();
    const auto & dev_info = ggml_cuda_info().devices[device];
    const int64_t ncols_x  = src0->ne[0];
    const int64_t nrows_x  = src0->ne[1];
    const int64_t n_tokens = src1->ne[1];
    if (!ggml_cuda_quantized_layout_aligned(src0) ||
            src1->type != GGML_TYPE_F32 || hc_residual->type != GGML_TYPE_F32 ||
            hc_inject->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            src1->ne[0] != ncols_x || src0->ne[2] != 1 || src0->ne[3] != 1 ||
            n_tokens < 1 || n_tokens > 8 || src1->ne[2] != 1 || src1->ne[3] != 1 ||
            src1->nb[0] != sizeof(float) || (src1->nb[1] % sizeof(float)) != 0 ||
            ncols_x % ggml_blck_size(w_type) != 0 || ncols_x % QK8_1 != 0 ||
            !ggml_is_contiguous(hc_residual) || !ggml_is_contiguous(dst) ||
            hc_residual->ne[0] != nrows_x || hc_residual->ne[1] != 4 ||
            hc_residual->ne[2] != n_tokens || hc_residual->ne[3] != 1 ||
            dst->ne[0] != nrows_x || dst->ne[1] != 4 ||
            dst->ne[2] != n_tokens || dst->ne[3] != 1 ||
            hc_inject->ne[0] != 4 || hc_inject->ne[1] != n_tokens ||
            (hc_inject->nb[0] % sizeof(float)) != 0 || (hc_inject->nb[1] % sizeof(float)) != 0 ||
            !ggml_cuda_should_use_mmvq(w_type, dev_info.cc, n_tokens)) {
        return false;
    }

    cudaStream_t stream = ctx.stream();
    const int64_t ne10_padded = GGML_PAD(ncols_x, MATRIX_ROW_PADDING);
    const size_t  q8_bytes    = size_t(n_tokens * ne10_padded) * sizeof(block_q8_1) / QK8_1;
    const bool    q8_cacheable = ggml_cuda_q8_cacheable(ctx, q8_bytes) && src1->buffer != nullptr;

    char * act_q8 = nullptr;
    bool   hit    = false;
    ggml_cuda_pool_alloc<char> pool_q8(ctx.pool());
    if (q8_cacheable) {
        ggml_backend_cuda_context::q8_cache_entry * qe =
            ggml_cuda_q8_cache_find(ctx, src1, w_type, q8_bytes, ne10_padded);
        if (qe != nullptr) {
            qe->last_use = ++ctx.q8_cache.tick;
            act_q8 = qe->ptr;
            hit    = true;
        } else {
            const char * s0 = static_cast<const char *>(src1->data);
            const char * d0 = static_cast<const char *>(dst->data);
            const bool aliased = d0 < s0 + ggml_nbytes(src1) && s0 < d0 + ggml_nbytes(dst);
            if (!aliased) {
                act_q8 = ggml_cuda_q8_cache_claim(ctx, src1, w_type, q8_bytes, ne10_padded);
            }
        }
    }
    if (act_q8 == nullptr) {
        pool_q8.alloc(q8_bytes);
        act_q8 = pool_q8.get();
    }
    if (!hit) {
        quantize_row_q8_1_cuda(
            static_cast<const float *>(src1->data), nullptr, act_q8, w_type,
            ncols_x, src1->nb[1] / sizeof(float), 0, 0, ne10_padded, n_tokens, 1, 1, stream);
    }

    const int64_t stride_row_x = src0->nb[1] / ggml_type_size(w_type);
    const int     stride_col_y = int(ne10_padded / QK8_1);
    const int64_t hc_inj_sp0   = hc_inject->nb[0] / sizeof(float);
    const int64_t hc_inj_sp1   = hc_inject->nb[1] / sizeof(float);

    const auto * vy = reinterpret_cast<const block_q8_1 *>(act_q8);
    switch (w_type) {
        case GGML_TYPE_Q4_K:
            mul_mat_vec_q_hc_post_launch_tokens<GGML_TYPE_Q4_K>(
                src0->data, vy, (const float *) hc_residual->data, (const float *) hc_inject->data, (float *) dst->data,
                int(ncols_x), int(nrows_x), int(n_tokens), stride_row_x, stride_col_y,
                hc_inj_sp0, hc_inj_sp1, hc_inject_scale, dev_info.warp_size, stream);
            break;
        case GGML_TYPE_Q5_K:
            mul_mat_vec_q_hc_post_launch_tokens<GGML_TYPE_Q5_K>(
                src0->data, vy, (const float *) hc_residual->data, (const float *) hc_inject->data, (float *) dst->data,
                int(ncols_x), int(nrows_x), int(n_tokens), stride_row_x, stride_col_y,
                hc_inj_sp0, hc_inj_sp1, hc_inject_scale, dev_info.warp_size, stream);
            break;
        case GGML_TYPE_Q6_K:
            mul_mat_vec_q_hc_post_launch_tokens<GGML_TYPE_Q6_K>(
                src0->data, vy, (const float *) hc_residual->data, (const float *) hc_inject->data, (float *) dst->data,
                int(ncols_x), int(nrows_x), int(n_tokens), stride_row_x, stride_col_y,
                hc_inj_sp0, hc_inj_sp1, hc_inject_scale, dev_info.warp_size, stream);
            break;
        case GGML_TYPE_Q8_0: {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
            static const bool hc_post_fast_en = [] {
                const char * e = std::getenv("GGML_CUDA_HC_POST_FAST");
                return e == nullptr || std::atoi(e) != 0;
            }();
            if (hc_post_fast_en && dev_info.warp_size == 32 &&
                    GGML_CUDA_CC_IS_NVIDIA(dev_info.cc) && dev_info.cc >= GGML_CUDA_CC_AMPERE &&
                    (stride_row_x % 8) == 0 && (((uintptr_t) src0->data & 15) == 0)) {
                if (n_tokens == 1 && (ncols_x % 512) == 0) {
                    const ggml_cuda_kernel_launch_params p(dim3((unsigned) ((nrows_x + 3) / 4)), dim3(32, 4), 0, stream);
                    ggml_cuda_kernel_launch(mul_mat_vec_q8_0_hc_post_t1_u4, p,
                        src0->data, vy, (const float *) hc_residual->data, (const float *) hc_inject->data, (float *) dst->data,
                        int(ncols_x), int(nrows_x), stride_row_x, hc_inj_sp0, hc_inject_scale);
                    break;
                }
                if (n_tokens >= 2 && n_tokens <= 8 && ampere_mma_available(dev_info.cc) &&
                        (nrows_x % 16) == 0 && (ncols_x % 256) == 0) {
                    const ggml_cuda_kernel_launch_params p(dim3((unsigned) (nrows_x / 16)), dim3(32, 8), 0, stream);
                    auto run_mma = [&](auto kernel) {
                        ggml_cuda_kernel_launch(kernel, p,
                            src0->data, vy, (const float *) hc_residual->data, (const float *) hc_inject->data, (float *) dst->data,
                            int(ncols_x), int(nrows_x), stride_row_x, stride_col_y, hc_inj_sp0, hc_inj_sp1, hc_inject_scale);
                    };
                    switch (n_tokens) {
                        case 2: run_mma(mul_mat_vec_q8_0_hc_post_mma<2>); break;
                        case 3: run_mma(mul_mat_vec_q8_0_hc_post_mma<3>); break;
                        case 4: run_mma(mul_mat_vec_q8_0_hc_post_mma<4>); break;
                        case 5: run_mma(mul_mat_vec_q8_0_hc_post_mma<5>); break;
                        case 6: run_mma(mul_mat_vec_q8_0_hc_post_mma<6>); break;
                        case 7: run_mma(mul_mat_vec_q8_0_hc_post_mma<7>); break;
                        case 8: run_mma(mul_mat_vec_q8_0_hc_post_mma<8>); break;
                        default: break;
                    }
                    break;
                }
            }
#endif
            mul_mat_vec_q_hc_post_launch_tokens<GGML_TYPE_Q8_0>(
                src0->data, vy, (const float *) hc_residual->data, (const float *) hc_inject->data, (float *) dst->data,
                int(ncols_x), int(nrows_x), int(n_tokens), stride_row_x, stride_col_y,
                hc_inj_sp0, hc_inj_sp1, hc_inject_scale, dev_info.warp_size, stream);
            break;
        }
        default:
            return false;
    }
    ggml_cuda_q8_cache_invalidate_range(ctx, dst->data, ggml_cuda_tensor_span_bytes(dst));
    return true;
}

bool ggml_cuda_mul_mat_vec_q_multi_supported(const ggml_tensor * mm, const ggml_tensor * ref_src1) {
    if (!mm || !ref_src1 || mm->op != GGML_OP_MUL_MAT || !mm->src[0] || !mm->src[1] ||
            mm->src[2] != nullptr || mm->src[3] != nullptr) {
        return false;
    }
    const ggml_tensor * src0 = mm->src[0];
    const ggml_tensor * src1 = mm->src[1];
    bool type_ok = false;
    switch (src0->type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
            type_ok = true;
            break;
        default:
            break;
    }
    if (!type_ok) {
        return false;
    }
    if (src0->buffer && ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        return false;
    }
    const int device = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[device].cc;
    const int warp_size = ggml_cuda_info().devices[device].warp_size;
    int max_multi_tokens = MMVQ_MULTI_MAX_TOKENS;
    bool q8_mma_t16_ok = false;
    if (src0->type == GGML_TYPE_Q8_0) {
        max_multi_tokens = 8;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        static const bool multi_q8_mma_en = [] {
            const char * e = std::getenv("GGML_CUDA_MULTI_Q8_MMA");
            return e == nullptr || std::atoi(e) != 0;
        }();
        if (multi_q8_mma_en && warp_size == 32 && ampere_mma_available(cc) &&
                (src0->ne[0] % 256) == 0 && (src0->ne[1] % 16) == 0 &&
                ((src0->nb[1] / ggml_type_size(GGML_TYPE_Q8_0)) % 8) == 0 &&
                (((uintptr_t) src0->data & 15) == 0)) {
            max_multi_tokens = 16;
            q8_mma_t16_ok = true;
        }
#endif
    }
    const bool batch_ok = (src1->ne[1] >= 1 && src1->ne[1] <= max_multi_tokens) &&
        ((src1->ne[1] > 8) ? q8_mma_t16_ok : ggml_cuda_should_use_mmvq(src0->type, cc, src1->ne[1]));
    return ggml_cuda_quantized_layout_aligned(src0) &&
        src1->type == GGML_TYPE_F32 && mm->type == GGML_TYPE_F32 &&
        src0->ne[0] == src1->ne[0] && src1->ne[0] == ref_src1->ne[0] &&
        src1->ne[1] == ref_src1->ne[1] &&
        src0->ne[0] % ggml_blck_size(src0->type) == 0 &&
        src0->ne[0] % QK8_1 == 0 &&
        src0->ne[2] == 1 && src0->ne[3] == 1 &&
        src1->ne[2] == 1 && src1->ne[3] == 1 &&
        src1->nb[0] == sizeof(float) && mm->nb[0] == sizeof(float) &&
        batch_ok;
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// INT8 Tensor Core (mma.m16n8k32.s8) multi-matrix Q8_0 GEMV (T=2..8, e.g. QSA wq/wk/wv).
// 16 rows/CTA x 8 warps split-K: branchless (o*241)>>12 cp.async.cg.16 (34 KB static SMEM, 2 CTAs/SM = 16 warps/SM).
template <int n_mats, int nt>
static __global__ __launch_bounds__(8 * WARP_SIZE, 2) void mul_mat_vec_q8_0_multi_mma(
        const mmvq_multi_args args, const int ncols_x, const int stride_col_y) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int U4_TILE = 16 * 17; // 272 uint4s per warp
    union Smem {
        uint4 w[8][U4_TILE]; // 34,816 B
        float red[8][nt][16];
    };
    __shared__ __align__(16) Smem sm;

    ggml_cuda_pdl_lc();

    const int lane   = threadIdx.x; // 0..31
    const int warp   = threadIdx.y; // 0..7
    const int rg     = lane >> 2;
    const int tl     = lane & 3;
    const int row0   = (int) blockIdx.x * 16;

    ggml_cuda_pdl_sync();
    if (row0 >= args.row_end[n_mats - 1]) {
        return;
    }

    int local = row0;
    const void * vx = args.w[0];
    const void * vy_ptr = args.y[0];
    int64_t srx = args.stride_row_x[0];
    float * dst = args.dst[0];
    int64_t stride_dst = args.stride_dst[0];
    bool is_last = (n_mats == 1);
#pragma unroll
    for (int k = 1; k < n_mats; ++k) {
        if (row0 >= args.row_end[k - 1]) {
            local      = row0 - args.row_end[k - 1];
            vx         = args.w[k];
            vy_ptr     = args.y[k];
            srx        = args.stride_row_x[k];
            dst        = args.dst[k];
            stride_dst = args.stride_dst[k];
            is_last    = (k == n_mats - 1);
        }
    }

    const block_q8_0 * vx_q8 = static_cast<const block_q8_0 *>(vx);
    const block_q8_1 * vy    = static_cast<const block_q8_1 *>(vy_ptr);
    const uint32_t smem_w    = ggml_cuda_cvta_generic_to_shared(sm.w[warp]);
    const int n_blk          = ncols_x >> 5;
    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    for (int blk_base = warp * 8; blk_base < n_blk; blk_base += 64) {
        __syncwarp();
#ifdef CP_ASYNC_AVAILABLE
#pragma unroll
        for (int o = lane; o < U4_TILE; o += 32) {
            const int r   = (o * 241) >> 12;
            const int c17 = o - r * 17;
            const uint4 * src = reinterpret_cast<const uint4 *>(
                vx_q8 + (int64_t) (local + r) * srx + blk_base) + c17;
            cp_async_cg_16<0>(smem_w + (uint32_t) o * 16u, src);
        }
        cp_async_wait_all();
#else
#pragma unroll
        for (int o = lane; o < U4_TILE; o += 32) {
            const int r   = (o * 241) >> 12;
            const int c17 = o - r * 17;
            const uint4 * src = reinterpret_cast<const uint4 *>(
                vx_q8 + (int64_t) (local + r) * srx + blk_base) + c17;
            sm.w[warp][o] = __ldg(src);
        }
#endif
        __syncwarp();

        const uint8_t * pa_base = reinterpret_cast<const uint8_t *>(sm.w[warp]) + rg * (17 * 16);
        const uint8_t * pb_base = pa_base + 8 * (17 * 16);
#pragma unroll
        for (int sb = 0; sb < 8; ++sb) {
            const uint8_t * pa = pa_base + sb * (int) sizeof(block_q8_0);
            const uint8_t * pb = pb_base + sb * (int) sizeof(block_q8_0);
            const float da = __half2float(*reinterpret_cast<const half *>(pa));
            const float db = __half2float(*reinterpret_cast<const half *>(pb));
            uint32_t wa0, wa1, wb0, wb1;
            if ((sb & 1) == 0) {
                wa0 = mmvq_lds_u32_b2(pa + 2 + tl * 4);
                wa1 = mmvq_lds_u32_b2(pa + 18 + tl * 4);
                wb0 = mmvq_lds_u32_b2(pb + 2 + tl * 4);
                wb1 = mmvq_lds_u32_b2(pb + 18 + tl * 4);
            } else {
                wa0 = *reinterpret_cast<const uint32_t *>(pa + 2 + tl * 4);
                wa1 = *reinterpret_cast<const uint32_t *>(pa + 18 + tl * 4);
                wb0 = *reinterpret_cast<const uint32_t *>(pb + 2 + tl * 4);
                wb1 = *reinterpret_cast<const uint32_t *>(pb + 18 + tl * 4);
            }
            const int blk = blk_base + sb;
            const uint32_t bx0 = (rg < nt) ? (uint32_t) __ldg(reinterpret_cast<const int *>(vy[(size_t) rg * stride_col_y + blk].qs) + tl)     : 0u;
            const uint32_t bx1 = (rg < nt) ? (uint32_t) __ldg(reinterpret_cast<const int *>(vy[(size_t) rg * stride_col_y + blk].qs) + 4 + tl) : 0u;
            const float xd0 = (2 * tl     < nt) ? __low2float(__ldg(&vy[(size_t) (2 * tl)     * stride_col_y + blk].ds)) : 0.0f;
            const float xd1 = (2 * tl + 1 < nt) ? __low2float(__ldg(&vy[(size_t) (2 * tl + 1) * stride_col_y + blk].ds)) : 0.0f;
            const uint32_t a_op[4] = { wa0, wb0, wa1, wb1 };
            int32_t d_int[4] = { 0, 0, 0, 0 };
            mmvq_mma_m16n8k32_s8(d_int, a_op, bx0, bx1);
            acc[0] = fmaf(da * xd0, (float) d_int[0], acc[0]);
            acc[1] = fmaf(da * xd1, (float) d_int[1], acc[1]);
            acc[2] = fmaf(db * xd0, (float) d_int[2], acc[2]);
            acc[3] = fmaf(db * xd1, (float) d_int[3], acc[3]);
        }
    }

    __syncthreads();
    const int m0 = 2 * tl;
    const int m1 = 2 * tl + 1;
    if (m0 < nt) {
        sm.red[warp][m0][rg]     = acc[0];
        sm.red[warp][m0][rg + 8] = acc[2];
    }
    if (m1 < nt) {
        sm.red[warp][m1][rg]     = acc[1];
        sm.red[warp][m1][rg + 8] = acc[3];
    }
    __syncthreads();

    if (warp < nt && lane < 16) {
        const int tok = warp;
        float sum = sm.red[0][tok][lane];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            sum = __fadd_rn(sum, sm.red[w][tok][lane]);
        }
        const int64_t index = (int64_t) tok * stride_dst + local + lane;
        dst[index] = sum;
        if (is_last && args.sigmoid_dst) {
            args.sigmoid_dst[index] = ggml_cuda_op_sigmoid_single(sum);
        }
    }
#else
    GGML_UNUSED_VARS(args, ncols_x, stride_col_y);
    NO_DEVICE_CODE;
#endif
}
// INT8 Tensor Core (mma.m16n8k32.s8) multi-matrix Q8_0 GEMV for T=9..16 (two N=8 tiles sharing the
// exact same Q8_0 weight loads in registers — zero extra weight bandwidth and zero extra SMEM).
template <int n_mats>
static __global__ __launch_bounds__(8 * WARP_SIZE, 2) void mul_mat_vec_q8_0_multi_mma_t16(
        const mmvq_multi_args args, const int ncols_x, const int stride_col_y, const int n_tokens) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int U4_TILE = 16 * 17; // 272 uint4s per warp
    union Smem {
        uint4 w[8][U4_TILE]; // 34,816 B
        float red[8][16][16]; // 8,192 B
    };
    __shared__ __align__(16) Smem sm;

    ggml_cuda_pdl_lc();

    const int lane   = threadIdx.x; // 0..31
    const int warp   = threadIdx.y; // 0..7
    const int rg     = lane >> 2;
    const int tl     = lane & 3;
    const int row0   = (int) blockIdx.x * 16;

    ggml_cuda_pdl_sync();
    if (row0 >= args.row_end[n_mats - 1]) {
        return;
    }

    int local = row0;
    const void * vx = args.w[0];
    const void * vy_ptr = args.y[0];
    int64_t srx = args.stride_row_x[0];
    float * dst = args.dst[0];
    int64_t stride_dst = args.stride_dst[0];
    bool is_last = (n_mats == 1);
#pragma unroll
    for (int k = 1; k < n_mats; ++k) {
        if (row0 >= args.row_end[k - 1]) {
            local      = row0 - args.row_end[k - 1];
            vx         = args.w[k];
            vy_ptr     = args.y[k];
            srx        = args.stride_row_x[k];
            dst        = args.dst[k];
            stride_dst = args.stride_dst[k];
            is_last    = (k == n_mats - 1);
        }
    }

    const block_q8_0 * vx_q8 = static_cast<const block_q8_0 *>(vx);
    const block_q8_1 * vy    = static_cast<const block_q8_1 *>(vy_ptr);
    const uint32_t smem_w    = ggml_cuda_cvta_generic_to_shared(sm.w[warp]);
    const int n_blk          = ncols_x >> 5;
    const int nt1            = n_tokens - 8; // 1..8
    float acc0[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float acc1[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    for (int blk_base = warp * 8; blk_base < n_blk; blk_base += 64) {
        __syncwarp();
#ifdef CP_ASYNC_AVAILABLE
#pragma unroll
        for (int o = lane; o < U4_TILE; o += 32) {
            const int r   = (o * 241) >> 12;
            const int c17 = o - r * 17;
            const uint4 * src = reinterpret_cast<const uint4 *>(
                vx_q8 + (int64_t) (local + r) * srx + blk_base) + c17;
            cp_async_cg_16<0>(smem_w + (uint32_t) o * 16u, src);
        }
        cp_async_wait_all();
#else
#pragma unroll
        for (int o = lane; o < U4_TILE; o += 32) {
            const int r   = (o * 241) >> 12;
            const int c17 = o - r * 17;
            const uint4 * src = reinterpret_cast<const uint4 *>(
                vx_q8 + (int64_t) (local + r) * srx + blk_base) + c17;
            sm.w[warp][o] = __ldg(src);
        }
#endif
        __syncwarp();

        const uint8_t * pa_base = reinterpret_cast<const uint8_t *>(sm.w[warp]) + rg * (17 * 16);
        const uint8_t * pb_base = pa_base + 8 * (17 * 16);
#pragma unroll
        for (int sb = 0; sb < 8; ++sb) {
            const uint8_t * pa = pa_base + sb * (int) sizeof(block_q8_0);
            const uint8_t * pb = pb_base + sb * (int) sizeof(block_q8_0);
            const float da = __half2float(*reinterpret_cast<const half *>(pa));
            const float db = __half2float(*reinterpret_cast<const half *>(pb));
            uint32_t wa0, wa1, wb0, wb1;
            if ((sb & 1) == 0) {
                wa0 = mmvq_lds_u32_b2(pa + 2 + tl * 4);
                wa1 = mmvq_lds_u32_b2(pa + 18 + tl * 4);
                wb0 = mmvq_lds_u32_b2(pb + 2 + tl * 4);
                wb1 = mmvq_lds_u32_b2(pb + 18 + tl * 4);
            } else {
                wa0 = *reinterpret_cast<const uint32_t *>(pa + 2 + tl * 4);
                wa1 = *reinterpret_cast<const uint32_t *>(pa + 18 + tl * 4);
                wb0 = *reinterpret_cast<const uint32_t *>(pb + 2 + tl * 4);
                wb1 = *reinterpret_cast<const uint32_t *>(pb + 18 + tl * 4);
            }
            const int blk = blk_base + sb;
            const uint32_t a_op[4] = { wa0, wb0, wa1, wb1 };

            // Tile 0: tokens 0..7 (all valid since n_tokens >= 9)
            {
                const uint32_t bx0 = (uint32_t) __ldg(reinterpret_cast<const int *>(vy[(size_t) rg * stride_col_y + blk].qs) + tl);
                const uint32_t bx1 = (uint32_t) __ldg(reinterpret_cast<const int *>(vy[(size_t) rg * stride_col_y + blk].qs) + 4 + tl);
                const float xd0 = __low2float(__ldg(&vy[(size_t) (2 * tl)     * stride_col_y + blk].ds));
                const float xd1 = __low2float(__ldg(&vy[(size_t) (2 * tl + 1) * stride_col_y + blk].ds));
                int32_t d_int[4] = { 0, 0, 0, 0 };
                mmvq_mma_m16n8k32_s8(d_int, a_op, bx0, bx1);
                acc0[0] = fmaf(da * xd0, (float) d_int[0], acc0[0]);
                acc0[1] = fmaf(da * xd1, (float) d_int[1], acc0[1]);
                acc0[2] = fmaf(db * xd0, (float) d_int[2], acc0[2]);
                acc0[3] = fmaf(db * xd1, (float) d_int[3], acc0[3]);
            }

            // Tile 1: tokens 8..n_tokens-1
            {
                const uint32_t bx0 = (rg < nt1) ? (uint32_t) __ldg(reinterpret_cast<const int *>(vy[(size_t) (8 + rg) * stride_col_y + blk].qs) + tl)     : 0u;
                const uint32_t bx1 = (rg < nt1) ? (uint32_t) __ldg(reinterpret_cast<const int *>(vy[(size_t) (8 + rg) * stride_col_y + blk].qs) + 4 + tl) : 0u;
                const float xd0 = (2 * tl     < nt1) ? __low2float(__ldg(&vy[(size_t) (8 + 2 * tl)     * stride_col_y + blk].ds)) : 0.0f;
                const float xd1 = (2 * tl + 1 < nt1) ? __low2float(__ldg(&vy[(size_t) (8 + 2 * tl + 1) * stride_col_y + blk].ds)) : 0.0f;
                int32_t d_int[4] = { 0, 0, 0, 0 };
                mmvq_mma_m16n8k32_s8(d_int, a_op, bx0, bx1);
                acc1[0] = fmaf(da * xd0, (float) d_int[0], acc1[0]);
                acc1[1] = fmaf(da * xd1, (float) d_int[1], acc1[1]);
                acc1[2] = fmaf(db * xd0, (float) d_int[2], acc1[2]);
                acc1[3] = fmaf(db * xd1, (float) d_int[3], acc1[3]);
            }
        }
    }

    __syncthreads();
    const int m0 = 2 * tl;
    const int m1 = 2 * tl + 1;
    sm.red[warp][m0][rg]     = acc0[0];
    sm.red[warp][m0][rg + 8] = acc0[2];
    sm.red[warp][m1][rg]     = acc0[1];
    sm.red[warp][m1][rg + 8] = acc0[3];
    if (m0 < nt1) {
        sm.red[warp][8 + m0][rg]     = acc1[0];
        sm.red[warp][8 + m0][rg + 8] = acc1[2];
    }
    if (m1 < nt1) {
        sm.red[warp][8 + m1][rg]     = acc1[1];
        sm.red[warp][8 + m1][rg + 8] = acc1[3];
    }
    __syncthreads();

    if (lane < 16) {
#pragma unroll
        for (int tile = 0; tile < 2; ++tile) {
            const int tok = tile * 8 + warp;
            if (tok >= n_tokens) {
                break;
            }
            float sum = sm.red[0][tok][lane];
#pragma unroll
            for (int w = 1; w < 8; ++w) {
                sum = __fadd_rn(sum, sm.red[w][tok][lane]);
            }
            const int64_t index = (int64_t) tok * stride_dst + local + lane;
            dst[index] = sum;
            if (is_last && args.sigmoid_dst) {
                args.sigmoid_dst[index] = ggml_cuda_op_sigmoid_single(sum);
            }
        }
    }
#else
    GGML_UNUSED_VARS(args, ncols_x, stride_col_y, n_tokens);
    NO_DEVICE_CODE;
#endif
}
// High-occupancy direct-load multi-matrix Q8_0 GEMV for T=1 (1 row/CTA, zero SMEM weight staging).
// 4 lanes per block_q8_0 (8 blocks/warp), optional sigmoid epilogue on last matrix.
template <int n_mats, int NW = 4>
static __global__ __launch_bounds__(NW * WARP_SIZE, 16 / NW) void mul_mat_vec_q8_0_multi_t1_fast(
        const mmvq_multi_args args, const int ncols_x) {
    ggml_cuda_pdl_lc();

    const int row    = (int) blockIdx.x;
    const int lane   = threadIdx.x; // 0..31
    const int warp   = threadIdx.y; // 0..NW-1
    const int b_in_w = lane >> 2;   // 0..7
    const int q_in_b = lane & 3;    // 0..3

    ggml_cuda_pdl_sync();

    if (row >= args.row_end[n_mats - 1]) {
        return;
    }

    int local = row;
    const void * vx     = args.w[0];
    const void * vy_ptr = args.y[0];
    int64_t srx         = args.stride_row_x[0];
    float * dst         = args.dst[0];
    bool is_last        = (n_mats == 1);
#pragma unroll
    for (int k = 1; k < n_mats; ++k) {
        if (row >= args.row_end[k - 1]) {
            local   = row - args.row_end[k - 1];
            vx      = args.w[k];
            vy_ptr  = args.y[k];
            srx     = args.stride_row_x[k];
            dst     = args.dst[k];
            is_last = (k == n_mats - 1);
        }
    }

    const block_q8_0 * x_row = static_cast<const block_q8_0 *>(vx) + (int64_t) local * srx;
    const block_q8_1 * vy    = static_cast<const block_q8_1 *>(vy_ptr);
    const int n_blk = ncols_x >> 5;

    float sum = 0.0f;
    for (int b0 = warp * 8 + b_in_w; b0 < n_blk; b0 += NW * 8) {
        const block_q8_1 * yb = vy + b0;
        const int * yq = reinterpret_cast<const int *>(yb->qs);
        const int u0 = __ldg(&yq[q_in_b]);
        const int u1 = __ldg(&yq[q_in_b + 4]);
        const float dy = __low2float(__ldg(&yb->ds));

        const block_q8_0 * xb = x_row + b0;
        const float dx = __half2float(__ldg(&xb->d));
        const uint16_t * p0 = reinterpret_cast<const uint16_t *>(xb->qs + q_in_b * 4);
        const uint16_t * p1 = reinterpret_cast<const uint16_t *>(xb->qs + (q_in_b + 4) * 4);
        const int v0 = (int) (__ldg(&p0[0]) | ((uint32_t) __ldg(&p0[1]) << 16));
        const int v1 = (int) (__ldg(&p1[0]) | ((uint32_t) __ldg(&p1[1]) << 16));
        const int dp = ggml_cuda_dp4a(v0, u0, ggml_cuda_dp4a(v1, u1, 0));
        sum = fmaf(dx * dy, (float) dp, sum);
    }

    __shared__ float sr[NW];
    const float ws = warp_reduce_sum<32>(sum);
    if (lane == 0) {
        sr[warp] = ws;
    }
    __syncthreads();
    if (warp == 0 && lane == 0) {
        float t = sr[0];
        if constexpr (NW == 4) {
            t = (sr[0] + sr[1]) + (sr[2] + sr[3]);
        }
        dst[local] = t;
        if (is_last && args.sigmoid_dst) {
            args.sigmoid_dst[local] = ggml_cuda_op_sigmoid_single(t);
        }
    }
}
#endif

template <ggml_type type, int n_mats>
static void mul_mat_vec_q_multi_launch_tokens(
        const mmvq_multi_args & args, int ncols_x, int stride_col_y,
        int n_tokens, int warp_size, cudaStream_t stream) {
    if constexpr (type == GGML_TYPE_Q8_0 && n_mats <= 4) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        static const bool multi_q8_mma_en = [] {
            const char * e = std::getenv("GGML_CUDA_MULTI_Q8_MMA");
            return e == nullptr || std::atoi(e) != 0;
        }();
        const int dev_cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
        if (multi_q8_mma_en && n_tokens == 1 && warp_size == 32 &&
                GGML_CUDA_CC_IS_NVIDIA(dev_cc) && dev_cc >= GGML_CUDA_CC_AMPERE &&
                ncols_x >= 1024 && (ncols_x % QK8_0) == 0) {
            const dim3 grid((unsigned) args.row_end[n_mats - 1]);
            if constexpr (n_mats == 4) {
                if (ncols_x == 6656 && glimmer_low_power(dev_cc)) {
                    const ggml_cuda_kernel_launch_params p(grid, dim3(32), 0, stream);
                    ggml_cuda_kernel_launch(mul_mat_vec_q8_0_multi_t1_fast<4, 1>, p, args, ncols_x);
                    return;
                }
            }
            const ggml_cuda_kernel_launch_params p_fast(grid, dim3(32, 4), 0, stream);
            ggml_cuda_kernel_launch(mul_mat_vec_q8_0_multi_t1_fast<n_mats>, p_fast, args, ncols_x);
            return;
        }
        if (multi_q8_mma_en && n_tokens >= 2 && n_tokens <= 16 && warp_size == 32 &&
                ampere_mma_available(dev_cc) && (ncols_x % 256) == 0) {
            bool aligned_16 = true;
            for (int k = 0; k < n_mats; ++k) {
                if ((args.row_end[k] % 16) != 0 || (args.stride_row_x[k] % 8) != 0 ||
                        (((uintptr_t) args.w[k] & 15) != 0)) {
                    aligned_16 = false;
                    break;
                }
            }
            if (aligned_16) {
                const dim3 grid((unsigned) (args.row_end[n_mats - 1] / 16));
                const dim3 block(32, 8);
                const ggml_cuda_kernel_launch_params p_mma(grid, block, 0, stream);
                if (n_tokens > 8) {
                    ggml_cuda_kernel_launch(mul_mat_vec_q8_0_multi_mma_t16<n_mats>, p_mma, args, ncols_x, stride_col_y, n_tokens);
                    return;
                }
                switch (n_tokens) {
                    case 2: ggml_cuda_kernel_launch(mul_mat_vec_q8_0_multi_mma<n_mats, 2>, p_mma, args, ncols_x, stride_col_y); return;
                    case 3: ggml_cuda_kernel_launch(mul_mat_vec_q8_0_multi_mma<n_mats, 3>, p_mma, args, ncols_x, stride_col_y); return;
                    case 4: ggml_cuda_kernel_launch(mul_mat_vec_q8_0_multi_mma<n_mats, 4>, p_mma, args, ncols_x, stride_col_y); return;
                    case 5: ggml_cuda_kernel_launch(mul_mat_vec_q8_0_multi_mma<n_mats, 5>, p_mma, args, ncols_x, stride_col_y); return;
                    case 6: ggml_cuda_kernel_launch(mul_mat_vec_q8_0_multi_mma<n_mats, 6>, p_mma, args, ncols_x, stride_col_y); return;
                    case 7: ggml_cuda_kernel_launch(mul_mat_vec_q8_0_multi_mma<n_mats, 7>, p_mma, args, ncols_x, stride_col_y); return;
                    case 8: ggml_cuda_kernel_launch(mul_mat_vec_q8_0_multi_mma<n_mats, 8>, p_mma, args, ncols_x, stride_col_y); return;
                    default: break;
                }
            }
        }
#endif
    }
    constexpr int warps = 2;
    const dim3 grid((args.row_end[n_mats - 1] + warps - 1) / warps);
    const dim3 block(warp_size, warps);
    const ggml_cuda_kernel_launch_params params(grid, block, 0, stream);
    if constexpr (type == GGML_TYPE_Q8_0 && n_mats <= 4) {
        switch (n_tokens) {
            case 1: ggml_cuda_kernel_launch(mul_mat_vec_q_multi<type, n_mats, 1>, params, args, ncols_x, stride_col_y); break;
            case 2: ggml_cuda_kernel_launch(mul_mat_vec_q_multi<type, n_mats, 2>, params, args, ncols_x, stride_col_y); break;
            case 3: ggml_cuda_kernel_launch(mul_mat_vec_q_multi<type, n_mats, 3>, params, args, ncols_x, stride_col_y); break;
            case 4: ggml_cuda_kernel_launch(mul_mat_vec_q_multi<type, n_mats, 4>, params, args, ncols_x, stride_col_y); break;
            case 5: ggml_cuda_kernel_launch(mul_mat_vec_q_multi<type, n_mats, 5>, params, args, ncols_x, stride_col_y); break;
            case 6: ggml_cuda_kernel_launch(mul_mat_vec_q_multi<type, n_mats, 6>, params, args, ncols_x, stride_col_y); break;
            case 7: ggml_cuda_kernel_launch(mul_mat_vec_q_multi<type, n_mats, 7>, params, args, ncols_x, stride_col_y); break;
            case 8: ggml_cuda_kernel_launch(mul_mat_vec_q_multi<type, n_mats, 8>, params, args, ncols_x, stride_col_y); break;
            default: GGML_ABORT("fatal error");
        }
    } else {
        switch (n_tokens) {
            case 1: ggml_cuda_kernel_launch(mul_mat_vec_q_multi<type, n_mats, 1>, params, args, ncols_x, stride_col_y); break;
            case 2: ggml_cuda_kernel_launch(mul_mat_vec_q_multi<type, n_mats, 2>, params, args, ncols_x, stride_col_y); break;
            case 3: ggml_cuda_kernel_launch(mul_mat_vec_q_multi<type, n_mats, 3>, params, args, ncols_x, stride_col_y); break;
            case 4: ggml_cuda_kernel_launch(mul_mat_vec_q_multi<type, n_mats, 4>, params, args, ncols_x, stride_col_y); break;
            default: GGML_ABORT("fatal error");
        }
    }
}

template <ggml_type type>
static void mul_mat_vec_q_multi_launch_mats(
        const mmvq_multi_args & args, int n_mats, int ncols_x, int stride_col_y,
        int n_tokens, int warp_size, cudaStream_t stream) {
    switch (n_mats) {
        case 2: mul_mat_vec_q_multi_launch_tokens<type, 2>(args, ncols_x, stride_col_y, n_tokens, warp_size, stream); break;
        case 3: mul_mat_vec_q_multi_launch_tokens<type, 3>(args, ncols_x, stride_col_y, n_tokens, warp_size, stream); break;
        case 4: mul_mat_vec_q_multi_launch_tokens<type, 4>(args, ncols_x, stride_col_y, n_tokens, warp_size, stream); break;
        case 5: mul_mat_vec_q_multi_launch_tokens<type, 5>(args, ncols_x, stride_col_y, n_tokens, warp_size, stream); break;
        case 6: mul_mat_vec_q_multi_launch_tokens<type, 6>(args, ncols_x, stride_col_y, n_tokens, warp_size, stream); break;
        case 7: mul_mat_vec_q_multi_launch_tokens<type, 7>(args, ncols_x, stride_col_y, n_tokens, warp_size, stream); break;
        case 8: mul_mat_vec_q_multi_launch_tokens<type, 8>(args, ncols_x, stride_col_y, n_tokens, warp_size, stream); break;
        default: GGML_ABORT("fatal error");
    }
}

template <int n_mats>
static void mul_mat_vec_q_multi_mixed_launch_tokens(
        const mmvq_multi_args & args, int ncols_x, int stride_col_y,
        int n_tokens, int warp_size, cudaStream_t stream) {
    constexpr int warps = 2;
    const dim3 grid((args.row_end[n_mats - 1] + warps - 1) / warps);
    const dim3 block(warp_size, warps);
    const ggml_cuda_kernel_launch_params params(grid, block, 0, stream);
    switch (n_tokens) {
        case 1: ggml_cuda_kernel_launch(mul_mat_vec_q_multi_mixed<n_mats, 1>, params, args, ncols_x, stride_col_y); break;
        case 2: ggml_cuda_kernel_launch(mul_mat_vec_q_multi_mixed<n_mats, 2>, params, args, ncols_x, stride_col_y); break;
        case 3: ggml_cuda_kernel_launch(mul_mat_vec_q_multi_mixed<n_mats, 3>, params, args, ncols_x, stride_col_y); break;
        case 4: ggml_cuda_kernel_launch(mul_mat_vec_q_multi_mixed<n_mats, 4>, params, args, ncols_x, stride_col_y); break;
        default: GGML_ABORT("fatal error");
    }
}

static void mul_mat_vec_q_multi_mixed_launch_mats(
        const mmvq_multi_args & args, int n_mats, int ncols_x, int stride_col_y,
        int n_tokens, int warp_size, cudaStream_t stream) {
    switch (n_mats) {
        case 2: mul_mat_vec_q_multi_mixed_launch_tokens<2>(args, ncols_x, stride_col_y, n_tokens, warp_size, stream); break;
        case 3: mul_mat_vec_q_multi_mixed_launch_tokens<3>(args, ncols_x, stride_col_y, n_tokens, warp_size, stream); break;
        case 4: mul_mat_vec_q_multi_mixed_launch_tokens<4>(args, ncols_x, stride_col_y, n_tokens, warp_size, stream); break;
        case 5: mul_mat_vec_q_multi_mixed_launch_tokens<5>(args, ncols_x, stride_col_y, n_tokens, warp_size, stream); break;
        case 6: mul_mat_vec_q_multi_mixed_launch_tokens<6>(args, ncols_x, stride_col_y, n_tokens, warp_size, stream); break;
        case 7: mul_mat_vec_q_multi_mixed_launch_tokens<7>(args, ncols_x, stride_col_y, n_tokens, warp_size, stream); break;
        case 8: mul_mat_vec_q_multi_mixed_launch_tokens<8>(args, ncols_x, stride_col_y, n_tokens, warp_size, stream); break;
        default: GGML_ABORT("fatal error");
    }
}

void ggml_cuda_mul_mat_vec_q_multi(ggml_backend_cuda_context & ctx, ggml_tensor * const * mms, int n_mats,
        const ggml_tensor * sigmoid) {
    GGML_ASSERT(n_mats >= 2 && n_mats <= MMVQ_MULTI_MAX);
    const ggml_tensor * ref_src1 = mms[0]->src[1];
    const ggml_type w_type = mms[0]->src[0]->type;
    bool all_same_type = true;
    for (int k = 1; k < n_mats; ++k) {
        if (mms[k]->src[0]->type != w_type) {
            all_same_type = false;
            break;
        }
    }
    const size_t ts1 = ggml_type_size(ref_src1->type);
    cudaStream_t stream = ctx.stream();

    const int64_t ne10 = ref_src1->ne[0];
    const int64_t ne11 = ref_src1->ne[1];
    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    const size_t q8_bytes = size_t(ne11 * ne10_padded) * sizeof(block_q8_1) / QK8_1;
    const bool q8_cacheable = ggml_cuda_q8_cacheable(ctx, q8_bytes);

    // Deduplicate unique src1 tensors across the batched matrices and quantize each once.
    const ggml_tensor * uniq_src1[MMVQ_MULTI_MAX];
    char *              uniq_q8[MMVQ_MULTI_MAX]  = {};
    bool                uniq_hit[MMVQ_MULTI_MAX] = {};
    int                 mat_to_uniq[MMVQ_MULTI_MAX];
    int                 n_uniq = 0;
    for (int k = 0; k < n_mats; ++k) {
        const ggml_tensor * s1 = mms[k]->src[1];
        int u = -1;
        for (int j = 0; j < n_uniq; ++j) {
            if (uniq_src1[j]->data == s1->data &&
                    uniq_src1[j]->nb[1] == s1->nb[1] &&
                    uniq_src1[j]->nb[2] == s1->nb[2] &&
                    uniq_src1[j]->nb[3] == s1->nb[3]) {
                u = j;
                break;
            }
        }
        if (u < 0) {
            u = n_uniq++;
            uniq_src1[u] = s1;
        }
        mat_to_uniq[k] = u;
    }

    // Check q8_cache for existing hits; only claim a cache slot when n_uniq == 1 so
    // claiming multiple misses cannot evict an earlier slot still needed by this launch.
    // Also skip caching if any output aliases uniq_src1[0] (in-place/reused dead buffer).
    bool uniq0_aliased = false;
    if (n_uniq == 1) {
        const char * s0 = static_cast<const char *>(uniq_src1[0]->data);
        const size_t s0_n = ggml_nbytes(uniq_src1[0]);
        auto overlaps_u0 = [&](const ggml_tensor * t) {
            if (!t) { return false; }
            const char * p = static_cast<const char *>(t->data);
            const size_t n = ggml_nbytes(t);
            return p < s0 + s0_n && s0 < p + n;
        };
        for (int k = 0; k < n_mats; ++k) {
            if (overlaps_u0(mms[k])) {
                uniq0_aliased = true;
                break;
            }
        }
        if (sigmoid && overlaps_u0(sigmoid)) {
            uniq0_aliased = true;
        }
    }
    int n_pool_slots = 0;
    for (int u = 0; u < n_uniq; ++u) {
        const ggml_tensor * s1 = uniq_src1[u];
        const bool s1_cacheable = q8_cacheable && all_same_type && s1->buffer != nullptr;
        ggml_backend_cuda_context::q8_cache_entry * qe =
            s1_cacheable ? ggml_cuda_q8_cache_find(ctx, s1, w_type, q8_bytes, ne10_padded) : nullptr;
        if (qe != nullptr) {
            qe->last_use = ++ctx.q8_cache.tick;
            uniq_q8[u]  = qe->ptr;
            uniq_hit[u] = true;
        } else if (s1_cacheable && n_uniq == 1 && !uniq0_aliased) {
            uniq_q8[u] = ggml_cuda_q8_cache_claim(ctx, s1, w_type, q8_bytes, ne10_padded);
        }
        if (uniq_q8[u] == nullptr) {
            n_pool_slots++;
        }
    }

    ggml_cuda_pool_alloc<char> pool_q8(ctx.pool());
    if (n_pool_slots > 0) {
        pool_q8.alloc(size_t(n_pool_slots) * q8_bytes);
    }
    int pool_idx = 0;
    quantize_q8_1_multi_args qm = {};
    for (int u = 0; u < n_uniq; ++u) {
        if (uniq_q8[u] == nullptr) {
            uniq_q8[u] = pool_q8.get() + size_t(pool_idx++) * q8_bytes;
        }
        if (!uniq_hit[u]) {
            const ggml_tensor * s1 = uniq_src1[u];
            const int idx = qm.n_vecs++;
            qm.x[idx]   = static_cast<const float *>(s1->data);
            qm.vy[idx]  = uniq_q8[u];
            qm.s01[idx] = s1->nb[1] / ts1;
        }
    }
    if (qm.n_vecs == 1) {
        quantize_row_q8_1_cuda(qm.x[0], nullptr, qm.vy[0], all_same_type ? w_type : GGML_TYPE_Q8_0,
            ne10, qm.s01[0], 0, 0, ne10_padded, ne11, 1, 1, stream);
    } else if (qm.n_vecs > 1) {
        quantize_row_q8_1_multi_cuda(qm, ne10, ne10_padded, ne11, stream);
    }

    // Invalidate any live q8_cache entry whose source buffer will be overwritten by this launch's outputs.
    for (int k = 0; k < n_mats; ++k) {
        ggml_cuda_q8_cache_invalidate_range(ctx, mms[k]->data, ggml_cuda_tensor_span_bytes(mms[k]));
    }
    if (sigmoid) {
        ggml_cuda_q8_cache_invalidate_range(ctx, sigmoid->data, ggml_cuda_tensor_span_bytes(sigmoid));
    }

    mmvq_multi_args args = {};
    int rows = 0;
    for (int k = 0; k < n_mats; ++k) {
        const ggml_tensor * src0 = mms[k]->src[0];
        const size_t tsk = ggml_type_size(src0->type);
        rows += (int) src0->ne[1];
        args.w[k]            = src0->data;
        args.y[k]            = uniq_q8[mat_to_uniq[k]];
        args.dst[k]          = static_cast<float *>(mms[k]->data);
        args.stride_row_x[k] = src0->nb[1] / tsk;
        args.stride_dst[k]   = mms[k]->nb[1] / sizeof(float);
        args.row_end[k]      = rows;
        args.w_type[k]       = (uint8_t) src0->type;
    }
    if (sigmoid) {
        args.sigmoid_dst = static_cast<float *>(sigmoid->data);
    }

    const int stride_col_y = int(ne10_padded / QK8_1);
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;
    if (!all_same_type) {
        mul_mat_vec_q_multi_mixed_launch_mats(args, n_mats, (int) ne10, stride_col_y, (int) ne11, warp_size, stream);
        return;
    }
    switch (w_type) {
        case GGML_TYPE_Q4_0: mul_mat_vec_q_multi_launch_mats<GGML_TYPE_Q4_0>(args, n_mats, (int) ne10, stride_col_y, (int) ne11, warp_size, stream); break;
        case GGML_TYPE_Q5_0: mul_mat_vec_q_multi_launch_mats<GGML_TYPE_Q5_0>(args, n_mats, (int) ne10, stride_col_y, (int) ne11, warp_size, stream); break;
        case GGML_TYPE_Q8_0: mul_mat_vec_q_multi_launch_mats<GGML_TYPE_Q8_0>(args, n_mats, (int) ne10, stride_col_y, (int) ne11, warp_size, stream); break;
        case GGML_TYPE_Q3_K: mul_mat_vec_q_multi_launch_mats<GGML_TYPE_Q3_K>(args, n_mats, (int) ne10, stride_col_y, (int) ne11, warp_size, stream); break;
        case GGML_TYPE_Q4_K: mul_mat_vec_q_multi_launch_mats<GGML_TYPE_Q4_K>(args, n_mats, (int) ne10, stride_col_y, (int) ne11, warp_size, stream); break;
        case GGML_TYPE_Q5_K: mul_mat_vec_q_multi_launch_mats<GGML_TYPE_Q5_K>(args, n_mats, (int) ne10, stride_col_y, (int) ne11, warp_size, stream); break;
        case GGML_TYPE_Q6_K: mul_mat_vec_q_multi_launch_mats<GGML_TYPE_Q6_K>(args, n_mats, (int) ne10, stride_col_y, (int) ne11, warp_size, stream); break;
        default: GGML_ABORT("unsupported mmvq multi type");
    }
}

bool ggml_cuda_mul_mat_q8_0_mul_in_mma(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0,
        const ggml_tensor * src1, const ggml_tensor * src1_mul, ggml_tensor * dst) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    static const bool multi_q8_mma_en = [] {
        const char * e = std::getenv("GGML_CUDA_MULTI_Q8_MMA");
        return e == nullptr || std::atoi(e) != 0;
    }();
    if (!multi_q8_mma_en || !src0 || !src1 || !src1_mul || !dst) {
        return false;
    }
    const int dev_cc    = ggml_cuda_info().devices[ctx.device].cc;
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;
    if (warp_size != 32 || !ampere_mma_available(dev_cc) ||
            src0->type != GGML_TYPE_Q8_0 || src1->type != GGML_TYPE_F32 ||
            src1_mul->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (src0->buffer && ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        return false;
    }
    const int64_t ne00 = src0->ne[0];
    const int64_t ne01 = src0->ne[1];
    const int64_t ne11 = src1->ne[1];
    const size_t  ts0  = ggml_type_size(GGML_TYPE_Q8_0);
    if (ne11 < 2 || ne11 > 16 || src0->ne[2] != 1 || src0->ne[3] != 1 ||
            src1->ne[0] != ne00 || src1->ne[2] != 1 || src1->ne[3] != 1 ||
            !ggml_are_same_shape(src1, src1_mul) ||
            !ggml_is_contiguous(src1) || !ggml_is_contiguous(src1_mul) || !ggml_is_contiguous(dst) ||
            !ggml_cuda_quantized_layout_aligned(src0) ||
            (ne00 % 256) != 0 || (ne01 % 16) != 0 ||
            ((src0->nb[1] / ts0) % 8) != 0 ||
            (((uintptr_t) src0->data & 15) != 0)) {
        return false;
    }

    cudaStream_t stream = ctx.stream();
    const int64_t ne10_padded = GGML_PAD(ne00, MATRIX_ROW_PADDING);
    const size_t q8_bytes = size_t(ne11 * ne10_padded) * sizeof(block_q8_1) / QK8_1;
    ggml_cuda_pool_alloc<char> pool_q8(ctx.pool(), q8_bytes);

    const int64_t s11 = src1->nb[1] / sizeof(float);
    quantize_row_q8_1_mul_cuda(
        static_cast<const float *>(src1->data), static_cast<const float *>(src1_mul->data),
        pool_q8.get(), GGML_TYPE_Q8_0,
        ne00, s11, 0, 0, ne10_padded, ne11, 1, 1, stream);

    ggml_cuda_q8_cache_invalidate_range(ctx, dst->data, ggml_cuda_tensor_span_bytes(dst));

    mmvq_multi_args args = {};
    args.w[0]            = src0->data;
    args.y[0]            = pool_q8.get();
    args.dst[0]          = static_cast<float *>(dst->data);
    args.stride_row_x[0] = src0->nb[1] / ts0;
    args.stride_dst[0]   = dst->nb[1] / sizeof(float);
    args.row_end[0]      = (int) ne01;
    args.w_type[0]       = (uint8_t) GGML_TYPE_Q8_0;

    const int stride_col_y = int(ne10_padded / QK8_1);
    const dim3 grid((unsigned) (ne01 / 16));
    const dim3 block(32, 8);
    const ggml_cuda_kernel_launch_params p_mma(grid, block, 0, stream);
    if (ne11 > 8) {
        ggml_cuda_kernel_launch(mul_mat_vec_q8_0_multi_mma_t16<1>, p_mma, args, (int) ne00, stride_col_y, (int) ne11);
        return true;
    }
    switch (ne11) {
        case 2: ggml_cuda_kernel_launch(mul_mat_vec_q8_0_multi_mma<1, 2>, p_mma, args, (int) ne00, stride_col_y); return true;
        case 3: ggml_cuda_kernel_launch(mul_mat_vec_q8_0_multi_mma<1, 3>, p_mma, args, (int) ne00, stride_col_y); return true;
        case 4: ggml_cuda_kernel_launch(mul_mat_vec_q8_0_multi_mma<1, 4>, p_mma, args, (int) ne00, stride_col_y); return true;
        case 5: ggml_cuda_kernel_launch(mul_mat_vec_q8_0_multi_mma<1, 5>, p_mma, args, (int) ne00, stride_col_y); return true;
        case 6: ggml_cuda_kernel_launch(mul_mat_vec_q8_0_multi_mma<1, 6>, p_mma, args, (int) ne00, stride_col_y); return true;
        case 7: ggml_cuda_kernel_launch(mul_mat_vec_q8_0_multi_mma<1, 7>, p_mma, args, (int) ne00, stride_col_y); return true;
        case 8: ggml_cuda_kernel_launch(mul_mat_vec_q8_0_multi_mma<1, 8>, p_mma, args, (int) ne00, stride_col_y); return true;
        default: return false;
    }
#else
    GGML_UNUSED_VARS(ctx, src0, src1, src1_mul, dst);
    return false;
#endif
}

void ggml_cuda_op_mul_mat_vec_q(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream) {

    const int64_t ne00 = src0->ne[0];
    const int64_t row_diff = row_high - row_low;

    const int64_t ne10 = src1->ne[0];
    GGML_ASSERT(ne10 % QK8_1 == 0);

    const int64_t ne0 = dst->ne[0];

    int id = ggml_cuda_get_device();

    // the main device has a larger memory buffer to hold the results from all GPUs
    // nrows_dst == nrows of the matrix that the kernel writes into
    const int64_t nrows_dst = id == ctx.device ? ne0 : row_diff;

    const int stride_row_x = ne00 / ggml_blck_size(src0->type);
    const int stride_col_y = src1_padded_row_size / QK8_1;

    ggml_cuda_mmvq_fusion_args_device fusion_local{};
    mul_mat_vec_q_switch_type(
        src0_dd_i, src0->type, src1_ddq_i, nullptr, fusion_local, dst_dd_i, ne00, row_diff, src1_ncols, stride_row_x, stride_col_y, nrows_dst,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, stream);

    GGML_UNUSED_VARS(src1, dst, src1_ddf_i, src1_ncols, src1_padded_row_size);
}

template <ggml_type type>
static void ggml_cuda_moe_cache_mmv_t(
        const void * pool, const char * act_q8,
        const int32_t * ids_dev, const int32_t * act_ids_dev,
        float * dst_dev, int64_t n_in, int64_t n_out, int64_t n_slots,
        int64_t slot_stride_bytes, int64_t n_hits, int64_t act_rows,
        cudaStream_t stream) {
    const int64_t ts0 = ggml_type_size(type);
    const int64_t ne10_padded = GGML_PAD(n_in, MATRIX_ROW_PADDING);
    const int64_t s01 = ggml_row_size(type, n_in) / ts0;
    const int64_t s02 = slot_stride_bytes / ts0;
    const int64_t s11 = ne10_padded / QK8_1;

    const int device = ggml_cuda_get_device();
    const int warp_size = ggml_cuda_info().devices[device].warp_size;
    mul_mat_vec_q_moe_cache_launch<type>(
        pool, act_q8, ids_dev, act_ids_dev, nullptr, nullptr, dst_dev, n_in,
        init_fastdiv_values(act_rows), n_out,
        s01, s02, s11, n_out,
        n_hits, warp_size,
        0.0f, 0.0f, 0.0f, 0.0f, stream);

    GGML_UNUSED(n_slots);
}

ggml_cuda_moe_cache_mmv_path ggml_cuda_moe_cache_mmv(
    const void * pool, ggml_type type0, const char * act_q8,
    const int32_t * ids_dev, const int32_t * act_ids_dev,
    float * dst_dev, int64_t n_in, int64_t n_out, int64_t n_slots,
    int64_t slot_stride_bytes, int64_t n_hits, int64_t act_rows,
    bool force_dedicated, cudaStream_t stream) {

    const int64_t ts0 = ggml_type_size(type0);
    GGML_ASSERT(slot_stride_bytes % ts0 == 0);

    if (!act_ids_dev && !force_dedicated) {
        const int64_t ne10_padded = GGML_PAD(n_in, MATRIX_ROW_PADDING);
        const int64_t s01 = ggml_row_size(type0, n_in) / ts0;
        const int64_t s02 = slot_stride_bytes / ts0;
        const int64_t s11 = ne10_padded / QK8_1;
        const int64_t s12 = act_rows * s11;
        ggml_cuda_mmvq_fusion_args_device fusion_local{};
        mul_mat_vec_q_switch_type(
            pool, type0, act_q8, ids_dev, fusion_local, dst_dev, n_in,
            n_out, 1, s01, s12, n_out,
            n_slots, act_rows, n_hits, s02, s11, n_out,
            1, 1, s02*n_slots, s12, n_out*n_hits, n_hits, stream,
            false);
        return ggml_cuda_moe_cache_mmv_path::generic;
    }

#define MOE_CACHE_MMV_CASE(type_name) \
        case type_name: \
            ggml_cuda_moe_cache_mmv_t<type_name>( \
                pool, act_q8, ids_dev, act_ids_dev, dst_dev, n_in, n_out, \
                n_slots, slot_stride_bytes, n_hits, act_rows, stream); \
            break
    switch (type0) {
        MOE_CACHE_MMV_CASE(GGML_TYPE_Q1_0);
        MOE_CACHE_MMV_CASE(GGML_TYPE_Q2_0);
        MOE_CACHE_MMV_CASE(GGML_TYPE_Q2_0_G128);
        MOE_CACHE_MMV_CASE(GGML_TYPE_Q4_0);
        MOE_CACHE_MMV_CASE(GGML_TYPE_Q4_1);
        MOE_CACHE_MMV_CASE(GGML_TYPE_Q5_0);
        MOE_CACHE_MMV_CASE(GGML_TYPE_Q5_1);
        MOE_CACHE_MMV_CASE(GGML_TYPE_Q8_0);
        MOE_CACHE_MMV_CASE(GGML_TYPE_Q8_0_G128);
        MOE_CACHE_MMV_CASE(GGML_TYPE_MXFP4);
        MOE_CACHE_MMV_CASE(GGML_TYPE_NVFP4);
        MOE_CACHE_MMV_CASE(GGML_TYPE_Q2_K);
        MOE_CACHE_MMV_CASE(GGML_TYPE_Q3_K);
        MOE_CACHE_MMV_CASE(GGML_TYPE_Q4_K);
        MOE_CACHE_MMV_CASE(GGML_TYPE_Q5_K);
        MOE_CACHE_MMV_CASE(GGML_TYPE_Q6_K);
        MOE_CACHE_MMV_CASE(GGML_TYPE_IQ2_XXS);
        MOE_CACHE_MMV_CASE(GGML_TYPE_IQ2_XS);
        MOE_CACHE_MMV_CASE(GGML_TYPE_IQ2_S);
        MOE_CACHE_MMV_CASE(GGML_TYPE_IQ3_XXS);
        MOE_CACHE_MMV_CASE(GGML_TYPE_IQ3_S);
        MOE_CACHE_MMV_CASE(GGML_TYPE_IQ1_S);
        MOE_CACHE_MMV_CASE(GGML_TYPE_IQ1_M);
        MOE_CACHE_MMV_CASE(GGML_TYPE_IQ4_NL);
        MOE_CACHE_MMV_CASE(GGML_TYPE_IQ4_XS);
        default:
            GGML_ABORT("unsupported MoE cache type");
    }
#undef MOE_CACHE_MMV_CASE
    return ggml_cuda_moe_cache_mmv_path::dedicated;
}

template <ggml_type type>
static void ggml_cuda_moe_cache_mmv_fused_t(
        const void * up_pool, const void * gate_pool, const char * act_q8,
        const int32_t * up_ids_dev, const int32_t * gate_ids_dev,
        const int32_t * act_ids_dev, float * dst_dev,
        int64_t n_in, int64_t n_out, int64_t slot_stride_bytes,
        int64_t n_hits, int64_t act_rows, float up_min, float up_max,
        float gate_min, float gate_max, cudaStream_t stream) {
    const int64_t ts0 = ggml_type_size(type);
    const int64_t ne10_padded = GGML_PAD(n_in, MATRIX_ROW_PADDING);
    const int64_t s01 = ggml_row_size(type, n_in) / ts0;
    const int64_t s02 = slot_stride_bytes / ts0;
    const int64_t s11 = ne10_padded / QK8_1;

    const int device = ggml_cuda_get_device();
    const int warp_size = ggml_cuda_info().devices[device].warp_size;
    const float inf = std::numeric_limits<float>::infinity();
    if (up_min == -inf && up_max == inf &&
        gate_min == -inf && gate_max == inf) {
        mul_mat_vec_q_moe_cache_launch<type, true, false>(
            up_pool, act_q8, up_ids_dev, act_ids_dev,
            gate_pool, gate_ids_dev, dst_dev, n_in,
            init_fastdiv_values(act_rows), n_out,
            s01, s02, s11, n_out,
            n_hits, warp_size,
            up_min, up_max, gate_min, gate_max, stream);
    } else {
        mul_mat_vec_q_moe_cache_launch<type, true, true>(
            up_pool, act_q8, up_ids_dev, act_ids_dev,
            gate_pool, gate_ids_dev, dst_dev, n_in,
            init_fastdiv_values(act_rows), n_out,
            s01, s02, s11, n_out,
            n_hits, warp_size,
            up_min, up_max, gate_min, gate_max, stream);
    }
}

void ggml_cuda_moe_cache_mmv_fused(
        const void * up_pool, const void * gate_pool, ggml_type type0,
        const char * act_q8, const int32_t * up_ids_dev,
        const int32_t * gate_ids_dev, const int32_t * act_ids_dev,
        float * dst_dev, int64_t n_in, int64_t n_out,
        int64_t slot_stride_bytes, int64_t n_hits, int64_t act_rows,
        float up_min, float up_max, float gate_min, float gate_max,
        cudaStream_t stream) {
    const int64_t ts0 = ggml_type_size(type0);
    GGML_ASSERT(slot_stride_bytes % ts0 == 0);

#define MOE_CACHE_MMV_FUSED_CASE(type_name) \
        case type_name: \
            ggml_cuda_moe_cache_mmv_fused_t<type_name>( \
                up_pool, gate_pool, act_q8, up_ids_dev, gate_ids_dev, \
                act_ids_dev, dst_dev, n_in, n_out, slot_stride_bytes, \
                n_hits, act_rows, up_min, up_max, gate_min, gate_max, \
                stream); \
            break
    switch (type0) {
        MOE_CACHE_MMV_FUSED_CASE(GGML_TYPE_Q1_0);
        MOE_CACHE_MMV_FUSED_CASE(GGML_TYPE_Q2_0);
        MOE_CACHE_MMV_FUSED_CASE(GGML_TYPE_Q2_0_G128);
        MOE_CACHE_MMV_FUSED_CASE(GGML_TYPE_Q4_0);
        MOE_CACHE_MMV_FUSED_CASE(GGML_TYPE_Q4_1);
        MOE_CACHE_MMV_FUSED_CASE(GGML_TYPE_Q5_0);
        MOE_CACHE_MMV_FUSED_CASE(GGML_TYPE_Q5_1);
        MOE_CACHE_MMV_FUSED_CASE(GGML_TYPE_Q8_0);
        MOE_CACHE_MMV_FUSED_CASE(GGML_TYPE_Q8_0_G128);
        MOE_CACHE_MMV_FUSED_CASE(GGML_TYPE_MXFP4);
        MOE_CACHE_MMV_FUSED_CASE(GGML_TYPE_Q2_K);
        MOE_CACHE_MMV_FUSED_CASE(GGML_TYPE_Q3_K);
        MOE_CACHE_MMV_FUSED_CASE(GGML_TYPE_Q4_K);
        MOE_CACHE_MMV_FUSED_CASE(GGML_TYPE_Q5_K);
        MOE_CACHE_MMV_FUSED_CASE(GGML_TYPE_Q6_K);
        MOE_CACHE_MMV_FUSED_CASE(GGML_TYPE_IQ2_XXS);
        MOE_CACHE_MMV_FUSED_CASE(GGML_TYPE_IQ2_XS);
        MOE_CACHE_MMV_FUSED_CASE(GGML_TYPE_IQ2_S);
        MOE_CACHE_MMV_FUSED_CASE(GGML_TYPE_IQ3_XXS);
        MOE_CACHE_MMV_FUSED_CASE(GGML_TYPE_IQ3_S);
        MOE_CACHE_MMV_FUSED_CASE(GGML_TYPE_IQ1_S);
        MOE_CACHE_MMV_FUSED_CASE(GGML_TYPE_IQ1_M);
        MOE_CACHE_MMV_FUSED_CASE(GGML_TYPE_IQ4_NL);
        MOE_CACHE_MMV_FUSED_CASE(GGML_TYPE_IQ4_XS);
        default:
            GGML_ABORT("unsupported fused MoE cache type");
    }
#undef MOE_CACHE_MMV_FUSED_CASE
}
