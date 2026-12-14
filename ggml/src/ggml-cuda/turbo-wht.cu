#include "turbo-wht.cuh"
#include "turbo-wht-signs.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include "unary.cuh"
#endif

// One block per 128-element group. 128 threads per block.
template <bool gated>
static __global__ void k_turbo_wht(
        const float * src, float * dst, const int64_t n_elements, const int direction,
        const float * mu = nullptr, const float * gate = nullptr, int64_t cols = 0,
        size_t head_stride = 0, size_t token_stride = 0) {

    const int64_t group = blockIdx.x;
    const int64_t offset = group * 128;
    if (offset >= n_elements) return;

    const float * s_first  = (direction == 0) ? d_turbo_wht_signs1 : d_turbo_wht_signs2;
    const float * s_second = (direction == 0) ? d_turbo_wht_signs2 : d_turbo_wht_signs1;

    __shared__ float buf[128];

    // Load and apply first signs
    if (threadIdx.x < 128) {
        buf[threadIdx.x] = src[offset + threadIdx.x] * s_first[threadIdx.x];
    }
    __syncthreads();

    // Parallel FWHT butterfly: 64 threads, 7 passes
    for (int h = 1; h < 128; h *= 2) {
        if (threadIdx.x < 64) {
            int j = (threadIdx.x / h) * (2 * h) + (threadIdx.x % h);
            float a = buf[j], b = buf[j + h];
            buf[j] = a + b; buf[j + h] = a - b;
        }
        __syncthreads();
    }

    // Normalize and apply second signs, write output
    constexpr float inv_sqrt_128 = 0.08838834764831845f; // 1/sqrt(128)
    float value = buf[threadIdx.x] * inv_sqrt_128 * s_second[threadIdx.x];
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if constexpr (gated) {
        const int64_t col = offset % cols + threadIdx.x;
        const float g = gate[(offset / cols)*token_stride + (col / 256)*head_stride + col % 256];
        // Round the WHT output before adding the mean, as in the standalone ops.
        value = __fadd_rn(value, mu[col]);
        value *= ggml_cuda_op_sigmoid_single(g);
    }
#endif
    dst[offset + threadIdx.x] = value;
}

void ggml_cuda_op_turbo_wht(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);

    const float * src_d = (const float *)src0->data;
    float * dst_d = (float *)dst->data;
    cudaStream_t stream = ctx.stream();

    int direction;
    memcpy(&direction, dst->op_params, sizeof(int));

    const int64_t n_elements = ggml_nelements(src0);
    const int64_t n_groups = n_elements / 128;

    k_turbo_wht<false><<<(int)n_groups, 128, 0, stream>>>(src_d, dst_d, n_elements, direction);
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
void ggml_cuda_op_turbo_wht_gate(ggml_backend_cuda_context & ctx, const ggml_tensor * x,
                                 const ggml_tensor * mu, const ggml_tensor * gate, ggml_tensor * dst) {
    const int64_t n = ggml_nelements(x);
    k_turbo_wht<true><<<n / 128, 128, 0, ctx.stream()>>>(
        (const float *) x->data, (float *) dst->data, n, 1, (const float *) mu->data, (const float *) gate->data,
        x->ne[0], gate->nb[1] / sizeof(float), gate->nb[2] / sizeof(float));
}
#endif
