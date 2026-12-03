#include "scale.cuh"
#include "convert.cuh"

#define MAX_GRIDDIM_X 0x7FFFFFFF

// Fast dense path with 64-bit indexing (no 2^32 element limit).
template <typename T>
static __global__ void scale_f32_dense(const T * x, T * dst, const float scale, const float bias, const int64_t k) {
    ggml_cuda_pdl_lc();
    const int64_t tid = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = int64_t(gridDim.x) * blockDim.x;

    ggml_cuda_pdl_sync();
    for (int64_t i = tid; i < k; i += stride) {
        dst[i] = ggml_cuda_cast<T>(scale * ggml_cuda_cast<float>(x[i]) + bias);
    }
}

// Strided path for non-contiguous row views with 64-bit element strides and grid-stride loop.
template <typename T>
static __global__ void scale_f32_strided(const T * x, T * dst, const float scale, const float bias, const int64_t k,
                                         const int64_t ne0, const int64_t ne1, const int64_t ne2,
                                         const int64_t s01, const int64_t s02, const int64_t s03,
                                         const int64_t s1,  const int64_t s2,  const int64_t s3) {
    ggml_cuda_pdl_lc();
    const int64_t tid = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = int64_t(gridDim.x) * blockDim.x;

    ggml_cuda_pdl_sync();
    for (int64_t i = tid; i < k; i += stride) {
        const int64_t i0 = i % ne0;
        const int64_t t1 = i / ne0;
        const int64_t i1 = t1 % ne1;
        const int64_t t2 = t1 / ne1;
        const int64_t i2 = t2 % ne2;
        const int64_t i3 = t2 / ne2;

        const int64_t i_src = i0 + i1 * s01 + i2 * s02 + i3 * s03;
        const int64_t i_dst = i0 + i1 * s1  + i2 * s2  + i3 * s3;

        dst[i_dst] = ggml_cuda_cast<T>(scale * ggml_cuda_cast<float>(x[i_src]) + bias);
    }
}

template <typename T>
static void scale_f32_cuda(const T * x, T * dst, const float scale, const float bias, const ggml_tensor * src0, const ggml_tensor * t, cudaStream_t stream) {
    const int64_t k = ggml_nelements(src0);
    if (k == 0) {
        return;
    }
    const int64_t num_blocks = (k + CUDA_SCALE_BLOCK_SIZE - 1) / CUDA_SCALE_BLOCK_SIZE;
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(MIN(MAX_GRIDDIM_X, num_blocks), CUDA_SCALE_BLOCK_SIZE, 0, stream);

    if (ggml_is_contiguous(src0) && ggml_is_contiguous(t)) {
        ggml_cuda_kernel_launch(scale_f32_dense<T>, launch_params, x, dst, scale, bias, k);
        return;
    }

    const int64_t ts = (int64_t) sizeof(T);
    ggml_cuda_kernel_launch(scale_f32_strided<T>, launch_params, x, dst, scale, bias, k,
        src0->ne[0], src0->ne[1], src0->ne[2],
        (int64_t) src0->nb[1] / ts, (int64_t) src0->nb[2] / ts, (int64_t) src0->nb[3] / ts,
        (int64_t) t->nb[1]    / ts, (int64_t) t->nb[2]    / ts, (int64_t) t->nb[3]    / ts);
}

void ggml_cuda_op_scale(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_BF16);
    GGML_ASSERT(dst->type == src0->type);
    GGML_ASSERT(ggml_is_contiguous_rows(src0) && ggml_is_contiguous_rows(dst));

    float scale;
    float bias;
    memcpy(&scale, (float *) dst->op_params + 0, sizeof(float));
    memcpy(&bias,  (float *) dst->op_params + 1, sizeof(float));

    if (src0->type == GGML_TYPE_BF16) {
        scale_f32_cuda((const nv_bfloat16 *) src0->data, (nv_bfloat16 *) dst->data, scale, bias, src0, dst, stream);
    } else {
        scale_f32_cuda((const float *) src0->data, (float *) dst->data, scale, bias, src0, dst, stream);
    }
}
