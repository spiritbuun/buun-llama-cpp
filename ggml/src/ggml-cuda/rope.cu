#include "convert.cuh"
#include "ggml-cuda/common.cuh"
#include "ggml.h"
#include "rope.cuh"

struct rope_corr_dims {
    float v[2];
};


struct mrope_sections {
    int v[4];
};

static __device__ float rope_yarn_ramp(const float low, const float high, const int i0) {
    const float y = (i0 / 2 - low) / max(0.001f, high - low);
    return 1.0f - min(1.0f, max(0.0f, y));
}

// YaRN algorithm based on LlamaYaRNScaledRotaryEmbedding.py from https://github.com/jquesnelle/yarn
// MIT licensed. Copyright (c) 2023 Jeffrey Quesnelle and Bowen Peng.
template<bool forward>
static __device__ void rope_yarn(
        const float theta_extrap, const float freq_scale, const rope_corr_dims corr_dims, const int64_t i0, const float ext_factor,
        float mscale, float & cos_theta, float & sin_theta) {
    // Get n-d rotational scaling corrected for extrapolation
    float theta_interp = freq_scale * theta_extrap;
    float theta = theta_interp;
    if (ext_factor != 0.0f) {
        float ramp_mix = rope_yarn_ramp(corr_dims.v[0], corr_dims.v[1], i0) * ext_factor;
        theta = theta_interp * (1 - ramp_mix) + theta_extrap * ramp_mix;

        // Get n-d magnitude scaling corrected for interpolation
        mscale *= 1.0f + 0.1f * logf(1.0f / freq_scale);
    }
    cos_theta = cosf(theta) * mscale;
    sin_theta = sinf(theta) * mscale;
    if (!forward) {
        sin_theta *= -1.0f;
    }
}

template <bool forward, bool has_ff, typename T, typename D>
static __global__ void rope_norm(const T *            x,
                                 D *                  dst,
                                 const int            ne00,
                                 const int            ne01,
                                 const int            ne02,
                                 const int            s01,
                                 const int            s02,
                                 const int            s03,
                                 const int            s1,
                                 const int            s2,
                                 const int            s3,
                                 const int            n_dims,
                                 const int            n_offs,
                                 const int32_t *      pos,
                                 const float          freq_scale,
                                 const float          ext_factor,
                                 const float          attn_factor,
                                 const rope_corr_dims corr_dims,
                                 const float          theta_scale,
                                 const float *        freq_factors,
                                 const int64_t *      row_indices,
                                 const int            set_rows_stride,
                                 const bool           inplace) {
    const int i0 = 2*(blockDim.y*blockIdx.y + threadIdx.y);

    if (i0 >= ne00) {
        return;
    }

    const int row_dst = blockDim.x*blockIdx.x + threadIdx.x;

    const uint32_t i3 = row_dst / (ne01 * ne02);
    const uint32_t i2 = (row_dst - i3 * ne01 * ne02) / ne01;
    const uint32_t i1 = row_dst - i3 * ne01 * ne02 - i2 * ne01;

    int       idst = i0 + i1 * s1  + i2 * s2  + i3 * s3;
    const int ix   = i0 + i1 * s01 + i2 * s02 + i3 * s03;
    // Fusion optimization: ROPE + VIEW + SET_ROWS.
    // The rope output is viewed as a 1D tensor and offset based on a row index in row_indices.
    if (set_rows_stride != 0) {
        const int64_t ridx = row_indices[i2];
        if (ridx < 0) {
            return;
        }
        idst = i1 * s1 + i0;
        idst += ridx * set_rows_stride;
    }

    const auto & store_coaelsced = [&](float x0, float x1) {
        if constexpr (std::is_same_v<float, D>) {
            float2 v = make_float2(x0, x1);
            ggml_cuda_memcpy_1<8>(dst + idst, &v);
        } else if constexpr (std::is_same_v<half, D>) {
            half2 v = make_half2(x0, x1);
            ggml_cuda_memcpy_1<4>(dst + idst, &v);
        }
    };
    if (i0 < n_offs || i0 >= n_offs + n_dims) {
        if (inplace) {
            return;
        }
        store_coaelsced(x[ix + 0], x[ix + 1]);
        return;
    }

    const int iw = i0 - n_offs; // relative idx

    const float theta_base = pos[i2]*powf(theta_scale, iw/2.0f);

    const float freq_factor = has_ff ? freq_factors[iw/2] : 1.0f;

    float cos_theta;
    float sin_theta;

    rope_yarn<forward>(theta_base/freq_factor, freq_scale, corr_dims, iw, ext_factor, attn_factor, cos_theta, sin_theta);

    const float x0 = x[ix + 0];
    const float x1 = x[ix + 1];

    store_coaelsced(x0 * cos_theta - x1 * sin_theta, x0 * sin_theta + x1 * cos_theta);
}

template <bool forward, bool has_ff, typename T, typename D>
static __global__ void rope_neox(const T *            x,
                                 D *                  dst,
                                 const int            ne00,
                                 const int            ne01,
                                 const int            ne02,
                                 const int            s01,
                                 const int            s02,
                                 const int            s03,
                                 const int            s1,
                                 const int            s2,
                                 const int            s3,
                                 const int            n_dims,
                                 const int            n_offs,
                                 const int32_t *      pos,
                                 const float          freq_scale,
                                 const float          ext_factor,
                                 const float          attn_factor,
                                 const rope_corr_dims corr_dims,
                                 const float          theta_scale,
                                 const float *        freq_factors,
                                 const int64_t *      row_indices,
                                 const int            set_rows_stride,
                                 const bool           inplace) {
    ggml_cuda_pdl_lc();
    const int i0 = 2*(blockDim.y*blockIdx.y + threadIdx.y);

    if (i0 >= ne00) {
        return;
    }

    const int row_dst = blockDim.x*blockIdx.x + threadIdx.x;

    const uint32_t i3 = row_dst / (ne01 * ne02);
    const uint32_t i2 = (row_dst - i3 * ne01 * ne02) / ne01;
    const uint32_t i1 = row_dst - i3 * ne01 * ne02 - i2 * ne01;

    int       idst = i0 / 2 + i1 * s1  + i2 * s2  + i3 * s3;
    const int ix   = i0 / 2 + i1 * s01 + i2 * s02 + i3 * s03;
    ggml_cuda_pdl_sync();

    // Fusion optimization: ROPE + VIEW + SET_ROWS.
    // The rope output is viewed as a 1D tensor and offset based on a row index in row_indices.
    if (set_rows_stride != 0) {
        const int64_t ridx = row_indices[i2];
        if (ridx < 0) {
            return;
        }
        idst = i1 * s1 + i0 / 2;
        idst += ridx * set_rows_stride;
    }

    if (i0 < n_offs || i0 >= n_offs + n_dims) {
        if (inplace) {
            return;
        }
        dst[idst + i0 / 2 + 0] = ggml_cuda_cast<D>(x[ix + i0 / 2 + 0]);
        dst[idst + i0 / 2 + 1] = ggml_cuda_cast<D>(x[ix + i0 / 2 + 1]);

        return;
    }

    const int iw = i0 - n_offs; // relative idx

    const float theta_base = pos[i2]*powf(theta_scale, iw/2.0f);

    const float freq_factor = has_ff ? freq_factors[iw/2] : 1.0f;

    float cos_theta;
    float sin_theta;

    rope_yarn<forward>(theta_base/freq_factor, freq_scale, corr_dims, iw, ext_factor, attn_factor, cos_theta, sin_theta);

    // idst/ix point at channel i0/2; the first channel of the rotated pair is n_offs + iw/2 = i0/2 + n_offs/2
    const float x0 = x[ix + n_offs/2 + 0];
    const float x1 = x[ix + n_offs/2 + n_dims/2];

    dst[idst + n_offs/2 + 0]          = ggml_cuda_cast<D>(x0 * cos_theta - x1 * sin_theta);
    dst[idst + n_offs/2 + n_dims / 2] = ggml_cuda_cast<D>(x0 * sin_theta + x1 * cos_theta);
}

template <bool forward, bool has_ff, typename T, typename D>
static __global__ void rope_multi(const T *            x,
                                  D *                  dst,
                                  const int            ne00,
                                  const int            ne01,
                                  const int            ne02,
                                  const int            s01,
                                  const int            s02,
                                  const int            s03,
                                  const int            s1,
                                  const int            s2,
                                  const int            s3,
                                  const int            n_dims,
                                  const int            n_offs,
                                  const int32_t *      pos,
                                  const float          freq_scale,
                                  const float          ext_factor,
                                  const float          attn_factor,
                                  const rope_corr_dims corr_dims,
                                  const float          theta_scale,
                                  const float *        freq_factors,
                                  const mrope_sections sections,
                                  const bool           is_imrope,
                                  const int64_t *      row_indices,
                                  const int            set_rows_stride,
                                  const bool           inplace) {
    const int i0 = 2 * (blockDim.y * blockIdx.y + threadIdx.y);

    if (i0 >= ne00) {
        return;
    }

    const int row_dst = blockDim.x*blockIdx.x + threadIdx.x;

    const uint32_t i3 = row_dst / (ne01 * ne02);
    const uint32_t i2 = (row_dst - i3 * ne01 * ne02) / ne01;
    const uint32_t i1 = row_dst - i3 * ne01 * ne02 - i2 * ne01;

    int       idst = i0 / 2 + i1 * s1  + i2 * s2  + i3 * s3;
    const int ix   = i0 / 2 + i1 * s01 + i2 * s02 + i3 * s03;

    ggml_cuda_pdl_sync();
    // Fusion optimization: ROPE + VIEW + SET_ROWS (same contract as rope_neox).
    if (set_rows_stride != 0) {
        const int64_t ridx = row_indices[i2];
        if (ridx < 0) {
            return;
        }
        idst = i1 * s1 + i0 / 2;
        idst += ridx * set_rows_stride;
    }
    if (i0 < n_offs || i0 >= n_offs + n_dims) {
        if (inplace) {
            return;
        }
        dst[idst + i0/2 + 0] = ggml_cuda_cast<D>(x[ix + i0/2 + 0]);
        dst[idst + i0/2 + 1] = ggml_cuda_cast<D>(x[ix + i0/2 + 1]);

        return;
    }

    const int iw = i0 - n_offs; // relative idx

    const int sect_dims = sections.v[0] + sections.v[1] + sections.v[2] + sections.v[3];
    const int sec_w = sections.v[1] + sections.v[0];
    const int sector = (iw / 2) % sect_dims;

    float theta_base = 0.0;
    if (is_imrope) {
        if (sector % 3 == 1 && sector < 3 * sections.v[1]) {         // h
            theta_base = pos[i2 + ne02 * 1] * powf(theta_scale, iw / 2.0f);
        } else if (sector % 3 == 2 && sector < 3 * sections.v[2]) {  // w
            theta_base = pos[i2 + ne02 * 2] * powf(theta_scale, iw / 2.0f);
        } else if (sector % 3 == 0 && sector < 3 * sections.v[0]) {  // t
            theta_base = pos[i2] * powf(theta_scale, iw / 2.0f);
        } else {
            theta_base = pos[i2 + ne02 * 3] * powf(theta_scale, iw / 2.0f);
        }
    } else {
        if (sector < sections.v[0]) {
            theta_base = pos[i2] * powf(theta_scale, iw / 2.0f);
        } else if (sector >= sections.v[0] && sector < sec_w) {
            theta_base = pos[i2 + ne02 * 1] * powf(theta_scale, iw / 2.0f);
        } else if (sector >= sec_w && sector < sec_w + sections.v[2]) {
            theta_base = pos[i2 + ne02 * 2] * powf(theta_scale, iw / 2.0f);
        } else if (sector >= sec_w + sections.v[2]) {
            theta_base = pos[i2 + ne02 * 3] * powf(theta_scale, iw / 2.0f);
        }
    }

    const float freq_factor = has_ff ? freq_factors[iw/2] : 1.0f;

    float cos_theta;
    float sin_theta;

    rope_yarn<forward>(theta_base/freq_factor, freq_scale, corr_dims, iw, ext_factor, attn_factor, cos_theta, sin_theta);

    // idst/ix point at channel i0/2; the first channel of the rotated pair is n_offs + iw/2 = i0/2 + n_offs/2
    const float x0 = x[ix + n_offs/2 + 0];
    const float x1 = x[ix + n_offs/2 + n_dims/2];

    dst[idst + n_offs/2 + 0]        = ggml_cuda_cast<D>(x0*cos_theta - x1*sin_theta);
    dst[idst + n_offs/2 + n_dims/2] = ggml_cuda_cast<D>(x0*sin_theta + x1*cos_theta);
}

template <bool forward, bool has_ff, typename T>
static __global__ void rope_vision(const T *            x,
                                   T *                  dst,
                                   const int            ne00,
                                   const int            ne01,
                                   const int            ne02,
                                   const int            s01,
                                   const int            s02,
                                   const int            s03,
                                   const int            s1,
                                   const int            s2,
                                   const int            s3,
                                   const int            n_dims,
                                   const int32_t *      pos,
                                   const float          freq_scale,
                                   const float          ext_factor,
                                   const float          attn_factor,
                                   const rope_corr_dims corr_dims,
                                   const float          theta_scale,
                                   const float *        freq_factors,
                                   const mrope_sections sections) {
    const int i0 = 2*(blockDim.y*blockIdx.y + threadIdx.y);

    if (i0 >= ne00) {
        return;
    }

    const int row_dst = blockDim.x*blockIdx.x + threadIdx.x;

    const uint32_t i3 = row_dst / (ne01 * ne02);
    const uint32_t i2 = (row_dst - i3 * ne01 * ne02) / ne01;
    const uint32_t i1 = row_dst - i3 * ne01 * ne02 - i2 * ne01;

    int       idst = i0 / 2 + i1 * s1  + i2 * s2  + i3 * s3;
    const int ix   = i0 / 2 + i1 * s01 + i2 * s02 + i3 * s03;

    ggml_cuda_pdl_sync();
    const int sect_dims = sections.v[0] + sections.v[1];
    const int sec_w     = sections.v[1] + sections.v[0];
    const int sector    = (i0 / 2) % sect_dims;

    float theta_base = 0.0;
    if (sector < sections.v[0]) {
        const int p = sector;
        theta_base  = pos[i2] * powf(theta_scale, p);
    } else if (sector >= sections.v[0] && sector < sec_w) {
        const int p = sector - sections.v[0];
        theta_base  = pos[i2 + ne02] * powf(theta_scale, p);
    }

    const float freq_factor = has_ff ? freq_factors[i0/2] : 1.0f;

    float cos_theta;
    float sin_theta;

    rope_yarn<forward>(theta_base/freq_factor, freq_scale, corr_dims, i0, ext_factor, attn_factor, cos_theta, sin_theta);

    const float x0 = x[ix + 0];
    const float x1 = x[ix + n_dims];

    dst[idst + 0]      = x0*cos_theta - x1*sin_theta;
    dst[idst + n_dims] = x0*sin_theta + x1*cos_theta;
}

template <bool forward, typename T, typename D>
static void rope_norm_cuda(const T *            x,
                           D *                  dst,
                           const int            ne00,
                           const int            ne01,
                           const int            ne02,
                           const int            s01,
                           const int            s02,
                           const int            s03,
                           const int            s1,
                           const int            s2,
                           const int            s3,
                           const int            n_dims,
                           const int            n_offs,
                           const int            nr,
                           const int32_t *      pos,
                           const float          freq_scale,
                           const float          freq_base,
                           const float          ext_factor,
                           const float          attn_factor,
                           const rope_corr_dims corr_dims,
                           const float *        freq_factors,
                           const int64_t *      row_indices,
                           const int            set_rows_stride,
                           const bool           inplace,
                           cudaStream_t         stream) {
    GGML_ASSERT(ne00 % 2 == 0);
    const dim3 block_dims(1, CUDA_ROPE_BLOCK_SIZE, 1);
    const int  n_blocks_x = (ne00 + 2 * CUDA_ROPE_BLOCK_SIZE - 1) / (2 * CUDA_ROPE_BLOCK_SIZE);
    const dim3 block_nums(nr, n_blocks_x, 1);

    const float theta_scale = powf(freq_base, -2.0f / n_dims);

    if (freq_factors == nullptr) {
        rope_norm<forward, false><<<block_nums, block_dims, 0, stream>>>(
            x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims, n_offs, pos, freq_scale, ext_factor,
            attn_factor, corr_dims, theta_scale, freq_factors, row_indices, set_rows_stride, inplace);
    } else {
        rope_norm<forward, true><<<block_nums, block_dims, 0, stream>>>(
            x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims, n_offs, pos, freq_scale, ext_factor,
            attn_factor, corr_dims, theta_scale, freq_factors, row_indices, set_rows_stride, inplace);
    }
}

template <bool forward, typename T, typename D>
static void rope_neox_cuda(const T *            x,
                           D *                  dst,
                           const int            ne00,
                           const int            ne01,
                           const int            ne02,
                           const int            s01,
                           const int            s02,
                           const int            s03,
                           const int            s1,
                           const int            s2,
                           const int            s3,
                           const int            n_dims,
                           const int            n_offs,
                           const int            nr,
                           const int32_t *      pos,
                           const float          freq_scale,
                           const float          freq_base,
                           const float          ext_factor,
                           const float          attn_factor,
                           const rope_corr_dims corr_dims,
                           const float *        freq_factors,
                           const int64_t *      row_indices,
                           const int            set_rows_stride,
                           const bool           inplace,
                           cudaStream_t         stream) {
    GGML_ASSERT(ne00 % 2 == 0);
    const dim3 block_dims(1, CUDA_ROPE_BLOCK_SIZE, 1);
    const int  n_blocks_x = (ne00 + 2 * CUDA_ROPE_BLOCK_SIZE - 1) / (2 * CUDA_ROPE_BLOCK_SIZE);
    const dim3 block_nums(nr, n_blocks_x, 1);

    const float theta_scale = powf(freq_base, -2.0f / n_dims);
    const ggml_cuda_kernel_launch_params launch_params = {block_nums, block_dims, 0, stream};

    if (freq_factors == nullptr) {
        ggml_cuda_kernel_launch(rope_neox<forward, false, T, D>, launch_params,
            x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims, n_offs, pos, freq_scale, ext_factor,
            attn_factor, corr_dims, theta_scale, freq_factors, row_indices, set_rows_stride, inplace);
    } else {
        ggml_cuda_kernel_launch(rope_neox<forward, true, T, D>, launch_params,
            x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims, n_offs, pos, freq_scale, ext_factor,
            attn_factor, corr_dims, theta_scale, freq_factors, row_indices, set_rows_stride, inplace);
    }
}

template <bool forward, typename T, typename D>
static void rope_multi_cuda(const T *            x,
                            D *                  dst,
                            const int            ne00,
                            const int            ne01,
                            const int            ne02,
                            const int            s01,
                            const int            s02,
                            const int            s03,
                            const int            s1,
                            const int            s2,
                            const int            s3,
                            const int            n_dims,
                            const int            n_offs,
                            const int            nr,
                            const int32_t *      pos,
                            const float          freq_scale,
                            const float          freq_base,
                            const float          ext_factor,
                            const float          attn_factor,
                            const rope_corr_dims corr_dims,
                            const float *        freq_factors,
                            const mrope_sections sections,
                            const bool           is_imrope,
                            const int64_t *      row_indices,
                            const int            set_rows_stride,
                            const bool           inplace,
                            cudaStream_t         stream) {
    GGML_ASSERT(ne00 % 2 == 0);
    const dim3 block_dims(1, CUDA_ROPE_BLOCK_SIZE, 1);
    const int  n_blocks_x = (ne00 + 2 * CUDA_ROPE_BLOCK_SIZE - 1) / (2 * CUDA_ROPE_BLOCK_SIZE);
    const dim3 block_nums(nr, n_blocks_x, 1);

    const float theta_scale = powf(freq_base, -2.0f / n_dims);

    if (freq_factors == nullptr) {
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);
        ggml_cuda_kernel_launch(rope_multi<forward, false, T, D>, launch_params,
            x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims, n_offs, pos, freq_scale, ext_factor,
            attn_factor, corr_dims, theta_scale, freq_factors, sections, is_imrope, row_indices, set_rows_stride, inplace);
    } else {
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);
        ggml_cuda_kernel_launch(rope_multi<forward, true, T, D>, launch_params,
            x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims, n_offs, pos, freq_scale, ext_factor,
            attn_factor, corr_dims, theta_scale, freq_factors, sections, is_imrope, row_indices, set_rows_stride, inplace);
    }
}

template <bool forward, typename T>
static void rope_vision_cuda(const T *            x,
                             T *                  dst,
                             const int            ne00,
                             const int            ne01,
                             const int            ne02,
                             const int            s01,
                             const int            s02,
                             const int            s03,
                             const int            s1,
                             const int            s2,
                             const int            s3,
                             const int            n_dims,
                             const int            nr,
                             const int32_t *      pos,
                             const float          freq_scale,
                             const float          freq_base,
                             const float          ext_factor,
                             const float          attn_factor,
                             const rope_corr_dims corr_dims,
                             const float *        freq_factors,
                             const mrope_sections sections,
                             cudaStream_t         stream) {
    GGML_ASSERT(ne00 % 2 == 0);
    const dim3 block_dims(1, CUDA_ROPE_BLOCK_SIZE, 1);
    const int  n_blocks_x = (ne00 + 2 * CUDA_ROPE_BLOCK_SIZE - 1) / (2 * CUDA_ROPE_BLOCK_SIZE);
    const dim3 block_nums(nr, n_blocks_x, 1);
    // break down (head_dim, heads, seq) into (CUDA_ROPE_BLOCK_SIZE, x, heads * seq)
    // where x ~= ceil(head_dim / CUDA_ROPE_BLOCK_SIZE);

    const float theta_scale = powf(freq_base, -2.0f/n_dims);

    if (freq_factors == nullptr) {
        rope_vision<forward, false, T><<<block_nums, block_dims, 0, stream>>>(
            x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims, pos, freq_scale, ext_factor,
            attn_factor, corr_dims, theta_scale, freq_factors, sections);
    } else {
        rope_vision<forward, true, T><<<block_nums, block_dims, 0, stream>>>(
            x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims, pos, freq_scale, ext_factor,
            attn_factor, corr_dims, theta_scale, freq_factors, sections);
    }
}

template <bool forward>
void ggml_cuda_op_rope_impl(ggml_backend_cuda_context & ctx,
                            ggml_tensor *               dst,
                            const ggml_tensor *         set_rows = nullptr) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * src2 = dst->src[2];

    const float * src0_d = (const float *)src0->data;
    const float * src1_d = (const float *)src1->data;

    void *          dst_d           = dst->data;
    const int64_t * row_indices     = nullptr;
    ggml_type       dst_type        = dst->type;
    int             set_rows_stride = 0;

    if (set_rows != nullptr) {
        GGML_ASSERT(forward);
        dst_d           = set_rows->data;
        row_indices     = (const int64_t *) set_rows->src[1]->data;
        dst_type        = set_rows->type;
        set_rows_stride = set_rows->nb[1] / ggml_type_size(set_rows->type);
    }
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16);
    GGML_ASSERT( dst->type == GGML_TYPE_F32 ||  dst->type == GGML_TYPE_F16);
    // When not fused, src0 and dst types must match
    // When fused (ROPE+VIEW+SET_ROWS), src0 may be F32 and dst may be F16
    GGML_ASSERT(src0->type == dst->type || (src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F16));

    const int64_t ne00 = src0->ne[0]; // head dims
    const int64_t ne01 = src0->ne[1]; // num heads
    const int64_t ne02 = src0->ne[2]; // num heads
    const int64_t nr = ggml_nrows(src0);

    const size_t s01 = src0->nb[1] / ggml_type_size(src0->type);
    const size_t s02 = src0->nb[2] / ggml_type_size(src0->type);
    const size_t s03 = src0->nb[3] / ggml_type_size(src0->type);

    const size_t s1 = dst->nb[1] / ggml_type_size(dst->type);
    const size_t s2 = dst->nb[2] / ggml_type_size(dst->type);
    const size_t s3 = dst->nb[3] / ggml_type_size(dst->type);

    //const int n_past     = ((int32_t *) dst->op_params)[0];
    const int n_dims     = ((int32_t *) dst->op_params)[1];
    const int mode       = ((int32_t *) dst->op_params)[2];
    //const int n_ctx      = ((int32_t *) dst->op_params)[3];
    const int n_ctx_orig = ((int32_t *) dst->op_params)[4];
    const int n_offs     = ((int32_t *) dst->op_params)[15];
    mrope_sections sections;

    // when dst aliases src0, the channels outside the rotated window already hold the correct data
    const bool inplace = dst_d == src0->data;

    // RoPE alteration for extended context
    float freq_base;
    float freq_scale;
    float ext_factor;
    float attn_factor;
    float beta_fast;
    float beta_slow;

    memcpy(&freq_base,   (int32_t *) dst->op_params +  5, sizeof(float));
    memcpy(&freq_scale,  (int32_t *) dst->op_params +  6, sizeof(float));
    memcpy(&ext_factor,  (int32_t *) dst->op_params +  7, sizeof(float));
    memcpy(&attn_factor, (int32_t *) dst->op_params +  8, sizeof(float));
    memcpy(&beta_fast,   (int32_t *) dst->op_params +  9, sizeof(float));
    memcpy(&beta_slow,   (int32_t *) dst->op_params + 10, sizeof(float));
    memcpy(&sections.v,  (int32_t *) dst->op_params + 11, sizeof(int)*4);

    const bool is_neox = mode & GGML_ROPE_TYPE_NEOX;
    const bool is_mrope = mode & GGML_ROPE_TYPE_MROPE;
    const bool is_imrope = mode == GGML_ROPE_TYPE_IMROPE;
    const bool is_vision = mode == GGML_ROPE_TYPE_VISION;

    if (is_mrope) {
        GGML_ASSERT(sections.v[0] > 0 || sections.v[1] > 0 || sections.v[2] > 0);
    }

    if (is_vision) {
        GGML_ASSERT(n_dims == ne00/2);
        GGML_ASSERT(n_offs == 0); // offset not supported for vision, as the rotated pairs span the whole row
    }

    const int32_t * pos = (const int32_t *) src1_d;

    const float * freq_factors = nullptr;
    if (src2 != nullptr) {
        freq_factors = (const float *) src2->data;
    }

    rope_corr_dims corr_dims;
    ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow, corr_dims.v);

    // compute
    if (is_neox) {
        if (src0->type == GGML_TYPE_F32 && dst_type == GGML_TYPE_F32) {
            rope_neox_cuda<forward, float, float>((const float *) src0_d, (float *) dst_d, ne00, ne01, ne02, s01, s02,
                                                  s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                                  ext_factor, attn_factor, corr_dims, freq_factors, row_indices,
                                                  set_rows_stride, inplace, stream);
        } else if (src0->type == GGML_TYPE_F32 && dst_type == GGML_TYPE_F16) {
            rope_neox_cuda<forward, float, half>((const float *) src0_d, (half *) dst_d, ne00, ne01, ne02, s01, s02,
                                                 s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                                 ext_factor, attn_factor, corr_dims, freq_factors, row_indices,
                                                 set_rows_stride, inplace, stream);
        } else if (src0->type == GGML_TYPE_F16 && dst_type == GGML_TYPE_F16) {
            rope_neox_cuda<forward, half, half>((const half *) src0_d, (half *) dst_d, ne00, ne01, ne02, s01, s02,
                                                s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                                ext_factor, attn_factor, corr_dims, freq_factors, row_indices,
                                                set_rows_stride, inplace, stream);
        } else {
            GGML_ABORT("fatal error");
        }
    } else if (is_mrope && !is_vision) {
        if (src0->type == GGML_TYPE_F32 && dst_type == GGML_TYPE_F32) {
            rope_multi_cuda<forward, float, float>((const float *) src0_d, (float *) dst_d, ne00, ne01, ne02, s01, s02, s03, s1,
                                     s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base, ext_factor, attn_factor,
                                     corr_dims, freq_factors, sections, is_imrope, row_indices, set_rows_stride, inplace, stream);
        } else if (src0->type == GGML_TYPE_F32 && dst_type == GGML_TYPE_F16) {
            rope_multi_cuda<forward, float, half>((const float *) src0_d, (half *) dst_d, ne00, ne01, ne02, s01, s02, s03, s1,
                                     s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base, ext_factor, attn_factor,
                                     corr_dims, freq_factors, sections, is_imrope, row_indices, set_rows_stride, inplace, stream);
        } else if (src0->type == GGML_TYPE_F16 && dst_type == GGML_TYPE_F16) {
            rope_multi_cuda<forward, half, half>((const half *) src0_d, (half *) dst_d, ne00, ne01, ne02, s01, s02, s03, s1,
                                     s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base, ext_factor, attn_factor,
                                     corr_dims, freq_factors, sections, is_imrope, row_indices, set_rows_stride, inplace, stream);
        } else {
            GGML_ABORT("fatal error");
        }
    } else if (is_vision) {
        if (src0->type == GGML_TYPE_F32) {
            rope_vision_cuda<forward>((const float *) src0_d, (float *) dst_d, ne00, ne01, ne02, s01, s02, s03, s1,
                                      s2, s3, n_dims, nr, pos, freq_scale, freq_base, ext_factor, attn_factor,
                                      corr_dims, freq_factors, sections, stream);
        } else if (src0->type == GGML_TYPE_F16) {
            rope_vision_cuda<forward>((const half *) src0_d, (half *) dst_d, ne00, ne01, ne02, s01, s02, s03, s1,
                                      s2, s3, n_dims, nr, pos, freq_scale, freq_base, ext_factor, attn_factor,
                                      corr_dims, freq_factors, sections, stream);
        } else {
            GGML_ABORT("fatal error");
        }
    } else {
        if (src0->type == GGML_TYPE_F32 && dst_type == GGML_TYPE_F32) {
            rope_norm_cuda<forward, float, float>((const float *) src0_d, (float *) dst_d, ne00, ne01, ne02, s01, s02,
                                                  s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                                  ext_factor, attn_factor, corr_dims, freq_factors, row_indices,
                                                  set_rows_stride, inplace, stream);
        } else if (src0->type == GGML_TYPE_F32 && dst_type == GGML_TYPE_F16) {
            rope_norm_cuda<forward, float, half>((const float *) src0_d, (half *) dst_d, ne00, ne01, ne02, s01, s02,
                                                 s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                                 ext_factor, attn_factor, corr_dims, freq_factors, row_indices,
                                                 set_rows_stride, inplace, stream);
        } else if (src0->type == GGML_TYPE_F16 && dst_type == GGML_TYPE_F16) {
            rope_norm_cuda<forward, half, half>((const half *) src0_d, (half *) dst_d, ne00, ne01, ne02, s01, s02,
                                                s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                                ext_factor, attn_factor, corr_dims, freq_factors, row_indices,
                                                set_rows_stride, inplace, stream);
        } else {
            GGML_ABORT("fatal error");
        }
    }
}

void ggml_cuda_op_rope(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_rope_impl<true>(ctx, dst);
}

void ggml_cuda_op_rope_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_rope_impl<false>(ctx, dst);
}

template <bool has_ff>
static __global__ void rope_back_concat_norm_f32(
        const float * prefix, const float * rope_src, float * dst,
        int prefix_ne0, int rope_ne0, int ne01, int ne02,
        int prefix_s1, int prefix_s2, int prefix_s3,
        int rope_s1, int rope_s2, int rope_s3,
        int dst_s1, int dst_s2, int dst_s3,
        int n_dims, const int32_t * pos,
        float freq_scale, float ext_factor, float attn_factor,
        rope_corr_dims corr_dims, float theta_scale,
        const float * freq_factors) {
    ggml_cuda_pdl_lc();
    const int output_i0 = 2 * (blockDim.y * blockIdx.y + threadIdx.y);
    const int output_ne0 = prefix_ne0 + rope_ne0;
    if (output_i0 >= output_ne0) {
        return;
    }

    const int row = blockIdx.x;
    const int i3 = row / (ne01 * ne02);
    const int i2 = (row - i3 * ne01 * ne02) / ne01;
    const int i1 = row - i3 * ne01 * ne02 - i2 * ne01;
    const int idst = output_i0 + i1 * dst_s1 + i2 * dst_s2 + i3 * dst_s3;
    ggml_cuda_pdl_sync();

    if (output_i0 < prefix_ne0) {
        const int isrc = output_i0 + i1 * prefix_s1 + i2 * prefix_s2 + i3 * prefix_s3;
        const float2 value = make_float2(prefix[isrc], prefix[isrc + 1]);
        ggml_cuda_memcpy_1<8>(dst + idst, &value);
        return;
    }

    const int rope_i0 = output_i0 - prefix_ne0;
    const int isrc = rope_i0 + i1 * rope_s1 + i2 * rope_s2 + i3 * rope_s3;
    if (rope_i0 >= n_dims) {
        const float2 value = make_float2(rope_src[isrc], rope_src[isrc + 1]);
        ggml_cuda_memcpy_1<8>(dst + idst, &value);
        return;
    }

    const float theta_base = pos[i2] * powf(theta_scale, rope_i0 / 2.0f);
    const float freq_factor = has_ff ? freq_factors[rope_i0 / 2] : 1.0f;
    float cos_theta;
    float sin_theta;
    rope_yarn<false>(theta_base / freq_factor, freq_scale, corr_dims,
                     rope_i0, ext_factor, attn_factor, cos_theta, sin_theta);
    const float x0 = rope_src[isrc];
    const float x1 = rope_src[isrc + 1];
    const float2 value = make_float2(
            x0 * cos_theta - x1 * sin_theta,
            x0 * sin_theta + x1 * cos_theta);
    ggml_cuda_memcpy_1<8>(dst + idst, &value);
}

void ggml_cuda_op_rope_back_concat(
        ggml_backend_cuda_context & ctx, ggml_tensor * rope, ggml_tensor * concat) {
    const ggml_tensor * prefix = concat->src[0];
    const ggml_tensor * rope_src = rope->src[0];
    const ggml_tensor * pos_src = rope->src[1];
    const ggml_tensor * freq_src = rope->src[2];

    GGML_ASSERT(prefix->nb[0] == sizeof(float));

    const int n_dims = ((int32_t *) rope->op_params)[1];
    const int n_ctx_orig = ((int32_t *) rope->op_params)[4];
    float freq_base;
    float freq_scale;
    float ext_factor;
    float attn_factor;
    float beta_fast;
    float beta_slow;
    memcpy(&freq_base,   (int32_t *) rope->op_params +  5, sizeof(float));
    memcpy(&freq_scale,  (int32_t *) rope->op_params +  6, sizeof(float));
    memcpy(&ext_factor,  (int32_t *) rope->op_params +  7, sizeof(float));
    memcpy(&attn_factor, (int32_t *) rope->op_params +  8, sizeof(float));
    memcpy(&beta_fast,   (int32_t *) rope->op_params +  9, sizeof(float));
    memcpy(&beta_slow,   (int32_t *) rope->op_params + 10, sizeof(float));

    rope_corr_dims corr_dims;
    ggml_rope_yarn_corr_dims(
            n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow, corr_dims.v);
    const float theta_scale = powf(freq_base, -2.0f / n_dims);
    const float * freq_factors = freq_src ? (const float *) freq_src->data : nullptr;

    const int nr = (int) ggml_nrows(rope_src);
    const dim3 block_dims(1, CUDA_ROPE_BLOCK_SIZE, 1);
    const int output_ne0 = (int) concat->ne[0];
    const dim3 block_nums(
            nr, (output_ne0 + 2 * CUDA_ROPE_BLOCK_SIZE - 1) /
                    (2 * CUDA_ROPE_BLOCK_SIZE), 1);
    const ggml_cuda_kernel_launch_params launch_params = {
        block_nums, block_dims, 0, ctx.stream()
    };

    if (freq_factors) {
        ggml_cuda_kernel_launch(rope_back_concat_norm_f32<true>, launch_params,
                (const float *) prefix->data, (const float *) rope_src->data,
                (float *) concat->data,
                (int) prefix->ne[0], (int) rope_src->ne[0],
                (int) rope_src->ne[1], (int) rope_src->ne[2],
                (int) (prefix->nb[1] / sizeof(float)),
                (int) (prefix->nb[2] / sizeof(float)),
                (int) (prefix->nb[3] / sizeof(float)),
                (int) (rope_src->nb[1] / sizeof(float)),
                (int) (rope_src->nb[2] / sizeof(float)),
                (int) (rope_src->nb[3] / sizeof(float)),
                (int) (concat->nb[1] / sizeof(float)),
                (int) (concat->nb[2] / sizeof(float)),
                (int) (concat->nb[3] / sizeof(float)),
                n_dims, (const int32_t *) pos_src->data,
                freq_scale, ext_factor, attn_factor, corr_dims, theta_scale,
                freq_factors);
    } else {
        ggml_cuda_kernel_launch(rope_back_concat_norm_f32<false>, launch_params,
                (const float *) prefix->data, (const float *) rope_src->data,
                (float *) concat->data,
                (int) prefix->ne[0], (int) rope_src->ne[0],
                (int) rope_src->ne[1], (int) rope_src->ne[2],
                (int) (prefix->nb[1] / sizeof(float)),
                (int) (prefix->nb[2] / sizeof(float)),
                (int) (prefix->nb[3] / sizeof(float)),
                (int) (rope_src->nb[1] / sizeof(float)),
                (int) (rope_src->nb[2] / sizeof(float)),
                (int) (rope_src->nb[3] / sizeof(float)),
                (int) (concat->nb[1] / sizeof(float)),
                (int) (concat->nb[2] / sizeof(float)),
                (int) (concat->nb[3] / sizeof(float)),
                n_dims, (const int32_t *) pos_src->data,
                freq_scale, ext_factor, attn_factor, corr_dims, theta_scale,
                freq_factors);
    }
}

void ggml_cuda_op_rope_fused(ggml_backend_cuda_context & ctx, ggml_tensor * rope, ggml_tensor * set_rows) {
    ggml_cuda_op_rope_impl<true>(ctx, rope, set_rows);
}

// fused RMS_NORM + MUL + ROPE (+ VIEW + SET_ROWS)
// one block per row: block_reduce gives the norm scale, then each thread applies mul and rope to the elements it owns
// rows and channels share grid x, so one-head ropes over many positions are not bound by the grid y limit
template <int block_size, bool has_ff, bool cache_x_smem, typename D>
static __global__ void rms_norm_mul_rope_f32(
        const float * x, D * dst, const int ncols, const uint3 nrows_packed,
        const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t s1, const int64_t s2, const int64_t s3,
        const float eps,
        const float * mul,
        const int64_t mul_s01, const int64_t mul_s02, const int64_t mul_s03,
        const uint3 mul_ncols_packed, const uint3 mul_nrows_packed,
        const uint3 mul_nchannels_packed, const uint3 mul_nsamples_packed,
        const int n_dims, const int32_t * pos,
        const float freq_scale, const float ext_factor, const float attn_factor,
        const rope_corr_dims corr_dims, const float theta_scale,
        const float * freq_factors,
        const int64_t * row_indices, const int set_rows_stride,
        const bool is_neox,
        const mrope_sections sections, const int n_pos, const bool is_mrope, const bool is_imrope, const float * divisor) {
    ggml_cuda_pdl_lc();
    const uint2 channel_row = fast_div_modulo(blockIdx.x, nrows_packed);
    const int row     = channel_row.y;
    const int channel = channel_row.x;
    const int sample  = blockIdx.z;
    const int tid     = threadIdx.x;

    x += sample*s03 + channel*s02 + row*s01;

    const uint32_t mul_row     = fastmodulo(row,     mul_nrows_packed);
    const uint32_t mul_channel = fastmodulo(channel, mul_nchannels_packed);
    const uint32_t mul_sample  = fastmodulo(sample,  mul_nsamples_packed);
    mul += mul_sample*mul_s03 + mul_channel*mul_s02 + mul_row*mul_s01;

    float tmp = 0.0f;
    extern __shared__ float s_sum[];
    float * s_x = s_sum + 32;

    ggml_cuda_pdl_sync();
    if constexpr (cache_x_smem) {
        // Wave 17B: Half-size block (BS = 64 for ncols <= 128, BS = 128 for ncols <= 256).
        // Each warp w loads two contiguous 32-float chunks (w*64+lane and w*64+32+lane) and reduces
        // each independently so the FP32 reduction tree is 0-ULP bit-identical to 2*BS threads,
        // while giving 2x CTA occupancy, 100% active Pass 2, and vectorized float2/half2 stores.
        const int warp_id = tid / WARP_SIZE;
        const int lane_id = tid % WARP_SIZE;
        const int c_a     = warp_id * 64 + lane_id;
        const int c_b     = c_a + 32;
        float sq_a = 0.0f;
        float sq_b = 0.0f;
        if (c_a < ncols) {
            const float xa = x[c_a];
            s_x[c_a] = xa;
            sq_a = xa * xa;
        }
        if (c_b < ncols) {
            const float xb = x[c_b];
            s_x[c_b] = xb;
            sq_b = xb * xb;
        }
        const float sum_a = warp_reduce_sum(sq_a);
        const float sum_b = warp_reduce_sum(sq_b);
        if (lane_id == 0) {
            s_sum[2 * warp_id + 0] = sum_a;
            s_sum[2 * warp_id + 1] = sum_b;
        }
        __syncthreads();
        constexpr int n_half_warps = 2 * (block_size / WARP_SIZE);
        float wval = (lane_id < n_half_warps) ? s_sum[lane_id] : 0.0f;
        tmp = warp_reduce_sum(wval);
    } else {
        for (int col = tid; col < ncols; col += block_size) {
            const float xi = x[col];
            tmp += xi * xi;
        }
        tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
    }

    const float scale = rsqrtf(tmp/ncols + eps);

    int64_t idst = sample*s3 + channel*s2 + row*s1;
    if (set_rows_stride != 0) {
        const int64_t r = row_indices[channel];
        if (r < 0) {
            return;
        }
        idst = row*s1 + r*set_rows_stride;
    }
    dst += idst;
    // The K encoder scales post-RoPE channels. Compensate the matching Q
    // channels here, including the unrotated suffix of partial RoPE.
    auto store = [&](int col, float value) {
        if (divisor) {
#if defined(__CUDA_ARCH__) && !defined(GGML_USE_MUSA)
            value = __fdiv_rn(value, divisor[row*ncols + col]);
#else
            value /= divisor[row*ncols + col];
#endif
        }
        dst[col] = ggml_cuda_cast<D>(value);
    };

    for (int i0 = 2*tid; i0 < ncols; i0 += 2*block_size) {
        if (i0 >= n_dims) {
            const float vx0 = cache_x_smem ? s_x[i0 + 0] : x[i0 + 0];
            const float vx1 = cache_x_smem ? s_x[i0 + 1] : x[i0 + 1];
            const float x0  = scale * vx0 * mul[fastmodulo(i0 + 0, mul_ncols_packed)];
            const float x1  = scale * vx1 * mul[fastmodulo(i0 + 1, mul_ncols_packed)];
            if (divisor) {
                store(i0,     x0);
                store(i0 + 1, x1);
                continue;
            }
            if constexpr (std::is_same_v<D, float>) {
                if ((((uintptr_t) (dst + i0)) & 7u) == 0u) {
                    *reinterpret_cast<float2 *>(dst + i0) = make_float2(x0, x1);
                } else {
                    dst[i0 + 0] = x0;
                    dst[i0 + 1] = x1;
                }
            } else if constexpr (std::is_same_v<D, half>) {
                if ((((uintptr_t) (dst + i0)) & 3u) == 0u) {
                    *reinterpret_cast<half2 *>(dst + i0) = make_half2(ggml_cuda_cast<half>(x0), ggml_cuda_cast<half>(x1));
                } else {
                    dst[i0 + 0] = ggml_cuda_cast<half>(x0);
                    dst[i0 + 1] = ggml_cuda_cast<half>(x1);
                }
            } else {
                dst[i0 + 0] = ggml_cuda_cast<D>(x0);
                dst[i0 + 1] = ggml_cuda_cast<D>(x1);
            }
            continue;
        }

        int ix0;
        int ix1;
        if (is_neox || is_mrope) {
            ix0 = i0/2;
            ix1 = i0/2 + n_dims/2;
        } else {
            ix0 = i0 + 0;
            ix1 = i0 + 1;
        }

        const float vx0 = cache_x_smem ? s_x[ix0] : x[ix0];
        const float vx1 = cache_x_smem ? s_x[ix1] : x[ix1];
        const float x0 = scale * vx0 * mul[fastmodulo(ix0, mul_ncols_packed)];
        const float x1 = scale * vx1 * mul[fastmodulo(ix1, mul_ncols_packed)];

        float theta_base;
        if (is_mrope) {
            // Same section/position selection as rope_multi (iw = i0, no offset).
            const int sect_dims = sections.v[0] + sections.v[1] + sections.v[2] + sections.v[3];
            const int sec_w     = sections.v[1] + sections.v[0];
            const int sector    = (i0 / 2) % sect_dims;
            const float p       = powf(theta_scale, i0/2.0f);
            if (is_imrope) {
                if (sector % 3 == 1 && sector < 3 * sections.v[1]) {
                    theta_base = pos[channel + n_pos * 1] * p;
                } else if (sector % 3 == 2 && sector < 3 * sections.v[2]) {
                    theta_base = pos[channel + n_pos * 2] * p;
                } else if (sector % 3 == 0 && sector < 3 * sections.v[0]) {
                    theta_base = pos[channel] * p;
                } else {
                    theta_base = pos[channel + n_pos * 3] * p;
                }
            } else {
                if (sector < sections.v[0]) {
                    theta_base = pos[channel] * p;
                } else if (sector < sec_w) {
                    theta_base = pos[channel + n_pos * 1] * p;
                } else if (sector < sec_w + sections.v[2]) {
                    theta_base = pos[channel + n_pos * 2] * p;
                } else {
                    theta_base = pos[channel + n_pos * 3] * p;
                }
            }
        } else {
            theta_base = pos[channel]*powf(theta_scale, i0/2.0f);
        }
        const float freq_factor = has_ff ? freq_factors[i0/2] : 1.0f;

        float cos_theta;
        float sin_theta;
        rope_yarn<true>(theta_base/freq_factor, freq_scale, corr_dims, i0, ext_factor, attn_factor, cos_theta, sin_theta);

        store(ix0, x0*cos_theta - x1*sin_theta);
        store(ix1, x0*sin_theta + x1*cos_theta);
    }
}

template <typename D>
static void rms_norm_mul_rope_cuda(
        const float * x, D * dst,
        const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t s1, const int64_t s2, const int64_t s3,
        const float eps,
        const float * mul,
        const int64_t mul_s01, const int64_t mul_s02, const int64_t mul_s03,
        const uint32_t mul_ncols, const uint32_t mul_nrows,
        const uint32_t mul_nchannels, const uint32_t mul_nsamples,
        const int n_dims, const int32_t * pos,
        const float freq_scale, const float freq_base, const float ext_factor, const float attn_factor,
        const rope_corr_dims corr_dims,
        const float * freq_factors,
        const int64_t * row_indices, const int set_rows_stride,
        const bool is_neox,
        const mrope_sections sections, const int n_pos, const bool is_mrope, const bool is_imrope, const float * divisor,
        cudaStream_t stream) {
    GGML_ASSERT(ncols % 2 == 0);

    const dim3 blocks_num(nrows*nchannels, 1, nsamples);
    const uint3 nrows_packed = init_fastdiv_values(nrows);

    const float theta_scale = powf(freq_base, -2.0f/n_dims);

    const uint3 mul_ncols_packed     = init_fastdiv_values(mul_ncols);
    const uint3 mul_nrows_packed     = init_fastdiv_values(mul_nrows);
    const uint3 mul_nchannels_packed = init_fastdiv_values(mul_nchannels);
    const uint3 mul_nsamples_packed  = init_fastdiv_values(mul_nsamples);

    auto launch = [&](auto bs_tag, auto ff_tag, auto sm_tag) {
        constexpr int  BS = decltype(bs_tag)::value;
        constexpr bool FF = decltype(ff_tag)::value;
        constexpr bool SM = decltype(sm_tag)::value;
        const dim3 block_dims(BS, 1, 1);
        const size_t smem_bytes = (32 + (SM ? 2 * BS : 0)) * sizeof(float);
        const ggml_cuda_kernel_launch_params launch_params = {blocks_num, block_dims, smem_bytes, stream};
        ggml_cuda_kernel_launch(rms_norm_mul_rope_f32<BS, FF, SM, D>, launch_params,
            x, dst, ncols, nrows_packed, s01, s02, s03, s1, s2, s3, eps, mul, mul_s01, mul_s02, mul_s03,
            mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
            n_dims, pos, freq_scale, ext_factor, attn_factor, corr_dims, theta_scale,
            freq_factors, row_indices, set_rows_stride, is_neox, sections, n_pos, is_mrope, is_imrope, divisor);
    };

    if (ncols <= 128) {
        if (freq_factors == nullptr) {
            launch(std::integral_constant<int, 64>{}, std::false_type{}, std::true_type{});
        } else {
            launch(std::integral_constant<int, 64>{}, std::true_type{}, std::true_type{});
        }
    } else if (ncols <= 256) {
        if (freq_factors == nullptr) {
            launch(std::integral_constant<int, 128>{}, std::false_type{}, std::true_type{});
        } else {
            launch(std::integral_constant<int, 128>{}, std::true_type{}, std::true_type{});
        }
    } else if (ncols < 1024) {
        if (freq_factors == nullptr) {
            launch(std::integral_constant<int, 256>{}, std::false_type{}, std::false_type{});
        } else {
            launch(std::integral_constant<int, 256>{}, std::true_type{}, std::false_type{});
        }
    } else {
        if (freq_factors == nullptr) {
            launch(std::integral_constant<int, 1024>{}, std::false_type{}, std::false_type{});
        } else {
            launch(std::integral_constant<int, 1024>{}, std::true_type{}, std::false_type{});
        }
    }
}

void ggml_cuda_op_rms_norm_mul_rope_fused(ggml_backend_cuda_context & ctx,
        ggml_tensor * rms_norm, ggml_tensor * mul, ggml_tensor * rope, ggml_tensor * set_rows, ggml_tensor * divide) {
    const float * divisor = divide ? (const float *) divide->src[1]->data : nullptr;
    const ggml_tensor * x = rms_norm->src[0];
    const ggml_tensor * mul_src = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];

    float eps = 0.0f;
    memcpy(&eps, rms_norm->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    GGML_ASSERT(x->type == GGML_TYPE_F32);
    GGML_ASSERT(mul_src->type == GGML_TYPE_F32);
    GGML_ASSERT(rope->type == GGML_TYPE_F32);

    void *          dst_d           = divide ? divide->data : rope->data;
    ggml_type       dst_type        = rope->type;
    const int64_t * row_indices     = nullptr;
    int             set_rows_stride = 0;

    if (set_rows != nullptr) {
        dst_d           = set_rows->data;
        dst_type        = set_rows->type;
        row_indices     = (const int64_t *) set_rows->src[1]->data;
        set_rows_stride = set_rows->nb[1] / ggml_type_size(set_rows->type);
    }

    const int n_dims     = ((const int32_t *) rope->op_params)[1];
    const int mode       = ((const int32_t *) rope->op_params)[2];
    const int n_ctx_orig = ((const int32_t *) rope->op_params)[4];

    float freq_base;
    float freq_scale;
    float ext_factor;
    float attn_factor;
    float beta_fast;
    float beta_slow;

    memcpy(&freq_base,   (const int32_t *) rope->op_params +  5, sizeof(float));
    memcpy(&freq_scale,  (const int32_t *) rope->op_params +  6, sizeof(float));
    memcpy(&ext_factor,  (const int32_t *) rope->op_params +  7, sizeof(float));
    memcpy(&attn_factor, (const int32_t *) rope->op_params +  8, sizeof(float));
    memcpy(&beta_fast,   (const int32_t *) rope->op_params +  9, sizeof(float));
    memcpy(&beta_slow,   (const int32_t *) rope->op_params + 10, sizeof(float));

    const bool is_neox   = mode & GGML_ROPE_TYPE_NEOX;
    const bool is_mrope  = mode & GGML_ROPE_TYPE_MROPE;
    const bool is_imrope = mode == GGML_ROPE_TYPE_IMROPE;
    mrope_sections sections;
    memcpy(&sections.v, (const int32_t *) rope->op_params + 11, sizeof(int) * 4);

    const int32_t * pos = (const int32_t *) rope->src[1]->data;

    const float * freq_factors = rope->src[2] != nullptr ? (const float *) rope->src[2]->data : nullptr;

    rope_corr_dims corr_dims;
    ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow, corr_dims.v);

    // a reshape between mul and rope is only admitted for contiguous rows, so the rope input carries the geometry
    const ggml_tensor * shape = rope->src[0] == mul ? x : rope->src[0];

    const size_t ts0 = ggml_type_size(x->type);
    GGML_ASSERT(x->nb[0] == ts0);
    const int64_t s01 = shape->nb[1] / ts0;
    const int64_t s02 = shape->nb[2] / ts0;
    const int64_t s03 = shape->nb[3] / ts0;

    const size_t ts_mul = ggml_type_size(mul_src->type);
    GGML_ASSERT(mul_src->nb[0] == ts_mul);
    const int64_t mul_s01 = mul_src->nb[1] / ts_mul;
    const int64_t mul_s02 = mul_src->nb[2] / ts_mul;
    const int64_t mul_s03 = mul_src->nb[3] / ts_mul;

    const size_t ts_dst = ggml_type_size(rope->type);
    const int64_t s1 = rope->nb[1] / ts_dst;
    const int64_t s2 = rope->nb[2] / ts_dst;
    const int64_t s3 = rope->nb[3] / ts_dst;

    cudaStream_t stream = ctx.stream();

    if (dst_type == GGML_TYPE_F32) {
        rms_norm_mul_rope_cuda((const float *) x->data, (float *) dst_d,
            shape->ne[0], shape->ne[1], shape->ne[2], shape->ne[3], s01, s02, s03, s1, s2, s3, eps,
            (const float *) mul_src->data, mul_s01, mul_s02, mul_s03,
            mul_src->ne[0], mul_src->ne[1], mul_src->ne[2], mul_src->ne[3],
            n_dims, pos, freq_scale, freq_base, ext_factor, attn_factor, corr_dims,
            freq_factors, row_indices, set_rows_stride, is_neox, sections, int(shape->ne[2]), is_mrope, is_imrope, divisor, stream);
    } else if (dst_type == GGML_TYPE_F16) {
        rms_norm_mul_rope_cuda((const float *) x->data, (half *) dst_d,
            shape->ne[0], shape->ne[1], shape->ne[2], shape->ne[3], s01, s02, s03, s1, s2, s3, eps,
            (const float *) mul_src->data, mul_s01, mul_s02, mul_s03,
            mul_src->ne[0], mul_src->ne[1], mul_src->ne[2], mul_src->ne[3],
            n_dims, pos, freq_scale, freq_base, ext_factor, attn_factor, corr_dims,
            freq_factors, row_indices, set_rows_stride, is_neox, sections, int(shape->ne[2]), is_mrope, is_imrope, divisor, stream);
    } else {
        GGML_ABORT("fatal error");
    }
}

// Wave 59A: Device helper matching rms_norm_mul_rope_f32<128, false, true, D> bit-for-bit.
template <typename D>
static __device__ __forceinline__ void qkv_rms_norm_mul_rope_cta_128(
        const float * x, D * dst, const int ncols,
        const int row, const int channel,
        const int64_t s01, const int64_t s02,
        const int64_t s1, const int64_t s2,
        const float eps, const float * mul,
        const int n_dims, const int32_t * pos,
        const float freq_scale, const float ext_factor, const float attn_factor,
        const rope_corr_dims corr_dims, const float theta_scale,
        const int64_t * row_indices, const int set_rows_stride,
        const bool is_neox, const mrope_sections sections, const int n_pos,
        const bool is_mrope, const bool is_imrope,
        float * s_sum, float * s_x) {
    constexpr int block_size = 128;
    const int tid     = threadIdx.x;
    const int warp_id = tid / WARP_SIZE;
    const int lane_id = tid % WARP_SIZE;
    const int c_a     = warp_id * 64 + lane_id;
    const int c_b     = c_a + 32;

    x += (int64_t) channel * s02 + (int64_t) row * s01;

    float sq_a = 0.0f;
    float sq_b = 0.0f;
    if (c_a < ncols) {
        const float xa = x[c_a];
        s_x[c_a] = xa;
        sq_a = xa * xa;
    }
    if (c_b < ncols) {
        const float xb = x[c_b];
        s_x[c_b] = xb;
        sq_b = xb * xb;
    }
    const float sum_a = warp_reduce_sum(sq_a);
    const float sum_b = warp_reduce_sum(sq_b);
    if (lane_id == 0) {
        s_sum[2 * warp_id + 0] = sum_a;
        s_sum[2 * warp_id + 1] = sum_b;
    }
    __syncthreads();
    constexpr int n_half_warps = 2 * (block_size / WARP_SIZE);
    const float wval = (lane_id < n_half_warps) ? s_sum[lane_id] : 0.0f;
    const float tmp  = warp_reduce_sum(wval);
    const float scale = rsqrtf(tmp / ncols + eps);

    int64_t idst = (int64_t) channel * s2 + (int64_t) row * s1;
    if (set_rows_stride != 0) {
        const int64_t ridx = row_indices[channel];
        if (ridx < 0) {
            return;
        }
        idst = (int64_t) row * s1 + ridx * set_rows_stride;
    }
    dst += idst;

    for (int i0 = 2 * tid; i0 < ncols; i0 += 2 * block_size) {
        if (i0 >= n_dims) {
            const float x0 = scale * s_x[i0 + 0] * mul[i0 + 0];
            const float x1 = scale * s_x[i0 + 1] * mul[i0 + 1];
            if constexpr (std::is_same_v<D, float>) {
                if ((((uintptr_t) (dst + i0)) & 7u) == 0u) {
                    *reinterpret_cast<float2 *>(dst + i0) = make_float2(x0, x1);
                } else {
                    dst[i0 + 0] = x0;
                    dst[i0 + 1] = x1;
                }
            } else {
                if ((((uintptr_t) (dst + i0)) & 3u) == 0u) {
                    *reinterpret_cast<half2 *>(dst + i0) = make_half2(ggml_cuda_cast<half>(x0), ggml_cuda_cast<half>(x1));
                } else {
                    dst[i0 + 0] = ggml_cuda_cast<half>(x0);
                    dst[i0 + 1] = ggml_cuda_cast<half>(x1);
                }
            }
            continue;
        }

        int ix0, ix1;
        if (is_neox || is_mrope) {
            ix0 = i0 / 2;
            ix1 = i0 / 2 + n_dims / 2;
        } else {
            ix0 = i0 + 0;
            ix1 = i0 + 1;
        }

        const float x0 = scale * s_x[ix0] * mul[ix0];
        const float x1 = scale * s_x[ix1] * mul[ix1];

        float theta_base;
        if (is_mrope) {
            const int sect_dims = sections.v[0] + sections.v[1] + sections.v[2] + sections.v[3];
            const int sec_w     = sections.v[1] + sections.v[0];
            const int sector    = (i0 / 2) % sect_dims;
            const float p       = powf(theta_scale, i0 / 2.0f);
            if (is_imrope) {
                if (sector % 3 == 1 && sector < 3 * sections.v[1]) {
                    theta_base = pos[channel + n_pos * 1] * p;
                } else if (sector % 3 == 2 && sector < 3 * sections.v[2]) {
                    theta_base = pos[channel + n_pos * 2] * p;
                } else if (sector % 3 == 0 && sector < 3 * sections.v[0]) {
                    theta_base = pos[channel] * p;
                } else {
                    theta_base = pos[channel + n_pos * 3] * p;
                }
            } else {
                if (sector < sections.v[0]) {
                    theta_base = pos[channel] * p;
                } else if (sector < sec_w) {
                    theta_base = pos[channel + n_pos * 1] * p;
                } else if (sector < sec_w + sections.v[2]) {
                    theta_base = pos[channel + n_pos * 2] * p;
                } else {
                    theta_base = pos[channel + n_pos * 3] * p;
                }
            }
        } else {
            theta_base = pos[channel] * powf(theta_scale, i0 / 2.0f);
        }

        float cos_theta, sin_theta;
        rope_yarn<true>(theta_base, freq_scale, corr_dims, i0, ext_factor, attn_factor, cos_theta, sin_theta);

        dst[ix0] = ggml_cuda_cast<D>(x0 * cos_theta - x1 * sin_theta);
        dst[ix1] = ggml_cuda_cast<D>(x0 * sin_theta + x1 * cos_theta);
    }
}

static __global__ __launch_bounds__(128) void qsa_qkv_norm_rope_set_rows_f32_kernel(
        const float * q_x, float * q_dst, const float * q_mul,
        const int q_nrows, const int64_t q_s01, const int64_t q_s02, const int64_t q_s1, const int64_t q_s2,
        const float * k_x, half * k_dst, const float * k_mul,
        const int k_nrows, const int64_t k_s01, const int64_t k_s02, const int64_t k_s1,
        const int64_t * k_row_indices, const int k_set_rows_stride,
        const float * v_src, half * v_dst, const int64_t * v_row_indices,
        const int v_nchunks, const int64_t v_s01, const int64_t v_s1,
        const int ncols, const int nchannels, const float eps,
        const int n_dims, const int32_t * pos,
        const float freq_scale, const float ext_factor, const float attn_factor,
        const rope_corr_dims corr_dims, const float theta_scale,
        const bool is_neox, const mrope_sections sections, const bool is_mrope, const bool is_imrope) {
    ggml_cuda_pdl_lc();

    __shared__ float s_sum[32];
    __shared__ float s_x[256];

    const int n_q = q_nrows * nchannels;
    const int n_k = k_nrows * nchannels;
    const int bid = blockIdx.x;

    ggml_cuda_pdl_sync();

    if (bid < n_q) {
        const int channel = bid / q_nrows;
        const int row     = bid - channel * q_nrows;
        qkv_rms_norm_mul_rope_cta_128<float>(
            q_x, q_dst, ncols, row, channel, q_s01, q_s02, q_s1, q_s2, eps, q_mul,
            n_dims, pos, freq_scale, ext_factor, attn_factor, corr_dims, theta_scale,
            nullptr, 0, is_neox, sections, nchannels, is_mrope, is_imrope, s_sum, s_x);
    } else if (bid < n_q + n_k) {
        const int kbid    = bid - n_q;
        const int channel = kbid / k_nrows;
        const int row     = kbid - channel * k_nrows;
        qkv_rms_norm_mul_rope_cta_128<half>(
            k_x, k_dst, ncols, row, channel, k_s01, k_s02, k_s1, 0, eps, k_mul,
            n_dims, pos, freq_scale, ext_factor, attn_factor, corr_dims, theta_scale,
            k_row_indices, k_set_rows_stride, is_neox, sections, nchannels, is_mrope, is_imrope, s_sum, s_x);
    } else if (v_src != nullptr) {
        const int vbid    = bid - n_q - n_k;
        const int channel = vbid / v_nchunks;
        const int chunk   = vbid - channel * v_nchunks;
        const int64_t ridx = v_row_indices[channel];
        if (ridx < 0) {
            return;
        }
        const int col0 = chunk * 256 + 2 * threadIdx.x;
        const float * sp = v_src + (int64_t) channel * v_s01 + col0;
        half        * dp = v_dst + ridx * v_s1 + col0;
        const float v0 = sp[0];
        const float v1 = sp[1];
        if ((((uintptr_t) dp) & 3u) == 0u) {
            *reinterpret_cast<half2 *>(dp) = make_half2(ggml_cuda_cast<half>(v0), ggml_cuda_cast<half>(v1));
        } else {
            dp[0] = ggml_cuda_cast<half>(v0);
            dp[1] = ggml_cuda_cast<half>(v1);
        }
    }
}

bool ggml_cuda_op_qkv_norm_rope_set_rows_fused(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * q_norm, ggml_tensor * q_mul, ggml_tensor * q_rope,
        ggml_tensor * k_norm, ggml_tensor * k_mul, ggml_tensor * k_rope, ggml_tensor * k_set_rows,
        ggml_tensor * v_set_rows) {
    const bool has_rope = (q_rope != nullptr || k_rope != nullptr);
    if (has_rope && (q_rope == nullptr || k_rope == nullptr)) {
        return false;
    }

    const ggml_tensor * q_x = q_norm->src[0];
    const ggml_tensor * k_x = k_norm->src[0];
    const ggml_tensor * q_mul_src = (q_mul->src[0] == q_norm) ? q_mul->src[1] : q_mul->src[0];
    const ggml_tensor * k_mul_src = (k_mul->src[0] == k_norm) ? k_mul->src[1] : k_mul->src[0];
    ggml_tensor       * q_out = has_rope ? q_rope : q_mul;
    const ggml_tensor * k_out = has_rope ? k_rope : k_mul;

    if (q_x->type != GGML_TYPE_F32 || q_mul_src->type != GGML_TYPE_F32 || q_out->type != GGML_TYPE_F32 ||
        k_x->type != GGML_TYPE_F32 || k_mul_src->type != GGML_TYPE_F32 || k_out->type != GGML_TYPE_F32 ||
        k_set_rows->type != GGML_TYPE_F16 || k_set_rows->src[1]->type != GGML_TYPE_I64) {
        return false;
    }
    if (has_rope &&
        (q_rope->src[0] != q_mul || k_rope->src[0] != k_mul ||
         q_rope->src[2] != nullptr || k_rope->src[2] != nullptr ||
         q_rope->src[1]->data != k_rope->src[1]->data ||
         memcmp(q_rope->op_params, k_rope->op_params, sizeof(q_rope->op_params)) != 0)) {
        return false;
    }

    float q_eps = 0.0f, k_eps = 0.0f;
    memcpy(&q_eps, q_norm->op_params, sizeof(float));
    memcpy(&k_eps, k_norm->op_params, sizeof(float));
    if (q_eps != k_eps || q_eps < 0.0f) {
        return false;
    }

    const int64_t ncols     = q_x->ne[0];
    const int64_t q_nrows   = q_x->ne[1];
    const int64_t nchannels = q_x->ne[2];
    const int64_t k_nrows   = k_x->ne[1];
    const ggml_tensor * k_view = k_set_rows->src[0];
    if (ncols < 64 || ncols > 256 || (ncols & 1) != 0 ||
        k_x->ne[0] != ncols || k_x->ne[2] != nchannels ||
        q_x->ne[3] != 1 || k_x->ne[3] != 1 ||
        q_x->nb[0] != sizeof(float) || k_x->nb[0] != sizeof(float) ||
        q_out->nb[0] != sizeof(float) || (q_out->nb[1] % sizeof(float)) != 0 || (q_out->nb[2] % sizeof(float)) != 0 ||
        (q_out->data == q_x->data && (q_out->nb[1] != q_x->nb[1] || q_out->nb[2] != q_x->nb[2])) ||
        k_out->nb[0] != sizeof(float) || (k_out->nb[1] % sizeof(float)) != 0 ||
        !ggml_is_contiguous(k_out) ||
        k_view == nullptr || k_view->view_offs != 0 || !ggml_is_contiguous(k_view) ||
        k_view->ne[0] != ncols * k_nrows || k_view->ne[1] != nchannels || k_view->ne[2] != 1 || k_view->ne[3] != 1 ||
        q_mul_src->ne[0] != ncols || q_mul_src->ne[1] != 1 || q_mul_src->ne[2] != 1 || q_mul_src->ne[3] != 1 || !ggml_is_contiguous(q_mul_src) ||
        k_mul_src->ne[0] != ncols || k_mul_src->ne[1] != 1 || k_mul_src->ne[2] != 1 || k_mul_src->ne[3] != 1 || !ggml_is_contiguous(k_mul_src) ||
        k_set_rows->nb[0] != sizeof(half) || (k_set_rows->nb[1] % sizeof(half)) != 0 ||
        k_set_rows->src[1]->nb[0] != sizeof(int64_t)) {
        return false;
    }

    const float   * v_src_d = nullptr;
    half          * v_dst_d = nullptr;
    const int64_t * v_idx_d = nullptr;
    int             v_nchunks = 0;
    int64_t         v_s01 = 0;
    int64_t         v_s1  = 0;
    if (v_set_rows != nullptr) {
        const ggml_tensor * v_src = v_set_rows->src[0];
        const ggml_tensor * v_idx = v_set_rows->src[1];
        if (v_src->type != GGML_TYPE_F32 || v_idx->type != GGML_TYPE_I64 || v_set_rows->type != GGML_TYPE_F16 ||
            v_src->ne[2] != 1 || v_src->ne[3] != 1 || v_src->ne[1] != nchannels ||
            v_src->ne[0] <= 0 || (v_src->ne[0] % 256) != 0 ||
            v_src->nb[0] != sizeof(float) || (v_src->nb[1] % sizeof(float)) != 0 ||
            v_idx->ne[0] != nchannels || v_idx->ne[1] != 1 || v_idx->ne[2] != 1 || v_idx->ne[3] != 1 ||
            v_idx->nb[0] != sizeof(int64_t) ||
            v_set_rows->nb[0] != sizeof(half) || (v_set_rows->nb[1] % sizeof(half)) != 0) {
            return false;
        }
        v_src_d   = (const float *) v_src->data;
        v_dst_d   = (half *) v_set_rows->data;
        v_idx_d   = (const int64_t *) v_idx->data;
        v_nchunks = (int) (v_src->ne[0] / 256);
        v_s01     = (int64_t) (v_src->nb[1] / sizeof(float));
        v_s1      = (int64_t) (v_set_rows->nb[1] / sizeof(half));
    }

    int n_dims = 0;
    float freq_scale = 1.0f, ext_factor = 0.0f, attn_factor = 1.0f;
    float theta_scale = 1.0f;
    bool is_neox = false, is_mrope = false, is_imrope = false;
    mrope_sections sections = {};
    rope_corr_dims corr_dims = {};
    const int32_t * pos_d = nullptr;

    if (has_rope) {
        n_dims               = ((const int32_t *) q_rope->op_params)[1];
        const int mode       = ((const int32_t *) q_rope->op_params)[2];
        const int n_ctx_orig = ((const int32_t *) q_rope->op_params)[4];
        float freq_base, beta_fast, beta_slow;
        memcpy(&freq_base,   (const int32_t *) q_rope->op_params +  5, sizeof(float));
        memcpy(&freq_scale,  (const int32_t *) q_rope->op_params +  6, sizeof(float));
        memcpy(&ext_factor,  (const int32_t *) q_rope->op_params +  7, sizeof(float));
        memcpy(&attn_factor, (const int32_t *) q_rope->op_params +  8, sizeof(float));
        memcpy(&beta_fast,   (const int32_t *) q_rope->op_params +  9, sizeof(float));
        memcpy(&beta_slow,   (const int32_t *) q_rope->op_params + 10, sizeof(float));

        is_neox   = mode & GGML_ROPE_TYPE_NEOX;
        is_mrope  = mode & GGML_ROPE_TYPE_MROPE;
        is_imrope = mode == GGML_ROPE_TYPE_IMROPE;
        memcpy(&sections.v, (const int32_t *) q_rope->op_params + 11, sizeof(int) * 4);
        ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow, corr_dims.v);
        theta_scale = powf(freq_base, -2.0f / n_dims);
        pos_d       = (const int32_t *) q_rope->src[1]->data;
    }

    const int64_t q_s01 = (int64_t) (q_x->nb[1] / sizeof(float));
    const int64_t q_s02 = (int64_t) (q_x->nb[2] / sizeof(float));
    const int64_t q_s1  = (int64_t) (q_out->nb[1] / sizeof(float));
    const int64_t q_s2  = (int64_t) (q_out->nb[2] / sizeof(float));
    const int64_t k_s01 = (int64_t) (k_x->nb[1] / sizeof(float));
    const int64_t k_s02 = (int64_t) (k_x->nb[2] / sizeof(float));
    const int64_t k_s1  = (int64_t) (k_out->nb[1] / sizeof(float));
    const int     k_set_rows_stride = (int) (k_set_rows->nb[1] / sizeof(half));

    const int total_ctas = (int) ((q_nrows + k_nrows + v_nchunks) * nchannels);
    const ggml_cuda_kernel_launch_params params(dim3((unsigned) total_ctas, 1, 1), dim3(128, 1, 1), 0, ctx.stream());
    ggml_cuda_kernel_launch(qsa_qkv_norm_rope_set_rows_f32_kernel, params,
        (const float *) q_x->data, (float *) q_out->data, (const float *) q_mul_src->data,
        (int) q_nrows, q_s01, q_s02, q_s1, q_s2,
        (const float *) k_x->data, (half *) k_set_rows->data, (const float *) k_mul_src->data,
        (int) k_nrows, k_s01, k_s02, k_s1,
        (const int64_t *) k_set_rows->src[1]->data, k_set_rows_stride,
        v_src_d, v_dst_d, v_idx_d, v_nchunks, v_s01, v_s1,
        (int) ncols, (int) nchannels, q_eps,
        n_dims, pos_d,
        freq_scale, ext_factor, attn_factor, corr_dims, theta_scale,
        is_neox, sections, is_mrope, is_imrope);
    return true;
}

// Single-CTA 256-thread fused QSA kpool update (dim=128, kpool=4, 1<=n_tokens<=64, 1<=n_new<=16, F16 cache).
// Phase 1 runs up to 8 tokens in parallel (1 warp/token, vectorized float4->uint2 stores);
// Phase 2 runs 2 pools in parallel (2 x 128-thread groups) with exact left-associated mean & bit-exact RoPE.
static __global__ void __launch_bounds__(256) qsa_kpool_update_f16(
        const float * __restrict__ k_raw,
        const int64_t * __restrict__ k_idxs,
        char * __restrict__ k_cache_bytes,
        const int32_t * __restrict__ new_pool_idxs,
        const float * __restrict__ norm_w,
        const int32_t * __restrict__ pos,
        const int64_t * __restrict__ new_pool_rep,
        const int n_tokens,
        const int n_new,
        const int64_t k_raw_stride,
        const size_t k_row_stride_bytes,
        const float eps,
        const int n_dims,
        const float freq_scale,
        const float ext_factor,
        const float attn_factor,
        const rope_corr_dims corr_dims,
        const float theta_scale,
        const bool is_neox,
        const mrope_sections sections,
        const bool is_mrope,
        const bool is_imrope,
        const int phases = 3) {
    // phases 3: one CTA does both phases (the original form). a5 grid form (GGML_A5_KPOOL_ROWS=1, beyond 64 tokens or 16 new
    // pools): a launch with phases 1 scatters 8 tokens per CTA, then a launch with phases 2 pools 2 new pools per CTA
    const int tid  = threadIdx.x; // 0..255
    const int warp = tid >> 5;    // 0..7
    const int lane = tid & 31;    // 0..31
    ggml_cuda_pdl_sync();
    ggml_cuda_pdl_lc();
    const int t_begin  = phases == 1 ? (int) blockIdx.x * 8 : 0;
    const int t_end    = phases == 1 ? min(n_tokens, t_begin + 8) : n_tokens;
    const int pb_begin = phases == 2 ? (int) blockIdx.x * 2 : 0;
    const int pb_end   = phases == 2 ? min(n_new, pb_begin + 2) : n_new;

    // Phase 1: 8 warps scatter up to 8 tokens in parallel (32 lanes x 4 floats = 128 dims/warp)
    const uint2 hzero2 = make_uint2(0u, 0u);
    const bool vec_ok = (((uintptr_t) k_raw & 15u) == 0u) && ((k_raw_stride & 3) == 0) &&
                        (((uintptr_t) k_cache_bytes & 7u) == 0u) && ((k_row_stride_bytes & 7u) == 0u);
    for (int t = t_begin + warp; t < t_end && (phases & 1); t += 8) {
        const int64_t row_dst = k_idxs[t];
        if (row_dst >= 0) {
            half * dst_row = reinterpret_cast<half *>(k_cache_bytes + row_dst * k_row_stride_bytes);
            const float * src_row = k_raw + (int64_t) t * k_raw_stride;
            if (vec_ok) {
                const float4 fv = reinterpret_cast<const float4 *>(src_row)[lane];
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
                const __half2 h0 = __float22half2_rn(make_float2(fv.x, fv.y));
                const __half2 h1 = __float22half2_rn(make_float2(fv.z, fv.w));
#else
                const __half2 h0 = make_half2(__float2half(fv.x), __float2half(fv.y));
                const __half2 h1 = make_half2(__float2half(fv.z), __float2half(fv.w));
#endif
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

    for (int pb = pb_begin; pb < pb_end && (phases & 2); pb += 2) {
        const int p = pb + grp;
        const int64_t rep_row = (p < pb_end) ? new_pool_rep[p] : -1;
        float val = 0.0f;
        if (rep_row >= 0) {
            const int32_t * pidxs = new_pool_idxs + 4 * p;
            val = __half2float(reinterpret_cast<const half *>(k_cache_bytes + (int64_t) pidxs[0] * k_row_stride_bytes)[ltid]);
#pragma unroll
            for (int m = 1; m < 4; ++m) {
                val = __fadd_rn(val, __half2float(reinterpret_cast<const half *>(k_cache_bytes + (int64_t) pidxs[m] * k_row_stride_bytes)[ltid]));
            }
            val = __fmul_rn(val, 0.25f);
        }

        const float sq = warp_reduce_sum(val * val);
        if (lane == 0) {
            s_sum[grp][lwarp] = sq;
        }
        __syncthreads();

        if (rep_row >= 0) {
            const float sum_sq = (s_sum[grp][0] + s_sum[grp][1]) + (s_sum[grp][2] + s_sum[grp][3]);
            const float scale  = rsqrtf(sum_sq / 128.0f + eps);
            s_x[grp][ltid] = scale * val * norm_w[ltid];
        }
        __syncthreads();

        if (rep_row >= 0 && ltid < 64) {
            const int i0 = 2 * ltid;
            int ix0, ix1;
            if ((is_neox || is_mrope) && i0 < n_dims) {
                ix0 = i0 / 2;
                ix1 = i0 / 2 + n_dims / 2;
            } else {
                ix0 = i0 + 0;
                ix1 = i0 + 1;
            }
            const float x0 = s_x[grp][ix0];
            const float x1 = s_x[grp][ix1];
            half * pooled_dst = reinterpret_cast<half *>(k_cache_bytes + rep_row * k_row_stride_bytes) + 128;

            if (i0 >= n_dims) {
                pooled_dst[ix0] = __float2half(x0);
                pooled_dst[ix1] = __float2half(x1);
            } else {
                float theta_base;
                if (is_mrope) {
                    const int sect_dims = sections.v[0] + sections.v[1] + sections.v[2] + sections.v[3];
                    const int sec_w     = sections.v[1] + sections.v[0];
                    const int sector    = (i0 / 2) % sect_dims;
                    const float pw      = powf(theta_scale, i0 / 2.0f);
                    if (is_imrope) {
                        if (sector % 3 == 1 && sector < 3 * sections.v[1]) {
                            theta_base = pos[p + n_new * 1] * pw;
                        } else if (sector % 3 == 2 && sector < 3 * sections.v[2]) {
                            theta_base = pos[p + n_new * 2] * pw;
                        } else if (sector % 3 == 0 && sector < 3 * sections.v[0]) {
                            theta_base = pos[p] * pw;
                        } else {
                            theta_base = pos[p + n_new * 3] * pw;
                        }
                    } else {
                        if (sector < sections.v[0]) {
                            theta_base = pos[p] * pw;
                        } else if (sector < sec_w) {
                            theta_base = pos[p + n_new * 1] * pw;
                        } else if (sector < sec_w + sections.v[2]) {
                            theta_base = pos[p + n_new * 2] * pw;
                        } else {
                            theta_base = pos[p + n_new * 3] * pw;
                        }
                    }
                } else {
                    theta_base = pos[p] * powf(theta_scale, i0 / 2.0f);
                }

                float cos_theta;
                float sin_theta;
                rope_yarn<true>(theta_base, freq_scale, corr_dims, i0, ext_factor, attn_factor, cos_theta, sin_theta);

                pooled_dst[ix0] = __float2half(x0 * cos_theta - x1 * sin_theta);
                pooled_dst[ix1] = __float2half(x0 * sin_theta + x1 * cos_theta);
            }
        }
        __syncthreads();
    }
}

bool ggml_cuda_op_qsa_kpool_update(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * k_raw,
        const ggml_tensor * k_idxs,
        ggml_tensor       * k_cache_set1,
        const ggml_tensor * new_pool_idxs,
        const ggml_tensor * rms_norm,
        const ggml_tensor * norm_w,
        const ggml_tensor * rope,
        const ggml_tensor * new_pool_rep,
        ggml_tensor       * k_cache_set2) {
    if (!k_raw || !k_idxs || !k_cache_set1 || !new_pool_idxs || !rms_norm || !norm_w || !rope || !new_pool_rep || !k_cache_set2) {
        return false;
    }
    const int64_t n_tokens = k_raw->ne[1];
    const int64_t n_new    = new_pool_rep->ne[0];
    static const bool a5_grid = []() { const char * e = getenv("GGML_A5_KPOOL_ROWS"); return e == nullptr || atoi(e) != 0; }();
    const int64_t max_tokens = a5_grid ? 256 : 64;
    const int64_t max_new    = a5_grid ? 256 : 16;
    if (k_raw->type != GGML_TYPE_F32 || k_raw->ne[0] != 128 || n_tokens < 1 || n_tokens > max_tokens ||
            k_raw->ne[2] != 1 || k_raw->ne[3] != 1 || k_raw->nb[0] != sizeof(float) ||
            (k_raw->nb[1] % sizeof(float)) != 0 ||
            k_idxs->type != GGML_TYPE_I64 || !ggml_is_contiguous(k_idxs) || ggml_nelements(k_idxs) != n_tokens ||
            k_cache_set1->type != GGML_TYPE_F16 || k_cache_set1->ne[0] != 256 || k_cache_set1->ne[2] != 1 || k_cache_set1->ne[3] != 1 ||
            k_cache_set1->nb[0] != sizeof(half) ||
            k_cache_set2->type != GGML_TYPE_F16 || k_cache_set2->ne[0] != 128 || k_cache_set2->ne[2] != 1 || k_cache_set2->ne[3] != 1 ||
            k_cache_set2->nb[0] != sizeof(half) || k_cache_set2->nb[1] != k_cache_set1->nb[1] ||
            (const char *) k_cache_set2->data != (const char *) k_cache_set1->data + 128 * sizeof(half) ||
            new_pool_idxs->type != GGML_TYPE_I32 || !ggml_is_contiguous(new_pool_idxs) ||
            n_new < 1 || n_new > max_new || ggml_nelements(new_pool_idxs) != 4 * n_new ||
            new_pool_rep->type != GGML_TYPE_I64 || !ggml_is_contiguous(new_pool_rep) ||
            ggml_nelements(new_pool_rep) != n_new ||
            norm_w->type != GGML_TYPE_F32 || !ggml_is_contiguous(norm_w) ||
            norm_w->ne[0] != 128 || norm_w->ne[1] != 1 || norm_w->ne[2] != 1 || norm_w->ne[3] != 1 ||
            rope->src[0] == nullptr || rope->src[0]->ne[0] != 128 || rope->src[0]->ne[1] != 1 ||
            rope->src[0]->ne[2] != n_new || rope->src[0]->ne[3] != 1 || !ggml_is_contiguous(rope->src[0]) ||
            rope->ne[0] != 128 || rope->ne[1] != 1 || rope->ne[2] != n_new || rope->ne[3] != 1 ||
            rope->src[1] == nullptr || rope->src[1]->type != GGML_TYPE_I32 || !ggml_is_contiguous(rope->src[1]) ||
            rope->src[2] != nullptr) {
        return false;
    }

    float eps = 0.0f;
    memcpy(&eps, rms_norm->op_params, sizeof(float));
    if (eps < 0.0f) {
        return false;
    }

    const int n_dims     = ((const int32_t *) rope->op_params)[1];
    const int mode       = ((const int32_t *) rope->op_params)[2];
    const int n_ctx_orig = ((const int32_t *) rope->op_params)[4];
    const int n_offs     = ((const int32_t *) rope->op_params)[15];
    if (n_dims <= 0 || n_dims > 128 || (n_dims & 1) != 0 || n_offs != 0) {
        return false;
    }
    // Reject vision/other unsupported RoPE modes cleanly
    const bool is_neox   = (mode & GGML_ROPE_TYPE_NEOX) != 0;
    const bool is_mrope  = (mode & GGML_ROPE_TYPE_MROPE) != 0;
    const bool is_imrope = mode == GGML_ROPE_TYPE_IMROPE;
    const bool is_vision = mode == GGML_ROPE_TYPE_VISION;
    if (is_vision) {
        return false;
    }

    float freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow;
    memcpy(&freq_base,   (const int32_t *) rope->op_params +  5, sizeof(float));
    memcpy(&freq_scale,  (const int32_t *) rope->op_params +  6, sizeof(float));
    memcpy(&ext_factor,  (const int32_t *) rope->op_params +  7, sizeof(float));
    memcpy(&attn_factor, (const int32_t *) rope->op_params +  8, sizeof(float));
    memcpy(&beta_fast,   (const int32_t *) rope->op_params +  9, sizeof(float));
    memcpy(&beta_slow,   (const int32_t *) rope->op_params + 10, sizeof(float));

    mrope_sections sections;
    memcpy(&sections.v, (const int32_t *) rope->op_params + 11, sizeof(int) * 4);
    if (is_mrope) {
        const int sect_dims = sections.v[0] + sections.v[1] + sections.v[2] + sections.v[3];
        if (sect_dims <= 0 || ggml_nelements(rope->src[1]) < 4 * n_new) {
            return false;
        }
    } else if (ggml_nelements(rope->src[1]) < n_new) {
        return false;
    }

    rope_corr_dims corr_dims;
    ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow, corr_dims.v);
    const float theta_scale = powf(freq_base, -2.0f / n_dims);

    auto launch_phases = [&](const unsigned n_cta, const int phases) {
        const ggml_cuda_kernel_launch_params params(dim3(n_cta, 1, 1), dim3(256, 1, 1), 0, ctx.stream());
        ggml_cuda_kernel_launch(qsa_kpool_update_f16, params,
            (const float *) k_raw->data,
            (const int64_t *) k_idxs->data,
            (char *) k_cache_set1->data,
            (const int32_t *) new_pool_idxs->data,
            (const float *) norm_w->data,
            (const int32_t *) rope->src[1]->data,
            (const int64_t *) new_pool_rep->data,
            (int) n_tokens,
            (int) n_new,
            (int64_t) (k_raw->nb[1] / sizeof(float)),
            k_cache_set1->nb[1],
            eps,
            n_dims,
            freq_scale,
            ext_factor,
            attn_factor,
            corr_dims,
            theta_scale,
            is_neox,
            sections,
            is_mrope,
            is_imrope,
            phases);
    };
    if (n_tokens <= 64 && n_new <= 16) {
        launch_phases(1u, 3);
    } else {
        launch_phases((unsigned) ((n_tokens + 7) / 8), 1);
        launch_phases((unsigned) ((n_new + 1) / 2), 2);
    }
    return true;
}
