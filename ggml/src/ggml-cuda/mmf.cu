#include "ggml.h"
#include "mmf.cuh"
#include "mmid.cuh"
#include "unary.cuh"
#include "moe-cache.cuh"

static __forceinline__ int mmf_get_rows_per_block(const int cc) {
    if (GGML_CUDA_CC_IS_CDNA(cc)) {
        return MMF_ROWS_PER_BLOCK_CDNA;
    } else {
        return MMF_ROWS_PER_BLOCK;
    }
}

void ggml_cuda_mul_mat_f(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst) {
    GGML_ASSERT(        src1->type == GGML_TYPE_F32);
    GGML_ASSERT(!ids ||  ids->type == GGML_TYPE_I32);
    GGML_ASSERT(         dst->type == GGML_TYPE_F32);


    GGML_TENSOR_BINARY_OP_LOCALS;

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(ne13 == ne3);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));
    GGML_ASSERT(        nb0        == ts_dst);

    const float   * src1_d =       (const float   *) src1->data;
    const int32_t *  ids_d = ids ? (const int32_t *)  ids->data : nullptr;
    float         *  dst_d =       (float         *)  dst->data;

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s11 = src1->nb[1] / ts_src1;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s12 = src1->nb[2] / ts_src1;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s13 = src1->nb[3] / ts_src1;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    const int64_t ids_s0 = ids ? ids->nb[0] / ggml_type_size(ids->type) : 0;
    const int64_t ids_s1 = ids ? ids->nb[1] / ggml_type_size(ids->type) : 0;

    mmf_ids_data ids_info{};
    mmf_ids_data * ids_info_ptr = nullptr;
    ggml_cuda_pool_alloc<int32_t> ids_src_compact_dev;
    ggml_cuda_pool_alloc<int32_t> ids_dst_compact_dev;
    ggml_cuda_pool_alloc<int32_t> expert_bounds_dev;

    // For MUL_MAT_ID the memory layout is different than for MUL_MAT:
    const int64_t ncols_dst          = ids ? ne2  : ne1;
    const int64_t nchannels_dst      = ids ? ne1 : ne2;

    const int64_t stride_col_dst     = ids ? s2   : s1;
    const int64_t stride_col_y       = ids ? s12  : s11;
    const int64_t stride_channel_dst = ids ? s1 : s2;

    int64_t stride_channel_y         = ids ? s11  : s12;
    int64_t nchannels_y              = ids ? ne11 : ne12;

    //mul_mat_id: handle broadcast
    if (ids && nchannels_y == 1) {
        stride_channel_y = 0;
        nchannels_y      = ids->ne[0];
    }

    if (ids && ncols_dst > 16) {
        const int64_t n_expert_used = ids->ne[0];
        const int64_t n_experts     = ne02;
        const int64_t n_tokens      = ne12;
        const int64_t ne_get_rows   = n_tokens * n_expert_used;

        ids_src_compact_dev.alloc(ctx.pool(), ne_get_rows);
        ids_dst_compact_dev.alloc(ctx.pool(), ne_get_rows);
        expert_bounds_dev.alloc(ctx.pool(), n_experts + 1);

        const int si1  = static_cast<int>(ids_s1);
        const int sis1 = static_cast<int>(src1->nb[2] / src1->nb[1]);

        GGML_ASSERT(sis1 > 0);

        ggml_cuda_launch_mm_ids_helper(ctx.pool(), ids_d, ids_src_compact_dev.get(), ids_dst_compact_dev.get(), expert_bounds_dev.get(),
            static_cast<int>(n_experts), static_cast<int>(n_tokens), static_cast<int>(n_expert_used), static_cast<int>(ne11), si1, sis1, /*write_inverse =*/ false, ctx.stream());
        CUDA_CHECK(cudaGetLastError());

        ids_info.ids_src_compact   = ids_src_compact_dev.get();
        ids_info.ids_dst_compact   = ids_dst_compact_dev.get();
        ids_info.expert_bounds_dev = expert_bounds_dev.get();
        ids_info.n_experts         = static_cast<int>(n_experts);
        ids_info.sis1              = sis1;
        ids_info_ptr = &ids_info;
    }

    const int device    = ggml_cuda_get_device();
    const int cc        = ggml_cuda_info().devices[device].cc;
    const int rows_per_block = mmf_get_rows_per_block(cc);

    switch (src0->type) {
        case GGML_TYPE_F32: {
            const float * src0_d = (const float *) src0->data;
            constexpr int vals_per_T = 1;
            mul_mat_f_switch_rows_per_block<float>(
                rows_per_block, src0_d, src1_d, ids_d, dst_d, ne00/vals_per_T, ne01, ncols_dst, s01/vals_per_T, stride_col_y/vals_per_T, stride_col_dst,
                ids_s0, ids_s1, ne02, nchannels_y, nchannels_dst, s02/vals_per_T, stride_channel_y, stride_channel_dst,
                ne03, ne3, s03/vals_per_T, s13, s3, ctx.stream(), ids_info_ptr);
        } break;
        case GGML_TYPE_F16: {
            const half2 * src0_d = (const half2 *) src0->data;
            constexpr int vals_per_T = 2;
            mul_mat_f_switch_rows_per_block<half2>(
                rows_per_block, src0_d, src1_d, ids_d, dst_d, ne00/vals_per_T, ne01, ncols_dst, s01/vals_per_T, stride_col_y/vals_per_T, stride_col_dst,
                ids_s0, ids_s1, ne02, nchannels_y, nchannels_dst, s02/vals_per_T, stride_channel_y, stride_channel_dst,
                ne03, ne3, s03/vals_per_T, s13, s3, ctx.stream(), ids_info_ptr);
        } break;
        case GGML_TYPE_BF16: {
            const nv_bfloat162 * src0_d = (const nv_bfloat162 *) src0->data;
            constexpr int vals_per_T = 2;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
            // A narrow HC projection underfills SM86 and Blackwell with 32 output
            // rows per block. Halve the tile without changing the dot reduction.
            const bool narrow_hc = (cc == 860 && ampere_mma_available(cc)) ||
                                   (cc == GGML_CUDA_CC_BLACKWELL && blackwell_mma_available(cc));
            if (!ids && narrow_hc &&
                    ne00 == 10240 && ne01 == 320 && ne02*ne03 == 1 && ne12*ne13 == 1 &&
                    ncols_dst >= 2 && ncols_dst <= 4 &&
                    ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst)) {
                const auto narrow = [&](auto columns) {
                    mul_mat_f_cuda<nv_bfloat162, 16, decltype(columns)::value>(
                        src0_d, src1_d, nullptr, dst_d, ne00/2, ne01, ncols_dst, s01/2, stride_col_y/2,
                        stride_col_dst, 0, 0, ne02, nchannels_y, nchannels_dst, s02/2,
                        stride_channel_y, stride_channel_dst, ne03, ne3, s03/2, s13, s3, ctx.stream(), nullptr);
                };
                switch (ncols_dst) {
                    case 2: narrow(std::integral_constant<int, 2>{}); break;
                    case 3: narrow(std::integral_constant<int, 3>{}); break;
                    case 4: narrow(std::integral_constant<int, 4>{}); break;
                }
                break;
            }
#endif
            mul_mat_f_switch_rows_per_block<nv_bfloat162>(
                rows_per_block, src0_d, src1_d, ids_d, dst_d, ne00/vals_per_T, ne01, ncols_dst, s01/vals_per_T, stride_col_y/vals_per_T, stride_col_dst,
                ids_s0, ids_s1, ne02, nchannels_y, nchannels_dst, s02/vals_per_T, stride_channel_y, stride_channel_dst,
                ne03, ne3, s03/vals_per_T, s13, s3, ctx.stream(), ids_info_ptr);
        } break;
        default:
            GGML_ABORT("unsupported type: %s", ggml_type_name(src0->type));
    }
}

bool ggml_cuda_should_use_mmf(enum ggml_type type, int cc, int warp_size, const int64_t * src0_ne,
        const size_t * src0_nb, const int src1_ncols, bool mul_mat_id) {
    if (ggml_is_quantized(type)) {
        return false;
    }

    const size_t ts = ggml_type_size(type);
    if (src0_ne[0] % (warp_size * (4/ts)) != 0) {
        return false;
    }

    if (src0_nb[0] != ts) {
        return false;
    }

    // Pointers not aligned to the size of half2/nv_bfloat162/float2 would result in a crash:
    for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
        if (src0_nb[i] % (2*ts) != 0) {
            return false;
        }
    }
    if (src0_ne[1] % mmf_get_rows_per_block(cc) != 0) {
        return false;
    }

    if (GGML_CUDA_CC_IS_CDNA3(cc) && type == GGML_TYPE_BF16) {
        return false;
    }

    if (mul_mat_id) {
        if (src0_ne[1] <= 1024 && src1_ncols > 512) {
            return false;
        } else if(src0_ne[1] > 1024 && src1_ncols > 128) {
            return false;
        }
    } else {
        if (GGML_CUDA_CC_IS_RDNA3_0(cc) && src1_ncols > 8) {
            return false;
        } else if (GGML_CUDA_CC_IS_CDNA2(cc) && (type == GGML_TYPE_F16 || type == GGML_TYPE_BF16)) {
            //TODO: truse CDNA2 as CDNA1, tune the perf when CDNA2 is available.
            return false;
        } else if (GGML_CUDA_CC_IS_CDNA1(cc) && (type == GGML_TYPE_F16 || type == GGML_TYPE_BF16)) {
            return false;
        } else if (src1_ncols > 16) {
            return false;
        }
    }

    switch (type) {
        case GGML_TYPE_F32:
            return ampere_mma_available(cc) || amd_mfma_available(cc);
        case GGML_TYPE_F16:
            return volta_mma_available(cc) || turing_mma_available(cc) || amd_wmma_available(cc) || amd_mfma_available(cc);
        case GGML_TYPE_BF16:
            return ampere_mma_available(cc) || amd_wmma_available(cc) || amd_mfma_available(cc);
        default:
            return false;
    }
}

namespace {

template <typename T, int nwarps>
__launch_bounds__(32 * nwarps, 1)
static __global__ void mul_mat_f_moe_gate_up_glu_kernel(
        const T * __restrict__ x_up, const T * __restrict__ x_gate,
        const float * __restrict__ y, const int32_t * __restrict__ ids, float * __restrict__ dst,
        const int ncols, const int n_experts,
        const int stride_row_u, const int stride_exp_u,
        const int stride_row_g, const int stride_exp_g,
        const int stride_channel_y, const int stride_channel_dst, const int stride_col_id,
        const ggml_glu_op glu_op, const float glu_alpha, const float glu_limit) {
#if defined(TURING_MMA_AVAILABLE) && !defined(VOLTA_MMA_AVAILABLE) && !defined(AMD_WMMA_AVAILABLE) && !defined(AMD_MFMA_AVAILABLE)
    typedef tile<16, 8, T>     tile_A;
    typedef tile<8,  8, T>     tile_B;
    typedef tile<16, 8, float> tile_C;
    if constexpr (!tile_A::supported() || !tile_B::supported() || !tile_C::supported()) {
        NO_DEVICE_CODE;
        return;
    }
    constexpr int warp_size = 32;
    constexpr int rows_per_block = 16;
    constexpr int tile_k_padded = warp_size + mmf_get_padding();

    const int row0 = blockIdx.x * rows_per_block;
    const int slot = blockIdx.y;
    const int expert_idx = ids[slot * stride_col_id];

    if (expert_idx < 0 || expert_idx >= n_experts) {
        if (threadIdx.y == 0 && threadIdx.x < rows_per_block) {
            dst[int64_t(slot) * stride_channel_dst + row0 + threadIdx.x] = 0.0f;
        }
        return;
    }

    x_up   += int64_t(expert_idx) * stride_exp_u + int64_t(row0) * stride_row_u;
    x_gate += int64_t(expert_idx) * stride_exp_g + int64_t(row0) * stride_row_g;

    extern __shared__ char data_mmv[];
    T * tile_xy = (T *) data_mmv + threadIdx.y * (tile_A::I * tile_k_padded);

    tile_C C_g;
    tile_C C_u;

    for (int col = threadIdx.y * warp_size + threadIdx.x; col < ncols; col += nwarps * warp_size) {
        tile_B B[warp_size / tile_B::J];
        ggml_cuda_syncwarp();
        {
            const float2 tmp = *(const float2 *) &y[int64_t(slot) * stride_channel_y + 2 * col];
            tile_xy[threadIdx.x] = ggml_cuda_cast<T>(tmp);
#pragma unroll
            for (int j0 = 1; j0 < tile_B::I; ++j0) {
                tile_xy[j0 * tile_k_padded + threadIdx.x] = ggml_cuda_cast<T>(make_float2(0.0f, 0.0f));
            }
        }
        ggml_cuda_syncwarp();
#pragma unroll
        for (int k0 = 0; k0 < warp_size; k0 += tile_B::J) {
            load_ldmatrix(B[k0 / tile_B::J], tile_xy + k0, tile_k_padded);
        }

        ggml_cuda_syncwarp();
#pragma unroll
        for (int i = 0; i < tile_A::I; ++i) {
            tile_xy[i * tile_k_padded + threadIdx.x] = x_gate[int64_t(i) * stride_row_g + col];
        }
        ggml_cuda_syncwarp();
#pragma unroll
        for (int k0 = 0; k0 < warp_size; k0 += tile_A::J) {
            tile_A A;
            load_ldmatrix(A, tile_xy + k0, tile_k_padded);
            mma(C_g, A, B[k0 / tile_A::J]);
        }

        ggml_cuda_syncwarp();
#pragma unroll
        for (int i = 0; i < tile_A::I; ++i) {
            tile_xy[i * tile_k_padded + threadIdx.x] = x_up[int64_t(i) * stride_row_u + col];
        }
        ggml_cuda_syncwarp();
#pragma unroll
        for (int k0 = 0; k0 < warp_size; k0 += tile_A::J) {
            tile_A A;
            load_ldmatrix(A, tile_xy + k0, tile_k_padded);
            mma(C_u, A, B[k0 / tile_A::J]);
        }
    }

    float * buf_iw = (float *) data_mmv;
    constexpr int kiw = nwarps * rows_per_block + mmf_get_padding();

    if (nwarps > 1) {
        __syncthreads();
    } else {
        ggml_cuda_syncwarp();
    }
#pragma unroll
    for (int l = 0; l < tile_C::ne; ++l) {
        if (tile_C::get_j(l) == 0) {
            const int i = threadIdx.y * rows_per_block + tile_C::get_i(l);
            buf_iw[0 * kiw + i] = C_g.x[l];
            buf_iw[1 * kiw + i] = C_u.x[l];
        }
    }
    if (nwarps > 1) {
        __syncthreads();
    } else {
        ggml_cuda_syncwarp();
    }

    if (threadIdx.y == 0 && threadIdx.x < rows_per_block) {
        float sum_g = 0.0f;
        float sum_u = 0.0f;
#pragma unroll
        for (int i0 = 0; i0 < nwarps * rows_per_block; i0 += rows_per_block) {
            sum_g += buf_iw[0 * kiw + i0 + threadIdx.x];
            sum_u += buf_iw[1 * kiw + i0 + threadIdx.x];
        }
        float out = 0.0f;
        switch (glu_op) {
            case GGML_GLU_OP_SWIGLU:
                out = ggml_cuda_op_silu_single(sum_g) * sum_u;
                break;
            case GGML_GLU_OP_GEGLU:
                out = ggml_cuda_op_gelu_single(sum_g) * sum_u;
                break;
            case GGML_GLU_OP_SWIGLU_OAI:
                out = ggml_cuda_op_swiglu_oai_single(sum_g, sum_u, glu_alpha, glu_limit);
                break;
            case GGML_GLU_OP_SWIGLU_CLAMP:
                out = ggml_cuda_op_swiglu_clamp_single(sum_g, sum_u, glu_limit);
                break;
            default:
                break;
        }
        dst[int64_t(slot) * stride_channel_dst + row0 + threadIdx.x] = out;
    }
#else
    GGML_UNUSED_VARS(x_up, x_gate, y, ids, dst, ncols, n_experts,
        stride_row_u, stride_exp_u, stride_row_g, stride_exp_g,
        stride_channel_y, stride_channel_dst, stride_col_id, glu_op, glu_alpha, glu_limit);
    NO_DEVICE_CODE;
#endif
}

template <typename T, int nwarps, int slot_groups, bool has_scale_flat>
__launch_bounds__(32 * nwarps * slot_groups, 1)
static __global__ void mul_mat_f_moe_down_reduce_kernel(
        const T * __restrict__ x_base, const float * __restrict__ y,
        const int32_t * __restrict__ ids,
        const float * __restrict__ expert_scale, const float * __restrict__ weights,
        float * __restrict__ dst,
        const int ncols, const int n_experts, const int n_expert_used,
        const int stride_row, const int stride_channel_x, const int stride_channel_y,
        const int stride_col_id) {
#if defined(TURING_MMA_AVAILABLE) && !defined(VOLTA_MMA_AVAILABLE) && !defined(AMD_WMMA_AVAILABLE) && !defined(AMD_MFMA_AVAILABLE)
    typedef tile<16, 8, T>     tile_A;
    typedef tile<8,  8, T>     tile_B;
    typedef tile<16, 8, float> tile_C;
    if constexpr (!tile_A::supported() || !tile_B::supported() || !tile_C::supported()) {
        NO_DEVICE_CODE;
        return;
    }
    constexpr int warp_size = 32;
    constexpr int rows_per_block = 16;
    constexpr int tile_k_padded = warp_size + mmf_get_padding();
    constexpr int kiw = nwarps * rows_per_block + mmf_get_padding();

    const int row0    = blockIdx.x * rows_per_block;
    const int grp     = threadIdx.y / nwarps;
    const int w_local = threadIdx.y % nwarps;

    extern __shared__ char data_mmv[];
    T * tile_xy = (T *) data_mmv + threadIdx.y * (tile_A::I * tile_k_padded);
    float * buf_iw = (float *) (data_mmv + (nwarps * slot_groups) * (tile_A::I * tile_k_padded) * sizeof(T));

    for (int slot = grp; slot < n_expert_used; slot += slot_groups) {
        const int expert_idx = ids[slot * stride_col_id];
        tile_C C;
        if (expert_idx >= 0 && expert_idx < n_experts) {
            const T * x = x_base + int64_t(expert_idx) * stride_channel_x + int64_t(row0) * stride_row;
            for (int col = w_local * warp_size + threadIdx.x; col < ncols; col += nwarps * warp_size) {
                tile_A A[warp_size / tile_A::J];
                ggml_cuda_syncwarp();
#pragma unroll
                for (int i = 0; i < tile_A::I; ++i) {
                    tile_xy[i * tile_k_padded + threadIdx.x] = x[int64_t(i) * stride_row + col];
                }
                ggml_cuda_syncwarp();
#pragma unroll
                for (int k0 = 0; k0 < warp_size; k0 += tile_A::J) {
                    load_ldmatrix(A[k0 / tile_A::J], tile_xy + k0, tile_k_padded);
                }

                ggml_cuda_syncwarp();
                {
                    const float2 tmp = *(const float2 *) &y[int64_t(slot) * stride_channel_y + 2 * col];
                    tile_xy[threadIdx.x] = ggml_cuda_cast<T>(tmp);
#pragma unroll
                    for (int j0 = 1; j0 < tile_B::I; ++j0) {
                        tile_xy[j0 * tile_k_padded + threadIdx.x] = ggml_cuda_cast<T>(make_float2(0.0f, 0.0f));
                    }
                }
                ggml_cuda_syncwarp();
#pragma unroll
                for (int k0 = 0; k0 < warp_size; k0 += tile_B::J) {
                    tile_B B;
                    load_ldmatrix(B, tile_xy + k0, tile_k_padded);
                    mma(C, A[k0 / tile_B::J], B);
                }
            }
        }
#pragma unroll
        for (int l = 0; l < tile_C::ne; ++l) {
            if (tile_C::get_j(l) == 0) {
                const int i = w_local * rows_per_block + tile_C::get_i(l);
                buf_iw[slot * kiw + i] = C.x[l];
            }
        }
    }

    if (nwarps * slot_groups > 1) {
        __syncthreads();
    } else {
        ggml_cuda_syncwarp();
    }

    if (threadIdx.y == 0 && threadIdx.x < rows_per_block) {
        float total = 0.0f;
        for (int slot = 0; slot < n_expert_used; ++slot) {
            float sum = 0.0f;
#pragma unroll
            for (int i0 = 0; i0 < nwarps * rows_per_block; i0 += rows_per_block) {
                sum += buf_iw[slot * kiw + i0 + threadIdx.x];
            }
            const float sc = has_scale_flat ? expert_scale[slot] : 1.0f;
            const float term = __fmul_rn(__fmul_rn(sum, sc), weights[slot]);
            total = slot == 0 ? term : __fadd_rn(total, term);
        }
        dst[row0 + threadIdx.x] = total;
    }
#else
    GGML_UNUSED_VARS(x_base, y, ids, expert_scale, weights, dst,
        ncols, n_experts, n_expert_used, stride_row, stride_channel_x, stride_channel_y, stride_col_id);
    NO_DEVICE_CODE;
#endif
}

static int mmf_best_nwarps(const int cc, const int warp_size, const int64_t ncols_x) {
    int64_t nwarps_best = 1;
    int64_t niter_best  = (ncols_x + warp_size * 2 - 1) / (warp_size * 2);
    const int64_t max_block_size = mmf_get_max_block_size(cc);
    for (int64_t nwarps = 2; nwarps <= max_block_size / warp_size; ++nwarps) {
        const int64_t niter = (ncols_x + nwarps * warp_size * 2 - 1) / (nwarps * warp_size * 2);
        if (niter < niter_best) {
            niter_best  = niter;
            nwarps_best = nwarps;
        }
    }
    return (int) nwarps_best;
}

} // namespace

bool ggml_cuda_mul_mat_f_moe_gate_up_glu(ggml_backend_cuda_context & ctx,
        const ggml_tensor * up_w, const ggml_tensor * gate_w,
        const ggml_tensor * src1, const ggml_tensor * ids,
        const ggml_glu_op glu_op, const float glu_alpha, const float glu_limit, ggml_tensor * dst) {
    if (!up_w || !gate_w || !src1 || !ids || !dst) {
        return false;
    }
    if (glu_op != GGML_GLU_OP_SWIGLU && glu_op != GGML_GLU_OP_GEGLU &&
            glu_op != GGML_GLU_OP_SWIGLU_OAI && glu_op != GGML_GLU_OP_SWIGLU_CLAMP) {
        return false;
    }
    const bool is_bf16 = up_w->type == GGML_TYPE_BF16 && up_w->nb[0] == sizeof(nv_bfloat16);
    const bool is_f16  = up_w->type == GGML_TYPE_F16  && up_w->nb[0] == sizeof(half);
    if ((!is_bf16 && !is_f16) || gate_w->type != up_w->type || gate_w->nb[0] != up_w->nb[0] ||
            src1->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 || dst->type != GGML_TYPE_F32 ||
            !ggml_are_same_shape(up_w, gate_w)) {
        return false;
    }
    const int device    = ggml_cuda_get_device();
    const int cc        = ggml_cuda_info().devices[device].cc;
    const int warp_size = ggml_cuda_info().devices[device].warp_size;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || !turing_mma_available(cc) || warp_size != 32 ||
            (is_bf16 && !ampere_mma_available(cc))) {
        return false;
    }
    ggml_moe_cache_route_table route;
    if (ggml_moe_cache_route_find(up_w->data, route) || ggml_moe_cache_route_find(gate_w->data, route)) {
        return false;
    }
    const int64_t ncols_x       = up_w->ne[0] / 2;
    const int64_t nrows_x       = up_w->ne[1];
    const int64_t n_experts     = up_w->ne[2];
    const int64_t n_expert_used = ids->ne[0];
    if (n_expert_used < 1 || n_expert_used > 65535 ||
            nrows_x % 16 != 0 || up_w->ne[0] % 64 != 0 || up_w->ne[3] != 1 ||
            src1->ne[0] != up_w->ne[0] || src1->ne[2] != 1 || src1->ne[3] != 1 ||
            (src1->ne[1] != 1 && src1->ne[1] != n_expert_used) ||
            ids->ne[1] != 1 || ids->ne[2] != 1 || ids->ne[3] != 1 ||
            dst->ne[0] != nrows_x || dst->ne[1] != n_expert_used || dst->ne[2] != 1 || dst->ne[3] != 1 ||
            src1->nb[0] != sizeof(float) || ids->nb[0] != sizeof(int32_t) || !ggml_is_contiguous(dst) ||
            (uintptr_t) up_w->data % 4 != 0 || (uintptr_t) gate_w->data % 4 != 0 ||
            up_w->nb[1] % 4 != 0 || up_w->nb[2] % 4 != 0 || gate_w->nb[1] % 4 != 0 || gate_w->nb[2] % 4 != 0 ||
            (uintptr_t) src1->data % 8 != 0 || (src1->nb[1] & 7) != 0) {
        return false;
    }

    const size_t ts = ggml_type_size(up_w->type);
    const int64_t s01_u = up_w->nb[1] / (2 * ts);
    const int64_t s02_u = up_w->nb[2] / (2 * ts);
    const int64_t s01_g = gate_w->nb[1] / (2 * ts);
    const int64_t s02_g = gate_w->nb[2] / (2 * ts);
    const int64_t stride_channel_y   = src1->ne[1] == 1 ? 0 : (src1->nb[1] / sizeof(float));
    const int64_t stride_channel_dst = dst->nb[1] / sizeof(float);
    const int64_t stride_col_id      = ids->nb[0] / sizeof(int32_t);
    if (std::max({s01_u, s02_u, s01_g, s02_g, stride_channel_y, stride_channel_dst}) > INT_MAX) {
        return false;
    }

    const int nwarps = mmf_best_nwarps(cc, warp_size, ncols_x);
    const int nbytes_iter = nwarps * 16 * (warp_size + mmf_get_padding(cc)) * 4;
    const int nbytes_comb = 2 * (nwarps * 16 + mmf_get_padding(cc)) * 4;
    const int nbytes_shared = std::max(nbytes_iter, nbytes_comb);
    const dim3 grid((unsigned) (nrows_x / 16), (unsigned) n_expert_used, 1);
    const dim3 block(32, (unsigned) nwarps, 1);

    auto launch = [&](auto type_tag) {
        using T = decltype(type_tag);
        auto run = [&](auto nw_tag) {
            constexpr int NW = decltype(nw_tag)::value;
            mul_mat_f_moe_gate_up_glu_kernel<T, NW><<<grid, block, nbytes_shared, ctx.stream()>>>(
                (const T *) up_w->data, (const T *) gate_w->data,
                (const float *) src1->data, (const int32_t *) ids->data, (float *) dst->data,
                (int) ncols_x, (int) n_experts,
                (int) s01_u, (int) s02_u, (int) s01_g, (int) s02_g,
                (int) stride_channel_y, (int) stride_channel_dst, (int) stride_col_id,
                glu_op, glu_alpha, glu_limit);
        };
        switch (nwarps) {
            case 1: run(std::integral_constant<int, 1>{}); break;
            case 2: run(std::integral_constant<int, 2>{}); break;
            case 3: run(std::integral_constant<int, 3>{}); break;
            case 4: run(std::integral_constant<int, 4>{}); break;
            case 5: run(std::integral_constant<int, 5>{}); break;
            case 6: run(std::integral_constant<int, 6>{}); break;
            case 7: run(std::integral_constant<int, 7>{}); break;
            case 8: run(std::integral_constant<int, 8>{}); break;
            default: GGML_ABORT("fatal error");
        }
    };
    if (is_bf16) {
        launch(nv_bfloat162{});
    } else {
        launch(half2{});
    }
    return true;
}

bool ggml_cuda_mul_mat_f_moe_down_reduce(ggml_backend_cuda_context & ctx,
        const ggml_tensor * down_w, const ggml_tensor * down_x, const ggml_tensor * down_ids,
        const ggml_tensor * expert_scale, const ggml_tensor * weights, ggml_tensor * dst) {
    if (!down_w || !down_x || !down_ids || !weights || !dst) {
        return false;
    }
    const bool is_bf16 = down_w->type == GGML_TYPE_BF16 && down_w->nb[0] == sizeof(nv_bfloat16);
    const bool is_f16  = down_w->type == GGML_TYPE_F16  && down_w->nb[0] == sizeof(half);
    if ((!is_bf16 && !is_f16) ||
            down_x->type != GGML_TYPE_F32 || down_ids->type != GGML_TYPE_I32 ||
            weights->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            (expert_scale != nullptr && (expert_scale->type != GGML_TYPE_F32 || !ggml_is_contiguous(expert_scale))) ||
            !ggml_is_contiguous(weights) || !ggml_is_contiguous(dst)) {
        return false;
    }
    const int device    = ggml_cuda_get_device();
    const int cc        = ggml_cuda_info().devices[device].cc;
    const int warp_size = ggml_cuda_info().devices[device].warp_size;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || !turing_mma_available(cc) || warp_size != 32 ||
            (is_bf16 && !ampere_mma_available(cc))) {
        return false;
    }
    ggml_moe_cache_route_table route;
    if (ggml_moe_cache_route_find(down_w->data, route)) {
        return false;
    }
    const int64_t ncols_x       = down_w->ne[0] / 2;
    const int64_t nrows_x       = down_w->ne[1];
    const int64_t n_experts     = down_w->ne[2];
    const int64_t n_expert_used = down_ids->ne[0];
    if (n_expert_used < 2 || n_expert_used > 16 || nrows_x % 16 != 0 || down_w->ne[0] % 64 != 0 ||
            down_w->ne[3] != 1 || down_x->ne[0] != down_w->ne[0] || down_x->ne[2] != 1 || down_x->ne[3] != 1 ||
            (down_x->ne[1] != 1 && down_x->ne[1] != n_expert_used) ||
            down_ids->ne[1] != 1 || down_ids->ne[2] != 1 || down_ids->ne[3] != 1 ||
            weights->ne[0] != 1 || weights->ne[1] != n_expert_used || weights->ne[2] != 1 || weights->ne[3] != 1 ||
            (expert_scale != nullptr && (expert_scale->ne[0] != 1 || expert_scale->ne[1] != n_expert_used || expert_scale->ne[2] != 1 || expert_scale->ne[3] != 1)) ||
            dst->ne[0] != nrows_x || dst->ne[1] != 1 || dst->ne[2] != 1 || dst->ne[3] != 1 ||
            down_x->nb[0] != sizeof(float) || down_ids->nb[0] != sizeof(int32_t) ||
            (uintptr_t) down_w->data % 4 != 0 || down_w->nb[1] % 4 != 0 || down_w->nb[2] % 4 != 0 ||
            (uintptr_t) down_x->data % 8 != 0 || (down_x->nb[1] & 7) != 0) {
        return false;
    }

    const size_t ts = ggml_type_size(down_w->type);
    const int64_t s01 = down_w->nb[1] / (2 * ts);
    const int64_t s02 = down_w->nb[2] / (2 * ts);
    const int64_t stride_channel_y = down_x->ne[1] == 1 ? 0 : (down_x->nb[1] / sizeof(float));
    const int64_t stride_col_id    = down_ids->nb[0] / sizeof(int32_t);
    if (std::max({s01, s02, stride_channel_y}) > INT_MAX) {
        return false;
    }

    const int nwarps = mmf_best_nwarps(cc, warp_size, ncols_x);
    const int nbytes_comb = (int) n_expert_used * (nwarps * 16 + mmf_get_padding(cc)) * 4;
    const int smpb = (int) ggml_cuda_info().devices[device].smpb;
    const int nbytes_tile_1 = nwarps * 16 * (warp_size + mmf_get_padding(cc)) * 4;
    const int slot_groups = (nwarps <= 4 && n_expert_used >= 2 && (2 * nbytes_tile_1 + nbytes_comb) <= smpb) ? 2 : 1;
    const int nbytes_shared = slot_groups * nbytes_tile_1 + nbytes_comb;
    if (nbytes_shared > smpb) {
        return false;
    }
    const dim3 grid((unsigned) (nrows_x / 16), 1, 1);
    const dim3 block(32, (unsigned) (nwarps * slot_groups), 1);
    const float * scale_d = expert_scale ? (const float *) expert_scale->data : nullptr;

    auto launch = [&](auto type_tag) {
        using T = decltype(type_tag);
        auto run = [&](auto nw_tag, auto sg_tag, auto sc_tag) {
            constexpr int NW = decltype(nw_tag)::value;
            constexpr int SG = decltype(sg_tag)::value;
            constexpr bool SC = decltype(sc_tag)::value;
            mul_mat_f_moe_down_reduce_kernel<T, NW, SG, SC><<<grid, block, nbytes_shared, ctx.stream()>>>(
                (const T *) down_w->data, (const float *) down_x->data, (const int32_t *) down_ids->data,
                scale_d, (const float *) weights->data, (float *) dst->data,
                (int) ncols_x, (int) n_experts, (int) n_expert_used,
                (int) s01, (int) s02, (int) stride_channel_y, (int) stride_col_id);
        };
        auto run_sg = [&](auto nw_tag) {
            if (slot_groups == 2) {
                if (scale_d) { run(nw_tag, std::integral_constant<int, 2>{}, std::true_type{}); }
                else         { run(nw_tag, std::integral_constant<int, 2>{}, std::false_type{}); }
            } else {
                if (scale_d) { run(nw_tag, std::integral_constant<int, 1>{}, std::true_type{}); }
                else         { run(nw_tag, std::integral_constant<int, 1>{}, std::false_type{}); }
            }
        };
        switch (nwarps) {
            case 1: run_sg(std::integral_constant<int, 1>{}); break;
            case 2: run_sg(std::integral_constant<int, 2>{}); break;
            case 3: run_sg(std::integral_constant<int, 3>{}); break;
            case 4: run_sg(std::integral_constant<int, 4>{}); break;
            case 5: run_sg(std::integral_constant<int, 5>{}); break;
            case 6: run_sg(std::integral_constant<int, 6>{}); break;
            case 7: run_sg(std::integral_constant<int, 7>{}); break;
            case 8: run_sg(std::integral_constant<int, 8>{}); break;
            default: GGML_ABORT("fatal error");
        }
    };
    if (is_bf16) {
        launch(nv_bfloat162{});
    } else {
        launch(half2{});
    }
    return true;
}
