#include "common.cuh"
#include "mmq.cuh"
#include "quantize.cuh"
#include "mmid.cuh"
#include "mmq-nvfp4-tma.cuh"
#include "mmq-q8-async.cuh"

#include <cstdint>
#include <cstdlib>
#include <cctype>

static void ggml_cuda_mul_mat_q_switch_type(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream, const ggml_prec prec_src1) {
    switch (args.type_x) {
        case GGML_TYPE_Q1_0:
            mul_mat_q_case<GGML_TYPE_Q1_0>(ctx, args, stream);
            break;
        case GGML_TYPE_Q2_0:
            mul_mat_q_case<GGML_TYPE_Q2_0>(ctx, args, stream);
            break;
        case GGML_TYPE_Q2_0_G128:
            mul_mat_q_case<GGML_TYPE_Q2_0_G128>(ctx, args, stream);
            break;
#if !defined(GGML_USE_HIP)
        case GGML_TYPE_PTQ1_0:
            mul_mat_q_case<GGML_TYPE_PTQ1_0>(ctx, args, stream);
            break;
#endif
        case GGML_TYPE_Q4_0:
            mul_mat_q_case<GGML_TYPE_Q4_0>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_1:
            mul_mat_q_case<GGML_TYPE_Q4_1>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_0:
            mul_mat_q_case<GGML_TYPE_Q5_0>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_1:
            mul_mat_q_case<GGML_TYPE_Q5_1>(ctx, args, stream);
            break;
        case GGML_TYPE_Q8_0:
            mul_mat_q_case<GGML_TYPE_Q8_0>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_A32:
            mul_mat_q_case<GGML_TYPE_Q4_A32>(ctx, args, stream);
            break;
        case GGML_TYPE_Q8_0_G128:
            mul_mat_q_case<GGML_TYPE_Q8_0_G128>(ctx, args, stream);
            break;
// -----------------------------------------------------------------------
        case GGML_TYPE_Q2_K:
            mul_mat_q_case<GGML_TYPE_Q2_K>(ctx, args, stream);
            break;
        case GGML_TYPE_Q3_K:
            mul_mat_q_case<GGML_TYPE_Q3_K>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_K:
            mul_mat_q_case<GGML_TYPE_Q4_K>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_K:
            mul_mat_q_case<GGML_TYPE_Q5_K>(ctx, args, stream);
            break;
        case GGML_TYPE_Q6_K:
            mul_mat_q_case<GGML_TYPE_Q6_K>(ctx, args, stream);
            break;
// -----------------------------------------------------------------------
        case GGML_TYPE_IQ1_S:
            mul_mat_q_case<GGML_TYPE_IQ1_S>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_XXS:
            mul_mat_q_case<GGML_TYPE_IQ2_XXS>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_XS:
            mul_mat_q_case<GGML_TYPE_IQ2_XS>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_S:
            mul_mat_q_case<GGML_TYPE_IQ2_S>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ3_XXS:
            mul_mat_q_case<GGML_TYPE_IQ3_XXS>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ3_S:
            mul_mat_q_case<GGML_TYPE_IQ3_S>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ4_XS:
            mul_mat_q_case<GGML_TYPE_IQ4_XS>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ4_NL:
            mul_mat_q_case<GGML_TYPE_IQ4_NL>(ctx, args, stream);
            break;
// -----------------------------------------------------------------------
        case GGML_TYPE_MXFP4:
            // src1 at Q4 uses the native FP4 instructions, which are Blackwell-only
            if (prec_src1 == GGML_PREC_Q4) {
                mul_mat_q_case<GGML_TYPE_MXFP4, GGML_PREC_Q4>(ctx, args, stream);
                break;
            }
            mul_mat_q_case<GGML_TYPE_MXFP4>(ctx, args, stream);
            break;
        case GGML_TYPE_NVFP4:
            if (prec_src1 == GGML_PREC_Q4) {
                mul_mat_q_case<GGML_TYPE_NVFP4, GGML_PREC_Q4>(ctx, args, stream);
                break;
            }
            mul_mat_q_case<GGML_TYPE_NVFP4>(ctx, args, stream);
            break;
        default:
            GGML_ABORT("fatal error");
            break;
    }
}

static ggml_prec ggml_cuda_mmq_get_prec_src1(const ggml_tensor * src0, const ggml_tensor * dst, int cc) {
    static const ggml_prec override_prec = [] {
        const char * env = std::getenv("GGML_CUDA_MMQ_PREC");
        if (!env) {
            return GGML_PREC_UNDEFINED;
        }
        std::string value(env);
        for (char & c : value) {
            c = std::tolower(static_cast<unsigned char>(c));
        }
        if (value == "q4") { return GGML_PREC_Q4; }
        if (value == "q8") { return GGML_PREC_Q8; }
        if (value != "auto") {
            GGML_LOG_WARN("GGML_CUDA_MMQ_PREC: unknown value '%s'; using graph precision\n", env);
        }
        return GGML_PREC_UNDEFINED;
    }();
    const ggml_prec prec = override_prec != GGML_PREC_UNDEFINED ? override_prec :
        static_cast<ggml_prec>(ggml_get_op_params_i32(dst, 3));
    GGML_ASSERT(prec == GGML_PREC_UNDEFINED || prec == GGML_PREC_Q8 || prec == GGML_PREC_Q4);
    const bool can_use_q4 = (src0->type == GGML_TYPE_NVFP4 || src0->type == GGML_TYPE_MXFP4) &&
        blackwell_mma_available(cc);
    return prec == GGML_PREC_Q8 || !can_use_q4 ? GGML_PREC_Q8 : GGML_PREC_Q4;
}

static void ggml_cuda_mul_mat_q_impl(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src0_pair,
        const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst, ggml_tensor * dst_pair,
        bool fuse_swiglu = false) {
    GGML_ASSERT(        src1->type == GGML_TYPE_F32);
    GGML_ASSERT(        dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(!ids || ids->type  == GGML_TYPE_I32); // Optional, used for batched GGML_MUL_MAT_ID.
    GGML_ASSERT((src0_pair == nullptr) == (dst_pair == nullptr));
    GGML_ASSERT(!src0_pair || (src0_pair->type == src0->type && dst_pair->type == dst->type));
    GGML_ASSERT(!src0_pair || (ggml_are_same_shape(src0_pair, src0) && ggml_are_same_stride(src0_pair, src0)));
    GGML_ASSERT(!dst_pair || (ggml_are_same_shape(dst_pair, dst) && ggml_are_same_stride(dst_pair, dst)));

    GGML_TENSOR_BINARY_OP_LOCALS;

    cudaStream_t stream = ctx.stream();
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(        nb0        == ts_dst);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));

    const char  * src0_d = (const char  *) src0->data;
    const float * src1_d = (const float *) src1->data;
    float       *  dst_d = (float       *)  dst->data;

    // If a weight tensor is a temporary compute buffer, clear any potential padding.
    for (const ggml_tensor * weight : {src0, src0_pair}) {
        if (weight && ggml_backend_buffer_get_usage(weight->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
            const size_t size_data  = ggml_nbytes(weight);
            const size_t size_alloc = ggml_backend_buffer_get_alloc_size(weight->buffer, weight);
            if (size_alloc > size_data) {
                GGML_ASSERT(ggml_is_contiguously_allocated(weight));
                GGML_ASSERT(!weight->view_src);
                CUDA_CHECK(cudaMemsetAsync((char *) weight->data + size_data, 0, size_alloc - size_data, stream));
            }
        }
    }

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    const ggml_prec prec_src1 = ggml_cuda_mmq_get_prec_src1(src0, dst, cc);

    const bool use_native_fp4 = prec_src1 == GGML_PREC_Q4;
    const size_t y_block_size       = use_native_fp4 ? sizeof(block_fp4_mmq) : sizeof(block_q8_1_mmq);
    const size_t y_values_per_block = use_native_fp4 ? QK_FP4_MMQ            : QK8_1_MMQ;

    if (!ids) {
        const size_t nbytes_src1_q8_1 = ne13*ne12 * ne11*ne10_padded * y_block_size/y_values_per_block +
            GGML_CUDA_MMQ_MAX_J * sizeof(block_q8_1_mmq);
        ggml_cuda_pool_alloc<char> src1_q8_1_pool(ctx.pool());
        char * src1_q8_1 = nullptr;
        bool quantize_src1 = true;
#if !defined(GGML_USE_HIP)
        auto reuse = src0->type == GGML_TYPE_Q8_0_G128 ? ctx.mmq_q8_reuse_requests.find(src1) :
                                                         ctx.mmq_q8_reuse_requests.end();
        if (reuse != ctx.mmq_q8_reuse_requests.end()) {
            auto & storage = ctx.mmq_q8_activations[ctx.curr_stream_no];
            if (storage.bytes < nbytes_src1_q8_1) {
                if (storage.ptr != nullptr) {
                    storage.retired.push_back(storage.ptr);
                }
                CUDA_CHECK(cudaMalloc(&storage.ptr, nbytes_src1_q8_1));
                storage.bytes = nbytes_src1_q8_1;
                storage.source = nullptr;
            }
            src1_q8_1 = storage.ptr;
            quantize_src1 = storage.source != src1;
            storage.source = src1;
            if (--reuse->second == 0) {
                ctx.mmq_q8_reuse_requests.erase(reuse);
            }
        }
#endif
        if (src1_q8_1 == nullptr) {
            src1_q8_1 = src1_q8_1_pool.alloc(nbytes_src1_q8_1);
        }
        ggml_cuda_pool_alloc<float> src1_scale(ctx.pool());
        if (src0->type == GGML_TYPE_NVFP4 && use_native_fp4) {
            src1_scale.alloc(ne13*ne12*ne11 + GGML_CUDA_MMQ_MAX_J);
        }

        if (quantize_src1) {
            const int64_t s11 = src1->nb[1] / ts_src1;
            const int64_t s12 = src1->nb[2] / ts_src1;
            const int64_t s13 = src1->nb[3] / ts_src1;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
            if (fuse_swiglu) {
                GGML_ASSERT(ne10 == ne10_padded);
                quantize_mmq_swiglu_q8_1_cuda(src1, src1_q8_1, mmq_get_q8_1_ds_layout(src0->type), stream);
            } else
#else
            GGML_UNUSED(fuse_swiglu);
#endif
            if (use_native_fp4) {
                static constexpr size_t align_float8 = 32;
                const bool use_aligned_float8 = ggml_cuda_is_aligned(src1, align_float8);
                static_assert(sizeof(block_fp4_mmq) == 4 * sizeof(block_q8_1));
                quantize_mmq_fp4_cuda(src1_d, nullptr, src1_q8_1, src1_scale.ptr, src0->type, use_aligned_float8, ne10, s11, s12, s13, ne10_padded,
                                        ne11, ne12, ne13, stream);

            } else {
                const auto quantize = ggml_cuda_use_wide_q5_mmq(cc, src0, dst) ?
                    quantize_mmq_q8_1_quantized_sum_cuda : quantize_mmq_q8_1_cuda;
                quantize(src1_d, nullptr, src1_q8_1, src0->type, ne10, s11, s12, s13, ne10_padded,
                         ne11, ne12, ne13, stream);
            }
            CUDA_CHECK(cudaGetLastError());
        }

        // Stride depends on quantization format
        const int64_t s12 = use_native_fp4 ?
                                ne11 * ne10_padded * sizeof(block_fp4_mmq) / (QK_FP4_MMQ * sizeof(int)) :
                                ne11 * ne10_padded * sizeof(block_q8_1) / (QK8_1 * sizeof(int));
        const int64_t s13 = ne12*s12;

        const mmq_args args = {
            src0_d, src0->type, reinterpret_cast<const int *>(src1_q8_1), nullptr, nullptr, dst_d,
            src0->type == GGML_TYPE_NVFP4 && use_native_fp4 ? src1_scale.ptr : nullptr,
            ne00, ne01, ne1, s01, ne11, s1,
            ne02, ne12, s02, s12, s2,
            ne03, ne13, s03, s13, s3,
            ne1, ne1};
        ggml_cuda_mul_mat_q_switch_type(ctx, args, stream, prec_src1);
        if (src0_pair) {
            mmq_args pair_args = args;
            pair_args.x   = static_cast<const char *>(src0_pair->data);
            pair_args.dst = static_cast<float *>(dst_pair->data);
            ggml_cuda_mul_mat_q_switch_type(ctx, pair_args, stream, prec_src1);
        }
        return;
    }

    GGML_ASSERT(ne13 == 1);
    GGML_ASSERT(nb12 % nb11 == 0);
    GGML_ASSERT(nb2  % nb1  == 0);

    const int64_t n_expert_used = ids->ne[0];
    const int64_t ne_get_rows = ne12 * n_expert_used;
    GGML_ASSERT(ne1 == n_expert_used);

    ggml_cuda_pool_alloc<int32_t> ids_src1(ctx.pool(), ne_get_rows);
    ggml_cuda_pool_alloc<int32_t> ids_dst(ctx.pool(), ne_get_rows);
    ggml_cuda_pool_alloc<int32_t> expert_bounds(ctx.pool(), ne02 + 1);

    // gate/up activations are broadcast across experts (ne11 == 1): quantize each token once and
    // scatter to its slots. ids_src1 then holds the inverse map (token slot -> compact row).
    const bool dedup_bcast = ne11 == 1 && n_expert_used > 1;

    {
        GGML_ASSERT(ids->nb[0] == ggml_element_size(ids));
        const int si1  = ids->nb[1] / ggml_element_size(ids);
        const int sis1 = nb12 / nb11;

        ggml_cuda_launch_mm_ids_helper(ctx.pool(), (const int32_t *) ids->data, ids_src1.get(), ids_dst.get(), expert_bounds.get(),
            ne02, ne12, n_expert_used, ne11, si1, sis1, /*write_inverse =*/ dedup_bcast, stream);
        CUDA_CHECK(cudaGetLastError());
    }

    // MMQ kernels read a complete final tile. Reserve one maximum-width tile so ragged compact
    // rows remain mapped, including broadcast activations whose expert-axis width (ne11) is 1.
    const size_t nbytes_src1_q8_1 = ne_get_rows*ne10_padded * y_block_size/y_values_per_block +
        GGML_CUDA_MMQ_MAX_J * sizeof(block_q8_1_mmq);
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool(), nbytes_src1_q8_1);
    ggml_cuda_pool_alloc<float> src1_scale(ctx.pool());
    if (src0->type == GGML_TYPE_NVFP4 && use_native_fp4) {
        src1_scale.alloc(ne_get_rows + GGML_CUDA_MMQ_MAX_J);
    }

    const int64_t ne12_flat = 1;
    const int64_t ne13_flat = 1;

    {
        const int64_t s11 = src1->nb[1] / ts_src1;
        const int64_t s12 = src1->nb[2] / ts_src1;
        const int64_t s13 = src1->nb[3] / ts_src1;

        if (use_native_fp4) {
            static constexpr size_t align_float8 = 32;
            const bool use_aligned_float8 = ggml_cuda_is_aligned(src1, align_float8);
            if (dedup_bcast) {
                quantize_scatter_mmq_fp4_cuda(src1_d, ids_src1.get(), src1_q8_1.get(), src1_scale.ptr, src0->type, use_aligned_float8, ne10,
                                        /*stride_token=*/s12, ne10_padded, ne12, ne_get_rows, n_expert_used, stream);
            } else {
                quantize_mmq_fp4_cuda(src1_d, ids_src1.get(), src1_q8_1.get(), src1_scale.ptr, src0->type, use_aligned_float8, ne10, s11, s12, s13,
                                        ne10_padded, ne_get_rows, ne12_flat, ne13_flat, stream);
            }
        } else if (dedup_bcast) {
            quantize_scatter_mmq_q8_1_cuda(src1_d, ids_src1.get(), src1_q8_1.get(), src0->type, ne10,
                                    /*stride_token=*/s12, ne10_padded, ne12, ne_get_rows, n_expert_used, stream);
        } else {
            quantize_mmq_q8_1_cuda(src1_d, ids_src1.get(), src1_q8_1.get(), src0->type, ne10, s11, s12, s13,
                                   ne10_padded, ne_get_rows, ne12_flat, ne13_flat, stream);
        }
        CUDA_CHECK(cudaGetLastError());
    }

    static_assert(QK_FP4_MMQ == 8 * QK_MXFP4, "QK_FP4_MMQ needs to be 8 * QK_MXFP4");
    const int64_t s12 = use_native_fp4 ? ne11 * ne10_padded * sizeof(block_fp4_mmq) / (QK_FP4_MMQ * sizeof(int)) :
                                         ne11 * ne10_padded * sizeof(block_q8_1) / (QK8_1 * sizeof(int));
    const int64_t s13 = ne12*s12;

    // Each expert only sees ne12*n_expert_used/ne02 tokens on average.
    // On RDNA3 and RDNA4 it is faster to pick the tile size against this value instead of ne12.
    int64_t ncols_opt = ne12;
    if (GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4(cc)) {
        ncols_opt = (ne12*n_expert_used + ne02 - 1) / ne02;
    }

    // Note that ne02 is used instead of ne12 because the number of y channels determines the z dimension of the CUDA grid.
    const mmq_args args = {
        src0_d, src0->type, (const int *) src1_q8_1.get(), ids_dst.get(), expert_bounds.get(), dst_d,
        src1_scale.ptr,
        ne00, ne01, ne_get_rows, s01, ne_get_rows, s1,
        ne02, ne02, s02, s12, s2,
        ne03, ne13, s03, s13, s3,
        ne12, ncols_opt};

    ggml_cuda_mul_mat_q_switch_type(ctx, args, stream, prec_src1);

    if (src0_pair) {
        mmq_args pair_args = args;
        pair_args.x   = (const char *) src0_pair->data;
        pair_args.dst = (float *) dst_pair->data;
        ggml_cuda_mul_mat_q_switch_type(ctx, pair_args, stream, prec_src1);
    }
}

void ggml_cuda_mul_mat_q(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        const ggml_tensor * ids, ggml_tensor * dst) {
    ggml_cuda_mul_mat_q_impl(ctx, src0, nullptr, src1, ids, dst, nullptr);
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
void ggml_cuda_mul_mat_q_swiglu(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_mul_mat_q_impl(ctx, dst->src[0], nullptr, dst->src[1], nullptr, dst, nullptr, true);
}
#endif

void ggml_cuda_mul_mat_q_pair(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src0_pair,
        const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst, ggml_tensor * dst_pair) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (ggml_cuda_mmq_get_prec_src1(src0, dst, cc) != ggml_cuda_mmq_get_prec_src1(src0_pair, dst_pair, cc)) {
        // Shared activation preparation cannot represent two different policies.
        ggml_cuda_mul_mat_q_impl(ctx, src0, nullptr, src1, ids, dst, nullptr);
        ggml_cuda_mul_mat_q_impl(ctx, src0_pair, nullptr, src1, ids, dst_pair, nullptr);
        return;
    }
    ggml_cuda_mul_mat_q_impl(ctx, src0, src0_pair, src1, ids, dst, dst_pair);
}

bool ggml_cuda_should_use_mmq(enum ggml_type type, int cc, int64_t ne11, int64_t n_experts) {
#ifdef GGML_CUDA_FORCE_CUBLAS
    return false;
#endif // GGML_CUDA_FORCE_CUBLAS

    bool mmq_supported;

    switch (type) {
#if !defined(GGML_USE_HIP)
        case GGML_TYPE_PTQ1_0:
            mmq_supported = turing_mma_available(cc);
            break;
#endif
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q2_0_G128:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q4_A32:
        case GGML_TYPE_Q8_0_G128:
// -------------------------------------------------
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
// -------------------------------------------------
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ4_NL:
// -------------------------------------------------
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
            mmq_supported = true;
            break;
        default:
            mmq_supported = false;
            break;
    }

    if (!mmq_supported) {
        return false;
    }

    // MMQ tiles require at least 48 KiB per-block shared memory; fall back to BLAS otherwise.
    {
        const int    id    = ggml_cuda_get_device();
        const size_t smpbo = ggml_cuda_info().devices[id].smpbo;
        if (smpbo < 48 * 1024) {
            return false;
        }
    }

#if !defined(GGML_USE_HIP)
    if (type == GGML_TYPE_PTQ1_0) {
        // Keep the packed MMQ path at every batch by default. Allow explicit
        // comparison with the dequantize + cuBLAS fallback.
        static const int64_t max_batch = [] {
            const char * s = getenv("GGML_CUDA_PTQ1_0_MMQ_MAX_BATCH");
            return s ? (int64_t) atoll(s) : (int64_t) MMQ_PTQ1_0_MAX_BATCH_SIZE;
        }();
        return ne11 <= max_batch;
    }
#endif

    if (turing_mma_available(cc)) {
        return true;
    }

    if (ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_DP4A) {
        // for MoE, mmq is faster even without native dp4a
        // TODO: check if cards older than pascal might benefit from this as well
        return cc >= GGML_CUDA_CC_PASCAL && n_experts > 0;
    }

#ifdef GGML_CUDA_FORCE_MMQ
    return true;
#endif //GGML_CUDA_FORCE_MMQ

    if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
        return !fp16_mma_hardware_available(cc) || ne11 < MMQ_DP4A_MAX_BATCH_SIZE;
    }

    if (amd_mfma_available(cc)) {
        // As of ROCM 7.0 rocblas/tensile performs very poorly on CDNA3 and hipblaslt (via ROCBLAS_USE_HIPBLASLT)
        // performs better but is currently suffering from a crash on this architecture.
        // TODO: Revisit when hipblaslt is fixed on CDNA3
        if (GGML_CUDA_CC_IS_CDNA3(cc)) {
            return true;
        }
        if (n_experts > 64 || ne11 <= 128) {
            return true;
        }
        if (type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q4_1 || type == GGML_TYPE_Q5_0 || type == GGML_TYPE_Q5_1) {
            return true;
        }
        if (ne11 <= 256 && (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K)) {
            return true;
        }
        return false;
    }

    if (amd_wmma_available(cc)) {
        if (GGML_CUDA_CC_IS_RDNA3(cc)) {
            // High expert counts are almost always better on MMQ due to
            //     the synchronization overhead in the cuBLAS/hipBLAS path:
            // https://github.com/ggml-org/llama.cpp/pull/18202
            if (n_experts >= 64) {
                return true;
            }

            // For some quantization types MMQ can have lower peak TOPS than hipBLAS
            //     so it's only faster for sufficiently small batch sizes:
            switch (type) {
                case GGML_TYPE_Q2_K:
                    return ne11 <= 128;
                case GGML_TYPE_Q6_K:
                    return ne11 <= (GGML_CUDA_CC_IS_RDNA3_0(cc) ? 128 : 256);
                case GGML_TYPE_IQ2_XS:
                case GGML_TYPE_IQ2_S:
                    return GGML_CUDA_CC_IS_RDNA3_5(cc) || ne11 <= 128;
                default:
                    return true;
            }
        }

        // For RDNA4 MMQ is consistently faster than dequantization + hipBLAS:
        // https://github.com/ggml-org/llama.cpp/pull/18537#issuecomment-3706422301
        return true;
    }

    // gfx900 (Vega 10), gfx909, and gfx90c lack native dp4a, losing to dequant + hipBLAS
    // for dense matrices; keep MMQ only for MoE, where the
    // hipBLAS path is much slower.
    if (cc == GGML_CUDA_CC_VEGA || GGML_CUDA_CC_IS_GCN_APU(cc)) {
        return n_experts > 0;
    }

    // MUSA: the MMQ kernels compute wrong values on PH1 (MTT S5000).
    if (cc == GGML_CUDA_CC_PH1) {
        return false;
    }

    return (!GGML_CUDA_CC_IS_CDNA(cc)) || ne11 < MMQ_DP4A_MAX_BATCH_SIZE;
}

bool ggml_cuda_mul_mat_q_nvfp4_reduce(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * down_node,
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
        const float * scale_table, const float * expert_scale, const float * routing_weights,
        int n_expert_used, float * reduced_dst,
        const ggml_cuda_situ_quant_args * situ_quant);

bool ggml_cuda_mul_mat_q_nvfp4_situ(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_situ_quant_args & situ_quant);

bool ggml_cuda_mul_mat_q_nvfp4_moe_prefill(
        ggml_backend_cuda_context & ctx,
        const ggml_cuda_nvfp4_moe_gu_args & gu,
        const ggml_tensor * down_node,
        const ggml_tensor * down_w,
        ggml_tensor * down_dst,
        const float * down_scale_table,
        const float * down_expert_scale,
        const float * routing_weights,
        int n_expert_used,
        float * reduced_dst);

bool ggml_cuda_mul_mat_q_nvfp4_swiglu_moe_prefill(
        ggml_backend_cuda_context & ctx,
        const ggml_cuda_nvfp4_swiglu_moe_args & sw,
        const ggml_tensor * down_node,
        const ggml_tensor * down_w,
        const float * down_scale_table,
        const float * down_expert_scale,
        const float * routing_weights,
        int n_expert_used,
        float * reduced_dst);

bool ggml_cuda_mul_mat_q_nvfp4_reduce(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * down_node,
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
        const float * scale_table, const float * expert_scale, const float * routing_weights,
        const int n_expert_used, float * reduced_dst,
        const ggml_cuda_situ_quant_args * situ_quant) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (cc != GGML_CUDA_CC_BLACKWELL || !blackwell_mma_available(cc) ||
            !down_node || src0->type != GGML_TYPE_NVFP4 || src1->type != GGML_TYPE_F32 ||
            ids->type != GGML_TYPE_I32 || src1->ne[3] != 1 || src0->ne[3] != 1) {
        return false;
    }
    if (ggml_cuda_mmq_get_prec_src1(src0, down_node, cc) != GGML_PREC_Q4) {
        return false;
    }

    const int64_t ne00 = src0->ne[0];
    const int64_t ne01 = src0->ne[1];
    const int64_t ne02 = src0->ne[2];
    const int64_t ne10 = src1->ne[0];
    const int64_t ne11 = src1->ne[1];
    const int64_t ne12 = src1->ne[2];
    if (ne00 < 128 || (ne00 % 128) != 0 || (ne01 % 128) != 0 || ne10 != ne00 ||
            ids->ne[0] != n_expert_used || ids->ne[1] != ne12 ||
            (situ_quant == nullptr && src1->nb[0] != sizeof(float)) ||
            src1->nb[1] == 0 || src1->nb[2] % src1->nb[1] != 0 || ids->nb[0] != sizeof(int32_t)) {
        return false;
    }
    if (situ_quant != nullptr && (ne11 != n_expert_used || (ne10 % QK_NVFP4) != 0 || ne10 > 4096)) {
        return false;
    }

    if (!ggml_is_contiguous(src0)) {
        return false;
    }
    const int64_t s01 = src0->nb[1] / ggml_type_size(src0->type);
    const int64_t s02 = src0->nb[2] / ggml_type_size(src0->type);
    if (s01 != ne00 / QK_NVFP4 || s02 != ne01 * s01) {
        return false;
    }

    cudaStream_t stream = ctx.stream();
    const int64_t ne_get_rows = ne12 * n_expert_used;
    const int64_t ne10_padded = GGML_PAD(ne10, QK_FP4_MMQ);

    ggml_cuda_pool_alloc<int32_t> ids_src1(ctx.pool(), ne_get_rows);
    ggml_cuda_pool_alloc<int32_t> ids_dst(ctx.pool(), ne_get_rows);
    ggml_cuda_pool_alloc<int32_t> expert_bounds(ctx.pool(), ne02 + 1);

    const bool dedup_bcast = (situ_quant == nullptr) && ne11 == 1 && n_expert_used > 1;
    {
        const int si1  = ids->nb[1] / sizeof(int32_t);
        const int sis1 = situ_quant != nullptr ? n_expert_used : int(src1->nb[2] / src1->nb[1]);
        ggml_cuda_launch_mm_ids_helper(ctx.pool(), (const int32_t *) ids->data,
            ids_src1.get(), ids_dst.get(), expert_bounds.get(),
            ne02, ne12, n_expert_used, ne11, si1, sis1, dedup_bcast, stream);
        CUDA_CHECK(cudaGetLastError());
    }

    const size_t nbytes_src1 = size_t(ne_get_rows) * size_t(ne10_padded) * sizeof(block_fp4_mmq) / QK_FP4_MMQ +
        GGML_CUDA_MMQ_MAX_J * sizeof(block_q8_1_mmq);
    ggml_cuda_pool_alloc<char>  src1_fp4(ctx.pool(), nbytes_src1);
    ggml_cuda_pool_alloc<float> src1_scale(ctx.pool(), ne_get_rows + GGML_CUDA_MMQ_MAX_J);

    if (situ_quant != nullptr) {
        situ_quantize_mmq_nvfp4_cuda(*situ_quant, ids_src1.get(), src1_fp4.get(), src1_scale.ptr,
            ne10, ne10_padded, ne_get_rows, stream);
        CUDA_CHECK(cudaGetLastError());
    } else {
        const int64_t s11 = src1->nb[1] / sizeof(float);
        const int64_t s12 = src1->nb[2] / sizeof(float);
        const int64_t s13 = src1->nb[3] / sizeof(float);
        const bool use_aligned_float8 = ggml_cuda_is_aligned(src1, 32);
        if (dedup_bcast) {
            quantize_scatter_mmq_fp4_cuda((const float *) src1->data, ids_src1.get(), src1_fp4.get(), src1_scale.ptr,
                src0->type, use_aligned_float8, ne10, s12, ne10_padded, ne12, ne_get_rows, n_expert_used, stream);
        } else {
            quantize_mmq_fp4_cuda((const float *) src1->data, ids_src1.get(), src1_fp4.get(), src1_scale.ptr,
                src0->type, use_aligned_float8, ne10, s11, s12, s13, ne10_padded, ne_get_rows, 1, 1, stream);
        }
        CUDA_CHECK(cudaGetLastError());
    }

    CUDA_CHECK(cudaMemsetAsync(reduced_dst, 0, size_t(ne01) * size_t(ne12) * sizeof(float), stream));

    const int64_t ncols_expert = (ne_get_rows + ne02 - 1) / ne02;
    const int J = ncols_expert <= 20 ? 32 : (ncols_expert <= 64 ? 64 : 128);
    const int nty = int(ne01 / 128);
    const uint3 nty_fd = init_fastdiv_values(nty);

    ggml_cuda_pool_alloc<unsigned int> tile_prefix(ctx.pool(), ne02 + 1);
    ggml_cuda_pool_alloc<unsigned int> work_counter(ctx.pool(), 1);
    if (J == 32) {
        build_sparse_tile_prefix<32><<<1, 256, 0, stream>>>(
            expert_bounds.get(), tile_prefix.get(), work_counter.get(), int(ne02), nty);
    } else if (J == 64) {
        build_sparse_tile_prefix<64><<<1, 256, 0, stream>>>(
            expert_bounds.get(), tile_prefix.get(), work_counter.get(), int(ne02), nty);
    } else {
        build_sparse_tile_prefix<128><<<1, 256, 0, stream>>>(
            expert_bounds.get(), tile_prefix.get(), work_counter.get(), int(ne02), nty);
    }

    const int64_t s12_y = ne11 * ne10_padded * sizeof(block_fp4_mmq) / (QK_FP4_MMQ * sizeof(int));
    const mmq_args args = {
        (const char *) src0->data, src0->type, (const int *) src1_fp4.get(),
        ids_dst.get(), expert_bounds.get(), reduced_dst, src1_scale.ptr,
        ne00, ne01, ne_get_rows, s01, ne_get_rows, ne01,
        ne02, ne02, s02, s12_y, ne01 * n_expert_used,
        1, 1, 0, ne12 * s12_y, 0,
        ne12, ne12};

    return ggml_cuda_mmq_nvfp4_tma_sparse_reduce(
        ctx, args, J, tile_prefix.get(), work_counter.get(), nty_fd, stream,
        scale_table, expert_scale, routing_weights, n_expert_used);
}

bool ggml_cuda_mul_mat_q_nvfp4_situ(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_situ_quant_args & situ_quant) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (cc != GGML_CUDA_CC_BLACKWELL || !blackwell_mma_available(cc) ||
            src0->type != GGML_TYPE_NVFP4 || dst->type != GGML_TYPE_F32 ||
            ids->type != GGML_TYPE_I32 || src0->ne[3] != 1 || dst->ne[3] != 1) {
        return false;
    }

    const int64_t ne00 = src0->ne[0];
    const int64_t ne01 = src0->ne[1];
    const int64_t ne02 = src0->ne[2];
    const int64_t n_expert_used = ids->ne[0];
    const int64_t ne12 = ids->ne[1];
    if (ne00 < QK_NVFP4 || (ne00 % QK_NVFP4) != 0 || ne00 > 4096 ||
            dst->ne[0] != ne01 || dst->ne[1] != n_expert_used || dst->ne[2] != ne12 ||
            ids->nb[0] != sizeof(int32_t) || dst->nb[0] != sizeof(float) ||
            dst->nb[2] % dst->nb[1] != 0) {
        return false;
    }

    const ggml_prec prec_src1 = ggml_cuda_mmq_get_prec_src1(src0, dst, cc);
    if (prec_src1 != GGML_PREC_Q4) {
        return false;
    }

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_dst  = ggml_type_size(dst->type);
    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s1  = dst->nb[1] / ts_dst;
    const int64_t s2  = dst->nb[2] / ts_dst;
    const int64_t s3  = dst->nb[3] / ts_dst;

    cudaStream_t stream = ctx.stream();
    const int64_t ne_get_rows = ne12 * n_expert_used;
    const int64_t ne10_padded = GGML_PAD(ne00, MATRIX_ROW_PADDING);

    ggml_cuda_pool_alloc<int32_t> ids_src1(ctx.pool(), ne_get_rows);
    ggml_cuda_pool_alloc<int32_t> ids_dst(ctx.pool(), ne_get_rows);
    ggml_cuda_pool_alloc<int32_t> expert_bounds(ctx.pool(), ne02 + 1);

    {
        const int si1 = int(ids->nb[1] / sizeof(int32_t));
        ggml_cuda_launch_mm_ids_helper(ctx.pool(), (const int32_t *) ids->data,
            ids_src1.get(), ids_dst.get(), expert_bounds.get(),
            ne02, ne12, n_expert_used, n_expert_used, si1, int(n_expert_used), /*write_inverse=*/false, stream);
        CUDA_CHECK(cudaGetLastError());
    }

    const size_t nbytes_src1 = size_t(ne_get_rows) * size_t(ne10_padded) * sizeof(block_fp4_mmq) / QK_FP4_MMQ +
        GGML_CUDA_MMQ_MAX_J * sizeof(block_q8_1_mmq);
    ggml_cuda_pool_alloc<char>  src1_fp4(ctx.pool(), nbytes_src1);
    ggml_cuda_pool_alloc<float> src1_scale(ctx.pool(), ne_get_rows + GGML_CUDA_MMQ_MAX_J);

    situ_quantize_mmq_nvfp4_cuda(situ_quant, ids_src1.get(), src1_fp4.get(), src1_scale.ptr,
        ne00, ne10_padded, ne_get_rows, stream);
    CUDA_CHECK(cudaGetLastError());

    const int64_t s12_y = n_expert_used * ne10_padded * sizeof(block_fp4_mmq) / (QK_FP4_MMQ * sizeof(int));
    const int64_t s13_y = ne12 * s12_y;
    const mmq_args args = {
        (const char *) src0->data, src0->type, (const int *) src1_fp4.get(),
        ids_dst.get(), expert_bounds.get(), (float *) dst->data, src1_scale.ptr,
        ne00, ne01, ne_get_rows, s01, ne_get_rows, s1,
        ne02, ne02, s02, s12_y, s2,
        1, 1, s03, s13_y, s3,
        ne12, ne12};

    ggml_cuda_mul_mat_q_switch_type(ctx, args, stream, prec_src1);
    return true;
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 12080
// 1-CTA fused routing sort + active_experts compaction for small speculative batches (T*k <= 64, E <= 256):
// O(1) parallel smem histogram + warp prefix sum + parallel scatter (zero serial loops) + PDL overlap with quantize.
static __global__ void build_moe_ids_and_active_t8_kernel(
        const int32_t * ids,
        int32_t       * ids_src1_inv,
        int32_t       * ids_dst,
        int32_t       * expert_bounds,
        int32_t       * active_experts,
        const int n_experts,
        const int n_tokens,
        const int n_expert_used,
        const int si1,
        const int max_active) {
    const int tid  = threadIdx.x; // 0..255
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int ne_get_rows = n_tokens * n_expert_used;

    __shared__ int32_t s_cnt[256];
    __shared__ int32_t s_base[256];
    __shared__ int32_t s_slot[64];
    __shared__ int32_t s_wsum[8];
    __shared__ int32_t s_wact[8];

    s_cnt[tid] = 0;
    ggml_cuda_pdl_sync();
    ggml_cuda_pdl_lc();
    __syncthreads();

    int my_e = -1;
    if (tid < ne_get_rows) {
        const int it  = tid / n_expert_used;
        const int iex = tid % n_expert_used;
        int e = ids[it * si1 + iex];
        if (e < 0 || e >= n_experts) {
            ids_src1_inv[tid] = -1;
            e = -1;
        } else {
            s_slot[tid] = atomicAdd(&s_cnt[e], 1);
        }
        my_e = e;
    }
    __syncthreads();

    const int cnt = (tid < n_experts) ? s_cnt[tid] : 0;

    // Inclusive warp prefix sum of cnt
    int scan = cnt;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, scan, off);
        if (lane >= off) {
            scan += v;
        }
    }
    const bool act = (tid < n_experts && cnt > 0);
    const unsigned act_mask = __ballot_sync(0xffffffffu, act);
    const int w_act_off = __popc(act_mask & ((1u << lane) - 1u));
    if (lane == 31) {
        s_wsum[warp] = scan;
        s_wact[warp] = __popc(act_mask);
    }
    __syncthreads();

    int w_base = 0;
    int a_base = 0;
    int total_act = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (w < warp) {
            w_base += s_wsum[w];
            a_base += s_wact[w];
        }
        total_act += s_wact[w];
    }

    const int base = w_base + scan - cnt;
    s_base[tid] = base;
    if (tid < n_experts) {
        expert_bounds[tid] = base;
        if (tid == n_experts - 1) {
            expert_bounds[n_experts] = base + cnt;
        }
    }
    if (act && (a_base + w_act_off) < max_active) {
        active_experts[a_base + w_act_off] = tid;
    }
    if (tid >= total_act && tid < max_active) {
        active_experts[tid] = -1;
    }
    __syncthreads();

    if (tid < ne_get_rows && my_e >= 0) {
        const int dst_col = s_base[my_e] + s_slot[tid];
        ids_dst[dst_col]  = tid;
        ids_src1_inv[tid] = dst_col;
    }
}
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 12080

bool ggml_cuda_mul_mat_q_nvfp4_moe_prefill(
        ggml_backend_cuda_context & ctx,
        const ggml_cuda_nvfp4_moe_gu_args & gu,
        const ggml_tensor * down_node,
        const ggml_tensor * down_w,
        ggml_tensor * down_dst,
        const float * down_scale_table,
        const float * down_expert_scale,
        const float * routing_weights,
        const int n_expert_used,
        float * reduced_dst) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 12080
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const ggml_tensor * gu_w = gu.gate_up_w;
    const ggml_tensor * x_in = gu.x_in;
    const ggml_tensor * ids  = gu.ids;
    if (cc != GGML_CUDA_CC_BLACKWELL || !blackwell_mma_available(cc) ||
            !gu.gate_up_node || !down_node || !gu_w || !x_in || !ids || !down_w ||
            gu_w->type != GGML_TYPE_NVFP4 || down_w->type != GGML_TYPE_NVFP4 ||
            x_in->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 ||
            gu_w->ne[3] != 1 || down_w->ne[3] != 1 || x_in->ne[3] != 1 ||
            x_in->ne[1] != 1 || n_expert_used < 2) {
        return false;
    }
    if (ggml_cuda_mmq_get_prec_src1(gu_w, gu.gate_up_node, cc) != GGML_PREC_Q4 ||
            ggml_cuda_mmq_get_prec_src1(down_w, down_node, cc) != GGML_PREC_Q4) {
        return false;
    }

    const int64_t K_gu = gu_w->ne[0];
    const int64_t N_gu = gu_w->ne[1];
    const int64_t E    = gu_w->ne[2];
    const int64_t K_dn = down_w->ne[0];
    const int64_t N_dn = down_w->ne[1];
    const int64_t T    = x_in->ne[2];
    if (K_gu < 256 || (K_gu % 256) != 0 || (N_gu % 128) != 0 || N_gu != 2 * K_dn ||
            K_dn < 128 || (K_dn % 128) != 0 || K_dn > 4096 || (N_dn % 128) != 0 ||
            down_w->ne[2] != E || x_in->ne[0] != K_gu ||
            ids->ne[0] != n_expert_used || ids->ne[1] != T ||
            ids->nb[0] != sizeof(int32_t) || x_in->nb[0] != sizeof(float) ||
            x_in->nb[1] == 0 || x_in->nb[2] % x_in->nb[1] != 0) {
        return false;
    }

    if (!ggml_is_contiguous(gu_w) || !ggml_is_contiguous(down_w)) {
        return false;
    }
    const int64_t s01_gu = gu_w->nb[1] / ggml_type_size(gu_w->type);
    const int64_t s02_gu = gu_w->nb[2] / ggml_type_size(gu_w->type);
    const int64_t s01_dn = down_w->nb[1] / ggml_type_size(down_w->type);
    const int64_t s02_dn = down_w->nb[2] / ggml_type_size(down_w->type);
    if (s01_gu != K_gu / QK_NVFP4 || s02_gu != N_gu * s01_gu ||
            s01_dn != K_dn / QK_NVFP4 || s02_dn != N_dn * s01_dn) {
        return false;
    }
    if (!reduced_dst && (!down_dst || down_dst->type != GGML_TYPE_F32 ||
            down_scale_table != nullptr || down_expert_scale != nullptr ||
            down_dst->ne[0] != N_dn || down_dst->ne[1] != n_expert_used || down_dst->ne[2] != T ||
            !ggml_is_contiguous(down_dst))) {
        return false;
    }

    cudaStream_t stream = ctx.stream();
    const int64_t ne_get_rows = T * n_expert_used;
    const int64_t K_gu_padded = GGML_PAD(K_gu, QK_FP4_MMQ);
    const int64_t K_dn_padded = GGML_PAD(K_dn, QK_FP4_MMQ);

    const int64_t ncols_expert = (ne_get_rows + E - 1) / E;
    // The J=8 active-expert specialization expects active_experts[] in tile_prefix (not cumulative tile
    // offsets + work_counter) and requires 16-byte aligned weight bases for BOTH gate_up and down.
    const bool j8_n64_eligible = (T <= 8 && E <= 65535 &&
        (K_gu % 256) == 0 &&
        (uintptr_t(gu_w->data) & 15) == 0 && (uintptr_t(down_w->data) & 15) == 0);
    const int J = j8_n64_eligible ? 8 : (ncols_expert <= 20 ? 32 : (ncols_expert <= 64 ? 64 : 128));
    const int nty_gu = int(N_gu / 128);
    const int nty_dn = int(N_dn / 128);
    const uint3 nty_gu_fd = init_fastdiv_values(nty_gu);
    const uint3 nty_dn_fd = init_fastdiv_values(nty_dn);

    ggml_cuda_pool_alloc<unsigned int> tile_prefix_gu(ctx.pool(), E + 1);
    ggml_cuda_pool_alloc<unsigned int> work_counter(ctx.pool(), 1);
    const bool j8_n64_active = (J == 8);
    const bool fused_ids_t8 = j8_n64_active && E >= 1 && E <= 256 && ne_get_rows >= 1 && ne_get_rows <= 64;

    // 1. Single routing sort (+ active_experts compaction for small T<=8 batches) shared across gate_up and down.
    ggml_cuda_pool_alloc<int32_t> ids_src1_inv(ctx.pool(), ne_get_rows);
    ggml_cuda_pool_alloc<int32_t> ids_dst(ctx.pool(), ne_get_rows);
    ggml_cuda_pool_alloc<int32_t> expert_bounds(ctx.pool(), E + 1);
    if (fused_ids_t8) {
        const int si1 = int(ids->nb[1] / sizeof(int32_t));
        const int max_active = int(std::min<int64_t>(E, ne_get_rows));
        const ggml_cuda_kernel_launch_params lp(dim3(1, 1, 1), dim3(256, 1, 1), 0, stream);
        ggml_cuda_kernel_launch(build_moe_ids_and_active_t8_kernel, lp,
            (const int32_t *) ids->data,
            ids_src1_inv.get(), ids_dst.get(), expert_bounds.get(),
            reinterpret_cast<int32_t *>(tile_prefix_gu.get()),
            int(E), int(T), n_expert_used, si1, max_active);
        CUDA_CHECK(cudaGetLastError());
    } else {
        const int si1  = int(ids->nb[1] / sizeof(int32_t));
        const int sis1 = int(x_in->nb[2] / x_in->nb[1]);
        ggml_cuda_launch_mm_ids_helper(ctx.pool(), (const int32_t *) ids->data,
            ids_src1_inv.get(), ids_dst.get(), expert_bounds.get(),
            E, T, n_expert_used, 1, si1, sis1, /*write_inverse=*/true, stream);
        CUDA_CHECK(cudaGetLastError());
    }

    // 2. Quantize & scatter input tokens once for gate_up.
    const size_t nbytes_gu_fp4 = size_t(ne_get_rows) * size_t(K_gu_padded) * sizeof(block_fp4_mmq) / QK_FP4_MMQ +
        GGML_CUDA_MMQ_MAX_J * sizeof(block_q8_1_mmq);
    ggml_cuda_pool_alloc<char>  gu_fp4(ctx.pool(), nbytes_gu_fp4);
    ggml_cuda_pool_alloc<float> gu_scale(ctx.pool(), ne_get_rows + GGML_CUDA_MMQ_MAX_J);
    {
        const int64_t s12 = x_in->nb[2] / sizeof(float);
        const bool use_aligned_float8 = ggml_cuda_is_aligned(x_in, 32);
        quantize_scatter_mmq_fp4_cuda((const float *) x_in->data, ids_src1_inv.get(), gu_fp4.get(), gu_scale.ptr,
            gu_w->type, use_aligned_float8, K_gu, s12, K_gu_padded, T, ne_get_rows, n_expert_used, stream,
            /*emit_pdl_lc=*/fused_ids_t8);
        CUDA_CHECK(cudaGetLastError());
    }

    if (!fused_ids_t8) {
        if (j8_n64_active) {
            const int max_active = int(std::min<int64_t>(E, ne_get_rows));
            build_active_experts_kernel<<<1, 128, 0, stream>>>(
                expert_bounds.get(), reinterpret_cast<int32_t *>(tile_prefix_gu.get()), int(E), max_active);
        } else if (J == 8) {
            build_sparse_tile_prefix<8><<<1, 256, 0, stream>>>(
                expert_bounds.get(), tile_prefix_gu.get(), work_counter.get(), int(E), nty_gu);
        } else if (J == 32) {
            build_sparse_tile_prefix<32><<<1, 256, 0, stream>>>(
                expert_bounds.get(), tile_prefix_gu.get(), work_counter.get(), int(E), nty_gu);
        } else if (J == 64) {
            build_sparse_tile_prefix<64><<<1, 256, 0, stream>>>(
                expert_bounds.get(), tile_prefix_gu.get(), work_counter.get(), int(E), nty_gu);
        } else {
            build_sparse_tile_prefix<128><<<1, 256, 0, stream>>>(
                expert_bounds.get(), tile_prefix_gu.get(), work_counter.get(), int(E), nty_gu);
        }
    }

    // 3. gate_up -> sequential compact BF16 in L2 (75.5 MB < 128 MiB L2 on Blackwell, expert_scale folded in).
    ggml_cuda_pool_alloc<nv_bfloat16> compact_gu(ctx.pool(), size_t(ne_get_rows) * size_t(N_gu));
    {
        const int64_t s12_y = K_gu_padded * sizeof(block_fp4_mmq) / (QK_FP4_MMQ * sizeof(int));
        const mmq_args args_gu = {
            (const char *) gu_w->data, gu_w->type, (const int *) gu_fp4.get(),
            ids_dst.get(), expert_bounds.get(), reinterpret_cast<float *>(compact_gu.get()), gu_scale.ptr,
            K_gu, N_gu, ne_get_rows, s01_gu, ne_get_rows, N_gu,
            E, E, s02_gu, s12_y, N_gu * n_expert_used,
            1, 1, 0, T * s12_y, 0,
            T, T};
        if (!ggml_cuda_mmq_nvfp4_tma_sparse_compact_bf16(
                ctx, args_gu, J, tile_prefix_gu.get(), work_counter.get(), nty_gu_fd, stream,
                gu.gu_scale_table, nullptr)) {
            return false;
        }
    }

    // 4. Sequential L2-resident BF16 SITU -> NVFP4 activation quantization for down.
    // Also resets work_counter (when nty_dn == nty_gu) and zeros reduced_dst in-kernel to avoid cudaMemsetAsync stalls.
    const size_t nbytes_dn_fp4 = size_t(ne_get_rows) * size_t(K_dn_padded) * sizeof(block_fp4_mmq) / QK_FP4_MMQ +
        GGML_CUDA_MMQ_MAX_J * sizeof(block_q8_1_mmq);
    ggml_cuda_pool_alloc<char>  dn_fp4(ctx.pool(), nbytes_dn_fp4);
    ggml_cuda_pool_alloc<float> dn_scale(ctx.pool(), ne_get_rows + GGML_CUDA_MMQ_MAX_J);
    situ_quantize_mmq_nvfp4_bf16_cuda(compact_gu.get(), gu.s, gu.b, dn_fp4.get(), dn_scale.ptr,
        K_dn, K_dn_padded, ne_get_rows, stream,
        (!j8_n64_active && nty_dn == nty_gu) ? work_counter.get() : nullptr,
        reduced_dst,
        reduced_dst != nullptr ? (N_dn * T) : 0,
        /*emit_pdl_lc=*/j8_n64_active);
    CUDA_CHECK(cudaGetLastError());

    // 5. down (+ optional atomicAdd weighted reduction), reusing expert_bounds, ids_dst, and tile_prefix/active_experts.
    ggml_cuda_pool_alloc<unsigned int> tile_prefix_dn_buf(ctx.pool());
    const unsigned int * tile_prefix_dn = tile_prefix_gu.get();
    if (!j8_n64_active && nty_dn != nty_gu) {
        tile_prefix_dn_buf.alloc(E + 1);
        tile_prefix_dn = tile_prefix_dn_buf.get();
        if (J == 8) {
            build_sparse_tile_prefix<8><<<1, 256, 0, stream>>>(
                expert_bounds.get(), tile_prefix_dn_buf.get(), work_counter.get(), int(E), nty_dn);
        } else if (J == 32) {
            build_sparse_tile_prefix<32><<<1, 256, 0, stream>>>(
                expert_bounds.get(), tile_prefix_dn_buf.get(), work_counter.get(), int(E), nty_dn);
        } else if (J == 64) {
            build_sparse_tile_prefix<64><<<1, 256, 0, stream>>>(
                expert_bounds.get(), tile_prefix_dn_buf.get(), work_counter.get(), int(E), nty_dn);
        } else {
            build_sparse_tile_prefix<128><<<1, 256, 0, stream>>>(
                expert_bounds.get(), tile_prefix_dn_buf.get(), work_counter.get(), int(E), nty_dn);
        }
    }

    const int64_t s12_dn = n_expert_used * K_dn_padded * sizeof(block_fp4_mmq) / (QK_FP4_MMQ * sizeof(int));
    if (reduced_dst != nullptr) {
        const mmq_args args_dn = {
            (const char *) down_w->data, down_w->type, (const int *) dn_fp4.get(),
            ids_dst.get(), expert_bounds.get(), reduced_dst, dn_scale.ptr,
            K_dn, N_dn, ne_get_rows, s01_dn, ne_get_rows, N_dn,
            E, E, s02_dn, s12_dn, N_dn * n_expert_used,
            1, 1, 0, T * s12_dn, 0,
            T, T};
        return ggml_cuda_mmq_nvfp4_tma_sparse_reduce(
            ctx, args_dn, J, tile_prefix_dn, work_counter.get(), nty_dn_fd, stream,
            down_scale_table, down_expert_scale, routing_weights, n_expert_used);
    } else {
        const int64_t s1_d = down_dst->nb[1] / sizeof(float);
        const int64_t s2_d = down_dst->nb[2] / sizeof(float);
        const int64_t s3_d = down_dst->nb[3] / sizeof(float);
        const mmq_args args_dn = {
            (const char *) down_w->data, down_w->type, (const int *) dn_fp4.get(),
            ids_dst.get(), expert_bounds.get(), (float *) down_dst->data, dn_scale.ptr,
            K_dn, N_dn, ne_get_rows, s01_dn, ne_get_rows, s1_d,
            E, E, s02_dn, s12_dn, s2_d,
            1, 1, 0, T * s12_dn, s3_d,
            T, T};
        return ggml_cuda_mmq_nvfp4_tma_sparse(
            ctx, args_dn, J, tile_prefix_dn, work_counter.get(), nty_dn_fd, stream);
    }
#else
    GGML_UNUSED_VARS(ctx, gu, down_node, down_w, down_dst, down_scale_table, down_expert_scale, routing_weights, n_expert_used, reduced_dst);
    return false;
#endif
}

bool ggml_cuda_mul_mat_q_nvfp4_swiglu_moe_prefill(
        ggml_backend_cuda_context & ctx,
        const ggml_cuda_nvfp4_swiglu_moe_args & sw,
        const ggml_tensor * down_node,
        const ggml_tensor * down_w,
        const float * down_scale_table,
        const float * down_expert_scale,
        const float * routing_weights,
        const int n_expert_used,
        float * reduced_dst) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 12080
    const auto & device = ggml_cuda_info().devices[ctx.device];
    const int cc = device.cc;
    const ggml_tensor * gate_w = sw.gate_w;
    const ggml_tensor * up_w   = sw.up_w;
    const ggml_tensor * x_in   = sw.x_in;
    const ggml_tensor * ids    = sw.ids;
    if (cc != GGML_CUDA_CC_BLACKWELL || !blackwell_mma_available(cc) ||
            !sw.gate_node || !sw.up_node || !down_node || !gate_w || !up_w || !x_in || !ids || !down_w ||
            !routing_weights || !reduced_dst ||
            gate_w->type != GGML_TYPE_NVFP4 || up_w->type != GGML_TYPE_NVFP4 || down_w->type != GGML_TYPE_NVFP4 ||
            x_in->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 ||
            gate_w->ne[3] != 1 || up_w->ne[3] != 1 || down_w->ne[3] != 1 || x_in->ne[3] != 1 ||
            x_in->ne[1] != 1 || n_expert_used < 2) {
        return false;
    }
    const int64_t K_gu = gate_w->ne[0];
    const int64_t N_ff = gate_w->ne[1];
    const int64_t E    = gate_w->ne[2];
    const int64_t K_dn = down_w->ne[0];
    const int64_t N_dn = down_w->ne[1];
    const int64_t T    = x_in->ne[2];
    if (!ggml_cuda_should_use_mmq(gate_w->type, cc, T, E) ||
            !ggml_cuda_should_use_mmq(up_w->type, cc, T, E) ||
            !ggml_cuda_should_use_mmq(down_w->type, cc, T, E) ||
            ggml_cuda_mmq_get_prec_src1(gate_w, sw.gate_node, cc) != GGML_PREC_Q4 ||
            ggml_cuda_mmq_get_prec_src1(up_w, sw.up_node, cc) != GGML_PREC_Q4 ||
            ggml_cuda_mmq_get_prec_src1(down_w, down_node, cc) != GGML_PREC_Q4) {
        return false;
    }
    if (T < 16 ||
            K_gu < 256 || (K_gu % 256) != 0 ||
            N_ff < 128 || (N_ff % 128) != 0 || N_ff > 4096 ||
            up_w->ne[0] != K_gu || up_w->ne[1] != N_ff || up_w->ne[2] != E ||
            K_dn != N_ff || (K_dn % 128) != 0 ||
            N_dn < 128 || (N_dn % 128) != 0 || down_w->ne[2] != E ||
            x_in->ne[0] != K_gu || ids->ne[0] != n_expert_used || ids->ne[1] != T ||
            ids->nb[0] != sizeof(int32_t) || (ids->nb[1] % sizeof(int32_t)) != 0 ||
            x_in->nb[0] != sizeof(float) || (x_in->nb[2] % sizeof(float)) != 0 ||
            !ggml_is_contiguous(gate_w) || !ggml_is_contiguous(up_w) || !ggml_is_contiguous(down_w) ||
            (uintptr_t(gate_w->data) & 15) != 0 || (uintptr_t(up_w->data) & 15) != 0 ||
            (uintptr_t(down_w->data) & 15) != 0) {
        return false;
    }

    const int64_t s01_g  = gate_w->nb[1] / ggml_type_size(gate_w->type);
    const int64_t s02_g  = gate_w->nb[2] / ggml_type_size(gate_w->type);
    const int64_t s01_u  = up_w->nb[1]   / ggml_type_size(up_w->type);
    const int64_t s02_u  = up_w->nb[2]   / ggml_type_size(up_w->type);
    const int64_t s01_dn = down_w->nb[1] / ggml_type_size(down_w->type);
    const int64_t s02_dn = down_w->nb[2] / ggml_type_size(down_w->type);
    if (s01_g != K_gu / QK_NVFP4 || s02_g != N_ff * s01_g ||
            s01_u != K_gu / QK_NVFP4 || s02_u != N_ff * s01_u ||
            s01_dn != K_dn / QK_NVFP4 || s02_dn != N_dn * s01_dn) {
        return false;
    }

    const int64_t ne_get_rows = T * n_expert_used;
    const int64_t ncols_expert = (ne_get_rows + E - 1) / E;
    const int J = ncols_expert <= 20 ? 32 : (ncols_expert <= 64 ? 64 : 128);
    const size_t req_smem = J == 32 ? sizeof(nvfp4_tma_sparse_storage<32>)
                          : J == 64 ? sizeof(nvfp4_tma_sparse_storage<64>)
                                    : sizeof(nvfp4_tma_sparse_storage<128>);
    if (device.smpbo < req_smem) {
        return false;
    }

    const int64_t K_gu_padded = GGML_PAD(K_gu, QK_FP4_MMQ);
    const int64_t K_dn_padded = GGML_PAD(K_dn, QK_FP4_MMQ);
    const int it_group_dn = (K_dn == 512 && (N_dn % 512) == 0 && J >= 32) ? 4 : 1;
    const int nty_gu = int(N_ff / 128);
    const int nty_dn = int(N_dn / (128 * it_group_dn));
    const uint3 nty_gu_fd = init_fastdiv_values(nty_gu);
    const uint3 nty_dn_fd = init_fastdiv_values(nty_dn);
    const size_t nbytes_gu_fp4 = size_t(ne_get_rows) * size_t(K_gu_padded) * sizeof(block_fp4_mmq) / QK_FP4_MMQ +
        GGML_CUDA_MMQ_MAX_J * sizeof(block_q8_1_mmq);
    const size_t nbytes_dn_fp4 = size_t(ne_get_rows) * size_t(K_dn_padded) * sizeof(block_fp4_mmq) / QK_FP4_MMQ +
        GGML_CUDA_MMQ_MAX_J * sizeof(block_q8_1_mmq);

    // Acquire all scratch buffers fallibly BEFORE enqueuing any kernel so VRAM pressure
    // unwinds cleanly and falls back to the unfused per-node path.
    try {
        ggml_cuda_pool_alloc<int32_t>      ids_src1_inv(ctx.pool(), ne_get_rows);
        ggml_cuda_pool_alloc<int32_t>      ids_dst(ctx.pool(), ne_get_rows);
        ggml_cuda_pool_alloc<int32_t>      expert_bounds(ctx.pool(), E + 1);
        ggml_cuda_pool_alloc<char>         gu_fp4(ctx.pool(), nbytes_gu_fp4);
        ggml_cuda_pool_alloc<float>        gu_scale(ctx.pool(), ne_get_rows + GGML_CUDA_MMQ_MAX_J);
        ggml_cuda_pool_alloc<unsigned int> tile_prefix_gu(ctx.pool(), E + 1);
        ggml_cuda_pool_alloc<unsigned int> tile_prefix_dn_buf(ctx.pool());
        if (nty_dn != nty_gu) {
            tile_prefix_dn_buf.alloc(E + 1);
        }
        ggml_cuda_pool_alloc<unsigned int> work_counters(ctx.pool(), 3);
        ggml_cuda_pool_alloc<nv_bfloat16>  compact_gate(ctx.pool(), size_t(ne_get_rows) * size_t(N_ff));
        ggml_cuda_pool_alloc<nv_bfloat16>  compact_up(ctx.pool(), size_t(ne_get_rows) * size_t(N_ff));
        ggml_cuda_pool_alloc<char>         dn_fp4(ctx.pool(), nbytes_dn_fp4);
        ggml_cuda_pool_alloc<float>        dn_scale(ctx.pool(), ne_get_rows + GGML_CUDA_MMQ_MAX_J);

        cudaStream_t stream = ctx.stream();

        // 1. Single routing sort shared across gate, up, and down.
        {
            const int si1 = int(ids->nb[1] / sizeof(int32_t));
            ggml_cuda_launch_mm_ids_helper(ctx.pool(), (const int32_t *) ids->data,
                ids_src1_inv.get(), ids_dst.get(), expert_bounds.get(),
                E, T, n_expert_used, 1, si1, /*sis1=*/1, /*write_inverse=*/true, stream);
            CUDA_CHECK(cudaGetLastError());
        }

        // 2. Quantize & scatter input activations once for both gate and up.
        {
            const int64_t s12 = x_in->nb[2] / sizeof(float);
            const bool use_aligned_float8 = ggml_cuda_is_aligned(x_in, 32);
            quantize_scatter_mmq_fp4_cuda((const float *) x_in->data, ids_src1_inv.get(), gu_fp4.get(), gu_scale.ptr,
                gate_w->type, use_aligned_float8, K_gu, s12, K_gu_padded, T, ne_get_rows, n_expert_used, stream);
            CUDA_CHECK(cudaGetLastError());
        }

        // 3. Build shared gate/up tile prefix and zero all 3 work counters in one 12-byte memset.
        CUDA_CHECK(cudaMemsetAsync(work_counters.get(), 0, 3 * sizeof(unsigned int), stream));
        if (J == 32) {
            build_sparse_tile_prefix<32><<<1, 256, 0, stream>>>(
                expert_bounds.get(), tile_prefix_gu.get(), work_counters.get() + 0, int(E), nty_gu);
        } else if (J == 64) {
            build_sparse_tile_prefix<64><<<1, 256, 0, stream>>>(
                expert_bounds.get(), tile_prefix_gu.get(), work_counters.get() + 0, int(E), nty_gu);
        } else {
            build_sparse_tile_prefix<128><<<1, 256, 0, stream>>>(
                expert_bounds.get(), tile_prefix_gu.get(), work_counters.get() + 0, int(E), nty_gu);
        }
        CUDA_CHECK(cudaGetLastError());

        // 4. gate and up -> L2-resident compact BF16 with per-expert scales folded in.
        const int64_t s12_y = K_gu_padded * sizeof(block_fp4_mmq) / (QK_FP4_MMQ * sizeof(int));
        {
            const mmq_args args_g = {
                (const char *) gate_w->data, gate_w->type, (const int *) gu_fp4.get(),
                ids_dst.get(), expert_bounds.get(), reinterpret_cast<float *>(compact_gate.get()), gu_scale.ptr,
                K_gu, N_ff, ne_get_rows, s01_g, ne_get_rows, N_ff,
                E, E, s02_g, s12_y, N_ff * n_expert_used,
                1, 1, 0, T * s12_y, 0,
                T, T};
            const bool ok_g = ggml_cuda_mmq_nvfp4_tma_sparse_compact_bf16(
                ctx, args_g, J, tile_prefix_gu.get(), work_counters.get() + 0, nty_gu_fd, stream,
                sw.gate_scale_table, nullptr);
            GGML_ASSERT(ok_g);
        }
        {
            const mmq_args args_u = {
                (const char *) up_w->data, up_w->type, (const int *) gu_fp4.get(),
                ids_dst.get(), expert_bounds.get(), reinterpret_cast<float *>(compact_up.get()), gu_scale.ptr,
                K_gu, N_ff, ne_get_rows, s01_u, ne_get_rows, N_ff,
                E, E, s02_u, s12_y, N_ff * n_expert_used,
                1, 1, 0, T * s12_y, 0,
                T, T};
            const bool ok_u = ggml_cuda_mmq_nvfp4_tma_sparse_compact_bf16(
                ctx, args_u, J, tile_prefix_gu.get(), work_counters.get() + 1, nty_gu_fd, stream,
                sw.up_scale_table, nullptr);
            GGML_ASSERT(ok_u);
        }

        // 5. Fused L2-resident BF16 SwiGLU -> NVFP4 activation quantization + zero reduced_dst.
        swiglu_quantize_mmq_nvfp4_bf16_cuda(compact_gate.get(), compact_up.get(), dn_fp4.get(), dn_scale.ptr,
            K_dn, K_dn_padded, ne_get_rows, stream,
            nullptr, reduced_dst, N_dn * T, /*emit_pdl_lc=*/false, expert_bounds.get() + E);
        CUDA_CHECK(cudaGetLastError());

        // 6. down + fused atomicAdd weighted reduction directly into reduced_dst.
        const unsigned int * tile_prefix_dn = tile_prefix_gu.get();
        if (nty_dn != nty_gu) {
            tile_prefix_dn = tile_prefix_dn_buf.get();
            if (J == 32) {
                build_sparse_tile_prefix<32><<<1, 256, 0, stream>>>(
                    expert_bounds.get(), tile_prefix_dn_buf.get(), work_counters.get() + 2, int(E), nty_dn);
            } else if (J == 64) {
                build_sparse_tile_prefix<64><<<1, 256, 0, stream>>>(
                    expert_bounds.get(), tile_prefix_dn_buf.get(), work_counters.get() + 2, int(E), nty_dn);
            } else {
                build_sparse_tile_prefix<128><<<1, 256, 0, stream>>>(
                    expert_bounds.get(), tile_prefix_dn_buf.get(), work_counters.get() + 2, int(E), nty_dn);
            }
            CUDA_CHECK(cudaGetLastError());
        }

        const int64_t s12_dn = n_expert_used * K_dn_padded * sizeof(block_fp4_mmq) / (QK_FP4_MMQ * sizeof(int));
        const mmq_args args_dn = {
            (const char *) down_w->data, down_w->type, (const int *) dn_fp4.get(),
            ids_dst.get(), expert_bounds.get(), reduced_dst, dn_scale.ptr,
            K_dn, N_dn, ne_get_rows, s01_dn, ne_get_rows, N_dn,
            E, E, s02_dn, s12_dn, N_dn * n_expert_used,
            1, 1, 0, T * s12_dn, 0,
            T, T};
        const bool ok_dn = ggml_cuda_mmq_nvfp4_tma_sparse_reduce(
            ctx, args_dn, J, tile_prefix_dn, work_counters.get() + 2, nty_dn_fd, stream,
            down_scale_table, down_expert_scale, routing_weights, n_expert_used, it_group_dn);
        GGML_ASSERT(ok_dn);
        return true;
    } catch (const ggml_cuda_pool_alloc_failure &) {
        return false;
    }
#else
    GGML_UNUSED_VARS(ctx, sw, down_node, down_w, down_scale_table, down_expert_scale,
        routing_weights, n_expert_used, reduced_dst);
    return false;
#endif
}
