#include "chain.cuh"
#include "unary.cuh"

#define TQ_CHAIN_BLOCK 256

static __device__ __forceinline__ float elem_chain_apply(
        float v, float o, int code, int chain_is_lhs, float p0, float p1) {
    switch (code) {
        case TQ_CHAIN_ADD:      return v + o;
        case TQ_CHAIN_MUL:      return v * o;
        case TQ_CHAIN_DIV:      return chain_is_lhs ? (v / o) : (o / v);
        case TQ_CHAIN_SCALE:    return v * p0 + p1;
        case TQ_CHAIN_CLAMP:    return fminf(fmaxf(v, p0), p1);
        case TQ_CHAIN_SILU:     return v / (1.0f + expf(-v));
        case TQ_CHAIN_SIGMOID:  return 1.0f / (1.0f + expf(-v));
        case TQ_CHAIN_SOFTPLUS: return (v > 20.0f) ? v : log1pf(expf(v));
        case TQ_CHAIN_GELU:     return ggml_cuda_op_gelu_single(v);
        case TQ_CHAIN_RELU:     return fmaxf(v, 0.0f);
        case TQ_CHAIN_NEG:         return -v;
        case TQ_CHAIN_SQR:         return v * v;
        case TQ_CHAIN_SIGNED_SQRT: {
            const float s = (v > 0.0f ? 1.0f : (v < 0.0f ? -1.0f : 0.0f));
            return s * sqrtf(fminf(fmaxf(fabsf(v), p0), p1));
        }
        default:                   return v;
    }
}

// The op loop is uniform across threads (k is the same for every lane), so the switch costs a
// few scalar instructions per op and never diverges. Everything between ops stays in a register.
static __global__ void k_elem_chain(const float * src,
                                    float * dst,
                                    const tq_chain_desc desc,
                                    const int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * TQ_CHAIN_BLOCK + threadIdx.x;
    ggml_cuda_pdl_sync();
    ggml_cuda_pdl_lc();
    if (i >= n) {
        return;
    }

    float v = desc.src_s1 == desc.src_ne0 ? src[i] : src[(i / desc.src_ne0) * desc.src_s1 + i % desc.src_ne0];

#pragma unroll 1
    for (int k = 0; k < desc.n_ops; ++k) {
        const float * o_ptr = desc.other[k];
        const float   o     = o_ptr ? (desc.bcast[k] ? o_ptr[0] : o_ptr[i]) : 0.0f;
        v = elem_chain_apply(v, o, desc.code[k], desc.chain_is_lhs[k], desc.p0[k], desc.p1[k]);
    }

    dst[i] = v;
}

template <bool contiguous_src>
static __global__ void k_elem_chain_vec4(const float * src,
                                         float * dst,
                                         const tq_chain_desc desc,
                                         const int64_t n4) {
    const int64_t i4 = (int64_t) blockIdx.x * TQ_CHAIN_BLOCK + threadIdx.x;
    ggml_cuda_pdl_sync();
    ggml_cuda_pdl_lc();
#if defined(GGML_CUDA_USE_PDL) && __CUDA_ARCH__ >= GGML_CUDA_CC_HOPPER
    asm("" : "+l"(src));
#endif
    if (i4 >= n4) {
        return;
    }

    float4 v;
    if constexpr (contiguous_src) {
        v = reinterpret_cast<const float4 *>(src)[i4];
    } else {
        const int64_t ne0_4 = desc.src_ne0 >> 2;
        const int64_t s1_4  = desc.src_s1  >> 2;
        v = reinterpret_cast<const float4 *>(src)[(i4 / ne0_4) * s1_4 + (i4 % ne0_4)];
    }

#pragma unroll 1
    for (int k = 0; k < desc.n_ops; ++k) {
        const float * o_ptr = desc.other[k];
        float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (o_ptr) {
            if (desc.bcast[k]) {
                const float s = o_ptr[0];
                o = make_float4(s, s, s, s);
            } else {
                o = reinterpret_cast<const float4 *>(o_ptr)[i4];
            }
        }
        const int   code = desc.code[k];
        const int   lhs  = desc.chain_is_lhs[k];
        const float p0   = desc.p0[k];
        const float p1   = desc.p1[k];
        v.x = elem_chain_apply(v.x, o.x, code, lhs, p0, p1);
        v.y = elem_chain_apply(v.y, o.y, code, lhs, p0, p1);
        v.z = elem_chain_apply(v.z, o.z, code, lhs, p0, p1);
        v.w = elem_chain_apply(v.w, o.w, code, lhs, p0, p1);
    }

    reinterpret_cast<float4 *>(dst)[i4] = v;
}

void ggml_cuda_op_elem_chain(ggml_backend_cuda_context & ctx,
                             const float * src, float * dst, int64_t n,
                             const tq_chain_desc & desc) {
    if (n <= 0) {
        return;
    }
    const bool cont_src = desc.src_s1 == desc.src_ne0;
    bool can_vec4 = (n & 3) == 0 && (uintptr_t(src) & 15) == 0 && (uintptr_t(dst) & 15) == 0 &&
        (cont_src || ((desc.src_ne0 > 0) && (desc.src_ne0 & 3) == 0 && (desc.src_s1 & 3) == 0));
    for (int k = 0; can_vec4 && k < desc.n_ops; ++k) {
        if (desc.other[k] != nullptr && !desc.bcast[k] && (uintptr_t(desc.other[k]) & 15) != 0) {
            can_vec4 = false;
        }
    }
    if (can_vec4) {
        const int64_t n4 = n >> 2;
        const int64_t nblocks = (n4 + TQ_CHAIN_BLOCK - 1) / TQ_CHAIN_BLOCK;
        const ggml_cuda_kernel_launch_params params(dim3((unsigned) nblocks), dim3(TQ_CHAIN_BLOCK), 0, ctx.stream());
        if (cont_src) {
            ggml_cuda_kernel_launch(k_elem_chain_vec4<true>, params, src, dst, desc, n4);
        } else {
            ggml_cuda_kernel_launch(k_elem_chain_vec4<false>, params, src, dst, desc, n4);
        }
    } else {
        const int64_t nblocks = (n + TQ_CHAIN_BLOCK - 1) / TQ_CHAIN_BLOCK;
        const ggml_cuda_kernel_launch_params params(dim3((unsigned) nblocks), dim3(TQ_CHAIN_BLOCK), 0, ctx.stream());
        ggml_cuda_kernel_launch(k_elem_chain, params, src, dst, desc, n);
    }
    CUDA_CHECK(cudaGetLastError());
}
