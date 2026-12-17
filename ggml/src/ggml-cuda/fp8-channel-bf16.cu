#include "fp8-channel-bf16.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 12080
#include "unary.cuh"
#include <algorithm>
#include <cublasLt.h>

namespace {

template<int Capacity = 0, bool FuseSwiGLU = false>
__global__ void pack_bf16(const float * src, const float * up, nv_bfloat16 * dst,
        const int32_t * marker, int64_t k, int64_t m) {
    const int64_t row = blockIdx.x;
    const auto load = [&](int64_t col) {
        if (row >= m) return 0.0f;
        const int64_t index = row*k + col;
        if constexpr (FuseSwiGLU) {
            return ggml_cuda_op_silu_single(src[index]) * up[index];
        } else {
            return src[index];
        }
    };
    float retained[Capacity > 0 ? Capacity : 1];
    float maximum = 0.0f;
    if constexpr (Capacity > 0) {
#pragma unroll
        for (int i = 0; i < Capacity; ++i) {
            retained[i] = load(threadIdx.x + i*256);
            maximum = fmaxf(maximum, fabsf(retained[i]));
        }
    } else if (row < m) {
        for (int64_t col = threadIdx.x; col < k; col += blockDim.x) {
            maximum = fmaxf(maximum, fabsf(load(col)));
        }
    }
    __shared__ float maxima[256 / WARP_SIZE];
    maximum = block_reduce<block_reduce_method::MAX, 256>(maximum, maxima);
    const float upper_bound = __int_as_float(marker[0]);
    if (upper_bound > 0.0f) maximum = fminf(maximum, upper_bound);
    const float scale = maximum / 448.0f;
    const float inverse = maximum == 0.0f ? 0.0f : 1.0f / scale;
    const auto emit = [&](int64_t col, float value) {
        const __nv_fp8_e4m3 q(value * inverse);
        // Keep this rounding before GEMM; applying scale after native FP8 MMA
        // is not numerically equivalent to the ordinary BF16 execution path.
        dst[row*k + col] = __float2bfloat16_rn(float(q) * scale);
    };
    if constexpr (Capacity > 0) {
#pragma unroll
        for (int i = 0; i < Capacity; ++i) emit(threadIdx.x + i*256, retained[i]);
    } else {
        for (int64_t col = threadIdx.x; col < k; col += blockDim.x) emit(col, load(col));
    }
}

static __device__ uint16_t bf16_bits(uint8_t value) {
    const unsigned magnitude = value & 127;
    if (magnitude >= 8 && magnitude != 127) {
        return uint16_t((unsigned(value & 128) << 8) | ((magnitude << 4) + 0x3c00));
    }
    // Preserve CUDA's signed-zero, subnormal and NaN conversions.
    __nv_fp8_e4m3 x;
    x.__x = value;
    return __bfloat16_as_ushort(__float2bfloat16_rn(float(x)));
}

__global__ void unpack_bf16(const uint32_t * src, uint2 * dst, int64_t groups) {
    const int64_t i = int64_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (i >= groups) return;
    const uint32_t x = src[i];
    dst[i] = make_uint2(uint32_t(bf16_bits(x)) | (uint32_t(bf16_bits(x >> 8)) << 16),
                       uint32_t(bf16_bits(x >> 16)) | (uint32_t(bf16_bits(x >> 24)) << 16));
}

__global__ void scale_output(const float * src, float * dst,
        const nv_bfloat16 * scale, int64_t n, int64_t count) {
    const int64_t i = int64_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (i < count) dst[i] = src[i] * float(scale[i % n]);
}

struct matmul_plan {
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
    cublasLtMatmulPreference_t preference = nullptr;
    ~matmul_plan() {
        if (preference) cublasLtMatmulPreferenceDestroy(preference);
        if (c) cublasLtMatrixLayoutDestroy(c);
        if (b) cublasLtMatrixLayoutDestroy(b);
        if (a) cublasLtMatrixLayoutDestroy(a);
        if (op) cublasLtMatmulDescDestroy(op);
    }
};

static bool algo_attribute(const cublasLtMatmulAlgo_t & algo,
        cublasLtMatmulAlgoConfigAttributes_t attribute, int expected) {
    int value = -1;
    size_t written = 0;
    return cublasLtMatmulAlgoConfigGetAttribute(&algo, attribute, &value, sizeof(value), &written) ==
        CUBLAS_STATUS_SUCCESS && written == sizeof(value) && value == expected;
}

} // namespace

bool ggml_cuda_mul_mat_fp8_channel_bf16(ggml_backend_cuda_context & ctx, ggml_tensor * dst, bool fuse_swiglu) {
    const auto * w = dst->src[0];
    const auto * x = dst->src[1];
    const auto * scale = dst->src[2];
    const auto * marker = dst->src[3];
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (cc < 1200 || cc >= 1300 || w->type != GGML_TYPE_F8_E4M3 ||
            x->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            !scale || scale->type != GGML_TYPE_BF16 || !marker || marker->type != GGML_TYPE_I32 ||
            ggml_nelements(marker) != 1 || !ggml_is_contiguous(marker) ||
            !ggml_is_contiguous(w) || !ggml_is_contiguous(x) ||
            !ggml_is_contiguous(scale) || !ggml_is_contiguous(dst) ||
            w->ne[2] != 1 || w->ne[3] != 1 || x->ne[2] != 1 || x->ne[3] != 1 ||
            x->ne[0] != w->ne[0] || dst->ne[0] != w->ne[1] || dst->ne[1] != x->ne[1] ||
            scale->ne[0] != w->ne[1] || ggml_nelements(scale) != w->ne[1] ||
            w->ne[0] % 16 || w->ne[1] % 16 || x->ne[1] < 32 || uintptr_t(w->data) % 16 ||
            ggml_cuda_humming_fp8_is_repacked(w) || ctx.humming_bf16_activations.count(x) ||
            ctx.humming_bf16_activation_uses.count(x)) return false;
    const int64_t k = w->ne[0], n = w->ne[1], m = x->ne[1], padded_m = (m + 15)/16*16;
    if (fuse_swiglu) {
        if (m < 384 || (k != 5120 && k != 17408) || x->op != GGML_OP_GLU ||
                ggml_get_glu_op(x) != GGML_GLU_OP_SWIGLU || ggml_get_op_params_i32(x, 1) ||
                !x->src[0] || !x->src[1]) return false;
        for (const auto * input : { x->src[0], x->src[1] }) {
            if (input->type != GGML_TYPE_F32 || !ggml_is_contiguous(input) ||
                    !ggml_are_same_shape(input, x) || ctx.humming_bf16_activations.count(input) ||
                    ctx.humming_bf16_activation_uses.count(input)) return false;
        }
    }
    matmul_plan plan;
    CUBLAS_CHECK(cublasLtMatmulDescCreate(&plan.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    const cublasOperation_t transpose = CUBLAS_OP_T;
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(plan.op, CUBLASLT_MATMUL_DESC_TRANSA, &transpose, sizeof(transpose)));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&plan.a, CUDA_R_16BF, k, n, k));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&plan.b, CUDA_R_16BF, k, padded_m, k));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&plan.c, CUDA_R_32F, n, padded_m, n));
    CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&plan.preference));
    const size_t max_workspace = 8*1024*1024;
    CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(plan.preference,
        CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_workspace, sizeof(max_workspace)));
    const auto handle = reinterpret_cast<cublasLtHandle_t>(ctx.cublas_handle());
    int version = 0;
    CUBLAS_CHECK(cublasGetVersion(ctx.cublas_handle(), &version));
    // Only these runtime/shapes/configurations have exact-output and PP gates.
    // Never select a heuristic by ordinal: other releases can put split-K there.
    const bool tune = cc == 1200 && version == 120804 && k == 5120 && m == 2048 &&
        (n == 6144 || n == 14336 || n == 17408);
    cublasLtMatmulHeuristicResult_t choices[3]{};
    int count = 0;
    const auto status = cublasLtMatmulAlgoGetHeuristic(handle, plan.op, plan.a, plan.b,
        plan.c, plan.c, plan.preference, tune ? 3 : 1, choices, &count);
    if (status == CUBLAS_STATUS_NOT_SUPPORTED) return false;
    CUBLAS_CHECK(status);
    if (count == 0) return false;
    auto selected = choices[0];
    if (tune) {
        for (int i = 0; i < count; ++i) {
            const auto & candidate = choices[i];
            if (candidate.state == CUBLAS_STATUS_SUCCESS && candidate.workspaceSize <= max_workspace &&
                    algo_attribute(candidate.algo, CUBLASLT_ALGO_CONFIG_ID, 21) &&
                    algo_attribute(candidate.algo, CUBLASLT_ALGO_CONFIG_TILE_ID, n == 6144 ? 19 : 21) &&
                    algo_attribute(candidate.algo, CUBLASLT_ALGO_CONFIG_STAGES_ID, 10) &&
                    algo_attribute(candidate.algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, 1)) {
                selected = candidate;
                break;
            }
        }
    }
    CUBLAS_CHECK(selected.state);
    ggml_cuda_pool_alloc<nv_bfloat16> weights(ctx.pool(), n*k);
    ggml_cuda_pool_alloc<nv_bfloat16> input(ctx.pool(), padded_m*k);
    ggml_cuda_pool_alloc<float> output(ctx.pool(), n*padded_m);
    ggml_cuda_pool_alloc<char> workspace(ctx.pool(), std::max(size_t(1), selected.workspaceSize));
    const auto * src = static_cast<const float *>(fuse_swiglu ? x->src[0]->data : x->data);
    const auto * up = fuse_swiglu ? static_cast<const float *>(x->src[1]->data) : nullptr;
    const auto * bound = static_cast<const int32_t *>(marker->data);
    if (fuse_swiglu) {
        if (k == 5120) pack_bf16<20, true><<<padded_m, 256, 0, ctx.stream()>>>(src, up, input.get(), bound, k, m);
        else           pack_bf16<68, true><<<padded_m, 256, 0, ctx.stream()>>>(src, up, input.get(), bound, k, m);
    } else if (k == 5120) {
        pack_bf16<20><<<padded_m, 256, 0, ctx.stream()>>>(src, up, input.get(), bound, k, m);
    } else if (k == 17408) {
        pack_bf16<68><<<padded_m, 256, 0, ctx.stream()>>>(src, up, input.get(), bound, k, m);
    } else {
        pack_bf16<<<padded_m, 256, 0, ctx.stream()>>>(src, up, input.get(), bound, k, m);
    }
    unpack_bf16<<<(n*k/4 + 255)/256, 256, 0, ctx.stream()>>>(
        static_cast<const uint32_t *>(w->data), reinterpret_cast<uint2 *>(weights.get()), n*k/4);
    CUDA_CHECK(cudaGetLastError());
    const float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasLtMatmul(handle, plan.op, &alpha, weights.get(), plan.a, input.get(), plan.b,
        &beta, output.get(), plan.c, output.get(), plan.c, &selected.algo,
        workspace.get(), selected.workspaceSize, ctx.stream()));
    scale_output<<<(n*m + 255)/256, 256, 0, ctx.stream()>>>(output.get(), static_cast<float *>(dst->data),
        static_cast<const nv_bfloat16 *>(scale->data), n, n*m);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

namespace {

static __device__ __forceinline__ uint4 fp8_t8_ld_w_u4(const void * ptr, int l2_mode, uint64_t l2_pol) {
    uint4 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (l2_mode != 0) {
        asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
            : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr), "l"(l2_pol));
    } else {
        asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
            : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    }
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    GGML_UNUSED(l2_pol);
    if (l2_mode == 2) {
        asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
            : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    } else {
        asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
            : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    }
#else
    GGML_UNUSED_VARS(ptr, l2_mode, l2_pol);
    v = make_uint4(0u, 0u, 0u, 0u);
#endif
    return v;
}

static __device__ __forceinline__ float fp8_decode_restore_scale() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE && !(__CUDA_ARCH__ >= 890 && CUDART_VERSION >= 12080)
    return 256.0f;
#else
    return 1.0f;
#endif
}

static __device__ __forceinline__ uint32_t fp8x2_to_f16x2_u32(uint16_t bits) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890 && CUDART_VERSION >= 12080
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(bits));
    return h2;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    // Branchless bit-exact E4M3FNx2 -> FP16x2 * 2^-8 for all 254 finite E4M3FN values
    // (normals, all 7 subnormals, and +-0). Restored once in F32 epilogue by * 256.0f.
    const uint32_t b  = (uint32_t) bits;
    const uint32_t s  = ((b & 0x0080U) << 8) | ((b & 0x8000U) << 16);
    const uint32_t em = ((b & 0x007FU) << 7) | ((b & 0x7F00U) << 15);
    return s | em;
#else
    __nv_fp8x2_e4m3 fp8;
    fp8.__x = bits;
    const __half2 hp = static_cast<__half2>(fp8);
    return *reinterpret_cast<const uint32_t *>(&hp);
#endif
}

static __device__ __forceinline__ uint4 fp8_u2_to_f16_u4(uint2 w) {
    return make_uint4(
        fp8x2_to_f16x2_u32((uint16_t)(w.x & 0xFFFFU)),
        fp8x2_to_f16x2_u32((uint16_t)(w.x >> 16)),
        fp8x2_to_f16x2_u32((uint16_t)(w.y & 0xFFFFU)),
        fp8x2_to_f16x2_u32((uint16_t)(w.y >> 16)));
}

static __device__ __forceinline__ float fp8_warp_sum4(float r0, float r1, float r2, float r3, int lane) {
    const bool u16 = (lane & 16) != 0;
    const float p0 = (u16 ? r2 : r0) + __shfl_xor_sync(0xffffffffu, u16 ? r0 : r2, 16);
    const float p1 = (u16 ? r3 : r1) + __shfl_xor_sync(0xffffffffu, u16 ? r1 : r3, 16);
    const bool u8  = (lane & 8) != 0;
    float s = (u8 ? p1 : p0) + __shfl_xor_sync(0xffffffffu, u8 ? p0 : p1, 8);
    s += __shfl_xor_sync(0xffffffffu, s, 4);
    s += __shfl_xor_sync(0xffffffffu, s, 2);
    s += __shfl_xor_sync(0xffffffffu, s, 1);
    return s;
}

static __global__ void f32_to_f16_fp8_kernel(const float * __restrict__ src, __half * __restrict__ dst, int64_t n4) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        const float4 v = reinterpret_cast<const float4 *>(src)[i];
        const __half2 h0 = __floats2half2_rn(v.x, v.y);
        const __half2 h1 = __floats2half2_rn(v.z, v.w);
        uint2 u;
        u.x = *reinterpret_cast<const uint32_t *>(&h0);
        u.y = *reinterpret_cast<const uint32_t *>(&h1);
        reinterpret_cast<uint2 *>(dst)[i] = u;
    }
}

struct fp8_t8_multi_desc {
    const uint8_t * W[4];
    const void    * S[4];
    float         * dst[4];
    int             row_ends[4];
    int             n_outs;
};

template <int NWARPS, int M_TILE, bool SCALE_BF16, int N_TILES = 1, int MIN_BLKS = 1, bool X_FP16 = false>
static __global__ __launch_bounds__(NWARPS * 32, MIN_BLKS) void mul_mat_fp8_row_t8_mma_kernel(
        const fp8_t8_multi_desc desc,
        const void    * X_raw,
        const int64_t K,
        const int64_t T,
        const int64_t stride_x,
        const int     w_immutable,
        const int     l2_mode,
        const float * hc_res,
        const float * hc_inj,
        const int64_t hc_inj_sp0,
        const int64_t hc_inj_sp1,
        const float   hc_inj_scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    static_assert(M_TILE == 8 || M_TILE == 16 || M_TILE == 32, "M_TILE must be 8, 16, or 32");
    constexpr int K_STEP = 64; // 16 bytes (uint4) per lane x 4 lanes = 64B coalesced!
    constexpr int T_MAX  = 8 * N_TILES;
    constexpr int M_SUB  = (M_TILE == 32) ? 2 : 1;

    const int lane = threadIdx.x; // 0..31
    const int warp = threadIdx.y; // 0..NWARPS-1
    const int tid  = warp * 32 + lane;
    const int64_t m0_glob = (int64_t) blockIdx.x * M_TILE;
    const int gid = lane >> 2; // 0..7
    const int gth = lane & 3;  // 0..3

    const uint8_t * W       = desc.W[0];
    const void    * S_ptr   = desc.S[0];
    float         * dst_ptr = desc.dst[0];
    int64_t         m_base  = 0;
    int64_t         m_end   = desc.row_ends[0];
    if (desc.n_outs > 1) {
        if (m0_glob >= desc.row_ends[0]) {
            W = desc.W[1]; S_ptr = desc.S[1]; dst_ptr = desc.dst[1];
            m_base = desc.row_ends[0]; m_end = desc.row_ends[1];
        }
        if (desc.n_outs > 2 && m0_glob >= desc.row_ends[1]) {
            W = desc.W[2]; S_ptr = desc.S[2]; dst_ptr = desc.dst[2];
            m_base = desc.row_ends[1]; m_end = desc.row_ends[2];
        }
        if (desc.n_outs > 3 && m0_glob >= desc.row_ends[2]) {
            W = desc.W[3]; S_ptr = desc.S[3]; dst_ptr = desc.dst[3];
            m_base = desc.row_ends[2]; m_end = desc.row_ends[3];
        }
    }
    const int64_t   M       = m_end - m_base;
    const int64_t   m0      = m0_glob - m_base;

    uint64_t l2_pol = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (l2_mode == 1) {
        asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(l2_pol));
    } else if (l2_mode == 2) {
        asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(l2_pol));
    }
#endif

    const int64_t row0 = m0 + gid;
    const bool valid0  = (row0 < M);
    const uint8_t * w0_row = valid0 ? (W + row0 * K + gth * 16) : nullptr;
    const int64_t row1 = m0 + gid + 8;
    const bool valid1  = (M_TILE >= 16) && (row1 < M);
    const uint8_t * w1_row = valid1 ? (W + row1 * K + gth * 16) : nullptr;
    const int64_t row2 = m0 + gid + 16;
    const bool valid2  = (M_TILE == 32) && (row2 < M);
    const uint8_t * w2_row = valid2 ? (W + row2 * K + gth * 16) : nullptr;
    const int64_t row3 = m0 + gid + 24;
    const bool valid3  = (M_TILE == 32) && (row3 < M);
    const uint8_t * w3_row = valid3 ? (W + row3 * K + gth * 16) : nullptr;

    // Hoist per-token X base pointers once before the K-loop.
    const float  * x_tok_f[N_TILES];
    const __half * x_tok_h[N_TILES];
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        const int t_idx = nt * 8 + gid;
        if constexpr (X_FP16) {
            x_tok_h[nt] = (t_idx < T) ? (static_cast<const __half *>(X_raw) + (int64_t) t_idx * stride_x + gth * 16) : nullptr;
            x_tok_f[nt] = nullptr;
        } else {
            x_tok_f[nt] = (t_idx < T) ? (static_cast<const float *>(X_raw) + (int64_t) t_idx * stride_x + gth * 16) : nullptr;
            x_tok_h[nt] = nullptr;
        }
    }

    float c[M_SUB][N_TILES][4];
#pragma unroll
    for (int ms = 0; ms < M_SUB; ++ms) {
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            c[ms][nt][0] = 0.0f; c[ms][nt][1] = 0.0f; c[ms][nt][2] = 0.0f; c[ms][nt][3] = 0.0f;
        }
    }

    const int64_t k_stride = (int64_t) NWARPS * K_STEP;
    const int64_t k_init   = (int64_t) warp * K_STEP;

    auto mma_half = [&](const uint4 w0_f8, const uint4 w1_f8, const uint4 w2_f8, const uint4 w3_f8, bool hi, int64_t k_base_off) {
        const uint4 w0 = hi ? fp8_u2_to_f16_u4(make_uint2(w0_f8.z, w0_f8.w))
                            : fp8_u2_to_f16_u4(make_uint2(w0_f8.x, w0_f8.y));
        const uint4 w1 = (M_TILE >= 16)
            ? (hi ? fp8_u2_to_f16_u4(make_uint2(w1_f8.z, w1_f8.w))
                  : fp8_u2_to_f16_u4(make_uint2(w1_f8.x, w1_f8.y)))
            : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            uint32_t bx0 = 0u, bx1 = 0u, bx2 = 0u, bx3 = 0u;
            if constexpr (X_FP16) {
                if (x_tok_h[nt] != nullptr) {
                    const uint4 xv = *reinterpret_cast<const uint4 *>(x_tok_h[nt] + k_base_off);
                    bx0 = xv.x; bx1 = xv.y; bx2 = xv.z; bx3 = xv.w;
                }
            } else {
                if (x_tok_f[nt] != nullptr) {
                    const float * xp = x_tok_f[nt] + k_base_off;
                    const float4 xf0 = *reinterpret_cast<const float4 *>(xp);
                    const float4 xf1 = *reinterpret_cast<const float4 *>(xp + 4);
                    const __half2 h0 = __floats2half2_rn(xf0.x, xf0.y);
                    const __half2 h1 = __floats2half2_rn(xf0.z, xf0.w);
                    const __half2 h2 = __floats2half2_rn(xf1.x, xf1.y);
                    const __half2 h3 = __floats2half2_rn(xf1.z, xf1.w);
                    bx0 = *reinterpret_cast<const uint32_t *>(&h0);
                    bx1 = *reinterpret_cast<const uint32_t *>(&h1);
                    bx2 = *reinterpret_cast<const uint32_t *>(&h2);
                    bx3 = *reinterpret_cast<const uint32_t *>(&h3);
                }
            }
            const uint32_t a1_0 = (M_TILE >= 16) ? w1.x : 0u;
            const uint32_t a3_0 = (M_TILE >= 16) ? w1.y : 0u;
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                : "+f"(c[0][nt][0]), "+f"(c[0][nt][1]), "+f"(c[0][nt][2]), "+f"(c[0][nt][3])
                : "r"(w0.x), "r"(a1_0), "r"(w0.y), "r"(a3_0), "r"(bx0), "r"(bx1));
            const uint32_t a1_1 = (M_TILE >= 16) ? w1.z : 0u;
            const uint32_t a3_1 = (M_TILE >= 16) ? w1.w : 0u;
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                : "+f"(c[0][nt][0]), "+f"(c[0][nt][1]), "+f"(c[0][nt][2]), "+f"(c[0][nt][3])
                : "r"(w0.z), "r"(a1_1), "r"(w0.w), "r"(a3_1), "r"(bx2), "r"(bx3));
            if constexpr (M_TILE == 32) {
                const uint4 w2 = hi ? fp8_u2_to_f16_u4(make_uint2(w2_f8.z, w2_f8.w))
                                    : fp8_u2_to_f16_u4(make_uint2(w2_f8.x, w2_f8.y));
                const uint4 w3 = hi ? fp8_u2_to_f16_u4(make_uint2(w3_f8.z, w3_f8.w))
                                    : fp8_u2_to_f16_u4(make_uint2(w3_f8.x, w3_f8.y));
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                    : "+f"(c[1][nt][0]), "+f"(c[1][nt][1]), "+f"(c[1][nt][2]), "+f"(c[1][nt][3])
                    : "r"(w2.x), "r"(w3.x), "r"(w2.y), "r"(w3.y), "r"(bx0), "r"(bx1));
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                    : "+f"(c[1][nt][0]), "+f"(c[1][nt][1]), "+f"(c[1][nt][2]), "+f"(c[1][nt][3])
                    : "r"(w2.z), "r"(w3.z), "r"(w2.w), "r"(w3.w), "r"(bx2), "r"(bx3));
            }
        }
    };

    auto mma_step = [&](const uint4 w0_f8, const uint4 w1_f8, const uint4 w2_f8, const uint4 w3_f8, int64_t k) {
        mma_half(w0_f8, w1_f8, w2_f8, w3_f8, false, k);
        mma_half(w0_f8, w1_f8, w2_f8, w3_f8, true,  k + 8);
    };

    if (!w_immutable) {
        ggml_cuda_pdl_sync();
    }
    uint4 w0_nxt = make_uint4(0u, 0u, 0u, 0u);
    uint4 w1_nxt = make_uint4(0u, 0u, 0u, 0u);
    uint4 w2_nxt = make_uint4(0u, 0u, 0u, 0u);
    uint4 w3_nxt = make_uint4(0u, 0u, 0u, 0u);
    if (k_init < K) {
        if (valid0) { w0_nxt = fp8_t8_ld_w_u4(w0_row + k_init, l2_mode, l2_pol); }
        if constexpr (M_TILE >= 16) {
            if (valid1) { w1_nxt = fp8_t8_ld_w_u4(w1_row + k_init, l2_mode, l2_pol); }
        }
        if constexpr (M_TILE == 32) {
            if (valid2) { w2_nxt = fp8_t8_ld_w_u4(w2_row + k_init, l2_mode, l2_pol); }
            if (valid3) { w3_nxt = fp8_t8_ld_w_u4(w3_row + k_init, l2_mode, l2_pol); }
        }
    }
    if (w_immutable) {
        ggml_cuda_pdl_sync();
    }
    ggml_cuda_pdl_lc();

    if (k_init < K) {
        if constexpr (M_TILE == 16) {
            if (m0 + 16 <= M) {
#pragma unroll 2
                for (int64_t k = k_init; k < K; k += k_stride) {
                    const uint4 w0_cur = w0_nxt;
                    const uint4 w1_cur = w1_nxt;
                    const int64_t kn = k + k_stride;
                    if (kn < K) {
                        w0_nxt = fp8_t8_ld_w_u4(w0_row + kn, l2_mode, l2_pol);
                        w1_nxt = fp8_t8_ld_w_u4(w1_row + kn, l2_mode, l2_pol);
                    }
                    mma_step(w0_cur, w1_cur, w2_nxt, w3_nxt, k);
                }
            } else {
                for (int64_t k = k_init; k < K; k += k_stride) {
                    const uint4 w0_cur = w0_nxt;
                    const uint4 w1_cur = w1_nxt;
                    const int64_t kn = k + k_stride;
                    if (kn < K) {
                        if (valid0) { w0_nxt = fp8_t8_ld_w_u4(w0_row + kn, l2_mode, l2_pol); }
                        if (valid1) { w1_nxt = fp8_t8_ld_w_u4(w1_row + kn, l2_mode, l2_pol); }
                    }
                    mma_step(w0_cur, w1_cur, w2_nxt, w3_nxt, k);
                }
            }
        } else {
#pragma unroll 2
            for (int64_t k = k_init; k < K; k += k_stride) {
                const uint4 w0_cur = w0_nxt;
                const uint4 w1_cur = w1_nxt;
                const uint4 w2_cur = w2_nxt;
                const uint4 w3_cur = w3_nxt;
                const int64_t kn = k + k_stride;
                if (kn < K) {
                    if (valid0) { w0_nxt = fp8_t8_ld_w_u4(w0_row + kn, l2_mode, l2_pol); }
                    if constexpr (M_TILE >= 16) {
                        if (valid1) { w1_nxt = fp8_t8_ld_w_u4(w1_row + kn, l2_mode, l2_pol); }
                    }
                    if constexpr (M_TILE == 32) {
                        if (valid2) { w2_nxt = fp8_t8_ld_w_u4(w2_row + kn, l2_mode, l2_pol); }
                        if (valid3) { w3_nxt = fp8_t8_ld_w_u4(w3_row + kn, l2_mode, l2_pol); }
                    }
                }
                mma_step(w0_cur, w1_cur, w2_cur, w3_cur, k);
            }
        }
    }

    __shared__ float s_C[NWARPS][T_MAX][M_TILE + 4];
    __shared__ float s_pv[T_MAX][4];
    if (hc_res != nullptr && tid < (int) T * 4) {
        const int ht = tid >> 2;
        const int hh = tid & 3;
        const float pv_raw = hc_inj[(int64_t) hh * hc_inj_sp0 + (int64_t) ht * hc_inj_sp1];
        const float scaled = __fmaf_rn(hc_inj_scale, pv_raw, 0.0f);
        s_pv[ht][hh] = __fmaf_rn(2.0f, 1.0f / (1.0f + expf(-scaled)), 0.0f);
    }
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        s_C[warp][nt * 8 + 2 * gth + 0][gid] = c[0][nt][0];
        s_C[warp][nt * 8 + 2 * gth + 1][gid] = c[0][nt][1];
        if constexpr (M_TILE >= 16) {
            s_C[warp][nt * 8 + 2 * gth + 0][gid + 8] = c[0][nt][2];
            s_C[warp][nt * 8 + 2 * gth + 1][gid + 8] = c[0][nt][3];
        }
        if constexpr (M_TILE == 32) {
            s_C[warp][nt * 8 + 2 * gth + 0][gid + 16] = c[1][nt][0];
            s_C[warp][nt * 8 + 2 * gth + 1][gid + 16] = c[1][nt][1];
            s_C[warp][nt * 8 + 2 * gth + 0][gid + 24] = c[1][nt][2];
            s_C[warp][nt * 8 + 2 * gth + 1][gid + 24] = c[1][nt][3];
        }
    }
    __syncthreads();

    for (int idx = tid; idx < M_TILE * T_MAX; idx += NWARPS * 32) {
        const int r = idx % M_TILE;
        const int t = idx / M_TILE;
        const int64_t row = m0 + r;
        if (t < T && row < M) {
            float val = 0.0f;
#pragma unroll
            for (int w = 0; w < NWARPS; ++w) {
                val += s_C[w][t][r];
            }
            const float sc = SCALE_BF16
                ? __bfloat162float(reinterpret_cast<const nv_bfloat16 *>(S_ptr)[row])
                : reinterpret_cast<const float *>(S_ptr)[row];
            val *= sc * fp8_decode_restore_scale();
            if (hc_res != nullptr) {
#pragma unroll
                for (int hh = 0; hh < 4; ++hh) {
                    const int64_t hc_idx = ((int64_t) t * 4 + hh) * M + row;
                    dst_ptr[hc_idx] = __fadd_rn(hc_res[hc_idx], __fmul_rn(val, s_pv[t][hh]));
                }
            } else {
                dst_ptr[(int64_t) t * M + row] = val;
            }
        }
    }
#else
    GGML_UNUSED_VARS(desc, X_raw, K, T, stride_x, w_immutable, l2_mode,
        hc_res, hc_inj, hc_inj_sp0, hc_inj_sp1, hc_inj_scale);
    NO_DEVICE_CODE;
#endif
}

template <int NWARPS, int M_TILE, bool SCALE_BF16, int N_TILES = 1, int MIN_BLKS = 2, bool X_FP16 = false>
static __global__ __launch_bounds__(NWARPS * 32, MIN_BLKS) void mul_mat_fp8_row_t8_mma_swiglu_kernel(
        const uint8_t * W_up,
        const void    * S_up,
        const uint8_t * W_gate,
        const void    * S_gate,
        const void    * X_raw,
        float         * dst_ptr,
        __half        * dst_f16,
        const int64_t M,
        const int64_t K,
        const int64_t T,
        const int64_t stride_x,
        const int     w_immutable) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    static_assert(M_TILE == 4 || M_TILE == 8, "M_TILE must be 4 or 8");
    constexpr int K_STEP = 64; // 16 bytes (uint4) per lane x 4 lanes = 64B coalesced!
    constexpr int T_MAX  = 8 * N_TILES;

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid  = warp * 32 + lane;
    const int64_t m0 = (int64_t) blockIdx.x * M_TILE;
    const int gid = lane >> 2;
    const int gth = lane & 3;

    uint64_t l2_pol = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(l2_pol));
#endif

    const int64_t row = m0 + gid;
    const bool valid  = (gid < M_TILE) && (row < M);
    const uint8_t * wu_row = valid ? (W_up   + row * K + gth * 16) : nullptr;
    const uint8_t * wg_row = valid ? (W_gate + row * K + gth * 16) : nullptr;

    const float  * x_tok_f[N_TILES];
    const __half * x_tok_h[N_TILES];
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        const int t_idx = nt * 8 + gid;
        if constexpr (X_FP16) {
            x_tok_h[nt] = (t_idx < T) ? (static_cast<const __half *>(X_raw) + (int64_t) t_idx * stride_x + gth * 16) : nullptr;
            x_tok_f[nt] = nullptr;
        } else {
            x_tok_f[nt] = (t_idx < T) ? (static_cast<const float *>(X_raw) + (int64_t) t_idx * stride_x + gth * 16) : nullptr;
            x_tok_h[nt] = nullptr;
        }
    }

    float c[N_TILES][4];
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        c[nt][0] = 0.0f; c[nt][1] = 0.0f; c[nt][2] = 0.0f; c[nt][3] = 0.0f;
    }

    const int64_t k_stride = (int64_t) NWARPS * K_STEP;
    const int64_t k_init   = (int64_t) warp * K_STEP;

    if (!w_immutable) {
        ggml_cuda_pdl_sync();
    }
    uint4 wu_nxt = make_uint4(0u, 0u, 0u, 0u);
    uint4 wg_nxt = make_uint4(0u, 0u, 0u, 0u);
    if (k_init < K && valid) {
        wu_nxt = fp8_t8_ld_w_u4(wu_row + k_init, 1, l2_pol);
        wg_nxt = fp8_t8_ld_w_u4(wg_row + k_init, 1, l2_pol);
    }
    if (w_immutable) {
        ggml_cuda_pdl_sync();
    }
    ggml_cuda_pdl_lc();

    auto mma_gu_half = [&](const uint4 wu, const uint4 wg, int64_t k_off) {
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            uint32_t bx0 = 0u, bx1 = 0u, bx2 = 0u, bx3 = 0u;
            if constexpr (X_FP16) {
                if (x_tok_h[nt] != nullptr) {
                    const uint4 xv = *reinterpret_cast<const uint4 *>(x_tok_h[nt] + k_off);
                    bx0 = xv.x; bx1 = xv.y; bx2 = xv.z; bx3 = xv.w;
                }
            } else {
                if (x_tok_f[nt] != nullptr) {
                    const float * xp = x_tok_f[nt] + k_off;
                    const float4 xf0 = *reinterpret_cast<const float4 *>(xp);
                    const float4 xf1 = *reinterpret_cast<const float4 *>(xp + 4);
                    const __half2 h0 = __floats2half2_rn(xf0.x, xf0.y);
                    const __half2 h1 = __floats2half2_rn(xf0.z, xf0.w);
                    const __half2 h2 = __floats2half2_rn(xf1.x, xf1.y);
                    const __half2 h3 = __floats2half2_rn(xf1.z, xf1.w);
                    bx0 = *reinterpret_cast<const uint32_t *>(&h0);
                    bx1 = *reinterpret_cast<const uint32_t *>(&h1);
                    bx2 = *reinterpret_cast<const uint32_t *>(&h2);
                    bx3 = *reinterpret_cast<const uint32_t *>(&h3);
                }
            }
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                : "+f"(c[nt][0]), "+f"(c[nt][1]), "+f"(c[nt][2]), "+f"(c[nt][3])
                : "r"(wu.x), "r"(wg.x), "r"(wu.y), "r"(wg.y), "r"(bx0), "r"(bx1));
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                : "+f"(c[nt][0]), "+f"(c[nt][1]), "+f"(c[nt][2]), "+f"(c[nt][3])
                : "r"(wu.z), "r"(wg.z), "r"(wu.w), "r"(wg.w), "r"(bx2), "r"(bx3));
        }
    };

    if (k_init < K) {
#pragma unroll 2
        for (int64_t k = k_init; k < K; k += k_stride) {
            const uint4 wu_cur = wu_nxt;
            const uint4 wg_cur = wg_nxt;
            const int64_t kn = k + k_stride;
            if (kn < K && valid) {
                wu_nxt = fp8_t8_ld_w_u4(wu_row + kn, 1, l2_pol);
                wg_nxt = fp8_t8_ld_w_u4(wg_row + kn, 1, l2_pol);
            }
            mma_gu_half(fp8_u2_to_f16_u4(make_uint2(wu_cur.x, wu_cur.y)),
                        fp8_u2_to_f16_u4(make_uint2(wg_cur.x, wg_cur.y)), k);
            mma_gu_half(fp8_u2_to_f16_u4(make_uint2(wu_cur.z, wu_cur.w)),
                        fp8_u2_to_f16_u4(make_uint2(wg_cur.z, wg_cur.w)), k + 8);
        }
    }

    __shared__ float s_U[NWARPS][T_MAX][M_TILE + 4];
    __shared__ float s_G[NWARPS][T_MAX][M_TILE + 4];
    if (gid < M_TILE) {
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            s_U[warp][nt * 8 + 2 * gth + 0][gid] = c[nt][0];
            s_U[warp][nt * 8 + 2 * gth + 1][gid] = c[nt][1];
            s_G[warp][nt * 8 + 2 * gth + 0][gid] = c[nt][2];
            s_G[warp][nt * 8 + 2 * gth + 1][gid] = c[nt][3];
        }
    }
    __syncthreads();

    for (int idx = tid; idx < M_TILE * T_MAX; idx += NWARPS * 32) {
        const int r = idx % M_TILE;
        const int t = idx / M_TILE;
        const int64_t r_glob = m0 + r;
        if (t < T && r_glob < M) {
            float vu = 0.0f, vg = 0.0f;
#pragma unroll
            for (int w = 0; w < NWARPS; ++w) {
                vu += s_U[w][t][r];
                vg += s_G[w][t][r];
            }
            const float su = SCALE_BF16
                ? __bfloat162float(reinterpret_cast<const nv_bfloat16 *>(S_up)[r_glob])
                : reinterpret_cast<const float *>(S_up)[r_glob];
            const float sg = SCALE_BF16
                ? __bfloat162float(reinterpret_cast<const nv_bfloat16 *>(S_gate)[r_glob])
                : reinterpret_cast<const float *>(S_gate)[r_glob];
            const float rscale = fp8_decode_restore_scale();
            vu *= su * rscale;
            vg *= sg * rscale;
            const float out_val = ggml_cuda_op_silu_single(vg) * vu;
            const int64_t out_idx = (int64_t) t * M + r_glob;
            dst_ptr[out_idx] = out_val;
            if (dst_f16 != nullptr) {
                dst_f16[out_idx] = __float2half_rn(out_val);
            }
        }
    }
#else
    GGML_UNUSED_VARS(W_up, S_up, W_gate, S_gate, X_raw, dst_ptr, dst_f16, M, K, T, stride_x, w_immutable);
    NO_DEVICE_CODE;
#endif
}

static __device__ __forceinline__ uint2 fp8_t1_ld_w_u2(const void * ptr, int l2_mode) {
    uint2 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    if (l2_mode == 2) {
        asm volatile("ld.global.nc.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(ptr));
    } else {
        asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(ptr));
    }
#else
    GGML_UNUSED_VARS(ptr, l2_mode);
    v = make_uint2(0u, 0u);
#endif
    return v;
}

static __device__ __forceinline__ float fp8_u32_dot_f4(uint32_t w4, float4 xv) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    const uint32_t h01 = fp8x2_to_f16x2_u32((uint16_t)(w4 & 0xFFFFU));
    const uint32_t h23 = fp8x2_to_f16x2_u32((uint16_t)(w4 >> 16));
    const float2 f01 = __half22float2(*reinterpret_cast<const __half2 *>(&h01));
    const float2 f23 = __half22float2(*reinterpret_cast<const __half2 *>(&h23));
    return __fmaf_rn(f01.x, xv.x, __fmaf_rn(f01.y, xv.y, __fmaf_rn(f23.x, xv.z, f23.y * xv.w)));
#else
    GGML_UNUSED_VARS(w4, xv);
    return 0.0f;
#endif
}

static __device__ __forceinline__ void fp8_h4_to_f4_pair(uint4 xh, float4 & f0, float4 & f1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    const float2 a0 = __half22float2(*reinterpret_cast<const __half2 *>(&xh.x));
    const float2 a1 = __half22float2(*reinterpret_cast<const __half2 *>(&xh.y));
    const float2 a2 = __half22float2(*reinterpret_cast<const __half2 *>(&xh.z));
    const float2 a3 = __half22float2(*reinterpret_cast<const __half2 *>(&xh.w));
    f0 = make_float4(a0.x, a0.y, a1.x, a1.y);
    f1 = make_float4(a2.x, a2.y, a3.x, a3.y);
#else
    GGML_UNUSED_VARS(xh);
    f0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    f1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#endif
}

static __device__ __forceinline__ float fp8_u4_dot_x16(uint4 w, float4 x0, float4 x1, float4 x2, float4 x3) {
    return (fp8_u32_dot_f4(w.x, x0) + fp8_u32_dot_f4(w.y, x1)) +
           (fp8_u32_dot_f4(w.z, x2) + fp8_u32_dot_f4(w.w, x3));
}

// Dedicated Ampere (sm_86) streaming T=1 FP8 GEMV:
// ROW_WARPS x KSPLIT warps/CTA, ROWS_PER_WARP rows/row-warp, software-pipelined 128-bit streaming weight loads,
// optional FP16 activation loads (8 regs instead of 16 via split-half), optional 4 independent FMA chains,
// 4-row butterfly warp_sum4 (6 shuffles vs 20), parallel 4-lane epilogue.
template <int ROW_WARPS, int ROWS_PER_WARP, bool SCALE_BF16, int MIN_BLKS = 4, int KSPLIT = 1, bool X_FP16 = false, int ACC_CHAINS = 1, bool SBUF = false, bool HAS_ATTN_GATE = false>
static __global__ __launch_bounds__(ROW_WARPS * KSPLIT * 32, MIN_BLKS) void mul_mat_fp8_row_t1_gemv_kernel(
        const fp8_t8_multi_desc desc,
        const void    * __restrict__ X_raw,
        const int64_t K,
        const int     l2_mode,
        const float * __restrict__ hc_res,
        const float * __restrict__ hc_inj,
        const int64_t hc_inj_sp0,
        const float   hc_inj_scale,
        const float * __restrict__ attn_gate,
        const int     attn_gate_ne0,
        const int     attn_gate_s1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    static_assert(ACC_CHAINS == 1 || ACC_CHAINS == 4, "ACC_CHAINS must be 1 or 4");
    constexpr int ROWS_CTA = ROW_WARPS * ROWS_PER_WARP;
    const int lane     = threadIdx.x;
    const int warp     = threadIdx.y;
    const int row_warp = (KSPLIT == 1) ? warp : (warp % ROW_WARPS);
    const int k_slice  = (KSPLIT == 1) ? 0    : (warp / ROW_WARPS);
    const int64_t m0_glob = (int64_t) blockIdx.x * ROWS_CTA;

    const uint8_t * W       = desc.W[0];
    const void    * S_ptr   = desc.S[0];
    float         * dst_ptr = desc.dst[0];
    int64_t         m_base  = 0;
    int64_t         m_end   = desc.row_ends[0];
    if (desc.n_outs > 1) {
        if (m0_glob >= desc.row_ends[0]) {
            W = desc.W[1]; S_ptr = desc.S[1]; dst_ptr = desc.dst[1];
            m_base = desc.row_ends[0]; m_end = desc.row_ends[1];
        }
        if (desc.n_outs > 2 && m0_glob >= desc.row_ends[1]) {
            W = desc.W[2]; S_ptr = desc.S[2]; dst_ptr = desc.dst[2];
            m_base = desc.row_ends[1]; m_end = desc.row_ends[2];
        }
        if (desc.n_outs > 3 && m0_glob >= desc.row_ends[2]) {
            W = desc.W[3]; S_ptr = desc.S[3]; dst_ptr = desc.dst[3];
            m_base = desc.row_ends[2]; m_end = desc.row_ends[3];
        }
    }
    const int64_t M    = m_end - m_base;
    const int64_t row0 = (m0_glob - m_base) + row_warp * ROWS_PER_WARP;

    __shared__ float s_pv[4];
    if (hc_res != nullptr) {
        if (warp == 0 && lane < 4) {
            const float pv_raw = hc_inj[(int64_t) lane * hc_inj_sp0];
            const float scaled = __fmaf_rn(hc_inj_scale, pv_raw, 0.0f);
            s_pv[lane] = __fmaf_rn(2.0f, 1.0f / (1.0f + expf(-scaled)), 0.0f);
        }
        __syncthreads();
    }

    const uint8_t * w_row[ROWS_PER_WARP];
#pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        const int64_t row = row0 + r;
        w_row[r] = (row < M) ? (W + row * K) : nullptr;
    }

    float acc[ROWS_PER_WARP][ACC_CHAINS];
#pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
#pragma unroll
        for (int c = 0; c < ACC_CHAINS; ++c) {
            acc[r][c] = 0.0f;
        }
    }

    auto accum_x16 = [&](const uint4 (&wv_cur)[ROWS_PER_WARP], int64_t k) {
        if constexpr (X_FP16) {
            const uint4 * xh = reinterpret_cast<const uint4 *>(static_cast<const __half *>(X_raw) + k);
            float4 fx0, fx1;
            fp8_h4_to_f4_pair(xh[0], fx0, fx1);
#pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                if constexpr (ACC_CHAINS == 4) {
                    acc[r][0] += fp8_u32_dot_f4(wv_cur[r].x, fx0);
                    acc[r][1] += fp8_u32_dot_f4(wv_cur[r].y, fx1);
                } else {
                    acc[r][0] += fp8_u32_dot_f4(wv_cur[r].x, fx0) + fp8_u32_dot_f4(wv_cur[r].y, fx1);
                }
            }
            fp8_h4_to_f4_pair(xh[1], fx0, fx1);
#pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                if constexpr (ACC_CHAINS == 4) {
                    acc[r][2] += fp8_u32_dot_f4(wv_cur[r].z, fx0);
                    acc[r][3] += fp8_u32_dot_f4(wv_cur[r].w, fx1);
                } else {
                    acc[r][0] += fp8_u32_dot_f4(wv_cur[r].z, fx0) + fp8_u32_dot_f4(wv_cur[r].w, fx1);
                }
            }
        } else {
            const float4 * xp = reinterpret_cast<const float4 *>(static_cast<const float *>(X_raw) + k);
            float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            if constexpr (HAS_ATTN_GATE) {
                const float4 * gp = reinterpret_cast<const float4 *>(
                    attn_gate + (k / attn_gate_ne0) * (int64_t) attn_gate_s1 + (k % attn_gate_ne0));
                auto apply_sig = [](float4 & xv, const float4 gv) {
                    xv.x = __fmul_rn(xv.x, 1.0f / (1.0f + expf(-gv.x)));
                    xv.y = __fmul_rn(xv.y, 1.0f / (1.0f + expf(-gv.y)));
                    xv.z = __fmul_rn(xv.z, 1.0f / (1.0f + expf(-gv.z)));
                    xv.w = __fmul_rn(xv.w, 1.0f / (1.0f + expf(-gv.w)));
                };
                apply_sig(x0, gp[0]);
                apply_sig(x1, gp[1]);
                apply_sig(x2, gp[2]);
                apply_sig(x3, gp[3]);
            }
#pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                if constexpr (ACC_CHAINS == 4) {
                    acc[r][0] += fp8_u32_dot_f4(wv_cur[r].x, x0);
                    acc[r][1] += fp8_u32_dot_f4(wv_cur[r].y, x1);
                    acc[r][2] += fp8_u32_dot_f4(wv_cur[r].z, x2);
                    acc[r][3] += fp8_u32_dot_f4(wv_cur[r].w, x3);
                } else {
                    acc[r][0] += fp8_u4_dot_x16(wv_cur[r], x0, x1, x2, x3);
                }
            }
        }
    };

    if constexpr (KSPLIT > 1) {
        // Guaranteed (K % (KSPLIT * 512)) == 0 by host dispatch.
        const int64_t k_per_slice = K / KSPLIT;
        const int64_t k_beg = (int64_t) k_slice * k_per_slice + lane * 16;
        const int64_t k_end = (int64_t) (k_slice + 1) * k_per_slice;
        if constexpr (SBUF) {
#pragma unroll 2
            for (int64_t k = k_beg; k < k_end; k += 512) {
                uint4 wv_cur[ROWS_PER_WARP];
#pragma unroll
                for (int r = 0; r < ROWS_PER_WARP; ++r) {
                    wv_cur[r] = w_row[r] ? fp8_t8_ld_w_u4(w_row[r] + k, l2_mode, 0ULL) : make_uint4(0u, 0u, 0u, 0u);
                }
                accum_x16(wv_cur, k);
            }
        } else {
            uint4 wv_nxt[ROWS_PER_WARP];
#pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                wv_nxt[r] = w_row[r] ? fp8_t8_ld_w_u4(w_row[r] + k_beg, l2_mode, 0ULL) : make_uint4(0u, 0u, 0u, 0u);
            }
#pragma unroll 2
            for (int64_t k = k_beg; k < k_end; k += 512) {
                uint4 wv_cur[ROWS_PER_WARP];
#pragma unroll
                for (int r = 0; r < ROWS_PER_WARP; ++r) { wv_cur[r] = wv_nxt[r]; }
                const int64_t kn = k + 512;
                if (kn < k_end) {
#pragma unroll
                    for (int r = 0; r < ROWS_PER_WARP; ++r) {
                        wv_nxt[r] = w_row[r] ? fp8_t8_ld_w_u4(w_row[r] + kn, l2_mode, 0ULL) : make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                accum_x16(wv_cur, k);
            }
        }
    } else if ((K & 511) == 0) {
        const int64_t k_beg = (int64_t) lane * 16;
        if constexpr (SBUF) {
#pragma unroll 2
            for (int64_t k = k_beg; k < K; k += 512) {
                uint4 wv_cur[ROWS_PER_WARP];
#pragma unroll
                for (int r = 0; r < ROWS_PER_WARP; ++r) {
                    wv_cur[r] = w_row[r] ? fp8_t8_ld_w_u4(w_row[r] + k, l2_mode, 0ULL) : make_uint4(0u, 0u, 0u, 0u);
                }
                accum_x16(wv_cur, k);
            }
        } else {
            uint4 wv_nxt[ROWS_PER_WARP];
#pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                wv_nxt[r] = w_row[r] ? fp8_t8_ld_w_u4(w_row[r] + k_beg, l2_mode, 0ULL) : make_uint4(0u, 0u, 0u, 0u);
            }
#pragma unroll 2
            for (int64_t k = k_beg; k < K; k += 512) {
                uint4 wv_cur[ROWS_PER_WARP];
#pragma unroll
                for (int r = 0; r < ROWS_PER_WARP; ++r) { wv_cur[r] = wv_nxt[r]; }
                const int64_t kn = k + 512;
                if (kn < K) {
#pragma unroll
                    for (int r = 0; r < ROWS_PER_WARP; ++r) {
                        wv_nxt[r] = w_row[r] ? fp8_t8_ld_w_u4(w_row[r] + kn, l2_mode, 0ULL) : make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                accum_x16(wv_cur, k);
            }
        }
    } else if ((K & 255) == 0) {
        const int64_t k_beg = (int64_t) lane * 8;
        uint2 wv_nxt[ROWS_PER_WARP];
#pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            wv_nxt[r] = w_row[r] ? fp8_t1_ld_w_u2(w_row[r] + k_beg, l2_mode) : make_uint2(0u, 0u);
        }
        for (int64_t k = k_beg; k < K; k += 256) {
            uint2 wv_cur[ROWS_PER_WARP];
#pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) { wv_cur[r] = wv_nxt[r]; }
            const int64_t kn = k + 256;
            if (kn < K) {
#pragma unroll
                for (int r = 0; r < ROWS_PER_WARP; ++r) {
                    wv_nxt[r] = w_row[r] ? fp8_t1_ld_w_u2(w_row[r] + kn, l2_mode) : make_uint2(0u, 0u);
                }
            }
            float4 x0, x1;
            if constexpr (X_FP16) {
                const uint4 xh = *reinterpret_cast<const uint4 *>(static_cast<const __half *>(X_raw) + k);
                fp8_h4_to_f4_pair(xh, x0, x1);
            } else {
                const float4 * xp = reinterpret_cast<const float4 *>(static_cast<const float *>(X_raw) + k);
                x0 = xp[0]; x1 = xp[1];
            }
#pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                acc[r][0] += fp8_u32_dot_f4(wv_cur[r].x, x0) + fp8_u32_dot_f4(wv_cur[r].y, x1);
            }
        }
    } else {
        for (int64_t kb = 0; kb < K; kb += 512) {
            const int64_t k = kb + lane * 16;
            if (k < K) {
                uint4 wv_cur[ROWS_PER_WARP];
#pragma unroll
                for (int r = 0; r < ROWS_PER_WARP; ++r) {
                    wv_cur[r] = w_row[r] ? fp8_t8_ld_w_u4(w_row[r] + k, l2_mode, 0ULL) : make_uint4(0u, 0u, 0u, 0u);
                }
                accum_x16(wv_cur, k);
            }
        }
    }

    float acc_tot[ROWS_PER_WARP];
#pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        if constexpr (ACC_CHAINS == 4) {
            acc_tot[r] = (acc[r][0] + acc[r][1]) + (acc[r][2] + acc[r][3]);
        } else {
            acc_tot[r] = acc[r][0];
        }
    }

    auto emit_row = [&](int64_t row, float sum) {
        if (row < M) {
            const float sc = SCALE_BF16
                ? __bfloat162float(reinterpret_cast<const nv_bfloat16 *>(S_ptr)[row])
                : reinterpret_cast<const float *>(S_ptr)[row];
            const float val = sum * (sc * fp8_decode_restore_scale());
            if (hc_res != nullptr) {
#pragma unroll
                for (int hh = 0; hh < 4; ++hh) {
                    const int64_t hc_idx = (int64_t) hh * M + row;
                    dst_ptr[hc_idx] = __fadd_rn(hc_res[hc_idx], __fmul_rn(val, s_pv[hh]));
                }
            } else {
                dst_ptr[row] = val;
            }
        }
    };

    if constexpr (KSPLIT > 1) {
        __shared__ float s_ks[KSPLIT][ROW_WARPS][ROWS_PER_WARP];
        if constexpr (ROWS_PER_WARP == 4) {
            const float sum4 = fp8_warp_sum4(acc_tot[0], acc_tot[1], acc_tot[2], acc_tot[3], lane);
            if ((lane & 7) == 0) {
                s_ks[k_slice][row_warp][lane >> 3] = sum4;
            }
        } else {
#pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                const float s = warp_reduce_sum(acc_tot[r]);
                if (lane == 0) {
                    s_ks[k_slice][row_warp][r] = s;
                }
            }
        }
        __syncthreads();
        if (k_slice == 0 && lane < ROWS_PER_WARP) {
            float sum = s_ks[0][row_warp][lane];
#pragma unroll
            for (int ks = 1; ks < KSPLIT; ++ks) {
                sum += s_ks[ks][row_warp][lane];
            }
            emit_row(row0 + lane, sum);
        }
    } else if constexpr (ROWS_PER_WARP == 4) {
        const float sum4 = fp8_warp_sum4(acc_tot[0], acc_tot[1], acc_tot[2], acc_tot[3], lane);
        if ((lane & 7) == 0) {
            emit_row(row0 + (lane >> 3), sum4);
        }
    } else {
#pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            const float sum = warp_reduce_sum(acc_tot[r]);
            if (lane == 0) {
                emit_row(row0 + r, sum);
            }
        }
    }
#else
    GGML_UNUSED_VARS(desc, X_raw, K, l2_mode, hc_res, hc_inj, hc_inj_sp0, hc_inj_scale);
    NO_DEVICE_CODE;
#endif
}

// Split-K T=1 FP8 GEMV for narrow-M matrices (M < 1024): NWARPS warps cooperate on 1 row per CTA.
template <int NWARPS, bool SCALE_BF16>
static __global__ __launch_bounds__(NWARPS * 32, 6) void mul_mat_fp8_row_t1_gemv_sk_kernel(
        const fp8_t8_multi_desc desc,
        const float   * __restrict__ X_ptr,
        const int64_t K,
        const int     l2_mode) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int64_t row_glob = (int64_t) blockIdx.x;

    const uint8_t * W       = desc.W[0];
    const void    * S_ptr   = desc.S[0];
    float         * dst_ptr = desc.dst[0];
    int64_t         m_base  = 0;
    int64_t         m_end   = desc.row_ends[0];
    if (desc.n_outs > 1) {
        if (row_glob >= desc.row_ends[0]) {
            W = desc.W[1]; S_ptr = desc.S[1]; dst_ptr = desc.dst[1];
            m_base = desc.row_ends[0]; m_end = desc.row_ends[1];
        }
        if (desc.n_outs > 2 && row_glob >= desc.row_ends[1]) {
            W = desc.W[2]; S_ptr = desc.S[2]; dst_ptr = desc.dst[2];
            m_base = desc.row_ends[1]; m_end = desc.row_ends[2];
        }
        if (desc.n_outs > 3 && row_glob >= desc.row_ends[2]) {
            W = desc.W[3]; S_ptr = desc.S[3]; dst_ptr = desc.dst[3];
            m_base = desc.row_ends[2]; m_end = desc.row_ends[3];
        }
    }
    const int64_t M   = m_end - m_base;
    const int64_t row = row_glob - m_base;
    if (row >= M) {
        return;
    }

    float acc = 0.0f;
    const int64_t k_step = (int64_t) NWARPS * 512;
    const int64_t k_beg  = (int64_t) warp * 512 + lane * 16;
    const uint8_t * w_row = W + row * K;
    if (k_beg < K) {
        uint4 w_nxt = fp8_t8_ld_w_u4(w_row + k_beg, l2_mode, 0ULL);
        for (int64_t k = k_beg; k < K; k += k_step) {
            const uint4 w_cur = w_nxt;
            const int64_t kn = k + k_step;
            if (kn < K) {
                w_nxt = fp8_t8_ld_w_u4(w_row + kn, l2_mode, 0ULL);
            }
            const float4 * xp = reinterpret_cast<const float4 *>(X_ptr + k);
            acc += fp8_u4_dot_x16(w_cur, xp[0], xp[1], xp[2], xp[3]);
        }
    }
    acc = warp_reduce_sum(acc);

    __shared__ float s_w[NWARPS];
    if (lane == 0) {
        s_w[warp] = acc;
    }
    __syncthreads();
    if (warp == 0 && lane == 0) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < NWARPS; ++w) {
            sum += s_w[w];
        }
        const float sc = SCALE_BF16
            ? __bfloat162float(reinterpret_cast<const nv_bfloat16 *>(S_ptr)[row])
            : reinterpret_cast<const float *>(S_ptr)[row];
        dst_ptr[row] = sum * (sc * fp8_decode_restore_scale());
    }
#else
    GGML_UNUSED_VARS(desc, X_ptr, K, l2_mode);
    NO_DEVICE_CODE;
#endif
}

// Dedicated Ampere T=1 FP8 SwiGLU GEMV: either SPLIT_K (NWARPS cooperate on 1 row) or 1 warp/row.
template <int NWARPS, bool SPLIT_K, bool SCALE_BF16, bool X_FP16 = false>
static __global__ __launch_bounds__(NWARPS * 32, SPLIT_K ? 6 : 4) void mul_mat_fp8_row_t1_swiglu_kernel(
        const uint8_t * __restrict__ W_up,
        const void    * __restrict__ S_up,
        const uint8_t * __restrict__ W_gate,
        const void    * __restrict__ S_gate,
        const void    * __restrict__ X_raw,
        float         * __restrict__ dst_ptr,
        __half        * __restrict__ dst_f16,
        const int64_t M,
        const int64_t K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int64_t row = SPLIT_K ? (int64_t) blockIdx.x : ((int64_t) blockIdx.x * NWARPS + warp);
    if (row >= M) {
        return;
    }

    const uint8_t * wu_row = W_up   + row * K;
    const uint8_t * wg_row = W_gate + row * K;
    float au = 0.0f, ag = 0.0f;
    const int64_t k_init = SPLIT_K ? ((int64_t) warp * 512 + lane * 16) : (int64_t) (lane * 16);
    const int64_t k_step = SPLIT_K ? ((int64_t) NWARPS * 512) : 512LL;
    for (int64_t k = k_init; k < K; k += k_step) {
        const uint4 wu = fp8_t8_ld_w_u4(wu_row + k, 1, 0ULL);
        const uint4 wg = fp8_t8_ld_w_u4(wg_row + k, 1, 0ULL);
        if constexpr (X_FP16) {
            const uint4 * xh = reinterpret_cast<const uint4 *>(static_cast<const __half *>(X_raw) + k);
            float4 fx0, fx1;
            fp8_h4_to_f4_pair(xh[0], fx0, fx1);
            au += fp8_u32_dot_f4(wu.x, fx0) + fp8_u32_dot_f4(wu.y, fx1);
            ag += fp8_u32_dot_f4(wg.x, fx0) + fp8_u32_dot_f4(wg.y, fx1);
            fp8_h4_to_f4_pair(xh[1], fx0, fx1);
            au += fp8_u32_dot_f4(wu.z, fx0) + fp8_u32_dot_f4(wu.w, fx1);
            ag += fp8_u32_dot_f4(wg.z, fx0) + fp8_u32_dot_f4(wg.w, fx1);
        } else {
            const float4 * xp = reinterpret_cast<const float4 *>(static_cast<const float *>(X_raw) + k);
            const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            au += fp8_u4_dot_x16(wu, x0, x1, x2, x3);
            ag += fp8_u4_dot_x16(wg, x0, x1, x2, x3);
        }
    }
    au = warp_reduce_sum(au);
    ag = warp_reduce_sum(ag);

    if constexpr (SPLIT_K) {
        __shared__ float s_u[NWARPS];
        __shared__ float s_g[NWARPS];
        if (lane == 0) {
            s_u[warp] = au;
            s_g[warp] = ag;
        }
        __syncthreads();
        if (warp == 0 && lane == 0) {
            float vu = 0.0f, vg = 0.0f;
#pragma unroll
            for (int w = 0; w < NWARPS; ++w) {
                vu += s_u[w];
                vg += s_g[w];
            }
            const float su = SCALE_BF16
                ? __bfloat162float(reinterpret_cast<const nv_bfloat16 *>(S_up)[row])
                : reinterpret_cast<const float *>(S_up)[row];
            const float sg = SCALE_BF16
                ? __bfloat162float(reinterpret_cast<const nv_bfloat16 *>(S_gate)[row])
                : reinterpret_cast<const float *>(S_gate)[row];
            const float rscale = fp8_decode_restore_scale();
            vu *= su * rscale;
            vg *= sg * rscale;
            const float out_val = ggml_cuda_op_silu_single(vg) * vu;
            dst_ptr[row] = out_val;
            if (dst_f16 != nullptr) {
                dst_f16[row] = __float2half_rn(out_val);
            }
        }
    } else {
        if (lane == 0) {
            const float su = SCALE_BF16
                ? __bfloat162float(reinterpret_cast<const nv_bfloat16 *>(S_up)[row])
                : reinterpret_cast<const float *>(S_up)[row];
            const float sg = SCALE_BF16
                ? __bfloat162float(reinterpret_cast<const nv_bfloat16 *>(S_gate)[row])
                : reinterpret_cast<const float *>(S_gate)[row];
            const float rscale = fp8_decode_restore_scale();
            const float vu = au * (su * rscale);
            const float vg = ag * (sg * rscale);
            const float out_val = ggml_cuda_op_silu_single(vg) * vu;
            dst_ptr[row] = out_val;
            if (dst_f16 != nullptr) {
                dst_f16[row] = __float2half_rn(out_val);
            }
        }
    }
#else
    GGML_UNUSED_VARS(W_up, S_up, W_gate, S_gate, X_raw, dst_ptr, dst_f16, M, K);
    NO_DEVICE_CODE;
#endif
}

static __global__ void scale_output_f32_kernel(const float * src, float * dst,
        const float * scale, int64_t n, int64_t count) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        dst[i] = src[i] * scale[i % n];
    }
}

static __global__ void f32_to_bf16_kernel(const float * src, nv_bfloat16 * dst, int64_t count) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        dst[i] = __float2bfloat16_rn(src[i]);
    }
}

// 1 warp per row: computes row absmax -> F32 scale = amax / 448.0f, quantizes BF16 -> E4M3FN.
static __global__ void quantize_bf16_to_fp8_row_kernel(
        const nv_bfloat16 * src,
        const int32_t     * row_ids,
        const int32_t     * dst_slots,
        uint8_t           * dst_fp8,
        float             * dst_scale,
        int64_t             n_rows,
        int64_t             n_cols) {
    const int64_t row = (int64_t) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane    = threadIdx.x & 31;
    if (row >= n_rows) {
        return;
    }
    const int64_t src_row = row_ids   ? (int64_t) row_ids[row]   : row;
    const int64_t dst_row = dst_slots ? (int64_t) dst_slots[row] : row;
    const nv_bfloat16 * in = src + src_row * n_cols;
    float amax = 0.0f;
    for (int64_t c = lane; c < n_cols; c += 32) {
        amax = fmaxf(amax, fabsf(__bfloat162float(in[c])));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, off));
    }
    const float scale = amax > 0.0f ? (amax / 448.0f) : 0.0f;
    const float inv_s = scale > 0.0f ? (1.0f / scale) : 0.0f;
    if (lane == 0) {
        dst_scale[dst_row] = scale;
    }
    uint8_t * out = dst_fp8 + dst_row * n_cols;
    for (int64_t c = lane; c < n_cols; c += 32) {
        const __nv_fp8_e4m3 q(__bfloat162float(in[c]) * inv_s);
        out[c] = q.__x;
    }
}

// 1 warp per row: gather/scatter already-quantized FP8 rows + F32 scales on GPU.
static __global__ void copy_fp8_rows_kernel(
        const uint8_t * src_fp8,
        const float   * src_scale,
        const int32_t * row_ids,
        const int32_t * dst_slots,
        uint8_t       * dst_fp8,
        float         * dst_scale,
        int64_t         n_rows,
        int64_t         n_cols) {
    const int64_t row = (int64_t) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane    = threadIdx.x & 31;
    if (row >= n_rows) {
        return;
    }
    const int64_t src_row = row_ids   ? (int64_t) row_ids[row]   : row;
    const int64_t dst_row = dst_slots ? (int64_t) dst_slots[row] : row;
    if (lane == 0) {
        dst_scale[dst_row] = src_scale[src_row];
    }
    if ((n_cols & 15) == 0) {
        const uint4 * in4  = reinterpret_cast<const uint4 *>(src_fp8 + src_row * n_cols);
        uint4       * out4 = reinterpret_cast<uint4 *>(dst_fp8 + dst_row * n_cols);
        const int64_t n4   = n_cols >> 4;
        for (int64_t c = lane; c < n4; c += 32) {
            out4[c] = in4[c];
        }
    } else {
        const uint8_t * in  = src_fp8 + src_row * n_cols;
        uint8_t       * out = dst_fp8 + dst_row * n_cols;
        for (int64_t c = lane; c < n_cols; c += 32) {
            out[c] = in[c];
        }
    }
}

} // namespace

bool ggml_cuda_op_mul_mat_fp8_row_t8_mma(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * scale,
        ggml_tensor * dst,
        const ggml_tensor * hc_res,
        const ggml_tensor * hc_inj,
        float hc_inj_scale,
        const float * attn_gate,
        int attn_gate_ne0,
        int attn_gate_s1) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!ampere_mma_available(cc) || !src0 || !src1 || !scale || !dst) {
        return false;
    }
    if (src0->type != GGML_TYPE_F8_E4M3 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            (scale->type != GGML_TYPE_F32 && scale->type != GGML_TYPE_BF16) ||
            !ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) ||
            !ggml_is_contiguous(scale) || !ggml_is_contiguous(dst) ||
            src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 ||
            scale->ne[0] != src0->ne[1] || scale->ne[1] != 1 || scale->ne[2] != 1 || scale->ne[3] != 1) {
        return false;
    }
    const int64_t K = src0->ne[0];
    const int64_t M = src0->ne[1];
    const int64_t T = src1->ne[1];
    if (T < 1 || T > 16 || K < 128 || (K % 64) != 0 || M < 16 ||
            ((uintptr_t) src0->data & 15) != 0 || ((uintptr_t) src1->data & 15) != 0) {
        return false;
    }
    if (hc_res != nullptr) {
        if (!hc_inj || T > 16 || hc_res->type != GGML_TYPE_F32 || hc_inj->type != GGML_TYPE_F32 ||
                !ggml_is_contiguous(hc_res) || hc_res->ne[0] != M || hc_res->ne[1] != 4 ||
                hc_res->ne[2] != T || hc_res->ne[3] != 1 ||
                dst->ne[0] != M || dst->ne[1] != 4 || dst->ne[2] != T || dst->ne[3] != 1 ||
                hc_inj->ne[0] != 4 || hc_inj->ne[1] != T ||
                (hc_inj->nb[0] % sizeof(float)) != 0 || (hc_inj->nb[1] % sizeof(float)) != 0) {
            return false;
        }
    } else if (dst->ne[0] != M || dst->ne[1] != T) {
        return false;
    }

    const int w_imm = (src0->buffer && ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) ? 1 : 0;
    const int64_t w_bytes = M * K;
    const bool is_ampere_only = !blackwell_mma_available(cc) && cc < 890;
    // Keep L2-sized draft heads (<= 72 MiB, M >= 16384) resident in L2 on large-L2 Hopper/Blackwell;
    // on Ampere (6 MiB L2) stream all matrices >= 1 MiB with ld.global.cs so hot activations/KV stay in L2.
    const int l2_mode = (!is_ampere_only && M >= 16384 && w_bytes <= (72LL << 20)) ? 2
                      : (w_bytes >= (1LL << 20) ? 1 : 0);

    const float * hc_res_p = hc_res ? (const float *) hc_res->data : nullptr;
    const float * hc_inj_p = hc_inj ? (const float *) hc_inj->data : nullptr;
    const int64_t hc_sp0   = hc_inj ? (int64_t) (hc_inj->nb[0] / sizeof(float)) : 0;
    const int64_t hc_sp1   = hc_inj ? (int64_t) (hc_inj->nb[1] / sizeof(float)) : 0;

    fp8_t8_multi_desc desc = {};
    desc.n_outs      = 1;
    desc.W[0]        = (const uint8_t *) src0->data;
    desc.S[0]        = scale->data;
    desc.dst[0]      = (float *) dst->data;
    desc.row_ends[0] = (int) M;

    const bool scale_bf16 = (scale->type == GGML_TYPE_BF16);
    const bool use_nt2    = (T > 8);

    if (T == 1 && attn_gate != nullptr) {
        if (M >= 1024 && K >= 1024 && (K % 1024) == 0 &&
                attn_gate_ne0 > 0 && (attn_gate_ne0 % 16) == 0 &&
                attn_gate_s1 >= attn_gate_ne0 && (attn_gate_s1 % 4) == 0 &&
                ((uintptr_t) attn_gate & 15) == 0) {
            const dim3 grid((unsigned) ((M + 7) / 8), 1, 1);
            const dim3 block(32, 4, 1);
            const ggml_cuda_kernel_launch_params lp(grid, block, 0, ctx.stream());
            if (scale_bf16) {
                ggml_cuda_kernel_launch((mul_mat_fp8_row_t1_gemv_kernel<2, 4, true, 6, 2, false, 1, true, true>), lp,
                    desc, (const float *) src1->data, K, l2_mode, hc_res_p, hc_inj_p, hc_sp0, hc_inj_scale,
                    attn_gate, attn_gate_ne0, attn_gate_s1);
            } else {
                ggml_cuda_kernel_launch((mul_mat_fp8_row_t1_gemv_kernel<2, 4, false, 6, 2, false, 1, true, true>), lp,
                    desc, (const float *) src1->data, K, l2_mode, hc_res_p, hc_inj_p, hc_sp0, hc_inj_scale,
                    attn_gate, attn_gate_ne0, attn_gate_s1);
            }
            return true;
        }
        return false;
    }
    if (attn_gate != nullptr) {
        return false;
    }

    if (T == 1 && is_ampere_only) {
        // Use zero-launch cached FP16 X only on narrow-K / non-1024-aligned projections (shexp_down,
        // where it saves -14 us/tok without increasing registers). Keep FP32 X on K=2048 projections
        // (and lm_head) to avoid register bloat and preserve bit-exact T=1/DF2 parity.
        const bool want_t1_xf = M < 16384 && (K % 1024) != 0;
        const void * cached_x_f16_t1 = want_t1_xf
            ? ggml_cuda_hc_mix_f16_lookup(ctx, src1, ctx.curr_stream_no)
            : nullptr;
        const void * t1_x_ptr = cached_x_f16_t1 ? cached_x_f16_t1 : src1->data;
        const bool t1_use_xf  = (cached_x_f16_t1 != nullptr);
        auto launch_t1 = [&](auto sb_tag, auto xf_tag) {
            constexpr bool SB = decltype(sb_tag)::value;
            constexpr bool XF = decltype(xf_tag)::value;
            if (M >= 16384) {
                const dim3 grid((unsigned) ((M + 15) / 16), 1, 1);
                const dim3 block(32, 4, 1);
                const ggml_cuda_kernel_launch_params lp(grid, block, 0, ctx.stream());
                ggml_cuda_kernel_launch((mul_mat_fp8_row_t1_gemv_kernel<4, 4, SB, 6, 1, false, 1, true>), lp,
                    desc, (const float *) src1->data, K, l2_mode, hc_res_p, hc_inj_p, hc_sp0, hc_inj_scale,
                    (const float *) nullptr, 0, 0);
            } else if (M >= 1024 && (K % 1024) == 0) {
                const dim3 grid((unsigned) ((M + 7) / 8), 1, 1);
                const dim3 block(32, 4, 1);
                const ggml_cuda_kernel_launch_params lp(grid, block, 0, ctx.stream());
                ggml_cuda_kernel_launch((mul_mat_fp8_row_t1_gemv_kernel<2, 4, SB, 6, 2, false, 1, true>), lp,
                    desc, (const float *) src1->data, K, l2_mode, hc_res_p, hc_inj_p, hc_sp0, hc_inj_scale,
                    (const float *) nullptr, 0, 0);
            } else if (M >= 4096) {
                const dim3 grid((unsigned) ((M + 15) / 16), 1, 1);
                const dim3 block(32, 4, 1);
                const ggml_cuda_kernel_launch_params lp(grid, block, 0, ctx.stream());
                ggml_cuda_kernel_launch((mul_mat_fp8_row_t1_gemv_kernel<4, 4, SB, 6, 1, XF, 1, true>), lp,
                    desc, t1_x_ptr, K, l2_mode, hc_res_p, hc_inj_p, hc_sp0, hc_inj_scale,
                    (const float *) nullptr, 0, 0);
            } else if (M >= 1024) {
                const dim3 grid((unsigned) ((M + 3) / 4), 1, 1);
                const dim3 block(32, 4, 1);
                const ggml_cuda_kernel_launch_params lp(grid, block, 0, ctx.stream());
                ggml_cuda_kernel_launch((mul_mat_fp8_row_t1_gemv_kernel<4, 1, SB, 8, 1, XF, 1, false>), lp,
                    desc, t1_x_ptr, K, l2_mode, hc_res_p, hc_inj_p, hc_sp0, hc_inj_scale,
                    (const float *) nullptr, 0, 0);
            } else if (hc_res == nullptr && K >= 1024) {
                const dim3 grid((unsigned) M, 1, 1);
                const dim3 block(32, 4, 1);
                const ggml_cuda_kernel_launch_params lp(grid, block, 0, ctx.stream());
                ggml_cuda_kernel_launch((mul_mat_fp8_row_t1_gemv_sk_kernel<4, SB>), lp,
                    desc, (const float *) src1->data, K, l2_mode);
            } else {
                const dim3 grid((unsigned) ((M + 3) / 4), 1, 1);
                const dim3 block(32, 4, 1);
                const ggml_cuda_kernel_launch_params lp(grid, block, 0, ctx.stream());
                ggml_cuda_kernel_launch((mul_mat_fp8_row_t1_gemv_kernel<4, 1, SB, 8, 1, XF, 1, false>), lp,
                    desc, t1_x_ptr, K, l2_mode, hc_res_p, hc_inj_p, hc_sp0, hc_inj_scale,
                    (const float *) nullptr, 0, 0);
            }
        };
        if (scale_bf16) {
            if (t1_use_xf) { launch_t1(std::true_type{},  std::true_type{}); }
            else           { launch_t1(std::true_type{},  std::false_type{}); }
        } else {
            if (t1_use_xf) { launch_t1(std::false_type{}, std::true_type{}); }
            else           { launch_t1(std::false_type{}, std::false_type{}); }
        }
        return true;
    }

    constexpr int64_t xf16_min_m = 16384LL;
    const void * cached_x_f16 = (is_ampere_only && T >= 2)
        ? ggml_cuda_hc_mix_f16_lookup(ctx, src1, ctx.curr_stream_no)
        : nullptr;
    const bool use_x_f16 = (cached_x_f16 != nullptr) || (is_ampere_only && T >= 2 && M >= xf16_min_m);
    ggml_cuda_pool_alloc<__half> x_f16_buf;
    const void * x_launch_ptr = src1->data;
    if (cached_x_f16 != nullptr) {
        x_launch_ptr = cached_x_f16;
    } else if (use_x_f16) {
        const int64_t n_elems = T * K;
        x_f16_buf.alloc(ctx.pool(), (size_t) n_elems);
        const int64_t n4 = n_elems >> 2;
        f32_to_f16_fp8_kernel<<<(unsigned) ((n4 + 255) / 256), 256, 0, ctx.stream()>>>(
            static_cast<const float *>(src1->data), x_f16_buf.get(), n4);
        x_launch_ptr = x_f16_buf.get();
    }

    auto launch = [&](auto nw_tag, auto mt_tag, auto sb_tag, auto nt_tag, auto mb_tag, auto xf_tag) {
        constexpr int  NW = decltype(nw_tag)::value;
        constexpr int  MT = decltype(mt_tag)::value;
        constexpr bool SB = decltype(sb_tag)::value;
        constexpr int  NT = decltype(nt_tag)::value;
        constexpr int  MB = decltype(mb_tag)::value;
        constexpr bool XF = decltype(xf_tag)::value;
        const dim3 grid((unsigned) ((M + MT - 1) / MT), 1, 1);
        const dim3 block(32, NW, 1);
        const ggml_cuda_kernel_launch_params lp(grid, block, 0, ctx.stream());
        ggml_cuda_kernel_launch((mul_mat_fp8_row_t8_mma_kernel<NW, MT, SB, NT, MB, XF>), lp,
            desc, x_launch_ptr,
            K, T, K, w_imm, l2_mode, hc_res_p, hc_inj_p, hc_sp0, hc_sp1, hc_inj_scale);
    };

    // Match mul_mat_bf16_t8_mma's Blackwell high-occupancy CTA schedule (32 warps/SM),
    // and use full M_TILE=16 register-MMA tiles on Ampere (sm_86) with pre-packed FP16 X.
    auto dispatch_sb = [&](auto nw_tag, auto mt_tag, auto nt_tag, auto mb_tag, auto xf_tag) {
        if (scale_bf16) { launch(nw_tag, mt_tag, std::true_type{},  nt_tag, mb_tag, xf_tag); }
        else            { launch(nw_tag, mt_tag, std::false_type{}, nt_tag, mb_tag, xf_tag); }
    };
    auto dispatch_nt_xf = [&](auto nw_tag, auto mt_tag, auto mb1_tag, auto mb2_tag, bool xf) {
        if (xf) {
            if (use_nt2) { dispatch_sb(nw_tag, mt_tag, std::integral_constant<int, 2>{}, mb2_tag, std::true_type{}); }
            else         { dispatch_sb(nw_tag, mt_tag, std::integral_constant<int, 1>{}, mb1_tag, std::true_type{}); }
        } else {
            if (use_nt2) { dispatch_sb(nw_tag, mt_tag, std::integral_constant<int, 2>{}, mb2_tag, std::false_type{}); }
            else         { dispatch_sb(nw_tag, mt_tag, std::integral_constant<int, 1>{}, mb1_tag, std::false_type{}); }
        }
    };
    auto dispatch_nt = [&](auto nw_tag, auto mt_tag, auto mb1_tag, auto mb2_tag) {
        dispatch_nt_xf(nw_tag, mt_tag, mb1_tag, mb2_tag, false);
    };
    if (is_ampere_only) {
        if (M >= 16384) {
            dispatch_nt_xf(std::integral_constant<int, 4>{}, std::integral_constant<int, 16>{},
                           std::integral_constant<int, 6>{}, std::integral_constant<int, 3>{}, use_x_f16);
        } else if (M >= 1024 && K >= 3072) {
            dispatch_nt_xf(std::integral_constant<int, 8>{}, std::integral_constant<int, 16>{},
                           std::integral_constant<int, 3>{}, std::integral_constant<int, 2>{}, use_x_f16);
        } else if (M >= 1024) {
            dispatch_nt_xf(std::integral_constant<int, 4>{}, std::integral_constant<int, 16>{},
                           std::integral_constant<int, 6>{}, std::integral_constant<int, 3>{}, use_x_f16);
        } else if (K >= 2048) {
            dispatch_nt_xf(std::integral_constant<int, 16>{}, std::integral_constant<int, 8>{},
                           std::integral_constant<int, 2>{}, std::integral_constant<int, 1>{}, use_x_f16);
        } else {
            dispatch_nt_xf(std::integral_constant<int, 8>{}, std::integral_constant<int, 8>{},
                           std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{}, use_x_f16);
        }
        return true;
    }
    if (M >= 8192) {
        dispatch_nt(std::integral_constant<int, 4>{}, std::integral_constant<int, 32>{},
                    std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{});
    } else if (M >= 4096) {
        dispatch_nt(std::integral_constant<int, 8>{}, std::integral_constant<int, 16>{},
                    std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{});
    } else if (M >= 1024 && K >= 3072) {
        dispatch_nt(std::integral_constant<int, 16>{}, std::integral_constant<int, 16>{},
                    std::integral_constant<int, 2>{}, std::integral_constant<int, 1>{});
    } else if (M >= 1024 && K >= 512) {
        dispatch_nt(std::integral_constant<int, 8>{}, std::integral_constant<int, 16>{},
                    std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{});
    } else if (K >= 2048) {
        dispatch_nt(std::integral_constant<int, 32>{}, std::integral_constant<int, 8>{},
                    std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{});
    } else if (K >= 1024) {
        dispatch_nt(std::integral_constant<int, 16>{}, std::integral_constant<int, 8>{},
                    std::integral_constant<int, 2>{}, std::integral_constant<int, 1>{});
    } else {
        dispatch_nt(std::integral_constant<int, 8>{}, std::integral_constant<int, 8>{},
                    std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{});
    }
    return true;
}

bool ggml_cuda_op_mul_mat_fp8_row_t8_mma_multi(
        ggml_backend_cuda_context & ctx,
        int n_mats,
        ggml_tensor * const * mms) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!ampere_mma_available(cc) || n_mats < 2 || n_mats > 4 || !mms) {
        return false;
    }
    const ggml_tensor * ref_x = mms[0]->src[1];
    const ggml_tensor * ref_s = mms[0]->src[2];
    if (!ref_x || !ref_s || ref_x->type != GGML_TYPE_F32 || !ggml_is_contiguous(ref_x) ||
            (ref_s->type != GGML_TYPE_F32 && ref_s->type != GGML_TYPE_BF16) ||
            ref_x->ne[2] != 1 || ref_x->ne[3] != 1) {
        return false;
    }
    const int64_t K = ref_x->ne[0];
    const int64_t T = ref_x->ne[1];
    if (T < 1 || T > 16 || K < 128 || (K % 64) != 0 || ((uintptr_t) ref_x->data & 15) != 0) {
        return false;
    }

    fp8_t8_multi_desc desc = {};
    desc.n_outs = n_mats;
    int64_t M_total = 0;
    int all_imm = 1;
    for (int k = 0; k < n_mats; ++k) {
        const ggml_tensor * mm = mms[k];
        const ggml_tensor * w  = mm->src[0];
        const ggml_tensor * s  = mm->src[2];
        if (!w || !s || mm->src[1] != ref_x || mm->src[3] != nullptr ||
                w->type != GGML_TYPE_F8_E4M3 || s->type != ref_s->type ||
                mm->type != GGML_TYPE_F32 ||
                !ggml_is_contiguous(w) || !ggml_is_contiguous(s) || !ggml_is_contiguous(mm) ||
                w->ne[0] != K || w->ne[2] != 1 || w->ne[3] != 1 ||
                s->ne[0] != w->ne[1] || s->ne[1] != 1 || s->ne[2] != 1 || s->ne[3] != 1 ||
                mm->ne[0] != w->ne[1] || mm->ne[1] != T ||
                w->ne[1] < 16 || (k + 1 < n_mats && (w->ne[1] % 16) != 0) ||
                ((uintptr_t) w->data & 15) != 0) {
            return false;
        }
        if (!(w->buffer && ggml_backend_buffer_get_usage(w->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS)) {
            all_imm = 0;
        }
        M_total += w->ne[1];
        if (M_total > INT_MAX) {
            return false;
        }
        desc.W[k]        = (const uint8_t *) w->data;
        desc.S[k]        = s->data;
        desc.dst[k]      = (float *) mm->data;
        desc.row_ends[k] = (int) M_total;
    }

    const bool scale_bf16 = (ref_s->type == GGML_TYPE_BF16);
    const bool use_nt2    = (T > 8);
    const bool is_ampere_only = !blackwell_mma_available(cc) && cc < 890;
    const int l2_mode = (M_total * K >= (1LL << 20)) ? 1 : 0;

    if (T == 1 && is_ampere_only) {
        auto launch_t1 = [&](auto sb_tag) {
            constexpr bool SB = decltype(sb_tag)::value;
            if (M_total >= 1024 && (K % 1024) == 0) {
                const dim3 grid((unsigned) ((M_total + 7) / 8), 1, 1);
                const dim3 block(32, 4, 1);
                const ggml_cuda_kernel_launch_params lp(grid, block, 0, ctx.stream());
                ggml_cuda_kernel_launch((mul_mat_fp8_row_t1_gemv_kernel<2, 4, SB, 6, 2, false, 1, true>), lp,
                    desc, (const float *) ref_x->data, K, l2_mode, (const float *) nullptr, (const float *) nullptr, (int64_t) 0, 0.0f,
                    (const float *) nullptr, 0, 0);
            } else if (M_total >= 1024) {
                const dim3 grid((unsigned) ((M_total + 15) / 16), 1, 1);
                const dim3 block(32, 4, 1);
                const ggml_cuda_kernel_launch_params lp(grid, block, 0, ctx.stream());
                ggml_cuda_kernel_launch((mul_mat_fp8_row_t1_gemv_kernel<4, 4, SB, 6, 1, false, 1, true>), lp,
                    desc, (const float *) ref_x->data, K, l2_mode, (const float *) nullptr, (const float *) nullptr, (int64_t) 0, 0.0f,
                    (const float *) nullptr, 0, 0);
            } else {
                const dim3 grid((unsigned) ((M_total + 3) / 4), 1, 1);
                const dim3 block(32, 4, 1);
                const ggml_cuda_kernel_launch_params lp(grid, block, 0, ctx.stream());
                ggml_cuda_kernel_launch((mul_mat_fp8_row_t1_gemv_kernel<4, 1, SB, 8, 1, false, 1, false>), lp,
                    desc, (const float *) ref_x->data, K, l2_mode, (const float *) nullptr, (const float *) nullptr, (int64_t) 0, 0.0f,
                    (const float *) nullptr, 0, 0);
            }
        };
        if (scale_bf16) { launch_t1(std::true_type{}); }
        else            { launch_t1(std::false_type{}); }
        return true;
    }

    constexpr int64_t xf16_min_m = 16384LL;
    const void * cached_x_f16 = (is_ampere_only && T >= 2)
        ? ggml_cuda_hc_mix_f16_lookup(ctx, ref_x, ctx.curr_stream_no)
        : nullptr;
    const bool use_x_f16 = (cached_x_f16 != nullptr) || (is_ampere_only && T >= 2 && M_total >= xf16_min_m);
    ggml_cuda_pool_alloc<__half> x_f16_buf;
    const void * x_launch_ptr = ref_x->data;
    if (cached_x_f16 != nullptr) {
        x_launch_ptr = cached_x_f16;
    } else if (use_x_f16) {
        const int64_t n_elems = T * K;
        x_f16_buf.alloc(ctx.pool(), (size_t) n_elems);
        const int64_t n4 = n_elems >> 2;
        f32_to_f16_fp8_kernel<<<(unsigned) ((n4 + 255) / 256), 256, 0, ctx.stream()>>>(
            static_cast<const float *>(ref_x->data), x_f16_buf.get(), n4);
        x_launch_ptr = x_f16_buf.get();
    }

    auto launch = [&](auto nw_tag, auto mt_tag, auto sb_tag, auto nt_tag, auto mb_tag, auto xf_tag) {
        constexpr int  NW = decltype(nw_tag)::value;
        constexpr int  MT = decltype(mt_tag)::value;
        constexpr bool SB = decltype(sb_tag)::value;
        constexpr int  NT = decltype(nt_tag)::value;
        constexpr int  MB = decltype(mb_tag)::value;
        constexpr bool XF = decltype(xf_tag)::value;
        const dim3 grid((unsigned) ((M_total + MT - 1) / MT), 1, 1);
        const dim3 block(32, NW, 1);
        const ggml_cuda_kernel_launch_params lp(grid, block, 0, ctx.stream());
        ggml_cuda_kernel_launch((mul_mat_fp8_row_t8_mma_kernel<NW, MT, SB, NT, MB, XF>), lp,
            desc, x_launch_ptr,
            K, T, K, all_imm, l2_mode, nullptr, nullptr, 0, 0, 0.0f);
    };
    auto dispatch_sb = [&](auto nw_tag, auto mt_tag, auto nt_tag, auto mb_tag, auto xf_tag) {
        if (scale_bf16) { launch(nw_tag, mt_tag, std::true_type{},  nt_tag, mb_tag, xf_tag); }
        else            { launch(nw_tag, mt_tag, std::false_type{}, nt_tag, mb_tag, xf_tag); }
    };
    auto dispatch_nt = [&](auto nw_tag, auto mt_tag, auto mb1_tag, auto mb2_tag) {
        if (use_nt2) { dispatch_sb(nw_tag, mt_tag, std::integral_constant<int, 2>{}, mb2_tag, std::false_type{}); }
        else         { dispatch_sb(nw_tag, mt_tag, std::integral_constant<int, 1>{}, mb1_tag, std::false_type{}); }
    };
    if (is_ampere_only) {
        if (use_x_f16) {
            if (use_nt2) {
                dispatch_sb(std::integral_constant<int, 4>{}, std::integral_constant<int, 16>{},
                            std::integral_constant<int, 2>{}, std::integral_constant<int, 3>{}, std::true_type{});
            } else {
                dispatch_sb(std::integral_constant<int, 4>{}, std::integral_constant<int, 16>{},
                            std::integral_constant<int, 1>{}, std::integral_constant<int, 6>{}, std::true_type{});
            }
        } else if (M_total >= 1024) {
            dispatch_nt(std::integral_constant<int, 4>{}, std::integral_constant<int, 16>{},
                        std::integral_constant<int, 6>{}, std::integral_constant<int, 3>{});
        } else {
            dispatch_nt(std::integral_constant<int, 4>{}, std::integral_constant<int, 8>{},
                        std::integral_constant<int, 6>{}, std::integral_constant<int, 3>{});
        }
        return true;
    }
    bool all_mod32 = true;
    for (int k = 0; k < n_mats; ++k) {
        if (k + 1 < n_mats && (mms[k]->src[0]->ne[1] % 32) != 0) {
            all_mod32 = false;
        }
    }
    if (M_total >= 8192 && all_mod32) {
        dispatch_nt(std::integral_constant<int, 4>{}, std::integral_constant<int, 32>{},
                    std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{});
    } else if (M_total >= 4096) {
        dispatch_nt(std::integral_constant<int, 8>{}, std::integral_constant<int, 16>{},
                    std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{});
    } else if (M_total >= 1024 && K >= 3072) {
        dispatch_nt(std::integral_constant<int, 16>{}, std::integral_constant<int, 16>{},
                    std::integral_constant<int, 2>{}, std::integral_constant<int, 1>{});
    } else {
        dispatch_nt(std::integral_constant<int, 8>{}, std::integral_constant<int, 16>{},
                    std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{});
    }
    return true;
}

bool ggml_cuda_op_mul_mat_fp8_row_t8_mma_swiglu(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * up_mm,
        const ggml_tensor * gate_mm,
        const ggml_tensor * src1,
        ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!ampere_mma_available(cc) || !up_mm || !gate_mm || !src1 || !dst) {
        return false;
    }
    const ggml_tensor * wu = up_mm->src[0];
    const ggml_tensor * su = up_mm->src[2];
    const ggml_tensor * wg = gate_mm->src[0];
    const ggml_tensor * sg = gate_mm->src[2];
    if (!wu || !su || !wg || !sg || up_mm->src[1] != src1 || gate_mm->src[1] != src1 ||
            up_mm->src[3] != nullptr || gate_mm->src[3] != nullptr ||
            wu->type != GGML_TYPE_F8_E4M3 || wg->type != GGML_TYPE_F8_E4M3 ||
            su->type != sg->type || (su->type != GGML_TYPE_F32 && su->type != GGML_TYPE_BF16) ||
            src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(wu) || !ggml_is_contiguous(wg) ||
            !ggml_is_contiguous(su) || !ggml_is_contiguous(sg) ||
            !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst) ||
            wu->ne[0] != wg->ne[0] || wu->ne[1] != wg->ne[1] ||
            wu->ne[2] != 1 || wu->ne[3] != 1 || wg->ne[2] != 1 || wg->ne[3] != 1 ||
            src1->ne[2] != 1 || src1->ne[3] != 1 ||
            su->ne[0] != wu->ne[1] || su->ne[1] != 1 || sg->ne[0] != wg->ne[1] || sg->ne[1] != 1 ||
            dst->ne[0] != wu->ne[1] || dst->ne[1] != src1->ne[1]) {
        return false;
    }
    const int64_t K = wu->ne[0];
    const int64_t M = wu->ne[1];
    const int64_t T = src1->ne[1];
    if (T < 1 || T > 16 || K < 128 || (K % 64) != 0 || M < 16 ||
            ((uintptr_t) wu->data & 15) != 0 || ((uintptr_t) wg->data & 15) != 0 ||
            ((uintptr_t) src1->data & 15) != 0) {
        return false;
    }
    const int w_imm = (wu->buffer && ggml_backend_buffer_get_usage(wu->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
                       wg->buffer && ggml_backend_buffer_get_usage(wg->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) ? 1 : 0;
    const bool scale_bf16 = (su->type == GGML_TYPE_BF16);
    const bool use_nt2    = (T > 8);
    const bool is_ampere_only = !blackwell_mma_available(cc) && cc < 890;
    const void * cached_x_f16 = (is_ampere_only && T >= 1)
        ? ggml_cuda_hc_mix_f16_lookup(ctx, src1, ctx.curr_stream_no)
        : nullptr;
    const void * x_launch_ptr = cached_x_f16 ? cached_x_f16 : src1->data;
    __half * dst_f16 = (is_ampere_only && T >= 1)
        ? static_cast<__half *>(ggml_cuda_hc_mix_f16_acquire(ctx, M * T, ctx.stream(), cached_x_f16))
        : nullptr;
    auto launch = [&](auto nw_tag, auto mt_tag, auto sb_tag, auto nt_tag, auto mb_tag, auto xf_tag) {
        constexpr int  NW = decltype(nw_tag)::value;
        constexpr int  MT = decltype(mt_tag)::value;
        constexpr bool SB = decltype(sb_tag)::value;
        constexpr int  NT = decltype(nt_tag)::value;
        constexpr int  MB = decltype(mb_tag)::value;
        constexpr bool XF = decltype(xf_tag)::value;
        const dim3 grid((unsigned) ((M + MT - 1) / MT), 1, 1);
        const dim3 block(32, NW, 1);
        const ggml_cuda_kernel_launch_params lp(grid, block, 0, ctx.stream());
        ggml_cuda_kernel_launch((mul_mat_fp8_row_t8_mma_swiglu_kernel<NW, MT, SB, NT, MB, XF>), lp,
            (const uint8_t *) wu->data, su->data, (const uint8_t *) wg->data, sg->data,
            x_launch_ptr, (float *) dst->data, dst_f16, M, K, T, K, w_imm);
    };
    if (T == 1 && is_ampere_only && (K & 511) == 0) {
        auto launch_t1 = [&](auto sb_tag) {
            constexpr bool SB = decltype(sb_tag)::value;
            if (M <= 1024 && K >= 1024) {
                const dim3 grid((unsigned) M, 1, 1);
                const dim3 block(32, 4, 1);
                const ggml_cuda_kernel_launch_params lp(grid, block, 0, ctx.stream());
                ggml_cuda_kernel_launch((mul_mat_fp8_row_t1_swiglu_kernel<4, true, SB, false>), lp,
                    (const uint8_t *) wu->data, su->data, (const uint8_t *) wg->data, sg->data,
                    src1->data, (float *) dst->data, dst_f16, M, K);
            } else {
                const dim3 grid((unsigned) ((M + 3) / 4), 1, 1);
                const dim3 block(32, 4, 1);
                const ggml_cuda_kernel_launch_params lp(grid, block, 0, ctx.stream());
                ggml_cuda_kernel_launch((mul_mat_fp8_row_t1_swiglu_kernel<4, false, SB, false>), lp,
                    (const uint8_t *) wu->data, su->data, (const uint8_t *) wg->data, sg->data,
                    src1->data, (float *) dst->data, dst_f16, M, K);
            }
        };
        if (scale_bf16) { launch_t1(std::true_type{}); }
        else            { launch_t1(std::false_type{}); }
        if (dst_f16 != nullptr) {
            ggml_cuda_hc_mix_f16_publish(ctx, dst, ctx.curr_stream_no, dst_f16, M);
        }
        return true;
    }
    auto dispatch_sb = [&](auto nw_tag, auto mt_tag, auto nt_tag, auto mb_tag, auto xf_tag) {
        if (scale_bf16) { launch(nw_tag, mt_tag, std::true_type{},  nt_tag, mb_tag, xf_tag); }
        else            { launch(nw_tag, mt_tag, std::false_type{}, nt_tag, mb_tag, xf_tag); }
    };
    auto dispatch_nt_xf = [&](auto nw_tag, auto mt_tag, auto mb1_tag, auto mb2_tag, bool xf) {
        if (xf) {
            if (use_nt2) { dispatch_sb(nw_tag, mt_tag, std::integral_constant<int, 2>{}, mb2_tag, std::true_type{}); }
            else         { dispatch_sb(nw_tag, mt_tag, std::integral_constant<int, 1>{}, mb1_tag, std::true_type{}); }
        } else {
            if (use_nt2) { dispatch_sb(nw_tag, mt_tag, std::integral_constant<int, 2>{}, mb2_tag, std::false_type{}); }
            else         { dispatch_sb(nw_tag, mt_tag, std::integral_constant<int, 1>{}, mb1_tag, std::false_type{}); }
        }
    };
    auto dispatch_nt = [&](auto nw_tag, auto mt_tag, auto mb1_tag, auto mb2_tag) {
        dispatch_nt_xf(nw_tag, mt_tag, mb1_tag, mb2_tag, false);
    };
    if (is_ampere_only) {
        const bool use_xf = (cached_x_f16 != nullptr);
        if (M <= 1024 && K >= 1024) {
            dispatch_nt_xf(std::integral_constant<int, 8>{}, std::integral_constant<int, 8>{},
                           std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{}, use_xf);
        } else {
            dispatch_nt_xf(std::integral_constant<int, 4>{}, std::integral_constant<int, 8>{},
                           std::integral_constant<int, 6>{}, std::integral_constant<int, 3>{}, use_xf);
        }
        if (dst_f16 != nullptr) {
            ggml_cuda_hc_mix_f16_publish(ctx, dst, ctx.curr_stream_no, dst_f16, M * T);
        }
        return true;
    }
    if (M <= 1024 && K >= 1024) {
        dispatch_nt(std::integral_constant<int, 16>{}, std::integral_constant<int, 8>{},
                    std::integral_constant<int, 2>{}, std::integral_constant<int, 1>{});
    } else {
        dispatch_nt(std::integral_constant<int, 8>{}, std::integral_constant<int, 8>{},
                    std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{});
    }
    return true;
}

bool ggml_cuda_op_mul_mat_fp8_row_prefill(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * scale,
        ggml_tensor * dst) {
    if (!src0 || !src1 || !scale || !dst ||
            src0->type != GGML_TYPE_F8_E4M3 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            (scale->type != GGML_TYPE_F32 && scale->type != GGML_TYPE_BF16) ||
            !ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) ||
            !ggml_is_contiguous(scale) || !ggml_is_contiguous(dst) ||
            src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 ||
            (src0->ne[0] % 4) != 0 || ((uintptr_t) src0->data & 3) != 0) {
        return false;
    }
    const int64_t K = src0->ne[0];
    const int64_t M = src0->ne[1];
    const int64_t T = src1->ne[1];
    if (T <= 16) {
        return false;
    }
    cudaStream_t stream = ctx.stream();
    ggml_cuda_pool_alloc<nv_bfloat16> w_bf16(ctx.pool(), (size_t) M * K);
    ggml_cuda_pool_alloc<nv_bfloat16> x_bf16(ctx.pool(), (size_t) T * K);
    const int64_t w_groups = (M * K) / 4;
    unpack_bf16<<<(unsigned) ((w_groups + 255) / 256), 256, 0, stream>>>(
        static_cast<const uint32_t *>(src0->data), reinterpret_cast<uint2 *>(w_bf16.get()), w_groups);
    const int64_t x_elems = T * K;
    f32_to_bf16_kernel<<<(unsigned) ((x_elems + 255) / 256), 256, 0, stream>>>(
        static_cast<const float *>(src1->data), x_bf16.get(), x_elems);
    const float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasSetStream(ctx.cublas_handle(), stream));
    CUBLAS_CHECK(cublasGemmEx(ctx.cublas_handle(),
        CUBLAS_OP_T, CUBLAS_OP_N,
        (int) M, (int) T, (int) K,
        &alpha,
        w_bf16.get(), CUDA_R_16BF, (int) K,
        x_bf16.get(), CUDA_R_16BF, (int) K,
        &beta,
        dst->data, CUDA_R_32F, (int) M,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    const int64_t out_elems = M * T;
    if (scale->type == GGML_TYPE_BF16) {
        scale_output<<<(unsigned) ((out_elems + 255) / 256), 256, 0, stream>>>(
            static_cast<const float *>(dst->data), static_cast<float *>(dst->data),
            static_cast<const nv_bfloat16 *>(scale->data), M, out_elems);
    } else {
        scale_output_f32_kernel<<<(unsigned) ((out_elems + 255) / 256), 256, 0, stream>>>(
            static_cast<const float *>(dst->data), static_cast<float *>(dst->data),
            static_cast<const float *>(scale->data), M, out_elems);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

static int fp8_set_device_from_ptr(const void * ptr) {
    int prev_dev = -1;
    cudaPointerAttributes attr{};
    if (cudaPointerGetAttributes(&attr, ptr) == cudaSuccess && attr.type == cudaMemoryTypeDevice && attr.device >= 0) {
        cudaGetDevice(&prev_dev);
        if (prev_dev != attr.device) {
            ggml_cuda_set_device(attr.device);
        } else {
            prev_dev = -1;
        }
    }
    return prev_dev;
}

extern "C" bool ggml_cuda_quantize_bf16_to_fp8_row(
        const void * src_bf16,
        void * dst_fp8,
        void * dst_scale_f32,
        int64_t n_rows,
        int64_t n_cols) {
    if (!src_bf16 || !dst_fp8 || !dst_scale_f32 || n_rows <= 0 || n_cols <= 0) {
        return false;
    }
    const int prev_dev = fp8_set_device_from_ptr(dst_fp8);
    const int threads = 256; // 8 warps = 8 rows per CTA
    const int blocks  = (int) ((n_rows + 7) / 8);
    quantize_bf16_to_fp8_row_kernel<<<blocks, threads>>>(
        static_cast<const nv_bfloat16 *>(src_bf16), nullptr, nullptr,
        static_cast<uint8_t *>(dst_fp8), static_cast<float *>(dst_scale_f32),
        n_rows, n_cols);
    const bool ok = cudaDeviceSynchronize() == cudaSuccess;
    if (prev_dev >= 0) { ggml_cuda_set_device(prev_dev); }
    return ok;
}

extern "C" bool ggml_cuda_quantize_bf16_rows_to_fp8_row(
        const void * src_bf16,
        const int32_t * row_ids_host,
        void * dst_fp8,
        void * dst_scale_f32,
        int64_t n_rows,
        int64_t n_cols) {
    if (!src_bf16 || !row_ids_host || !dst_fp8 || !dst_scale_f32 || n_rows <= 0 || n_cols <= 0) {
        return false;
    }
    const int prev_dev = fp8_set_device_from_ptr(dst_fp8);
    int32_t * d_ids = nullptr;
    if (cudaMalloc(&d_ids, (size_t) n_rows * sizeof(int32_t)) != cudaSuccess) {
        if (prev_dev >= 0) { ggml_cuda_set_device(prev_dev); }
        return false;
    }
    if (cudaMemcpy(d_ids, row_ids_host, (size_t) n_rows * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(d_ids);
        if (prev_dev >= 0) { ggml_cuda_set_device(prev_dev); }
        return false;
    }
    const int threads = 256;
    const int blocks  = (int) ((n_rows + 7) / 8);
    quantize_bf16_to_fp8_row_kernel<<<blocks, threads>>>(
        static_cast<const nv_bfloat16 *>(src_bf16), d_ids, nullptr,
        static_cast<uint8_t *>(dst_fp8), static_cast<float *>(dst_scale_f32),
        n_rows, n_cols);
    const cudaError_t err = cudaDeviceSynchronize();
    cudaFree(d_ids);
    if (prev_dev >= 0) { ggml_cuda_set_device(prev_dev); }
    return err == cudaSuccess;
}

extern "C" bool ggml_cuda_quantize_bf16_rows_scatter_to_fp8_row(
        const void * src_bf16,
        const int32_t * src_rows_dev,
        const int32_t * dst_slots_dev,
        void * dst_fp8,
        void * dst_scale_f32,
        int64_t n_updates,
        int64_t n_cols) {
    if (!src_bf16 || !src_rows_dev || !dst_fp8 || !dst_scale_f32 || n_updates <= 0 || n_cols <= 0) {
        return false;
    }
    const int prev_dev = fp8_set_device_from_ptr(dst_fp8);
    const int threads = n_updates < 8 ? 32 : 256;
    const int warps   = threads >> 5;
    const int blocks  = (int) ((n_updates + warps - 1) / warps);
    quantize_bf16_to_fp8_row_kernel<<<blocks, threads>>>(
        static_cast<const nv_bfloat16 *>(src_bf16), src_rows_dev, dst_slots_dev,
        static_cast<uint8_t *>(dst_fp8), static_cast<float *>(dst_scale_f32),
        n_updates, n_cols);
    const bool ok = cudaStreamSynchronize(0) == cudaSuccess;
    if (prev_dev >= 0) { ggml_cuda_set_device(prev_dev); }
    return ok;
}

extern "C" bool ggml_cuda_copy_fp8_rows_scatter(
        const void * src_fp8,
        const void * src_scale_f32,
        const int32_t * src_rows_dev,
        const int32_t * dst_slots_dev,
        void * dst_fp8,
        void * dst_scale_f32,
        int64_t n_updates,
        int64_t n_cols) {
    if (!src_fp8 || !src_scale_f32 || !src_rows_dev || !dst_fp8 || !dst_scale_f32 || n_updates <= 0 || n_cols <= 0) {
        return false;
    }
    const int prev_dev = fp8_set_device_from_ptr(dst_fp8);
    const int threads = n_updates < 8 ? 32 : 256;
    const int warps   = threads >> 5;
    const int blocks  = (int) ((n_updates + warps - 1) / warps);
    copy_fp8_rows_kernel<<<blocks, threads>>>(
        static_cast<const uint8_t *>(src_fp8), static_cast<const float *>(src_scale_f32),
        src_rows_dev, dst_slots_dev,
        static_cast<uint8_t *>(dst_fp8), static_cast<float *>(dst_scale_f32),
        n_updates, n_cols);
    const bool ok = cudaStreamSynchronize(0) == cudaSuccess;
    if (prev_dev >= 0) { ggml_cuda_set_device(prev_dev); }
    return ok;
}

void * ggml_cuda_hc_mix_f16_acquire(
        ggml_backend_cuda_context & ctx, int64_t n_elems, cudaStream_t stream, const void * exclude_ptr) {
    const int stream_no = ctx.curr_stream_no;
    if (n_elems <= 0 || stream_no < 0 || stream_no >= GGML_CUDA_MAX_STREAMS) {
        return nullptr;
    }
    constexpr int N_SLOTS = ggml_backend_cuda_context::HC_MIX_F16_SLOTS;
    auto & ring = ctx.hc_mix_f16_rings[stream_no];
    int slot_idx = ring.next_slot;
    if (exclude_ptr != nullptr && ring.slots[slot_idx].dev_buf == exclude_ptr) {
        slot_idx = (slot_idx + 1) % N_SLOTS;
        if (ring.slots[slot_idx].dev_buf == exclude_ptr) {
            return nullptr;
        }
    }
    auto & s = ring.slots[slot_idx];
    if (s.dev_buf != nullptr && s.cap_elems >= n_elems) {
        s.src_tensor          = nullptr;
        s.src_data            = nullptr;
        s.src_elems           = 0;
        s.stream_no           = -1;
        s.awaiting_self_inval = false;
        ring.next_slot = (slot_idx + 1) % N_SLOTS;
        return s.dev_buf;
    }
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess && cap_st != cudaStreamCaptureStatusNone) {
        return nullptr;
    }
    ggml_cuda_set_device(ctx.device);
    int64_t max_cap = 0;
    for (int i = 0; i < N_SLOTS; ++i) {
        max_cap = std::max(max_cap, ring.slots[i].cap_elems);
    }
    // Grow geometrically (2x) so repeated slight size increases do not churn allocations.
    const int64_t alloc_elems = std::max<int64_t>({ n_elems, 16LL * 6144LL, max_cap * 2 });
    bool has_graphs = false;
#ifdef USE_CUDA_GRAPH
    for (const auto & kv : ctx.cuda_graphs) {
        const auto * g = kv.second.get();
        if (g != nullptr && (g->graph != nullptr || g->instance != nullptr || !g->head.empty())) {
            has_graphs = true;
            break;
        }
    }
#endif
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    has_graphs = has_graphs || !ctx.step_graph_epoch_refs.empty();
#endif
    bool synced_stream = false;
    for (int i = 0; i < N_SLOTS; ++i) {
        auto & si = ring.slots[i];
        if (exclude_ptr != nullptr && si.dev_buf == exclude_ptr) {
            continue;
        }
        if (si.dev_buf != nullptr && si.cap_elems >= alloc_elems) {
            continue;
        }
        void * new_buf = nullptr;
        if (cudaMalloc(&new_buf, (size_t) alloc_elems * sizeof(__half)) != cudaSuccess) {
            (void) cudaGetLastError();
            if (i == slot_idx) {
                return nullptr;
            }
            continue;
        }
        // When CUDA graphs exist on this context, retain prior allocations until teardown so
        // captured executables referencing the old pointer remain valid. In eager contexts with
        // no captured graphs, drain this stream once and free superseded storage immediately.
        if (si.dev_buf != nullptr) {
            if (has_graphs) {
                ring.retired.push_back(si.dev_buf);
            } else {
                if (!synced_stream) {
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    synced_stream = true;
                }
                CUDA_CHECK(cudaFree(si.dev_buf));
            }
        }
        si.dev_buf            = new_buf;
        si.cap_elems          = alloc_elems;
        si.src_tensor         = nullptr;
        si.src_data           = nullptr;
        si.src_elems          = 0;
        si.stream_no          = -1;
        si.awaiting_self_inval = false;
    }
    if (s.dev_buf == nullptr || s.cap_elems < n_elems || (exclude_ptr != nullptr && s.dev_buf == exclude_ptr)) {
        return nullptr;
    }
    s.src_tensor          = nullptr;
    s.src_data            = nullptr;
    s.src_elems           = 0;
    s.stream_no           = -1;
    s.awaiting_self_inval = false;
    ring.next_slot = (slot_idx + 1) % N_SLOTS;
    return s.dev_buf;
}

void ggml_cuda_hc_mix_f16_publish(
        ggml_backend_cuda_context & ctx, const ggml_tensor * dst, int stream_no, void * ptr, int64_t n_elems) {
    if (!dst || !ptr || n_elems <= 0 || stream_no < 0 || stream_no >= GGML_CUDA_MAX_STREAMS) {
        return;
    }
    constexpr int N_SLOTS = ggml_backend_cuda_context::HC_MIX_F16_SLOTS;
    auto & ring = ctx.hc_mix_f16_rings[stream_no];
    for (int i = 0; i < N_SLOTS; ++i) {
        auto & s = ring.slots[i];
        if (s.dev_buf == ptr) {
            s.src_tensor          = dst;
            s.src_data            = dst->data;
            s.src_elems           = n_elems;
            s.stream_no           = stream_no;
            s.awaiting_self_inval = true;
        } else if (s.src_data == dst->data) {
            s.src_tensor          = nullptr;
            s.src_data            = nullptr;
            s.src_elems           = 0;
            s.awaiting_self_inval = false;
        }
    }
}

const void * ggml_cuda_hc_mix_f16_lookup(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src, int stream_no) {
    if (!src || stream_no < 0 || stream_no >= GGML_CUDA_MAX_STREAMS) {
        return nullptr;
    }
    constexpr int N_SLOTS = ggml_backend_cuda_context::HC_MIX_F16_SLOTS;
    const auto & ring = ctx.hc_mix_f16_rings[stream_no];
    for (int i = 0; i < N_SLOTS; ++i) {
        const auto & s = ring.slots[i];
        if (s.dev_buf == nullptr || s.src_data == nullptr || s.stream_no != stream_no) {
            continue;
        }
        if (src->data == s.src_data && src->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(src) && ggml_nelements(src) == s.src_elems) {
            return s.dev_buf;
        }
    }
    return nullptr;
}

void ggml_cuda_hc_mix_f16_invalidate(
        ggml_backend_cuda_context & ctx, const ggml_tensor * written_dst, bool broad_write) {
    constexpr int N_SLOTS = ggml_backend_cuda_context::HC_MIX_F16_SLOTS;
    for (int st = 0; st < GGML_CUDA_MAX_STREAMS; ++st) {
        auto & ring = ctx.hc_mix_f16_rings[st];
        for (int i = 0; i < N_SLOTS; ++i) {
            auto & s = ring.slots[i];
            if (s.src_data == nullptr) {
                continue;
            }
            if (broad_write || written_dst == nullptr) {
                s.src_tensor          = nullptr;
                s.src_data            = nullptr;
                s.src_elems           = 0;
                s.awaiting_self_inval = false;
                continue;
            }
            if (written_dst == s.src_tensor) {
                s.awaiting_self_inval = false;
                continue;
            }
            if (s.awaiting_self_inval) {
                continue;
            }
            const uintptr_t a0 = (uintptr_t) s.src_data;
            const uintptr_t a1 = a0 + (size_t) s.src_elems * sizeof(float);
            const uintptr_t b0 = (uintptr_t) written_dst->data;
            const uintptr_t b1 = b0 + ggml_nbytes(written_dst);
            if (b0 < a1 && a0 < b1) {
                s.src_tensor          = nullptr;
                s.src_data            = nullptr;
                s.src_elems           = 0;
                s.awaiting_self_inval = false;
            }
        }
    }
}

void ggml_cuda_hc_mix_f16_clear(ggml_backend_cuda_context & ctx) {
    constexpr int N_SLOTS = ggml_backend_cuda_context::HC_MIX_F16_SLOTS;
    for (int st = 0; st < GGML_CUDA_MAX_STREAMS; ++st) {
        auto & ring = ctx.hc_mix_f16_rings[st];
        for (int i = 0; i < N_SLOTS; ++i) {
            auto & s = ring.slots[i];
            s.src_tensor          = nullptr;
            s.src_data            = nullptr;
            s.src_elems           = 0;
            s.stream_no           = -1;
            s.awaiting_self_inval = false;
        }
        ring.next_slot = 0;
    }
}

#else
void *       ggml_cuda_hc_mix_f16_acquire(ggml_backend_cuda_context &, int64_t, cudaStream_t, const void *) { return nullptr; }
void         ggml_cuda_hc_mix_f16_publish(ggml_backend_cuda_context &, const ggml_tensor *, int, void *, int64_t) {}
const void * ggml_cuda_hc_mix_f16_lookup(ggml_backend_cuda_context &, const ggml_tensor *, int) { return nullptr; }
void         ggml_cuda_hc_mix_f16_invalidate(ggml_backend_cuda_context &, const ggml_tensor *, bool) {}
void         ggml_cuda_hc_mix_f16_clear(ggml_backend_cuda_context &) {}
bool ggml_cuda_mul_mat_fp8_channel_bf16(ggml_backend_cuda_context &, ggml_tensor *, bool) {
    return false;
}
bool ggml_cuda_op_mul_mat_fp8_row_t8_mma(
        ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *,
        ggml_tensor *, const ggml_tensor *, const ggml_tensor *, float, const float *, int, int) {
    return false;
}
bool ggml_cuda_op_mul_mat_fp8_row_t8_mma_multi(
        ggml_backend_cuda_context &, int, ggml_tensor * const *) {
    return false;
}
bool ggml_cuda_op_mul_mat_fp8_row_t8_mma_swiglu(
        ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, ggml_tensor *) {
    return false;
}
bool ggml_cuda_op_mul_mat_fp8_row_prefill(
        ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, ggml_tensor *) {
    return false;
}
extern "C" bool ggml_cuda_quantize_bf16_to_fp8_row(const void *, void *, void *, int64_t, int64_t) {
    return false;
}
extern "C" bool ggml_cuda_quantize_bf16_rows_to_fp8_row(const void *, const int32_t *, void *, void *, int64_t, int64_t) {
    return false;
}
extern "C" bool ggml_cuda_quantize_bf16_rows_scatter_to_fp8_row(const void *, const int32_t *, const int32_t *, void *, void *, int64_t, int64_t) {
    return false;
}
extern "C" bool ggml_cuda_copy_fp8_rows_scatter(const void *, const void *, const int32_t *, const int32_t *, void *, void *, int64_t, int64_t) {
    return false;
}
#endif

namespace {

__global__ void copy_bytes_rows_kernel(
        const uint8_t * __restrict__ src,
        const int32_t * __restrict__ src_rows,
        const int32_t * __restrict__ dst_slots,
        uint8_t       * __restrict__ dst,
        int64_t n_updates,
        int64_t row_bytes) {
    const int64_t u = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) / WARP_SIZE;
    if (u >= n_updates) {
        return;
    }
    const int lane = threadIdx.x & (WARP_SIZE - 1);
    const int64_t srow = src_rows[u];
    const int64_t drow = dst_slots ? (int64_t) dst_slots[u] : u;
    const uint8_t * s = src + srow * row_bytes;
    uint8_t       * d = dst + drow * row_bytes;
    if ((row_bytes & 15) == 0 && (((uintptr_t) s & 15) == 0) && (((uintptr_t) d & 15) == 0)) {
        const uint4 * s16 = reinterpret_cast<const uint4 *>(s);
        uint4       * d16 = reinterpret_cast<uint4 *>(d);
        const int64_t n16 = row_bytes >> 4;
        for (int64_t c = lane; c < n16; c += WARP_SIZE) {
            d16[c] = s16[c];
        }
    } else if ((row_bytes & 3) == 0 && (((uintptr_t) s & 3) == 0) && (((uintptr_t) d & 3) == 0)) {
        const uint32_t * s4 = reinterpret_cast<const uint32_t *>(s);
        uint32_t       * d4 = reinterpret_cast<uint32_t *>(d);
        const int64_t n4 = row_bytes >> 2;
        for (int64_t c = lane; c < n4; c += WARP_SIZE) {
            d4[c] = s4[c];
        }
    } else {
        for (int64_t c = lane; c < row_bytes; c += WARP_SIZE) {
            d[c] = s[c];
        }
    }
}

} // namespace

extern "C" bool ggml_cuda_copy_bytes_rows_scatter(
        const void * src,
        const int32_t * src_rows_dev,
        const int32_t * dst_slots_dev,
        void * dst,
        int64_t n_updates,
        int64_t row_bytes) {
    if (!src || !src_rows_dev || !dst || n_updates <= 0 || row_bytes <= 0) {
        return false;
    }
    int prev_dev = -1;
    cudaPointerAttributes attr{};
    if (cudaPointerGetAttributes(&attr, dst) == cudaSuccess && attr.type == cudaMemoryTypeDevice) {
        cudaGetDevice(&prev_dev);
        if (prev_dev != attr.device) {
            cudaSetDevice(attr.device);
        } else {
            prev_dev = -1;
        }
    }
    const int threads = n_updates < 8 ? WARP_SIZE : 256;
    const int warps   = threads / WARP_SIZE;
    const int blocks  = (int) ((n_updates + warps - 1) / warps);
    copy_bytes_rows_kernel<<<blocks, threads>>>(
        static_cast<const uint8_t *>(src), src_rows_dev, dst_slots_dev,
        static_cast<uint8_t *>(dst), n_updates, row_bytes);
    const cudaError_t err = cudaStreamSynchronize(0);
    if (prev_dev >= 0) {
        cudaSetDevice(prev_dev);
    }
    return err == cudaSuccess;
}
