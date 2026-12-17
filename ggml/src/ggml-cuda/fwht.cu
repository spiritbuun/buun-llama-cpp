#include "common.cuh"
#include "convert.cuh"
#include "fwht.cuh"
#include "dequantize.cuh"
#include "mmvq.cuh"

template <int N>
static __device__ __forceinline__ void fwht_registers(float * reg, const int lane) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int el_w = N / warp_size;
#pragma unroll
    for (int h = 1; h < warp_size; h *= 2) {
#pragma unroll
        for (int j = 0; j < el_w; ++j) {
            const float x = reg[j];
            const float y = __shfl_xor_sync(0xFFFFFFFF, x, h, warp_size);
            reg[j] = (lane & h) == 0 ? x + y : y - x;
        }
    }
#pragma unroll
    for (int h = warp_size; h < N; h *= 2) {
        const int step = h / warp_size;
#pragma unroll
        for (int j = 0; j < el_w; j += 2 * step) {
#pragma unroll
            for (int k = 0; k < step; ++k) {
                const float x = reg[j + k];
                const float y = reg[j + k + step];
                reg[j + k] = x + y;
                reg[j + k + step] = x - y;
            }
        }
    }
}

template <typename T>
__device__ __forceinline__ float fwht_load(const T value) {
    return value;
}

template <>
__device__ __forceinline__ float fwht_load<half>(const half value) {
    return __half2float(value);
}

template <int N, typename T, bool has_signs>
__launch_bounds__(4*ggml_cuda_get_physical_warp_size(), 1)
__global__ void fwht_cuda(const T * src, float * dst, const int64_t n_rows, const float scale,
                          const float * signs, const int n_blk, const int src_blocks,
                          const int64_t src_row_stride) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    const int64_t r = (int64_t) blockIdx.x * blockDim.y + threadIdx.y;

    if (r >= n_rows) {
        return;
    }

    src += src_row_stride == int64_t(src_blocks) * N ? r * N :
        (r / src_blocks) * src_row_stride + (r % src_blocks) * N;
    dst += r * N;

    static constexpr int el_w = N / warp_size;
    float     reg[el_w];
    const int lane = threadIdx.x;

    ggml_cuda_pdl_sync();
    const float * signs_row = has_signs ? signs + (r % n_blk) * N : nullptr;
#pragma unroll
    for (int i = 0; i < el_w; ++i) {
        float value = fwht_load(src[i * warp_size + lane]);
        if (has_signs) {
            value *= signs_row[i * warp_size + lane];
            if constexpr (sizeof(T) == sizeof(half)) {
                // Preserve the F16 intermediate of the unfused MUL.
                value = __half2float(__float2half_rn(value));
            }
        }
        reg[i] = value * scale;
    }

    fwht_registers<N>(reg, lane);

#pragma unroll
    for (int i = 0; i < el_w; ++i) {
        dst[i * warp_size + lane] = reg[i];
    }
}

template <typename T>
static bool fwht_launch(ggml_backend_cuda_context & ctx, const T * src_d, float * dst_d,
                        const int n, const int64_t rows, const float scale,
                        const float * signs, const int n_blk, const int src_blocks,
                        const int64_t src_row_stride) {
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    const int rows_per_block = 4;
    const int64_t num_blocks = (rows + rows_per_block - 1) / rows_per_block;
    cudaStream_t stream = ctx.stream();
    dim3 grid_dims(num_blocks, 1, 1);
    dim3 block_dims(warp_size, rows_per_block, 1);
    const ggml_cuda_kernel_launch_params launch_params =
        ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, stream);

    switch (n) {
#define FWHT_CASE(NN) \
        case NN: \
            if (signs) { \
                ggml_cuda_kernel_launch(fwht_cuda<NN, T, true>,  launch_params, src_d, dst_d, rows, scale, signs, n_blk, src_blocks, src_row_stride); \
            } else { \
                ggml_cuda_kernel_launch(fwht_cuda<NN, T, false>, launch_params, src_d, dst_d, rows, scale, nullptr, 1, src_blocks, src_row_stride); \
            } \
            return true;
        FWHT_CASE(64)
        FWHT_CASE(128)
        FWHT_CASE(256)
        FWHT_CASE(512)
        FWHT_CASE(1024)
        FWHT_CASE(2048)
#undef FWHT_CASE
        default:
            return false;
    }
}

static bool fwht_dispatch(ggml_backend_cuda_context & ctx, const ggml_tensor * src, ggml_tensor * dst,
                          const ggml_tensor * signs_t) {
    GGML_ASSERT(ggml_nelements(src) == ggml_nelements(dst));
    // Segment views have contiguous elements but skip the other segments
    // between rows. Higher-dimensional strided layouts keep the fallback.
    if ((!ggml_is_contiguous(src) &&
            (src->ne[2] != 1 || src->ne[3] != 1 || src->nb[0] != ggml_type_size(src->type))) ||
        !ggml_is_contiguous(dst)) {
        return false;
    }
    const int     n    = dst->ne[0];
    const int64_t rows = ggml_nelements(dst) / n;

    if (src->ne[0] % n != 0) {
        return false;
    }
    const int src_blocks = src->ne[0] / n;
    const int64_t src_row_stride = src->nb[1] / ggml_type_size(src->type);

    if ((src->type != GGML_TYPE_F32 && src->type != GGML_TYPE_F16) || dst->type != GGML_TYPE_F32) {
        return false;
    }

    const float * signs = nullptr;
    int n_blk = 1;
    if (signs_t) {
        if (signs_t->type != GGML_TYPE_F32 || !ggml_is_contiguous(signs_t) || signs_t->ne[0] % n != 0) {
            return false;
        }
        signs = (const float *) signs_t->data;
        n_blk = signs_t->ne[0] / n;
    }

    float * dst_d = (float *) dst->data;
    const float scale = 1 / sqrtf(n);

    if (src->type == GGML_TYPE_F32) {
        return fwht_launch<float>(ctx, (const float *) src->data, dst_d, n, rows, scale, signs, n_blk,
                                  src_blocks, src_row_stride);
    }
    return fwht_launch<half>(ctx, (const half *) src->data, dst_d, n, rows, scale, signs, n_blk,
                             src_blocks, src_row_stride);
}

bool ggml_cuda_op_fwht(ggml_backend_cuda_context & ctx, const ggml_tensor * src, ggml_tensor * dst) {
    GGML_ASSERT(ggml_are_same_shape(src, dst));
    return fwht_dispatch(ctx, src, dst, nullptr);
}

bool ggml_cuda_op_fwht_signed(ggml_backend_cuda_context & ctx, const ggml_tensor * src,
                              const ggml_tensor * signs, ggml_tensor * dst) {
    return fwht_dispatch(ctx, src, dst, signs);
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
template <int N, typename idx_t>
__launch_bounds__(4 * WARP_SIZE, 2)
static __global__ void fwht_set_rows_q8_0_cuda(
        const float * __restrict__ src,
        const idx_t * __restrict__ idxs,
        block_q8_0 * __restrict__ dst,
        const int n_heads,
        const int n_tokens,
        const int64_t s10,
        const int64_t dst_row_blocks,
        const float scale) {
    static_assert(N % QK8_0 == 0 && WARP_SIZE == QK8_0);
    const int64_t r = (int64_t) blockIdx.x * blockDim.y + threadIdx.y;
    const int64_t n_rows = (int64_t) n_heads * n_tokens;
    if (r >= n_rows) {
        return;
    }
    const int t = (int) (r / n_heads);
    const int h = (int) (r - (int64_t) t * n_heads);
    ggml_cuda_pdl_sync();
    const int64_t dst_row = (int64_t) idxs[t * s10];
    if (dst_row < 0) {
        return;
    }

    constexpr int el_w = N / WARP_SIZE;
    const int lane = threadIdx.x;
    const float * src_row = src + r * N;
    float reg[el_w];
#pragma unroll
    for (int i = 0; i < el_w; ++i) {
        reg[i] = src_row[i * WARP_SIZE + lane] * scale;
    }
    fwht_registers<N>(reg, lane);

    block_q8_0 * dst_blk = dst + dst_row * dst_row_blocks + (int64_t) h * el_w;
#pragma unroll
    for (int i = 0; i < el_w; ++i) {
        const float v = reg[i];
        float amax = fabsf(v);
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        }
        const float d  = amax / 127.0f;
        const float id = d ? (1.0f / d) : 0.0f;
        if (lane == 0) {
            dst_blk[i].d = d;
        }
        dst_blk[i].qs[lane] = (int8_t) roundf(v * id);
    }
}

template <int N, bool EMIT_Q8>
__launch_bounds__(4 * WARP_SIZE, 2)
static __global__ void fwht_mul_sigmoid_cuda(
        const float * __restrict__ src,
        const float * __restrict__ gate,
        float * __restrict__ dst,
        block_q8_1 * __restrict__ dst_q8,
        const int64_t n_rows,
        const int64_t gate_n_heads,
        const int64_t gate_sub_blocks,
        const int64_t gate_s1,
        const int64_t gate_s2,
        const float scale) {
    const int64_t r = (int64_t) blockIdx.x * blockDim.y + threadIdx.y;
    if (r >= n_rows) {
        return;
    }
    constexpr int el_w = N / WARP_SIZE;
    const int lane = threadIdx.x;
    const float * src_row  = src + r * N;
    const float * gate_row;
    if (gate_n_heads <= 0) {
        gate_row = gate + r * N;
    } else {
        const int64_t h_tot = (gate_sub_blocks > 1) ? (r / gate_sub_blocks) : r;
        const int64_t sub   = (gate_sub_blocks > 1) ? (r - h_tot * gate_sub_blocks) : 0;
        const int64_t t     = h_tot / gate_n_heads;
        const int64_t h     = h_tot - t * gate_n_heads;
        gate_row = gate + t * gate_s2 + h * gate_s1 + sub * N;
    }
    float *       dst_row  = dst + r * N;
    float reg[el_w];
    ggml_cuda_pdl_sync();
#pragma unroll
    for (int i = 0; i < el_w; ++i) {
        reg[i] = src_row[i * WARP_SIZE + lane] * scale;
    }
    fwht_registers<N>(reg, lane);
#pragma unroll
    for (int i = 0; i < el_w; ++i) {
        const float g = gate_row[i * WARP_SIZE + lane];
        const float out_v = reg[i] * (1.0f / (1.0f + expf(-g)));
        dst_row[i * WARP_SIZE + lane] = out_v;
        if constexpr (EMIT_Q8) {
            float amax = fabsf(out_v);
            float sum  = out_v;
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
                sum  += __shfl_xor_sync(0xffffffffu, sum,  off);
            }
            const float d  = amax / 127.0f;
            const int8_t q = (amax == 0.0f) ? 0 : (int8_t) roundf(out_v / d);
            block_q8_1 * blk = dst_q8 + r * el_w + i;
            blk->qs[lane] = q;
            if (lane == 0) {
                blk->ds = make_half2(__float2half(d), __float2half(sum));
            }
        }
    }
}
#endif

bool ggml_cuda_op_fwht_set_rows_q8_0(ggml_backend_cuda_context & ctx,
                                     const ggml_tensor * src, const ggml_tensor * idx,
                                     ggml_tensor * dst, int head_dim, int n_heads, int n_tokens) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (src->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_Q8_0 ||
            !ggml_is_contiguous(src) || (dst->nb[1] % sizeof(block_q8_0)) != 0 ||
            (idx->type != GGML_TYPE_I64 && idx->type != GGML_TYPE_I32)) {
        return false;
    }
    const int64_t n_rows = (int64_t) n_heads * n_tokens;
    const int64_t num_blocks = (n_rows + 3) / 4;
    const dim3 grid((unsigned) num_blocks, 1, 1);
    const dim3 block(WARP_SIZE, 4, 1);
    const ggml_cuda_kernel_launch_params lp(grid, block, 0, ctx.stream());
    const float scale = 1.0f / sqrtf((float) head_dim);
    const int64_t dst_row_blocks = (int64_t) (dst->nb[1] / sizeof(block_q8_0));
    auto launch_t = [&](auto idx_tag) -> bool {
        using idx_t = decltype(idx_tag);
        const int64_t s10 = (int64_t) (idx->nb[0] / sizeof(idx_t));
        switch (head_dim) {
            case 64:
                ggml_cuda_kernel_launch((fwht_set_rows_q8_0_cuda<64, idx_t>), lp,
                    (const float *) src->data, (const idx_t *) idx->data, (block_q8_0 *) dst->data,
                    n_heads, n_tokens, s10, dst_row_blocks, scale);
                return true;
            case 128:
                ggml_cuda_kernel_launch((fwht_set_rows_q8_0_cuda<128, idx_t>), lp,
                    (const float *) src->data, (const idx_t *) idx->data, (block_q8_0 *) dst->data,
                    n_heads, n_tokens, s10, dst_row_blocks, scale);
                return true;
            case 256:
                ggml_cuda_kernel_launch((fwht_set_rows_q8_0_cuda<256, idx_t>), lp,
                    (const float *) src->data, (const idx_t *) idx->data, (block_q8_0 *) dst->data,
                    n_heads, n_tokens, s10, dst_row_blocks, scale);
                return true;
            default:
                return false;
        }
    };
    return (idx->type == GGML_TYPE_I64) ? launch_t(int64_t{}) : launch_t(int32_t{});
#else
    GGML_UNUSED_VARS(ctx, src, idx, dst, head_dim, n_heads, n_tokens);
    return false;
#endif
}

bool ggml_cuda_op_fwht_mul_sigmoid(ggml_backend_cuda_context & ctx,
                                   const ggml_tensor * src, const ggml_tensor * gate,
                                   ggml_tensor * dst, int head_dim) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const bool gate_contig = ggml_is_contiguous(gate);
    const bool gate_3d_strided = !gate_contig && gate->nb[0] == sizeof(float) &&
        gate->ne[0] >= head_dim && (gate->ne[0] % head_dim) == 0 && gate->ne[3] == 1 &&
        (gate->nb[1] % sizeof(float)) == 0 && (gate->nb[2] % sizeof(float)) == 0;
    if (src->type != GGML_TYPE_F32 || gate->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(src) || (!gate_contig && !gate_3d_strided) || !ggml_is_contiguous(dst) ||
            ggml_nelements(src) != ggml_nelements(gate) || ggml_nelements(src) != ggml_nelements(dst) ||
            (ggml_nelements(src) % head_dim) != 0) {
        return false;
    }
    const int64_t n_rows          = ggml_nelements(dst) / head_dim;
    const int64_t gate_n_heads    = gate_contig ? 0 : gate->ne[1];
    const int64_t gate_sub_blocks = gate_contig ? 1 : (gate->ne[0] / head_dim);
    const int64_t gate_s1         = gate_contig ? head_dim : (int64_t) (gate->nb[1] / sizeof(float));
    const int64_t gate_s2         = gate_contig ? head_dim : (int64_t) (gate->nb[2] / sizeof(float));
    const int64_t num_blocks = (n_rows + 3) / 4;
    const dim3 grid((unsigned) num_blocks, 1, 1);
    const dim3 block(WARP_SIZE, 4, 1);
    const ggml_cuda_kernel_launch_params lp(grid, block, 0, ctx.stream());
    const float scale = 1.0f / sqrtf((float) head_dim);
    block_q8_1 * dst_q8 = nullptr;
    if ((head_dim == 64 || head_dim == 128 || head_dim == 256) && dst->ne[3] == 1) {
        const int64_t row_w = (dst->ne[1] > 1 && (dst->ne[0] % head_dim) == 0) ? (dst->ne[0] * dst->ne[1]) : dst->ne[0];
        const size_t total_el = (size_t) ggml_nelements(dst);
        const size_t q8_bytes = (total_el / QK8_1) * sizeof(block_q8_1);
        if (row_w > 0 && (row_w % MATRIX_ROW_PADDING) == 0 && (total_el % (size_t) row_w) == 0 &&
                ggml_cuda_q8_cacheable(ctx, q8_bytes)) {
            dst_q8 = reinterpret_cast<block_q8_1 *>(
                ggml_cuda_q8_cache_claim_raw(ctx, dst->data, total_el * sizeof(float),
                    GGML_TYPE_Q8_0, q8_bytes, row_w));
        }
    }
    auto launch_fms = [&](auto emit_tag) -> bool {
        constexpr bool EMIT_Q8 = decltype(emit_tag)::value;
        switch (head_dim) {
            case 64:
                ggml_cuda_kernel_launch((fwht_mul_sigmoid_cuda<64, EMIT_Q8>), lp,
                    (const float *) src->data, (const float *) gate->data, (float *) dst->data, dst_q8,
                    n_rows, gate_n_heads, gate_sub_blocks, gate_s1, gate_s2, scale);
                return true;
            case 128:
                ggml_cuda_kernel_launch((fwht_mul_sigmoid_cuda<128, EMIT_Q8>), lp,
                    (const float *) src->data, (const float *) gate->data, (float *) dst->data, dst_q8,
                    n_rows, gate_n_heads, gate_sub_blocks, gate_s1, gate_s2, scale);
                return true;
            case 256:
                ggml_cuda_kernel_launch((fwht_mul_sigmoid_cuda<256, EMIT_Q8>), lp,
                    (const float *) src->data, (const float *) gate->data, (float *) dst->data, dst_q8,
                    n_rows, gate_n_heads, gate_sub_blocks, gate_s1, gate_s2, scale);
                return true;
            default:
                return false;
        }
    };
    return dst_q8 != nullptr ? launch_fms(std::true_type{}) : launch_fms(std::false_type{});
#else
    GGML_UNUSED_VARS(ctx, src, gate, dst, head_dim);
    return false;
#endif
}

struct fwht_segments_args {
    const float * src[3];
    const float * signs[3];
    int64_t stride[3];
    int64_t rows;
};

template<int N>
static __device__ __forceinline__ void fwht_segment_store(const float * src, const float * signs, float * dst) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    float reg[N / warp_size];
    const int lane = threadIdx.x;
    const float scale = 1.0f / sqrtf(float(N));
#pragma unroll
    for (int j = 0; j < N / warp_size; ++j) reg[j] = (src[j*warp_size+lane] * signs[j*warp_size+lane]) * scale;
    fwht_registers<N>(reg, lane);
#pragma unroll
    for (int j = 0; j < N / warp_size; ++j) dst[j*warp_size+lane] = reg[j];
}

template<int segments>
__launch_bounds__(4*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void fwht_segments_cuda(fwht_segments_args args, float * dst) {
    const int64_t group = int64_t(blockIdx.x)*4 + threadIdx.y;
    const int64_t row = group / segments;
    const int segment = group % segments;
    if (row >= args.rows) return;
    const float * src = args.src[segment] + row*args.stride[segment];
    const float * signs = args.signs[segment];
    ggml_cuda_pdl_sync();
    if constexpr (segments == 3) {
        dst += row*2560 + segment*1024;
        if (segment < 2) fwht_segment_store<1024>(src, signs, dst);
        else fwht_segment_store<512>(src, signs, dst);
    } else {
        dst += row*640 + segment*512;
        if (segment == 0) fwht_segment_store<512>(src, signs, dst);
        else fwht_segment_store<128>(src, signs, dst);
    }
}

bool ggml_cuda_op_fwht_segments(ggml_backend_cuda_context & ctx,
                                const ggml_tensor * const * transforms, int count, ggml_tensor * dst) {
    if ((count != 2 && count != 3) || dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) ||
            dst->ne[2] != 1 || dst->ne[3] != 1 || dst->ne[0] != (count == 3 ? 2560 : 640)) return false;
    fwht_segments_args args{};
    args.rows = dst->ne[1];
    for (int i = 0; i < count; ++i) {
        const auto * mm = transforms[i];
        const auto * mul = mm->src[1];
        const auto * src = mul->src[0];
        const auto * signs = mul->src[1];
        const int width = count == 3 ? (i < 2 ? 1024 : 512) : (i == 0 ? 512 : 128);
        if (ggml_get_op_params_i32(mm, 1) != GGML_HINT_SRC0_IS_HADAMARD ||
                mul->type != GGML_TYPE_F32 || src->type != GGML_TYPE_F32 || signs->type != GGML_TYPE_F32 ||
                !ggml_are_same_shape(src, mm) || src->ne[0] != width || src->ne[1] != args.rows ||
                src->ne[2] != 1 || src->ne[3] != 1 || src->nb[0] != sizeof(float) ||
                signs->ne[0] != width || ggml_nelements(signs) != width || !ggml_is_contiguous(signs)) return false;
        args.src[i] = (const float *) src->data;
        args.signs[i] = (const float *) signs->data;
        args.stride[i] = src->nb[1] / sizeof(float);
    }
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;
    const ggml_cuda_kernel_launch_params params(dim3((args.rows*count+3)/4), dim3(warp_size,4), 0, ctx.stream());
    if (count == 3) ggml_cuda_kernel_launch(fwht_segments_cuda<3>, params, args, (float *) dst->data);
    else ggml_cuda_kernel_launch(fwht_segments_cuda<2>, params, args, (float *) dst->data);
    return true;
}

// A CTA cooperates on one 1024-element group. Unlike the ordinary FWHT,
// the Q8 epilogue needs reductions and rounding for every 32-element block;
// four warps avoid serializing all 32 blocks through one warp.
static __device__ __forceinline__ void fwht_cta_1024(float * reg) {
    constexpr int n = 1024;
    constexpr int threads = 128;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const int tid = threadIdx.x;
    const int lane = tid % warp_size;
#pragma unroll
    for (int h = 1; h < warp_size; h *= 2) {
#pragma unroll
        for (int j = 0; j < n / threads; ++j) {
            const float x = reg[j];
            const float y = __shfl_xor_sync(0xFFFFFFFF, x, h, warp_size);
            reg[j] = (lane & h) == 0 ? x + y : y - x;
        }
    }
    __shared__ float buf[n];
#pragma unroll
    for (int j = 0; j < n / threads; ++j) {
        buf[j * threads + tid] = reg[j];
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < n / threads; ++j) {
        // Complete the inter-warp stages from the read-only shared tile.
        const int base = j * threads + lane;
        if constexpr (warp_size == 32) {
            const float a = buf[base], b = buf[base + 32];
            const float c = buf[base + 64], d = buf[base + 96];
            const float lo = (tid & 32) ? a - b : a + b;
            const float hi = (tid & 32) ? c - d : c + d;
            reg[j] = (tid & 64) ? lo - hi : lo + hi;
        } else {
            const float a = buf[base], b = buf[base + 64];
            reg[j] = (tid & 64) ? a - b : a + b;
        }
    }
#pragma unroll
    for (int step = 1; step < n / threads; step *= 2) {
#pragma unroll
        for (int j = 0; j < n / threads; j += 2 * step) {
#pragma unroll
            for (int k = 0; k < step; ++k) {
                const float x = reg[j + k], y = reg[j + k + step];
                reg[j + k] = x + y;
                reg[j + k + step] = x - y;
            }
        }
    }
}

static __global__ void fwht_q8_1_cuda(const float * src, const float * signs,
        block_q8_1 * dst, int blocks_per_row) {
    constexpr int n = 1024;
    constexpr int threads = 128;
    const int tid = threadIdx.x;
    const int sign_offset = (blockIdx.x % blocks_per_row) * n;
    const int64_t offset = int64_t(blockIdx.x) * n;
    float reg[n / threads];
    ggml_cuda_pdl_sync();
#pragma unroll
    for (int j = 0; j < n / threads; ++j) {
        reg[j] = (src[offset + j * threads + tid] * signs[sign_offset + j * threads + tid]) * (1.0f / 32.0f);
    }
    fwht_cta_1024(reg);
#pragma unroll
    for (int j = 0; j < n / threads; ++j) {
        const float x = reg[j];
        const float amax = warp_reduce_max<QK8_1>(fabsf(x));
        const float sum = warp_reduce_sum<QK8_1>(x);
        const float d = amax / 127.0f;
        block_q8_1 & b = dst[(offset + j * threads + tid) / QK8_1];
        b.qs[tid % QK8_1] = amax == 0.0f ? 0 : roundf(x / d);
        if (tid % QK8_1 == 0) {
            b.ds = make_half2(d, sum);
        }
    }
}

void ggml_cuda_fwht_q8_1(ggml_backend_cuda_context & ctx, const ggml_tensor * src,
                         const ggml_tensor * signs, void * dst) {
    constexpr int n = 1024;
    GGML_ASSERT(src->type == GGML_TYPE_F32 && ggml_is_contiguous(src) && src->ne[0] % n == 0);
    GGML_ASSERT(signs->type == GGML_TYPE_F32 && ggml_is_contiguous(signs) &&
                ggml_nelements(signs) == src->ne[0]);
    const int64_t rows = ggml_nelements(src) / n;
    const ggml_cuda_kernel_launch_params params(dim3(rows, 1, 1), dim3(128, 1, 1), 0, ctx.stream());
    ggml_cuda_kernel_launch(fwht_q8_1_cuda, params, (const float *) src->data,
        (const float *) signs->data, (block_q8_1 *) dst, int(src->ne[0] / n));
}

template <dequantize_kernel_t dequantize>
static __global__ void get_rows_fwht_cuda(const char * weights, const int32_t * ids,
        const float * signs, float * dst, int blocks_per_row, size_t row_stride) {
    constexpr int n = 1024;
    constexpr int threads = 128;
    const int64_t r = blockIdx.x;
    ggml_cuda_pdl_sync();
    const int lane = threadIdx.x;
    const int offset = (r % blocks_per_row) * n;
    const char * row = weights + int64_t(ids[r / blocks_per_row]) * row_stride;
    float reg[n / threads];
#pragma unroll
    for (int j = 0; j < n / threads; ++j) {
        const int col = offset + j * threads + lane;
        float2 v;
        dequantize(row, col / 128, (col % 128) & ~1, v);
        reg[j] = ((col & 1) ? v.y : v.x) * (1.0f / 32.0f);
    }
    fwht_cta_1024(reg);
#pragma unroll
    for (int j = 0; j < n / threads; ++j) {
        dst[r * n + j * threads + lane] = reg[j] * signs[offset + j * threads + lane];
    }
}

bool ggml_cuda_get_rows_fwht(ggml_backend_cuda_context & ctx, const ggml_tensor * rows,
                             const ggml_tensor * signs, ggml_tensor * dst) {
    const ggml_tensor * w = rows->src[0];
    const ggml_tensor * ids = rows->src[1];
    if ((w->type != GGML_TYPE_PTQ1_0 && w->type != GGML_TYPE_Q2_0_G128) ||
        w->ne[0] % 1024 != 0 || w->ne[2] != 1 || w->ne[3] != 1 ||
        ids->type != GGML_TYPE_I32 || ids->ne[1] != 1 || ids->ne[2] != 1 || ids->ne[3] != 1 ||
        signs->type != GGML_TYPE_F32 || signs->ne[0] != w->ne[0] || ggml_nelements(signs) != w->ne[0] ||
        rows->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || !ggml_are_same_shape(rows, dst) ||
        !ggml_is_contiguous(w) || !ggml_is_contiguous(ids) ||
        !ggml_is_contiguous(signs) || !ggml_is_contiguous(dst)) {
        return false;
    }
    const int64_t nr = ggml_nelements(dst) / 1024;
    const ggml_cuda_kernel_launch_params params(dim3(nr, 1, 1), dim3(128, 1, 1), 0, ctx.stream());
#define LAUNCH_ROWS_FWHT(dequantize) \
    ggml_cuda_kernel_launch(get_rows_fwht_cuda<dequantize>, params, \
        (const char *) w->data, (const int32_t *) ids->data, (const float *) signs->data, \
        (float *) dst->data, int(w->ne[0] / 1024), w->nb[1])
    if (w->type == GGML_TYPE_PTQ1_0) {
        LAUNCH_ROWS_FWHT(dequantize_ptq1_0);
    } else {
        LAUNCH_ROWS_FWHT(dequantize_q2_0_g128);
    }
#undef LAUNCH_ROWS_FWHT
    return true;
}
