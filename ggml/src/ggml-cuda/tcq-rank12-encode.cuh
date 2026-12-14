#pragma once

// Large prefill batches run with two logical 32-lane subgroups per HIP wave.
// Compile the same kernel body with native operations for each wave size.
struct tcq_rank_rows {
    int64_t       s01, s02, s03;
    int64_t       s10, s11, s12;
    int64_t       s1, s2, s3;
    uint3         ne00_fd, ne01_fd, ne02_fd, ne11_fd, ne12_fd;
    int           innerq_is_k;
    const float * kvmean_mu;
};

template <int bits, bool prefill> __host__ __device__ constexpr int tcq_history_words() {
    // 10 3-bit or 16 2-bit decisions per word, one word per frontier key.
    return bits == 3 ? 13 * 512 : 8 * (prefill ? 512 : 1024);
}

#if defined(GGML_USE_HIP)
namespace tcq_wave64 {
#    define rank_as_uint(x) __builtin_bit_cast(uint32_t, x)
#    define rank_abs        __builtin_fabsf
#    define rank_sqrt       __builtin_sqrtf
#    define rank_div(a, b) ((a) / (b))
#    define rank_fma        __builtin_fmaf

static __device__ __attribute__((target("wavefrontsize64"), always_inline, convergent)) void rank_sync() {
    // Exact HIP __syncthreads body, targeted to the calling kernel's wave size.
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
}

template <bool wide = false>
static __device__ __attribute__((target("wavefrontsize64"), always_inline)) int rank_cost_index(int s) {
    return s ^ (wide ? ((s >> 5) & 7) << 2 : (s >> 5) & 31);
}

// A per-function wave64 target must not inherit wave32 helper lane IDs.
// Preserve the original 32-lane subgroup, explicitly retaining the upper
// half-wave bit in every permutation address.
template <class T>
static __device__ __attribute__((target("wavefrontsize64"), always_inline)) T rank_permute(T value, unsigned lane) {
    if constexpr (sizeof(T) == 4) {
        const uint32_t bits     = __builtin_bit_cast(uint32_t, value);
        const uint32_t shuffled = __builtin_amdgcn_ds_bpermute(lane * 4, bits);
        return __builtin_bit_cast(T, shuffled);
    } else {
        static_assert(sizeof(T) == 8);
        const uint64_t bits = __builtin_bit_cast(uint64_t, value);
        const uint32_t lo   = __builtin_amdgcn_ds_bpermute(lane * 4, uint32_t(bits));
        const uint32_t hi   = __builtin_amdgcn_ds_bpermute(lane * 4, uint32_t(bits >> 32));
        return __builtin_bit_cast(T, (uint64_t(hi) << 32) | lo);
    }
}

template <class T>
static __device__ __attribute__((target("wavefrontsize64"), always_inline)) T rank_xor32(T value, unsigned offset) {
    return rank_permute(value, (__builtin_amdgcn_workitem_id_x() & 63) ^ offset);
}

template <class T>
static __device__ __attribute__((target("wavefrontsize64"), always_inline)) T rank_down32(T value, unsigned offset) {
    const unsigned lane = __builtin_amdgcn_workitem_id_x() & 63;
    return rank_permute(value, (lane & 31) + offset < 32 ? lane + offset : lane);
}

// Private wave64 equivalents of the small helpers that otherwise inherit the
// translation unit's wave32 target. No other SET_ROWS kernel changes wave size.
static __device__ __attribute__((target("wavefrontsize64"), always_inline)) uint2 rank_divmod(uint32_t n, uint3 fd) {
    const uint32_t hi = uint32_t((uint64_t(n) * fd.x) >> 32);
    const uint32_t q  = (hi + n) >> fd.y;
    uint2          result;
    result.x = q;
    result.y = n - q * fd.z;
    return result;
}

static __device__ __attribute__((target("wavefrontsize64"), always_inline)) void rank_extract(const float * x) {
    if (!d_extract_buf_ptr || !d_extract_pos_ptr) {
        return;
    }
    if (d_extract_stride_val > 1 && d_extract_seen_ptr) {
        if (atomicAdd(d_extract_seen_ptr, 1) % d_extract_stride_val != 0) {
            return;
        }
    }
    const int base = atomicAdd(d_extract_pos_ptr, 128);
    if (base + 128 <= d_extract_max_val) {
        for (int j = 0; j < 128; ++j) {
            d_extract_buf_ptr[base + j] = x[j];
        }
        if (d_extract_tag_ptr) {
            d_extract_tag_ptr[base / 128] = -1;
        }
    }
}

#    define TCQ_WAVE64
#    include "tcq-rank12-kernel.cuh"
#    undef TCQ_WAVE64
#    undef rank_as_uint
#    undef rank_abs
#    undef rank_sqrt
#    undef rank_div
#    undef rank_fma
}  // namespace tcq_wave64
#endif

namespace tcq_native {
static __device__ __forceinline__ uint32_t rank_as_uint(float x) {
    return __float_as_uint(x);
}

static __device__ __forceinline__ float rank_abs(float x) {
    return fabsf(x);
}

// Keep packet scales reproducible under CUDA --use_fast_math.
static __device__ __forceinline__ float rank_sqrt(float x) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    return sqrtf(x);
#else
    return __fsqrt_rn(x);
#endif
}

static __device__ __forceinline__ float rank_div(float a, float b) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    return a / b;
#else
    return __fdiv_rn(a, b);
#endif
}

static __device__ __forceinline__ float rank_fma(float a, float b, float c) {
    return fmaf(a, b, c);
}

static __device__ __forceinline__ void rank_sync() {
    __syncthreads();
}

template <bool wide = false>
static __device__ __forceinline__ int rank_cost_index(int s) {
    return s ^ (wide ? ((s >> 5) & 7) << 2 : (s >> 5) & 31);
}

static __device__ __forceinline__ uint2 rank_divmod(uint32_t n, uint3 fd) {
    return fast_div_modulo(n, fd);
}

static __device__ __forceinline__ void rank_extract(const float * x) {
    turbo_extract_append(x);
}

template <typename T> static __device__ __forceinline__ T rank_xor32(T v, int h) {
    return __shfl_xor_sync(0xffffffffu, v, h, 32);
}

template <typename T> static __device__ __forceinline__ T rank_down32(T v, int h) {
    return __shfl_down_sync(0xffffffffu, v, h, 32);
}

#include "tcq-rank12-kernel.cuh"
}  // namespace tcq_native
