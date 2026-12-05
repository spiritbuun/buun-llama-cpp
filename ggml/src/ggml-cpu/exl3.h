#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#ifdef __cplusplus
extern "C" {
#endif

struct ggml_compute_params;
bool ggml_cpu_exl3_supports(const struct ggml_tensor * dst);
size_t ggml_cpu_exl3_work_size(const struct ggml_tensor * dst, int threads);
void ggml_cpu_exl3_compute(const struct ggml_compute_params * params, struct ggml_tensor * dst);

// int8-activation kernel for cb 2 matrices of up to 4 bits (AVX-512 VNNI + VBMI),
// the accuracy class of the GPU int8 GEMV. One activation row at a time:
//   prepare: x * suh -> Hadamard -> int8; returns the GEMV rows used (1, or 2
//            for a row carried in 15 bits). work holds k floats, splat 2*k,
//            q and sum two entries.
//   dot:     integer sums for output block `block` (128 outputs) over k tiles
//            [kt0, kt1); raw holds rows*128 entries. Slices of k add up.
//   finish:  raw sums -> the block's 128 outputs; svh points at the block.
// supports: whether a matrix of the type with rows k wide fits the kernel.
GGML_BACKEND_API bool ggml_cpu_exl3_int8_supports(enum ggml_type type, int64_t k);
GGML_BACKEND_API int ggml_cpu_exl3_int8_prepare(const float * x, const ggml_fp16_t * suh, int64_t k,
        float * work, int32_t * splat, float * q, int32_t * sum);
GGML_BACKEND_API void ggml_cpu_exl3_int8_dot(enum ggml_type type, const void * w, int64_t k, int rows,
        const int32_t * splat, int64_t block, int64_t kt0, int64_t kt1, int32_t * raw);
// dot over nx (1..4) separately prepared activation rows, each weight decoded once for all of them
GGML_BACKEND_API void ggml_cpu_exl3_int8_dot_rows(enum ggml_type type, const void * w, int64_t k, int nx,
        const int32_t * const * xs, int64_t block, int64_t kt0, int64_t kt1, int32_t * raw);
GGML_BACKEND_API void ggml_cpu_exl3_int8_finish(const int32_t * raw, int rows, const float * q,
        const int32_t * sum, const ggml_fp16_t * svh, float * out);

#ifdef __cplusplus
}
#endif
