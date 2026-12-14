#pragma once

#include "common.cuh"
#include "mmq.cuh"

#include <cstdint>

#define CUDA_QUANTIZE_BLOCK_SIZE     256
#define CUDA_QUANTIZE_BLOCK_SIZE_MMQ 128

static_assert(MATRIX_ROW_PADDING %    CUDA_QUANTIZE_BLOCK_SIZE      == 0, "Risk of out-of-bounds access.");
static_assert(MATRIX_ROW_PADDING % (4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ) == 0, "Risk of out-of-bounds access.");

typedef void (*quantize_cuda_t)(
        const float * x, const int32_t * ids, void * vy,
        ggml_type type_src0, int64_t ne00, int64_t s01, int64_t s02, int64_t s03,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3, cudaStream_t stream);

void quantize_row_q8_1_cuda(
        const float * x, const int32_t * ids, void * vy,
        ggml_type type_src0, int64_t ne00, int64_t s01, int64_t s02, int64_t s03,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3, cudaStream_t stream);

void quantize_row_q8_1_mul_cuda(
        const float * x, const float * x_mul, void * vy,
        ggml_type type_src0, int64_t ne00, int64_t s01, int64_t s02, int64_t s03,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3, cudaStream_t stream);

constexpr int CUDA_QUANTIZE_Q8_1_MULTI_MAX = 8;

struct quantize_q8_1_multi_args {
    const float * x[CUDA_QUANTIZE_Q8_1_MULTI_MAX];
    void        * vy[CUDA_QUANTIZE_Q8_1_MULTI_MAX];
    int64_t       s01[CUDA_QUANTIZE_Q8_1_MULTI_MAX];
    int           n_vecs;
};

// Batch up to CUDA_QUANTIZE_Q8_1_MULTI_MAX independent unswizzled Q8_1 quantizations (ne2 == ne3 == 1) in 1 PDL launch.
void quantize_row_q8_1_multi_cuda(
        const quantize_q8_1_multi_args & args,
        int64_t ne00, int64_t ne0, int64_t ne1, cudaStream_t stream);

#if !defined(GGML_USE_HIP)
// Preserve dynamic E4M3 rounding before Q8_1 packing, without an F32 intermediate.
void quantize_row_fp8_q8_1_cuda(
        const float * x, const int32_t * marker, void * vy,
        int64_t width, int64_t padded_width, int64_t rows, cudaStream_t stream);
#endif

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
void quantize_mmq_swiglu_q8_1_cuda(const ggml_tensor * glu, void * vy, mmq_q8_1_ds_layout layout, cudaStream_t stream);
#endif

void quantize_mmq_q8_1_cuda(
        const float * x, const int32_t * ids, void * vy,
        ggml_type type_src0, int64_t ne00, int64_t s01, int64_t s02, int64_t s03,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3, cudaStream_t stream);

void quantize_mmq_q8_1_quantized_sum_cuda(
        const float * x, const int32_t * ids, void * vy,
        ggml_type type_src0, int64_t ne00, int64_t s01, int64_t s02, int64_t s03,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3, cudaStream_t stream);

void quantize_mmq_fp4_cuda(const float *   x,
                             const int32_t * ids,
                             void *          vy,
                             float *         scale,
                             ggml_type       type_src0,
                             bool            use_aligned_float8,
                             int64_t         ne00,
                             int64_t         s01,
                             int64_t         s02,
                             int64_t         s03,
                             int64_t         ne0,
                             int64_t         ne1,
                             int64_t         ne2,
                             int64_t         ne3,
                             cudaStream_t    stream);

// quantize each token once and scatter the block to its compact rows (via the inverse map)
void quantize_scatter_mmq_fp4_cuda(const float *   x,
                                   const int32_t * ids_src1_inv,
                                   void *          vy,
                                   float *         scale,
                                   ggml_type       type_src0,
                                   bool            use_aligned_float8,
                                   int64_t         ne00,
                                   int64_t         stride_token,
                                   int64_t         ne0,
                                   int64_t         n_tokens,
                                   int64_t         nrows_dst,
                                   int             n_expert_used,
                                   cudaStream_t    stream,
                                   bool            emit_pdl_lc = false);

void quantize_scatter_mmq_q8_1_cuda(const float *   x,
                                    const int32_t * ids_src1_inv,
                                    void *          vy,
                                    ggml_type       type_src0,
                                    int64_t         ne00,
                                    int64_t         stride_token,
                                    int64_t         ne0,
                                    int64_t         n_tokens,
                                    int64_t         nrows_dst,
                                    int             n_expert_used,
                                    cudaStream_t    stream);

struct ggml_cuda_situ_quant_args {
    const float * gate;
    const float * up;
    const float * row_scale; // nullable
    int64_t       g_s1;      // row stride in floats (flat 2D: s2 == ne1 * s1)
    int64_t       u_s1;
    float         s[4];
    float         b[4];
};

// Fused (scaled) SITU activation + NVFP4 MMQ activation quantization (reads gate/up once, avoids F32 intermediate).
void situ_quantize_mmq_nvfp4_cuda(
        const ggml_cuda_situ_quant_args & situ,
        const int32_t * ids,
        void *          vy,
        float *         scale,
        int64_t         ne00,
        int64_t         ne0,
        int64_t         ne1,
        cudaStream_t    stream);

// Fused SITU + NVFP4 MMQ activation quantization reading sequential compact BF16 [2*ne00, ne1] from L2.
// Optionally zeros a scalar work_counter and a float buffer in-kernel to avoid cudaMemsetAsync barriers.
void situ_quantize_mmq_nvfp4_bf16_cuda(
        const nv_bfloat16 * compact_gu,
        const float         s[4],
        const float         b[4],
        void *              vy,
        float *             scale,
        int64_t             ne00,
        int64_t             ne0,
        int64_t             ne1,
        cudaStream_t        stream,
        unsigned int *      work_counter = nullptr,
        float *             zero_buf = nullptr,
        int64_t             zero_count = 0,
        bool                emit_pdl_lc = false);

// Fused SwiGLU + NVFP4 MMQ activation quantization reading sequential compact BF16
// gate [ne00, ne1] and up [ne00, ne1] from L2. Optionally resets a scalar work_counter
// and zeroes a float buffer in-kernel to avoid cudaMemsetAsync barriers.
void swiglu_quantize_mmq_nvfp4_bf16_cuda(
        const nv_bfloat16 * compact_gate,
        const nv_bfloat16 * compact_up,
        void *              vy,
        float *             scale,
        int64_t             ne00,
        int64_t             ne0,
        int64_t             ne1,
        cudaStream_t        stream,
        unsigned int *      work_counter = nullptr,
        float *             zero_buf = nullptr,
        int64_t             zero_count = 0,
        bool                emit_pdl_lc = false,
        const int32_t *     n_valid_rows_ptr = nullptr);

struct ggml_cuda_nvfp4_moe_gu_args {
    const ggml_tensor * gate_up_node;
    const ggml_tensor * gate_up_w;
    const ggml_tensor * x_in;
    const ggml_tensor * ids;
    const float       * gu_scale_table; // nullable
    float               s[4];
    float               b[4];
};

struct ggml_cuda_nvfp4_swiglu_moe_args {
    const ggml_tensor * gate_node;
    const ggml_tensor * gate_w;
    const ggml_tensor * up_node;
    const ggml_tensor * up_w;
    const ggml_tensor * x_in;
    const ggml_tensor * ids;
    const float       * gate_scale_table; // nullable
    const float       * up_scale_table;   // nullable
};
