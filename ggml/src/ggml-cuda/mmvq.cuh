#include "common.cuh"

#define MMVQ_MAX_BATCH_SIZE 8 // Max. batch size for which to use MMVQ kernels.
#define MMVQ_MULTI_MAX        8 // Max. same-type quantized matrices batched in one fused launch.
#define MMVQ_MULTI_MAX_TOKENS 4

bool ggml_cuda_should_use_mmvq(enum ggml_type type, int cc, int64_t ne11);
bool ggml_cuda_mul_mat_id_uses_mmvq(const ggml_tensor * dst, int cc);
// Whether a non-EXL3 MUL_MAT_ID has the layout its direct executors (MMVQ, MMVF, MMQ, MMF) read.
bool ggml_cuda_mul_mat_id_direct_layout(const ggml_tensor * dst);
bool ggml_cuda_q8_0_mmv_post_silu_supported(int cc, int64_t ncols_x);
bool ggml_cuda_mul_mat_vec_q_multi_supported(const ggml_tensor * mm, const ggml_tensor * src1);
void ggml_cuda_mul_mat_vec_q_multi(ggml_backend_cuda_context & ctx, ggml_tensor * const * mms, int n_mats,
        const ggml_tensor * sigmoid = nullptr);

// Fused quantized MUL_MAT (Q4_K/Q5_K/Q6_K/Q8_0, T=1..8) + DSV4_HC_POST inject epilogue.
bool ggml_cuda_mul_mat_vec_q_hc_post(ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1,
        const ggml_tensor * hc_residual, const ggml_tensor * hc_inject, float hc_inject_scale,
        ggml_tensor * dst);

// Fused merged gate_up MUL_MAT_ID (+ optional NVFP4 expert scale) + Inkling-2 SITU activation.
void ggml_cuda_mul_mat_vec_q_situ(ggml_backend_cuda_context & ctx,
        const ggml_tensor * gate_up, const ggml_tensor * src1, const ggml_tensor * ids,
        const ggml_tensor * expert_scale, const float * situ_s, const float * situ_b, ggml_tensor * dst,
        bool force_f32_act = false, bool out_bf16_interleaved = false);

struct ggml_cuda_mmvf_short_conv_epilogue;
struct ggml_cuda_moe_reduce_short_conv_args;

// Fused quantized MoE down_exps + weighted expert combine + static short_conv [+ residual add] for T == 1.
bool ggml_cuda_mmvq_moe_down_reduce_short_conv_supported(ggml_type type);
bool ggml_cuda_mmvq_moe_down_reduce_short_conv(ggml_backend_cuda_context & ctx,
        const ggml_tensor * down_w, const ggml_tensor * down_x, const ggml_tensor * down_ids,
        const ggml_cuda_moe_reduce_short_conv_args & args);

// Fused elementwise multiply (src1 * src1_mul) into q8_1 quantization + quantized GEMV.
void ggml_cuda_mul_mat_vec_q_mul_in(ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * src1_mul, ggml_tensor * dst);

// Fused elementwise multiply (src1 * src1_mul) into q8_1 quantization + Q8_0 INT8 Tensor Core MMA (T=2..16).
bool ggml_cuda_mul_mat_q8_0_mul_in_mma(ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * src1_mul, ggml_tensor * dst);

// Fused elementwise multiply (src1 * src1_mul) -> q8_1 quant -> quantized GEMV
// -> static short_conv(Ts=1, S=1, kw=1) [+ optional residual add]. Returns false if unsupported.
bool ggml_cuda_mul_mat_vec_q_mul_in_sc_supported(ggml_type type);
bool ggml_cuda_mul_mat_vec_q_mul_in_sc(ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * src1_mul,
        const ggml_cuda_mmvf_short_conv_epilogue & sc);

// Shared-quantize cache (q8_cache in common.cuh): ggml_cuda_q8_cacheable says whether a q8_1
// activation of q8_bytes may be cached on the current stream; ggml_cuda_q8_cache_claim keys the
// cache on (src1 tensor, data pointer, src0 type layout, size, ne10_padded, graph epoch).
size_t ggml_cuda_tensor_span_bytes(const ggml_tensor * t);
bool   ggml_cuda_q8_cacheable(const ggml_backend_cuda_context & ctx, size_t q8_bytes);
bool   ggml_cuda_q8_cacheable_read(const ggml_backend_cuda_context & ctx, size_t q8_bytes);
char * ggml_cuda_q8_cache_claim(ggml_backend_cuda_context & ctx, const ggml_tensor * src1, ggml_type type_src0,
                                size_t q8_bytes, int64_t ne10_padded);
char * ggml_cuda_q8_cache_claim_raw(ggml_backend_cuda_context & ctx, const void * data, size_t src_bytes,
                                    ggml_type type_src0, size_t q8_bytes, int64_t ne10_padded);
void   ggml_cuda_q8_cache_reset_fresh_raw();
const void * ggml_cuda_q8_cache_fresh_raw_data();
void   ggml_cuda_q8_cache_invalidate_range(ggml_backend_cuda_context & ctx, const void * data, size_t nbytes,
                                           const void * skip_raw_data = nullptr);

// The portable BF16 router also takes this pointer, always null on HIP/MUSA.
struct moe_group_table {
    int32_t n_groups;
    int32_t expert_id[64];
    int32_t group_off[65];
    int32_t pair_tok[64];
    int32_t pair_slot[64];
};

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// Persistent per-context device-side moe_group_table cache shared between fused router top-k and grouped
// MoE kernels on stream 0 (freed on context destruction after stream drain).
moe_group_table * ggml_cuda_moe_group_table_claim(ggml_backend_cuda_context & ctx, const void * ids_data, size_t ids_bytes, int n_used, int n_tok);
void              ggml_cuda_moe_group_table_invalidate(ggml_backend_cuda_context & ctx, const void * data, size_t nbytes);
uint64_t          ggml_cuda_moe_group_table_claim_gen();
void              ggml_cuda_moe_group_table_release_ctx(const ggml_backend_cuda_context * ctx);
#endif

void ggml_cuda_mul_mat_vec_q_fwht(ggml_backend_cuda_context & ctx,
    const ggml_tensor * input, const ggml_tensor * signs, ggml_tensor * dst);

// Single-token dynamic FP8 projection followed by four-tap recurrent conv.
void ggml_cuda_mul_mat_vec_q_conv(ggml_backend_cuda_context & ctx,
    const ggml_tensor * mm, const ggml_tensor * prefix, const ggml_tensor * conv_weight,
    ggml_tensor * state, ggml_tensor * dst);

#if !defined(GGML_USE_HIP)
nv_bfloat16 * ggml_cuda_prepare_bf16_input(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src,
    size_t count,
    cudaStream_t stream);

const nv_bfloat16 * ggml_cuda_get_cached_bf16_input(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src,
    size_t count);

bool ggml_cuda_humming_finish_residual_rms(
    ggml_backend_cuda_context & ctx,
    const ggml_cuda_mm_fusion_args_host * fusion,
    const nv_bfloat16 * output,
    ggml_tensor * dst,
    int64_t n,
    int64_t m,
    cudaStream_t stream);

bool ggml_cuda_mul_mat_humming_fp8(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0,
    const ggml_tensor * src1,
    const ggml_tensor * ids,
    ggml_tensor * dst,
    const ggml_cuda_mm_fusion_args_host * fusion);

bool ggml_cuda_mul_mat_humming_fp8_block(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0,
    const ggml_tensor * src1,
    ggml_tensor * dst);

void ggml_cuda_dequantize_fp8_block_bf16(
    const ggml_tensor * weight,
    const ggml_tensor * scale,
    nv_bfloat16 * dst,
    cudaStream_t stream);

bool ggml_cuda_mul_mat_humming_fp8_block_fused(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0,
    const ggml_tensor * src1,
    const ggml_tensor * scale,
    ggml_tensor * dst,
    const ggml_cuda_mm_fusion_args_host * fusion);

bool ggml_cuda_mul_mat_humming_fp8_block_swiglu(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * up,
    const ggml_tensor * gate,
    const ggml_tensor * src1,
    ggml_tensor * dst,
    bool retain_bf16_output);

bool ggml_cuda_mul_mat_marlin_q4_a32(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0,
    const ggml_tensor * src1,
    const ggml_tensor * ids,
    ggml_tensor * dst,
    const ggml_cuda_mm_fusion_args_host * fusion = nullptr);

// Contract checks shared by the executors and the pre-capture canonicalization
// pass (ggml-cuda.cu); they do not consult the repacked state.
bool ggml_cuda_marlin_q4_a32_accepts_mul_mat(
    const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
    const ggml_tensor * dst, int cc);
bool ggml_cuda_marlin_q8_g128_accepts_mul_mat(
    const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
    const ggml_tensor * dst, int cc);

bool ggml_cuda_mul_mat_marlin_q8_g128(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0,
    const ggml_tensor * src1,
    const ggml_tensor * ids,
    ggml_tensor * dst,
    const ggml_cuda_mm_fusion_args_host * fusion = nullptr);

#endif

// Returns the maximum batch size for which MMVQ should be used for MUL_MAT_ID,
// based on the quantization type and GPU architecture (compute capability).
int get_mmvq_mmid_max_batch(ggml_type type, int cc);

#ifdef GGML_CUDA_Q8_MMV_TEST_INSTRUMENTATION
void ggml_cuda_q8_0_mmv_test_stats_reset();
void ggml_cuda_q8_0_mmv_test_stats_get(uint64_t * baseline, uint64_t * nwarps_2);
int  ggml_cuda_q8_0_mmv_test_compute_capability();
#endif

#ifdef GGML_CUDA_Q8_POST_SILU_TEST_INSTRUMENTATION
void ggml_cuda_q8_post_silu_test_kernel_stats_reset();
void ggml_cuda_q8_post_silu_test_kernel_stats_get(uint64_t * tuned_post_dispatches);
int  ggml_cuda_q8_post_silu_test_compute_capability();
#endif

void ggml_cuda_mul_mat_vec_q(ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
    const ggml_cuda_mm_fusion_args_host * fusion = nullptr,
    float post_scale = 1.0f, bool post_silu = false,
    const ggml_tensor * fp8_marker = nullptr);

void ggml_cuda_op_mul_mat_vec_q(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream);

// Runs one batched matvec over slot-pool experts selected by device-side IDs.
// Output row c is W[ids[c]] times activation row act_ids[c].
// slot_stride_bytes is the original tensor nb[2], and act_q8 uses the padded q8_1 layout from quantize_row_q8_1_cuda.
// force_dedicated selects the MoE kernel even when modulo routing needs no explicit activation map.
enum class ggml_cuda_moe_cache_mmv_path {
    generic,
    dedicated,
};

ggml_cuda_moe_cache_mmv_path ggml_cuda_moe_cache_mmv(
    const void * pool, ggml_type type0, const char * act_q8,
    const int32_t * ids_dev, const int32_t * act_ids_dev,
    float * dst_dev, int64_t n_in, int64_t n_out, int64_t n_slots,
    int64_t slot_stride_bytes, int64_t n_hits, int64_t act_rows,
    bool force_dedicated, cudaStream_t stream);

// Runs up * GLU(gate) for rows whose two independently cached experts are resident.
void ggml_cuda_moe_cache_mmv_fused(
    const void * up_pool, const void * gate_pool, ggml_type type0,
    const char * act_q8, const int32_t * up_ids_dev,
    const int32_t * gate_ids_dev, const int32_t * act_ids_dev,
    float * dst_dev, int64_t n_in, int64_t n_out,
    int64_t slot_stride_bytes, int64_t n_hits, int64_t act_rows,
    float up_min, float up_max, float gate_min, float gate_max,
    cudaStream_t stream);

bool ggml_cuda_op_shexp_gate_scale_t1(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * shgate_w,
    const ggml_tensor * shgate_x,
    ggml_tensor * shexp_out);

bool ggml_cuda_op_shexp_down_q8_0_gated_t1(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * down_w,
    const ggml_tensor * glu,
    const ggml_tensor * shgate_w,
    const ggml_tensor * shgate_x,
    ggml_tensor * shexp_out);

#ifdef GGML_CUDA_MOE_CACHE_FLAT_HITS_TEST_INSTRUMENTATION
void ggml_cuda_moe_cache_flat_hits_test_stats_reset();
void ggml_cuda_moe_cache_flat_hits_test_stats_get(uint64_t * factor_1, uint64_t * factor_2);
#endif
