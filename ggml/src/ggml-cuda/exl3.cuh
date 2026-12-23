#pragma once

#include "common.cuh"
#include "mmvf.cuh"

// EXL3 (exllamav3) trellis-coded weights.  See docs/development/exl3-format-plan.md.
// Tensor: [k, n] with type GGML_TYPE_EXL3_{K}; data = 16x16 tiles in n-tile-major order
// [n/16][k/16][32*K bytes].  MUL_MAT sources: src[2] = svh (F16 [n]), src[3] = suh (F16 [k]).

static inline bool ggml_cuda_is_exl3(ggml_type type) {
    return ggml_type_is_exl3(type);
}

static inline bool ggml_cuda_is_exl3_mixed(ggml_type type) {
    return ggml_type_is_exl3_mixed(type);
}

static inline int ggml_cuda_exl3_half_bits(ggml_type type) {
    return ggml_exl3_half_bits(type);
}

static inline int ggml_cuda_exl3_bits(ggml_type type) {
    return ggml_exl3_bits(type);
}

// 2 = mul1, 1 = mcg, 0 = 3inst
static inline int ggml_cuda_exl3_codebook(ggml_type type) {
    return ggml_exl3_codebook(type);
}

bool ggml_cuda_exl3_supports_mul_mat(const ggml_tensor * dst);
// Also admits a batched MUL_MAT: w [k, n, planes] against src1/dst planes, svh [n, planes], suh [k, planes].
bool ggml_cuda_exl3_supports_mul_mat_batched(const ggml_tensor * dst);
// Validates EXL3 MUL_MAT_ID weights, activations, routing IDs, and F16 svh/suh scale banks.
// When allow_bare_probe is true, admits a loader support probe with both svh == nullptr && suh == nullptr.
bool ggml_cuda_exl3_supports_mul_mat_id(const ggml_tensor * dst, bool allow_bare_probe = false);
// Pre-allocate and zero persistent EXL3 int8 counters outside graph capture for any EXL3 graph.
void ggml_cuda_exl3_prepare_capture(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph);
// Production INT8 activation row cutoff for the given device and EXL3 bit-width (0 if INT8 disabled).
int  ggml_cuda_exl3_int8_max_m(int device, int bits);

// Only admit the measured Turing image: older PTX may have no tiled GEMM body.
static inline bool ggml_cuda_exl3_turing_gemm_supported(int cc, int compiled_cc, int m, int n, int k) {
    return cc == GGML_CUDA_CC_TURING && compiled_cc == GGML_CUDA_CC_TURING &&
        m >= 9 && (m <= 32 || (m <= 128 && int64_t(n) >= 2 * int64_t(k)));
}

void ggml_cuda_mul_mat_exl3(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

// dst = MUL_MAT(exl3, glu) with glu a SWIGLU_CLAMP of separate gate/up rows, computed inside the
// down projection's input load. With sum, writes residual + dst there instead of dst (sum may
// alias residual). False (nothing launched) outside its single-token int8 shapes.
bool ggml_cuda_mul_mat_exl3_glu(ggml_backend_cuda_context & ctx, const ggml_tensor * glu, ggml_tensor * dst,
        const ggml_tensor * residual = nullptr, ggml_tensor * sum = nullptr);

// dst = MUL_MAT(exl3, a * b) for single-token int8 decode, fusing elementwise MUL into input load,
// and optionally fusing a trailing T==1 static short_conv (+ residual add) epilogue when sc != nullptr.
bool ggml_cuda_mul_mat_exl3_mul_in(ggml_backend_cuda_context & ctx,
        const ggml_tensor * a, const ggml_tensor * b, ggml_tensor * dst,
        const ggml_cuda_mmvf_short_conv_epilogue * sc = nullptr);

// Pair independent dense projections sharing an input, preserving both outputs.
// Caller validates graph dependencies and memory ranges; false retains ordinary execution.
bool ggml_cuda_exl3_bundle(ggml_backend_cuda_context & ctx, ggml_tensor * a, ggml_tensor * b);

// Parameters for fusing a trailing NemoChonk 3-stream hyper-connection write + 1 or 2 read+RMS
// directly into a single-token EXL3 narrow128 GEMV epilogue (and optional ADD of 2 projections in mix56).
struct ggml_cuda_exl3_nc_hc3_params {
    const ggml_tensor * mix         = nullptr;
    const ggml_tensor * w_write     = nullptr;
    const ggml_tensor * streams_in  = nullptr;
    ggml_tensor       * streams_out = nullptr; // nullptr if streams dead after read
    const ggml_tensor * r_w         = nullptr;
    const ggml_tensor * norm_w      = nullptr;
    ggml_tensor       * read_dst    = nullptr;
    const ggml_tensor * r_w2        = nullptr; // nullptr if single read
    const ggml_tensor * norm_w2     = nullptr;
    ggml_tensor       * read_dst2   = nullptr;
    float               eps         = 0.0f;
    float               eps2        = 0.0f;
    bool                add_two     = false;
};

// Batch up to EXL3_MULTI_MAX (6) single-token dense EXL3 projections (allowing distinct src[1]
// inputs, mixed K=5/6 bit widths, heterogeneous K on the mix56 path, optional per-slot relu_clamp^2
// input activation via in_override/relu_clamp, optional trailing sigmoid on the last projection,
// and optional fused NemoChonk HC3 write+read+RMS epilogue on the mix56 path).
constexpr int GGML_CUDA_EXL3_MULTI_MAX = 6;
bool ggml_cuda_exl3_multi(ggml_backend_cuda_context & ctx, ggml_tensor * const * mms, int n_mats,
        ggml_tensor * sigmoid_dst = nullptr,
        const ggml_tensor * const * in_override = nullptr,
        const float * relu_clamp = nullptr,
        const ggml_cuda_exl3_nc_hc3_params * hc3 = nullptr);

// Fuse single-token EXL3 K=4/5/6 MUL_MAT with a trailing NemoChonk 3-stream HC3 write + 1/2 read+RMS.
bool ggml_cuda_exl3_mul_mat_nc_hc3(ggml_backend_cuda_context & ctx, const ggml_tensor * mm,
        const ggml_cuda_exl3_nc_hc3_params & hc3);

// Fuse single-token EXL3 K=5/6 MUL_MAT with a trailing identity-comb DSV4_HC_POST (4-stream residual update).
// Supports in-place hc_dst == hc_res. Returns false (nothing launched) when unsupported.
bool ggml_cuda_exl3_mul_mat_hc_post(ggml_backend_cuda_context & ctx, const ggml_tensor * mm,
        const ggml_tensor * hc_res, const ggml_tensor * hc_inj, float hc_inj_scale, ggml_tensor * hc_dst);

// MUL_MAT_ID with EXL3 experts: grouped kernel (no host sync) for decode shapes; src[3] = svh
// [n, n_expert], src[4] = suh [k, n_expert].
bool ggml_cuda_exl3_mul_mat_id_fast(const ggml_tensor * dst);
void ggml_cuda_mul_mat_id_exl3(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_exl3_mul_mat_id_window(const ggml_tensor * dst);

// Grouped tensor-core prefill for sorted EXL3 MUL_MAT_ID (replaces per-expert reconstruct+cuBLAS/gemv loop).
// Returns false (nothing launched) if unsupported; caller falls back to per-expert loop.
bool ggml_cuda_mul_mat_id_exl3_prefill(ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * dst,
    const float * src1_sorted, float * dst_sorted,
    const int32_t * tokens_per_expert, int64_t n_experts, int64_t ne_active_rows);

// Non-persistent fused EXL3 4-bit MoE gate + up + Inkling-2 SITU for T == 1 decode.
bool ggml_cuda_exl3_moe_gate_up_situ(ggml_backend_cuda_context & ctx,
    const ggml_tensor * gate_mm, const ggml_tensor * up_mm,
    const float situ_s[4], const float situ_b[4], ggml_tensor * dst);

// Non-persistent 2-stage fused EXL3 4-bit down_exps + weighted expert combine + static short_conv (+ residual).
bool ggml_cuda_exl3_moe_down_reduce_short_conv(ggml_backend_cuda_context & ctx,
    const ggml_tensor * down_mm, const ggml_cuda_moe_reduce_short_conv_args & args);

// Whole decode-sized mul1 MoE layer in one launch: up/gate MUL_MAT_ID -> swiglu (clamped when limit > 0)
// -> down MUL_MAT_ID -> router-weighted expert sum into dst [k, n_tokens]. sh_up/sh_gate/sh_down (all or
// none): a dense shared expert MUL_MAT FFN on the same rows with the same swiglu, added to dst. dst_aliases_src:
// dst overlaps a source, so the result goes through scratch. False (nothing launched) when the shape, routing
// or arch is unsupported.
bool ggml_cuda_exl3_moe_fused(ggml_backend_cuda_context & ctx, const ggml_tensor * up, const ggml_tensor * gate,
    const ggml_tensor * down, float limit, const ggml_tensor * weights, const ggml_tensor * sh_up,
    const ggml_tensor * sh_gate, const ggml_tensor * sh_down, ggml_tensor * dst, bool dst_aliases_src,
    const ggml_tensor * sh_gate_w = nullptr, bool sh_gate_round_x_bf16 = false,
    const ggml_tensor * hc_res = nullptr, const ggml_tensor * hc_inj = nullptr, float hc_inj_scale = 0.0f);

// Non-gated T == 1 mul1 EXL3/EXL3_MIX MoE layer in 2 launches: up MUL_MAT_ID -> [tanh clamp] -> relu -> sqr
// -> down MUL_MAT_ID -> router-weighted expert sum [-> RMSNorm * routed_norm_w] into dst [k, 1].
bool ggml_cuda_exl3_moe_fused_relu_sqr(ggml_backend_cuda_context & ctx, const ggml_tensor * up,
    const ggml_tensor * down, float limit, const ggml_tensor * weights, ggml_tensor * dst, bool dst_aliases_src,
    const ggml_tensor * routed_norm_w = nullptr, float routed_norm_eps = 0.0f);

// CPU MoE-cache bridge: dot products of packed weights and pre-transformed
// F16-rounded F32 activations. The caller owns both Hadamard transforms.
void ggml_cuda_exl3_cache_mmv(const void * weights, ggml_type type,
    const float * activations, const int32_t * slots, const int32_t * activation_ids,
    float * output, int k, int n, size_t expert_bytes, int rows, int activation_rows,
    cudaStream_t stream);

// Dequantize the whole tensor to F16 rows W[n][k] (row n contiguous over k); rows [n0, n1).
void ggml_cuda_exl3_reconstruct_rows(const ggml_tensor * src0, int64_t n0, int64_t n1, half * dst, cudaStream_t stream);

// Extract & un-Hadamard selected rows of an EXL3 weight tensor [k, n] (with svh [n] and suh [k])
// directly into a compact GGML_TYPE_Q8_0 or GGML_TYPE_Q4_0 device buffer (used by MTP draft vocab).
extern "C" bool ggml_cuda_exl3_extract_rows_v2(
    const void    * src_exl3,
    int             src_type,
    const void    * svh,
    const void    * suh,
    int64_t         k,
    int64_t         n,
    const int32_t * h_src_rows,
    const int32_t * h_dst_rows,
    int64_t         n_upd,
    void          * dst,
    int             dst_type,
    int64_t         dst_rows);
