#include "common.cuh"

void ggml_cuda_flash_attn_ext(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// Closed gather fusion: selected order and dense stream-K partition stay fixed.
// live_bias (F32, one per id, 0 or -inf) drops dead slots; it may be null.
bool ggml_cuda_flash_attn_ext_ordered(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * keys, const ggml_tensor * values,
        const ggml_tensor * ids, const ggml_tensor * mask_cells, const ggml_tensor * live_bias);

bool ggml_cuda_flash_attn_ext_supported(int device, const ggml_tensor * dst);

size_t ggml_cuda_flash_attn_ext_get_alloc_size(int device, const ggml_tensor * dst);

// True when the bounded f16 prefill plan (GGML_CUDA_PREFILL_KV_MIB) applies to this op: the op runs
// a per-head-group loop with scratch, so a CUDA graph holding it must run eagerly.
bool ggml_cuda_flash_attn_ext_bounded_prefill_applies(int device, const ggml_tensor * dst);

// Release one backend context's persistent Q/K/V attention scratch. The backend destructor drains
// its streams before calling this, so VMM mappings and cudaMalloc buffers are no longer in flight.
void ggml_cuda_fattn_scratch_free(ggml_backend_cuda_context & ctx);

// Grow the lazily allocated Q-rotation scratch to fit every turbo-K attention node of cgraph.
void ggml_cuda_fattn_scratch_reserve(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph);

// a5: GGML_A5_FA_SPARSE (default 1 on Ampere+), QSA prefill takes the packed 2-stage sparse gather
bool ggml_cuda_a5_fa_sparse();
int ggml_cuda_a5_fa_sparse_mode();
int ggml_cuda_a5_fa_group(int64_t n_kv);
bool ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(const int cc, const ggml_tensor * dst, const int ncols1, const int ncols2);

// Fused short-context T=1 FlashAttention (D=128, F16 KV) + RESHAPE + MUL(gate) -> direct Q8_1 cache write.
bool ggml_cuda_flash_attn_ext_t1_d128_f16_gate_q8(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * fa,
        ggml_tensor * mul_dst,
        const ggml_tensor * gate);
