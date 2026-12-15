#include "common.cuh"

// pooled[d, n] = sum_k softmax_k(gate[d, k, n] + ape[d, k]) * key[d, k, n]
// gate, key: [n_embd, kpool, n] F32 with unit stride in d; ape: [n_embd, kpool] F32.
// Without rows, dst is the contiguous F32 [1, n_embd, n] result. With rows (I64 [n]), dst is a SET_ROWS
// target (F32, F16 or BF16, unit stride in d) and pool n goes to its row rows[n].
void ggml_cuda_op_kpool_pool(ggml_backend_cuda_context & ctx, const ggml_tensor * gate, const ggml_tensor * ape,
        const ggml_tensor * key, ggml_tensor * dst, const ggml_tensor * rows = nullptr);

// Fused QSA indexer k-pool update (Qwen4Exp):
// Scatters [k_raw | 0] into k_cache at k_idxs, then averages kpool raw rows per new pool,
// applies RMSNorm + norm_w + RoPE/IMRoPE, and scatters pooled keys into k_cache + idx_dim at new_pool_rep.
void ggml_cuda_op_qsa_kpool_update(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * k_raw,
        const ggml_tensor * k_idxs,
        ggml_tensor * k_cache,
        const ggml_tensor * new_pool_idxs,
        const ggml_tensor * new_pool_rep,
        const ggml_tensor * new_pool_pos,
        const ggml_tensor * norm_w,
        const ggml_tensor * rms_node,
        const ggml_tensor * rope_node,
        int kpool);

// Fused QSA selection mask builder (Qwen4Exp):
// Replaces the unfused mask_all/zeros/live/dump/cumsum/set_rows/add chain with a single
// launch that fills dst with -inf and copies kq_mask[cell, t] for every live selected cell.
void ggml_cuda_op_qsa_sel_mask(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * sel_idx,
        const ggml_tensor * score,
        const ggml_tensor * top_k,
        const ggml_tensor * kq_mask,
        ggml_tensor * dst,
        int kpool);
