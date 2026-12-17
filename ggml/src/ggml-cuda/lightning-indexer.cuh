#include "common.cuh"

struct ggml_cuda_idx_sparse_view {
    const int32_t * live_tile_ids;
    const int32_t * live_tile_cnt;
    int64_t         n_tiles;
    int64_t         m_repeat;
};

void ggml_cuda_lightning_indexer(ggml_backend_cuda_context & ctx, ggml_tensor * dst, bool sparse_bypass = false);
bool ggml_cuda_lightning_indexer_supported(int device, const ggml_tensor * dst);
bool ggml_cuda_lightning_indexer_k_type_supported(ggml_type type);
void ggml_cuda_invalidate_idx_sparse_meta(const ggml_backend_cuda_context & ctx);
void ggml_cuda_release_idx_sparse_meta(const ggml_backend_cuda_context & ctx);
bool ggml_cuda_lookup_idx_sparse_meta(
        const ggml_backend_cuda_context & ctx, const void * score_ptr, int64_t n_pool, int64_t n_batch,
        ggml_cuda_idx_sparse_view & out);
