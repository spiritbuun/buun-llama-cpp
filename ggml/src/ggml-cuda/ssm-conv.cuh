#include "common.cuh"

void ggml_cuda_op_ssm_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * bias_add_node = nullptr, ggml_tensor * silu_dst = nullptr);
static constexpr int GGML_CUDA_CONV_STATE_MAX_SLOTS = 16;

struct ggml_cuda_conv_state_slot {
    float * data;
    int64_t seq_stride;
    int     tail_offset;
};

struct ggml_cuda_conv_state_slots {
    int                       n_slots;
    ggml_cuda_conv_state_slot slots[GGML_CUDA_CONV_STATE_MAX_SLOTS];
};

// Writes CONCAT(prefix, body) and the new saved prefix (plus any speculative rollback
// state slots); at decode width it can also evaluate the following SSM_CONV + SiLU
// (conv_weight/silu non-null), and elide the CONCAT write when elide_dst is true.
// When prefix_rows is non-null, reads prefix directly from prefix_base[prefix_rows[seq] * prefix_row_stride]
// (bypassing the preceding GET_ROWS gather).
// Prefill DConv4 fusion additionally requires that CONCAT and its tail VIEW
// have no observers beyond this state copy and conv; CONCAT is then elided.
void ggml_cuda_op_conv_state_concat(ggml_backend_cuda_context & ctx, const ggml_tensor * prefix, const ggml_tensor * body,
        ggml_tensor * dst, ggml_tensor * state, const ggml_tensor * conv_weight = nullptr, ggml_tensor * silu = nullptr,
        const ggml_cuda_conv_state_slots * extra_slots = nullptr, bool elide_dst = false,
        const float * prefix_base = nullptr, const int32_t * prefix_rows = nullptr, int64_t prefix_row_stride = 0);
void ggml_cuda_op_ssm_conv_tree(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
