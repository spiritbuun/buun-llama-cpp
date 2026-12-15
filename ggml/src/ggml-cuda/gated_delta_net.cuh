#include "common.cuh"
#include "ggml.h"
#include <memory>

// fused-kernel recurrent-state output; strides in elements (per-seq stride is always D, set in-kernel)
struct ggml_cuda_gated_delta_net_fused_cache {
    float * data;        // rollback slot 0
    int64_t slot_stride; // between rollback slots (0 when K==1)
    size_t  data_span_bytes = 0;
    ggml_backend_buffer_t data_buffer  = nullptr; // owning buffer of `data`
    const float * input_state = nullptr;
    const int32_t * input_rows = nullptr;
    size_t  input_span_bytes = 0;
    size_t  input_rows_nbytes = 0;
    ggml_backend_buffer_t input_buffer = nullptr; // owning buffer of `input_state`

    // Optional FLA-only output epilogue. When populated, the imported BF16
    // attention result is normalized directly into rms_output instead of
    // first being expanded into the GDN node's temporary F32 output. When
    // rms_gate is set, its SiLU gate and final multiply are folded in too.
    const float * rms_weight = nullptr;
    const float * rms_gate   = nullptr;
    bool          rms_gate_bf16 = false;
    bool          rms_gate_sigmoid = false;
    float *       rms_output = nullptr;
    bool          rms_output_bf16 = false;
    bool          rms_output_int8 = false;
    float *       rms_output_scale = nullptr;
    float         rms_eps    = 0.0f;
};

void ggml_cuda_op_gated_delta_net(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
// GGML_CUDA_GDN_CHUNK: this GATED_DELTA_NET runs the fused chunked kernel (reads its state rows in place safely)
bool ggml_cuda_gdn_chunk_applies(const ggml_tensor * gdn);
bool ggml_cuda_gdn_chunk_rms_fold();
bool ggml_cuda_gdn_dec1_rms_applies(int cc, bool kda, int K, int64_t S_v, int64_t H, int64_t n_tokens, int64_t n_seqs);
void ggml_cuda_op_gated_delta_net_tree(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// same op, but writes the snapshot(s) into the cache instead of dst (see ggml_cuda_try_gdn_cache_fusion)
void ggml_cuda_op_gated_delta_net_fused_cache(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
                                              ggml_cuda_gated_delta_net_fused_cache cache);

// Deferred GDN rollback-snapshot fold hooks (sm_86 speculative verify):
// materialize_ptr / invalidate_ptr are stream-ordered and zero-cost when inactive.
size_t ggml_cuda_gdn_deferred_tensor_span_bytes(const ggml_tensor * t);
void ggml_cuda_gdn_deferred_materialize_ptr(int device, const void * ptr, size_t nbytes, cudaStream_t stream, bool sync);
void ggml_cuda_gdn_deferred_materialize_ptr_2d(int device, const void * ptr, size_t size, size_t n_copies, size_t stride_tensor, cudaStream_t stream, bool sync);
void ggml_cuda_gdn_deferred_materialize_node(int device, const ggml_tensor * node, cudaStream_t stream);
bool ggml_cuda_gdn_deferred_node_overlaps_any(int device, const ggml_tensor * node);
void ggml_cuda_gdn_deferred_invalidate_ptr(int device, const void * ptr, size_t nbytes, cudaStream_t stream, bool sync);
void ggml_cuda_gdn_deferred_free_buffer(int device, ggml_backend_buffer_t buffer, const void * ptr, size_t nbytes, bool owned);
uint64_t ggml_cuda_gdn_deferred_epoch(int device);
bool ggml_cuda_gdn_deferred_graph_blocks_concurrent_events(int device, const ggml_cgraph * cgraph, bool is_capture);

// Dedicated per-physical-device topology rwlock serializing GDN deferred first-registration and
// buffer retirement against graph epoch validation through submission across all CUDA versions.
struct ggml_cuda_gdn_deferred_topology_lease {
    uint32_t rd_mask = 0;
    ggml_cuda_gdn_deferred_topology_lease() = default;
    ggml_cuda_gdn_deferred_topology_lease(const ggml_cuda_gdn_deferred_topology_lease &) = delete;
    ggml_cuda_gdn_deferred_topology_lease & operator=(const ggml_cuda_gdn_deferred_topology_lease &) = delete;
    void lock_shared(int device);
    void lock_shared_mask(uint32_t phys_mask);
    void unlock();
    ~ggml_cuda_gdn_deferred_topology_lease();
};
void ggml_cuda_gdn_deferred_topology_lock_shared_mask(uint32_t phys_mask);
void ggml_cuda_gdn_deferred_topology_unlock_shared_mask(uint32_t phys_mask);

// Capture-time tracking of exact deferred GDN records touched by a captured graph, keyed by
// CUDA capture graph ID (so forked sibling streams joined into the same capture share one ID).
// capture_commit pre-allocates the completion event before any launch, catches host bad_alloc,
// and returns an opaque shared_ptr pinning the touched records for the executable's lifetime.
uint64_t ggml_cuda_gdn_deferred_capture_begin(int device, cudaStream_t stream);
std::shared_ptr<void> ggml_cuda_gdn_deferred_capture_commit(
    int device, const uint64_t * capture_ids, size_t n_capture_ids, bool * ok_out) noexcept;
void ggml_cuda_gdn_deferred_capture_abort(int device, const uint64_t * capture_ids, size_t n_capture_ids) noexcept;

// Brackets a CUDA graph replay using its per-graph lease so ONLY records actually touched by
// this executable participate in ordering (preventing cross-rank TP wait cycles between
// independent contexts with disjoint GDN states). Zero-cost null check when lease is empty.
// allow_sync_on_error must be false for multi-GPU TP ranks (where draining one rank's stream
// on a post-launch event-record error could deadlock waiting for an unsubmitted peer).
struct ggml_cuda_gdn_deferred_graph_launch_guard {
    std::shared_ptr<void> binding;
    cudaStream_t          stream              = nullptr;
    bool                  active              = false;
    bool                  launched            = false;
    bool                  allow_sync_on_error = true;
    ggml_cuda_gdn_deferred_graph_launch_guard(
        const std::shared_ptr<void> & lease, cudaStream_t stream, bool allow_sync_on_error = true);
    ggml_cuda_gdn_deferred_graph_launch_guard(const ggml_cuda_gdn_deferred_graph_launch_guard &) = delete;
    ggml_cuda_gdn_deferred_graph_launch_guard & operator=(const ggml_cuda_gdn_deferred_graph_launch_guard &) = delete;
    void mark_launched() { launched = true; }
    ~ggml_cuda_gdn_deferred_graph_launch_guard();
};
