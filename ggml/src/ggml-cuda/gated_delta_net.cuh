#include "common.cuh"
#include "ggml.h"
#include <memory>

// fused-kernel recurrent-state output; strides in elements (per-seq stride is always D, set in-kernel)
struct ggml_cuda_gated_delta_net_fused_cache {
    float * data;        // rollback slot 0
    int64_t slot_stride; // between rollback slots (0 when K==1)
    const float * input_state = nullptr;
    const int32_t * input_rows = nullptr;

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
void ggml_cuda_op_gated_delta_net_tree(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// same op, but writes the snapshot(s) into the cache instead of dst (see ggml_cuda_try_gdn_cache_fusion)
void ggml_cuda_op_gated_delta_net_fused_cache(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
                                              ggml_cuda_gated_delta_net_fused_cache cache);

// Deferred GDN rollback-snapshot fold hooks (sm_86 speculative verify):
// materialize_ptr / invalidate_ptr are stream-ordered and zero-cost when inactive.
void ggml_cuda_gdn_deferred_materialize_ptr(int device, const void * ptr, size_t nbytes, cudaStream_t stream, bool sync);
void ggml_cuda_gdn_deferred_materialize_ptr_2d(int device, const void * ptr, size_t size, size_t n_copies, size_t stride_tensor, cudaStream_t stream, bool sync);
void ggml_cuda_gdn_deferred_invalidate_ptr(int device, const void * ptr, size_t nbytes, cudaStream_t stream, bool sync);
void ggml_cuda_gdn_deferred_free_range(int device, const void * ptr, size_t nbytes);
uint64_t ggml_cuda_gdn_deferred_epoch(int device);
bool ggml_cuda_gdn_deferred_graph_has_external_reader(int device, const ggml_cgraph * cgraph);

// Capture-time tracking of exact deferred GDN records touched by a captured graph.
// capture_commit pre-allocates the completion event before any launch and returns an opaque
// shared_ptr pinning the touched records for the executable's lifetime (nullptr when no deferred
// GDN records were touched; *ok_out is set false on event allocation failure).
void ggml_cuda_gdn_deferred_capture_begin(int device, cudaStream_t stream);
std::shared_ptr<void> ggml_cuda_gdn_deferred_capture_commit(int device, cudaStream_t stream, bool * ok_out);
void ggml_cuda_gdn_deferred_capture_abort(int device, cudaStream_t stream);

// Brackets a CUDA graph replay using its per-graph lease so ONLY records actually touched by
// this executable participate in ordering (preventing cross-rank TP wait cycles between
// independent contexts with disjoint GDN states). Zero-cost null check when lease is empty.
struct ggml_cuda_gdn_deferred_graph_launch_guard {
    std::shared_ptr<void> binding;
    cudaStream_t          stream   = nullptr;
    bool                  active   = false;
    bool                  launched = false;
    ggml_cuda_gdn_deferred_graph_launch_guard(const std::shared_ptr<void> & lease, cudaStream_t stream);
    ggml_cuda_gdn_deferred_graph_launch_guard(const ggml_cuda_gdn_deferred_graph_launch_guard &) = delete;
    ggml_cuda_gdn_deferred_graph_launch_guard & operator=(const ggml_cuda_gdn_deferred_graph_launch_guard &) = delete;
    void mark_launched() { launched = true; }
    ~ggml_cuda_gdn_deferred_graph_launch_guard();
};
