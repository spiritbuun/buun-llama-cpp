#pragma once

#include "common.cuh"
#include "ggml-backend-impl.h"

// AllReduce for F32 tensors across N devices through pinned host memory.
// Every rank writes its slice into its own host buffer, signals a per-launch token, waits for all
// peers, then reads the N-1 peer slices and sums them in place. All work runs on the ranks' compute
// streams and every launch derives its token from a device-side counter, so the sequence can be
// recorded into a CUDA graph and replayed. Small messages use a single block; larger messages use
// multiple blocks and, when staging is available on every rank, a BF16 payload by default.
// Messages outside the communicator's capacity or supported layout use the caller's fallback.
struct ggml_cuda_ar_oneshot;

ggml_cuda_ar_oneshot * ggml_cuda_ar_oneshot_init(const int * devices, size_t n_devices, size_t max_bytes);
void                   ggml_cuda_ar_oneshot_free(ggml_cuda_ar_oneshot * st);
bool                   ggml_cuda_ar_oneshot_eligible(const ggml_cuda_ar_oneshot * st, ggml_tensor ** tensors);
bool                   ggml_cuda_ar_oneshot_allreduce(ggml_cuda_ar_oneshot * st, ggml_backend_t * backends, ggml_tensor ** tensors);
// Pre-barrier fallible preparation for this rank's all-reduce: negotiates and freezes the per-phase
// plan (protocol, epilogue, operands, prefetch) and materializes any pending deferred GDN state /
// capture leases before barrier release. Returns false on host allocation failure (caller must cancel
// any peers that already prepared and submit no collective).
bool                   ggml_cuda_ar_oneshot_prepare_rank(ggml_cuda_ar_oneshot * st, ggml_backend_t backend, ggml_tensor ** tensors, int rank,
                                                         const ggml_cgraph * next,
                                                         const ggml_cgraph * const * next_all = nullptr,
                                                         const ggml_cgraph * const * cur_all = nullptr);
// Discard a rank's previously frozen per-phase plan when the collective is aborted before submission.
void                   ggml_cuda_ar_oneshot_cancel_rank(ggml_cuda_ar_oneshot * st, int rank);
// Enqueue only this rank's part (callable concurrently from one thread per rank). When
// `consume_prepared` is true (prepared v5 path), pops and submits from the frozen per-phase plan
// created by `prepare_rank` without re-inspecting `cur_all`/`next_all` or repeating materialization.
// When `consume_prepared` is false (direct / legacy v2 path), ignores any staged plan and negotiates fresh.
bool                   ggml_cuda_ar_oneshot_allreduce_rank(ggml_cuda_ar_oneshot * st, ggml_backend_t backend, ggml_tensor ** tensors, int rank,
                                                           const ggml_cgraph * next,
                                                           const ggml_cgraph * const * next_all = nullptr,
                                                           const ggml_cgraph * const * cur_all = nullptr,
                                                           bool consume_prepared = false);

// Per-context handoff when the 2-rank P2P LL AllReduce fuses the leading DSV4_HC_POST (and optional
// DSV4_HC_MIX RMSNorm into FP16/BF16) of `next`. Owned by ggml_backend_cuda_context so sibling
// contexts sharing a device cannot observe or clear each other's handoff state.
using ggml_cuda_ar1_fused_hc_state = ggml_backend_cuda_context::ar1_fused_hc_state_t;

inline ggml_cuda_ar1_fused_hc_state * ggml_cuda_ar1_fused_hc_get(ggml_backend_cuda_context & ctx) {
    return &ctx.ar1_fused_hc;
}
