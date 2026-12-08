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
// Pre-barrier fallible preparation for this rank's all-reduce (materializes any pending deferred GDN
// state / records capture leases inside the worker's error-handling phase before barrier release).
// Returns false on host allocation failure (no collective should be submitted by any rank).
bool                   ggml_cuda_ar_oneshot_prepare_rank(ggml_cuda_ar_oneshot * st, ggml_backend_t backend, ggml_tensor ** tensors, int rank,
                                                         const ggml_cgraph * next,
                                                         const ggml_cgraph * const * next_all = nullptr,
                                                         const ggml_cgraph * const * cur_all = nullptr);
// enqueue only this rank's part (callable concurrently from one thread per rank); `next` (nullable) is the
// rank's subgraph that follows the reduce, whose first small weights are prefetched into L2 meanwhile.
// `cur_all` and `next_all` (nullable arrays of length n_ranks) expose all ranks' current and next subgraphs
// (read-only, carrying whole-graph use_counts) so every rank independently negotiates the exact same
// epilogue/wire protocol and proves whole-graph deadness before eliding writes to the reduced tensor.
// When `already_prepared` is true, fallible GDN materialization already ran in `prepare_rank`.
bool                   ggml_cuda_ar_oneshot_allreduce_rank(ggml_cuda_ar_oneshot * st, ggml_backend_t backend, ggml_tensor ** tensors, int rank,
                                                           const ggml_cgraph * next,
                                                           const ggml_cgraph * const * next_all = nullptr,
                                                           const ggml_cgraph * const * cur_all = nullptr,
                                                           bool already_prepared = false);

// Per-context handoff when the 2-rank P2P LL AllReduce fuses the leading DSV4_HC_POST (and optional
// DSV4_HC_MIX RMSNorm into FP16/BF16) of `next`. Owned by ggml_backend_cuda_context so sibling
// contexts sharing a device cannot observe or clear each other's handoff state.
using ggml_cuda_ar1_fused_hc_state = ggml_backend_cuda_context::ar1_fused_hc_state_t;

inline ggml_cuda_ar1_fused_hc_state * ggml_cuda_ar1_fused_hc_get(ggml_backend_cuda_context & ctx) {
    return &ctx.ar1_fused_hc;
}
