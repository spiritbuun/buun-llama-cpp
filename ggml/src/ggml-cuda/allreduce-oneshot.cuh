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
// enqueue only this rank's part (callable concurrently from one thread per rank); `next` (nullable) is the
// rank's subgraph that follows the reduce, whose first small weights are prefetched into L2 meanwhile
bool                   ggml_cuda_ar_oneshot_allreduce_rank(ggml_cuda_ar_oneshot * st, ggml_backend_t backend, ggml_tensor ** tensors, int rank,
                                                           const ggml_cgraph * next);

// Per-device handoff when the 2-rank P2P LL AllReduce fuses the leading DSV4_HC_POST (and optional
// DSV4_HC_MIX RMSNorm into FP16/BF16) of `next`. Consumed and cleared by the immediately following
// ggml_backend_cuda_graph_compute on the same device/stream.
struct ggml_cuda_ar1_fused_hc_state {
    const ggml_tensor * hc_post  = nullptr;
    const ggml_tensor * hc_mix   = nullptr;
    const void        * xn_16    = nullptr;
    const float       * rs       = nullptr;
    bool                is_bf16  = false;
    // Fused DFlash2 conv_finish + residual ADD + RMS_NORM + MUL(gamma) inside 2-rank P2P LL AllReduce.
    const ggml_tensor * df2_conv = nullptr;
    const ggml_tensor * df2_add  = nullptr;
    const ggml_tensor * df2_rms  = nullptr;
    const ggml_tensor * df2_mul  = nullptr;
};

ggml_cuda_ar1_fused_hc_state * ggml_cuda_ar1_fused_hc_get(int device);
