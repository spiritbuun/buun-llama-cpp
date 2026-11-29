#pragma once

// Routed launch staging (moe-cache). A routed expert kernel reading host memory through zero-copy
// loads pays a translation miss per page behind an IOMMU and falls to a few GB/s, while a streaming
// copy runs near link rate. Before the kernel runs, its selected host-resident experts are copied
// into VRAM: into a landing slot while the expert's pool offers one and the expert is wanted more
// than the resident it would evict (the copy is then the expert's cache fill), else into scratch.

#include "common.cuh"
#include "moe-cache.cuh"

static constexpr int ggml_moe_stage_max_mats = 3;

// One matrix of a launch, routed unless route is null. table is set by ggml_moe_stage: the per-expert
// pointers to read, null for an unrouted matrix.
struct ggml_moe_stage_mat {
    const ggml_moe_cache_route_table * route = nullptr;
    bool log = false;                   // the launch does not log its own pairs: the stage writes the route log
    float * y = nullptr;                // expert window: output rows of pairs routed outside it are zeroed
    int n_out = 0;                      // their width
    // staged for the next launch of the same ids, which takes it with ggml_moe_stage_take: one copy
    // for both launches (a tiered matrix resolves at its own launch and is left to it)
    bool ahead = false;
    const void * const * table = nullptr;
};

// The stage's pool memory: it is read by the launches after ggml_moe_stage and released with the
// caller's scope, so declare it before any later pool allocation of that scope.
struct ggml_moe_stage_bufs {
    ggml_cuda_pool_alloc<const void *> table;
    ggml_cuda_pool_alloc<char> scratch;
    explicit ggml_moe_stage_bufs(ggml_cuda_pool & pool) : table(pool), scratch(pool) {}
};

// Distinct experts a launch of pairs routed pairs stages of the route's matrix (GGML_CUDA_MOE_STAGE,
// default 16); 0 reads host memory in place.
int ggml_moe_stage_slots(const ggml_moe_cache_route_table & route, int64_t pairs);

// Stages the matrices of one launch, all routed by ids (experts [id_lo, id_lo + route n_expert) of each).
// host_skip (indexed like ids, may be null): pairs the host computes, neither copied nor read.
void ggml_moe_stage(ggml_moe_stage_bufs & bufs, ggml_moe_stage_mat * mats, int n_mats, const ggml_tensor * ids,
        int id_lo, const uint8_t * host_skip, cudaStream_t stream);

// The table an earlier launch staged ahead for this one of the route's matrix, else null.
const void * const * ggml_moe_stage_take(const ggml_moe_cache_route_table & route, const ggml_tensor * ids);

// Mapped: GPU timer ticks per byte of the device's last stage copy, 0 until it has copied.
const volatile float * ggml_moe_stage_cost(int device);

// The host memory [lo, hi) a resolved route's non-resident entries point into.
void ggml_moe_route_host_range(const ggml_moe_cache_route_table & route, const char ** lo, const char ** hi);
