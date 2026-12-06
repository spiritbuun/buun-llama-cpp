#pragma once

// RAM tier for device-routed experts whose host bytes are a file mapping: a pinned
// arena holds the recently routed experts, demand-read from the file with direct I/O,
// so a model larger than RAM streams from disk at drive speed instead of faulting.

#include "common.cuh"
#include "moe-cache.cuh"

#include <atomic>

struct ggml_moe_tier;

// Before a launch that reads the experts ids selects through the routes' tables:
// points every entry outside VRAM at a resident RAM copy, waiting for its read.
// gate may be null; untiered routes are skipped. input is the launch's activation: at
// decode it also hints the next layer's experts by that layer's router.
// id_lo: ids name experts from there on (0 when the caller made them window-local); ids outside the routes are skipped.
void ggml_moe_tier_resolve(const ggml_moe_cache_route_table & x, const ggml_moe_cache_route_table * gate,
        const ggml_tensor * ids, const ggml_tensor * input, cudaStream_t stream, int id_lo = 0);

// Finds the device's MoE routers (blk.N.ffn_gate_inp) in a graph about to run.
void ggml_moe_tier_scan_graph(const ggml_cgraph * cgraph, int device);
// Drops the routers in a device allocation about to be freed.
void ggml_moe_tier_forget(const void * base, size_t size);

// GGML_CUDA_MOE_TIER (off | auto | MiB) enables the tier.
bool ggml_moe_tier_enabled();
// The tier's state while GGML_CUDA_MOE_TIER is unset: on runs it with the auto budget.
void ggml_moe_tier_set_default(bool enabled);
// Null when disabled. Routed kernels must run on stream. The arena keeps slots of a few sizes,
// one per class of expert sizes, and pins at most one slot per expert of the routes. An auto
// budget is claimed as a 1/n_share part of the host headroom, n_share the devices that may route;
// the claims are then pinned by need (ggml_moe_tier_set_shapes). tier_devices counts the devices
// with registered RAM routes when the arena is first placed, and must outlive the tier.
ggml_moe_tier * ggml_moe_tier_create(int device, int n_share, const std::atomic<int> * tier_devices, cudaStream_t stream);
// The caller has synchronized every stream that read the arena.
void ggml_moe_tier_free(ggml_moe_tier * tier);
struct ggml_moe_tier_stats {
    long long hits = 0;
    long long slots = 0;
    long long saves = 0;
    long long promoted = 0;
};
ggml_moe_tier_stats ggml_moe_tier_get_stats(const ggml_moe_tier * tier);

// table is the route's device table (entries outside VRAM null); null when RAM cannot
// hold the minimum arena of these experts, when no slot class can hold them, or when they
// lie outside a registered mapping. layer is the group route_link will join, -1 for none.
// lo is the bank's expert at the route's index 0, which next-layer hints are shifted by.
ggml_moe_tier_route * ggml_moe_tier_route_add(ggml_moe_tier * tier, const void * host_base,
        int64_t n_expert, size_t expert_size, const void ** table, int layer, int lo);
// Once the route's table is live: routes of one group (a layer) share ids, so a
// resolve of one also prefetches the others.
void ggml_moe_tier_route_link(ggml_moe_tier_route * route, int group);

// The expert's RAM copy, held until unpin, or null when it is not resident.
const void * ggml_moe_tier_pin(ggml_moe_tier_route * route, int32_t expert);
void ggml_moe_tier_unpin(ggml_moe_tier_route * route, int32_t expert);
// VRAM-resident experts are the tier's first eviction choice.
void ggml_moe_tier_set_vram(ggml_moe_tier_route * route, int32_t expert, bool vram);
// An expert size of the device's routed tensors, and the experts of that size its cache pools
// can hold. Budgets split between tiers, and between a tier's slot sizes, by the experts beyond them.
// SIZE_MAX while the pools are still to be sized: the size's slots stay at a resolve's minimum till then.
struct ggml_moe_tier_shape {
    size_t expert_size;
    size_t vram_slots;
};
void ggml_moe_tier_set_shapes(ggml_moe_tier * tier, const ggml_moe_tier_shape * shapes, int n_shapes);
// True while the RAM arena holds the expert. A racy hint.
bool ggml_moe_tier_in_ram(const ggml_moe_tier_route * route, int32_t expert);
// Copies the VRAM bytes src of an expert outside RAM into a free slot, else into
// the slot of donor's copy, which must be VRAM-resident and of the same tier. 1: the donor's copy is
// gone, 0: it stays (a free slot taken, or the expert already loading), -1: the donor cannot give it.
int ggml_moe_tier_save(ggml_moe_tier_route * route, int32_t expert, const void * src,
        ggml_moe_tier_route * donor, int32_t donor_expert);
// Waits for the copies ggml_moe_tier_save started.
void ggml_moe_tier_save_join(ggml_moe_tier * tier);
// Percent of the experts the cache flags VRAM-resident that hold no RAM copy, -1 when none is flagged.
int ggml_moe_tier_frozen_pct(ggml_moe_tier * tier);
// Device view of the RAM arena RAM tier copies live in, empty before the first resolve.
void ggml_moe_tier_arena(const ggml_moe_tier_route * route, const char ** lo, const char ** hi);

// Copies experts want marks into dst, the route's tensor, on stream after its earlier
// work, and returns once they landed: RAM copies directly, the rest read from the store
// through a pinned ring. Clears the bits of the experts it copied; the rest (all of
// them without a ring, or after a failed read) stay the caller's. ahead also reads the
// next routes' experts.
void ggml_moe_tier_prefill(ggml_moe_tier_route * route, uint32_t * want, bool ahead, char * dst, cudaStream_t stream);
