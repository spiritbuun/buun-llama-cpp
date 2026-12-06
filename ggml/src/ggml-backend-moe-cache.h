#pragma once

#include "ggml-backend.h"

#include <stddef.h>
#include <stdint.h>
#include <limits.h>

// Keep format-aware admission consistent in fit, context setup, and the provider.
static inline size_t ggml_moe_cache_effective_min_expert_bytes(
        int wtype, int explicit_minimum, size_t default_minimum) {
    if (explicit_minimum) return default_minimum;
    // EXL3's CPU trellis decode is costlier than ordinary vector dots.
    if (ggml_type_is_exl3((enum ggml_type)wtype)) return 128u << 10;
    // The floor counts weights at Q4_0 density: a low-bit expert (Q2_0, IQ2_*)
    // must not miss it merely because its codes are more compact.
    const enum ggml_type type = (enum ggml_type)wtype;
    const size_t q4_bytes = ggml_type_size(GGML_TYPE_Q4_0) * ggml_blck_size(type);
    const size_t type_bytes = ggml_type_size(type) * ggml_blck_size(GGML_TYPE_Q4_0);
    return type_bytes < q4_bytes ? (size_t)((uint64_t)default_minimum * type_bytes / q4_bytes) : default_minimum;
}

// Slot IDs remain int32. Ordinary kernels also index quant blocks with int32;
// EXL3's dedicated cache kernel instead uses size_t byte offsets into the slab.
static inline size_t ggml_moe_cache_max_pool_slots(int wtype, size_t expert_size) {
    const size_t type_size = ggml_type_size((enum ggml_type)wtype);
    if (!type_size || !expert_size || expert_size % type_size != 0) return 0;
    size_t slots = SIZE_MAX / expert_size;
    if (slots > INT_MAX) slots = INT_MAX;
    if (!ggml_type_is_exl3((enum ggml_type)wtype)) {
        const size_t indexed_slots = INT_MAX / (expert_size / type_size);
        if (slots > indexed_slots) slots = indexed_slots;
    }
    return slots;
}

#ifdef __cplusplus
extern "C" {
#endif

struct ggml_moe_cache_config {
    size_t budget_bytes;
    size_t reserve_bytes;
    // 0 means reserve_bytes is a provider default that may be hardware-resolved.
    int32_t reserve_explicit;
    size_t minimum_slab_bytes;
    size_t min_expert_bytes;
    // 0 lets each selected device raise or lower the admission floor.
    int32_t min_expert_explicit;
    int32_t max_batch;
    int32_t min_compute_capability;
    // 1 preserves the provider's automatic admission and safety policy.
    int32_t automatic;
    int32_t min_devices;
    // -1 selects the provider policy; 0..8 is a fixed total per node.
    int32_t overlap_cpu_rows;
    // -1 selects the provider policy; 0 disables expert-parallel dispatch.
    int32_t expert_parallel;
    // 0 selects the provider policy; otherwise the session keeps at most this many
    // devices, preferring those with the most free memory.
    int32_t max_devices;
    // with max_devices, kept ahead of the others: the device that runs the context's expert layers,
    // the only one the scheduler asks to route them
    ggml_backend_dev_t preferred_device;
    // 1 when the device route also serves file-mapped experts (the RAM tier is on).
    int32_t route_mapped;
    const char * profile_path;
};

struct ggml_moe_cache_device_caps {
    int32_t logical_device;
    int32_t physical_device;
    int32_t compute_capability;
    // Effective admission floor for this device and configuration.
    size_t min_expert_bytes;
    size_t recommended_reserve_bytes;
};

static inline size_t ggml_moe_cache_effective_reserve_bytes(
        int32_t reserve_explicit,
        size_t configured_reserve_bytes,
        size_t automatic_reserve_bytes) {
    return reserve_explicit ? configured_reserve_bytes : automatic_reserve_bytes;
}

struct ggml_moe_cache_shape_caps {
    size_t scratch_bytes;
    size_t pool_bytes;
    size_t minimum_bytes;
};

struct ggml_moe_cache_tensor_desc {
    const char * name;
    const void * data;
    size_t expert_size;
    int64_t n_in;
    int64_t n_out;
    int64_t n_expert;
    int32_t type;
};

enum ggml_moe_cache_mode {
    GGML_MOE_CACHE_MODE_UNSPECIFIED = -1,
    GGML_MOE_CACHE_MODE_OFF = 0,
    GGML_MOE_CACHE_MODE_AUTO = 1,
    GGML_MOE_CACHE_MODE_ON = 2,
};

struct ggml_moe_cache_api {
    const void * owner;

    int (*query_config)(int automatic, size_t budget_mib, struct ggml_moe_cache_config * config);
    int (*query_device)(void * device, const struct ggml_moe_cache_config * config, struct ggml_moe_cache_device_caps * caps);
    int (*query_shape)(int wtype, int64_t n_in, int64_t n_out, int64_t n_expert, size_t expert_size, struct ggml_moe_cache_shape_caps * caps);

    // The scheduler owns one cache session. backends contains the scheduler's actual backend set, so the provider can use only selected CUDA devices.
    void * (*session_create)(void * const * backends, int n_backends, const struct ggml_moe_cache_config * config);
    void   (*session_destroy)(void * session);
    // NULL and dormant sessions still create a suppressing thread-local scope.
    void   (*session_enter)(void * session);
    void   (*session_leave)(void * session);
    // Init-time evaluations (warmup, compatibility probes) do not build the cache:
    // contexts created after them, such as drafters, allocate first.
    void   (*session_warmup)(void * session, int warmup);

    // Copy selected host experts to their ordinary device layout, reusing cached
    // bytes where available. selected is an expert-indexed 32-bit bitset.
    // Returns 0 without writing/submitting work when the normal copy is needed.
    int (*prefill_copy)(void * session, void * backend, const struct ggml_tensor * source,
            struct ggml_tensor * destination, const uint32_t * selected, size_t n_words);

    // One-projection lookahead. The scheduler reserves destination lifetime
    // before begin; end drains source reads on every success/failure/abort path.
    // supported is allocation-independent. A null begin leaves ordinary copying
    // responsible for the input; a failed end requires the same fallback.
    // Jobs are thread-affine and end must run on the thread that called begin.
    int (*prefetch_supported)(void * backend, const struct ggml_tensor * source);
    // Optional ready-route bitmap, consumed during begin (not retained by job).
    // Null selects every expert; selected runs include the MMQ read padding.
    void * (*prefetch_begin)(void * session, void * backend,
            const struct ggml_tensor * source, struct ggml_tensor * destination,
            const uint32_t * selected, size_t selected_words);
    int (*prefetch_end)(void * job);

    // Closed CPU-output -> device-copy handoff for this scheduler evaluation.
    // The scheduler reserves destination before the CPU producer and drains
    // earlier device reads before bind. copy runs after CPU completion, uploads
    // misses, and consumes the binding. Zero uses the ordinary copy, positive
    // means consumed, and negative reports a failed deferred collection.
    int (*output_supported)(void * backend, const struct ggml_tensor * source);
    int (*output_bind)(void * session, void * backend, const struct ggml_tensor * source,
            struct ggml_tensor * destination);
    int (*output_copy)(void * session, void * backend, const struct ggml_tensor * source,
            struct ggml_tensor * destination);

    // Begin one CPU MUL_MAT_ID node. Returns an opaque plan, or NULL when the stock CPU path should handle the complete node.
    void * (*begin)(const char * tensor_name, const void * host_base, size_t expert_size,
                    int64_t n_in, int64_t n_out, int wtype, int64_t n_expert,
                    int64_t n_tokens, int64_t n_rows);

    // Mark cache hits and enqueue bounded demand fills for misses. A nonnegative slot index means that the row may be omitted from CPU work only if dispatch subsequently succeeds.
    int (*plan)(void * node, const int32_t * ids, int n_ids, int32_t * slot_idx);

    // Dispatch all planned hit rows. Returns 1 only after the complete GPU operation has been accepted.
    // On 0, the caller must restore every row to the normal CPU mapping before worker threads start.
    // Tiled EXL3: act_rows are already Hadamard-transformed and F16-rounded;
    // collect returns dot products before the output Hadamard and scale.
    // The CPU executor applies those transforms equally to cache hits/misses.
    int (*dispatch)(void * node, int wtype, int64_t n_in, int64_t n_out, int n_hits,
                    const int32_t * slot_idx, const float * const * act_rows);

    // Copy GPU results into dst_rows. On 0, the caller must recompute every skipped row on the CPU.
    int (*collect)(void * node, int n_hits, float * const * dst_rows, int64_t n_out);

    // Releases slot pins and all per-node ownership. Must be called exactly once for every non-NULL begin result, on every success or failure path.
    void (*end)(void * node);

    // Plan one fused up * GLU(gate) operation over experts resident for both tensors. When down is non-NULL, continue through the down projection for rows resident in all three tensors. This is used only after the CPU backend proves that the corresponding nodes form an elidable subgraph. ids and act_rows contain n_rows flattened token-major routed rows. Returns a regular node accepted by collect/end and marks the skipped logical rows in hit_mask.
    // Planning launches no GPU work, so CPU workers can start on the misses while one thread calls fused_dispatch.
    void * (*fused_plan)(const struct ggml_moe_cache_tensor_desc * up,
                         const struct ggml_moe_cache_tensor_desc * gate,
                         const struct ggml_moe_cache_tensor_desc * down,
                         int glu_op, float up_min, float up_max,
                         float gate_min, float gate_max,
                         const int32_t * ids, int n_rows, int64_t n_tokens,
                         const float * const * act_rows, uint64_t * hit_mask);
    // Launches a fused_plan node once; repeated calls before collect return the launch result. On 0, the caller must recompute
    // the hit rows on the CPU. end is required either way.
    int    (*fused_dispatch)(void * node);

    // Host buffer mutation or teardown notification. Sessions cancel or finish any fill that still reads the supplied range before this call returns.
    void (*invalidate)(const void * base, size_t size);

    // Device routing: backend may run this small-batch MUL_MAT_ID in place on its host experts,
    // reading cached experts from VRAM and the rest over the bus. The answer depends only on the
    // op's shape and the session, so a reused graph keeps a valid assignment.
    int (*route_supported)(void * session, void * backend, const struct ggml_tensor * op);

    // Asks the provider to serve file-mapped experts on the device route (its RAM tier) unless
    // the user configured that tier. Call before sessions exist. Returns 1 when the route now
    // serves mapped experts.
    int (*route_mapped_default)(int enable);

    // Scheduler compute buffers. alloc_scope brackets the scheduler's buffer allocations so the
    // provider can back them with memory it can alias into its pools. Before each evaluation's
    // inputs are written, prepare reports the bytes of buffer the evaluation uses from its base;
    // the provider stops caching in [base, base + high_water) and may cache in the rest.
    void (*scratch_alloc_scope)(void * session, int enter);
    void (*scratch_prepare)(void * session, void * backend, ggml_backend_buffer_t buffer, size_t high_water);
};

GGML_API struct ggml_moe_cache_api ggml_moe_cache;
// Set by the CPU backend at init, so a device provider can run part of a routed
// MoE layer on the host with the CPU's vector kernels without linking them.
struct ggml_type_traits_cpu;
GGML_API const struct ggml_type_traits_cpu * (*ggml_moe_cache_cpu_traits)(enum ggml_type type);
// dst[r][i] = (row i of w) . act[r] for i < rows and r < nr (nr <= 4); acts are in the
// type's vec_dot_type. Uses the CPU's batched row kernels where the type has them.
GGML_API void (*ggml_moe_cache_cpu_rows)(enum ggml_type type, int n, float * const * dst,
        const void * w, size_t stride, int64_t rows, const void * const * act, int nr);
// The CPU's int8 kernel for EXL3 mul1 matrices (ggml-cpu/exl3.h), null where it is not built.
struct ggml_moe_cache_exl3_int8_api {
    bool (*supports)(enum ggml_type type, int64_t k);
    int  (*prepare)(const float * x, const ggml_fp16_t * suh, int64_t k, float * work, int32_t * splat, float * q, int32_t * sum);
    void (*dot)(enum ggml_type type, const void * w, int64_t k, int rows, const int32_t * splat,
            int64_t block, int64_t kt0, int64_t kt1, int32_t * raw);
    void (*dot_rows)(enum ggml_type type, const void * w, int64_t k, int nx, const int32_t * const * xs,
            int64_t block, int64_t kt0, int64_t kt1, int32_t * raw);
    void (*finish)(const int32_t * raw, int rows, const float * q, const int32_t * sum, const ggml_fp16_t * svh, float * out);
};
GGML_API struct ggml_moe_cache_exl3_int8_api ggml_moe_cache_exl3_int8;
// Host cores (first hardware thread of a physical core) that a device provider's pinned threads
// own, e.g. a CPU expert lane. The CPU backend re-places its pinned workers and the main thread
// off them and their hyperthread siblings on the next graph, runs its graphs on no more threads than
// the budget leaves after the reservations, and lets idle workers sleep instead of polling; the
// generation counts reservations.
GGML_API void ggml_cpu_reserve_core(int cpu);
GGML_API bool ggml_cpu_core_reserved(int cpu);
GGML_API int  ggml_cpu_reserve_generation(void);
GGML_API int  ggml_cpu_reserved_count(void);
// CPUs this process may keep busy at once: the cpus it may run on, capped by a cgroup cpu quota.
GGML_API int  ggml_cpu_budget(void);
GGML_API void ggml_moe_cache_unregister(const void * owner);
GGML_API void ggml_backend_sched_set_moe_cache(
        ggml_backend_sched_t sched, enum ggml_moe_cache_mode mode,
        size_t budget_mib, int max_devices, ggml_backend_dev_t preferred_device, int expert_parallel, int cpu_overlap,
        const char * profile_path);
GGML_API void ggml_backend_sched_set_moe_cache_warmup(ggml_backend_sched_t sched, bool warmup);
// Resolved provider admission, including no_alloc graph reservation. A session
// does not imply that any particular expert is currently resident.
GGML_API bool ggml_backend_sched_has_moe_cache(ggml_backend_sched_t sched);

#ifdef __cplusplus
}
#endif
