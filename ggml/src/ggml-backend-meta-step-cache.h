#pragma once

#include <cstddef>
#include <cstdint>

// CPU-offloaded experts split one model step into many small device graphs.
// Count-only eviction at 16 records can evict an entire layer sweep before its
// next token. Allow more small graphs, without retaining 512 full-model graphs.
// GGML nodes are a storage-cost proxy, not a byte-accurate CUDA memory limit.
inline bool ggml_backend_meta_step_cache_over_budget(
        size_t records, size_t nodes, size_t records_override = 0) {
    if (records_override != 0) {
        return records > records_override;
    }
    return records > 512 || (records > 16 && nodes > 32768);
}

struct ggml_backend_meta_arena_sizes {
    size_t total_mem         = 0;
    size_t total_cgraphs_aux = 0;
    size_t total_nodes_aux   = 0;
};

// Overflow-checked arena and auxiliary table sizing for meta graph rebuilds.
// Returns false on any size_t multiplication or addition overflow so callers
// fail closed with GGML_STATUS_ALLOC_FAILED instead of requesting a wrapped arena.
inline bool ggml_backend_meta_calc_arena_sizes(
        size_t n_backends,
        size_t n_reduce_steps,
        size_t new_max_subgraphs,
        size_t main_graph_overhead,
        size_t aux_graph_overhead,
        size_t tensor_overhead,
        ggml_backend_meta_arena_sizes & out) {
    auto checked_mul = [](size_t a, size_t b, size_t & res) -> bool {
        if (a != 0 && b > SIZE_MAX / a) {
            return false;
        }
        res = a * b;
        return true;
    };
    auto checked_add = [](size_t a, size_t b, size_t & res) -> bool {
        if (b > SIZE_MAX - a) {
            return false;
        }
        res = a + b;
        return true;
    };

    size_t n_nodes_per_device   = 0;
    size_t n_cgraphs_per_device = 0;
    size_t mem_graphs_main      = 0;
    size_t cgraphs_aux_per_dev  = 0;
    size_t mem_graphs_aux       = 0;
    size_t nodes_aux_per_dev    = 0;
    size_t mem_nodes_aux        = 0;
    size_t mem_per_device_tmp   = 0;
    size_t mem_per_device       = 0;
    size_t total_mem            = 0;
    size_t total_cgraphs_aux    = 0;
    size_t total_nodes_aux      = 0;

    if (!checked_mul(3, n_reduce_steps, n_nodes_per_device) ||
            !checked_mul(2, n_reduce_steps, n_cgraphs_per_device) ||
            !checked_mul(new_max_subgraphs, main_graph_overhead, mem_graphs_main) ||
            !checked_mul(n_cgraphs_per_device, new_max_subgraphs, cgraphs_aux_per_dev) ||
            !checked_mul(cgraphs_aux_per_dev, aux_graph_overhead, mem_graphs_aux) ||
            !checked_mul(n_nodes_per_device, new_max_subgraphs, nodes_aux_per_dev) ||
            !checked_mul(nodes_aux_per_dev, tensor_overhead, mem_nodes_aux) ||
            !checked_add(mem_graphs_main, mem_graphs_aux, mem_per_device_tmp) ||
            !checked_add(mem_per_device_tmp, mem_nodes_aux, mem_per_device) ||
            !checked_mul(n_backends, mem_per_device, total_mem) ||
            !checked_mul(n_backends, cgraphs_aux_per_dev, total_cgraphs_aux) ||
            !checked_mul(n_backends, nodes_aux_per_dev, total_nodes_aux)) {
        return false;
    }

    out.total_mem         = total_mem;
    out.total_cgraphs_aux = total_cgraphs_aux;
    out.total_nodes_aux   = total_nodes_aux;
    return true;
}
