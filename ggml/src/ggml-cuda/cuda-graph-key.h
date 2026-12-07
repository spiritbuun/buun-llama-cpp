#pragma once

#include "ggml.h"
#include "../ggml-impl.h"

#include <cstdint>

// CUDA graph instances hard-code tensor shapes. This bounded O(1) key keeps
// alternating speculative verify widths in independent warmup/cache entries.
// Any residual collision remains safe because the existing graph update check
// compares every node property before capture or replay.
static inline uint64_t ggml_cuda_graph_shape_key(const ggml_cgraph * cgraph) {
    uint64_t key = (uint64_t) (uintptr_t) cgraph->nodes[0];
    const auto mix = [&key](uint64_t value) {
        key = (key ^ value) * 0x100000001b3ull;
    };

    mix(cgraph->n_nodes);
    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
        mix(cgraph->nodes[0]->ne[d]);
        mix(cgraph->nodes[cgraph->n_nodes - 1]->ne[d]);
    }
    // Distinguish KV-cache bucket widths (e.g. n_kv = 256 vs 512 vs 1024) so
    // decode/verify graphs at different context bands keep separate cache entries
    // instead of colliding and resetting warmup across every request or band crossing.
    // Also mix all INPUT tensor addresses (including view_src inputs) so multi-copy
    // scheduler rotation (ggml_backend_sched_rebind_copy) keeps one cache entry per copy
    // instead of ping-ponging warmup when the rotated input is not in the first 8 nodes.
    int64_t kv_min = 0;
    int64_t kv_max = 0;
    uint64_t inp_hash = 0;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        int64_t n_kv = 0;
        if (node->op == GGML_OP_FLASH_ATTN_EXT && node->src[1]) {
            n_kv = node->src[1]->ne[1];
        } else if (node->op == GGML_OP_SOFT_MAX && node->src[1]) {
            n_kv = node->src[1]->ne[0];
        }
        if (n_kv > 0) {
            kv_min = kv_min == 0 ? n_kv : (n_kv < kv_min ? n_kv : kv_min);
            kv_max = n_kv > kv_max ? n_kv : kv_max;
        }
        if (node->view_src && (node->view_src->flags & GGML_TENSOR_FLAG_INPUT)) {
            inp_hash = (inp_hash ^ (uint64_t) (uintptr_t) node->view_src->data) * 0x100000001b3ull;
        }
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            const ggml_tensor * src = node->src[j];
            if (src && (src->flags & GGML_TENSOR_FLAG_INPUT)) {
                inp_hash = (inp_hash ^ (uint64_t) (uintptr_t) src->data) * 0x100000001b3ull;
            }
        }
    }
    if (kv_max > 0) {
        mix((uint64_t) kv_min);
        mix((uint64_t) kv_max);
    }
    if (inp_hash != 0) {
        mix(inp_hash);
    }
    return key;
}
