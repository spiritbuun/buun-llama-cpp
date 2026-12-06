#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <cstring>

#include "../ggml/src/ggml-cuda/cuda-graph-key.h"

static ggml_tensor tensor_with_shape(int64_t ne0, int64_t ne1) {
    ggml_tensor tensor = {};
    tensor.ne[0] = ne0;
    tensor.ne[1] = ne1;
    tensor.ne[2] = 1;
    tensor.ne[3] = 1;
    return tensor;
}

int main() {
    ggml_tensor first  = tensor_with_shape(2560, 1);
    ggml_tensor middle = tensor_with_shape(64, 1);
    ggml_tensor last_2 = tensor_with_shape(152064, 2);
    ggml_tensor last_3 = tensor_with_shape(152064, 3);

    ggml_tensor * nodes_2[] = { &first, &middle, &last_2 };
    ggml_tensor * nodes_3[] = { &first, &middle, &last_3 };
    ggml_cgraph graph_2 = {};
    graph_2.n_nodes = 3;
    graph_2.nodes = nodes_2;
    ggml_cgraph graph_3 = graph_2;
    graph_3.nodes = nodes_3;

    const uint64_t key_2 = ggml_cuda_graph_shape_key(&graph_2);
    const uint64_t key_3 = ggml_cuda_graph_shape_key(&graph_3);
    assert(key_2 != key_3);
    assert(key_2 == ggml_cuda_graph_shape_key(&graph_2));

    ggml_cgraph shorter = graph_2;
    shorter.n_nodes = 2;
    assert(key_2 != ggml_cuda_graph_shape_key(&shorter));

    ggml_tensor other_first = first;
    ggml_tensor * other_nodes[] = { &other_first, &middle, &last_2 };
    ggml_cgraph other_graph = graph_2;
    other_graph.nodes = other_nodes;
    assert(key_2 != ggml_cuda_graph_shape_key(&other_graph));

    // Distinct KV-cache bucket sizes must map to distinct keys even when
    // first/last node shapes and graph node count are identical.
    ggml_tensor kv_256 = tensor_with_shape(128, 256);
    ggml_tensor kv_512 = tensor_with_shape(128, 512);
    ggml_tensor fa_256 = tensor_with_shape(128, 8);
    fa_256.op = GGML_OP_FLASH_ATTN_EXT;
    fa_256.src[1] = &kv_256;
    ggml_tensor fa_512 = fa_256;
    fa_512.src[1] = &kv_512;
    ggml_tensor * fa_nodes_256[] = { &first, &fa_256, &last_2 };
    ggml_tensor * fa_nodes_512[] = { &first, &fa_512, &last_2 };
    ggml_cgraph g_kv256 = graph_2;
    g_kv256.nodes = fa_nodes_256;
    ggml_cgraph g_kv512 = graph_2;
    g_kv512.nodes = fa_nodes_512;
    assert(ggml_cuda_graph_shape_key(&g_kv256) != ggml_cuda_graph_shape_key(&g_kv512));

    return 0;
}
