#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"

#include <cmath>
#include <cstdio>
#include <vector>

// The auxiliary stream can apply the shared gate early. Select just one
// routed expert so the later fused MoE reduction cannot consume that result.
// The fallback must not apply the same gate a second time.
int main() {
    if (!ggml_backend_cuda_get_device_count()) {
        return 77;
    }
    constexpr int k = 512;
    auto backend = ggml_backend_cuda_init(0);
    GGML_ASSERT(backend);
    auto ctx = ggml_init({4 * 1024 * 1024, nullptr, true});
    auto graph = ggml_new_graph(ctx);
    auto x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, 1);
    auto up = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, k, k);
    auto gate = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, k, k);
    auto down = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, k, k);
    auto glu = ggml_swiglu_split(ctx, ggml_mul_mat(ctx, gate, x), ggml_mul_mat(ctx, up, x));
    auto shared = ggml_mul_mat(ctx, down, glu);
    ggml_build_forward_expand(graph, shared);
    auto router = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, 2);
    ggml_build_forward_expand(graph, ggml_mul_mat(ctx, router, x));
    auto experts = ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_K, k, k, 2);
    auto ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, 1);
    auto routed = ggml_mul_mat_id(ctx, experts, x, ids);
    auto partial = ggml_view_2d(ctx, routed, k, 1, k * sizeof(float), 0);
    ggml_build_forward_expand(graph, partial);
    auto w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, 1);
    auto sig = ggml_sigmoid(ctx, ggml_mul_mat(ctx, w, x));
    auto add = ggml_add(ctx, partial, ggml_mul(ctx, shared, sig));
    ggml_set_output(add);
    auto res = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, 4, 1);
    auto inj = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 1);
    ggml_build_forward_expand(graph, ggml_dsv4_hc_post_inject(ctx, add, res, inj, 0.25f));

    auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buffer);
    ggml_backend_buffer_set_usage(buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_buffer_clear(buffer, 0);
    std::vector<float> input(k, 1.f / k);
    std::vector<float> ones(k * k, 1.f);
    std::vector<unsigned char> q(ggml_nbytes(up));
    ggml_quantize_chunk(GGML_TYPE_Q8_0, ones.data(), q.data(), 0, k, k, nullptr);
    const int32_t indices[] = {0, 1};
    ggml_backend_tensor_set(ids, indices, 0, sizeof(indices));
    ggml_backend_tensor_set(x, input.data(), 0, ggml_nbytes(x));
    for (auto weight : {gate, up, down}) {
        ggml_backend_tensor_set(weight, q.data(), 0, q.size());
    }

    // Zero routed contribution, unit gate/up projections, sigmoid(0) = 0.5.
    const float expected = 0.5f * k / (1.f + std::exp(-1.f));
    std::vector<float> result(k);
    bool ok = true;
    for (int it = 0; it < 4 && ok; ++it) {
        GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(add, result.data(), 0, ggml_nbytes(add));
        for (float f : result) {
            if (!(std::fabs(f - expected) < 0.01f * expected)) {
                std::fprintf(stderr, "iteration %d: expected %.3f, got %.3f\n", it, expected, f);
                ok = false;
                break;
            }
        }
    }
    ggml_backend_buffer_free(buffer);
    ggml_backend_free(backend);
    ggml_free(ctx);
    return ok ? 0 : 1;
}
