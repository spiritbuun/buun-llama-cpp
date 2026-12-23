#include "ggml-alloc.h"
#include "ggml-cpp.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

// Two PLAIN8 experts with different row values make routing to expert 1
// observable. Compare a scheduler copy against the same GPU-resident blob.
static std::vector<float> run(ggml_backend_t gpu, ggml_backend_t cpu, bool host, bool moe) {
    constexpr int k = 128, n = 128;
    const int slices = moe ? 2 : 1;
    ggml_fitq_blob_header hdr{};
    hdr.magic = GGML_FITQ_BLOB_MAGIC;
    hdr.version = 1;
    hdr.k = k;
    hdr.n = n;
    hdr.n_slices = slices;
    std::vector<uint8_t> blob(sizeof(hdr) + slices * sizeof(ggml_fitq_slice_desc));
    std::memcpy(blob.data(), &hdr, sizeof(hdr));
    for (int e = 0; e < slices; ++e) {
        ggml_fitq_slice_desc d{};
        d.code = GGML_FITQ_CODE_PLAIN8;
        d.rot_in = d.rot_out = 1;
        d.unit = 1.f;
        d.centre = 128.f;
        d.off_streams = blob.size();
        blob.resize(blob.size() + k * n, uint8_t(129 + e));
        d.off_s_row = blob.size();
        std::vector<ggml_fp16_t> scales(n, ggml_fp32_to_fp16(1.f));
        blob.resize(blob.size() + n * sizeof(scales[0]));
        std::memcpy(blob.data() + d.off_s_row, scales.data(), n * sizeof(scales[0]));
        std::memcpy(blob.data() + sizeof(hdr) + e * sizeof(d), &d, sizeof(d));
    }
    ggml_context_ptr weights(ggml_init({ggml_tensor_overhead(), nullptr, true}));
    auto * w = ggml_new_tensor_1d(weights.get(), GGML_TYPE_FITQ, blob.size());
    w->op_params[0] = k;
    w->op_params[1] = n;
    w->op_params[2] = slices;
    ggml_backend_buffer_ptr storage(ggml_backend_alloc_ctx_tensors(weights.get(), host ? cpu : gpu));
    GGML_ASSERT(storage);
    ggml_backend_buffer_set_usage(storage.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_tensor_set(w, blob.data(), 0, blob.size());
    ggml_context_ptr ctx(ggml_init({1 << 20, nullptr, true}));
    auto * x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, k, 1);
    auto * ids = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 2);
    ggml_set_input(x);
    ggml_set_input(ids);
    auto * y = moe ? ggml_mul_mat_id(ctx.get(), w, x, ids) : ggml_mul_mat(ctx.get(), w, x);
    GGML_ASSERT(!ggml_backend_supports_op(cpu, y) && ggml_backend_supports_op(gpu, y));
    auto * graph = ggml_new_graph_custom(ctx.get(), 32, false);
    ggml_build_forward_expand(graph, y);
    ggml_backend_t backends[] = {gpu, cpu};
    ggml_backend_sched_ptr sched(ggml_backend_sched_new(backends, nullptr, 2, 32, false, true));
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched.get(), graph));
    GGML_ASSERT(ggml_backend_sched_get_tensor_backend(sched.get(), y) == gpu);
    std::vector<float> xdata(k, 1.f);
    ggml_backend_tensor_set(x, xdata.data(), 0, ggml_nbytes(x));
    if (moe) {
        const int32_t route[] = {1, 0};
        ggml_backend_tensor_set(ids, route, 0, sizeof(route));
    }
    GGML_ASSERT(ggml_backend_sched_graph_compute(sched.get(), graph) == GGML_STATUS_SUCCESS);
    std::vector<float> out(ggml_nelements(y));
    ggml_backend_tensor_get(y, out.data(), 0, ggml_nbytes(y));
    GGML_ASSERT(std::all_of(out.begin(), out.end(), [](float v) { return std::isfinite(v); }));
    GGML_ASSERT(out[0] != 0.f && (!moe || out[0] != out[n]));
    return out;
}

int main() {
    if (!ggml_backend_cuda_get_device_count()) return 77;
    ggml_backend_ptr gpu(ggml_backend_cuda_init(0)), cpu(ggml_backend_cpu_init());
    ggml_context_ptr ctx(ggml_init({1 << 16, nullptr, true}));
    auto * table = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_FITQ_INT8ROW, ggml_blck_size(GGML_TYPE_FITQ_INT8ROW), 2);
    auto * row = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 1);
    GGML_ASSERT(ggml_backend_supports_op(cpu.get(), ggml_get_rows(ctx.get(), table, row)));
    for (bool moe : {false, true}) {
        const auto resident = run(gpu.get(), cpu.get(), false, moe);
        GGML_ASSERT(run(gpu.get(), cpu.get(), true, moe) == resident);
    }
}
