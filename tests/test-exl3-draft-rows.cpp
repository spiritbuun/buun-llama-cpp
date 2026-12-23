#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"

#include <algorithm>
#include <cstdint>
#include <vector>

// A wrapped OOV ring writes out of order; unselected rows must survive intact.
int main() {
    if (!ggml_backend_cuda_get_device_count()) {
        return 77;
    }
    auto backend = ggml_backend_cuda_init(0);
    auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
    using extract_t = bool (*)(const void *, int, const void *, const void *, int64_t, int64_t,
                               const int32_t *, const int32_t *, int64_t, void *, int, int64_t);
    auto extract = (extract_t) ggml_backend_reg_get_proc_address(reg, "ggml_cuda_exl3_extract_rows_v2");
    GGML_ASSERT(extract);
    for (auto type : {GGML_TYPE_Q4_0, GGML_TYPE_Q8_0}) {
        auto ctx = ggml_init({8 * ggml_tensor_overhead(), nullptr, true});
        auto w = ggml_new_tensor_2d(ctx, ggml_exl3_type(6, 2), 128, 256);
        auto s = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, 256);
        auto d = ggml_new_tensor_2d(ctx, type, 128, 3);
        auto buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        GGML_ASSERT(buf);
        std::vector<uint8_t> weights(ggml_nbytes(w));
        uint32_t rng = 42;
        for (auto & b : weights) {
            rng = rng * 1664525u + 1013904223u;
            b = rng >> 24;
        }
        ggml_backend_tensor_set(w, weights.data(), 0, weights.size());
        std::vector<uint16_t> ones(256, 0x3c00);
        ggml_backend_tensor_set(s, ones.data(), 0, ones.size() * sizeof(ones[0]));
        auto run = [&](const int32_t * src, const int32_t * dst, int count) {
            return extract(w->data, w->type, s->data, s->data, 128, 256, src, dst, count, d->data, type, 3);
        };
        int32_t src[] = {130, 1, 129}, slots[] = {2, 0};
        GGML_ASSERT(run(src, nullptr, 3));
        std::vector<uint8_t> ref(ggml_nbytes(d)), got(ref.size()), want(ref.size(), 0xa5);
        ggml_backend_tensor_get(d, ref.data(), 0, ref.size());
        ggml_backend_tensor_set(d, want.data(), 0, want.size());
        int32_t invalid[] = {2, 3};
        GGML_ASSERT(!run(src, invalid, 2));
        ggml_backend_tensor_get(d, got.data(), 0, got.size());
        GGML_ASSERT(got == want);
        GGML_ASSERT(run(src, slots, 2));
        const size_t row = ref.size() / 3;
        std::copy_n(ref.data(), row, want.data() + 2 * row);
        std::copy_n(ref.data() + row, row, want.data());
        ggml_backend_tensor_get(d, got.data(), 0, got.size());
        GGML_ASSERT(got == want);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    ggml_backend_free(backend);
}
