#include "ggml-alloc.h"
#include "ggml-backend-impl.h"
#include "ggml-cpp.h"
#include "ggml-cpu.h"
#include "ggml-impl.h"

#include <cstdio>
#include <map>
#include <set>
#include <vector>

// A pipelined scheduler rotates a reused graph through several copies of its split inputs. Backends
// replay a graph by its uid (CUDA graphs, RPC stored graphs, meta step graphs), so one uid must always
// come with the same input addresses. A CPU executor behind a non-host buffer type records them.
struct recording_device {
    ggml_backend_ptr backend{ggml_backend_cpu_init()};
    ggml_backend_device device = *backend->device;
    ggml_backend_buffer_type buft = *ggml_backend_cpu_buffer_type();
    enum ggml_status (*cpu_graph_compute)(ggml_backend_t, ggml_cgraph *) = backend->iface.graph_compute;
    std::map<uint64_t, const void *> uid_input;
    std::set<const void *> inputs;
    int violations = 0;

    recording_device() {
        device.context = this;
        device.iface.get_name = [](ggml_backend_dev_t) { return "test-copies"; };
        device.iface.get_type = [](ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_GPU; };
        device.iface.get_buffer_type = [](ggml_backend_dev_t d) { return &self(d).buft; };
        device.iface.supports_op = [](ggml_backend_dev_t, const ggml_tensor * t) {
            return t->op == GGML_OP_NONE || t->op == GGML_OP_SCALE;
        };
        device.iface.supports_buft = [](ggml_backend_dev_t d, ggml_backend_buffer_type_t b) {
            return b == &self(d).buft;
        };
        device.iface.offload_op = [](ggml_backend_dev_t, const ggml_tensor *) { return false; };
        buft.device = &device;
        buft.iface.get_name = [](ggml_backend_buffer_type_t) { return "test-copies"; };
        buft.iface.is_host = [](ggml_backend_buffer_type_t) { return false; };
        buft.iface.alloc_buffer = [](ggml_backend_buffer_type_t b, size_t size) {
            auto buffer = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size);
            if (buffer) {
                buffer->buft = b;
            }
            return buffer;
        };
        backend->device = &device;
        backend->iface.graph_compute = [](ggml_backend_t b, ggml_cgraph * cgraph) {
            auto & dev = self(b->device);
            const void * input = nullptr;
            for (int i = 0; i < cgraph->n_nodes && !input; ++i) {
                for (int j = 0; j < GGML_MAX_SRC && !input; ++j) {
                    const ggml_tensor * src = cgraph->nodes[i]->src[j];
                    if (src && (src->flags & GGML_TENSOR_FLAG_INPUT)) {
                        input = src->data;
                    }
                }
            }
            dev.inputs.insert(input);
            const auto seen = dev.uid_input.emplace(cgraph->uid, input);
            dev.violations += cgraph->uid != 0 && seen.first->second != input;
            return dev.cpu_graph_compute(b, cgraph);
        };
        ggml_backend_cpu_set_n_threads(backend.get(), 1);
    }

    static recording_device & self(ggml_backend_dev_t d) {
        return *static_cast<recording_device *>(d->context);
    }
};

static ggml_backend_meta_split_state mirrored(const ggml_tensor *, void *) {
    return { GGML_BACKEND_SPLIT_AXIS_MIRRORED, { 0 }, { 1 }, 1 };
}

// y = 2x on the CPU, z = 3y on backend; the graph is reused without a reset, so each evaluation of a
// pipelined scheduler runs on the next input copy
static int count_wrong(ggml_backend_t backend) {
    ggml_backend_ptr cpu(ggml_backend_cpu_init());
    ggml_backend_t backends[] = {backend, cpu.get()};
    ggml_backend_sched_ptr sched(ggml_backend_sched_new(backends, nullptr, 2, 64, true, true));

    ggml_context_ptr ctx(ggml_init({ggml_tensor_overhead() * 8 + ggml_graph_overhead_custom(64, false), nullptr, true}));
    auto * x = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 256);
    ggml_set_input(x);
    auto * y = ggml_scale(ctx.get(), x, 2.f);
    auto * z = ggml_scale(ctx.get(), y, 3.f);
    ggml_set_output(z);
    auto * graph = ggml_new_graph_custom(ctx.get(), 64, false);
    ggml_build_forward_expand(graph, z);
    ggml_backend_sched_set_tensor_backend(sched.get(), y, cpu.get());
    ggml_backend_sched_set_tensor_backend(sched.get(), z, backend);
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched.get(), graph));

    std::vector<float> input(256), output(256);
    int wrong = 0;
    for (int step = 0; step < 12; ++step) {
        for (size_t i = 0; i < input.size(); ++i) {
            input[i] = float(step * 1000 + int(i));
        }
        ggml_backend_tensor_set(x, input.data(), 0, input.size() * sizeof(float));
        GGML_ASSERT(ggml_backend_sched_graph_compute(sched.get(), graph) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(z, output.data(), 0, output.size() * sizeof(float));
        for (size_t i = 0; i < output.size(); ++i) {
            wrong += output[i] != 6.f * input[i];
        }
    }
    return wrong;
}

int main() {
    recording_device device;
    const int wrong = count_wrong(device.backend.get());
    const bool ok = wrong == 0 && device.violations == 0 && device.inputs.size() > 1;
    printf("sched-copies: input copies=%zu uids=%zu uid reused with another input=%d wrong=%d %s\n",
            device.inputs.size(), device.uid_input.size(), device.violations, wrong, ok ? "OK" : "FAIL");

    // meta shards keep the source pointers they were built with
    ggml_backend_dev_t cpu_devs[] = {ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU)};
    ggml_backend_ptr meta(ggml_backend_dev_init(ggml_backend_meta_device(cpu_devs, 2, mirrored, nullptr), nullptr));
    const int meta_wrong = count_wrong(meta.get());
    printf("sched-copies meta: wrong=%d %s\n", meta_wrong, meta_wrong == 0 ? "OK" : "FAIL");
    return ok && meta_wrong == 0 ? 0 : 1;
}
