#include "ggml.h"
#include "ggml-impl.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-backend-meta-step-cache.h"
#include "ggml-alloc.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <cassert>
#include <charconv>
#include <cinttypes>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <new>
#include <set>
#include <string>
#include <system_error>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(_MSC_VER) && (defined(_M_IX86) || defined(_M_X64))
#include <immintrin.h>
#endif

static inline void ggml_meta_cpu_pause() {
#if defined(_MSC_VER) && (defined(_M_IX86) || defined(_M_X64))
    _mm_pause();
#elif defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    asm volatile("yield");
#endif
}
#include <thread>
#include <functional>
#include <unordered_map>
#include <unordered_set>
#include <mutex>
#include <condition_variable>
#include <atomic>

struct ggml_backend_meta_device;
struct ggml_backend_meta_buffer_type;
struct ggml_backend_meta_buffer;
struct ggml_backend_meta;

const char * ggml_backend_meta_split_axis_name(enum ggml_backend_meta_split_axis split_axis) {
    switch (split_axis) {
        case GGML_BACKEND_SPLIT_AXIS_0:
            return "0";
        case GGML_BACKEND_SPLIT_AXIS_1:
            return "1";
        case GGML_BACKEND_SPLIT_AXIS_2:
            return "2";
        case GGML_BACKEND_SPLIT_AXIS_3:
            return "3";
        case GGML_BACKEND_SPLIT_AXIS_MIRRORED:
            return "MIRRORED";
        case GGML_BACKEND_SPLIT_AXIS_PARTIAL:
            return "PARTIAL";
        case GGML_BACKEND_SPLIT_AXIS_DISJOINT:
            return "DISJOINT";
        case GGML_BACKEND_SPLIT_AXIS_NONE:
            return "NONE";
        case GGML_BACKEND_SPLIT_AXIS_UNKNOWN:
            return "UNKNOWN";
        default:
            GGML_ABORT("fatal error");
    }
}

//
// meta backend device
//

struct ggml_backend_meta_device_context {
    std::vector<ggml_backend_dev_t>     simple_devs;
    ggml_backend_meta_get_split_state_t get_split_state;
    void *                              get_split_state_ud;

    std::string name;
    std::string description;

    ggml_backend_meta_device_context(
            std::vector<ggml_backend_dev_t> simple_devs, ggml_backend_meta_get_split_state_t get_split_state, void * get_split_state_ud) :
            simple_devs(std::move(simple_devs)), get_split_state(get_split_state), get_split_state_ud(get_split_state_ud) {
        name        = std::string("Meta(");
        description = std::string("Meta(");
        for (size_t i = 0; i < this->simple_devs.size(); i++) {
            if (i > 0) {
                name        += ",";
                description += ",";
            }
            name        += ggml_backend_dev_name       (this->simple_devs[i]);
            description += ggml_backend_dev_description(this->simple_devs[i]);
        }
        name        += ")";
        description += ")";
    }

    bool operator<(const ggml_backend_meta_device_context & other) const {
        return std::tie(simple_devs, get_split_state, get_split_state_ud)
            < std::tie(other.simple_devs, other.get_split_state, other.get_split_state_ud);
    }
};

// The model's name-based split rule for t, as registered on the meta device dev.
static ggml_backend_meta_split_state ggml_backend_meta_user_split_state(ggml_backend_dev_t dev, const ggml_tensor * t) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * dev_ctx = (const ggml_backend_meta_device_context *) dev->context;
    return dev_ctx->get_split_state(t, dev_ctx->get_split_state_ud);
}

static ggml_backend_dev_t ggml_backend_meta_buffer_device(ggml_backend_buffer_t buf) {
    return ggml_backend_buft_get_device(ggml_backend_buffer_get_type(buf));
}

static const char * ggml_backend_meta_device_get_name(ggml_backend_dev_t dev) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;
    return meta_dev_ctx->name.c_str();
}

static const char * ggml_backend_meta_device_get_description(ggml_backend_dev_t dev) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;
    return meta_dev_ctx->description.c_str();
}

static void ggml_backend_meta_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;
    *free  = 0;
    *total = 0;
    for (ggml_backend_dev_t dev : meta_dev_ctx->simple_devs) {
        size_t tmp_free, tmp_total;
        ggml_backend_dev_memory(dev, &tmp_free, &tmp_total);
        *free  += tmp_free;
        *total += tmp_total;
    }
}

static enum ggml_backend_dev_type ggml_backend_meta_device_get_type(ggml_backend_dev_t dev) {
    return GGML_BACKEND_DEVICE_TYPE_META;

    GGML_UNUSED(dev);
}

static void ggml_backend_meta_device_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;

    // TODO replace placeholders
    props->name        = ggml_backend_meta_device_get_name(dev);
    props->description = ggml_backend_meta_device_get_description(dev);
    props->type        = ggml_backend_meta_device_get_type(dev);
    props->device_id   = 0;

    ggml_backend_meta_device_get_memory(dev, &props->memory_free, &props->memory_total);

    props->caps = {
        /* .async                 = */ true,
        /* .host_buffer           = */ false, // Not implemented.
        /* .buffer_from_host_ptr  = */ false, // Not implemented.
        /* .events                = */ false, // Not implemented.
        /* .mmap_support          = */ true,
    };
    for (ggml_backend_dev_t simple_dev : meta_dev_ctx->simple_devs) {
        ggml_backend_dev_props tmp_props;
        ggml_backend_dev_get_props(simple_dev, &tmp_props);
        props->caps.async                = props->caps.async                && tmp_props.caps.async;
        props->caps.host_buffer          = props->caps.host_buffer          && tmp_props.caps.host_buffer;
        props->caps.buffer_from_host_ptr = props->caps.buffer_from_host_ptr && tmp_props.caps.buffer_from_host_ptr;
        props->caps.events               = props->caps.events               && tmp_props.caps.events;
        props->caps.mmap_support         = props->caps.mmap_support         && tmp_props.caps.mmap_support;
    }
}

static ggml_backend_t ggml_backend_meta_device_init_backend(ggml_backend_dev_t dev, const char * params);

static ggml_backend_buffer_type_t ggml_backend_meta_device_get_buffer_type(ggml_backend_dev_t dev);

static ggml_backend_buffer_type_t ggml_backend_meta_device_get_host_buffer_type(ggml_backend_dev_t dev);

static bool ggml_backend_meta_device_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    if (ggml_flash_attn_ext_has_bias(op)) {
        return false;
    }

    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;
    return std::all_of(meta_dev_ctx->simple_devs.begin(), meta_dev_ctx->simple_devs.end(),
        [op](ggml_backend_dev_t simple_dev) { return ggml_backend_dev_supports_op(simple_dev, op); });
}

// Host-weight expert matmuls (CPU-resident experts during prefill) are offloaded when every simple
// device would offload them; calculate_split_state gives the scheduler's weight copy the weight's
// expert split, found by name. Dense weights, sidecar operands (src[3]+, e.g. EXL3 scales) and copy
// names that GGML_MAX_NAME would truncate have no split rule for their copy, so they stay on the host.
static bool ggml_backend_meta_device_offload_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;
    if (op->op != GGML_OP_MUL_MAT_ID || op->src[3] != nullptr) {
        return false;
    }
    // The copy is named "Meta(<dev>,<dev>...)#<weight>#<n>", as the meta backend names itself. Size the
    // weight as the layer's longest expert name, so gate/up/down of one layer all offload or none do.
    const char * weight = op->src[0]->name;
    const char * ffn    = strstr(weight, "ffn_");
    size_t name_len = strlen("Meta()") + meta_dev_ctx->simple_devs.size() - 1 + strlen("##0") +
        (ffn ? size_t(ffn - weight) + strlen("ffn_gate_up_exps.weight") : strlen(weight));
    for (ggml_backend_dev_t simple_dev : meta_dev_ctx->simple_devs) {
        name_len += strlen(ggml_backend_dev_name(simple_dev));
    }
    if (name_len >= GGML_MAX_NAME) {
        return false;
    }
    return std::all_of(meta_dev_ctx->simple_devs.begin(), meta_dev_ctx->simple_devs.end(),
        [op](ggml_backend_dev_t simple_dev) { return ggml_backend_dev_offload_op(simple_dev, op); });
}

static bool ggml_backend_meta_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    ggml_backend_dev_t dev_buft = ggml_backend_buft_get_device(buft);
    if (!ggml_backend_dev_is_meta(dev_buft)) {
        return false;
    }
    const ggml_backend_meta_device_context * meta_dev_ctx      = (const ggml_backend_meta_device_context *) dev->context;
    const ggml_backend_meta_device_context * meta_buft_dev_ctx = (const ggml_backend_meta_device_context *) dev_buft->context;
    if (meta_dev_ctx->simple_devs.size() != meta_buft_dev_ctx->simple_devs.size()) {
        return false;
    }
    for (size_t i = 0; i < meta_dev_ctx->simple_devs.size(); i++) {
        if (meta_dev_ctx->simple_devs[i] != meta_buft_dev_ctx->simple_devs[i]) {
            return false;
        }
    }
    return true;
}

static const ggml_backend_device_i ggml_backend_meta_device_iface = {
    /* .get_name             = */ ggml_backend_meta_device_get_name,
    /* .get_description      = */ ggml_backend_meta_device_get_description,
    /* .get_memory           = */ ggml_backend_meta_device_get_memory,
    /* .get_type             = */ ggml_backend_meta_device_get_type,
    /* .get_props            = */ ggml_backend_meta_device_get_props,
    /* .init_backend         = */ ggml_backend_meta_device_init_backend,
    /* .get_buffer_type      = */ ggml_backend_meta_device_get_buffer_type,
    /* .get_host_buffer_type = */ ggml_backend_meta_device_get_host_buffer_type,
    /* .buffer_from_host_ptr = */ nullptr,
    /* .supports_op          = */ ggml_backend_meta_device_supports_op,
    /* .supports_buft        = */ ggml_backend_meta_device_supports_buft,
    /* .offload_op           = */ ggml_backend_meta_device_offload_op,
    /* .event_new            = */ nullptr,
    /* .event_free           = */ nullptr,
    /* .event_synchronize    = */ nullptr,
};

bool ggml_backend_dev_is_meta(ggml_backend_dev_t dev) {
    return dev != nullptr && dev->iface.get_name == ggml_backend_meta_device_iface.get_name;
}

size_t ggml_backend_meta_dev_n_devs(ggml_backend_dev_t meta_dev) {
    GGML_ASSERT(ggml_backend_dev_is_meta(meta_dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) meta_dev->context;
    return meta_dev_ctx->simple_devs.size();
}

ggml_backend_dev_t ggml_backend_meta_dev_simple_dev(ggml_backend_dev_t meta_dev, size_t index) {
    GGML_ASSERT(ggml_backend_dev_is_meta(meta_dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) meta_dev->context;
    GGML_ASSERT(index < meta_dev_ctx->simple_devs.size());
    return meta_dev_ctx->simple_devs[index];
}

ggml_backend_dev_t ggml_backend_meta_device(
        ggml_backend_dev_t * devs, size_t n_devs, ggml_backend_meta_get_split_state_t get_split_state, void * get_split_state_ud) {
    GGML_ASSERT(n_devs <= GGML_BACKEND_META_MAX_DEVICES);
    // TODO: this is not thread-safe - needs to be fixed
    static std::vector<std::unique_ptr<ggml_backend_meta_device_context>>         ctxs;
    static std::map<ggml_backend_meta_device_context, struct ggml_backend_device> meta_devs;

    std::vector<ggml_backend_dev_t> simple_devs;
    simple_devs.reserve(n_devs);
    for (size_t i = 0; i < n_devs; i++) {
        simple_devs.push_back(devs[i]);
    }
    ggml_backend_meta_device_context ctx(simple_devs, get_split_state, get_split_state_ud);

    {
        auto it = meta_devs.find(ctx);
        if (it != meta_devs.end()) {
            return &it->second;
        }
    }
    ctxs.push_back(std::make_unique<ggml_backend_meta_device_context>(ctx));

    struct ggml_backend_device meta_dev = {
        /*iface  =*/ ggml_backend_meta_device_iface,
        /*reg    =*/ nullptr,
        /*ctx    =*/ ctxs.back().get(),
    };

    auto result = meta_devs.emplace(*ctxs.back(), meta_dev);
    return &result.first->second;
}

//
// meta backend buffer type
//

struct ggml_backend_meta_buffer_type_context {
    std::vector<ggml_backend_buffer_type_t> simple_bufts;

    std::string name;

    ggml_backend_meta_buffer_type_context(std::vector<ggml_backend_buffer_type_t> simple_bufts) : simple_bufts(std::move(simple_bufts)) {
        name = "Meta(";
        for (size_t i = 0; i < this->simple_bufts.size(); i++) {
            if (i > 0) {
                name += ",";
            }
            name += ggml_backend_buft_name(this->simple_bufts[i]);
        }
        name += ")";
    }

    bool operator<(const ggml_backend_meta_buffer_type_context & other) const {
        return simple_bufts < other.simple_bufts;
    }
};

size_t ggml_backend_meta_buft_n_bufts(ggml_backend_buffer_type_t meta_buft) {
    GGML_ASSERT(ggml_backend_buft_is_meta(meta_buft));
    const ggml_backend_meta_buffer_type_context * meta_buft_ctx = (const ggml_backend_meta_buffer_type_context *) meta_buft->context;
    return meta_buft_ctx->simple_bufts.size();
}

static const char * ggml_backend_meta_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(ggml_backend_buft_is_meta(buft));
    const ggml_backend_meta_buffer_type_context * meta_buft_ctx = (const ggml_backend_meta_buffer_type_context *) buft->context;
    return meta_buft_ctx->name.c_str();
}

ggml_backend_buffer_type_t ggml_backend_meta_buft_simple_buft(ggml_backend_buffer_type_t meta_buft, size_t index) {
    GGML_ASSERT(ggml_backend_buft_is_meta(meta_buft));
    const ggml_backend_meta_buffer_type_context * meta_buft_ctx = (const ggml_backend_meta_buffer_type_context *) meta_buft->context;
    GGML_ASSERT(index < meta_buft_ctx->simple_bufts.size());
    return meta_buft_ctx->simple_bufts[index];
}

static ggml_backend_buffer_t ggml_backend_meta_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size);

static ggml_backend_buffer_t ggml_backend_meta_buffer_type_alloc_buffer_n(ggml_backend_buffer_type_t buft, ggml_tensor ** tensors, int n_tensors);

static size_t ggml_backend_meta_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    const size_t n_simple_bufts = ggml_backend_meta_buft_n_bufts(buft);
    size_t max_alignment = 1;
    for (size_t i = 0; i < n_simple_bufts; i++) {
        const size_t alignment = ggml_backend_buft_get_alignment(ggml_backend_meta_buft_simple_buft(buft, i));
        max_alignment = std::max(max_alignment, alignment);
        GGML_ASSERT(max_alignment % alignment == 0);
    }
    return max_alignment;
}

static size_t ggml_backend_meta_buffer_type_get_max_size(ggml_backend_buffer_type_t buft) {
    const size_t n_simple_bufts = ggml_backend_meta_buft_n_bufts(buft);
    size_t max_size = SIZE_MAX;
    for (size_t i = 0; i < n_simple_bufts; i++) {
        max_size = std::min(max_size, ggml_backend_buft_get_max_size(ggml_backend_meta_buft_simple_buft(buft, i)));
    }
    return max_size;
}

static size_t ggml_backend_meta_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    const size_t n_simple_bufts = ggml_backend_meta_buft_n_bufts(buft);
    size_t max_alloc_size = 0;
    for (size_t i = 0; i < n_simple_bufts; i++) {
        const size_t alloc_size = ggml_backend_buft_get_alloc_size(ggml_backend_meta_buft_simple_buft(buft, i), tensor);
        max_alloc_size = std::max(max_alloc_size, alloc_size);
    }
    return max_alloc_size;
}

// Shape of simple buffer j's shard of a tensor split along ss.axis (0 <= axis < GGML_MAX_DIMS).
static void ggml_backend_meta_shard_shape(const ggml_tensor * tensor, const ggml_backend_meta_split_state & ss,
        size_t n_bufs, size_t j, int64_t ne[GGML_MAX_DIMS], size_t nb[GGML_MAX_DIMS]) {
    ne[ss.axis] = 0;
    for (size_t s = 0; s < ss.n_segments; s++) {
        ne[ss.axis] += ss.ne[s*n_bufs + j] * ss.nr[s];
    }
    for (int i = 0; i < GGML_MAX_DIMS; i++) {
        if (tensor->nb[i] > tensor->nb[ss.axis]) {
            nb[i] = tensor->nb[i] * ne[ss.axis]/tensor->ne[ss.axis];
        }
    }
}

// Total bytes across all simple buffers, as ggml_backend_meta_alloc_tensors_ext would place them:
// a mirrored tensor costs a full copy per device, a split tensor one shard per device.
// Sized from the registered split rules (statically allocated tensors are leaves); a tensor without
// a rule keeps the max-over-devices size.
static size_t ggml_backend_meta_buffer_type_get_alloc_size_n(ggml_backend_buffer_type_t buft, ggml_tensor ** tensors, int n_tensors) {
    const size_t n_simple_bufts = ggml_backend_meta_buft_n_bufts(buft);
    const ggml_backend_meta_device_context * dev_ctx = (const ggml_backend_meta_device_context *) ggml_backend_buft_get_device(buft)->context;

    // an empty shard still gets the child's padding, unless every shard on that device is empty
    std::vector<size_t> sizes(n_simple_bufts, 0);
    std::vector<bool> any_nonzero(n_simple_bufts, false);
    for (int i = 0; i < n_tensors; i++) {
        const ggml_tensor * t = tensors[i];
        if (t->data != nullptr || t->view_src != nullptr || ggml_nelements(t) == 0) {
            continue;
        }
        const ggml_backend_meta_split_state ss = dev_ctx->get_split_state(t, dev_ctx->get_split_state_ud);
        for (size_t j = 0; j < n_simple_bufts; j++) {
            ggml_backend_buffer_type_t simple_buft = ggml_backend_meta_buft_simple_buft(buft, j);
            size_t size;
            if (ss.axis >= 0 && ss.axis < GGML_MAX_DIMS) {
                ggml_tensor shard = *t;
                ggml_backend_meta_shard_shape(t, ss, n_simple_bufts, j, shard.ne, shard.nb);
                any_nonzero[j] = any_nonzero[j] || ggml_nelements(&shard) != 0;
                size = ggml_backend_buft_get_alloc_size(simple_buft, &shard);
            } else if (ss.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED || ss.axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL) {
                any_nonzero[j] = true;
                size = ggml_backend_buft_get_alloc_size(simple_buft, t);
            } else {
                any_nonzero[j] = any_nonzero[j] || j == 0;
                size = j == 0 ? ggml_backend_meta_buffer_type_get_alloc_size(buft, t) : 0;
            }
            sizes[j] += GGML_PAD(size, ggml_backend_buft_get_alignment(simple_buft));
        }
    }
    size_t total = 0;
    for (size_t j = 0; j < n_simple_bufts; j++) {
        total += any_nonzero[j] ? sizes[j] : 0;
    }
    return total;
}

static bool ggml_backend_meta_buffer_type_is_host(ggml_backend_buffer_type_t buft) {
    const size_t n_simple_bufts = ggml_backend_meta_buft_n_bufts(buft);
    for (size_t i = 0; i < n_simple_bufts; i++) {
        if (!ggml_backend_buft_is_host(ggml_backend_meta_buft_simple_buft(buft, i))) {
            return false;
        }
    }
    return true;
}

static const struct ggml_backend_buffer_type_i ggml_backend_meta_buffer_type_iface = {
    /* .get_name            = */ ggml_backend_meta_buffer_type_get_name,
    /* .alloc_buffer        = */ ggml_backend_meta_buffer_type_alloc_buffer,
    /* .alloc_buffer_n      = */ ggml_backend_meta_buffer_type_alloc_buffer_n,
    /* .get_alignment       = */ ggml_backend_meta_buffer_type_get_alignment,
    /* .get_max_size        = */ ggml_backend_meta_buffer_type_get_max_size,
    /* .get_alloc_size      = */ ggml_backend_meta_buffer_type_get_alloc_size,
    /* .get_alloc_size_n    = */ ggml_backend_meta_buffer_type_get_alloc_size_n,
    /* .is_host             = */ ggml_backend_meta_buffer_type_is_host,
};

bool ggml_backend_buft_is_meta(ggml_backend_buffer_type_t buft) {
    return buft != nullptr && buft->iface.get_name == ggml_backend_meta_buffer_type_iface.get_name;
}

static ggml_backend_buffer_type_t ggml_backend_meta_device_get_buffer_type(ggml_backend_dev_t dev) {
    static std::map<ggml_backend_dev_t, struct ggml_backend_buffer_type> meta_bufts;
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    {
        auto it = meta_bufts.find(dev);
        if (it != meta_bufts.end()) {
            return &it->second;
        }
    }

    const size_t n_devs = ggml_backend_meta_dev_n_devs(dev);
    std::vector<ggml_backend_buffer_type_t> simple_bufts;
    simple_bufts.reserve(n_devs);
    for (size_t i = 0; i < n_devs; i++) {
        simple_bufts.push_back(ggml_backend_dev_buffer_type(ggml_backend_meta_dev_simple_dev(dev, i)));
    }
    ggml_backend_meta_buffer_type_context * buft_ctx = new ggml_backend_meta_buffer_type_context(simple_bufts);

    struct ggml_backend_buffer_type meta_buft = {
        /*iface  =*/ ggml_backend_meta_buffer_type_iface,
        /*device =*/ dev,
        /*ctx    =*/ buft_ctx,
    };
    auto result = meta_bufts.emplace(dev, meta_buft);
    return &result.first->second;
}

static ggml_backend_buffer_type_t ggml_backend_meta_device_get_host_buffer_type(ggml_backend_dev_t dev) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;

    ggml_backend_buffer_type_t host_buft = nullptr;
    for (ggml_backend_dev_t simple_dev : meta_dev_ctx->simple_devs) {
        ggml_backend_buffer_type_t simple_host_buft = ggml_backend_dev_host_buffer_type(simple_dev);
        if (simple_host_buft == nullptr) {
            return nullptr;
        }
        if (host_buft == nullptr) {
            host_buft = simple_host_buft;
        } else if (host_buft != simple_host_buft) {
            // if different simple devices have different host buffer types,
            // we cannot provide a single host buffer type for the meta device
            return nullptr;
        }
    }
    return host_buft;
}

//
// meta backend buffer
//

// Container to hold the tensor slices per simple ggml backend buffer.
struct ggml_backend_meta_simple_tensor_container {
    std::vector<ggml_context_ptr> ctxs;
    std::vector<ggml_context_ptr> full; // filled chunks, kept until the next clear
    size_t mem_size = 0;
    uint64_t gen = 0; // allocation of the owning graph these shards belong to
    std::map<const ggml_tensor *, std::vector<ggml_tensor *>> simple_tensors;

    ggml_backend_meta_simple_tensor_container(const ggml_init_params & params, const int n_simple) : mem_size(params.mem_size) {
        ctxs.reserve(n_simple);
        for (int i = 0; i < n_simple; i++) {
            ctxs.emplace_back(ggml_init(params));
        }
    }
    ggml_backend_meta_simple_tensor_container() {}

    ggml_context * ctx(size_t j) {
        ggml_context * c = ctxs[j].get();
        if (ggml_get_mem_size(c) - ggml_used_mem(c) < ggml_tensor_overhead()) {
            full.push_back(std::move(ctxs[j]));
            ctxs[j].reset(ggml_init({ mem_size, nullptr, true }));
        }
        return ctxs[j].get();
    }

    void clear() {
        for (ggml_context_ptr & c : ctxs) {
            ggml_reset(c.get());
        }
        full.clear();
        simple_tensors.clear();
    }
};

// Externally created views (and compute tensors) need shards too. They belong to the graph being allocated,
// so they are kept per owner = (scheduler, graph slot) and dropped when that owner allocates again: graphs
// parked in other slots, or allocated by another scheduler on the same weights, keep theirs.
static thread_local uint64_t meta_cur_owner = 0;
static std::mutex meta_owner_mutex;
static std::unordered_map<uint64_t, uint64_t> meta_owner_gens;
static uint64_t meta_owner_next_gen = 1;

static_assert(GGML_SCHED_MAX_GRAPH_SLOTS <= 16, "owner keys pack the slot into 4 bits");

static uint64_t ggml_backend_meta_owner_key(const void * sched, int slot) {
    return ((uint64_t) (uintptr_t) sched << 4) | (uint64_t) slot;
}

static uint64_t ggml_backend_meta_owner_gen(uint64_t owner) {
    std::lock_guard<std::mutex> lock(meta_owner_mutex);
    auto it = meta_owner_gens.find(owner);
    return it == meta_owner_gens.end() ? 0 : it->second;
}

void ggml_backend_meta_set_graph_owner(const void * sched, int slot, bool realloc) {
    GGML_ASSERT(slot >= 0 && slot < GGML_SCHED_MAX_GRAPH_SLOTS);
    meta_cur_owner = ggml_backend_meta_owner_key(sched, slot);
    std::lock_guard<std::mutex> lock(meta_owner_mutex);
    // every current owner has a nonzero generation, so a container never matches a forgotten one
    auto it = meta_owner_gens.find(meta_cur_owner);
    if (realloc || it == meta_owner_gens.end()) {
        meta_owner_gens[meta_cur_owner] = meta_owner_next_gen++;
    }
}

void ggml_backend_meta_forget_graph_owner(const void * sched) {
    std::lock_guard<std::mutex> lock(meta_owner_mutex);
    for (int slot = 0; slot < GGML_SCHED_MAX_GRAPH_SLOTS; slot++) {
        // a missing owner has generation 0, which no container holds, so its shards are never found again
        meta_owner_gens.erase(ggml_backend_meta_owner_key(sched, slot));
    }
}

struct ggml_backend_meta_buffer_context {
    ggml_backend_meta_simple_tensor_container stc_static;
    std::unordered_map<uint64_t, ggml_backend_meta_simple_tensor_container> stc_owned;
    ggml_init_params params_owned;
    std::vector<ggml_backend_buffer_ptr> bufs;

    // FIXME
    // The size of the split state cache is unbounded and can theoretically grow infinitely large.
    // However, it is also expensive to build and clearing it on every rebuild in ggml_backend_meta_graph_compute is too expensive.
    static constexpr size_t nbtc = GGML_TENSOR_SIZE - sizeof(ggml_tensor::padding);
    std::map<std::pair<const ggml_tensor *, bool>, std::pair<ggml_backend_meta_split_state, char[nbtc]>> split_state_cache;

    int debug;

    ggml_backend_meta_buffer_context(
            ggml_backend_meta_simple_tensor_container & stc_static,
            const ggml_init_params & params_owned,
            const std::vector<ggml_backend_buffer_t> & bufs)
            : stc_static(std::move(stc_static)), params_owned(params_owned) {
        this->bufs.reserve(bufs.size());
        for (ggml_backend_buffer_t buf : bufs) {
            this->bufs.emplace_back(buf);
        }
        const char * GGML_META_DEBUG = getenv("GGML_META_DEBUG");
        debug = GGML_META_DEBUG ? atoi(GGML_META_DEBUG) : 0;
    }

    // static shards first, then the current owner's, then those of any other owner whose graph is still allocated
    const std::vector<ggml_tensor *> * find_simple_tensors(const ggml_tensor * tensor) {
        auto it = stc_static.simple_tensors.find(tensor);
        if (it != stc_static.simple_tensors.end()) {
            return &it->second;
        }
        auto find_owned = [&](uint64_t owner, ggml_backend_meta_simple_tensor_container & stc) -> const std::vector<ggml_tensor *> * {
            if (stc.gen != ggml_backend_meta_owner_gen(owner)) {
                return nullptr;
            }
            auto it_owned = stc.simple_tensors.find(tensor);
            return it_owned == stc.simple_tensors.end() ? nullptr : &it_owned->second;
        };
        auto cur = stc_owned.find(meta_cur_owner);
        if (cur != stc_owned.end()) {
            if (const auto * found = find_owned(cur->first, cur->second)) {
                return found;
            }
        }
        for (auto & [owner, stc] : stc_owned) {
            if (owner == meta_cur_owner) {
                continue;
            }
            if (const auto * found = find_owned(owner, stc)) {
                return found;
            }
        }
        return nullptr;
    }

    // the current owner's container, emptied first if that owner allocated a new graph since it was filled
    ggml_backend_meta_simple_tensor_container & owned_container() {
        auto it = stc_owned.find(meta_cur_owner);
        if (it == stc_owned.end()) {
            // recycle the container of an owner that reallocated or was freed, so freed schedulers do not accumulate
            for (auto stale = stc_owned.begin(); stale != stc_owned.end(); ++stale) {
                if (stale->second.gen != ggml_backend_meta_owner_gen(stale->first)) {
                    auto node = stc_owned.extract(stale);
                    node.key() = meta_cur_owner;
                    node.mapped().clear();
                    node.mapped().gen = ggml_backend_meta_owner_gen(meta_cur_owner);
                    it = stc_owned.insert(std::move(node)).position;
                    break;
                }
            }
        }
        if (it == stc_owned.end()) {
            it = stc_owned.emplace(meta_cur_owner, ggml_backend_meta_simple_tensor_container(params_owned, (int) bufs.size())).first;
        }
        const uint64_t gen = ggml_backend_meta_owner_gen(meta_cur_owner);
        if (it->second.gen != gen) {
            it->second.clear();
            it->second.gen = gen;
        }
        return it->second;
    }
};

static void ggml_backend_meta_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(buffer));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) buffer->context;
    delete buf_ctx;
}

size_t ggml_backend_meta_buffer_n_bufs(ggml_backend_buffer_t meta_buf) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(meta_buf));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) meta_buf->context;
    return buf_ctx->bufs.size();
}

ggml_backend_buffer_t ggml_backend_meta_buffer_simple_buffer(ggml_backend_buffer_t meta_buf, size_t index) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(meta_buf));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) meta_buf->context;
    GGML_ASSERT(index < buf_ctx->bufs.size());
    return buf_ctx->bufs[index].get();
}

struct ggml_tensor * ggml_backend_meta_buffer_simple_tensor(const struct ggml_tensor * tensor, size_t index) {
    if (!ggml_backend_buffer_is_meta(tensor->buffer)) {
        GGML_ABORT("tensor '%s' (%s) lives in buffer '%s', not a meta buffer", tensor->name, ggml_op_desc(tensor),
            tensor->buffer ? ggml_backend_buffer_name(tensor->buffer) : "(none)");
    }
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) tensor->buffer->context;
    GGML_ASSERT(index < buf_ctx->bufs.size());

    const std::vector<ggml_tensor *> * simple_tensors = buf_ctx->find_simple_tensors(tensor);
    return simple_tensors ? (*simple_tensors)[index] : nullptr;
}

static bool ggml_backend_meta_split_state_has_sources(const ggml_tensor * tensor) {
    return ggml_nelements(tensor) != 0 &&
        (ggml_backend_buffer_get_usage(tensor->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE || tensor->view_src != nullptr);
}

static const ggml_tensor * ggml_backend_meta_split_state_source(const ggml_tensor * tensor, size_t i) {
    // ggml_view_tensor is an OP_NONE full view, not an operation with src[0].
    // Resolve it through the iterative dependency stack too.
    if (tensor->op == GGML_OP_NONE && tensor->view_src != nullptr) {
        return i == 0 ? tensor->view_src : nullptr;
    }
    return tensor->src[i];
}

static struct ggml_backend_meta_split_state ggml_backend_meta_calculate_split_state(
        const struct ggml_tensor * tensor, bool assume_sync, const std::vector<ggml_backend_meta_split_state> & src_ss) {
    // FIXME Currently this function preserves/erases the information in n_segments and nr in an inconsistent way.
    // Since the operations in question are developed specifically for llama.cpp this currently does not manifest as a bug there.
    // However, in a broader ggml context with arbitrary ggml graphs this can lead to unexpected results.
    const size_t n_bufs = ggml_backend_meta_buffer_n_bufs(tensor->buffer);

    auto split_states_equal = [&](const ggml_backend_meta_split_state & a, const ggml_backend_meta_split_state & b) -> bool {
        if (a.axis != b.axis) {
            return false;
        }
        for (size_t j = 0; j < n_bufs; j++) {
            int64_t sum_a = 0;
            for (size_t s = 0; s < a.n_segments; s++) {
                sum_a += a.ne[s*n_bufs + j] * a.nr[s];
            }
            int64_t sum_b = 0;
            for (size_t s = 0; s < b.n_segments; s++) {
                sum_b += b.ne[s*n_bufs + j] * b.nr[s];
            }
            if (sum_a != sum_b) {
                return false;
            }
        }
        return true;
    };

    auto handle_generic = [&](const std::vector<ggml_backend_meta_split_state> & src_ss, bool scalar_only) -> ggml_backend_meta_split_state {
        ggml_backend_meta_split_state ret = {GGML_BACKEND_SPLIT_AXIS_NONE, {0}, {1}, 1};
        for (size_t i = 0; i < GGML_MAX_SRC; i++) {
            if (tensor->src[i] == nullptr || tensor->src[i] == tensor) {
                continue;
            }
            if (ret.axis == GGML_BACKEND_SPLIT_AXIS_NONE) {
                ret = src_ss[i];
            } else if (!split_states_equal(src_ss[i], ret)) {
                ret = {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
                break;
            }
        }
        if (ret.axis == GGML_BACKEND_SPLIT_AXIS_NONE) {
            ret = {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
        }
        if (scalar_only && ret.axis >= 0 && ret.axis < GGML_MAX_DIMS) {
            ret = {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
        }
        if (ret.axis == GGML_BACKEND_SPLIT_AXIS_UNKNOWN) {
            // name the node and its sources before aborting: "axis unknown" alone is undebuggable
            fprintf(stderr, "ggml_backend_meta: no split rule for %s '%s' [%lld,%lld,%lld,%lld] (scalar_only=%d):\n",
                    ggml_op_name(tensor->op), tensor->name,
                    (long long) tensor->ne[0], (long long) tensor->ne[1], (long long) tensor->ne[2], (long long) tensor->ne[3], scalar_only);
            for (size_t i = 0; i < GGML_MAX_SRC; i++) {
                if (tensor->src[i] == nullptr || tensor->src[i] == tensor) continue;
                fprintf(stderr, "    src%zu %s '%s' [%lld,%lld,%lld,%lld] axis=%d n_segments=%zu\n", i,
                        ggml_op_name(tensor->src[i]->op), tensor->src[i]->name,
                        (long long) tensor->src[i]->ne[0], (long long) tensor->src[i]->ne[1], (long long) tensor->src[i]->ne[2], (long long) tensor->src[i]->ne[3],
                        (int) src_ss[i].axis, (size_t) src_ss[i].n_segments);
            }
        }
        GGML_ASSERT(ret.axis != GGML_BACKEND_SPLIT_AXIS_UNKNOWN);
        return ret;
    };

    // Some ops process data on a per-row bases:
    auto handle_per_row = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        GGML_ASSERT(src_ss[0].axis != GGML_BACKEND_SPLIT_AXIS_0);
        return src_ss[0];
    };

    // Some ops broadcast the src1 data across src0:
    auto handle_bin_bcast = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        if (src_ss[0].axis >= 0 && src_ss[0].axis < GGML_MAX_DIMS &&
                tensor->src[1]->ne[src_ss[0].axis] == 1 && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return src_ss[0];
        }
        // Expert parallelism. A disjoint expert output scaled by the replicated router weights starts the
        // partial branch that the expert-slot sum and the delayed all-reduce complete (the planner sees a
        // reduced value when asked to assume the sync). Two disjoint outputs of the same routing (gate and
        // up) combine element-wise into a disjoint one; their sum is a partial sum.
        if ((tensor->op == GGML_OP_MUL || tensor->op == GGML_OP_DIV) &&
                src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_DISJOINT && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return {assume_sync ? GGML_BACKEND_SPLIT_AXIS_MIRRORED : GGML_BACKEND_SPLIT_AXIS_PARTIAL, {0}, {1}, 1};
        }
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_DISJOINT && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_DISJOINT) {
            if (tensor->op == GGML_OP_MUL) {
                return src_ss[0];
            }
            return {assume_sync ? GGML_BACKEND_SPLIT_AXIS_MIRRORED : GGML_BACKEND_SPLIT_AXIS_PARTIAL, {0}, {1}, 1};
        }
        if (src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && (src_ss[0].axis == src_ss[1].axis ||
           (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && (src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL)))) {
            return src_ss[0]; // GGML_OP_ADD_ID
        }
        // A sharded operand combined with a full-width MIRRORED one (e.g. the turbo V-mean tap
        // adding a per-channel mu row to a channel-sharded attention output). The fast path above
        // only covers a mirrored operand that BROADCASTS along the split axis (ne[axis] == 1);
        // here mu is full width, so it is resident in its entirety on every device and each shard
        // uses its own slice. Result keeps the src[0] split.
        if (src_ss[0].axis >= 0 && src_ss[0].axis < GGML_MAX_DIMS &&
                src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return src_ss[0];
        }
        GGML_ASSERT(tensor->src[2] == nullptr || src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        return handle_generic(src_ss, /*scalar_only =*/ false);
    };

    auto handle_concat = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        const ggml_backend_meta_split_axis concat_axis = ggml_backend_meta_split_axis(ggml_get_op_params_i32(tensor, 0));
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[1].axis >= 0 && src_ss[1].axis < GGML_MAX_DIMS) {
            GGML_ASSERT(concat_axis != src_ss[1].axis);
            return src_ss[1];
        }
        if (src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[0].axis >= 0 && src_ss[0].axis < GGML_MAX_DIMS) {
            GGML_ASSERT(concat_axis != src_ss[0].axis);
            return src_ss[0];
        }
        if (src_ss[0].axis == src_ss[1].axis && src_ss[0].axis != concat_axis) {
            return src_ss[0];
        }
        return handle_generic(src_ss, /*scalar_only =*/ true);
    };

    auto handle_mul_mat = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
        }
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_1 && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            ggml_backend_meta_split_state ret = src_ss[0];
            ret.axis = GGML_BACKEND_SPLIT_AXIS_0;
            ret.nr[0] = 1;
            ret.n_segments = 1;
            return ret;
        }
        if (src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_1 && src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return src_ss[1];
        }
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_0 && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_0) {
            GGML_ASSERT(split_states_equal(src_ss[0], src_ss[1]));
            return {assume_sync ? GGML_BACKEND_SPLIT_AXIS_MIRRORED : GGML_BACKEND_SPLIT_AXIS_PARTIAL, {0}, {1}, 1};
        }
        if (src_ss[0].axis == src_ss[1].axis && src_ss[0].axis >= GGML_BACKEND_SPLIT_AXIS_2 &&
                src_ss[0].axis < GGML_MAX_DIMS) {
            GGML_ASSERT(split_states_equal(src_ss[0], src_ss[1]));
            return src_ss[0];
        }
        // expert parallelism: the weights are split on the expert axis and every device runs mul_mat_id over
        // all tokens with its own expert window (foreign experts give zero rows), so the output is a partial
        // sum. The down projection consumes the (disjoint) partial up/gate activation of the same layer.
        if (tensor->op == GGML_OP_MUL_MAT_ID && src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_2 &&
                src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            if (src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                // up/gate: every (token, slot) row is produced on exactly one device, the others hold zeros
                return {GGML_BACKEND_SPLIT_AXIS_DISJOINT, {0}, {1}, 1};
            }
            if (src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_DISJOINT || src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL) {
                // down: the rows are still device-disjoint; the expert-slot sum that follows makes it a partial sum
                return {GGML_BACKEND_SPLIT_AXIS_DISJOINT, {0}, {1}, 1};
            }
        }
        // batched matmul with the batches split across devices and a replicated activation
        if (src_ss[0].axis >= GGML_BACKEND_SPLIT_AXIS_2 && src_ss[0].axis < GGML_MAX_DIMS &&
                src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return src_ss[0];
        }
        GGML_ABORT("unsupported mul_mat split states: node=%s src0=%s axis=%d src1=%s axis=%d",
            tensor->name, tensor->src[0]->name, (int) src_ss[0].axis, tensor->src[1]->name, (int) src_ss[1].axis);
        //return {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
    };

    auto handle_reshape = [&](const std::vector<ggml_backend_meta_split_state> & src_ss, bool allow_permuted_src = false) -> ggml_backend_meta_split_state {
        switch (src_ss[0].axis) {
            case GGML_BACKEND_SPLIT_AXIS_0:
            case GGML_BACKEND_SPLIT_AXIS_1:
            case GGML_BACKEND_SPLIT_AXIS_2:
            case GGML_BACKEND_SPLIT_AXIS_3: {
                if (ggml_is_permuted(tensor) || (!allow_permuted_src && ggml_is_permuted(tensor->src[0]))) {
                    const ggml_tensor * s = tensor->src[0];
                    fprintf(stderr, "ggml_backend_meta: %s '%s' [%lld,%lld,%lld,%lld] nb=[%zu,%zu,%zu,%zu] of %s '%s' [%lld,%lld,%lld,%lld] nb=[%zu,%zu,%zu,%zu] (src split axis %d): permuted reshape not supported\n",
                            ggml_op_name(tensor->op), tensor->name,
                            (long long) tensor->ne[0], (long long) tensor->ne[1], (long long) tensor->ne[2], (long long) tensor->ne[3],
                            tensor->nb[0], tensor->nb[1], tensor->nb[2], tensor->nb[3],
                            ggml_op_name(s->op), s->name, (long long) s->ne[0], (long long) s->ne[1], (long long) s->ne[2], (long long) s->ne[3],
                            s->nb[0], s->nb[1], s->nb[2], s->nb[3], (int) src_ss[0].axis);
                }
                GGML_ASSERT(!ggml_is_permuted(tensor));
                if (!allow_permuted_src) {
                    GGML_ASSERT(!ggml_is_permuted(tensor->src[0]));
                }
                int64_t base_ne_in = 1;
                for (int dim = 0; dim <= src_ss[0].axis; dim++) {
                    base_ne_in *= tensor->src[0]->ne[dim];
                }
                if (src_ss[0].n_segments == 1) {
                    base_ne_in /= src_ss[0].nr[0];
                    if (src_ss[0].axis == ggml_n_dims(tensor->src[0]) - 1 && src_ss[0].nr[0] == 1) {
                        return {ggml_backend_meta_split_axis(ggml_n_dims(tensor) - 1), {0}, {1}, 1};
                    }
                    if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_0 && tensor->ne[0] == tensor->src[0]->ne[0] &&
                            tensor->ne[1] == 1 && src_ss[0].nr[0] == 1) {
                        bool complete_rows = true;
                        for (size_t j = 0; j < n_bufs; j++) {
                            const int64_t ne = src_ss[0].ne[j];
                            complete_rows = complete_rows && (ne == 0 || ne == tensor->src[0]->ne[0]);
                        }
                        if (complete_rows) {
                            // Move a complete dim-0 split to the following singleton dimension.
                            return {GGML_BACKEND_SPLIT_AXIS_1, {0}, {1}, 1};
                        }
                    }
                }
                // Reshape outputs use one segment; split-state propagation merges source segments.
                int64_t base_ne_out = 1;
                for (int dim = 0; dim < GGML_MAX_DIMS; dim++) {
                    base_ne_out *= tensor->ne[dim];
                    if (base_ne_out % base_ne_in == 0) {
                        return {ggml_backend_meta_split_axis(dim), {0}, {uint32_t(base_ne_out/base_ne_in)}, 1};
                    }
                    if (base_ne_out > base_ne_in) {
                        GGML_ASSERT(src_ss[0].n_segments == 1);
                        GGML_ASSERT(src_ss[0].nr[0]      == 1);
                        return {ggml_backend_meta_split_axis(dim), {0}, {1}, 1};
                    }
                }
                GGML_ABORT("shape mismatch for %s", ggml_op_name(tensor->op));
            }
            case GGML_BACKEND_SPLIT_AXIS_MIRRORED:
            case GGML_BACKEND_SPLIT_AXIS_PARTIAL:
            case GGML_BACKEND_SPLIT_AXIS_DISJOINT: {
                return src_ss[0];
            }
            default: {
                GGML_ABORT("fatal error");
                //return {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
            }
        }
    };

    auto handle_cpy = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        // a same-shape copy (materialising a permuted view, e.g. the selected keys of an attention layer)
        // is element-wise: every device copies its own shard, the split state carries over unchanged
        if (ggml_are_same_shape(tensor, tensor->src[0]) && tensor->src[1] == nullptr) {
            return src_ss[0];
        }
        if (src_ss[0].axis >= 0 && src_ss[0].axis < GGML_MAX_DIMS) {
            return handle_reshape(src_ss, /*allow_permuted_src =*/ !ggml_is_permuted(tensor));
        }
        return handle_generic(src_ss, /*scalar_only =*/ false);
    };

    auto handle_view = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        if (ggml_is_contiguous(tensor) && ggml_is_contiguous(tensor->src[0])) {
            return handle_reshape(src_ss);
        }
        const int axis = src_ss[0].axis;
        {
            bool all_strides_the_same = true;
            for (int dim = 0; dim < GGML_MAX_DIMS; dim++) {
                if (tensor->ne[dim] == 1 && tensor->src[0]->ne[dim] == 1) {
                    continue;
                }
                if (tensor->nb[dim] != tensor->src[0]->nb[dim]) {
                    all_strides_the_same = false;
                    break;
                }
            }
            if (all_strides_the_same) {
                return src_ss[0];
            }
        }
        if (!ggml_is_permuted(tensor) && !ggml_is_permuted(tensor->src[0]) && axis >= 0 && axis < GGML_MAX_DIMS-1) {
            for (int dim = 0; dim < GGML_MAX_DIMS-1; dim++) {
                if (tensor->nb[dim+1] == tensor->src[0]->nb[axis+1]) {
                    return {ggml_backend_meta_split_axis(dim), {0}, {1}, 1};
                }
            }
            GGML_ABORT("fatal error");
        }
        if (!ggml_is_permuted(tensor) && !ggml_is_permuted(tensor->src[0]) && axis == GGML_BACKEND_SPLIT_AXIS_3) {
            for (int dim = 0; dim < GGML_MAX_DIMS; dim++) {
                if (tensor->ne[dim] > 1 && tensor->nb[dim] == tensor->src[0]->nb[3]) {
                    return {ggml_backend_meta_split_axis(dim), {0}, {1}, 1};
                }
            }
        }
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED || src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL ||
                src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_DISJOINT) {
            return src_ss[0];
        }
        GGML_ABORT("view of permuted tensor not implemented");
        //return {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
    };

    auto handle_permute = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        switch (src_ss[0].axis) {
            case GGML_BACKEND_SPLIT_AXIS_0:
            case GGML_BACKEND_SPLIT_AXIS_1:
            case GGML_BACKEND_SPLIT_AXIS_2:
            case GGML_BACKEND_SPLIT_AXIS_3: {
                GGML_ASSERT(src_ss[0].n_segments == 1 || src_ss[0].nr[0] == 1);
                return {ggml_backend_meta_split_axis(tensor->op_params[src_ss[0].axis]), {0}, {src_ss[0].nr[0]}, 1};
            }
            case GGML_BACKEND_SPLIT_AXIS_MIRRORED:
            case GGML_BACKEND_SPLIT_AXIS_PARTIAL:
            case GGML_BACKEND_SPLIT_AXIS_DISJOINT: {
                return src_ss[0];
            }
            default: {
                GGML_ABORT("fatal error");
                //return {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
            }
        }
    };

    auto handle_transpose = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        switch (src_ss[0].axis) {
            case GGML_BACKEND_SPLIT_AXIS_0:
            case GGML_BACKEND_SPLIT_AXIS_1: {
                GGML_ASSERT(src_ss[0].n_segments == 1 || src_ss[0].nr[0] == 1);
                return {ggml_backend_meta_split_axis(int(src_ss[0].axis) ^ 1), {0}, {src_ss[0].nr[0]}, 1};
            }
            case GGML_BACKEND_SPLIT_AXIS_2:
            case GGML_BACKEND_SPLIT_AXIS_3:
            case GGML_BACKEND_SPLIT_AXIS_MIRRORED:
            case GGML_BACKEND_SPLIT_AXIS_PARTIAL:
            case GGML_BACKEND_SPLIT_AXIS_DISJOINT: {
                return src_ss[0];
            }
            default: {
                GGML_ABORT("fatal error");
                //return {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
            }
        }
    };

    auto handle_get_rows = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_0 && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return src_ss[0];
        }
        // Sharded vocab TOP_K value gather: src[0] is [1, V_shard, n_steps, n_blocks] (AXIS_1),
        // src[1] is local TOP_K indices [K, n_steps, n_blocks]. Each rank gathers its local top-K
        // values and merges (unary, cands) into global mirrored top-K at the PARTIAL boundary.
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_1 &&
                src_ss[0].n_segments == 1 && src_ss[0].nr[0] == 1 &&
                src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED &&
                tensor->type == GGML_TYPE_F32 && tensor->ne[0] == 1 &&
                tensor->src[0]->type == GGML_TYPE_F32 && tensor->src[0]->ne[0] == 1 &&
                tensor->src[1]->op == GGML_OP_TOP_K && tensor->src[1]->type == GGML_TYPE_I32 &&
                tensor->src[1]->ne[0] >= 1 && tensor->src[1]->ne[0] <= 64) {
            return {assume_sync ? GGML_BACKEND_SPLIT_AXIS_MIRRORED : GGML_BACKEND_SPLIT_AXIS_PARTIAL, {0}, {1}, 1};
        }
        return handle_generic(src_ss, /*scalar_only =*/ true);
    };

    auto handle_set_rows = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        GGML_ASSERT(src_ss[0].axis != GGML_BACKEND_SPLIT_AXIS_1);
        GGML_ASSERT(src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        GGML_ASSERT(split_states_equal(src_ss[0], src_ss[2]));
        return src_ss[0];
    };

    auto handle_rope = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        GGML_ASSERT(src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        return src_ss[0];
    };

    auto handle_pad = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        if (src_ss[0].axis >= 0 && src_ss[0].axis < GGML_MAX_DIMS) {
            GGML_ASSERT(tensor->op_params[2*src_ss[0].axis + 0] == 0);
            GGML_ASSERT(tensor->op_params[2*src_ss[0].axis + 1] == 0);
        }
        return src_ss[0];
    };

    auto handle_flash_attn_ext = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        GGML_ASSERT(tensor->src[3] == nullptr || src_ss[3].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);

        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            GGML_ASSERT(src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            GGML_ASSERT(src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            GGML_ASSERT(tensor->src[4] == nullptr || src_ss[4].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
        }

        GGML_ASSERT(src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_2);
        const bool kv_split = src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_2 &&
                src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_2;
        const bool kv_mirrored = src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED &&
                src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED;
        GGML_ASSERT(kv_split || kv_mirrored);
        GGML_ASSERT(tensor->src[4] == nullptr || src_ss[4].axis == GGML_BACKEND_SPLIT_AXIS_0);
        return {GGML_BACKEND_SPLIT_AXIS_1, {0}, {1}, 1};
    };

    auto handle_lightning_indexer = [&](
            const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        for (size_t i = 0; i < 4; i++) {
            GGML_ASSERT(src_ss[i].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        }
        return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
    };

    auto handle_ssm_conv = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        if (src_ss[0].axis == src_ss[1].axis) {
            if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_0) {
                return {GGML_BACKEND_SPLIT_AXIS_1, {0}, {1}, 1};
            }
            if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_1) {
                return {GGML_BACKEND_SPLIT_AXIS_0, {0}, {1}, 1};
            }
        }
        return handle_generic(src_ss, /*scalar_only =*/ false);
    };

    auto handle_gated_delta_net = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED &&
                src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[3].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED &&
                src_ss[4].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[5].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return src_ss[0];
        }
        GGML_ASSERT(src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_1);
        GGML_ASSERT(src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_1);
        GGML_ASSERT(src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_1);
        GGML_ASSERT(src_ss[3].axis == GGML_BACKEND_SPLIT_AXIS_1);
        GGML_ASSERT(src_ss[4].axis == GGML_BACKEND_SPLIT_AXIS_1);
        // state shape is [S_v, S_v, H_v, n_seqs] (s0 only); the heads dim is its own axis 2,
        // so a head-aligned split on the input cache lands on axis 2 here.
        GGML_ASSERT(src_ss[5].axis == GGML_BACKEND_SPLIT_AXIS_2 || src_ss[5].axis == GGML_BACKEND_SPLIT_AXIS_1 || src_ss[5].axis == GGML_BACKEND_SPLIT_AXIS_0);
        return {GGML_BACKEND_SPLIT_AXIS_0, {0}, {1}, 1};
    };

    // The model's name-based split rules, as registered on the meta device.
    auto user_split_state = [&](const ggml_tensor * t) -> ggml_backend_meta_split_state {
        return ggml_backend_meta_user_split_state(ggml_backend_meta_buffer_device(tensor->buffer), t);
    };

    auto calculate_split_state = [&]() -> ggml_backend_meta_split_state {
        if (ggml_nelements(tensor) == 0) {
            return {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
        }
        if (!ggml_backend_meta_split_state_has_sources(tensor)) {
            ggml_backend_meta_split_state ret = user_split_state(tensor);
            if (ret.axis >= 0 && ret.axis < GGML_MAX_DIMS) {
                const int64_t granularity = ret.axis == GGML_BACKEND_SPLIT_AXIS_0 ? ggml_blck_size(tensor->type) : 1;
                int64_t ne_sum = 0;
                for (size_t s = 0; s < ret.n_segments; s++) {
                    for (size_t j = 0; j < n_bufs; j++) {
                        GGML_ASSERT(ret.ne[s*n_bufs + j] % granularity == 0);
                        ne_sum += ret.ne[s*n_bufs + j] * ret.nr[s];
                    }
                }
                GGML_ASSERT(ne_sum == tensor->ne[ret.axis]);
            } else if (ret.axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL) {
                GGML_ASSERT(ret.n_segments == 1);
                GGML_ASSERT(ret.nr[0] == 1);
            }
            return ret;
        }

        // Owner placement: a tensor held whole by one device (empty on the others) combined only with
        // mirrored tensors is computed on that device alone, and its result is held whole there too.
        // A projection back to the residual stream (an axis 0 weight) ends the owner chain as a partial
        // sum that the non-owners contribute zeros to.
        int owner = -1;
        bool owner_chain = n_bufs > 1;
        for (size_t i = 0; owner_chain && i < GGML_MAX_SRC; i++) {
            const ggml_tensor * src = ggml_backend_meta_split_state_source(tensor, i);
            if (src == nullptr || src == tensor || src_ss[i].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                continue;
            }
            const ggml_backend_meta_split_state & ss = src_ss[i];
            owner_chain = ss.axis >= 0 && ss.axis < GGML_MAX_DIMS && ss.n_segments == 1 && ss.nr[0] == 1;
            for (size_t j = 0; owner_chain && j < n_bufs; j++) {
                if (ss.ne[j] == 0) {
                    continue;
                }
                owner_chain = ss.ne[j] == src->ne[ss.axis] && (owner < 0 || owner == int(j));
                owner = j;
            }
        }
        if (owner_chain && owner >= 0) {
            // (handle_mul_mat would reject an axis 0 weight against a mirrored input, which is valid here)
            if (tensor->op == GGML_OP_MUL_MAT && src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_0 && tensor->src[0]->ne[1] > 1 &&
                    ggml_backend_buffer_get_usage(tensor->src[0]->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
                return {assume_sync ? GGML_BACKEND_SPLIT_AXIS_MIRRORED : GGML_BACKEND_SPLIT_AXIS_PARTIAL, {0}, {1}, 1};
            }
            ggml_backend_meta_split_state ret = {GGML_BACKEND_SPLIT_AXIS_0, {0}, {1}, 1};
            ret.ne[owner] = tensor->ne[0];
            return ret;
        }

        ggml_backend_meta_split_state split_state;
        switch (tensor->op) {
            case GGML_OP_NONE: {
                if (tensor->view_src != nullptr) {
                    return src_ss[0];
                }
                split_state = {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
                // A scheduler copy of a host-resident expert weight ("<backend>#<weight>#<n>") keeps the
                // weight's expert split, so each device uploads and runs only its own experts.
                const char * first = strchr(tensor->name, '#');
                const char * last  = strrchr(tensor->name, '#');
                if (first != nullptr && last > first + 1) {
                    ggml_tensor weight = *tensor;
                    snprintf(weight.name, sizeof(weight.name), "%.*s", int(last - first - 1), first + 1);
                    const ggml_backend_meta_split_state ss = user_split_state(&weight);
                    if (ss.axis == GGML_BACKEND_SPLIT_AXIS_2) {
                        return ss; // skip the ratio take-over below: a copy has no split source to take it from
                    }
                }
            } break;
            case GGML_OP_DUP: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_ADD:
            case GGML_OP_ADD_ID: {
                split_state = handle_bin_bcast(src_ss);
            } break;
            case GGML_OP_ADD1:
            case GGML_OP_ACC: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_SUB:
            case GGML_OP_MUL:
            case GGML_OP_DIV: {
                split_state = handle_bin_bcast(src_ss);
            } break;
            case GGML_OP_SQR:
            case GGML_OP_SQRT:
            case GGML_OP_LOG:
            case GGML_OP_SIN:
            case GGML_OP_COS: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_SUM: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_SUM_ROWS:
            case GGML_OP_CUMSUM:
            case GGML_OP_MEAN:
            case GGML_OP_COUNT_EQUAL: {
                split_state = handle_per_row(src_ss);
            } break;
            case GGML_OP_ARGMAX: {
                if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_0 && ggml_get_op_params_i32(tensor, 3) < 0) {
                    // Distributed raw-value top-K/argmax over a vocab-sharded logits matrix:
                    // each rank computes its local top-K (ids + raw float32 logits), and the
                    // host merges the tiny K * nrows candidates on readback in get_tensor().
                    split_state = {GGML_BACKEND_SPLIT_AXIS_DISJOINT, {0}, {1}, 1};
                } else {
                    split_state = handle_per_row(src_ss);
                }
            } break;
            case GGML_OP_REPEAT:
            case GGML_OP_REPEAT_BACK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_CONCAT: {
                split_state = handle_concat(src_ss);
            } break;
            case GGML_OP_SILU_BACK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_NORM:
            case GGML_OP_RMS_NORM:
            case GGML_OP_RMS_NORM_BACK:
            case GGML_OP_GROUP_NORM:
            case GGML_OP_L2_NORM: {
                split_state = handle_per_row(src_ss);
            } break;
            case GGML_OP_MUL_MAT:
            case GGML_OP_MUL_MAT_ID: {
                split_state = handle_mul_mat(src_ss);
            } break;
            case GGML_OP_OUT_PROD: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_SCALE: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_SET: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_CPY: {
                split_state = handle_cpy(src_ss);
            } break;
            case GGML_OP_CONT: {
                split_state = handle_reshape(src_ss, /*allow_permuted_src=*/ true);
            } break;
            case GGML_OP_RESHAPE: {
                split_state = handle_reshape(src_ss);
            } break;
            case GGML_OP_VIEW: {
                split_state = handle_view(src_ss);
            } break;
            case GGML_OP_PERMUTE: {
                split_state = handle_permute(src_ss);
            } break;
            case GGML_OP_TRANSPOSE: {
                split_state = handle_transpose(src_ss);
            } break;
            case GGML_OP_GET_ROWS: {
                split_state = handle_get_rows(src_ss);
            } break;
            case GGML_OP_GET_ROWS_BACK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_SET_ROWS: {
                split_state = handle_set_rows(src_ss);
            } break;
            case GGML_OP_DIAG:
            case GGML_OP_DIAG_MASK_INF:
            case GGML_OP_DIAG_MASK_ZERO: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_SOFT_MAX:
            case GGML_OP_SOFT_MAX_BACK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_ROPE: {
                split_state = handle_rope(src_ss);
            } break;
            case GGML_OP_ROPE_BACK: {
                split_state = handle_rope(src_ss);
            } break;
            case GGML_OP_CLAMP: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_CONV_TRANSPOSE_1D:
            case GGML_OP_IM2COL:
            case GGML_OP_IM2COL_BACK:
            case GGML_OP_IM2COL_3D:
            case GGML_OP_CONV_2D:
            case GGML_OP_CONV_3D:
            case GGML_OP_CONV_2D_DW:
            case GGML_OP_CONV_TRANSPOSE_2D:
            case GGML_OP_POOL_1D:
            case GGML_OP_POOL_2D:
            case GGML_OP_POOL_2D_BACK:
            case GGML_OP_UPSCALE: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_PAD: {
                split_state = handle_pad(src_ss);
            } break;
            case GGML_OP_PAD_REFLECT_1D:
            case GGML_OP_ROLL:
            case GGML_OP_TIMESTEP_EMBEDDING: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_ARANGE: {
                // ARANGE is source-less, so every device constructs the same values.
                split_state = {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
            } break;
            case GGML_OP_ARGSORT: {
                split_state = handle_per_row(src_ss);
            } break;
            case GGML_OP_TOP_K: {
                if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_0 &&
                        src_ss[0].n_segments == 1 && src_ss[0].nr[0] == 1 &&
                        tensor->type == GGML_TYPE_I32 && tensor->src[0]->type == GGML_TYPE_F32 &&
                        tensor->ne[0] >= 1 && tensor->ne[0] <= 64) {
                    // Local top-K on vocab-sharded logits; synchronized in-place with its paired
                    // GET_ROWS value gather at the subsequent PARTIAL boundary.
                    split_state = {assume_sync ? GGML_BACKEND_SPLIT_AXIS_MIRRORED : GGML_BACKEND_SPLIT_AXIS_DISJOINT, {0}, {1}, 1};
                } else {
                    split_state = handle_per_row(src_ss);
                }
            } break;
            case GGML_OP_LEAKY_RELU: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_TRI: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_FILL: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_FLASH_ATTN_EXT: {
                split_state = handle_flash_attn_ext(src_ss);
            } break;
            case GGML_OP_FLASH_ATTN_BACK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_SSM_CONV: {
                split_state = handle_ssm_conv(src_ss);
            } break;
            case GGML_OP_SSM_SCAN:
            case GGML_OP_WIN_PART:
            case GGML_OP_WIN_UNPART:
            case GGML_OP_GET_REL_POS:
            case GGML_OP_ADD_REL_POS:
            case GGML_OP_RWKV_WKV6:
            case GGML_OP_GATED_LINEAR_ATTN:
            case GGML_OP_RWKV_WKV7: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_SOLVE_TRI: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_GATED_DELTA_NET: {
                split_state = handle_gated_delta_net(src_ss);
            } break;
            case GGML_OP_LIGHTNING_INDEXER: {
                split_state = handle_lightning_indexer(src_ss);
            } break;
            case GGML_OP_DSV4_HC_PARAMS:
            case GGML_OP_DSV4_HC_COMB:
            case GGML_OP_DSV4_HC_PRE:
            case GGML_OP_DSV4_HC_POST:
            case GGML_OP_DSV4_HC_MIX:
            case GGML_OP_DFLASH2_CONV:
            case GGML_OP_KQ_MASK_POS:
            case GGML_OP_HOST_FEED: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_UNARY: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_MAP_CUSTOM1:
            case GGML_OP_MAP_CUSTOM2:
            case GGML_OP_MAP_CUSTOM3:
            case GGML_OP_CUSTOM: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_CROSS_ENTROPY_LOSS:
            case GGML_OP_CROSS_ENTROPY_LOSS_BACK: {
                split_state = handle_per_row(src_ss);
            } break;
            case GGML_OP_OPT_STEP_ADAMW:
            case GGML_OP_OPT_STEP_SGD:
            case GGML_OP_GLU:
            case GGML_OP_TURBO_WHT: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            default: {
                GGML_ABORT("ggml op not implemented: %s", ggml_op_name(tensor->op));
                split_state = {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
            } break;
        }
        if (split_state.axis >= 0 && split_state.axis < GGML_MAX_DIMS) {
            bool first_src_split_by_axis = true;
            const size_t n_bufs = ggml_backend_meta_buffer_n_bufs(tensor->buffer);

            for (size_t i = 0; i < GGML_MAX_SRC; i++) {
                if (tensor->src[i] == nullptr || src_ss[i].axis < 0 || src_ss[i].axis >= GGML_MAX_DIMS) {
                    continue;
                }
                if (first_src_split_by_axis) {
                    for (size_t j = 0; j < n_bufs; j++) {
                        // Take over ratio from src:
                        for (size_t s = 0; s < src_ss[i].n_segments; s++) {
                            split_state.ne[s*n_bufs + j] = 0;
                        }
                        for (size_t s = 0; s < src_ss[i].n_segments; s++) {
                            split_state.ne[j] += src_ss[i].ne[s*n_bufs + j] * src_ss[i].nr[s];
                        }
                        split_state.ne[j] *= tensor->ne[split_state.axis];
                        if (split_state.ne[j] != 0 || tensor->src[i]->ne[src_ss[i].axis] != 0) {
                            const int64_t div = tensor->src[i]->ne[src_ss[i].axis] * split_state.nr[0];
                            GGML_ASSERT(split_state.ne[j] % div == 0);
                            split_state.ne[j] /= div;
                        }
                    }
                } else {
                    GGML_ASSERT(split_state.n_segments == 1);
                    for (size_t j = 0; j < n_bufs; j++) {
                        // Assert that ratio is consistent:
                        int64_t sum = 0;
                        for (size_t s = 0; s < src_ss[i].n_segments; s++) {
                            sum += src_ss[i].ne[s*n_bufs + j] * src_ss[i].nr[s];
                        }
                        GGML_ASSERT(split_state.ne[j]*split_state.nr[0] * tensor->src[i]->ne[src_ss[i].axis]
                                                                 == sum * tensor->ne[split_state.axis]);
                    }
                }
                first_src_split_by_axis = false;
            }
            GGML_ASSERT(!first_src_split_by_axis);
        }
        return split_state;
    };

    ggml_backend_meta_split_state ret = calculate_split_state();
    GGML_ASSERT(ret.axis != GGML_BACKEND_SPLIT_AXIS_NONE);
#ifndef NDEBUG
    if (ret.axis >= 0 && ret.axis < GGML_MAX_DIMS) {
        int64_t ne_ret = 0;
        for (size_t s = 0; s < ret.n_segments; s++) {
            for (size_t j = 0; j < n_bufs; j++) {
                ne_ret += ret.ne[s*n_bufs + j] * ret.nr[s];
            }
        }
        assert(ne_ret == tensor->ne[int(ret.axis)]);
    }
#endif // NDEBUG
    return ret;
}

// Host expert banks that every device routes in place (moe-cache) never enter a meta buffer. Each
// device gets a contiguous range of the expert axis, [lo, lo + n), the same split everywhere.
// Empty weights give each device an even share.
static std::vector<double> & ggml_backend_meta_host_expert_shares() {
    static std::vector<double> shares;
    return shares;
}

void ggml_backend_meta_set_host_expert_shares(const float * shares, size_t n_devs) {
    std::vector<double> v;
    for (size_t j = 0; j < n_devs; j++) {
        if (!(shares[j] > 0.0f)) {
            v.clear();
            break;
        }
        v.push_back(shares[j]);
    }
    ggml_backend_meta_host_expert_shares() = std::move(v);
}

static int64_t ggml_backend_meta_host_expert_share(int64_t n_expert, size_t n_devs, size_t j, int64_t * lo) {
    const std::vector<double> & shares = ggml_backend_meta_host_expert_shares();
    if (shares.size() == n_devs) {
        double total = 0.0, before = 0.0;
        for (size_t i = 0; i < n_devs; i++) {
            total += shares[i];
            before += i < j ? shares[i] : 0.0;
        }
        // every device takes one expert, the rest split by weight: rounding each edge alone could
        // give a light device none
        const auto edge = [&](double w, size_t k) {
            return (int64_t) k + (int64_t) std::llround((double) (n_expert - (int64_t) n_devs) * w / total);
        };
        const int64_t first = edge(before, j);
        const int64_t last  = j + 1 == n_devs ? n_expert : edge(before + shares[j], j + 1);
        if (lo != nullptr) {
            *lo = first;
        }
        return last - first;
    }
    const int64_t base = n_expert / (int64_t) n_devs;
    const int64_t rem  = n_expert % (int64_t) n_devs;
    if (lo != nullptr) {
        *lo = base * (int64_t) j + std::min<int64_t>((int64_t) j, rem);
    }
    return base + ((int64_t) j < rem ? 1 : 0);
}

static ggml_tensor * ggml_backend_meta_host_expert_shard(
        const struct ggml_tensor * tensor, int axis, size_t n_devs, size_t j, int32_t * lo_out) {
    static std::mutex mu;
    // keyed by the range: a graph holding a shard keeps its window if the shares change
    static std::map<std::tuple<const ggml_tensor *, int64_t, int64_t>, std::unique_ptr<ggml_tensor>> shards;
    GGML_ASSERT(axis >= 0 && axis < GGML_MAX_DIMS && j < n_devs);
    int64_t lo;
    const int64_t n = ggml_backend_meta_host_expert_share(tensor->ne[axis], n_devs, j, &lo);
    if (lo_out != nullptr) {
        *lo_out = (int32_t) lo;
    }
    std::lock_guard<std::mutex> lock(mu);
    auto & shard = shards[{tensor, lo, n}];
    void * data = (char *) tensor->data + lo * tensor->nb[axis];
    // the shard's address is what device graphs hold; rewrite it only if the host tensor was reloaded
    if (!shard || shard->data != data || shard->buffer != tensor->buffer) {
        if (!shard) {
            shard = std::make_unique<ggml_tensor>();
        }
        *shard = *tensor;
        shard->ne[axis] = n;
        shard->data = data;
    }
    return shard.get();
}

void ggml_backend_meta_host_expert_op(const ggml_tensor * op, size_t n_devs, size_t j, ggml_tensor * op_j) {
    int32_t lo = 0;
    op_j->src[0] = ggml_backend_meta_host_expert_shard(op->src[0], 2, n_devs, j, &lo);
    for (int i = 3; i <= 4; ++i) {
        if (op->src[i] && !ggml_backend_buffer_is_meta(op->src[i]->buffer)) {
            op_j->src[i] = ggml_backend_meta_host_expert_shard(op->src[i], 1, n_devs, j, nullptr);
        }
    }
    ggml_mul_mat_id_set_expert_window(op_j, lo, (int32_t) op_j->src[0]->ne[2]);
}

// Keep whole-cache invalidation: cached dependents may also be stale. A miss
// must not recursively walk the residual stream with large split-state frames.
static const ggml_backend_meta_split_state * ggml_backend_meta_find_split_state(const ggml_tensor * tensor, bool assume_sync) {
    auto * buf_ctx = (ggml_backend_meta_buffer_context *) tensor->buffer->context;
    auto it = buf_ctx->split_state_cache.find({tensor, assume_sync});
    if (it == buf_ctx->split_state_cache.end()) {
        return nullptr;
    }
    if (memcmp(it->second.second, tensor, sizeof(it->second.second)) != 0) {
        buf_ctx->split_state_cache.clear();
        return nullptr;
    }
    return &it->second.first;
}

static struct ggml_backend_meta_split_state ggml_backend_meta_get_split_state(const struct ggml_tensor * tensor, bool assume_sync) {
    // a host tensor read in place is the same on every device
    if (!ggml_backend_buffer_is_meta(tensor->buffer)) {
        return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
    }
    // The common hit path does no allocation or dependency traversal.
    if (const auto * cached = ggml_backend_meta_find_split_state(tensor, assume_sync)) {
        return *cached;
    }

    struct frame {
        const ggml_tensor * tensor;
        bool assume_sync;
        size_t next_src = 0;
        std::vector<ggml_backend_meta_split_state> src_ss;

        frame(const ggml_tensor * t, bool sync) : tensor(t), assume_sync(sync) {
            if (ggml_backend_meta_split_state_has_sources(t)) {
                src_ss.resize(GGML_MAX_SRC, {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1});
            }
        }
    };

    frame current(tensor, assume_sync);
    // Allocate the parent stack only if a dependency is also missing. Copies
    // of resolved source states survive cache invalidation in a later sibling,
    // just as they did in the recursive resolver; do not retain map references.
    std::vector<frame> parents;
    for (;;) {
        if (current.next_src < current.src_ss.size()) {
            const auto * src = ggml_backend_meta_split_state_source(current.tensor, current.next_src);
            if (src == nullptr || src == current.tensor) {
                ++current.next_src;
            } else if (!ggml_backend_buffer_is_meta(src->buffer)) {
                auto & ss = current.src_ss[current.next_src];
                ss = {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
                if (current.tensor->op == GGML_OP_MUL_MAT_ID && current.next_src == 0) {
                    // routed host experts: each device computes its own range of the expert axis
                    const size_t n_bufs = ggml_backend_meta_buffer_n_bufs(current.tensor->buffer);
                    ss.axis = GGML_BACKEND_SPLIT_AXIS_2;
                    for (size_t j = 0; j < n_bufs; j++) {
                        ss.ne[j] = ggml_backend_meta_host_expert_share(src->ne[2], n_bufs, j, nullptr);
                    }
                }
                ++current.next_src;
            } else if (const auto * cached = ggml_backend_meta_find_split_state(src, true)) {
                GGML_ASSERT(cached->axis != GGML_BACKEND_SPLIT_AXIS_UNKNOWN);
                current.src_ss[current.next_src++] = *cached;
            } else {
                parents.push_back(std::move(current));
                current = frame(src, true);
            }
            continue;
        }

        const auto * tensor = current.tensor;
        auto * buf_ctx = (ggml_backend_meta_buffer_context *) tensor->buffer->context;
        const auto ret = ggml_backend_meta_calculate_split_state(tensor, current.assume_sync, current.src_ss);
        auto & entry = buf_ctx->split_state_cache[{tensor, current.assume_sync}];
        entry.first = ret;
        memcpy(entry.second, tensor, sizeof(entry.second));
        if (buf_ctx->debug > 0) {
            const size_t n_bufs = buf_ctx->bufs.size();
            std::string srcs_info;
            for (size_t i = 0; i < current.src_ss.size(); i++) {
                const auto * src = ggml_backend_meta_split_state_source(tensor, i);
                if (src == nullptr || src == tensor) {
                    continue;
                }
                if (!srcs_info.empty()) {
                    srcs_info += ", ";
                }
                const ggml_backend_meta_split_state & split_state = current.src_ss[i];
                const char * axis_name = ggml_backend_meta_split_axis_name(split_state.axis);
                std::string ne_info;
                for (size_t j = 0; j < n_bufs; j++) {
                    if (!ne_info.empty()) {
                        ne_info += ", ";
                    }
                    ne_info += std::to_string(split_state.ne[j]) + "x" + std::to_string(split_state.nr[0]);
                }
                srcs_info += std::string(src->name) + "[" + ggml_op_name(src->op) + ", " + axis_name + ", {" + ne_info + "}]";
            }
            std::string ne_info;
            for (size_t j = 0; j < n_bufs; j++) {
                if (!ne_info.empty()) {
                    ne_info += ", ";
                }
                ne_info += std::to_string(ret.ne[j]) + "x" + std::to_string(ret.nr[0]);
            }
            GGML_LOG_DEBUG("SPLIT_STATE: {%s} -> %s[%s, %s, {%s}]\n", srcs_info.c_str(), tensor->name, ggml_op_name(tensor->op),
                ggml_backend_meta_split_axis_name(ret.axis), ne_info.c_str());
        }
        if (parents.empty()) {
            return ret;
        }
        GGML_ASSERT(ret.axis != GGML_BACKEND_SPLIT_AXIS_UNKNOWN);
        current = std::move(parents.back());
        parents.pop_back();
        current.src_ss[current.next_src++] = ret;
    }
}

static void * ggml_backend_meta_buffer_get_base(ggml_backend_buffer_t buffer) {
    GGML_UNUSED(buffer);
    return (void *) 0x1000000000000000; // FIXME
}


static enum ggml_status ggml_backend_meta_buffer_init_tensor_impl(ggml_backend_meta_simple_tensor_container & stc, ggml_tensor * tensor) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(tensor->buffer));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) tensor->buffer->context;
    const size_t n_simple_bufs = ggml_backend_meta_buffer_n_bufs(tensor->buffer);

    const ggml_backend_meta_split_state split_state = ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ true);
    GGML_ASSERT(ggml_nelements(tensor) == 0 || split_state.axis != GGML_BACKEND_SPLIT_AXIS_UNKNOWN);
    GGML_ASSERT(split_state.n_segments <= 16);

    int split_dim = split_state.axis;
    int64_t ne[GGML_MAX_DIMS];
    size_t  nb[GGML_MAX_DIMS];
    for (size_t k = 0; k < GGML_MAX_DIMS; k++) {
        ne[k] = tensor->ne[k];
        nb[k] = tensor->nb[k];
    }

    std::vector<ggml_tensor *> simple_tensors;
    simple_tensors.reserve(n_simple_bufs);
    for (size_t j = 0; j < n_simple_bufs; j++) {
        ggml_context          * simple_ctx = stc.ctx(j);
        ggml_backend_buffer_t   simple_buf = buf_ctx->bufs[j].get();

        if (split_dim >= 0 && split_dim < GGML_MAX_DIMS) {
            // TODO: the following assert fails for llama-parallel even though the results are correct:
            // GGML_ASSERT(ggml_is_contiguously_allocated(tensor));
            ggml_backend_meta_shard_shape(tensor, split_state, n_simple_bufs, j, ne, nb);
        }

        ggml_tensor * t_ij = ggml_new_tensor(simple_ctx, tensor->type, GGML_MAX_DIMS, ne);
        t_ij->op = tensor->op;
        for (int i = 0; i < GGML_MAX_DIMS; i++) {
            t_ij->nb[i] = nb[i];
        }
        t_ij->flags = tensor->flags;
        memcpy(t_ij->op_params, tensor->op_params, sizeof(tensor->op_params));
        if (tensor->op == GGML_OP_MUL_MAT_ID && tensor->src[0] != nullptr && ggml_backend_buffer_is_meta(tensor->src[0]->buffer)) {
            // expert parallelism: this device computes only its own experts of the routed expert space
            const ggml_backend_meta_split_state ss0 = ggml_backend_meta_get_split_state(tensor->src[0], /*assume_sync =*/ true);
            if (ss0.axis == GGML_BACKEND_SPLIT_AXIS_2 && ss0.n_segments == 1) {
                int32_t lo = 0;
                for (size_t jj = 0; jj < j; jj++) {
                    lo += (int32_t) ss0.ne[jj];
                }
                // (the per-device src pointers are wired below; set the params directly)
                ggml_set_op_params_i32(t_ij, GGML_MMID_WINDOW_LO, lo);
                ggml_set_op_params_i32(t_ij, GGML_MMID_WINDOW_N_LOCAL, (int32_t) ss0.ne[j]);
            }
        }
        const bool host_experts = tensor->op == GGML_OP_MUL_MAT_ID && tensor->src[0] != nullptr &&
            !ggml_backend_buffer_is_meta(tensor->src[0]->buffer) && n_simple_bufs > 1;
        ggml_set_name(t_ij, tensor->name);
        t_ij->buffer = simple_buf;
        t_ij->view_src = tensor->view_src;
        t_ij->view_offs = tensor->view_offs;
        if (t_ij->view_src != nullptr && ggml_backend_buffer_is_meta(t_ij->view_src->buffer)) {
            t_ij->view_src = ggml_backend_meta_buffer_simple_tensor(tensor->view_src, j);
            if (t_ij->view_offs > 0 && split_dim >= 0 && split_dim < GGML_MAX_DIMS) {
                GGML_ASSERT(tensor->ne[split_dim] != 0);
                const int split_dim_view_src = ggml_backend_meta_get_split_state(tensor->view_src, /*assume_sync =*/ true).axis;
                GGML_ASSERT(split_dim_view_src >= 0 && split_dim_view_src < GGML_MAX_DIMS);

                // The offset can be internal to the data split, in those cases the view offset should not be scaled.
                // If however, the offset is larger than the data split then it needs to be scaled proportionally.
                bool split_internal_offset = t_ij->view_offs <= tensor->view_src->nb[split_dim_view_src];
                for (int i = 0; i < GGML_MAX_DIMS; i++) {
                    const size_t dim_size = tensor->ne[i] * tensor->nb[i];
                    if (tensor->view_offs <= dim_size && dim_size < tensor->nb[split_dim]) {
                        split_internal_offset = true;
                        break;
                    }
                }
                if (!split_internal_offset) {
                    t_ij->view_offs = t_ij->view_offs * ne[split_dim]/tensor->ne[split_dim];
                }
            }
        }
        // TODO: revisit once the graph allocator has been refactored, see https://github.com/ggml-org/llama.cpp/pull/25051#issuecomment-4842873396
        ggml_backend_buffer_t init_buf = simple_buf;
        if (t_ij->view_src != nullptr) {
            t_ij->data = (char *) t_ij->view_src->data + t_ij->view_offs;
            // views inherit the source slice's concrete sub-buffer (issue 22197)
            if (tensor->view_src != nullptr && ggml_backend_buffer_is_meta(tensor->view_src->buffer)
                    && t_ij->view_src->buffer != nullptr) {
                t_ij->buffer = t_ij->view_src->buffer;
                init_buf     = t_ij->view_src->buffer;
            }
        } else if (simple_buf != nullptr) {
            if (ggml_backend_buffer_is_multi_buffer(simple_buf)) {
                GGML_ABORT("multi buffers are not supported by the meta backend");
            }
            t_ij->data = (char *) ggml_backend_buffer_get_base(simple_buf)
                + size_t(tensor->data) - size_t(ggml_backend_buffer_get_base(tensor->buffer));
        }

        if (init_buf) {
            // the backend that owns the buffer will set .extra
            ggml_backend_buffer_init_tensor(init_buf, t_ij);
        } else {
            t_ij->extra = tensor->extra;
        }

        for (int i = 0; i < GGML_MAX_SRC; i++) {
            t_ij->src[i] = tensor->src[i];
            if (tensor->src[i] == tensor) {
                t_ij->src[i] = t_ij;
            } else if (t_ij->src[i] != nullptr && ggml_backend_buffer_is_meta(t_ij->src[i]->buffer)) {
                t_ij->src[i] = ggml_backend_meta_buffer_simple_tensor(tensor->src[i], j);
            }
        }
        if (host_experts) {
            ggml_backend_meta_host_expert_op(tensor, n_simple_bufs, j, t_ij);
        }

        simple_tensors.push_back(t_ij);
    }

    // If one of the sources has a zero-sized slice, disable the computation:
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (tensor->src[i] == nullptr || !ggml_backend_buffer_is_meta(tensor->src[i]->buffer)) {
            continue;
        }

        const ggml_backend_meta_split_state split_state_src = ggml_backend_meta_get_split_state(tensor->src[i], /*assume_sync =*/ true);
        if (split_state_src.axis < 0 || split_state_src.axis >= GGML_MAX_DIMS) {
            continue;
        }
        for (size_t j = 0; j < n_simple_bufs; j++) {
            int64_t ne_sum = 0;
            for (size_t s = 0; s < split_state_src.n_segments; s++) {
                ne_sum += split_state_src.ne[s*n_simple_bufs + j] * split_state_src.nr[s];
            }
            if (ne_sum == 0) {
                simple_tensors[j]->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
            }
        }
    }

    stc.simple_tensors[tensor] = simple_tensors;

    return GGML_STATUS_SUCCESS;
}

static enum ggml_status ggml_backend_meta_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(buffer));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) buffer->context;
    const bool is_static = buf_ctx->stc_static.simple_tensors.count(tensor) != 0;
    return ggml_backend_meta_buffer_init_tensor_impl(is_static ? buf_ctx->stc_static : buf_ctx->owned_container(), tensor);
}

// per-owner shard tensors are created in chunks of this many
static const ggml_init_params ggml_backend_meta_params_owned = {
    /*.mem_size   =*/ 4096*ggml_tensor_overhead(),
    /*.mem_buffer =*/ nullptr,
    /*.no_alloc   =*/ true,
};

// Byte ranges of a tensor split along axis 0-2. Every stripe (one step of the next axis) holds each
// device's pieces of every segment/repeat in turn, and a shard stripe holds that device's pieces in
// the same order, so any byte range maps onto one contiguous range of each shard: all get/set/memset
// of split tensors, whole-tensor or not, sync or async, go through these spans.
struct ggml_backend_meta_span {
    size_t full;  // offset in the meta tensor
    size_t local; // offset in the shard
    size_t size;
};

// The pieces of [offset, offset + size) that device j holds, in order. Along axis 0 a piece is made of
// quantization blocks, or for EXL3 of 16x16 tiles (32*bits bytes each) taken from each 16-row stripe.
static std::vector<ggml_backend_meta_span> ggml_backend_meta_spans(const ggml_tensor * tensor,
        const ggml_backend_meta_split_state & split, size_t n_bufs, size_t j, size_t offset, size_t size) {
    const int axis = split.axis;
    const bool exl3 = axis == GGML_BACKEND_SPLIT_AXIS_0 && ggml_type_is_exl3(tensor->type);
    const int64_t unit_elems = exl3 ? 16 : axis == GGML_BACKEND_SPLIT_AXIS_0 ? ggml_blck_size(tensor->type) : 1;
    const size_t  unit_bytes = exl3 ? 32 * ggml_exl3_bits(tensor->type) : tensor->nb[axis];
    // single-segment split states need not carry ne: each piece is then a whole shard stripe
    const bool whole = split.n_segments == 1 && split.nr[0] == 1;
    std::vector<size_t> piece(split.n_segments * n_bufs);
    size_t local_stripe = 0;
    for (size_t s = 0; s < split.n_segments; ++s) {
        for (size_t rank = 0; rank < n_bufs; ++rank) {
            const int64_t ne = whole ? ggml_backend_meta_buffer_simple_tensor(tensor, rank)->ne[axis] : split.ne[s*n_bufs + rank];
            GGML_ASSERT(ne % unit_elems == 0);
            piece[s*n_bufs + rank] = ne / unit_elems * unit_bytes;
        }
        local_stripe += split.nr[s] * piece[s*n_bufs + j];
    }
    const size_t stripe_bytes = tensor->ne[axis] / unit_elems * unit_bytes;
    const size_t n_stripes    = ggml_nbytes(tensor) / stripe_bytes;

    std::vector<ggml_backend_meta_span> spans;
    for (size_t stripe = offset / stripe_bytes; stripe < n_stripes && stripe * stripe_bytes < offset + size; ++stripe) {
        size_t full = stripe * stripe_bytes, local = stripe * local_stripe;
        for (size_t s = 0; s < split.n_segments; ++s) {
            for (size_t r = 0; r < split.nr[s]; ++r) {
                for (size_t rank = 0; rank < n_bufs; ++rank) {
                    const size_t bytes = piece[s*n_bufs + rank];
                    if (rank == j) {
                        const size_t lo = std::max(full, offset), hi = std::min(full + bytes, offset + size);
                        if (hi > lo) {
                            spans.push_back({ lo, local + lo - full, hi - lo });
                        }
                        local += bytes;
                    }
                    full += bytes;
                }
            }
        }
    }
    return spans;
}

// The meta-tensor stride of spans that one strided (2D) copy can move; 0 when they are uneven.
static size_t ggml_backend_meta_spans_stride(const std::vector<ggml_backend_meta_span> & spans) {
    const size_t stride = spans.size() > 1 ? spans[1].full - spans[0].full : spans[0].size;
    for (size_t i = 1; i < spans.size(); ++i) {
        if (spans[i].size != spans[0].size || spans[i].full - spans[i - 1].full != stride) {
            return 0;
        }
    }
    return stride;
}

// Moves a device's spans as ONE contiguous shard transfer, gathered/scattered through host staging.
static void ggml_backend_meta_spans_staged(ggml_tensor * shard, const std::vector<ggml_backend_meta_span> & spans,
        const void * upload, void * download, size_t offset) {
    const size_t start = spans.front().local;
    std::vector<uint8_t> staging(spans.back().local + spans.back().size - start);
    if (download) {
        ggml_backend_tensor_get(shard, staging.data(), start, staging.size());
    }
    for (const auto & s : spans) {
        uint8_t * stage = staging.data() + s.local - start;
        if (download) {
            memcpy(static_cast<uint8_t *>(download) + s.full - offset, stage, s.size);
        } else {
            memcpy(stage, static_cast<const uint8_t *>(upload) + s.full - offset, s.size);
        }
    }
    if (upload) {
        ggml_backend_tensor_set(shard, staging.data(), start, staging.size());
    }
}

static void ggml_backend_meta_buffer_memset_tensor(
        ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    const size_t n_bufs = ggml_backend_meta_buffer_n_bufs(buffer);
    const ggml_backend_meta_split_state split_state =
            ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ false);
    GGML_ASSERT(ggml_is_contiguous(tensor) || split_state.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);

    switch (split_state.axis) {
        case GGML_BACKEND_SPLIT_AXIS_0:
        case GGML_BACKEND_SPLIT_AXIS_1:
        case GGML_BACKEND_SPLIT_AXIS_2: {
            for (size_t j = 0; j < n_bufs; j++) {
                const auto spans = ggml_backend_meta_spans(tensor, split_state, n_bufs, j, offset, size);
                if (!spans.empty()) {
                    ggml_backend_tensor_memset(ggml_backend_meta_buffer_simple_tensor(tensor, j), value,
                        spans.front().local, spans.back().local + spans.back().size - spans.front().local);
                }
            }
        } break;
        case GGML_BACKEND_SPLIT_AXIS_PARTIAL:
        case GGML_BACKEND_SPLIT_AXIS_DISJOINT: {
            GGML_ASSERT(value == 0);
            [[fallthrough]];
        }
        case GGML_BACKEND_SPLIT_AXIS_MIRRORED: {
            for (size_t j = 0; j < n_bufs; j++) {
                ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                ggml_backend_tensor_memset(simple_tensor, value, offset, size);
            }
        } break;
        default: {
            GGML_ABORT("fatal error");
        }
    }
}

static void ggml_backend_meta_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    const size_t n_bufs = ggml_backend_meta_buffer_n_bufs(buffer);
    const ggml_backend_meta_split_state split_state = ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ false);
    GGML_ASSERT(ggml_is_contiguous(tensor) || split_state.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
    switch (split_state.axis) {
        case GGML_BACKEND_SPLIT_AXIS_0:
        case GGML_BACKEND_SPLIT_AXIS_1:
        case GGML_BACKEND_SPLIT_AXIS_2: {
            // Each device gets ONE set: backends that repack weights at upload time (e.g. the CUDA
            // Marlin paths) only do so for complete tensors, so pieces are staged rather than strided.
            for (size_t j = 0; j < n_bufs; j++) {
                const auto spans = ggml_backend_meta_spans(tensor, split_state, n_bufs, j, offset, size);
                ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                if (spans.size() == 1) {
                    ggml_backend_tensor_set(simple_tensor, (const char *) data + spans[0].full - offset, spans[0].local, spans[0].size);
                } else if (!spans.empty()) {
                    ggml_backend_meta_spans_staged(simple_tensor, spans, data, nullptr, offset);
                }
            }
        } break;
        case GGML_BACKEND_SPLIT_AXIS_MIRRORED: {
            for (size_t j = 0; j < n_bufs; j++) {
                ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                ggml_backend_tensor_set(simple_tensor, data, offset, size);
            }
        } break;
        case GGML_BACKEND_SPLIT_AXIS_PARTIAL: {
            GGML_ASSERT(tensor->type == GGML_TYPE_F32);
            GGML_ASSERT(offset % sizeof(float) == 0);
            GGML_ASSERT(size   % sizeof(float) == 0);
            const size_t n_values = size / sizeof(float);
            size_t n_contributors = 0;
            for (size_t j = 0; j < n_bufs; j++) {
                n_contributors += split_state.ne[j] != 0;
            }
            const bool has_contributor_mask = n_contributors != 0;
            if (!has_contributor_mask) {
                n_contributors = n_bufs;
            }
            std::vector<float> tmp(n_values);
            for (size_t i = 0; i < n_values; i++) {
                tmp[i] = ((const float *) data)[i] / n_contributors;
            }
            std::vector<float> zero;
            if (has_contributor_mask) {
                zero.resize(n_values, 0.0f);
            }
            for (size_t j = 0; j < n_bufs; j++) {
                ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                const float * partial = has_contributor_mask && split_state.ne[j] == 0 ? zero.data() : tmp.data();
                ggml_backend_tensor_set(simple_tensor, partial, offset, size);
            }
        } break;
        default: {
            GGML_ABORT("fatal error");
        }
    }
}

static void * ggml_backend_meta_get_pinned_scratch(ggml_backend_t backend, size_t size);

static bool ggml_backend_meta_get_disjoint_argmax(
        ggml_backend_t backend_async,
        const ggml_tensor * tensor,
        size_t n_bufs,
        void * data,
        size_t offset,
        size_t size) {
    if (!(tensor->op == GGML_OP_ARGMAX && tensor->type == GGML_TYPE_I32 &&
            ggml_get_op_params_i32(tensor, 3) < 0 && tensor->src[0] != nullptr)) {
        return false;
    }
    const int32_t K          = -ggml_get_op_params_i32(tensor, 3);
    const ggml_tensor * src0 = tensor->src[0];
    const int64_t nrows      = ggml_nrows(src0);
    const int64_t n_ids      = (int64_t) K * nrows;
    const size_t  n_i32      = (size_t) (2 * n_ids);
    const size_t  total_b    = n_i32 * sizeof(int32_t);
    GGML_ASSERT(ggml_nelements(tensor) == (int64_t) n_i32);
    GGML_ASSERT(offset + size <= total_b);

    const ggml_backend_meta_split_state src_ss = ggml_backend_meta_get_split_state(src0, /*assume_sync =*/ false);
    GGML_ASSERT(src_ss.axis == GGML_BACKEND_SPLIT_AXIS_0);
    const bool whole = src_ss.n_segments == 1 && src_ss.nr[0] == 1;
    int64_t whole_off_stack[16];
    std::vector<int64_t> whole_off_heap;
    int64_t * whole_off = whole_off_stack;
    if (n_bufs > 16) {
        whole_off_heap.resize(n_bufs, 0);
        whole_off = whole_off_heap.data();
    }
    if (whole) {
        int64_t acc = 0;
        for (size_t r = 0; r < n_bufs; ++r) {
            whole_off[r] = acc;
            acc += ggml_backend_meta_buffer_simple_tensor(src0, r)->ne[0];
        }
    }
    auto local_to_global = [&](size_t rank, int32_t lid) -> int32_t {
        if (lid < 0) {
            return -1;
        }
        if (whole) {
            return (int32_t) (whole_off[rank] + lid);
        }
        int64_t local_cur = 0;
        int64_t full_cur  = 0;
        for (size_t s = 0; s < src_ss.n_segments; ++s) {
            for (size_t rr = 0; rr < src_ss.nr[s]; ++rr) {
                for (size_t r = 0; r < n_bufs; ++r) {
                    const int64_t ne_r = src_ss.ne[s * n_bufs + r];
                    if (r == rank) {
                        if (lid < local_cur + ne_r) {
                            return (int32_t) (full_cur + (lid - local_cur));
                        }
                        local_cur += ne_r;
                    }
                    full_cur += ne_r;
                }
            }
        }
        return -1;
    };

    const bool use_stack = (n_bufs <= 8 && n_i32 <= 256);
    int32_t shards_stack[8 * 256];
    int32_t merged_stack[256];
    std::vector<int32_t> shards_heap;
    std::vector<int32_t> merged_heap;
    int32_t * shards_buf = shards_stack;
    int32_t * merged_buf = merged_stack;
    if (!use_stack) {
        shards_heap.resize(n_bufs * n_i32);
        merged_heap.resize(n_i32, 0);
        shards_buf = shards_heap.data();
        merged_buf = merged_heap.data();
    }
    if (backend_async != nullptr) {
        if (void * pinned = ggml_backend_meta_get_pinned_scratch(backend_async, n_bufs * total_b)) {
            shards_buf = (int32_t *) pinned;
        }
    }

    if (backend_async != nullptr) {
        // Issue all shard D2H transfers asynchronously on each device stream first so they overlap,
        // then synchronize each device once (no pre-sync needed because get_async is stream-ordered).
        for (size_t j = 0; j < n_bufs; ++j) {
            ggml_backend_tensor_get_async(
                ggml_backend_meta_simple_backend(backend_async, j),
                ggml_backend_meta_buffer_simple_tensor(tensor, j),
                shards_buf + j * n_i32, 0, total_b);
        }
        for (size_t j = 0; j < n_bufs; ++j) {
            ggml_backend_synchronize(ggml_backend_meta_simple_backend(backend_async, j));
        }
    } else {
        for (size_t j = 0; j < n_bufs; ++j) {
            ggml_backend_tensor_get(ggml_backend_meta_buffer_simple_tensor(tensor, j),
                shards_buf + j * n_i32, 0, total_b);
        }
    }

    struct cand_t { float val; int32_t id; };
    if (K == 1) {
        // Fast path for greedy top-1 argmax (avoids std::vector/std::sort per row).
        for (int64_t row = 0; row < nrows; ++row) {
            float   best_val = -1e38f;
            int32_t best_id  = -1;
            bool    has_any  = false;
            for (size_t j = 0; j < n_bufs; ++j) {
                const int32_t * sh = shards_buf + j * n_i32;
                const int32_t lid = sh[(size_t) row];
                if (lid < 0) {
                    continue;
                }
                float val = 0.0f;
                memcpy(&val, &sh[(size_t) (n_ids + row)], sizeof(float));
                const int32_t gid = local_to_global(j, lid);
                if (!has_any || val > best_val || (val == best_val && gid < best_id)) {
                    best_val = val;
                    best_id  = gid;
                    has_any  = true;
                }
            }
            merged_buf[(size_t) row] = best_id;
            int32_t bits = 0;
            memcpy(&bits, &best_val, sizeof(float));
            merged_buf[(size_t) (n_ids + row)] = bits;
        }
    } else {
        std::vector<cand_t> cands;
        cands.reserve(n_bufs * (size_t) K);
        for (int64_t row = 0; row < nrows; ++row) {
            cands.clear();
            for (size_t j = 0; j < n_bufs; ++j) {
                const int32_t * sh = shards_buf + j * n_i32;
                for (int32_t k = 0; k < K; ++k) {
                    const int32_t lid = sh[(size_t) (row * K + k)];
                    if (lid < 0) {
                        continue;
                    }
                    float val = 0.0f;
                    memcpy(&val, &sh[(size_t) (n_ids + row * K + k)], sizeof(float));
                    cands.push_back({ val, local_to_global(j, lid) });
                }
            }
            std::sort(cands.begin(), cands.end(), [](const cand_t & a, const cand_t & b) {
                if (a.val != b.val) {
                    return a.val > b.val;
                }
                return a.id < b.id;
            });
            for (int32_t k = 0; k < K; ++k) {
                if ((size_t) k < cands.size()) {
                    merged_buf[(size_t) (row * K + k)] = cands[(size_t) k].id;
                    int32_t bits = 0;
                    memcpy(&bits, &cands[(size_t) k].val, sizeof(float));
                    merged_buf[(size_t) (n_ids + row * K + k)] = bits;
                } else {
                    merged_buf[(size_t) (row * K + k)] = -1;
                    const float neg_inf = -1e38f;
                    int32_t bits = 0;
                    memcpy(&bits, &neg_inf, sizeof(float));
                    merged_buf[(size_t) (n_ids + row * K + k)] = bits;
                }
            }
        }
    }
    memcpy(data, (const char *) merged_buf + offset, size);
    return true;
}

static bool ggml_backend_meta_is_computed_partial(const ggml_tensor * tensor) {
    const ggml_tensor * root = tensor;
    while (root->view_src != nullptr) {
        root = root->view_src;
    }
    return root->op != GGML_OP_NONE;
}

static void ggml_backend_meta_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    const size_t n_bufs = ggml_backend_meta_buffer_n_bufs(buffer);
    const ggml_backend_meta_split_state split_state = ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ false);
    GGML_ASSERT(ggml_is_contiguous(tensor) ||
                split_state.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED ||
                (split_state.axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL && ggml_backend_meta_is_computed_partial(tensor)));
    switch (split_state.axis) {
        case GGML_BACKEND_SPLIT_AXIS_0:
        case GGML_BACKEND_SPLIT_AXIS_1:
        case GGML_BACKEND_SPLIT_AXIS_2: {
            for (size_t j = 0; j < n_bufs; j++) {
                const auto spans = ggml_backend_meta_spans(tensor, split_state, n_bufs, j, offset, size);
                if (spans.empty()) {
                    continue;
                }
                ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                const size_t stride = ggml_backend_meta_spans_stride(spans);
                if (stride != 0) {
                    ggml_backend_tensor_get_2d(simple_tensor, (char *) data + spans[0].full - offset, spans[0].local,
                        spans[0].size, spans.size(), spans[0].size, stride);
                } else {
                    ggml_backend_meta_spans_staged(simple_tensor, spans, nullptr, data, offset);
                }
            }
        } break;
        case GGML_BACKEND_SPLIT_AXIS_MIRRORED: {
            // TODO other simple backend may be better
            const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, 0);
            ggml_backend_tensor_get(simple_tensor, data, offset, size);
        } break;
        case GGML_BACKEND_SPLIT_AXIS_PARTIAL: {
            if (ggml_backend_meta_is_computed_partial(tensor)) {
                // A computed PARTIAL tensor is AllReduced in-place across ranks, so shard 0 holds the completed replica.
                const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, 0);
                ggml_backend_tensor_get(simple_tensor, data, offset, size);
                break;
            }
            // Static uncomputed PARTIAL parameter/bias (op == NONE) is stored as val / n_contributors per
            // contributor rank and never AllReduced: reconstruct the logical value by summing across shards.
            GGML_ASSERT(tensor->type == GGML_TYPE_F32);
            GGML_ASSERT(offset % sizeof(float) == 0);
            GGML_ASSERT(size   % sizeof(float) == 0);
            const size_t n_values = size / sizeof(float);
            ggml_backend_tensor_get(ggml_backend_meta_buffer_simple_tensor(tensor, 0), data, offset, size);
            float * sum = (float *) data;
            std::vector<float> tmp(n_values);
            for (size_t j = 1; j < n_bufs; j++) {
                ggml_backend_tensor_get(ggml_backend_meta_buffer_simple_tensor(tensor, j), tmp.data(), offset, size);
                for (size_t i = 0; i < n_values; i++) {
                    sum[i] += tmp[i];
                }
            }
        } break;
        case GGML_BACKEND_SPLIT_AXIS_DISJOINT: {
            if (ggml_backend_meta_get_disjoint_argmax(nullptr, tensor, n_bufs, data, offset, size)) {
                break;
            }
            // every row is non-zero on one device and never all-reduced in place: the value is the sum of the devices
            GGML_ASSERT(tensor->type == GGML_TYPE_F32);
            GGML_ASSERT(offset % sizeof(float) == 0);
            GGML_ASSERT(size   % sizeof(float) == 0);
            const size_t n_values = size / sizeof(float);
            ggml_backend_tensor_get(ggml_backend_meta_buffer_simple_tensor(tensor, 0), data, offset, size);
            float * sum = (float *) data;
            std::vector<float> tmp(n_values);
            for (size_t j = 1; j < n_bufs; j++) {
                ggml_backend_tensor_get(ggml_backend_meta_buffer_simple_tensor(tensor, j), tmp.data(), offset, size);
                for (size_t i = 0; i < n_values; i++) {
                    sum[i] += tmp[i];
                }
            }
        } break;
        default: {
            GGML_ABORT("fatal error");
        }
    }
}

static void ggml_backend_meta_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    const size_t n_buffers = ggml_backend_meta_buffer_n_bufs(buffer);
    for (size_t i = 0; i < n_buffers; i++) {
        ggml_backend_buffer_clear(ggml_backend_meta_buffer_simple_buffer(buffer, i), value);
    }
}

static void ggml_backend_meta_buffer_reset(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(buffer));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) buffer->context;
    for (size_t i = 0; i < buf_ctx->bufs.size(); i++) {
        ggml_backend_buffer_reset(ggml_backend_meta_buffer_simple_buffer(buffer, i));
    }
}

static const ggml_backend_buffer_i ggml_backend_meta_buffer_iface = {
    /* .free_buffer     = */ ggml_backend_meta_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_meta_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_meta_buffer_init_tensor,
    /* .memset_tensor   = */ ggml_backend_meta_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_meta_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_meta_buffer_get_tensor,
    /* .set_tensor_2d   = */ nullptr,
    /* .get_tensor_2d   = */ nullptr,
    /* .cpy_tensor      = */ nullptr,
    /* .clear           = */ ggml_backend_meta_buffer_clear,
    /* .reset           = */ ggml_backend_meta_buffer_reset,
};

bool ggml_backend_buffer_is_meta(ggml_backend_buffer_t buf) {
    return buf != nullptr && buf->iface.free_buffer == ggml_backend_meta_buffer_iface.free_buffer;
}

void ggml_backend_meta_buffer_set_usage(ggml_backend_buffer_t buffer, enum ggml_backend_buffer_usage usage) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(buffer));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) buffer->context;
    for (size_t i = 0; i < buf_ctx->bufs.size(); i++) {
        if (buf_ctx->bufs[i]) {
            ggml_backend_buffer_set_usage(buf_ctx->bufs[i].get(), usage);
        }
    }
}

static ggml_backend_buffer_t ggml_backend_meta_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    const size_t n_simple_bufts = ggml_backend_meta_buft_n_bufts(buft);

    ggml_backend_meta_simple_tensor_container stc_static;

    size_t max_size = 0;
    std::vector<ggml_backend_buffer_t> bufs;
    bufs.reserve(n_simple_bufts);
    for (size_t i = 0; i < n_simple_bufts; i++) {
        bufs.push_back(ggml_backend_buft_alloc_buffer(ggml_backend_meta_buft_simple_buft(buft, i), size));
        GGML_ASSERT(bufs.back() != nullptr);
        max_size = std::max(max_size, ggml_backend_buffer_get_size(bufs.back()));
    }
    ggml_backend_meta_buffer_context * buf_ctx = new ggml_backend_meta_buffer_context(stc_static, ggml_backend_meta_params_owned, bufs);

    return ggml_backend_buffer_init(buft, ggml_backend_meta_buffer_iface, buf_ctx, max_size);
}

static ggml_backend_buffer_t ggml_backend_meta_alloc_tensors_ext(
        ggml_backend_buffer_type_t buft, ggml_tensor ** tensors, int n_tensors,
        ggml_backend_meta_alloc_simple_t alloc, void * userdata) {
    const size_t n_simple_bufts = ggml_backend_meta_buft_n_bufts(buft);

    const ggml_init_params params_static = {
        /*.mem_size   =*/ n_tensors * ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_backend_meta_simple_tensor_container stc_static(params_static, n_simple_bufts);

    std::vector<ggml_backend_buffer_t> bufs(n_simple_bufts, nullptr);
    ggml_backend_meta_buffer_context * meta_buf_ctx = new ggml_backend_meta_buffer_context(stc_static, ggml_backend_meta_params_owned, bufs);

    ggml_backend_buffer_t meta_buf = ggml_backend_buffer_init(buft, ggml_backend_meta_buffer_iface, meta_buf_ctx, 0);
    for (int i = 0; i < n_tensors; i++) {
        ggml_tensor * t = tensors[i];
        t->buffer = meta_buf;
        ggml_backend_meta_buffer_init_tensor_impl(meta_buf_ctx->stc_static, t);
        t->data = (void *) 0x2000000000000000; // FIXME
    }
    for (size_t i = 0; i < n_simple_bufts; i++) {
        ggml_context * ctx = meta_buf_ctx->stc_static.ctxs[i].get();
        ggml_backend_buffer_type_t simple_buft = ggml_backend_meta_buft_simple_buft(buft, i);

        if (alloc != nullptr) {
            // caller-managed allocation: the callback places every non-view shard tensor
            // (data + buffer); views are finalized below
            meta_buf_ctx->bufs[i].reset(alloc(i, simple_buft, ctx, userdata));
        } else {
            // If a ggml_context only has zero-sized tensors, ggml_backend_alloc_ctx_tensors_from_buft returns NULL.
            // For those edge cases, allocate a dummy buffer instead.
            bool any_nonzero_slice = false;
            for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
                if (ggml_nelements(t) != 0) {
                    any_nonzero_slice = true;
                    break;
                }
            }
            if (any_nonzero_slice) {
                meta_buf_ctx->bufs[i].reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx, simple_buft));
            } else {
                meta_buf_ctx->bufs[i].reset(ggml_backend_buft_alloc_buffer(simple_buft, 0));
                for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
                    t->buffer = meta_buf_ctx->bufs[i].get();
                }
            }
        }
        if (!meta_buf_ctx->bufs[i]) {
            // allocation failed (callback refusal or device OOM) — fail like the non-meta
            // allocator does so the caller can surface a load error instead of crashing
            ggml_backend_buffer_free(meta_buf); // frees the already-installed simple buffers
            return nullptr;
        }
        if (alloc != nullptr) {
            // finalize any views the callback left untouched (it only owes the non-view tensors);
            // a callback that finalized its own views is fine — those are skipped by the null check
            for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
                if (t->view_src != nullptr && t->buffer == nullptr) {
                    ggml_backend_view_init(t);
                }
            }
        }
        meta_buf->size = std::max(meta_buf->size, ggml_backend_buffer_get_size(meta_buf_ctx->bufs[i].get()));
    }
    return meta_buf;
}

static ggml_backend_buffer_t ggml_backend_meta_buffer_type_alloc_buffer_n(
        ggml_backend_buffer_type_t buft, ggml_tensor ** tensors, int n_tensors) {
    return ggml_backend_meta_alloc_tensors_ext(buft, tensors, n_tensors, nullptr, nullptr);
}

ggml_backend_buffer_t ggml_backend_meta_alloc_ctx_tensors_from_buft_ext(
        ggml_context * ctx, ggml_backend_buffer_type_t buft, ggml_backend_meta_alloc_simple_t alloc, void * userdata) {
    std::vector<ggml_tensor *> tensors;
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
        tensors.push_back(t);
    }
    return ggml_backend_meta_alloc_tensors_ext(buft, tensors.data(), int(tensors.size()), alloc, userdata);
}

//
// meta backend
//

static ggml_guid_t ggml_backend_meta_guid() {
    static ggml_guid guid = {0xf1, 0x0e, 0x34, 0xcf, 0x9c, 0x6f, 0x43, 0xcb, 0x96, 0x92, 0xbe, 0x8e, 0xbb, 0x71, 0x3f, 0xda};
    return &guid;
}

// One long-lived worker thread per extra device. Spawning 7 std::threads per step launch (or per uncaptured
// compute) costs ≈0.6 ms of skew between the first and last device's launch, which every first all-reduce of
// the step then absorbs; the pool wakes all workers with one notification. Workers sleep between jobs.
struct ggml_backend_meta_thread_pool {
    std::vector<std::thread>             threads;
    std::mutex                           m;
    std::condition_variable              cv;
    void (*job_fn)(void *, size_t)       = nullptr;
    void * job_ctx                       = nullptr;
    std::atomic<size_t>                  generation{0};
    std::atomic<size_t>                  done{0};
    std::atomic<size_t>                  active_workers{0};
    std::atomic<int>                     sleeping{0};
    std::atomic<bool>                    stop{false};

    ~ggml_backend_meta_thread_pool() {
        {
            std::lock_guard<std::mutex> lock(m);
            stop = true;
        }
        cv.notify_all();
        for (auto & t : threads) {
            if (t.joinable()) {
                t.join();
            }
        }
    }

    // Pre-allocate and spawn worker threads for `n` participants BEFORE publishing any job
    // so host OOM or thread-creation failure can be translated to GGML_STATUS_ALLOC_FAILED
    // before any rank submits work.
    bool prepare(size_t n) {
        try {
            if (n > 1) {
                threads.reserve(n - 1);
            }
            while (threads.size() + 1 < n) {
                const size_t j = threads.size() + 1;
                threads.emplace_back([this, j]() {
                    size_t seen = 0;
                    int64_t last_active = ggml_time_us();
                    for (;;) {
                        size_t g = generation.load(std::memory_order_acquire);
                        while (g == seen) {
                            if (stop.load(std::memory_order_relaxed)) {
                                return;
                            }
                            if (ggml_time_us() - last_active < 15000) {
                                for (int p = 0; p < 32; ++p) {
                                    ggml_meta_cpu_pause();
                                }
                                g = generation.load(std::memory_order_acquire);
                                continue;
                            }
                            sleeping.fetch_add(1, std::memory_order_seq_cst);
                            {
                                std::unique_lock<std::mutex> lock(m);
                                cv.wait(lock, [&] { return stop.load(std::memory_order_relaxed) || generation.load(std::memory_order_seq_cst) != seen; });
                            }
                            sleeping.fetch_sub(1, std::memory_order_seq_cst);
                            g = generation.load(std::memory_order_acquire);
                        }
                        if (stop.load(std::memory_order_relaxed)) {
                            return;
                        }
                        seen = g;
                        if (j <= active_workers.load(std::memory_order_relaxed)) {
                            job_fn(job_ctx, j);
                            done.fetch_add(1, std::memory_order_release);
                        }
                        last_active = ggml_time_us();
                    }
                });
            }
            return true;
        } catch (const std::bad_alloc &) {
            return false;
        } catch (const std::system_error &) {
            return false;
        }
    }

    // Allocation-free dispatch of `fn(j)` for j = 1..n-1 on pre-spawned workers and fn(0) on caller.
    // Caller must have ensured `prepare(n)` returned true before invoking `run_prepared`.
    template <typename Fn>
    void run_prepared(size_t n, Fn && fn) {
        using FnT = typename std::remove_reference<Fn>::type;
        job_fn  = [](void * ctx, size_t j) { (*static_cast<FnT *>(ctx))(j); };
        job_ctx = static_cast<void *>(&fn);
        active_workers.store(n - 1, std::memory_order_relaxed);
        done.store(0, std::memory_order_relaxed);
        generation.fetch_add(1, std::memory_order_seq_cst);
        if (sleeping.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lock(m);
            cv.notify_all();
        }
        fn(0);
        while (done.load(std::memory_order_acquire) != n - 1) {
            ggml_meta_cpu_pause();
        }
    }
};

struct ggml_backend_meta_context {
    struct cgraph_config {
        ggml_cgraph * cgraph_main = nullptr;
        int           offset      = 0; // Node offset vs. original graph

        std::vector<ggml_cgraph *> cgraphs_aux;
    };
    struct backend_config {
        ggml_backend_t backend;

        std::vector<cgraph_config>           cgraphs;
        std::vector<ggml_tensor *>           nodes;
        std::vector<ggml_backend_buffer_ptr> bufs;

        // Per-backend upload handoff hooks negotiated unconditionally (even when comm_ctx == nullptr
        // for heterogeneous backend sets): stage+drain v2 are paired strictly, and flush_uploads is
        // populated only when v2 is present (guaranteeing the legacy wait entry point is non-staging).
        ggml_backend_step_wait_uploads_t step_stage_uploads = nullptr;
        ggml_backend_step_wait_uploads_t step_drain_uploads = nullptr;
        ggml_backend_step_wait_uploads_t step_flush_uploads = nullptr;

        backend_config(ggml_backend_t backend, const size_t n_reduce_steps) : backend(backend) {
            bufs.resize(n_reduce_steps);
        }
    };
    std::string                 name;
    std::vector<backend_config> backend_configs;
    ggml_context_ptr            ctx;
    std::vector<ggml_cgraph *>  cgraphs_aux;
    std::vector<ggml_tensor *>  nodes_aux;
    // Delayed-reduction inactive-shard COMPUTE suppressions for the currently built graph (rank j, node index ii).
    // Kept plan-local and applied/restored via RAII around compute so buffer tensors never keep stale cleared flags.
    std::vector<std::pair<size_t, int>> suppressed_nodes;
    size_t                      n_reduce_steps = 0;
    bool                        init_ok        = false;
    int                         max_nnodes    = 0;
    size_t                      max_tmp_size  = 0;
    size_t                      max_subgraphs         = 0;
    size_t                      n_subgraphs           = 0;
    bool                        reduce_final_subgraph = false;
    uint64_t                    uid                   = 0;

    void *                               comm_ctx       = nullptr;
    ggml_backend_comm_allreduce_tensor_t comm_allreduce = nullptr;
    // optional per-rank enqueue (one issuer thread per device); returns false when the message needs the collective.
    // `next` is the rank's subgraph that follows the reduce (the backend may prefetch its weights); the proc name
    // carries _v2 since `next` was added, so a core and a backend of mismatched versions fall back to the collective.
    typedef bool (*comm_allreduce_rank_t)(void * comm_ctx, struct ggml_tensor ** tensors, int rank, const struct ggml_cgraph * next);
    typedef bool (*comm_allreduce_rank_v4_t)(void * comm_ctx, struct ggml_tensor ** tensors, int rank, const struct ggml_cgraph * next,
                                             const struct ggml_cgraph * const * next_all,
                                             const struct ggml_cgraph * const * cur_all);
    typedef bool (*comm_allreduce_prepare_rank_v4_t)(void * comm_ctx, struct ggml_tensor ** tensors, int rank, const struct ggml_cgraph * next,
                                                     const struct ggml_cgraph * const * next_all,
                                                     const struct ggml_cgraph * const * cur_all);
    typedef void (*comm_allreduce_cancel_rank_v4_t)(void * comm_ctx, int rank);
    comm_allreduce_rank_t            comm_allreduce_rank            = nullptr;
    comm_allreduce_rank_v4_t         comm_allreduce_rank_v4         = nullptr;
    comm_allreduce_prepare_rank_v4_t comm_allreduce_prepare_rank_v4 = nullptr;
    comm_allreduce_cancel_rank_v4_t  comm_allreduce_cancel_rank_v4  = nullptr;

    // whole-step capture (see ggml_backend_step_*_t): one recorded device graph per backend per
    // ggml graph uid, replayed with a single launch per device instead of a host-driven fan-out
    // of every subgraph and all-reduce
    ggml_backend_step_capturable_t    step_capturable       = nullptr;
    ggml_backend_step_epoch_t         step_epoch            = nullptr;
    bool                              has_unhandled_uploads = false; // true if any backend exports legacy wait without v2 stage+drain
    ggml_backend_step_capture_begin_t step_capture_begin = nullptr;
    ggml_backend_step_capture_end_t   step_capture_end   = nullptr;
    ggml_backend_step_launch_t        step_launch        = nullptr;
    ggml_backend_step_free_t          step_free          = nullptr;
    typedef void * (*step_layout_lock_t)(ggml_backend_t * backends, size_t n_backends);
    typedef void   (*step_layout_unlock_t)(ggml_backend_t * backends, size_t n_backends, void * lease);
    step_layout_lock_t                step_layout_lock   = nullptr;
    step_layout_unlock_t              step_layout_unlock = nullptr;
    struct step_record {
        uint64_t              sig = 0;            // structural signature of the graph (0 = free slot)
        bool                  valid = false;      // false = this shape is known not to capture; don't retry
        std::vector<void *>   steps;              // one per backend
        std::vector<uint64_t> epochs;             // per backend, at capture
        int64_t               last_used = 0;
        size_t                nodes = 0;          // original GGML graph size, for retention budgeting
    };
    std::vector<step_record> step_records;
    ggml_backend_meta_thread_pool pool; // per-device launch/issue workers
    // EXP GGML_CUDA_GRAPH_STATS: computes, subgraph rebuilds and their host time
    uint64_t stats_calls = 0, stats_rebuilds = 0, stats_nodes = 0;
    int64_t  stats_us = 0, stats_us_rebuild = 0;
    uint64_t                 step_last_sig    = 0;
    int                      step_same_sig    = 0;   // consecutive computes with the same signature (warmup)
    // sightings per signature over the whole run: a decode-class shape that recurs non-consecutively (the
    // server's 4-token checkpoint tail after every prompt) is recorded on its second sighting
    std::unordered_map<uint64_t, int> step_sightings;
    // signature per graph uid: a graph the caller reuses unchanged keeps its uid, and the per-layer split graphs
    // alternate, so a single cached entry was rehashed on every call (~70 us per decode split)
    std::unordered_map<uint64_t, uint64_t> step_sig_by_uid;
    size_t                   cur_min_reduce   = 0;   // smallest all-reduce of the last rebuilt graph (bytes)
    bool                     step_graphs      = false;

    void step_record_free(step_record & rec) noexcept {
        for (size_t j = 0; j < rec.steps.size(); j++) {
            if (void * handle = rec.steps[j]) {
                // Clear slot BEFORE teardown callback so a freed handle can never remain cached.
                rec.steps[j] = nullptr;
                step_free(backend_configs[j].backend, handle);
            }
        }
    }

    void step_records_free() noexcept {
        for (auto & rec : step_records) {
            step_record_free(rec);
        }
        step_records.clear();
    }

    void step_record_add(step_record rec) {
        // Own the incoming step handles across every subsequent operation (reserve, eviction, push_back).
        struct incoming_rec_guard {
            ggml_backend_meta_context * ctx;
            step_record &               rec;
            bool                        armed = true;
            ~incoming_rec_guard() {
                if (armed) {
                    ctx->step_record_free(rec);
                }
            }
        } guard{ this, rec, true };

        // Bound successful and failed captures alike. Invalid overrides keep
        // the default; zero must not try to evict from an empty cache.
        static const size_t records_override = []() -> size_t {
            if (const char * value = getenv("GGML_META_STEP_RECORDS")) {
                size_t parsed = 0;
                const char * end = value + strlen(value);
                const auto result = std::from_chars(value, end, parsed);
                if (result.ec == std::errc{} && result.ptr == end && parsed > 0) {
                    return parsed;
                }
                GGML_LOG_WARN("invalid GGML_META_STEP_RECORDS value '%s'; using automatic budget\n", value);
            }
            return 0;
        }();
        size_t nodes = rec.nodes;
        for (const auto & existing : step_records) {
            nodes += existing.nodes;
        }
        const bool will_evict = !step_records.empty() &&
            ggml_backend_meta_step_cache_over_budget(step_records.size() + 1, nodes, records_override);
        if (!will_evict) {
            // Reserve growth capacity BEFORE modifying cache state; if this throws, guard frees rec.
            step_records.reserve(step_records.size() + 1);
        }
        while (!step_records.empty() &&
                ggml_backend_meta_step_cache_over_budget(step_records.size() + 1, nodes, records_override)) {
            auto oldest = std::min_element(step_records.begin(), step_records.end(),
                    [](const step_record & a, const step_record & b) { return a.last_used < b.last_used; });
            step_record_free(*oldest);
            nodes -= oldest->nodes;
            step_records.erase(oldest);
        }
        rec.last_used = ggml_time_us();
        step_records.push_back(std::move(rec));
        guard.armed = false;
    }

    ggml_backend_meta_context(ggml_backend_dev_t meta_dev, const char * params) {
        try {
        const size_t n_devs = ggml_backend_meta_dev_n_devs(meta_dev);
        n_reduce_steps = n_devs > 0 ? (size_t) std::ceil(std::log2(n_devs)) : 0;
        name = "Meta(";
        std::vector<ggml_backend_t> simple_backends;
        backend_configs.reserve(n_devs);
        simple_backends.reserve(n_devs);
        for (size_t i = 0; i < n_devs; i++) {
            ggml_backend_dev_t simple_dev = ggml_backend_meta_dev_simple_dev(meta_dev, i);
            if (i > 0) {
                name += ",";
            }
            name += ggml_backend_dev_name(simple_dev);
            ggml_backend_t simple_backend = ggml_backend_dev_init(simple_dev, params);
            if (simple_backend == nullptr) {
                return; // ~ggml_backend_meta_context frees previously initialized backends
            }
            struct simple_backend_guard {
                ggml_backend_t b;
                ~simple_backend_guard() {
                    if (b != nullptr) {
                        ggml_backend_free(b);
                    }
                }
            } sb_guard{ simple_backend };
            backend_configs.emplace_back(simple_backend, n_reduce_steps);
            sb_guard.b = nullptr; // ownership transferred to backend_configs
            simple_backends.push_back(simple_backend);
        }
        name += ")";

        // Negotiate per-backend upload handoff hooks unconditionally (even when comm_ctx == nullptr
        // for heterogeneous backend sets): require the complete v2 stage+drain+nonthrowing-flush triple
        // (`ggml_backend_step_flush_uploads_v2`) before allowing cross-thread worker dispatch or step graphs;
        // any legacy or partial export (including prior plugins exporting only legacy step_wait_uploads)
        // disables cross-thread dispatch so every compute stays on the calling thread.
        bool all_have_v2_uploads = (n_devs > 0);
        for (size_t i = 0; i < n_devs; i++) {
            ggml_backend_reg_t reg_i = ggml_backend_dev_backend_reg(ggml_backend_get_device(simple_backends[i]));
            auto stage_v2 = (ggml_backend_step_wait_uploads_t) ggml_backend_reg_get_proc_address(reg_i, "ggml_backend_step_stage_uploads_v2");
            auto drain_v2 = (ggml_backend_step_wait_uploads_t) ggml_backend_reg_get_proc_address(reg_i, "ggml_backend_step_drain_uploads_v2");
            auto flush_v2 = (ggml_backend_step_wait_uploads_t) ggml_backend_reg_get_proc_address(reg_i, "ggml_backend_step_flush_uploads_v2");
            auto wait_imm = (ggml_backend_step_wait_uploads_t) ggml_backend_reg_get_proc_address(reg_i, "ggml_backend_step_wait_uploads");
            if (stage_v2 != nullptr && drain_v2 != nullptr && flush_v2 != nullptr) {
                backend_configs[i].step_stage_uploads = stage_v2;
                backend_configs[i].step_drain_uploads = drain_v2;
                backend_configs[i].step_flush_uploads = flush_v2;
            } else {
                all_have_v2_uploads = false;
                if (stage_v2 != nullptr || drain_v2 != nullptr || flush_v2 != nullptr || wait_imm != nullptr) {
                    has_unhandled_uploads = true;
                }
            }
        }

        if (n_devs > 1) {
            ggml_backend_comm_init_t comm_init = (ggml_backend_comm_init_t) ggml_backend_reg_get_proc_address(
                ggml_backend_dev_backend_reg(ggml_backend_get_device(simple_backends[0])), "ggml_backend_comm_init");
            if (comm_init != nullptr) {
                comm_ctx = comm_init(simple_backends.data(), simple_backends.size());
            }
        }
        if (comm_ctx != nullptr) {
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(simple_backends[0]));
            comm_allreduce = (ggml_backend_comm_allreduce_tensor_t)
                ggml_backend_reg_get_proc_address(reg, "ggml_backend_comm_allreduce_tensor");
            GGML_ASSERT(comm_allreduce != nullptr);
            // Select v5 prepare + submit + cancel strictly as a matched bundle; do not look up
            // historical v3/v4 names so older plugins without the cancel lifecycle fall back safely to v2.
            comm_allreduce_rank_v4 = (comm_allreduce_rank_v4_t)
                ggml_backend_reg_get_proc_address(reg, "ggml_backend_comm_allreduce_tensor_rank_v5");
            comm_allreduce_prepare_rank_v4 = (comm_allreduce_prepare_rank_v4_t)
                ggml_backend_reg_get_proc_address(reg, "ggml_backend_comm_allreduce_prepare_rank_v5");
            comm_allreduce_cancel_rank_v4 = (comm_allreduce_cancel_rank_v4_t)
                ggml_backend_reg_get_proc_address(reg, "ggml_backend_comm_allreduce_cancel_rank_v5");
            if (comm_allreduce_rank_v4 == nullptr ||
                    comm_allreduce_prepare_rank_v4 == nullptr ||
                    comm_allreduce_cancel_rank_v4 == nullptr) {
                comm_allreduce_rank_v4         = nullptr;
                comm_allreduce_prepare_rank_v4 = nullptr;
                comm_allreduce_cancel_rank_v4  = nullptr;
            }
            comm_allreduce_rank = (comm_allreduce_rank_t)
                ggml_backend_reg_get_proc_address(reg, "ggml_backend_comm_allreduce_tensor_rank_v2");

            step_capturable    = (ggml_backend_step_capturable_t)    ggml_backend_reg_get_proc_address(reg, "ggml_backend_step_capturable");
            step_epoch         = (ggml_backend_step_epoch_t)         ggml_backend_reg_get_proc_address(reg, "ggml_backend_step_epoch");
            step_capture_begin = (ggml_backend_step_capture_begin_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_step_capture_begin");
            step_capture_end   = (ggml_backend_step_capture_end_t)   ggml_backend_reg_get_proc_address(reg, "ggml_backend_step_capture_end");
            step_launch        = (ggml_backend_step_launch_t)        ggml_backend_reg_get_proc_address(reg, "ggml_backend_step_launch");
            step_free          = (ggml_backend_step_free_t)          ggml_backend_reg_get_proc_address(reg, "ggml_backend_step_free");
            step_layout_lock   = (step_layout_lock_t)                ggml_backend_reg_get_proc_address(reg, "ggml_backend_step_layout_lock");
            step_layout_unlock = (step_layout_unlock_t)              ggml_backend_reg_get_proc_address(reg, "ggml_backend_step_layout_unlock");
            step_graphs = step_capturable && step_epoch && all_have_v2_uploads &&
                          step_capture_begin && step_capture_end && step_launch && step_free &&
                          getenv("GGML_META_NO_STEP_GRAPHS") == nullptr;
        }
        init_ok = true;
        } catch (const std::bad_alloc &) {
            init_ok = false; // ~ggml_backend_meta_context frees previously initialized backends
        }
    }

    ggml_backend_buffer_t disjoint_argmax_pinned = nullptr;
    size_t                disjoint_argmax_pinned_size = 0;

    ~ggml_backend_meta_context() {
        if (disjoint_argmax_pinned != nullptr) {
            ggml_backend_buffer_free(disjoint_argmax_pinned);
            disjoint_argmax_pinned = nullptr;
            disjoint_argmax_pinned_size = 0;
        }
        step_records_free();
        if (comm_ctx != nullptr) {
            ggml_backend_comm_free_t comm_free = (ggml_backend_comm_free_t) ggml_backend_reg_get_proc_address(
                ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_configs[0].backend)), "ggml_backend_comm_free");
            GGML_ASSERT(comm_free != nullptr);
            comm_free(comm_ctx);
        }
        for (auto & bc : backend_configs) {
            ggml_backend_free(bc.backend);
        }
    }
};

static const char * ggml_backend_meta_get_name(ggml_backend_t backend) {
    GGML_ASSERT(ggml_backend_is_meta(backend));
    const ggml_backend_meta_context * backend_ctx = (const ggml_backend_meta_context *) backend->context;
    return backend_ctx->name.c_str();
}

static void ggml_backend_meta_free(ggml_backend_t backend) {
    GGML_ASSERT(ggml_backend_is_meta(backend));
    ggml_backend_meta_context * backend_ctx = (ggml_backend_meta_context *) backend->context;
    delete backend_ctx;
    delete backend;
}

static void * ggml_backend_meta_get_pinned_scratch(ggml_backend_t backend, size_t size) {
    if (!backend || !ggml_backend_is_meta(backend) || size == 0) {
        return nullptr;
    }
    ggml_backend_meta_context * ctx = (ggml_backend_meta_context *) backend->context;
    if (ctx->disjoint_argmax_pinned != nullptr && ctx->disjoint_argmax_pinned_size >= size) {
        return ggml_backend_buffer_get_base(ctx->disjoint_argmax_pinned);
    }
    if (ctx->backend_configs.empty()) {
        return nullptr;
    }
    ggml_backend_dev_t dev0 = ggml_backend_get_device(ctx->backend_configs[0].backend);
    ggml_backend_buffer_type_t host_buft = dev0 ? ggml_backend_dev_host_buffer_type(dev0) : nullptr;
    if (!host_buft) {
        return nullptr;
    }
    const size_t alloc_sz = std::max<size_t>(size, 4096);
    ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(host_buft, alloc_sz);
    if (!buf) {
        return nullptr;
    }
    if (ctx->disjoint_argmax_pinned != nullptr) {
        ggml_backend_buffer_free(ctx->disjoint_argmax_pinned);
    }
    ctx->disjoint_argmax_pinned      = buf;
    ctx->disjoint_argmax_pinned_size = alloc_sz;
    return ggml_backend_buffer_get_base(buf);
}

// An async get/set of a split tensor as one strided copy per device. Pieces that need host staging
// cannot outlive this call, so when any device has uneven pieces nothing is issued and the caller
// synchronizes and takes the sync path instead.
static bool ggml_backend_meta_spans_async(ggml_backend_t backend, const ggml_tensor * tensor,
        const ggml_backend_meta_split_state & split, const void * upload, void * download, size_t offset, size_t size) {
    GGML_ASSERT(ggml_is_contiguous(tensor));
    const size_t n_backends = ggml_backend_meta_n_backends(backend);
    std::vector<std::vector<ggml_backend_meta_span>> spans(n_backends);
    std::vector<size_t> strides(n_backends);
    for (size_t j = 0; j < n_backends; j++) {
        spans[j] = ggml_backend_meta_spans(tensor, split, n_backends, j, offset, size);
        if (!spans[j].empty() && (strides[j] = ggml_backend_meta_spans_stride(spans[j])) == 0) {
            return false;
        }
    }
    for (size_t j = 0; j < n_backends; j++) {
        if (spans[j].empty()) {
            continue;
        }
        ggml_backend_t simple_backend = ggml_backend_meta_simple_backend(backend, j);
        ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
        const ggml_backend_meta_span & s = spans[j][0];
        if (upload) {
            ggml_backend_tensor_set_2d_async(simple_backend, simple_tensor, (const char *) upload + s.full - offset, s.local,
                s.size, spans[j].size(), s.size, strides[j]);
        } else {
            ggml_backend_tensor_get_2d_async(simple_backend, simple_tensor, (char *) download + s.full - offset, s.local,
                s.size, spans[j].size(), s.size, strides[j]);
        }
    }
    return true;
}

static void ggml_backend_meta_set_tensor_async(ggml_backend_t backend, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    const size_t n_backends = ggml_backend_meta_n_backends(backend);
    const auto split_state = ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ false);

    switch (split_state.axis) {
        case GGML_BACKEND_SPLIT_AXIS_0:
        case GGML_BACKEND_SPLIT_AXIS_1:
        case GGML_BACKEND_SPLIT_AXIS_2: {
            if (!ggml_backend_meta_spans_async(backend, tensor, split_state, data, nullptr, offset, size)) {
                ggml_backend_synchronize(backend);
                ggml_backend_tensor_set(tensor, data, offset, size);
            }
        } break;
        case GGML_BACKEND_SPLIT_AXIS_MIRRORED: {
            for (size_t j = 0; j < n_backends; j++) {
                ggml_backend_tensor_set_async(
                    ggml_backend_meta_simple_backend(backend, j), ggml_backend_meta_buffer_simple_tensor(tensor, j), data, offset, size);
            }
        } break;
        default: {
            GGML_ABORT("fatal error");
        }
    }
}

static void ggml_backend_meta_get_tensor_async(ggml_backend_t backend, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    const auto split_state = ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ false);

    switch (split_state.axis) {
        case GGML_BACKEND_SPLIT_AXIS_0:
        case GGML_BACKEND_SPLIT_AXIS_1:
        case GGML_BACKEND_SPLIT_AXIS_2: {
            if (!ggml_backend_meta_spans_async(backend, tensor, split_state, nullptr, data, offset, size)) {
                ggml_backend_synchronize(backend);
                ggml_backend_tensor_get(tensor, data, offset, size);
            }
        } break;
        case GGML_BACKEND_SPLIT_AXIS_MIRRORED: {
            // TODO other simple backend may be better
            ggml_backend_t simple_backend = ggml_backend_meta_simple_backend(backend, 0);
            const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, 0);
            ggml_backend_tensor_get_async(simple_backend, simple_tensor, data, offset, size);
        } break;
        case GGML_BACKEND_SPLIT_AXIS_PARTIAL: {
            if (ggml_backend_meta_is_computed_partial(tensor)) {
                // A computed PARTIAL tensor is AllReduced in-place across ranks, so shard 0 holds the completed replica.
                ggml_backend_t simple_backend = ggml_backend_meta_simple_backend(backend, 0);
                const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, 0);
                ggml_backend_tensor_get_async(simple_backend, simple_tensor, data, offset, size);
            } else {
                // Static uncomputed PARTIAL parameter/bias: synchronize and sum across shards on host.
                ggml_backend_synchronize(backend);
                ggml_backend_tensor_get(tensor, data, offset, size);
            }
        } break;
        case GGML_BACKEND_SPLIT_AXIS_DISJOINT: {
            if (ggml_backend_meta_get_disjoint_argmax(backend, tensor, ggml_backend_meta_n_backends(backend), data, offset, size)) {
                break;
            }
            // e.g. routed host experts feeding a bias add on the CPU: reduced on the host
            ggml_backend_synchronize(backend);
            ggml_backend_tensor_get(tensor, data, offset, size);
        } break;
        default: {
            GGML_ABORT("fatal error");
        }
    }
}

static void ggml_backend_meta_synchronize(ggml_backend_t backend) {
    const size_t n_backends = ggml_backend_meta_n_backends(backend);
    for (size_t i = 0; i < n_backends; i++) {
        ggml_backend_synchronize(ggml_backend_meta_simple_backend(backend, i));
    }
}

// Structural signature of a graph: everything a recorded step graph depends on (ops, types, shapes, strides,
// data addresses, op params, flags, view and source addresses). Every graph build gets a fresh uid even when
// nothing changed (a server re-batching its slots, a prompt chunk between decode steps), so recordings are
// keyed by this instead and a recurring shape replays without a re-split or a new capture.
static uint64_t ggml_backend_meta_graph_signature(const ggml_cgraph * cgraph) {
    uint64_t h = 1469598103934665603ULL;
    auto mix = [&h](const void * p, size_t n) {
        // 8 bytes per round (7250 nodes carry ~1.5 MB of fields; a byte-wise hash cost ~5 ms per graph)
        const uint8_t * b = (const uint8_t *) p;
        size_t i = 0;
        for (; i + 8 <= n; i += 8) {
            uint64_t w;
            memcpy(&w, b + i, 8);
            h = (h ^ w) * 0x9E3779B97F4A7C15ULL;
            h ^= h >> 29;
        }
        for (; i < n; i++) {
            h = (h ^ b[i]) * 1099511628211ULL;
        }
    };
    // Static meta tensors share a placeholder data address, even within the
    // same buffer. Hash their actual shard addresses: buffer bases alone let
    // identical-shaped graphs from different layers replay the wrong weights.
    // This also distinguishes views and scheduler buffer reallocations.
    auto mix_storage = [&](const ggml_tensor * t) {
        if (t != nullptr && ggml_backend_buffer_is_meta(t->buffer)) {
            auto * buf_ctx = (ggml_backend_meta_buffer_context *) t->buffer->context;
            const std::vector<ggml_tensor *> * shards = buf_ctx->find_simple_tensors(t);
            GGML_ASSERT(shards != nullptr);
            for (const ggml_tensor * shard : *shards) {
                mix(&shard->data, sizeof(shard->data));
            }
        } else {
            const void * data = t != nullptr ? t->data : nullptr;
            mix(&data, sizeof(data));
        }
    };
    auto mix_descriptor = [&](const ggml_tensor * t) {
        const int32_t type = t->type;
        const int32_t op   = t->op;
        mix_storage(t);
        mix(&type, sizeof(type));
        mix(&op, sizeof(op));
        mix(t->ne, sizeof(t->ne));
        mix(t->nb, sizeof(t->nb));
        mix(t->op_params, sizeof(t->op_params));
        mix(&t->flags, sizeof(t->flags));
        mix_storage(t->view_src);
        mix(&t->view_offs, sizeof(t->view_offs));
    };
    auto mix_tensor = [&](const ggml_tensor * t) {
        mix_descriptor(t);
        for (int k = 0; k < GGML_MAX_SRC; k++) {
            // Scheduler subgraphs need not list their inputs as leaves. A
            // weight staging address can recur with a different quantization
            // type or layout; addresses alone must not select its old kernel.
            if (t->src[k]) {
                mix_descriptor(t->src[k]);
            } else {
                mix_storage(nullptr);
            }
        }
    };
    mix(&cgraph->n_nodes, sizeof(cgraph->n_nodes));
    mix(&cgraph->n_leafs, sizeof(cgraph->n_leafs));
    for (int i = 0; i < cgraph->n_nodes; i++) {
        mix_tensor(cgraph->nodes[i]);
        // Parent scheduler views inherit external use_counts which govern delayed-reduction legality.
        const int32_t use_count = ggml_node_get_use_count(cgraph, i);
        mix(&use_count, sizeof(use_count));
    }
    for (int i = 0; i < cgraph->n_leafs; i++) {
        mix_tensor(cgraph->leafs[i]);
    }
    // Scheduler subgraph views (ggml_graph_view) leave n_leafs == 0 while sharing the parent
    // visited_hash_set, which may contain external OP_NONE ggml_view_tensor aliases that forbid
    // delaying a reduction past their view_src. Mix a deterministic, order-independent summary of
    // all view_src aliases present in visited_hash_set so two parent graphs differing only by an
    // external storage alias never reuse each other's cached reduction plan.
    if (cgraph->visited_hash_set.keys != nullptr &&
            cgraph->visited_hash_set.used != nullptr &&
            cgraph->visited_hash_set.size > 0) {
        const size_t hs_size = cgraph->visited_hash_set.size;
        const size_t n_words = ggml_bitset_size(hs_size);
        uint64_t view_alias_acc   = 0;
        uint32_t view_alias_count = 0;
        for (size_t word = 0; word < n_words; word++) {
            const uint32_t bits = cgraph->visited_hash_set.used[word];
            if (bits == 0) {
                continue;
            }
            const size_t base = word << BITSET_SHR;
            for (size_t b = 0; b < 32 && base + b < hs_size; b++) {
                if ((bits & (1u << b)) == 0) {
                    continue;
                }
                const ggml_tensor * t = cgraph->visited_hash_set.keys[base + b];
                if (t == nullptr || t->view_src == nullptr) {
                    continue;
                }
                uint64_t fp = 1469598103934665603ULL;
                auto mix_fp = [&fp](const void * p, size_t n) {
                    const uint8_t * bytes = (const uint8_t *) p;
                    size_t off = 0;
                    for (; off + 8 <= n; off += 8) {
                        uint64_t w;
                        memcpy(&w, bytes + off, 8);
                        fp = (fp ^ w) * 0x9E3779B97F4A7C15ULL;
                        fp ^= fp >> 29;
                    }
                    for (; off < n; off++) {
                        fp = (fp ^ bytes[off]) * 1099511628211ULL;
                    }
                };
                for (const ggml_tensor * root = t->view_src; root != nullptr; root = root->view_src) {
                    if (ggml_backend_buffer_is_meta(root->buffer)) {
                        auto * buf_ctx = (ggml_backend_meta_buffer_context *) root->buffer->context;
                        const std::vector<ggml_tensor *> * shards = buf_ctx->find_simple_tensors(root);
                        if (shards != nullptr) {
                            for (const ggml_tensor * shard : *shards) {
                                mix_fp(&shard->data, sizeof(shard->data));
                            }
                        }
                    } else {
                        mix_fp(&root->data, sizeof(root->data));
                    }
                }
                mix_fp(&t->view_offs, sizeof(t->view_offs));
                mix_fp(t->ne, sizeof(t->ne));
                mix_fp(t->nb, sizeof(t->nb));
                view_alias_acc += fp;
                view_alias_count++;
            }
        }
        mix(&view_alias_count, sizeof(view_alias_count));
        mix(&view_alias_acc, sizeof(view_alias_acc));
    }
    return h == 0 ? 1 : h;
}

static uint64_t ggml_backend_meta_step_sig(ggml_backend_meta_context * backend_ctx, const ggml_cgraph * cgraph) {
    auto & cache = backend_ctx->step_sig_by_uid;
    auto it = cache.find(cgraph->uid);
    if (it != cache.end()) {
        return it->second;
    }
    if (cache.size() > 4096) {
        cache.clear(); // uids of graphs that were split again are never seen anymore
    }
    // routed host experts stage their misses from host code every evaluation, which a replay would skip
    for (int i = 0; i < cgraph->n_nodes; i++) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (node->op == GGML_OP_MUL_MAT_ID && !ggml_backend_buffer_is_meta(node->src[0]->buffer)) {
            cache.emplace(cgraph->uid, 0);
            return 0;
        }
    }
    const uint64_t sig = ggml_backend_meta_graph_signature(cgraph);
    cache.emplace(cgraph->uid, sig);
    return sig;
}

static enum ggml_status ggml_backend_meta_graph_compute_impl(ggml_backend_t backend, struct ggml_cgraph * cgraph);

// EXP GGML_CUDA_GRAPH_STATS=N: every N/8 computes, log the meta host time and how often the subgraphs are rebuilt
static enum ggml_status ggml_backend_meta_graph_compute(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    static const int every = [] { const char * e = getenv("GGML_CUDA_GRAPH_STATS"); return e ? std::max(1, atoi(e) / 8) : 0; }();
    if (every <= 0) {
        return ggml_backend_meta_graph_compute_impl(backend, cgraph);
    }
    auto * ctx = (ggml_backend_meta_context *) backend->context;
    const int64_t t0 = ggml_time_us();
    const enum ggml_status status = ggml_backend_meta_graph_compute_impl(backend, cgraph);
    ctx->stats_us += ggml_time_us() - t0;
    ctx->stats_nodes += cgraph->n_nodes;
    if (++ctx->stats_calls % every == 0) {
        GGML_LOG_INFO("meta graph stats ctx %03x: calls %" PRIu64 " avg nodes %" PRIu64 " host %.1f ms (%.2f ms/call) rebuilds %" PRIu64 " %.1f ms subgraphs %zu\n",
            (unsigned) (((uintptr_t) ctx >> 4) & 0xfff), ctx->stats_calls, ctx->stats_nodes / ctx->stats_calls, ctx->stats_us / 1e3, ctx->stats_us / 1e3 / ctx->stats_calls,
            ctx->stats_rebuilds, ctx->stats_us_rebuild / 1e3, ctx->n_subgraphs);
        ctx->stats_calls = ctx->stats_rebuilds = ctx->stats_nodes = 0;
        ctx->stats_us = ctx->stats_us_rebuild = 0;
    }
    return status;
}

static enum ggml_status ggml_backend_meta_graph_compute_impl(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    // A CPU split can leave metadata-only views in this graph, including views
    // of computed embeddings. They have no per-device shards or GPU work.
    const auto is_host_view = [](const ggml_tensor * node) {
        return node->view_src != nullptr && ggml_op_is_empty(node->op) &&
            ggml_backend_buffer_is_host(node->buffer);
    };
    GGML_ASSERT(cgraph->grads == nullptr);
    const size_t n_backends = ggml_backend_meta_n_backends(backend);
    ggml_backend_meta_context * backend_ctx = (ggml_backend_meta_context *) backend->context;

    // RAII owner for staged TP uploads across recording, replay, and eager execution:
    // stays alive until every staged rank's scatter has been submitted, and on ANY early exit
    // (nonthrowing error status, skipped rank after peer failure, or exception) drains remaining
    // staged scatters without allocating or staging new work so upload-ring wraparound always
    // sees the recorded completion event.
    struct staged_uploads_guard {
        ggml_backend_meta_context * ctx      = nullptr;
        size_t                      n_staged = 0;

        void drain_all() noexcept {
            if (ctx == nullptr) {
                n_staged = 0;
                return;
            }
            for (size_t k = 0; k < n_staged; k++) {
                auto & bck = ctx->backend_configs[k];
                if (bck.step_drain_uploads != nullptr) {
                    bck.step_drain_uploads(bck.backend);
                }
            }
            n_staged = 0;
        }

        bool stage_all(size_t n) {
            if (ctx == nullptr) {
                return true;
            }
            try {
                for (size_t j = 0; j < n; j++) {
                    auto & bcj = ctx->backend_configs[j];
                    if (bcj.step_stage_uploads != nullptr && bcj.step_drain_uploads != nullptr) {
                        bcj.step_stage_uploads(bcj.backend);
                        n_staged = j + 1;
                    }
                }
                return true;
            } catch (const std::bad_alloc &) {
                drain_all();
                return false;
            } catch (...) {
                drain_all();
                throw;
            }
        }

        ~staged_uploads_guard() {
            drain_all();
        }
    };

    // Launching a large executable graph costs on the order of a millisecond, and every device waits at its
    // first all-reduce for the last device launched, so fan the launches out over one thread per device (the
    // CUDA driver is thread-safe per device/stream). Used for the recording step's own launch as well: a
    // sequential first launch was observed to start device j only after device j-1's stream had drained.
    auto launch_steps = [&](const std::vector<void *> & steps, bool & alloc_failed) -> bool {
        alloc_failed = false;
        char launched_j[GGML_BACKEND_META_MAX_DEVICES];
        for (size_t j = 0; j < n_backends; j++) {
            launched_j[j] = 1;
        }
        staged_uploads_guard upload_guard{ backend_ctx, 0 };
        if (!upload_guard.stage_all(n_backends)) {
            alloc_failed = true;
            return false;
        }
        auto launch_one = [&](size_t j) {
            launched_j[j] = backend_ctx->step_launch(backend_ctx->backend_configs[j].backend, steps[j]);
        };
        // Parallelize large step-graph launches across >=2 GPUs using the spinning meta_thread_pool
        // (~0.3 us wakeup) so GPU0 does not stall at the first all-reduce waiting for peers'
        // cudaGraphLaunch. GGML_META_SEQ_LAUNCH=1 forces sequential; GGML_META_SEQ_LAUNCH=0 forces parallel.
        static const int seq_launch_env = [] {
            const char * env = getenv("GGML_META_SEQ_LAUNCH");
            return env ? atoi(env) : -1;
        }();
        const bool use_parallel = n_backends >= 2 && (seq_launch_env == 0 || (seq_launch_env < 0 && cgraph->n_nodes >= 256));
        if (use_parallel) {
            if (!backend_ctx->pool.prepare(n_backends)) {
                alloc_failed = true;
                return false;
            }
            backend_ctx->pool.run_prepared(n_backends, launch_one);
        } else {
            for (size_t j = 0; j < n_backends; j++) {
                launch_one(j);
            }
        }
        size_t n_launched = 0;
        for (size_t j = 0; j < n_backends; j++) {
            n_launched += launched_j[j] != 0;
        }
        if (n_launched != 0 && n_launched != n_backends) {
            // Submitted graphs may already have updated recurrent state or be
            // waiting for peers. Neither retrying nor synchronizing is safe.
            GGML_ABORT("meta step graph launch failed after %zu/%zu devices submitted; cannot retry", n_launched, n_backends);
        }
        return n_launched == n_backends;
    };

    struct step_layout_guard {
        ggml_backend_meta_context * ctx = nullptr;
        ggml_backend_t backends[GGML_BACKEND_META_MAX_DEVICES] = {};
        size_t n = 0;
        void * lease = nullptr;
        bool active = false;
        step_layout_guard(ggml_backend_meta_context * c, size_t n_b) : ctx(c), n(n_b) {
            if (ctx->step_layout_lock != nullptr && ctx->step_layout_unlock != nullptr && n > 0) {
                for (size_t j = 0; j < n; ++j) {
                    backends[j] = ctx->backend_configs[j].backend;
                }
                lease = ctx->step_layout_lock(backends, n);
                active = true;
            }
        }
        void unlock() {
            if (active) {
                ctx->step_layout_unlock(backends, n, lease);
                lease = nullptr;
                active = false;
            }
        }
        ~step_layout_guard() {
            unlock();
        }
    };

    const bool step_graphs_possible = backend_ctx->step_graphs && n_backends > 1 && backend_ctx->comm_ctx != nullptr && cgraph->uid != 0;
    uint64_t step_sig = 0;
    if (step_graphs_possible) {
        try {
            step_sig = ggml_backend_meta_step_sig(backend_ctx, cgraph);
        } catch (const std::bad_alloc &) {
            return GGML_STATUS_ALLOC_FAILED;
        }
    }
    const bool step_graphs = step_graphs_possible && step_sig != 0;
    if (step_graphs) {
        // replay a recorded step for this shape if its device state has not moved — before any re-split,
        // which a recurring shape does not need
        for (auto & rec : backend_ctx->step_records) {
            if (rec.sig != step_sig) {
                continue;
            }
            if (!rec.valid) {
                break; // known not to capture: fall through to the normal path
            }
            step_layout_guard layout_lease(backend_ctx, n_backends);
            bool stale = false;
            for (size_t j = 0; j < n_backends && !stale; j++) {
                stale = backend_ctx->step_epoch(backend_ctx->backend_configs[j].backend) != rec.epochs[j];
            }
            if (stale) {
                layout_lease.unlock();
                backend_ctx->step_record_free(rec);
                rec.sig = 0;
                break;
            }
            bool step_alloc_failed = false;
            if (launch_steps(rec.steps, step_alloc_failed)) {
                layout_lease.unlock();
                rec.last_used = ggml_time_us();
                return GGML_STATUS_SUCCESS;
            }
            layout_lease.unlock();
            if (step_alloc_failed) {
                return GGML_STATUS_ALLOC_FAILED;
            }
            GGML_LOG_WARN("%s: step graph replay failed for signature %016" PRIx64 ", recording again\n", __func__, step_sig);
            rec.sig = 0;
            break;
        }

        if (step_sig == backend_ctx->step_last_sig) {
            backend_ctx->step_same_sig++;
        } else {
            backend_ctx->step_last_sig = step_sig;
            backend_ctx->step_same_sig = 0;
        }
        if (backend_ctx->step_sightings.size() > 4096) {
            backend_ctx->step_sightings.clear();
        }
        try {
            backend_ctx->step_sightings[step_sig]++;
        } catch (const std::bad_alloc &) {
            return GGML_STATUS_ALLOC_FAILED;
        }
    }

    // If the previous cgraph had a defined UID it can be used to skip rebuilding the subgraphs per simple backend.
    const bool needs_rebuild = (cgraph->uid == 0) || (cgraph->uid != backend_ctx->uid) ||
                               (backend_ctx->ctx == nullptr) || (backend_ctx->n_subgraphs == 0);

    const bool max_nnodes_raised = (cgraph->n_nodes > backend_ctx->max_nnodes);
    const int  new_max_nnodes    = std::max(backend_ctx->max_nnodes, cgraph->n_nodes);
    if (max_nnodes_raised) {
        try {
            for (size_t j = 0; j < n_backends; j++) {
                auto & bcj = backend_ctx->backend_configs[j];
                bcj.nodes.resize(new_max_nnodes);
                bcj.cgraphs.resize(new_max_nnodes);
            }
        } catch (const std::bad_alloc &) {
            backend_ctx->uid = 0;
            backend_ctx->n_subgraphs = 0;
            backend_ctx->reduce_final_subgraph = false;
            backend_ctx->suppressed_nodes.clear();
            return GGML_STATUS_ALLOC_FAILED;
        }
        assert(needs_rebuild);
    }

    const int64_t t_rebuild = ggml_time_us();
    if (needs_rebuild) {
        try {
        backend_ctx->stats_rebuilds++;
        size_t n_subgraphs           = 0;
        bool   reduce_final_subgraph = false;
        size_t max_tmp_size          = 0;
        size_t min_reduce            = SIZE_MAX;
        std::vector<std::pair<size_t, int>> new_suppressed_nodes;

        for (size_t j = 0; j < n_backends; j++) {
            auto & bcj = backend_ctx->backend_configs[j];

            for (int i = 0; i < cgraph->n_nodes; i++) {
                ggml_tensor * node = cgraph->nodes[i];
                if (is_host_view(node)) {
                    bcj.nodes[i] = node;
                    continue;
                }
                bcj.nodes[i] = ggml_backend_meta_buffer_simple_tensor(node, j);
                GGML_ASSERT(bcj.nodes[i]);
            }
        }

        {
            // Count observable view_src storage aliases (including OP_NONE ggml_view_tensor aliases in
            // nodes, leafs, or src[] edges that do not increment ggml_node_get_use_count) so delayed
            // reductions never leave a storage-alias observer with rank-local partial data.
            std::unordered_map<const ggml_tensor *, int32_t> view_alias_counts;
            {
                std::unordered_set<const ggml_tensor *> seen_views;
                auto record_view = [&](const ggml_tensor * t) {
                    if (t == nullptr || t->view_src == nullptr) {
                        return;
                    }
                    if (!seen_views.insert(t).second) {
                        return;
                    }
                    for (const ggml_tensor * root = t->view_src; root != nullptr; root = root->view_src) {
                        view_alias_counts[root]++;
                    }
                };
                for (int k = 0; k < cgraph->n_nodes; k++) {
                    const ggml_tensor * n = cgraph->nodes[k];
                    record_view(n);
                    for (int s = 0; s < GGML_MAX_SRC; s++) {
                        record_view(n->src[s]);
                    }
                }
                for (int k = 0; k < cgraph->n_leafs; k++) {
                    record_view(cgraph->leafs[k]);
                }
                // Also inspect visited_hash_set so ggml_graph_view subgraphs (where n_leafs == 0)
                // still observe external OP_NONE ggml_view_tensor aliases from the parent graph.
                if (cgraph->visited_hash_set.keys != nullptr &&
                        cgraph->visited_hash_set.used != nullptr &&
                        cgraph->visited_hash_set.size > 0) {
                    const size_t hs_size = cgraph->visited_hash_set.size;
                    const size_t n_words = ggml_bitset_size(hs_size);
                    for (size_t word = 0; word < n_words; word++) {
                        const uint32_t bits = cgraph->visited_hash_set.used[word];
                        if (bits == 0) {
                            continue;
                        }
                        const size_t base = word << BITSET_SHR;
                        for (size_t b = 0; b < 32 && base + b < hs_size; b++) {
                            if ((bits & (1u << b)) != 0) {
                                record_view(cgraph->visited_hash_set.keys[base + b]);
                            }
                        }
                    }
                }
            }
            auto get_view_alias_count = [&](const ggml_tensor * t) -> int32_t {
                auto it = view_alias_counts.find(t);
                return it != view_alias_counts.end() ? it->second : 0;
            };
            // Track nodes that have already crossed a reduction boundary so delayed ADD_ID never
            // adds an already-reduced bias a second time across ranks.
            std::unordered_set<const ggml_tensor *> reduced_nodes;
            auto is_unreduced_partial_bias = [&](const ggml_tensor * b) -> bool {
                if (b == nullptr || ggml_backend_meta_get_split_state(b, false).axis != GGML_BACKEND_SPLIT_AXIS_PARTIAL) {
                    return false;
                }
                // Only static uncomputed weight/parameter partials (op == NONE, never reduced) are
                // guaranteed to still hold rank-local contributions rather than replicated reduced values.
                for (const ggml_tensor * cur = b; cur != nullptr; cur = cur->view_src) {
                    if (cur->op != GGML_OP_NONE || reduced_nodes.count(cur) != 0) {
                        return false;
                    }
                }
                return true;
            };

            // For MoE models it may make sense to delay the AllReduce in order to reduce I/O:
            auto get_i_delayed_branch = [&](const int i) -> int {
                int id = i; // i_delayed
                int idr = i; // i_delayed return, last safe return value

                ggml_tensor * node = cgraph->nodes[id];
                if (node->op == GGML_OP_GET_ROWS) {
                    // Distributed top-K merge boundary: must synchronize immediately before any consumer.
                    return idr;
                }
                int32_t n_used = ggml_node_get_use_count(cgraph, id);

                // Skip MIRRORED nodes that don't consume node
                auto skip_unrelated = [&]() {
                    while (id + 1 < cgraph->n_nodes) {
                        ggml_tensor * next = cgraph->nodes[id+1];
                        if (!is_host_view(next) &&
                                ggml_backend_meta_get_split_state(next, false).axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                            break;
                        }
                        bool safe = true;
                        if (next->view_src == node) {
                            safe = false;
                        }
                        for (int s = 0; safe && s < GGML_MAX_SRC; s++) {
                            if (next->src[s] == nullptr) {
                                continue;
                            }
                            if (next->src[s] == node) {
                                safe = false;
                                break;
                            }
                            if (ggml_backend_meta_get_split_state(next->src[s], false).axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                                safe = false;
                                break;
                            }
                        }
                        if (!safe) {
                            break;
                        }
                        id++;
                    }
                };

                skip_unrelated();
                if (id + 1 >= cgraph->n_nodes) {
                    return idr;
                }
                {
                    ggml_tensor * next = cgraph->nodes[id+1];
                    if (n_used == 1 && (node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                            get_view_alias_count(node) == 0 &&
                            (next->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 &&
                            next->op == GGML_OP_ADD_ID && next->src[0] == node &&
                            is_unreduced_partial_bias(next->src[1]) &&
                            ggml_backend_meta_get_split_state(next->src[2], false).axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                        node = next;
                        id++;
                        idr = id;
                        n_used = ggml_node_get_use_count(cgraph, id);
                    }
                }
                // Chain of MULs with MIRRORED src[1]
                while (n_used == 1 && (node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                        get_view_alias_count(node) == 0) {
                    skip_unrelated();
                    if (id + 1 >= cgraph->n_nodes) {
                        return idr;
                    }
                    ggml_tensor * next = cgraph->nodes[id+1];
                    if ((next->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 &&
                            next->op == GGML_OP_MUL && next->src[0] == node && next->src[1] != node &&
                            ggml_backend_meta_get_split_state(next->src[1], false).axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                        node = next;
                        id++;
                        idr = id;
                        n_used = ggml_node_get_use_count(cgraph, id);
                    } else {
                        break;
                    }
                }

                if ((node->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
                        n_used < 2 || n_used != node->ne[1] ||
                        get_view_alias_count(node) != n_used ||
                        id + 2*n_used-1 >= cgraph->n_nodes) {
                    return idr;
                }
                for (int32_t k = 0; k < n_used; k++) {
                    ggml_tensor * next = cgraph->nodes[id+1];
                    if (next->op != GGML_OP_VIEW || next->view_src != node || next->view_offs != k*node->nb[1] ||
                            next->ne[0] != node->ne[0] || next->ne[1] != node->ne[2] || next->nb[1] != node->nb[2] ||
                            (next->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
                            get_view_alias_count(next) != 0 ||
                            ggml_node_get_use_count(cgraph, id+1) != 1) {
                        return idr;
                    }
                    id++;
                }
                {
                    ggml_tensor * next = cgraph->nodes[id+1];
                    const bool is_final_add = (n_used == 2);
                    if ((next->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
                            next->op != GGML_OP_ADD || next->src[0] != cgraph->nodes[id - (n_used-1)] ||
                            next->src[1] != cgraph->nodes[id - (n_used-2)] ||
                            (!is_final_add && ((next->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
                                               get_view_alias_count(next) != 0 ||
                                               ggml_node_get_use_count(cgraph, id+1) != 1))) {
                        return idr;
                    }
                    id++;
                }
                for (int32_t k = 0; k < n_used - 2; k++) {
                    ggml_tensor * next = cgraph->nodes[id+1];
                    const bool is_final_add = (k == n_used - 3);
                    if ((next->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
                            next->op != GGML_OP_ADD || next->src[0] != cgraph->nodes[id] ||
                            next->src[1] != cgraph->nodes[id - (n_used-2)] ||
                            (!is_final_add && ((next->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
                                               get_view_alias_count(next) != 0 ||
                                               ggml_node_get_use_count(cgraph, id+1) != 1))) {
                        return idr;
                    }
                    id++;
                }
                idr = id;
                return idr;
            };

            // AllReduce(a) + AllReduce(b) == AllReduce(a + b) for independent partial branches.
            auto get_i_delayed = [&](const int i, int & i_other_out) -> int {
                i_other_out = -1;
                const int i_delayed = get_i_delayed_branch(i);
                ggml_tensor * node = cgraph->nodes[i_delayed];

                if (ggml_node_get_use_count(cgraph, i_delayed) != 1 ||
                        (node->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
                        get_view_alias_count(node) != 0) {
                    return i_delayed;
                }

                for (int id = i_delayed + 1; id < cgraph->n_nodes; id++) {
                    ggml_tensor * next = cgraph->nodes[id];
                    if (next->view_src == node) {
                        return i_delayed;
                    }
                    for (int s = 0; s < GGML_MAX_SRC; s++) {
                        if (next->src[s] == node) {
                            return i_delayed;
                        }
                    }

                    if (is_host_view(next)) {
                        continue;
                    }
                    if (ggml_backend_meta_get_split_state(next, false).axis != GGML_BACKEND_SPLIT_AXIS_PARTIAL ||
                            (next->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                        continue;
                    }

                    const int i_other = id;
                    const int i_other_delayed = get_i_delayed_branch(i_other);
                    ggml_tensor * other = cgraph->nodes[i_other_delayed];
                    if (ggml_node_get_use_count(cgraph, i_other_delayed) != 1 ||
                            (other->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
                            get_view_alias_count(other) != 0 ||
                            i_other_delayed + 1 >= cgraph->n_nodes) {
                        return i_delayed;
                    }

                    int sum_idx = i_other_delayed + 1;
                    ggml_tensor * node_for_sum = node;
                    ggml_tensor * sum = cgraph->nodes[sum_idx];
                    // Also handle gated shared-expert branch:
                    //   sh_mm = MUL_MAT(MIRRORED), sh_sig = SIGMOID(sh_mm),
                    //   sh_mul = MUL(node, sh_sig), sum = ADD(other, sh_mul).
                    // Since sh_sig is identical on every rank, AllReduce(other + node * sh_sig)
                    // == AllReduce(other) + AllReduce(node) * sh_sig, letting CUDA fuse sh_mul+sum into down_exps.
                    if (sum->op != GGML_OP_ADD && i_other_delayed + 4 < cgraph->n_nodes) {
                        ggml_tensor * sh_mm  = cgraph->nodes[i_other_delayed + 1];
                        ggml_tensor * sh_sig = cgraph->nodes[i_other_delayed + 2];
                        ggml_tensor * sh_mul = cgraph->nodes[i_other_delayed + 3];
                        ggml_tensor * sh_add = cgraph->nodes[i_other_delayed + 4];
                        if ((sh_mm->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 &&
                                (sh_sig->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 &&
                                (sh_mul->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 &&
                                sh_mm->op == GGML_OP_MUL_MAT &&
                                sh_mm->src[0] != node && sh_mm->src[1] != node &&
                                sh_mm->src[0] != other && sh_mm->src[1] != other &&
                                ggml_backend_meta_get_split_state(sh_mm, false).axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED &&
                                sh_sig->op == GGML_OP_UNARY && ggml_get_unary_op(sh_sig) == GGML_UNARY_OP_SIGMOID &&
                                sh_sig->src[0] == sh_mm &&
                                ggml_backend_meta_get_split_state(sh_sig, false).axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED &&
                                sh_mul->op == GGML_OP_MUL &&
                                ((sh_mul->src[0] == node && sh_mul->src[1] == sh_sig) ||
                                 (sh_mul->src[1] == node && sh_mul->src[0] == sh_sig)) &&
                                ggml_are_same_shape(sh_mul, node) && sh_mul->type == node->type &&
                                (sh_mul->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                                get_view_alias_count(sh_mul) == 0 &&
                                ggml_node_get_use_count(cgraph, i_other_delayed + 3) == 1 &&
                                sh_add->op == GGML_OP_ADD) {
                            node_for_sum = sh_mul;
                            sum_idx      = i_other_delayed + 4;
                            sum          = sh_add;
                        }
                    }
                    if ((sum->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
                            sum->op != GGML_OP_ADD ||
                            !ggml_are_same_shape(node_for_sum, other) || node_for_sum->type != other->type || sum->type != node_for_sum->type ||
                            !((sum->src[0] == node_for_sum && sum->src[1] == other) ||
                              (sum->src[0] == other && sum->src[1] == node_for_sum)) ||
                            ggml_backend_meta_get_split_state(sum, false).axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                        return i_delayed;
                    }

                    for (size_t j = 0; j < n_backends; j++) {
                        auto & bcj = backend_ctx->backend_configs[j];
                        const bool compute       = bcj.nodes[i]->flags       & GGML_TENSOR_FLAG_COMPUTE;
                        const bool compute_other = bcj.nodes[i_other]->flags & GGML_TENSOR_FLAG_COMPUTE;
                        if (compute != compute_other) {
                            return i_delayed;
                        }
                    }
                    i_other_out = i_other;
                    return sum_idx;
                }
                return i_delayed;
            };

            int i_start = 0;
            for (int i = 0; i < cgraph->n_nodes; i++) {
                ggml_tensor * node = cgraph->nodes[i];
                if (is_host_view(node)) {
                    continue;
                }
                const ggml_backend_meta_split_state split_state = ggml_backend_meta_get_split_state(node, /*assume_sync =*/ false);
                // Only actively computed PARTIAL nodes require a reduction; globally order-only nodes
                // (ggml_build_forward_order, COMPUTE == 0 on the meta node) must never be reduced or zeroed.
                const bool is_partial = (split_state.axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL) &&
                                        ((node->flags & GGML_TENSOR_FLAG_COMPUTE) != 0);
                const bool new_subgraph = i + 1 == cgraph->n_nodes || is_partial;
                if (!new_subgraph) {
                    continue;
                }

                int i_other_branch = -1;
                const int i_delayed = is_partial ? get_i_delayed(i, i_other_branch) : i;
                if (is_partial) {
                    const size_t red_bytes = ggml_nbytes(cgraph->nodes[i_delayed]);
                    max_tmp_size = std::max(max_tmp_size, red_bytes);
                    min_reduce   = std::min(min_reduce, red_bytes);
                    reduced_nodes.insert(cgraph->nodes[i_delayed]);
                }

                // If we can delay the AllReduce we need to consider the interaction with zero-sized tensor slices.
                // A backend with such a slice would normally have valid data after participating in the AllReduce with a node that has
                //     its compute flag disabled and thus gets its data zeroed out.
                // If the AllReduce is delayed then operations dependent on that inactive partial root (and any explicitly combined
                //     second inactive partial branch) also need to be suppressed until the delayed boundary, while independent
                //     intervening MIRRORED nodes (including op==NONE mirrored parameters whose COMPUTE bit is 0 by design) stay active.
                // Record suppressions plan-locally rather than mutating buffer tensor flags in place so a failed rebuild or a later
                // graph with an earlier boundary can never observe stale cleared flags.
                if (i_delayed > i) {
                    for (size_t j = 0; j < n_backends; j++) {
                        auto & bcj = backend_ctx->backend_configs[j];
                        if ((bcj.nodes[i]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                            std::unordered_set<const ggml_tensor *> inactive_nodes;
                            inactive_nodes.insert(cgraph->nodes[i]);
                            if (i_other_branch > i && i_other_branch <= i_delayed) {
                                inactive_nodes.insert(cgraph->nodes[i_other_branch]);
                            }
                            for (int ii = i + 1; ii <= i_delayed; ii++) {
                                ggml_tensor * node_ii = cgraph->nodes[ii];
                                if (is_host_view(node_ii)) {
                                    continue;
                                }
                                bool is_dep = (ii == i_other_branch);
                                if (!is_dep) {
                                    if (node_ii->view_src != nullptr && inactive_nodes.count(node_ii->view_src) != 0) {
                                        is_dep = true;
                                    }
                                    for (int s = 0; !is_dep && s < GGML_MAX_SRC; s++) {
                                        if (node_ii->src[s] != nullptr && inactive_nodes.count(node_ii->src[s]) != 0) {
                                            is_dep = true;
                                        }
                                    }
                                }
                                if (is_dep) {
                                    inactive_nodes.insert(node_ii);
                                    if ((bcj.nodes[ii]->flags & GGML_TENSOR_FLAG_COMPUTE) != 0) {
                                        new_suppressed_nodes.emplace_back(j, ii);
                                    }
                                }
                            }
                        }
                    }
                }

                i = i_delayed;

                for (size_t j = 0; j < n_backends; j++) {
                    auto & bcj = backend_ctx->backend_configs[j];
                    bcj.cgraphs[n_subgraphs].offset = i_start;
                }
                n_subgraphs++;
                reduce_final_subgraph = is_partial;
                i_start = i + 1;
            }
            // Trailing host views still belong to the final graph range (and follow any prior partial reduction).
            if (i_start < cgraph->n_nodes) {
                for (size_t j = 0; j < n_backends; j++) {
                    backend_ctx->backend_configs[j].cgraphs[n_subgraphs].offset = i_start;
                }
                n_subgraphs++;
                reduce_final_subgraph = false;
                i_start = cgraph->n_nodes;
            }
            GGML_ASSERT(i_start == cgraph->n_nodes);
        }

        if (getenv("GGML_META_DEBUG") != nullptr) {
            // one all-reduce (and one launch fan-out over every device) per reduced subgraph — the number that
            // decides tensor-split decode latency
            const size_t n_reduces_dbg = n_subgraphs == 0 ? 0 : (reduce_final_subgraph ? n_subgraphs : n_subgraphs - 1);
            fprintf(stderr, "ggml_backend_meta: graph of %d nodes split into %zu subgraphs (%zu all-reduces) across %zu devices\n",
                    cgraph->n_nodes, n_subgraphs, n_reduces_dbg, n_backends);
        }

        if (max_tmp_size > backend_ctx->max_tmp_size) {
            for (size_t j = 0; j < n_backends; j++) {
                auto & bcj = backend_ctx->backend_configs[j];
                for (size_t i = 0; i < backend_ctx->n_reduce_steps; i++) {
                    ggml_backend_buffer_t tmp_buf = ggml_backend_alloc_buffer(bcj.backend, max_tmp_size);
                    if (tmp_buf == nullptr) {
                        backend_ctx->uid = 0;
                        backend_ctx->n_subgraphs = 0;
                        backend_ctx->reduce_final_subgraph = false;
                        backend_ctx->suppressed_nodes.clear();
                        return GGML_STATUS_ALLOC_FAILED;
                    }
                    bcj.bufs[i].reset(tmp_buf);
                }
            }
            backend_ctx->max_tmp_size = max_tmp_size;
        }

        if (max_nnodes_raised || n_subgraphs > backend_ctx->max_subgraphs || backend_ctx->ctx == nullptr) {
            const size_t new_max_subgraphs = std::max(backend_ctx->max_subgraphs, n_subgraphs);
            ggml_backend_meta_arena_sizes arena_sizes;
            if (!ggml_backend_meta_calc_arena_sizes(
                    n_backends,
                    backend_ctx->n_reduce_steps,
                    new_max_subgraphs,
                    ggml_graph_overhead_custom(new_max_nnodes, cgraph->grads),
                    ggml_graph_overhead_custom(1, cgraph->grads),
                    ggml_tensor_overhead(),
                    arena_sizes)) {
                backend_ctx->uid = 0;
                backend_ctx->n_subgraphs = 0;
                backend_ctx->reduce_final_subgraph = false;
                backend_ctx->suppressed_nodes.clear();
                return GGML_STATUS_ALLOC_FAILED;
            }
            const ggml_init_params params = {
                /*.mem_size   =*/ arena_sizes.total_mem,
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            // Allocate auxiliary pointer tables and new arena BEFORE mutating backend_ctx state
            // so any OOM leaves uid=0/n_subgraphs=0 and forces full reconstruction on retry.
            std::vector<ggml_cgraph *> new_cgraphs_aux;
            std::vector<ggml_tensor *> new_nodes_aux;
            try {
                new_cgraphs_aux.resize(arena_sizes.total_cgraphs_aux);
                new_nodes_aux.resize(arena_sizes.total_nodes_aux);
            } catch (const std::bad_alloc &) {
                backend_ctx->uid = 0;
                backend_ctx->n_subgraphs = 0;
                backend_ctx->reduce_final_subgraph = false;
                backend_ctx->suppressed_nodes.clear();
                return GGML_STATUS_ALLOC_FAILED;
            }
            ggml_context_ptr new_ctx(ggml_init_fallible(params));
            if (!new_ctx) {
                backend_ctx->uid = 0;
                backend_ctx->n_subgraphs = 0;
                backend_ctx->reduce_final_subgraph = false;
                backend_ctx->suppressed_nodes.clear();
                return GGML_STATUS_ALLOC_FAILED;
            }
            // All fallible allocations succeeded; populate new arena and commit atomically.
            for (size_t j = 0; j < n_backends; j++) {
                auto & bcj = backend_ctx->backend_configs[j];
                for (size_t i = 0; i < new_max_subgraphs; i++) {
                    bcj.cgraphs[i].cgraph_main = ggml_new_graph_custom(new_ctx.get(), new_max_nnodes, /*grads =*/ false);
                }
            }
            for (size_t k = 0; k < new_cgraphs_aux.size(); k++) {
                new_cgraphs_aux[k] = ggml_new_graph_custom(new_ctx.get(), 1, cgraph->grads);
            }
            for (size_t k = 0; k < new_nodes_aux.size(); k++) {
                new_nodes_aux[k] = ggml_new_tensor_1d(new_ctx.get(), GGML_TYPE_F32, 1);
            }
            backend_ctx->ctx           = std::move(new_ctx);
            backend_ctx->cgraphs_aux   = std::move(new_cgraphs_aux);
            backend_ctx->nodes_aux     = std::move(new_nodes_aux);
            backend_ctx->max_nnodes    = new_max_nnodes;
            backend_ctx->max_subgraphs = new_max_subgraphs;
        }

        for (size_t j = 0; j < n_backends; j++) {
            auto & bcj = backend_ctx->backend_configs[j];
            for (size_t i_graph = 0; i_graph < n_subgraphs; i_graph++) {
                ggml_cgraph * cgraph_ij = bcj.cgraphs[i_graph].cgraph_main;
                const size_t i_node_start = bcj.cgraphs[i_graph].offset;
                const size_t i_node_stop = i_graph + 1 < n_subgraphs ? bcj.cgraphs[i_graph + 1].offset : cgraph->n_nodes;
                cgraph_ij->n_nodes = i_node_stop - i_node_start;
                ggml_hash_set_reset(&cgraph_ij->visited_hash_set);
                for (size_t i_node = i_node_start; i_node < i_node_stop; i_node++) {
                    ggml_tensor * node_ij = bcj.nodes[i_node];
                    cgraph_ij->nodes[i_node - i_node_start] = node_ij;
                    const size_t hash_pos_orig = ggml_hash_find(&cgraph->visited_hash_set, cgraph->nodes[i_node]);
                    const size_t hash_pos_ij = ggml_hash_insert(&cgraph_ij->visited_hash_set, node_ij);
                    cgraph_ij->use_counts[hash_pos_ij] = cgraph->use_counts[hash_pos_orig];
                }
                cgraph_ij->uid = ggml_graph_next_uid();
            }
        }
        backend_ctx->suppressed_nodes      = std::move(new_suppressed_nodes);
        backend_ctx->cur_min_reduce        = min_reduce == SIZE_MAX ? 0 : min_reduce;
        backend_ctx->max_nnodes            = new_max_nnodes;
        backend_ctx->n_subgraphs           = n_subgraphs;
        backend_ctx->reduce_final_subgraph = reduce_final_subgraph;
        backend_ctx->uid                   = cgraph->uid;
        backend_ctx->stats_us_rebuild += ggml_time_us() - t_rebuild;
        } catch (const std::bad_alloc &) {
            backend_ctx->uid = 0;
            backend_ctx->n_subgraphs = 0;
            backend_ctx->reduce_final_subgraph = false;
            backend_ctx->suppressed_nodes.clear();
            return GGML_STATUS_ALLOC_FAILED;
        }
    }

    // Apply delayed-reduction COMPUTE suppressions strictly for the duration of this compute
    // (covering step_capturable, step capture, eager subgraphs, and allreduce), restoring the
    // original buffer-tensor flags unconditionally before returning.
    struct suppressed_compute_guard {
        ggml_backend_meta_context * ctx = nullptr;
        bool active = false;
        explicit suppressed_compute_guard(ggml_backend_meta_context * c) : ctx(c) {
            if (ctx != nullptr && !ctx->suppressed_nodes.empty()) {
                for (const auto & entry : ctx->suppressed_nodes) {
                    ctx->backend_configs[entry.first].nodes[entry.second]->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
                }
                active = true;
            }
        }
        ~suppressed_compute_guard() {
            if (active) {
                for (const auto & entry : ctx->suppressed_nodes) {
                    ctx->backend_configs[entry.first].nodes[entry.second]->flags |= GGML_TENSOR_FLAG_COMPUTE;
                }
            }
        }
    } suppressed_guard(backend_ctx);

    size_t iga = 0; // i graph aux
    size_t ina = 0; // i node aux

    auto get_node_aux = [&](ggml_tensor * t) -> ggml_tensor * {
        ggml_tensor * ret = backend_ctx->nodes_aux[ina++];
        memset(ret, 0, sizeof(ggml_tensor));
        ret->op   = GGML_OP_NONE;
        ret->type = t->type;
        for (size_t k = 0; k < GGML_MAX_DIMS; k++) {
            ret->ne[k] = t->ne[k];
            ret->nb[k] = t->nb[k];
        }
        return ret;
    };
    auto set_tmp_data = [&](ggml_tensor * tensor, const size_t j, const size_t i_buf) {
        auto & bcj = backend_ctx->backend_configs[j];
        ggml_backend_buffer_ptr & buf_ptr = bcj.bufs[i_buf];
        if (!buf_ptr || ggml_backend_buffer_get_size(buf_ptr.get()) < backend_ctx->max_tmp_size) {
            buf_ptr.reset(ggml_backend_alloc_buffer(bcj.backend, backend_ctx->max_tmp_size));
        }
        tensor->buffer = buf_ptr.get();
        tensor->data   = ggml_backend_buffer_get_base(buf_ptr.get());
    };
    // FIXME usage_counts
    auto get_cgraph_aux = [&]() -> ggml_cgraph * {
        ggml_cgraph * ret = backend_ctx->cgraphs_aux[iga++];
        return ret;
    };

    // Preferentially use backend-specific allreduce_tensor_async (e.g. NCCL for CUDA), use a generic fallback if unavailable:
    auto allreduce_fallback = [&](size_t i) -> ggml_status {
        // Distributed vocab-sharded TOP_K + GET_ROWS merge fallback (arbitrary n_backends / non-P2P).
        {
            ggml_tensor * b0 = backend_ctx->backend_configs[0].cgraphs[i].cgraph_main->nodes[
                backend_ctx->backend_configs[0].cgraphs[i].cgraph_main->n_nodes - 1];
            if (b0 != nullptr && b0->op == GGML_OP_GET_ROWS && b0->type == GGML_TYPE_F32 &&
                    b0->ne[0] == 1 && b0->src[0] != nullptr && b0->src[1] != nullptr &&
                    b0->src[1]->op == GGML_OP_TOP_K && b0->src[1]->type == GGML_TYPE_I32) {
                const int64_t top_k = b0->ne[1];
                const int64_t nrows = b0->ne[2] * b0->ne[3];
                const size_t  n_el  = (size_t) (top_k * nrows);
                std::vector<float>   all_vals(n_backends * n_el);
                std::vector<int32_t> all_ids(n_backends * n_el);
                std::vector<int32_t> rank_off(n_backends, 0);
                int32_t acc_off = 0;
                for (size_t j = 0; j < n_backends; j++) {
                    auto & bcj = backend_ctx->backend_configs[j];
                    ggml_tensor * bj = bcj.cgraphs[i].cgraph_main->nodes[bcj.cgraphs[i].cgraph_main->n_nodes - 1];
                    ggml_backend_synchronize(bcj.backend);
                    ggml_backend_tensor_get(bj,         all_vals.data() + j * n_el, 0, n_el * sizeof(float));
                    ggml_backend_tensor_get(bj->src[1], all_ids.data()  + j * n_el, 0, n_el * sizeof(int32_t));
                    rank_off[j] = acc_off;
                    acc_off += (int32_t) bj->src[0]->ne[1];
                }
                std::vector<float>   merged_vals(n_el);
                std::vector<int32_t> merged_ids(n_el);
                std::vector<std::pair<float, int32_t>> row_items(n_backends * (size_t) top_k);
                for (int64_t r = 0; r < nrows; ++r) {
                    size_t p = 0;
                    for (size_t j = 0; j < n_backends; ++j) {
                        const float   * vj = all_vals.data() + j * n_el + (size_t) (r * top_k);
                        const int32_t * ij = all_ids.data()  + j * n_el + (size_t) (r * top_k);
                        for (int64_t k = 0; k < top_k; ++k) {
                            // Normalize NaN to -INFINITY to match the GPU merge and preserve strict weak ordering.
                            float v = vj[k];
                            if (std::isnan(v)) {
                                v = -INFINITY;
                            }
                            row_items[p++] = { v, ij[k] + rank_off[j] };
                        }
                    }
                    auto cmp = [](const std::pair<float, int32_t> & a, const std::pair<float, int32_t> & b) {
                        if (a.first != b.first) { return a.first > b.first; }
                        return a.second < b.second;
                    };
                    std::partial_sort(row_items.begin(), row_items.begin() + top_k, row_items.end(), cmp);
                    for (int64_t k = 0; k < top_k; ++k) {
                        merged_vals[(size_t) (r * top_k + k)] = row_items[(size_t) k].first;
                        merged_ids[(size_t)  (r * top_k + k)] = row_items[(size_t) k].second;
                    }
                }
                for (size_t j = 0; j < n_backends; j++) {
                    auto & bcj = backend_ctx->backend_configs[j];
                    ggml_tensor * bj = bcj.cgraphs[i].cgraph_main->nodes[bcj.cgraphs[i].cgraph_main->n_nodes - 1];
                    ggml_backend_tensor_set(bj,         merged_vals.data(), 0, n_el * sizeof(float));
                    ggml_backend_tensor_set(bj->src[1], merged_ids.data(),  0, n_el * sizeof(int32_t));
                    // Hand off thread-local deferred uploads to rank j's stream from the writing thread
                    // BEFORE releasing rendezvous peers so consuming worker threads see the merged values.
                    if (bcj.step_flush_uploads != nullptr) {
                        bcj.step_flush_uploads(bcj.backend);
                    }
                }
                return GGML_STATUS_SUCCESS;
            }
        }
        std::vector<ggml_cgraph *> step_cgraphs(n_backends, nullptr);

        // Zero out nodes that were disabled due to having a zero-sized slice:
        for (size_t j = 0; j < n_backends; j++) {
            auto & bcj = backend_ctx->backend_configs[j];
            ggml_tensor * node = bcj.cgraphs[i].cgraph_main->nodes[bcj.cgraphs[i].cgraph_main->n_nodes - 1];
            if (node->flags & GGML_TENSOR_FLAG_COMPUTE) {
                continue;
            }
            if (ggml_nelements(node) > 0) {
                ggml_tensor * node_zero = get_node_aux(node);
                node_zero->op = GGML_OP_FILL;
                node_zero->src[0] = node; // only used for the shape, the data is not read
                ggml_set_op_params_f32(node_zero, 0, 0.0f);
                node_zero->data = node->data;
                node_zero->buffer = node->buffer;
                node_zero->flags |= GGML_TENSOR_FLAG_COMPUTE;

                step_cgraphs[j] = get_cgraph_aux();
                step_cgraphs[j]->nodes[0] = node_zero;
                step_cgraphs[j]->n_nodes = 1;
                const ggml_status status = ggml_backend_graph_compute_async(bcj.backend, step_cgraphs[j]);
                if (status != GGML_STATUS_SUCCESS) {
                    return status;
                }
            }
        }
        std::fill(step_cgraphs.begin(), step_cgraphs.end(), nullptr);

        auto push_data = [&](const size_t j_src, const size_t j_dst, const size_t i_buf) {
            assert(step_cgraphs[j_dst] == nullptr);
            auto & bcj_src = backend_ctx->backend_configs[j_src];
            auto & bcj_dst = backend_ctx->backend_configs[j_dst];

            ggml_tensor * node_src = bcj_src.cgraphs[i].cgraph_main->nodes[bcj_src.cgraphs[i].cgraph_main->n_nodes - 1];
            ggml_tensor * node_dst = bcj_dst.cgraphs[i].cgraph_main->nodes[bcj_dst.cgraphs[i].cgraph_main->n_nodes - 1];
            GGML_ASSERT(ggml_is_contiguous(node_src));
            GGML_ASSERT(ggml_is_contiguous(node_dst));

            ggml_tensor * node_tmp = get_node_aux(node_dst);
            set_tmp_data(node_tmp, j_dst, i_buf);

            ggml_backend_tensor_copy_async(bcj_src.backend, bcj_dst.backend, node_src, node_tmp);
            if (bcj_dst.step_flush_uploads != nullptr) {
                bcj_dst.step_flush_uploads(bcj_dst.backend);
            }

            ggml_tensor * node_red = get_node_aux(node_dst);
            node_red->view_src = node_dst->view_src == nullptr ? node_dst : node_dst->view_src;
            node_red->view_offs = node_dst->view_offs;
            node_red->op = GGML_OP_ADD;
            node_red->src[0] = node_dst;
            node_red->src[1] = node_tmp;
            node_red->flags |= GGML_TENSOR_FLAG_COMPUTE;
            ggml_backend_view_init(node_red);

            ggml_cgraph * cgraph_aux = get_cgraph_aux();
            cgraph_aux->nodes[0] = node_red;
            cgraph_aux->n_nodes = 1;
            step_cgraphs[j_dst] = cgraph_aux;
        };

        size_t offset_j = n_backends/2;
        while ((offset_j & (offset_j - 1)) != 0) {
            offset_j--;
        }
        const size_t offset_j_max = offset_j;
        size_t i_buf = 0;

        // If n_backends is not a power of 2, fold in the excess prior to butterfly reduction:
        for (size_t j_src = 2*offset_j_max; j_src < n_backends; j_src++) {
            const size_t j_dst = j_src - 2*offset_j_max;
            push_data(j_src, j_dst, i_buf);
            const ggml_status status = ggml_backend_graph_compute_async(backend_ctx->backend_configs[j_dst].backend, step_cgraphs[j_dst]);
            if (status != GGML_STATUS_SUCCESS) {
                return status;
            }
            i_buf = 1;
        }

        // Butterfly reduction:
        for (; offset_j >= 1; offset_j /= 2) {
            std::fill(step_cgraphs.begin(), step_cgraphs.end(), nullptr);

            for (size_t j = 0; j < 2*offset_j_max; j++) {
                const size_t j_other = j ^ offset_j;
                if (j_other >= n_backends) {
                    continue;
                }
                push_data(j, j_other, i_buf);
            }

            for (size_t j = 0; j < 2*offset_j_max; j++) {
                if (step_cgraphs[j] == nullptr) {
                    continue;
                }
                auto & bcj = backend_ctx->backend_configs[j];
                const ggml_status status = ggml_backend_graph_compute_async(bcj.backend, step_cgraphs[j]);
                if (status != GGML_STATUS_SUCCESS) {
                    return status;
                }
            }
            i_buf++;
        }
        assert(i_buf == backend_ctx->n_reduce_steps);

        // If n_backends is not a power of 2, copy back the reduced tensors to the excess:
        for (size_t j = 2*offset_j_max; j < n_backends; j++) {
            auto & bcj_src = backend_ctx->backend_configs[j - 2*offset_j_max];
            auto & bcj_dst = backend_ctx->backend_configs[j];

            ggml_tensor * node_src = bcj_src.cgraphs[i].cgraph_main->nodes[bcj_src.cgraphs[i].cgraph_main->n_nodes - 1];
            ggml_tensor * node_dst = bcj_dst.cgraphs[i].cgraph_main->nodes[bcj_dst.cgraphs[i].cgraph_main->n_nodes - 1];
            ggml_backend_tensor_copy_async(bcj_src.backend, bcj_dst.backend, node_src, node_dst);
            // Hand off any deferred thread-local upload queued on the copying thread onto bcj_dst's
            // stream so a subsequent subgraph executed on a worker thread observes the reduced result.
            if (bcj_dst.step_flush_uploads != nullptr) {
                bcj_dst.step_flush_uploads(bcj_dst.backend);
            }
        }

        return GGML_STATUS_SUCCESS;
    };


    // One pass over the subgraphs: launch every device, then all-reduce the boundary node. Under a
    // step capture, a fallback all-reduce (not a plain backend collective) invalidates the capture.
    auto run_subgraphs = [&](bool capturing, bool & capture_ok) -> ggml_status {
        // One host thread issuing every device's launches (7250 nodes x 8 devices per prompt chunk ≈ 58k
        // launches) costs several hundred ms per compute, uncaptured or captured (a recording is the same
        // launches into capturing streams), so each device's subgraph runs from its own thread; every device
        // captures on its own stream, so the recording threads are independent too.
        ggml_status status_j[GGML_BACKEND_META_MAX_DEVICES];
        for (size_t j = 0; j < n_backends; j++) {
            status_j[j] = GGML_STATUS_SUCCESS;
        }

        // A backend's compute only waits on the async input uploads of its calling thread, and the inputs
        // were uploaded from this one; a capture already ordered them before it began.
        // Keep `upload_guard` alive across the entire eager evaluation so any early/partial rank failure
        // or pre-submission host OOM drains unsubmitted staged scatters before returning.
        staged_uploads_guard upload_guard{ backend_ctx, 0 };
        if (!capturing) {
            if (!upload_guard.stage_all(n_backends)) {
                return GGML_STATUS_ALLOC_FAILED;
            }
        }

        // Persistent issuer threads:
        // device j's thread enqueues subgraph i and then its own rank's part of reduce i, back to back over all
        // subgraphs — the one-shot reduce synchronizes the ranks on-device, so there is no thread spawn/join per
        // subgraph and a slow issuer no longer stalls the others. A message the per-rank path cannot take (the
        // collective fallback) makes every thread rendezvous; the last to arrive issues it for all ranks.
        // When paired with a legacy plugin lacking the v2 stage+drain upload pair, stay on the calling thread
        // so the backend's own non-staging graph_compute orders thread-local uploads without staging.
        // EXP GGML_META_PAIR_THREADS=1: two devices get issuer threads too (the EXL3 peer lane has each device's
        // stream wait on the other's launch, which one sequential issuer can deadlock on a host sync)
        const size_t n_sub = backend_ctx->n_subgraphs;
        const size_t n_reduces = (n_backends > 1 && n_sub > 0)
            ? (backend_ctx->reduce_final_subgraph ? n_sub : n_sub - 1)
            : 0;
        static const size_t thread_min = getenv("GGML_META_PAIR_THREADS") && atoi(getenv("GGML_META_PAIR_THREADS")) != 0 ? 1 : 2;
        if (!backend_ctx->has_unhandled_uploads &&
                n_backends > thread_min &&
                backend_ctx->comm_ctx != nullptr &&
                (backend_ctx->comm_allreduce_rank_v4 != nullptr ||
                 backend_ctx->comm_allreduce_rank != nullptr)) {
            std::vector<std::vector<ggml_tensor *>> boundary;
            std::vector<std::vector<const ggml_cgraph *>> cur_graphs;
            std::vector<std::vector<const ggml_cgraph *>> next_graphs;
            try {
                boundary.resize(n_sub);
                cur_graphs.resize(n_sub);
                next_graphs.resize(n_sub);
                for (size_t i = 0; i < n_reduces; i++) {
                    boundary[i].resize(n_backends);
                    cur_graphs[i].resize(n_backends);
                    next_graphs[i].resize(n_backends);
                    for (size_t j = 0; j < n_backends; j++) {
                        ggml_cgraph * cg = backend_ctx->backend_configs[j].cgraphs[i].cgraph_main;
                        boundary[i][j] = cg->nodes[cg->n_nodes - 1];
                        cur_graphs[i][j] = cg;
                        next_graphs[i][j] = (i + 1 < n_sub) ? backend_ctx->backend_configs[j].cgraphs[i + 1].cgraph_main : nullptr;
                    }
                }
            } catch (const std::bad_alloc &) {
                // Pre-submission host OOM: no rank has launched work yet; upload_guard drains on return.
                return GGML_STATUS_ALLOC_FAILED;
            }
            std::mutex              m;
            std::condition_variable cv;
            size_t                  arrived = 0, generation = 0;
            bool                    rendezvous_stop[2] = { false, false };
            ggml_status             collective_status = GGML_STATUS_SUCCESS;
            std::atomic<bool>       capture_aborted{false};
            std::atomic<bool>       rank_failed{false};
            std::mutex              exc_mu;
            std::exception_ptr      first_exc;
            auto record_exc = [&](size_t j, std::exception_ptr ep) {
                {
                    std::lock_guard<std::mutex> lock(exc_mu);
                    if (!first_exc) {
                        first_exc = ep;
                    }
                }
                status_j[j] = GGML_STATUS_ALLOC_FAILED;
                rank_failed.store(true, std::memory_order_release);
            };
            // every thread arrives; the last one issues the collective for reduce i while the rest wait,
            // latching a per-generation stop decision before notifying peers.
            auto rendezvous = [&](size_t i) -> bool {
                std::unique_lock<std::mutex> lock(m);
                const size_t gen = generation;
                if (++arrived == n_backends) {
                    if (!capture_aborted.load(std::memory_order_acquire) &&
                            !rank_failed.load(std::memory_order_acquire) &&
                            collective_status == GGML_STATUS_SUCCESS) {
                        try {
                            const bool ok = backend_ctx->comm_allreduce(backend_ctx->comm_ctx, boundary[i].data());
                            if (!ok) {
                                if (capturing) {
                                    capture_aborted.store(true, std::memory_order_release); // the comm backend cannot record its all-reduce
                                } else {
                                    collective_status = allreduce_fallback(i);
                                    if (collective_status != GGML_STATUS_SUCCESS) {
                                        rank_failed.store(true, std::memory_order_release);
                                    }
                                }
                            }
                        } catch (const std::bad_alloc &) {
                            collective_status = GGML_STATUS_ALLOC_FAILED;
                            rank_failed.store(true, std::memory_order_release);
                        } catch (...) {
                            {
                                std::lock_guard<std::mutex> elock(exc_mu);
                                if (!first_exc) {
                                    first_exc = std::current_exception();
                                }
                            }
                            collective_status = GGML_STATUS_ALLOC_FAILED;
                            rank_failed.store(true, std::memory_order_release);
                        }
                    }
                    rendezvous_stop[gen & 1] = rank_failed.load(std::memory_order_acquire) ||
                                               capture_aborted.load(std::memory_order_acquire);
                    arrived = 0;
                    generation++;
                    cv.notify_all();
                } else {
                    cv.wait(lock, [&] { return generation != gen; });
                }
                return rendezvous_stop[gen & 1];
            };
            // The threads meet after every subgraph before enqueueing reduce i: a device-synchronizing host call
            // inside a compute (pool growth on a fresh shape) would otherwise wait behind that device's own
            // spinning reduce kernel while the lagging rank it waits for sits in the same call — a deadlock seen
            // as a crawl. The barrier costs microseconds; the savings are the per-subgraph thread spawn/join.
            // Latches a per-generation stop decision BEFORE releasing peers so a fast rank failing in subgraph
            // i+1 can never alter the barrier-i decision observed by a lagging rank.
            std::atomic<size_t> spin_arrived{0}, spin_generation{0};
            bool phase_stop[2] = { false, false };
            auto barrier_latch = [&]() -> bool {
                const size_t gen = spin_generation.load(std::memory_order_acquire);
                if (spin_arrived.fetch_add(1, std::memory_order_acq_rel) + 1 == n_backends) {
                    phase_stop[gen & 1] = rank_failed.load(std::memory_order_acquire) ||
                                          capture_aborted.load(std::memory_order_acquire);
                    spin_arrived.store(0, std::memory_order_relaxed);
                    spin_generation.store(gen + 1, std::memory_order_release);
                } else {
                    // waits are sub-millisecond; a yield loop here (7 threads × sched_yield storms) slowed the
                    // issuing thread measurably, so spin on the cache line with pause and yield only if stuck
                    for (unsigned spins = 0; spin_generation.load(std::memory_order_acquire) == gen; spins++) {
#if defined(__x86_64__) || defined(__i386__)
                        __builtin_ia32_pause();
#endif
                        if ((spins & 0xFFFFF) == 0xFFFFF) {
                            std::this_thread::yield();
                        }
                    }
                }
                return phase_stop[gen & 1];
            };
            auto worker = [&](size_t j) {
                auto & bcj = backend_ctx->backend_configs[j];
                for (size_t i = 0; i < n_sub; i++) {
                    bool rank_prepared = false;
                    if (!rank_failed.load(std::memory_order_acquire) &&
                            !capture_aborted.load(std::memory_order_acquire)) {
                        try {
                            status_j[j] = ggml_backend_graph_compute_async(bcj.backend, bcj.cgraphs[i].cgraph_main);
                            if (status_j[j] != GGML_STATUS_SUCCESS) {
                                rank_failed.store(true, std::memory_order_release);
                            } else if (i < n_reduces && backend_ctx->comm_allreduce_prepare_rank_v4 != nullptr) {
                                // Run fallible per-rank collective preparation and freeze the negotiated
                                // per-phase plan BEFORE the barrier so any OOM is exchanged across all
                                // ranks before any rank enqueues collective i or touches next graphs.
                                const ggml_cgraph * next_cg = (i + 1 < n_sub) ? bcj.cgraphs[i + 1].cgraph_main : nullptr;
                                const bool prep_ok = backend_ctx->comm_allreduce_prepare_rank_v4(
                                    backend_ctx->comm_ctx, boundary[i].data(), (int) j,
                                    next_cg, next_graphs[i].data(), cur_graphs[i].data());
                                if (!prep_ok) {
                                    status_j[j] = GGML_STATUS_ALLOC_FAILED;
                                    rank_failed.store(true, std::memory_order_release);
                                } else {
                                    rank_prepared = true;
                                }
                            }
                        } catch (const std::bad_alloc &) {
                            status_j[j] = GGML_STATUS_ALLOC_FAILED;
                            rank_failed.store(true, std::memory_order_release);
                        } catch (...) {
                            record_exc(j, std::current_exception());
                        }
                    }
                    // Every rank completes the barrier and observes the SAME latched decision for phase i.
                    if (barrier_latch()) {
                        if (rank_prepared && backend_ctx->comm_allreduce_cancel_rank_v4 != nullptr) {
                            backend_ctx->comm_allreduce_cancel_rank_v4(backend_ctx->comm_ctx, (int) j);
                        }
                        break;
                    }
                    if (i < n_reduces) {
                        // On v4, submission consumes the frozen per-phase plan created before the barrier.
                        const ggml_cgraph * next_cg = (i + 1 < n_sub) ? bcj.cgraphs[i + 1].cgraph_main : nullptr;
                        bool handled = false;
                        try {
                            handled = backend_ctx->comm_allreduce_rank_v4 != nullptr
                                ? backend_ctx->comm_allreduce_rank_v4(backend_ctx->comm_ctx, boundary[i].data(), (int) j,
                                                                      next_cg,
                                                                      next_graphs[i].data(), cur_graphs[i].data())
                                : backend_ctx->comm_allreduce_rank(backend_ctx->comm_ctx, boundary[i].data(), (int) j,
                                                                   next_cg);
                        } catch (const std::bad_alloc &) {
                            status_j[j] = GGML_STATUS_ALLOC_FAILED;
                            rank_failed.store(true, std::memory_order_release);
                            handled = true;
                        } catch (...) {
                            record_exc(j, std::current_exception());
                            handled = true;
                        }
                        if (!handled) {
                            if (rendezvous(i)) {
                                break;
                            }
                        }
                    }
                }
            };
            if (!backend_ctx->pool.prepare(n_backends)) {
                // Pre-submission pool allocation/thread-spawn failure: no rank has submitted work yet;
                // upload_guard drains staged uploads on return.
                return GGML_STATUS_ALLOC_FAILED;
            }
            backend_ctx->pool.run_prepared(n_backends, worker);
            if (first_exc) {
                std::rethrow_exception(first_exc);
            }
            if (capture_aborted.load(std::memory_order_acquire)) {
                // no step graph will ever complete for this comm backend; the caller re-runs uncaptured
                backend_ctx->step_graphs = false;
                capture_ok = false;
                return GGML_STATUS_SUCCESS;
            }
            for (size_t j = 0; j < n_backends; j++) {
                if (status_j[j] != GGML_STATUS_SUCCESS) {
                    return status_j[j];
                }
            }
            return collective_status;
        }
        const bool fallback_parallel = !backend_ctx->has_unhandled_uploads && n_backends > thread_min;
        if (fallback_parallel && !backend_ctx->pool.prepare(n_backends)) {
            return GGML_STATUS_ALLOC_FAILED;
        }
        for (size_t i = 0; i < backend_ctx->n_subgraphs; i++) {
            if (fallback_parallel) {
                std::mutex exc_mu;
                std::exception_ptr first_exc;
                auto run_rank = [&](size_t j) {
                    try {
                        auto & bcj = backend_ctx->backend_configs[j];
                        status_j[j] = ggml_backend_graph_compute_async(bcj.backend, bcj.cgraphs[i].cgraph_main);
                    } catch (const std::bad_alloc &) {
                        status_j[j] = GGML_STATUS_ALLOC_FAILED;
                    } catch (...) {
                        std::lock_guard<std::mutex> lock(exc_mu);
                        if (!first_exc) {
                            first_exc = std::current_exception();
                        }
                        status_j[j] = GGML_STATUS_ALLOC_FAILED;
                    }
                };
                backend_ctx->pool.run_prepared(n_backends, run_rank);
                if (first_exc) {
                    std::rethrow_exception(first_exc);
                }
                for (size_t j = 0; j < n_backends; j++) {
                    if (status_j[j] != GGML_STATUS_SUCCESS) {
                        return status_j[j];
                    }
                }
            } else {
                for (size_t j = 0; j < n_backends; j++) {
                    auto & bcj = backend_ctx->backend_configs[j];
                    const ggml_status status = ggml_backend_graph_compute_async(bcj.backend, bcj.cgraphs[i].cgraph_main);
                    if (status != GGML_STATUS_SUCCESS) {
                        return status;
                    }
                }
            }

            if (i < n_reduces) {
                bool backend_allreduce_success = false;
                if (backend_ctx->comm_ctx) {
                    ggml_tensor * nodes[GGML_BACKEND_META_MAX_DEVICES] = {};
                    for (size_t j = 0; j < n_backends; j++) {
                        auto & bcj = backend_ctx->backend_configs[j];
                        ggml_cgraph * cgraph_ij = bcj.cgraphs[i].cgraph_main;
                        nodes[j] = cgraph_ij->nodes[cgraph_ij->n_nodes - 1];
                    }
                    if (backend_ctx->comm_allreduce_rank_v4 != nullptr ||
                            backend_ctx->comm_allreduce_rank != nullptr) {
                        const ggml_cgraph * cur_all[GGML_BACKEND_META_MAX_DEVICES]  = {};
                        const ggml_cgraph * next_all[GGML_BACKEND_META_MAX_DEVICES] = {};
                        for (size_t j = 0; j < n_backends; j++) {
                            cur_all[j]  = backend_ctx->backend_configs[j].cgraphs[i].cgraph_main;
                            next_all[j] = (i + 1 < n_sub) ? backend_ctx->backend_configs[j].cgraphs[i + 1].cgraph_main : nullptr;
                        }
                        size_t n_prepared  = 0;
                        size_t n_submitted = 0;
                        struct v4_cancel_guard {
                            ggml_backend_meta_context * ctx;
                            size_t &                    n_prepared;
                            size_t &                    n_submitted;
                            ~v4_cancel_guard() {
                                if (ctx->comm_allreduce_cancel_rank_v4 != nullptr) {
                                    for (size_t k = n_submitted; k < n_prepared; k++) {
                                        ctx->comm_allreduce_cancel_rank_v4(ctx->comm_ctx, (int) k);
                                    }
                                }
                            }
                        } cancel_guard{ backend_ctx, n_prepared, n_submitted };
                        if (backend_ctx->comm_allreduce_prepare_rank_v4 != nullptr) {
                            for (size_t j = 0; j < n_backends; j++) {
                                if (!backend_ctx->comm_allreduce_prepare_rank_v4(backend_ctx->comm_ctx, nodes, (int) j,
                                                                                 next_all[j], next_all, cur_all)) {
                                    return GGML_STATUS_ALLOC_FAILED;
                                }
                                n_prepared = j + 1;
                            }
                        }
                        bool rank_ok = true;
                        for (size_t j = 0; j < n_backends; j++) {
                            n_submitted = j + 1;
                            const bool handled = backend_ctx->comm_allreduce_rank_v4 != nullptr
                                ? backend_ctx->comm_allreduce_rank_v4(backend_ctx->comm_ctx, nodes, (int) j,
                                                                      next_all[j], next_all, cur_all)
                                : backend_ctx->comm_allreduce_rank(backend_ctx->comm_ctx, nodes, (int) j,
                                                                   next_all[j]);
                            if (!handled) {
                                rank_ok = false;
                                break;
                            }
                        }
                        backend_allreduce_success = rank_ok;
                    }
                    if (!backend_allreduce_success) {
                        backend_allreduce_success = backend_ctx->comm_allreduce(backend_ctx->comm_ctx, nodes);
                    }
                }

                if (!backend_allreduce_success) {
                    if (capturing) {
                        // the comm backend cannot record its all-reduce: no step graph will ever complete
                        backend_ctx->step_graphs = false;
                        capture_ok = false;
                        return GGML_STATUS_SUCCESS; // abort the capture; the caller re-runs uncaptured
                    }
                    const ggml_status status = allreduce_fallback(i);
                    if (status != GGML_STATUS_SUCCESS) {
                        return status;
                    }
                }
            }
        }
        return GGML_STATUS_SUCCESS;
    };

    if (step_graphs) {
        bool known_bad = false;
        for (const auto & rec : backend_ctx->step_records) {
            known_bad = known_bad || (rec.sig == step_sig && !rec.valid);
        }

        // Classify by the smallest all-reduce: the large final logits reduction
        // must not classify an otherwise small decode step as prefill.
        constexpr size_t step_max_reduce = 256 * 1024;
        const bool decode_class = backend_ctx->cur_min_reduce <= step_max_reduce;
        // Amortize prefill capture on the third consecutive sighting. Decode
        // shapes capture on their second sighting overall, including checkpoint
        // tails that recur after prompts but not on consecutive computes.
        const bool prompt_capture = !decode_class && backend_ctx->step_same_sig >= 2;
        const bool decode_seen_before = decode_class && backend_ctx->step_sightings[step_sig] >= 2;
        if ((backend_ctx->step_same_sig >= 1 || decode_seen_before) && !known_bad && (decode_class || prompt_capture)) {
            step_layout_guard layout_lease(backend_ctx, n_backends);
            bool capturable = true;
            for (size_t j = 0; j < n_backends && capturable; j++) {
                auto & bcj = backend_ctx->backend_configs[j];
                for (size_t i = 0; i < backend_ctx->n_subgraphs && capturable; i++) {
                    capturable = backend_ctx->step_capturable(bcj.backend, bcj.cgraphs[i].cgraph_main);
                }
            }
            if (capturable) {
                try {
                // Own staged uploads across epoch snapshot, steps allocation, and capture setup so any
                // failure/OOM drains unsubmitted scatters on non-capturing streams (declared BEFORE
                // capture_unwind so active captures end first on unwind).
                staged_uploads_guard rec_upload_guard{ backend_ctx, 0 };
                if (!rec_upload_guard.stage_all(n_backends)) {
                    layout_lease.unlock();
                    return GGML_STATUS_ALLOC_FAILED;
                }
                // Snapshot each rank's epoch before any rank begins capture so a concurrent
                // weight-buffer upload between ranks cannot yield mismatched per-rank step graphs.
                std::vector<uint64_t> pre_epochs(n_backends, 0);
                for (size_t j = 0; j < n_backends; j++) {
                    pre_epochs[j] = backend_ctx->step_epoch(backend_ctx->backend_configs[j].backend);
                }
                size_t n_began = 0;
                std::vector<void *> steps(n_backends, nullptr);
                // Own every successfully started rank capture AND every completed step handle
                // until ownership transfers into step_record_add so no host OOM (during begin,
                // run_subgraphs, end-worker spawn, or cache insertion) can strand an active
                // capture, double-end rank 0, or leak completed graph handles / epoch refs.
                struct step_capture_unwind_guard {
                    ggml_backend_meta_context * ctx;
                    size_t &                    n_began;
                    std::vector<void *> &       steps;
                    bool                        ended[GGML_BACKEND_META_MAX_DEVICES] = {};
                    bool                        armed = true;
                    void free_completed_steps() noexcept {
                        for (size_t j = 0; j < steps.size(); ++j) {
                            if (steps[j] != nullptr) {
                                ctx->step_free(ctx->backend_configs[j].backend, steps[j]);
                                steps[j] = nullptr;
                            }
                        }
                    }
                    ~step_capture_unwind_guard() {
                        if (!armed) {
                            return;
                        }
                        for (size_t j = 0; j < n_began; ++j) {
                            if (j < GGML_BACKEND_META_MAX_DEVICES && ended[j]) {
                                continue;
                            }
                            void * s = ctx->step_capture_end(ctx->backend_configs[j].backend);
                            if (s != nullptr) {
                                ctx->step_free(ctx->backend_configs[j].backend, s);
                            }
                        }
                        free_completed_steps();
                    }
                } capture_unwind{ backend_ctx, n_began, steps };
                for (size_t j = 0; j < n_backends; j++) {
                    if (!backend_ctx->step_capture_begin(backend_ctx->backend_configs[j].backend)) {
                        break;
                    }
                    n_began++;
                }
                bool capture_ok = n_began == n_backends;
                ggml_status status = GGML_STATUS_SUCCESS;
                if (capture_ok) {
                    status = run_subgraphs(/*capturing =*/ true, capture_ok);
                }
                // ending a capture instantiates and uploads a graph of thousands of nodes: do the devices in parallel
                {
                    std::vector<std::thread> workers;
                    if (n_began > 1) {
                        workers.reserve(n_began - 1);
                    }
                    struct worker_join_guard {
                        std::vector<std::thread> & ws;
                        ~worker_join_guard() {
                            for (auto & w : ws) {
                                if (w.joinable()) {
                                    w.join();
                                }
                            }
                        }
                    } join_guard{ workers };
                    for (size_t j = 1; j < n_began; j++) {
                        workers.emplace_back([&, j]() {
                            steps[j] = backend_ctx->step_capture_end(backend_ctx->backend_configs[j].backend);
                        });
                        if (j < GGML_BACKEND_META_MAX_DEVICES) {
                            capture_unwind.ended[j] = true;
                        }
                    }
                    if (n_began > 0) {
                        // Mark rank 0 ended BEFORE invoking step_capture_end so unwinding can never
                        // call step_capture_end a second time on rank 0.
                        capture_unwind.ended[0] = true;
                        steps[0] = backend_ctx->step_capture_end(backend_ctx->backend_configs[0].backend);
                    }
                } // join_guard joins every worker before capture_unwind inspects steps[]
                for (size_t j = 0; j < n_began; j++) {
                    capture_ok = capture_ok && steps[j] != nullptr;
                }
                bool epoch_moved = false;
                if (capture_ok) {
                    for (size_t j = 0; j < n_backends; j++) {
                        if (backend_ctx->step_epoch(backend_ctx->backend_configs[j].backend) != pre_epochs[j]) {
                            epoch_moved = true;
                            break;
                        }
                    }
                }
                if (status != GGML_STATUS_SUCCESS) {
                    capture_unwind.free_completed_steps();
                    capture_unwind.armed = false;
                    layout_lease.unlock();
                    return status;
                }
                if (capture_ok && !epoch_moved) {
                    // keep the recent shapes (decode at each KV size, prefill chunks, batches with a slot
                    // missing all alternate in a server); evict the least recently used
                    ggml_backend_meta_context::step_record rec;
                    rec.sig    = step_sig;
                    rec.valid  = true;
                    rec.nodes  = cgraph->n_nodes;
                    rec.epochs = std::move(pre_epochs);
                    rec.steps  = std::move(steps);
                    capture_unwind.armed = false; // ownership moved into rec (freed by step_record_add on OOM)
                    backend_ctx->step_record_add(std::move(rec));
                    if (getenv("GGML_META_DEBUG") != nullptr) {
                        fprintf(stderr, "ggml_backend_meta: recorded step graph for signature %016" PRIx64 " (%zu subgraphs x %zu devices, %zu records, %d GGML nodes)\n",
                                step_sig, backend_ctx->n_subgraphs, n_backends, backend_ctx->step_records.size(), cgraph->n_nodes);
                    }
                    // capture recorded the work without executing it: run this compute via replay
                    const auto & cached_steps = backend_ctx->step_records.back().steps;
                    bool step_alloc_failed = false;
                    if (launch_steps(cached_steps, step_alloc_failed)) {
                        layout_lease.unlock();
                        return GGML_STATUS_SUCCESS;
                    }
                    layout_lease.unlock();
                    if (step_alloc_failed) {
                        return GGML_STATUS_ALLOC_FAILED;
                    }
                    if (getenv("GGML_META_DEBUG") != nullptr) {
                        fprintf(stderr, "ggml_backend_meta: step graph launch FAILED for signature %016" PRIx64 " (running uncaptured from now on)\n", step_sig);
                    }
                    backend_ctx->step_records.back().sig = 0;
                    // fall through: execute uncaptured
                } else {
                    capture_unwind.free_completed_steps();
                    capture_unwind.armed = false;
                    layout_lease.unlock();
                    if (!epoch_moved) {
                        ggml_backend_meta_context::step_record bad;
                        bad.sig   = step_sig;
                        bad.valid = false;
                        bad.steps.assign(n_backends, nullptr);
                        bad.epochs.assign(n_backends, 0);
                        backend_ctx->step_record_add(std::move(bad));
                    }
                    if (getenv("GGML_META_DEBUG") != nullptr) {
                        fprintf(stderr, "ggml_backend_meta: step capture unavailable for signature %016" PRIx64 " (%s)\n",
                                step_sig, epoch_moved ? "epoch changed during capture" : "fallback all-reduce or capture error");
                    }
                    // the captured attempt executed nothing: run for real below
                }
                } catch (const std::bad_alloc &) {
                    layout_lease.unlock();
                    return GGML_STATUS_ALLOC_FAILED;
                }
            }
        }
    }

    bool unused = true;
    return run_subgraphs(/*capturing =*/ false, unused);
}

static const ggml_backend_i ggml_backend_meta_i = {
    /* .get_name                = */ ggml_backend_meta_get_name,
    /* .free                    = */ ggml_backend_meta_free,
    /* .set_tensor_async        = */ ggml_backend_meta_set_tensor_async,
    /* .get_tensor_async        = */ ggml_backend_meta_get_tensor_async,
    /* .set_tensor_2d_async     = */ nullptr,
    /* .get_tensor_2d_async     = */ nullptr,
    /* .cpy_tensor_async        = */ nullptr,
    /* .synchronize             = */ ggml_backend_meta_synchronize,
    /* .graph_plan_create       = */ nullptr,
    /* .graph_plan_free         = */ nullptr,
    /* .graph_plan_update       = */ nullptr,
    /* .graph_plan_compute      = */ nullptr,
    /* .graph_compute           = */ ggml_backend_meta_graph_compute,
    /* .event_record            = */ nullptr,
    /* .event_wait              = */ nullptr,
    /* .graph_optimize          = */ nullptr,
};

bool ggml_backend_is_meta(ggml_backend_t backend) {
    return backend != nullptr && backend->iface.get_name == ggml_backend_meta_i.get_name;
}

static ggml_backend_t ggml_backend_meta_device_init_backend(ggml_backend_dev_t dev, const char * params) {
    try {
        std::unique_ptr<ggml_backend_meta_context> backend_ctx(new ggml_backend_meta_context(dev, params));
        if (!backend_ctx || !backend_ctx->init_ok) {
            return nullptr;
        }

        std::unique_ptr<ggml_backend> backend(new struct ggml_backend);
        backend->guid    = ggml_backend_meta_guid();
        backend->iface   = ggml_backend_meta_i;
        backend->device  = dev;
        backend->context = backend_ctx.release();
        return backend.release();
    } catch (...) {
        return nullptr;
    }
}

size_t ggml_backend_meta_n_backends(ggml_backend_t meta_backend) {
    GGML_ASSERT(ggml_backend_is_meta(meta_backend));
    const ggml_backend_meta_context * backend_ctx = (const ggml_backend_meta_context *) meta_backend->context;
    return backend_ctx->backend_configs.size();
}

ggml_backend_t ggml_backend_meta_simple_backend(ggml_backend_t meta_backend, size_t index) {
    GGML_ASSERT(ggml_backend_is_meta(meta_backend));
    const ggml_backend_meta_context * backend_ctx = (const ggml_backend_meta_context *) meta_backend->context;
    return backend_ctx->backend_configs[index].backend;
}
