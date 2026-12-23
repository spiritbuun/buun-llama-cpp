#include "fit.h"
#include "fit-internal.h"
#include "llama-vbr-codec.h"

#include "common.h"
#include "ggml-cpp.h"
#include "json.h"
#include "log.h"

#include "../ggml/src/ggml-backend-moe-cache.h"
#include "../src/llama-ext.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <cinttypes>
#include <filesystem>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

// this enum is only used in llama_params_fit_impl but needs to be defined outside of it to fix a Windows compilation issue
// enum to identify part of a layer for distributing its tensors:
enum common_layer_fraction_t {
    LAYER_FRACTION_NONE = 0, // nothing
    LAYER_FRACTION_ATTN = 1, // attention
    LAYER_FRACTION_UP   = 2, // attention + up
    LAYER_FRACTION_GATE = 3, // attention + up + gate
    LAYER_FRACTION_MOE  = 4, // everything but sparse MoE weights
};

class common_params_fit_exception : public std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct common_fit_ubatch_stats {
    double n_params        = 0.0;
    double n_expert_used   = 0.0;
    uint32_t n_expert      = 0;
    double n_embd          = 0.0;
    double host_offload    = 0.0;
    bool   host_moe        = false;
    bool   split_tensor    = false; // the architecture supports LLAMA_SPLIT_MODE_TENSOR
    int32_t n_attn_ownable = 0;     // llama_model_n_attn_ownable
    // MTP blocks [draft_layer0, draft_layer0 + n_draft_layers), which only a draft context runs
    int32_t draft_layer0   = 0;
    int32_t n_draft_layers = 0;
    // largest block weight, the matmul the dense ubatch probe times
    bool      has_block    = false;
    ggml_type block_type   = GGML_TYPE_F32;
    int64_t   block_ne0    = 0;
    int64_t   block_ne1    = 0;
};

uint32_t common_fit_extra_context_size(
        uint32_t target_n_ctx,
        uint32_t target_n_streams,
        bool follows_target_capacity,
        uint32_t fixed_n_ctx) {
    if (fixed_n_ctx > 0) {
        return fixed_n_ctx;
    }
    if (!follows_target_capacity) {
        return target_n_ctx;
    }

    const uint32_t n_streams = std::max<uint32_t>(1, target_n_streams);
    const uint32_t n_ctx     = GGML_PAD(target_n_ctx, 256);
    // Mirror llama_context's per-stream rounding, then cover every stream in
    // the shared draft pool. Sequence IDs alone are not a capacity multiplier.
    return GGML_PAD(n_ctx / n_streams, 256) * n_streams;
}

using common_fit_extra_mapped_memory = std::vector<llama_memory_breakdown_data>;

struct common_fit_extra_cache_state {
    common_fit_extra_mapped_memory mapped;
    uint32_t n_ctx = 0;
    bool unavailable = false;
};

struct common_fit_extra_cache_request {
    uint32_t n_ctx;
    bool refresh_always;
    bool optional;
};

struct common_fit_extra_measurement {
    bool available;
    common_fit_extra_mapped_memory mapped;
};

// the provider's switches default on: unset or nonzero
static bool common_fit_env_on(const char * name) {
    const char * value = getenv(name);
    return !value || atoi(value) != 0;
}

static std::vector<const common_fit_extra_model *> common_fit_extra_model_chain(
        const common_fit_extra_model * extra) {
    std::vector<const common_fit_extra_model *> result;
    for (const common_fit_extra_model * current = extra; current != nullptr; current = current->next) {
        result.push_back(current);
    }
    return result;
}

static void common_fit_add_breakdown(
        llama_memory_breakdown_data & dst,
        const llama_memory_breakdown_data & src) {
    dst.model               += src.model;
    dst.context             += src.context;
    dst.compute             += src.compute;
    dst.context_fixed       += src.context_fixed;
    dst.context_vbr_managed += src.context_vbr_managed;
}

template <typename Measure>
static bool common_fit_extra_cache_update(
        std::vector<common_fit_extra_cache_state> & states,
        const std::vector<common_fit_extra_cache_request> & requests,
        size_t n_destinations,
        Measure && measure,
        common_fit_extra_mapped_memory & aggregate) {
    GGML_ASSERT(states.size() == requests.size());

    for (size_t i = 0; i < requests.size(); ++i) {
        auto & state = states[i];
        const auto & request = requests[i];
        const bool refresh = !state.unavailable &&
            (state.mapped.empty() || state.n_ctx != request.n_ctx || request.refresh_always);
        if (!refresh) {
            continue;
        }

        common_fit_extra_measurement measured = measure(i, request.n_ctx);
        if (!measured.available) {
            if (!request.optional) {
                return false;
            }
            state.mapped.clear();
            state.n_ctx = request.n_ctx;
            state.unavailable = true;
            continue;
        }
        if (measured.mapped.size() != n_destinations) {
            return false;
        }

        state.mapped = std::move(measured.mapped);
        state.n_ctx = request.n_ctx;
    }

    aggregate.assign(n_destinations, {});
    for (const auto & state : states) {
        if (state.unavailable) {
            continue;
        }
        if (state.mapped.size() != n_destinations) {
            return false;
        }
        for (size_t id = 0; id < n_destinations; ++id) {
            common_fit_add_breakdown(aggregate[id], state.mapped[id]);
        }
    }
    return true;
}

common_fit_extra_cache_probe_result common_fit_extra_cache_probe(
        const common_fit_extra_model * extra,
        const std::vector<uint32_t> & target_n_ctx_steps,
        uint32_t target_n_streams,
        const std::vector<common_fit_extra_cache_probe_source> & sources) {
    common_fit_extra_cache_probe_result result = {
        /*.success =*/ true,
        /*.aggregate_bytes_by_device =*/ {},
        /*.measurement_counts =*/ std::vector<size_t>(sources.size(), 0),
    };
    const auto models = common_fit_extra_model_chain(extra);
    if (models.size() != sources.size()) {
        result.success = false;
        return result;
    }
    if (models.empty()) {
        return result;
    }

    const size_t n_destinations = sources.front().base_bytes_by_device.size();
    std::vector<common_fit_extra_cache_state> states(sources.size());
    common_fit_extra_mapped_memory aggregate;

    for (uint32_t target_n_ctx : target_n_ctx_steps) {
        std::vector<common_fit_extra_cache_request> requests;
        requests.reserve(sources.size());
        for (size_t i = 0; i < sources.size(); ++i) {
            const auto & source = sources[i];
            const auto * model = models[i];
            if (source.base_bytes_by_device.size() != n_destinations) {
                result.success = false;
                return result;
            }
            requests.push_back({
                common_fit_extra_context_size(
                    target_n_ctx, target_n_streams,
                    model->follows_target_capacity, model->fixed_n_ctx),
                model->shares_model || model->borrows_target_tensors,
                model->optional_if_no_mtp,
            });
        }

        result.success = common_fit_extra_cache_update(
            states, requests, n_destinations,
            [&](size_t i, uint32_t n_ctx) {
                result.measurement_counts[i]++;
                if (!sources[i].available) {
                    return common_fit_extra_measurement { false, {} };
                }
                common_fit_extra_mapped_memory mapped(n_destinations);
                for (size_t id = 0; id < n_destinations; ++id) {
                    mapped[id].context = sources[i].base_bytes_by_device[id] + n_ctx;
                }
                return common_fit_extra_measurement { true, std::move(mapped) };
            }, aggregate);
        if (!result.success) {
            return result;
        }
    }

    result.aggregate_bytes_by_device.resize(aggregate.size());
    for (size_t id = 0; id < aggregate.size(); ++id) {
        result.aggregate_bytes_by_device[id] = aggregate[id].total();
    }
    return result;
}

// floor-true KV pricing inputs/outputs for dynamic VBR (see common_params_fit_impl): the dry
// context is created with PRICE-tier types (the movable swap in common_fit_params), while the
// runtime floor clamp lands on a discrete tier MIX along the degrade order — capacity math must
// use the mix cost, queried from the dry context via llama_vbr_floor_bits_per_token.
struct common_vbr_fit_costs {
    ggml_type entry_k = GGML_TYPE_COUNT; // in: true entry types (cparams' are price-swapped)
    ggml_type entry_v = GGML_TYPE_COUNT;
    double    bits_pt_floor = 0.0;       // out: per-token KV bits at the achievable clamped mix
    double    bits_pt_price = 0.0;       // out: per-token KV bits at cparams' (price) types
    // out: model requires matching K/V cache types and does not implement classic retiering.
    // These Turbo paths run a static cap under dynamic VBR, so the dry-load KV bytes are already
    // the truth and floor/price capacity scaling must not be applied.
    bool      types_coupled = false;
    // Per-token bytes of the flash-attention f16 dequant scratch at settled deep fill: a
    // context-linear consumer OUTSIDE the KV budget (it draws from the fit margin). Charged in
    // the total-VRAM wall constraint only, never in the budget-capacity solves.
    double    scratch_bytes_pt = 0.0;    // out
};

double common_vbr_fit_kv_scale(double floor_bits_per_token, double price_bits_per_token, bool types_coupled) {
    if (types_coupled || floor_bits_per_token <= 0.0 || price_bits_per_token <= 0.0) {
        return 1.0;
    }
    return std::max(1.0, floor_bits_per_token / price_bits_per_token);
}

const char * common_moe_cache_tensor_override_pattern() {
    return "blk\\.\\d+\\.ffn_(up|down|gate_up|gate)_(ch|)exps";
}

struct common_moe_cache_fit_pool {
    ggml_type type = GGML_TYPE_COUNT;
    size_t expert_size = 0;
    size_t pool_bytes = 0;
    size_t tensor_bytes = 0;
    size_t scratch_bytes = 0;
};

common_moe_cache_fit_result common_moe_cache_plan_fit(
        const std::vector<common_moe_cache_fit_device_input> & device_inputs,
        const std::vector<common_moe_cache_fit_shape_input> & shapes,
        size_t reserve_bytes,
        size_t budget_bytes,
        int min_devices,
        size_t minimum_slab_bytes) {
    common_moe_cache_fit_result result;

    for (const common_moe_cache_fit_device_input & input : device_inputs) {
        if (input.physical_device < 0 || input.free_bytes < 0 || input.used_bytes > INT64_MAX) {
            result.reason = "device memory accounting overflowed";
            return result;
        }

        size_t device_index = result.devices.size();
        for (size_t candidate = 0; candidate < result.devices.size(); candidate++) {
            if (result.devices[candidate].physical_device == input.physical_device) {
                device_index = candidate;
                break;
            }
        }
        if (device_index == result.devices.size()) {
            common_moe_cache_fit_device device;
            device.physical_device = input.physical_device;
            device.compute_capability = input.compute_capability;
            device.free_bytes = input.free_bytes;
            device.reserve_bytes = input.reserve_bytes;
            result.devices.push_back(device);
        }

        common_moe_cache_fit_device & device = result.devices[device_index];
        device.free_bytes = std::min(device.free_bytes, input.free_bytes);
        device.compute_capability = std::min(device.compute_capability, input.compute_capability);
        device.reserve_bytes = std::max(device.reserve_bytes, input.reserve_bytes);
        if ((int64_t)input.used_bytes > INT64_MAX - device.used_bytes) {
            result.reason = "device memory accounting overflowed";
            return result;
        }
        device.used_bytes += (int64_t)input.used_bytes;
    }
    if (result.devices.empty()) {
        result.reason = "no selected device satisfies the cache hardware policy";
        return result;
    }

    for (common_moe_cache_fit_device & device : result.devices) {
        const int64_t projected_free = device.free_bytes - device.used_bytes;
        const size_t effective_reserve = device.reserve_bytes > 0
            ? device.reserve_bytes : reserve_bytes;
        if (projected_free <= 0 || (uint64_t)projected_free <= effective_reserve) {
            continue;
        }
        device.cache_bytes = (size_t)projected_free - effective_reserve;
        if (budget_bytes > 0) {
            device.cache_bytes = std::min(device.cache_bytes, budget_bytes);
        }
    }

    std::vector<common_moe_cache_fit_pool> pools;
    for (const common_moe_cache_fit_shape_input & shape : shapes) {
        if (shape.tensor_bytes == 0 || shape.tensor_bytes > SIZE_MAX - result.expert_bytes) {
            result.reason = "the routed expert tensor inventory overflowed";
            return result;
        }
        result.expert_bytes += shape.tensor_bytes;
        if (!shape.cacheable) {
            continue;
        }
        bool found = false;
        for (common_moe_cache_fit_pool & pool : pools) {
            if (pool.type == shape.type && pool.expert_size == shape.expert_size) {
                pool.pool_bytes = std::max(pool.pool_bytes, shape.pool_bytes);
                pool.tensor_bytes += shape.tensor_bytes;
                pool.scratch_bytes = std::max(pool.scratch_bytes, shape.scratch_bytes);
                found = true;
                break;
            }
        }
        if (!found) {
            pools.push_back({shape.type, shape.expert_size, shape.pool_bytes,
                    shape.tensor_bytes, shape.scratch_bytes});
        }
    }

    size_t scratch_bytes = 0;
    size_t supported_bytes = 0;
    for (const common_moe_cache_fit_pool & pool : pools) {
        if (pool.tensor_bytes < pool.pool_bytes) {
            continue;
        }
        supported_bytes += pool.tensor_bytes;
        scratch_bytes = std::max(scratch_bytes, pool.scratch_bytes);
    }
    if (supported_bytes == 0) {
        result.reason = "no routed expert shape is cacheable";
        return result;
    }
    if (supported_bytes != result.expert_bytes) {
        result.reason = "some routed expert weights would remain permanently uncached";
        return result;
    }

    size_t minimum_pool_bytes = 0;
    for (const common_moe_cache_fit_pool & pool : pools) {
        if (pool.tensor_bytes < pool.pool_bytes) {
            continue;
        }
        if (pool.pool_bytes > SIZE_MAX - minimum_pool_bytes) {
            result.reason = "the minimum cache pool inventory overflowed";
            return result;
        }
        minimum_pool_bytes += pool.pool_bytes;
    }
    minimum_pool_bytes = std::max(minimum_pool_bytes, minimum_slab_bytes);
    if (minimum_pool_bytes > SIZE_MAX - scratch_bytes) {
        result.reason = "the minimum cache pool inventory overflowed";
        return result;
    }
    result.minimum_device_bytes = scratch_bytes + minimum_pool_bytes;

    int useful_devices = 0;
    for (const common_moe_cache_fit_device & device : result.devices) {
        if (device.cache_bytes < result.minimum_device_bytes) {
            continue;
        }
        useful_devices++;
        if (device.cache_bytes > SIZE_MAX - result.cache_bytes) {
            result.cache_bytes = SIZE_MAX;
        } else {
            result.cache_bytes += device.cache_bytes;
        }
    }
    if (useful_devices < min_devices) {
        result.reason = "too few devices can hold the minimum expert pools";
        return result;
    }

    result.feasible = true;
    result.reason = "cache pools are feasible";
    return result;
}

static common_moe_cache_fit_result common_moe_cache_evaluate_fit(
        const common_moe_cache_params * params,
        const std::vector<llama_moe_tensor_info> & tensors,
        const std::vector<ggml_backend_dev_t> & devices,
        const std::vector<llama_device_memory_data> & memory,
        const std::vector<int64_t> & margins) {
    common_moe_cache_fit_result result;
    if (!params || params->mode == COMMON_MOE_CACHE_MODE_OFF) {
        result.reason = "disabled";
        return result;
    }
    if (!ggml_moe_cache.query_config || !ggml_moe_cache.query_device ||
        !ggml_moe_cache.query_shape) {
        result.reason = "no cache provider is loaded";
        return result;
    }

    int automatic = -1;
    if (params->mode_explicit) {
        automatic = params->mode == COMMON_MOE_CACHE_MODE_AUTO ? 1 : 0;
    }
    ggml_moe_cache_config config = {};
    if (!ggml_moe_cache.query_config(automatic, params->budget_mib, &config)) {
        result.reason = "the cache provider is disabled";
        return result;
    }
    if (tensors.empty()) {
        result.reason = "the model has no routed expert weight tensors";
        return result;
    }
    if (memory.size() != devices.size() + 1 || margins.size() != devices.size()) {
        result.reason = "the fitted device inventory changed";
        return result;
    }

    std::vector<common_moe_cache_fit_device_input> device_inputs;
    size_t min_expert_bytes = 0;
    for (size_t index = 0; index < devices.size(); index++) {
        if (margins[index] < 0 || memory[index].free < margins[index]) {
            result.reason = "the fitted device margin exceeds free memory";
            return result;
        }
        const bool meta = ggml_backend_dev_is_meta(devices[index]);
        const size_t count = meta ? ggml_backend_meta_dev_n_devs(devices[index]) : 1;
        for (size_t child = 0; child < count; ++child) {
            ggml_backend_dev_t device = meta
                ? ggml_backend_meta_dev_simple_dev(devices[index], child) : devices[index];
            ggml_moe_cache_device_caps caps = {};
            if (!ggml_moe_cache.query_device(device, &config, &caps)) {
                continue;
            }
            // Tensor fit already reports a balanced aggregate capped by the
            // tightest GPU. Keep that conservative budget, not the raw sum of
            // free VRAM, when pricing each physical device's cache pools.
            const size_t used = memory[index].mb.total();
            device_inputs.push_back({caps.physical_device, caps.compute_capability,
                    (memory[index].free - margins[index]) / (int64_t)count,
                    used / count + (used % count != 0), caps.recommended_reserve_bytes});
            min_expert_bytes = std::max(min_expert_bytes, caps.min_expert_bytes);
        }
    }

    std::vector<common_moe_cache_fit_shape_input> shape_inputs;
    shape_inputs.reserve(tensors.size());
    for (const llama_moe_tensor_info & tensor : tensors) {
        if (tensor.n_expert <= 0 || tensor.expert_size == 0 ||
            (uint64_t)tensor.n_expert > SIZE_MAX / tensor.expert_size) {
            result.reason = "the model has an invalid routed expert tensor size";
            return result;
        }
        const size_t tensor_bytes = (size_t)tensor.n_expert * tensor.expert_size;
        ggml_moe_cache_shape_caps caps = {};
        const bool cacheable = tensor.expert_size >= ggml_moe_cache_effective_min_expert_bytes(
                tensor.type, config.min_expert_explicit, min_expert_bytes) &&
            ggml_moe_cache.query_shape(tensor.type, tensor.n_input, tensor.n_output,
                    tensor.n_expert, tensor.expert_size, &caps);
        shape_inputs.push_back({tensor.type, tensor.expert_size, tensor_bytes,
                caps.scratch_bytes, caps.pool_bytes, cacheable});
    }

    return common_moe_cache_plan_fit(
            device_inputs, shape_inputs, config.reserve_bytes, config.budget_bytes,
            config.min_devices, config.minimum_slab_bytes);
}

struct common_fit_logger_guard {
    ggml_log_callback original_callback;
    void * original_user_data;
    ggml_log_level min_level;

    explicit common_fit_logger_guard(ggml_log_level min_level) : min_level(min_level) {
        llama_log_get(&original_callback, &original_user_data);
        llama_log_set(callback, this);
    }

    ~common_fit_logger_guard() {
        llama_log_set(original_callback, original_user_data);
    }

    static void callback(ggml_log_level level, const char * text, void * user_data) {
        const common_fit_logger_guard * guard = (const common_fit_logger_guard *) user_data;
        const ggml_log_level level_eff = level >= guard->min_level ? level : GGML_LOG_LEVEL_DEBUG;
        guard->original_callback(level_eff, text, guard->original_user_data);
    }
};

static std::vector<llama_device_memory_data> common_get_device_memory_data_impl(
        const char * path_model,
        const llama_model_params * mparams,
        const llama_context_params * cparams,
        std::vector<ggml_backend_dev_t> & devs,
        uint32_t & hp_ngl,
        uint32_t & hp_n_ctx_train,
        uint32_t & hp_n_expert,
        ggml_log_level log_level,
        common_vbr_fit_costs * vbr_costs = nullptr,
        bool plan_hint = false,
        std::vector<llama_moe_tensor_info> * moe_tensors = nullptr,
        llama_context * ctx_parent = nullptr,
        bool share_parent_tensors = false,
        bool optional_if_no_mtp = false,
        common_fit_ubatch_stats * ub_stats = nullptr,
        bool * has_offloadable_tok_embd = nullptr) {
    common_fit_logger_guard logger_guard(log_level);

    llama_model_params mparams_copy = *mparams;
    mparams_copy.no_alloc  = true;
    mparams_copy.load_mode = LLAMA_LOAD_MODE_NONE;

    llama_model_ptr model(llama_model_load_from_file(path_model, mparams_copy));
    if (model == nullptr) {
        throw std::runtime_error("failed to load model");
    }
    if (optional_if_no_mtp && !llama_model_has_mtp(model.get())) {
        return {};
    }

    llama_context_params cparams_copy = *cparams;
    if (ctx_parent != nullptr) {
        cparams_copy.ctx_other = ctx_parent;
        if (share_parent_tensors) {
            // DFlash/DSpark sidecars omit the target embedding and output tensors.
            // Mirror the real-load share-or-gather step before reserving their graph;
            // a tensor-sharded parent's Meta tensors cannot execute in the ordinary
            // (layer-split or pinned) draft scheduler.
            llama_model_share_tensors(model.get(), llama_get_model(ctx_parent));
        }
    }

    llama_context_ptr ctx(llama_init_from_model(model.get(), cparams_copy));
    if (ctx == nullptr) {
        throw std::runtime_error("failed to create llama_context from model");
    }

    const size_t nd = llama_model_n_devices(model.get());
    std::vector<llama_device_memory_data> ret(nd + 1);
    std::vector<std::vector<llama_memory_breakdown_data>> physical(nd);
    for (size_t i = 0; i < nd; ++i) {
        ggml_backend_dev_t dev = llama_model_get_device(model.get(), i);
        if (ggml_backend_dev_is_meta(dev)) {
            physical[i].resize(ggml_backend_meta_dev_n_devs(dev));
        }
    }

    llama_memory_breakdown memory_breakdown = llama_get_memory_breakdown(ctx.get());

    for (const auto & [buft, mb] : memory_breakdown) {
        if (ggml_backend_buft_is_host(buft)) {
            ret.back().mb.model         += mb.model;
            ret.back().mb.context       += mb.context;
            ret.back().mb.compute       += mb.compute;
            ret.back().mb.context_fixed += mb.context_fixed;
            ret.back().mb.context_vbr_managed += mb.context_vbr_managed;
            continue;
        }

        ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
        if (!dev) {
            continue;
        }
        for (size_t i = 0; i < nd; i++) {
            ggml_backend_dev_t model_dev = llama_model_get_device(model.get(), i);
            if (dev == model_dev) {
                common_fit_add_breakdown(ret[i].mb, mb);
                break;
            }
            if (ggml_backend_dev_is_meta(model_dev)) {
                for (size_t child = 0; child < ggml_backend_meta_dev_n_devs(model_dev); ++child) {
                    if (dev == ggml_backend_meta_dev_simple_dev(model_dev, child)) {
                        common_fit_add_breakdown(physical[i][child], mb);
                        break;
                    }
                }
            }
        }
    }

    for (size_t i = 0; i < nd; ++i) {
        common_fit_add_breakdown(ret[i].mb, common_fit_physical_memory(physical[i]));
    }

    {
        ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (cpu_dev == nullptr) {
            throw std::runtime_error("no CPU backend found");
        }
        size_t free;
        size_t total;
        ggml_backend_dev_memory(cpu_dev, &free, &total);
        ret.back().free  = free;
        ret.back().total = total;
    }
    for (size_t i = 0; i < nd; i++) {
        ggml_backend_dev_t dev = llama_model_get_device(model.get(), i);

        size_t free  = 0;
        size_t total = 0;
        if (ggml_backend_dev_is_meta(dev)) {
            // SPLIT_MODE_TENSOR: the meta device would report the SUM of its simple devices'
            // memory, but the per-layer shard rotation (llama_meta_device_get_split_state)
            // spreads bytes evenly across them, so the usable aggregate is n_devs x the
            // tightest device (a co-tenant on one GPU binds all of them)
            const size_t n_simple = ggml_backend_meta_dev_n_devs(dev);
            size_t min_free  = std::numeric_limits<size_t>::max();
            size_t min_total = std::numeric_limits<size_t>::max();
            for (size_t j = 0; j < n_simple; j++) {
                size_t free_j, total_j;
                ggml_backend_dev_memory(ggml_backend_meta_dev_simple_dev(dev, j), &free_j, &total_j);
                min_free  = std::min(min_free,  free_j);
                min_total = std::min(min_total, total_j);
            }
            free  = n_simple * min_free;
            total = n_simple * min_total;
        } else {
            ggml_backend_dev_memory(dev, &free, &total);
        }

        // Some non-GPU accelerator backends, such as BLAS, report 0/0 and rely on
        // the host-memory fallback. For GPU-like backends, keep 0/0 so --fit does
        // not assign anything to a device with an unknown memory budget.
        if (free == 0 && total == 0) {
            const enum ggml_backend_dev_type type = ggml_backend_dev_type(dev);
            if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                LOG_WRN("%s: device %s did not report memory; --fit will not use it\n",
                        __func__, ggml_backend_dev_name(dev));
            } else {
                free  = ret.back().free;
                total = ret.back().total;
            }
        }
        ret[i].free  = free;
        ret[i].total = total;
    }

    devs.clear();
    for (int i = 0; i < llama_model_n_devices(model.get()); i++) {
        devs.push_back(llama_model_get_device(model.get(), i));
    }

    // co-tenancy plan hint: this process intends to allocate model+context+compute on each
    // device, published as a held demand's joint cross-device estimate. plan_hint defaults
    // FALSE so a forgotten tag fails toward the designed no-hint/est_partial fallback —
    // only the requested-full-configuration measurement is tagged (a hint that lies is
    // worse than none: it carries a one-revision fuse). When the fit later shrinks the
    // config the standing hint overstates; the satisfied phase caps the harm. Meta devices
    // (SPLIT_MODE_TENSOR) split evenly, matching the shard rotation's balanced layout.
    if (plan_hint) {
        auto hint = [](ggml_backend_dev_t d, uint64_t bytes) {
            ggml_backend_dev_props props;
            ggml_backend_dev_get_props(d, &props);
            if (props.device_id != nullptr) {
                llama_vram_plan_hint(props.device_id, bytes);
            }
        };
        for (size_t i = 0; i < nd; i++) {
            ggml_backend_dev_t dev = llama_model_get_device(model.get(), i);
            const uint64_t planned = ret[i].mb.model + ret[i].mb.context + ret[i].mb.compute;
            if (ggml_backend_dev_is_meta(dev)) {
                const size_t n_simple = ggml_backend_meta_dev_n_devs(dev);
                for (size_t j = 0; j < n_simple; j++) {
                    hint(ggml_backend_meta_dev_simple_dev(dev, j), planned / n_simple);
                }
            } else {
                hint(dev, planned);
            }
        }
    }

    // the loader indexes nextn blocks even when MTP is not loaded, so count them or GPU layers shift up
    hp_ngl         = llama_model_n_layer(model.get()) + llama_model_n_layer_nextn(model.get());
    hp_n_ctx_train = llama_model_n_ctx_train(model.get());
    hp_n_expert    = llama_model_n_expert(model.get());

    if (moe_tensors) {
        const size_t count = llama_model_get_moe_tensor_info(model.get(), nullptr, 0);
        moe_tensors->resize(count);
        const size_t written = llama_model_get_moe_tensor_info(model.get(), moe_tensors->data(), moe_tensors->size());
        GGML_ASSERT(written == count);
    }

    if (has_offloadable_tok_embd) {
        *has_offloadable_tok_embd = llama_model_has_offloadable_tok_embd(model.get());
    }

    if (ub_stats) {
        // row-lookup tables (embeddings, Engram) cost no FLOPs, and Engram alone can outweigh the rest
        ub_stats->n_params      = llama_model_n_params(model.get()) - llama_model_n_lookup_params(model.get());
        ub_stats->n_expert_used = llama_model_n_expert_used(model.get());
        ub_stats->n_embd        = llama_model_n_embd(model.get());
        ub_stats->host_offload  = llama_model_host_offload_weight_bytes(model.get());
        // MTP experts on the host serve only the draft, so a target batch streams experts only with host_offload
        ub_stats->host_moe     = llama_model_has_host_moe_weights(model.get()) && ub_stats->host_offload > 0.0;
        ub_stats->split_tensor = llama_model_supports_split_tensor(model.get());
        ub_stats->n_attn_ownable = llama_model_n_attn_ownable(model.get());
        if (llama_model_has_mtp(model.get())) {
            ub_stats->draft_layer0   = llama_model_n_layer(model.get());
            ub_stats->n_draft_layers = llama_model_n_layer_nextn(model.get());
        }
        ub_stats->has_block    = llama_model_largest_block_weight(model.get(), &ub_stats->block_type,
                &ub_stats->block_ne0, &ub_stats->block_ne1);
    }

    common_memory_breakdown_print(ctx.get());

    if (vbr_costs != nullptr) {
        vbr_costs->bits_pt_floor = llama_vbr_floor_bits_per_token(ctx.get(), vbr_costs->entry_k, vbr_costs->entry_v, cparams->vbr_min_bits);
        if (vbr_costs->bits_pt_floor < 0.0) {
            throw std::runtime_error("VBR aggregate floor exceeds the selected mixed K/V entry layout");
        }
        vbr_costs->bits_pt_price = llama_vbr_entry_bits_per_token(ctx.get(), cparams->type_k, cparams->type_v);
        vbr_costs->scratch_bytes_pt = llama_vbr_scratch_bytes_per_token(ctx.get(), vbr_costs->entry_k, vbr_costs->entry_v, cparams->vbr_min_bits);
        // Turbo cannot retier coupled MLA layouts. The classic ladder was
        // introduced specifically for their single physical K allocation and
        // therefore uses the ordinary floor/price mixture accounting.
        vbr_costs->types_coupled = llama_model_kv_cache_types_coupled(model.get()) &&
            cparams->vbr_codec == LLAMA_VBR_CODEC_TURBO;
    }

    return ret;
}

common_device_memory_data_vec common_get_device_memory_data(
        const char * path_model,
        const llama_model_params * mparams,
        const llama_context_params * cparams,
        std::vector<ggml_backend_dev_t> & devs,
        uint32_t & hp_ngl,
        uint32_t & hp_n_ctx_train,
        uint32_t & hp_n_expert,
        ggml_log_level log_level) {
    std::vector<llama_device_memory_data> impl = common_get_device_memory_data_impl(
            path_model, mparams, cparams, devs, hp_ngl, hp_n_ctx_train, hp_n_expert, log_level);

    common_device_memory_data_vec ret(impl.size());
    for (size_t i = 0; i < impl.size(); i++) {
        ret[i].total   = impl[i].total;
        ret[i].free    = impl[i].free;
        ret[i].model   = impl[i].mb.model;
        ret[i].context = impl[i].mb.context;
        ret[i].compute = impl[i].mb.compute;
    }
    return ret;
}

common_device_memory_data_vec common_get_device_memory_data_with_parent(
        const char * path_model,
        const llama_model_params * mparams,
        const llama_context_params * cparams,
        const char * path_parent,
        const llama_model_params * mparams_parent,
        const llama_context_params * cparams_parent,
        std::vector<ggml_backend_dev_t> & devs,
        uint32_t & hp_ngl,
        uint32_t & hp_n_ctx_train,
        uint32_t & hp_n_expert,
        ggml_log_level log_level,
        bool share_parent_tensors) {
    common_fit_logger_guard logger_guard(log_level);

    llama_model_params mparams_parent_copy = *mparams_parent;
    mparams_parent_copy.no_alloc  = true;
    mparams_parent_copy.load_mode = LLAMA_LOAD_MODE_NONE;

    llama_model_ptr model_parent(llama_model_load_from_file(path_parent, mparams_parent_copy));
    if (model_parent == nullptr) {
        throw std::runtime_error("failed to load parent model");
    }

    llama_context_ptr ctx_parent(llama_init_from_model(model_parent.get(), *cparams_parent));
    if (ctx_parent == nullptr) {
        throw std::runtime_error("failed to create parent llama_context");
    }

    llama_model_params mparams_copy = *mparams;
    mparams_copy.model_shared = model_parent.get();

    std::vector<llama_device_memory_data> impl = common_get_device_memory_data_impl(
            path_model, &mparams_copy, cparams, devs, hp_ngl, hp_n_ctx_train, hp_n_expert,
            log_level, nullptr, false, nullptr, ctx_parent.get(), share_parent_tensors);

    common_device_memory_data_vec ret(impl.size());
    for (size_t i = 0; i < impl.size(); i++) {
        ret[i].total   = impl[i].total;
        ret[i].free    = impl[i].free;
        ret[i].model   = impl[i].mb.model;
        ret[i].context = impl[i].mb.context;
        ret[i].compute = impl[i].mb.compute;
    }
    return ret;
}

bool common_model_uses_recurrent_memory(
        const char * path_model,
        const llama_model_params * mparams,
        ggml_log_level log_level) {
    common_fit_logger_guard logger_guard(log_level);

    llama_model_params mparams_copy = *mparams;
    mparams_copy.no_alloc  = true;
    mparams_copy.load_mode = LLAMA_LOAD_MODE_NONE;

    llama_model_ptr model(llama_model_load_from_file(path_model, mparams_copy));
    if (model == nullptr) {
        throw std::runtime_error("failed to load model");
    }
    return llama_model_supports_rs_rollback(model.get());
}

static void common_params_fit_impl(
        const char * path_model, struct llama_model_params * mparams, struct llama_context_params * cparams,
        float * tensor_split, struct llama_model_tensor_buft_override * tensor_buft_overrides,
        common_moe_cache_params * moe_cache, size_t * margins_s, uint32_t n_ctx_min,
        const common_fit_extra_model * extra, enum ggml_log_level log_level,
        ggml_type type_k_entry, ggml_type type_v_entry) {
    // SPLIT_MODE_TENSOR runs through the single-device paths below: the model exposes exactly one
    // meta device whose memory report is the balanced-equivalent aggregate of the real GPUs (see
    // common_get_device_memory_data_impl) and whose margin is the sum of the per-device targets.
    // Only the step-3+ layer redistribution is unavailable (guarded before step 3).
    constexpr int64_t MiB = 1024*1024;
    typedef std::vector<llama_device_memory_data> dmds_t;
    const llama_model_params default_mparams = llama_model_default_params();

    std::vector<ggml_backend_dev_t> devs;
    uint32_t hp_ngl = 0; // hparams.n_gpu_layers
    uint32_t hp_nct = 0; // hparams.n_ctx_train
    uint32_t hp_nex = 0; // hparams.n_expert
    std::vector<llama_moe_tensor_info> moe_tensors;

    if (moe_cache) {
        moe_cache->fit_selected = false;
        moe_cache->fit_cache_bytes = 0;
        moe_cache->fit_expert_bytes = 0;
    }

    // with non-unified kv, we need to take into account n_streams
    // for example, if memory can hold more than model's trained context size, we must extend the n_ctx to hold enough n_streams
    const uint32_t n_streams  = cparams->kv_unified ? 1 : std::max<uint32_t>(1, cparams->n_seq_max);
    const bool     n_ctx_auto = cparams->n_ctx == 0;

    const auto extra_models = common_fit_extra_model_chain(extra);
    std::vector<common_fit_extra_cache_state> extra_caches(extra_models.size());
    dmds_t dmds_extra; // latest aggregate, laid out on the target devices

    // the extra model competes for the same memory as the main model, add it to every measurement
    // its memory is measured again whenever the context it follows changes. A shared-model MTP
    // context also follows the target placement, so candidate placements must not reuse the
    // initial extra-model measurement.
    auto add_extra_memory = [&](dmds_t & dmds, const llama_model_params * target_mparams) {
        if (extra == nullptr) {
            return;
        }

        std::vector<common_fit_extra_cache_request> requests;
        requests.reserve(extra_models.size());
        for (const common_fit_extra_model * current : extra_models) {
            const uint32_t n_ctx_current = common_fit_extra_context_size(
                cparams->n_ctx, n_streams,
                current->follows_target_capacity, current->fixed_n_ctx);
            current->cparams->n_ctx = n_ctx_current;
            requests.push_back({
                n_ctx_current,
                current->shares_model || current->borrows_target_tensors,
                current->optional_if_no_mtp,
            });
        }

        common_fit_extra_mapped_memory aggregate;
        const bool extra_ok = common_fit_extra_cache_update(
            extra_caches, requests, devs.size() + 1,
            [&](size_t iextra, uint32_t) {
                const common_fit_extra_model * current = extra_models[iextra];
                std::vector<ggml_backend_dev_t> devs_extra;
                uint32_t ngl_extra = 0;
                uint32_t nct_extra = 0;
                uint32_t nex_extra = 0;

                llama_model_params mparams_extra = *current->mparams;
                if (current->shares_model) {
                    GGML_ASSERT(target_mparams != nullptr);
                    const bool load_mtp = mparams_extra.load_mtp;
                    mparams_extra = *target_mparams;
                    // The target candidate owns placement, but the extra probe still has to load
                    // the native MTP tensors selected by the speculative configuration.
                    mparams_extra.load_mtp = load_mtp;
                }

                LOG_TRC("%s: getting device memory data for an extra model at a context size of %" PRIu32 ":\n",
                    __func__, current->cparams->n_ctx);

                dmds_t measured;
                try {
                    if (current->borrows_target_tensors) {
                        GGML_ASSERT(target_mparams != nullptr);
                        const auto with_parent = common_get_device_memory_data_with_parent(
                            current->path_model, &mparams_extra, current->cparams,
                            path_model, target_mparams, cparams,
                            devs_extra, ngl_extra, nct_extra, nex_extra, log_level,
                            /* share_parent_tensors = */ true);
                        measured.resize(with_parent.size());
                        for (size_t i = 0; i < with_parent.size(); ++i) {
                            measured[i].total      = with_parent[i].total;
                            measured[i].free       = with_parent[i].free;
                            measured[i].mb.model   = with_parent[i].model;
                            measured[i].mb.context = with_parent[i].context;
                            measured[i].mb.compute = with_parent[i].compute;
                        }
                    } else {
                        measured = common_get_device_memory_data_impl(
                            current->path_model, &mparams_extra, current->cparams,
                            devs_extra, ngl_extra, nct_extra, nex_extra, log_level,
                            /* vbr_costs = */ nullptr,
                            /* plan_hint = */ false,
                            /* moe_tensors = */ nullptr,
                            /* ctx_parent = */ nullptr,
                            /* share_parent_tensors = */ false,
                            current->optional_if_no_mtp);
                    }
                } catch (const std::runtime_error & e) {
                    throw common_params_fit_exception(string_format(
                        "failed to measure a required speculative model/context: %s", e.what()));
                }

                if (measured.empty() && current->optional_if_no_mtp) {
                    return common_fit_extra_measurement { false, {} };
                }

                if (measured.size() != devs_extra.size() + 1) {
                    throw common_params_fit_exception(
                        "required speculative model/context returned an invalid device inventory");
                }

                common_fit_extra_mapped_memory mapped(devs.size() + 1);
                llama_memory_breakdown_data mb_host = measured.back().mb;
                if (current->shares_model) {
                    mb_host.model = 0;
                }
                common_fit_add_breakdown(mapped.back(), mb_host);

                for (size_t je = 0; je < devs_extra.size(); je++) {
                    llama_memory_breakdown_data mb_extra = measured[je].mb;
                    if (current->shares_model) {
                        mb_extra.model = 0;
                    }

                    bool mapped_device = false;
                    for (size_t id = 0; id < devs.size(); id++) {
                        const size_t scale = common_fit_extra_device_scale(devs[id], devs_extra[je]);
                        if (scale != 0) {
                            for (size_t copy = 0; copy < scale; ++copy) {
                                common_fit_add_breakdown(mapped[id], mb_extra);
                            }
                            mapped_device = true;
                            break;
                        }
                    }

                    if (!mapped_device && mb_extra.total() != 0) {
                        throw common_params_fit_exception(string_format(
                            "required speculative model/context uses device %s outside the target fit authority",
                            ggml_backend_dev_name(devs_extra[je])));
                    }
                }
                return common_fit_extra_measurement { true, std::move(mapped) };
            }, aggregate);

        if (!extra_ok) {
            throw common_params_fit_exception(
                "required speculative model/context returned no usable memory inventory");
        }

        dmds_extra.assign(aggregate.size(), {});
        for (size_t id = 0; id < dmds.size(); id++) {
            dmds_extra[id].mb = aggregate[id];
            common_fit_add_breakdown(dmds[id].mb, aggregate[id]);
        }
    };

    // step 1: get data for default parameters and check whether any changes are necessary in the first place

    LOG_TRC("%s: getting device memory data for initial parameters:\n", __func__);
    common_vbr_fit_costs vbr_costs;
    vbr_costs.entry_k = type_k_entry;
    vbr_costs.entry_v = type_v_entry;
    bool has_offloadable_tok_embd = false;
    dmds_t dmds_full = common_get_device_memory_data_impl(path_model, mparams, cparams, devs, hp_ngl, hp_nct, hp_nex, log_level,
            cparams->vbr_dynamic ? &vbr_costs : nullptr, /*plan_hint=*/true, &moe_tensors,
            nullptr, false, false, nullptr, &has_offloadable_tok_embd);

    // saturate instead of overflowing, this also preserves the UINT32_MAX sentinel of n_ctx_min:
    const uint32_t n_ctx_max       = (uint32_t) std::min<uint64_t>(uint64_t(hp_nct)    * n_streams, UINT32_MAX);
    const uint32_t n_ctx_min_total = (uint32_t) std::min<uint64_t>(uint64_t(n_ctx_min) * n_streams, UINT32_MAX);

    // llama_context would use only hp_nct in total for n_ctx == 0, resolve the context before measuring anything else:
    if (n_ctx_auto) {
        cparams->n_ctx = n_ctx_max;
        if (n_streams > 1) {
            LOG_TRC("%s: context size unset and KV cache not unified -> using %" PRIu32 " for %" PRIu32 " sequences:\n",
                __func__, n_ctx_max, n_streams);
            dmds_full = common_get_device_memory_data_impl(path_model, mparams, cparams, devs, hp_ngl, hp_nct, hp_nex, log_level,
                    cparams->vbr_dynamic ? &vbr_costs : nullptr, /*plan_hint=*/true, &moe_tensors,
                    nullptr, false, false, nullptr, &has_offloadable_tok_embd);
        }
    }
    dmds_t dmds_target_full = dmds_full;
    add_extra_memory(dmds_full, mparams);
    dmds_t dmds_extra_full = dmds_extra;

    const size_t nd = devs.size(); // number of devices
    const bool exl3_experts = std::any_of(moe_tensors.begin(), moe_tensors.end(),
        [](const llama_moe_tensor_info & t) { return ggml_type_is_exl3(t.type); });

    // dynamic VBR: measured dry-load KV bytes are PRICE-tier-priced (largest tier <= the floor)
    // but the runtime clamp holds the aggregate at a discrete tier MIX >= the literal floor —
    // capacity estimates must scale measured KV cost up by mix/price or they over-advertise
    // (e.g. floor 6: price t4 = 4.125 bpv vs an achievable mix of ~6.04)
    const double vbr_kv_scale = common_vbr_fit_kv_scale(
        vbr_costs.bits_pt_floor, vbr_costs.bits_pt_price, vbr_costs.types_coupled);
    if (vbr_costs.types_coupled) {
        // coupled-KV model (MLA family): dynamic VBR runs a static cap there, the dry-load
        // bytes are already the achievable cost — floor/price scaling would over-advertise
        LOG_INF("%s: VBR dynamic: coupled-KV model runs a static cap — pricing KV at dry-load bytes\n",
                __func__);
    } else {
        if (vbr_kv_scale > 1.0 + 1e-6) {
            LOG_INF("%s: VBR dynamic: floor mix costs %.4g bits/token vs %.4g at the pricing tier "
                    "— scaling KV capacity math by %.3f\n",
                    __func__, vbr_costs.bits_pt_floor, vbr_costs.bits_pt_price, vbr_kv_scale);
        }
    }

    const bool sm_tensor = mparams->split_mode == LLAMA_SPLIT_MODE_TENSOR; // nd == 1, a meta device wrapping the real GPUs

    auto log_stock_fit = [&] {
        if (moe_cache && moe_cache->mode != COMMON_MOE_CACHE_MODE_OFF &&
            !moe_tensors.empty() &&
            (!mparams->tensor_buft_overrides || !mparams->tensor_buft_overrides[0].pattern)) {
            LOG_INF("%s: MoE cache fit kept stock placement because the complete model already meets the fit targets\n", __func__);
        }
    };

    std::vector<int64_t> margins; // this function uses int64_t rather than size_t for memory sizes to more conveniently handle deficits
    margins.reserve(nd);
    int64_t margin_per_dev = margins_s[0];
    if (sm_tensor) {
        // Tensor fit uses a balanced-equivalent aggregate. Charge the largest
        // per-device margin on every shard; averaging unequal targets could
        // admit a placement that violates the tightest GPU's requested headroom.
        margin_per_dev = 0;
        for (size_t j = 0; j < ggml_backend_meta_dev_n_devs(devs[0]); j++) {
            margin_per_dev = std::max<int64_t>(margin_per_dev, margins_s[j]);
        }
        margins.push_back(margin_per_dev * ggml_backend_meta_dev_n_devs(devs[0]));
    } else if (nd == 0) {
        margins.push_back(margins_s[0]);
    } else {
        for (size_t id = 0; id < nd; id++) {
            margins.push_back(margins_s[id]);
        }
    }

    std::vector<std::string> dev_names;
    {
        dev_names.reserve(nd);
        size_t max_length = 0;
        for (const auto & dev : devs) {
            std::string name = ggml_backend_dev_name(dev);
            name += " (";
            name += ggml_backend_dev_description(dev);
            name += ")";
            dev_names.push_back(name);
            max_length = std::max(max_length, name.length());
        }
        for (std::string & dn : dev_names) {
            dn.insert(dn.end(), max_length - dn.length(), ' ');
        }
    }

    // Context bytes whose representation is selected by Turbo/VBR. This is intentionally not
    // `context - context_fixed`: an auxiliary index cache can scale with n_ctx while remaining
    // fixed-layout and outside the controller budget.
    auto sum_context_vbr_managed_bytes = [&](const dmds_t & dmds) {
        int64_t result = 0;
        if (nd == 0) {
            result += dmds.back().mb.context_vbr_managed;
        } else {
            for (size_t id = 0; id < nd; id++) {
                result += dmds[id].mb.context_vbr_managed;
            }
        }
        return result;
    };

    auto round_ctx_down = [](uint64_t n_ctx) {
        n_ctx -= n_ctx % 256;
        n_ctx = std::max<uint64_t>(n_ctx, 256);
        n_ctx = std::min<uint64_t>(n_ctx, std::numeric_limits<uint32_t>::max());
        return (uint32_t) n_ctx;
    };

    // The dynamic-VBR runtime controller's fit pass owns the "auto" KV VRAM budget. In
    // dynamic mode the KV is priced at the FLOOR tier throughout this function (swap in
    // common_fit_params) — the runtime cache starts at its configured entry and degrades toward the floor as
    // it fills, with mapped-physical bytes capped at the budget. The BUDGET handed to the
    // controller (env VBR_BUDGET_MIB) = explicit --vbr-vram, or the bytes the KV can take on
    // this box: its (floor-priced) projected footprint plus whatever would remain free above the
    // margin. That formula preserves the margin exactly: mapped - floor_cost <= free - margin.
    auto vbr_scale_est = [&](uint64_t est) {
        // beyond the trained context rope is invalid and compute growth unaccounted — cap
        // every VBR-derived advert (explicit -c bypasses the estimators for power users)
        est = std::min<uint64_t>(est, hp_nct);
        return round_ctx_down(est);
    };
    // Advert-honesty cap for dynamic auto mode: the floor capacity of the GROWTH-REACHABLE
    // budget (device total - model - compute - fixed context - margin). Deliberately NOT the
    // armed snapshot: kv_size bakes at construction, so a co-tenant present at startup must not
    // permanently shrink the context ceiling the runtime budget can later grow back into.
    // Returns 0 when no cap is needed (the full trained context is servable at the floor).
    //
    // The flash-attention f16 dequant scratch grows linearly with attended width at depth
    // (turbo/degraded tiers materialize K/V to f16). It lives OUTSIDE the KV budget — it is
    // paid from the fit MARGIN — so it is charged against the margin, not on top of it:
    // vbr_scratch_excess is the scratch demand beyond the summed margins, and only that excess
    // tightens the wall. Charging margin + scratch would double-count (on a typical 24GB
    // single-model box S(n_ctx_train) ~= the 1 GiB margin and the advert is unchanged —
    // matching measured full-context fills); the budget solves must not carry it at all.
    // Single home for the scratch-vs-margin comparison — the cap subtracts it, the warn in
    // vbr_dynamic_arm_budget fires when it is > 0 for the requested context.
    auto vbr_scratch_excess = [&](uint64_t n_tokens) -> int64_t {
        double margin_total = 0.0;
        for (size_t id = 0; id < nd; id++) {
            margin_total += (double) margins[id];
        }
        return (int64_t) std::max(0.0, vbr_costs.scratch_bytes_pt * (double) n_tokens - margin_total);
    };
    auto vbr_growth_reachable_ctx_cap = [&]() -> uint32_t {
        if (nd == 0 || hp_nct == 0) {
            return 0;
        }
        int64_t budget_gr = 0;
        int64_t ctx_kv    = 0; // price-tier KV cost of the full context (RS excluded)
        for (size_t id = 0; id < nd; id++) {
            const llama_device_memory_data & target = dmds_target_full[id];
            const llama_memory_breakdown_data extra_mb = dmds_extra_full.empty()
                ? llama_memory_breakdown_data{} : dmds_extra_full[id].mb;

            // The runtime VBR budget controls only the target KV. Reserve the complete extra
            // model/context/compute allocation first; its fixed-F16 KV cannot be spent by the
            // target controller or scaled by the target's floor-mix ratio.
            const int64_t context_fixed_layout =
                (int64_t) target.mb.context - (int64_t) target.mb.context_vbr_managed;
            budget_gr += std::max<int64_t>(0,
                target.total - (int64_t) target.mb.model - (int64_t) target.mb.compute
                    - context_fixed_layout - (int64_t) extra_mb.total() - margins[id]);
            ctx_kv += (int64_t) target.mb.context_vbr_managed;
        }
        ctx_kv = (int64_t) ((double) ctx_kv * vbr_kv_scale); // floor-mix cost, not price-tier
        budget_gr -= vbr_scratch_excess(hp_nct);
        if (ctx_kv <= 0 || budget_gr <= 0) {
            return 0;
        }
        const uint64_t cap_tokens = (uint64_t) budget_gr * hp_nct / (uint64_t) ctx_kv;
        if (cap_tokens >= hp_nct) {
            return 0;
        }
        return vbr_scale_est(cap_tokens);
    };
    // min-cap an auto-derived advert (never an explicit -c) + the honesty log
    auto vbr_cap_advert = [&]() {
        if (!cparams->vbr_dynamic || cparams->n_ctx == 0) {
            return;
        }
        const uint32_t cap = vbr_growth_reachable_ctx_cap();
        if (cap != 0 && cap < cparams->n_ctx) {
            LOG_INF("%s: VBR dynamic: advertised n_ctx capped %u -> %u = growth-reachable budget capacity at the quality floor\n",
                    __func__, cparams->n_ctx, cap);
            cparams->n_ctx = cap;
        }
    };
    // captured BEFORE any mutation: vbr_dynamic_arm_budget writes the resolved auto budget back
    // into cparams->vbr_vram_budget_bytes, so explicit-vs-auto checks must use this snapshot
    const uint64_t vbr_budget_explicit = cparams->vbr_vram_budget_bytes;
    // "the VBR/turbo cache family is in play": turbo-typed KV or any dynamic-VBR input. A plain
    // -ctk turbo3_tcq gets the same capacity estimation as --vbr-bits t3 — same cache, same math.
    const bool vbr_selected = ggml_is_turbo_kv_type(cparams->type_k) || ggml_is_turbo_kv_type(cparams->type_v) ||
                              cparams->vbr_dynamic || vbr_budget_explicit != 0 || cparams->vbr_min_bits > 0.0;
    auto vbr_dynamic_arm_budget = [&](const std::vector<int64_t> & projected_free_per_device,
                                      int64_t projected_free_host) {
        if (!cparams->vbr_dynamic) {
            return;
        }
        uint64_t budget = vbr_budget_explicit; // explicit --vbr-vram
        if (budget == 0) {
            // b algebraically reduces to free_measured - model - compute - margin: the context
            // term cancels against its copy inside projected_used. The n_ctx-INVARIANT part of
            // the context (recurrent state, sized by n_seq_max) must NOT ride that cancellation —
            // it is a real allocation the KV budget can never reuse, so charge it explicitly.
            // (It used to be charged by accident: the probe physically allocated RS, depressing
            // measured free. Once the probe honors no_alloc, only this subtraction charges it.)
            int64_t b = 0;
            if (nd == 0) {
                b = (int64_t) dmds_target_full.back().mb.context_vbr_managed
                    + projected_free_host - margins[0];
            } else {
                for (size_t id = 0; id < nd; id++) {
                    b += std::max<int64_t>(0,
                            (int64_t) dmds_target_full[id].mb.context_vbr_managed
                            + projected_free_per_device[id] - margins[id]);
                }
            }
            if (b <= 0) {
                LOG_WRN("%s: VBR dynamic: no VRAM headroom for an auto KV budget — the runtime falls "
                        "back to the floor-layout cost of the full context\n", __func__);
                return;
            }
            budget = (uint64_t) b;
        }
        // hand the resolved budget to the runtime through cparams (context not created yet),
        // plus the fit target as the runtime's growth headroom: startup arming and runtime
        // re-derivation then encode the SAME worst case, and raising -fitt hardens both
        cparams->vbr_vram_budget_bytes = budget;
        cparams->vbr_growth_headroom_bytes = (uint64_t) margin_per_dev;
        LOG_INF("%s: VBR dynamic: KV VRAM budget %" PRIu64 " MiB (%s) — decode-time degrade controller armed\n",
                __func__, std::max<uint64_t>(1, budget / MiB),
                vbr_budget_explicit != 0 ? "explicit" : "auto, from remaining memory");
        // the fit prices KV at the largest tier <= the floor; the runtime clamp lands on the
        // achievable tier MIX (vbr_kv_scale x the priced cost). Warn up front when the budget
        // cannot deliver the full context there (the runtime will also warn, at fill).
        const double floor_bpv = cparams->vbr_min_bits > 0.0 ? cparams->vbr_min_bits
            : llama_vbr_type_bits_per_value(llama_vbr_ladder(cparams->vbr_codec).default_floor);
        const int64_t ctx_priced = sum_context_vbr_managed_bytes(dmds_target_full);
        // fire for the tier-exact default floor too (scale 1): a budget below the floor-cost
        // full context is the only startup signal for the runtime's warn-once-exceed state
        if (ctx_priced > 0 && (double) budget < (double) ctx_priced * vbr_kv_scale) {
            LOG_WRN("%s: VBR dynamic: the KV budget (%" PRIu64 " MiB) is below the full-context cost "
                    "at the %.4g bits/value floor (~%.0f MiB) — the deepest fills will hit the floor "
                    "clamp early\n", __func__, budget / MiB,
                    floor_bpv, (double) ctx_priced * vbr_kv_scale / (double) MiB);
        }
        // An explicit -c bypasses every advert estimator, so the only startup honesty signal
        // for an overcommitted context is this warn: the f16 dequant scratch is paid from the
        // fit margin, and when the full-context scratch outgrows it (shared vbr_scratch_excess,
        // same margin basis as the growth-reachable cap) the deepest fills can stop short of -c
        // — recoverably (per-request context-exceeded), not with an abort.
        if (cparams->n_ctx != 0) {
            const int64_t excess = vbr_scratch_excess(cparams->n_ctx);
            if (excess > 0) {
                LOG_WRN("%s: VBR dynamic: the f16 dequant scratch outgrows the fit margin by "
                        "~%" PRId64 " MiB at -c %u — the deepest fills may stop short of the full "
                        "context (recoverably)\n", __func__, excess / MiB, cparams->n_ctx);
            }
        }
    };

    auto vbr_estimate_ctx_from_total_budget = [&](uint64_t budget_bytes, const dmds_t & dmds_full) {
        if (!vbr_selected || cparams->n_ctx != 0 || hp_nct == 0 || budget_bytes == 0) {
            return uint32_t(0);
        }
        // in dynamic mode the KV is priced at the PRICE tier for the whole fit (see
        // common_fit_params); scale to the achievable floor-mix cost so these byte->token
        // estimates are true floor capacities, capped at the trained context (beyond it rope
        // is invalid and compute growth unaccounted)
        const int64_t ctx_full = (int64_t) ((double) sum_context_vbr_managed_bytes(dmds_full) * vbr_kv_scale);
        if (ctx_full <= 0) {
            return uint32_t(0);
        }

        const uint32_t n_ctx_probe = std::min<uint32_t>(hp_nct, std::max<uint32_t>(256, std::min<uint32_t>(n_ctx_min, hp_nct)));
        if (n_ctx_probe >= hp_nct) {
            return vbr_scale_est((uint64_t) budget_bytes * hp_nct / (uint64_t) ctx_full);
        }

        cparams->n_ctx = n_ctx_probe;
        const dmds_t dmds_probe = common_get_device_memory_data_impl(path_model, mparams, cparams, devs, hp_ngl, hp_nct, hp_nex, log_level);
        cparams->n_ctx = 0;

        const int64_t ctx_probe = (int64_t) ((double) sum_context_vbr_managed_bytes(dmds_probe) * vbr_kv_scale);
        if (ctx_probe <= 0 || ctx_full <= ctx_probe) {
            return vbr_scale_est((uint64_t) budget_bytes * hp_nct / (uint64_t) ctx_full);
        }

        uint64_t n_ctx_est = n_ctx_probe;
        if (budget_bytes > (uint64_t) ctx_probe) {
            n_ctx_est += (budget_bytes - (uint64_t) ctx_probe) * (hp_nct - n_ctx_probe) / (uint64_t) (ctx_full - ctx_probe);
        } else {
            n_ctx_est = (uint64_t) budget_bytes * n_ctx_probe / (uint64_t) ctx_probe;
        }

        return vbr_scale_est(n_ctx_est);
    };

    auto vbr_estimate_ctx_from_remaining = [&](const dmds_t & dmds_target, const std::vector<int64_t> & projected_free_per_device, int64_t projected_free_host) {
        if (!vbr_selected || cparams->n_ctx != 0 || vbr_budget_explicit != 0 || hp_nct == 0) {
            return uint32_t(0);
        }
        // dynamic mode with an auto budget: keep the model default UNLESS even the
        // growth-reachable budget cannot serve it at the quality floor — advertising cells the
        // box can never hold at the floor tier ends in the warn-once-then-exceed state at depth
        if (cparams->vbr_dynamic) {
            return vbr_growth_reachable_ctx_cap();
        }

        const uint32_t n_ctx_probe = std::min<uint32_t>(hp_nct, std::max<uint32_t>(256, std::min<uint32_t>(n_ctx_min, hp_nct)));
        if (n_ctx_probe >= hp_nct) {
            return uint32_t(0);
        }

        cparams->n_ctx = n_ctx_probe;
        const dmds_t dmds_probe = common_get_device_memory_data_impl(path_model, mparams, cparams, devs, hp_ngl, hp_nct, hp_nex, log_level);
        cparams->n_ctx = 0;

        uint64_t n_ctx_est = std::numeric_limits<uint64_t>::max();
        auto update_estimate = [&](int64_t ctx_full, int64_t ctx_probe, int64_t projected_free, int64_t margin) {
            if (ctx_full <= 0) {
                return;
            }
            const int64_t ctx_budget = ctx_full + projected_free - margin;
            if (ctx_budget <= ctx_full || ctx_budget <= 0) {
                return;
            }

            uint64_t local_est = hp_nct;
            if (ctx_probe > 0 && ctx_full > ctx_probe) {
                local_est = n_ctx_probe + (uint64_t) (ctx_budget - ctx_probe) * (hp_nct - n_ctx_probe) / (uint64_t) (ctx_full - ctx_probe);
            } else {
                local_est = (uint64_t) ctx_budget * hp_nct / (uint64_t) ctx_full;
            }
            n_ctx_est = std::min(n_ctx_est, local_est);
        };

        if (nd == 0) {
            update_estimate(dmds_target.back().mb.context, dmds_probe.back().mb.context, projected_free_host, margins[0]);
        } else {
            for (size_t id = 0; id < nd; id++) {
                update_estimate(dmds_target[id].mb.context, dmds_probe[id].mb.context, projected_free_per_device[id], margins[id]);
            }
        }

        if (n_ctx_est == std::numeric_limits<uint64_t>::max() || n_ctx_est <= hp_nct) {
            return uint32_t(0);
        }

        // vbr_scale_est caps at n_ctx_train: an uncapped estimate here advertised megatoken
        // contexts on small models (RoPE-invalid + compute-buffer OOM at warmup)
        return vbr_scale_est(n_ctx_est);
    };

    auto vbr_select_ctx = [&](const std::vector<int64_t> & projected_free_per_device, int64_t projected_free_host) {
        // the controller budget is independent of context selection — arm it even when -c is
        // explicit (the estimators below no-op on n_ctx != 0) or the estimate comes up empty
        vbr_dynamic_arm_budget(projected_free_per_device, projected_free_host);

        uint32_t vbr_n_ctx = 0;
        if (vbr_budget_explicit != 0) {
            vbr_n_ctx = vbr_estimate_ctx_from_total_budget(vbr_budget_explicit, dmds_target_full);
        } else {
            vbr_n_ctx = vbr_estimate_ctx_from_remaining(dmds_target_full, projected_free_per_device, projected_free_host);
        }
        if (vbr_n_ctx == 0) {
            return false;
        }

        cparams->n_ctx = vbr_n_ctx;
        if (cparams->vbr_dynamic) {
            LOG_INF("%s: VBR dynamic: advertised n_ctx = %" PRIu32 " = KV budget capacity at the %.4g bits/value floor (%s budget)\n",
                __func__, cparams->n_ctx,
                cparams->vbr_min_bits > 0.0 ? cparams->vbr_min_bits
                    : llama_vbr_type_bits_per_value(llama_vbr_ladder(cparams->vbr_codec).default_floor),
                vbr_budget_explicit != 0 ? "explicit" : "auto");
        } else {
            LOG_TRC("%s: VBR selected n_ctx = %" PRIu32 " from %s\n",
                __func__, cparams->n_ctx, vbr_budget_explicit != 0 ? "explicit KV VRAM budget" : "remaining memory budget");
        }
        return true;
    };

    int64_t sum_free            = 0;
    int64_t sum_projected_free  = 0;
    int64_t sum_projected_used  = 0;
    int64_t sum_projected_model = 0;
    std::vector<int64_t> projected_free_per_device;
    projected_free_per_device.reserve(nd);

    if (nd == 0) {
        sum_projected_used = dmds_full.back().mb.total();
        sum_free           = dmds_full.back().total;
        sum_projected_free = sum_free - sum_projected_used;
        LOG_TRC("%s: projected to use %" PRId64 " MiB of host memory vs. %" PRId64 " MiB of total host memory\n",
            __func__, sum_projected_used/MiB, sum_free/MiB);
        if (sum_projected_free >= margins[0]) {
            if (vbr_select_ctx(projected_free_per_device, sum_projected_free)) {
                return;
            }
            LOG_TRC("%s: will leave %" PRId64 " >= %" PRId64 " MiB of system memory, no changes needed\n",
                __func__, sum_projected_free/MiB, margins[0]/MiB);
            return;
        }
    } else {
        if (nd > 1) {
            LOG_TRC("%s: projected memory use with initial parameters [MiB]:\n", __func__);
        }
        for (size_t id = 0; id < nd; id++) {
            const llama_device_memory_data & dmd = dmds_full[id];

            const int64_t projected_used = dmd.mb.total();
            const int64_t projected_free = dmd.free - projected_used;
            projected_free_per_device.push_back(projected_free);

            sum_free            += dmd.free;
            sum_projected_used  += projected_used;
            sum_projected_free  += projected_free;
            sum_projected_model += dmd.mb.model;

            if (nd > 1) {
                LOG_TRC("%s:   - %s: %6" PRId64 " total, %6" PRId64 " used, %6" PRId64 " free vs. target of %6" PRId64 "\n",
                    __func__, dev_names[id].c_str(), dmd.total/MiB, projected_used/MiB, projected_free/MiB, margins[id]/MiB);
            }
        }
        assert(sum_free >= 0 && sum_projected_used >= 0);
        LOG_TRC("%s: projected to use %" PRId64 " MiB of device memory vs. %" PRId64 " MiB of free device memory\n",
            __func__, sum_projected_used/MiB, sum_free/MiB);
        if (nd == 1) {
            if (projected_free_per_device[0] >= margins[0]) {
                if (vbr_select_ctx(projected_free_per_device, 0)) {
                    return;
                }
                LOG_TRC("%s: will leave %" PRId64 " >= %" PRId64 " MiB of free device memory, no changes needed\n",
                    __func__, projected_free_per_device[0]/MiB, margins[0]/MiB);
                log_stock_fit();
                return;
            }
        } else {
            bool changes_needed = false;
            for (size_t id = 0; id < nd; id++) {
                if (projected_free_per_device[id] < margins[id]) {
                    changes_needed = true;
                    break;
                }
            }
            if (!changes_needed) {
                if (vbr_select_ctx(projected_free_per_device, 0)) {
                    return;
                }
                LOG_TRC("%s: targets for free memory can be met on all devices, no changes needed\n", __func__);
                log_stock_fit();
                return;
            }
        }
    }

    // step 2: try reducing memory use by reducing the context size

    // the controller budget is context-independent (b reduces to free - model - compute -
    // margin), but it was only armed on the margins-met paths above — every step-2/3/4 exit
    // (context shrink, explicit -c margin miss, layer redistribution) left the runtime on the
    // conservative floor-cost fallback. Arm it here, once, for all of them. Host-only (nd == 0)
    // is skipped: dynamic VBR needs a VMM-capable device and the controller is inert without one.
    if (nd >= 1) {
        vbr_dynamic_arm_budget(projected_free_per_device, 0);
    }

    bool fits_in_vram = true;
    {
        int64_t global_surplus = sum_projected_free;
        if (nd == 0) {
            global_surplus -= margins[0];
        } else {
            for (size_t id = 0; id < nd; id++) {
                global_surplus -= margins[id];
            }
        }
        if (global_surplus < 0) {
            fits_in_vram = false;
            if (nd <= 1) {
                LOG_TRC("%s: cannot meet free memory target of %" PRId64 " MiB, need to reduce device memory by %" PRId64 " MiB\n",
                    __func__, margins[0]/MiB, -global_surplus/MiB);
            } else {
                LOG_TRC(
                    "%s: cannot meet free memory targets on all devices, need to use %" PRId64 " MiB less in total\n",
                    __func__, -global_surplus/MiB);
            }
            if (n_ctx_auto) {
                if (n_ctx_max > n_ctx_min_total) {
                    int64_t sum_used_target = sum_free;
                    if (nd == 0) {
                        sum_used_target -= margins[0];
                    } else {
                        for (size_t id = 0; id < nd; id++) {
                            sum_used_target -= margins[id];
                        }
                    }
                    if (nd > 1) {
                        // for multiple devices we need to be more conservative in terms of how much context we think can fit:
                        //   - for dense models only whole layers can be assigned to devices
                        //   - for MoE models only whole tensors can be assigned to devices, which we estimate to be <= 1/3 of a layer
                        //   - on average we expect a waste of 0.5 layers/tensors per device
                        //   - use slightly more than the expected average for nd devices to be safe
                        const int64_t model_per_layer = sum_projected_model / std::min(uint32_t(mparams->n_gpu_layers), hp_ngl);
                        sum_used_target -= (nd + 1) * model_per_layer / (hp_nex == 0 ? 2 : 6);
                    }

                    int64_t sum_projected_used_min_ctx = 0;
                    cparams->n_ctx = n_ctx_min_total;
                    dmds_t dmds_min_ctx = common_get_device_memory_data_impl(path_model, mparams, cparams, devs, hp_ngl, hp_nct, hp_nex, log_level);
                    add_extra_memory(dmds_min_ctx, mparams);
                    if (nd == 0) {
                        sum_projected_used_min_ctx = dmds_min_ctx.back().mb.total();
                    } else {
                        for (size_t id = 0; id < nd; id++) {
                            sum_projected_used_min_ctx += dmds_min_ctx[id].mb.total();
                        }
                    }
                    if (sum_used_target > sum_projected_used_min_ctx) {
                        fits_in_vram = true;
                        // linear interpolation between minimum and maximum context size:
                        cparams->n_ctx += (n_ctx_max - n_ctx_min_total) * (sum_used_target - sum_projected_used_min_ctx)
                            / (sum_projected_used - sum_projected_used_min_ctx);
                        // round down context for CUDA backend, keep it divisible by the number of streams:
                        const uint32_t align = 256 * n_streams;
                        cparams->n_ctx = std::max(cparams->n_ctx - cparams->n_ctx % align, n_ctx_min_total);

                        const int64_t bytes_per_ctx = (sum_projected_used - sum_projected_used_min_ctx) / (n_ctx_max - n_ctx_min_total);
                        const int64_t memory_reduction = (n_ctx_max - cparams->n_ctx) * bytes_per_ctx;
                        LOG_TRC("%s: context size reduced from %" PRIu32 " to %" PRIu32 " -> need %" PRId64 " MiB less memory in total\n",
                            __func__, n_ctx_max, cparams->n_ctx, memory_reduction/MiB);
                        vbr_cap_advert(); // shrunk advert must still be floor-servable
                        if (nd <= 1) {
                            LOG_TRC("%s: entire model can be fit by reducing context\n", __func__);
                            return;
                        }
                        LOG_TRC("%s: entire model should be fit across devices by reducing context\n", __func__);
                    } else {
                        const int64_t memory_reduction = sum_projected_used - sum_projected_used_min_ctx;
                        LOG_TRC("%s: context size reduced from %" PRIu32 " to %" PRIu32 " -> need %" PRId64 " MiB less memory in total\n",
                            __func__, n_ctx_max, cparams->n_ctx, memory_reduction/MiB);
                        vbr_cap_advert();
                    }
                } else {
                    if (n_ctx_min == UINT32_MAX) {
                        LOG_TRC("%s: user has requested full context size of %" PRIu32 " -> no change\n", __func__, n_ctx_max);
                    } else {
                        LOG_TRC("%s: default model context size is %" PRIu32 " which is <= the min. context size of %" PRIu32 " -> no change\n",
                            __func__, n_ctx_max, n_ctx_min_total);
                    }
                }
            } else {
                LOG_TRC("%s: context size set by user to %" PRIu32 " -> no change\n", __func__, cparams->n_ctx);
            }
        }
    }
    if (nd == 0) {
        throw common_params_fit_exception("was unable to fit model into system memory by reducing context, abort");
    }

    // step 2.5: before offloading MoE experts or transformer layers, try offloading untied
    // token_embd.weight to CPU. Row lookups on host add negligible decode latency while freeing
    // 1-2 GiB on large-vocab models; if a deficit still remains, keep it offloaded into step 3
    // so fewer layers or MoE experts are evicted.
    static const char * const tok_embd_override_pattern = "^token_embd\\.weight$";
    bool tok_embd_offloaded = false;
    if (!fits_in_vram && has_offloadable_tok_embd && tensor_buft_overrides &&
            mparams->n_gpu_layers == default_mparams.n_gpu_layers &&
            (!mparams->tensor_buft_overrides ||
             (!mparams->tensor_buft_overrides[0].pattern && !mparams->tensor_buft_overrides[0].buft))) {
        llama_model_tensor_buft_override embd_overrides[] = {
            { tok_embd_override_pattern, ggml_backend_cpu_buffer_type() },
            { nullptr, nullptr },
        };
        llama_model_params embd_mparams = *mparams;
        embd_mparams.tensor_buft_overrides = embd_overrides;

        std::vector<ggml_backend_dev_t> embd_devs;
        uint32_t embd_ngl = 0, embd_nct = 0, embd_nex = 0;
        dmds_t dmds_embd_target = common_get_device_memory_data_impl(
            path_model, &embd_mparams, cparams, embd_devs, embd_ngl, embd_nct, embd_nex, log_level);
        if (common_fit_same_devices(embd_devs, devs) && dmds_embd_target.size() == nd + 1) {
            dmds_t dmds_embd = dmds_embd_target;
            add_extra_memory(dmds_embd, &embd_mparams);
            const dmds_t dmds_embd_extra = dmds_extra;

            int64_t sum_embd_used  = 0;
            int64_t sum_embd_free  = 0;
            int64_t sum_embd_model = 0;
            std::vector<int64_t> embd_proj_free;
            embd_proj_free.reserve(nd);
            bool embd_all_fit = true;
            for (size_t id = 0; id < nd; id++) {
                const int64_t used  = (int64_t) dmds_embd[id].mb.total();
                const int64_t pfree = dmds_embd[id].free - used;
                embd_proj_free.push_back(pfree);
                sum_embd_used  += used;
                sum_embd_free  += dmds_embd[id].free;
                sum_embd_model += dmds_embd[id].mb.model;
                if (pfree < margins[id]) {
                    embd_all_fit = false;
                }
            }

            if (sum_embd_model < sum_projected_model) {
                tok_embd_offloaded = true;
                LOG_INF("%s: offloaded untied token_embd.weight to CPU (saved %" PRId64 " MiB VRAM)\n",
                    __func__, (sum_projected_model - sum_embd_model) / MiB);

                int64_t sum_used_target = sum_embd_free;
                for (size_t id = 0; id < nd; id++) {
                    sum_used_target -= margins[id];
                }
                if (nd > 1) {
                    const int64_t model_per_layer = sum_embd_model / std::min(uint32_t(mparams->n_gpu_layers), hp_ngl);
                    sum_used_target -= (nd + 1) * model_per_layer / (hp_nex == 0 ? 2 : 6);
                }

                if (embd_all_fit || (nd > 1 && sum_used_target > sum_embd_used)) {
                    bool n_ctx_grew = false;
                    if (n_ctx_auto && n_ctx_max > cparams->n_ctx) {
                        const uint32_t n_ctx_low = cparams->n_ctx;
                        cparams->n_ctx = n_ctx_max;
                        dmds_t dmds_embd_max_target = common_get_device_memory_data_impl(
                            path_model, &embd_mparams, cparams, embd_devs, embd_ngl, embd_nct, embd_nex, log_level);
                        dmds_t dmds_embd_max = dmds_embd_max_target;
                        add_extra_memory(dmds_embd_max, &embd_mparams);
                        const dmds_t dmds_embd_max_extra = dmds_extra;

                        dmds_target_full = dmds_embd_max_target;
                        dmds_extra_full  = dmds_embd_max_extra;

                        int64_t sum_embd_max_used = 0;
                        std::vector<int64_t> embd_max_proj_free;
                        embd_max_proj_free.reserve(nd);
                        bool embd_max_all_fit = true;
                        for (size_t id = 0; id < nd; id++) {
                            const int64_t used  = (int64_t) dmds_embd_max[id].mb.total();
                            const int64_t pfree = dmds_embd_max[id].free - used;
                            embd_max_proj_free.push_back(pfree);
                            sum_embd_max_used += used;
                            if (pfree < margins[id]) {
                                embd_max_all_fit = false;
                            }
                        }

                        if (embd_max_all_fit) {
                            vbr_dynamic_arm_budget(embd_max_proj_free, 0);
                            vbr_cap_advert();
                            tensor_buft_overrides[0] = embd_overrides[0];
                            tensor_buft_overrides[1] = { nullptr, nullptr };
                            mparams->tensor_buft_overrides = tensor_buft_overrides;
                            LOG_TRC("%s: entire model fits at full context after offloading token_embd.weight to CPU\n", __func__);
                            return;
                        }

                        if (sum_used_target > sum_embd_used && sum_embd_max_used > sum_embd_used) {
                            cparams->n_ctx = n_ctx_low + (n_ctx_max - n_ctx_low) * (sum_used_target - sum_embd_used)
                                / (sum_embd_max_used - sum_embd_used);
                            const uint32_t align = 256 * n_streams;
                            cparams->n_ctx = std::max(cparams->n_ctx - cparams->n_ctx % align, n_ctx_low);
                            n_ctx_grew = cparams->n_ctx > n_ctx_low;
                        } else {
                            cparams->n_ctx = n_ctx_low;
                        }
                        vbr_cap_advert();
                        // Arm the auto VBR KV budget from the low-context measurement so a huge
                        // compute buffer at n_ctx_max (e.g. 1M tokens) does not zero out headroom.
                        dmds_target_full = dmds_embd_target;
                        dmds_extra_full  = dmds_embd_extra;
                        vbr_dynamic_arm_budget(embd_proj_free, 0);
                    } else {
                        dmds_target_full = dmds_embd_target;
                        dmds_extra_full  = dmds_embd_extra;
                        vbr_dynamic_arm_budget(embd_proj_free, 0);
                    }

                    if (nd <= 1 || (embd_all_fit && !n_ctx_grew)) {
                        tensor_buft_overrides[0] = embd_overrides[0];
                        tensor_buft_overrides[1] = { nullptr, nullptr };
                        mparams->tensor_buft_overrides = tensor_buft_overrides;
                        LOG_TRC("%s: entire model fits in device memory after offloading token_embd.weight to CPU\n", __func__);
                        return;
                    }
                }
            }
        }
    }

    if (sm_tensor) {
        // Dense layers remain tensor-sharded; only routed experts move to host
        // memory. This does not redistribute layers or alter the user's split.
        // Keep explicit placements and soft mode's minimal-eviction policy intact.
        if (moe_cache && (moe_cache->mode == COMMON_MOE_CACHE_MODE_AUTO ||
                          moe_cache->mode == COMMON_MOE_CACHE_MODE_ON) &&
                !moe_tensors.empty() && tensor_buft_overrides &&
                mparams->n_gpu_layers == default_mparams.n_gpu_layers &&
                (!mparams->tensor_buft_overrides ||
                 (!mparams->tensor_buft_overrides[0].pattern && !mparams->tensor_buft_overrides[0].buft))) {
            llama_model_tensor_buft_override overrides[3] = {
                {nullptr, nullptr},
                {nullptr, nullptr},
                {nullptr, nullptr},
            };
            size_t n_sm_overrides = 0;
            if (tok_embd_offloaded) {
                overrides[n_sm_overrides++] = {tok_embd_override_pattern, ggml_backend_cpu_buffer_type()};
            }
            overrides[n_sm_overrides++] = {common_moe_cache_tensor_override_pattern(), ggml_backend_cpu_buffer_type()};
            overrides[n_sm_overrides]   = {nullptr, nullptr};
            llama_model_params candidate = *mparams;
            candidate.tensor_buft_overrides = overrides;
            candidate.use_extra_bufts = false;
            std::vector<ggml_backend_dev_t> candidate_devs;
            uint32_t candidate_ngl = 0, candidate_nct = 0, candidate_nex = 0;
            dmds_t candidate_memory = common_get_device_memory_data_impl(
                    path_model, &candidate, cparams, candidate_devs,
                    candidate_ngl, candidate_nct, candidate_nex, log_level);
            bool candidate_valid = common_fit_same_devices(candidate_devs, devs) &&
                    candidate_memory.size() == nd + 1;
            if (candidate_valid) {
                // Shared/borrowed drafts follow this candidate's CPU-expert
                // placement. Include them before accepting the target or sizing
                // cache pools, just as in the ordinary layer-split fit path.
                add_extra_memory(candidate_memory, &candidate);
                for (size_t id = 0; id < nd; ++id) {
                    if (candidate_memory[id].mb.total() > INT64_MAX ||
                            candidate_memory[id].free - (int64_t)candidate_memory[id].mb.total() < margins[id]) {
                        candidate_valid = false;
                        break;
                    }
                }
            }
            if (candidate_valid) {
                const auto cache_fit = common_moe_cache_evaluate_fit(
                        moe_cache, moe_tensors, candidate_devs, candidate_memory, margins);
                std::copy(std::begin(overrides), std::end(overrides), tensor_buft_overrides);
                mparams->tensor_buft_overrides = tensor_buft_overrides;
                mparams->use_extra_bufts = false;
                moe_cache->fit_selected = cache_fit.feasible;
                if (cache_fit.feasible) {
                    moe_cache->fit_cache_bytes = cache_fit.cache_bytes;
                    moe_cache->fit_expert_bytes = cache_fit.expert_bytes;
                    LOG_INF("%s: MoE cache fit selected tensor-sharded dense weights with CPU experts; %zu MiB projected cache capacity\n",
                            __func__, cache_fit.cache_bytes / MiB);
                } else {
                    // A cache-ineligible expert is still executable on the CPU.
                    // Do not fall back to the known oversized all-GPU allocation.
                    LOG_WRN("%s: tensor-sharded dense weights fit with CPU experts, but a complete MoE cache layout is unavailable (%s); uncached experts stay on CPU\n",
                            __func__, cache_fit.reason.c_str());
                }
                // Expert banks stay mapped behind the provider's RAM tier: every device of the meta device
                // routes its own range of each bank. Without the route, cache misses run on the CPU.
                // Expert fanout would claim the cache pools the route needs, so the route replaces it.
                if (common_fit_env_on("GGML_CUDA_MOE_ROUTE") && common_fit_env_on("GGML_CUDA_MOE_ROUTE_META") && !mparams->no_host &&
                        mparams->load_mode == LLAMA_LOAD_MODE_AUTO && cparams->moe_cache_expert_parallel <= 0 &&
                        ggml_moe_cache.route_mapped_default && ggml_moe_cache.route_mapped_default(1)) {
                    cparams->moe_cache_expert_parallel = 0;
                    moe_cache->expert_parallel = 0;
                    LOG_INF("%s: the experts stay mapped; each device routes its range of every bank through the RAM tier\n", __func__);
                } else {
                    LOG_WRN("%s: -sm tensor with offloaded experts serves cache misses on the CPU%s; omit -sm (or use -sm layer) for the MoE cache route\n",
                            __func__, exl3_experts ? ", which is very slow for EXL3" : "");
                }
                return;
            }
        }
        // Without a validated CPU-expert candidate, there is no automatic layer
        // redistribution to fall back on; tensor_split still belongs to the user.
        throw common_params_fit_exception("model does not fit at the minimum context size and layer "
            "redistribution is not available under SPLIT_MODE_TENSOR, abort");
    }
    if (mparams->n_gpu_layers != default_mparams.n_gpu_layers) {
        throw common_params_fit_exception("n_gpu_layers already set by user to " + std::to_string(mparams->n_gpu_layers) + ", abort");
    }
    if (nd > 1) {
        if (!tensor_split) {
            throw common_params_fit_exception("did not provide a buffer to write the tensor_split to, abort");
        }
        if (mparams->tensor_split) {
            for (size_t id = 0; id < nd; id++) {
                if (mparams->tensor_split[id] != 0.0f) {
                    throw common_params_fit_exception("model_params::tensor_split already set by user, abort");
                }
            }
        }
        if (mparams->split_mode == LLAMA_SPLIT_MODE_ROW) {
            throw common_params_fit_exception("changing weight allocation for LLAMA_SPLIT_MODE_ROW not implemented, abort");
        }
    }
    if (!tensor_buft_overrides) {
        throw common_params_fit_exception("did not provide buffer to set tensor_buft_overrides, abort");
    }
    if (mparams->tensor_buft_overrides && (mparams->tensor_buft_overrides->pattern || mparams->tensor_buft_overrides->buft)) {
        throw common_params_fit_exception("model_params::tensor_buft_overrides already set by user, abort");
    }

    // step 3: iteratively fill the back to front with "dense" layers
    //   - for a dense model simply fill full layers, giving each device a contiguous slice of the model
    //   - for a MoE model, same as dense model but with all MoE tensors in system memory

    // utility function that returns a static C string matching the tensors for a specific layer index and layer fraction:
    auto get_overflow_pattern = [&](const size_t il, const common_layer_fraction_t lf) -> const char * {
        constexpr size_t n_strings = 1000;
        if (il >= n_strings) {
            throw std::runtime_error("at most " + std::to_string(n_strings) + " model layers are supported");
        }
        switch (lf) {
            case LAYER_FRACTION_ATTN: {
                static std::array<std::string, n_strings> patterns;
                if (patterns[il].empty()) {
                    patterns[il] = "blk\\." + std::to_string(il) + "\\.ffn_(gate|up|gate_up|down).*";
                }
                return patterns[il].c_str();
            }
            case LAYER_FRACTION_UP: {
                static std::array<std::string, n_strings> patterns;
                if (patterns[il].empty()) {
                    patterns[il] = "blk\\." + std::to_string(il) + "\\.ffn_(gate|gate_up|down).*";
                }
                return patterns[il].c_str();
            }
            case LAYER_FRACTION_GATE: {
                static std::array<std::string, n_strings> patterns;
                if (patterns[il].empty()) {
                    patterns[il] = "blk\\." + std::to_string(il) + "\\.ffn_down.*";
                }
                return patterns[il].c_str();
            }
            case LAYER_FRACTION_MOE: {
                static std::array<std::string, n_strings> patterns;
                if (patterns[il].empty()) {
                    patterns[il] = "blk\\." + std::to_string(il) + "\\.ffn_(up|down|gate_up|gate)_(ch|)exps";
                }
                return patterns[il].c_str();
            }
            default:
                GGML_ABORT("fatal error");
        }
    };

    struct ngl_t {
        uint32_t n_layer = 0; // number of total layers
        uint32_t n_part  = 0; // number of partial layers, <= n_layer

        // for the first partial layer varying parts can overflow, all further layers use LAYER_FRACTION_MOE:
        common_layer_fraction_t overflow_type = LAYER_FRACTION_MOE;

        uint32_t n_full() const {
            assert(n_layer >= n_part);
            return n_layer - n_part;
        }
    };

    const size_t ntbo = llama_max_tensor_buft_overrides();

    // utility function to set n_gpu_layers and tensor_split
    auto set_ngl_tensor_split_tbo = [&](
            const std::vector<ngl_t> & ngl_per_device,
            const std::vector<ggml_backend_buffer_type_t> & overflow_bufts,
            llama_model_params & mparams) {
        mparams.n_gpu_layers = 0;
        for (size_t id = 0; id < nd; id++) {
            mparams.n_gpu_layers += ngl_per_device[id].n_layer;
            if (nd > 1) {
                tensor_split[id] = ngl_per_device[id].n_layer;
            }
        }
        assert(uint32_t(mparams.n_gpu_layers) <= hp_ngl + 1);
        uint32_t il0 = hp_ngl + 1 - mparams.n_gpu_layers; // start index for tensor buft overrides

        mparams.tensor_split = tensor_split;

        size_t itbo = 0;
        if (tok_embd_offloaded) {
            if (itbo + 1 >= ntbo) {
                tensor_buft_overrides[itbo].pattern = nullptr;
                tensor_buft_overrides[itbo].buft    = nullptr;
                mparams.tensor_buft_overrides = tensor_buft_overrides;
                throw common_params_fit_exception("llama_max_tensor_buft_overrides() == "
                    + std::to_string(ntbo) + " is insufficient for model");
            }
            tensor_buft_overrides[itbo].pattern = tok_embd_override_pattern;
            tensor_buft_overrides[itbo].buft    = ggml_backend_cpu_buffer_type();
            itbo++;
        }
        for (size_t id = 0; id < nd; id++) {
            il0 += ngl_per_device[id].n_full();
            for (uint32_t il = il0; il < il0 + ngl_per_device[id].n_part; il++) {
                if (itbo + 1 >= ntbo) {
                    tensor_buft_overrides[itbo].pattern = nullptr;
                    tensor_buft_overrides[itbo].buft    = nullptr;
                    itbo++;
                    mparams.tensor_buft_overrides = tensor_buft_overrides;
                    throw common_params_fit_exception("llama_max_tensor_buft_overrides() == "
                        + std::to_string(ntbo) + " is insufficient for model");
                }
                tensor_buft_overrides[itbo].pattern = get_overflow_pattern(il, il == il0 ? ngl_per_device[id].overflow_type : LAYER_FRACTION_MOE);
                tensor_buft_overrides[itbo].buft = il == il0 ? overflow_bufts[id] : ggml_backend_cpu_buffer_type();
                itbo++;
            }
            il0 += ngl_per_device[id].n_part;
        }
        tensor_buft_overrides[itbo].pattern = nullptr;
        tensor_buft_overrides[itbo].buft    = nullptr;
        itbo++;
        mparams.tensor_buft_overrides = tensor_buft_overrides;
    };

    // utility function that returns the memory use per device for given numbers of layers per device
    auto get_memory_for_layers = [&](
            const char * func_name,
            const std::vector<ngl_t> & ngl_per_device,
            const std::vector<ggml_backend_buffer_type_t> & overflow_bufts) -> std::vector<int64_t> {
        llama_model_params mparams_copy = *mparams;
        set_ngl_tensor_split_tbo(ngl_per_device, overflow_bufts, mparams_copy);

        dmds_t dmd_nl = common_get_device_memory_data_impl(
            path_model, &mparams_copy, cparams, devs, hp_ngl, hp_nct, hp_nex, log_level);
        add_extra_memory(dmd_nl, &mparams_copy);

        LOG_TRC("%s: memory for test allocation by device:\n", func_name);
        for (size_t id = 0; id < nd; id++) {
            const ngl_t & n = ngl_per_device[id];
            LOG_TRC(
                "%s: id=%zu, n_layer=%2" PRIu32 ", n_part=%2" PRIu32 ", overflow_type=%d, mem=%6" PRId64 " MiB\n",
                func_name, id, n.n_layer, n.n_part, int(n.overflow_type), dmd_nl[id].mb.total()/MiB);
        }

        std::vector<int64_t> ret;
        ret.reserve(nd);
        for (size_t id = 0; id < nd; id++) {
            ret.push_back(dmd_nl[id].mb.total());
        }
        return ret;
    };

    auto set_cache_layer_split = [&](const std::vector<uint32_t> & layers,
            llama_model_params & candidate, float * split,
            llama_model_tensor_buft_override * overrides) {
        GGML_ASSERT(layers.size() == nd);
        std::fill(split, split + llama_max_devices(), 0.0f);
        candidate.n_gpu_layers = 0;
        for (size_t id = 0; id < nd; id++) {
            if ((uint64_t)candidate.n_gpu_layers + layers[id] > INT32_MAX) {
                throw std::runtime_error("cache candidate layer count overflowed");
            }
            candidate.n_gpu_layers += layers[id];
            if (nd > 1) {
                split[id] = layers[id];
            }
        }
        candidate.tensor_split = split;
        size_t n_cache_tbo = 0;
        if (tok_embd_offloaded) {
            overrides[n_cache_tbo++] = {tok_embd_override_pattern, ggml_backend_cpu_buffer_type()};
        }
        overrides[n_cache_tbo++] = {common_moe_cache_tensor_override_pattern(), ggml_backend_cpu_buffer_type()};
        overrides[n_cache_tbo]   = {nullptr, nullptr};
        candidate.tensor_buft_overrides = overrides;
        candidate.use_extra_bufts = false;
    };

    auto get_cache_candidate_memory = [&](const std::vector<uint32_t> & layers,
            dmds_t & candidate_memory) {
        std::vector<float> candidate_split(llama_max_devices(), 0.0f);
        std::vector<llama_model_tensor_buft_override> candidate_overrides(ntbo, {nullptr, nullptr});
        llama_model_params candidate = *mparams;
        set_cache_layer_split(layers, candidate, candidate_split.data(), candidate_overrides.data());

        std::vector<ggml_backend_dev_t> candidate_devs;
        uint32_t candidate_ngl = 0;
        uint32_t candidate_nct = 0;
        uint32_t candidate_nex = 0;
        candidate_memory = common_get_device_memory_data_impl(
                path_model, &candidate, cparams, candidate_devs,
                candidate_ngl, candidate_nct, candidate_nex, log_level);
        if (candidate_devs != devs || candidate_memory.size() != nd + 1) {
            return false;
        }
        add_extra_memory(candidate_memory, &candidate);
        for (size_t id = 0; id < nd; id++) {
            if (candidate_memory[id].mb.total() > INT64_MAX ||
                candidate_memory[id].free - (int64_t)candidate_memory[id].mb.total() < margins[id]) {
                return false;
            }
        }
        return true;
    };

    std::vector<uint32_t> cache_layers;
    dmds_t cache_memory;
    bool cache_candidate_valid = false;
    const char * cache_candidate_label = "packed";

    int64_t global_surplus_cpu_moe = 0;
    if (hp_nex > 0) {
        ggml_backend_buffer_type_t cpu_buft = ggml_backend_cpu_buffer_type();
        size_t n_probe_tbo = 0;
        if (tok_embd_offloaded) {
            tensor_buft_overrides[n_probe_tbo++] = {tok_embd_override_pattern, cpu_buft};
        }
        tensor_buft_overrides[n_probe_tbo++] = {common_moe_cache_tensor_override_pattern(), cpu_buft};
        tensor_buft_overrides[n_probe_tbo]   = {nullptr, nullptr};
        mparams->tensor_buft_overrides = tensor_buft_overrides;

        LOG_TRC("%s: getting device memory data with all MoE tensors moved to system memory:\n", __func__);
        dmds_t dmds_cpu_moe = common_get_device_memory_data_impl(
            path_model, mparams, cparams, devs, hp_ngl, hp_nct, hp_nex, log_level);
        add_extra_memory(dmds_cpu_moe, mparams);

        for (size_t id = 0; id < nd; id++) {
            global_surplus_cpu_moe += dmds_cpu_moe[id].free;
            global_surplus_cpu_moe -= int64_t(dmds_cpu_moe[id].mb.total()) + margins[id];
        }

        if (global_surplus_cpu_moe > 0) {
            LOG_TRC("%s: with only dense weights in device memory there is a total surplus of %" PRId64 " MiB\n",
                __func__, global_surplus_cpu_moe/MiB);
        } else {
            LOG_TRC("%s: with only dense weights in device memory there is still a total deficit of %" PRId64 " MiB\n",
                __func__, -global_surplus_cpu_moe/MiB);
        }

        // reset
        tensor_buft_overrides[0] = {nullptr, nullptr};
        mparams->tensor_buft_overrides = tensor_buft_overrides;
    }

    std::vector<int64_t> targets; // maximum acceptable memory use per device
    targets.reserve(nd);
    for (size_t id = 0; id < nd; id++) {
        targets.push_back(dmds_full[id].free - margins[id]);
        LOG_TRC("%s: id=%zu, target=%" PRId64 " MiB\n", __func__, id, targets[id]/MiB);
    }

    std::vector<ggml_backend_buffer_type_t> overflow_bufts; // which bufts the first partial layer of a device overflows to:
    overflow_bufts.reserve(nd);
    for (size_t id = 0; id < nd; id++) {
        overflow_bufts.push_back(ggml_backend_cpu_buffer_type());
    }

    std::vector<ngl_t> ngl_per_device(nd);
    std::vector<int64_t> mem = get_memory_for_layers(__func__, ngl_per_device, overflow_bufts);

    // optimize the number of layers per device using the method of false position:
    //   - ngl_per_device has 0 layers for each device, lower bound
    //   - try a "high" configuration where a device is given all unassigned layers
    //   - interpolate the memory use / layer between low and high linearly to get a guess where it meets our target
    //   - check memory use of our guess, replace either the low or high bound
    //   - once we only have a difference of a single layer, stop and return the lower bound that just barely still fits
    //   - the last device has the output layer, which cannot be a partial layer
    if (hp_nex == 0) {
        LOG_TRC("%s: filling dense layers back-to-front:\n", __func__);
    } else {
        LOG_TRC("%s: filling dense-only layers back-to-front:\n", __func__);
    }
    for (int id = nd - 1; id >= 0; id--) {
        uint32_t n_unassigned = hp_ngl + 1;
        for (size_t jd = id + 1; jd < nd; ++jd) {
            assert(n_unassigned >= ngl_per_device[jd].n_layer);
            n_unassigned -= ngl_per_device[jd].n_layer;
        }

        std::vector<ngl_t> ngl_per_device_high = ngl_per_device;
        ngl_per_device_high[id].n_layer = n_unassigned;
        if (hp_nex > 0) {
            ngl_per_device_high[id].n_part = size_t(id) < nd - 1 ? ngl_per_device_high[id].n_layer : ngl_per_device_high[id].n_layer - 1;
        }
        if (ngl_per_device_high[id].n_layer > 0) {
            std::vector<int64_t> mem_high = get_memory_for_layers(__func__, ngl_per_device_high, overflow_bufts);
            if (mem_high[id] > targets[id]) {
                assert(ngl_per_device_high[id].n_layer > ngl_per_device[id].n_layer);
                uint32_t delta = ngl_per_device_high[id].n_layer - ngl_per_device[id].n_layer;
                LOG_TRC("%s: start filling device %" PRIu32 ", delta=%" PRIu32 "\n", __func__, id, delta);
                while (delta > 1) {
                    uint32_t step_size = int64_t(delta) * (targets[id] - mem[id]) / (mem_high[id] - mem[id]);
                    step_size = std::max(step_size, uint32_t(1));
                    step_size = std::min(step_size, delta - 1);

                    std::vector<ngl_t> ngl_per_device_test = ngl_per_device;
                    ngl_per_device_test[id].n_layer += step_size;
                    if (hp_nex) {
                        ngl_per_device_test[id].n_part += size_t(id) == nd - 1 && ngl_per_device_test[id].n_part == 0 ?
                            step_size - 1 : step_size; // the first layer is the output layer which must always be full
                    }
                    const std::vector<int64_t> mem_test = get_memory_for_layers(__func__, ngl_per_device_test, overflow_bufts);

                    if (mem_test[id] <= targets[id]) {
                        ngl_per_device = ngl_per_device_test;
                        mem            = mem_test;
                        LOG_TRC("%s: set ngl_per_device[%d].n_layer=%" PRIu32 "\n", __func__, id, ngl_per_device[id].n_layer);
                    } else {
                        ngl_per_device_high = ngl_per_device_test;
                        mem_high            = mem_test;
                        LOG_TRC("%s: set ngl_per_device_high[%d].n_layer=%" PRIu32 "\n", __func__, id, ngl_per_device_high[id].n_layer);
                    }
                    delta = ngl_per_device_high[id].n_layer - ngl_per_device[id].n_layer;
                }
            } else {
                assert(ngl_per_device_high[id].n_layer == n_unassigned);
                ngl_per_device = ngl_per_device_high;
                mem            = mem_high;
                LOG_TRC("%s: set ngl_per_device[%d].n_layer=%" PRIu32 "\n", __func__, id, ngl_per_device[id].n_layer);
            }
        }

        const int64_t projected_margin = dmds_full[id].free - mem[id];
        LOG_TRC(
            "%s:   - %s: %2" PRIu32 " layers, %6" PRId64 " MiB used, %6" PRId64 " MiB free\n",
            __func__, dev_names[id].c_str(), ngl_per_device[id].n_layer, mem[id]/MiB, projected_margin/MiB);
    }

    if (hp_nex > 0 && global_surplus_cpu_moe > 0 && moe_cache &&
        moe_cache->mode != COMMON_MOE_CACHE_MODE_OFF && !moe_tensors.empty()) {
        std::vector<uint32_t> dense_layers(nd, 0);
        uint64_t assigned_layers = 0;
        for (size_t id = 0; id < nd; id++) {
            dense_layers[id] = ngl_per_device[id].n_layer;
            assigned_layers += dense_layers[id];
        }

        // Pinned experts (no mmap: GGUF banks, EXL3 banks) take the MoE cache route, which serves a
        // layer's misses from the cache of the device that owns the layer only. Stacking every layer
        // on the main device would strand the other devices' caches, so spread the layers instead.
        // Mapped experts take the route too when the provider's RAM tier serves them.
        // Expert-parallel sessions, --no-host and GGML_CUDA_MOE_ROUTE=0 keep the CPU-side path.
        ggml_moe_cache_config cache_config = {};
        bool route_mapped = ggml_moe_cache.query_config &&
            ggml_moe_cache.query_config(1, 0, &cache_config) && cache_config.route_mapped;
        // EXL3 experts have no expert-parallel kernel: the automatic setting resolves to none.
        const bool expert_parallel = cparams->moe_cache_expert_parallel > 0 ||
            (cparams->moe_cache_expert_parallel < 0 && !exl3_experts);
        const bool route_enabled = common_fit_env_on("GGML_CUDA_MOE_ROUTE") && !mparams->no_host &&
            !expert_parallel;
        // The CPU-side path decodes mapped EXL3 banks several times slower than the route, so the
        // default load mode keeps EXL3 experts on the route: unmapped where host memory holds
        // them, else mapped behind the provider's RAM tier.
        // GGUF banks keep mmap, which their CPU-side path decodes well.
        if (mparams->load_mode == LLAMA_LOAD_MODE_AUTO && exl3_experts && route_enabled && !route_mapped) {
            uint64_t expert_bytes = 0;
            for (const llama_moe_tensor_info & t : moe_tensors) {
                expert_bytes += (uint64_t) t.expert_size * t.n_expert;
            }
            // A container memory limit can sit far below the machine's free memory.
            uint64_t host_free = (uint64_t) std::max<int64_t>(dmds_full.back().free, 0);
            uint64_t host_limit = 0;
            if (llama_host_memory_available(&host_limit)) {
                host_free = std::min(host_free, host_limit);
            }
            if (host_free > 0 && expert_bytes + expert_bytes/16 <= host_free) {
                LOG_INF("%s: loading the EXL3 experts (%" PRIu64 " MiB) without mmap so the MoE cache route serves them\n",
                    __func__, expert_bytes/MiB);
                mparams->load_mode = LLAMA_LOAD_MODE_NONE;
            } else if (ggml_moe_cache.route_mapped_default && ggml_moe_cache.route_mapped_default(1)) {
                LOG_INF("%s: the EXL3 experts (%" PRIu64 " MiB) stay mapped; the MoE cache route serves them through its RAM tier\n",
                    __func__, expert_bytes/MiB);
                route_mapped = true;
            }
        }
        const bool use_mmap = mparams->load_mode == LLAMA_LOAD_MODE_AUTO ||
            mparams->load_mode == LLAMA_LOAD_MODE_MMAP || mparams->load_mode == LLAMA_LOAD_MODE_MMAP_MLOCK;
        const bool routed_experts = route_enabled && (!use_mmap || route_mapped) &&
            (!std::filesystem::is_directory(path_model) || exl3_experts);

        const uint64_t required_layers = (uint64_t)hp_ngl + 1;
        if (assigned_layers == required_layers && required_layers <= UINT32_MAX) {
            std::vector<int64_t> free_targets(nd);
            int64_t total = 0;
            for (size_t id = 0; id < nd; id++) {
                free_targets[id] = std::max<int64_t>(targets[id], 0);
                total += free_targets[id];
            }
            const int main_gpu = mparams->main_gpu;
            if (routed_experts && nd > 1) {
                if (total > 0) {
                    // layers in proportion to each device's free memory, the default -sm layer split
                    std::vector<uint32_t> spread_layers(nd, 0);
                    int64_t acc = 0;
                    uint32_t prev = 0;
                    for (size_t id = 0; id < nd; id++) {
                        acc += free_targets[id];
                        const uint32_t end = (uint32_t)((double)required_layers * acc / total + 0.5);
                        spread_layers[id] = end - prev;
                        prev = end;
                    }
                    if (get_cache_candidate_memory(spread_layers, cache_memory)) {
                        cache_layers = std::move(spread_layers);
                        cache_candidate_valid = true;
                        cache_candidate_label = "spread";
                    }
                }
            } else if (main_gpu >= 0 && main_gpu < (int)nd) {
                std::vector<uint32_t> main_layers(nd, 0);
                main_layers[main_gpu] = (uint32_t)required_layers;
                if (get_cache_candidate_memory(main_layers, cache_memory)) {
                    cache_layers = std::move(main_layers);
                    cache_candidate_valid = true;
                    cache_candidate_label = "main-device";
                }
            }
            if (!cache_candidate_valid && get_cache_candidate_memory(dense_layers, cache_memory)) {
                cache_layers = std::move(dense_layers);
                cache_candidate_valid = true;
            }
        }
    }

    if (hp_nex == 0 || global_surplus_cpu_moe <= 0) {
        set_ngl_tensor_split_tbo(ngl_per_device, overflow_bufts, *mparams);
        return;
    }

    // step 4: for a MoE model where all dense tensors fit,
    //     convert the dense-only layers in the back to full layers in the front until all devices are full
    // essentially the same procedure as for the dense-only layers except front-to-back
    // also, try fitting at least part of one more layer to reduce waste for "small" GPUs with e.g. 24 GiB VRAM

    size_t id_dense_start = nd;
    for (int id = nd - 1; id >= 0; id--) {
        if (ngl_per_device[id].n_layer > 0) {
            id_dense_start = id;
            continue;
        }
        break;
    }
    assert(id_dense_start < nd);

    // filling a later device can grow the compute buffers of earlier, already filled ones
    // (fewer graph splits to host experts), so a candidate must fit on every device up to `last`
    auto fits_through = [&](const std::vector<int64_t> & m, size_t last) {
        for (size_t jd = 0; jd <= last && jd < nd; jd++) {
            if (m[jd] > targets[jd]) {
                return false;
            }
        }
        return true;
    };

    LOG_TRC("%s: converting dense-only layers to full layers and filling them front-to-back with overflow to next device/system memory:\n", __func__);
    for (size_t id = 0; id <= id_dense_start && id_dense_start < nd; id++) {
        std::vector<ngl_t> ngl_per_device_high = ngl_per_device;
        for (size_t jd = id_dense_start; jd < nd; jd++) {
            const uint32_t n_layer_move = jd < nd - 1 ? ngl_per_device_high[jd].n_layer : ngl_per_device_high[jd].n_layer - 1;
            ngl_per_device_high[id].n_layer += n_layer_move;
            ngl_per_device_high[jd].n_layer -= n_layer_move;
            ngl_per_device_high[jd].n_part = 0;
        }
        size_t id_dense_start_high = nd - 1;
        std::vector<int64_t> mem_high = get_memory_for_layers(__func__, ngl_per_device_high, overflow_bufts);

        if (!fits_through(mem_high, id)) {
            assert(ngl_per_device_high[id].n_full() >= ngl_per_device[id].n_full());
            uint32_t delta = ngl_per_device_high[id].n_full() - ngl_per_device[id].n_full();
            while (delta > 1) {
                // interpolate on this device's memory; bisect when an earlier device is the one over target
                uint32_t step_size = mem_high[id] > targets[id] ?
                    int64_t(delta) * (targets[id] - mem[id]) / (mem_high[id] - mem[id]) : delta / 2;
                step_size = std::max(step_size, uint32_t(1));
                step_size = std::min(step_size, delta - 1);

                std::vector<ngl_t> ngl_per_device_test = ngl_per_device;
                size_t id_dense_start_test = id_dense_start;
                uint32_t n_converted_test = 0;
                for (;id_dense_start_test < nd; id_dense_start_test++) {
                    const uint32_t n_convert_jd = std::min(step_size - n_converted_test, ngl_per_device_test[id_dense_start_test].n_part);
                    ngl_per_device_test[id_dense_start_test].n_layer -= n_convert_jd;
                    ngl_per_device_test[id_dense_start_test].n_part -= n_convert_jd;
                    ngl_per_device_test[id].n_layer += n_convert_jd;
                    n_converted_test += n_convert_jd;

                    if (ngl_per_device_test[id_dense_start_test].n_part > 0) {
                        break;
                    }
                }
                const std::vector<int64_t> mem_test = get_memory_for_layers(__func__, ngl_per_device_test, overflow_bufts);

                if (fits_through(mem_test, id)) {
                    ngl_per_device = ngl_per_device_test;
                    mem            = mem_test;
                    id_dense_start = id_dense_start_test;
                    LOG_TRC("%s: set ngl_per_device[%zu].(n_layer, n_part)=(%" PRIu32 ", %" PRIu32 "), id_dense_start=%zu\n",
                        __func__, id, ngl_per_device[id].n_layer, ngl_per_device[id].n_part, id_dense_start);
                } else {
                    ngl_per_device_high = ngl_per_device_test;
                    mem_high            = mem_test;
                    id_dense_start_high = id_dense_start_test;
                    LOG_TRC("%s: set ngl_per_device_high[%zu].(n_layer, n_part)=(%" PRIu32 ", %" PRIu32 "), id_dense_start_high=%zu\n",
                        __func__, id, ngl_per_device_high[id].n_layer, ngl_per_device_high[id].n_part, id_dense_start_high);
                }
                assert(ngl_per_device_high[id].n_full() >= ngl_per_device[id].n_full());
                delta = ngl_per_device_high[id].n_full() - ngl_per_device[id].n_full();
            }
        } else {
            ngl_per_device = ngl_per_device_high;
            mem            = mem_high;
            id_dense_start = id_dense_start_high;
            LOG_TRC("%s: set ngl_per_device[%zu].(n_layer, n_part)=(%" PRIu32 ", %" PRIu32 "), id_dense_start=%zu\n",
                __func__, id, ngl_per_device[id].n_layer, ngl_per_device[id].n_part, id_dense_start);
        }

        // try to fit at least part of one more layer
        if (ngl_per_device[id_dense_start].n_layer > (id < nd - 1 ? 0 : 1)) {
            std::vector<ngl_t> ngl_per_device_test = ngl_per_device;
            size_t id_dense_start_test = id_dense_start;
            ngl_per_device_test[id_dense_start_test].n_layer--;
            ngl_per_device_test[id_dense_start_test].n_part--;
            ngl_per_device_test[id].n_layer++;
            ngl_per_device_test[id].n_part++;
            if (ngl_per_device_test[id_dense_start_test].n_part == 0) {
                id_dense_start_test++;
            }
            ngl_per_device_test[id].overflow_type = LAYER_FRACTION_UP;
            std::vector<ggml_backend_buffer_type_t> overflow_bufts_test = overflow_bufts;
            if (id < nd - 1) {
                overflow_bufts_test[id] = ggml_backend_dev_buffer_type(devs[id + 1]);
            }
            LOG_TRC("%s: trying to fit one extra layer with overflow_type=LAYER_FRACTION_UP\n", __func__);
            std::vector<int64_t> mem_test = get_memory_for_layers(__func__, ngl_per_device_test, overflow_bufts_test);
            if (fits_through(mem_test, id + 1)) {
                ngl_per_device = ngl_per_device_test;
                overflow_bufts = overflow_bufts_test;
                mem            = mem_test;
                id_dense_start = id_dense_start_test;
                LOG_TRC("%s: set ngl_per_device[%zu].(n_layer, n_part, overflow_type)=(%" PRIu32 ", %" PRIu32 ", UP), id_dense_start=%zu\n",
                    __func__, id, ngl_per_device[id].n_layer, ngl_per_device[id].n_part, id_dense_start);

                ngl_per_device_test[id].overflow_type = LAYER_FRACTION_GATE;
                LOG_TRC("%s: trying to fit one extra layer with overflow_type=LAYER_FRACTION_GATE\n", __func__);
                mem_test = get_memory_for_layers(__func__, ngl_per_device_test, overflow_bufts_test);
                if (fits_through(mem_test, id + 1)) {
                    ngl_per_device = ngl_per_device_test;
                    overflow_bufts = overflow_bufts_test;
                    mem            = mem_test;
                    id_dense_start = id_dense_start_test;
                    LOG_TRC("%s: set ngl_per_device[%zu].(n_layer, n_part, overflow_type)=(%" PRIu32 ", %" PRIu32 ", GATE), id_dense_start=%zu\n",
                        __func__, id, ngl_per_device[id].n_layer, ngl_per_device[id].n_part, id_dense_start);
                }
            } else {
                ngl_per_device_test[id].overflow_type = LAYER_FRACTION_ATTN;
                LOG_TRC("%s: trying to fit one extra layer with overflow_type=LAYER_FRACTION_ATTN\n", __func__);
                mem_test = get_memory_for_layers(__func__, ngl_per_device_test, overflow_bufts_test);
                if (fits_through(mem_test, id + 1)) {
                    ngl_per_device = ngl_per_device_test;
                    overflow_bufts = overflow_bufts_test;
                    mem            = mem_test;
                    id_dense_start = id_dense_start_test;
                    LOG_TRC("%s: set ngl_per_device[%zu].(n_layer, n_part, overflow_type)=(%" PRIu32 ", %" PRIu32 ", ATTN), id_dense_start=%zu\n",
                        __func__, id, ngl_per_device[id].n_layer, ngl_per_device[id].n_part, id_dense_start);
                }
            }
        }

        const int64_t projected_margin = dmds_full[id].free - mem[id];
        LOG_TRC(
            "%s:   - %s: %2" PRIu32 " layers (%2" PRIu32 " overflowing), %6" PRId64 " MiB used, %6" PRId64 " MiB free\n",
            __func__, dev_names[id].c_str(), ngl_per_device[id].n_layer, ngl_per_device[id].n_part, mem[id]/MiB, projected_margin/MiB);
    }

    // print info for devices that were not changed during the conversion from dense only to full layers:
    for (size_t id = id_dense_start + 1; id < nd; id++) {
        const int64_t projected_margin = dmds_full[id].free - mem[id];
        LOG_TRC(
            "%s:   - %s: %2" PRIu32 " layers (%2" PRIu32 " overflowing), %6" PRId64 " MiB used, %6" PRId64 " MiB free\n",
            __func__, dev_names[id].c_str(), ngl_per_device[id].n_layer, ngl_per_device[id].n_part, mem[id]/MiB, projected_margin/MiB);
    }

    // a device's first partial layer may overflow to the next GPU, which keeps its experts in VRAM
    bool stock_spills_experts = false;
    for (size_t id = 0; id < nd; id++) {
        const uint32_t n_part = ngl_per_device[id].n_part;
        if (n_part > 1 || (n_part == 1 && overflow_bufts[id] == ggml_backend_cpu_buffer_type())) {
            stock_spills_experts = true;
            break;
        }
    }

    if (moe_cache && moe_cache->mode != COMMON_MOE_CACHE_MODE_OFF) {
        if (!stock_spills_experts) {
            LOG_INF("%s: MoE cache fit kept stock placement because all routed expert weights fit in VRAM\n", __func__);
        } else if (moe_cache->mode == COMMON_MOE_CACHE_MODE_SOFT) {
            // Step 1: try spare-VRAM (stock placement, no expert eviction)
            common_moe_cache_fit_result soft_fit = common_moe_cache_evaluate_fit(
                    moe_cache, moe_tensors, devs, dmds_full, margins);
            if (soft_fit.feasible) {
                moe_cache->fit_selected = true;

                const double coverage = soft_fit.expert_bytes > 0
                    ? 100.0 * (double)std::min(soft_fit.cache_bytes, soft_fit.expert_bytes) /
                        (double)soft_fit.expert_bytes
                    : 0.0;
                LOG_INF("%s: MoE cache soft mode selected stock placement with %zu MiB projected cache capacity for %zu MiB of routed expert weights (up to %.1f%% coverage, no expert eviction)\n",
                        __func__,
                        soft_fit.cache_bytes / MiB, soft_fit.expert_bytes / MiB, coverage);
                for (const common_moe_cache_fit_device & device : soft_fit.devices) {
                    LOG_INF("%s: MoE cache fit CUDA%d leaves %zu MiB after reserve; minimum complete pool set is %zu MiB\n",
                            __func__, device.physical_device, device.cache_bytes / MiB,
                            soft_fit.minimum_device_bytes / MiB);
                }
            } else if (cache_candidate_valid) {
                // Step 2: spare-VRAM insufficient, try partial expert eviction
                // Binary search for minimum evicted layers where cache pools fit
                LOG_INF("%s: MoE cache soft mode: spare-VRAM insufficient (%s), searching for minimum expert eviction\n",
                        __func__, soft_fit.reason.c_str());

                const int total_layers = (int)(hp_ngl + 1);
                static std::vector<std::string> pattern_strings;
                pattern_strings.clear();
                pattern_strings.reserve(total_layers);

                // Per-layer routed-expert bytes from tensor metadata. Evicting
                // layers in ascending footprint order makes the search minimize
                // the bytes evicted, not just the number of prefix layers.
                std::vector<int64_t> layer_bytes(total_layers, 0);
                for (const llama_moe_tensor_info & tensor : moe_tensors) {
                    if (tensor.layer >= 0 && tensor.layer < total_layers &&
                        tensor.n_expert > 0 && tensor.expert_size > 0 &&
                        (uint64_t)tensor.n_expert <= INT64_MAX / (int64_t)tensor.expert_size) {
                        layer_bytes[tensor.layer] +=
                            (int64_t)tensor.n_expert * (int64_t)tensor.expert_size;
                    }
                }
                std::vector<int> order(total_layers);
                for (int i = 0; i < total_layers; i++) {
                    order[i] = i;
                }
                std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
                    return layer_bytes[a] != layer_bytes[b]
                        ? layer_bytes[a] < layer_bytes[b] : a < b;
                });

                int lo = 0, hi = total_layers;
                int best_n_evict = -1;
                int64_t best_evicted_bytes = 0;
                dmds_t best_memory;
                common_moe_cache_fit_result best_cache_fit;

                while (lo <= hi) {
                    const int mid = lo + (hi - lo) / 2;

                    // Build candidate: all layers on main GPU, the 'mid'
                    // smallest-footprint layers' experts moved to CPU
                    std::vector<float> candidate_split(llama_max_devices(), 0.0f);
                    std::vector<llama_model_tensor_buft_override> candidate_overrides(ntbo, {nullptr, nullptr});
                    llama_model_params candidate = *mparams;

                    candidate.n_gpu_layers = 0;
                    for (size_t id = 0; id < nd; id++) {
                        if ((uint64_t)candidate.n_gpu_layers + cache_layers[id] > INT32_MAX) break;
                        candidate.n_gpu_layers += cache_layers[id];
                        if (nd > 1) candidate_split[id] = (float)cache_layers[id];
                    }
                    candidate.tensor_split = candidate_split.data();

                    // Per-layer overrides: evict the chosen layers' experts to CPU
                    pattern_strings.clear();
                    int n_overrides = 0;
                    if (tok_embd_offloaded && n_overrides < (int)ntbo - 1) {
                        candidate_overrides[n_overrides++] = {tok_embd_override_pattern, ggml_backend_cpu_buffer_type()};
                    }
                    for (int i = 0; i < mid && n_overrides < (int)ntbo - 1; i++) {
                        pattern_strings.push_back(
                            llm_ffn_block_regex(order[i], LLM_FFN_EXPS_REGEX));
                        candidate_overrides[n_overrides++] = {pattern_strings.back().c_str(), ggml_backend_cpu_buffer_type()};
                    }
                    candidate_overrides[n_overrides] = {nullptr, nullptr};
                    candidate.tensor_buft_overrides = candidate_overrides.data();
                    candidate.use_extra_bufts = false;

                    // Evaluate memory and cache for this candidate
                    std::vector<ggml_backend_dev_t> candidate_devs;
                    uint32_t c_ngl = 0, c_nct = 0, c_nex = 0;
                    dmds_t candidate_memory = common_get_device_memory_data_impl(
                            path_model, &candidate, cparams, candidate_devs,
                            c_ngl, c_nct, c_nex, log_level);

                    bool candidate_valid = (candidate_devs == devs && candidate_memory.size() == nd + 1);
                    if (candidate_valid) {
                        add_extra_memory(candidate_memory, &candidate);
                        for (size_t id = 0; id < nd; id++) {
                            if (candidate_memory[id].mb.total() > INT64_MAX ||
                                candidate_memory[id].free - (int64_t)candidate_memory[id].mb.total() < margins[id]) {
                                candidate_valid = false;
                                break;
                            }
                        }
                    }

                    if (candidate_valid) {
                        common_moe_cache_fit_result cf = common_moe_cache_evaluate_fit(
                                moe_cache, moe_tensors, devs, candidate_memory, margins);
                        if (cf.feasible) {
                            best_n_evict = mid;
                            best_evicted_bytes = 0;
                            for (int i = 0; i < mid; i++) {
                                best_evicted_bytes += layer_bytes[order[i]];
                            }
                            best_memory = std::move(candidate_memory);
                            best_cache_fit = cf;
                            hi = mid - 1;  // Try fewer evictions
                        } else {
                            lo = mid + 1;  // Need more evictions
                        }
                    } else {
                        lo = mid + 1;
                    }
                }

                if (best_n_evict >= 0) {
                    // Apply the best placement with minimal expert eviction
                    std::fill(tensor_split, tensor_split + llama_max_devices(), 0.0f);
                    mparams->n_gpu_layers = 0;
                    for (size_t id = 0; id < nd; id++) {
                        mparams->n_gpu_layers += cache_layers[id];
                        if (nd > 1) tensor_split[id] = (float)cache_layers[id];
                    }
                    mparams->tensor_split = tensor_split;

                    // Generate final per-layer overrides
                    pattern_strings.clear();
                    int n_overrides = 0;
                    if (tok_embd_offloaded && n_overrides < (int)ntbo - 1) {
                        tensor_buft_overrides[n_overrides++] = {tok_embd_override_pattern, ggml_backend_cpu_buffer_type()};
                    }
                    for (int i = 0; i < best_n_evict && n_overrides < (int)ntbo - 1; i++) {
                        pattern_strings.push_back(
                            llm_ffn_block_regex(order[i], LLM_FFN_EXPS_REGEX));
                        tensor_buft_overrides[n_overrides++] = {pattern_strings.back().c_str(), ggml_backend_cpu_buffer_type()};
                    }
                    tensor_buft_overrides[n_overrides] = {nullptr, nullptr};
                    mparams->tensor_buft_overrides = tensor_buft_overrides;
                    mparams->use_extra_bufts = false;
                    moe_cache->fit_selected = true;

                    const int n_kept = total_layers - best_n_evict;
                    const double coverage = best_cache_fit.expert_bytes > 0
                        ? 100.0 * (double)std::min(best_cache_fit.cache_bytes, best_cache_fit.expert_bytes) /
                            (double)best_cache_fit.expert_bytes
                        : 0.0;
                    const int64_t kept_bytes = best_cache_fit.expert_bytes > (size_t)best_evicted_bytes
                        ? (int64_t)best_cache_fit.expert_bytes - best_evicted_bytes : 0;
                    LOG_INF("%s: MoE cache soft mode selected partial-eviction placement: %d/%d layers keep experts GPU-resident, "
                            "%zu MiB of %zu MiB routed expert bytes evicted (%zu MiB kept), "
                            "%zu MiB projected cache capacity (up to %.1f%% coverage)\n",
                            __func__, n_kept, total_layers,
                            best_evicted_bytes / MiB, best_cache_fit.expert_bytes / MiB,
                            kept_bytes / MiB,
                            best_cache_fit.cache_bytes / MiB, coverage);
                    for (const common_moe_cache_fit_device & device : best_cache_fit.devices) {
                        LOG_INF("%s: MoE cache fit CUDA%d leaves %zu MiB after reserve; minimum complete pool set is %zu MiB\n",
                                __func__, device.physical_device, device.cache_bytes / MiB,
                                best_cache_fit.minimum_device_bytes / MiB);
                    }
                    return;
                }
                LOG_INF("%s: MoE cache soft mode kept stock placement (partial eviction could not fit cache pools)\n",
                        __func__);
            } else {
                LOG_INF("%s: MoE cache soft mode kept stock placement (spare-VRAM insufficient): %s\n",
                        __func__, soft_fit.reason.c_str());
            }
        } else if (!cache_candidate_valid) {
            LOG_INF("%s: MoE cache fit kept stock placement because canonical dense weights do not meet the fit targets\n", __func__);
        } else {
            common_moe_cache_fit_result cache_fit = common_moe_cache_evaluate_fit(
                    moe_cache, moe_tensors, devs, cache_memory, margins);
            if (cache_fit.feasible) {
                set_cache_layer_split(cache_layers, *mparams, tensor_split, tensor_buft_overrides);
                moe_cache->fit_selected = true;
                moe_cache->fit_cache_bytes = cache_fit.cache_bytes;
                moe_cache->fit_expert_bytes = cache_fit.expert_bytes;

                const double coverage = cache_fit.expert_bytes > 0
                    ? 100.0 * (double)std::min(cache_fit.cache_bytes, cache_fit.expert_bytes) /
                        (double)cache_fit.expert_bytes
                    : 0.0;
                LOG_INF("%s: MoE cache fit selected %s dense placement with %zu MiB projected cache capacity for %zu MiB of routed expert weights (up to %.1f%% coverage)\n",
                        __func__, cache_candidate_label,
                        cache_fit.cache_bytes / MiB, cache_fit.expert_bytes / MiB, coverage);
                for (const common_moe_cache_fit_device & device : cache_fit.devices) {
                    LOG_INF("%s: MoE cache fit CUDA%d leaves %zu MiB after reserve; minimum complete pool set is %zu MiB\n",
                            __func__, device.physical_device, device.cache_bytes / MiB,
                            cache_fit.minimum_device_bytes / MiB);
                }
                return;
            }
            LOG_INF("%s: MoE cache fit kept stock placement: %s\n", __func__, cache_fit.reason.c_str());
        }
    }

    set_ngl_tensor_split_tbo(ngl_per_device, overflow_bufts, *mparams);
}

// pinned host-to-device copy rate in bytes/s, 0 when the device has no pinned host buffer type
static double common_fit_probe_h2d(ggml_backend_dev_t dev) {
    constexpr size_t size = 64u << 20;
    ggml_backend_buffer_type_t host_buft = ggml_backend_dev_host_buffer_type(dev);
    if (host_buft == nullptr) {
        return 0.0;
    }
    ggml_init_params ip = { ggml_tensor_overhead(), nullptr, true };
    ggml_context_ptr ctx(ggml_init(ip));
    ggml_tensor * t = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I8, size);
    ggml_backend_buffer_ptr host(ggml_backend_buft_alloc_buffer(host_buft, size));
    ggml_backend_buffer_ptr device(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), ggml_backend_dev_buffer_type(dev)));
    if (!host || !device) {
        return 0.0;
    }
    double best = 0.0;
    for (int i = 0; i < 3; i++) {
        const int64_t t0 = ggml_time_us();
        ggml_backend_tensor_set(t, ggml_backend_buffer_get_base(host.get()), 0, size);
        best = std::max(best, size * 1e6 / std::max<int64_t>(1, ggml_time_us() - t0));
    }
    return best;
}

// seconds for mul_mat(w, x) with x [w->ne[0], m]: the best of three runs after one that sets up
// the kernels and BLAS library, 0 when the device cannot run it
static double common_fit_time_mul_mat(ggml_backend_t backend, ggml_tensor * w, int64_t m) {
    ggml_init_params ip = { 2*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context_ptr ctx(ggml_init(ip));
    ggml_tensor * x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, w->ne[0], m);
    ggml_tensor * y = ggml_mul_mat(ctx.get(), w, x);
    if (!ggml_backend_supports_op(backend, y)) {
        return 0.0;
    }
    ggml_cgraph * gf = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(gf, y);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    if (!buf) {
        return 0.0;
    }
    ggml_backend_buffer_clear(buf.get(), 0);
    double best = 0.0;
    for (int i = 0; i < 4; i++) {
        const int64_t t0 = ggml_time_us();
        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
            return 0.0;
        }
        const double t = std::max<int64_t>(1, ggml_time_us() - t0) * 1e-6;
        if (i > 0 && (best == 0.0 || t < best)) {
            best = t;
        }
    }
    return best;
}

// dense f16 matmul rate of the device in FLOP/s, the ceiling a prompt-sized ubatch can reach
static double common_fit_probe_flops(ggml_backend_dev_t dev) {
    constexpr int64_t n = 4096;
    constexpr int64_t m = 2048;
    ggml_backend_ptr backend(ggml_backend_dev_init(dev, nullptr));
    if (!backend) {
        return 0.0;
    }
    ggml_init_params ip = { ggml_tensor_overhead(), nullptr, true };
    ggml_context_ptr ctx(ggml_init(ip));
    ggml_tensor * w = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, n, n);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend.get()));
    if (!buf) {
        return 0.0;
    }
    ggml_backend_buffer_clear(buf.get(), 0);
    const double t = common_fit_time_mul_mat(backend.get(), w, m);
    return t > 0.0 ? 2.0 * n * n * m / t : 0.0;
}

// Times a matmul of a (zeroed) type x [ne0, ne1] weight at ub0, 2*ub0, ... up to ub_max tokens,
// stopping once a doubling gains under 3%, and returns the last ubatch that gained, or ub0 when
// that one beats ub0 by under 10%. Whether a bigger ubatch pays depends on the kernel the device
// picks for the type: tensor-core MMQ runs flat from 512, a dequantize + cuBLAS path (no dp4a,
// e.g. Pascal P100) keeps gaining. rates gets the measured tokens/s for the log.
static uint32_t common_fit_probe_ubatch(
        ggml_backend_dev_t dev, ggml_type type, int64_t ne0, int64_t ne1, uint32_t ub0, uint32_t ub_max,
        std::string & rates) {
    ggml_backend_ptr backend(ggml_backend_dev_init(dev, nullptr));
    if (!backend) {
        return ub0;
    }
    ggml_init_params ip = { ggml_tensor_overhead(), nullptr, true };
    ggml_context_ptr ctx(ggml_init(ip));
    ggml_tensor * w = ggml_new_tensor_2d(ctx.get(), type, ne0, ne1);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend.get()));
    if (!buf) {
        return ub0;
    }
    ggml_backend_buffer_clear(buf.get(), 0);
    uint32_t pick = ub0;
    double base = 0.0;
    double prev = 0.0;
    for (uint32_t ub = ub0; ub <= ub_max; ub *= 2) {
        const double t = common_fit_time_mul_mat(backend.get(), w, ub);
        if (t == 0.0) {
            break;
        }
        const double rate = ub / t;
        rates += string_format("%s%u:%.0f", rates.empty() ? "" : " ", ub, rate);
        if (ub == ub0) {
            base = rate;
        } else if (rate < 1.03 * prev) {
            break;
        } else {
            pick = ub;
        }
        prev = rate;
    }
    // a 3090 MMQ matmul gained 6% by 2048 while the whole prefill stayed flat
    return prev >= 1.10 * base ? pick : ub0;
}

// Dry-loads the fitted placement for its ubatch stats and devices.
static common_fit_ubatch_stats common_fit_measure_placement(
        const char * path_model, const llama_model_params * mparams, const llama_context_params * cparams,
        ggml_log_level log_level, std::vector<ggml_backend_dev_t> & devs,
        std::vector<llama_moe_tensor_info> * experts) {
    uint32_t hp_ngl = 0;
    uint32_t hp_nct = 0;
    uint32_t hp_nex = 0;
    common_fit_ubatch_stats stats;
    common_get_device_memory_data_impl(path_model, mparams, cparams, devs, hp_ngl, hp_nct, hp_nex,
            log_level, nullptr, false, experts, nullptr, false, false, &stats);
    stats.n_expert = hp_nex;
    return stats;
}

// Picks the ubatch for the fitted placement. A ubatch pays a fixed cost F for the weights that
// stream to the GPU (op offload of host weights, MoE cache misses: the host experts beyond the
// cache capacity `cached` of the first fit), so t(ub) ~ F + ub / C with
// F = streamed bytes / H2D rate and C = tokens/s of compute. The ubatch doubles until F stays
// under 10% of the compute time, then halves until the compute buffer, which grows with it,
// fits under a share of each device: 60% of VRAM when the MoE cache lends its slab to the
// compute buffer, a quarter otherwise, and a quarter of host memory. With resident weights the
// expert GEMMs or, for dense models, a timed matmul set the ubatch instead (see below); resident
// is set when one of those picked it.
static uint32_t common_fit_auto_ubatch(
        const char * path_model, const llama_model_params * mparams, const llama_context_params * cparams,
        bool moe_cache_active, double cached, uint32_t n_ubatch_max, const size_t * margins,
        ggml_log_level log_level, bool & resident) {
    // measured prefill on quantized weights reaches about this share of the dense f16 rate
    constexpr double compute_efficiency = 0.3;
    constexpr uint32_t ubatch_limit = 16384;
    // tokens per expert GEMM where resident MoE prefill peaks (measured on 128- and 256-expert models)
    constexpr double expert_tokens = 256.0;
    // the dense matmul probe stops here, past every measured knee
    constexpr uint32_t probe_limit = 4096;
    const uint32_t ub0 = cparams->n_ubatch;
    const uint32_t ub_max = std::min({n_ubatch_max, ubatch_limit, cparams->n_ctx});
    resident = false;
    if (ub_max < 2 * ub0) {
        return ub0;
    }

    std::vector<ggml_backend_dev_t> devs;
    std::vector<llama_moe_tensor_info> experts;
    const common_fit_ubatch_stats stats =
            common_fit_measure_placement(path_model, mparams, cparams, log_level, devs, &experts);

    // host experts the MoE cache holds do not stream again
    const double streamed = std::max(0.0, stats.host_offload - cached);
    if (devs.empty()) {
        return ub0;
    }
    ggml_backend_dev_t dev = devs[0];
    if (ggml_backend_dev_is_meta(dev)) {
        dev = ggml_backend_meta_dev_simple_dev(dev, 0);
    }
    // the ubatch doubles up to the token count the rule below asks for
    double target = 0.0;
    std::string why;
    if (streamed == 0.0 && stats.n_expert > 0 && stats.n_expert_used > 0.0) {
        // resident weights cost nothing per ubatch, but an expert GEMM only runs
        // ub * n_expert_used / n_expert tokens and underfills its tiles below expert_tokens
        target = expert_tokens * stats.n_expert / stats.n_expert_used;
        resident = true;
        why = string_format("resident weights, %.0f of %u experts per token, %.0f tokens per expert GEMM at %.0f",
                stats.n_expert_used, stats.n_expert, expert_tokens, target);
    } else if (streamed == 0.0) {
        // dense: the device's kernel for the weight type decides, so time the largest block matmul
        // a bare MUL_MAT only: the types from F8_E4M3 on (EXL3, BNB, GPTQ, scaled FP8) and I8 take
        // scale/sign sources the probe graph lacks, and some executors abort without them
        if (!stats.has_block || stats.block_type >= GGML_TYPE_F8_E4M3 || stats.block_type == GGML_TYPE_I8) {
            return ub0;
        }
        std::string rates;
        target = common_fit_probe_ubatch(dev, stats.block_type, stats.block_ne0, stats.block_ne1,
                ub0, std::min(ub_max, probe_limit), rates);
        resident = true;
        why = string_format("resident dense weights, %s %s matmul tokens/s by ubatch %s",
                ggml_backend_dev_name(dev), ggml_type_name(stats.block_type), rates.c_str());
    } else {
        if (!cparams->op_offload && !moe_cache_active) {
            return ub0;
        }
        // per-token FLOPs follow the active parameters: a token only runs n_expert_used of the experts
        double n_params_active = stats.n_params;
        for (const llama_moe_tensor_info & info : experts) {
            n_params_active -= (double) info.n_input * info.n_output * std::max(0.0, info.n_expert - stats.n_expert_used);
        }
        n_params_active = std::max(1.0, n_params_active);
        const double h2d   = common_fit_probe_h2d(dev);
        const double flops = common_fit_probe_flops(dev);
        if (h2d == 0.0 || flops == 0.0) {
            LOG_WRN("%s: ubatch auto: could not probe %s, keeping %u\n", __func__, ggml_backend_dev_name(dev), ub0);
            return ub0;
        }
        const double fixed_s  = streamed / h2d;
        const double tokens_s = compute_efficiency * flops / (2.0 * n_params_active);
        target = 10.0 * fixed_s * tokens_s;
        why = string_format("%.2f GiB of host weights at %.1f GB/s = %.2f s per ubatch, "
                "%s %.1f TFLOPS for %.2fB active params = %.0f tokens/s -> knee %.0f",
                streamed / (1024.0*1024.0*1024.0), h2d * 1e-9, fixed_s,
                ggml_backend_dev_name(dev), flops * 1e-12, n_params_active * 1e-9, tokens_s, target);
    }

    uint32_t ub = ub0;
    while (ub < target && ub * 2 <= ub_max) {
        ub *= 2;
    }

    // host MoE weights stream, so a resident model always gets the quarter
    const double device_share = moe_cache_active && stats.host_moe ? 0.6 : 0.25;

    uint32_t hp_ngl = 0;
    uint32_t hp_nct = 0;
    uint32_t hp_nex = 0;
    for (; ub > ub0; ub /= 2) {
        llama_context_params cparams_ub = *cparams;
        cparams_ub.n_ubatch = ub;
        cparams_ub.n_batch  = std::max(cparams_ub.n_batch, ub);
        const auto dmds = common_get_device_memory_data_impl(path_model, mparams, &cparams_ub, devs, hp_ngl, hp_nct, hp_nex, log_level);
        bool fits = (int64_t) dmds.back().mb.compute <= dmds.back().total / 4;
        for (size_t i = 0; i + 1 < dmds.size(); i++) {
            int64_t dev_margin = margins ? (int64_t) margins[i] : 0;
            if (margins && ggml_backend_dev_is_meta(devs[i])) {
                int64_t max_m = 0;
                const size_t n_sub = ggml_backend_meta_dev_n_devs(devs[i]);
                for (size_t j = 0; j < n_sub; j++) {
                    max_m = std::max<int64_t>(max_m, (int64_t) margins[j]);
                }
                dev_margin = max_m * (int64_t) n_sub;
            }
            fits = fits && dmds[i].mb.compute <= device_share * dmds[i].total
                        && (int64_t) dmds[i].mb.total() <= dmds[i].free - dev_margin;
        }
        LOG_TRC("%s: ubatch auto: %u needs %zu MiB of compute buffer on %s (cap %.0f MiB), %zu MiB on the host (cap %" PRId64 " MiB)\n",
                __func__, ub, dmds[0].mb.compute >> 20, ggml_backend_dev_name(devs[0]), device_share * (dmds[0].total >> 20),
                dmds.back().mb.compute >> 20, (dmds.back().total / 4) >> 20);
        if (fits) {
            break;
        }
    }

    LOG_INF("%s: ubatch auto: %s, compute buffer cap (%.0f%% of VRAM) -> %u\n",
            __func__, why.c_str(), 100.0 * device_share, ub);
    return ub;
}

// VBR budget that holds the fitted context at the given K/V types: the device KV bytes plus a
// VMM page (2 MiB on CUDA) of rounding per K and V extent. The runtime budgets each device's
// pool on its own, which one aggregate budget cannot vouch for, so more devices answer INT64_MAX.
static int64_t common_fit_vbr_kv_need(
        const char * path_model, const llama_model_params * mparams, const llama_context_params * cparams,
        ggml_type type_k, ggml_type type_v, ggml_log_level log_level) {
    constexpr int64_t page = 2*1024*1024;
    llama_context_params cp = *cparams;
    cp.type_k = type_k;
    cp.type_v = type_v;
    std::vector<ggml_backend_dev_t> devs;
    uint32_t hp_ngl = 0;
    uint32_t hp_nct = 0;
    uint32_t hp_nex = 0;
    const auto dmds = common_get_device_memory_data_impl(path_model, mparams, &cp, devs, hp_ngl, hp_nct, hp_nex, log_level);
    if (dmds.size() != 2 || ggml_backend_dev_is_meta(devs[0])) {
        return INT64_MAX;
    }
    return (int64_t) dmds[0].mb.context_vbr_managed + 2 * (int64_t) hp_ngl * page;
}

ggml_type common_vbr_fit_price_type(
        ggml_type entry, double floor_bpv, bool pinned, llama_vbr_codec codec) {
    if (pinned || !llama_vbr_codec_contains(codec, entry)) {
        return entry;
    }
    const ggml_type price_t = llama_vbr_floor_price_type(codec, floor_bpv);
    const double price_bits = llama_vbr_type_bits_per_value(price_t);
    const double entry_bits = llama_vbr_type_bits_per_value(entry);
    return price_bits < entry_bits ? price_t : entry;
}

// GPUs of a measurement, which tensor split reports as one meta device
static size_t common_fit_n_gpus(const std::vector<ggml_backend_dev_t> & devs) {
    return devs.size() == 1 && ggml_backend_dev_is_meta(devs[0]) ? ggml_backend_meta_dev_n_devs(devs[0]) : devs.size();
}

// GPUs the model may load onto, without a measurement
static size_t common_fit_n_gpu_devices(const llama_model_params * mparams) {
    size_t n = 0;
    if (mparams->devices) {
        for (ggml_backend_dev_t * dev = mparams->devices; *dev; dev++) {
            n += ggml_backend_dev_type(*dev) == GGML_BACKEND_DEVICE_TYPE_GPU;
        }
    } else {
        for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
            n += ggml_backend_dev_type(ggml_backend_dev_get(i)) == GGML_BACKEND_DEVICE_TYPE_GPU;
        }
    }
    return n;
}

// The fitted placement, under either split mode, keeps every weight a target batch runs on two or
// more GPUs, and the architecture has tensor split rules. `stats` receives the measurement.
static bool common_fit_resident_multi_gpu(
        const char * path_model, const llama_model_params * mparams, const llama_context_params * cparams,
        ggml_log_level log_level, common_fit_ubatch_stats * stats = nullptr) {
    if (common_fit_n_gpu_devices(mparams) < 2) {
        return false;
    }
    std::vector<ggml_backend_dev_t> devs;
    common_fit_ubatch_stats s;
    try {
        s = common_fit_measure_placement(path_model, mparams, cparams, log_level, devs, nullptr);
    } catch (const std::runtime_error & e) {
        LOG_WRN("%s: split mode auto: measurement failed, keeping layer split: %s\n", __func__, e.what());
        return false;
    }
    if (stats) {
        *stats = s;
    }
    return common_fit_n_gpus(devs) > 1 && s.split_tensor && s.host_offload == 0.0;
}

// Puts the routed experts of the MTP blocks, which only the draft runs, one token at a time, on the host.
static void common_fit_draft_experts_to_host(
        const common_fit_ubatch_stats & stats, std::vector<llama_model_tensor_buft_override> & tbo) {
    // interned per layer and never freed: the overrides of an earlier fit may still point at them
    static std::map<int32_t, std::string> patterns;
    size_t n = 0;
    for (int32_t il = stats.draft_layer0; il < stats.draft_layer0 + stats.n_draft_layers && n + 1 < tbo.size(); il++) {
        auto it = patterns.emplace(il, llm_ffn_block_regex(il, LLM_FFN_EXPS_REGEX)).first;
        tbo[n++] = {it->second.c_str(), ggml_backend_cpu_buffer_type()};
    }
    tbo[n] = {nullptr, nullptr};
}

typedef size_t (*common_fit_mmid_sorted_bytes_t)(ggml_backend_dev_t dev, ggml_type type,
        int64_t n_in, int64_t n_out, int64_t n_expert, int64_t n_used, int64_t n_tokens);

// Run-time scratch on every device that the no_alloc measurement does not see: a MUL_MAT_ID without
// a kernel for its expert type and batch sorts copies of its input and output rows per (token,
// expert) pair in the backend pool (the backend reports the bytes), and tensor split keeps one
// all-reduce buffer per reduce step sized to its largest partial sum, the f32 expert outputs of a
// ubatch (ggml-backend-meta.cpp n_reduce_steps, allocated in graph_compute, so no reserve sees them).
struct common_fit_scratch {
    struct gpu {
        ggml_backend_dev_t             dev;
        common_fit_mmid_sorted_bytes_t sorted_bytes;
    };
    std::vector<gpu>                   gpus;
    std::vector<llama_moe_tensor_info> experts;
    int64_t  n_used = 1;
    uint64_t reduce = 0; // per ubatch token, tensor split only

    uint64_t sort(uint32_t n_ubatch) const {
        size_t bytes = 0;
        for (const gpu & g : gpus) {
            for (const llama_moe_tensor_info & e : experts) {
                bytes = std::max(bytes, g.sorted_bytes(g.dev, e.type, e.n_input, e.n_output, e.n_expert, n_used, n_ubatch));
            }
        }
        return bytes;
    }
};

static common_fit_scratch common_fit_measure_scratch(
        const char * path_model, const llama_model_params * mparams, const llama_context_params * cparams,
        ggml_log_level log_level) {
    std::vector<ggml_backend_dev_t> devs;
    common_fit_scratch scratch;
    const common_fit_ubatch_stats stats =
            common_fit_measure_placement(path_model, mparams, cparams, log_level, devs, &scratch.experts);
    if (devs.size() == 1 && ggml_backend_dev_is_meta(devs[0])) {
        const ggml_backend_dev_t meta = devs[0];
        devs.clear();
        for (size_t i = 0; i < ggml_backend_meta_dev_n_devs(meta); i++) {
            devs.push_back(ggml_backend_meta_dev_simple_dev(meta, i));
        }
    }
    for (ggml_backend_dev_t dev : devs) {
        auto fn = (common_fit_mmid_sorted_bytes_t) ggml_backend_reg_get_proc_address(
                ggml_backend_dev_backend_reg(dev), "ggml_backend_cuda_mul_mat_id_sorted_bytes");
        if (fn) {
            scratch.gpus.push_back({dev, fn});
        }
    }
    scratch.n_used = std::max<int64_t>(1, std::llround(stats.n_expert_used));
    if (devs.size() > 1) {
        scratch.reduce = (uint64_t) (std::ceil(std::log2((double) devs.size())) * scratch.n_used * stats.n_embd * sizeof(float));
    }
    return scratch;
}

enum common_params_fit_status common_fit_params(
        const char * path_model,
        llama_model_params * mparams,
        llama_context_params * cparams,
        float * tensor_split,
        llama_model_tensor_buft_override * tensor_buft_overrides,
        common_moe_cache_params * moe_cache,
        size_t * margins,
        uint32_t n_ctx_min,
        const common_fit_extra_model * extra,
        ggml_log_level log_level,
        uint32_t n_ubatch_max,
        bool split_mode_auto) {
    const int64_t t0_us = llama_time_us();
    common_params_fit_status status = COMMON_PARAMS_FIT_STATUS_SUCCESS;

    // SPLIT_MODE_TENSOR with everything explicit (-c AND --vbr-vram): when there is no extra
    // model/context and no MoE fit authority, nothing remains to size or arm (the estimators
    // no-op on explicit values and there is no layer redistribution). Required extras and MoE
    // policy must still pass through the aggregate-device measurement.
    const bool moe_fit_active = moe_cache != nullptr && moe_cache->mode != COMMON_MOE_CACHE_MODE_OFF;
    if (mparams->split_mode == LLAMA_SPLIT_MODE_TENSOR && cparams->vbr_dynamic &&
            cparams->n_ctx != 0 && cparams->vbr_vram_budget_bytes != 0 &&
            extra == nullptr && !moe_fit_active) {
        LOG_INF("%s: SPLIT_MODE_TENSOR: -c and --vbr-vram both explicit — nothing to fit, skipping\n", __func__);
        return COMMON_PARAMS_FIT_STATUS_SUCCESS;
    }

    // Dynamic VBR: price the KV at the degrade FLOOR for the whole fit, not at the configured entry
    // tier. The runtime controller caps mapped-physical KV at the budget and the layout sits at
    // the floor when the context is full — so floor cost is what capacity/fitting must assume.
    // With this swap every fit branch does the right thing: a memory-constrained box shrinks
    // n_ctx to the FLOOR capacity of its VRAM (not the ~6.5x smaller entry-tier capacity), and
    // the auto KV budget prices its headroom correctly. Entry types are restored for the real
    // load — the cache still starts at its configured entry and degrades toward the floor as it fills.
    const ggml_type type_k_entry = cparams->type_k;
    const ggml_type type_v_entry = cparams->type_v;
    if (cparams->vbr_dynamic) {
        const ggml_type price_t = llama_vbr_floor_price_type(cparams->vbr_codec, cparams->vbr_min_bits);
        // only degradable sides price at the floor: a codec rung on a side that is not
        // pin-flagged. A PINNED side (vbr_pin_k/v, or an
        // an entry outside the selected codec ladder) keeps its real cost — pricing it at the
        // floor tier would over-advertise capacity for that half. Mirrors the runtime's
        // vbr_unit_movable contract: type swappable AND side not pinned.
        cparams->type_k = common_vbr_fit_price_type(
            type_k_entry, cparams->vbr_min_bits, cparams->vbr_pin_k, cparams->vbr_codec);
        cparams->type_v = common_vbr_fit_price_type(
            type_v_entry, cparams->vbr_min_bits, cparams->vbr_pin_v, cparams->vbr_codec);
        const bool both_movable =
            !cparams->vbr_pin_k && llama_vbr_codec_contains(cparams->vbr_codec, type_k_entry) &&
            !cparams->vbr_pin_v && llama_vbr_codec_contains(cparams->vbr_codec, type_v_entry);
        LOG_INF("%s: VBR dynamic: fitting with KV priced at the %s floor tier%s\n",
                __func__, ggml_type_name(price_t),
                both_movable ? "" : " (pinned side at its own cost)");
    }

    // the auto ubatch refits from these inputs once the first fit shows what streams
    llama_model_params         mparams_in = *mparams; // the auto split mode lands here
    const llama_context_params cparams_in = *cparams;
    const std::vector<float> tensor_split_in(tensor_split, tensor_split + llama_max_devices());
    std::vector<llama_model_tensor_buft_override> tbo_in(
            tensor_buft_overrides, tensor_buft_overrides + llama_max_tensor_buft_overrides());
    const common_moe_cache_params moe_cache_in = moe_cache ? *moe_cache : common_moe_cache_params();
    const auto extra_models = common_fit_extra_model_chain(extra);
    std::vector<llama_context_params> extra_cparams_in;
    for (const common_fit_extra_model * e : extra_models) {
        extra_cparams_in.push_back(*e->cparams);
    }
    // extra contexts built with the target's ubatch inherit the chosen one at runtime, so they follow it
    auto restore_inputs = [&](uint32_t n_ubatch) {
        *mparams = mparams_in;
        *cparams = cparams_in;
        std::copy(tensor_split_in.begin(), tensor_split_in.end(), tensor_split);
        std::copy(tbo_in.begin(), tbo_in.end(), tensor_buft_overrides);
        if (moe_cache) {
            *moe_cache = moe_cache_in;
        }
        for (size_t i = 0; i < extra_models.size(); i++) {
            llama_context_params & ecp = *extra_models[i]->cparams;
            ecp = extra_cparams_in[i];
            if (ecp.n_ubatch == cparams_in.n_ubatch) {
                ecp.n_ubatch = n_ubatch;
                ecp.n_batch  = std::max(ecp.n_batch, n_ubatch);
            }
        }
        cparams->n_ubatch = n_ubatch;
        cparams->n_batch  = std::max(cparams->n_batch, n_ubatch);
    };

    // the fit targets cover the run-time scratch of the default ubatch; a larger one, whether set
    // or picked by the auto ubatch below, raises every device's target by the scratch it adds
    const uint32_t ubatch_default = llama_context_default_params().n_ubatch;
    common_fit_scratch scratch;
    bool scratch_measured = false;
    std::vector<size_t> margins_fit(margins, margins + llama_max_devices());
    std::vector<size_t> margins_ub(llama_max_devices());
    uint32_t n_rs_seq_tensor = UINT32_MAX;
    for (const common_fit_extra_model * e : extra_models) {
        n_rs_seq_tensor = std::min(n_rs_seq_tensor, e->target_n_rs_seq_tensor);
    }
    auto fit_once = [&] {
        if (mparams->split_mode == LLAMA_SPLIT_MODE_TENSOR) {
            cparams->n_rs_seq = std::min(cparams->n_rs_seq, n_rs_seq_tensor);
        }
        if (!scratch_measured && cparams->n_ubatch > ubatch_default) {
            scratch_measured = true;
            try {
                scratch = common_fit_measure_scratch(path_model, mparams, cparams, log_level);
            } catch (const std::runtime_error & e) {
                LOG_WRN("%s: scratch measurement failed, fitting without it: %s\n", __func__, e.what());
            }
        }
        uint64_t charge = 0;
        if (cparams->n_ubatch > ubatch_default) {
            const uint64_t reduce = mparams->split_mode == LLAMA_SPLIT_MODE_TENSOR ? scratch.reduce : 0;
            charge = std::max(scratch.sort(cparams->n_ubatch), scratch.sort(ubatch_default)) - scratch.sort(ubatch_default) +
                (uint64_t) (cparams->n_ubatch - ubatch_default) * reduce;
        }
        for (size_t i = 0; i < margins_ub.size(); i++) {
            margins_ub[i] = margins_fit[i] + charge;
        }
        try {
            common_params_fit_impl(path_model, mparams, cparams, tensor_split, tensor_buft_overrides,
                    moe_cache, margins_ub.data(), n_ctx_min, extra, log_level,
                    type_k_entry, type_v_entry);
            LOG_TRC("%s: successfully fit params to free device memory\n", __func__);
            return COMMON_PARAMS_FIT_STATUS_SUCCESS;
        } catch (const common_params_fit_exception & e) {
            LOG_WRN("%s: failed to fit params to free device memory: %s\n", __func__, e.what());
            return COMMON_PARAMS_FIT_STATUS_FAILURE;
        } catch (const std::runtime_error & e) {
            LOG_ERR("%s: encountered an error while trying to fit params to free device memory: %s\n", __func__, e.what());
            return COMMON_PARAMS_FIT_STATUS_ERROR;
        }
    };

    // a refit must not cost context or the MoE cache placement, nor GPU residency: fewer layers
    // offloaded, or more tensors overridden off their layer's device
    auto n_overrides = [&] {
        size_t n = 0;
        while (tensor_buft_overrides && tensor_buft_overrides[n].pattern) {
            n++;
        }
        return n;
    };
    struct fit_outcome {
        uint32_t n_ctx;
        bool     cache_fit;
        bool     cache_whole;
        int32_t  ngl;
        size_t   tbo;
    };
    // a negative n_gpu_layers (left at the default by a fit that needed no changes) means all layers
    auto ngl = [&] {
        return mparams->n_gpu_layers < 0 ? INT32_MAX : mparams->n_gpu_layers;
    };
    // share of the routed experts the projected cache holds
    auto coverage = [&] {
        return moe_cache && moe_cache->fit_expert_bytes > 0 ?
            (double) moe_cache->fit_cache_bytes / moe_cache->fit_expert_bytes : 0.0;
    };
    // a cache holding every routed expert streams nothing, which the ubatch choice relies on
    auto cache_whole = [&] {
        return moe_cache && moe_cache->fit_selected && coverage() >= 1.0;
    };
    auto outcome = [&] {
        return fit_outcome{cparams->n_ctx, moe_cache && moe_cache->fit_selected, cache_whole(), ngl(), n_overrides()};
    };
    auto loses_to = [&](const fit_outcome & o) {
        return status != COMMON_PARAMS_FIT_STATUS_SUCCESS || cparams->n_ctx < o.n_ctx ||
            (moe_cache && moe_cache->fit_selected) != o.cache_fit || (o.cache_whole && !cache_whole()) ||
            ngl() < o.ngl || n_overrides() > o.tbo;
    };

    status = fit_once();
    // tensor split decodes a model resident on several GPUs much faster than layer split, while
    // with host weights it loses; separate drafters have no tensor split rules, and it needs flash attention.
    // A layer fit that moved the experts to the host for a cache with room for (nearly) all of them
    // may only have missed residency on the layer split's compute buffers and its uneven packing,
    // so tensor split gets a try too.
    const bool cache_covers = coverage() >= 0.95;
    // an MTP context on the target model follows its placement, split mode included
    bool extras_share_model = true;
    for (const common_fit_extra_model * current : extra_models) {
        extras_share_model = extras_share_model && current->shares_model && !current->borrows_target_tensors;
    }
    if (split_mode_auto && status == COMMON_PARAMS_FIT_STATUS_SUCCESS && extras_share_model &&
            mparams->split_mode == LLAMA_SPLIT_MODE_LAYER && cparams->flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED &&
            (cache_covers || common_fit_resident_multi_gpu(path_model, mparams, cparams, log_level))) {
        const uint32_t layer_n_ctx = cparams->n_ctx;
        mparams_in.split_mode = LLAMA_SPLIT_MODE_TENSOR;
        common_fit_ubatch_stats stats;
        // measure even a failed fit, whose stats still show the MTP blocks
        auto tensor_holds = [&] {
            const bool resident = common_fit_resident_multi_gpu(path_model, mparams, cparams, log_level, &stats);
            return status == COMMON_PARAMS_FIT_STATUS_SUCCESS && cparams->n_ctx >= layer_n_ctx && resident;
        };
        bool mtp_costs = false;
        // a model that cannot load under tensor split (e.g. mixed-precision expert banks) is not retried
        bool tensor_refused = false;
        auto try_tensor = [&] {
            restore_inputs(cparams_in.n_ubatch);
            status = fit_once();
            tensor_refused = status == COMMON_PARAMS_FIT_STATUS_ERROR;
            if (tensor_refused) {
                return false;
            }
            bool holds = tensor_holds();
            // the MTP experts alone may cost residency; the draft runs them a token at a time, which the
            // host serves for a small share of the step, while the target stays tensor-sharded
            if (!holds && stats.n_draft_layers > 0 && !extra_models.empty() && !tbo_in[0].pattern) {
                const llama_model_tensor_buft_override * user_tbo = mparams_in.tensor_buft_overrides;
                common_fit_draft_experts_to_host(stats, tbo_in);
                mparams_in.tensor_buft_overrides = tensor_buft_overrides;
                restore_inputs(cparams_in.n_ubatch);
                status = fit_once();
                holds = tensor_holds();
                mtp_costs = !holds;
                if (holds) {
                    LOG_INF("%s: split mode auto: tensor split holds with the MTP experts on the host\n", __func__);
                } else {
                    tbo_in[0] = {nullptr, nullptr};
                    mparams_in.tensor_buft_overrides = user_tbo;
                }
            }
            return holds;
        };
        bool holds = try_tensor();
        // a model that only just fits may miss tensor split on the stock margin alone, and then decodes
        // at about half the speed on a layer split that streams experts, so tensor split may use a smaller one
        const size_t margin_stock = 1024u*1024*1024;
        const size_t margin_tensor = 512u*1024*1024;
        const bool margins_stock = std::all_of(margins_fit.begin(), margins_fit.end(), [&](size_t m) { return m == margin_stock; });
        if (!holds && !tensor_refused && margins_stock) {
            std::fill(margins_fit.begin(), margins_fit.end(), margin_tensor);
            holds = try_tensor();
            if (holds) {
                LOG_INF("%s: split mode auto: tensor split holds with a %zu MiB fit target\n", __func__, margin_tensor/(1024*1024));
            }
        }
        // attention layers held whole on one GPU each free the other GPUs' copies of their latent caches,
        // at a cost in decode and prefill speed, so own the fewest that hold (more owned never costs a device memory).
        // The fit checks the GPUs' total, so own them in whole rounds over the GPUs to keep every GPU's share equal.
        const int32_t n_ownable = stats.n_attn_ownable;
        if (!holds && !tensor_refused && mparams_in.n_attn_owned < 0 && n_ownable > 0) {
            const int32_t n_gpus = std::max<int32_t>(1, int32_t(common_fit_n_gpu_devices(mparams)));
            auto try_rounds = [&](int32_t k) {
                mparams_in.n_attn_owned = std::min(k*n_gpus, n_ownable);
                return try_tensor();
            };
            const int32_t n_rounds = (n_ownable + n_gpus - 1) / n_gpus;
            if (try_rounds(n_rounds)) {
                int32_t lo = 0;
                int32_t hi = n_rounds;
                bool hi_last = true;
                while (hi - lo > 1) {
                    const int32_t mid = (lo + hi) / 2;
                    hi_last = try_rounds(mid);
                    (hi_last ? hi : lo) = mid;
                }
                // the fit state is the last probe's, so re-probe hi only when the last one failed
                holds = hi_last || try_rounds(hi);
            }
            if (holds) {
                LOG_INF("%s: split mode auto: tensor split holds with %d of %d attention layers owned by one GPU each\n",
                        __func__, mparams_in.n_attn_owned, n_ownable);
            } else {
                mparams_in.n_attn_owned = -1;
            }
        }
        if (!holds && margins_stock) {
            std::fill(margins_fit.begin(), margins_fit.end(), margin_stock);
        }
        if (!holds && mtp_costs) {
            LOG_WRN("%s: split mode auto: the MTP draft costs tensor split; layer split with MTP usually "
                    "decodes slower than tensor split without it, a smaller context (-c) may keep both\n", __func__);
        }
        if (!holds) {
            LOG_INF("%s: split mode auto: tensor split loses context or residency, keeping layer split\n", __func__);
            mparams_in.split_mode = LLAMA_SPLIT_MODE_LAYER;
            restore_inputs(cparams_in.n_ubatch);
            status = fit_once();
        } else {
            LOG_INF("%s: split mode auto: the model is resident on several GPUs, using tensor split\n", __func__);
        }
    }
    const uint32_t ub0 = cparams->n_ubatch;
    if (status == COMMON_PARAMS_FIT_STATUS_SUCCESS && n_ubatch_max > ub0 && !cparams->embeddings) {
        uint32_t ub = ub0;
        bool resident = false;
        const double cached = moe_cache && moe_cache->fit_selected ?
            (double) std::min(moe_cache->fit_cache_bytes, moe_cache->fit_expert_bytes) : 0.0;
        try {
            ub = common_fit_auto_ubatch(path_model, mparams, cparams, moe_fit_active, cached, n_ubatch_max, margins_fit.data(), log_level, resident);
        } catch (const std::runtime_error & e) {
            LOG_WRN("%s: ubatch auto: measurement failed, keeping %u: %s\n", __func__, ub0, e.what());
        }
        const fit_outcome first = outcome();
        const uint64_t budget0 = cparams->vbr_vram_budget_bytes;
        // the largest ubatch whose compute buffer still leaves the first fit intact
        for (; ub > ub0; ub /= 2) {
            restore_inputs(ub);
            status = fit_once();
            bool loses = loses_to(first);
            // nor, for a resident model's smaller gain, KV fidelity: the buffer comes out of the VBR
            // budget, which must still hold the whole context at the entry tier, before any degrade
            if (!loses && resident && cparams->vbr_dynamic && cparams->vbr_vram_budget_bytes < budget0) {
                loses = (int64_t) cparams->vbr_vram_budget_bytes <
                    common_fit_vbr_kv_need(path_model, mparams, cparams, type_k_entry, type_v_entry, log_level);
            }
            if (!loses) {
                break;
            }
            LOG_INF("%s: ubatch auto: the fit at %u loses context, placement, cache coverage, GPU layers or KV budget\n", __func__, ub);
        }
        if (ub <= ub0 && cparams->n_ubatch != ub0) {
            // refit rather than restore the first fit: its override patterns live in buffers the refit reused
            LOG_INF("%s: ubatch auto: keeping %u\n", __func__, ub0);
            restore_inputs(ub0);
            status = fit_once();
        }
    }

    cparams->type_k = type_k_entry;
    cparams->type_v = type_v_entry;

    // fit-derived adverts are already floor-mix-priced (the estimators inside
    // common_params_fit_impl scale measured price-tier KV bytes by the degrade-order walk's
    // achievable mix cost) — no post-adjustment needed here

    const int64_t t1_us = llama_time_us();
    LOG_TRC("%s: fitting params to free memory took %.2f seconds\n", __func__, (t1_us - t0_us) * 1e-6);
    return status;
}

void common_memory_breakdown_print(const struct llama_context * ctx) {
    //const auto & devices = ctx->get_model().devices;
    const auto * model = llama_get_model(ctx);

    std::vector<ggml_backend_dev_t> devices;
    for (int i = 0; i < llama_model_n_devices(model); i++) {
        devices.push_back(llama_model_get_device(model, i));
    }

    llama_memory_breakdown memory_breakdown = llama_get_memory_breakdown(ctx);

    std::vector<std::array<std::string, 9>> table_data;
    table_data.reserve(devices.size());

    // same data as the table below, for --log-jsonl consumers
    common_json rows = common_json::array();
    const std::string template_header = "%s: | %s | %s   %s    %s   %s   %s   %s    %s |\n";
    const std::string template_gpu    = "%s: | %s | %s = %s + (%s = %s + %s + %s) + %s |\n";
    const std::string template_other  = "%s: | %s | %s   %s    %s = %s + %s + %s    %s |\n";

    table_data.push_back({template_header, "memory breakdown [MiB]", "total", "free", "self", "model", "context", "compute", "unaccounted"});

    constexpr size_t MiB = 1024 * 1024;
    const std::vector<std::string> desc_prefixes_strip = {"NVIDIA ", "GeForce ", "Tesla ", "AMD ", "Radeon ", "Instinct "};

    // track seen buffer types to avoid double counting:
    std::set<ggml_backend_buffer_type_t> seen_buffer_types;

    // accumulative memory breakdown for each device and for host:
    std::vector<llama_memory_breakdown_data> mb_dev(devices.size());
    llama_memory_breakdown_data              mb_host;

    for (const auto & buft_mb : memory_breakdown) {
        ggml_backend_buffer_type_t          buft = buft_mb.first;
        const llama_memory_breakdown_data & mb   = buft_mb.second;
        if (ggml_backend_buft_is_host(buft)) {
            mb_host.model   += mb.model;
            mb_host.context += mb.context;
            mb_host.compute += mb.compute;
            seen_buffer_types.insert(buft);
            continue;
        }
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
        if (dev) {
            int i_dev = -1;
            for (size_t i = 0; i < devices.size(); i++) {
                if (devices[i] == dev) {
                    i_dev = i;
                    break;
                }
            }
            if (i_dev != -1) {
                mb_dev[i_dev].model   += mb.model;
                mb_dev[i_dev].context += mb.context;
                mb_dev[i_dev].compute += mb.compute;
                seen_buffer_types.insert(buft);
                continue;
            }
        }
    }

    // print memory breakdown for each device:
    for (size_t i = 0; i < devices.size(); i++) {
        ggml_backend_dev_t dev = devices[i];
        llama_memory_breakdown_data mb = mb_dev[i];

        const std::string name = ggml_backend_dev_name(dev);
        std::string desc = ggml_backend_dev_description(dev);
        for (const std::string & prefix : desc_prefixes_strip) {
            if (desc.length() >= prefix.length() && desc.substr(0, prefix.length()) == prefix) {
                desc = desc.substr(prefix.length());
            }
        }

        size_t free, total;
        ggml_backend_dev_memory(dev, &free, &total);

        const size_t self = mb.model + mb.context + mb.compute;
        const int64_t unaccounted = static_cast<int64_t>(total) - static_cast<int64_t>(free) - static_cast<int64_t>(self);

        table_data.push_back({
            template_gpu,
            "  - " + name + " (" + desc + ")",
            std::to_string(total / MiB),
            std::to_string(free / MiB),
            std::to_string(self / MiB),
            std::to_string(mb.model / MiB),
            std::to_string(mb.context / MiB),
            std::to_string(mb.compute / MiB),
            std::to_string(unaccounted / static_cast<int64_t>(MiB))});

        rows.push_back({
            {"kind",        "device"},
            {"name",        name},
            {"description", desc},
            {"total",       total / MiB},
            {"free",        free / MiB},
            {"self",        self / MiB},
            {"model",       mb.model / MiB},
            {"context",     mb.context / MiB},
            {"compute",     mb.compute / MiB},
            {"unaccounted", unaccounted / static_cast<int64_t>(MiB)},
        });
    }

    // print memory breakdown for host:
    {
        const size_t self = mb_host.model + mb_host.context + mb_host.compute;
        table_data.push_back({
            template_other,
            "  - Host",
            "", // total
            "", // free
            std::to_string(self / MiB),
            std::to_string(mb_host.model / MiB),
            std::to_string(mb_host.context / MiB),
            std::to_string(mb_host.compute / MiB),
            ""}); // unaccounted

        rows.push_back({
            {"kind",    "host"},
            {"name",    "Host"},
            {"self",    self / MiB},
            {"model",   mb_host.model / MiB},
            {"context", mb_host.context / MiB},
            {"compute", mb_host.compute / MiB},
        });
    }

    // print memory breakdown for all remaining buffer types:
    for (const auto & buft_mb : memory_breakdown) {
        ggml_backend_buffer_type_t          buft = buft_mb.first;
        const llama_memory_breakdown_data & mb   = buft_mb.second;
        if (seen_buffer_types.count(buft) == 1) {
            continue;
        }
        const std::string name = ggml_backend_buft_name(buft);
        const size_t self = mb.model + mb.context + mb.compute;
        table_data.push_back({
            template_other,
            "  - " + name,
            "", // total
            "", // free
            std::to_string(self / MiB),
            std::to_string(mb.model / MiB),
            std::to_string(mb.context / MiB),
            std::to_string(mb.compute / MiB),
            ""}); // unaccounted

        rows.push_back({
            {"kind",    "buffer_type"},
            {"name",    name},
            {"self",    self / MiB},
            {"model",   mb.model / MiB},
            {"context", mb.context / MiB},
            {"compute", mb.compute / MiB},
        });

        seen_buffer_types.insert(buft);
    }

    for (size_t j = 1; j < table_data[0].size(); j++) {
        size_t max_len = 0;
        for (const auto & td : table_data) {
            max_len = std::max(max_len, td[j].length());
        }
        for (auto & td : table_data) {
            td[j].insert(j == 1 ? td[j].length() : 0, max_len - td[j].length(), ' ');
        }
    }
    for (const auto & td : table_data) {
        LOG_TRC(td[0].c_str(),
            __func__, td[1].c_str(), td[2].c_str(), td[3].c_str(), td[4].c_str(), td[5].c_str(),
            td[6].c_str(), td[7].c_str(), td[8].c_str());
    }

    LOG_JSON("fit_memory_breakdown", common_json({
        {"unit", "MiB"},
        {"rows", rows},
    }));
}

void common_fit_print(
        const char * path_model,
        llama_model_params * mparams,
        llama_context_params * cparams) {
    std::vector<ggml_backend_dev_t> devs;
    uint32_t hp_ngl = 0; // hparams.n_gpu_layers
    uint32_t hp_nct = 0; // hparams.n_ctx_train
    uint32_t hp_nex = 0; // hparams.n_expert

    auto dmd = common_get_device_memory_data_impl(path_model, mparams, cparams, devs, hp_ngl, hp_nct, hp_nex, GGML_LOG_LEVEL_ERROR);
    GGML_ASSERT(dmd.size() == devs.size() + 1);

    for (size_t id = 0; id < devs.size(); id++) {
        printf("%s ",  ggml_backend_dev_name(devs[id]));
        printf("%zu ", dmd[id].mb.model/1024/1024);
        printf("%zu ", dmd[id].mb.context/1024/1024);
        printf("%zu ", dmd[id].mb.compute/1024/1024);
        printf("\n");
    }

    printf("Host ");
    printf("%zu ", dmd.back().mb.model/1024/1024);
    printf("%zu ", dmd.back().mb.context/1024/1024);
    printf("%zu ", dmd.back().mb.compute/1024/1024);
    printf("\n");
}
