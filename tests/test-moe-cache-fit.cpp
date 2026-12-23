#include "fit.h"
#include "fit-internal.h"
#include "../ggml/src/ggml-backend-moe-cache.h"

#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

static int failures = 0;

static void expect(bool condition, const char * message) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        failures++;
    }
}

static common_moe_cache_fit_shape_input shape(
        enum ggml_type type,
        size_t expert_size,
        size_t tensor_bytes,
        size_t scratch_bytes,
        size_t pool_bytes,
        bool cacheable = true) {
    return {type, expert_size, tensor_bytes, scratch_bytes, pool_bytes, cacheable};
}

int main() {
    constexpr size_t MiB = 1024*1024;

    {
        expect(common_fit_physical_memory({}).total() == 0,
                "ordinary devices must not gain a second physical charge");
        const auto symmetric = common_fit_physical_memory({{1, 2, 3, 1, 1}, {1, 2, 3, 1, 1}});
        expect(symmetric.model == 2 && symmetric.context == 4 && symmetric.compute == 6 &&
                symmetric.context_fixed == 2 && symmetric.context_vbr_managed == 2 && symmetric.total() == 12,
                "physical buffers must count once per child; context subsets are not extra allocations");
        const auto skewed = common_fit_physical_memory({{1, 8, 2, 3, 5}, {2, 4, 7, 1, 3}});
        expect(skewed.model == 4 && skewed.context == 16 && skewed.compute == 14 &&
                skewed.context_fixed == 6 && skewed.context_vbr_managed == 10,
                "a less loaded peer must not hide the peak child allocation");

        ggml_backend_load_all();
        const auto cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        expect(cpu != nullptr, "CPU backend is needed for Meta identity test");
        if (cpu) {
            const auto mirrored = [](const ggml_tensor *, void *) -> ggml_backend_meta_split_state {
                return { GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1 };
            };
            int model_a = 0, model_b = 0;
            ggml_backend_dev_t children[] = {cpu, cpu};
            const auto a = ggml_backend_meta_device(children, 2, mirrored, &model_a);
            const auto b = ggml_backend_meta_device(children, 2, mirrored, &model_b);
            expect(a != b && common_fit_same_devices({a}, {b}),
                    "distinct dry-model Meta handles must match the same ordered inventory");
            expect(common_fit_extra_device_scale(a, b) == 1,
                    "a separately loaded tensor draft must retain its balanced-equivalent charge");
            expect(common_fit_extra_device_scale(a, cpu) == 2,
                    "a pinned child draft must charge its full footprint on every target shard");
            expect(common_fit_extra_device_scale(cpu, cpu) == 1 &&
                    common_fit_extra_device_scale(cpu, a) == 0,
                    "ordinary device accounting is unchanged and cannot absorb an extra Meta device");
            expect(!common_fit_same_devices({a}, {cpu}) && !common_fit_same_devices({a}, {a, b}),
                    "different device topology must not match");
            const auto gpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
            if (gpu) {
                ggml_backend_dev_t forward[] = {cpu, gpu}, reverse[] = {gpu, cpu};
                const auto f = ggml_backend_meta_device(forward, 2, mirrored, &model_a);
                const auto r = ggml_backend_meta_device(reverse, 2, mirrored, &model_b);
                expect(!common_fit_same_devices({f}, {r}), "child order is part of fit device identity");
                expect(common_fit_extra_device_scale(f, gpu) == 2 &&
                        common_fit_extra_device_scale(r, gpu) == 2,
                        "a draft pinned to either child must be counted without averaging");
                expect(common_fit_extra_device_scale(a, gpu) == 0 &&
                        common_fit_extra_device_scale(cpu, gpu) == 0,
                        "non-member GPUs must remain outside the target fit authority");
            }
        }
    }

    expect(common_fit_extra_context_size(8192, 2, true, 0, 2048) == 2048 &&
           common_fit_extra_context_size(8192, 2, true, 6144, 2048) == 2048 &&
           common_fit_extra_context_size(513, 2, true, 0, 2048) == 1024,
           "MTP cap applies to both fixed and realized shared draft sizes without increasing either");
    expect(common_fit_extra_context_size(8192, 2, true, 0) == 8192,
            "implicit MTP fit must cover all target streams");
    expect(common_fit_extra_context_size(8192, 2, false, 0) == 8192,
            "ordinary draft fit must continue following total target context");
    expect(common_fit_extra_context_size(8192, 2, true, 6144) == 6144,
            "explicit draft context must remain fixed during fit");
    expect(common_fit_extra_context_size(8192, 0, true, 0) == 8192,
            "missing stream inventory must fail closed to one stream");
    expect(common_fit_extra_context_size(513, 2, true, 0) == 1024,
            "implicit MTP fit must cover per-stream target padding");
    expect(common_fit_extra_context_size(1025, 3, true, 0) == 1536,
            "implicit MTP fit must mirror division before padding with odd stream counts");
    expect(common_fit_extra_context_size(513, 1, true, 0) == 768,
            "implicit unified MTP fit must mirror target context padding");

    {
        llama_model_params probe_mparams = llama_model_default_params();
        llama_context_params probe_cparams[5] = {
            llama_context_default_params(), llama_context_default_params(),
            llama_context_default_params(), llama_context_default_params(),
            llama_context_default_params(),
        };
        const common_fit_extra_model changing = {
            "changing", &probe_mparams, &probe_cparams[4], false,
            true, 0, nullptr, false,
        };
        const common_fit_extra_model borrowed = {
            "borrowed", &probe_mparams, &probe_cparams[3], false,
            false, 2048, &changing, false, true,
        };
        const common_fit_extra_model optional_missing = {
            "optional", &probe_mparams, &probe_cparams[2], true,
            true, 0, &borrowed, true,
        };
        const common_fit_extra_model shared = {
            "shared", &probe_mparams, &probe_cparams[1], true,
            true, 0, &optional_missing, false,
        };
        const common_fit_extra_model fixed = {
            "fixed", &probe_mparams, &probe_cparams[0], false,
            false, 1024, &shared, false,
        };
        const common_fit_extra_cache_probe_result result = common_fit_extra_cache_probe(
            &fixed,
            {8192, 12288}, 2,
            {
                // A fixed external context is measured once and retained.
                {true, {100, 200}},
                // A target-shared MTP context is remeasured for every candidate placement.
                {true, {10, 20}},
                // Missing native MTP is an optional zero contribution.
                {false, {1000, 2000}},
                // A compact sidecar with borrowed target tensors must be
                // remeasured for every candidate placement even at fixed n_ctx.
                {true, {3, 4}},
                // A non-shared context still refreshes when its inherited size changes.
                {true, {1, 2}},
            });
        expect(result.success, "linked required and optional extras should aggregate");
        expect(result.measurement_counts == std::vector<size_t>({1, 2, 1, 2, 2}),
                "fixed extras should cache while shared/borrowed/size-changing extras refresh and missing optional extras retire");
        expect(result.aggregate_bytes_by_device == std::vector<size_t>({27762, 27874}),
                "linked extras should sum every device and host-style destination exactly once");

        llama_context_params required_cparams = llama_context_default_params();
        const common_fit_extra_model required = {
            "required", &probe_mparams, &required_cparams, false,
            false, 1024, nullptr, false,
        };
        const common_fit_extra_cache_probe_result required_missing = common_fit_extra_cache_probe(
            &required, {8192}, 2, {{false, {1, 2}}});
        expect(!required_missing.success,
                "a missing required extra must fail instead of being treated as optional");
    }

    expect(ggml_moe_cache_effective_reserve_bytes(0, 3*MiB, MiB) == MiB &&
            ggml_moe_cache_effective_reserve_bytes(0, 3*MiB, 3*MiB) == 3*MiB,
            "automatic runtime reserve must remain per-device");
    expect(ggml_moe_cache_effective_reserve_bytes(1, 2*MiB, MiB) == 2*MiB &&
            ggml_moe_cache_effective_reserve_bytes(1, 2*MiB, 3*MiB) == 2*MiB,
            "explicit runtime reserve must remain uniform");

    const std::vector<common_moe_cache_fit_shape_input> one_pool = {
        shape(GGML_TYPE_Q4_0, MiB, 128*MiB, MiB/4, MiB),
    };

    {
        const std::vector<common_moe_cache_fit_device_input> devices = {
            {0, 860, 10*(int64_t)MiB, 2*MiB},
            {1, 860, 10*(int64_t)MiB, 2*MiB},
        };
        const common_moe_cache_fit_result result = common_moe_cache_plan_fit(
                devices, one_pool, MiB, 4*MiB, 2);
        expect(result.feasible, "two devices should satisfy the pool floor");
        expect(result.devices.size() == 2, "two physical devices should remain distinct");
        expect(result.minimum_device_bytes == 5*MiB/4, "scratch and pool bytes should be combined");
        expect(result.cache_bytes == 8*MiB, "fixed budget should cap each device");
    }

    {
        const std::vector<common_moe_cache_fit_device_input> devices = {
            {0, 860, 10*(int64_t)MiB, 0, MiB},
            {1, 860, 10*(int64_t)MiB, 0, 3*MiB},
        };
        const common_moe_cache_fit_result result = common_moe_cache_plan_fit(
                devices, one_pool, 0, 0, 2);
        expect(result.feasible, "heterogeneous automatic reserves should remain per-device");
        expect(result.devices.size() == 2, "heterogeneous reserve devices should remain distinct");
        expect(result.devices[0].cache_bytes == 9*MiB,
                "small device should retain its one-MiB automatic reserve");
        expect(result.devices[1].cache_bytes == 7*MiB,
                "large device should retain its three-MiB automatic reserve");

        const common_moe_cache_fit_result explicit_result = common_moe_cache_plan_fit(
                {{0, 860, 10*(int64_t)MiB, 0}, {1, 860, 10*(int64_t)MiB, 0}},
                one_pool, 2*MiB, 0, 2);
        expect(explicit_result.feasible &&
                explicit_result.devices[0].cache_bytes == 8*MiB &&
                explicit_result.devices[1].cache_bytes == 8*MiB,
                "explicit reserve should remain uniform across devices");
    }

    {
        const size_t minimum = 5*MiB/4;
        const std::vector<common_moe_cache_fit_device_input> exact = {
            {0, 860, (int64_t)(2*MiB + MiB + minimum), 2*MiB},
        };
        const common_moe_cache_fit_result at_boundary = common_moe_cache_plan_fit(
                exact, one_pool, MiB, 0, 1);
        expect(at_boundary.feasible, "a cache equal to the complete pool floor should be usable");
        expect(at_boundary.cache_bytes == minimum, "the pool boundary should preserve all available bytes");

        std::vector<common_moe_cache_fit_device_input> below = exact;
        below[0].free_bytes--;
        expect(!common_moe_cache_plan_fit(below, one_pool, MiB, 0, 1).feasible,
                "one byte below the pool floor should be rejected");
    }

    {
        const std::vector<common_moe_cache_fit_device_input> devices = {
            {0, 860, 12*(int64_t)MiB, 0},
        };
        const common_moe_cache_fit_result result = common_moe_cache_plan_fit(
                devices, one_pool, 0, 0, 1, 8*MiB);
        expect(result.feasible, "an automatic slab floor should be usable at its boundary");
        expect(result.minimum_device_bytes == 8*MiB + MiB/4,
                "the automatic slab floor should replace a smaller pool inventory");

        std::vector<common_moe_cache_fit_device_input> below = devices;
        below[0].free_bytes = (int64_t)result.minimum_device_bytes - 1;
        expect(!common_moe_cache_plan_fit(below, one_pool, 0, 0, 1, 8*MiB).feasible,
                "one byte below the automatic slab floor should be rejected");
    }

    {
        const std::vector<common_moe_cache_fit_device_input> aliases = {
            {7, 860, 10*(int64_t)MiB, 2*MiB},
            {7, 750, 10*(int64_t)MiB, 3*MiB},
        };
        const common_moe_cache_fit_result result = common_moe_cache_plan_fit(
                aliases, one_pool, MiB, 0, 1);
        expect(result.feasible, "one physical device represented by aliases should be usable once");
        expect(result.devices.size() == 1, "logical aliases should be deduplicated");
        expect(result.devices[0].cache_bytes == 4*MiB, "aliases must not duplicate physical free memory");
        expect(result.devices[0].compute_capability == 750, "alias policy should use the conservative capability");
        expect(!common_moe_cache_plan_fit(aliases, one_pool, MiB, 0, 2).feasible,
                "aliases must not satisfy a two-device hardware policy");
    }

    {
        const std::vector<common_moe_cache_fit_shape_input> mixed = {
            shape(GGML_TYPE_Q4_0, MiB, 100*MiB, MiB, 2*MiB),
            shape(GGML_TYPE_Q4_0, MiB, 100*MiB, MiB/2, 3*MiB),
            shape(GGML_TYPE_Q8_0, 2*MiB, 100*MiB, MiB/2, 4*MiB),
        };
        const std::vector<common_moe_cache_fit_device_input> devices = {
            {0, 860, 10*(int64_t)MiB, MiB},
        };
        const common_moe_cache_fit_result result = common_moe_cache_plan_fit(devices, mixed, MiB, 0, 1);
        expect(result.feasible, "mixed complete pool shapes should be usable");
        expect(result.minimum_device_bytes == 8*MiB,
                "duplicate pool shapes should use their maximum floor instead of summing");
        expect(result.expert_bytes == 300*MiB, "all routed expert bytes should be inventoried");

        std::vector<common_moe_cache_fit_shape_input> unsupported = mixed;
        unsupported[2].cacheable = false;
        expect(!common_moe_cache_plan_fit(devices, unsupported, MiB, 0, 1).feasible,
                "partially unsupported routed weights should reject global cache placement");
    }

    {
        const std::vector<common_moe_cache_fit_device_input> devices = {
            {0, 860, 128*(int64_t)MiB, 0},
        };
        const std::vector<common_moe_cache_fit_shape_input> aggregated = {
            shape(GGML_TYPE_Q4_0, MiB, 16*MiB, MiB/4, 64*MiB),
            shape(GGML_TYPE_Q4_0, MiB, 49*MiB, MiB/2, 64*MiB),
        };
        const common_moe_cache_fit_result result = common_moe_cache_plan_fit(
                devices, aggregated, 0, 0, 1);
        expect(result.feasible, "small tensors should satisfy a shared pool floor in aggregate");
        expect(result.minimum_device_bytes == 64*MiB + MiB/2,
                "an aggregate pool should retain its largest scratch requirement");

        const std::vector<common_moe_cache_fit_shape_input> underfilled = {
            aggregated.front(),
        };
        expect(!common_moe_cache_plan_fit(devices, underfilled, 0, 0, 1).feasible,
                "a shape with too few aggregate entries should remain ineligible");
    }

    {
        const std::vector<common_moe_cache_fit_device_input> devices = {
            {0, 860, 16*(int64_t)MiB, MiB},
        };
        const std::vector<common_moe_cache_fit_shape_input> tensor_overflow = {
            shape(GGML_TYPE_Q4_0, MiB, std::numeric_limits<size_t>::max(), 0, MiB),
            shape(GGML_TYPE_Q4_0, MiB, 1, 0, MiB),
        };
        expect(!common_moe_cache_plan_fit(devices, tensor_overflow, MiB, 0, 1).feasible,
                "expert inventory overflow should fail closed");

        const std::vector<common_moe_cache_fit_shape_input> pool_overflow = {
            shape(GGML_TYPE_Q4_0, MiB, MiB, std::numeric_limits<size_t>::max(), 1),
        };
        expect(!common_moe_cache_plan_fit(devices, pool_overflow, MiB, 0, 1).feasible,
                "pool inventory overflow should fail closed");

        const std::vector<common_moe_cache_fit_device_input> used_overflow = {
            {0, 860, std::numeric_limits<int64_t>::max(), (size_t)std::numeric_limits<int64_t>::max()},
            {0, 860, std::numeric_limits<int64_t>::max(), 1},
        };
        expect(!common_moe_cache_plan_fit(used_overflow, one_pool, MiB, 0, 1).feasible,
                "aliased projected usage overflow should fail closed");
    }

    expect(!common_moe_cache_plan_fit({}, one_pool, MiB, 0, 1).feasible,
            "an empty eligible device set should be rejected");

    if (failures != 0) {
        std::fprintf(stderr, "%d MoE cache fit tests failed\n", failures);
        return 1;
    }
    std::printf("MoE cache fit tests passed\n");
    return 0;
}
