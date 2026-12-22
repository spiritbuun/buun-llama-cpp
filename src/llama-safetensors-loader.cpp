#include "llama-safetensors.h"

#include "llama-safetensors-importer.h"
#include "llama-safetensors-tensor.h"
#include "llama-impl.h"
#include "llama-safetensors-qwen3.h"
#include "llama-safetensors-qwen35.h"
#include "llama-safetensors-qwen4exp.h"
#include "llama-fitq.h"
#include "llama-safetensors-deepseek4.h"
#include "llama-safetensors-glm5next.h"
#include "llama-safetensors-inkling2.h"
#include "llama-safetensors-muse-glimmer.h"
#include "llama-safetensors-nemochonk.h"
#include "llama-model-source.h"
#include "llama-repack-cache.h"
#include "llama.h"

#include "ggml-backend.h"
#include "gguf.h"

#include <array>
#include <chrono>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using importer_probe = bool (*)(const llama_safetensors_json &);
using importer_create = std::unique_ptr<llama_safetensors_importer> (*)(
    const std::filesystem::path &, const llama_safetensors_json &, llama_safetensors_io_mode);

struct importer_registration {
    const char *    name;
    importer_probe  probe;
    importer_create create;
};

std::unique_ptr<llama_safetensors_importer> create_qwen35_importer(
        const std::filesystem::path & model_dir,
        const llama_safetensors_json & config,
        llama_safetensors_io_mode io_mode) {
    return std::make_unique<llama_safetensors_qwen35_importer>(model_dir, config, io_mode);
}

std::unique_ptr<llama_safetensors_importer> create_qwen3_importer(
        const std::filesystem::path & model_dir,
        const llama_safetensors_json & config,
        llama_safetensors_io_mode io_mode) {
    return std::make_unique<llama_safetensors_qwen3_importer>(model_dir, config, io_mode);
}

std::unique_ptr<llama_safetensors_importer> create_qwen4exp_importer(
        const std::filesystem::path & model_dir,
        const llama_safetensors_json & config,
        llama_safetensors_io_mode io_mode) {
    return std::make_unique<llama_safetensors_qwen4exp_importer>(model_dir, config, io_mode);
}

std::unique_ptr<llama_safetensors_importer> create_deepseek4_importer(
        const std::filesystem::path & model_dir,
        const llama_safetensors_json & config,
        llama_safetensors_io_mode io_mode) {
    return std::make_unique<llama_safetensors_deepseek4_importer>(model_dir, config, io_mode);
}

std::unique_ptr<llama_safetensors_importer> create_glm5next_importer(
        const std::filesystem::path & model_dir,
        const llama_safetensors_json & config,
        llama_safetensors_io_mode io_mode) {
    return std::make_unique<llama_safetensors_glm5next_importer>(model_dir, config, io_mode);
}

std::unique_ptr<llama_safetensors_importer> create_inkling2_importer(
        const std::filesystem::path & model_dir,
        const llama_safetensors_json & config,
        llama_safetensors_io_mode io_mode) {
    return std::make_unique<llama_safetensors_inkling2_importer>(model_dir, config, io_mode);
}

std::unique_ptr<llama_safetensors_importer> create_muse_glimmer_importer(
        const std::filesystem::path & model_dir,
        const llama_safetensors_json & config,
        llama_safetensors_io_mode io_mode) {
    return std::make_unique<llama_safetensors_muse_glimmer_importer>(model_dir, config, io_mode);
}

std::unique_ptr<llama_safetensors_importer> create_nemochonk_importer(
        const std::filesystem::path & model_dir,
        const llama_safetensors_json & config,
        llama_safetensors_io_mode io_mode) {
    return std::make_unique<llama_safetensors_nemochonk_importer>(model_dir, config, io_mode);
}

std::unique_ptr<llama_safetensors_importer> select_importer(
        const std::filesystem::path & model_dir,
        llama_safetensors_io_mode io_mode) {
    if (std::filesystem::is_regular_file(model_dir) && model_dir.extension() == ".safetensors") {
        const llama_safetensors_json config = llama_safetensors_read_model_config(model_dir.parent_path());
        if (llama_safetensors_inkling2_dspark_importer::probe(config)) {
            return std::make_unique<llama_safetensors_inkling2_dspark_importer>(model_dir, config, io_mode);
        }
        throw std::runtime_error(
            "unsupported single-file safetensors draft model '" + model_dir.string() + "'");
    }
    const llama_safetensors_json config = llama_safetensors_read_model_config(model_dir);
    if (auto fitq_path = llama_fitq_find_in_dir(model_dir)) {
        if (llama_safetensors_qwen4exp_importer::probe(config)) {
            return std::make_unique<llama_fitq_qwen4exp_importer>(model_dir, *fitq_path, config);
        }
        if (llama_safetensors_muse_glimmer_importer::probe(config)) {
            return std::make_unique<llama_fitq_muse_glimmer_importer>(model_dir, *fitq_path, config);
        }
        throw std::runtime_error("FITQ checkpoint in '" + model_dir.string() + "' uses an unsupported architecture");
    }
    static constexpr std::array<importer_registration, 8> importers = { {
        { "qwen3", llama_safetensors_qwen3_importer::probe, create_qwen3_importer },
        { "qwen3_5", llama_safetensors_qwen35_importer::probe, create_qwen35_importer },
        { "qwen4_exp", llama_safetensors_qwen4exp_importer::probe, create_qwen4exp_importer },
        { "deepseek_v4", llama_safetensors_deepseek4_importer::probe, create_deepseek4_importer },
        { "glm5_next", llama_safetensors_glm5next_importer::probe, create_glm5next_importer },
        { "inkling2", llama_safetensors_inkling2_importer::probe, create_inkling2_importer },
        { "muse_glimmer", llama_safetensors_muse_glimmer_importer::probe, create_muse_glimmer_importer },
        { "nemochonk", llama_safetensors_nemochonk_importer::probe, create_nemochonk_importer },
    } };

    const importer_registration * match = nullptr;
    for (const importer_registration & candidate : importers) {
        if (!candidate.probe(config)) {
            continue;
        }
        if (match != nullptr) {
            throw std::runtime_error(
                "ambiguous native safetensors architecture: both '" + std::string(match->name) +
                "' and '" + candidate.name + "' matched");
        }
        match = &candidate;
    }
    if (match == nullptr) {
        const std::string model_type = config.value("model_type", std::string("<missing>"));
        const std::string architectures = config.contains("architectures") ?
            config.at("architectures").dump() : "<missing>";
        const std::string quant_method = config.contains("quantization_config") &&
                config.at("quantization_config").is_object() ?
            config.at("quantization_config").value("quant_method", std::string("<missing>")) : "<missing>";
        throw std::runtime_error(
            "unsupported native safetensors architecture in '" + model_dir.string() +
            "' (model_type=" + model_type + ", architectures=" + architectures +
            ", quant_method=" + quant_method + ")");
    }
    return match->create(model_dir, config, io_mode);
}

llama_safetensors_io_mode source_io_mode(llama_load_mode load_mode) {
    switch (load_mode) {
        case LLAMA_LOAD_MODE_AUTO:
        case LLAMA_LOAD_MODE_MMAP:
        case LLAMA_LOAD_MODE_MMAP_MLOCK:
            return llama_safetensors_io_mode::MMAP;
        case LLAMA_LOAD_MODE_DIRECT_IO:
            return llama_safetensors_io_mode::DIRECT;
        case LLAMA_LOAD_MODE_NONE:
        case LLAMA_LOAD_MODE_MLOCK:
            return llama_safetensors_io_mode::BUFFERED;
    }
    throw std::runtime_error("unknown model load mode");
}

}  // namespace

llama_safetensors_json llama_safetensors_read_model_config(const std::filesystem::path & model_dir) {
    const auto cfg_path = std::filesystem::is_regular_file(model_dir / "config.json")
        ? (model_dir / "config.json")
        : (model_dir / "params.json");
    llama_safetensors_json config = llama_safetensors_read_json(cfg_path);
    const auto inc_quant_path = model_dir / "quantization_config.json";
    if (!config.contains("quantization_config") && std::filesystem::is_regular_file(inc_quant_path)) {
        llama_safetensors_json quant = llama_safetensors_read_json(inc_quant_path);
        if (!quant.is_object() || quant.empty()) {
            throw std::runtime_error("quantization_config.json must contain a non-empty object");
        }
        config["quantization_config"] = std::move(quant);
    }
    const auto hf_quant_path = model_dir / "hf_quant_config.json";
    if (!config.contains("quantization_config") && std::filesystem::is_regular_file(hf_quant_path)) {
        const llama_safetensors_json hf_quant = llama_safetensors_read_json(hf_quant_path);
        if (hf_quant.contains("quantization") && hf_quant.at("quantization").is_object()) {
            llama_safetensors_json quant = hf_quant.at("quantization");
            quant["quant_method"] = "modelopt";
            if (hf_quant.contains("producer")) {
                quant["producer"] = hf_quant.at("producer");
            }
            config["quantization_config"] = std::move(quant);
        }
    }
    const auto quanto_map_path = model_dir / "quanto_qmap.json";
    if (std::filesystem::is_regular_file(quanto_map_path)) {
        if (config.contains("quantization_config")) {
            throw std::runtime_error(
                "native safetensors model contains both quantization_config and quanto_qmap.json");
        }
        llama_safetensors_json quanto_map = llama_safetensors_read_json(quanto_map_path);
        if (!quanto_map.is_object() || quanto_map.empty()) {
            throw std::runtime_error("quanto_qmap.json must contain a non-empty object");
        }
        config["quantization_config"] = {
            { "quant_method", "quanto" },
            { "quantization_map", std::move(quanto_map) },
        };
    }
    return config;
}

gguf_context * llama_safetensors_load_metadata(const std::filesystem::path & model_dir) {
    return select_importer(model_dir, llama_safetensors_io_mode::BUFFERED)->build_metadata();
}

llama_model * llama_model_load_from_safetensors_dir(
        const std::filesystem::path & model_dir, llama_model_params params) {
    // Capture before opening import sources; reject a replacement during import.
    std::unique_ptr<llama_repack_cache> cache;
    if (params.repack_cache && *params.repack_cache) {
        cache = std::make_unique<llama_repack_cache>(model_dir, params.repack_cache);
    }
    std::unique_ptr<llama_safetensors_importer> importer = select_importer(model_dir, source_io_mode(params.load_mode));
    if (cache) cache->validate_source();
    std::unique_ptr<gguf_context, decltype(&gguf_free)> metadata(importer->build_metadata(), gguf_free);

    class safetensors_source final : public llama_model_tensor_source {
      public:
        safetensors_source(
                std::unique_ptr<llama_safetensors_importer> importer,
                bool check_tensors, const std::filesystem::path & model_dir,
                const llama_repack_cache * cache) :
            importer_(std::move(importer)), check_tensors_(check_tensors), model_dir_(model_dir), cache_(cache) {}

        std::vector<int64_t> expert_group_sizes(const std::string & name) const override {
            return importer_->expert_group_sizes(name);
        }

        bool describe(
                const std::string & canonical_name,
                ggml_type & type,
                std::array<int64_t, GGML_MAX_DIMS> & ne) const override {
            return importer_->describe(canonical_name, type, ne);
        }

        size_t tensor_capacity_hint() const override {
            return importer_->tensor_capacity_hint();
        }

        void bind(const std::string & canonical_name) const override {
            ++targets_[canonical_name].bound;
            importer_->bind(canonical_name);
        }

        std::optional<llama_model_tensor_file_region> file_region(const ggml_tensor * tensor) const override {
            return importer_->file_region(tensor);
        }

        bool can_prepare_file(const ggml_tensor * tensor) const override {
            return llama_file::TEMP_SUPPORTED && importer_->can_stream(tensor->name);
        }

        std::unique_ptr<llama_file> prepare_file(
                const ggml_tensor * tensor, const std::function<void()> & poll) const override {
            poll();
            if (cache_) {
                std::string layout = std::string(tensor->name) + ":" + ggml_type_name(tensor->type);
                for (auto dim : tensor->ne) layout += ":" + std::to_string(dim);
                return cache_->get(layout, ggml_nbytes(tensor), check_tensors_, poll,
                                   [&](const auto & write) { importer_->stream(tensor->name, write); });
            }
            const char * cache = std::getenv("LLAMA_CACHE");
            const auto directory = cache && *cache ? std::filesystem::path(cache) : model_dir_;
            if (cache && *cache) std::filesystem::create_directories(directory);
            auto file = llama_file::create_temp(directory.string());
            size_t written = 0;
            size_t unsynced = 0;
            const size_t expected = ggml_nbytes(tensor);
            LLAMA_LOG_INFO("%s: preparing %s (%.2f MiB) in %s\n", __func__, tensor->name,
                           expected / (1024.0 * 1024.0), directory.string().c_str());
            importer_->stream(tensor->name, [&](const void * data, size_t size) {
                poll();
                if (size > expected - written) throw std::runtime_error("prepared tensor exceeds destination");
                if (size) file->write_raw(data, size);
                written += size;
                unsynced += size;
                // Bounded staging alone does not bound dirty page-cache memory.
                // Drain the disposable file periodically so a low-RAM process
                // can reclaim its clean pages while preparing a large table.
                if (unsynced >= 64 * 1024 * 1024) {
                    file->sync_write();
                    unsynced = 0;
                }
            });
            if (written != expected) throw std::runtime_error("prepared tensor is incomplete");
            file->finish_write();
            return file;
        }

        void load(ggml_tensor * tensor, bool mapped) const override {
            const std::string canonical_name = tensor->name;
            auto target = targets_.find(canonical_name);
            if (target == targets_.end()) {
                throw std::runtime_error("loading unbound safetensors target '" + canonical_name + "'");
            }
            if (target->second.loaded >= target->second.bound) {
                throw std::runtime_error("excess safetensors target load for '" + canonical_name + "'");
            }
            ++target->second.loaded;
            if (mapped) {
                if (check_tensors_ && !ggml_validate_row_data(tensor->type, tensor->data, ggml_nbytes(tensor))) {
                    throw std::runtime_error("tensor '" + canonical_name + "' has invalid data");
                }
                return;
            }
            const auto t_start = std::chrono::steady_clock::now();
            const auto log_slow = [&](const char * path) {
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
                if (ms >= 500.0) {
                    LLAMA_LOG_DEBUG("%s: %s %s %.1f MiB in %.0f ms (%.2f GB/s)\n", __func__, path, canonical_name.c_str(),
                                    ggml_nbytes(tensor) / (1024.0 * 1024.0), ms, ggml_nbytes(tensor) / ms / 1e6);
                }
            };
            if (importer_->load(canonical_name, tensor, check_tensors_)) {
                log_slow("direct");
                return;
            }
            std::vector<uint8_t> data = importer_->materialize(
                tensor->name, tensor->type, ggml_nbytes(tensor));
            if (check_tensors_ && !ggml_validate_row_data(tensor->type, data.data(), data.size())) {
                throw std::runtime_error(std::string("tensor '") + tensor->name + "' has invalid data");
            }
            llama_safetensors_tensor_set_parallel(tensor, data.data(), 0, data.size());
            log_slow("materialize");
        }

        void validate_complete() const override {
            if (cache_) cache_->validate_source();
            for (const auto & [name, target] : targets_) {
                if (target.loaded != target.bound) {
                    throw std::runtime_error("described safetensors target was not loaded: '" + name + "'");
                }
            }
            importer_->validate_complete();
        }

      private:
        struct target_state {
            size_t bound  = 0;
            size_t loaded = 0;
        };

        std::unique_ptr<llama_safetensors_importer> importer_;
        bool check_tensors_;
        std::filesystem::path model_dir_;
        const llama_repack_cache * cache_;
        mutable std::unordered_map<std::string, target_state> targets_;
    };
    safetensors_source source(std::move(importer), params.check_tensors, model_dir, cache.get());

    return llama_model_init_from_source(metadata.get(), &source, params);
}
