#pragma once

#include "llama-safetensors-importer.h"
#include "llama-safetensors-metadata.h"
#include "llama-safetensors-quant.h"

#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

class llama_safetensors_inkling2_importer final : public llama_safetensors_importer {
  public:
    llama_safetensors_inkling2_importer(
        const std::filesystem::path & model_dir,
        llama_safetensors_json config,
        llama_safetensors_io_mode io_mode);

    static bool probe(const llama_safetensors_json & config);

    gguf_context * build_metadata() const override;
    std::vector<int64_t> expert_group_sizes(const std::string & target) const override;
    bool describe(
        const std::string & target,
        ggml_type & type,
        std::array<int64_t, GGML_MAX_DIMS> & ne) const override;
    size_t tensor_capacity_hint() const override;
    void bind(const std::string & target) const override;
    bool load(const std::string & target, ggml_tensor * destination, bool check_tensor) const override;
    bool can_stream(const std::string & target) const override;
    void stream(const std::string & target, const std::function<void(const void *, size_t)> & write) const override;
    std::vector<uint8_t> materialize(
        const std::string & target,
        ggml_type target_type,
        size_t target_size) const override;
    void validate_complete() const override;

  private:
    const std::vector<std::vector<uint32_t>> & partitions(const std::string & prefix, const std::string & projection) const;
    const std::vector<uint32_t> & expert_ids(const std::string & prefix, const std::string & projection, int group) const;

    std::filesystem::path                            model_dir_;
    llama_safetensors_json                           config_;
    llama_safetensors_json                           generation_;
    llama_safetensors_tokenizer_json                 tokenizer_;
    std::optional<std::string>                       chat_template_;
    llama_safetensors_registry                       registry_;
    std::unique_ptr<llama_safetensors_quant_adapters> quant_;
    std::string                                      model_prefix_;
    bool                                             is_loop_     = false;
    uint32_t                                         n_layer_             = 0;
    uint32_t                                         n_expert_            = 0;
    uint32_t                                         n_expert_used_       = 0;
    uint32_t                                         hidden_size_         = 0;
    uint32_t                                         vocab_size_          = 0;
    uint32_t                                         vocab_size_unpadded_ = 0;
    uint32_t                                         loop_start_          = 0;
    uint32_t                                         loop_end_            = 0;
    std::vector<bool>                                is_swa_;
    mutable std::mutex                               partitions_mutex_;
    mutable std::map<std::string, std::vector<std::vector<uint32_t>>> partitions_;
};

class llama_safetensors_inkling2_dspark_importer final : public llama_safetensors_importer {
  public:
    llama_safetensors_inkling2_dspark_importer(
        const std::filesystem::path & mtp_path,
        llama_safetensors_json config,
        llama_safetensors_io_mode io_mode);

    static bool probe(const llama_safetensors_json & config);

    gguf_context * build_metadata() const override;
    bool describe(
        const std::string & target,
        ggml_type & type,
        std::array<int64_t, GGML_MAX_DIMS> & ne) const override;
    size_t tensor_capacity_hint() const override;
    void bind(const std::string & target) const override;
    bool load(const std::string & target, ggml_tensor * destination, bool check_tensor) const override;
    std::vector<uint8_t> materialize(
        const std::string & target,
        ggml_type target_type,
        size_t target_size) const override;
    void validate_complete() const override;

  private:
    std::filesystem::path      mtp_path_;
    llama_safetensors_json     config_;
    llama_safetensors_json     mtp_config_;
    llama_safetensors_registry registry_;
    uint32_t                   n_layer_     = 0;
    uint32_t                   hidden_size_ = 0;
    uint32_t                   markov_rank_ = 0;
    uint32_t                   vocab_size_  = 0;
    uint32_t                   block_size_  = 0;
    std::vector<uint32_t>      target_layers_;
};
