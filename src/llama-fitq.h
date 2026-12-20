#pragma once

#include "llama-safetensors.h"
#include "llama-safetensors-importer.h"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

// Check whether `model_dir` contains a unique `*.fitq` file (returns its path, or nullopt if none).
std::optional<std::filesystem::path> llama_fitq_find_in_dir(const std::filesystem::path & model_dir);

struct llama_fitq_part {
    uint64_t offset = 0; // relative to payload data_begin
    uint64_t nbytes = 0;
};

enum class llama_fitq_kind {
    PACKED,
    PLAIN8,
    INT8ROW,
    PACKEDROW,
    EXACT,
    SIGNS,
};

struct llama_fitq_record {
    std::string name;
    llama_fitq_kind kind = llama_fitq_kind::EXACT;
    std::vector<uint64_t> shape;
    uint8_t code = 7;          // enum ggml_fitq_code
    float unit = 1.0f;
    uint32_t rot_in = 1;
    uint32_t rot_out = 1;
    std::string sign_in;       // name of a SIGNS record, or empty
    llama_safetensors_dtype dtype = llama_safetensors_dtype::BF16;
    std::unordered_map<std::string, llama_fitq_part> parts;
};

// Read-only memory-mapped FITQ 1.0 container (.fitq file).
class llama_fitq_file {
  public:
    static llama_fitq_file open(const std::filesystem::path & path);

    const std::filesystem::path & path() const { return path_; }
    const llama_fitq_record * find(const std::string & name) const;
    const std::vector<llama_fitq_record> & records() const { return records_; }
    const uint8_t * part_data(const llama_fitq_record & rec, const std::string & part_name, uint64_t * nbytes_out = nullptr) const;

  private:
    std::filesystem::path path_;
    std::unique_ptr<llama_file> file_;
    std::unique_ptr<llama_mmap> mmap_;
    const uint8_t * payload_ = nullptr;
    uint64_t payload_size_ = 0;
    std::vector<llama_fitq_record> records_;
    std::unordered_map<std::string, size_t> index_;
};

// Direct source adapter for Qwen4-MoE / Qwen4-Exp models stored in FITQ 1.0 format.
class llama_fitq_qwen4exp_importer final : public llama_safetensors_importer {
  public:
    llama_fitq_qwen4exp_importer(
        const std::filesystem::path & model_dir,
        const std::filesystem::path & fitq_path,
        llama_safetensors_json config);

    gguf_context * build_metadata() const override;
    bool describe(
        const std::string & target_name,
        ggml_type & type,
        std::array<int64_t, GGML_MAX_DIMS> & ne) const override;
    size_t tensor_capacity_hint() const override;
    void bind(const std::string & target_name) const override;
    bool load(const std::string & target_name, ggml_tensor * destination, bool check_tensor) const override;
    std::vector<uint8_t> materialize(
        const std::string & target_name, ggml_type target_type, size_t target_size) const override;
    void validate_complete() const override;

  private:
    std::filesystem::path model_dir_;
    llama_safetensors_json config_;
    llama_safetensors_json generation_;
    llama_safetensors_tokenizer_json tokenizer_;
    std::optional<std::string> chat_template_;
    std::string model_prefix_;
    llama_fitq_file fitq_;
    uint32_t n_layer_ = 0;
    uint32_t n_mtp_ = 0;
    uint32_t n_key_heads_ = 0;
    uint32_t n_value_heads_ = 0;
    uint32_t key_head_dim_ = 0;
    uint32_t value_head_dim_ = 0;
    uint32_t indexer_n_heads_ = 0;
    uint32_t indexer_head_dim_ = 0;
    uint32_t full_attention_interval_ = 4;
    uint32_t n_expert_ = 0;
    uint32_t n_ff_exp_ = 0;
    uint32_t ple_layer_ = UINT32_MAX;
    uint32_t ple_shards_ = 0;
};

// Direct source adapter for Muse-Glimmer models stored in FITQ 1.0 format.
class llama_fitq_muse_glimmer_importer final : public llama_safetensors_importer {
  public:
    llama_fitq_muse_glimmer_importer(
        const std::filesystem::path & model_dir,
        const std::filesystem::path & fitq_path,
        llama_safetensors_json config);

    gguf_context * build_metadata() const override;
    bool describe(
        const std::string & target_name,
        ggml_type & type,
        std::array<int64_t, GGML_MAX_DIMS> & ne) const override;
    size_t tensor_capacity_hint() const override;
    void bind(const std::string & target_name) const override;
    bool load(const std::string & target_name, ggml_tensor * destination, bool check_tensor) const override;
    std::vector<uint8_t> materialize(
        const std::string & target_name, ggml_type target_type, size_t target_size) const override;
    void validate_complete() const override;

  private:
    std::filesystem::path model_dir_;
    llama_safetensors_json config_;
    llama_safetensors_json text_config_;
    llama_safetensors_json generation_;
    llama_safetensors_tokenizer_json tokenizer_;
    bool add_bos_token_ = false;
    std::optional<std::string> padding_token_;
    std::optional<std::string> chat_template_;
    std::string source_prefix_;
    llama_fitq_file fitq_;
    uint32_t n_layer_ = 0;
    uint32_t n_embd_ = 0;
    uint32_t n_ff_ = 0;
    uint32_t n_head_ = 0;
    uint32_t n_head_kv_ = 0;
    uint32_t head_dim_ = 0;
    uint32_t n_vocab_ = 0;
    uint32_t sliding_window_ = 0;
    float qk_scale_factor_ = 1.0f;
};
