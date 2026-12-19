#pragma once

#include "llama-safetensors-importer.h"
#include "llama-safetensors-quant.h"
#include "llama-safetensors.h"
#include "llama-safetensors-tensor.h"

#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

class llama_safetensors_muse_glimmer_importer final : public llama_safetensors_importer {
  public:
    llama_safetensors_muse_glimmer_importer(
        const std::filesystem::path & model_dir,
        llama_safetensors_json config,
        llama_safetensors_io_mode io_mode = llama_safetensors_io_mode::MMAP);

    static bool probe(const llama_safetensors_json & config);

    gguf_context *       build_metadata() const override;
    bool                 describe(const std::string &                  target_name,
                                  ggml_type &                          type,
                                  std::array<int64_t, GGML_MAX_DIMS> & ne) const override;
    size_t               tensor_capacity_hint() const override;
    void                 bind(const std::string & target_name) const override;
    bool                 load(const std::string & target_name, ggml_tensor * destination, bool check_tensor) const override;
    std::optional<llama_model_tensor_file_region> file_region(const ggml_tensor * destination) const override;
    bool                 can_stream(const std::string & target_name) const override;
    void                 stream(const std::string & target_name,
                                const std::function<void(const void *, size_t)> & write) const override;
    std::vector<uint8_t> materialize(const std::string & target_name,
                                     ggml_type           target_type,
                                     size_t              target_size) const override;
    void                 validate_complete() const override;

  private:
    enum class special_kind {
        NONE,
        NORM_ADD_ONE,
        SYNTH_Q_NORM,
        SYNTH_K_NORM,
    };

    struct mapped_target {
        std::optional<llama_safetensors_source_name> source;
        special_kind                                 special = special_kind::NONE;
    };

    mapped_target                    map_target(const std::string & target_name) const;
    llama_safetensors_tensor_binding map_tensor(const std::string & target_name) const;

    std::filesystem::path                             model_dir_;
    llama_safetensors_json                            config_;
    llama_safetensors_json                            text_config_;
    llama_safetensors_json                            generation_;
    llama_safetensors_tokenizer_json                  tokenizer_;
    std::optional<std::string>                        chat_template_;
    std::optional<std::string>                        padding_token_;
    llama_safetensors_registry                        registry_;
    std::unique_ptr<llama_safetensors_quant_adapters> quant_;
    uint32_t                                          n_layer_         = 0;
    uint32_t                                          n_embd_          = 0;
    uint32_t                                          n_ff_            = 0;
    uint32_t                                          n_head_          = 0;
    uint32_t                                          n_head_kv_       = 0;
    uint32_t                                          head_dim_        = 0;
    uint32_t                                          n_vocab_         = 0;
    uint32_t                                          sliding_window_  = 0;
    float                                             qk_scale_factor_ = 1.0f;
    std::string                                       source_prefix_   = "model.language_model.";
    bool                                              add_bos_token_   = false;
};
