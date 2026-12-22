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

class llama_safetensors_nemochonk_importer final : public llama_safetensors_importer {
  public:
    llama_safetensors_nemochonk_importer(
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
    struct block_info {
        bool     is_gdp    = false;
        bool     has_dense = false;
        bool     has_moe   = false;
        bool     is_mtp    = false;
        int      attn_sub  = -1; // original Mistral layer index for attention/GDP
        int      ffn_sub   = -1; // original Mistral layer index for FFN/MoE
    };

    enum class spec_kind {
        NONE,
        PLAIN_OR_QUANT,
        SIGMOID_F32,          // read_logit -> sigmoid(x)
        TWO_SIGMOID_F32,      // write_logit -> 2*sigmoid(x)
        RETENTION_DIAG_F32,   // retention_logit -> diag(1 - max_forget*sigmoid(-x)) [3,3]
        NEG_EXP_F32,          // decay.A_log -> -exp(x)
        REORDER_GDP_UPDATES,  // wk, wv, w_beta (only when raw BF16/F16/F32, skipped if EXL3 pre-reordered)
        FUSED_GDP_CONV1D,     // cat(q_conv1d, reorder(k_conv1d), reorder(v_conv1d))
        STACK_EXPERTS_EXL3,   // stacked EXL3 or EXL3_MIX experts (weight / suh / svh)
        STACK_EXPERTS_MXFP4,  // stacked official Mistral MXFP4 experts (weight U8 + weight_scale U8)
    };

    struct target_spec {
        spec_kind                                    kind = spec_kind::NONE;
        std::optional<llama_safetensors_source_name> source;
        int                                          block_id = -1;
        std::string                                  proj_name; // "w1" or "w2"
        llama_safetensors_quant_role                 role = llama_safetensors_quant_role::WEIGHT;
        std::vector<llama_safetensors_quant_binding> stack_exl3;
        std::vector<std::string>                     stack_mxfp4_w;
        std::vector<std::string>                     stack_mxfp4_s;
    };

    target_spec                      resolve(const std::string & target_name) const;
    llama_safetensors_tensor_binding map_plain(const llama_safetensors_source_name & src) const;
    std::string                      sublayer_prefix(int sub_idx, bool is_mtp) const;

    std::filesystem::path                             model_dir_;
    llama_safetensors_json                            config_;
    llama_safetensors_tokenizer_json                  tokenizer_;
    std::string                                       pre_tokenizer_ = "tekken-num3";
    std::optional<std::string>                        chat_template_;
    llama_safetensors_registry                        registry_;
    std::unique_ptr<llama_safetensors_quant_adapters> quant_;

    std::vector<block_info>                           blocks_;
    uint32_t                                          n_layer_           = 0; // trunk blocks (40)
    bool                                              has_mtp_           = false;
    uint32_t                                          n_embd_            = 0;
    uint32_t                                          n_ff_              = 0;
    uint32_t                                          n_head_            = 0;
    uint32_t                                          n_head_kv_         = 0;
    uint32_t                                          head_dim_          = 0;
    uint32_t                                          n_vocab_           = 0;
    uint32_t                                          n_expert_          = 0;
    uint32_t                                          n_expert_used_     = 0;
    uint32_t                                          n_expert_shared_   = 0;
    uint32_t                                          n_ff_exp_          = 0;
    uint32_t                                          moe_latent_size_   = 0;
    float                                             routed_scale_      = 1.0f;
    bool                                              expert_weights_norm_ = true;
    std::string                                       router_bias_space_ = "score";
    uint32_t                                          idx_n_head_        = 0;
    uint32_t                                          idx_head_dim_      = 0;
    uint32_t                                          idx_top_k_         = 0;
    float                                             idx_norm_eps_      = 1e-6f;
    float                                             rms_norm_eps_      = 1e-5f;
    uint32_t                                          ssm_conv_k_        = 4;
    uint32_t                                          ssm_n_group_       = 24;
    uint32_t                                          ssm_d_state_       = 128;
    uint32_t                                          ssm_v_head_dim_    = 64;
    uint32_t                                          ssm_householder_   = 3;
    std::optional<float>                              ssm_decay_min_;
    uint32_t                                          hc_mult_           = 3;
    float                                             hc_max_forget_     = 0.1f;
    bool                                              gdp_pre_reordered_ = false;
};
