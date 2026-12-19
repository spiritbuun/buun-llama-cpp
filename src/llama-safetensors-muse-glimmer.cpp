#include "llama-safetensors-muse-glimmer.h"

#include "llama-safetensors-metadata.h"
#include "llama-safetensors-tensor.h"
#include "llama.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <memory>
#include <regex>
#include <stdexcept>
#include <string_view>

namespace {

llama_safetensors_source_name plain_source(std::string name) {
    return { std::move(name), {}, std::nullopt };
}

llama_safetensors_source_name projection_source(std::string module, llama_safetensors_quant_role role) {
    std::string source = module;
    switch (role) {
        case llama_safetensors_quant_role::WEIGHT:
            source += ".weight";
            break;
        case llama_safetensors_quant_role::WEIGHT_SCALE:
            source += ".weight_scale";
            break;
        case llama_safetensors_quant_role::INPUT_SCALE:
            source += ".input_global_scale";
            break;
    }
    return { std::move(source), std::move(module), role };
}

std::optional<llama_safetensors_source_name> map_projection(
        std::string_view prefix, std::string_view suffix,
        std::string_view canonical, std::string_view source) {
    if (suffix.size() <= canonical.size() || suffix.substr(0, canonical.size()) != canonical) {
        return std::nullopt;
    }
    const std::string_view tail = suffix.substr(canonical.size());
    std::string module = std::string(prefix) + std::string(source);
    if (tail == ".weight") {
        return projection_source(std::move(module), llama_safetensors_quant_role::WEIGHT);
    }
    if (tail == ".scale") {
        return projection_source(std::move(module), llama_safetensors_quant_role::WEIGHT_SCALE);
    }
    if (tail == ".input_scale") {
        return projection_source(std::move(module), llama_safetensors_quant_role::INPUT_SCALE);
    }
    if (tail == ".bias") {
        return plain_source(module + ".bias");
    }
    return std::nullopt;
}

std::vector<uint8_t> add_one_to_f32(const llama_safetensors_tensor & tensor, const std::vector<uint8_t> & raw) {
    std::vector<uint8_t> f32;
    switch (tensor.dtype) {
        case llama_safetensors_dtype::F32:
            f32 = raw;
            break;
        case llama_safetensors_dtype::BF16:
            f32 = llama_safetensors_bf16_to_f32(raw);
            break;
        case llama_safetensors_dtype::F16:
            f32 = llama_safetensors_f16_to_f32(raw);
            break;
        default:
            throw std::runtime_error("unsupported Muse-Glimmer norm dtype for '" + tensor.name + "'");
    }
    if (f32.size() % sizeof(float) != 0) {
        throw std::runtime_error("invalid F32 byte count for Muse-Glimmer norm '" + tensor.name + "'");
    }
    for (size_t i = 0; i < f32.size() / sizeof(float); ++i) {
        float v = 0.0f;
        std::memcpy(&v, f32.data() + i * sizeof(float), sizeof(v));
        v += 1.0f;
        std::memcpy(f32.data() + i * sizeof(float), &v, sizeof(v));
    }
    return f32;
}

std::vector<uint8_t> make_const_f32(uint32_t count, float value) {
    std::vector<uint8_t> out(size_t(count) * sizeof(float));
    for (uint32_t i = 0; i < count; ++i) {
        std::memcpy(out.data() + size_t(i) * sizeof(float), &value, sizeof(value));
    }
    return out;
}

std::optional<uint32_t> find_token_id_by_content(const llama_safetensors_tokenizer_json & tokenizer,
                                                 std::string_view content) {
    if (tokenizer.contains("added_tokens") && tokenizer.at("added_tokens").is_array()) {
        for (const auto & item : tokenizer.at("added_tokens")) {
            if (item.is_object() && item.value("content", std::string()) == content && item.contains("id")) {
                return item.at("id").get<uint32_t>();
            }
        }
    }
    if (tokenizer.contains("model") && tokenizer.at("model").contains("vocab") &&
        tokenizer.at("model").at("vocab").contains(std::string(content))) {
        return tokenizer.at("model").at("vocab").at(std::string(content)).get<uint32_t>();
    }
    return std::nullopt;
}

}  // namespace

llama_safetensors_muse_glimmer_importer::llama_safetensors_muse_glimmer_importer(
        const std::filesystem::path & model_dir,
        llama_safetensors_json        config,
        llama_safetensors_io_mode     io_mode) :
    model_dir_(model_dir),
    config_(std::move(config)) {
    text_config_ = config_.contains("text_config") ? config_.at("text_config") : config_;
    n_layer_         = text_config_.at("num_hidden_layers").get<uint32_t>();
    n_embd_          = text_config_.at("hidden_size").get<uint32_t>();
    n_ff_            = text_config_.at("intermediate_size").get<uint32_t>();
    n_head_          = text_config_.at("num_attention_heads").get<uint32_t>();
    n_head_kv_       = text_config_.at("num_key_value_heads").get<uint32_t>();
    head_dim_        = text_config_.value("head_dim", n_head_ == 0 ? 0U : n_embd_ / n_head_);
    n_vocab_         = text_config_.at("vocab_size").get<uint32_t>();
    sliding_window_  = text_config_.at("sliding_window").get<uint32_t>();
    qk_scale_factor_ = text_config_.value("qk_scale_factor", 1.0f);

    if (n_layer_ == 0 || n_embd_ == 0 || n_ff_ == 0 || n_head_ == 0 || n_head_kv_ == 0 ||
        head_dim_ == 0 || n_vocab_ == 0 || n_head_ % n_head_kv_ != 0) {
        throw std::runtime_error("native Muse-Glimmer importer: unsupported model geometry");
    }

    registry_ = llama_safetensors_registry::load(model_dir_, io_mode);
    source_prefix_ = registry_.find("model.language_model.embed_tokens.weight") ||
                     registry_.find("model.language_model.norm.weight")
        ? "model.language_model."
        : "model.";

    quant_ = std::make_unique<llama_safetensors_quant_adapters>(config_, registry_);

    const auto gen_path = model_dir_ / "generation_config.json";
    if (std::filesystem::is_regular_file(gen_path)) {
        generation_ = llama_safetensors_read_json(gen_path);
    } else {
        generation_ = llama_safetensors_json::object();
    }
    tokenizer_ = llama_safetensors_read_model_tokenizer_json(model_dir_);
    const auto tok_cfg_path = model_dir_ / "tokenizer_config.json";
    if (std::filesystem::is_regular_file(tok_cfg_path)) {
        const llama_safetensors_json tok_cfg = llama_safetensors_read_json(tok_cfg_path);
        add_bos_token_ = tok_cfg.value("add_bos_token", false);
        if (tok_cfg.contains("pad_token") && tok_cfg.at("pad_token").is_string()) {
            padding_token_ = tok_cfg.at("pad_token").get<std::string>();
        }
        if (tok_cfg.contains("chat_template") && tok_cfg.at("chat_template").is_string()) {
            chat_template_ = tok_cfg.at("chat_template").get<std::string>();
        }
    }
    if (!chat_template_) {
        chat_template_ = llama_safetensors_read_optional_text(model_dir_ / "chat_template.jinja");
    }
}

bool llama_safetensors_muse_glimmer_importer::probe(const llama_safetensors_json & config) {
    const std::string model_type = config.value("model_type", std::string());
    if (model_type == "muse_glimmer" || model_type == "muse_glimmer_text") {
        return true;
    }
    if (config.contains("architectures") && config.at("architectures").is_array()) {
        for (const auto & arch : config.at("architectures")) {
            if (arch.is_string() && arch.get<std::string>() == "MuseGlimmerForConditionalGeneration") {
                return true;
            }
        }
    }
    return false;
}

gguf_context * llama_safetensors_muse_glimmer_importer::build_metadata() const {
    llama_safetensors_metadata_sink sink;
    const std::string prefix = "muse-glimmer.";

    sink.set_string("general.architecture", "muse-glimmer");
    sink.set_string("general.type", "model");
    sink.set_string("general.name", model_dir_.filename().string());

    sink.set_u32(prefix + "vocab_size", n_vocab_);
    sink.set_u32(prefix + "context_length", text_config_.value("max_position_embeddings", 1048576U));
    sink.set_u32(prefix + "embedding_length", n_embd_);
    sink.set_u32(prefix + "block_count", n_layer_);
    sink.set_u32(prefix + "feed_forward_length", n_ff_);
    sink.set_u32(prefix + "attention.head_count", n_head_);
    sink.set_u32(prefix + "attention.head_count_kv", n_head_kv_);
    sink.set_u32(prefix + "attention.key_length", head_dim_);
    sink.set_u32(prefix + "attention.value_length", head_dim_);
    sink.set_f32(prefix + "attention.layer_norm_rms_epsilon", text_config_.value("rms_norm_eps", 1e-5f));
    sink.set_u32(prefix + "attention.sliding_window", sliding_window_);

    // SWA pattern from layer_types
    const auto layer_types = text_config_.at("layer_types").get<std::vector<std::string>>();
    if (layer_types.size() != n_layer_) {
        throw std::runtime_error("Muse-Glimmer layer_types length does not match num_hidden_layers");
    }
    auto swa_pattern = std::make_unique<bool[]>(n_layer_);
    for (uint32_t i = 0; i < n_layer_; ++i) {
        if (layer_types[i] != "sliding_attention" && layer_types[i] != "full_attention") {
            throw std::runtime_error("Muse-Glimmer unsupported layer type: " + layer_types[i]);
        }
        swa_pattern[i] = (layer_types[i] == "sliding_attention");
    }
    sink.set_bool_array(prefix + "attention.sliding_window_pattern", swa_pattern.get(), n_layer_);

    // RoPE theta (SWA layers use rope_theta; global layers are NoPE via is_swa in muse-glimmer.cpp)
    float rope_theta = 500000.0f;
    if (text_config_.contains("rope_parameters") && text_config_.at("rope_parameters").is_object()) {
        rope_theta = text_config_.at("rope_parameters").value("rope_theta", rope_theta);
    } else if (text_config_.contains("rope_theta")) {
        rope_theta = text_config_.at("rope_theta").get<float>();
    }
    sink.set_u32(prefix + "rope.dimension_count", head_dim_);
    sink.set_f32(prefix + "rope.freq_base", rope_theta);
    sink.set_f32(prefix + "rope.freq_base_swa", rope_theta);
    // Native safetensors keeps HF NEOX (rotate_half) Q/K layout so EXL3 trellises stay untouched
    // and 100% compatible with ExLlamaV3 / PyTorch.
    sink.set_bool(prefix + "rope.neox", true);

    if (text_config_.contains("final_logit_softcapping") && !text_config_.at("final_logit_softcapping").is_null()) {
        sink.set_f32(prefix + "final_logit_softcapping", text_config_.at("final_logit_softcapping").get<float>());
    }
    sink.set_f32(prefix + "logit_scale", text_config_.value("output_multiplier", 1.0f));

    if (!generation_.empty()) {
        llama_safetensors_emit_sampling_defaults(sink, generation_);
    }

    const uint32_t bos = text_config_.contains("bos_token_id")
        ? llama_safetensors_first_token_id(text_config_.at("bos_token_id"), "bos_token_id")
        : generation_.contains("bos_token_id")
            ? llama_safetensors_first_token_id(generation_.at("bos_token_id"), "bos_token_id")
            : 200000U;
    const uint32_t eos = text_config_.contains("eos_token_id")
        ? llama_safetensors_first_token_id(text_config_.at("eos_token_id"), "eos_token_id")
        : generation_.contains("eos_token_id")
            ? llama_safetensors_first_token_id(generation_.at("eos_token_id"), "eos_token_id")
            : 200001U;

    llama_safetensors_bpe_policy tokenizer_policy{
        "gpt-4o",
        n_vocab_,
        bos,
        eos,
        padding_token_ ? padding_token_ : std::optional<std::string>("<|finetune_right_pad|>"),
        true,
        {},
        add_bos_token_,
    };
    llama_safetensors_emit_bpe_tokenizer(sink, tokenizer_, tokenizer_policy, chat_template_);

    if (auto eot_id = find_token_id_by_content(tokenizer_, "<|eot|>")) {
        sink.set_u32("tokenizer.ggml.eot_token_id", *eot_id);
    }

    return sink.release();
}

llama_safetensors_muse_glimmer_importer::mapped_target
llama_safetensors_muse_glimmer_importer::map_target(const std::string & target_name) const {
    if (target_name == "token_embd.weight") {
        return { projection_source(source_prefix_ + "embed_tokens", llama_safetensors_quant_role::WEIGHT), special_kind::NONE };
    }
    if (target_name == "output_norm.weight") {
        // Final norm does NOT add +1.0 (matches conversion/muse_glimmer.py norm_shift)
        return { plain_source(source_prefix_ + "norm.weight"), special_kind::NONE };
    }
    if (target_name == "output.weight") {
        return { projection_source("lm_head", llama_safetensors_quant_role::WEIGHT), special_kind::NONE };
    }
    if (target_name == "output.scale") {
        return { projection_source("lm_head", llama_safetensors_quant_role::WEIGHT_SCALE), special_kind::NONE };
    }
    if (target_name == "output.input_scale") {
        return { projection_source("lm_head", llama_safetensors_quant_role::INPUT_SCALE), special_kind::NONE };
    }

    static const std::regex layer_pattern(R"(^blk\.([0-9]+)\.(.+)$)");
    std::smatch match;
    if (!std::regex_match(target_name, match, layer_pattern)) {
        return {};
    }
    const uint32_t layer = std::stoul(match[1].str());
    if (layer >= n_layer_) {
        throw std::runtime_error("native Muse-Glimmer importer does not support layer " + std::to_string(layer));
    }
    const std::string prefix = source_prefix_ + "layers." + std::to_string(layer) + ".";
    const std::string suffix = match[2].str();

    // Synthesized QK-norm weights: Q broadcasts qk_scale_factor, K is identity (ones)
    if (suffix == "attn_q_norm.weight") {
        return { std::nullopt, special_kind::SYNTH_Q_NORM };
    }
    if (suffix == "attn_k_norm.weight") {
        return { std::nullopt, special_kind::SYNTH_K_NORM };
    }

    // All 4 per-layer RMSNorms use Gemma-style `1 + weight`
    if (suffix == "attn_norm.weight") {
        return { plain_source(prefix + "input_layernorm.weight"), special_kind::NORM_ADD_ONE };
    }
    if (suffix == "post_attention_norm.weight") {
        return { plain_source(prefix + "post_attention_layernorm.weight"), special_kind::NORM_ADD_ONE };
    }
    if (suffix == "ffn_norm.weight") {
        return { plain_source(prefix + "pre_feedforward_layernorm.weight"), special_kind::NORM_ADD_ONE };
    }
    if (suffix == "post_ffw_norm.weight") {
        return { plain_source(prefix + "post_feedforward_layernorm.weight"), special_kind::NORM_ADD_ONE };
    }

    // 8 dense projections per layer
    struct proj_entry { std::string_view canonical; std::string_view source; };
    static constexpr std::array<proj_entry, 8> projections = { {
        { "attn_q",      "self_attn.q_proj" },
        { "attn_k",      "self_attn.k_proj" },
        { "attn_v",      "self_attn.v_proj" },
        { "attn_gate",   "self_attn.gate_proj" },
        { "attn_output", "self_attn.o_proj" },
        { "ffn_gate",    "mlp.gate_proj" },
        { "ffn_up",      "mlp.up_proj" },
        { "ffn_down",    "mlp.down_proj" },
    } };
    for (const auto & p : projections) {
        if (auto mapped = map_projection(prefix, suffix, p.canonical, p.source)) {
            return { std::move(mapped), special_kind::NONE };
        }
    }
    return {};
}

llama_safetensors_tensor_binding llama_safetensors_muse_glimmer_importer::map_tensor(const std::string & target_name) const {
    auto mapped = map_target(target_name);
    if (!mapped.source) {
        throw std::runtime_error("unsupported muse-glimmer target tensor '" + target_name + "'");
    }
    return llama_safetensors_bind_tensor(*quant_, std::move(*mapped.source));
}

bool llama_safetensors_muse_glimmer_importer::describe(const std::string &                  target_name,
                                                       ggml_type &                          type,
                                                       std::array<int64_t, GGML_MAX_DIMS> & ne) const {
    auto mapped = map_target(target_name);
    if (mapped.special == special_kind::SYNTH_Q_NORM || mapped.special == special_kind::SYNTH_K_NORM) {
        type = GGML_TYPE_F32;
        ne   = { int64_t(head_dim_), 1, 1, 1 };
        return true;
    }
    if (!mapped.source) {
        return false;
    }
    llama_safetensors_tensor_binding binding = llama_safetensors_bind_tensor(*quant_, std::move(*mapped.source));
    if (!llama_safetensors_describe_tensor(registry_, binding, type, ne)) {
        return false;
    }
    if (mapped.special == special_kind::NORM_ADD_ONE) {
        type = GGML_TYPE_F32;
    }
    return true;
}

size_t llama_safetensors_muse_glimmer_importer::tensor_capacity_hint() const {
    return std::max<size_t>(512, registry_.tensors().size() * 2);
}

void llama_safetensors_muse_glimmer_importer::bind(const std::string & target_name) const {
    auto mapped = map_target(target_name);
    if (mapped.special == special_kind::SYNTH_Q_NORM || mapped.special == special_kind::SYNTH_K_NORM) {
        return;
    }
    if (!mapped.source) {
        throw std::runtime_error("unsupported muse-glimmer target tensor '" + target_name + "'");
    }
    llama_safetensors_consume_tensor(*quant_, llama_safetensors_bind_tensor(*quant_, std::move(*mapped.source)));
}

std::optional<llama_model_tensor_file_region> llama_safetensors_muse_glimmer_importer::file_region(
        const ggml_tensor * destination) const {
    auto mapped = map_target(destination->name);
    if (mapped.special != special_kind::NONE) {
        return std::nullopt;
    }
    if (!mapped.source) {
        return std::nullopt;
    }
    return llama_safetensors_tensor_file_region(
        registry_, llama_safetensors_bind_tensor(*quant_, std::move(*mapped.source)), destination);
}

bool llama_safetensors_muse_glimmer_importer::can_stream(const std::string & target_name) const {
    auto mapped = map_target(target_name);
    if (mapped.special != special_kind::NONE || !mapped.source) {
        return false;
    }
    const auto binding = llama_safetensors_bind_tensor(*quant_, std::move(*mapped.source));
    return binding.quant && quant_->can_stream(*binding.quant);
}

void llama_safetensors_muse_glimmer_importer::stream(
        const std::string & target_name, const std::function<void(const void *, size_t)> & write) const {
    if (!can_stream(target_name)) {
        throw std::runtime_error("unsupported muse-glimmer streaming transform: " + target_name);
    }
    const auto binding = map_tensor(target_name);
    quant_->stream(*binding.quant, write);
}

bool llama_safetensors_muse_glimmer_importer::load(
        const std::string & target_name, ggml_tensor * destination, bool check_tensor) const {
    auto mapped = map_target(target_name);
    if (mapped.special != special_kind::NONE) {
        return false;
    }
    if (!mapped.source) {
        return false;
    }
    return llama_safetensors_load_tensor_direct(
        registry_, llama_safetensors_bind_tensor(*quant_, std::move(*mapped.source)), destination, check_tensor);
}

std::vector<uint8_t> llama_safetensors_muse_glimmer_importer::materialize(
        const std::string & target_name,
        ggml_type           target_type,
        size_t              target_size) const {
    try {
        auto mapped = map_target(target_name);
        if (mapped.special == special_kind::SYNTH_Q_NORM) {
            auto out = make_const_f32(head_dim_, qk_scale_factor_);
            if (out.size() != target_size) {
                throw std::runtime_error("synthesized attn_q_norm size mismatch");
            }
            return out;
        }
        if (mapped.special == special_kind::SYNTH_K_NORM) {
            auto out = make_const_f32(head_dim_, 1.0f);
            if (out.size() != target_size) {
                throw std::runtime_error("synthesized attn_k_norm size mismatch");
            }
            return out;
        }
        if (!mapped.source) {
            throw std::runtime_error("unsupported muse-glimmer target tensor '" + target_name + "'");
        }
        if (mapped.special == special_kind::NORM_ADD_ONE) {
            const auto * src = registry_.find(mapped.source->source);
            if (!src) {
                throw std::runtime_error("missing Muse-Glimmer norm tensor '" + mapped.source->source + "'");
            }
            const auto raw = registry_.read(*src);
            auto out = add_one_to_f32(*src, raw);
            if (out.size() != target_size) {
                throw std::runtime_error("Muse-Glimmer norm size mismatch for '" + target_name + "'");
            }
            return out;
        }
        const auto binding = llama_safetensors_bind_tensor(*quant_, std::move(*mapped.source));
        return llama_safetensors_materialize_tensor(registry_, *quant_, binding, target_type, target_size);
    } catch (const std::exception & error) {
        throw std::runtime_error("failed to materialize '" + target_name + "': " + error.what());
    }
}

void llama_safetensors_muse_glimmer_importer::validate_complete() const {
    quant_->validate_complete();
}
