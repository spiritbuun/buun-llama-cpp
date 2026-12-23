#include "clip-safetensors.h"

#include "llama-safetensors.h"
#include "llama-safetensors-metadata.h"
#include "llama-safetensors-quant.h"

#include "ggml-backend.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

// Both the Qwen4 and GLM5-Next multimodal checkpoints namespace their vision
// weights under this prefix; the converter strips it before mapping.
constexpr const char * VISUAL_PREFIX = "model.visual.";

ggml_type source_type(llama_safetensors_dtype dtype) {
    switch (dtype) {
        case llama_safetensors_dtype::BF16: return GGML_TYPE_BF16;
        case llama_safetensors_dtype::F16:  return GGML_TYPE_F16;
        case llama_safetensors_dtype::F32:  return GGML_TYPE_F32;
        default: throw std::runtime_error("vision source tensor has an unsupported dtype");
    }
}

uint32_t checked_u32(const llama_safetensors_json & object, const char * key) {
    const uint64_t value = object.at(key).get<uint64_t>();
    if (value == 0 || value > std::numeric_limits<uint32_t>::max()) {
        throw std::runtime_error(std::string("invalid vision config value '") + key + "'");
    }
    return static_cast<uint32_t>(value);
}

bool starts_with(std::string_view text, std::string_view prefix) {
    return text.size() >= prefix.size() && text.substr(0, prefix.size()) == prefix;
}

bool has_architecture(const llama_safetensors_json & config, const char * arch) {
    if (!config.contains("architectures") || !config.at("architectures").is_array()) {
        return false;
    }
    for (const auto & item : config.at("architectures")) {
        if (item.is_string() && item.get<std::string>() == arch) {
            return true;
        }
    }
    return false;
}

// Mirror the GGUF converter's preprocessor loading (conversion/base.py): the
// image statistics may live in preprocessor_config.json (nested under
// media_proc_cfg) or in processor_config.json (nested under image_processor).
// GLM5-Next ships only the latter. Nested keys take precedence, as upstream.
const struct { const char * file; const char * nested; } preprocessor_files[] = {
    { "preprocessor_config.json", "media_proc_cfg" },
    { "processor_config.json",    "image_processor" },
};

bool has_preprocessor_config(const std::filesystem::path & dir) {
    for (const auto & entry : preprocessor_files) {
        if (std::filesystem::is_regular_file(dir / entry.file)) {
            return true;
        }
    }
    return false;
}

llama_safetensors_json load_preprocessor_config(const std::filesystem::path & dir) {
    llama_safetensors_json merged = llama_safetensors_json::object();
    for (const auto & entry : preprocessor_files) {
        const std::filesystem::path path = dir / entry.file;
        if (!std::filesystem::is_regular_file(path)) {
            continue;
        }
        const llama_safetensors_json cfg = llama_safetensors_read_json(path);
        merged.update(cfg);
        if (cfg.contains(entry.nested) && cfg.at(entry.nested).is_object()) {
            merged.update(cfg.at(entry.nested));
        }
    }
    return merged;
}

enum class vision_family {
    NONE,
    QWEN4_EXP,
    GLM5_NEXT,
    PIXTRAL_MISTRAL,
    MUSE_GLIMMER,
};

vision_family detect_family(const std::filesystem::path & dir, const llama_safetensors_json & config) {
    const std::string model_type = config.value("model_type", std::string());
    if ((model_type == "qwen4_exp" || model_type == "qwen4_moe") &&
        config.contains("vision_config") && config.at("vision_config").is_object() &&
        has_preprocessor_config(dir)) {
        return vision_family::QWEN4_EXP;
    }
    if (model_type == "glm5_next" &&
        config.contains("vision_config") && config.at("vision_config").is_object() &&
        has_preprocessor_config(dir)) {
        return vision_family::GLM5_NEXT;
    }
    if (config.contains("vision_encoder") && config.at("vision_encoder").is_object()) {
        return vision_family::PIXTRAL_MISTRAL;
    }
    if ((model_type == "muse_glimmer" || has_architecture(config, "MuseGlimmerForConditionalGeneration")) &&
        config.contains("vision_config") && config.at("vision_config").is_object()) {
        return vision_family::MUSE_GLIMMER;
    }
    return vision_family::NONE;
}

const char * anchor_tensor_for(vision_family fam) {
    switch (fam) {
        case vision_family::QWEN4_EXP:
        case vision_family::GLM5_NEXT:
            return "model.visual.patch_embed.proj.weight";
        case vision_family::PIXTRAL_MISTRAL:
            return "vision_encoder.patch_conv.weight";
        case vision_family::MUSE_GLIMMER:
            return "model.vision_tower.patch_embedder.patch_embedding.weight";
        case vision_family::NONE:
            return nullptr;
    }
    return nullptr;
}

// Fast check that the safetensors directory actually contains the vision tower
// (not just a text-only checkpoint that retained vision_config in config.json).
bool directory_has_tensor(const std::filesystem::path & dir, const char * tensor_name) {
    if (tensor_name == nullptr) {
        return false;
    }
    const std::filesystem::path index_candidates[] = {
        dir / "model.safetensors.index.json",
        dir / "consolidated.safetensors.index.json",
    };
    for (const auto & index_path : index_candidates) {
        if (!std::filesystem::is_regular_file(index_path)) {
            continue;
        }
        const llama_safetensors_json idx = llama_safetensors_read_json(index_path);
        if (!idx.contains("weight_map") || !idx.at("weight_map").is_object()) {
            return false;
        }
        const auto & weight_map = idx.at("weight_map");
        if (!weight_map.contains(tensor_name) || !weight_map.at(tensor_name).is_string()) {
            return false;
        }
        const std::string shard = weight_map.at(tensor_name).get<std::string>();
        return std::filesystem::is_regular_file(dir / shard);
    }
    // Single-shard fallback
    const llama_safetensors_registry registry =
        llama_safetensors_registry::load(dir, llama_safetensors_io_mode::BUFFERED);
    return registry.find(tensor_name) != nullptr;
}

int32_t resolve_mistral_token_id(const std::filesystem::path & dir, const std::string & token) {
    const std::filesystem::path tekken_path = dir / "tekken.json";
    if (std::filesystem::is_regular_file(tekken_path)) {
        const llama_safetensors_json data = llama_safetensors_read_json(tekken_path);
        if (data.contains("special_tokens") && data.at("special_tokens").is_array()) {
            for (const auto & entry : data.at("special_tokens")) {
                if (entry.is_object() && entry.value("token_str", std::string()) == token &&
                    entry.contains("rank") && entry.at("rank").is_number_integer()) {
                    return entry.at("rank").get<int32_t>();
                }
            }
        }
    }
    const std::filesystem::path tok_path = dir / "tokenizer.json";
    if (std::filesystem::is_regular_file(tok_path)) {
        const llama_safetensors_json data = llama_safetensors_read_json(tok_path);
        if (data.contains("added_tokens") && data.at("added_tokens").is_array()) {
            for (const auto & entry : data.at("added_tokens")) {
                if (entry.is_object() && entry.value("content", std::string()) == token &&
                    entry.contains("id") && entry.at("id").is_number_integer()) {
                    return entry.at("id").get<int32_t>();
                }
            }
        }
    }
    return -1;
}

bool is_pixtral_vision_tensor(const std::string & name) {
    return starts_with(name, "vision_encoder.") ||
           starts_with(name, "vision_language_adapter.") ||
           starts_with(name, "patch_merger.") ||
           starts_with(name, "pre_mm_projector_norm.");
}

bool is_glimmer_vision_tensor(const std::string & name) {
    return starts_with(name, "model.vision_tower.") ||
           starts_with(name, "model.vision_adapter.") ||
           starts_with(name, "model.vision_projection.");
}

} // namespace

struct clip_safetensors_source::impl {
    enum class transform {
        NONE,
        TO_F32,
        PATCH_TEMPORAL_SLICE,         // 5D [out, in, pt=2, h, w] -> slice along axis 2 (Qwen4 / GLM5-Next)
        GLIMMER_PATCH_TEMPORAL_SLICE, // 2D [out, pt*3*ps*ps] viewed as [out, pt=2, 3, ps, ps] -> slice along axis 1
        ROW_SLICE_F32,                // 2D [vocab, dim] -> single row [dim] converted to F32 ([IMG_BREAK])
        QUANT,                        // delegated to llama_safetensors_quant_adapters (EXL3 trellis / svh / suh)
    };

    struct binding {
        const llama_safetensors_tensor *                source = nullptr;
        std::optional<llama_safetensors_quant_binding>  quant_binding;
        std::vector<int64_t>                            ne;
        ggml_type                                       type = GGML_TYPE_COUNT;
        transform                                       kind = transform::NONE;
        uint32_t                                        slice_index = 0; // temporal slice or row index
        uint32_t                                        patch_size  = 0; // for GLIMMER_PATCH_TEMPORAL_SLICE
        uint32_t                                        patch_temporal = 0;
    };

    vision_family                                 model_family = vision_family::NONE;
    std::filesystem::path                         model_dir;
    llama_safetensors_json                        config;
    llama_safetensors_json                        preprocessor;
    llama_safetensors_registry                    registry;
    std::unique_ptr<llama_safetensors_quant_adapters> quant;
    std::unordered_map<std::string, binding>      bindings;
    std::unordered_set<std::string>               consumed_sources;

    explicit impl(const std::filesystem::path & path) :
        model_dir(path),
        config(llama_safetensors_read_model_config(path)),
        preprocessor(load_preprocessor_config(path)),
        registry(llama_safetensors_registry::load(path)) {
        model_family = detect_family(path, config);
        if (model_family == vision_family::NONE) {
            throw std::runtime_error("native mmproj directory is not a supported multimodal source");
        }
        quant = std::make_unique<llama_safetensors_quant_adapters>(config, registry);

        if (model_family == vision_family::QWEN4_EXP || model_family == vision_family::GLM5_NEXT) {
            for (const llama_safetensors_tensor & tensor : registry.tensors()) {
                if (tensor.name.rfind(VISUAL_PREFIX, 0) == 0) {
                    add_source_visual(tensor);
                }
            }
            if (consumed_sources.empty()) {
                throw std::runtime_error("vision source contains no vision tensors");
            }
            size_t visual_count = 0;
            for (const llama_safetensors_tensor & tensor : registry.tensors()) {
                visual_count += tensor.name.rfind(VISUAL_PREFIX, 0) == 0;
            }
            if (consumed_sources.size() != visual_count) {
                throw std::runtime_error("vision source contains unbound tensors");
            }
        } else if (model_family == vision_family::PIXTRAL_MISTRAL) {
            build_pixtral_bindings();
        } else if (model_family == vision_family::MUSE_GLIMMER) {
            build_glimmer_bindings();
        }
    }

    void bind_plain(const std::string & canonical, const llama_safetensors_tensor & tensor,
                    transform kind = transform::NONE, uint32_t slice_index = 0,
                    uint32_t patch_size = 0, uint32_t patch_temporal = 0) {
        // Promote 1D norms/biases to F32 (matching GGUF) so elementwise ADD/MUL stay on GPU.
        if (kind == transform::NONE && tensor.shape.size() == 1 &&
            tensor.dtype != llama_safetensors_dtype::F32) {
            kind = transform::TO_F32;
        }
        binding value;
        value.source = &tensor;
        value.type = (kind == transform::TO_F32 || kind == transform::ROW_SLICE_F32)
            ? GGML_TYPE_F32 : source_type(tensor.dtype);
        value.kind = kind;
        value.slice_index = slice_index;
        value.patch_size = patch_size;
        value.patch_temporal = patch_temporal;

        if (kind == transform::PATCH_TEMPORAL_SLICE) {
            if (tensor.shape.size() != 5 || tensor.shape[2] != 2 || slice_index >= tensor.shape[2]) {
                throw std::runtime_error("vision patch embedding has an unsupported temporal shape");
            }
            value.ne = {
                static_cast<int64_t>(tensor.shape[4]),
                static_cast<int64_t>(tensor.shape[3]),
                static_cast<int64_t>(tensor.shape[1]),
                static_cast<int64_t>(tensor.shape[0]),
            };
        } else if (kind == transform::GLIMMER_PATCH_TEMPORAL_SLICE) {
            const uint64_t expected_cols = static_cast<uint64_t>(patch_temporal) * 3u * patch_size * patch_size;
            if (tensor.shape.size() != 2 || patch_temporal != 2 || slice_index >= patch_temporal ||
                tensor.shape[1] != expected_cols) {
                throw std::runtime_error("Muse Glimmer patch embedding has an unsupported shape");
            }
            value.ne = {
                static_cast<int64_t>(patch_size),
                static_cast<int64_t>(patch_size),
                3,
                static_cast<int64_t>(tensor.shape[0]),
            };
        } else if (kind == transform::ROW_SLICE_F32) {
            if (tensor.shape.size() != 2 || slice_index >= tensor.shape[0]) {
                throw std::runtime_error("vision row-slice source has an invalid shape or row index");
            }
            value.ne = { static_cast<int64_t>(tensor.shape[1]) };
        } else {
            if (tensor.shape.empty() || tensor.shape.size() > GGML_MAX_DIMS) {
                throw std::runtime_error("vision tensor has an unsupported rank");
            }
            for (auto it = tensor.shape.rbegin(); it != tensor.shape.rend(); ++it) {
                if (*it == 0 || *it > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
                    throw std::runtime_error("vision tensor has an invalid shape");
                }
                value.ne.push_back(static_cast<int64_t>(*it));
            }
        }

        auto inserted = bindings.emplace(canonical, std::move(value));
        if (!inserted.second) {
            throw std::runtime_error("duplicate canonical vision tensor '" + canonical + "'");
        }
        if (kind != transform::ROW_SLICE_F32) {
            consumed_sources.insert(tensor.name);
        }
    }

    void bind_quant(const std::string & canonical, const llama_safetensors_quant_binding & qb) {
        binding value;
        value.quant_binding = qb;
        value.ne = qb.target_shape;
        value.type = qb.target_type;
        value.kind = transform::QUANT;

        auto inserted = bindings.emplace(canonical, std::move(value));
        if (!inserted.second) {
            throw std::runtime_error("duplicate canonical vision tensor '" + canonical + "'");
        }
        consumed_sources.insert(qb.primary);
        for (const std::string & aux : qb.auxiliaries) {
            consumed_sources.insert(aux);
        }
    }

    // Bind a linear projection (EXL3 trellis + svh + suh, or plain BF16/F16/F32 weight)
    // along with its optional bias tensor.
    bool bind_linear(const std::string & canonical_base, const std::string & source_module, bool required = true) {
        bool bound = false;
        if (auto qb_w = quant->bind(source_module, llama_safetensors_quant_role::WEIGHT)) {
            if (qb_w->materialization != llama_safetensors_quant_materialization::EXL3_REPACK) {
                throw std::runtime_error("unsupported quantized vision linear format for '" + source_module + "'");
            }
            auto qb_svh = quant->bind(source_module, llama_safetensors_quant_role::WEIGHT_SCALE);
            auto qb_suh = quant->bind(source_module, llama_safetensors_quant_role::INPUT_SCALE);
            if (!qb_svh || !qb_suh) {
                throw std::runtime_error("missing EXL3 sign vectors for vision module '" + source_module + "'");
            }
            bind_quant(canonical_base + ".weight", *qb_w);
            bind_quant(canonical_base + ".scale", *qb_svh);
            bind_quant(canonical_base + ".input_scale", *qb_suh);
            if (registry.find(source_module + ".mul1") != nullptr) {
                consumed_sources.insert(source_module + ".mul1");
            }
            if (registry.find(source_module + ".mcg") != nullptr) {
                consumed_sources.insert(source_module + ".mcg");
            }
            bound = true;
        } else if (const auto * w = registry.find(source_module + ".weight")) {
            bind_plain(canonical_base + ".weight", *w);
            bound = true;
        } else if (required) {
            throw std::runtime_error("missing vision linear weight for module '" + source_module + "'");
        }

        if (bound) {
            if (const auto * b = registry.find(source_module + ".bias")) {
                bind_plain(canonical_base + ".bias", *b);
            }
        }
        return bound;
    }

    void bind_norm(const std::string & canonical_base, const std::string & source_module, bool required = true) {
        const auto * w = registry.find(source_module + ".weight");
        if (!w) {
            if (required) {
                throw std::runtime_error("missing vision norm weight '" + source_module + ".weight'");
            }
            return;
        }
        bind_plain(canonical_base + ".weight", *w);
        if (const auto * b = registry.find(source_module + ".bias")) {
            bind_plain(canonical_base + ".bias", *b);
        }
    }

    void build_pixtral_bindings() {
        const llama_safetensors_json & vision = config.at("vision_encoder");
        const uint32_t n_layers = checked_u32(vision, "num_hidden_layers");

        const auto * patch_conv = registry.find("vision_encoder.patch_conv.weight");
        if (!patch_conv) {
            throw std::runtime_error("Pixtral vision source missing 'vision_encoder.patch_conv.weight'");
        }
        bind_plain("v.patch_embd.weight", *patch_conv);
        if (const auto * patch_bias = registry.find("vision_encoder.patch_conv.bias")) {
            bind_plain("v.patch_embd.bias", *patch_bias);
        }

        bind_norm("v.pre_ln", "vision_encoder.ln_pre", false);
        bind_norm("mm.input_norm", "pre_mm_projector_norm", false);
        bind_linear("mm.patch_merger", "patch_merger.merging_layer", false);
        bind_linear("mm.1", "vision_language_adapter.w_in", true);
        bind_linear("mm.2", "vision_language_adapter.w_out", true);

        for (uint32_t il = 0; il < n_layers; ++il) {
            const std::string src = "vision_encoder.transformer.layers." + std::to_string(il) + ".";
            const std::string dst = "v.blk." + std::to_string(il) + ".";
            bind_norm(dst + "ln1", src + "attention_norm", true);
            bind_norm(dst + "ln2", src + "ffn_norm", true);
            bind_linear(dst + "attn_q",   src + "attention.wq", true);
            bind_linear(dst + "attn_k",   src + "attention.wk", true);
            bind_linear(dst + "attn_v",   src + "attention.wv", true);
            bind_linear(dst + "attn_out", src + "attention.wo", true);
            bind_linear(dst + "ffn_gate", src + "feed_forward.w1", true);
            bind_linear(dst + "ffn_down", src + "feed_forward.w2", true);
            bind_linear(dst + "ffn_up",   src + "feed_forward.w3", true);
        }

        // Extract [IMG_BREAK] token embedding row from text tok_embeddings.weight
        int32_t img_break_id = vision.value("image_break_token_id", -1);
        if (img_break_id < 0) {
            img_break_id = resolve_mistral_token_id(model_dir, "[IMG_BREAK]");
        }
        if (img_break_id < 0) {
            throw std::runtime_error("Pixtral vision source could not resolve [IMG_BREAK] token id");
        }
        const auto * tok_embd = registry.find("tok_embeddings.weight");
        if (!tok_embd) {
            throw std::runtime_error("Pixtral vision source missing 'tok_embeddings.weight' for [IMG_BREAK]");
        }
        bind_plain("v.token_embd.img_break", *tok_embd, transform::ROW_SLICE_F32,
                   static_cast<uint32_t>(img_break_id));

        // Verify all Pixtral vision tensors in the checkpoint were accounted for
        for (const llama_safetensors_tensor & tensor : registry.tensors()) {
            if (is_pixtral_vision_tensor(tensor.name) && consumed_sources.count(tensor.name) == 0) {
                throw std::runtime_error("Pixtral vision source contains unbound tensor '" + tensor.name + "'");
            }
        }
    }

    void build_glimmer_bindings() {
        const llama_safetensors_json & vision = config.at("vision_config");
        const uint32_t n_layers = checked_u32(vision, "num_hidden_layers");
        const uint32_t patch_size = checked_u32(vision, "patch_size");
        const uint32_t patch_temporal = vision.value("patch_temporal", 2u);

        const auto * patch_w = registry.find("model.vision_tower.patch_embedder.patch_embedding.weight");
        if (!patch_w) {
            throw std::runtime_error("Muse Glimmer vision source missing patch embedding weight");
        }
        bind_plain("v.patch_embd.weight",   *patch_w, transform::GLIMMER_PATCH_TEMPORAL_SLICE, 0, patch_size, patch_temporal);
        bind_plain("v.patch_embd.weight.1", *patch_w, transform::GLIMMER_PATCH_TEMPORAL_SLICE, 1, patch_size, patch_temporal);
        if (const auto * patch_b = registry.find("model.vision_tower.patch_embedder.patch_embedding.bias")) {
            bind_plain("v.patch_embd.bias", *patch_b);
        }

        const auto * pos_embd = registry.find("model.vision_tower.patch_embedder.position_embedding_table.weight");
        if (!pos_embd) {
            throw std::runtime_error("Muse Glimmer vision source missing position embedding table");
        }
        // ggml_interpolate requires F32 input
        bind_plain("v.position_embd.weight", *pos_embd, transform::TO_F32);

        bind_norm("v.pre_ln",  "model.vision_tower.ln_pre",  true);
        bind_norm("v.post_ln", "model.vision_tower.ln_post", true);

        for (uint32_t il = 0; il < n_layers; ++il) {
            const std::string src = "model.vision_tower.layers." + std::to_string(il) + ".";
            const std::string dst = "v.blk." + std::to_string(il) + ".";
            bind_norm(dst + "ln1", src + "norm1", true);
            bind_norm(dst + "ln2", src + "norm2", true);
            bind_linear(dst + "attn_q",   src + "attn.q_proj", true);
            bind_linear(dst + "attn_k",   src + "attn.k_proj", true);
            bind_linear(dst + "attn_v",   src + "attn.v_proj", true);
            bind_linear(dst + "attn_out", src + "attn.proj",   true);
            bind_linear(dst + "ffn_up",   src + "mlp.fc1",     true);
            bind_linear(dst + "ffn_down", src + "mlp.fc2",     true);
        }

        bind_linear("mm.0", "model.vision_adapter.fc1", true);
        bind_linear("mm.1", "model.vision_adapter.fc2", true);
        bind_linear("mm.2", "model.vision_projection",  true);

        // Verify all Muse Glimmer vision tensors in the checkpoint were accounted for
        for (const llama_safetensors_tensor & tensor : registry.tensors()) {
            if (is_glimmer_vision_tensor(tensor.name) && consumed_sources.count(tensor.name) == 0) {
                throw std::runtime_error("Muse Glimmer vision source contains unbound tensor '" + tensor.name + "'");
            }
        }
    }

    void add_source_visual(const llama_safetensors_tensor & tensor) {
        const std::string relative = tensor.name.substr(std::strlen(VISUAL_PREFIX));
        if (relative == "patch_embed.proj.bias") {
            bind_plain("v.patch_embd.bias", tensor);
            return;
        }
        if (relative == "patch_embed.proj.weight") {
            bind_plain("v.patch_embd.weight", tensor, transform::PATCH_TEMPORAL_SLICE, 0);
            bind_plain("v.patch_embd.weight.1", tensor, transform::PATCH_TEMPORAL_SLICE, 1);
            return;
        }
        if (model_family == vision_family::GLM5_NEXT) {
            add_source_glm5(tensor, relative);
        } else {
            add_source_qwen4(tensor, relative);
        }
    }

    void add_source_qwen4(const llama_safetensors_tensor & tensor, const std::string & relative) {
        if (relative == "pos_embed.weight") {
            // Qwen3-VL interpolates this table for dynamic image sizes, and the
            // ggml interpolation operation requires F32 input.
            bind_plain("v.position_embd.weight", tensor, transform::TO_F32);
            return;
        }
        if (relative.rfind("merger.", 0) == 0) {
            const std::string suffix = relative.substr(std::strlen("merger."));
            if (suffix.rfind("norm.", 0) == 0) {
                bind_plain("v.post_ln." + suffix.substr(std::strlen("norm.")), tensor);
            } else if (suffix.rfind("linear_fc1.", 0) == 0) {
                bind_plain("mm.0." + suffix.substr(std::strlen("linear_fc1.")), tensor);
            } else if (suffix.rfind("linear_fc2.", 0) == 0) {
                bind_plain("mm.2." + suffix.substr(std::strlen("linear_fc2.")), tensor);
            } else {
                throw std::runtime_error("unsupported Qwen4 vision merger tensor '" + tensor.name + "'");
            }
            return;
        }
        static const std::unordered_map<std::string, std::string> tails = {
            { "attn.proj.weight",       "attn_out.weight" },
            { "attn.proj.bias",         "attn_out.bias" },
            { "attn.qkv.weight",        "attn_qkv.weight" },
            { "attn.qkv.bias",          "attn_qkv.bias" },
            { "mlp.linear_fc1.weight",  "ffn_up.weight" },
            { "mlp.linear_fc1.bias",    "ffn_up.bias" },
            { "mlp.linear_fc2.weight",  "ffn_down.weight" },
            { "mlp.linear_fc2.bias",    "ffn_down.bias" },
            { "norm1.weight",           "ln1.weight" },
            { "norm1.bias",             "ln1.bias" },
            { "norm2.weight",           "ln2.weight" },
            { "norm2.bias",             "ln2.bias" },
        };
        if (bind_block(tensor, relative, tails, "Qwen4")) {
            return;
        }
        throw std::runtime_error("unsupported Qwen4 vision tensor '" + tensor.name + "'");
    }

    // "blocks.<n>.<tail>" -> "v.blk.<n>.<tails[tail]>"; false when relative is not a block tensor
    bool bind_block(const llama_safetensors_tensor & tensor, const std::string & relative,
                    const std::unordered_map<std::string, std::string> & tails, const char * family_name) {
        if (relative.rfind("blocks.", 0) != 0) {
            return false;
        }
        const size_t index_begin = std::strlen("blocks.");
        const size_t index_end = relative.find('.', index_begin);
        if (index_end == std::string::npos || index_end == index_begin) {
            throw std::runtime_error(std::string("invalid ") + family_name + " vision block tensor '" + tensor.name + "'");
        }
        const std::string index_text = relative.substr(index_begin, index_end - index_begin);
        if (!std::all_of(index_text.begin(), index_text.end(), [](char c) { return c >= '0' && c <= '9'; })) {
            throw std::runtime_error(std::string("invalid ") + family_name + " vision block index in '" + tensor.name + "'");
        }
        const auto mapped = tails.find(relative.substr(index_end + 1));
        if (mapped == tails.end()) {
            throw std::runtime_error(std::string("unsupported ") + family_name + " vision block tensor '" + tensor.name + "'");
        }
        bind_plain("v.blk." + index_text + "." + mapped->second, tensor);
        return true;
    }

    void add_source_glm5(const llama_safetensors_tensor & tensor, const std::string & relative) {
        if (relative.rfind("post_layernorm.", 0) == 0) {
            bind_plain("v.post_ln." + relative.substr(std::strlen("post_layernorm.")), tensor);
            return;
        }
        if (relative.rfind("downsample.", 0) == 0) {
            // Conv2D patch merger: passed through unchanged (ggml_conv_2d handles BF16 kernels).
            bind_plain("mm.patch_merger." + relative.substr(std::strlen("downsample.")), tensor);
            return;
        }
        if (relative.rfind("merger.", 0) == 0) {
            const std::string suffix = relative.substr(std::strlen("merger."));
            if (suffix == "proj.weight") {
                bind_plain("mm.model.fc.weight", tensor);
            } else if (suffix.rfind("post_projection_norm.", 0) == 0) {
                bind_plain("mm.post_norm." + suffix.substr(std::strlen("post_projection_norm.")), tensor);
            } else if (suffix.rfind("gate_proj.", 0) == 0) {
                bind_plain("mm.gate." + suffix.substr(std::strlen("gate_proj.")), tensor);
            } else if (suffix.rfind("up_proj.", 0) == 0) {
                bind_plain("mm.up." + suffix.substr(std::strlen("up_proj.")), tensor);
            } else if (suffix.rfind("down_proj.", 0) == 0) {
                bind_plain("mm.down." + suffix.substr(std::strlen("down_proj.")), tensor);
            } else {
                throw std::runtime_error("unsupported GLM5-Next vision merger tensor '" + tensor.name + "'");
            }
            return;
        }
        static const std::unordered_map<std::string, std::string> tails = {
            { "attn.qkv.weight",       "attn_qkv.weight" },
            { "attn.qkv.bias",         "attn_qkv.bias" },
            { "attn.q_norm.weight",    "attn_q_norm.weight" },
            { "attn.k_norm.weight",    "attn_k_norm.weight" },
            { "attn.proj.weight",      "attn_out.weight" },
            { "attn.proj.bias",        "attn_out.bias" },
            { "mlp.gate_proj.weight",  "ffn_gate.weight" },
            { "mlp.gate_proj.bias",    "ffn_gate.bias" },
            { "mlp.up_proj.weight",    "ffn_up.weight" },
            { "mlp.up_proj.bias",      "ffn_up.bias" },
            { "mlp.down_proj.weight",  "ffn_down.weight" },
            { "mlp.down_proj.bias",    "ffn_down.bias" },
            { "norm1.weight",          "ln1.weight" },
            { "norm1.bias",            "ln1.bias" },
            { "norm2.weight",          "ln2.weight" },
            { "norm2.bias",            "ln2.bias" },
        };
        if (bind_block(tensor, relative, tails, "GLM5-Next")) {
            return;
        }
        throw std::runtime_error("unsupported GLM5-Next vision tensor '" + tensor.name + "'");
    }
};

bool clip_safetensors_source::supports(const std::string & path) {
    const std::filesystem::path dir(path);
    if (!std::filesystem::is_directory(dir)) {
        return false;
    }
    if (!std::filesystem::is_regular_file(dir / "config.json") &&
        !std::filesystem::is_regular_file(dir / "params.json")) {
        return false;
    }
    try {
        const llama_safetensors_json config = llama_safetensors_read_model_config(dir);
        const vision_family fam = detect_family(dir, config);
        if (fam == vision_family::NONE) {
            return false;
        }
        return directory_has_tensor(dir, anchor_tensor_for(fam));
    } catch (...) {
        return false;
    }
}

clip_safetensors_source::clip_safetensors_source(const std::string & path) : impl_(new impl(path)) {}
clip_safetensors_source::~clip_safetensors_source() = default;

gguf_context * clip_safetensors_source::build_metadata() const {
    llama_safetensors_metadata_sink sink;
    sink.set_string("general.name", impl_->model_dir.filename().string() + " vision");
    sink.set_u32("general.file_type", impl_->quant ? impl_->quant->file_type() : 32u);
    sink.set_bool("clip.has_vision_encoder", true);

    std::vector<float> image_mean;
    std::vector<float> image_std;
    if (impl_->preprocessor.contains("image_mean") && impl_->preprocessor.at("image_mean").is_array()) {
        image_mean = impl_->preprocessor.at("image_mean").get<std::vector<float>>();
    }
    if (impl_->preprocessor.contains("image_std") && impl_->preprocessor.at("image_std").is_array()) {
        image_std = impl_->preprocessor.at("image_std").get<std::vector<float>>();
    }

    if (impl_->model_family == vision_family::PIXTRAL_MISTRAL) {
        const llama_safetensors_json & vision = impl_->config.at("vision_encoder");
        const uint32_t patch_size = checked_u32(vision, "patch_size");
        const uint32_t image_size = vision.contains("image_size")
            ? checked_u32(vision, "image_size")
            : checked_u32(vision, "max_image_size");

        sink.set_string("general.description", "Native Pixtral safetensors vision tower");
        sink.set_string("clip.projector_type", "pixtral");
        sink.set_bool("clip.use_silu", true);
        sink.set_u32("clip.vision.embedding_length", checked_u32(vision, "hidden_size"));
        sink.set_u32("clip.vision.feed_forward_length", checked_u32(vision, "intermediate_size"));
        sink.set_u32("clip.vision.block_count", checked_u32(vision, "num_hidden_layers"));
        sink.set_u32("clip.vision.projection_dim", checked_u32(impl_->config, "dim"));
        sink.set_u32("clip.vision.attention.head_count", checked_u32(vision, "num_attention_heads"));
        sink.set_f32("clip.vision.attention.layer_norm_epsilon", impl_->config.value("norm_eps", 1.0e-5f));
        sink.set_u32("clip.vision.patch_size", patch_size);
        sink.set_u32("clip.vision.image_size", image_size);

        if (vision.value("mm_projector_id", std::string()) == "patch_merge") {
            sink.set_u32("clip.vision.spatial_merge_size", checked_u32(vision, "spatial_merge_size"));
        }
        if (impl_->config.contains("gdp") && !impl_->config.at("gdp").is_null()) {
            const uint32_t max_image_size = vision.contains("max_image_size")
                ? checked_u32(vision, "max_image_size")
                : image_size;
            sink.set_u32("clip.vision.preproc_image_size", max_image_size);
            sink.set_string("clip.vision.image_resize_algo", "bicubic_opencv");
        }

        if (image_mean.size() < 3 || image_std.size() < 3) {
            // Mistral / Pixtral CLIP defaults (conversion/base.py)
            image_mean = { 0.48145466f, 0.4578275f, 0.40821073f };
            image_std  = { 0.26862954f, 0.26130258f, 0.27577711f };
        }
    } else if (impl_->model_family == vision_family::MUSE_GLIMMER) {
        const llama_safetensors_json & vision = impl_->config.at("vision_config");
        const llama_safetensors_json & text   = impl_->config.contains("text_config")
            ? impl_->config.at("text_config") : impl_->config;
        const uint32_t patch_size     = checked_u32(vision, "patch_size");
        const uint32_t merge_size     = vision.value("merge_size", 2u);
        const uint32_t pos_emb_height = checked_u32(vision, "pos_emb_height");
        const bool is_1_5             = vision.value("use_ij_pos_encoding", false);

        sink.set_string("general.description", "Native Muse Glimmer safetensors vision tower");
        sink.set_string("clip.projector_type", is_1_5 ? "muse-glimmer-1.5" : "muse-glimmer");
        // Safetensors / EXL3 Q and K projections keep HuggingFace rotate_half (NEOX) layout
        sink.set_bool("clip.vision.rope_neox", true);
        sink.set_u32("clip.vision.embedding_length", checked_u32(vision, "hidden_size"));
        sink.set_u32("clip.vision.feed_forward_length", checked_u32(vision, "intermediate_size"));
        sink.set_u32("clip.vision.block_count", checked_u32(vision, "num_hidden_layers"));
        sink.set_u32("clip.vision.projection_dim", checked_u32(text, "hidden_size"));
        sink.set_u32("clip.vision.attention.head_count", checked_u32(vision, "num_attention_heads"));
        sink.set_f32("clip.vision.attention.layer_norm_epsilon", vision.value("layer_norm_eps", 1.0e-5f));
        sink.set_u32("clip.vision.patch_size", patch_size);
        sink.set_u32("clip.vision.spatial_merge_size", merge_size);
        sink.set_u32("clip.vision.image_size", pos_emb_height * patch_size * merge_size);

        if (image_mean.size() < 3 || image_std.size() < 3) {
            image_mean = { 0.5f, 0.5f, 0.5f };
            image_std  = { 0.5f, 0.5f, 0.5f };
        }
    } else {
        const llama_safetensors_json & vision = impl_->config.at("vision_config");
        const llama_safetensors_json & text   = impl_->config.at("text_config");
        const uint32_t patch_size = checked_u32(vision, "patch_size");
        const uint32_t merge = vision.value("spatial_merge_size", 2u);

        sink.set_u32("clip.vision.embedding_length", checked_u32(vision, "hidden_size"));
        sink.set_u32("clip.vision.feed_forward_length", checked_u32(vision, "intermediate_size"));
        sink.set_u32("clip.vision.block_count", checked_u32(vision, "depth"));
        sink.set_u32("clip.vision.projection_dim", checked_u32(text, "hidden_size"));
        sink.set_u32("clip.vision.attention.head_count", checked_u32(vision, "num_heads"));
        sink.set_u32("clip.vision.patch_size", patch_size);
        sink.set_u32("clip.vision.spatial_merge_size", merge);

        if (impl_->model_family == vision_family::GLM5_NEXT) {
            sink.set_string("general.description", "Native GLM5-Next safetensors vision tower");
            sink.set_string("clip.projector_type", "glm5v");
            // GLM5-Next uses a SwiGLU FFN; the runtime hard-requires use_silu, the
            // clamp, and the image-token pixel budgets (converted from token counts).
            sink.set_bool("clip.use_silu", true);
            sink.set_f32("clip.vision.attention.layer_norm_epsilon", vision.value("rms_norm_eps", 1.0e-5f));
            sink.set_u32("clip.vision.image_size", checked_u32(vision, "image_size"));
            sink.set_f32("clip.vision.swiglu_clamp", vision.at("swiglu_limit").get<float>());

            const uint64_t pixels_per_token = static_cast<uint64_t>(patch_size) * merge * patch_size * merge;
            const uint64_t min_tokens = impl_->preprocessor.at("min_image_tokens").get<uint64_t>();
            const uint64_t max_tokens = impl_->preprocessor.at("max_image_tokens").get<uint64_t>();
            const uint64_t min_pixels = min_tokens * pixels_per_token;
            const uint64_t max_pixels = max_tokens * pixels_per_token;
            if (max_pixels == 0 || max_pixels > std::numeric_limits<uint32_t>::max()) {
                throw std::runtime_error("GLM5-Next vision image pixel budget is out of range");
            }
            sink.set_u32("clip.vision.image_min_pixels", static_cast<uint32_t>(min_pixels));
            sink.set_u32("clip.vision.image_max_pixels", static_cast<uint32_t>(max_pixels));
        } else {
            const uint32_t n_positions = checked_u32(vision, "num_position_embeddings");
            const uint32_t grid = static_cast<uint32_t>(std::llround(std::sqrt(static_cast<double>(n_positions))));
            if (static_cast<uint64_t>(grid) * grid != n_positions) {
                throw std::runtime_error("Qwen4 vision position count is not a square grid");
            }
            sink.set_string("general.description", "Native Qwen4 safetensors vision tower");
            sink.set_string("clip.projector_type", "qwen3vl_merger");
            sink.set_bool("clip.use_gelu", true);
            sink.set_f32("clip.vision.attention.layer_norm_epsilon", text.value("rms_norm_eps", 1.0e-6f));
            sink.set_u32("clip.vision.image_size", grid * patch_size);
        }
    }

    if (image_mean.size() < 3 || image_std.size() < 3) {
        throw std::runtime_error("vision preprocessor image statistics are incomplete");
    }
    sink.set_f32_array("clip.vision.image_mean", image_mean.data(), image_mean.size());
    sink.set_f32_array("clip.vision.image_std", image_std.data(), image_std.size());
    return sink.release();
}

ggml_context * clip_safetensors_source::build_tensor_metadata() const {
    ggml_init_params params = {
        /*.mem_size   =*/ (impl_->bindings.size() + 1) * ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * context = ggml_init(params);
    if (!context) {
        throw std::runtime_error("failed to allocate vision tensor metadata");
    }
    try {
        for (const auto & entry : impl_->bindings) {
            const impl::binding & binding = entry.second;
            ggml_tensor * tensor = ggml_new_tensor(
                context, binding.type, static_cast<int>(binding.ne.size()), binding.ne.data());
            ggml_set_name(tensor, entry.first.c_str());
        }
    } catch (...) {
        ggml_free(context);
        throw;
    }
    return context;
}

size_t clip_safetensors_source::tensor_count() const {
    return impl_->bindings.size();
}

size_t clip_safetensors_source::model_size() const {
    size_t total = 0;
    for (const auto & entry : impl_->bindings) {
        const impl::binding & binding = entry.second;
        size_t elements = 1;
        for (int64_t extent : binding.ne) {
            if (elements > std::numeric_limits<size_t>::max() / static_cast<size_t>(extent)) {
                throw std::runtime_error("vision tensor size overflows size_t");
            }
            elements *= static_cast<size_t>(extent);
        }
        total += ggml_row_size(binding.type, elements);
    }
    return total;
}

bool clip_safetensors_source::load(const std::string & canonical_name, ggml_tensor * destination) const {
    const auto found = impl_->bindings.find(canonical_name);
    if (found == impl_->bindings.end()) {
        return false;
    }
    const impl::binding & binding = found->second;
    if (destination->type != binding.type ||
        ggml_nbytes(destination) != ggml_row_size(binding.type, ggml_nelements(destination))) {
        throw std::runtime_error("vision destination contract changed for '" + canonical_name + "'");
    }

    std::vector<uint8_t> bytes;
    if (binding.kind == impl::transform::QUANT) {
        bytes = impl_->quant->finalize(*binding.quant_binding, impl_->quant->read(*binding.quant_binding));
    } else if (binding.kind == impl::transform::NONE) {
        bytes = impl_->registry.read(*binding.source);
    } else if (binding.kind == impl::transform::TO_F32) {
        const std::vector<uint8_t> source = impl_->registry.read(*binding.source);
        const size_t n = ggml_nelements(destination);
        bytes.resize(n * sizeof(float));
        if (binding.source->dtype == llama_safetensors_dtype::BF16) {
            ggml_bf16_to_fp32_row(reinterpret_cast<const ggml_bf16_t *>(source.data()),
                                  reinterpret_cast<float *>(bytes.data()), n);
        } else if (binding.source->dtype == llama_safetensors_dtype::F16) {
            ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t *>(source.data()),
                                  reinterpret_cast<float *>(bytes.data()), n);
        } else if (binding.source->dtype == llama_safetensors_dtype::F32) {
            bytes = source;
        } else {
            throw std::runtime_error("vision TO_F32 tensor has an unsupported source dtype");
        }
    } else if (binding.kind == impl::transform::ROW_SLICE_F32) {
        const size_t dim = static_cast<size_t>(binding.source->shape[1]);
        const size_t elem_size = llama_safetensors_dtype_size(binding.source->dtype);
        const size_t row_bytes = dim * elem_size;
        const uint64_t row_offset = static_cast<uint64_t>(binding.slice_index) * row_bytes;
        std::vector<uint8_t> row_raw(row_bytes);
        impl_->registry.read_into(*binding.source, row_offset, row_raw.data(), row_bytes);
        bytes.resize(dim * sizeof(float));
        if (binding.source->dtype == llama_safetensors_dtype::BF16) {
            ggml_bf16_to_fp32_row(reinterpret_cast<const ggml_bf16_t *>(row_raw.data()),
                                  reinterpret_cast<float *>(bytes.data()), dim);
        } else if (binding.source->dtype == llama_safetensors_dtype::F16) {
            ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t *>(row_raw.data()),
                                  reinterpret_cast<float *>(bytes.data()), dim);
        } else if (binding.source->dtype == llama_safetensors_dtype::F32) {
            bytes = std::move(row_raw);
        } else {
            throw std::runtime_error("vision row-slice tensor has an unsupported source dtype");
        }
    } else if (binding.kind == impl::transform::GLIMMER_PATCH_TEMPORAL_SLICE) {
        const std::vector<uint8_t> source = impl_->registry.read(*binding.source);
        const size_t element_size = llama_safetensors_dtype_size(binding.source->dtype);
        const size_t slab_elements = 3u * static_cast<size_t>(binding.patch_size) * binding.patch_size;
        const size_t slab_bytes = slab_elements * element_size;
        const size_t n_embd = static_cast<size_t>(binding.source->shape[0]);
        bytes.resize(n_embd * slab_bytes);
        for (size_t o = 0; o < n_embd; ++o) {
            const size_t source_offset = (o * binding.patch_temporal + binding.slice_index) * slab_bytes;
            std::memcpy(bytes.data() + o * slab_bytes, source.data() + source_offset, slab_bytes);
        }
    } else {
        const std::vector<uint8_t> source = impl_->registry.read(*binding.source);
        const size_t element_size = llama_safetensors_dtype_size(binding.source->dtype);
        const size_t plane_elements = static_cast<size_t>(binding.source->shape[3] * binding.source->shape[4]);
        const size_t plane_bytes = plane_elements * element_size;
        const size_t outer = static_cast<size_t>(binding.source->shape[0] * binding.source->shape[1]);
        bytes.resize(outer * plane_bytes);
        for (size_t i = 0; i < outer; ++i) {
            const size_t source_offset = (i * binding.source->shape[2] + binding.slice_index) * plane_bytes;
            std::memcpy(bytes.data() + i * plane_bytes, source.data() + source_offset, plane_bytes);
        }
    }
    if (bytes.size() != ggml_nbytes(destination)) {
        throw std::runtime_error("vision materialization has the wrong size for '" + canonical_name + "'");
    }
    ggml_backend_tensor_set(destination, bytes.data(), 0, bytes.size());
    return true;
}
