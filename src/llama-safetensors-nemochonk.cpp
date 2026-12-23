#include "llama-safetensors-nemochonk.h"

#include "llama-safetensors-metadata.h"
#include "llama-safetensors-templates.h"
#include "llama-safetensors-tensor.h"
#include "llama.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <memory>
#include <mutex>
#include <regex>
#include <stdexcept>
#include <string_view>
#include <thread>

namespace {

// Bound transient read/repack buffers independently of host CPU count. Join
// existing workers even if starting another thread or reading a shard fails.
template <class F> void for_each_expert(size_t n, F fn) {
    const size_t nt = std::min({n, size_t(8), size_t(std::max(1u, std::thread::hardware_concurrency()))});
    std::atomic<size_t> next{0};
    std::exception_ptr error;
    std::mutex mutex;
    auto worker = [&]() {
        try {
            for (size_t i; (i = next.fetch_add(1)) < n;) {
                fn(i);
            }
        } catch (...) {
            next.store(n);
            std::lock_guard<std::mutex> guard(mutex);
            if (!error) error = std::current_exception();
        }
    };
    std::vector<std::thread> workers;
    workers.reserve(nt);
    try {
        for (size_t i = 1; i < nt; ++i) workers.emplace_back(worker);
        worker();
    } catch (...) {
        next.store(n);
        for (auto & w : workers) w.join();
        throw;
    }
    for (auto & w : workers) w.join();
    if (error) std::rethrow_exception(error);
}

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

std::vector<float> to_f32_vec(const llama_safetensors_tensor & tensor, const std::vector<uint8_t> & raw) {
    std::vector<uint8_t> f32;
    switch (tensor.dtype) {
        case llama_safetensors_dtype::F32:  f32 = raw; break;
        case llama_safetensors_dtype::BF16: f32 = llama_safetensors_bf16_to_f32(raw); break;
        case llama_safetensors_dtype::F16:  f32 = llama_safetensors_f16_to_f32(raw); break;
        default:
            throw std::runtime_error("unsupported NemoChonk float dtype for '" + tensor.name + "'");
    }
    if (f32.size() % sizeof(float)) {
        throw std::runtime_error("misaligned NemoChonk float data: " + tensor.name);
    }
    std::vector<float> out(f32.size() / sizeof(float));
    std::memcpy(out.data(), f32.data(), f32.size());
    return out;
}

std::vector<uint8_t> f32_vec_to_bytes(const std::vector<float> & v) {
    std::vector<uint8_t> out(v.size() * sizeof(float));
    std::memcpy(out.data(), v.data(), out.size());
    return out;
}

// Reorder rows from (n_heads, n_householder, per_head, cols) -> (n_householder, n_heads, per_head, cols)
std::vector<uint8_t> reorder_gdp_rows(
        const std::vector<uint8_t> & src, size_t total_rows, size_t row_bytes,
        uint32_t n_heads, uint32_t n_householder) {
    const size_t group = size_t(n_heads) * size_t(n_householder);
    if (!group || !total_rows || total_rows % group || src.size() % total_rows || src.size() / total_rows != row_bytes) {
        throw std::runtime_error("invalid NemoChonk GDP row dimensions for update reordering");
    }
    const size_t per_head = total_rows / group;
    std::vector<uint8_t> dst(src.size());
    for (uint32_t h = 0; h < n_heads; ++h) {
        for (uint32_t r = 0; r < n_householder; ++r) {
            const size_t src_row = (size_t(h) * n_householder + r) * per_head;
            const size_t dst_row = (size_t(r) * n_heads + h) * per_head;
            std::memcpy(dst.data() + dst_row * row_bytes,
                        src.data() + src_row * row_bytes,
                        per_head * row_bytes);
        }
    }
    return dst;
}

// Repack one expert's Mistral MXFP4 (weight U8 [rows, cols/2], weight_scale U8 [rows, cols/32])
// into ggml block_mxfp4 ([rows, cols/32 * 17]) matching conversion/base.py::repack_mxfp4_blocks.
void repack_mxfp4_expert(
        const uint8_t * packed, const uint8_t * scales, uint8_t * dst,
        size_t rows, size_t packed_cols) {
    const size_t cols = packed_cols * 2;
    const size_t n_blocks = cols / 32;
    for (size_t r = 0; r < rows; ++r) {
        const uint8_t * p_row = packed + r * packed_cols;
        const uint8_t * s_row = scales + r * n_blocks;
        uint8_t * d_row = dst + r * n_blocks * 17;
        for (size_t b = 0; b < n_blocks; ++b) {
            uint8_t * blk = d_row + b * 17;
            blk[0] = s_row[b];
            const uint8_t * pb = p_row + b * 16;
            uint8_t vals[32];
            for (int j = 0; j < 16; ++j) {
                vals[2 * j]     = pb[j] & 0x0Fu;
                vals[2 * j + 1] = (pb[j] >> 4) & 0x0Fu;
            }
            for (int j = 0; j < 16; ++j) {
                blk[1 + j] = static_cast<uint8_t>(vals[j] | (vals[j + 16] << 4));
            }
        }
    }
}

}  // namespace

llama_safetensors_nemochonk_importer::llama_safetensors_nemochonk_importer(
        const std::filesystem::path & model_dir,
        llama_safetensors_json        config,
        llama_safetensors_io_mode     io_mode) :
    model_dir_(model_dir),
    config_(std::move(config)) {
    n_embd_       = config_.at("dim").get<uint32_t>();
    n_ff_         = config_.at("hidden_dim").get<uint32_t>();
    n_head_       = config_.at("n_heads").get<uint32_t>();
    n_head_kv_    = config_.at("n_kv_heads").get<uint32_t>();
    head_dim_     = config_.at("head_dim").get<uint32_t>();
    n_vocab_      = config_.at("vocab_size").get<uint32_t>();
    rms_norm_eps_ = config_.value("norm_eps", 1e-5f);

    const auto & moe = config_.at("moe");
    n_expert_            = moe.at("num_experts").get<uint32_t>();
    n_expert_used_       = moe.at("num_experts_per_tok").get<uint32_t>();
    n_expert_shared_     = moe.at("num_shared_experts").get<uint32_t>();
    n_ff_exp_            = moe.at("expert_hidden_dim").get<uint32_t>();
    moe_latent_size_     = moe.at("expert_latent_dim").get<uint32_t>();
    routed_scale_        = moe.at("routed_scale").get<float>();
    const std::string renorm = moe.value("renorm_strategy", std::string("NORMALIZED_SIGMOID"));
    expert_weights_norm_ = (renorm == "NORMALIZED_SIGMOID");
    router_bias_space_   = moe.value("router_bias_space", std::string("score"));

    const auto & dsa = config_.at("dsa");
    idx_n_head_   = dsa.at("n_heads").get<uint32_t>();
    idx_head_dim_ = dsa.at("head_dim").get<uint32_t>();
    idx_top_k_    = dsa.at("topk").get<uint32_t>();
    idx_norm_eps_ = dsa.value("norm_eps", 1e-6f);

    const auto & gdp = config_.at("gdp");
    ssm_conv_k_      = gdp.at("conv_kernel_size").get<uint32_t>();
    ssm_n_group_     = gdp.at("n_qk_heads").get<uint32_t>();
    ssm_d_state_     = gdp.at("qk_head_dim").get<uint32_t>();
    ssm_v_head_dim_  = gdp.at("v_head_dim").get<uint32_t>();
    ssm_householder_ = gdp.at("num_householder").get<uint32_t>();
    if (gdp.contains("decay") && gdp.at("decay").contains("lower_bound") &&
            !gdp.at("decay").at("lower_bound").is_null()) {
        ssm_decay_min_ = gdp.at("decay").at("lower_bound").get<float>();
    }

    const auto & wr = config_.at("residual").at("wide_residual");
    hc_mult_       = wr.at("num_residuals").get<uint32_t>();
    hc_max_forget_ = wr.at("retention").at("max_forget").get<float>();
    gdp_pre_reordered_ = config_.value("nemochonk_gdp_reordered", false);

    // Parse hybrid_layer_pattern into [M*][-E]? blocks matching conversion/nemochonk.py
    const std::string pattern = config_.at("hybrid_layer_pattern").get<std::string>();
    const uint32_t expected_sub = config_.at("n_layers").get<uint32_t>();
    if (pattern.size() != expected_sub) {
        throw std::runtime_error("NemoChonk hybrid_layer_pattern length does not match n_layers");
    }
    for (size_t pos = 0; pos < pattern.size(); ) {
        const char m = pattern[pos];
        if (m != 'M' && m != '*') {
            throw std::runtime_error("invalid NemoChonk hybrid_layer_pattern at pos " + std::to_string(pos));
        }
        block_info bi;
        bi.is_gdp   = (m == 'M');
        bi.attn_sub = int(pos);
        ++pos;
        if (pos < pattern.size() && (pattern[pos] == '-' || pattern[pos] == 'E')) {
            bi.has_dense = (pattern[pos] == '-');
            bi.has_moe   = (pattern[pos] == 'E');
            // In Mistral NemoChonk checkpoints, dense FFN ('-') is stored at layers.{pos},
            // whereas MoE ('E') shares layers.{attn_sub} with its preceding mixer!
            bi.ffn_sub   = bi.has_moe ? bi.attn_sub : int(pos);
            ++pos;
        }
        blocks_.push_back(bi);
    }
    n_layer_ = static_cast<uint32_t>(blocks_.size());

    registry_ = llama_safetensors_registry::load(model_dir_, io_mode);
    // Keep config_ without raw Mistral "quantization" key when passing to quant_adapters (which expects HF quantization_config)
    llama_safetensors_json qcfg = llama_safetensors_json::object();
    if (config_.contains("quantization_config")) {
        qcfg["quantization_config"] = config_.at("quantization_config");
    }
    quant_ = std::make_unique<llama_safetensors_quant_adapters>(qcfg, registry_);

    if (config_.contains("mtp") && config_.at("mtp").is_object() &&
            (registry_.find("mtp_linear.weight") != nullptr || registry_.find("mtp_linear.trellis") != nullptr)) {
        has_mtp_ = true;
        block_info mtp_bi;
        mtp_bi.is_gdp  = false;
        mtp_bi.has_moe = true;
        mtp_bi.is_mtp  = true;
        mtp_bi.attn_sub = 0;
        mtp_bi.ffn_sub  = 0;
        blocks_.push_back(mtp_bi);
    }

    tokenizer_ = llama_safetensors_read_model_tokenizer_json(model_dir_);
    const auto tekken_path = model_dir_ / "tekken.json";
    if (std::filesystem::is_regular_file(tekken_path)) {
        const auto tk = llama_safetensors_read_tokenizer_json(tekken_path);
        if (tk.contains("config") && tk.at("config").contains("pattern")) {
            const std::string pat = tk.at("config").at("pattern").get<std::string>();
            pre_tokenizer_ = (pat.find("\\p{N}{1,3}(?=(?:\\p{N}{3})*(?!\\p{N}))") != std::string::npos)
                ? "tekken-num3" : "tekken";
        }
    }
    chat_template_ = llama_safetensors_read_optional_text(model_dir_ / "chat_template.jinja");
    const auto tok_cfg_path = model_dir_ / "tokenizer_config.json";
    if (!chat_template_ && std::filesystem::is_regular_file(tok_cfg_path)) {
        const auto tok_cfg = llama_safetensors_read_json(tok_cfg_path);
        if (tok_cfg.contains("chat_template") && tok_cfg.at("chat_template").is_string()) {
            chat_template_ = tok_cfg.at("chat_template").get<std::string>();
        }
    }
    if (!chat_template_ || chat_template_->empty()) {
        chat_template_ = std::string(LLAMA_SAFETENSORS_NEMOCHONK_CHAT_TEMPLATE);
    }
}

bool llama_safetensors_nemochonk_importer::probe(const llama_safetensors_json & config) {
    if (config.value("model_type", std::string()) == "nemochonk") {
        return true;
    }
    return config.contains("hybrid_layer_pattern") && config.contains("gdp") &&
           config.contains("moe") && config.contains("dsa") && config.contains("residual");
}

std::string llama_safetensors_nemochonk_importer::sublayer_prefix(int sub_idx, bool is_mtp) const {
    if (is_mtp) {
        return "mtp_layers.0.";
    }
    return "layers." + std::to_string(sub_idx) + ".";
}

gguf_context * llama_safetensors_nemochonk_importer::build_metadata() const {
    llama_safetensors_metadata_sink sink;
    const std::string prefix = "nemochonk.";

    sink.set_string("general.architecture", "nemochonk");
    sink.set_string("general.type", "model");
    sink.set_string("general.name", model_dir_.filename().string());

    sink.set_u32(prefix + "vocab_size", n_vocab_);
    sink.set_u32(prefix + "context_length", config_.value("max_position_embeddings", 1048576U));
    sink.set_u32(prefix + "embedding_length", n_embd_);
    sink.set_u32(prefix + "block_count", static_cast<uint32_t>(blocks_.size()));
    if (has_mtp_) {
        sink.set_u32(prefix + "nextn_predict_layers", 1U);
    }

    const size_t n_all = blocks_.size();
    std::vector<uint32_t> n_kv_arr(n_all);
    std::vector<uint32_t> n_ff_arr(n_all);
    std::vector<uint32_t> n_ff_exp_arr(n_all);
    for (size_t i = 0; i < n_all; ++i) {
        n_kv_arr[i]     = blocks_[i].is_gdp    ? 0U        : n_head_kv_;
        n_ff_arr[i]     = blocks_[i].has_dense ? n_ff_     : 0U;
        n_ff_exp_arr[i] = blocks_[i].has_moe   ? n_ff_exp_ : 0U;
    }

    sink.set_u32(prefix + "attention.head_count", n_head_);
    sink.set_u32_array(prefix + "attention.head_count_kv", n_kv_arr.data(), n_kv_arr.size());
    sink.set_u32(prefix + "attention.key_length", head_dim_);
    sink.set_u32(prefix + "attention.value_length", head_dim_);
    sink.set_u32_array(prefix + "feed_forward_length", n_ff_arr.data(), n_ff_arr.size());

    sink.set_u32(prefix + "expert_count", n_expert_);
    sink.set_u32(prefix + "expert_used_count", n_expert_used_);
    sink.set_u32(prefix + "expert_shared_count", n_expert_shared_);
    sink.set_u32_array(prefix + "expert_feed_forward_length", n_ff_exp_arr.data(), n_ff_exp_arr.size());
    sink.set_f32(prefix + "expert_weights_scale", routed_scale_);
    sink.set_bool(prefix + "expert_weights_norm", expert_weights_norm_);
    sink.set_u32(prefix + "expert_gating_func", 2U); // LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID
    sink.set_u32(prefix + "moe_latent_size", moe_latent_size_);
    sink.set_string(prefix + "router_bias_space", router_bias_space_);

    sink.set_f32(prefix + "attention.layer_norm_rms_epsilon", rms_norm_eps_);
    sink.set_f32(prefix + "attention.layer_norm_epsilon", idx_norm_eps_);
    sink.set_u32(prefix + "attention.indexer.head_count", idx_n_head_);
    sink.set_u32(prefix + "attention.indexer.key_length", idx_head_dim_);
    sink.set_u32(prefix + "attention.indexer.top_k", idx_top_k_);

    sink.set_u32(prefix + "ssm.conv_kernel", ssm_conv_k_);
    sink.set_u32(prefix + "ssm.group_count", ssm_n_group_);
    sink.set_u32(prefix + "ssm.state_size", ssm_d_state_);
    sink.set_u32(prefix + "ssm.time_step_rank", ssm_n_group_);
    sink.set_u32(prefix + "ssm.inner_size", ssm_n_group_ * ssm_v_head_dim_);
    if (ssm_decay_min_) {
        sink.set_f32(prefix + "ssm.decay_min", *ssm_decay_min_);
    }

    sink.set_u32(prefix + "hyper_connection.count", hc_mult_);

    llama_safetensors_bpe_policy tokenizer_policy{
        pre_tokenizer_,
        n_vocab_,
        1U, // <s>
        2U, // </s>
        std::nullopt,
        false,
        {},
        true, // add_bos_token = true (matches MistralVocab)
    };
    llama_safetensors_emit_bpe_tokenizer(sink, tokenizer_, tokenizer_policy, chat_template_);
    sink.set_u32("tokenizer.ggml.unknown_token_id", 0U);
    return sink.release();
}

llama_safetensors_nemochonk_importer::target_spec
llama_safetensors_nemochonk_importer::resolve(const std::string & target_name) const {
    target_spec out;
    if (target_name == "token_embd.weight") {
        out.kind = spec_kind::PLAIN_OR_QUANT;
        out.source = plain_source("tok_embeddings.weight");
        return out;
    }
    if (target_name == "output_norm.weight") {
        out.kind = spec_kind::PLAIN_OR_QUANT;
        out.source = plain_source("norm.weight");
        return out;
    }
    if (target_name == "hc_head_read.weight") {
        out.kind = spec_kind::SIGMOID_F32;
        out.source = plain_source("wide_residual_readout.read_logit");
        return out;
    }
    if (auto p = map_projection("", target_name, "output", "output")) {
        out.kind = spec_kind::PLAIN_OR_QUANT;
        out.source = std::move(p);
        return out;
    }

    static const std::regex blk_re(R"(^blk\.([0-9]+)\.(.+)$)");
    std::smatch m;
    if (!std::regex_match(target_name, m, blk_re)) {
        return out;
    }
    const uint32_t bid = static_cast<uint32_t>(std::stoul(m[1].str()));
    if (bid >= blocks_.size()) {
        return out;
    }
    const block_info & bi = blocks_[bid];
    const std::string suffix = m[2].str();
    const std::string ap = sublayer_prefix(bi.attn_sub, bi.is_mtp);
    const std::string fp = bi.ffn_sub >= 0 ? sublayer_prefix(bi.ffn_sub, bi.is_mtp) : "";

    // Common attention norm & HC
    if (suffix == "attn_norm.weight") {
        out.kind = spec_kind::PLAIN_OR_QUANT;
        out.source = plain_source(ap + "attention_norm.weight");
        return out;
    }
    if (!bi.is_mtp) {
        if (suffix == "hc_attn_read.weight")  { out.kind = spec_kind::SIGMOID_F32;        out.source = plain_source(ap + "attention_connection.reader.read_logit"); return out; }
        if (suffix == "hc_attn_write.weight") { out.kind = spec_kind::TWO_SIGMOID_F32;    out.source = plain_source(ap + "attention_connection.writer.write_logit"); return out; }
        if (suffix == "hc_attn_mix.weight")   { out.kind = spec_kind::RETENTION_DIAG_F32; out.source = plain_source(ap + "attention_connection.writer.discount.retention_logit"); return out; }
    } else {
        if (auto p = map_projection("", suffix, "nextn.eh_proj", "mtp_linear")) { out.kind = spec_kind::PLAIN_OR_QUANT; out.source = std::move(p); return out; }
        if (suffix == "nextn.enorm.weight")            { out.kind = spec_kind::PLAIN_OR_QUANT; out.source = plain_source("mtp_norm_e.weight"); return out; }
        if (suffix == "nextn.hnorm.weight")            { out.kind = spec_kind::PLAIN_OR_QUANT; out.source = plain_source("mtp_norm_h.weight"); return out; }
        if (suffix == "nextn.shared_head_norm.weight") { out.kind = spec_kind::PLAIN_OR_QUANT; out.source = plain_source("mtp_norm.weight"); return out; }
    }

    // Attention / GDP projections
    if (bi.is_gdp) {
        if (auto p = map_projection(ap, suffix, "attn_q",      "attention.wq"))      { out.kind = spec_kind::PLAIN_OR_QUANT; out.source = std::move(p); return out; }
        if (auto p = map_projection(ap, suffix, "attn_output", "attention.wo"))      { out.kind = spec_kind::PLAIN_OR_QUANT; out.source = std::move(p); return out; }
        if (auto p = map_projection(ap, suffix, "attn_gate",   "attention.wo_gate")) { out.kind = spec_kind::PLAIN_OR_QUANT; out.source = std::move(p); return out; }
        if (auto p = map_projection(ap, suffix, "attn_k", "attention.wk")) {
            const bool is_exl3 = !p->module.empty() && registry_.find(p->module + ".trellis") != nullptr;
            out.kind = (!is_exl3 && !gdp_pre_reordered_ && p->quant_role == llama_safetensors_quant_role::WEIGHT)
                ? spec_kind::REORDER_GDP_UPDATES : spec_kind::PLAIN_OR_QUANT;
            out.source = std::move(p);
            return out;
        }
        if (auto p = map_projection(ap, suffix, "attn_v", "attention.wv")) {
            const bool is_exl3 = !p->module.empty() && registry_.find(p->module + ".trellis") != nullptr;
            out.kind = (!is_exl3 && !gdp_pre_reordered_ && p->quant_role == llama_safetensors_quant_role::WEIGHT)
                ? spec_kind::REORDER_GDP_UPDATES : spec_kind::PLAIN_OR_QUANT;
            out.source = std::move(p);
            return out;
        }
        if (suffix == "ssm_conv1d.weight") {
            out.kind = spec_kind::FUSED_GDP_CONV1D;
            out.block_id = int(bid);
            return out;
        }
        if (suffix == "ssm_alpha.weight") { out.kind = spec_kind::PLAIN_OR_QUANT; out.source = plain_source(ap + "attention.w_decay.weight"); return out; }
        if (suffix == "ssm_beta.weight")  {
            out.kind = gdp_pre_reordered_ ? spec_kind::PLAIN_OR_QUANT : spec_kind::REORDER_GDP_UPDATES;
            out.source = plain_source(ap + "attention.w_beta.weight");
            return out;
        }
        if (suffix == "ssm_a.weight")    { out.kind = spec_kind::NEG_EXP_F32;    out.source = plain_source(ap + "attention.decay.A_log"); return out; }
        if (suffix == "ssm_dt.bias")     { out.kind = spec_kind::PLAIN_OR_QUANT; out.source = plain_source(ap + "attention.decay.dt_bias"); return out; }
        if (suffix == "ssm_norm.weight") { out.kind = spec_kind::PLAIN_OR_QUANT; out.source = plain_source(ap + "attention.o_norm.weight"); return out; }
    } else {
        if (auto p = map_projection(ap, suffix, "attn_q",      "attention.wq")) { out.kind = spec_kind::PLAIN_OR_QUANT; out.source = std::move(p); return out; }
        if (auto p = map_projection(ap, suffix, "attn_k",      "attention.wk")) { out.kind = spec_kind::PLAIN_OR_QUANT; out.source = std::move(p); return out; }
        if (auto p = map_projection(ap, suffix, "attn_v",      "attention.wv")) { out.kind = spec_kind::PLAIN_OR_QUANT; out.source = std::move(p); return out; }
        if (auto p = map_projection(ap, suffix, "attn_output", "attention.wo")) { out.kind = spec_kind::PLAIN_OR_QUANT; out.source = std::move(p); return out; }
        if (suffix == "indexer.q_norm.weight") { out.kind = spec_kind::PLAIN_OR_QUANT; out.source = plain_source(ap + "attention.indexer.q_input_norm.weight"); return out; }
        if (suffix == "indexer.q_norm.bias")   { out.kind = spec_kind::PLAIN_OR_QUANT; out.source = plain_source(ap + "attention.indexer.q_input_norm.bias"); return out; }
        if (suffix == "indexer.k_norm.weight") { out.kind = spec_kind::PLAIN_OR_QUANT; out.source = plain_source(ap + "attention.indexer.k_norm.weight"); return out; }
        if (suffix == "indexer.k_norm.bias")   { out.kind = spec_kind::PLAIN_OR_QUANT; out.source = plain_source(ap + "attention.indexer.k_norm.bias"); return out; }
        if (auto p = map_projection(ap, suffix, "indexer.attn_q_b", "attention.indexer.wq_b")) { out.kind = spec_kind::PLAIN_OR_QUANT; out.source = std::move(p); return out; }
        if (auto p = map_projection(ap, suffix, "indexer.attn_k",   "attention.indexer.wk"))   { out.kind = spec_kind::PLAIN_OR_QUANT; out.source = std::move(p); return out; }
        if (suffix == "indexer.proj.weight")   { out.kind = spec_kind::PLAIN_OR_QUANT; out.source = plain_source(ap + "attention.indexer.weights_proj.weight"); return out; }
    }

    // FFN / MoE
    if (!bi.has_dense && !bi.has_moe) {
        return out;
    }
    if (suffix == "ffn_norm.weight") { out.kind = spec_kind::PLAIN_OR_QUANT; out.source = plain_source(fp + "ffn_norm.weight"); return out; }
    if (!bi.is_mtp) {
        if (suffix == "hc_ffn_read.weight")  { out.kind = spec_kind::SIGMOID_F32;        out.source = plain_source(fp + "ffn_connection.reader.read_logit"); return out; }
        if (suffix == "hc_ffn_write.weight") { out.kind = spec_kind::TWO_SIGMOID_F32;    out.source = plain_source(fp + "ffn_connection.writer.write_logit"); return out; }
        if (suffix == "hc_ffn_mix.weight")   { out.kind = spec_kind::RETENTION_DIAG_F32; out.source = plain_source(fp + "ffn_connection.writer.discount.retention_logit"); return out; }
    }

    if (bi.has_dense) {
        if (auto p = map_projection(fp, suffix, "ffn_up",   "ffn.ffn.w1")) { out.kind = spec_kind::PLAIN_OR_QUANT; out.source = std::move(p); return out; }
        if (auto p = map_projection(fp, suffix, "ffn_down", "ffn.ffn.w2")) { out.kind = spec_kind::PLAIN_OR_QUANT; out.source = std::move(p); return out; }
        return out;
    }

    // Latent MoE
    if (!bi.is_mtp && suffix == "hc_moe_read.weight") {
        out.kind = spec_kind::SIGMOID_F32;
        out.source = plain_source(fp + "shortcut_moe_reader.read_logit");
        return out;
    }
    if (suffix == "ffn_pre_exp_norm.weight") { out.kind = spec_kind::PLAIN_OR_QUANT; out.source = plain_source(fp + "shortcut_moe_pre_norm.weight"); return out; }
    if (suffix == "ffn_gate_inp.weight")     { out.kind = spec_kind::PLAIN_OR_QUANT; out.source = plain_source(fp + "gate.weight"); return out; }
    if (suffix == "exp_probs_b.bias")        { out.kind = spec_kind::PLAIN_OR_QUANT; out.source = plain_source(fp + "router_biases"); return out; }
    if (suffix == "ffn_routed_norm.weight")  { out.kind = spec_kind::PLAIN_OR_QUANT; out.source = plain_source(fp + "routed_expert_norm.weight"); return out; }
    if (auto p = map_projection(fp, suffix, "ffn_latent_down", "routed_expert_down_proj")) { out.kind = spec_kind::PLAIN_OR_QUANT; out.source = std::move(p); return out; }
    if (auto p = map_projection(fp, suffix, "ffn_latent_up",   "routed_expert_up_proj"))   { out.kind = spec_kind::PLAIN_OR_QUANT; out.source = std::move(p); return out; }
    if (auto p = map_projection(fp, suffix, "ffn_up_shexp",    "shared_experts.w1"))       { out.kind = spec_kind::PLAIN_OR_QUANT; out.source = std::move(p); return out; }
    if (auto p = map_projection(fp, suffix, "ffn_down_shexp",  "shared_experts.w2"))       { out.kind = spec_kind::PLAIN_OR_QUANT; out.source = std::move(p); return out; }

    // Stacked routed experts: ffn_up_exps / ffn_down_exps (.weight, .scale, .input_scale)
    std::string proj;
    llama_safetensors_quant_role role = llama_safetensors_quant_role::WEIGHT;
    bool is_exps = false;
    if (suffix == "ffn_up_exps.weight")        { proj = "w1"; role = llama_safetensors_quant_role::WEIGHT;       is_exps = true; }
    else if (suffix == "ffn_up_exps.scale")    { proj = "w1"; role = llama_safetensors_quant_role::WEIGHT_SCALE; is_exps = true; }
    else if (suffix == "ffn_up_exps.input_scale") { proj = "w1"; role = llama_safetensors_quant_role::INPUT_SCALE; is_exps = true; }
    else if (suffix == "ffn_down_exps.weight") { proj = "w2"; role = llama_safetensors_quant_role::WEIGHT;       is_exps = true; }
    else if (suffix == "ffn_down_exps.scale")  { proj = "w2"; role = llama_safetensors_quant_role::WEIGHT_SCALE; is_exps = true; }
    else if (suffix == "ffn_down_exps.input_scale") { proj = "w2"; role = llama_safetensors_quant_role::INPUT_SCALE; is_exps = true; }

    if (is_exps) {
        const std::string mod0 = fp + "experts.0." + proj;
        if (registry_.find(mod0 + ".trellis") != nullptr) {
            out.kind = spec_kind::STACK_EXPERTS_EXL3;
            out.role = role;
            out.stack_exl3.reserve(n_expert_);
            for (uint32_t e = 0; e < n_expert_; ++e) {
                const std::string mod = fp + "experts." + std::to_string(e) + "." + proj;
                auto binding = quant_->bind(mod, role);
                if (!binding) {
                    throw std::runtime_error("missing EXL3 binding for NemoChonk expert '" + mod + "'");
                }
                out.stack_exl3.push_back(std::move(*binding));
            }
            return out;
        }
        // Official Mistral packed MXFP4 experts (only .weight target exists; no .scale / .input_scale)
        if (role == llama_safetensors_quant_role::WEIGHT &&
                registry_.find(mod0 + ".weight") != nullptr &&
                registry_.find(mod0 + ".weight_scale") != nullptr) {
            out.kind = spec_kind::STACK_EXPERTS_MXFP4;
            out.stack_mxfp4_w.reserve(n_expert_);
            out.stack_mxfp4_s.reserve(n_expert_);
            for (uint32_t e = 0; e < n_expert_; ++e) {
                const std::string mod = fp + "experts." + std::to_string(e) + "." + proj;
                out.stack_mxfp4_w.push_back(mod + ".weight");
                out.stack_mxfp4_s.push_back(mod + ".weight_scale");
            }
            return out;
        }
    }
    return out;
}

llama_safetensors_tensor_binding
llama_safetensors_nemochonk_importer::map_plain(const llama_safetensors_source_name & src) const {
    return llama_safetensors_bind_tensor(*quant_, src);
}

bool llama_safetensors_nemochonk_importer::describe(
        const std::string & target_name,
        ggml_type & type,
        std::array<int64_t, GGML_MAX_DIMS> & ne) const {
    const target_spec spec = resolve(target_name);
    if (spec.kind == spec_kind::NONE) {
        return false;
    }
    ne.fill(1);
    switch (spec.kind) {
        case spec_kind::PLAIN_OR_QUANT: {
            const auto b = map_plain(*spec.source);
            return llama_safetensors_describe_tensor(registry_, b, type, ne);
        }
        case spec_kind::SIGMOID_F32:
        case spec_kind::TWO_SIGMOID_F32:
        case spec_kind::NEG_EXP_F32: {
            const auto * t = registry_.find(spec.source->source);
            if (!t) return false;
            type = GGML_TYPE_F32;
            ne[0] = static_cast<int64_t>(t->shape.at(0));
            return true;
        }
        case spec_kind::RETENTION_DIAG_F32: {
            const auto * t = registry_.find(spec.source->source);
            if (!t) return false;
            type = GGML_TYPE_F32;
            ne[0] = static_cast<int64_t>(hc_mult_);
            ne[1] = static_cast<int64_t>(hc_mult_);
            return true;
        }
        case spec_kind::REORDER_GDP_UPDATES: {
            const auto b = map_plain(*spec.source);
            return llama_safetensors_describe_tensor(registry_, b, type, ne);
        }
        case spec_kind::FUSED_GDP_CONV1D: {
            const auto & bi = blocks_[spec.block_id];
            const std::string ap = sublayer_prefix(bi.attn_sub, bi.is_mtp);
            const auto * q = registry_.find(ap + "attention.q_conv1d.weight");
            const auto * k = registry_.find(ap + "attention.k_conv1d.weight");
            const auto * v = registry_.find(ap + "attention.v_conv1d.weight");
            if (!q || !k || !v) return false;
            type = GGML_TYPE_F32;
            ne[0] = static_cast<int64_t>(ssm_conv_k_);
            ne[1] = static_cast<int64_t>(q->shape[0] + k->shape[0] + v->shape[0]);
            return true;
        }
        case spec_kind::STACK_EXPERTS_EXL3: {
            const auto & first = spec.stack_exl3.front();
            bool uniform_type = true;
            bool all_exl3_mul1 = true;
            for (const auto & item : spec.stack_exl3) {
                if (item.target_shape != first.target_shape) {
                    throw std::runtime_error("NemoChonk stacked experts must share shape");
                }
                if (item.target_type != first.target_type) uniform_type = false;
                if (!ggml_type_is_exl3(item.target_type) || ggml_type_is_exl3_mixed(item.target_type) ||
                        ggml_exl3_codebook(item.target_type) != 2) {
                    all_exl3_mul1 = false;
                }
            }
            if (uniform_type) {
                type = first.target_type;
                for (size_t d = 0; d < first.target_shape.size(); ++d) ne[d] = first.target_shape[d];
                ne[first.target_shape.size()] = static_cast<int64_t>(spec.stack_exl3.size());
            } else {
                if (!all_exl3_mul1 || first.target_shape.size() != 2 ||
                        first.target_shape[0] % 128 != 0 || first.target_shape[1] % 128 != 0) {
                    throw std::runtime_error("NemoChonk mixed-K experts require 128-aligned EXL3 mul1");
                }
                const size_t n_tiles = size_t(first.target_shape[0] / 16) * size_t(first.target_shape[1] / 16);
                size_t total_bytes = ggml_exl3_mix_header_bytes(static_cast<uint32_t>(spec.stack_exl3.size()));
                for (const auto & item : spec.stack_exl3) {
                    total_bytes += n_tiles * 16u * size_t(ggml_exl3_half_bits(item.target_type));
                }
                type = GGML_TYPE_EXL3_MIX;
                ne[0] = static_cast<int64_t>(total_bytes);
            }
            return true;
        }
        case spec_kind::STACK_EXPERTS_MXFP4: {
            const auto * w0 = registry_.find(spec.stack_mxfp4_w.front());
            if (!w0 || w0->shape.size() != 2) return false;
            type = GGML_TYPE_MXFP4;
            ne[0] = static_cast<int64_t>(w0->shape[1] * 2);
            ne[1] = static_cast<int64_t>(w0->shape[0]);
            ne[2] = static_cast<int64_t>(spec.stack_mxfp4_w.size());
            return true;
        }
        default:
            return false;
    }
}

size_t llama_safetensors_nemochonk_importer::tensor_capacity_hint() const {
    return registry_.tensors().size() + 512;
}

void llama_safetensors_nemochonk_importer::bind(const std::string & target_name) const {
    (void) target_name;
}

bool llama_safetensors_nemochonk_importer::load(
        const std::string & target_name, ggml_tensor * destination, bool check_tensor) const {
    const target_spec spec = resolve(target_name);
    if (spec.kind == spec_kind::PLAIN_OR_QUANT) {
        const auto b = map_plain(*spec.source);
        return llama_safetensors_load_tensor_direct(registry_, b, destination, check_tensor);
    }
    return false;
}

std::optional<llama_model_tensor_file_region>
llama_safetensors_nemochonk_importer::file_region(const ggml_tensor * destination) const {
    const target_spec spec = resolve(destination->name);
    if (spec.kind == spec_kind::PLAIN_OR_QUANT) {
        const auto b = map_plain(*spec.source);
        return llama_safetensors_tensor_file_region(registry_, b, destination);
    }
    return std::nullopt;
}

bool llama_safetensors_nemochonk_importer::can_stream(const std::string & target_name) const {
    const target_spec spec = resolve(target_name);
    if (spec.kind == spec_kind::PLAIN_OR_QUANT) {
        const auto b = map_plain(*spec.source);
        if (b.quant) return quant_->can_stream(*b.quant);
        return false;
    }
    return false;
}

void llama_safetensors_nemochonk_importer::stream(
        const std::string & target_name,
        const std::function<void(const void *, size_t)> & write) const {
    const target_spec spec = resolve(target_name);
    const auto b = map_plain(*spec.source);
    if (!b.quant || !quant_->can_stream(*b.quant)) {
        throw std::runtime_error("cannot stream NemoChonk tensor '" + target_name + "'");
    }
    quant_->stream(*b.quant, write);
}

std::vector<uint8_t> llama_safetensors_nemochonk_importer::materialize(
        const std::string & target_name,
        ggml_type           target_type,
        size_t              target_size) const {
    const target_spec spec = resolve(target_name);
    if (spec.kind == spec_kind::NONE) {
        throw std::runtime_error("missing NemoChonk tensor '" + target_name + "'");
    }
    std::vector<uint8_t> result;
    switch (spec.kind) {
        case spec_kind::PLAIN_OR_QUANT: {
            const auto b = map_plain(*spec.source);
            result = llama_safetensors_materialize_tensor(registry_, *quant_, b, target_type, target_size);
            break;
        }
        case spec_kind::SIGMOID_F32: {
            const auto * t = registry_.find(spec.source->source);
            auto vals = to_f32_vec(*t, registry_.read(*t));
            for (float & v : vals) v = 1.0f / (1.0f + std::exp(-v));
            result = f32_vec_to_bytes(vals);
            break;
        }
        case spec_kind::TWO_SIGMOID_F32: {
            const auto * t = registry_.find(spec.source->source);
            auto vals = to_f32_vec(*t, registry_.read(*t));
            for (float & v : vals) v = 2.0f / (1.0f + std::exp(-v));
            result = f32_vec_to_bytes(vals);
            break;
        }
        case spec_kind::RETENTION_DIAG_F32: {
            const auto * t = registry_.find(spec.source->source);
            auto vals = to_f32_vec(*t, registry_.read(*t));
            if (vals.size() != hc_mult_) {
                throw std::runtime_error("invalid NemoChonk retention vector: " + target_name);
            }
            std::vector<float> mat(size_t(hc_mult_) * size_t(hc_mult_), 0.0f);
            for (uint32_t i = 0; i < hc_mult_; ++i) {
                const float sig_neg = 1.0f / (1.0f + std::exp(vals[i]));
                mat[size_t(i) * hc_mult_ + i] = 1.0f - hc_max_forget_ * sig_neg;
            }
            result = f32_vec_to_bytes(mat);
            break;
        }
        case spec_kind::NEG_EXP_F32: {
            const auto * t = registry_.find(spec.source->source);
            auto vals = to_f32_vec(*t, registry_.read(*t));
            for (float & v : vals) v = -std::exp(v);
            result = f32_vec_to_bytes(vals);
            break;
        }
        case spec_kind::REORDER_GDP_UPDATES: {
            const auto b = map_plain(*spec.source);
            ggml_type ttype = GGML_TYPE_COUNT;
            std::array<int64_t, GGML_MAX_DIMS> tne;
            llama_safetensors_describe_tensor(registry_, b, ttype, tne);
            auto raw = llama_safetensors_materialize_tensor(registry_, *quant_, b, target_type, target_size);
            const size_t total_rows = static_cast<size_t>(tne[1]);
            if (!total_rows) throw std::runtime_error("empty NemoChonk GDP matrix: " + target_name);
            const size_t row_bytes  = raw.size() / total_rows;
            result = reorder_gdp_rows(raw, total_rows, row_bytes, ssm_n_group_, ssm_householder_);
            break;
        }
        case spec_kind::FUSED_GDP_CONV1D: {
            const auto & bi = blocks_[spec.block_id];
            const std::string ap = sublayer_prefix(bi.attn_sub, bi.is_mtp);
            const auto * tq = registry_.find(ap + "attention.q_conv1d.weight");
            const auto * tk = registry_.find(ap + "attention.k_conv1d.weight");
            const auto * tv = registry_.find(ap + "attention.v_conv1d.weight");
            auto fq = f32_vec_to_bytes(to_f32_vec(*tq, registry_.read(*tq)));
            auto fk = f32_vec_to_bytes(to_f32_vec(*tk, registry_.read(*tk)));
            auto fv = f32_vec_to_bytes(to_f32_vec(*tv, registry_.read(*tv)));
            const size_t rb = size_t(ssm_conv_k_) * sizeof(float);
            if (!gdp_pre_reordered_) {
                fk = reorder_gdp_rows(fk, static_cast<size_t>(tk->shape[0]), rb, ssm_n_group_, ssm_householder_);
                fv = reorder_gdp_rows(fv, static_cast<size_t>(tv->shape[0]), rb, ssm_n_group_, ssm_householder_);
            }
            result.reserve(fq.size() + fk.size() + fv.size());
            result.insert(result.end(), fq.begin(), fq.end());
            result.insert(result.end(), fk.begin(), fk.end());
            result.insert(result.end(), fv.begin(), fv.end());
            break;
        }
        case spec_kind::STACK_EXPERTS_EXL3: {
            const size_t n_exp = spec.stack_exl3.size();
            const bool mixed = target_type == GGML_TYPE_EXL3_MIX;
            if (!n_exp || (!mixed && target_size % n_exp)) {
                throw std::runtime_error("invalid stacked EXL3 dimensions: " + target_name);
            }
            std::vector<size_t> offsets(n_exp + 1);
            offsets[0] = mixed ? ggml_exl3_mix_header_bytes(n_exp) : 0;
            if (offsets[0] > target_size) {
                throw std::runtime_error("invalid stacked EXL3 header size: " + target_name);
            }
            for (size_t i = 0; i < n_exp; ++i) {
                const auto & item = spec.stack_exl3[i];
                // A packed trellis changes layout, but not byte count.
                const auto * src = mixed ? registry_.find(item.primary) : nullptr;
                if (mixed && !src) {
                    throw std::runtime_error("missing expert trellis: " + item.primary);
                }
                const uint64_t bytes = mixed ? src->size : target_size / n_exp;
                if (bytes > target_size - offsets[i]) {
                    throw std::runtime_error("stacked EXL3 expert exceeds destination: " + item.primary);
                }
                offsets[i + 1] = offsets[i] + bytes;
            }
            if (offsets.back() != target_size) {
                throw std::runtime_error("stacked EXL3 size mismatch: " + target_name);
            }
            result.resize(target_size);
            if (mixed) {
                auto * hdr = reinterpret_cast<ggml_exl3_mix_header *>(result.data());
                hdr->magic    = GGML_EXL3_MIX_MAGIC;
                hdr->n_expert = static_cast<uint32_t>(n_exp);
                hdr->k        = static_cast<uint32_t>(spec.stack_exl3.front().target_shape[0]);
                hdr->n        = static_cast<uint32_t>(spec.stack_exl3.front().target_shape[1]);
                auto * entries = reinterpret_cast<uint64_t *>(result.data() + sizeof(*hdr));
                for (size_t i = 0; i < n_exp; ++i) {
                    entries[i] = (uint64_t(offsets[i]) << 8) | ggml_exl3_half_bits(spec.stack_exl3[i].target_type);
                }
            }
            for_each_expert(n_exp, [&](size_t i) {
                const auto & item = spec.stack_exl3[i];
                auto part = quant_->finalize(item, quant_->read(item));
                if (part.size() != offsets[i + 1] - offsets[i]) {
                    throw std::runtime_error("invalid finalized expert size: " + item.primary);
                }
                std::copy(part.begin(), part.end(), result.begin() + offsets[i]);
            });
            break;
        }
        case spec_kind::STACK_EXPERTS_MXFP4: {
            const size_t n_exp = spec.stack_mxfp4_w.size();
            const auto * w0 = n_exp ? registry_.find(spec.stack_mxfp4_w.front()) : nullptr;
            if (!w0 || w0->shape.size() != 2 || !w0->shape[0] || !w0->shape[1] || w0->shape[1] % 16 ||
                    target_size % n_exp) {
                throw std::runtime_error("invalid stacked MXFP4 dimensions: " + target_name);
            }
            const size_t rows = w0->shape[0], packed_cols = w0->shape[1];
            const size_t exp_bytes = target_size / n_exp;
            if (exp_bytes % 17 || exp_bytes / 17 % rows || exp_bytes / 17 / rows != packed_cols / 16) {
                throw std::runtime_error("invalid stacked MXFP4 size: " + target_name);
            }
            result.resize(target_size);
            for_each_expert(n_exp, [&](size_t i) {
                const auto * tw = registry_.find(spec.stack_mxfp4_w[i]);
                const auto * ts = registry_.find(spec.stack_mxfp4_s[i]);
                if (!tw || !ts || tw->shape != w0->shape || ts->shape.size() != 2 ||
                        ts->shape[0] != rows || ts->shape[1] != packed_cols / 16 ||
                        tw->size != exp_bytes / 17 * 16 || ts->size != exp_bytes / 17) {
                    throw std::runtime_error("unmatched MXFP4 weight/scale: " + spec.stack_mxfp4_w[i]);
                }
                const auto bw = registry_.read(*tw);
                const auto bs = registry_.read(*ts);
                repack_mxfp4_expert(bw.data(), bs.data(), result.data() + i * exp_bytes, rows, packed_cols);
            });
            break;
        }
        default:
            break;
    }
    if (result.size() != target_size) {
        throw std::runtime_error(
            "NemoChonk tensor '" + target_name + "' size mismatch: got " +
            std::to_string(result.size()) + " expected " + std::to_string(target_size));
    }
    return result;
}

void llama_safetensors_nemochonk_importer::validate_complete() const {
    // Allow vision_encoder / patch_merger / vision_language_adapter / qscale_weight leftovers to stay unconsumed.
}
