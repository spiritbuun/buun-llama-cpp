#include "llama-safetensors-metadata.h"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <unordered_map>

namespace {

bool ends_with(std::string_view value, std::string_view suffix) {
    return value.size() >= suffix.size() && value.substr(value.size() - suffix.size()) == suffix;
}

bool starts_with(std::string_view value, std::string_view prefix) {
    return value.size() >= prefix.size() && value.substr(0, prefix.size()) == prefix;
}

uint64_t read_varint(std::string_view data, size_t & offset, std::string_view context) {
    uint64_t result = 0;
    for (unsigned shift = 0; shift < 64 && offset < data.size(); shift += 7) {
        const uint8_t byte = static_cast<uint8_t>(data[offset++]);
        result |= uint64_t(byte & 0x7f) << shift;
        if ((byte & 0x80) == 0) {
            return result;
        }
    }
    throw std::runtime_error("invalid protobuf varint in " + std::string(context));
}

std::string_view read_message(std::string_view data, size_t & offset, std::string_view context) {
    const uint64_t length = read_varint(data, offset, context);
    if (length > data.size() - offset) {
        throw std::runtime_error("truncated protobuf message in " + std::string(context));
    }
    const std::string_view result = data.substr(offset, static_cast<size_t>(length));
    offset += static_cast<size_t>(length);
    return result;
}

void skip_protobuf_field(std::string_view data, size_t & offset, uint32_t wire, std::string_view context) {
    switch (wire) {
        case 0: (void) read_varint(data, offset, context); return;
        case 1:
            if (data.size() - offset < 8) break;
            offset += 8;
            return;
        case 2: (void) read_message(data, offset, context); return;
        case 5:
            if (data.size() - offset < 4) break;
            offset += 4;
            return;
        default: break;
    }
    throw std::runtime_error("unsupported or truncated protobuf field in " + std::string(context));
}

struct spm_piece {
    std::string token;
    float       score = 0.0f;
    int32_t     type  = 1;
};

spm_piece parse_spm_piece(std::string_view data) {
    spm_piece result;
    size_t offset = 0;
    while (offset < data.size()) {
        const uint64_t tag   = read_varint(data, offset, "SentencePiece");
        const uint32_t field = tag >> 3;
        const uint32_t wire  = tag & 7;
        if (field == 1 && wire == 2) {
            result.token = std::string(read_message(data, offset, "SentencePiece.piece"));
        } else if (field == 2 && wire == 5) {
            if (data.size() - offset < sizeof(float)) {
                throw std::runtime_error("truncated SentencePiece score");
            }
            std::memcpy(&result.score, data.data() + offset, sizeof(float));
            offset += sizeof(float);
        } else if (field == 3 && wire == 0) {
            result.type = static_cast<int32_t>(read_varint(data, offset, "SentencePiece.type"));
        } else {
            skip_protobuf_field(data, offset, wire, "SentencePiece");
        }
    }
    if (result.token.empty()) {
        throw std::runtime_error("SentencePiece entry is missing its token");
    }
    if (result.type < 1 || result.type > 6) {
        throw std::runtime_error("SentencePiece entry has an unsupported type");
    }
    return result;
}

}  // namespace

llama_safetensors_json llama_safetensors_read_json(const std::filesystem::path & path) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("failed to open JSON file '" + path.string() + "'");
    }
    try {
        return llama_safetensors_json::parse(input);
    } catch (const llama_safetensors_json::exception & error) {
        throw std::runtime_error("invalid JSON in '" + path.string() + "': " + error.what());
    }
}

llama_safetensors_tokenizer_json llama_safetensors_read_tokenizer_json(
        const std::filesystem::path & path) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("failed to open tokenizer JSON file '" + path.string() + "'");
    }
    try {
        return llama_safetensors_tokenizer_json::parse(input);
    } catch (const llama_safetensors_tokenizer_json::exception & error) {
        throw std::runtime_error("invalid tokenizer JSON in '" + path.string() + "': " + error.what());
    }
}

namespace {

std::string tiktoken_b64_decode(std::string_view s) {
    static const auto dec = [] {
        std::array<int8_t, 256> t;
        t.fill(-1);
        for (int i = 0; i < 26; ++i) t['A' + i] = int8_t(i);
        for (int i = 0; i < 26; ++i) t['a' + i] = int8_t(26 + i);
        for (int i = 0; i < 10; ++i) t['0' + i] = int8_t(52 + i);
        t['+'] = 62; t['/'] = 63;
        return t;
    }();
    std::string out;
    out.reserve((s.size() * 3) / 4);
    uint32_t val = 0;
    int bits = -8;
    for (unsigned char c : s) {
        if (c == '=') break;
        const int8_t d = dec[c];
        if (d < 0) continue;
        val = (val << 6) | uint32_t(d);
        bits += 6;
        if (bits >= 0) {
            out.push_back(char((val >> bits) & 0xFFu));
            bits -= 8;
        }
    }
    return out;
}

std::string tiktoken_utf8_from_cp(uint32_t cp) {
    std::string s;
    if (cp < 0x80) {
        s.push_back(char(cp));
    } else if (cp < 0x800) {
        s.push_back(char(0xC0 | (cp >> 6)));
        s.push_back(char(0x80 | (cp & 0x3F)));
    } else {
        s.push_back(char(0xE0 | (cp >> 12)));
        s.push_back(char(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back(char(0x80 | (cp & 0x3F)));
    }
    return s;
}

const std::array<std::string, 256> & tiktoken_gpt2_lut() {
    static const auto table = [] {
        std::array<uint32_t, 256> cp {};
        std::array<bool, 256> direct {};
        for (int b = 33;  b <= 126; ++b) { cp[b] = uint32_t(b); direct[b] = true; }
        for (int b = 161; b <= 172; ++b) { cp[b] = uint32_t(b); direct[b] = true; }
        for (int b = 174; b <= 255; ++b) { cp[b] = uint32_t(b); direct[b] = true; }
        uint32_t n = 0;
        for (int b = 0; b < 256; ++b) {
            if (!direct[b]) cp[b] = 256u + n++;
        }
        std::array<std::string, 256> out;
        for (int b = 0; b < 256; ++b) out[b] = tiktoken_utf8_from_cp(cp[b]);
        return out;
    }();
    return table;
}

std::string tiktoken_raw_to_gpt2(const std::string & raw) {
    const auto & lut = tiktoken_gpt2_lut();
    std::string out;
    out.reserve(raw.size() * 2);
    for (unsigned char b : raw) out += lut[b];
    return out;
}

} // namespace

llama_safetensors_tokenizer_json llama_safetensors_read_model_tokenizer_json(const std::filesystem::path & model_dir) {
    if (std::filesystem::is_regular_file(model_dir / "tokenizer.json")) {
        return llama_safetensors_read_tokenizer_json(model_dir / "tokenizer.json");
    }
    if (std::filesystem::is_regular_file(model_dir / "tokenizer-compat" / "tokenizer.json")) {
        return llama_safetensors_read_tokenizer_json(model_dir / "tokenizer-compat" / "tokenizer.json");
    }
    const auto tekken_path = model_dir / "tekken.json";
    if (std::filesystem::is_regular_file(tekken_path)) {
        const auto tk = llama_safetensors_read_tokenizer_json(tekken_path);
        const auto & tk_cfg = tk.at("config");
        const uint32_t n_special = tk_cfg.value("default_num_special_tokens", 1000U);
        const uint32_t vocab_size = tk_cfg.value("default_vocab_size", 262144U);
        const uint32_t n_inner = vocab_size > n_special ? vocab_size - n_special : 0U;

        std::vector<std::pair<std::string, uint32_t>> raw_entries;
        std::unordered_map<std::string, uint32_t> rank_map;
        raw_entries.reserve(n_inner);
        rank_map.reserve(size_t(n_inner) * 2);

        for (const auto & item : tk.at("vocab")) {
            const uint32_t rank = item.at("rank").get<uint32_t>();
            if (rank >= n_inner) continue;
            std::string raw = tiktoken_b64_decode(item.at("token_bytes").get<std::string>());
            rank_map.emplace(raw, rank);
            raw_entries.emplace_back(std::move(raw), rank);
        }
        std::sort(raw_entries.begin(), raw_entries.end(),
                  [](const auto & a, const auto & b) { return a.second < b.second; });

        llama_safetensors_tokenizer_json vocab = llama_safetensors_tokenizer_json::object();
        llama_safetensors_tokenizer_json merges = llama_safetensors_tokenizer_json::array();
        for (const auto & [raw, rank] : raw_entries) {
            vocab[tiktoken_raw_to_gpt2(raw)] = rank + n_special;
            if (raw.size() <= 1) continue;
            std::vector<std::pair<size_t, size_t>> parts;
            parts.reserve(raw.size());
            for (size_t i = 0; i < raw.size(); ++i) parts.emplace_back(i, 1);
            while (parts.size() > 2) {
                uint32_t best_r = rank;
                size_t best_i = parts.size();
                for (size_t i = 0; i + 1 < parts.size(); ++i) {
                    std::string cand(raw.data() + parts[i].first, parts[i].second + parts[i + 1].second);
                    auto it = rank_map.find(cand);
                    if (it != rank_map.end() && it->second < best_r) {
                        best_r = it->second;
                        best_i = i;
                    }
                }
                if (best_i >= parts.size()) break;
                parts[best_i].second += parts[best_i + 1].second;
                parts.erase(parts.begin() + static_cast<ptrdiff_t>(best_i + 1));
            }
            if (parts.size() == 2) {
                std::string a(raw.data() + parts[0].first, parts[0].second);
                std::string b(raw.data() + parts[1].first, parts[1].second);
                merges.push_back(tiktoken_raw_to_gpt2(a) + " " + tiktoken_raw_to_gpt2(b));
            }
        }

        llama_safetensors_tokenizer_json added = llama_safetensors_tokenizer_json::array();
        if (tk.contains("special_tokens") && tk.at("special_tokens").is_array()) {
            for (const auto & sp : tk.at("special_tokens")) {
                const uint32_t rank = sp.at("rank").get<uint32_t>();
                if (rank >= n_special) continue;
                added.push_back({
                    { "id",      rank },
                    { "content", sp.at("token_str").get<std::string>() },
                    { "special", true },
                });
            }
        }
        return llama_safetensors_tokenizer_json{
            { "model", { { "vocab", std::move(vocab) }, { "merges", std::move(merges) } } },
            { "added_tokens", std::move(added) },
        };
    }
    const auto tik_path = model_dir / "tiktoken.model";
    if (!std::filesystem::is_regular_file(tik_path)) {
        throw std::runtime_error("failed to find tokenizer.json or tiktoken.model in '" + model_dir.string() + "'");
    }

    std::ifstream in(tik_path);
    if (!in.is_open()) {
        throw std::runtime_error("failed to open '" + tik_path.string() + "'");
    }
    std::vector<std::pair<std::string, uint32_t>> raw_entries;
    std::unordered_map<std::string, uint32_t> rank_map;
    raw_entries.reserve(256000);
    rank_map.reserve(512000);
    std::string line;
    while (std::getline(in, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ')) line.pop_back();
        if (line.empty()) continue;
        const size_t sp = line.find(' ');
        if (sp == std::string::npos) continue;
        std::string raw = tiktoken_b64_decode(std::string_view(line.data(), sp));
        uint32_t rank = static_cast<uint32_t>(std::stoul(line.substr(sp + 1)));
        rank_map.emplace(raw, rank);
        raw_entries.emplace_back(std::move(raw), rank);
    }
    std::sort(raw_entries.begin(), raw_entries.end(),
              [](const auto & a, const auto & b) { return a.second < b.second; });

    llama_safetensors_tokenizer_json vocab = llama_safetensors_tokenizer_json::object();
    llama_safetensors_tokenizer_json merges = llama_safetensors_tokenizer_json::array();

    for (const auto & [raw, rank] : raw_entries) {
        vocab[tiktoken_raw_to_gpt2(raw)] = rank;
        if (raw.size() <= 1) continue;
        std::vector<std::pair<size_t, size_t>> parts;
        parts.reserve(raw.size());
        for (size_t i = 0; i < raw.size(); ++i) parts.emplace_back(i, 1);
        while (parts.size() > 2) {
            uint32_t best_r = rank;
            size_t best_i = parts.size();
            for (size_t i = 0; i + 1 < parts.size(); ++i) {
                std::string cand(raw.data() + parts[i].first, parts[i].second + parts[i + 1].second);
                auto it = rank_map.find(cand);
                if (it != rank_map.end() && it->second < best_r) {
                    best_r = it->second;
                    best_i = i;
                }
            }
            if (best_i >= parts.size()) break;
            parts[best_i].second += parts[best_i + 1].second;
            parts.erase(parts.begin() + static_cast<ptrdiff_t>(best_i + 1));
        }
        if (parts.size() == 2) {
            std::string a(raw.data() + parts[0].first, parts[0].second);
            std::string b(raw.data() + parts[1].first, parts[1].second);
            merges.push_back(tiktoken_raw_to_gpt2(a) + " " + tiktoken_raw_to_gpt2(b));
        }
    }

    llama_safetensors_tokenizer_json added = llama_safetensors_tokenizer_json::array();
    const auto cfg_path = model_dir / "tokenizer_config.json";
    if (std::filesystem::is_regular_file(cfg_path)) {
        const auto cfg = llama_safetensors_read_tokenizer_json(cfg_path);
        if (cfg.contains("added_tokens_decoder") && cfg.at("added_tokens_decoder").is_object()) {
            for (const auto & [id_str, info] : cfg.at("added_tokens_decoder").items()) {
                added.push_back({
                    { "id",      static_cast<uint32_t>(std::stoul(id_str)) },
                    { "content", info.at("content").get<std::string>() },
                    { "special", info.value("special", false) },
                });
            }
        }
    }

    return llama_safetensors_tokenizer_json{
        { "model", { { "vocab", std::move(vocab) }, { "merges", std::move(merges) } } },
        { "added_tokens", std::move(added) },
    };
}

std::string llama_safetensors_read_text(const std::filesystem::path & path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("failed to open text file '" + path.string() + "'");
    }
    return std::string(std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>());
}

std::optional<std::string> llama_safetensors_read_optional_text(const std::filesystem::path & path) {
    if (!std::filesystem::exists(path)) {
        return std::nullopt;
    }
    return llama_safetensors_read_text(path);
}

llama_safetensors_metadata_sink::llama_safetensors_metadata_sink() : context_(gguf_init_empty()) {
    if (context_ == nullptr) {
        throw std::runtime_error("failed to allocate native safetensors metadata");
    }
}

llama_safetensors_metadata_sink::~llama_safetensors_metadata_sink() {
    gguf_free(context_);
}

void llama_safetensors_metadata_sink::set_string(std::string_view key, std::string_view value) {
    const std::string key_string(key);
    const std::string value_string(value);
    gguf_set_val_str(context_, key_string.c_str(), value_string.c_str());
}

void llama_safetensors_metadata_sink::set_u32(std::string_view key, uint32_t value) {
    const std::string key_string(key);
    gguf_set_val_u32(context_, key_string.c_str(), value);
}

void llama_safetensors_metadata_sink::set_i32(std::string_view key, int32_t value) {
    const std::string key_string(key);
    gguf_set_val_i32(context_, key_string.c_str(), value);
}

void llama_safetensors_metadata_sink::set_f32(std::string_view key, float value) {
    const std::string key_string(key);
    gguf_set_val_f32(context_, key_string.c_str(), value);
}

void llama_safetensors_metadata_sink::set_bool(std::string_view key, bool value) {
    const std::string key_string(key);
    gguf_set_val_bool(context_, key_string.c_str(), value);
}

void llama_safetensors_metadata_sink::set_f32_array(std::string_view key, const float * values, size_t count) {
    const std::string key_string(key);
    gguf_set_arr_data(context_, key_string.c_str(), GGUF_TYPE_FLOAT32, values, count);
}

void llama_safetensors_metadata_sink::set_bool_array(std::string_view key, const bool * values, size_t count) {
    const std::string key_string(key);
    gguf_set_arr_data(context_, key_string.c_str(), GGUF_TYPE_BOOL, values, count);
}

void llama_safetensors_metadata_sink::set_i32_array(std::string_view key, const int32_t * values, size_t count) {
    const std::string key_string(key);
    gguf_set_arr_data(context_, key_string.c_str(), GGUF_TYPE_INT32, values, count);
}

void llama_safetensors_metadata_sink::set_u32_array(std::string_view key, const uint32_t * values, size_t count) {
    const std::string key_string(key);
    gguf_set_arr_data(context_, key_string.c_str(), GGUF_TYPE_UINT32, values, count);
}

void llama_safetensors_metadata_sink::set_u64_array(std::string_view key, const uint64_t * values, size_t count) {
    const std::string key_string(key);
    gguf_set_arr_data(context_, key_string.c_str(), GGUF_TYPE_UINT64, values, count);
}

void llama_safetensors_metadata_sink::set_string_array(std::string_view key, const std::vector<std::string> & values) {
    std::vector<const char *> pointers(values.size());
    for (size_t i = 0; i < values.size(); ++i) {
        pointers[i] = values[i].c_str();
    }
    const std::string key_string(key);
    gguf_set_arr_str(context_, key_string.c_str(), pointers.data(), pointers.size());
}

gguf_context * llama_safetensors_metadata_sink::release() {
    gguf_context * result = context_;
    context_              = nullptr;
    return result;
}

void llama_safetensors_emit_sampling_defaults(llama_safetensors_metadata_sink &           sink,
                                              const llama_safetensors_json &              generation,
                                              const llama_safetensors_sampling_defaults & defaults) {
    if (!generation.is_object()) {
        throw std::runtime_error("generation configuration must be a JSON object");
    }
    sink.set_i32("general.sampling.top_k", generation.value("top_k", defaults.top_k));
    sink.set_f32("general.sampling.top_p", generation.value("top_p", defaults.top_p));
    sink.set_f32("general.sampling.temp", generation.value("temperature", defaults.temperature));
}

llama_safetensors_rope_config llama_safetensors_parse_rope(const llama_safetensors_json & rope,
                                                           std::array<int32_t, 4>         default_sections,
                                                           float default_partial_rotary_factor) {
    if (!rope.is_object()) {
        throw std::runtime_error("RoPE configuration must be a JSON object");
    }
    llama_safetensors_rope_config result{
        rope.at("rope_theta").get<float>(),
        rope.value("partial_rotary_factor", default_partial_rotary_factor),
        default_sections,
    };
    if (rope.contains("mrope_section")) {
        const auto configured = rope.at("mrope_section").get<std::vector<int32_t>>();
        if (configured.size() > result.mrope_sections.size()) {
            throw std::runtime_error("RoPE mrope_section contains more than four dimensions");
        }
        std::copy(configured.begin(), configured.end(), result.mrope_sections.begin());
    }
    return result;
}

uint32_t llama_safetensors_first_token_id(const llama_safetensors_json & value, std::string_view context) {
    if (value.is_array()) {
        if (value.empty()) {
            throw std::runtime_error(std::string(context) + " must not be an empty array");
        }
        return value.at(0).get<uint32_t>();
    }
    return value.get<uint32_t>();
}

void llama_safetensors_emit_bpe_tokenizer(llama_safetensors_metadata_sink &    sink,
                                          const llama_safetensors_tokenizer_json & tokenizer,
                                          const llama_safetensors_bpe_policy & policy,
                                          const std::optional<std::string> &   chat_template) {
    if (!tokenizer.is_object() || !tokenizer.contains("model") || !tokenizer.at("model").is_object()) {
        throw std::runtime_error("tokenizer.json is missing its model object");
    }
    const auto & model = tokenizer.at("model");
    if (!model.contains("vocab") || !model.at("vocab").is_object()) {
        throw std::runtime_error("tokenizer model is missing its vocabulary");
    }
    if (!model.contains("merges") || !model.at("merges").is_array()) {
        throw std::runtime_error("tokenizer model is missing its merge array");
    }

    std::vector<std::string> tokens(policy.vocab_size);
    std::vector<int32_t>     token_types(policy.vocab_size, 5);  // GGML unused token
    for (uint32_t id = 0; id < policy.vocab_size; ++id) {
        tokens[id] = "[PAD" + std::to_string(id) + "]";
    }
    for (const auto & [token, id_json] : model.at("vocab").items()) {
        const uint32_t id = id_json.get<uint32_t>();
        if (id >= policy.vocab_size) {
            throw std::runtime_error("tokenizer vocabulary id exceeds configured vocabulary size");
        }
        tokens[id]      = token;
        token_types[id] = 1;  // GGML normal token
    }

    const llama_safetensors_tokenizer_json empty_added = llama_safetensors_tokenizer_json::array();
    const auto & added_tokens = tokenizer.contains("added_tokens") ? tokenizer.at("added_tokens") : empty_added;
    if (!added_tokens.is_array()) {
        throw std::runtime_error("tokenizer added_tokens must be an array");
    }
    for (const auto & added : added_tokens) {
        const uint32_t id = added.at("id").get<uint32_t>();
        if (id >= policy.vocab_size) {
            throw std::runtime_error("added token id exceeds configured vocabulary size");
        }
        const std::string content = added.at("content").get<std::string>();
        tokens[id]                = content;
        bool looks_control        = added.value("special", false) || (policy.angle_pipe_tokens_are_control &&
                                                               starts_with(content, "<|") && ends_with(content, "|>"));
        for (const std::string & prefix : policy.control_token_prefixes) {
            looks_control |= starts_with(content, prefix);
        }
        token_types[id] = looks_control ? 3 : 4;  // control or user-defined
    }

    std::vector<std::string> merges;
    merges.reserve(model.at("merges").size());
    for (const auto & merge : model.at("merges")) {
        if (merge.is_array() && merge.size() == 2) {
            merges.push_back(merge[0].get<std::string>() + " " + merge[1].get<std::string>());
        } else if (merge.is_string()) {
            merges.push_back(merge.get<std::string>());
        } else {
            throw std::runtime_error("unsupported tokenizer merge entry");
        }
    }

    // Match SpecialVocab's precedence: post-processors override model/config
    // defaults; ByteLevel only supplies defaults for processors not seen yet.
    std::optional<bool> add_bos, add_eos;
    uint32_t bos_id = policy.bos_token_id;
    uint32_t eos_id = policy.eos_token_id;
    const auto token_id = [&](const std::string & token) -> uint32_t {
        const auto it = std::find(tokens.begin(), tokens.end(), token);
        if (it == tokens.end()) {
            throw std::runtime_error("post-processor token not found: '" + token + "'");
        }
        return static_cast<uint32_t>(it - tokens.begin());
    };
    const auto process = [&](const llama_safetensors_tokenizer_json & processor) {
        const std::string type = processor.value("type", "");
        if (type == "ByteLevel") {
            if (!add_bos) { add_bos = false; }
            if (!add_eos) { add_eos = false; }
        } else if (type == "RobertaProcessing") {
            bos_id = token_id(processor.at("cls").at(0).get<std::string>());
            eos_id = token_id(processor.at("sep").at(0).get<std::string>());
            add_bos = add_eos = true;
            sink.set_u32("tokenizer.ggml.separator_token_id", eos_id);
            sink.set_bool("tokenizer.ggml.add_sep_token", true);
        } else if (type == "TemplateProcessing") {
            const auto it = processor.find("single");
            if (it == processor.end() || !it->is_array() || it->size() <= 1) {
                return;
            }
            const auto first = it->front().find("SpecialToken");
            if (first != it->front().end()) {
                // Configured BOS remains authoritative as an identity; the
                // template decides whether to insert it (as in SpecialVocab).
                add_bos = token_id(first->at("id").get<std::string>()) == bos_id;
            }
            const auto last = it->back().find("SpecialToken");
            if (last != it->back().end()) {
                const uint32_t template_eos = token_id(last->at("id").get<std::string>());
                if (template_eos != eos_id) {
                    sink.set_u32("tokenizer.ggml.eot_token_id", eos_id);
                    eos_id = template_eos;
                }
                add_eos = true;
            }
        }
    };
    const auto post = tokenizer.find("post_processor");
    if (post != tokenizer.end() && post->is_object()) {
        const auto processors = post->find("processors");
        if (processors != post->end() && processors->is_array()) {
            for (const auto & processor : *processors) { process(processor); }
        } else {
            process(*post);
        }
    }

    sink.set_string("tokenizer.ggml.model", "gpt2");
    sink.set_string("tokenizer.ggml.pre", policy.pre_tokenizer);
    sink.set_string_array("tokenizer.ggml.tokens", tokens);
    sink.set_i32_array("tokenizer.ggml.token_type", token_types.data(), token_types.size());
    sink.set_string_array("tokenizer.ggml.merges", merges);
    sink.set_u32("tokenizer.ggml.bos_token_id", bos_id);
    sink.set_u32("tokenizer.ggml.eos_token_id", eos_id);
    sink.set_bool("tokenizer.ggml.add_bos_token", add_bos.value_or(policy.add_bos_token));
    if (add_eos) {
        sink.set_bool("tokenizer.ggml.add_eos_token", *add_eos);
    }

    if (policy.padding_token) {
        const auto it = std::find(tokens.begin(), tokens.end(), *policy.padding_token);
        if (it == tokens.end()) {
            throw std::runtime_error("token not found: '" + *policy.padding_token + "'");
        }
        sink.set_u32("tokenizer.ggml.padding_token_id", static_cast<uint32_t>(it - tokens.begin()));
    }
    if (chat_template) {
        sink.set_string("tokenizer.chat_template", *chat_template);
    }
}

void llama_safetensors_emit_spm_tokenizer(llama_safetensors_metadata_sink &  sink,
                                          const std::filesystem::path &       tokenizer_model,
                                          uint32_t                            vocab_size,
                                          uint32_t                            bos_token_id,
                                          uint32_t                            eos_token_id,
                                          std::optional<uint32_t>             padding_token_id,
                                          bool                                add_bos_token,
                                          const std::optional<std::string> & chat_template) {
    const std::string data = llama_safetensors_read_text(tokenizer_model);
    std::vector<spm_piece> pieces;
    size_t offset = 0;
    while (offset < data.size()) {
        const uint64_t tag   = read_varint(data, offset, "SentencePiece ModelProto");
        const uint32_t field = tag >> 3;
        const uint32_t wire  = tag & 7;
        if (field == 1 && wire == 2) {
            pieces.push_back(parse_spm_piece(read_message(data, offset, "ModelProto.pieces")));
        } else {
            skip_protobuf_field(data, offset, wire, "SentencePiece ModelProto");
        }
    }
    if (pieces.size() != vocab_size) {
        throw std::runtime_error("tokenizer.model vocabulary does not match model vocab_size");
    }

    std::vector<std::string> tokens;
    std::vector<float>       scores;
    std::vector<int32_t>     types;
    tokens.reserve(pieces.size());
    scores.reserve(pieces.size());
    types.reserve(pieces.size());
    for (spm_piece & piece : pieces) {
        tokens.push_back(std::move(piece.token));
        scores.push_back(piece.score);
        types.push_back(piece.type);
    }

    sink.set_string("tokenizer.ggml.model", "llama");
    sink.set_string("tokenizer.ggml.pre", "default");
    sink.set_string_array("tokenizer.ggml.tokens", tokens);
    sink.set_f32_array("tokenizer.ggml.scores", scores.data(), scores.size());
    sink.set_i32_array("tokenizer.ggml.token_type", types.data(), types.size());
    sink.set_u32("tokenizer.ggml.bos_token_id", bos_token_id);
    sink.set_u32("tokenizer.ggml.eos_token_id", eos_token_id);
    if (padding_token_id) {
        sink.set_u32("tokenizer.ggml.padding_token_id", *padding_token_id);
    }
    sink.set_bool("tokenizer.ggml.add_bos_token", add_bos_token);
    if (chat_template) {
        sink.set_string("tokenizer.chat_template", *chat_template);
    }
}
