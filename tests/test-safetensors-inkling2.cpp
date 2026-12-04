#include "ggml.h"
#include "gguf.h"
#include "llama-safetensors-inkling2.h"

#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using json = llama_safetensors_json;

void require(bool condition, const std::string & message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

template <typename Fn>
void require_throws(Fn && fn, const std::string & label) {
    bool threw = false;
    try {
        fn();
    } catch (const std::exception &) {
        threw = true;
    }
    require(threw, "expected exception for: " + label);
}

struct temporary_directory {
    std::filesystem::path path;

    temporary_directory() {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        for (unsigned i = 0; i < 200; ++i) {
            auto candidate = std::filesystem::temp_directory_path() /
                ("llama-native-inkling2-" + std::to_string(stamp) + "-" + std::to_string(i));
            if (std::filesystem::create_directory(candidate)) {
                path = std::move(candidate);
                return;
            }
        }
        throw std::runtime_error("cannot create native Inkling2 test directory");
    }

    ~temporary_directory() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

struct tensor_entry {
    std::string name;
    std::string dtype;
    std::vector<uint64_t> shape;
    std::vector<uint8_t> bytes;
};

std::vector<uint8_t> f32_bytes(const std::vector<float> & vals) {
    std::vector<uint8_t> out(vals.size() * sizeof(float));
    std::memcpy(out.data(), vals.data(), out.size());
    return out;
}

void write_safetensors(const std::filesystem::path & file, const std::vector<tensor_entry> & tensors) {
    json header = json::object();
    std::vector<uint8_t> payload;
    for (const auto & t : tensors) {
        const size_t begin = payload.size();
        payload.insert(payload.end(), t.bytes.begin(), t.bytes.end());
        header[t.name] = {
            { "dtype",        t.dtype },
            { "shape",        t.shape },
            { "data_offsets", { begin, payload.size() } },
        };
    }
    const std::string header_str = header.dump();
    const uint64_t header_len = header_str.size();
    std::ofstream out(file, std::ios::binary);
    require(out.good(), "cannot open safetensors output: " + file.string());
    out.write(reinterpret_cast<const char *>(&header_len), sizeof(header_len));
    out.write(header_str.data(), static_cast<std::streamsize>(header_str.size()));
    if (!payload.empty()) {
        out.write(reinterpret_cast<const char *>(payload.data()), static_cast<std::streamsize>(payload.size()));
    }
    require(out.good(), "failed writing safetensors output: " + file.string());
}

void write_minimal_tokenizer(const std::filesystem::path & dir) {
    json vocab = json::object();
    vocab["<|endoftext|>"] = 0;
    for (int i = 1; i < 64; ++i) {
        vocab["tok_" + std::to_string(i)] = i;
    }
    json tok = {
        { "model", {
            { "type",   "BPE" },
            { "vocab",  vocab },
            { "merges", json::array() },
        } },
        { "added_tokens", json::array({
            { { "id", 0 }, { "content", "<|endoftext|>" }, { "special", true } },
        }) },
    };
    std::ofstream out(dir / "tokenizer.json");
    out << tok.dump();
}

json base_config() {
    return {
        { "model_type", "inkling2" },
        { "num_hidden_layers", 2 },
        { "n_routed_experts", 2 },
        { "num_experts_per_tok", 1 },
        { "hidden_size", 16 },
        { "moe_intermediate_size", 16 },
        { "vocab_size", 64 },
        { "unpadded_vocab_size", 64 },
        { "max_position_embeddings", 256 },
        { "num_attention_heads", 4 },
        { "swa_num_attention_heads", 2 },
        { "num_key_value_heads", 2 },
        { "swa_num_key_value_heads", 1 },
        { "head_dim", 8 },
        { "swa_head_dim", 8 },
        { "rms_norm_eps", 1e-6 },
        { "sliding_window_size", 64 },
        { "conv_kernel_size", 3 },
        { "route_scale", 1.0 },
        { "mlp_gate_softcap", 10.0 },
        { "mlp_up_softcap", 10.0 },
        { "n_layers_per_attn_res_block", 1 },
        { "d_rel", 4 },
        { "rel_extent", 8 },
        { "qk_l2_clip_threshold", 0.0 },
        { "rel_l2_clip_threshold", 0.0 },
        { "log_scaling_n_floor", 32 },
        { "log_scaling_alpha", 1.0 },
        { "eos_token_id", 0 },
        { "layer_types", { "hybrid", "hybrid_sliding" } },
    };
}

// Create a directory with distinct conv tensors on layers 0 and 1:
//   attn.k_sconv.static_w : [K=3, C=4]  (full-attention CONV_STATIC source)
//   attn.k_sconv.weight   : [C=4, 1, K=3] (sliding-attention CONV_SQUEEZE source)
void write_conv_fixture(const std::filesystem::path & dir, const std::vector<tensor_entry> & extra = {}) {
    write_minimal_tokenizer(dir);
    std::vector<tensor_entry> tensors;
    tensors.push_back({ "model.llm.embed_norm.weight", "F32", { 16 }, f32_bytes(std::vector<float>(16, 1.0f)) });

    for (int l = 0; l < 2; ++l) {
        const std::string lp = "model.llm.layers." + std::to_string(l) + ".";
        // static_w [K=3, C=4]: value = 100*l + 10*k + c  -> after CONV_STATIC transpose [K, C], ggml(k, c) = static_w[k, c]
        std::vector<float> static_w(3 * 4);
        for (int k = 0; k < 3; ++k) {
            for (int c = 0; c < 4; ++c) {
                static_w[k * 4 + c] = float(100 * (l + 1) + 10 * k + c);
            }
        }
        // weight [C=4, 1, K=3]: value = -(100*(l+1) + 10*c + k) -> after CONV_SQUEEZE [C, 1, K] -> [K, C], ggml(k, c) = weight[c, 0, k]
        std::vector<float> swa_w(4 * 3);
        for (int c = 0; c < 4; ++c) {
            for (int k = 0; k < 3; ++k) {
                swa_w[c * 3 + k] = -float(100 * (l + 1) + 10 * c + k);
            }
        }
        tensors.push_back({ lp + "attn.k_sconv.static_w", "F32", { 3, 4 },    f32_bytes(static_w) });
        tensors.push_back({ lp + "attn.k_sconv.weight",   "F32", { 4, 1, 3 }, f32_bytes(swa_w) });
    }
    for (const auto & e : extra) {
        tensors.push_back(e);
    }
    write_safetensors(dir / "model.safetensors", tensors);
}

void assert_swa_and_conv(const llama_safetensors_inkling2_importer & imp,
                         const std::array<bool, 2> & expected_swa) {
    gguf_context * ctx = imp.build_metadata();
    require(ctx != nullptr, "build_metadata returned null");
    struct gguf_guard {
        gguf_context * c;
        ~gguf_guard() { gguf_free(c); }
    } guard{ ctx };

    const int64_t pat_key = gguf_find_key(ctx, "inkling2.attention.sliding_window_pattern");
    require(pat_key >= 0, "missing sliding_window_pattern");
    require(gguf_get_arr_n(ctx, pat_key) == 2, "unexpected sliding_window_pattern length");
    const auto * pat_data = static_cast<const int8_t *>(gguf_get_arr_data(ctx, pat_key));
    require((pat_data[0] != 0) == expected_swa[0], "layer 0 SWA mismatch");
    require((pat_data[1] != 0) == expected_swa[1], "layer 1 SWA mismatch");

    const int64_t hc_key = gguf_find_key(ctx, "inkling2.attention.head_count");
    require(hc_key >= 0, "missing head_count");
    const auto * hc_data = static_cast<const uint32_t *>(gguf_get_arr_data(ctx, hc_key));
    require(hc_data[0] == (expected_swa[0] ? 2u : 4u), "layer 0 head_count mismatch");
    require(hc_data[1] == (expected_swa[1] ? 2u : 4u), "layer 1 head_count mismatch");

    for (int l = 0; l < 2; ++l) {
        const std::string target = "blk." + std::to_string(l) + ".attn_k_conv.weight";
        ggml_type type = GGML_TYPE_COUNT;
        std::array<int64_t, GGML_MAX_DIMS> ne = { 0, 0, 0, 0 };
        require(imp.describe(target, type, ne), "describe failed for " + target);
        require(type == GGML_TYPE_F32 && ne[0] == 3 && ne[1] == 4, "unexpected conv shape for " + target);
        const auto bytes = imp.materialize(target, type, 3 * 4 * sizeof(float));
        const auto * vals = reinterpret_cast<const float *>(bytes.data());
        for (int c = 0; c < 4; ++c) {
            for (int k = 0; k < 3; ++k) {
                const float got = vals[c * 3 + k];
                const float want = expected_swa[l]
                    ? -float(100 * (l + 1) + 10 * c + k)
                    :  float(100 * (l + 1) + 10 * (3 - 1 - k) + c);
                require(got == want, "conv materialize mismatch at layer " + std::to_string(l));
            }
        }
    }
}

void test_swa_schedule_and_conv_selection() {
    temporary_directory tmp;
    write_conv_fixture(tmp.path);

    // 1. Canonical layer_types: "hybrid" = full (false), "hybrid_sliding" = sliding (true).
    {
        json cfg = base_config();
        llama_safetensors_inkling2_importer imp(tmp.path, cfg, llama_safetensors_io_mode::MMAP);
        assert_swa_and_conv(imp, { false, true });
    }

    // 2. Both keys present: layer_types is authoritative over conflicting local_layer_ids.
    {
        json cfg = base_config();
        cfg["local_layer_ids"] = { 0 };
        llama_safetensors_inkling2_importer imp(tmp.path, cfg, llama_safetensors_io_mode::MMAP);
        assert_swa_and_conv(imp, { false, true });
    }

    // 3. local_layer_ids-only fallback when layer_types is absent.
    {
        json cfg = base_config();
        cfg.erase("layer_types");
        cfg["local_layer_ids"] = { 0 };
        llama_safetensors_inkling2_importer imp(tmp.path, cfg, llama_safetensors_io_mode::MMAP);
        assert_swa_and_conv(imp, { true, false });
    }
}

void test_negative_config_validation() {
    temporary_directory tmp;
    write_conv_fixture(tmp.path);

    // Negative unpadded_vocab_size
    {
        json cfg = base_config();
        cfg["unpadded_vocab_size"] = -1;
        require_throws([&]() {
            llama_safetensors_inkling2_importer imp(tmp.path, cfg, llama_safetensors_io_mode::MMAP);
        }, "negative unpadded_vocab_size");
    }

    // Oversized unpadded_vocab_size (> vocab_size)
    {
        json cfg = base_config();
        cfg["unpadded_vocab_size"] = 999;
        require_throws([&]() {
            llama_safetensors_inkling2_importer imp(tmp.path, cfg, llama_safetensors_io_mode::MMAP);
        }, "unpadded_vocab_size > vocab_size");
    }

    // Zero num_experts_per_tok
    {
        json cfg = base_config();
        cfg["num_experts_per_tok"] = 0;
        require_throws([&]() {
            llama_safetensors_inkling2_importer imp(tmp.path, cfg, llama_safetensors_io_mode::MMAP);
        }, "zero num_experts_per_tok");
    }

    // num_experts_per_tok > n_routed_experts
    {
        json cfg = base_config();
        cfg["num_experts_per_tok"] = 5;
        require_throws([&]() {
            llama_safetensors_inkling2_importer imp(tmp.path, cfg, llama_safetensors_io_mode::MMAP);
        }, "num_experts_per_tok > n_routed_experts");
    }

    // Non-array local_layer_ids
    {
        json cfg = base_config();
        cfg.erase("layer_types");
        cfg["local_layer_ids"] = 0;
        require_throws([&]() {
            llama_safetensors_inkling2_importer imp(tmp.path, cfg, llama_safetensors_io_mode::MMAP);
        }, "non-array local_layer_ids");
    }

    // Unsupported layer_type string
    {
        json cfg = base_config();
        cfg["layer_types"] = { "hybrid", "bogus_layer_type" };
        require_throws([&]() {
            llama_safetensors_inkling2_importer imp(tmp.path, cfg, llama_safetensors_io_mode::MMAP);
        }, "unsupported layer_type");
    }
}

void test_negative_short_loop_query_bank() {
    temporary_directory tmp;
    // Loop config: core_start=1, core_end=2 -> 1 looped layer -> expects [2*1, 16] = [2, 16], provide short [1, 16]
    std::vector<tensor_entry> extra = {
        { "model.llm.middle_cycle_cross_pass_queries",    "F32", { 1, 16 }, f32_bytes(std::vector<float>(16, 0.5f)) },
        { "model.llm.middle_cycle_cross_pass_kv_queries", "F32", { 2, 16 }, f32_bytes(std::vector<float>(32, 0.5f)) },
    };
    write_conv_fixture(tmp.path, extra);

    json cfg = base_config();
    cfg["model_type"] = "inkling2_loop";
    cfg["loop_config"] = {
        { "core_start", 1 },
        { "core_end", 2 },
        { "num_passes", 3 },
        { "gate_rank", 4 },
        { "is_varloop", false },
    };
    llama_safetensors_inkling2_importer imp(tmp.path, cfg, llama_safetensors_io_mode::MMAP);
    ggml_type type = GGML_TYPE_COUNT;
    std::array<int64_t, GGML_MAX_DIMS> ne = { 0, 0, 0, 0 };
    require_throws([&]() {
        (void) imp.describe("blk.1.loop_msg_query.weight", type, ne);
    }, "short middle_cycle_cross_pass_queries");
}

void test_fp8_nan_preserved_for_checked_load() {
    temporary_directory tmp;
    std::vector<uint8_t> fp8_small(16 * 16, 0x38); // 0x38 = 1.0 in E4M3FN
    fp8_small[3] = 0x7F; // E4M3FN NaN
    std::vector<tensor_entry> extra = {
        { "model.llm.layers.0.attn.wo_ud.trellis",          "I16",     { 8, 8, 64 }, std::vector<uint8_t>(8 * 8 * 64 * 2, 0) },
        { "model.llm.layers.0.attn.wo_ud.suh",              "F16",     { 128 },      std::vector<uint8_t>(128 * 2, 0) },
        { "model.llm.layers.0.attn.wo_ud.svh",              "F16",     { 128 },      std::vector<uint8_t>(128 * 2, 0) },
        { "model.llm.layers.0.attn.wq_du.weight",           "F8_E4M3", { 16, 16 },   fp8_small },
        { "model.llm.layers.0.attn.wq_du.weight_scale_inv", "F32",     { 1, 1 },     f32_bytes({ 1.0f }) },
    };
    write_conv_fixture(tmp.path, extra);

    json cfg = base_config();
    cfg["quantization_config"] = { { "quant_method", "exl3" } };
    llama_safetensors_inkling2_importer imp(tmp.path, cfg, llama_safetensors_io_mode::MMAP);
    ggml_type type = GGML_TYPE_COUNT;
    std::array<int64_t, GGML_MAX_DIMS> ne = { 0, 0, 0, 0 };
    require(imp.describe("blk.0.attn_q.weight", type, ne), "describe failed for FP8 attn_q");
    require(type == GGML_TYPE_BF16, "expected BF16 for FP8_DEQUANT attn_q");
    const auto bytes = imp.materialize("blk.0.attn_q.weight", type, 16 * 16 * sizeof(ggml_bf16_t));
    const auto * bf = reinterpret_cast<const ggml_bf16_t *>(bytes.data());
    require(std::isnan(ggml_bf16_to_fp32(bf[3])), "E4M3FN NaN did not survive FP8 dequantization");
    require(!ggml_validate_row_data(GGML_TYPE_BF16, bytes.data(), bytes.size()),
            "ggml_validate_row_data should reject NaN BF16 payload");
}

void test_quant_row_trellis_exemption_bounds() {
    auto add_valid_exl3 = [](std::vector<tensor_entry> & extra) {
        extra.push_back({ "model.llm.layers.0.attn.wo_ud.trellis", "I16", { 8, 8, 64 }, std::vector<uint8_t>(8 * 8 * 64 * 2, 0) });
        extra.push_back({ "model.llm.layers.0.attn.wo_ud.suh",     "F16", { 128 },      std::vector<uint8_t>(128 * 2, 0) });
        extra.push_back({ "model.llm.layers.0.attn.wo_ud.svh",     "F16", { 128 },      std::vector<uint8_t>(128 * 2, 0) });
    };

    // Non-embed 2D .trellis with otherwise-valid 2-bit stride (33) and matching .signs must be rejected.
    {
        temporary_directory tmp;
        std::vector<tensor_entry> extra = {
            { "model.llm.layers.0.attn.wq_du.trellis", "I16", { 4, 33 }, std::vector<uint8_t>(4 * 33 * 2, 0) },
            { "model.llm.layers.0.attn.wq_du.signs",   "F16", { 1, 256 }, std::vector<uint8_t>(256 * 2, 0) },
        };
        add_valid_exl3(extra);
        write_conv_fixture(tmp.path, extra);
        json cfg = base_config();
        cfg["quantization_config"] = { { "quant_method", "exl3" } };
        require_throws([&]() {
            llama_safetensors_inkling2_importer imp(tmp.path, cfg, llama_safetensors_io_mode::MMAP);
        }, "arbitrary non-embed 2D .trellis");
    }

    // Canonical embed 2D .trellis with otherwise-valid 2-bit stride (33) but wrong dtype (F16 instead of I16) must be rejected.
    {
        temporary_directory tmp;
        std::vector<tensor_entry> extra = {
            { "model.llm.embed.trellis", "F16", { 4, 33 }, std::vector<uint8_t>(4 * 33 * 2, 0) },
            { "model.llm.embed.signs",   "F16", { 1, 256 }, std::vector<uint8_t>(256 * 2, 0) },
        };
        add_valid_exl3(extra);
        write_conv_fixture(tmp.path, extra);
        json cfg = base_config();
        cfg["quantization_config"] = { { "quant_method", "exl3" } };
        require_throws([&]() {
            llama_safetensors_inkling2_importer imp(tmp.path, cfg, llama_safetensors_io_mode::MMAP);
        }, "canonical embed 2D .trellis with non-I16 dtype");
    }

    // Canonical embed 2D .trellis with 1-bit stride (1 + 16*1 = 17) must be rejected (decoder requires 2..8 bits).
    {
        temporary_directory tmp;
        std::vector<tensor_entry> extra = {
            { "model.llm.embed.trellis", "I16", { 4, 17 }, std::vector<uint8_t>(4 * 17 * 2, 0) },
            { "model.llm.embed.signs",   "F16", { 1, 256 }, std::vector<uint8_t>(256 * 2, 0) },
        };
        add_valid_exl3(extra);
        write_conv_fixture(tmp.path, extra);
        json cfg = base_config();
        cfg["quantization_config"] = { { "quant_method", "exl3" } };
        require_throws([&]() {
            llama_safetensors_inkling2_importer imp(tmp.path, cfg, llama_safetensors_io_mode::MMAP);
        }, "canonical embed 2D .trellis with unsupported 1-bit stride");
    }

    // Valid canonical embed 2D .trellis (I16, stride = 1 + 16*2 = 33, signs F16 [1, 256]) must describe AND materialize cleanly.
    {
        temporary_directory tmp;
        std::vector<uint8_t> signs_f16(256 * sizeof(ggml_fp16_t));
        const ggml_fp16_t one_h = ggml_fp32_to_fp16(1.0f);
        for (size_t i = 0; i < 256; ++i) {
            std::memcpy(signs_f16.data() + i * sizeof(ggml_fp16_t), &one_h, sizeof(ggml_fp16_t));
        }
        std::vector<uint8_t> trellis_bytes(4 * 33 * 2, 0);
        // Set each row's leading F16 scale word to 1.0f
        for (size_t r = 0; r < 4; ++r) {
            std::memcpy(trellis_bytes.data() + r * 33 * 2, &one_h, sizeof(ggml_fp16_t));
        }
        std::vector<tensor_entry> extra = {
            { "model.llm.embed.trellis", "I16", { 4, 33 }, trellis_bytes },
            { "model.llm.embed.signs",   "F16", { 1, 256 }, signs_f16 },
        };
        add_valid_exl3(extra);
        write_conv_fixture(tmp.path, extra);
        json cfg = base_config();
        cfg["quantization_config"] = { { "quant_method", "exl3" } };
        llama_safetensors_inkling2_importer imp(tmp.path, cfg, llama_safetensors_io_mode::MMAP);
        ggml_type type = GGML_TYPE_COUNT;
        std::array<int64_t, GGML_MAX_DIMS> ne = { 0, 0, 0, 0 };
        require(imp.describe("token_embd.weight", type, ne), "valid 2D row-trellis embed describe failed");
        require(type == GGML_TYPE_BF16 && ne[0] == 256 && ne[1] == 4, "unexpected row-trellis embed shape");
        const size_t nbytes = 4 * 256 * sizeof(ggml_bf16_t);
        const auto bytes = imp.materialize("token_embd.weight", type, nbytes);
        require(bytes.size() == nbytes, "unexpected materialized row-trellis embed size");
        require(ggml_validate_row_data(GGML_TYPE_BF16, bytes.data(), bytes.size()),
                "materialized row-trellis embed contains non-finite values");
    }
}

void test_packed_nvfp4_and_mxfp8_experts() {
    // 1. Valid 3D packed NVFP4 experts with distinct gate/up nibbles & block scales + exact repacked byte verification
    {
        temporary_directory tmp;
        const size_t E = 2, R_w13 = 4, R_w2 = 2, C = 64;
        // Distinct bytes per (expert, row, byte) and distinct nonnegative finite E4M3 scales per (expert, row, subblock)
        std::vector<uint8_t> w13_u8(E * R_w13 * (C / 2));
        std::vector<uint8_t> w13_sc(E * R_w13 * (C / 16));
        for (size_t e = 0; e < E; ++e) {
            for (size_t r = 0; r < R_w13; ++r) {
                for (size_t b = 0; b < C / 2; ++b) {
                    const uint8_t lo = static_cast<uint8_t>((e * 5 + r * 3 + b) & 0x0Fu);
                    const uint8_t hi = static_cast<uint8_t>((e * 7 + r * 2 + b + 1) & 0x0Fu);
                    w13_u8[(e * R_w13 + r) * (C / 2) + b] = static_cast<uint8_t>(lo | (hi << 4));
                }
                for (size_t s = 0; s < C / 16; ++s) {
                    w13_sc[(e * R_w13 + r) * (C / 16) + s] = static_cast<uint8_t>(0x28 + e * 16 + r * 4 + s);
                }
            }
        }
        std::vector<uint8_t> w2_u8(E * R_w2 * (C / 2));
        std::vector<uint8_t> w2_sc(E * R_w2 * (C / 16));
        for (size_t e = 0; e < E; ++e) {
            for (size_t r = 0; r < R_w2; ++r) {
                for (size_t b = 0; b < C / 2; ++b) {
                    const uint8_t lo = static_cast<uint8_t>((e * 3 + r * 5 + b + 2) & 0x0Fu);
                    const uint8_t hi = static_cast<uint8_t>((e * 2 + r * 7 + b + 4) & 0x0Fu);
                    w2_u8[(e * R_w2 + r) * (C / 2) + b] = static_cast<uint8_t>(lo | (hi << 4));
                }
                for (size_t s = 0; s < C / 16; ++s) {
                    w2_sc[(e * R_w2 + r) * (C / 16) + s] = static_cast<uint8_t>(0x30 + e * 8 + r * 4 + s);
                }
            }
        }
        std::vector<tensor_entry> extra = {
            { "model.llm.layers.0.mlp.experts.w13_weight",                        "U8",      { E, R_w13, C / 2 },  w13_u8 },
            { "model.llm.layers.0.mlp.experts.w13_weight_scale",                  "F8_E4M3", { E, R_w13, C / 16 }, w13_sc },
            { "model.llm.layers.0.mlp.experts.w13_weight_amax",                   "F32",     { E },                f32_bytes({ 3.0f, 6.0f }) },
            { "model.llm.layers.0.mlp.experts.w13_weight_outer_scale_denominator","F32",     { 1 },                f32_bytes({ 1.5f }) },
            { "model.llm.layers.0.mlp.experts.w2_weight",                         "U8",      { E, R_w2, C / 2 },   w2_u8 },
            { "model.llm.layers.0.mlp.experts.w2_weight_scale",                   "F8_E4M3", { E, R_w2, C / 16 },  w2_sc },
            { "model.llm.layers.0.mlp.experts.w2_weight_amax",                    "F32",     { E },                f32_bytes({ 5.0f, 10.0f }) },
            { "model.llm.layers.0.mlp.experts.w2_weight_outer_scale_denominator", "F32",     { 1 },                f32_bytes({ 2.5f }) },
        };
        write_conv_fixture(tmp.path, extra);
        json hq = {
            { "model", { { "parameter_groups", json::array({
                {
                    { "weight_transform", "nvfp4_nearest" },
                    { "weight_scale_format", "amax_denominator" },
                    { "tensors", json::array({
                        "model.llm.layers.0.mlp.experts.w13_weight",
                        "model.llm.layers.0.mlp.experts.w2_weight",
                    }) },
                },
                {
                    // Unrelated unused component group (even with duplicate entries) must be ignored rather than failing load
                    { "weight_transform", "vision_only_custom" },
                    { "tensors", json::array({
                        "model.vision.layers.0.mlp.experts.w13_weight",
                        "model.vision.layers.0.mlp.experts.w13_weight",
                    }) },
                },
            }) } } }
        };
        {
            std::ofstream out(tmp.path / "hf_quant_config.json");
            out << hq.dump();
        }
        json cfg = base_config();
        cfg["quantization_config"] = { { "quant_method", "modelopt" }, { "quant_algo", "NVFP4" } };
        llama_safetensors_inkling2_importer imp(tmp.path, cfg, llama_safetensors_io_mode::MMAP);

        auto verify_nvfp4_block = [](const uint8_t * dst_blk, const uint8_t * src_w_row, const uint8_t * src_s_row) {
            for (int b = 0; b < 4; ++b) {
                require(dst_blk[b] == src_s_row[b], "NVFP4 repacked block scale mismatch");
                const uint8_t * p = src_w_row + b * 8;
                const uint8_t * q = dst_blk + 4 + b * 8;
                for (int j = 0; j < 8; ++j) {
                    const uint8_t lo = (j & 1) ? static_cast<uint8_t>(p[j >> 1] >> 4)
                                               : static_cast<uint8_t>(p[j >> 1] & 0x0Fu);
                    const uint8_t hi = (j & 1) ? static_cast<uint8_t>(p[4 + (j >> 1)] >> 4)
                                               : static_cast<uint8_t>(p[4 + (j >> 1)] & 0x0Fu);
                    require(q[j] == static_cast<uint8_t>(lo | (hi << 4)), "NVFP4 repacked nibble mismatch");
                }
            }
        };

        ggml_type type = GGML_TYPE_COUNT;
        std::array<int64_t, GGML_MAX_DIMS> ne = { 0, 0, 0, 0 };
        require(imp.describe("blk.0.ffn_gate_up_exps.weight", type, ne), "describe failed for packed NVFP4 w13");
        require(type == GGML_TYPE_NVFP4 && ne[0] == (int64_t) C && ne[1] == (int64_t) R_w13 && ne[2] == (int64_t) E,
                "unexpected NVFP4 w13 shape/type");
        const auto w13_bytes = imp.materialize("blk.0.ffn_gate_up_exps.weight", type, E * R_w13 * (C / 64) * 36);
        require(w13_bytes.size() == E * R_w13 * 36, "unexpected materialized NVFP4 w13 size");
        // Check deinterleave [gate0, up0, gate1, up1] -> [gate0, gate1, up0, up1] for every expert
        for (size_t e = 0; e < E; ++e) {
            for (size_t out_r = 0; out_r < R_w13; ++out_r) {
                const size_t src_r = out_r < (R_w13 / 2) ? (2 * out_r) : (2 * (out_r - R_w13 / 2) + 1);
                verify_nvfp4_block(
                    w13_bytes.data() + (e * R_w13 + out_r) * 36,
                    w13_u8.data() + (e * R_w13 + src_r) * (C / 2),
                    w13_sc.data() + (e * R_w13 + src_r) * (C / 16));
            }
        }

        require(imp.describe("blk.0.ffn_down_exps.weight", type, ne), "describe failed for packed NVFP4 w2");
        const auto w2_bytes = imp.materialize("blk.0.ffn_down_exps.weight", type, E * R_w2 * 36);
        for (size_t e = 0; e < E; ++e) {
            for (size_t r = 0; r < R_w2; ++r) {
                verify_nvfp4_block(
                    w2_bytes.data() + (e * R_w2 + r) * 36,
                    w2_u8.data() + (e * R_w2 + r) * (C / 2),
                    w2_sc.data() + (e * R_w2 + r) * (C / 16));
            }
        }

        require(imp.describe("blk.0.ffn_gate_up_exps.scale", type, ne), "describe failed for NVFP4 w13 scale");
        require(type == GGML_TYPE_F32 && ne[0] == (int64_t) E, "unexpected NVFP4 w13 scale shape");
        const auto sc_bytes = imp.materialize("blk.0.ffn_gate_up_exps.scale", type, E * sizeof(float));
        const auto * scf = reinterpret_cast<const float *>(sc_bytes.data());
        require(std::fabs(scf[0] - 2.0f) < 1e-6f && std::fabs(scf[1] - 4.0f) < 1e-6f,
                "unexpected NVFP4 per-expert outer scale values");
    }

    // 1b. Present hf_quant_config.json omitting a consumed packed text expert must throw
    {
        temporary_directory tmp;
        const size_t E = 2, R = 4, C = 64;
        std::vector<tensor_entry> extra = {
            { "model.llm.layers.0.mlp.experts.w13_weight",                        "U8",      { E, R, C / 2 },  std::vector<uint8_t>(E * R * (C / 2), 0x22) },
            { "model.llm.layers.0.mlp.experts.w13_weight_scale",                  "F8_E4M3", { E, R, C / 16 }, std::vector<uint8_t>(E * R * (C / 16), 0x38) },
            { "model.llm.layers.0.mlp.experts.w13_weight_amax",                   "F32",     { E },            f32_bytes({ 3.0f, 6.0f }) },
            { "model.llm.layers.0.mlp.experts.w13_weight_outer_scale_denominator","F32",     { 1 },            f32_bytes({ 1.5f }) },
        };
        write_conv_fixture(tmp.path, extra);
        json hq = { { "model", { { "parameter_groups", json::array() } } } };
        { std::ofstream out(tmp.path / "hf_quant_config.json"); out << hq.dump(); }
        json cfg = base_config();
        require_throws([&]() {
            llama_safetensors_inkling2_importer imp(tmp.path, cfg, llama_safetensors_io_mode::MMAP);
        }, "hf_quant_config.json omitting consumed packed expert");
    }

    // 1c. Duplicate hf_quant_config.json entry for the same tensor must throw
    {
        temporary_directory tmp;
        const size_t E = 2, R = 4, C = 64;
        std::vector<tensor_entry> extra = {
            { "model.llm.layers.0.mlp.experts.w13_weight",                        "U8",      { E, R, C / 2 },  std::vector<uint8_t>(E * R * (C / 2), 0x22) },
            { "model.llm.layers.0.mlp.experts.w13_weight_scale",                  "F8_E4M3", { E, R, C / 16 }, std::vector<uint8_t>(E * R * (C / 16), 0x38) },
            { "model.llm.layers.0.mlp.experts.w13_weight_amax",                   "F32",     { E },            f32_bytes({ 3.0f, 6.0f }) },
            { "model.llm.layers.0.mlp.experts.w13_weight_outer_scale_denominator","F32",     { 1 },            f32_bytes({ 1.5f }) },
        };
        write_conv_fixture(tmp.path, extra);
        json hq = {
            { "model", { { "parameter_groups", json::array({
                { { "weight_transform", "nvfp4_nearest" }, { "weight_scale_format", "amax_denominator" },
                  { "tensors", json::array({ "model.llm.layers.0.mlp.experts.w13_weight" }) } },
                { { "weight_transform", "nvfp4_nearest" }, { "weight_scale_format", "amax_denominator" },
                  { "tensors", json::array({ "model.llm.layers.0.mlp.experts.w13_weight" }) } },
            }) } } }
        };
        { std::ofstream out(tmp.path / "hf_quant_config.json"); out << hq.dump(); }
        json cfg = base_config();
        require_throws([&]() {
            llama_safetensors_inkling2_importer imp(tmp.path, cfg, llama_safetensors_io_mode::MMAP);
        }, "duplicate hf_quant_config.json tensor entry");
    }

    // 2. Malformed rank-2 _amax ([E, 1]) must throw when describing the NVFP4 weight (cannot silently drop outer scale)
    {
        temporary_directory tmp;
        const size_t E = 2, R = 4, C = 64;
        std::vector<tensor_entry> extra = {
            { "model.llm.layers.0.mlp.experts.w13_weight",                        "U8",      { E, R, C / 2 },  std::vector<uint8_t>(E * R * (C / 2), 0x22) },
            { "model.llm.layers.0.mlp.experts.w13_weight_scale",                  "F8_E4M3", { E, R, C / 16 }, std::vector<uint8_t>(E * R * (C / 16), 0x38) },
            { "model.llm.layers.0.mlp.experts.w13_weight_amax",                   "F32",     { E, 1 },         f32_bytes({ 3.0f, 6.0f }) },
            { "model.llm.layers.0.mlp.experts.w13_weight_outer_scale_denominator","F32",     { 1 },            f32_bytes({ 1.5f }) },
        };
        write_conv_fixture(tmp.path, extra);
        json cfg = base_config();
        llama_safetensors_inkling2_importer imp(tmp.path, cfg, llama_safetensors_io_mode::MMAP);
        ggml_type type = GGML_TYPE_COUNT;
        std::array<int64_t, GGML_MAX_DIMS> ne = { 0, 0, 0, 0 };
        require_throws([&]() {
            (void) imp.describe("blk.0.ffn_gate_up_exps.weight", type, ne);
        }, "malformed rank-2 NVFP4 _amax");
    }

    // 3. Unknown weight_transform in hf_quant_config.json must throw at load time
    {
        temporary_directory tmp;
        const size_t E = 2, R = 4, C = 64;
        std::vector<tensor_entry> extra = {
            { "model.llm.layers.0.mlp.experts.w13_weight",                        "U8",      { E, R, C / 2 },  std::vector<uint8_t>(E * R * (C / 2), 0x22) },
            { "model.llm.layers.0.mlp.experts.w13_weight_scale",                  "F8_E4M3", { E, R, C / 16 }, std::vector<uint8_t>(E * R * (C / 16), 0x38) },
            { "model.llm.layers.0.mlp.experts.w13_weight_amax",                   "F32",     { E },            f32_bytes({ 3.0f, 6.0f }) },
            { "model.llm.layers.0.mlp.experts.w13_weight_outer_scale_denominator","F32",     { 1 },            f32_bytes({ 1.5f }) },
        };
        write_conv_fixture(tmp.path, extra);
        json hq = {
            { "model", { { "parameter_groups", json::array({
                {
                    { "weight_transform", "unsupported_scheme" },
                    { "tensors", json::array({ "model.llm.layers.0.mlp.experts.w13_weight" }) },
                },
            }) } } }
        };
        {
            std::ofstream out(tmp.path / "hf_quant_config.json");
            out << hq.dump();
        }
        json cfg = base_config();
        require_throws([&]() {
            llama_safetensors_inkling2_importer imp(tmp.path, cfg, llama_safetensors_io_mode::MMAP);
        }, "unsupported hf_quant_config.json weight_transform");
    }

    // 4. MXFP8 -> Q8_0: ordinary value + UE8M0 byte 0 underflow (clean zero block) + UE8M0 byte 151 overflow (throws)
    {
        temporary_directory tmp;
        const size_t E = 1, R = 2, C = 64; // 2 blocks per row
        std::vector<uint8_t> w_fp8(E * R * C, 0x38); // E4M3 = 1.0f
        std::vector<uint8_t> s_ue8m0(E * R * (C / 32), 127); // 2^(127-127) = 1.0f
        s_ue8m0[1] = 0; // block 1 of row 0: 2^-127 -> underflows FP16 d to 0 -> must emit clean zero Q8_0 block
        std::vector<tensor_entry> extra = {
            { "model.llm.layers.0.mlp.experts.w2_weight",       "F8_E4M3", { E, R, C },      w_fp8 },
            { "model.llm.layers.0.mlp.experts.w2_weight_scale", "U8",      { E, R, C / 32 }, s_ue8m0 },
        };
        write_conv_fixture(tmp.path, extra);
        json cfg = base_config();
        llama_safetensors_inkling2_importer imp(tmp.path, cfg, llama_safetensors_io_mode::MMAP);
        ggml_type type = GGML_TYPE_COUNT;
        std::array<int64_t, GGML_MAX_DIMS> ne = { 0, 0, 0, 0 };
        require(imp.describe("blk.0.ffn_down_exps.weight", type, ne), "describe failed for MXFP8 w2");
        require(type == GGML_TYPE_Q8_0 && ne[0] == (int64_t) C && ne[1] == (int64_t) R && ne[2] == (int64_t) E,
                "unexpected MXFP8->Q8_0 shape/type");
        const auto q8_bytes = imp.materialize("blk.0.ffn_down_exps.weight", type, E * R * (C / 32) * 34);
        require(ggml_validate_row_data(GGML_TYPE_Q8_0, q8_bytes.data(), q8_bytes.size()),
                "MXFP8->Q8_0 output contains non-finite block scale");
        // Verify block 0 dequantizes to ~1.0f and underflow block 1 is exact zero
        ggml_fp16_t d0_h = 0, d1_h = 0;
        std::memcpy(&d0_h, q8_bytes.data(), 2);
        std::memcpy(&d1_h, q8_bytes.data() + 34, 2);
        const float d0 = ggml_fp16_to_fp32(d0_h);
        const float d1 = ggml_fp16_to_fp32(d1_h);
        const int8_t q0 = static_cast<int8_t>(q8_bytes[2]);
        const int8_t q1 = static_cast<int8_t>(q8_bytes[34 + 2]);
        require(std::fabs(d0 * q0 - 1.0f) < 0.02f, "MXFP8->Q8_0 ordinary block dequant mismatch");
        require(d1 == 0.0f && q1 == 0, "MXFP8->Q8_0 underflow block was not clean zero");
    }
    {
        temporary_directory tmp;
        const size_t E = 1, R = 2, C = 32;
        std::vector<uint8_t> w_fp8(E * R * C, 0x38); // E4M3 = 1.0f
        std::vector<uint8_t> s_ue8m0(E * R * 1, 151); // 2^(151-127) = 2^24 -> d = 132104 -> overflows FP16 (65504)
        std::vector<tensor_entry> extra = {
            { "model.llm.layers.0.mlp.experts.w2_weight",       "F8_E4M3", { E, R, C },  w_fp8 },
            { "model.llm.layers.0.mlp.experts.w2_weight_scale", "U8",      { E, R, 1 },  s_ue8m0 },
        };
        write_conv_fixture(tmp.path, extra);
        json cfg = base_config();
        llama_safetensors_inkling2_importer imp(tmp.path, cfg, llama_safetensors_io_mode::MMAP);
        ggml_type type = GGML_TYPE_COUNT;
        std::array<int64_t, GGML_MAX_DIMS> ne = { 0, 0, 0, 0 };
        require(imp.describe("blk.0.ffn_down_exps.weight", type, ne), "describe failed for MXFP8 overflow fixture");
        require_throws([&]() {
            (void) imp.materialize("blk.0.ffn_down_exps.weight", type, E * R * 34);
        }, "MXFP8 UE8M0 byte 151 FP16 scale overflow");
    }
}

} // namespace

int main() {
    test_swa_schedule_and_conv_selection();
    test_negative_config_validation();
    test_negative_short_loop_query_bank();
    test_fp8_nan_preserved_for_checked_load();
    test_quant_row_trellis_exemption_bounds();
    test_packed_nvfp4_and_mxfp8_experts();
    std::cout << "[test-safetensors-inkling2] all tests passed\n";
    return 0;
}
