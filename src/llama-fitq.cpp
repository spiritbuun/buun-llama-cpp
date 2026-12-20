#include "llama-fitq.h"

#include "llama-impl.h"
#include "llama-safetensors-metadata.h"
#include "llama-safetensors-names.h"
#include "llama-safetensors-tensor.h"

#include "ggml-backend.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <exception>
#include <limits>
#include <mutex>
#include <regex>
#include <stdexcept>
#include <string_view>
#include <thread>

namespace {

inline size_t align64(size_t v) {
    return (v + 63u) & ~size_t(63u);
}

bool ends_with(std::string_view value, std::string_view suffix) {
    return value.size() >= suffix.size() && value.substr(value.size() - suffix.size()) == suffix;
}

const llama_safetensors_json & text_config(const llama_safetensors_json & config) {
    return config.contains("text_config") ? config.at("text_config") : config;
}

uint8_t parse_fitq_code(const std::string & s) {
    if (s == "t2")   return GGML_FITQ_CODE_T2;
    if (s == "t2p5") return GGML_FITQ_CODE_T2P5;
    if (s == "t3")   return GGML_FITQ_CODE_T3;
    if (s == "t3p5") return GGML_FITQ_CODE_T3P5;
    if (s == "t4")   return GGML_FITQ_CODE_T4;
    if (s == "t5")   return GGML_FITQ_CODE_T5;
    if (s == "t6")   return GGML_FITQ_CODE_T6;
    throw std::runtime_error("unsupported FITQ code '" + s + "'");
}

llama_safetensors_dtype parse_fitq_dtype(const std::string & s) {
    if (s == "BOOL")    return llama_safetensors_dtype::BOOL;
    if (s == "U8")      return llama_safetensors_dtype::U8;
    if (s == "I8")      return llama_safetensors_dtype::I8;
    if (s == "U16")     return llama_safetensors_dtype::U16;
    if (s == "I16")     return llama_safetensors_dtype::I16;
    if (s == "U32")     return llama_safetensors_dtype::U32;
    if (s == "I32")     return llama_safetensors_dtype::I32;
    if (s == "U64")     return llama_safetensors_dtype::U64;
    if (s == "I64")     return llama_safetensors_dtype::I64;
    if (s == "F8_E4M3") return llama_safetensors_dtype::F8_E4M3;
    if (s == "F8_E5M2") return llama_safetensors_dtype::F8_E5M2;
    if (s == "F16")     return llama_safetensors_dtype::F16;
    if (s == "BF16")    return llama_safetensors_dtype::BF16;
    if (s == "F32")     return llama_safetensors_dtype::F32;
    if (s == "F64")     return llama_safetensors_dtype::F64;
    throw std::runtime_error("unsupported FITQ exact dtype '" + s + "'");
}

llama_fitq_kind parse_fitq_kind(const std::string & s) {
    if (s == "packed")    return llama_fitq_kind::PACKED;
    if (s == "plain8")    return llama_fitq_kind::PLAIN8;
    if (s == "int8row")   return llama_fitq_kind::INT8ROW;
    if (s == "packedrow") return llama_fitq_kind::PACKEDROW;
    if (s == "exact")     return llama_fitq_kind::EXACT;
    if (s == "signs")     return llama_fitq_kind::SIGNS;
    throw std::runtime_error("unsupported FITQ record kind '" + s + "'");
}

struct q4_geom {
    std::string_view model_prefix;
    uint32_t n_layer;
    uint32_t n_mtp;
    uint32_t n_key_heads;
    uint32_t n_value_heads;
    uint32_t key_head_dim;
    uint32_t value_head_dim;
    uint32_t indexer_n_heads;
    uint32_t indexer_head_dim;
    uint32_t full_attention_interval;
    uint32_t n_expert;
    uint32_t n_ff_exp;
    uint32_t ple_layer;
    uint32_t ple_shards;
};

enum class xform {
    NONE,
    OFFSET_NORM,
    A_LOG,
    QKV_ROWS,
    V_ROWS,
    HEAD_ROWS,
    CONV_ROWS,
    V_COLUMNS,
};

struct fitq_target_spec {
    std::string source;
    std::vector<xform> transforms;
    size_t row_offset = 0;
    size_t row_count = 0;
    std::vector<std::string> concat_sources;
    // MoE expert stack
    bool is_moe_stack = false;
    std::vector<std::string> stack_sources;
    // PLE table
    bool ple_table = false;
};

class unsupported_fitq_target : public std::runtime_error {
  public:
    explicit unsupported_fitq_target(const std::string & t) :
        std::runtime_error("unsupported FITQ Qwen4 target '" + t + "'") {}
};

bool is_recurrent_layer(uint32_t layer, const q4_geom & g) {
    return layer < g.n_layer && (layer + 1) % g.full_attention_interval != 0;
}

std::string make_layer_prefix(uint32_t layer, const q4_geom & g) {
    if (layer < g.n_layer) {
        return std::string(g.model_prefix) + ".layers." + std::to_string(layer) + ".";
    }
    if (layer < g.n_layer + g.n_mtp) {
        return "mtp.layers." + std::to_string(layer - g.n_layer) + ".";
    }
    throw unsupported_fitq_target("blk." + std::to_string(layer));
}

bool is_fitq_linear_kind(llama_fitq_kind k) {
    return k == llama_fitq_kind::PACKED || k == llama_fitq_kind::PLAIN8;
}

std::vector<size_t> head_v_perm(const q4_geom & g) {
    const size_t ratio = g.n_value_heads / g.n_key_heads;
    std::vector<size_t> p(g.n_value_heads);
    for (size_t lane = 0; lane < ratio; ++lane) {
        for (size_t group = 0; group < g.n_key_heads; ++group) {
            p[lane * g.n_key_heads + group] = group * ratio + lane;
        }
    }
    return p;
}

std::vector<size_t> elem_v_perm(const q4_geom & g, size_t head_dim) {
    const auto hp = head_v_perm(g);
    std::vector<size_t> p(hp.size() * head_dim);
    for (size_t h = 0; h < hp.size(); ++h) {
        for (size_t d = 0; d < head_dim; ++d) {
            p[h * head_dim + d] = hp[h] * head_dim + d;
        }
    }
    return p;
}

std::vector<uint8_t> permute_rows_bytes(
        const uint8_t * src, size_t total_rows, size_t row_bytes,
        size_t prefix_rows, const std::vector<size_t> & perm) {
    std::vector<uint8_t> dst(total_rows * row_bytes);
    std::memcpy(dst.data(), src, total_rows * row_bytes);
    for (size_t r = 0; r < perm.size(); ++r) {
        std::memcpy(dst.data() + (prefix_rows + r) * row_bytes,
                    src + (prefix_rows + perm[r]) * row_bytes, row_bytes);
    }
    return dst;
}

// Compute exact packed GGML_TYPE_FITQ blob size for one or more slices (2D or MoE stack).
size_t compute_fitq_blob_size(
        const llama_fitq_file & fitq,
        const std::vector<const llama_fitq_record *> & recs,
        size_t row_count_override) {
    const uint32_t n_slices = static_cast<uint32_t>(recs.size());
    size_t cursor = align64(sizeof(ggml_fitq_blob_header) + size_t(n_slices) * sizeof(ggml_fitq_slice_desc));
    for (const llama_fitq_record * r : recs) {
        const size_t full_n = static_cast<size_t>(r->shape[0]);
        const size_t k      = static_cast<size_t>(r->shape[1]);
        const size_t n      = row_count_override ? row_count_override : full_n;
        size_t stream_bytes = 0;
        if (r->kind == llama_fitq_kind::PACKED) {
            const size_t W = ggml_fitq_code_words(r->code);
            stream_bytes = (n / 16) * (k / 16) * W * 4;
        } else {
            stream_bytes = n * k;
        }
        cursor = align64(cursor + stream_bytes);
        cursor = align64(cursor + n * sizeof(uint16_t));
        if (!r->sign_in.empty()) {
            const auto * srec = fitq.find(r->sign_in);
            if (!srec) throw std::runtime_error("missing FITQ sign_in record '" + r->sign_in + "'");
            uint64_t sb = 0;
            fitq.part_data(*srec, "bits", &sb);
            cursor = align64(cursor + static_cast<size_t>(sb));
        }
        if (r->parts.count("out_signs")) {
            const size_t out_sign_bytes = ((n + 31) / 32) * sizeof(uint32_t);
            cursor = align64(cursor + out_sign_bytes);
        }
    }
    return cursor;
}

// Pack 1 (2D dense) or N (MoE) FITQ records into a self-describing GGML_TYPE_FITQ blob.
std::vector<uint8_t> pack_fitq_blob(
        const llama_fitq_file & fitq,
        const std::vector<const llama_fitq_record *> & recs,
        size_t row_offset,
        size_t row_count_override,
        const std::vector<xform> & transforms,
        const q4_geom & geom) {
    if (recs.empty()) throw std::runtime_error("empty FITQ slice list");
    const size_t k = static_cast<size_t>(recs[0]->shape[1]);
    const size_t full_n0 = static_cast<size_t>(recs[0]->shape[0]);
    const size_t n = row_count_override ? row_count_override : full_n0;
    const uint32_t n_slices = static_cast<uint32_t>(recs.size());

    const bool has_v_cols   = std::find(transforms.begin(), transforms.end(), xform::V_COLUMNS) != transforms.end();
    const bool has_qkv_rows = std::find(transforms.begin(), transforms.end(), xform::QKV_ROWS)  != transforms.end();
    const bool has_v_rows   = std::find(transforms.begin(), transforms.end(), xform::V_ROWS)    != transforms.end();

    const size_t total_bytes = compute_fitq_blob_size(fitq, recs, row_count_override);
    std::vector<uint8_t> blob(total_bytes, 0);

    auto * hdr = reinterpret_cast<ggml_fitq_blob_header *>(blob.data());
    hdr->magic         = GGML_FITQ_BLOB_MAGIC;
    hdr->version       = 1;
    hdr->k             = static_cast<uint32_t>(k);
    hdr->n             = static_cast<uint32_t>(n);
    hdr->n_slices      = n_slices;
    hdr->perm_in_n_kh  = has_v_cols ? static_cast<uint16_t>(geom.n_key_heads) : 0;
    hdr->perm_in_ratio = has_v_cols ? static_cast<uint16_t>(geom.n_value_heads / geom.n_key_heads) : 0;
    hdr->flags         = 0;

    auto * descs = reinterpret_cast<ggml_fitq_slice_desc *>(blob.data() + sizeof(ggml_fitq_blob_header));
    size_t cursor = align64(sizeof(ggml_fitq_blob_header) + size_t(n_slices) * sizeof(ggml_fitq_slice_desc));

    const std::vector<size_t> hp = (has_qkv_rows || has_v_rows) ? head_v_perm(geom) : std::vector<size_t>{};
    const size_t v_hdim = geom.value_head_dim;
    const size_t qk_rows = 2u * geom.n_key_heads * geom.key_head_dim;

    for (uint32_t si = 0; si < n_slices; ++si) {
        const llama_fitq_record * r = recs[si];
        if (!is_fitq_linear_kind(r->kind)) {
            throw std::runtime_error("FITQ record '" + r->name + "' is not packed or plain8");
        }
        if (r->shape.size() != 2 || r->shape[1] != k) {
            throw std::runtime_error("FITQ record '" + r->name + "' has inconsistent K");
        }
        const size_t rec_n = static_cast<size_t>(r->shape[0]);
        if (row_offset + n > rec_n) {
            throw std::runtime_error("FITQ row slice out of bounds for '" + r->name + "'");
        }
        if (row_offset != 0 || n != rec_n) {
            if (row_offset % 16 != 0 || n % 16 != 0 || row_offset % 32 != 0 || n % 32 != 0 ||
                (r->rot_out > 1 && (row_offset % r->rot_out != 0 || n % r->rot_out != 0))) {
                throw std::runtime_error("FITQ row slice misaligned with tile/rot_out for '" + r->name + "'");
            }
        }
        if ((has_qkv_rows || has_v_rows) && r->rot_out > 1 && (v_hdim % r->rot_out != 0 || (has_qkv_rows && qk_rows % r->rot_out != 0))) {
            throw std::runtime_error("FITQ row permutation incompatible with rot_out for '" + r->name + "'");
        }

        ggml_fitq_slice_desc & d = descs[si];
        d.code          = (r->kind == llama_fitq_kind::PACKED) ? r->code : static_cast<uint8_t>(GGML_FITQ_CODE_PLAIN8);
        d.has_sign_in   = r->sign_in.empty() ? 0 : 1;
        d.has_out_signs = r->parts.count("out_signs") ? 1 : 0;
        d.rot_in        = r->rot_in;
        d.rot_out       = r->rot_out;
        d.unit          = (r->kind == llama_fitq_kind::PACKED) ? r->unit : 1.0f;
        d.centre        = ggml_fitq_code_centre(d.code);

        // 1. streams / u8
        d.off_streams = cursor;
        if (r->kind == llama_fitq_kind::PACKED) {
            const size_t W = ggml_fitq_code_words(r->code);
            const size_t trow_bytes = (k / 16) * W * 4;
            const size_t stream_bytes = (n / 16) * trow_bytes;
            const uint8_t * src = fitq.part_data(*r, "streams") + (row_offset / 16) * trow_bytes;
            if (has_qkv_rows || has_v_rows) {
                const size_t h_trows = v_hdim / 16;
                const size_t pre_trows = has_qkv_rows ? (qk_rows / 16) : 0;
                std::memcpy(blob.data() + cursor, src, stream_bytes);
                for (size_t h = 0; h < hp.size(); ++h) {
                    std::memcpy(blob.data() + cursor + (pre_trows + h * h_trows) * trow_bytes,
                                src + (pre_trows + hp[h] * h_trows) * trow_bytes,
                                h_trows * trow_bytes);
                }
            } else {
                std::memcpy(blob.data() + cursor, src, stream_bytes);
            }
            cursor = align64(cursor + stream_bytes);
        } else {
            const size_t stream_bytes = n * k;
            const uint8_t * src = fitq.part_data(*r, "u8") + row_offset * k;
            if (has_qkv_rows || has_v_rows) {
                const size_t pre_rows = has_qkv_rows ? qk_rows : 0;
                std::memcpy(blob.data() + cursor, src, stream_bytes);
                for (size_t h = 0; h < hp.size(); ++h) {
                    std::memcpy(blob.data() + cursor + (pre_rows + h * v_hdim) * k,
                                src + (pre_rows + hp[h] * v_hdim) * k,
                                v_hdim * k);
                }
            } else {
                std::memcpy(blob.data() + cursor, src, stream_bytes);
            }
            cursor = align64(cursor + stream_bytes);
        }

        // 2. s_row (FP16 per row)
        d.off_s_row = cursor;
        {
            const size_t s_bytes = n * sizeof(uint16_t);
            const uint8_t * src = fitq.part_data(*r, "s_row") + row_offset * sizeof(uint16_t);
            if (has_qkv_rows || has_v_rows) {
                const size_t pre_rows = has_qkv_rows ? qk_rows : 0;
                std::memcpy(blob.data() + cursor, src, s_bytes);
                for (size_t h = 0; h < hp.size(); ++h) {
                    std::memcpy(blob.data() + cursor + (pre_rows + h * v_hdim) * sizeof(uint16_t),
                                src + (pre_rows + hp[h] * v_hdim) * sizeof(uint16_t),
                                v_hdim * sizeof(uint16_t));
                }
            } else {
                std::memcpy(blob.data() + cursor, src, s_bytes);
            }
            cursor = align64(cursor + s_bytes);
        }

        // 3. sign_in (optional shared input sign bitvector)
        if (d.has_sign_in) {
            d.off_sign_in = cursor;
            const auto * srec = fitq.find(r->sign_in);
            uint64_t sb = 0;
            const uint8_t * src = fitq.part_data(*srec, "bits", &sb);
            std::memcpy(blob.data() + cursor, src, static_cast<size_t>(sb));
            cursor = align64(cursor + static_cast<size_t>(sb));
        }

        // 4. out_signs (optional output sign bitvector)
        if (d.has_out_signs) {
            d.off_out_signs = cursor;
            const size_t out_bytes = ((n + 31) / 32) * sizeof(uint32_t);
            const uint8_t * src = fitq.part_data(*r, "out_signs") + (row_offset / 32) * sizeof(uint32_t);
            if (has_qkv_rows || has_v_rows) {
                const size_t h_words = v_hdim / 32;
                const size_t pre_words = has_qkv_rows ? (qk_rows / 32) : 0;
                std::memcpy(blob.data() + cursor, src, out_bytes);
                for (size_t h = 0; h < hp.size(); ++h) {
                    std::memcpy(blob.data() + cursor + (pre_words + h * h_words) * sizeof(uint32_t),
                                src + (pre_words + hp[h] * h_words) * sizeof(uint32_t),
                                h_words * sizeof(uint32_t));
                }
            } else {
                std::memcpy(blob.data() + cursor, src, out_bytes);
            }
            cursor = align64(cursor + out_bytes);
        }
    }

    if (cursor != total_bytes) {
        throw std::runtime_error("FITQ blob size mismatch while packing");
    }
    return blob;
}

std::vector<uint64_t> read_fitq_u64_vec(const llama_fitq_file & fitq, const std::string & name) {
    const auto * rec = fitq.find(name);
    if (!rec || rec->kind != llama_fitq_kind::EXACT) {
        throw std::runtime_error("missing FITQ exact vector '" + name + "'");
    }
    uint64_t nb = 0;
    const uint8_t * p = fitq.part_data(*rec, "data", &nb);
    const size_t elem_sz = llama_safetensors_dtype_size(rec->dtype);
    const size_t count = static_cast<size_t>(nb) / elem_sz;
    std::vector<uint64_t> out(count);
    for (size_t i = 0; i < count; ++i) {
        if (rec->dtype == llama_safetensors_dtype::I64) {
            int64_t v = 0; std::memcpy(&v, p + i * 8, 8); out[i] = static_cast<uint64_t>(v);
        } else if (rec->dtype == llama_safetensors_dtype::U64) {
            uint64_t v = 0; std::memcpy(&v, p + i * 8, 8); out[i] = v;
        } else if (rec->dtype == llama_safetensors_dtype::I32) {
            int32_t v = 0; std::memcpy(&v, p + i * 4, 4); out[i] = static_cast<uint64_t>(v);
        } else if (rec->dtype == llama_safetensors_dtype::U32) {
            uint32_t v = 0; std::memcpy(&v, p + i * 4, 4); out[i] = v;
        } else {
            throw std::runtime_error("unsupported integer dtype in FITQ vector '" + name + "'");
        }
    }
    return out;
}

ggml_type exact_ggml_type(const llama_fitq_record & rec, const fitq_target_spec & spec, const std::string & target) {
    const bool num_xform = std::find(spec.transforms.begin(), spec.transforms.end(), xform::OFFSET_NORM) != spec.transforms.end() ||
                           std::find(spec.transforms.begin(), spec.transforms.end(), xform::A_LOG)       != spec.transforms.end();
    const bool req_f32 = ends_with(target, "ssm_conv1d.weight") || ends_with(target, "ple_conv1d.weight");
    switch (rec.dtype) {
        case llama_safetensors_dtype::BF16:
            if (num_xform || req_f32 || rec.shape.size() < 2) {
                return target == "token_embd.weight" ? GGML_TYPE_BF16 : GGML_TYPE_F32;
            }
            return GGML_TYPE_BF16;
        case llama_safetensors_dtype::F16:
            if (num_xform || req_f32 || rec.shape.size() < 2) {
                return target == "token_embd.weight" ? GGML_TYPE_F16 : GGML_TYPE_F32;
            }
            return GGML_TYPE_F16;
        case llama_safetensors_dtype::F32:
            return GGML_TYPE_F32;
        default:
            throw std::runtime_error("unsupported FITQ exact dtype for '" + target + "'");
    }
}

std::vector<int64_t> reverse_fitq_shape(const std::vector<uint64_t> & shape) {
    std::vector<int64_t> out;
    out.reserve(shape.size());
    for (auto it = shape.rbegin(); it != shape.rend(); ++it) {
        if (*it != 1 || shape.size() == 1) {
            out.push_back(static_cast<int64_t>(*it));
        }
    }
    return out.empty() ? std::vector<int64_t>{ 1 } : out;
}

std::vector<uint8_t> apply_exact_transform(
        xform t, const q4_geom & g, llama_safetensors_dtype dtype,
        const std::vector<uint64_t> & shape, std::vector<uint8_t> bytes) {
    if (t == xform::OFFSET_NORM) {
        std::vector<uint8_t> f32 = (dtype == llama_safetensors_dtype::BF16) ? llama_safetensors_bf16_to_f32(bytes) :
                                   (dtype == llama_safetensors_dtype::F16)  ? llama_safetensors_f16_to_f32(bytes) : bytes;
        float * fp = reinterpret_cast<float *>(f32.data());
        const size_t n = f32.size() / sizeof(float);
        for (size_t i = 0; i < n; ++i) fp[i] += 1.0f;
        return f32;
    }
    if (t == xform::A_LOG) {
        std::vector<uint8_t> f32 = (dtype == llama_safetensors_dtype::BF16) ? llama_safetensors_bf16_to_f32(bytes) :
                                   (dtype == llama_safetensors_dtype::F16)  ? llama_safetensors_f16_to_f32(bytes) : bytes;
        float * fp = reinterpret_cast<float *>(f32.data());
        const size_t n = f32.size() / sizeof(float);
        for (size_t i = 0; i < n; ++i) fp[i] = -std::exp(fp[i]);
        return f32;
    }
    const size_t elem_sz = llama_safetensors_dtype_size(dtype);
    const size_t rows = static_cast<size_t>(shape[0]);
    const size_t row_bytes = bytes.size() / rows;
    if (t == xform::HEAD_ROWS) {
        return permute_rows_bytes(bytes.data(), rows, row_bytes, 0, head_v_perm(g));
    }
    if (t == xform::V_ROWS) {
        return permute_rows_bytes(bytes.data(), rows, row_bytes, 0, elem_v_perm(g, g.value_head_dim));
    }
    if (t == xform::QKV_ROWS || t == xform::CONV_ROWS) {
        const size_t qk_rows = 2u * g.n_key_heads * g.key_head_dim;
        return permute_rows_bytes(bytes.data(), rows, row_bytes, qk_rows, elem_v_perm(g, g.value_head_dim));
    }
    if (t == xform::V_COLUMNS) {
        const size_t cols = static_cast<size_t>(shape[1]);
        const auto perm = elem_v_perm(g, g.value_head_dim);
        std::vector<uint8_t> dst(bytes.size());
        for (size_t r = 0; r < rows; ++r) {
            for (size_t c = 0; c < cols; ++c) {
                std::memcpy(dst.data() + (r * cols + c) * elem_sz,
                            bytes.data() + (r * cols + perm[c]) * elem_sz, elem_sz);
            }
        }
        return dst;
    }
    return bytes;
}

fitq_target_spec map_fitq_target(const llama_fitq_file & fitq, const q4_geom & g, const std::string & target) {
    if (target == "token_embd.weight") {
        return { std::string(g.model_prefix) + ".embed_tokens.weight" };
    }
    if (target == "output.weight") {
        return { "lm_head.weight" };
    }
    if (target == "output_hc_norm.weight") {
        return { std::string(g.model_prefix) + ".hyper_connection_mixer.hc_norm.weight", { xform::OFFSET_NORM } };
    }
    if (target == "output_hc_down.weight") {
        return { std::string(g.model_prefix) + ".hyper_connection_mixer.input_mix_weight_down.weight" };
    }
    if (target == "output_hc_up.weight") {
        return { std::string(g.model_prefix) + ".hyper_connection_mixer.input_mix_weight_up.weight" };
    }
    if (target == "per_layer_token_embd.weight") {
        fitq_target_spec s; s.ple_table = true; return s;
    }
    if (target == "per_layer_token_embd.scale" || target == "per_layer_token_embd.bias" ||
        ends_with(target, ".scale") || ends_with(target, ".input_scale")) {
        throw unsupported_fitq_target(target);
    }

    static const std::regex layer_re(R"(^blk\.([0-9]+)\.(.+)$)");
    std::smatch m;
    if (!std::regex_match(target, m, layer_re)) {
        throw unsupported_fitq_target(target);
    }
    const uint32_t layer = std::stoul(m[1].str());
    const std::string suffix = m[2].str();
    const std::string prefix = make_layer_prefix(layer, g);

    // Hyper-connections
    static constexpr std::array<std::tuple<std::string_view, std::string_view, bool>, 8> hc = {{
        { "hc_attn_norm.weight",   "attn_hyper_connection.hc_norm.weight", true },
        { "hc_attn_down.weight",   "attn_hyper_connection.input_mix_weight_down.weight", false },
        { "hc_attn_up.weight",     "attn_hyper_connection.input_mix_weight_up.weight", false },
        { "hc_attn_inject.weight", "attn_hyper_connection.block_inject_weight.weight", false },
        { "hc_ffn_norm.weight",    "mlp_hyper_connection.hc_norm.weight", true },
        { "hc_ffn_down.weight",    "mlp_hyper_connection.input_mix_weight_down.weight", false },
        { "hc_ffn_up.weight",      "mlp_hyper_connection.input_mix_weight_up.weight", false },
        { "hc_ffn_inject.weight",  "mlp_hyper_connection.block_inject_weight.weight", false },
    }};
    for (const auto & [tgt, src, off] : hc) {
        if (suffix == tgt) {
            fitq_target_spec s { prefix + std::string(src) };
            if (off) s.transforms.push_back(xform::OFFSET_NORM);
            return s;
        }
    }

    // Router & shared experts
    if (suffix == "ffn_gate_inp.weight")       return { prefix + "mlp.gate.weight" };
    if (suffix == "ffn_gate_inp_shexp.weight") return { prefix + "mlp.shared_expert_gate.weight" };
    if (suffix == "ffn_gate_shexp.weight")     return { prefix + "mlp.shared_expert.gate_proj.weight" };
    if (suffix == "ffn_up_shexp.weight")       return { prefix + "mlp.shared_expert.up_proj.weight" };
    if (suffix == "ffn_down_shexp.weight")     return { prefix + "mlp.shared_expert.down_proj.weight" };

    // Routed MoE experts (FITQ stores per-expert `mlp.experts.{e}.gate_up` & `.down`)
    if (suffix == "ffn_gate_up_exps.weight") {
        throw unsupported_fitq_target(target); // always split into ffn_gate_exps + ffn_up_exps
    }
    if (suffix == "ffn_gate_exps.weight" || suffix == "ffn_up_exps.weight") {
        fitq_target_spec s;
        s.is_moe_stack = true;
        const bool fused_gu = fitq.find(prefix + "mlp.experts.0.gate_up") != nullptr;
        if (fused_gu) {
            s.row_offset = (suffix == "ffn_gate_exps.weight") ? 0 : g.n_ff_exp;
            s.row_count  = g.n_ff_exp;
            s.stack_sources.reserve(g.n_expert);
            for (uint32_t e = 0; e < g.n_expert; ++e) {
                s.stack_sources.push_back(prefix + "mlp.experts." + std::to_string(e) + ".gate_up");
            }
        } else {
            const char * proj = (suffix == "ffn_gate_exps.weight") ? ".gate_proj" : ".up_proj";
            const std::string ext = fitq.find(prefix + "mlp.experts.0" + proj) ? "" : ".weight";
            s.stack_sources.reserve(g.n_expert);
            for (uint32_t e = 0; e < g.n_expert; ++e) {
                s.stack_sources.push_back(prefix + "mlp.experts." + std::to_string(e) + proj + ext);
            }
        }
        return s;
    }
    if (suffix == "ffn_down_exps.weight") {
        fitq_target_spec s;
        s.is_moe_stack = true;
        const std::string base_suf = fitq.find(prefix + "mlp.experts.0.down") ? ".down" :
            (fitq.find(prefix + "mlp.experts.0.down_proj") ? ".down_proj" : ".down_proj.weight");
        s.stack_sources.reserve(g.n_expert);
        for (uint32_t e = 0; e < g.n_expert; ++e) {
            s.stack_sources.push_back(prefix + "mlp.experts." + std::to_string(e) + base_suf);
        }
        return s;
    }

    // Standard full-attention decoder weights
    if (suffix == "attn_q.weight")      return { prefix + "self_attn.q_proj.weight" };
    if (suffix == "attn_k.weight")      return { prefix + "self_attn.k_proj.weight" };
    if (suffix == "attn_v.weight")      return { prefix + "self_attn.v_proj.weight" };
    if (suffix == "attn_output.weight") return { prefix + "self_attn.o_proj.weight" };
    if (suffix == "attn_q_norm.weight") return { prefix + "self_attn.q_norm.weight", { xform::OFFSET_NORM } };
    if (suffix == "attn_k_norm.weight") return { prefix + "self_attn.k_norm.weight", { xform::OFFSET_NORM } };

    // Indexer (QSA)
    if (suffix == "indexer.q_proj.weight" || suffix == "indexer.k_proj.weight") {
        const size_t n_q = size_t(g.indexer_n_heads) * g.indexer_head_dim;
        fitq_target_spec s { prefix + "self_attn.indexer.index_qk_proj.weight" };
        s.row_offset = (suffix == "indexer.q_proj.weight") ? 0 : n_q;
        s.row_count  = (suffix == "indexer.q_proj.weight") ? n_q : g.indexer_head_dim;
        return s;
    }
    if (suffix == "indexer.q_norm.weight") return { prefix + "self_attn.indexer.q_layernorm.weight", { xform::OFFSET_NORM } };
    if (suffix == "indexer.k_norm.weight") return { prefix + "self_attn.indexer.k_layernorm.weight", { xform::OFFSET_NORM } };

    // PLE projections & norms
    if (suffix == "ple_key.weight")        return { prefix + "ple.key_proj.weight" };
    if (suffix == "ple_value.weight")      return { prefix + "ple.value_proj.weight" };
    if (suffix == "ple_norm_key.weight")   return { prefix + "ple.norm_key.weight",   { xform::OFFSET_NORM } };
    if (suffix == "ple_norm_query.weight") return { prefix + "ple.norm_query.weight", { xform::OFFSET_NORM } };
    if (suffix == "ple_norm_conv.weight")  return { prefix + "ple.norm_conv.weight",  { xform::OFFSET_NORM } };
    if (suffix == "ple_conv1d.weight")     return { prefix + "ple.conv1d.weight" };

    // Recurrent GDN layers
    if (is_recurrent_layer(layer, g)) {
        if (suffix == "attn_gate.weight")  return { prefix + "linear_attn.in_proj_z.weight",   { xform::V_ROWS } };
        if (suffix == "attn_qkv.weight")   return { prefix + "linear_attn.in_proj_qkv.weight", { xform::QKV_ROWS } };
        if (suffix == "ssm_alpha.weight")  return { prefix + "linear_attn.in_proj_a.weight",   { xform::HEAD_ROWS } };
        if (suffix == "ssm_beta.weight")   return { prefix + "linear_attn.in_proj_b.weight",   { xform::HEAD_ROWS } };
        if (suffix == "ssm_norm.weight")   return { prefix + "linear_attn.norm.weight" };
        if (suffix == "ssm_conv1d.weight") return { prefix + "linear_attn.conv1d.weight",      { xform::CONV_ROWS } };
        if (suffix == "ssm_a")             return { prefix + "linear_attn.A_log",              { xform::HEAD_ROWS, xform::A_LOG } };
        if (suffix == "ssm_dt.bias")       return { prefix + "linear_attn.dt_bias",            { xform::HEAD_ROWS } };
        if (suffix == "ssm_out.weight")    return { prefix + "linear_attn.out_proj.weight",    { xform::V_COLUMNS } };
    }

    // MTP head (layer >= n_layer)
    if (layer >= g.n_layer) {
        if (suffix == "nextn.enorm.weight") return { "mtp.pre_fc_norm_embedding.weight", { xform::OFFSET_NORM } };
        if (suffix == "nextn.hnorm.weight") return { "mtp.pre_fc_norm_hidden.weight",    { xform::OFFSET_NORM } };
        const auto * r_emb = fitq.find("mtp.fc_embedding.weight");
        const auto * r_hid = fitq.find("mtp.fc_hidden.weight");
        const bool split_fc = (r_emb && is_fitq_linear_kind(r_emb->kind)) || (r_hid && is_fitq_linear_kind(r_hid->kind));
        if (suffix == "nextn.eh_proj.weight") {
            if (split_fc) throw unsupported_fitq_target(target);
            fitq_target_spec s;
            s.concat_sources = { "mtp.fc_embedding.weight", "mtp.fc_hidden.weight" };
            return s;
        }
        if (suffix == "nextn.eh_proj_embd.weight") {
            if (!split_fc) throw unsupported_fitq_target(target);
            return { "mtp.fc_embedding.weight" };
        }
        if (suffix == "nextn.eh_proj_hidden.weight") {
            if (!split_fc) throw unsupported_fitq_target(target);
            return { "mtp.fc_hidden.weight" };
        }
        if (suffix == "nextn.hc_head_norm.weight") return { "mtp.hyper_connection_mixer.hc_norm.weight", { xform::OFFSET_NORM } };
        if (suffix == "nextn.hc_head_down.weight") return { "mtp.hyper_connection_mixer.input_mix_weight_down.weight" };
        if (suffix == "nextn.hc_head_up.weight")   return { "mtp.hyper_connection_mixer.input_mix_weight_up.weight" };
    }

    throw unsupported_fitq_target(target);
}

} // namespace

std::optional<std::filesystem::path> llama_fitq_find_in_dir(const std::filesystem::path & model_dir) {
    std::error_code ec;
    if (!std::filesystem::is_directory(model_dir, ec)) {
        return std::nullopt;
    }
    std::optional<std::filesystem::path> found;
    for (const auto & entry : std::filesystem::directory_iterator(model_dir, ec)) {
        if (ec) break;
        if (!entry.is_regular_file(ec) && !entry.is_symlink(ec)) continue;
        const auto fn = entry.path().filename().string();
        if (ends_with(fn, ".fitq") && fn.size() > 5) {
            if (found.has_value()) {
                throw std::runtime_error("ambiguous FITQ directory: multiple .fitq files in '" + model_dir.string() + "'");
            }
            found = entry.path();
        }
    }
    return found;
}

llama_fitq_file llama_fitq_file::open(const std::filesystem::path & path) {
    llama_fitq_file out;
    out.path_ = path;
    out.file_ = std::make_unique<llama_file>(path.string().c_str(), "rb");
    const size_t fsz = out.file_->size();
    if (fsz < 16) {
        throw std::runtime_error("FITQ file too short: '" + path.string() + "'");
    }
    out.mmap_ = std::make_unique<llama_mmap>(out.file_.get(), /*prefetch=*/0);
    const auto * base = static_cast<const uint8_t *>(out.mmap_->addr());
    if (std::memcmp(base, "FITQ", 4) != 0) {
        throw std::runtime_error("bad FITQ magic in '" + path.string() + "'");
    }
    uint32_t ver = 0;
    uint64_t hlen = 0;
    std::memcpy(&ver,  base + 4, 4);
    std::memcpy(&hlen, base + 8, 8);
    if (ver != 1 || hlen == 0 || 16u + hlen > fsz) {
        throw std::runtime_error("unsupported FITQ version or header length in '" + path.string() + "'");
    }
    out.payload_      = base + 16u + hlen;
    out.payload_size_ = fsz - (16u + hlen);

    const std::string_view hdr_sv(reinterpret_cast<const char *>(base + 16), static_cast<size_t>(hlen));
    const llama_safetensors_json root = llama_safetensors_json::parse(hdr_sv.begin(), hdr_sv.end());
    const auto & tensors = root.at("tensors");
    out.records_.reserve(tensors.size());
    out.index_.reserve(tensors.size() * 2);

    for (auto it = tensors.begin(); it != tensors.end(); ++it) {
        const auto & j = it.value();
        llama_fitq_record rec;
        rec.name = it.key();
        rec.kind = parse_fitq_kind(j.at("kind").get<std::string>());
        rec.shape = j.at("shape").get<std::vector<uint64_t>>();
        if (rec.kind == llama_fitq_kind::PACKED || rec.kind == llama_fitq_kind::PACKEDROW) {
            rec.code = parse_fitq_code(j.at("code").get<std::string>());
            rec.unit = static_cast<float>(j.at("unit").get<double>());
        }
        if (rec.kind == llama_fitq_kind::PACKED || rec.kind == llama_fitq_kind::PLAIN8) {
            rec.rot_in  = j.value("rot_in", 1U);
            rec.rot_out = j.value("rot_out", 1U);
            if (j.contains("sign_in") && j.at("sign_in").is_string()) {
                rec.sign_in = j.at("sign_in").get<std::string>();
            }
        }
        if (rec.kind == llama_fitq_kind::EXACT) {
            rec.dtype = parse_fitq_dtype(j.at("dtype").get<std::string>());
        }
        const auto & parts = j.at("parts");
        for (auto pit = parts.begin(); pit != parts.end(); ++pit) {
            const auto & arr = pit.value();
            llama_fitq_part p;
            p.offset = arr.at(0).get<uint64_t>();
            p.nbytes = arr.at(1).get<uint64_t>();
            if (p.offset > out.payload_size_ || p.nbytes > out.payload_size_ - p.offset) {
                throw std::runtime_error("FITQ part out of bounds: '" + rec.name + "'." + pit.key());
            }
            rec.parts.emplace(pit.key(), p);
        }
        out.index_.emplace(rec.name, out.records_.size());
        out.records_.push_back(std::move(rec));
    }
    LLAMA_LOG_INFO("fitq: opened '%s' (%zu records, %.2f GiB payload)\n",
                   path.filename().string().c_str(), out.records_.size(),
                   double(out.payload_size_) / (1024.0 * 1024.0 * 1024.0));
    return out;
}

const llama_fitq_record * llama_fitq_file::find(const std::string & name) const {
    auto it = index_.find(name);
    return it == index_.end() ? nullptr : &records_[it->second];
}

const uint8_t * llama_fitq_file::part_data(const llama_fitq_record & rec, const std::string & part_name, uint64_t * nbytes_out) const {
    auto it = rec.parts.find(part_name);
    if (it == rec.parts.end()) {
        throw std::runtime_error("missing FITQ part '" + part_name + "' in record '" + rec.name + "'");
    }
    if (nbytes_out) *nbytes_out = it->second.nbytes;
    return payload_ + it->second.offset;
}

llama_fitq_qwen4exp_importer::llama_fitq_qwen4exp_importer(
        const std::filesystem::path & model_dir,
        const std::filesystem::path & fitq_path,
        llama_safetensors_json config) :
    model_dir_(model_dir),
    config_(std::move(config)),
    fitq_(llama_fitq_file::open(fitq_path)) {
    const auto & text = text_config(config_);
    model_prefix_ = config_.contains("text_config") ? "model.language_model" : "model";
    n_layer_ = text.value("num_hidden_layers", 0U);
    n_mtp_ = text.value("mtp_num_hidden_layers", 0U);
    n_key_heads_ = text.value("linear_num_key_heads", 0U);
    n_value_heads_ = text.value("linear_num_value_heads", 0U);
    key_head_dim_ = text.value("linear_key_head_dim", 0U);
    value_head_dim_ = text.value("linear_value_head_dim", 0U);
    indexer_n_heads_ = text.value("indexer_n_heads", 0U);
    indexer_head_dim_ = text.value("indexer_head_dim", 0U);
    full_attention_interval_ = text.value("full_attention_interval", 4U);
    n_expert_ = text.value("num_experts", 0U);
    n_ff_exp_ = text.value("moe_intermediate_size", 0U);
    ple_shards_ = text.value("split_ngram_parts", 0U);
    const auto ple_layers = text.value("ple_layer_ids", std::vector<uint32_t>{});
    if (!ple_layers.empty()) {
        ple_layer_ = ple_layers[0] - 1;
    }
    generation_ = std::filesystem::is_regular_file(model_dir_ / "generation_config.json") ?
        llama_safetensors_read_json(model_dir_ / "generation_config.json") : llama_safetensors_json::object();
    tokenizer_ = llama_safetensors_read_model_tokenizer_json(model_dir_);
    chat_template_ = llama_safetensors_read_optional_text(model_dir_ / "chat_template.jinja");
    if (!chat_template_ && std::filesystem::is_regular_file(model_dir_ / "tokenizer_config.json")) {
        const auto tcfg = llama_safetensors_read_tokenizer_json(model_dir_ / "tokenizer_config.json");
        if (tcfg.contains("chat_template") && tcfg.at("chat_template").is_string()) {
            chat_template_ = tcfg.at("chat_template").get<std::string>();
        }
    }

    if (n_mtp_ != 0 && std::none_of(fitq_.records().begin(), fitq_.records().end(),
            [](const llama_fitq_record & r) { return r.name.rfind("mtp.", 0) == 0; })) {
        n_mtp_ = 0;
    }
}

gguf_context * llama_fitq_qwen4exp_importer::build_metadata() const {
    const auto & text = text_config(config_);
    const auto rope = llama_safetensors_parse_rope(text.at("rope_parameters"), { 11, 11, 10, 0 }, 0.25f);
    llama_safetensors_metadata_sink sink;
    const std::string arch = "qwen4exp";
    sink.set_string("general.architecture", arch);
    sink.set_string("general.type", "model");
    sink.set_string("general.name", model_dir_.filename().empty() ? "Qwen4 FITQ" : model_dir_.filename().string());
    sink.set_u32("general.file_type", 32 /* LLAMA_FTYPE_MOSTLY_BF16 */);
    sink.set_u32("general.quantization_version", 2);
    llama_safetensors_emit_sampling_defaults(sink, generation_);
    sink.set_u32(arch + ".block_count", n_layer_ + n_mtp_);
    sink.set_u32(arch + ".context_length", text.at("max_position_embeddings").get<uint32_t>());
    sink.set_u32(arch + ".embedding_length", text.at("hidden_size").get<uint32_t>());
    sink.set_u32(arch + ".feed_forward_length", text.at("shared_expert_intermediate_size").get<uint32_t>());
    sink.set_u32(arch + ".expert_feed_forward_length", n_ff_exp_);
    sink.set_u32(arch + ".expert_shared_feed_forward_length", text.at("shared_expert_intermediate_size").get<uint32_t>());
    sink.set_u32(arch + ".expert_count", n_expert_);
    sink.set_u32(arch + ".expert_used_count", text.at("num_experts_per_tok").get<uint32_t>());
    sink.set_u32(arch + ".attention.head_count", text.at("num_attention_heads").get<uint32_t>());
    sink.set_u32(arch + ".attention.head_count_kv", text.at("num_key_value_heads").get<uint32_t>());
    sink.set_u32(arch + ".attention.key_length", text.at("head_dim").get<uint32_t>());
    sink.set_u32(arch + ".attention.value_length", text.at("head_dim").get<uint32_t>());
    sink.set_f32(arch + ".attention.layer_norm_rms_epsilon", text.at("rms_norm_eps").get<float>());
    sink.set_f32(arch + ".rope.freq_base", rope.theta);
    sink.set_i32_array(arch + ".rope.dimension_sections", rope.mrope_sections.data(), rope.mrope_sections.size());
    sink.set_u32(arch + ".rope.dimension_count", static_cast<uint32_t>(text.at("head_dim").get<float>() * rope.partial_rotary_factor));
    sink.set_u32(arch + ".ssm.conv_kernel", text.at("linear_conv_kernel_dim").get<uint32_t>());
    sink.set_u32(arch + ".ssm.state_size", key_head_dim_);
    sink.set_u32(arch + ".ssm.group_count", n_key_heads_);
    sink.set_u32(arch + ".ssm.time_step_rank", n_value_heads_);
    sink.set_u32(arch + ".ssm.inner_size", n_value_heads_ * value_head_dim_);
    sink.set_u32(arch + ".full_attention_interval", full_attention_interval_);
    sink.set_u32(arch + ".hyper_connection.count", text.at("hc_count").get<uint32_t>());
    sink.set_u32(arch + ".hyper_connection.low_rank", text.at("hc_lowrank").get<uint32_t>());
    if (n_mtp_ != 0) sink.set_u32(arch + ".nextn_predict_layers", n_mtp_);
    sink.set_u32(arch + ".attention.indexer.head_count", indexer_n_heads_);
    sink.set_u32(arch + ".attention.indexer.key_length", indexer_head_dim_);
    sink.set_u32(arch + ".attention.indexer.top_k", text.at("indexer_budget").get<uint32_t>());
    std::vector<uint32_t> ratios(n_layer_ + n_mtp_, 0);
    const auto & layer_types = text.at("layer_types");
    for (uint32_t i = 0; i < n_layer_; ++i) {
        const std::string lt = layer_types.at(i).get<std::string>();
        if (lt == "full_attention" || lt == "qwen_sparse_attention") {
            ratios[i] = text.at("indexer_compress_ratio").get<uint32_t>();
        }
    }
    sink.set_u32_array(arch + ".attention.compress_ratios", ratios.data(), ratios.size());

    if (ple_layer_ != UINT32_MAX) {
        sink.set_u32_array(arch + ".ple.layers", &ple_layer_, 1);
        sink.set_u32(arch + ".ple.ngram_size", text.at("ngram_size").get<uint32_t>());
        sink.set_u32(arch + ".ple.heads_per_ngram", text.at("heads_per_ngram").get<uint32_t>());
        sink.set_u32(arch + ".ple.conv_kernel", text.at("ple_conv_kernel_size").get<uint32_t>());
        const uint32_t ple_eos = llama_safetensors_first_token_id(
            text.contains("eos_token_id") ? text.at("eos_token_id") : generation_.at("eos_token_id"), "eos_token_id");
        sink.set_u32(arch + ".ple.eos_token_id", ple_eos);
        if (config_.contains("image_token_id")) sink.set_u32(arch + ".ple.image_token_id", config_.at("image_token_id").get<uint32_t>());
        const std::string ple = model_prefix_ + ".layers." + std::to_string(ple_layer_) + ".ple.ple_embedding.";
        const auto * sh0 = fitq_.find(ple + "ngram_embedding.shard_0.weight");
        if (!sh0 || sh0->shape.size() != 2) {
            throw std::runtime_error("missing FITQ PLE shard_0.weight");
        }
        sink.set_u32(arch + ".embedding_length_per_layer_input", static_cast<uint32_t>(sh0->shape[1]));
        const auto mult = read_fitq_u64_vec(fitq_, ple + "layer_multipliers");
        const auto offs = read_fitq_u64_vec(fitq_, ple + "ngram_heads_offsets");
        const auto vsz  = read_fitq_u64_vec(fitq_, ple + "ngram_heads_vocab_sizes");
        sink.set_u64_array(arch + ".ple.layer_multipliers", mult.data(), mult.size());
        sink.set_u64_array(arch + ".ple.head_offsets", offs.data(), offs.size());
        sink.set_u64_array(arch + ".ple.head_vocab_sizes", vsz.data(), vsz.size());
    }

    const uint32_t eos = llama_safetensors_first_token_id(
        generation_.contains("eos_token_id") ? generation_.at("eos_token_id") : text.at("eos_token_id"), "eos_token_id");
    const uint32_t bos = generation_.contains("bos_token_id") && !generation_.at("bos_token_id").is_null() ?
        llama_safetensors_first_token_id(generation_.at("bos_token_id"), "bos_token_id") : eos;
    llama_safetensors_emit_bpe_tokenizer(sink, tokenizer_, {
        "qwen35", text.at("vocab_size").get<uint32_t>(), bos, eos,
        std::string("<|vision_pad|>"), true, { "<tts_" }, false,
    }, chat_template_);
    return sink.release();
}

bool llama_fitq_qwen4exp_importer::describe(
        const std::string & target, ggml_type & type,
        std::array<int64_t, GGML_MAX_DIMS> & ne) const {
    const q4_geom geom { model_prefix_, n_layer_, n_mtp_, n_key_heads_, n_value_heads_, key_head_dim_, value_head_dim_,
        indexer_n_heads_, indexer_head_dim_, full_attention_interval_, n_expert_, n_ff_exp_, ple_layer_, ple_shards_ };
    fitq_target_spec spec;
    try { spec = map_fitq_target(fitq_, geom, target); }
    catch (const unsupported_fitq_target &) { return false; }

    ne.fill(1);
    if (spec.ple_table) {
        if (ple_layer_ == UINT32_MAX || ple_shards_ == 0) return false;
        const std::string pref = model_prefix_ + ".layers." + std::to_string(ple_layer_) +
            ".ple.ple_embedding.ngram_embedding.shard_";
        uint64_t total_rows = 0, dim = 0;
        for (uint32_t i = 0; i < ple_shards_; ++i) {
            const auto * r = fitq_.find(pref + std::to_string(i) + ".weight");
            if (!r || r->shape.size() != 2) throw std::runtime_error("missing FITQ PLE shard " + std::to_string(i));
            if (i == 0) dim = r->shape[1];
            total_rows += r->shape[0];
        }
        const auto * r0 = fitq_.find(pref + "0.weight");
        if (r0->kind == llama_fitq_kind::INT8ROW) {
            type  = GGML_TYPE_FITQ_INT8ROW;
            ne[0] = static_cast<int64_t>(dim);
            ne[1] = static_cast<int64_t>(total_rows);
            return true;
        }
        type  = exact_ggml_type(*r0, spec, target);
        ne[0] = static_cast<int64_t>(dim);
        ne[1] = static_cast<int64_t>(total_rows);
        return true;
    }

    if (spec.is_moe_stack) {
        std::vector<const llama_fitq_record *> recs;
        recs.reserve(spec.stack_sources.size());
        for (const auto & nm : spec.stack_sources) {
            const auto * r = fitq_.find(nm);
            if (!r) return false;
            recs.push_back(r);
        }
        if (is_fitq_linear_kind(recs[0]->kind)) {
            type  = GGML_TYPE_FITQ;
            ne[0] = static_cast<int64_t>(compute_fitq_blob_size(fitq_, recs, spec.row_count));
            return true;
        }
        // Fallback: exact MoE experts
        type  = exact_ggml_type(*recs[0], spec, target);
        ne[0] = static_cast<int64_t>(recs[0]->shape[1]);
        ne[1] = static_cast<int64_t>(spec.row_count ? spec.row_count : recs[0]->shape[0]);
        ne[2] = static_cast<int64_t>(recs.size());
        return true;
    }

    if (!spec.concat_sources.empty()) {
        const auto * r0 = fitq_.find(spec.concat_sources[0]);
        const auto * r1 = fitq_.find(spec.concat_sources[1]);
        if (!r0 || !r1) return false;
        type  = exact_ggml_type(*r0, spec, target);
        ne[0] = static_cast<int64_t>(r0->shape[1] + r1->shape[1]);
        ne[1] = static_cast<int64_t>(r0->shape[0]);
        return true;
    }

    const auto * r = fitq_.find(spec.source);
    if (!r) return false;

    if (r->kind == llama_fitq_kind::INT8ROW) {
        type  = GGML_TYPE_FITQ_INT8ROW;
        ne[0] = static_cast<int64_t>(r->shape[1]);
        ne[1] = static_cast<int64_t>(r->shape[0]);
        return true;
    }
    if (is_fitq_linear_kind(r->kind)) {
        type  = GGML_TYPE_FITQ;
        ne[0] = static_cast<int64_t>(compute_fitq_blob_size(fitq_, { r }, spec.row_count));
        return true;
    }

    type = exact_ggml_type(*r, spec, target);
    auto shape = reverse_fitq_shape(r->shape);
    if (spec.row_count != 0 && shape.size() >= 2) {
        shape[1] = static_cast<int64_t>(spec.row_count);
    }
    for (size_t i = 0; i < shape.size() && i < GGML_MAX_DIMS; ++i) ne[i] = shape[i];
    return true;
}

size_t llama_fitq_qwen4exp_importer::tensor_capacity_hint() const {
    return 1024;
}

void llama_fitq_qwen4exp_importer::bind(const std::string &) const {}

bool llama_fitq_qwen4exp_importer::load(
        const std::string & target, ggml_tensor * destination, bool /*check_tensor*/) const {
    const q4_geom geom { model_prefix_, n_layer_, n_mtp_, n_key_heads_, n_value_heads_, key_head_dim_, value_head_dim_,
        indexer_n_heads_, indexer_head_dim_, full_attention_interval_, n_expert_, n_ff_exp_, ple_layer_, ple_shards_ };
    const fitq_target_spec spec = map_fitq_target(fitq_, geom, target);

    // Direct parallel load for 20 GB PLE table (avoids allocating a second 20 GB host buffer!)
    if (spec.ple_table && destination->type == GGML_TYPE_FITQ_INT8ROW) {
        const std::string pref = model_prefix_ + ".layers." + std::to_string(ple_layer_) +
            ".ple.ple_embedding.ngram_embedding.shard_";
        const size_t blk_bytes = sizeof(uint16_t) + 128; // block_fitq_int8row = 130 B
        std::vector<size_t> shard_row_off(ple_shards_, 0);
        size_t cur_row = 0;
        for (uint32_t i = 0; i < ple_shards_; ++i) {
            const auto * r = fitq_.find(pref + std::to_string(i) + ".weight");
            if (!r || r->kind != llama_fitq_kind::INT8ROW || r->shape[1] != 128) {
                throw std::runtime_error("FITQ PLE shard must be int8row with dim 128");
            }
            shard_row_off[i] = cur_row;
            cur_row += static_cast<size_t>(r->shape[0]);
        }
        const bool is_host = ggml_backend_buffer_is_host(destination->buffer);
        uint8_t * host_dst = is_host ? static_cast<uint8_t *>(destination->data) : nullptr;
        const size_t n_threads = std::max<size_t>(1, std::min<size_t>(std::thread::hardware_concurrency(), 16));
        std::atomic<uint32_t> next_shard { 0 };
        std::exception_ptr err;
        std::mutex err_mtx;
        std::vector<std::thread> workers;
        workers.reserve(n_threads);
        for (size_t t = 0; t < n_threads; ++t) {
            workers.emplace_back([&] {
                std::vector<uint8_t> tmp;
                while (true) {
                    const uint32_t si = next_shard.fetch_add(1);
                    if (si >= ple_shards_) break;
                    try {
                        const auto * r = fitq_.find(pref + std::to_string(si) + ".weight");
                        const size_t rows = static_cast<size_t>(r->shape[0]);
                        const uint8_t * u8 = fitq_.part_data(*r, "u8");
                        const uint8_t * sc = fitq_.part_data(*r, "scale");
                        const size_t dst_off = shard_row_off[si] * blk_bytes;
                        if (is_host) {
                            uint8_t * out = host_dst + dst_off;
                            for (size_t row = 0; row < rows; ++row) {
                                uint8_t * dst_r = out + row * blk_bytes;
                                std::memcpy(dst_r, sc + row * 2, 2);
                                std::memcpy(dst_r + 2, u8 + row * 128, 128);
                            }
                        } else {
                            tmp.resize(rows * blk_bytes);
                            for (size_t row = 0; row < rows; ++row) {
                                uint8_t * dst_r = tmp.data() + row * blk_bytes;
                                std::memcpy(dst_r, sc + row * 2, 2);
                                std::memcpy(dst_r + 2, u8 + row * 128, 128);
                            }
                            ggml_backend_tensor_set(destination, tmp.data(), dst_off, tmp.size());
                        }
                    } catch (...) {
                        std::lock_guard<std::mutex> lk(err_mtx);
                        if (!err) err = std::current_exception();
                        next_shard.store(ple_shards_);
                    }
                }
            });
        }
        for (auto & w : workers) w.join();
        if (err) std::rethrow_exception(err);
        return true;
    }

    return false;
}

std::vector<uint8_t> llama_fitq_qwen4exp_importer::materialize(
        const std::string & target, ggml_type target_type, size_t target_size) const {
    const q4_geom geom { model_prefix_, n_layer_, n_mtp_, n_key_heads_, n_value_heads_, key_head_dim_, value_head_dim_,
        indexer_n_heads_, indexer_head_dim_, full_attention_interval_, n_expert_, n_ff_exp_, ple_layer_, ple_shards_ };
    const fitq_target_spec spec = map_fitq_target(fitq_, geom, target);

    // 1. MoE expert stack -> GGML_TYPE_FITQ
    if (spec.is_moe_stack) {
        std::vector<const llama_fitq_record *> recs;
        recs.reserve(spec.stack_sources.size());
        for (const auto & nm : spec.stack_sources) {
            const auto * r = fitq_.find(nm);
            if (!r) throw std::runtime_error("missing FITQ expert '" + nm + "'");
            recs.push_back(r);
        }
        if (target_type == GGML_TYPE_FITQ) {
            auto blob = pack_fitq_blob(fitq_, recs, spec.row_offset, spec.row_count, spec.transforms, geom);
            if (blob.size() != target_size) {
                throw std::runtime_error("FITQ MoE blob size mismatch for '" + target + "'");
            }
            return blob;
        }
        // Exact fallback
        std::vector<uint8_t> out;
        out.reserve(target_size);
        for (const auto * r : recs) {
            uint64_t nb = 0;
            const uint8_t * p = fitq_.part_data(*r, "data", &nb);
            const size_t row_bytes = static_cast<size_t>(nb) / static_cast<size_t>(r->shape[0]);
            const size_t r0 = spec.row_offset;
            const size_t rc = spec.row_count ? spec.row_count : static_cast<size_t>(r->shape[0]);
            out.insert(out.end(), p + r0 * row_bytes, p + (r0 + rc) * row_bytes);
        }
        return out;
    }

    // 2. Concatenated exact sources (MTP eh_proj)
    if (!spec.concat_sources.empty()) {
        const auto * r0 = fitq_.find(spec.concat_sources[0]);
        const auto * r1 = fitq_.find(spec.concat_sources[1]);
        uint64_t nb0 = 0, nb1 = 0;
        const uint8_t * p0 = fitq_.part_data(*r0, "data", &nb0);
        const uint8_t * p1 = fitq_.part_data(*r1, "data", &nb1);
        const size_t rows = static_cast<size_t>(r0->shape[0]);
        const size_t rb0 = static_cast<size_t>(nb0) / rows;
        const size_t rb1 = static_cast<size_t>(nb1) / rows;
        std::vector<uint8_t> out(rows * (rb0 + rb1));
        for (size_t i = 0; i < rows; ++i) {
            std::memcpy(out.data() + i * (rb0 + rb1),       p0 + i * rb0, rb0);
            std::memcpy(out.data() + i * (rb0 + rb1) + rb0, p1 + i * rb1, rb1);
        }
        return out;
    }

    const auto * r = fitq_.find(spec.source);
    if (!r) throw std::runtime_error("missing FITQ record '" + spec.source + "' for '" + target + "'");

    // 3. INT8ROW table (e.g. token_embd.weight [vocab, 2048])
    if (r->kind == llama_fitq_kind::INT8ROW && target_type == GGML_TYPE_FITQ_INT8ROW) {
        const size_t rows = static_cast<size_t>(r->shape[0]);
        const size_t cols = static_cast<size_t>(r->shape[1]);
        if (cols % 128 != 0) throw std::runtime_error("FITQ int8row cols must be multiple of 128");
        const size_t nblk = cols / 128;
        const size_t blk_bytes = sizeof(uint16_t) + 128;
        const uint8_t * u8 = fitq_.part_data(*r, "u8");
        const uint8_t * sc = fitq_.part_data(*r, "scale");
        std::vector<uint8_t> out(rows * nblk * blk_bytes);
        for (size_t row = 0; row < rows; ++row) {
            const uint8_t * srow = sc + row * 2;
            const uint8_t * urow = u8 + row * cols;
            uint8_t * orow = out.data() + row * nblk * blk_bytes;
            for (size_t b = 0; b < nblk; ++b) {
                std::memcpy(orow + b * blk_bytes,     srow,            2);
                std::memcpy(orow + b * blk_bytes + 2, urow + b * 128, 128);
            }
        }
        if (out.size() != target_size) throw std::runtime_error("FITQ int8row size mismatch for '" + target + "'");
        return out;
    }

    // 4. 2D FITQ packed / plain8 -> GGML_TYPE_FITQ
    if (is_fitq_linear_kind(r->kind) && target_type == GGML_TYPE_FITQ) {
        auto blob = pack_fitq_blob(fitq_, { r }, spec.row_offset, spec.row_count, spec.transforms, geom);
        if (blob.size() != target_size) {
            throw std::runtime_error("FITQ 2D blob size mismatch for '" + target + "'");
        }
        return blob;
    }

    // 5. Exact tensor
    uint64_t nb = 0;
    const uint8_t * p = fitq_.part_data(*r, "data", &nb);
    std::vector<uint8_t> out;
    if (spec.row_count != 0) {
        const size_t row_bytes = static_cast<size_t>(nb) / static_cast<size_t>(r->shape[0]);
        out.assign(p + spec.row_offset * row_bytes, p + (spec.row_offset + spec.row_count) * row_bytes);
    } else {
        out.assign(p, p + static_cast<size_t>(nb));
    }

    auto cur_dtype = r->dtype;
    for (xform t : spec.transforms) {
        out = apply_exact_transform(t, geom, cur_dtype, r->shape, std::move(out));
        if (t == xform::OFFSET_NORM || t == xform::A_LOG) {
            cur_dtype = llama_safetensors_dtype::F32;
        }
    }
    if (target_type == GGML_TYPE_F32 && cur_dtype == llama_safetensors_dtype::BF16) {
        out = llama_safetensors_bf16_to_f32(out);
    } else if (target_type == GGML_TYPE_F32 && cur_dtype == llama_safetensors_dtype::F16) {
        out = llama_safetensors_f16_to_f32(out);
    }
    if (out.size() != target_size) {
        throw std::runtime_error("FITQ exact tensor '" + target + "' produced " +
                                 std::to_string(out.size()) + " bytes, expected " + std::to_string(target_size));
    }
    return out;
}

void llama_fitq_qwen4exp_importer::validate_complete() const {}

namespace {

enum class glimmer_fitq_special {
    NONE,
    SYNTH_Q_NORM,
    SYNTH_K_NORM,
    NORM_ADD_ONE,
};

struct glimmer_fitq_target {
    std::string source;
    glimmer_fitq_special special = glimmer_fitq_special::NONE;
};

std::optional<glimmer_fitq_target> map_glimmer_fitq_target(
        const std::string & source_prefix, uint32_t n_layer, const std::string & target) {
    if (target == "token_embd.weight") {
        return glimmer_fitq_target{ source_prefix + "embed_tokens.weight", glimmer_fitq_special::NONE };
    }
    if (target == "output_norm.weight") {
        // Final norm does NOT add +1.0 (matches llama-safetensors-muse-glimmer.cpp)
        return glimmer_fitq_target{ source_prefix + "norm.weight", glimmer_fitq_special::NONE };
    }
    if (target == "output.weight") {
        return glimmer_fitq_target{ "lm_head.weight", glimmer_fitq_special::NONE };
    }
    if (ends_with(target, ".scale") || ends_with(target, ".input_scale")) {
        return std::nullopt;
    }

    static const std::regex layer_re(R"(^blk\.([0-9]+)\.(.+)$)");
    std::smatch m;
    if (!std::regex_match(target, m, layer_re)) {
        return std::nullopt;
    }
    const uint32_t layer = std::stoul(m[1].str());
    if (layer >= n_layer) {
        return std::nullopt;
    }
    const std::string prefix = source_prefix + "layers." + std::to_string(layer) + ".";
    const std::string suffix = m[2].str();

    if (suffix == "attn_q_norm.weight") {
        return glimmer_fitq_target{ {}, glimmer_fitq_special::SYNTH_Q_NORM };
    }
    if (suffix == "attn_k_norm.weight") {
        return glimmer_fitq_target{ {}, glimmer_fitq_special::SYNTH_K_NORM };
    }
    if (suffix == "attn_norm.weight") {
        return glimmer_fitq_target{ prefix + "input_layernorm.weight", glimmer_fitq_special::NORM_ADD_ONE };
    }
    if (suffix == "post_attention_norm.weight") {
        return glimmer_fitq_target{ prefix + "post_attention_layernorm.weight", glimmer_fitq_special::NORM_ADD_ONE };
    }
    if (suffix == "ffn_norm.weight") {
        return glimmer_fitq_target{ prefix + "pre_feedforward_layernorm.weight", glimmer_fitq_special::NORM_ADD_ONE };
    }
    if (suffix == "post_ffw_norm.weight") {
        return glimmer_fitq_target{ prefix + "post_feedforward_layernorm.weight", glimmer_fitq_special::NORM_ADD_ONE };
    }

    static constexpr std::array<std::pair<std::string_view, std::string_view>, 8> projections = {{
        { "attn_q.weight",      "self_attn.q_proj.weight" },
        { "attn_k.weight",      "self_attn.k_proj.weight" },
        { "attn_v.weight",      "self_attn.v_proj.weight" },
        { "attn_gate.weight",   "self_attn.gate_proj.weight" },
        { "attn_output.weight", "self_attn.o_proj.weight" },
        { "ffn_gate.weight",    "mlp.gate_proj.weight" },
        { "ffn_up.weight",      "mlp.up_proj.weight" },
        { "ffn_down.weight",    "mlp.down_proj.weight" },
    }};
    for (const auto & [canon, src] : projections) {
        if (suffix == canon) {
            return glimmer_fitq_target{ prefix + std::string(src), glimmer_fitq_special::NONE };
        }
    }
    return std::nullopt;
}

std::vector<uint8_t> make_fitq_const_f32(uint32_t count, float value) {
    std::vector<uint8_t> out(size_t(count) * sizeof(float));
    for (uint32_t i = 0; i < count; ++i) {
        std::memcpy(out.data() + size_t(i) * sizeof(float), &value, sizeof(value));
    }
    return out;
}

std::optional<uint32_t> find_fitq_token_id_by_content(
        const llama_safetensors_tokenizer_json & tokenizer, std::string_view content) {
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

} // namespace

llama_fitq_muse_glimmer_importer::llama_fitq_muse_glimmer_importer(
        const std::filesystem::path & model_dir,
        const std::filesystem::path & fitq_path,
        llama_safetensors_json config) :
    model_dir_(model_dir),
    config_(std::move(config)),
    fitq_(llama_fitq_file::open(fitq_path)) {
    text_config_     = text_config(config_);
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
        throw std::runtime_error("FITQ Muse-Glimmer importer: unsupported model geometry");
    }

    source_prefix_ = (fitq_.find("model.language_model.embed_tokens.weight") ||
                      fitq_.find("model.language_model.norm.weight"))
        ? "model.language_model."
        : "model.";

    generation_ = std::filesystem::is_regular_file(model_dir_ / "generation_config.json") ?
        llama_safetensors_read_json(model_dir_ / "generation_config.json") : llama_safetensors_json::object();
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

gguf_context * llama_fitq_muse_glimmer_importer::build_metadata() const {
    llama_safetensors_metadata_sink sink;
    const std::string prefix = "muse-glimmer.";

    sink.set_string("general.architecture", "muse-glimmer");
    sink.set_string("general.type", "model");
    sink.set_string("general.name", model_dir_.filename().empty() ? "Muse-Glimmer FITQ" : model_dir_.filename().string());
    sink.set_u32("general.file_type", 32 /* LLAMA_FTYPE_MOSTLY_BF16 */);
    sink.set_u32("general.quantization_version", 2);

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

    const auto layer_types = text_config_.at("layer_types").get<std::vector<std::string>>();
    if (layer_types.size() != n_layer_) {
        throw std::runtime_error("FITQ Muse-Glimmer layer_types length does not match num_hidden_layers");
    }
    auto swa_pattern = std::make_unique<bool[]>(n_layer_);
    for (uint32_t i = 0; i < n_layer_; ++i) {
        if (layer_types[i] != "sliding_attention" && layer_types[i] != "full_attention") {
            throw std::runtime_error("FITQ Muse-Glimmer unsupported layer type: " + layer_types[i]);
        }
        swa_pattern[i] = (layer_types[i] == "sliding_attention");
    }
    sink.set_bool_array(prefix + "attention.sliding_window_pattern", swa_pattern.get(), n_layer_);

    float rope_theta = 500000.0f;
    if (text_config_.contains("rope_parameters") && text_config_.at("rope_parameters").is_object()) {
        rope_theta = text_config_.at("rope_parameters").value("rope_theta", rope_theta);
    } else if (text_config_.contains("rope_theta")) {
        rope_theta = text_config_.at("rope_theta").get<float>();
    }
    sink.set_u32(prefix + "rope.dimension_count", head_dim_);
    sink.set_f32(prefix + "rope.freq_base", rope_theta);
    sink.set_f32(prefix + "rope.freq_base_swa", rope_theta);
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

    if (auto eot_id = find_fitq_token_id_by_content(tokenizer_, "<|eot|>")) {
        sink.set_u32("tokenizer.ggml.eot_token_id", *eot_id);
    }

    return sink.release();
}

bool llama_fitq_muse_glimmer_importer::describe(
        const std::string & target, ggml_type & type,
        std::array<int64_t, GGML_MAX_DIMS> & ne) const {
    auto mapped = map_glimmer_fitq_target(source_prefix_, n_layer_, target);
    if (!mapped) return false;

    ne.fill(1);
    if (mapped->special == glimmer_fitq_special::SYNTH_Q_NORM ||
        mapped->special == glimmer_fitq_special::SYNTH_K_NORM) {
        type  = GGML_TYPE_F32;
        ne[0] = static_cast<int64_t>(head_dim_);
        return true;
    }

    const auto * r = fitq_.find(mapped->source);
    if (!r) return false;

    if (r->kind == llama_fitq_kind::INT8ROW) {
        type  = GGML_TYPE_FITQ_INT8ROW;
        ne[0] = static_cast<int64_t>(r->shape[1]);
        ne[1] = static_cast<int64_t>(r->shape[0]);
        return true;
    }
    if (is_fitq_linear_kind(r->kind)) {
        type  = GGML_TYPE_FITQ;
        ne[0] = static_cast<int64_t>(compute_fitq_blob_size(fitq_, { r }, 0));
        return true;
    }

    fitq_target_spec dummy;
    if (mapped->special == glimmer_fitq_special::NORM_ADD_ONE) {
        dummy.transforms.push_back(xform::OFFSET_NORM);
    }
    type = exact_ggml_type(*r, dummy, target);
    auto shape = reverse_fitq_shape(r->shape);
    for (size_t i = 0; i < shape.size() && i < GGML_MAX_DIMS; ++i) ne[i] = shape[i];
    return true;
}

size_t llama_fitq_muse_glimmer_importer::tensor_capacity_hint() const {
    return 1024;
}

void llama_fitq_muse_glimmer_importer::bind(const std::string &) const {}

bool llama_fitq_muse_glimmer_importer::load(
        const std::string &, ggml_tensor *, bool) const {
    return false;
}

std::vector<uint8_t> llama_fitq_muse_glimmer_importer::materialize(
        const std::string & target, ggml_type target_type, size_t target_size) const {
    auto mapped = map_glimmer_fitq_target(source_prefix_, n_layer_, target);
    if (!mapped) {
        throw std::runtime_error("unsupported FITQ Muse-Glimmer target '" + target + "'");
    }

    if (mapped->special == glimmer_fitq_special::SYNTH_Q_NORM) {
        auto out = make_fitq_const_f32(head_dim_, qk_scale_factor_);
        if (out.size() != target_size) throw std::runtime_error("FITQ Muse-Glimmer attn_q_norm size mismatch");
        return out;
    }
    if (mapped->special == glimmer_fitq_special::SYNTH_K_NORM) {
        auto out = make_fitq_const_f32(head_dim_, 1.0f);
        if (out.size() != target_size) throw std::runtime_error("FITQ Muse-Glimmer attn_k_norm size mismatch");
        return out;
    }

    const auto * r = fitq_.find(mapped->source);
    if (!r) {
        throw std::runtime_error("missing FITQ record '" + mapped->source + "' for '" + target + "'");
    }

    if (r->kind == llama_fitq_kind::INT8ROW && target_type == GGML_TYPE_FITQ_INT8ROW) {
        const size_t rows = static_cast<size_t>(r->shape[0]);
        const size_t cols = static_cast<size_t>(r->shape[1]);
        if (cols % 128 != 0) throw std::runtime_error("FITQ int8row cols must be multiple of 128");
        const size_t nblk = cols / 128;
        const size_t blk_bytes = sizeof(uint16_t) + 128;
        const uint8_t * u8 = fitq_.part_data(*r, "u8");
        const uint8_t * sc = fitq_.part_data(*r, "scale");
        std::vector<uint8_t> out(rows * nblk * blk_bytes);
        for (size_t row = 0; row < rows; ++row) {
            const uint8_t * srow = sc + row * 2;
            const uint8_t * urow = u8 + row * cols;
            uint8_t * orow = out.data() + row * nblk * blk_bytes;
            for (size_t b = 0; b < nblk; ++b) {
                std::memcpy(orow + b * blk_bytes,     srow,            2);
                std::memcpy(orow + b * blk_bytes + 2, urow + b * 128, 128);
            }
        }
        if (out.size() != target_size) throw std::runtime_error("FITQ int8row size mismatch for '" + target + "'");
        return out;
    }

    if (is_fitq_linear_kind(r->kind) && target_type == GGML_TYPE_FITQ) {
        const q4_geom empty_geom{};
        auto blob = pack_fitq_blob(fitq_, { r }, 0, 0, {}, empty_geom);
        if (blob.size() != target_size) {
            throw std::runtime_error("FITQ 2D blob size mismatch for '" + target + "'");
        }
        return blob;
    }

    uint64_t nb = 0;
    const uint8_t * p = fitq_.part_data(*r, "data", &nb);
    std::vector<uint8_t> out(p, p + static_cast<size_t>(nb));
    auto cur_dtype = r->dtype;
    if (mapped->special == glimmer_fitq_special::NORM_ADD_ONE) {
        const q4_geom empty_geom{};
        out = apply_exact_transform(xform::OFFSET_NORM, empty_geom, cur_dtype, r->shape, std::move(out));
        cur_dtype = llama_safetensors_dtype::F32;
    }
    if (target_type == GGML_TYPE_F32 && cur_dtype == llama_safetensors_dtype::BF16) {
        out = llama_safetensors_bf16_to_f32(out);
    } else if (target_type == GGML_TYPE_F32 && cur_dtype == llama_safetensors_dtype::F16) {
        out = llama_safetensors_f16_to_f32(out);
    }
    if (out.size() != target_size) {
        throw std::runtime_error("FITQ exact tensor '" + target + "' produced " +
                                 std::to_string(out.size()) + " bytes, expected " + std::to_string(target_size));
    }
    return out;
}

void llama_fitq_muse_glimmer_importer::validate_complete() const {}
