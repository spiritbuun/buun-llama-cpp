#include "llama-safetensors-inkling2.h"

#include "llama-hparams.h"
#include "llama-safetensors-metadata.h"
#include "llama-safetensors-names.h"
#include "llama-safetensors-tensor.h"

#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <exception>
#include <limits>
#include <mutex>
#include <regex>
#include <stdexcept>
#include <thread>
#include <unordered_set>
#include <utility>

namespace {

enum class target_kind {
    NONE,
    PLAIN,                 // verbatim copy or F16/BF16 -> F32 promotion
    PROJECTION,            // quant_adapters bound projection (EXL3, etc.)
    EXPERTS,               // split per-expert EXL3 stacked along expert dim
    EXPERT_MAP,            // routing ID -> precision-group-local ID
    EXL3_ROW_EMBED,        // exllamav3 256-block tail-biting row-trellis + signs -> BF16
    EXL3_TILE_EMBED,       // 2D 16x16 tile EXL3 embedding (per-row suh + 128-FWHT svh) -> BF16
    FP8_BLOCK_WEIGHT,      // 128x128 block-FP8 weight (F8_E4M3) inside EXL3 checkpoint
    FP8_BLOCK_SCALE,       // 128x128 block-FP8 scale transposed to [n_out/128, n_in/128] F32
    FP8_BLOCK_DEQUANT_BF16,// ceil-divided block-FP8 (non-128-aligned dims, e.g. unembed) -> BF16
    CONV_SQUEEZE,              // [C, 1, K] -> ggml {K, C} F32
    CONV_STATIC,               // [K, C] flipped on dim 0 + transposed -> ggml {K, C} F32
    REL_BIAS_TRANSPOSE,        // [d_rel, extent] transposed -> ggml {d_rel, extent} F32
    LOOP_MSG_QUERY,            // stack [q[2k], kv[2k], kv[2k+1], q[2k+1]] -> ggml {n_embd, 4} F32
    PACKED_EXPERTS_NVFP4,      // 3D HF NVFP4 experts [E, R, C/2] U8 + [E, R, C/16] E4M3 -> GGML_TYPE_NVFP4
    PACKED_EXPERTS_NVFP4_SCALE,// 3D HF NVFP4 per-expert scale: amax[E] / outer_scale_denominator[1] -> F32
    PACKED_EXPERTS_MXFP8_Q8_0, // 3D HF MXFP8 experts [E, R, C] E4M3 + [E, R, C/32] UE8M0 -> GGML_TYPE_Q8_0
    PACKED_EXPERTS_PLAIN,      // 3D HF float experts [E, R, C] (deinterleaves w13 [gate, up])
};

struct target_spec {
    target_kind kind = target_kind::NONE;
    std::string source;
    std::string aux;
    std::optional<llama_safetensors_quant_binding> quant;
    llama_safetensors_quant_role role = llama_safetensors_quant_role::WEIGHT;
    std::string expert_projection;
    bool force_f32 = false;
    bool w13 = false;
    int group = -1;
    uint32_t layer_idx = 0;
};

const llama_safetensors_json & text_config(const llama_safetensors_json & config) {
    return config.contains("text_config") ? config.at("text_config") : config;
}

const llama_safetensors_tensor & require_tensor(
        const llama_safetensors_registry & registry, const std::string & name) {
    const auto * tensor = registry.find(name);
    if (tensor == nullptr) {
        throw std::runtime_error("missing Inkling2 source tensor '" + name + "'");
    }
    return *tensor;
}

bool ends_with(const std::string & value, const char * suffix) {
    const size_t n = std::strlen(suffix);
    return value.size() >= n && value.compare(value.size() - n, n, suffix) == 0;
}

std::vector<int64_t> reverse_shape(const llama_safetensors_tensor & tensor) {
    std::vector<int64_t> result;
    result.reserve(tensor.shape.size());
    for (auto it = tensor.shape.rbegin(); it != tensor.shape.rend(); ++it) {
        if (*it > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
            throw std::runtime_error("Inkling2 tensor dimension exceeds runtime limits: '" + tensor.name + "'");
        }
        result.push_back(static_cast<int64_t>(*it));
    }
    return result;
}

bool is_float_dtype(llama_safetensors_dtype dtype) {
    return dtype == llama_safetensors_dtype::F32 ||
           dtype == llama_safetensors_dtype::BF16 ||
           dtype == llama_safetensors_dtype::F16;
}

size_t checked_mul_size(size_t a, size_t b, const char * ctx) {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a) {
        throw std::runtime_error(std::string("Inkling2 integer overflow in ") + ctx);
    }
    return a * b;
}

uint32_t require_u32_in_range(const llama_safetensors_json & obj, const char * key, uint32_t lo, uint32_t hi) {
    if (!obj.contains(key) || !obj.at(key).is_number_integer()) {
        throw std::runtime_error(std::string("Inkling2 config key '") + key + "' must be an integer");
    }
    const int64_t val = obj.at(key).get<int64_t>();
    if (val < static_cast<int64_t>(lo) || val > static_cast<int64_t>(hi)) {
        throw std::runtime_error(std::string("Inkling2 config key '") + key + "' out of range: " + std::to_string(val));
    }
    return static_cast<uint32_t>(val);
}

inline uint16_t load_le16(const uint8_t * p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

inline uint32_t load_le32(const uint8_t * p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

void require_little_endian_host() {
    const uint16_t one = 1;
    uint8_t low_byte = 0;
    std::memcpy(&low_byte, &one, 1);
    if (low_byte != 1) {
        throw std::runtime_error("native Inkling2 safetensors importer requires a little-endian host");
    }
}

size_t choose_worker_count(size_t n_items, size_t min_per_thread) {
    if (n_items == 0) {
        return 0;
    }
    const size_t hw = std::max<size_t>(1, std::min<size_t>(16, std::thread::hardware_concurrency()));
    return std::min(hw, std::max<size_t>(1, n_items / std::max<size_t>(1, min_per_thread)));
}

template <typename Fn>
void run_parallel_workers(size_t n_items, size_t n_threads, Fn && fn) {
    if (n_items == 0) {
        return;
    }
    if (n_threads <= 1) {
        fn(0, 0, n_items);
        return;
    }

    std::vector<std::thread> pool;
    pool.reserve(n_threads);
    std::exception_ptr first_exc;
    std::mutex exc_mu;

    struct join_guard {
        std::vector<std::thread> & threads;
        ~join_guard() {
            for (auto & th : threads) {
                if (th.joinable()) th.join();
            }
        }
    } guard{ pool };

    const size_t chunk = (n_items + n_threads - 1) / n_threads;
    for (size_t t = 0; t < n_threads; ++t) {
        const size_t r0 = t * chunk;
        const size_t r1 = std::min(n_items, r0 + chunk);
        if (r0 >= r1) {
            break;
        }
        pool.emplace_back([&, t, r0, r1]() {
            try {
                fn(t, r0, r1);
            } catch (...) {
                std::lock_guard<std::mutex> lock(exc_mu);
                if (!first_exc) {
                    first_exc = std::current_exception();
                }
            }
        });
    }
    for (auto & th : pool) {
        if (th.joinable()) th.join();
    }
    if (first_exc) {
        std::rethrow_exception(first_exc);
    }
}

template <typename Fn>
void run_parallel(size_t n_items, size_t min_per_thread, Fn && fn) {
    run_parallel_workers(n_items, choose_worker_count(n_items, min_per_thread), std::forward<Fn>(fn));
}

ggml_type plain_type(const llama_safetensors_tensor & tensor, bool force_f32) {
    if (force_f32) {
        if (!is_float_dtype(tensor.dtype)) {
            throw std::runtime_error("unsupported non-float Inkling2 dtype for forced-F32 tensor '" + tensor.name + "'");
        }
        return GGML_TYPE_F32;
    }
    switch (tensor.dtype) {
        case llama_safetensors_dtype::BF16: return tensor.shape.size() >= 2 ? GGML_TYPE_BF16 : GGML_TYPE_F32;
        case llama_safetensors_dtype::F16:  return tensor.shape.size() >= 2 ? GGML_TYPE_F16  : GGML_TYPE_F32;
        case llama_safetensors_dtype::F32:  return GGML_TYPE_F32;
        case llama_safetensors_dtype::I32:  return GGML_TYPE_I32;
        default:
            throw std::runtime_error("unsupported plain Inkling2 dtype for '" + tensor.name + "'");
    }
}

std::vector<float> read_as_f32(const llama_safetensors_registry & registry, const llama_safetensors_tensor & t) {
    std::vector<uint8_t> raw = registry.read(t);
    std::vector<uint8_t> f32_bytes;
    switch (t.dtype) {
        case llama_safetensors_dtype::F32:  f32_bytes = std::move(raw); break;
        case llama_safetensors_dtype::BF16: f32_bytes = llama_safetensors_bf16_to_f32(raw); break;
        case llama_safetensors_dtype::F16:  f32_bytes = llama_safetensors_f16_to_f32(raw); break;
        default:
            throw std::runtime_error("cannot promote Inkling2 tensor '" + t.name + "' to F32");
    }
    std::vector<float> out(f32_bytes.size() / sizeof(float));
    std::memcpy(out.data(), f32_bytes.data(), f32_bytes.size());
    return out;
}

inline ggml_bf16_t f32_to_bf16(float x) {
    return ggml_fp32_to_bf16(x);
}

inline float fp16_bits_to_f32(uint16_t h) {
    return ggml_fp16_to_fp32(static_cast<ggml_fp16_t>(h));
}

inline float fp8_e4m3_to_f32(uint8_t v) {
    const uint32_t sign = (v >> 7) & 1u;
    const uint32_t exp  = (v >> 3) & 0xFu;
    const uint32_t man  = v & 0x7u;
    if (exp == 0xFu && man == 0x7u) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    float val;
    if (exp == 0) {
        val = std::ldexp(static_cast<float>(man), -9);
    } else {
        val = std::ldexp(static_cast<float>(8u + man), static_cast<int>(exp) - 10);
    }
    return sign ? -val : val;
}

float exl3_codebook_value(uint32_t state, int cb) {
    if (cb == 2) {
        // mul1
        const uint32_t x = state * 0x83DCD12Du;
        const uint32_t s = (x & 255u) + ((x >> 8) & 255u) + ((x >> 16) & 255u) + (x >> 24);
        const float h      = static_cast<float>(1024u + s);
        const float k_inv  = fp16_bits_to_f32(0x1eee);
        const float k_bias = fp16_bits_to_f32(0xc931);
        return ggml_fp16_to_fp32(ggml_fp32_to_fp16(h * k_inv + k_bias));
    }
    // mcg (1) or 3inst (0)
    uint32_t x = (cb == 1) ? (state * 0xCBAC1FEDu) : (state * 89226354u + 64248484u);
    x = (x & 0x8fff8fffu) ^ 0x3b603b60u;
    const float a = fp16_bits_to_f32(static_cast<uint16_t>(x & 0xFFFFu));
    const float b = fp16_bits_to_f32(static_cast<uint16_t>(x >> 16));
    return ggml_fp16_to_fp32(ggml_fp32_to_fp16(a + b));
}

const float * exl3_codebook_lut(int cb) {
    struct tables {
        float values[3][65536];
        tables() {
            for (int c = 0; c < 3; ++c) {
                for (int i = 0; i < 65536; ++i) {
                    values[c][i] = exl3_codebook_value(static_cast<uint32_t>(i), c);
                }
            }
        }
    };
    static const tables lut;
    return lut.values[cb];
}

void fwht_inplace(float * x, int n) {
    for (int d = 1; d < n; d <<= 1) {
        for (int i = 0; i < n; i += 2 * d) {
            for (int j = 0; j < d; ++j) {
                const float a = x[i + j];
                const float b = x[i + j + d];
                x[i + j]     = a + b;
                x[i + j + d] = a - b;
            }
        }
    }
}

// ExLlamaV3 256-block tail-biting row-trellis embedding decoder:
// trellis: I16 [n_vocab, n_blk * (1 + 16*K)], signs: F16 [n_blk, 256], n_embd = n_blk * 256.
std::vector<uint8_t> decode_exl3_row_embed_bf16(
        const llama_safetensors_registry & registry,
        const llama_safetensors_tensor & trellis_t,
        const llama_safetensors_tensor & signs_t,
        size_t target_size) {
    if (trellis_t.dtype != llama_safetensors_dtype::I16 || trellis_t.shape.size() != 2 ||
        signs_t.dtype != llama_safetensors_dtype::F16 || signs_t.shape.size() != 2 ||
        signs_t.shape[1] != 256) {
        throw std::runtime_error("invalid Inkling2 EXL3 row-trellis embedding contract");
    }
    const size_t n_vocab = static_cast<size_t>(trellis_t.shape[0]);
    const size_t n_blk   = static_cast<size_t>(signs_t.shape[0]);
    const size_t n_embd  = checked_mul_size(n_blk, 256, "row-trellis n_embd");
    if (n_blk == 0 || trellis_t.shape[1] % n_blk != 0) {
        throw std::runtime_error("Inkling2 EXL3 row-trellis width is not divisible by block count");
    }
    const size_t words_per_blk = static_cast<size_t>(trellis_t.shape[1] / n_blk);
    if (words_per_blk < 33 || (words_per_blk - 1) % 16 != 0) {
        throw std::runtime_error("unsupported Inkling2 EXL3 row-trellis block width");
    }
    const int K = static_cast<int>((words_per_blk - 1) / 16);
    if (K < 2 || K > 8) {
        throw std::runtime_error("unsupported Inkling2 EXL3 row-trellis bit width");
    }
    const size_t expected_bytes = checked_mul_size(checked_mul_size(n_vocab, n_embd, "row-trellis elems"), sizeof(ggml_bf16_t), "row-trellis bytes");
    if (target_size != expected_bytes) {
        throw std::runtime_error("Inkling2 EXL3 row-trellis output size mismatch");
    }

    const std::vector<uint8_t> tr_bytes = registry.read(trellis_t);
    const std::vector<float>   signs    = read_as_f32(registry, signs_t);
    const uint8_t * tr_raw = tr_bytes.data();
    const float * lut = exl3_codebook_lut(2); // mul1

    std::vector<uint8_t> out_bytes(target_size);
    auto * out_bf16 = reinterpret_cast<ggml_bf16_t *>(out_bytes.data());
    const size_t row_words = n_blk * words_per_blk;

    run_parallel(n_vocab, 1024, [&](size_t /*tid*/, size_t r0, size_t r1) {
        float buf[256];
        for (size_t row = r0; row < r1; ++row) {
            const uint8_t * row_tr = tr_raw + row * row_words * 2;
            ggml_bf16_t * row_out = out_bf16 + row * n_embd;
            for (size_t b = 0; b < n_blk; ++b) {
                const uint8_t * blk = row_tr + b * words_per_blk * 2;
                const float scale = fp16_bits_to_f32(load_le16(blk));
                const uint8_t * bits = blk + 2;
                for (int i = 0; i < 256; ++i) {
                    uint32_t state = 0;
                    for (int m = 0; m < 16; ++m) {
                        const int pos = (i - m / K) & 255;
                        const int bit_idx = pos * K + (m % K);
                        const uint16_t word = load_le16(bits + static_cast<size_t>(bit_idx >> 4) * 2);
                        state |= static_cast<uint32_t>((word >> (bit_idx & 15)) & 1u) << m;
                    }
                    buf[i] = lut[state] * scale;
                }
                fwht_inplace(buf, 256);
                const float * s = signs.data() + b * 256;
                for (int i = 0; i < 256; ++i) {
                    row_out[b * 256 + i] = f32_to_bf16(buf[i] * (1.0f / 16.0f) * s[i]);
                }
            }
        }
    });
    return out_bytes;
}

// 2D 16x16 tile EXL3 embedding decoder (per-row suh scale + 128-wide column FWHT * svh):
// trellis: I16 [n_vocab/16, n_embd/16, 16*bits], suh: F16 [n_vocab], svh: F16 [n_embd].
std::vector<uint8_t> decode_exl3_tile_embed_bf16(
        const llama_safetensors_registry & registry,
        const std::string & module,
        size_t target_size) {
    const std::string tr_name  = module + ".trellis";
    const std::string suh_name = module + ".suh";
    const std::string svh_name = module + ".svh";
    const auto & trellis_t = require_tensor(registry, tr_name);
    const auto & suh_t     = require_tensor(registry, suh_name);
    const auto & svh_t     = require_tensor(registry, svh_name);
    if (trellis_t.dtype != llama_safetensors_dtype::I16 || trellis_t.shape.size() != 3 ||
        trellis_t.shape[2] % 16 != 0 || trellis_t.shape[2] < 16 || trellis_t.shape[2] > 128 ||
        (trellis_t.shape[1] * 16) % 128 != 0) {
        throw std::runtime_error("invalid Inkling2 EXL3 2D tile embedding contract");
    }
    const size_t rt_count = static_cast<size_t>(trellis_t.shape[0]);
    const size_t ct_count = static_cast<size_t>(trellis_t.shape[1]);
    const int    bits     = static_cast<int>(trellis_t.shape[2] / 16);
    const size_t n_vocab  = checked_mul_size(rt_count, 16, "tile-embed n_vocab");
    const size_t n_embd   = checked_mul_size(ct_count, 16, "tile-embed n_embd");
    const size_t n_hblk   = n_embd / 128;
    const size_t expected_bytes = checked_mul_size(checked_mul_size(n_vocab, n_embd, "tile-embed elems"), sizeof(ggml_bf16_t), "tile-embed bytes");
    if (target_size != expected_bytes) {
        throw std::runtime_error("Inkling2 EXL3 2D tile embedding output size mismatch");
    }

    const int cb = registry.find(module + ".mul1") != nullptr ? 2 :
                   registry.find(module + ".mcg")  != nullptr ? 1 : 0;
    const float * lut = exl3_codebook_lut(cb);

    const std::vector<uint8_t> tr_bytes = registry.read(trellis_t);
    const std::vector<float>   suh      = read_as_f32(registry, suh_t);
    const std::vector<float>   svh      = read_as_f32(registry, svh_t);
    if (suh.size() != n_vocab || svh.size() != n_embd) {
        throw std::runtime_error("Inkling2 EXL3 2D tile embedding suh/svh size mismatch");
    }

    int word_a[16][16], word_b[16][16], shift[16][16];
    const int n_words = 8 * bits;
    for (int r = 0; r < 16; ++r) {
        for (int c = 0; c < 16; ++c) {
            const int elem = ((c % 8) * 4 + (r % 8) / 2) * 8 + (r % 2) + (r / 8) * 2 + (c / 8) * 4;
            const int pos  = ((elem + 1) * bits + 256 * bits - 16) % (256 * bits);
            word_a[r][c]   = pos / 32;
            word_b[r][c]   = (pos / 32 + 1) % n_words;
            shift[r][c]    = 48 - (pos % 32);
        }
    }

    const uint8_t * tr_raw = tr_bytes.data();
    std::vector<uint8_t> out_bytes(target_size);
    auto * out_bf16 = reinterpret_cast<ggml_bf16_t *>(out_bytes.data());
    const float inv_sqrt128 = 1.0f / std::sqrt(128.0f);
    const size_t tile_bytes = static_cast<size_t>(n_words) * 4;

    // Compute worker count once and pre-allocate one 16-row scratch strip per worker on the loader thread.
    const size_t n_workers = choose_worker_count(rt_count, 64);
    std::vector<std::vector<float>> strips(n_workers, std::vector<float>(16 * n_embd));

    run_parallel_workers(rt_count, n_workers, [&](size_t tid, size_t rt0, size_t rt1) {
        std::vector<float> & strip = strips[tid];
        for (size_t rt = rt0; rt < rt1; ++rt) {
            for (size_t ct = 0; ct < ct_count; ++ct) {
                const uint8_t * tile = tr_raw + (rt * ct_count + ct) * tile_bytes;
                for (int r = 0; r < 16; ++r) {
                    float * dst_row = strip.data() + r * n_embd + ct * 16;
                    for (int c = 0; c < 16; ++c) {
                        const uint32_t wa = load_le32(tile + static_cast<size_t>(word_a[r][c]) * 4);
                        const uint32_t wb = load_le32(tile + static_cast<size_t>(word_b[r][c]) * 4);
                        const uint64_t combined = (static_cast<uint64_t>(wa) << 32) | wb;
                        const uint16_t st = static_cast<uint16_t>((combined >> shift[r][c]) & 0xFFFFu);
                        dst_row[c] = lut[st];
                    }
                }
            }
            for (int r = 0; r < 16; ++r) {
                const size_t global_row = rt * 16 + r;
                const float row_scale = suh[global_row] * inv_sqrt128;
                float * row_buf = strip.data() + r * n_embd;
                ggml_bf16_t * dst_bf16 = out_bf16 + global_row * n_embd;
                for (size_t hb = 0; hb < n_hblk; ++hb) {
                    float * blk = row_buf + hb * 128;
                    fwht_inplace(blk, 128);
                    const float * s = svh.data() + hb * 128;
                    for (int j = 0; j < 128; ++j) {
                        dst_bf16[hb * 128 + j] = f32_to_bf16(blk[j] * row_scale * s[j]);
                    }
                }
            }
        }
    });
    return out_bytes;
}

// Dequantize 128x128 block-FP8 (including ceil-divided trailing partial blocks) to BF16.
std::vector<uint8_t> decode_fp8_block_bf16(
        const llama_safetensors_registry & registry,
        const llama_safetensors_tensor & weight_t,
        const llama_safetensors_tensor & scale_t,
        size_t target_size) {
    if (weight_t.dtype != llama_safetensors_dtype::F8_E4M3 || weight_t.shape.size() != 2 ||
        scale_t.shape.size() != 2) {
        throw std::runtime_error("invalid Inkling2 block-FP8 tensor '" + weight_t.name + "'");
    }
    const size_t rows = static_cast<size_t>(weight_t.shape[0]);
    const size_t cols = static_cast<size_t>(weight_t.shape[1]);
    const size_t br   = (rows + 127) / 128;
    const size_t bc   = (cols + 127) / 128;
    if (scale_t.shape[0] != br || scale_t.shape[1] != bc) {
        throw std::runtime_error("Inkling2 block-FP8 scale shape mismatch for '" + weight_t.name + "'");
    }
    const size_t expected_bytes = checked_mul_size(checked_mul_size(rows, cols, "fp8-block elems"), sizeof(ggml_bf16_t), "fp8-block bytes");
    if (target_size != expected_bytes) {
        throw std::runtime_error("Inkling2 block-FP8 BF16 output size mismatch");
    }

    const std::vector<uint8_t> w_bytes = registry.read(weight_t);
    const std::vector<float>   scales  = read_as_f32(registry, scale_t);
    std::vector<uint8_t> out_bytes(target_size);
    auto * out_bf16 = reinterpret_cast<ggml_bf16_t *>(out_bytes.data());

    float fp8_lut[256];
    for (int i = 0; i < 256; ++i) {
        fp8_lut[i] = fp8_e4m3_to_f32(static_cast<uint8_t>(i));
    }

    run_parallel(rows, 1024, [&](size_t /*tid*/, size_t r0, size_t r1) {
        for (size_t r = r0; r < r1; ++r) {
            const uint8_t * w_row = w_bytes.data() + r * cols;
            const float   * s_row = scales.data() + (r / 128) * bc;
            ggml_bf16_t   * d_row = out_bf16 + r * cols;
            for (size_t c = 0; c < cols; ++c) {
                d_row[c] = f32_to_bf16(fp8_lut[w_row[c]] * s_row[c / 128]);
            }
        }
    });
    return out_bytes;
}

// Losslessly repack HF 3D NVFP4 experts ([E, R, C/2] U8 + [E, R, C/16] E4M3 scales) to GGML_TYPE_NVFP4.
// For w13 (gate_up), deinterleaves rows [gate0, up0, gate1, up1, ...] -> [gate; up].
std::vector<uint8_t> repack_packed_experts_nvfp4(
        const llama_safetensors_registry & registry,
        const llama_safetensors_tensor & weight_t,
        const llama_safetensors_tensor & scale_t,
        bool w13,
        size_t target_size) {
    if (weight_t.dtype != llama_safetensors_dtype::U8 || weight_t.shape.size() != 3 ||
        scale_t.dtype != llama_safetensors_dtype::F8_E4M3 || scale_t.shape.size() != 3) {
        throw std::runtime_error("invalid Inkling2 packed NVFP4 expert contract for '" + weight_t.name + "'");
    }
    const size_t E      = static_cast<size_t>(weight_t.shape[0]);
    const size_t R      = static_cast<size_t>(weight_t.shape[1]);
    const size_t C_half = static_cast<size_t>(weight_t.shape[2]);
    const size_t C      = checked_mul_size(C_half, 2, "nvfp4 cols");
    if (E == 0 || R == 0 || C == 0 || (C % 64) != 0 || (w13 && (R % 2) != 0)) {
        throw std::runtime_error("unsupported Inkling2 packed NVFP4 dimensions for '" + weight_t.name + "'");
    }
    const size_t n_blocks = C / 16;
    const size_t n_super  = C / 64;
    if (scale_t.shape[0] != E || scale_t.shape[1] != R || scale_t.shape[2] != n_blocks) {
        throw std::runtime_error("Inkling2 packed NVFP4 scale shape mismatch for '" + scale_t.name + "'");
    }
    const size_t row_out_bytes = checked_mul_size(n_super, 36, "nvfp4 row bytes");
    const size_t exp_out_bytes = checked_mul_size(R, row_out_bytes, "nvfp4 expert bytes");
    const size_t expected_bytes = checked_mul_size(E, exp_out_bytes, "nvfp4 total bytes");
    if (target_size != expected_bytes) {
        throw std::runtime_error("Inkling2 packed NVFP4 output size mismatch");
    }

    const std::vector<uint8_t> w_bytes = registry.read(weight_t);
    const std::vector<uint8_t> s_bytes = registry.read(scale_t);
    std::vector<uint8_t> out_bytes(target_size);

    run_parallel(E, 1, [&](size_t /*tid*/, size_t e0, size_t e1) {
        const size_t half_r = R / 2;
        for (size_t e = e0; e < e1; ++e) {
            const uint8_t * w_e = w_bytes.data() + e * R * C_half;
            const uint8_t * s_e = s_bytes.data() + e * R * n_blocks;
            uint8_t       * d_e = out_bytes.data() + e * exp_out_bytes;
            for (size_t out_r = 0; out_r < R; ++out_r) {
                const size_t src_r = w13
                    ? (out_r < half_r ? (2 * out_r) : (2 * (out_r - half_r) + 1))
                    : out_r;
                const uint8_t * wp = w_e + src_r * C_half;
                const uint8_t * sp = s_e + src_r * n_blocks;
                uint8_t       * dp = d_e + out_r * row_out_bytes;
                for (size_t sb = 0; sb < n_super; ++sb) {
                    uint8_t * blk = dp + sb * 36;
                    for (int b = 0; b < 4; ++b) {
                        const uint8_t s = sp[sb * 4 + b];
                        if ((s & 0x80u) != 0u || s == 0x7Fu) {
                            throw std::runtime_error("Inkling2 NVFP4 block scale must be finite and nonnegative");
                        }
                        blk[b] = s;
                    }
                    for (int b = 0; b < 4; ++b) {
                        const uint8_t * p = wp + (sb * 4 + b) * 8;
                        uint8_t       * q = blk + 4 + b * 8;
                        for (int j = 0; j < 8; ++j) {
                            const uint8_t lo = (j & 1) ? static_cast<uint8_t>(p[j >> 1] >> 4)
                                                       : static_cast<uint8_t>(p[j >> 1] & 0x0Fu);
                            const uint8_t hi = (j & 1) ? static_cast<uint8_t>(p[4 + (j >> 1)] >> 4)
                                                       : static_cast<uint8_t>(p[4 + (j >> 1)] & 0x0Fu);
                            q[j] = static_cast<uint8_t>(lo | (hi << 4));
                        }
                    }
                }
            }
        }
    });
    return out_bytes;
}

// Convert HF 3D MXFP8 experts ([E, R, C] E4M3 + [E, R, C/32] UE8M0) 1-to-1 per 32-block to GGML_TYPE_Q8_0.
std::vector<uint8_t> convert_packed_experts_mxfp8_q8_0(
        const llama_safetensors_registry & registry,
        const llama_safetensors_tensor & weight_t,
        const llama_safetensors_tensor & scale_t,
        bool w13,
        size_t target_size) {
    const bool scale_ok = scale_t.dtype == llama_safetensors_dtype::U8 ||
                          scale_t.dtype == llama_safetensors_dtype::F8_E8M0;
    if (weight_t.dtype != llama_safetensors_dtype::F8_E4M3 || weight_t.shape.size() != 3 ||
        !scale_ok || scale_t.shape.size() != 3) {
        throw std::runtime_error("invalid Inkling2 packed MXFP8 expert contract for '" + weight_t.name + "'");
    }
    const size_t E = static_cast<size_t>(weight_t.shape[0]);
    const size_t R = static_cast<size_t>(weight_t.shape[1]);
    const size_t C = static_cast<size_t>(weight_t.shape[2]);
    if (E == 0 || R == 0 || C == 0 || (C % 32) != 0 || (w13 && (R % 2) != 0)) {
        throw std::runtime_error("unsupported Inkling2 packed MXFP8 dimensions for '" + weight_t.name + "'");
    }
    const size_t n_blocks = C / 32;
    if (scale_t.shape[0] != E || scale_t.shape[1] != R || scale_t.shape[2] != n_blocks) {
        throw std::runtime_error("Inkling2 packed MXFP8 scale shape mismatch for '" + scale_t.name + "'");
    }
    const size_t row_out_bytes  = checked_mul_size(n_blocks, 34, "q8_0 row bytes");
    const size_t exp_out_bytes  = checked_mul_size(R, row_out_bytes, "q8_0 expert bytes");
    const size_t expected_bytes = checked_mul_size(E, exp_out_bytes, "q8_0 total bytes");
    if (target_size != expected_bytes) {
        throw std::runtime_error("Inkling2 packed MXFP8->Q8_0 output size mismatch");
    }

    const std::vector<uint8_t> w_bytes = registry.read(weight_t);
    const std::vector<uint8_t> s_bytes = registry.read(scale_t);
    std::vector<uint8_t> out_bytes(target_size);

    float fp8_lut[256];
    for (int i = 0; i < 256; ++i) {
        fp8_lut[i] = fp8_e4m3_to_f32(static_cast<uint8_t>(i));
    }

    run_parallel(E, 1, [&](size_t /*tid*/, size_t e0, size_t e1) {
        const size_t half_r = R / 2;
        for (size_t e = e0; e < e1; ++e) {
            const uint8_t * w_e = w_bytes.data() + e * R * C;
            const uint8_t * s_e = s_bytes.data() + e * R * n_blocks;
            uint8_t       * d_e = out_bytes.data() + e * exp_out_bytes;
            for (size_t out_r = 0; out_r < R; ++out_r) {
                const size_t src_r = w13
                    ? (out_r < half_r ? (2 * out_r) : (2 * (out_r - half_r) + 1))
                    : out_r;
                const uint8_t * wp = w_e + src_r * C;
                const uint8_t * sp = s_e + src_r * n_blocks;
                uint8_t       * dp = d_e + out_r * row_out_bytes;
                for (size_t blk_i = 0; blk_i < n_blocks; ++blk_i) {
                    const uint8_t sb = sp[blk_i];
                    if (sb == 255u) {
                        throw std::runtime_error("Inkling2 MXFP8 UE8M0 scale byte 255 is NaN");
                    }
                    const float bscale = std::ldexp(1.0f, static_cast<int>(sb) - 127);
                    const uint8_t * wb = wp + blk_i * 32;
                    float vals[32];
                    float amax = 0.0f;
                    for (int j = 0; j < 32; ++j) {
                        if ((wb[j] & 0x7Fu) == 0x7Fu) {
                            throw std::runtime_error("Inkling2 MXFP8 E4M3FN NaN weight");
                        }
                        const float v = fp8_lut[wb[j]] * bscale;
                        vals[j] = v;
                        const float av = std::fabs(v);
                        if (av > amax) amax = av;
                    }
                    if (!std::isfinite(amax)) {
                        throw std::runtime_error("Inkling2 MXFP8 non-finite dequantized weight");
                    }
                    const float d = amax / 127.0f;
                    const ggml_fp16_t d16 = ggml_fp32_to_fp16(d);
                    const float d_rep = ggml_fp16_to_fp32(d16);
                    if (!std::isfinite(d_rep)) {
                        throw std::runtime_error("Inkling2 MXFP8 block scale overflows Q8_0 FP16 range");
                    }
                    uint8_t * dst_blk = dp + blk_i * 34;
                    auto * qs = reinterpret_cast<int8_t *>(dst_blk + 2);
                    if (d_rep == 0.0f) {
                        const ggml_fp16_t zero16 = ggml_fp32_to_fp16(0.0f);
                        std::memcpy(dst_blk, &zero16, sizeof(zero16));
                        std::memset(qs, 0, 32);
                    } else {
                        const float id = 1.0f / d_rep;
                        std::memcpy(dst_blk, &d16, sizeof(d16));
                        for (int j = 0; j < 32; ++j) {
                            const float scaled = vals[j] * id;
                            if (!std::isfinite(scaled)) {
                                throw std::runtime_error("Inkling2 MXFP8 non-finite scaled value");
                            }
                            const int q = static_cast<int>(std::lround(scaled));
                            qs[j] = static_cast<int8_t>(std::max(-127, std::min(127, q)));
                        }
                    }
                }
            }
        }
    });
    return out_bytes;
}

std::vector<uint8_t> deinterleave_packed_experts_plain(
        const llama_safetensors_registry & registry,
        const llama_safetensors_tensor & weight_t,
        bool w13,
        size_t target_size) {
    if (!is_float_dtype(weight_t.dtype) || weight_t.shape.size() != 3) {
        throw std::runtime_error("invalid Inkling2 plain 3D expert tensor '" + weight_t.name + "'");
    }
    const size_t E = static_cast<size_t>(weight_t.shape[0]);
    const size_t R = static_cast<size_t>(weight_t.shape[1]);
    const size_t C = static_cast<size_t>(weight_t.shape[2]);
    const size_t elem_bytes = weight_t.dtype == llama_safetensors_dtype::F32 ? 4 : 2;
    const size_t row_bytes  = checked_mul_size(C, elem_bytes, "plain expert row bytes");
    const size_t exp_bytes  = checked_mul_size(R, row_bytes, "plain expert bytes");
    const size_t expected   = checked_mul_size(E, exp_bytes, "plain expert total bytes");
    if (target_size != expected || (w13 && (R % 2) != 0)) {
        throw std::runtime_error("Inkling2 plain 3D expert size mismatch");
    }
    std::vector<uint8_t> raw = registry.read(weight_t);
    if (!w13) {
        return raw;
    }
    std::vector<uint8_t> out(target_size);
    const size_t half_r = R / 2;
    run_parallel(E, 1, [&](size_t /*tid*/, size_t e0, size_t e1) {
        for (size_t e = e0; e < e1; ++e) {
            const uint8_t * s_e = raw.data() + e * exp_bytes;
            uint8_t       * d_e = out.data() + e * exp_bytes;
            for (size_t out_r = 0; out_r < R; ++out_r) {
                const size_t src_r = out_r < half_r ? (2 * out_r) : (2 * (out_r - half_r) + 1);
                std::memcpy(d_e + out_r * row_bytes, s_e + src_r * row_bytes, row_bytes);
            }
        }
    });
    return out;
}

llama_safetensors_quant_role split_role(const std::string & name, std::string & base) {
    static const struct { const char * suffix; llama_safetensors_quant_role role; } roles[] = {
        { ".expert_map",  llama_safetensors_quant_role::WEIGHT },
        { ".input_scale", llama_safetensors_quant_role::INPUT_SCALE },
        { ".scale",       llama_safetensors_quant_role::WEIGHT_SCALE },
        { ".weight",      llama_safetensors_quant_role::WEIGHT },
    };
    for (const auto & r : roles) {
        if (ends_with(name, r.suffix)) {
            base = name.substr(0, name.size() - std::strlen(r.suffix));
            return r.role;
        }
    }
    base = name;
    return llama_safetensors_quant_role::WEIGHT;
}

target_spec map_projection(
        const llama_safetensors_registry & registry,
        const llama_safetensors_quant_adapters & quant,
        const std::string & module,
        llama_safetensors_quant_role role) {
    // 1. Standard quant_adapters binding (EXL3 trellis/suh/svh, etc.)
    if (auto binding = quant.bind(module, role)) {
        target_spec spec;
        spec.kind   = target_kind::PROJECTION;
        spec.source = binding->primary;
        spec.quant  = std::move(binding);
        return spec;
    }

    // 2. Block-wise FP8 (F8_E4M3 .weight + F32 .weight_scale_inv) co-existing inside an EXL3 repo
    const auto * w = registry.find(module + ".weight");
    const auto * s = registry.find(module + ".weight_scale_inv");
    if (w != nullptr && s != nullptr && w->dtype == llama_safetensors_dtype::F8_E4M3 && w->shape.size() == 2) {
        const bool aligned128 = (w->shape[0] % 128 == 0) && (w->shape[1] % 128 == 0) &&
            s->shape.size() == 2 && s->shape[0] == w->shape[0] / 128 && s->shape[1] == w->shape[1] / 128;
        if (!aligned128) {
            if (role != llama_safetensors_quant_role::WEIGHT) {
                return {};
            }
            target_spec spec;
            spec.kind   = target_kind::FP8_BLOCK_DEQUANT_BF16;
            spec.source = module + ".weight";
            spec.aux    = module + ".weight_scale_inv";
            return spec;
        }
        target_spec spec;
        if (role == llama_safetensors_quant_role::WEIGHT) {
            spec.kind   = target_kind::FP8_BLOCK_WEIGHT;
            spec.source = module + ".weight";
        } else if (role == llama_safetensors_quant_role::WEIGHT_SCALE) {
            spec.kind   = target_kind::FP8_BLOCK_SCALE;
            spec.source = module + ".weight_scale_inv";
        } else {
            // 128x128 block-FP8 does not use a dynamic activation input_scale marker (src[3] == nullptr).
            return {};
        }
        return spec;
    }

    // 3. Plain unquantized weight
    if (role == llama_safetensors_quant_role::WEIGHT && w != nullptr) {
        target_spec spec;
        spec.kind   = target_kind::PLAIN;
        spec.source = module + ".weight";
        return spec;
    }
    return {};
}

std::string expert_module(const target_spec & spec, uint32_t expert) {
    return spec.source + "mlp.experts." + std::to_string(expert) + "." + spec.expert_projection;
}

target_spec map_target(
        const llama_safetensors_registry & registry,
        const llama_safetensors_quant_adapters & quant,
        const std::string & model_prefix,
        uint32_t n_layer,
        bool is_loop,
        uint32_t loop_start,
        uint32_t loop_end,
        const std::vector<bool> & is_swa,
        const std::string & target) {
    const std::string pfx = model_prefix + ".";

    if (target == "token_embd.weight") {
        if (registry.find(pfx + "embed.trellis") != nullptr && registry.find(pfx + "embed.signs") != nullptr) {
            target_spec s;
            s.kind   = target_kind::EXL3_ROW_EMBED;
            s.source = pfx + "embed.trellis";
            s.aux    = pfx + "embed.signs";
            return s;
        }
        if (registry.find(pfx + "embed.trellis") != nullptr && registry.find(pfx + "embed.suh") != nullptr) {
            target_spec s;
            s.kind   = target_kind::EXL3_TILE_EMBED;
            s.source = pfx + "embed";
            return s;
        }
        target_spec s;
        s.kind   = target_kind::PLAIN;
        s.source = registry.find(pfx + "embed.weight") ? (pfx + "embed.weight") : (pfx + "embed_tokens.weight");
        return s;
    }
    if (target == "token_embd_norm.weight") {
        target_spec s; s.kind = target_kind::PLAIN; s.source = pfx + "embed_norm.weight"; s.force_f32 = true; return s;
    }
    if (target == "output_norm.weight") {
        target_spec s; s.kind = target_kind::PLAIN; s.source = pfx + "norm.weight"; s.force_f32 = true; return s;
    }
    if (target == "output_res_query.weight") {
        target_spec s; s.kind = target_kind::PLAIN; s.source = pfx + "attn_res.output_query"; s.force_f32 = true; return s;
    }
    if (target == "output.weight" || target == "output.scale" || target == "output.input_scale") {
        std::string base;
        const auto role = split_role(target, base);
        const std::string mod = (registry.find(pfx + "unembed.trellis") || registry.find(pfx + "unembed.weight"))
            ? (pfx + "unembed") : "lm_head";
        return map_projection(registry, quant, mod, role);
    }

    static const std::regex block_re(R"(^blk\.([0-9]+)\.(.+)$)");
    std::smatch match;
    if (!std::regex_match(target, match, block_re)) {
        return {};
    }
    const uint64_t parsed = std::stoull(match[1].str());
    if (parsed >= n_layer) {
        return {};
    }
    const uint32_t layer = static_cast<uint32_t>(parsed);
    std::string suffix = match[2].str();

    if (layer == 0 && suffix == "token_embd_norm.weight") {
        target_spec s; s.kind = target_kind::PLAIN; s.source = pfx + "embed_norm.weight"; s.force_f32 = true; return s;
    }

    int group = -1;
    static const std::regex grouped_re(R"(^(ffn_(?:gate|up|down)_exps)\.g([0-9]+)\.(weight|scale|input_scale|expert_map)$)");
    std::smatch group_match;
    if (std::regex_match(suffix, group_match, grouped_re)) {
        group  = std::stoi(group_match[2].str());
        suffix = group_match[1].str() + "." + group_match[3].str();
    }

    std::string base;
    const llama_safetensors_quant_role role = split_role(suffix, base);
    const std::string lp = pfx + "layers." + std::to_string(layer) + ".";

    // Quantized / plain linear projections
    static const struct { const char * base; const char * module; } projections[] = {
        { "attn_q",      "attn.wq_du"     },
        { "attn_k",      "attn.wk_dv"     },
        { "attn_v",      "attn.wv_dv"     },
        { "attn_output", "attn.wo_ud"     },
        { "attn_gate",   "attn.gate_attn" },
        { "attn_rel",    "attn.wr_du"     },
    };
    for (const auto & proj : projections) {
        if (base == proj.base) {
            return map_projection(registry, quant, lp + proj.module, role);
        }
    }

    // Packed 3D HF routed experts (mlp.experts.{w13_weight,w2_weight}: NVFP4, MXFP8, or plain float)
    if (base == "ffn_gate_up_exps" || base == "ffn_down_exps") {
        const bool is_w13 = (base == "ffn_gate_up_exps");
        const std::string wname = lp + "mlp.experts." + (is_w13 ? "w13_weight" : "w2_weight");
        const auto * wt = registry.find(wname);
        if (wt != nullptr && wt->shape.size() == 3) {
            const auto * sc  = registry.find(wname + "_scale");
            const auto * amx = registry.find(wname + "_amax");
            const auto * den = registry.find(wname + "_outer_scale_denominator");
            if (wt->dtype == llama_safetensors_dtype::U8 && sc != nullptr &&
                    sc->dtype == llama_safetensors_dtype::F8_E4M3 && amx != nullptr && den != nullptr) {
                if (role == llama_safetensors_quant_role::WEIGHT) {
                    target_spec s;
                    s.kind   = target_kind::PACKED_EXPERTS_NVFP4;
                    s.source = wname;
                    s.aux    = wname + "_scale";
                    s.w13    = is_w13;
                    return s;
                }
                if (role == llama_safetensors_quant_role::WEIGHT_SCALE) {
                    target_spec s;
                    s.kind   = target_kind::PACKED_EXPERTS_NVFP4_SCALE;
                    s.source = wname + "_amax";
                    s.aux    = wname + "_outer_scale_denominator";
                    return s;
                }
                return {};
            }
            if (wt->dtype == llama_safetensors_dtype::F8_E4M3 && sc != nullptr &&
                    (sc->dtype == llama_safetensors_dtype::U8 || sc->dtype == llama_safetensors_dtype::F8_E8M0) &&
                    amx == nullptr && den == nullptr) {
                if (role != llama_safetensors_quant_role::WEIGHT) {
                    return {};
                }
                target_spec s;
                s.kind   = target_kind::PACKED_EXPERTS_MXFP8_Q8_0;
                s.source = wname;
                s.aux    = wname + "_scale";
                s.w13    = is_w13;
                return s;
            }
            if (is_float_dtype(wt->dtype) && sc == nullptr && amx == nullptr && den == nullptr) {
                if (role != llama_safetensors_quant_role::WEIGHT) {
                    return {};
                }
                target_spec s;
                s.kind   = target_kind::PACKED_EXPERTS_PLAIN;
                s.source = wname;
                s.w13    = is_w13;
                return s;
            }
            throw std::runtime_error("unsupported Inkling2 3D packed expert tensor '" + wname + "'");
        }
    }

    // Split EXL3 routed experts (mlp.experts.{e}.{gate_proj,up_proj,down_proj})
    if (base == "ffn_gate_exps" || base == "ffn_up_exps" || base == "ffn_down_exps") {
        const std::string proj = base == "ffn_gate_exps" ? "gate_proj" :
                                 base == "ffn_up_exps"   ? "up_proj"   : "down_proj";
        if (registry.find(lp + "mlp.experts.0." + proj + ".trellis") == nullptr) {
            return {};
        }
        target_spec s;
        s.kind              = ends_with(suffix, ".expert_map") ? target_kind::EXPERT_MAP : target_kind::EXPERTS;
        s.group             = group;
        s.source            = lp;
        s.role              = role;
        s.expert_projection = proj;
        return s;
    }

    // Special Inkling 2 tensor transforms
    if (suffix == "attn_rel_bias.weight") {
        target_spec s; s.kind = target_kind::REL_BIAS_TRANSPOSE; s.source = lp + "attn.rel_logits_proj.proj"; return s;
    }
    if (suffix == "attn_k_conv.weight") {
        target_spec s;
        if (is_swa[layer]) {
            s.kind = target_kind::CONV_SQUEEZE; s.source = lp + "attn.k_sconv.weight";
        } else {
            s.kind = target_kind::CONV_STATIC;  s.source = lp + "attn.k_sconv.static_w";
        }
        return s;
    }
    if (suffix == "attn_v_conv.weight") {
        target_spec s;
        if (is_swa[layer]) {
            s.kind = target_kind::CONV_SQUEEZE; s.source = lp + "attn.v_sconv.weight";
        } else {
            s.kind = target_kind::CONV_STATIC;  s.source = lp + "attn.v_sconv.static_w";
        }
        return s;
    }
    if (suffix == "attn_post_conv.weight") {
        target_spec s; s.kind = target_kind::CONV_SQUEEZE; s.source = lp + "attn_sconv.weight"; return s;
    }
    if (suffix == "ffn_post_conv.weight") {
        target_spec s; s.kind = target_kind::CONV_SQUEEZE; s.source = lp + "mlp_sconv.weight"; return s;
    }
    if (suffix == "attn_res_query.weight" && layer > 0) {
        // attn_queries.{i} feeds block i + 1
        target_spec s;
        s.kind      = target_kind::PLAIN;
        s.source    = pfx + "attn_res.attn_queries." + std::to_string(layer - 1);
        s.force_f32 = true;
        return s;
    }
    if (suffix == "ffn_res_query.weight") {
        target_spec s;
        s.kind      = target_kind::PLAIN;
        s.source    = pfx + "attn_res.mlp_queries." + std::to_string(layer);
        s.force_f32 = true;
        return s;
    }

    // Loop tensors for looped core layers
    if (is_loop && layer >= loop_start && layer < loop_end) {
        if (suffix == "loop_msg_query.weight") {
            target_spec s;
            s.kind      = target_kind::LOOP_MSG_QUERY;
            s.source    = pfx + "middle_cycle_cross_pass_queries";
            s.aux       = pfx + "middle_cycle_cross_pass_kv_queries";
            s.layer_idx = layer - loop_start;
            return s;
        }
        static const struct { const char * suffix; const char * src; } loop_ctrls[] = {
            { "loop_q_ctrl_down.weight",     "controllers.attn.down_weight"   },
            { "loop_q_ctrl_gain.weight",     "controllers.attn.gain_weight"   },
            { "loop_q_ctrl_forget.weight",   "controllers.attn.forget_weight" },
            { "loop_k_ctrl_down.weight",     "controllers.k.down_weight"      },
            { "loop_k_ctrl_gain.weight",     "controllers.k.gain_weight"      },
            { "loop_k_ctrl_forget.weight",   "controllers.k.forget_weight"    },
            { "loop_v_ctrl_down.weight",     "controllers.v.down_weight"      },
            { "loop_v_ctrl_gain.weight",     "controllers.v.gain_weight"      },
            { "loop_v_ctrl_forget.weight",   "controllers.v.forget_weight"    },
            { "loop_ffn_ctrl_down.weight",   "controllers.mlp.down_weight"    },
            { "loop_ffn_ctrl_gain.weight",   "controllers.mlp.gain_weight"    },
            { "loop_ffn_ctrl_forget.weight", "controllers.mlp.forget_weight"  },
        };
        for (const auto & ctrl : loop_ctrls) {
            if (suffix == ctrl.suffix) {
                target_spec s;
                s.kind      = target_kind::PLAIN;
                s.source    = lp + ctrl.src;
                s.force_f32 = true;
                return s;
            }
        }
    }

    // Plain per-layer tensors
    static const struct { const char * suffix; const char * src; bool force_f32; } plains[] = {
        { "attn_norm.weight",        "attn_norm.weight",             true  },
        { "attn_q_inp_norm.weight",  "q_input_norm.weight",          true  },
        { "attn_k_inp_norm.weight",  "k_input_norm.weight",          true  },
        { "attn_v_inp_norm.weight",  "v_input_norm.weight",          true  },
        { "ffn_norm.weight",         "mlp_norm.weight",              true  },
        { "attn_sink_proj.weight",   "attn.attn_sink_proj.weight",   false },
        { "attn_q_clip.weight",      "attn.q_l2_clip.scale",         true  },
        { "attn_rel_clip.weight",    "attn.rel_l2_clip.scale",       true  },
        { "attn_k_conv_proj.weight", "attn.k_sconv.weight_proj",     false },
        { "attn_v_conv_proj.weight", "attn.v_sconv.weight_proj",     false },
        { "ffn_gate_inp.weight",     "mlp.gate.weight",              true  },
        { "exp_probs_b.bias",        "mlp.gate.bias",                true  },
    };
    for (const auto & plain : plains) {
        if (suffix == plain.suffix) {
            target_spec s;
            s.kind      = target_kind::PLAIN;
            s.source    = lp + plain.src;
            s.force_f32 = plain.force_f32;
            return s;
        }
    }

    return {};
}

} // namespace

llama_safetensors_inkling2_importer::llama_safetensors_inkling2_importer(
        const std::filesystem::path & model_dir,
        llama_safetensors_json config,
        llama_safetensors_io_mode io_mode) :
    model_dir_(model_dir), config_(std::move(config)), generation_(llama_safetensors_json::object()) {
    require_little_endian_host();
    if (!probe(config_)) {
        throw std::runtime_error("native Inkling2 importer received the wrong architecture");
    }
    const auto & text = text_config(config_);
    const std::string mtype = config_.value("model_type", std::string());
    is_loop_             = (mtype == "inkling2_loop" || mtype == "inkling2_loop_text" || text.contains("loop_config"));
    n_layer_             = require_u32_in_range(text, "num_hidden_layers", 1, LLAMA_MAX_LAYERS);
    n_expert_            = require_u32_in_range(text, "n_routed_experts",  1, LLAMA_MAX_EXPERTS);
    n_expert_used_       = require_u32_in_range(text, "num_experts_per_tok", 1, n_expert_);
    hidden_size_         = require_u32_in_range(text, "hidden_size",       1, 1u << 24);
    vocab_size_          = require_u32_in_range(text, "vocab_size",        1, 1u << 22);
    vocab_size_unpadded_ = require_u32_in_range(text, "unpadded_vocab_size", 1, vocab_size_);

    // Reject unsupported model config options (mirroring conversion/inkling2.py).
    if (text.value("n_shared_experts", 0) != 0) {
        throw std::runtime_error("native Inkling2 importer: shared experts are not supported");
    }
    if (text.value("q_bias", false) || text.value("o_bias", false)) {
        throw std::runtime_error("native Inkling2 importer: attention Q/O biases are not supported");
    }
    if (text.contains("scoring_func") && text.at("scoring_func").get<std::string>() != "sigmoid") {
        throw std::runtime_error("native Inkling2 importer: only sigmoid MoE scoring_func is supported");
    }
    if (text.contains("use_value_norm_no_gamma") && !text.at("use_value_norm_no_gamma").get<bool>()) {
        throw std::runtime_error("native Inkling2 importer: use_value_norm_no_gamma must be true");
    }
    if (text.contains("attn_res_normalize_values") && !text.at("attn_res_normalize_values").get<bool>()) {
        throw std::runtime_error("native Inkling2 importer: attn_res_normalize_values must be true");
    }

    // Mirror conversion/inkling2.py: prefer layer_types first, else local_layer_ids.
    // Canonical Inkling layer_types are "hybrid" (full attention) and "hybrid_sliding" (sliding window);
    // "full_attention"/"global_attention" and "sliding_attention"/"local_attention" are accepted as native aliases.
    is_swa_.assign(n_layer_, false);
    if (text.contains("layer_types") && !text.at("layer_types").is_null()) {
        const auto types = text.at("layer_types").get<std::vector<std::string>>();
        if (types.size() != n_layer_) {
            throw std::runtime_error("Inkling2 layer_types length mismatch");
        }
        for (uint32_t i = 0; i < n_layer_; ++i) {
            const auto & lt = types[i];
            if (lt == "hybrid_sliding" || lt == "sliding_attention" || lt == "local_attention") {
                is_swa_[i] = true;
            } else if (lt == "hybrid" || lt == "full_attention" || lt == "global_attention") {
                is_swa_[i] = false;
            } else {
                throw std::runtime_error("unsupported Inkling2 layer_type '" + lt + "'");
            }
        }
    } else if (text.contains("local_layer_ids") && !text.at("local_layer_ids").is_null()) {
        const auto & ids = text.at("local_layer_ids");
        if (!ids.is_array()) {
            throw std::runtime_error("Inkling2 local_layer_ids must be an array");
        }
        for (const auto & item : ids) {
            if (!item.is_number_integer()) {
                throw std::runtime_error("Inkling2 local_layer_ids entries must be integers");
            }
            const int64_t id = item.get<int64_t>();
            if (id < 0 || id >= static_cast<int64_t>(n_layer_)) {
                throw std::runtime_error("Inkling2 local_layer_ids entry out of range: " + std::to_string(id));
            }
            is_swa_[static_cast<size_t>(id)] = true;
        }
    } else {
        throw std::runtime_error("Inkling2 config missing both layer_types and local_layer_ids");
    }

    if (is_loop_) {
        const auto & loop = text.at("loop_config");
        const uint32_t block_size = require_u32_in_range(text, "n_layers_per_attn_res_block", 1, n_layer_);
        loop_start_ = require_u32_in_range(loop, "core_start", 1, n_layer_ - 1);
        loop_end_   = require_u32_in_range(loop, "core_end",   loop_start_ + 1, n_layer_);
        const bool is_varloop = loop.at("is_varloop").get<bool>();
        const uint32_t num_passes = require_u32_in_range(loop, "num_passes", is_varloop ? 1u : 2u, LLAMA_MAX_LAYERS);
        (void) require_u32_in_range(loop, "gate_rank", 1, 1u << 20);
        const size_t n_slot = static_cast<size_t>(n_layer_) + static_cast<size_t>(num_passes - 1) * (loop_end_ - loop_start_);
        if (loop_start_ % block_size != 0 || loop_end_ % block_size != 0 || n_slot > LLAMA_MAX_LAYERS) {
            throw std::runtime_error("Inkling2 invalid loop_config bounds or logical layer count");
        }
    }

    const auto generation_path = model_dir_ / "generation_config.json";
    if (std::filesystem::is_regular_file(generation_path)) {
        generation_ = llama_safetensors_read_json(generation_path);
    }
    tokenizer_ = llama_safetensors_read_tokenizer_json(model_dir_ / "tokenizer.json");
    const auto tokenizer_config_path = model_dir_ / "tokenizer_config.json";
    if (std::filesystem::is_regular_file(tokenizer_config_path)) {
        const auto tokenizer_config = llama_safetensors_read_json(tokenizer_config_path);
        if (tokenizer_config.contains("chat_template") && tokenizer_config.at("chat_template").is_string()) {
            chat_template_ = tokenizer_config.at("chat_template").get<std::string>();
        }
    }
    if (!chat_template_) {
        chat_template_ = llama_safetensors_read_optional_text(model_dir_ / "chat_template.jinja");
    }

    registry_ = llama_safetensors_registry::load(model_dir_, io_mode);

    if (registry_.find("model.llm.embed_norm.weight") != nullptr) {
        model_prefix_ = "model.llm";
    } else if (registry_.find("model.language_model.embed_norm.weight") != nullptr) {
        model_prefix_ = "model.language_model";
    } else {
        model_prefix_ = "model";
    }

    // Official Thinking Machines HF checkpoints declare {"quant_method": "modelopt", "quant_algo": "NVFP4"}
    // for their 3D packed experts (w13_weight/w2_weight), while dense .weight tensors stay BF16.
    // When hf_quant_config.json is present, index it authoritatively and require exactly one valid declaration
    // per consumed packed text expert tensor (ignoring unrelated/unused component groups).
    llama_safetensors_json quant_config = config_;
    const std::filesystem::path hf_quant_path = model_dir_ / "hf_quant_config.json";
    if (std::filesystem::is_regular_file(hf_quant_path)) {
        const auto hf_quant = llama_safetensors_read_json(hf_quant_path);
        if (!hf_quant.contains("model") || !hf_quant.at("model").is_object() ||
                !hf_quant.at("model").contains("parameter_groups") ||
                !hf_quant.at("model").at("parameter_groups").is_array()) {
            throw std::runtime_error("Inkling2: malformed hf_quant_config.json (missing model.parameter_groups)");
        }
        // Collect consumed packed non-float text expert names first so uniqueness checks ignore unrelated components.
        std::unordered_set<std::string> consumed_packed_experts;
        for (uint32_t il = 0; il < n_layer_; ++il) {
            const std::string lp = model_prefix_ + ".layers." + std::to_string(il) + ".mlp.experts.";
            for (const char * suffix : { "w13_weight", "w2_weight" }) {
                const std::string tn = lp + suffix;
                const auto * wt = registry_.find(tn);
                if (wt != nullptr && !is_float_dtype(wt->dtype)) {
                    consumed_packed_experts.insert(tn);
                }
            }
        }
        struct manifest_entry {
            std::string weight_transform;
            std::string scale_format;
        };
        std::unordered_map<std::string, manifest_entry> manifest;
        for (const auto & grp : hf_quant.at("model").at("parameter_groups")) {
            if (!grp.is_object() || !grp.contains("tensors") || !grp.at("tensors").is_array()) {
                continue;
            }
            const std::string wt_xform = grp.contains("weight_transform") && grp.at("weight_transform").is_string()
                ? grp.at("weight_transform").get<std::string>() : std::string();
            const std::string sc_fmt = grp.contains("weight_scale_format") && grp.at("weight_scale_format").is_string()
                ? grp.at("weight_scale_format").get<std::string>() : std::string();
            for (const auto & tn_val : grp.at("tensors")) {
                if (!tn_val.is_string()) continue;
                const std::string tn = tn_val.get<std::string>();
                if (consumed_packed_experts.find(tn) == consumed_packed_experts.end()) {
                    continue;
                }
                if (!manifest.emplace(tn, manifest_entry{ wt_xform, sc_fmt }).second) {
                    throw std::runtime_error("Inkling2: duplicate hf_quant_config.json entry for '" + tn + "'");
                }
            }
        }
        // Validate every consumed text layer packed expert against the manifest (unrelated components are ignored).
        for (const std::string & tn : consumed_packed_experts) {
            const auto * wt = registry_.find(tn);
            const auto it = manifest.find(tn);
            if (it == manifest.end()) {
                throw std::runtime_error("Inkling2: packed expert '" + tn + "' missing from hf_quant_config.json");
            }
            const auto & entry = it->second;
            if (entry.weight_transform != "nvfp4_nearest" && entry.weight_transform != "mxfp8_nearest") {
                throw std::runtime_error("Inkling2: unsupported hf_quant_config.json weight_transform '" + entry.weight_transform + "' for '" + tn + "'");
            }
            if (entry.weight_transform == "nvfp4_nearest") {
                if (entry.scale_format != "amax_denominator") {
                    throw std::runtime_error("Inkling2: expected NVFP4 weight_scale_format 'amax_denominator' for '" + tn + "'");
                }
                if (wt->dtype != llama_safetensors_dtype::U8 ||
                        registry_.find(tn + "_scale") == nullptr ||
                        registry_.find(tn + "_amax") == nullptr ||
                        registry_.find(tn + "_outer_scale_denominator") == nullptr) {
                    throw std::runtime_error("Inkling2: NVFP4 packed expert '" + tn + "' missing required companions or wrong dtype");
                }
            } else {
                if (wt->dtype != llama_safetensors_dtype::F8_E4M3 ||
                        registry_.find(tn + "_scale") == nullptr ||
                        registry_.find(tn + "_amax") != nullptr ||
                        registry_.find(tn + "_outer_scale_denominator") != nullptr) {
                    throw std::runtime_error("Inkling2: MXFP8 packed expert '" + tn + "' has invalid companions or dtype");
                }
            }
        }
    }
    if (registry_.find(model_prefix_ + ".layers.0.mlp.experts.w13_weight") != nullptr &&
            quant_config.contains("quantization_config") && quant_config.at("quantization_config").is_object()) {
        const auto & qc = quant_config.at("quantization_config");
        const std::string qm   = qc.value("quant_method", std::string());
        const std::string algo = qc.value("quant_algo", std::string());
        if (qm == "modelopt") {
            if (algo != "NVFP4" && algo != "MXFP8") {
                throw std::runtime_error("Inkling2: unsupported modelopt quant_algo '" + algo + "'");
            }
            quant_config.erase("quantization_config");
        }
    }
    quant_ = std::make_unique<llama_safetensors_quant_adapters>(quant_config, registry_);
}

bool llama_safetensors_inkling2_importer::probe(const llama_safetensors_json & config) {
    const std::string model_type = config.value("model_type", std::string());
    return model_type == "inkling2" || model_type == "inkling2_loop" ||
           model_type == "inkling2_text" || model_type == "inkling2_loop_text";
}

gguf_context * llama_safetensors_inkling2_importer::build_metadata() const {
    const auto & text = text_config(config_);
    llama_safetensors_metadata_sink sink;
    const std::string arch = is_loop_ ? "inkling2_loop" : "inkling2";

    sink.set_string("general.architecture", arch);
    sink.set_string("general.type", "model");
    sink.set_string("general.name", model_dir_.filename().empty() ? "Inkling2 Safetensors" : model_dir_.filename().string());
    uint32_t ftype = quant_->file_type();
    if (registry_.find(model_prefix_ + ".layers.0.mlp.experts.w13_weight_amax") != nullptr) {
        ftype = LLAMA_FTYPE_MOSTLY_NVFP4;
    }
    sink.set_u32("general.file_type", ftype);
    sink.set_u32("general.quantization_version", 2);
    llama_safetensors_emit_sampling_defaults(sink, generation_);

    const uint32_t ctx_len = text.contains("max_position_embeddings") ?
        text.at("max_position_embeddings").get<uint32_t>() : text.at("model_max_length").get<uint32_t>();
    const uint32_t n_ff = text.contains("moe_intermediate_size") ?
        text.at("moe_intermediate_size").get<uint32_t>() : text.at("intermediate_size").get<uint32_t>();
    const uint32_t n_conv = text.contains("conv_kernel_size") ?
        text.at("conv_kernel_size").get<uint32_t>() : text.at("sconv_kernel_size").get<uint32_t>();

    sink.set_u32(arch + ".block_count", n_layer_);
    sink.set_u32(arch + ".context_length", ctx_len);
    sink.set_u32(arch + ".embedding_length", hidden_size_);
    sink.set_u32(arch + ".feed_forward_length", n_ff);
    sink.set_u32(arch + ".expert_feed_forward_length", n_ff);
    sink.set_u32(arch + ".expert_count", n_expert_);
    sink.set_u32(arch + ".expert_used_count", n_expert_used_);
    sink.set_u32(arch + ".vocab_size", vocab_size_);
    sink.set_u32(arch + ".vocab_size_unpadded", vocab_size_unpadded_);

    const uint32_t n_head_full    = text.at("num_attention_heads").get<uint32_t>();
    const uint32_t n_head_swa     = text.value("swa_num_attention_heads", n_head_full);
    const uint32_t n_head_kv_full = text.at("num_key_value_heads").get<uint32_t>();
    const uint32_t n_head_kv_swa  = text.value("swa_num_key_value_heads", n_head_kv_full);
    std::vector<uint32_t> head_count(n_layer_);
    std::vector<uint32_t> head_count_kv(n_layer_);
    std::vector<bool>     swa_pattern(n_layer_);
    for (uint32_t i = 0; i < n_layer_; ++i) {
        head_count[i]    = is_swa_[i] ? n_head_swa    : n_head_full;
        head_count_kv[i] = is_swa_[i] ? n_head_kv_swa : n_head_kv_full;
        swa_pattern[i]   = is_swa_[i];
    }
    sink.set_u32_array(arch + ".attention.head_count", head_count.data(), head_count.size());
    sink.set_u32_array(arch + ".attention.head_count_kv", head_count_kv.data(), head_count_kv.size());
    const uint32_t head_dim     = text.at("head_dim").get<uint32_t>();
    const uint32_t swa_head_dim = text.value("swa_head_dim", head_dim);
    sink.set_u32(arch + ".attention.key_length", head_dim);
    sink.set_u32(arch + ".attention.value_length", head_dim);
    sink.set_u32(arch + ".attention.key_length_swa", swa_head_dim);
    sink.set_u32(arch + ".attention.value_length_swa", swa_head_dim);
    sink.set_f32(arch + ".attention.layer_norm_rms_epsilon", text.at("rms_norm_eps").get<float>());

    sink.set_u32(arch + ".rope.dimension_count", 0);
    sink.set_u32(arch + ".attention.sliding_window", text.at("sliding_window_size").get<uint32_t>());
    {
        // std::vector<bool> has no .data(); copy into a contiguous bool array for GGUF_TYPE_BOOL.
        std::unique_ptr<bool[]> pat(new bool[n_layer_]);
        for (uint32_t i = 0; i < n_layer_; ++i) pat[i] = swa_pattern[i];
        sink.set_bool_array(arch + ".attention.sliding_window_pattern", pat.get(), n_layer_);
    }

    sink.set_u32(arch + ".shortconv.l_cache", n_conv);
    sink.set_f32(arch + ".expert_weights_scale", text.at("route_scale").get<float>());
    sink.set_f32(arch + ".activation.situ_beta", text.at("mlp_gate_softcap").get<float>());
    sink.set_f32(arch + ".activation.situ_linear_beta", text.at("mlp_up_softcap").get<float>());
    sink.set_u32(arch + ".attn_res.block_size", text.at("n_layers_per_attn_res_block").get<uint32_t>());
    if (text.contains("final_logit_softcapping")) {
        sink.set_f32(arch + ".final_logit_softcapping", text.at("final_logit_softcapping").get<float>());
    }
    sink.set_u32(arch + ".attention.relative_length", text.at("d_rel").get<uint32_t>());
    sink.set_u32(arch + ".attention.relative_extent", text.at("rel_extent").get<uint32_t>());
    sink.set_f32(arch + ".attention.qk_clip", text.at("qk_l2_clip_threshold").get<float>());
    sink.set_f32(arch + ".attention.relative_clip", text.at("rel_l2_clip_threshold").get<float>());
    sink.set_u32(arch + ".attention.log_scale_floor", text.at("log_scaling_n_floor").get<uint32_t>());
    sink.set_f32(arch + ".attention.log_scale_alpha", text.at("log_scaling_alpha").get<float>());

    if (is_loop_) {
        const auto & loop = text.at("loop_config");
        sink.set_u32(arch + ".loop.start", loop.at("core_start").get<uint32_t>());
        sink.set_u32(arch + ".loop.end", loop.at("core_end").get<uint32_t>());
        sink.set_u32(arch + ".loop.count", loop.at("num_passes").get<uint32_t>());
        sink.set_u32(arch + ".loop.gate_rank", loop.at("gate_rank").get<uint32_t>());
        sink.set_bool(arch + ".loop.varying", loop.at("is_varloop").get<bool>());
    }

    const auto & eos_source = generation_.contains("eos_token_id") ? generation_.at("eos_token_id") :
                              config_.contains("eos_token_id")     ? config_.at("eos_token_id") :
                                                                     text.at("eos_token_id");
    const uint32_t eos = llama_safetensors_first_token_id(eos_source, "Inkling2 eos_token_id");

    llama_safetensors_emit_bpe_tokenizer(sink, tokenizer_, {
        "inkling2", vocab_size_unpadded_, eos, eos,
        std::string("<|endoftext|>"), true, {}, false,
    }, chat_template_);
    sink.set_u32("tokenizer.ggml.eot_token_id", eos);
    sink.set_bool("tokenizer.ggml.add_bos_token", false);
    sink.set_bool("tokenizer.ggml.add_eos_token", false);
    return sink.release();
}

const std::vector<std::vector<uint32_t>> & llama_safetensors_inkling2_importer::partitions(
        const std::string & prefix, const std::string & projection) const {
    const std::string key = prefix + projection;
    std::lock_guard<std::mutex> lock(partitions_mutex_);
    auto found = partitions_.find(key);
    if (found != partitions_.end()) {
        return found->second;
    }
    target_spec spec;
    spec.source = prefix;
    spec.expert_projection = projection;
    std::map<ggml_type, std::vector<uint32_t>> by_type;
    std::vector<int64_t> shape;
    for (uint32_t i = 0; i < n_expert_; ++i) {
        const auto binding = quant_->bind(expert_module(spec, i), llama_safetensors_quant_role::WEIGHT);
        if (!binding || !ggml_type_is_exl3(binding->target_type)) {
            throw std::runtime_error("expected EXL3 expert: " + expert_module(spec, i));
        }
        if (i == 0) shape = binding->target_shape;
        if (shape != binding->target_shape) {
            throw std::runtime_error("Inkling2 expert shapes differ: " + key);
        }
        by_type[binding->target_type].push_back(i);
    }
    std::vector<std::vector<uint32_t>> result;
    for (auto & item : by_type) {
        result.push_back(std::move(item.second));
    }
    return partitions_.emplace(key, std::move(result)).first->second;
}

const std::vector<uint32_t> & llama_safetensors_inkling2_importer::expert_ids(
        const std::string & prefix, const std::string & projection, int group) const {
    const auto & groups = partitions(prefix, projection);
    if (group >= 0) return groups.at(group);
    if (groups.size() != 1) {
        throw std::runtime_error("mixed Inkling2 expert bank requires precision groups: " + prefix + projection);
    }
    return groups.front();
}

std::vector<int64_t> llama_safetensors_inkling2_importer::expert_group_sizes(const std::string & target) const {
    const auto spec = map_target(registry_, *quant_, model_prefix_, n_layer_, is_loop_, loop_start_, loop_end_, is_swa_, target);
    if (spec.kind != target_kind::EXPERTS) return {};
    const auto & groups = partitions(spec.source, spec.expert_projection);
    if (groups.size() == 1) return {};
    std::vector<int64_t> sizes;
    for (const auto & g : groups) sizes.push_back(g.size());
    return sizes;
}

bool llama_safetensors_inkling2_importer::describe(
        const std::string & target,
        ggml_type & type,
        std::array<int64_t, GGML_MAX_DIMS> & ne) const {
    const target_spec spec = map_target(registry_, *quant_, model_prefix_, n_layer_, is_loop_, loop_start_, loop_end_, is_swa_, target);
    std::vector<int64_t> shape;
    switch (spec.kind) {
        case target_kind::NONE:
            return false;
        case target_kind::PROJECTION:
            return llama_safetensors_describe_tensor(registry_, { spec.source, spec.quant }, type, ne);
        case target_kind::EXPERTS: {
            const auto & ids = expert_ids(spec.source, spec.expert_projection, spec.group);
            const auto binding = quant_->bind(expert_module(spec, ids.front()), spec.role);
            if (!binding) return false;
            type  = binding->target_type;
            shape = binding->target_shape;
            if (shape.size() == 1 && shape[0] == 1) {
                shape = { static_cast<int64_t>(ids.size()) };
            } else {
                shape.push_back(static_cast<int64_t>(ids.size()));
            }
            break;
        }
        case target_kind::EXPERT_MAP:
            (void) expert_ids(spec.source, spec.expert_projection, spec.group);
            type  = GGML_TYPE_I32;
            shape = { 1, static_cast<int64_t>(n_expert_) };
            break;
        case target_kind::EXL3_ROW_EMBED: {
            const auto & tr = require_tensor(registry_, spec.source);
            const auto & sg = require_tensor(registry_, spec.aux);
            if (tr.shape.size() != 2 || sg.shape.size() != 2 || sg.shape[1] != 256) return false;
            const size_t n_embd = checked_mul_size(static_cast<size_t>(sg.shape[0]), static_cast<size_t>(sg.shape[1]), "row-embed describe");
            if (n_embd > static_cast<size_t>(std::numeric_limits<int64_t>::max()) ||
                tr.shape[0] > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
                return false;
            }
            type  = GGML_TYPE_BF16;
            shape = { static_cast<int64_t>(n_embd), static_cast<int64_t>(tr.shape[0]) };
            break;
        }
        case target_kind::EXL3_TILE_EMBED: {
            const std::string tr_name = spec.source + ".trellis";
            const auto & tr = require_tensor(registry_, tr_name);
            if (tr.shape.size() != 3) return false;
            const size_t n_embd  = checked_mul_size(static_cast<size_t>(tr.shape[1]), 16, "tile-embed describe n_embd");
            const size_t n_vocab = checked_mul_size(static_cast<size_t>(tr.shape[0]), 16, "tile-embed describe n_vocab");
            if (n_embd > static_cast<size_t>(std::numeric_limits<int64_t>::max()) ||
                n_vocab > static_cast<size_t>(std::numeric_limits<int64_t>::max())) {
                return false;
            }
            type  = GGML_TYPE_BF16;
            shape = { static_cast<int64_t>(n_embd), static_cast<int64_t>(n_vocab) };
            break;
        }
        case target_kind::FP8_BLOCK_WEIGHT: {
            const auto & w = require_tensor(registry_, spec.source);
            type  = GGML_TYPE_F8_E4M3;
            shape = reverse_shape(w);
            break;
        }
        case target_kind::FP8_BLOCK_SCALE: {
            const auto & s = require_tensor(registry_, spec.source);
            if (s.shape.size() != 2) return false;
            // Transposed to ggml {n_out/128, n_in/128} matching llama-safetensors-quant FP8_BLOCK_SCALE
            type  = GGML_TYPE_F32;
            shape = { static_cast<int64_t>(s.shape[0]), static_cast<int64_t>(s.shape[1]) };
            break;
        }
        case target_kind::FP8_BLOCK_DEQUANT_BF16: {
            const auto & w = require_tensor(registry_, spec.source);
            type  = GGML_TYPE_BF16;
            shape = reverse_shape(w);
            break;
        }
        case target_kind::CONV_SQUEEZE: {
            const auto & src = require_tensor(registry_, spec.source); // [C, 1, K] or [C, K]
            if (src.shape.size() == 3 && src.shape[1] == 1) {
                shape = { static_cast<int64_t>(src.shape[2]), static_cast<int64_t>(src.shape[0]) };
            } else if (src.shape.size() == 2) {
                shape = { static_cast<int64_t>(src.shape[1]), static_cast<int64_t>(src.shape[0]) };
            } else {
                return false;
            }
            type = GGML_TYPE_F32;
            break;
        }
        case target_kind::CONV_STATIC: {
            const auto & src = require_tensor(registry_, spec.source); // [K, C] -> ggml {K, C}
            if (src.shape.size() != 2) return false;
            type  = GGML_TYPE_F32;
            shape = { static_cast<int64_t>(src.shape[0]), static_cast<int64_t>(src.shape[1]) };
            break;
        }
        case target_kind::REL_BIAS_TRANSPOSE: {
            const auto & src = require_tensor(registry_, spec.source); // [d_rel, extent] -> ggml {d_rel, extent}
            if (src.shape.size() != 2) return false;
            type  = GGML_TYPE_F32;
            shape = { static_cast<int64_t>(src.shape[0]), static_cast<int64_t>(src.shape[1]) };
            break;
        }
        case target_kind::LOOP_MSG_QUERY: {
            const auto & q  = require_tensor(registry_, spec.source);
            const auto & kv = require_tensor(registry_, spec.aux);
            const uint64_t expected_rows = static_cast<uint64_t>(loop_end_ - loop_start_) * 2;
            if (!is_float_dtype(q.dtype) || !is_float_dtype(kv.dtype) ||
                q.shape.size() != 2 || kv.shape.size() != 2 ||
                q.shape[0] != expected_rows || kv.shape[0] != expected_rows ||
                q.shape[1] != hidden_size_ || kv.shape[1] != hidden_size_) {
                throw std::runtime_error("Inkling2 cross-pass query bank shape/dtype mismatch");
            }
            type  = GGML_TYPE_F32;
            shape = { static_cast<int64_t>(hidden_size_), 4 };
            break;
        }
        case target_kind::PACKED_EXPERTS_NVFP4: {
            const std::string amx_name = spec.source + "_amax";
            const std::string den_name = spec.source + "_outer_scale_denominator";
            const auto & w   = require_tensor(registry_, spec.source);
            const auto & sc  = require_tensor(registry_, spec.aux);
            const auto & amx = require_tensor(registry_, amx_name);
            const auto & den = require_tensor(registry_, den_name);
            if (w.shape.size() != 3 || w.dtype != llama_safetensors_dtype::U8) {
                throw std::runtime_error("invalid Inkling2 packed NVFP4 weight '" + w.name + "'");
            }
            const size_t E = static_cast<size_t>(w.shape[0]);
            const size_t R = static_cast<size_t>(w.shape[1]);
            const size_t cols = checked_mul_size(static_cast<size_t>(w.shape[2]), 2, "nvfp4 describe cols");
            if (E == 0 || R == 0 || cols == 0 || (cols % 64) != 0 || (spec.w13 && (R % 2) != 0) ||
                cols > static_cast<size_t>(std::numeric_limits<int64_t>::max()) ||
                w.shape[1] > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) ||
                w.shape[0] > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
                throw std::runtime_error("unsupported Inkling2 packed NVFP4 dimensions for '" + w.name + "'");
            }
            if (sc.dtype != llama_safetensors_dtype::F8_E4M3 || sc.shape.size() != 3 ||
                sc.shape[0] != E || sc.shape[1] != R || sc.shape[2] != cols / 16) {
                throw std::runtime_error("invalid Inkling2 packed NVFP4 block scale '" + sc.name + "'");
            }
            if (amx.dtype != llama_safetensors_dtype::F32 || amx.shape.size() != 1 || amx.shape[0] != E) {
                throw std::runtime_error("invalid Inkling2 packed NVFP4 amax companion '" + amx.name + "'");
            }
            if (den.dtype != llama_safetensors_dtype::F32 || den.shape.size() != 1 || den.shape[0] != 1) {
                throw std::runtime_error("invalid Inkling2 packed NVFP4 outer_scale_denominator '" + den.name + "'");
            }
            type  = GGML_TYPE_NVFP4;
            shape = { static_cast<int64_t>(cols), static_cast<int64_t>(w.shape[1]), static_cast<int64_t>(w.shape[0]) };
            break;
        }
        case target_kind::PACKED_EXPERTS_NVFP4_SCALE: {
            const auto & amx = require_tensor(registry_, spec.source);
            const auto & den = require_tensor(registry_, spec.aux);
            if (amx.dtype != llama_safetensors_dtype::F32 || amx.shape.size() != 1 ||
                amx.shape[0] == 0 || amx.shape[0] > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
                throw std::runtime_error("invalid Inkling2 packed NVFP4 amax tensor '" + amx.name + "'");
            }
            if (den.dtype != llama_safetensors_dtype::F32 || den.shape.size() != 1 || den.shape[0] != 1) {
                throw std::runtime_error("invalid Inkling2 packed NVFP4 outer_scale_denominator '" + den.name + "'");
            }
            type  = GGML_TYPE_F32;
            shape = { static_cast<int64_t>(amx.shape[0]) };
            break;
        }
        case target_kind::PACKED_EXPERTS_MXFP8_Q8_0: {
            const auto & w = require_tensor(registry_, spec.source);
            if (w.shape.size() != 3 || w.shape[2] % 32 != 0) return false;
            type  = GGML_TYPE_Q8_0;
            shape = reverse_shape(w);
            break;
        }
        case target_kind::PACKED_EXPERTS_PLAIN: {
            const auto & w = require_tensor(registry_, spec.source);
            if (w.shape.size() != 3) return false;
            type  = plain_type(w, false);
            shape = reverse_shape(w);
            break;
        }
        case target_kind::PLAIN: {
            const auto * src = registry_.find(spec.source);
            if (src == nullptr) return false;
            type  = plain_type(*src, spec.force_f32);
            shape = reverse_shape(*src);
            break;
        }
    }
    if (shape.empty() || shape.size() > GGML_MAX_DIMS) return false;
    ne.fill(1);
    std::copy(shape.begin(), shape.end(), ne.begin());
    return true;
}

size_t llama_safetensors_inkling2_importer::tensor_capacity_hint() const {
    return std::max<size_t>(1024, registry_.tensors().size() / 8);
}

void llama_safetensors_inkling2_importer::bind(const std::string & target) const {
    const target_spec spec = map_target(registry_, *quant_, model_prefix_, n_layer_, is_loop_, loop_start_, loop_end_, is_swa_, target);
    if (spec.kind == target_kind::EXPERTS) {
        for (uint32_t expert : expert_ids(spec.source, spec.expert_projection, spec.group)) {
            const auto binding = quant_->bind(expert_module(spec, expert), spec.role);
            if (!binding) {
                throw std::runtime_error("missing Inkling2 routed expert binding '" + expert_module(spec, expert) + "'");
            }
            quant_->consume(*binding);
        }
    } else if (spec.quant) {
        quant_->consume(*spec.quant);
    }
}

bool llama_safetensors_inkling2_importer::load(
        const std::string & target, ggml_tensor * destination, bool check_tensor) const {
    const target_spec spec = map_target(registry_, *quant_, model_prefix_, n_layer_, is_loop_, loop_start_, loop_end_, is_swa_, target);
    if (spec.kind == target_kind::PLAIN || spec.kind == target_kind::PROJECTION || spec.kind == target_kind::FP8_BLOCK_WEIGHT) {
        return llama_safetensors_load_tensor_direct(registry_, { spec.source, spec.quant }, destination, check_tensor);
    }
    if (spec.kind == target_kind::EXPERTS && !check_tensor) {
        size_t offset = 0;
        stream(target, [&](const void * data, size_t size) {
            if (size > ggml_nbytes(destination) - offset) {
                throw std::runtime_error("Inkling2 expert upload exceeds destination");
            }
            ggml_backend_tensor_set(destination, data, offset, size);
            offset += size;
        });
        if (offset != ggml_nbytes(destination)) {
            throw std::runtime_error("incomplete Inkling2 expert upload");
        }
        return true;
    }
    return false;
}

bool llama_safetensors_inkling2_importer::can_stream(const std::string & target) const {
    const auto spec = map_target(registry_, *quant_, model_prefix_, n_layer_, is_loop_, loop_start_, loop_end_, is_swa_, target);
    if (spec.quant) return quant_->can_stream(*spec.quant);
    if (spec.kind != target_kind::EXPERTS) return false;
    for (auto id : expert_ids(spec.source, spec.expert_projection, spec.group)) {
        const auto binding = quant_->bind(expert_module(spec, id), spec.role);
        if (!binding || !quant_->can_stream(*binding)) return false;
    }
    return true;
}

void llama_safetensors_inkling2_importer::stream(
        const std::string & target, const std::function<void(const void *, size_t)> & write) const {
    const auto spec = map_target(registry_, *quant_, model_prefix_, n_layer_, is_loop_, loop_start_, loop_end_, is_swa_, target);
    if (spec.quant) {
        quant_->stream(*spec.quant, write);
    } else if (spec.kind == target_kind::EXPERTS) {
        for (auto id : expert_ids(spec.source, spec.expert_projection, spec.group)) {
            const auto binding = quant_->bind(expert_module(spec, id), spec.role);
            if (!binding) throw std::runtime_error("missing Inkling2 expert: " + expert_module(spec, id));
            if (quant_->can_stream(*binding)) {
                quant_->stream(*binding, write);
            } else {
                const auto bytes = quant_->finalize(*binding, quant_->read(*binding));
                write(bytes.data(), bytes.size());
            }
        }
    } else {
        throw std::runtime_error("unsupported Inkling2 streaming tensor: " + target);
    }
}

std::vector<uint8_t> llama_safetensors_inkling2_importer::materialize(
        const std::string & target, ggml_type target_type, size_t target_size) const {
    try {
        const target_spec spec = map_target(registry_, *quant_, model_prefix_, n_layer_, is_loop_, loop_start_, loop_end_, is_swa_, target);
        std::vector<uint8_t> result;
        switch (spec.kind) {
            case target_kind::NONE:
                throw std::runtime_error("unmapped Inkling2 target");
            case target_kind::PROJECTION:
            case target_kind::PLAIN:
            case target_kind::FP8_BLOCK_WEIGHT:
                return llama_safetensors_materialize_tensor(registry_, *quant_, { spec.source, spec.quant },
                                                            target_type, target_size);
            case target_kind::EXPERTS:
                result.reserve(target_size);
                stream(target, [&](const void * data, size_t size) {
                    const auto * bytes = static_cast<const uint8_t *>(data);
                    result.insert(result.end(), bytes, bytes + size);
                });
                break;
            case target_kind::EXPERT_MAP: {
                std::vector<int32_t> map(n_expert_, -1);
                const auto & ids = expert_ids(spec.source, spec.expert_projection, spec.group);
                for (size_t i = 0; i < ids.size(); ++i) map[ids[i]] = static_cast<int32_t>(i);
                result.resize(map.size() * sizeof(int32_t));
                std::memcpy(result.data(), map.data(), result.size());
                break;
            }
            case target_kind::EXL3_ROW_EMBED: {
                const auto & tr = require_tensor(registry_, spec.source);
                const auto & sg = require_tensor(registry_, spec.aux);
                result = decode_exl3_row_embed_bf16(registry_, tr, sg, target_size);
                break;
            }
            case target_kind::EXL3_TILE_EMBED: {
                result = decode_exl3_tile_embed_bf16(registry_, spec.source, target_size);
                break;
            }
            case target_kind::FP8_BLOCK_SCALE: {
                // Source is [br, bc] row-major F32/BF16 -> ggml {br, bc} requires transposing to [bc, br] row-major
                const auto & s = require_tensor(registry_, spec.source);
                const size_t br = static_cast<size_t>(s.shape[0]);
                const size_t bc = static_cast<size_t>(s.shape[1]);
                const std::vector<float> src = read_as_f32(registry_, s);
                std::vector<float> dst(br * bc);
                for (size_t r = 0; r < br; ++r) {
                    for (size_t c = 0; c < bc; ++c) {
                        dst[c * br + r] = src[r * bc + c];
                    }
                }
                result.resize(dst.size() * sizeof(float));
                std::memcpy(result.data(), dst.data(), result.size());
                break;
            }
            case target_kind::FP8_BLOCK_DEQUANT_BF16: {
                const auto & w = require_tensor(registry_, spec.source);
                const auto & s = require_tensor(registry_, spec.aux);
                result = decode_fp8_block_bf16(registry_, w, s, target_size);
                break;
            }
            case target_kind::CONV_SQUEEZE: {
                // [C, 1, K] row-major has identical element order to [C, K] = ggml {K, C}
                const auto & src_t = require_tensor(registry_, spec.source);
                const std::vector<float> vals = read_as_f32(registry_, src_t);
                result.resize(vals.size() * sizeof(float));
                std::memcpy(result.data(), vals.data(), result.size());
                break;
            }
            case target_kind::CONV_STATIC: {
                // [K, C] flipped on dim 0 + transposed -> [C, K] = ggml {K, C}
                const auto & src_t = require_tensor(registry_, spec.source);
                const size_t K = static_cast<size_t>(src_t.shape[0]);
                const size_t C = static_cast<size_t>(src_t.shape[1]);
                const std::vector<float> src = read_as_f32(registry_, src_t);
                std::vector<float> dst(C * K);
                for (size_t c = 0; c < C; ++c) {
                    for (size_t k = 0; k < K; ++k) {
                        dst[c * K + k] = src[(K - 1 - k) * C + c];
                    }
                }
                result.resize(dst.size() * sizeof(float));
                std::memcpy(result.data(), dst.data(), result.size());
                break;
            }
            case target_kind::REL_BIAS_TRANSPOSE: {
                // [d_rel, extent] transposed -> [extent, d_rel] = ggml {d_rel, extent}
                const auto & src_t = require_tensor(registry_, spec.source);
                const size_t R = static_cast<size_t>(src_t.shape[0]);
                const size_t E = static_cast<size_t>(src_t.shape[1]);
                const std::vector<float> src = read_as_f32(registry_, src_t);
                std::vector<float> dst(E * R);
                for (size_t e = 0; e < E; ++e) {
                    for (size_t r = 0; r < R; ++r) {
                        dst[e * R + r] = src[r * E + e];
                    }
                }
                result.resize(dst.size() * sizeof(float));
                std::memcpy(result.data(), dst.data(), result.size());
                break;
            }
            case target_kind::LOOP_MSG_QUERY: {
                // stack [q[2k], kv[2k], kv[2k+1], q[2k+1]] -> [4, n_embd] = ggml {n_embd, 4}
                const auto & q_t  = require_tensor(registry_, spec.source);
                const auto & kv_t = require_tensor(registry_, spec.aux);
                const uint64_t expected_rows = static_cast<uint64_t>(loop_end_ - loop_start_) * 2;
                if (!is_float_dtype(q_t.dtype) || !is_float_dtype(kv_t.dtype) ||
                    q_t.shape.size() != 2 || kv_t.shape.size() != 2 ||
                    q_t.shape[0] != expected_rows || kv_t.shape[0] != expected_rows ||
                    q_t.shape[1] != hidden_size_ || kv_t.shape[1] != hidden_size_ ||
                    spec.layer_idx >= (loop_end_ - loop_start_)) {
                    throw std::runtime_error("Inkling2 cross-pass query bank contract violation");
                }
                const size_t n_embd = hidden_size_;
                const std::vector<float> q  = read_as_f32(registry_, q_t);
                const std::vector<float> kv = read_as_f32(registry_, kv_t);
                const size_t k = spec.layer_idx;
                const size_t dst_elems = checked_mul_size(4, n_embd, "loop_msg_query elems");
                std::vector<float> dst(dst_elems);
                std::memcpy(dst.data() + 0 * n_embd, q.data()  + (2 * k)     * n_embd, n_embd * sizeof(float));
                std::memcpy(dst.data() + 1 * n_embd, kv.data() + (2 * k)     * n_embd, n_embd * sizeof(float));
                std::memcpy(dst.data() + 2 * n_embd, kv.data() + (2 * k + 1) * n_embd, n_embd * sizeof(float));
                std::memcpy(dst.data() + 3 * n_embd, q.data()  + (2 * k + 1) * n_embd, n_embd * sizeof(float));
                result.resize(checked_mul_size(dst_elems, sizeof(float), "loop_msg_query bytes"));
                std::memcpy(result.data(), dst.data(), result.size());
                break;
            }
            case target_kind::PACKED_EXPERTS_NVFP4: {
                const auto & w = require_tensor(registry_, spec.source);
                const auto & s = require_tensor(registry_, spec.aux);
                result = repack_packed_experts_nvfp4(registry_, w, s, spec.w13, target_size);
                break;
            }
            case target_kind::PACKED_EXPERTS_NVFP4_SCALE: {
                const auto & amx_t = require_tensor(registry_, spec.source);
                const auto & den_t = require_tensor(registry_, spec.aux);
                if (amx_t.dtype != llama_safetensors_dtype::F32 || amx_t.shape.size() != 1 ||
                    den_t.dtype != llama_safetensors_dtype::F32 || den_t.shape.size() != 1 || den_t.shape[0] != 1) {
                    throw std::runtime_error("invalid Inkling2 NVFP4 outer scale tensors");
                }
                const std::vector<float> amx = read_as_f32(registry_, amx_t);
                const std::vector<float> den = read_as_f32(registry_, den_t);
                const float d = den[0];
                if (!std::isfinite(d) || d <= 0.0f) {
                    throw std::runtime_error("Inkling2 NVFP4 outer_scale_denominator must be finite and positive");
                }
                std::vector<float> out(amx.size());
                for (size_t e = 0; e < amx.size(); ++e) {
                    if (!std::isfinite(amx[e]) || amx[e] < 0.0f) {
                        throw std::runtime_error("Inkling2 NVFP4 amax must be finite and nonnegative");
                    }
                    out[e] = amx[e] / d;
                    if (!std::isfinite(out[e])) {
                        throw std::runtime_error("Inkling2 NVFP4 non-finite outer scale");
                    }
                }
                result.resize(out.size() * sizeof(float));
                std::memcpy(result.data(), out.data(), result.size());
                break;
            }
            case target_kind::PACKED_EXPERTS_MXFP8_Q8_0: {
                const auto & w = require_tensor(registry_, spec.source);
                const auto & s = require_tensor(registry_, spec.aux);
                result = convert_packed_experts_mxfp8_q8_0(registry_, w, s, spec.w13, target_size);
                break;
            }
            case target_kind::PACKED_EXPERTS_PLAIN: {
                const auto & w = require_tensor(registry_, spec.source);
                result = deinterleave_packed_experts_plain(registry_, w, spec.w13, target_size);
                break;
            }
        }
        if (result.size() != target_size) {
            throw std::runtime_error("produced " + std::to_string(result.size()) + " bytes, expected " + std::to_string(target_size));
        }
        return result;
    } catch (const std::exception & error) {
        throw std::runtime_error("failed to materialize Inkling2 tensor '" + target + "': " + error.what());
    }
}

void llama_safetensors_inkling2_importer::validate_complete() const {
    quant_->validate_complete();
}

namespace {

enum class dspark_kind {
    NONE,
    DIRECT,          // 2D BF16 matrix directly from mtp.safetensors
    F32_1D,          // 1D BF16/F16/F32 norm/bias/embed -> F32
    FUSE_SOFTMAX,    // fuse_weight [n_rows, n_taps] -> row-wise softmax F32
    RNN_PROJ_STATE,  // markov_head.rnn_proj.weight[:, :2*rank] -> BF16 [2*rank, 3*rank]
    RNN_PROJ_CTX,    // markov_head.rnn_proj.weight[:, 2*rank:] -> BF16 [2*hidden, 3*rank]
};

struct dspark_spec {
    dspark_kind kind = dspark_kind::NONE;
    std::string source;
};

dspark_spec map_inkling2_dspark_target(uint32_t n_layer, const std::string & target) {
    if (target == "dspark.fuse_weight")              return { dspark_kind::FUSE_SOFTMAX,   "fuse_weight" };
    if (target == "dspark.mask_embed")               return { dspark_kind::F32_1D,         "mask_embed" };
    if (target == "output_norm.weight")              return { dspark_kind::F32_1D,         "norm.weight" };
    if (target == "dspark.markov_dflare_norm.weight") return { dspark_kind::F32_1D,        "markov_head.dflare_norm.weight" };
    if (target == "markov_w1.weight")                return { dspark_kind::DIRECT,         "markov_head.markov_w1.weight" };
    if (target == "dspark.rnn_proj_state.weight")    return { dspark_kind::RNN_PROJ_STATE, "markov_head.rnn_proj.weight" };
    if (target == "dspark.rnn_proj_ctx.weight")      return { dspark_kind::RNN_PROJ_CTX,   "markov_head.rnn_proj.weight" };
    if (target == "dspark.rnn_proj.bias")            return { dspark_kind::F32_1D,         "markov_head.rnn_proj.bias" };
    if (target == "dspark.hidden_out.weight")        return { dspark_kind::DIRECT,         "markov_head.hidden_out.weight" };
    if (target == "dspark.hidden_out.bias")          return { dspark_kind::F32_1D,         "markov_head.hidden_out.bias" };

    if (target.rfind("blk.", 0) == 0) {
        const size_t dot = target.find('.', 4);
        if (dot == std::string::npos) return {};
        const uint32_t il = static_cast<uint32_t>(std::stoul(target.substr(4, dot - 4)));
        if (il >= n_layer) return {};
        const std::string suffix = target.substr(dot + 1);
        const std::string p = "layers." + std::to_string(il) + ".";

        if (suffix == "attn_norm.weight")       return { dspark_kind::F32_1D, p + "input_layernorm.weight" };
        if (suffix == "ffn_norm.weight")        return { dspark_kind::F32_1D, p + "post_attention_layernorm.weight" };
        if (suffix == "dflare_norm.weight")     return { dspark_kind::F32_1D, p + "dflare_norm.weight" };
        if (suffix == "attn_q_norm.weight")     return { dspark_kind::F32_1D, p + "self_attn.q_norm.weight" };
        if (suffix == "attn_k_norm.weight")     return { dspark_kind::F32_1D, p + "self_attn.k_norm.weight" };
        if (suffix == "attn_k_norm_ctx.weight") return { dspark_kind::F32_1D, p + "self_attn.k_norm_ctx.weight" };

        if (suffix == "attn_q.weight")          return { dspark_kind::DIRECT, p + "self_attn.q_proj.weight" };
        if (suffix == "attn_k.weight")          return { dspark_kind::DIRECT, p + "self_attn.k_proj.weight" };
        if (suffix == "attn_v.weight")          return { dspark_kind::DIRECT, p + "self_attn.v_proj.weight" };
        if (suffix == "attn_output.weight")     return { dspark_kind::DIRECT, p + "self_attn.o_proj.weight" };
        if (suffix == "attn_k_ctx.weight")      return { dspark_kind::DIRECT, p + "self_attn.k_proj_ctx.weight" };
        if (suffix == "attn_v_ctx.weight")      return { dspark_kind::DIRECT, p + "self_attn.v_proj_ctx.weight" };
        if (suffix == "ffn_gate.weight")        return { dspark_kind::DIRECT, p + "mlp.gate_proj.weight" };
        if (suffix == "ffn_up.weight")          return { dspark_kind::DIRECT, p + "mlp.up_proj.weight" };
        if (suffix == "ffn_down.weight")        return { dspark_kind::DIRECT, p + "mlp.down_proj.weight" };
    }
    return {};
}

} // namespace

bool llama_safetensors_inkling2_dspark_importer::probe(const llama_safetensors_json & config) {
    if (!llama_safetensors_inkling2_importer::probe(config)) {
        return false;
    }
    if (!config.contains("mtp_config") || !config.at("mtp_config").is_object()) {
        return false;
    }
    const auto & mtp = config.at("mtp_config");
    return mtp.value("markov_head_type", std::string()) == "rnn_hidden";
}

llama_safetensors_inkling2_dspark_importer::llama_safetensors_inkling2_dspark_importer(
        const std::filesystem::path & mtp_path,
        llama_safetensors_json config,
        llama_safetensors_io_mode io_mode) :
    mtp_path_(mtp_path),
    config_(std::move(config)),
    mtp_config_(config_.at("mtp_config")),
    registry_(llama_safetensors_registry::load(mtp_path_, io_mode)) {
    n_layer_       = mtp_config_.at("num_hidden_layers").get<uint32_t>();
    hidden_size_   = mtp_config_.at("hidden_size").get<uint32_t>();
    markov_rank_   = mtp_config_.at("markov_rank").get<uint32_t>();
    block_size_    = mtp_config_.at("block_size").get<uint32_t>();
    target_layers_ = mtp_config_.at("target_layer_ids").get<std::vector<uint32_t>>();
    const std::string w1_name = "markov_head.markov_w1.weight";
    const auto & w1 = require_tensor(registry_, w1_name);
    vocab_size_ = static_cast<uint32_t>(w1.shape.at(0));
}

gguf_context * llama_safetensors_inkling2_dspark_importer::build_metadata() const {
    llama_safetensors_metadata_sink sink;
    const std::string arch = "dflash";
    const std::string prefix = arch + ".";

    sink.set_string("general.architecture", arch);
    sink.set_string("general.type", "model");
    sink.set_string("general.name", mtp_path_.parent_path().filename().string() + "-DSpark");
    sink.set_u32("general.file_type", LLAMA_FTYPE_MOSTLY_BF16);
    sink.set_u32("general.quantization_version", 2);

    sink.set_u32(prefix + "block_count", n_layer_);
    sink.set_u32(prefix + "context_length", mtp_config_.at("max_position_embeddings").get<uint32_t>());
    sink.set_u32(prefix + "embedding_length", hidden_size_);
    sink.set_u32(prefix + "feed_forward_length", mtp_config_.at("intermediate_size").get<uint32_t>());
    sink.set_u32(prefix + "attention.head_count", mtp_config_.at("num_attention_heads").get<uint32_t>());
    sink.set_u32(prefix + "attention.head_count_kv", mtp_config_.at("num_key_value_heads").get<uint32_t>());
    const uint32_t head_dim = mtp_config_.at("head_dim").get<uint32_t>();
    sink.set_u32(prefix + "attention.key_length", head_dim);
    sink.set_u32(prefix + "attention.value_length", head_dim);
    sink.set_f32(prefix + "rope.freq_base", mtp_config_.at("rope_theta").get<float>());
    sink.set_f32(prefix + "attention.layer_norm_rms_epsilon", mtp_config_.at("rms_norm_eps").get<float>());
    sink.set_bool(prefix + "attention.causal", false);

    sink.set_string("tokenizer.ggml.model", "none");
    sink.set_u32("tokenizer.ggml.mask_token_id", 0U);
    sink.set_u32(prefix + "vocab_size", vocab_size_);
    sink.set_u32(prefix + "block_size", block_size_);
    sink.set_u32_array(prefix + "target_layers", target_layers_.data(), target_layers_.size());
    sink.set_string(prefix + "sample_from_anchor", "false");
    sink.set_string(prefix + "has_confidence_head", "false");
    sink.set_u32("dspark.markov_rank", markov_rank_);
    sink.set_string("dspark.markov_head_type", "rnn_hidden");

    const auto & lm_cfg = config_.contains("text_config") ? config_.at("text_config") : config_;
    if (lm_cfg.contains("final_logit_softcapping") && !lm_cfg.at("final_logit_softcapping").is_null()) {
        sink.set_f32(prefix + "final_logit_softcapping", lm_cfg.at("final_logit_softcapping").get<float>());
    }

    const uint32_t swa_win = mtp_config_.value("sliding_window_size", 0U);
    const auto local_ids = mtp_config_.value("local_layer_ids", std::vector<uint32_t>{});
    if (swa_win > 0 && !local_ids.empty()) {
        // Keys a block sees: itself and the sliding window before it (matches vLLM window = swa + block).
        sink.set_u32(prefix + "attention.sliding_window", swa_win + block_size_);
        auto pattern = std::make_unique<bool[]>(n_layer_);
        for (uint32_t i = 0; i < n_layer_; ++i) {
            pattern[i] = std::find(local_ids.begin(), local_ids.end(), i) != local_ids.end();
        }
        gguf_context * metadata = sink.release();
        gguf_set_arr_data(metadata, (prefix + "attention.sliding_window_pattern").c_str(),
                GGUF_TYPE_BOOL, pattern.get(), n_layer_);
        return metadata;
    }
    return sink.release();
}

bool llama_safetensors_inkling2_dspark_importer::describe(
        const std::string & target,
        ggml_type & type,
        std::array<int64_t, GGML_MAX_DIMS> & ne) const {
    const dspark_spec spec = map_inkling2_dspark_target(n_layer_, target);
    if (spec.kind == dspark_kind::NONE) {
        return false;
    }
    const auto * t = registry_.find(spec.source);
    if (!t) {
        return false;
    }
    ne = { 1, 1, 1, 1 };
    switch (spec.kind) {
        case dspark_kind::DIRECT:
            return llama_safetensors_describe_tensor(registry_, { spec.source, std::nullopt }, type, ne);
        case dspark_kind::F32_1D:
            type = GGML_TYPE_F32;
            ne[0] = static_cast<int64_t>(t->shape.at(0));
            return true;
        case dspark_kind::FUSE_SOFTMAX:
            type = GGML_TYPE_F32;
            ne[0] = static_cast<int64_t>(t->shape.at(1)); // n_taps
            ne[1] = static_cast<int64_t>(t->shape.at(0)); // n_layers + 1
            return true;
        case dspark_kind::RNN_PROJ_STATE:
            type = GGML_TYPE_BF16;
            ne[0] = static_cast<int64_t>(2 * markov_rank_);
            ne[1] = static_cast<int64_t>(3 * markov_rank_);
            return true;
        case dspark_kind::RNN_PROJ_CTX:
            type = GGML_TYPE_BF16;
            ne[0] = static_cast<int64_t>(2 * hidden_size_);
            ne[1] = static_cast<int64_t>(3 * markov_rank_);
            return true;
        case dspark_kind::NONE:
            return false;
    }
    return false;
}

size_t llama_safetensors_inkling2_dspark_importer::tensor_capacity_hint() const {
    return 128;
}

void llama_safetensors_inkling2_dspark_importer::bind(const std::string & target) const {
    (void) target;
}

bool llama_safetensors_inkling2_dspark_importer::load(
        const std::string & target, ggml_tensor * destination, bool check_tensor) const {
    const dspark_spec spec = map_inkling2_dspark_target(n_layer_, target);
    if (spec.kind == dspark_kind::DIRECT) {
        return llama_safetensors_load_tensor_direct(registry_, { spec.source, std::nullopt }, destination, check_tensor);
    }
    return false;
}

std::vector<uint8_t> llama_safetensors_inkling2_dspark_importer::materialize(
        const std::string & target,
        ggml_type /* target_type */,
        size_t target_size) const {
    const dspark_spec spec = map_inkling2_dspark_target(n_layer_, target);
    const auto & src_t = require_tensor(registry_, spec.source);
    std::vector<uint8_t> result;
    switch (spec.kind) {
        case dspark_kind::DIRECT: {
            result = registry_.read(src_t);
            break;
        }
        case dspark_kind::F32_1D: {
            const std::vector<float> vals = read_as_f32(registry_, src_t);
            result.resize(vals.size() * sizeof(float));
            std::memcpy(result.data(), vals.data(), result.size());
            break;
        }
        case dspark_kind::FUSE_SOFTMAX: {
            const size_t n_rows = static_cast<size_t>(src_t.shape.at(0));
            const size_t n_taps = static_cast<size_t>(src_t.shape.at(1));
            const std::vector<float> raw = read_as_f32(registry_, src_t);
            std::vector<float> alpha(n_rows * n_taps);
            for (size_t r = 0; r < n_rows; ++r) {
                float mx = raw[r * n_taps];
                for (size_t k = 1; k < n_taps; ++k) {
                    mx = std::max(mx, raw[r * n_taps + k]);
                }
                double sum = 0.0;
                for (size_t k = 0; k < n_taps; ++k) {
                    const double e = std::exp(static_cast<double>(raw[r * n_taps + k] - mx));
                    alpha[r * n_taps + k] = static_cast<float>(e);
                    sum += e;
                }
                for (size_t k = 0; k < n_taps; ++k) {
                    alpha[r * n_taps + k] = static_cast<float>(alpha[r * n_taps + k] / sum);
                }
            }
            result.resize(alpha.size() * sizeof(float));
            std::memcpy(result.data(), alpha.data(), result.size());
            break;
        }
        case dspark_kind::RNN_PROJ_STATE:
        case dspark_kind::RNN_PROJ_CTX: {
            if (src_t.dtype != llama_safetensors_dtype::BF16 || src_t.shape.size() != 2) {
                throw std::runtime_error("expected BF16 2D markov_head.rnn_proj.weight");
            }
            const size_t n_rows = static_cast<size_t>(src_t.shape[0]);
            const size_t n_cols = static_cast<size_t>(src_t.shape[1]);
            const size_t col0   = spec.kind == dspark_kind::RNN_PROJ_STATE ? 0 : static_cast<size_t>(2 * markov_rank_);
            const size_t w_cols = spec.kind == dspark_kind::RNN_PROJ_STATE
                ? static_cast<size_t>(2 * markov_rank_)
                : static_cast<size_t>(2 * hidden_size_);
            if (col0 + w_cols > n_cols) {
                throw std::runtime_error("markov_head.rnn_proj.weight column slice out of bounds");
            }
            const std::vector<uint8_t> raw = registry_.read(src_t);
            result.resize(n_rows * w_cols * 2);
            for (size_t r = 0; r < n_rows; ++r) {
                std::memcpy(result.data() + r * w_cols * 2,
                            raw.data() + (r * n_cols + col0) * 2,
                            w_cols * 2);
            }
            break;
        }
        case dspark_kind::NONE:
            throw std::runtime_error("unsupported Inkling2 DSpark tensor '" + target + "'");
    }
    if (result.size() != target_size) {
        throw std::runtime_error("Inkling2 DSpark tensor '" + target + "' size mismatch");
    }
    return result;
}

void llama_safetensors_inkling2_dspark_importer::validate_complete() const {}
