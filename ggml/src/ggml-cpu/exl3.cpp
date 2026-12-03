#include "exl3.h"
#include "ggml-cpu-impl.h"
#include "../ggml-backend-moe-cache.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <new>

namespace {

constexpr int had_size = 128;
constexpr float had_scale = 0.088388347648f;
constexpr int cache_max_rows = 64;
constexpr int tile_rows = 4; // activation rows sharing one decoded tile

// Share input transforms across output tiles for decode/small batches without
// making large prefill workspaces grow with (tokens * selected experts * K).
int64_t shared_rows(const ggml_tensor * dst) {
    const int64_t rows = dst->op == GGML_OP_MUL_MAT_ID ? ggml_nelements(dst->src[2]) : dst->src[1]->ne[1]*dst->src[1]->ne[2];
    return rows <= cache_max_rows ? rows : 0;
}

struct cache_state {
    void * node;
    uint64_t hit_mask;
    int n_hits;
    bool retry;
    int32_t slots[cache_max_rows];
    int32_t rows[cache_max_rows];
    const float * acts[cache_max_rows];
    float * outputs[cache_max_rows];
};

int64_t cache_rows(const ggml_tensor * dst) {
    if (dst->op != GGML_OP_MUL_MAT_ID) return 0;
    const int64_t rows = ggml_nelements(dst->src[2]);
    return rows <= cache_max_rows ? rows : 0;
}

float half_round(float x) {
    return GGML_FP16_TO_FP32(GGML_FP32_TO_FP16(x));
}

float codebook_value(uint32_t state, int cb) {
    if (cb == 2) {
        const uint32_t x = state * 0x83dcd12du;
        const uint16_t sum = 0x6400 + (x & 255) + ((x >> 8) & 255) +
                             ((x >> 16) & 255) + (x >> 24);
        return half_round(std::fma(GGML_FP16_TO_FP32(sum),
            GGML_FP16_TO_FP32(ggml_fp16_t(0x1eee)), GGML_FP16_TO_FP32(ggml_fp16_t(0xc931))));
    }
    uint32_t x = cb == 1 ? state * 0xcbac1fedu : state * 89226354u + 64248484u;
    x = (x & 0x8fff8fffu) ^ 0x3b603b60u;
    return half_round(GGML_FP16_TO_FP32(ggml_fp16_t(x)) + GGML_FP16_TO_FP32(ggml_fp16_t(x >> 16)));
}

const float * codebook(int cb) {
    struct tables {
        float values[3][65536];
        tables() {
            for (int c = 0; c < 3; ++c)
                for (int i = 0; i < 65536; ++i) values[c][i] = codebook_value(i, c);
        }
    };
    static const tables lut;
    return lut.values[cb];
}

void had128(float * x) {
    for (int d = 1; d < had_size; d *= 2)
        for (int i = 0; i < had_size; i += 2*d)
            for (int j = 0; j < d; ++j) {
                const float a = x[i+j], b = x[i+j+d];
                x[i+j] = a+b;
                x[i+j+d] = a-b;
            }
}

// EXL3 advances MSB-first within little-endian words. Each weight uses the
// trailing 16-bit state of a circular 16x16 tile, including for bits=1.
template<int bits>
uint16_t window(const uint8_t * tile, int element) {
    const int pos = ((element+1)*bits + 256*bits - 16) % (256*bits);
    const int word = pos/32;
    uint32_t a, b;
    std::memcpy(&a, tile + 4*word, sizeof(a));
    std::memcpy(&b, tile + 4*((word+1) % (8*bits)), sizeof(b));
    return uint16_t(((uint64_t(a) << 32) | b) >> (48-pos%32));
}

// Position of (row r, column c) of a 16x16 tile in its bitstream.
constexpr int tile_element(int r, int c) {
    return ((c%8)*4+(r%8)/2)*8 + r%2 + (r/8)*2 + (c/8)*4;
}

// Window locations depend only on bit width and the 16x16 tile permutation:
// state = (word a >> ar | word a << al | word b >> br) & 0xffff.
template<int bits>
struct window_indices {
    int a[16][16], b[16][16], ar[16][16], al[16][16], br[16][16];
    // Double-shift form: state = low 16 bits of (word a : word low) >> shift.
    int low[16][16], shift[16][16];
    constexpr window_indices() : a{}, b{}, ar{}, al{}, br{}, low{}, shift{} {
        for (int r = 0; r < 16; ++r) for (int c = 0; c < 16; ++c) {
            const int pos = ((tile_element(r, c)+1)*bits + 256*bits - 16) % (256*bits);
            const int offset = pos%32;
            a[r][c] = pos/32;
            b[r][c] = (pos/32+1)%(8*bits);
            ar[r][c] = offset <= 16 ? 16-offset : 32;
            al[r][c] = offset > 16 ? offset-16 : 32;
            br[r][c] = offset > 16 ? 48-offset : 32;
            low[r][c] = offset > 16 ? b[r][c] : a[r][c];
            shift[r][c] = offset > 16 ? 48-offset : 16-offset;
        }
    }
};

#if defined(__AVX2__) && defined(__FMA__)
// Eight output columns at a time, retaining the scalar K accumulation order.
template<int bits>
void dot_tile(const uint8_t * tile, const float * x, const float * lut, float * sum) {
    static constexpr window_indices<bits> index;
    auto load = [](const int * p) { return _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p)); };
    for (int h = 0; h < 2; ++h) {
        __m256 acc = _mm256_loadu_ps(sum+8*h);
        for (int r = 0; r < 16; ++r) {
            const auto * words = reinterpret_cast<const int *>(tile);
            const __m256i a = _mm256_i32gather_epi32(words, load(index.a[r] + 8*h), 4);
            const __m256i b = _mm256_i32gather_epi32(words, load(index.b[r] + 8*h), 4);
            __m256i state = _mm256_or_si256(_mm256_srlv_epi32(a, load(index.ar[r] + 8*h)),
                                          _mm256_sllv_epi32(a, load(index.al[r] + 8*h)));
            state = _mm256_or_si256(state, _mm256_srlv_epi32(b, load(index.br[r] + 8*h)));
            state = _mm256_and_si256(state, _mm256_set1_epi32(65535));
            acc = _mm256_fmadd_ps(_mm256_i32gather_ps(lut, state, 4), _mm256_set1_ps(x[r]), acc);
        }
        _mm256_storeu_ps(sum+8*h, acc);
    }
}
#else
template<int bits>
void dot_tile(const uint8_t * tile, const float * x, const float * lut, float * sum) {
    for (int c = 0; c < 16; ++c) {
        float part = sum[c];
        for (int r = 0; r < 16; ++r) part = std::fma(lut[window<bits>(tile, tile_element(r, c))], x[r], part);
        sum[c] = part;
    }
}
#endif

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__F16C__)
// Same arithmetic as codebook_value(), sixteen states at a time; cb 0/1 are
// cheaper to compute than to gather from the 256 KB table.
template<int cb>
__m512 codebook16(__m512i state, const float * lut) {
    if constexpr (cb == 2) {
        // 0x6400 + byte sum read as fp16 is exactly 1024 + byte sum
        const __m512i x = _mm512_mullo_epi32(state, _mm512_set1_epi32(int(0x83dcd12du)));
#if defined(__AVX512VNNI__)
        const __m512i sum = _mm512_dpbusd_epi32(_mm512_set1_epi32(1024), x, _mm512_set1_epi8(1));
#else
        const __m512i sum = _mm512_add_epi32(_mm512_set1_epi32(1024),
            _mm512_madd_epi16(_mm512_maddubs_epi16(x, _mm512_set1_epi8(1)), _mm512_set1_epi16(1)));
#endif
        const __m512 v = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sum),
            _mm512_set1_ps(GGML_FP16_TO_FP32(ggml_fp16_t(0x1eee))), _mm512_set1_ps(GGML_FP16_TO_FP32(ggml_fp16_t(0xc931))));
        return _mm512_cvtph_ps(_mm512_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    } else {
        __m512i x = cb == 1 ? _mm512_mullo_epi32(state, _mm512_set1_epi32(int(0xcbac1fedu))) :
            _mm512_add_epi32(_mm512_mullo_epi32(state, _mm512_set1_epi32(89226354)), _mm512_set1_epi32(64248484));
        x = _mm512_xor_si512(_mm512_and_si512(x, _mm512_set1_epi32(int(0x8fff8fffu))), _mm512_set1_epi32(0x3b603b60));
        const __m512 v = _mm512_add_ps(_mm512_cvtph_ps(_mm512_cvtepi32_epi16(x)),
                                       _mm512_cvtph_ps(_mm512_cvtepi32_epi16(_mm512_srli_epi32(x, 16))));
        return _mm512_cvtph_ps(_mm512_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    }
}

// Each decoded tile row feeds nx activation rows routed to the same expert.
// All sixteen columns per row: tiles of up to 4 bits hold at most 32 words,
// so two registers and a permute replace the word gathers.
template<int bits, int cb, int nx>
void dot_tiles16(const uint8_t * weights, const float * const * x, const float * lut,
                 int64_t k, int64_t col0, float * sum) {
    static constexpr window_indices<bits> index;
    constexpr int words = 8*bits;
    for (int col = 0; col < had_size; col += 16) {
        __m512 acc[nx];
        for (int j = 0; j < nx; ++j) acc[j] = _mm512_loadu_ps(sum + j*had_size + col);
        for (int64_t kt = 0; kt < k/16; ++kt) {
            const auto * p = reinterpret_cast<const int *>(weights + (((col0+col)/16)*(k/16)+kt)*32*bits);
            const __m512i lo = _mm512_maskz_loadu_epi32(__mmask16(words >= 16 ? 0xffff : (1u << words) - 1), p);
            const __m512i hi = _mm512_maskz_loadu_epi32(__mmask16(words > 16 ? (1u << (words-16)) - 1 : 0), p + 16);
            for (int r = 0; r < 16; ++r) {
                const __m512i a = _mm512_permutex2var_epi32(lo, _mm512_loadu_si512(index.a[r]), hi);
#if defined(__AVX512VBMI2__)
                const __m512i low = _mm512_permutex2var_epi32(lo, _mm512_loadu_si512(index.low[r]), hi);
                const __m512i state = _mm512_shrdv_epi32(low, a, _mm512_loadu_si512(index.shift[r]));
#else
                const __m512i b = _mm512_permutex2var_epi32(lo, _mm512_loadu_si512(index.b[r]), hi);
                __m512i state = _mm512_or_si512(_mm512_srlv_epi32(a, _mm512_loadu_si512(index.ar[r])),
                                                _mm512_sllv_epi32(a, _mm512_loadu_si512(index.al[r])));
                state = _mm512_or_si512(state, _mm512_srlv_epi32(b, _mm512_loadu_si512(index.br[r])));
#endif
                const __m512 value = codebook16<cb>(_mm512_and_si512(state, _mm512_set1_epi32(65535)), lut);
                for (int j = 0; j < nx; ++j) acc[j] = _mm512_fmadd_ps(value, _mm512_set1_ps(x[j][kt*16+r]), acc[j]);
            }
        }
        for (int j = 0; j < nx; ++j) _mm512_storeu_ps(sum + j*had_size + col, acc[j]);
    }
}
#endif

// x holds nx activation rows for one expert; sum holds nx*had_size outputs.
template<int bits, int cb>
void dot128(const uint8_t * weights, const float * const * x, int nx, const float * lut,
            int64_t k, int64_t col0, float * sum) {
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__F16C__)
    if constexpr (bits <= 4) {
        for (int j = 0; j < nx; j += tile_rows) {
            switch (nx - j) {
                case 1:  dot_tiles16<bits, cb, 1>(weights, x+j, lut, k, col0, sum + j*had_size); break;
                case 2:  dot_tiles16<bits, cb, 2>(weights, x+j, lut, k, col0, sum + j*had_size); break;
                case 3:  dot_tiles16<bits, cb, 3>(weights, x+j, lut, k, col0, sum + j*had_size); break;
                default: dot_tiles16<bits, cb, 4>(weights, x+j, lut, k, col0, sum + j*had_size); break;
            }
        }
        return;
    }
#endif
    for (int j = 0; j < nx; ++j) {
        float * out = sum + j*had_size;
        for (int col = 0; col < had_size; col += 16)
            for (int64_t kt = 0; kt < k/16; ++kt)
                dot_tile<bits>(weights + (((col0+col)/16)*(k/16)+kt)*32*bits, x[j]+kt*16, lut, out+col);
    }
}

// Resolve bit width and codebook once per operation so circular-window
// extraction does not perform integer division for every decoded weight.
using dot_fn = void (*)(const uint8_t *, const float * const *, int, const float *, int64_t, int64_t, float *);
template<int cb>
constexpr dot_fn dot_row[] = {dot128<1, cb>, dot128<2, cb>, dot128<3, cb>, dot128<4, cb>,
                              dot128<5, cb>, dot128<6, cb>, dot128<7, cb>, dot128<8, cb>};
constexpr const dot_fn * dot_kernels[] = {dot_row<0>, dot_row<1>, dot_row<2>};

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__) && defined(__AVX512VBMI__)
#define GGML_CPU_EXL3_INT8 1
constexpr int wide_levels = 127*128;

// Byte form of window_indices: the three bytes holding each column's state,
// gathered into its dword lane, and the sub-byte shift that aligns it.
template<int bits>
struct byte_indices {
    uint8_t at[16][64];
    int32_t shift[16][16];
    constexpr byte_indices() : at{}, shift{} {
        for (int r = 0; r < 16; ++r) for (int c = 0; c < 16; ++c) {
            const int pos = ((tile_element(r, c)+1)*bits + 256*bits - 16) % (256*bits);
            const int a = pos/32, b = (pos/32+1)%(8*bits);
            const int s = 48 - pos%32; // state = low 16 bits of (word a : word b) >> s
            for (int j = 0; j < 3; ++j) {
                const int byte = s/8 + j;
                at[r][4*c+j] = uint8_t(byte >= 8 ? 0 : byte < 4 ? 4*b + byte : 4*a + byte - 4);
            }
            shift[r][c] = s%8;
        }
    }
};

// EXP: GGML_EXL3_PREFETCH_TILES, how far ahead each tile stream is prefetched
int64_t int8_prefetch_tiles() {
    static const int64_t n = getenv("GGML_EXL3_PREFETCH_TILES") ? atoll(getenv("GGML_EXL3_PREFETCH_TILES")) : 16;
    return n;
}

// The cb 2 codebook is affine in the byte sum of state * 0x83dcd12d, so with
// int8 activations one vpdpbusd accumulates sixteen weights. Each group of tg
// tiles of one Hadamard output block keeps its sums in registers while its
// k-major tile streams are read in step, so every weight is decoded once for
// all nx activation rows; raw receives nx*128 integer sums for k tiles [kt0, kt1).
template<int bits, int nx>
void int8_block(const uint8_t * weights, const int32_t * const * xs, int64_t k,
                int64_t block, int64_t kt0, int64_t kt1, int32_t * raw) {
    alignas(64) static constexpr byte_indices<bits> index;
    constexpr int bytes = 32*bits;
    constexpr int tg = nx <= 2 ? 8 : 4; // tiles per group: the accumulators stay in registers
    constexpr __mmask64 lo_mask = bytes >= 64 ? ~0ull : (1ull << (bytes%64)) - 1;
    constexpr __mmask64 hi_mask = bytes >= 128 ? ~0ull : bytes > 64 ? (1ull << (bytes%64)) - 1 : 0;
    const __m512i mult = _mm512_set1_epi32(int(0x83dcd12du));
    const __m512i low16 = _mm512_set1_epi32(65535);
    const uint8_t * base = weights + block*8*(k/16)*bytes;
    const int64_t pf = int8_prefetch_tiles();
    for (int t0 = 0; t0 < 8; t0 += tg) {
        __m512i acc[tg][nx];
        for (int t = 0; t < tg; ++t) for (int j = 0; j < nx; ++j) acc[t][j] = _mm512_setzero_si512();
        for (int64_t kt = kt0; kt < kt1; ++kt) {
            for (int t = 0; t < tg; ++t) {
                const uint8_t * p = base + ((t0+t)*(k/16)+kt)*bytes;
                // every line of the tile pf tiles ahead: one per tile leaves lines of odd-sized tiles cold
                for (int o = 0; o < bytes + 63; o += 64)
                    _mm_prefetch(reinterpret_cast<const char *>(p + pf*bytes + o), _MM_HINT_T0);
                const __m512i lo = _mm512_maskz_loadu_epi8(lo_mask, p);
                const __m512i hi = hi_mask ? _mm512_maskz_loadu_epi8(hi_mask, p + 64) : _mm512_setzero_si512();
                for (int r = 0; r < 16; ++r) {
                    const __m512i at = _mm512_load_si512(index.at[r]);
                    const __m512i bytes3 = hi_mask ? _mm512_permutex2var_epi8(lo, at, hi) : _mm512_permutexvar_epi8(at, lo);
                    const __m512i state = _mm512_and_si512(_mm512_srlv_epi32(bytes3, _mm512_load_si512(index.shift[r])), low16);
                    const __m512i prod = _mm512_mullo_epi32(state, mult);
                    for (int j = 0; j < nx; ++j)
                        acc[t][j] = _mm512_dpbusd_epi32(acc[t][j], prod, _mm512_set1_epi32(xs[j][kt*16 + r]));
                }
            }
        }
        for (int t = 0; t < tg; ++t) for (int j = 0; j < nx; ++j)
            _mm512_storeu_si512(raw + j*had_size + (t0+t)*16, acc[t][j]);
    }
}

using int8_fn = void (*)(const uint8_t *, const int32_t * const *, int64_t, int64_t, int64_t, int64_t, int32_t *);
template<int bits> constexpr int8_fn int8_row_kernels[4] = {
    int8_block<bits, 1>, int8_block<bits, 2>, int8_block<bits, 3>, int8_block<bits, 4>};
constexpr const int8_fn * int8_kernels[4] = {
    int8_row_kernels<1>, int8_row_kernels<2>, int8_row_kernels<3>, int8_row_kernels<4>};

// int8 values replicated into the four bytes vpdpbusd pairs with a product
int32_t int8_store(__m512i v, int32_t * splat) {
    _mm512_storeu_si512(splat, _mm512_mullo_epi32(_mm512_and_si512(v, _mm512_set1_epi32(255)), _mm512_set1_epi32(0x01010101)));
    return _mm512_reduce_add_epi32(v);
}
#endif

bool auxiliary_shape(const ggml_tensor * tensor, int64_t width, int64_t experts) {
    return tensor && tensor->type == GGML_TYPE_F16 && tensor->ne[0] == width &&
        tensor->ne[1] == experts && tensor->ne[2] == 1 && tensor->ne[3] == 1 &&
        ggml_is_contiguous(tensor);
}

} // namespace

bool ggml_cpu_exl3_int8_supports(enum ggml_type type) {
#ifdef GGML_CPU_EXL3_INT8
    return ggml_type_is_exl3(type) && ggml_exl3_codebook(type) == 2 && ggml_exl3_bits(type) <= 4;
#else
    (void) type;
    return false;
#endif
}

#ifdef GGML_CPU_EXL3_INT8
int ggml_cpu_exl3_int8_prepare(const float * x, const ggml_fp16_t * suh, int64_t k,
                               float * work, int32_t * splat, float * q, int32_t * sum) {
    __m512 top = _mm512_setzero_ps();
    for (int64_t i = 0; i < k; i += 16)
        _mm512_storeu_ps(work+i, _mm512_mul_ps(_mm512_loadu_ps(x+i),
            _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(suh+i)))));
    for (int64_t i = 0; i < k; i += had_size) had128(work+i);
    for (int64_t i = 0; i < k; i += 16) {
        const __m512 v = _mm512_mul_ps(_mm512_loadu_ps(work+i), _mm512_set1_ps(had_scale));
        _mm512_storeu_ps(work+i, v);
        top = _mm512_max_ps(top, _mm512_abs_ps(v));
    }
    const float amax = std::max(_mm512_reduce_max_ps(top), 1e-30f);
    auto level = [&](int64_t i, int levels) {
        const __m512i v = _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(work+i), _mm512_set1_ps(levels/amax)));
        return _mm512_max_epi32(_mm512_min_epi32(v, _mm512_set1_epi32(levels)), _mm512_set1_epi32(-levels));
    };
    int64_t zeros = 0;
    sum[0] = 0;
    for (int64_t i = 0; i < k; i += 16) {
        const __m512i v = level(i, 127);
        zeros += _mm_popcnt_u32(_mm512_cmpeq_epi32_mask(v, _mm512_setzero_si512()));
        sum[0] += int8_store(v, splat+i);
    }
    q[0] = amax/127;
    if (zeros*16 <= k) return 1;
    // int8 loses the small elements of a row dominated by a few large ones:
    // carry it as the high and low part of a 15-bit value, whose outputs add
    sum[0] = sum[1] = 0;
    for (int64_t i = 0; i < k; i += 16) {
        const __m512i v = level(i, wide_levels);
        const __m512i high = _mm512_srai_epi32(_mm512_add_epi32(v, _mm512_set1_epi32(64)), 7);
        sum[0] += int8_store(high, splat+i);
        sum[1] += int8_store(_mm512_sub_epi32(v, _mm512_slli_epi32(high, 7)), splat+k+i);
    }
    q[1] = amax/wide_levels;
    q[0] = q[1]*128;
    return 2;
}

void ggml_cpu_exl3_int8_dot(enum ggml_type type, const void * w, int64_t k, int rows, const int32_t * splat,
                            int64_t block, int64_t kt0, int64_t kt1, int32_t * raw) {
    const int32_t * xs[2] = {splat, splat + k};
    int8_kernels[ggml_exl3_bits(type)-1][rows-1](static_cast<const uint8_t *>(w), xs, k, block, kt0, kt1, raw);
}

void ggml_cpu_exl3_int8_dot_rows(enum ggml_type type, const void * w, int64_t k, int nx, const int32_t * const * xs,
                                 int64_t block, int64_t kt0, int64_t kt1, int32_t * raw) {
    int8_kernels[ggml_exl3_bits(type)-1][nx-1](static_cast<const uint8_t *>(w), xs, k, block, kt0, kt1, raw);
}

void ggml_cpu_exl3_int8_finish(const int32_t * raw, int rows, const float * q, const int32_t * sum,
                               const ggml_fp16_t * svh, float * out) {
    // weight = k_inv * (1024 + byte sum) + bias
    const float k_inv = GGML_FP16_TO_FP32(ggml_fp16_t(0x1eee));
    const float offset = 1024*k_inv + GGML_FP16_TO_FP32(ggml_fp16_t(0xc931));
    float value[had_size];
    for (int i = 0; i < had_size; ++i) {
        value[i] = 0;
        for (int j = 0; j < rows; ++j) value[i] += q[j]*(k_inv*float(raw[j*had_size+i]) + offset*float(sum[j]));
    }
    had128(value);
    for (int i = 0; i < had_size; ++i) out[i] = value[i]*had_scale*GGML_FP16_TO_FP32(svh[i]);
}
#else
int ggml_cpu_exl3_int8_prepare(const float *, const ggml_fp16_t *, int64_t, float *, int32_t *, float *, int32_t *) { GGML_ABORT("unsupported"); }
void ggml_cpu_exl3_int8_dot(enum ggml_type, const void *, int64_t, int, const int32_t *, int64_t, int64_t, int64_t, int32_t *) { GGML_ABORT("unsupported"); }
void ggml_cpu_exl3_int8_dot_rows(enum ggml_type, const void *, int64_t, int, const int32_t * const *, int64_t, int64_t, int64_t, int32_t *) { GGML_ABORT("unsupported"); }
void ggml_cpu_exl3_int8_finish(const int32_t *, int, const float *, const int32_t *, const ggml_fp16_t *, float *) { GGML_ABORT("unsupported"); }
#endif

bool ggml_cpu_exl3_supports(const ggml_tensor * dst) {
    if (dst->op != GGML_OP_MUL_MAT && dst->op != GGML_OP_MUL_MAT_ID) return false;
    const auto * w = dst->src[0];
    const auto * x = dst->src[1];
    if (!w || !x || !ggml_type_is_exl3(w->type) || w->ne[0] % had_size || w->ne[1] % had_size ||
        !ggml_is_contiguous(w) || w->ne[3] != 1 || x->type != GGML_TYPE_F32 ||
        x->nb[0] != sizeof(float) || x->ne[0] != w->ne[0] || x->ne[3] != 1 ||
        dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst)) return false;

    const bool grouped = dst->op == GGML_OP_MUL_MAT_ID;
    const auto * svh = dst->src[grouped ? 3 : 2];
    const auto * suh = dst->src[grouped ? 4 : 3];
    if (grouped) {
        const auto * ids = dst->src[2];
        if (!ids || ids->type != GGML_TYPE_I32 || ids->nb[0] != sizeof(int32_t) ||
            ids->ne[2] != 1 || ids->ne[3] != 1 || x->ne[2] != ids->ne[1] ||
            x->ne[1] < 1 || ids->ne[0] % x->ne[1] != 0) return false;
    } else if (x->ne[2] != w->ne[2]) {
        return false;
    }
    // Loader placement probes precede attachment of the scale/sign tensors.
    return (!svh && !suh) || (auxiliary_shape(svh, w->ne[1], w->ne[2]) &&
                               auxiliary_shape(suh, w->ne[0], w->ne[2]));
}

size_t ggml_cpu_exl3_work_size(const ggml_tensor * dst, int threads) {
    // Small batches share one transformed activation per row. Larger batches
    // keep one per worker; packed weights stay packed in both cases.
    const auto * w = dst->src[0];
    const size_t rows = cache_rows(dst);
    const auto * x = dst->src[1];
    const size_t all_rows = dst->op == GGML_OP_MUL_MAT_ID ? ggml_nelements(dst->src[2]) : x->ne[1]*x->ne[2];
    const size_t transforms = shared_rows(dst) ? shared_rows(dst) : size_t(threads)*tile_rows;
    return transforms * size_t(w->ne[0]) * sizeof(float) +
        (shared_rows(dst) ? 0 : 2*(all_rows+1)*sizeof(int64_t)) +
        (rows ? GGML_PAD(sizeof(cache_state), 64) + rows*w->ne[1]*sizeof(float) : 0);
}

void ggml_cpu_exl3_compute(const ggml_compute_params * params, ggml_tensor * dst) {
    GGML_ASSERT(ggml_cpu_exl3_supports(dst));
    GGML_ASSERT(params->wsize >= ggml_cpu_exl3_work_size(dst, params->nth));
    const bool grouped = dst->op == GGML_OP_MUL_MAT_ID;
    const auto * w = dst->src[0];
    const auto * x = dst->src[1];
    const auto * ids = grouped ? dst->src[2] : nullptr;
    const auto * svh = dst->src[grouped ? 3 : 2];
    const auto * suh = dst->src[grouped ? 4 : 3];
    GGML_ASSERT(svh && suh);
    const int64_t k = w->ne[0], n = w->ne[1];
    const int64_t topk = grouped ? ids->ne[0] : 1;
    const int64_t tokens = grouped ? ids->ne[1] : x->ne[1]*x->ne[2];
    const int bits = ggml_exl3_bits(w->type);
    const int cb = ggml_exl3_codebook(w->type);
    const auto dot = dot_kernels[cb][bits-1];
    const float * lut = codebook(cb);
    const int64_t shared = shared_rows(dst);
    float * transformed = static_cast<float *>(params->wdata);
    const int64_t n_rows = tokens*topk;
    float * xh = shared ? nullptr : transformed + params->ith*tile_rows*k;
    int64_t * order = shared ? nullptr : reinterpret_cast<int64_t *>(transformed + params->nth*tile_rows*k);

    // a batched MUL_MAT (weight planes matched to src1 planes) runs plane-major like an expert bank
    auto expert_at = [&](int64_t row) {
        int32_t expert = int32_t(row / x->ne[1]);
        if (grouped) {
            std::memcpy(&expert, static_cast<const char *>(ids->data) +
                (row/topk)*ids->nb[1] + (row%topk)*ids->nb[0], sizeof(expert));
            expert = ggml_mmid_expert_index(expert, ggml_mmid_window_lo(dst), ggml_mmid_window_n_local(dst));
            GGML_ASSERT(expert >= -1 && expert < w->ne[2]);
        }
        return expert;
    };
    auto prepare = [&](int64_t row, float * transformed) {
        const int expert = expert_at(row);
        const auto * signs = reinterpret_cast<const ggml_fp16_t *>(static_cast<const char *>(suh->data) + expert*suh->nb[1]);
        const size_t offset = grouped ? (row/topk)*x->nb[2] + (row%topk % x->ne[1])*x->nb[1] :
            (row / x->ne[1])*x->nb[2] + (row % x->ne[1])*x->nb[1];
        const auto * input = reinterpret_cast<const float *>(static_cast<const char *>(x->data) + offset);
        for (int64_t i = 0; i < k; ++i) transformed[i] = input[i]*GGML_FP16_TO_FP32(signs[i]);
        for (int64_t i = 0; i < k; i += had_size) had128(transformed+i);
        for (int64_t i = 0; i < k; ++i) transformed[i] = half_round(transformed[i]*had_scale);
    };
    auto finish = [&](int64_t row, int64_t col0, float * sum) {
        const auto * scales = reinterpret_cast<const ggml_fp16_t *>(static_cast<const char *>(svh->data) + expert_at(row)*svh->nb[1]);
        had128(sum);
        float * out = static_cast<float *>(dst->data) + row*n + col0;
        for (int i = 0; i < had_size; ++i) out[i] = sum[i]*had_scale*GGML_FP16_TO_FP32(scales[col0+i]);
    };

    if (shared) {
        for (int64_t row = params->ith; row < shared; row += params->nth) {
            if (expert_at(row) >= 0) prepare(row, transformed + row*k);
        }
        ggml_barrier(params->threadpool);
    }

    cache_state * cache = nullptr;
    if (cache_rows(dst)) {
        cache = reinterpret_cast<cache_state *>(transformed + shared*k);
        if (params->ith == 0) {
            new (cache) cache_state{};
            const auto buffer = w->view_src ? w->view_src->buffer : w->buffer;
            if (w->op == GGML_OP_NONE && buffer && ggml_backend_buffer_is_host(buffer) &&
                ggml_backend_buffer_get_usage(buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
                ggml_moe_cache.begin && ggml_moe_cache.plan && ggml_moe_cache.dispatch &&
                ggml_moe_cache.collect && ggml_moe_cache.end) {
                cache->node = ggml_moe_cache.begin(w->name, w->data, w->nb[2], k, n, w->type, w->ne[2], tokens, tokens*topk);
            }
            if (cache->node) {
                int32_t expert_ids[cache_max_rows], slots[cache_max_rows];
                for (int64_t row = 0; row < tokens*topk; ++row) expert_ids[row] = expert_at(row);
                ggml_moe_cache.plan(cache->node, expert_ids, int(tokens*topk), slots);
                float * outputs = reinterpret_cast<float *>(reinterpret_cast<char *>(cache) + GGML_PAD(sizeof(cache_state), 64));
                for (int64_t row = 0; row < tokens*topk; ++row) {
                    if (slots[row] < 0) continue;
                    const int hit = cache->n_hits++;
                    cache->slots[hit] = slots[row];
                    cache->rows[hit] = int32_t(row);
                    cache->acts[hit] = transformed+row*k;
                    cache->outputs[hit] = outputs+hit*n;
                    cache->hit_mask |= uint64_t(1) << row;
                }
                // EXL3 cache dot products consume the same transformed inputs
                // as CPU misses. Both finish through the same output transform.
                if (!cache->n_hits || !ggml_moe_cache.dispatch(cache->node, w->type, k, n,
                        cache->n_hits, cache->slots, cache->acts)) {
                    ggml_moe_cache.end(cache->node);
                    cache->node = nullptr;
                    cache->hit_mask = 0;
                }
            }
        }
        ggml_barrier(params->threadpool);
        if (!cache->node) cache = nullptr;
    }

    // Large batches sort rows by expert once and cut each expert's rows into
    // chunks of tile_rows: order[n_rows] holds the chunk count, then the
    // n_chunks+1 chunk bounds follow.
    if (!shared) {
        if (params->ith == 0) {
            for (int64_t row = 0; row < n_rows; ++row) order[row] = row;
            std::sort(order, order + n_rows, [&](int64_t a, int64_t b) {
                const int32_t ea = expert_at(a), eb = expert_at(b);
                return ea != eb ? ea < eb : a < b;
            });
            int64_t * bounds = order + n_rows + 1;
            int64_t n_chunks = 0;
            for (int64_t i = 0; i < n_rows; ++i) {
                if (!i || i - bounds[n_chunks-1] == tile_rows || expert_at(order[i]) != expert_at(order[i-1])) bounds[n_chunks++] = i;
            }
            bounds[n_chunks] = n_rows;
            order[n_rows] = n_chunks;
            ggml_threadpool_chunk_set(params->threadpool, 0);
        }
        ggml_barrier(params->threadpool);
    }

    // A whole Hadamard output block belongs to one worker, so neither a
    // reduction barrier nor thread-count-dependent summation is required.
    auto compute = [&](bool retry) {
        if (shared) {
            // Rows routed to one expert share each decoded weight tile, in
            // chunks of tile_rows so a single busy expert still spreads across
            // workers. Every worker derives the same chunks; each row keeps
            // its own sum order.
            int32_t experts[cache_max_rows];
            int64_t order[cache_max_rows];
            int chunk_begin[cache_max_rows+1];
            int n_chunks = 0, n_order = 0;
            uint64_t pending = 0;
            for (int64_t row = 0; row < shared; ++row) {
                const bool hit = cache && (cache->hit_mask & (uint64_t(1) << row));
                if (hit != retry) continue;
                experts[row] = expert_at(row);
                pending |= uint64_t(1) << row;
            }
            for (int64_t row = 0; row < shared; ++row) {
                if (!(pending & (uint64_t(1) << row))) continue;
                int filled = tile_rows;
                for (int64_t other = row; other < shared; ++other) {
                    if (!(pending & (uint64_t(1) << other)) || experts[other] != experts[row]) continue;
                    pending &= ~(uint64_t(1) << other);
                    if (filled == tile_rows) {
                        chunk_begin[n_chunks++] = n_order;
                        filled = 0;
                    }
                    order[n_order++] = other;
                    ++filled;
                }
            }
            chunk_begin[n_chunks] = n_order;
            for (int64_t task = params->ith; task < n_chunks*(n/had_size); task += params->nth) {
                const int64_t * rows = order + chunk_begin[task / (n/had_size)];
                const int nx = int(order + chunk_begin[task / (n/had_size) + 1] - rows);
                const int64_t col0 = (task % (n/had_size))*had_size;
                const int32_t expert = experts[rows[0]];
                if (expert < 0) {
                    for (int j = 0; j < nx; ++j)
                        std::memset(static_cast<float *>(dst->data) + rows[j]*n + col0, 0, had_size*sizeof(float));
                    continue;
                }
                const float * acts[tile_rows];
                for (int j = 0; j < nx; ++j) acts[j] = transformed + rows[j]*k;
                float sums[tile_rows*had_size] = {};
                dot(static_cast<const uint8_t *>(w->data) + expert*w->nb[2], acts, nx, lut, k, col0, sums);
                for (int j = 0; j < nx; ++j) finish(rows[j], col0, sums + j*had_size);
            }
            return;
        }
        // Large batches: a worker claims a whole chunk, so each activation is
        // transformed once and every tile is decoded once per chunk.
        const int64_t * bounds = order + n_rows + 1;
        for (int64_t chunk; (chunk = ggml_threadpool_chunk_add(params->threadpool, 1)) < order[n_rows];) {
            const int64_t * rows = order + bounds[chunk];
            const int nx = int(bounds[chunk+1] - bounds[chunk]);
            const int32_t expert = expert_at(rows[0]);
            if (expert < 0) {
                for (int j = 0; j < nx; ++j)
                    std::memset(static_cast<float *>(dst->data) + rows[j]*n, 0, n*sizeof(float));
                continue;
            }
            const float * acts[tile_rows];
            for (int j = 0; j < nx; ++j) {
                prepare(rows[j], xh + j*k);
                acts[j] = xh + j*k;
            }
            for (int64_t col0 = 0; col0 < n; col0 += had_size) {
                float sums[tile_rows*had_size] = {};
                dot(static_cast<const uint8_t *>(w->data) + expert*w->nb[2], acts, nx, lut, k, col0, sums);
                for (int j = 0; j < nx; ++j) finish(rows[j], col0, sums + j*had_size);
            }
        }
    };
    compute(false);
    if (cache) {
        ggml_barrier(params->threadpool);
        if (params->ith == 0) {
            cache->retry = !ggml_moe_cache.collect(cache->node, cache->n_hits, cache->outputs, n);
            ggml_moe_cache.end(cache->node);
            cache->node = nullptr;
        }
        ggml_barrier(params->threadpool);
        if (cache->retry) {
            compute(true);
        } else {
            // collect copied into our workspace; each worker finishes disjoint
            // Hadamard blocks, just as on the CPU path.
            for (int64_t task = params->ith; task < cache->n_hits*(n/had_size); task += params->nth) {
                const int hit = task / (n/had_size);
                const int64_t col = (task % (n/had_size))*had_size;
                finish(cache->rows[hit], col, cache->outputs[hit]+col);
            }
        }
    }
}
