#include "gated_delta_net_fla_ptx.cuh"
#include "unary.cuh"

#if !defined(GGML_USE_HIP)

#include "gdn-chunk-prefill.cuh"
#include <algorithm>
#include <array>
#include <cstdlib>
#include <mutex>
#include <string>

namespace {

#if defined(GGML_CUDA_GDN_FLA_EMBEDDED)
extern "C" {
extern const unsigned char _binary_sm120_chunk_local_cumsum_scalar_kernel_cubin_start[];
extern const unsigned char _binary_sm120_chunk_scaled_dot_kkt_fwd_kernel_cubin_start[];
extern const unsigned char _binary_sm120_merge_16x16_to_64x64_inverse_kernel_cubin_start[];
extern const unsigned char _binary_sm120_recompute_w_u_fwd_kernel_cubin_start[];
extern const unsigned char _binary_sm120_chunk_gated_delta_rule_fwd_kernel_h_blockdim64_cubin_start[];
extern const unsigned char _binary_sm120_chunk_fwd_kernel_o_cubin_start[];
extern const unsigned char _binary_sm80_chunk_local_cumsum_scalar_kernel_cubin_start[];
extern const unsigned char _binary_sm80_chunk_scaled_dot_kkt_fwd_kernel_cubin_start[];
extern const unsigned char _binary_sm80_merge_16x16_to_64x64_inverse_kernel_cubin_start[];
extern const unsigned char _binary_sm80_recompute_w_u_fwd_kernel_cubin_start[];
extern const unsigned char _binary_sm80_chunk_gated_delta_rule_fwd_kernel_h_blockdim64_cubin_start[];
extern const unsigned char _binary_sm80_chunk_fwd_kernel_o_cubin_start[];
extern const unsigned char _binary_chunk_local_cumsum_scalar_kernel_cubin_start[];
extern const unsigned char _binary_chunk_scaled_dot_kkt_fwd_kernel_cubin_start[];
extern const unsigned char _binary_merge_16x16_to_64x64_inverse_kernel_cubin_start[];
extern const unsigned char _binary_recompute_w_u_fwd_kernel_cubin_start[];
extern const unsigned char _binary_chunk_gated_delta_rule_fwd_kernel_h_blockdim64_cubin_start[];
extern const unsigned char _binary_chunk_fwd_kernel_o_cubin_start[];
}
#endif

constexpr int GDN_H  = 48;
constexpr int GDN_HK = 16;
constexpr int GDN_D  = 128;
constexpr int GDN_BT = 64;

enum kernel_id {
    K_CUMSUM,
    K_KKT,
    K_SOLVE,
    K_RECOMPUTE,
    K_STATE,
    K_OUTPUT,
    K_COUNT,
};

struct fla_modules {
    std::array<CUmodule, K_COUNT> modules{};
    std::array<CUfunction, K_COUNT> funcs{};
};

static fla_modules & get_modules(int device, int cc) {
    GGML_ASSERT(device >= 0 && device < GGML_CUDA_MAX_DEVICES);
    GGML_ASSERT(cc == 800 || cc == 860 || cc == 1200);
    const int arch = cc == 800 ? 0 : cc == 860 ? 1 : 2;
    static std::array<std::array<fla_modules, 3>, GGML_CUDA_MAX_DEVICES> results;
    static std::array<std::array<std::once_flag, 3>, GGML_CUDA_MAX_DEVICES> once;
    std::call_once(once[device][arch], [&, device, arch] {
        fla_modules & result = results[device][arch];
        const char * base = std::getenv("GGML_CUDA_GDN_FLA_PTX_DIR");
        const char * files[K_COUNT] = {
            "H3W6T2GDMYXPGO54W5AODQVEFALZB3UDMPQRWCWEU2FJYSZ5GQ4A/chunk_local_cumsum_scalar_kernel.cubin",
            "B5MQC7CJOTDIGTHSP7OH4PECU2KEQFK3VNIWF6X3QZL3WH2OVWIA/chunk_scaled_dot_kkt_fwd_kernel.cubin",
            "SFUYNKWFVNZIUNB5NTVQPU62JXWINQTNX6W3UGGK32F4LOK3FCGQ/merge_16x16_to_64x64_inverse_kernel.cubin",
            "2JB4A4YQ53PU5USKELNWHNKDB4JH73JPOQOAKBTMZSUMDBRKD4SA/recompute_w_u_fwd_kernel.cubin",
            "KWGM6XYTQFRD43OWP6FMNI62B5PBPDUBKUKUXOMYSITZPCLLMTGQ/chunk_gated_delta_rule_fwd_kernel_h_blockdim64.cubin",
            "Y7FG6IV4K2AH375UEKR7A4QGRBN6BQ56VXXDPUXWXBAN7WNMGRTQ/chunk_fwd_kernel_o.cubin",
        };
        const char * names[K_COUNT] = {
            "chunk_local_cumsum_scalar_kernel",
            "chunk_scaled_dot_kkt_fwd_kernel",
            "merge_16x16_to_64x64_inverse_kernel",
            "recompute_w_u_fwd_kernel",
            "chunk_gated_delta_rule_fwd_kernel_h_blockdim64",
            "chunk_fwd_kernel_o",
        };
        const int shared_sm80[K_COUNT] = { 8, 8192, 10240, 36864, 90632, 32768 };
        const int shared_sm86[K_COUNT] = { 8, 16384, 10240, 32768, 49412, 20480 };
        const int shared_sm120[K_COUNT] = { 8, 16384, 10240, 20480, 90632, 24576 };
        const int * shared = cc == 800 ? shared_sm80 : cc == 860 ? shared_sm86 : shared_sm120;
#if defined(GGML_CUDA_GDN_FLA_EMBEDDED)
        const void * embedded_sm80[K_COUNT] = {
            _binary_sm80_chunk_local_cumsum_scalar_kernel_cubin_start,
            _binary_sm80_chunk_scaled_dot_kkt_fwd_kernel_cubin_start,
            _binary_sm80_merge_16x16_to_64x64_inverse_kernel_cubin_start,
            _binary_sm80_recompute_w_u_fwd_kernel_cubin_start,
            _binary_sm80_chunk_gated_delta_rule_fwd_kernel_h_blockdim64_cubin_start,
            _binary_sm80_chunk_fwd_kernel_o_cubin_start,
        };
        const void * embedded_sm86[K_COUNT] = {
            _binary_chunk_local_cumsum_scalar_kernel_cubin_start,
            _binary_chunk_scaled_dot_kkt_fwd_kernel_cubin_start,
            _binary_merge_16x16_to_64x64_inverse_kernel_cubin_start,
            _binary_recompute_w_u_fwd_kernel_cubin_start,
            _binary_chunk_gated_delta_rule_fwd_kernel_h_blockdim64_cubin_start,
            _binary_chunk_fwd_kernel_o_cubin_start,
        };
        const void * embedded_sm120[K_COUNT] = {
            _binary_sm120_chunk_local_cumsum_scalar_kernel_cubin_start,
            _binary_sm120_chunk_scaled_dot_kkt_fwd_kernel_cubin_start,
            _binary_sm120_merge_16x16_to_64x64_inverse_kernel_cubin_start,
            _binary_sm120_recompute_w_u_fwd_kernel_cubin_start,
            _binary_sm120_chunk_gated_delta_rule_fwd_kernel_h_blockdim64_cubin_start,
            _binary_sm120_chunk_fwd_kernel_o_cubin_start,
        };
        const void * const * embedded = cc == 800 ? embedded_sm80 : cc == 860 ? embedded_sm86 : embedded_sm120;
#endif
        for (int i = 0; i < K_COUNT; ++i) {
            if (base != nullptr) {
                const std::string path = std::string(base) + "/" +
                    (cc == 1200 ? std::string(names[i]) + ".cubin" : files[i]);
                CU_CHECK(cuModuleLoad(&result.modules[i], path.c_str()));
            } else {
#if defined(GGML_CUDA_GDN_FLA_EMBEDDED)
                CU_CHECK(cuModuleLoadData(&result.modules[i], embedded[i]));
#else
                GGML_ABORT("FLA GDN kernels are unavailable in this build");
#endif
            }
            CU_CHECK(cuModuleGetFunction(&result.funcs[i], result.modules[i], names[i]));
            CU_CHECK(cuFuncSetAttribute(result.funcs[i], CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, shared[i]));
        }
    });
    return results[device][arch];
}

// The imported FLA kernels are compiled for the whole model's head layout (GDN_H v-heads, GDN_HK q/k-heads:
// strides are constexpr) but each kernel block handles the single head named by its grid y index. A device
// holding H v-heads and HK q/k-heads with 1 <= H/HK <= 3 (e.g. 3:1 Qwen3.5 or 2:1 Qwen4) maps each native
// v-head h_native = hk + HK*j onto FLA slot h_fla = 3*hk + j, leaving unused slots (j >= H/HK) zero-padded.
__device__ __forceinline__ int64_t gdn_h_fla(int64_t h_native, int HK) {
    return (h_native % HK) * 3 + h_native / HK;
}

__global__ void pack_gdn_inputs_bf16(
        const float * q, const float * k, const float * v,
        nv_bfloat16 * qp, nv_bfloat16 * kp, nv_bfloat16 * vp,
        int n_tokens, int H, int HK,
        int64_t sq1, int64_t sq2, int64_t sq3,
        int64_t sv1, int64_t sv2, int64_t sv3) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t n_qk = int64_t(n_tokens) * HK * GDN_D;
    const int64_t n_v  = int64_t(n_tokens) * H  * GDN_D;
    if (i < n_qk) {
        const int64_t d = i % GDN_D;
        const int64_t h = (i / GDN_D) % HK;
        const int64_t t = i / (GDN_D * HK);
        const int64_t src = d + h * sq1 + t * sq2;
        const int64_t pi  = (t * GDN_HK + h) * GDN_D + d;
        qp[pi] = q[src];
        kp[pi] = k[src];
    }
    if (i < n_v) {
        const int64_t d = i % GDN_D;
        const int64_t h_native = (i / GDN_D) % H;
        const int64_t t = i / (GDN_D * H);
        vp[(t * GDN_H + gdn_h_fla(h_native, HK)) * GDN_D + d] = v[d + h_native * sv1 + t * sv2];
    }
    GGML_UNUSED(sq3);
    GGML_UNUSED(sv3);
}

// Preserve the graph's Q/K normalization formula while eliding its F32
// destination. Eight warps normalize eight Q/K rows per CTA; the remaining
// CTAs copy V. All three outputs land directly in the BF16 layout consumed by
// the embedded FLA kernels.
template <bool v_aligned_16>
__global__ void pack_gdn_inputs_l2_bf16(
        const float * q, const float * k, const float * v,
        const float * g, const float * beta, const float * state,
        nv_bfloat16 * qp, nv_bfloat16 * kp, nv_bfloat16 * vp,
        float * gp, float * betap, float * statep,
        int n_tokens, int H, int HK,
        int64_t sq1, int64_t sq2, int64_t sq3,
        int64_t sv1, int64_t sv2, int64_t sv3, ggml_cuda_gdn_norm norm) {
    constexpr int rows_per_block = 8;
    const int n_qk_rows = 2 * n_tokens * HK;
    const int norm_blocks = n_qk_rows / rows_per_block;

    if (blockIdx.x < norm_blocks) {
        const int warp = threadIdx.x / WARP_SIZE;
        const int lane = threadIdx.x % WARP_SIZE;
        const int row = int(blockIdx.x) * rows_per_block + warp;
        const bool is_k = row >= n_tokens * HK;
        const int qk_row = row - (is_k ? n_tokens * HK : 0);
        const int t = qk_row / HK;
        const int h = qk_row % HK;
        const float * src = is_k ? k : q;
        nv_bfloat16 * dst = is_k ? kp : qp;
        src += h * sq1 + t * sq2;
        dst += (int64_t(t) * GDN_HK + h) * GDN_D;

        float values[GDN_D / WARP_SIZE];
        float sum = 0.0f;
#pragma unroll
        for (int j = 0; j < GDN_D / WARP_SIZE; ++j) {
            values[j] = src[lane + j * WARP_SIZE];
            sum += values[j] * values[j];
        }
        sum = warp_reduce_sum(sum);
        const float scale = norm.inverse(sum, GDN_D);
#pragma unroll
        for (int j = 0; j < GDN_D / WARP_SIZE; ++j) {
            dst[lane + j * WARP_SIZE] = norm.apply(values[j], scale);
        }
    } else {
        const int64_t i = (int64_t(blockIdx.x) - norm_blocks) * blockDim.x + threadIdx.x;
        const int64_t n_v = int64_t(n_tokens) * H * GDN_D;
        const int64_t vi = 4 * i;
        if (vi < n_v) {
            const int64_t d = vi % GDN_D;
            const int64_t h_native = (vi / GDN_D) % H;
            const int64_t t = vi / (GDN_D * H);
            const float * v_ptr = v + d + h_native * sv1 + t * sv2;
            float4 values;
            if constexpr (v_aligned_16) {
                values = *reinterpret_cast<const float4 *>(v_ptr);
            } else {
                values = make_float4(v_ptr[0], v_ptr[1], v_ptr[2], v_ptr[3]);
            }
            nv_bfloat162 * dst = reinterpret_cast<nv_bfloat162 *>(vp + (t * GDN_H + gdn_h_fla(h_native, HK)) * GDN_D + d);
            dst[0] = __floats2bfloat162_rn(values.x, values.y);
            dst[1] = __floats2bfloat162_rn(values.z, values.w);
        }
        const int64_t n_g = int64_t(n_tokens) * H;
        constexpr int64_t state_stride = int64_t(GDN_D) * GDN_D;
        const int64_t n_state = int64_t(H) * state_stride;
        if (i < n_g) {
            const int64_t h_native = i % H;
            const int64_t t = i / H;
            const int64_t h_fla = gdn_h_fla(h_native, HK);
            gp[t * GDN_H + h_fla]    = g[i];
            betap[t * GDN_H + h_fla] = beta[i];
        }
        if (i < n_state) {
            const int64_t inner = i % state_stride;
            const int64_t h_native = i / state_stride;
            statep[gdn_h_fla(h_native, HK) * state_stride + inner] = state[i];
        }
    }
    GGML_UNUSED(sq3);
    GGML_UNUSED(sv3);
}

// Fused prefill DConv4 + SiLU + paired Q/K L2-norm + FLA BF16 packer.
// Each warp owns one 128-channel head (4 consecutive channels/lane) across a
// 32-token tile with a 3-token register sliding window, reading the projection
// output once and writing BF16 q_p/k_p/v_p + updated conv state directly.
template <bool body_aligned_16>
__global__ void conv_state_silu_pack_gdn_l2_bf16(
        const float * prefix,
        const float * __restrict__ body,
        const float * __restrict__ conv_weight,
        float * conv_state_out,
        const float * __restrict__ g,
        const float * __restrict__ beta,
        const float * __restrict__ state,
        nv_bfloat16 * __restrict__ qp,
        nv_bfloat16 * __restrict__ kp,
        nv_bfloat16 * __restrict__ vp,
        float * __restrict__ gp,
        float * __restrict__ betap,
        float * __restrict__ statep,
        const int n_tokens,
        const int H,
        const int HK,
        const int64_t body_row_stride,
        const int conv_blocks,
        const int n_h_blocks,
        const ggml_cuda_gdn_norm norm) {
    constexpr int TILE_T = 32;
    constexpr int WARPS_PER_CTA = 4;

    const int bid = int(blockIdx.x);
    if (bid < conv_blocks) {
        const int tile_idx = bid / n_h_blocks;
        const int h_blk    = bid - tile_idx * n_h_blocks;
        const int warp     = threadIdx.x >> 5;
        const int lane     = threadIdx.x & 31;
        const int h_all    = h_blk * WARPS_PER_CTA + warp;
        const int total_heads = 2 * HK + H;
        if (h_all >= total_heads) {
            return;
        }
        const int t0 = tile_idx * TILE_T;
        const int t_end = min(n_tokens, t0 + TILE_T);
        const int64_t c_base = int64_t(h_all) * GDN_D + lane * 4;

        auto load_body_f4 = [&](int t) -> float4 {
            const float * p = body + int64_t(t) * body_row_stride + c_base;
            if constexpr (body_aligned_16) {
                return *reinterpret_cast<const float4 *>(p);
            } else {
                return make_float4(p[0], p[1], p[2], p[3]);
            }
        };

        float4 w0, w1, w2, w3;
        if ((uintptr_t(conv_weight) & 15) == 0) {
            const float4 * cw = reinterpret_cast<const float4 *>(conv_weight);
            w0 = cw[c_base + 0];
            w1 = cw[c_base + 1];
            w2 = cw[c_base + 2];
            w3 = cw[c_base + 3];
        } else {
            const float * cw0 = conv_weight + (c_base + 0) * 4;
            const float * cw1 = conv_weight + (c_base + 1) * 4;
            const float * cw2 = conv_weight + (c_base + 2) * 4;
            const float * cw3 = conv_weight + (c_base + 3) * 4;
            w0 = make_float4(cw0[0], cw0[1], cw0[2], cw0[3]);
            w1 = make_float4(cw1[0], cw1[1], cw1[2], cw1[3]);
            w2 = make_float4(cw2[0], cw2[1], cw2[2], cw2[3]);
            w3 = make_float4(cw3[0], cw3[1], cw3[2], cw3[3]);
        }

        float4 p0, p1, p2;
        if (t0 == 0) {
            // Read the 3-token prefix into registers BEFORE writing conv_state_out
            // so in-place conv_state_out == prefix is race-free per channel lane.
            const float * pr0 = prefix + (c_base + 0) * 3;
            const float * pr1 = prefix + (c_base + 1) * 3;
            const float * pr2 = prefix + (c_base + 2) * 3;
            const float * pr3 = prefix + (c_base + 3) * 3;
            p0 = make_float4(pr0[0], pr1[0], pr2[0], pr3[0]);
            p1 = make_float4(pr0[1], pr1[1], pr2[1], pr3[1]);
            p2 = make_float4(pr0[2], pr1[2], pr2[2], pr3[2]);

            const float4 s0 = load_body_f4(n_tokens - 3);
            const float4 s1 = load_body_f4(n_tokens - 2);
            const float4 s2 = load_body_f4(n_tokens - 1);
            float * st0 = conv_state_out + (c_base + 0) * 3;
            float * st1 = conv_state_out + (c_base + 1) * 3;
            float * st2 = conv_state_out + (c_base + 2) * 3;
            float * st3 = conv_state_out + (c_base + 3) * 3;
            st0[0] = s0.x; st0[1] = s1.x; st0[2] = s2.x;
            st1[0] = s0.y; st1[1] = s1.y; st1[2] = s2.y;
            st2[0] = s0.z; st2[1] = s1.z; st2[2] = s2.z;
            st3[0] = s0.w; st3[1] = s1.w; st3[2] = s2.w;
        } else {
            p0 = load_body_f4(t0 - 3);
            p1 = load_body_f4(t0 - 2);
            p2 = load_body_f4(t0 - 1);
        }

        struct alignas(8) bf16x4_t {
            nv_bfloat162 lo;
            nv_bfloat162 hi;
        };

        const bool is_v = h_all >= 2 * HK;
        nv_bfloat16 * dst_base;
        int64_t dst_stride_t;
        if (!is_v) {
            const bool is_k = h_all >= HK;
            const int h = is_k ? (h_all - HK) : h_all;
            dst_base = (is_k ? kp : qp) + int64_t(h) * GDN_D;
            dst_stride_t = int64_t(GDN_HK) * GDN_D;
        } else {
            const int h_v = h_all - 2 * HK;
            const int h_fla = gdn_h_fla(h_v, HK);
            dst_base = vp + int64_t(h_fla) * GDN_D;
            dst_stride_t = int64_t(GDN_H) * GDN_D;
        }

        for (int t = t0; t < t_end; ++t) {
            const float4 cur = load_body_f4(t);
            const float y0 = ggml_cuda_op_silu_single(p0.x * w0.x + p1.x * w0.y + p2.x * w0.z + cur.x * w0.w);
            const float y1 = ggml_cuda_op_silu_single(p0.y * w1.x + p1.y * w1.y + p2.y * w1.z + cur.y * w1.w);
            const float y2 = ggml_cuda_op_silu_single(p0.z * w2.x + p1.z * w2.y + p2.z * w2.z + cur.z * w2.w);
            const float y3 = ggml_cuda_op_silu_single(p0.w * w3.x + p1.w * w3.y + p2.w * w3.z + cur.w * w3.w);
            p0 = p1;
            p1 = p2;
            p2 = cur;

            float o0 = y0, o1 = y1, o2 = y2, o3 = y3;
            if (!is_v) {
                const float sq = warp_reduce_sum(y0 * y0 + y1 * y1 + y2 * y2 + y3 * y3);
                const float inv = norm.inverse(sq, GDN_D);
                o0 = norm.apply(y0, inv);
                o1 = norm.apply(y1, inv);
                o2 = norm.apply(y2, inv);
                o3 = norm.apply(y3, inv);
            }
            nv_bfloat16 * dst_row = dst_base + int64_t(t) * dst_stride_t;
            reinterpret_cast<bf16x4_t *>(dst_row)[lane] = {
                __floats2bfloat162_rn(o0, o1),
                __floats2bfloat162_rn(o2, o3)
            };
        }
    } else {
        const int64_t i = int64_t(bid - conv_blocks) * blockDim.x + threadIdx.x;
        const int64_t n_g = int64_t(n_tokens) * H;
        constexpr int64_t state_stride = int64_t(GDN_D) * GDN_D;
        const int64_t n_state = int64_t(H) * state_stride;
        if (i < n_g) {
            const int64_t h_native = i % H;
            const int64_t t = i / H;
            const int64_t h_fla = gdn_h_fla(h_native, HK);
            gp[t * GDN_H + h_fla]    = g[i];
            betap[t * GDN_H + h_fla] = beta[i];
        }
        const int64_t si = 4 * i;
        if (si < n_state) {
            const int64_t inner = si % state_stride;
            const int64_t h_native = si / state_stride;
            float * dst_s = statep + gdn_h_fla(h_native, HK) * state_stride + inner;
            const float * src_s = state + si;
            if ((uintptr_t(src_s) & 15) == 0 && (uintptr_t(dst_s) & 15) == 0) {
                *reinterpret_cast<float4 *>(dst_s) = *reinterpret_cast<const float4 *>(src_s);
            } else {
                dst_s[0] = src_s[0];
                dst_s[1] = src_s[1];
                dst_s[2] = src_s[2];
                dst_s[3] = src_s[3];
            }
        }
    }
}

// The recurrent convolution can write its complete token-major Q/K/V result
// directly as BF16. Normalize Q/K and reorder V from that compact allocation,
// avoiding the otherwise transient F32 convolution tensor entirely.
__global__ void pack_gdn_compact_conv_l2_bf16(
        const nv_bfloat16 * conv,
        const float * g, const float * beta, const float * state,
        nv_bfloat16 * qp, nv_bfloat16 * kp, nv_bfloat16 * vp,
        float * gp, float * betap, float * statep,
        int n_tokens, int H, int HK, ggml_cuda_gdn_norm norm) {
    constexpr int rows_per_block = 8;
    const int qk_channels = HK * GDN_D;
    const int channels = 2 * qk_channels + H * GDN_D;
    const int n_qk_rows = 2 * n_tokens * HK;
    const int norm_blocks = n_qk_rows / rows_per_block;

    if (blockIdx.x < norm_blocks) {
        const int warp = threadIdx.x / WARP_SIZE;
        const int lane = threadIdx.x % WARP_SIZE;
        const int row = int(blockIdx.x) * rows_per_block + warp;
        const bool is_k = row >= n_tokens * HK;
        const int qk_row = row - (is_k ? n_tokens * HK : 0);
        const int t = qk_row / HK;
        const int h = qk_row % HK;
        const nv_bfloat16 * src = conv + int64_t(t) * channels + h * GDN_D + (is_k ? qk_channels : 0);
        nv_bfloat16 * dst = (is_k ? kp : qp) + (int64_t(t) * GDN_HK + h) * GDN_D;

        float values[GDN_D / WARP_SIZE];
        float sum = 0.0f;
#pragma unroll
        for (int j = 0; j < GDN_D / WARP_SIZE; ++j) {
            values[j] = __bfloat162float(src[lane + j * WARP_SIZE]);
            sum += values[j] * values[j];
        }
        sum = warp_reduce_sum(sum);
        const float scale = norm.inverse(sum, GDN_D);
#pragma unroll
        for (int j = 0; j < GDN_D / WARP_SIZE; ++j) {
            dst[lane + j * WARP_SIZE] = norm.apply(values[j], scale);
        }
    } else {
        const int64_t i = (int64_t(blockIdx.x) - norm_blocks) * blockDim.x + threadIdx.x;
        const int64_t n_v = int64_t(n_tokens) * H * GDN_D;
        const int64_t vi = 4 * i;
        if (vi < n_v) {
            const int64_t d = vi % GDN_D;
            const int64_t h_native = (vi / GDN_D) % H;
            const int64_t t = vi / (GDN_D * H);
            const nv_bfloat162 * src = reinterpret_cast<const nv_bfloat162 *>(
                conv + t * channels + 2 * qk_channels + h_native * GDN_D + d);
            nv_bfloat162 * dst = reinterpret_cast<nv_bfloat162 *>(vp + (t * GDN_H + gdn_h_fla(h_native, HK)) * GDN_D + d);
            dst[0] = src[0];
            dst[1] = src[1];
        }
        const int64_t n_g = int64_t(n_tokens) * H;
        constexpr int64_t state_stride = int64_t(GDN_D) * GDN_D;
        const int64_t n_state = int64_t(H) * state_stride;
        if (i < n_g) {
            const int64_t h_native = i % H;
            const int64_t t = i / H;
            const int64_t h_fla = gdn_h_fla(h_native, HK);
            gp[t * GDN_H + h_fla]    = g[i];
            betap[t * GDN_H + h_fla] = beta[i];
        }
        if (i < n_state) {
            const int64_t inner = i % state_stride;
            const int64_t h_native = i / state_stride;
            statep[gdn_h_fla(h_native, HK) * state_stride + inner] = state[i];
        }
    }
}

__global__ void pack_gdn_heads_f32(
        const float * g, const float * beta, const float * state,
        float * gp, float * betap, float * statep, int n_tokens, int H, int HK) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t n_g = int64_t(n_tokens) * H;
    constexpr int64_t state_stride = int64_t(GDN_D) * GDN_D;
    const int64_t n_state = int64_t(H) * state_stride;
    if (i < n_g) {
        const int64_t h_native = i % H;
        const int64_t t = i / H;
        const int64_t h_fla = gdn_h_fla(h_native, HK);
        gp[t * GDN_H + h_fla]    = g[i];
        betap[t * GDN_H + h_fla] = beta[i];
    }
    if (i < n_state) {
        const int64_t inner = i % state_stride;
        const int64_t h_native = i / state_stride;
        statep[gdn_h_fla(h_native, HK) * state_stride + inner] = state[i];
    }
}

__global__ void unpack_gdn_heads_f32(
        const nv_bfloat16 * src, const float * state_src,
        float * dst, float * state_dst, int n_tokens, int H, int HK) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t n_v = int64_t(n_tokens) * H * GDN_D;
    constexpr int64_t state_stride = int64_t(GDN_D) * GDN_D;
    const int64_t n_state = int64_t(H) * state_stride;
    if (i < n_v) {
        const int64_t d = i % GDN_D;
        const int64_t h_native = (i / GDN_D) % H;
        const int64_t t = i / (GDN_D * H);
        dst[i] = src[(t * GDN_H + gdn_h_fla(h_native, HK)) * GDN_D + d];
    }
    if (i < n_state) {
        const int64_t inner = i % state_stride;
        const int64_t h_native = i / state_stride;
        state_dst[i] = state_src[gdn_h_fla(h_native, HK) * state_stride + inner];
    }
}

__global__ void unpack_gdn_state_f32(const float * src, float * dst, int H, int HK) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    constexpr int64_t state_stride = int64_t(GDN_D) * GDN_D;
    const int64_t n_state = int64_t(H) * state_stride;
    if (i < n_state) {
        const int64_t inner = i % state_stride;
        const int64_t h_native = i / state_stride;
        dst[i] = src[gdn_h_fla(h_native, HK) * state_stride + inner];
    }
}

template <bool fuse_gate, bool gate_bf16 = false, bool output_bf16 = false, int rows_per_block = 1, bool gate_sigmoid = false>
__global__ void unpack_gdn_rms_f32(
        const nv_bfloat16 * src, const float * weight, const float * gate, float * dst, float eps, int H, int HK) {
    const int group = threadIdx.x / GDN_D;
    const int64_t row_native = int64_t(blockIdx.x) * rows_per_block + group;
    const int d = threadIdx.x % GDN_D;
    const int64_t t = row_native / H;
    const int64_t h_native = row_native % H;
    const int64_t h = (h_native % HK) * 3 + h_native / HK;
    const float x = __bfloat162float(src[(t * GDN_H + h) * GDN_D + d]);
    const int64_t output_idx = row_native * GDN_D + d;
    float gain = 0.0f;
    float prefetched_gate = 0.0f;
    if constexpr (rows_per_block > 1) {
        gain = weight[d];
        if constexpr (fuse_gate) {
            prefetched_gate = gate_bf16
                ? __bfloat162float(reinterpret_cast<const nv_bfloat16 *>(gate)[output_idx])
                : gate[output_idx];
        }
    }

    float sum = x * x;
    extern __shared__ float s_sum[];
    if constexpr (rows_per_block == 1) {
        sum = block_reduce<block_reduce_method::SUM, GDN_D>(sum, s_sum);
    } else {
        // Keep the original four-warp reduction order separately for each row.
        sum = warp_reduce_sum(sum);
        const int lane = d % WARP_SIZE;
        if (lane == 0) {
            s_sum[group * (GDN_D / WARP_SIZE) + d / WARP_SIZE] = sum;
        }
        __syncthreads();
        sum = warp_reduce_sum(lane < GDN_D / WARP_SIZE
            ? s_sum[group * (GDN_D / WARP_SIZE) + lane] : 0.0f);
    }
    const float scale = rsqrtf(sum / GDN_D + eps);
    if constexpr (rows_per_block == 1) {
        gain = weight[d];
    }
    const float normalized = scale * x * gain;
    if constexpr (fuse_gate) {
        const float gate_value = rows_per_block > 1 ? prefetched_gate : gate_bf16
            ? __bfloat162float(reinterpret_cast<const nv_bfloat16 *>(gate)[output_idx])
            : gate[output_idx];
        const float gate_act = gate_sigmoid
            ? (1.0f / (1.0f + expf(-gate_value)))
            : ggml_cuda_op_silu_single(gate_value);
        const float result = gate_act * normalized;
        if constexpr (output_bf16) {
            reinterpret_cast<nv_bfloat16 *>(dst)[output_idx] = result;
        } else {
            dst[output_idx] = result;
        }
    } else {
        if constexpr (output_bf16) {
            reinterpret_cast<nv_bfloat16 *>(dst)[output_idx] = normalized;
        } else {
            dst[output_idx] = normalized;
        }
    }

}

__device__ __forceinline__ int8_t gdn_float_to_i8_rn(float value) {
    uint32_t result;
    asm volatile("cvt.rni.sat.s8.f32 %0, %1;" : "=r"(result) : "f"(value));
    return reinterpret_cast<const int8_t &>(result);
}

// The following I8 projection uses one symmetric activation scale per token.
// One CTA owns a token: each warp normalizes two 128-wide heads, then the CTA
// reduces their maxima and writes the final packed activation in place.
template <bool gate_bf16>
__global__ void unpack_gdn_rms_i8(
        const nv_bfloat16 * src, const float * weight, const float * gate,
        int8_t * dst, float * scales, float eps, int H, int HK) {
    constexpr int warps_max = GDN_H / 2;
    const int warps = H / 2;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t t = blockIdx.x;
    nv_bfloat16 values[8];
    float local_max = 0.0f;

#pragma unroll
    for (int head_pass = 0; head_pass < 2; ++head_pass) {
        const int h_native = warp + head_pass * warps;
        const int h = (h_native % HK) * 3 + h_native / HK;
        float x[4];
        float sum = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int d = lane * 4 + j;
            x[j] = __bfloat162float(src[(t * GDN_H + h) * GDN_D + d]);
            sum = fmaf(x[j], x[j], sum);
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            sum += __shfl_down_sync(0xffffffff, sum, offset);
        }
        sum = __shfl_sync(0xffffffff, sum, 0);
        const float norm_scale = rsqrtf(sum / GDN_D + eps);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int d = lane * 4 + j;
            const int64_t output_idx = (t * H + h_native) * GDN_D + d;
            const float gate_value = gate_bf16
                ? __bfloat162float(reinterpret_cast<const nv_bfloat16 *>(gate)[output_idx])
                : gate[output_idx];
            // Preserve the old path's BF16 materialization before row quantization.
            const nv_bfloat16 value = ggml_cuda_op_silu_single(gate_value) *
                (norm_scale * x[j] * weight[d]);
            values[head_pass * 4 + j] = value;
            local_max = fmaxf(local_max, fabsf(__bfloat162float(value)));
        }
    }

#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_max = fmaxf(local_max, __shfl_down_sync(0xffffffff, local_max, offset));
    }
    __shared__ float warp_max[warps_max];
    __shared__ float inverse;
    if (lane == 0) {
        warp_max[warp] = local_max;
    }
    __syncthreads();
    if (warp == 0) {
        float maximum = lane < warps ? warp_max[lane] : 0.0f;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            maximum = fmaxf(maximum, __shfl_down_sync(0xffffffff, maximum, offset));
        }
        if (lane == 0) {
            scales[t] = maximum / 127.0f;
            inverse = maximum == 0.0f ? 0.0f : 127.0f / maximum;
        }
    }
    __syncthreads();

#pragma unroll
    for (int head_pass = 0; head_pass < 2; ++head_pass) {
        const int h_native = warp + head_pass * warps;
        char4 packed;
        packed.x = gdn_float_to_i8_rn(__bfloat162float(values[head_pass * 4 + 0]) * inverse);
        packed.y = gdn_float_to_i8_rn(__bfloat162float(values[head_pass * 4 + 1]) * inverse);
        packed.z = gdn_float_to_i8_rn(__bfloat162float(values[head_pass * 4 + 2]) * inverse);
        packed.w = gdn_float_to_i8_rn(__bfloat162float(values[head_pass * 4 + 3]) * inverse);
        reinterpret_cast<char4 *>(dst + (t * H + h_native) * GDN_D)[lane] = packed;
    }
}

__global__ void init_gdn_varlen_metadata(
        int * cu_seqlens, int * chunk_indices, int64_t * chunk_offsets,
        int n_tokens, int n_chunks) {
    const int i = threadIdx.x;
    if (i < 2) {
        cu_seqlens[i]   = i * n_tokens;
        chunk_offsets[i] = int64_t(i) * n_chunks;
    }
    for (int chunk = i; chunk < n_chunks; chunk += blockDim.x) {
        chunk_indices[2 * chunk + 0] = 0;
        chunk_indices[2 * chunk + 1] = chunk;
    }
}

static void launch(CUfunction fn, dim3 grid, dim3 block, unsigned shared, CUstream stream, void ** args) {
    CU_CHECK(cuLaunchKernel(fn, grid.x, grid.y, grid.z, block.x, block.y, block.z,
                           shared, stream, args, nullptr));
}

} // namespace

static int ggml_cuda_gdn_pf_mode() {
    static const int use_pf = [] {
        const char * e = std::getenv("GGML_CUDA_GDN_PF"); // default 2 on sm_80+; 0 = FLA cubins, 1 = v1, 2 = v2
        return e != nullptr ? std::atoi(e) : 2;
    }();
    return use_pf;
}

bool ggml_cuda_gdn_fla_ptx_supported(
        int cc, bool kda, bool keep_rs, int64_t S_v, int64_t H, int64_t H_k,
        int64_t n_tokens, int64_t n_seqs) {
#if defined(GGML_CUDA_GDN_FLA_EMBEDDED)
    constexpr bool embedded_available = true;
#else
    constexpr bool embedded_available = false;
#endif
    static const bool external_available = std::getenv("GGML_CUDA_GDN_FLA_PTX_DIR") != nullptr;
    const bool available = embedded_available || external_available;
    const bool pf_ok = ggml_cuda_gdn_pf_mode() > 0 && cc >= 800;
    const bool supported_device = pf_ok || (available && (cc == 800 || cc == 860 || cc == 1200));
    const bool supported_length = (pf_ok || cc == 1200) ? n_tokens >= 508 :
                                  n_tokens >= 512 && n_tokens % GDN_BT == 0;
    // SM120 supports 3:1 (H=48, HK=16) and 2:1 (H=32, HK=16). Ampere (SM80/SM86) and PF also support
    // both 3:1 and 2:1 ratios (e.g. Qwen4-35B-A3B H=32/HK=16 on 1x GPU and H=16/HK=8 on 2x TP),
    // zero-padding the unused 3rd v-head slot of each group via gdn_h_fla().
    const bool supported_heads = (!pf_ok && cc == 1200)
        ? (H_k == GDN_HK && (H == GDN_H || H == 2 * GDN_HK))
        : (H > 0 && H_k > 0 && (H == 3 * H_k || H == 2 * H_k) && 3 * H_k <= GDN_H && H % 2 == 0);
    return supported_device && !kda && !keep_rs && S_v == GDN_D &&
           supported_heads && supported_length && n_seqs == 1;
}

int64_t ggml_cuda_gdn_fla_prefill_prefix_len(
        int cc, bool kda, int K, int64_t S_v, int64_t H, int64_t H_k,
        int64_t n_tokens, int64_t n_seqs) {
    if (K <= 1) {
        if (ggml_cuda_gdn_fla_ptx_supported(cc, kda, false, S_v, H, H_k, n_tokens, n_seqs)) {
            return n_tokens;
        }
        const int64_t n_prefix = (n_tokens / GDN_BT) * GDN_BT;
        return (n_prefix > 0 && n_prefix < n_tokens &&
                ggml_cuda_gdn_fla_ptx_supported(cc, kda, false, S_v, H, H_k, n_prefix, n_seqs))
            ? n_prefix : 0;
    }
    if (n_tokens <= K) {
        return 0;
    }
    const int64_t avail = n_tokens - K;
    const int64_t n_prefix = (cc == 1200) ? avail : (avail / GDN_BT) * GDN_BT;
    if (n_prefix <= 0) {
        return 0;
    }
    return ggml_cuda_gdn_fla_ptx_supported(cc, kda, false, S_v, H, H_k, n_prefix, n_seqs)
        ? n_prefix : 0;
}

void ggml_cuda_gdn_fla_ptx(
        ggml_backend_cuda_context & ctx, int cc,
        const float * q, const float * k, const float * v,
        const float * g, const float * beta, const float * state_in,
        float * dst, float * state_out,
        int64_t n_tokens, int64_t H64, int64_t HK64,
        int64_t sq1, int64_t sq2, int64_t sq3,
        int64_t sv1, int64_t sv2, int64_t sv3,
        const void * compact_conv_bf16,
        ggml_cuda_gdn_norm l2_norm,
        const float * rms_weight, const float * rms_gate, bool rms_gate_bf16,
        float * rms_output, bool rms_output_bf16,
        bool rms_output_int8, float * rms_output_scale, float rms_eps, bool rms_gate_sigmoid,
        const ggml_cuda_gdn_deferred_conv * deferred_conv) {
    cudaStream_t stream = ctx.stream();
    const int use_pf = ggml_cuda_gdn_pf_mode();
    const bool pf = use_pf > 0 && cc >= 800;

    GGML_ASSERT(n_tokens > 0 && n_tokens <= INT_MAX);
    GGML_ASSERT(H64 > 0 && HK64 > 0 && H64 % HK64 == 0 && H64 <= 3 * HK64 && 3 * HK64 <= GDN_H && H64 % 2 == 0);
    const int H  = int(H64);
    const int HK = int(HK64);
    const int H_fla = 3 * HK;
    const int n_chunks         = int((n_tokens + GDN_BT - 1) / GDN_BT);
    const int64_t n_qk         = n_tokens * GDN_HK * GDN_D;
    const int64_t n_v          = n_tokens * GDN_H  * GDN_D;
    const int64_t n_g          = n_tokens * GDN_H;
    const int64_t n_A          = n_g * GDN_BT;
    const int64_t n_h          = int64_t(n_chunks) * GDN_H * GDN_D * GDN_D;
    constexpr int64_t n_state = int64_t(GDN_H) * GDN_D * GDN_D;

    ggml_cuda_pool_alloc<nv_bfloat16> q_p(ctx.pool(), n_qk);
    ggml_cuda_pool_alloc<nv_bfloat16> k_p(ctx.pool(), n_qk);
    ggml_cuda_pool_alloc<nv_bfloat16> v_p(ctx.pool(), n_v);
    ggml_cuda_pool_alloc<nv_bfloat16> out(ctx.pool(), n_v);
    ggml_cuda_pool_alloc<float>       g_p(ctx.pool(), n_g);
    ggml_cuda_pool_alloc<float>       beta_p(ctx.pool(), n_g);
    ggml_cuda_pool_alloc<float>       state_in_p(ctx.pool(), n_state);
    ggml_cuda_pool_alloc<float>       state_out_p(ctx.pool(), n_state);

    if (H < H_fla) {
        // Zero-pad unused v-head slots (e.g. slot 2 of each 3-head group for 2:1 models)
        // so dummy heads never see uninitialized NaN/Inf values.
        CUDA_CHECK(cudaMemsetAsync(v_p.get(),        0, n_v     * sizeof(nv_bfloat16), stream));
        CUDA_CHECK(cudaMemsetAsync(g_p.get(),        0, n_g     * sizeof(float),       stream));
        CUDA_CHECK(cudaMemsetAsync(beta_p.get(),     0, n_g     * sizeof(float),       stream));
        CUDA_CHECK(cudaMemsetAsync(state_in_p.get(), 0, n_state * sizeof(float),       stream));
    }

    constexpr int threads = 256;
    // element counts of this device's heads (the packed buffers above are sized for GDN_H)
    const int64_t n_v_dev     = n_tokens * H * GDN_D;
    const int64_t n_state_dev = int64_t(H) * GDN_D * GDN_D;
    const int64_t n_g_dev     = n_tokens * H;
    if (deferred_conv != nullptr) {
        GGML_ASSERT(l2_norm.eps >= 0.0f && n_tokens >= 3);
        constexpr int TILE_T = 32;
        constexpr int WARPS_PER_CTA = 4;
        constexpr int conv_threads = WARPS_PER_CTA * WARP_SIZE;
        const int total_heads = 2 * HK + H;
        const int n_t_tiles   = int((n_tokens + TILE_T - 1) / TILE_T);
        const int n_h_blocks  = (total_heads + WARPS_PER_CTA - 1) / WARPS_PER_CTA;
        const int conv_blocks = n_t_tiles * n_h_blocks;
        const int meta_blocks = int((std::max(n_g_dev, n_state_dev / 4) + conv_threads - 1) / conv_threads);
        const bool body_aligned_16 =
            ((uintptr_t(deferred_conv->body) & 15) == 0) && ((deferred_conv->body_row_stride & 3) == 0);
        auto conv_pack_kernel = body_aligned_16 ?
            conv_state_silu_pack_gdn_l2_bf16<true> : conv_state_silu_pack_gdn_l2_bf16<false>;
        conv_pack_kernel<<<conv_blocks + meta_blocks, conv_threads, 0, stream>>>(
            deferred_conv->prefix, deferred_conv->body, deferred_conv->conv_weight, deferred_conv->conv_state_out,
            g, beta, state_in, q_p.get(), k_p.get(), v_p.get(), g_p.get(), beta_p.get(), state_in_p.get(),
            int(n_tokens), H, HK, deferred_conv->body_row_stride, conv_blocks, n_h_blocks, l2_norm);
    } else if (compact_conv_bf16 != nullptr) {
        GGML_ASSERT(l2_norm.eps >= 0.0f);
        constexpr int rows_per_block = 8;
        const int norm_blocks = 2 * int(n_tokens) * HK / rows_per_block;
        const int v_blocks = (std::max(n_v_dev / 4, n_state_dev) + threads - 1) / threads;
        pack_gdn_compact_conv_l2_bf16<<<norm_blocks + v_blocks, threads, 0, stream>>>(
            static_cast<const nv_bfloat16 *>(compact_conv_bf16), g, beta, state_in,
            q_p.get(), k_p.get(), v_p.get(), g_p.get(), beta_p.get(), state_in_p.get(),
            int(n_tokens), H, HK, l2_norm);
    } else if (l2_norm.eps >= 0.0f) {
        constexpr int rows_per_block = 8;
        const int norm_blocks = 2 * int(n_tokens) * HK / rows_per_block;
        const int v_blocks = (std::max(n_v_dev / 4, n_state_dev) + threads - 1) / threads;
        const bool v_aligned_16 = ((uintptr_t(v) & 15) == 0) && ((sv1 & 3) == 0) && ((sv2 & 3) == 0);
        auto pack_kernel = v_aligned_16 ? pack_gdn_inputs_l2_bf16<true> : pack_gdn_inputs_l2_bf16<false>;
        pack_kernel<<<norm_blocks + v_blocks, threads, 0, stream>>>(
            q, k, v, g, beta, state_in,
            q_p.get(), k_p.get(), v_p.get(), g_p.get(), beta_p.get(), state_in_p.get(),
            int(n_tokens), H, HK,
            sq1, sq2, sq3, sv1, sv2, sv3, l2_norm);
    } else {
        pack_gdn_inputs_bf16<<<(n_v_dev + threads - 1) / threads, threads, 0, stream>>>(
            q, k, v, q_p.get(), k_p.get(), v_p.get(), int(n_tokens), H, HK,
            sq1, sq2, sq3, sv1, sv2, sv3);
        pack_gdn_heads_f32<<<(std::max(n_state_dev, n_g_dev) + threads - 1) / threads, threads, 0, stream>>>(
            g, beta, state_in, g_p.get(), beta_p.get(), state_in_p.get(), int(n_tokens), H, HK);
    }
    CUDA_CHECK(cudaGetLastError());
    const bool sm120 = cc == 1200;
    if (pf) {
        const int64_t Tpad = int64_t(n_chunks) * GDN_BT; // multiple of gdn_pf::BT
        ggml_cuda_pool_alloc<nv_bfloat16> pW(ctx.pool(), use_pf == 1 ? Tpad * H * GDN_D : 1);
        ggml_cuda_pool_alloc<nv_bfloat16> pU(ctx.pool(), use_pf == 1 ? Tpad * H * GDN_D : 1);
        ggml_cuda_pool_alloc<nv_bfloat16> pP(ctx.pool(), Tpad * H * gdn_pf::BT);
        ggml_cuda_pool_alloc<float>       pG(ctx.pool(), Tpad * H);
        if (use_pf == 2) {
            ggml_cuda_pool_alloc<nv_bfloat16> pTw(ctx.pool(), Tpad * H * gdn_pf::BT);
            ggml_cuda_pool_alloc<nv_bfloat16> pTu(ctx.pool(), Tpad * H * gdn_pf::BT);
            gdn_pf::args2 pa{};
            pa.qp = q_p.get(); pa.kp = k_p.get(); pa.vp = v_p.get(); pa.gp = g_p.get(); pa.betap = beta_p.get();
            pa.state_in = state_in_p.get(); pa.state_out = state_out_p.get(); pa.out = out.get();
            pa.Tw = pTw.get(); pa.Tu = pTu.get(); pa.P = pP.get(); pa.G = pG.get();
            pa.T = int(n_tokens); pa.Tpad = int(Tpad); pa.H = H; pa.HK = HK;
            pa.scale = 1.0f / sqrtf(float(GDN_D));
            gdn_pf::launch2(pa, stream);
        } else {
            gdn_pf::args pa{};
            pa.qp = q_p.get(); pa.kp = k_p.get(); pa.vp = v_p.get(); pa.gp = g_p.get(); pa.betap = beta_p.get();
            pa.state_in = state_in_p.get(); pa.state_out = state_out_p.get(); pa.out = out.get();
            pa.W = pW.get(); pa.U = pU.get(); pa.P = pP.get(); pa.G = pG.get();
            pa.T = int(n_tokens); pa.Tpad = int(Tpad); pa.H = H; pa.HK = HK;
            pa.scale = 1.0f / sqrtf(float(GDN_D));
            gdn_pf::launch(pa, stream);
        }
        CUDA_CHECK(cudaGetLastError());
    } else {
        ggml_cuda_pool_alloc<float>       g_cum(ctx.pool(), n_g);
        ggml_cuda_pool_alloc<float>       A(ctx.pool(), n_A);
        ggml_cuda_pool_alloc<nv_bfloat16> Ai(ctx.pool(), n_A);
        ggml_cuda_pool_alloc<nv_bfloat16> w(ctx.pool(), n_v);
        ggml_cuda_pool_alloc<nv_bfloat16> u(ctx.pool(), n_v);
        ggml_cuda_pool_alloc<nv_bfloat16> v_new(ctx.pool(), n_v);
        ggml_cuda_pool_alloc<nv_bfloat16> h(ctx.pool(), n_h);
        ggml_cuda_pool_alloc<int>         cu_seqlens(ctx.pool(), 2);
        ggml_cuda_pool_alloc<int>         chunk_indices(ctx.pool(), 2 * n_chunks);
        ggml_cuda_pool_alloc<int64_t>     chunk_offsets(ctx.pool(), 2);

        fla_modules & m = get_modules(ctx.device, cc);
        init_gdn_varlen_metadata<<<1, 256, 0, stream>>>(
            cu_seqlens.get(), chunk_indices.get(), chunk_offsets.get(), int(n_tokens), n_chunks);
        CUDA_CHECK(cudaGetLastError());
        void * null_ptr = nullptr;
        int T = int(n_tokens);
        float scale = 1.0f / sqrtf(float(GDN_D));
        CUstream cu_stream = (CUstream) stream;

        void * cumsum_args[] = { &g_p.ptr, &g_cum.ptr, &cu_seqlens.ptr, &chunk_indices.ptr, &T, &null_ptr, &null_ptr };
        const bool sm80 = cc == 800;
        const unsigned Hu = (unsigned) H_fla;
        launch(m.funcs[K_CUMSUM], {(unsigned) n_chunks, Hu, 1}, {sm120 ? 64u : sm80 ? 128u : 256u, 1, 1}, 8, cu_stream, cumsum_args);
        void * kkt_args[] = { &k_p.ptr, &beta_p.ptr, &g_cum.ptr, &A.ptr, &cu_seqlens.ptr, &chunk_indices.ptr, &T, &null_ptr, &null_ptr };
        launch(m.funcs[K_KKT], {(unsigned) n_chunks, Hu, 1}, {sm80 || sm120 ? 128u : 256u, 1, 1}, sm80 ? 8192 : 16384, cu_stream, kkt_args);
        CUDA_CHECK(cudaMemsetAsync(Ai.get(), 0, n_A * sizeof(nv_bfloat16), stream));
        void * solve_args[] = { &A.ptr, &Ai.ptr, &cu_seqlens.ptr, &chunk_indices.ptr, &T, &null_ptr, &null_ptr };
        launch(m.funcs[K_SOLVE], {(unsigned) n_chunks, Hu, 1}, {sm80 || sm120 ? 64u : 128u, 1, 1}, 10240, cu_stream, solve_args);
        void * recompute_args[] = { &k_p.ptr, &v_p.ptr, &beta_p.ptr, &w.ptr, &u.ptr, &Ai.ptr, &g_cum.ptr,
                                    &cu_seqlens.ptr, &chunk_indices.ptr, &T, &null_ptr, &null_ptr };
        launch(m.funcs[K_RECOMPUTE], {(unsigned) n_chunks, Hu, 1}, {sm80 ? 64u : 128u, 1, 1}, sm120 ? 20480 : sm80 ? 36864 : 32768, cu_stream, recompute_args);
        void * state_args[] = { &k_p.ptr, &u.ptr, &w.ptr, &v_new.ptr, &g_cum.ptr, &h.ptr,
                                &state_in_p.ptr, &state_out_p.ptr, &cu_seqlens.ptr, &chunk_offsets.ptr, &T, &null_ptr, &null_ptr };
        launch(m.funcs[K_STATE], {2, Hu, 1}, {128, 1, 1}, sm80 || sm120 ? 90632 : 49412, cu_stream, state_args);
        void * output_args[] = { &q_p.ptr, &k_p.ptr, &v_new.ptr, &h.ptr, &g_cum.ptr, &out.ptr,
                                 &cu_seqlens.ptr, &chunk_indices.ptr, &scale, &T, &null_ptr, &null_ptr };
        launch(m.funcs[K_OUTPUT], {sm120 ? 2u : sm80 ? 1u : 4u, (unsigned) n_chunks, Hu}, {sm80 || sm120 ? 128u : 64u, 1, 1}, sm120 ? 24576 : sm80 ? 32768 : 20480, cu_stream, output_args);
    }
    if (rms_output != nullptr) {
        GGML_ASSERT(rms_weight != nullptr);
        if (rms_output_int8) {
            GGML_ASSERT(rms_gate != nullptr && rms_output_scale != nullptr);
            const int block_size = (H / 2) * 32;
            if (rms_gate_bf16) {
                unpack_gdn_rms_i8<true><<<n_tokens, block_size, 0, stream>>>(
                    out.get(), rms_weight, rms_gate,
                    reinterpret_cast<int8_t *>(rms_output), rms_output_scale, rms_eps, H, HK);
            } else {
                unpack_gdn_rms_i8<false><<<n_tokens, block_size, 0, stream>>>(
                    out.get(), rms_weight, rms_gate,
                    reinterpret_cast<int8_t *>(rms_output), rms_output_scale, rms_eps, H, HK);
            }
        } else if (rms_gate != nullptr) {
            if (rms_gate_sigmoid) {
                if (rms_gate_bf16) {
                    if (rms_output_bf16) {
                        unpack_gdn_rms_f32<true, true, true, 1, true><<<n_g_dev, GDN_D, 32 * sizeof(float), stream>>>(
                            out.get(), rms_weight, rms_gate, rms_output, rms_eps, H, HK);
                    } else {
                        unpack_gdn_rms_f32<true, true, false, 1, true><<<n_g_dev, GDN_D, 32 * sizeof(float), stream>>>(
                            out.get(), rms_weight, rms_gate, rms_output, rms_eps, H, HK);
                    }
                } else {
                    if (rms_output_bf16) {
                        if (sm120 && (n_g_dev % 2) == 0) {
                            unpack_gdn_rms_f32<true, false, true, 2, true><<<n_g_dev / 2, 2 * GDN_D, 8 * sizeof(float), stream>>>(
                                out.get(), rms_weight, rms_gate, rms_output, rms_eps, H, HK);
                        } else {
                            unpack_gdn_rms_f32<true, false, true, 1, true><<<n_g_dev, GDN_D, 32 * sizeof(float), stream>>>(
                                out.get(), rms_weight, rms_gate, rms_output, rms_eps, H, HK);
                        }
                    } else if (sm120 && (n_g_dev % 2) == 0) {
                        unpack_gdn_rms_f32<true, false, false, 2, true><<<n_g_dev / 2, 2 * GDN_D, 8 * sizeof(float), stream>>>(
                            out.get(), rms_weight, rms_gate, rms_output, rms_eps, H, HK);
                    } else {
                        unpack_gdn_rms_f32<true, false, false, 1, true><<<n_g_dev, GDN_D, 32 * sizeof(float), stream>>>(
                            out.get(), rms_weight, rms_gate, rms_output, rms_eps, H, HK);
                    }
                }
            } else if (rms_gate_bf16) {
                if (rms_output_bf16) {
                    unpack_gdn_rms_f32<true, true, true><<<n_g_dev, GDN_D, 32 * sizeof(float), stream>>>(
                        out.get(), rms_weight, rms_gate, rms_output, rms_eps, H, HK);
                } else {
                    unpack_gdn_rms_f32<true, true><<<n_g_dev, GDN_D, 32 * sizeof(float), stream>>>(
                        out.get(), rms_weight, rms_gate, rms_output, rms_eps, H, HK);
                }
            } else {
                if (rms_output_bf16) {
                    unpack_gdn_rms_f32<true, false, true><<<n_g_dev, GDN_D, 32 * sizeof(float), stream>>>(
                        out.get(), rms_weight, rms_gate, rms_output, rms_eps, H, HK);
                } else if (sm120) {
                    unpack_gdn_rms_f32<true, false, false, 2><<<n_g_dev / 2, 2 * GDN_D, 8 * sizeof(float), stream>>>(
                        out.get(), rms_weight, rms_gate, rms_output, rms_eps, H, HK);
                } else {
                    unpack_gdn_rms_f32<true><<<n_g_dev, GDN_D, 32 * sizeof(float), stream>>>(
                        out.get(), rms_weight, rms_gate, rms_output, rms_eps, H, HK);
                }
            }
        } else {
            if (rms_output_bf16) {
                unpack_gdn_rms_f32<false, false, true><<<n_g_dev, GDN_D, 32 * sizeof(float), stream>>>(
                    out.get(), rms_weight, nullptr, rms_output, rms_eps, H, HK);
            } else {
                unpack_gdn_rms_f32<false><<<n_g_dev, GDN_D, 32 * sizeof(float), stream>>>(
                    out.get(), rms_weight, nullptr, rms_output, rms_eps, H, HK);
            }
        }
        unpack_gdn_state_f32<<<(n_state_dev + threads - 1) / threads, threads, 0, stream>>>(
            state_out_p.get(), state_out, H, HK);
    } else {
        unpack_gdn_heads_f32<<<(std::max(n_v_dev, n_state_dev) + threads - 1) / threads, threads, 0, stream>>>(
            out.get(), state_out_p.get(), dst, state_out, int(n_tokens), H, HK);
    }
    CUDA_CHECK(cudaGetLastError());
}

#else

bool ggml_cuda_gdn_fla_ptx_supported(int, bool, bool, int64_t, int64_t, int64_t, int64_t, int64_t) { return false; }
int64_t ggml_cuda_gdn_fla_prefill_prefix_len(int, bool, int, int64_t, int64_t, int64_t, int64_t, int64_t) { return 0; }
void ggml_cuda_gdn_fla_ptx(ggml_backend_cuda_context &, int, const float *, const float *, const float *,
        const float *, const float *, const float *, float *, float *, int64_t, int64_t, int64_t, int64_t, int64_t,
        int64_t, int64_t, int64_t, int64_t, const void *, ggml_cuda_gdn_norm, const float *, const float *, bool, float *, bool,
        bool, float *, float, bool, const ggml_cuda_gdn_deferred_conv *) { GGML_ABORT("FLA PTX is CUDA-only"); }

#endif
